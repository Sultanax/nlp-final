"""Verbalized-confidence baseline: ask a model how sure it is, 0-100 (no training).

Main version (verbalized_self): the SAME model that answered rates itself, i.e. the base model plus our LoRA
adapter. Asking a different model would measure how well that other model judges our answers.

  python -m jbuzz.verbalized --model Qwen/Qwen2.5-1.5B --adapter runs/answer_model --plain_prompt \
      --name verbalized_self --dev runs/answer_model/graded/dev.jsonl \
      --test runs/answer_model/graded/test.jsonl --preds_dir results/preds

Backup (verbalized_base): the same command without --adapter, i.e. Qwen before our fine-tuning.
Comparison version (verbalized, used in the milestone): the instruct model of the same size rates our answers.

For each graded dev/test clue we show the clue and the answer model's response and ask for a
0-100 confidence. The threshold is tuned on dev to maximize Coryat, exactly like the log-prob baseline.

  python -m jbuzz.verbalized --model Qwen/Qwen2.5-1.5B-Instruct \
      --dev runs/answer_model/graded/dev.jsonl --test runs/answer_model/graded/test.jsonl \
      --preds_dir results/preds

Our answer model was only trained to give short answers, so it may not reply with a number. Outputs without a
number from 0 to 100 get 50. <results>/verbalized_stats/<name>.json reports how often that happened (quote it in
the paper) and <name>_<split>_raw.jsonl keeps what the model actually said.
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .io_utils import read_jsonl, write_json, write_jsonl
from .modeling import load_model, load_tokenizer
from .policy import DEFAULT_LAMS, threshold_preds
from .prompts import format_confidence_question, format_prompt

NUM_RE = re.compile(r"([0-9]{1,3})\s*%?")


def parse_conf(text):
    """Parse a standalone integer from 0 to 100 as confidence.
    Return None for invalid responses.
    """
    m = NUM_RE.fullmatch(text.strip())
    if m is None:
        return None
    value = int(m.group(1))
    if not 0 <= value <= 100:
        return None
    return value / 100.0


def build_prompt(tok, r, plain=False):
    """plain=True: no chat format. Our answer model was fine-tuned on plain "Category: ..." text, not chats."""
    if not plain and getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": format_confidence_question(r)}], tokenize=False,
                                       add_generation_prompt=True)
    return format_prompt(r, "confidence")  # exactly the text jbuzz.say_confidence trains on


@torch.no_grad()
def verbal_conf(model, tok, rows, device, batch_size=32, plain=False):
    """-> (confidences with 0.5 for unparseable replies, raw replies, parsed-ok flags)"""
    tok.padding_side = "left"
    confs, raw, ok = [], [], []
    for i in tqdm(range(0, len(rows), batch_size), desc="verbalized"):
        prompts = [build_prompt(tok, r, plain) for r in rows[i : i + batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        enc = {k: enc[k] for k in ("input_ids", "attention_mask")}  # some tokenizers add token_type_ids
        out = model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        for text in tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
            c = parse_conf(text)
            raw.append(text)
            ok.append(c is not None)
            confs.append(0.5 if c is None else c)
    return np.array(confs), raw, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None, help="LoRA adapter to load, so the answer model rates itself")
    ap.add_argument("--plain_prompt", action="store_true", help="plain text instead of the tokenizer's chat format")
    ap.add_argument("--also_analytic", action="store_true",
                    help="also write <name>_analytic: buzz iff confidence > lam/(1+lam), with no tuning on dev. "
                         "Only fair for a model that was taught to say calibrated numbers")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--preds_dir", default="results/preds")
    ap.add_argument("--name", default="verbalized")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lams", type=float, nargs="+", default=list(DEFAULT_LAMS))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    tok = load_tokenizer(args.adapter or args.model)
    model, device = load_model(args.model, adapter=args.adapter)
    model.eval()
    sets, stats = {}, {"model": args.model, "adapter": args.adapter, "plain_prompt": args.plain_prompt}
    stats_dir = Path(args.preds_dir).parent / "verbalized_stats"
    for split, path in (("dev", args.dev), ("test", args.test)):
        rows = read_jsonl(path)[: args.limit]
        conf, raw, ok = verbal_conf(model, tok, rows, device, args.batch_size, args.plain_prompt)
        n_bad = len(ok) - sum(ok)
        print(f"{split}: {n_bad}/{len(rows)} unparseable confidences; most common replies "
              f"{Counter(t.strip() for t in raw).most_common(5)}")
        stats[split] = {"n": len(rows), "unparseable": n_bad, "unparseable_frac": n_bad / max(len(rows), 1),
                        "most_common_replies": Counter(t.strip() for t in raw).most_common(10)}
        write_jsonl(stats_dir / f"{args.name}_{split}_raw.jsonl",
                    [{"id": r["id"], "reply": t, "parsed": o, "conf": float(c)} for r, t, o, c in zip(rows, raw, ok, conf)])
        sets[split] = {"ids": [r["id"] for r in rows], "conf": conf,
                       "correct": np.array([r["correct"] for r in rows]), "value": np.array([r["value"] for r in rows])}
    thr = threshold_preds(args.name, sets["dev"], sets["test"], args.lams,
                          Path(args.preds_dir) / f"{args.name}.jsonl", rule="tuned")
    if args.also_analytic:
        threshold_preds(f"{args.name}_analytic", sets["dev"], sets["test"], args.lams,
                        Path(args.preds_dir) / f"{args.name}_analytic.jsonl", rule="analytic")
    write_json(stats_dir / f"{args.name}.json", stats)
    print(f"dev-tuned thresholds: {thr}")


if __name__ == "__main__":
    main()
