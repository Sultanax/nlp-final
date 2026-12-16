"""Verbalized-confidence baseline: ask an untrained instruct model how sure it is (no training).

For each graded dev/test clue we show the clue and the answer model's response and ask for a
0-100 confidence. The threshold is tuned on dev to maximize Coryat, exactly like the log-prob baseline.

  python -m jbuzz.verbalized --model Qwen/Qwen2.5-1.5B-Instruct \
      --dev runs/answer_model/graded/dev.jsonl --test runs/answer_model/graded/test.jsonl \
      --preds_dir results/preds

The proposal says "base model"; base models rarely follow a "give a number" instruction, so we use
the instruct version of the same size. Unparseable outputs get 50 and are counted in the log.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .io_utils import read_jsonl, write_jsonl
from .modeling import load_model, load_tokenizer
from .policy import DEFAULT_LAMS, threshold_preds

QUESTION = (
    "Here is a Jeopardy! clue and a proposed response.\n"
    "Category: {category}\nClue: {clue}\nProposed response: {pred}\n\n"
    "How likely is it that the proposed response is correct? "
    "Reply with a single integer from 0 to 100 and nothing else."
)
NUM_RE = re.compile(r"\d{1,3}")


def build_prompt(tok, r):
    msg = QUESTION.format(category=r["category"], clue=r["clue"], pred=r.get("pred") or "(no answer)")
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
    return msg + "\nConfidence:"


@torch.no_grad()
def verbal_conf(model, tok, rows, device, batch_size=32):
    tok.padding_side = "left"
    confs, n_bad = [], 0
    for i in tqdm(range(0, len(rows), batch_size), desc="verbalized"):
        prompts = [build_prompt(tok, r) for r in rows[i : i + batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        enc = {k: enc[k] for k in ("input_ids", "attention_mask")}  # some tokenizers add token_type_ids
        out = model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        for text in tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
            m = NUM_RE.search(text)
            if m:
                confs.append(min(int(m.group()), 100) / 100.0)
            else:
                confs.append(0.5)
                n_bad += 1
    return np.array(confs), n_bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--preds_dir", default="results/preds")
    ap.add_argument("--name", default="verbalized")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lams", type=float, nargs="+", default=list(DEFAULT_LAMS))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    tok = load_tokenizer(args.model)
    model, device = load_model(args.model)
    model.eval()
    sets = {}
    for split, path in (("dev", args.dev), ("test", args.test)):
        rows = read_jsonl(path)[: args.limit]
        conf, n_bad = verbal_conf(model, tok, rows, device, args.batch_size)
        print(f"{split}: {n_bad}/{len(rows)} unparseable confidences")
        sets[split] = {"ids": [r["id"] for r in rows], "conf": conf,
                       "correct": np.array([r["correct"] for r in rows]), "value": np.array([r["value"] for r in rows])}
    thr = threshold_preds(args.name, sets["dev"], sets["test"], args.lams,
                          Path(args.preds_dir) / f"{args.name}.jsonl", rule="tuned")
    print(f"dev-tuned thresholds: {thr}")


if __name__ == "__main__":
    main()
