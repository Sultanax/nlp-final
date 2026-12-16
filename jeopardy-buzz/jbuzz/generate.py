"""Greedy-decode answers with a (LoRA-tuned) model and grade them -> correctness labels.

  python -m jbuzz.generate --adapter runs/answer_model --input data/processed/train_b.jsonl \
      --out runs/answer_model/graded/train_b.jsonl

Each output row is the input clue plus:
  pred     the model's answer text
  correct  1/0 according to jbuzz.grader (this is the label c)
  match    exact / fuzzy / surname / pass / none
  passed   1 if the model output PASS (only the R-Tuning model is trained to do this)
"""
import argparse
from collections import Counter

import torch
from tqdm import tqdm

from .grader import is_pass, match
from .io_utils import read_jsonl, write_jsonl
from .modeling import load_model, load_tokenizer
from .prompts import format_prompt


@torch.no_grad()
def generate_answers(model, tok, prompts, device, batch_size=32, max_new_tokens=24):
    tok.padding_side = "left"  # decoder-only generation needs left padding
    preds = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="generate"):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        enc = {k: enc[k] for k in ("input_ids", "attention_mask")}  # some tokenizers add token_type_ids
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        for seq in tok.batch_decode(new, skip_special_tokens=True):
            preds.append(seq.split("\n")[0].strip())
    return preds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt_style", default="full", choices=["full", "no_meta"])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=24)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no_fuzzy", dest="fuzzy", action="store_false")
    ap.add_argument("--allow_surname", action="store_true")
    args = ap.parse_args()

    rows = read_jsonl(args.input)[: args.limit]
    tok = load_tokenizer(args.adapter or args.model)
    model, device = load_model(args.model, adapter=args.adapter)
    model.eval()
    preds = generate_answers(model, tok, [format_prompt(r, args.prompt_style) for r in rows],
                             device, args.batch_size, args.max_new_tokens)
    kinds = Counter()
    for r, p in zip(rows, preds):
        ok, kind = match(p, r["answer"], args.fuzzy, allow_surname=args.allow_surname)
        r.update(pred=p, correct=int(ok), match=kind, passed=int(is_pass(p)))
        kinds[kind] += 1
    write_jsonl(args.out, rows)
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / max(n, 1)
    print(f"graded {n} clues: accuracy={acc:.3f} match kinds={dict(kinds)} -> {args.out}")


if __name__ == "__main__":
    main()
