"""Our own LoRA fine-tuning loop (PyTorch + Hugging Face + PEFT).

Used twice:
  * Answer model:   train on Train-A with target = gold answer.
      python -m jbuzz.train_sft --train data/processed/train_a.jsonl --dev data/processed/dev.jsonl \
          --out runs/answer_model
  * R-Tuning baseline: continue from the answer model on relabeled Train-B (target = gold answer if
    the answer model got it right, else "PASS"); see `python -m jbuzz.baselines rtuning_data`.
      python -m jbuzz.train_sft --train runs/rtuning/train.jsonl --target_field target \
          --init_adapter runs/answer_model --out runs/rtuning/model
  * Teaching the model to say its confidence: continue from the answer model on the files written by
    `python -m jbuzz.say_confidence data`.

Loss is token-level cross-entropy on the target tokens only (prompt tokens are masked with -100).
"""
import argparse
import math
import random
import time
from pathlib import Path

import torch
from transformers import get_linear_schedule_with_warmup

from .io_utils import autocast, bf16_ok, read_jsonl, set_seed, write_json, write_jsonl
from .modeling import encode_pair, load_model, load_tokenizer, right_pad
from .prompts import format_prompt, format_target


def build_examples(rows, tok, target_field, prompt_style, max_len):
    out = []
    for r in rows:
        # A row can carry its own prompt_style, so one training file can mix tasks (see jbuzz.say_confidence).
        ids, n_p = encode_pair(tok, format_prompt(r, r.get("prompt_style", prompt_style)), format_target(r[target_field]), max_len)
        labels = [-100] * n_p + ids[n_p:]
        out.append((ids, labels))
    return out


def batches(examples, batch_size, shuffle, rng):
    order = list(range(len(examples)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [examples[j] for j in order[i : i + batch_size]]
        yield chunk


@torch.no_grad()
def eval_loss(model, examples, tok, device, batch_size, autocast_dtype):
    model.eval()
    tot, n_tok = 0.0, 0
    for chunk in batches(examples, batch_size, False, None):
        ids, mask, labels = right_pad([c[0] for c in chunk], tok.pad_token_id, [c[1] for c in chunk])
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
        with autocast(device, autocast_dtype):
            logits = model(input_ids=ids, attention_mask=mask).logits
        shift_logits, shift_labels = logits[:, :-1].float(), labels[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), ignore_index=-100, reduction="sum"
        )
        tot += loss.item()
        n_tok += (shift_labels != -100).sum().item()
    model.train()
    return tot / max(n_tok, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target_field", default="answer")
    ap.add_argument("--prompt_style", default="full", choices=["full", "no_meta"])
    ap.add_argument("--init_adapter", default=None, help="continue training an existing LoRA adapter")
    ap.add_argument("--max_examples", type=int, default=None)
    ap.add_argument("--max_dev", type=int, default=1000)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--eval_every", type=int, default=500, help="optimizer steps between dev evals")
    ap.add_argument("--grad_checkpointing", action="store_true",
                    help="recompute activations in the backward pass: much less GPU memory, ~30%% slower (use on a T4)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    rng = random.Random(args.seed)
    tok = load_tokenizer(args.init_adapter or args.model, padding_side="right")
    model, device = load_model(args.model, adapter=args.init_adapter, trainable_adapter=True)
    if not args.init_adapter:
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                         target_modules="all-linear", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
    model.print_trainable_parameters()
    # Weights may be loaded in bf16 on GPU; keep LoRA params in fp32 for stable updates.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    autocast_dtype = torch.bfloat16 if (device.type == "cuda" and bf16_ok()) else None

    train_rows = read_jsonl(args.train)
    rng.shuffle(train_rows)
    if args.max_examples:
        train_rows = train_rows[: args.max_examples]
    train_ex = build_examples(train_rows, tok, args.target_field, args.prompt_style, args.max_len)
    dev_ex = None
    if args.dev:
        dev_rows = read_jsonl(args.dev)[: args.max_dev]
        # R-Tuning: pass a relabeled dev file (target = gold or PASS) so checkpoint selection rewards
        # passing on clues the model gets wrong; plain dev files fall back to the gold answer.
        dev_field = args.target_field if all(args.target_field in r for r in dev_rows) else "answer"
        dev_ex = build_examples(dev_rows, tok, dev_field, args.prompt_style, args.max_len)

    steps_per_epoch = math.ceil(len(train_ex) / (args.batch_size * args.grad_accum))
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup_frac * total_steps), total_steps)
    print(f"{len(train_ex)} examples, {total_steps} optimizer steps on {device}")

    log, step, micro, t0 = [], 0, 0, time.time()
    running, n_running = 0.0, 0
    model.train()
    out = Path(args.out)
    best_dev = float("inf")
    done = False
    epoch = 0
    while not done:
        for chunk in batches(train_ex, args.batch_size, True, rng):
            ids, mask, labels = right_pad([c[0] for c in chunk], tok.pad_token_id, [c[1] for c in chunk])
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            with autocast(device, autocast_dtype):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            (loss / args.grad_accum).backward()
            running += loss.item() / args.grad_accum
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            n_running += 1
            if step % args.log_every == 0 or step == total_steps:
                entry = {"step": step, "epoch": epoch, "train_loss": running / n_running,
                         "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1)}
                print(entry)
                log.append(entry)
                running, n_running = 0.0, 0
            if dev_ex and (step % args.eval_every == 0 or step == total_steps):
                dl = eval_loss(model, dev_ex, tok, device, args.batch_size, autocast_dtype)
                log.append({"step": step, "dev_loss": dl})
                print({"step": step, "dev_loss": round(dl, 4)})
                if dl < best_dev:
                    best_dev = dl
                    model.save_pretrained(out)
                    tok.save_pretrained(out)
            if step >= total_steps:
                done = True
                break
        epoch += 1

    if not dev_ex:  # without a dev set, keep the final adapter
        model.save_pretrained(out)
        tok.save_pretrained(out)
    write_jsonl(out / "train_log.jsonl", log)
    # train_args.json is written last: the pipeline treats it as the "training finished" marker, because
    # adapter files already exist mid-run (best dev checkpoint) and must not be mistaken for a finished model.
    write_json(out / "train_args.json", vars(args) | {"best_dev_loss": best_dev if dev_ex else None})
    print(f"saved adapter to {out}")


if __name__ == "__main__":
    main()
