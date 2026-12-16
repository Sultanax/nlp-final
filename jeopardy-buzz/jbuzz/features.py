"""Extract the answer model's hidden states and answer log-probabilities for graded clues.

One forward pass over  prompt + " " + pred + <eos>  gives hidden states at three reading spots:
  feats_prompt      the last prompt token ("Response:"), i.e. BEFORE the model answers
  feats_last_token  the last token of the answer itself (e.g. "Tennessee"). This is the spot the milestone used.
  feats_end_marker  the <eos> marker right after the answer. This is the only "after" spot the Dec 11 run used.
                Each has shape [N, n_layers, d]: one vector per requested layer (--layers), so
                jbuzz.layer_sweep can pick the best layer/spot and jbuzz.buzz --layer can use it.
                If the model answered with nothing, the last token is the last prompt token.
  logprob_mean / logprob_sum / logprob_min / logprob_first   over the answer tokens (excluding eos)
  logprob_eos   log-prob of stopping after the answer

The buzz head is trained on these cached features (the LM stays frozen), which makes multi-seed
runs and ablations cost seconds instead of GPU-hours. Comparing the spots is a cheap extra ablation
("does the model know before it answers?", "is the signal weaker once the answer is over?").

  python -m jbuzz.features --adapter runs/answer_model \
      --input runs/answer_model/graded/train_b.jsonl --out runs/answer_model/feats_spots/train_b.pt
"""
import argparse

import torch
from tqdm import tqdm

from .io_utils import read_jsonl, save_torch
from .modeling import encode_pair, load_model, load_tokenizer, right_pad
from .prompts import format_prompt, format_target


# Layers swept in the milestone (hidden_states index: 0 = embeddings, 28 = last layer of Qwen2.5-1.5B).
DEFAULT_LAYERS = "7,10,14,18,21,-1"


def parse_layers(spec, n_states):
    """Comma list of hidden-state indices -> sorted, de-duplicated, non-negative indices.

    n_states = num_hidden_layers + 1 (hidden_states also contains the embeddings at index 0).
    Accepts negative indices (-1 = last layer), "mid" (middle layer) and "all" (every layer 1..L).
    """
    if spec.strip() == "all":
        return list(range(1, n_states))
    out = []
    for s in spec.split(","):
        s = s.strip()
        i = (n_states - 1) // 2 if s == "mid" else int(s)
        i = i + n_states if i < 0 else i
        if not 0 <= i < n_states:
            raise ValueError(f"layer {s} out of range for a model with {n_states - 1} layers")
        if i not in out:
            out.append(i)
    return sorted(out)


@torch.no_grad()
def extract(model, tok, rows, device, prompt_style="full", layers=DEFAULT_LAYERS, batch_size=32, max_len=256):
    n_layers = model.config.num_hidden_layers
    layer_ids = parse_layers(layers, n_layers + 1)  # hidden_states has n_layers+1 entries (embeddings first)
    fp, fl, fe, stats = [], [], [], {k: [] for k in ["logprob_mean", "logprob_sum", "logprob_min", "logprob_first", "logprob_eos", "n_answer_tokens"]}
    for i in tqdm(range(0, len(rows), batch_size), desc="features"):
        chunk = rows[i : i + batch_size]
        enc = [encode_pair(tok, format_prompt(r, prompt_style), format_target(r.get("pred", "")), max_len) for r in chunk]
        ids, mask = right_pad([e[0] for e in enc], tok.pad_token_id)
        ids, mask = ids.to(device), mask.to(device)
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        hs = torch.stack([out.hidden_states[l] for l in layer_ids], dim=2)  # [B, T, n_layers, d]
        logp = torch.log_softmax(out.logits.float(), dim=-1)
        for b, (seq, n_p) in enumerate(enc):
            end = len(seq) - 1  # index of eos
            fp.append(hs[b, n_p - 1].half().cpu())
            fl.append(hs[b, end - 1].half().cpu())  # last answer token (= last prompt token if the answer is empty)
            fe.append(hs[b, end].half().cpu())      # end marker
            # token t is predicted from position t-1
            tgt = torch.tensor(seq[n_p:], device=device)
            lp = logp[b, n_p - 1 : end].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # includes eos as last
            ans_lp, eos_lp = lp[:-1], lp[-1]
            if ans_lp.numel() == 0:
                ans_lp = torch.tensor([-20.0], device=device)
            stats["logprob_mean"].append(ans_lp.mean().item())
            stats["logprob_sum"].append(ans_lp.sum().item())
            stats["logprob_min"].append(ans_lp.min().item())
            stats["logprob_first"].append(ans_lp[0].item())
            stats["logprob_eos"].append(eos_lp.item())
            stats["n_answer_tokens"].append(int(lp.numel() - 1))
    res = {
        "ids": [r["id"] for r in rows],
        "feats_prompt": torch.stack(fp).half(),
        "feats_last_token": torch.stack(fl).half(),
        "feats_end_marker": torch.stack(fe).half(),
        "correct": torch.tensor([float(r.get("correct", 0)) for r in rows]),
        "value": torch.tensor([float(r["value"]) for r in rows]),
        "layers": layer_ids,
        "prompt_style": prompt_style,
    }
    res.update({k: torch.tensor(v) for k, v in stats.items()})
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--input", required=True, help="graded jsonl from jbuzz.generate")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt_style", default="full", choices=["full", "no_meta"])
    ap.add_argument("--layers", default=DEFAULT_LAYERS,
                    help='comma list of hidden-state layers, e.g. "7,10,14,18,21,-1" (default), "18", "mid,-1" or "all"')
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows = read_jsonl(args.input)[: args.limit]
    tok = load_tokenizer(args.adapter or args.model, padding_side="right")
    model, device = load_model(args.model, adapter=args.adapter)
    model.eval()
    res = extract(model, tok, rows, device, args.prompt_style, args.layers, args.batch_size)
    save_torch(res, args.out)
    print(f"saved features {tuple(res['feats_last_token'].shape)} (clues, layers {res['layers']}, dim) x 3 spots -> {args.out}")


if __name__ == "__main__":
    main()
