"""Build a tiny random-weight Qwen2 model (real Qwen2.5 tokenizer) for CPU smoke tests.

Only the tokenizer files are downloaded (a few MB); the weights are random, so the model's
answers are garbage. That's fine: the point is to exercise every code path end to end.
    python scripts/make_tiny_model.py --out models/tiny-qwen2
"""
import argparse

from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
ap.add_argument("--out", default="models/tiny-qwen2")
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.tokenizer)
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                  bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, tie_word_embeddings=True)
model = Qwen2ForCausalLM(cfg)
model.save_pretrained(args.out)
tok.save_pretrained(args.out)
print(f"saved tiny model ({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params) -> {args.out}")
