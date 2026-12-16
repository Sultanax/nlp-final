"""Loading the base model (+ optional LoRA adapter) and tokenizing prompt/target pairs."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .io_utils import get_device, get_dtype


def load_tokenizer(name_or_path, padding_side="right"):
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


def load_model(base, adapter=None, trainable_adapter=False, device=None, dtype=None):
    device = device or get_device()
    dtype = dtype or get_dtype(device, for_training=trainable_adapter)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable_adapter)
    model.to(device)
    return model, device


def encode_pair(tok, prompt, target=None, max_len=256, add_eos=True):
    """Token ids for prompt (+ target + eos). Returns (input_ids, n_prompt_tokens).

    Prompt and target are tokenized separately so the prompt/answer boundary is exact.
    Long prompts are truncated from the left (keeps "Response:" at the end).
    """
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    t_ids = tok(target, add_special_tokens=False).input_ids if target is not None else []
    if add_eos and target is not None:
        t_ids = t_ids + [tok.eos_token_id]
    t_ids = t_ids[: max_len // 2]
    p_ids = p_ids[-(max_len - len(t_ids)):]
    if tok.bos_token_id is not None and getattr(tok, "add_bos_token", False):
        p_ids = [tok.bos_token_id] + p_ids
    return p_ids + t_ids, len(p_ids)


def right_pad(seqs, pad_id, label_seqs=None):
    """Pad lists of ids on the right. Returns input_ids, attention_mask (and labels)."""
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    labels = torch.full((len(seqs), n), -100, dtype=torch.long) if label_seqs is not None else None
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
        if labels is not None:
            labels[i, : len(s)] = torch.tensor(label_seqs[i])
    return (ids, mask, labels) if labels is not None else (ids, mask)
