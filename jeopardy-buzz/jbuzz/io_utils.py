"""Small shared helpers: JSONL I/O, seeding, device selection."""
import json
import os
import random
from pathlib import Path

import numpy as np


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _atomic_path(path):
    """Write to <path>.tmp first and rename at the end, so an interrupted run (e.g. a Colab disconnect)
    never leaves a half-written file that the pipeline would mistake for a finished stage."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path, path.with_name(path.name + ".tmp")


def write_jsonl(path, rows):
    path, tmp = _atomic_path(path)
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path, obj):
    path, tmp = _atomic_path(path)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def save_torch(obj, path):
    import torch

    path, tmp = _atomic_path(path)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    """cuda > mps > cpu. Override with the JBUZZ_DEVICE environment variable (e.g. JBUZZ_DEVICE=cpu)."""
    import torch

    if os.environ.get("JBUZZ_DEVICE"):
        return torch.device(os.environ["JBUZZ_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def bf16_ok():
    """Native bf16 needs compute capability >= 8 (A100, L4). torch's is_bf16_supported() also
    returns True on a T4 via slow emulation, so check the hardware directly."""
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def get_dtype(device, for_training=False):
    """bf16 on GPUs that support it (A100/L4). On older GPUs (Colab T4): fp32 for training
    (pure-fp16 LoRA training is unstable without loss scaling) and fp16 for inference.
    Override with JBUZZ_DTYPE=float32|float16|bfloat16."""
    import torch

    if os.environ.get("JBUZZ_DTYPE"):
        return getattr(torch, os.environ["JBUZZ_DTYPE"])
    if device.type == "cuda" and bf16_ok():
        return torch.bfloat16
    if device.type == "cuda" and not for_training:
        return torch.float16
    return torch.float32


def autocast(device, dtype):
    """torch.autocast when a reduced-precision dtype is requested, else a no-op (MPS/CPU safe)."""
    import contextlib

    import torch

    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device.type, dtype=dtype)
