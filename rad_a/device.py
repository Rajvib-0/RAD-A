"""Cross-platform device detection and memory management (CUDA, Intel XPU, MPS, CPU)."""

import gc
from typing import Tuple
import torch


def resolve_device_and_dtype(preferred: str = "auto") -> Tuple[str, torch.dtype]:
    """Select the best available compute device and safe floating-point dtype.

    Priority when preferred == 'auto':
      1. NVIDIA CUDA (float16)
      2. Intel XPU / Arc iGPU (bfloat16 if supported, else float16)
      3. Apple MPS (float16)
      4. CPU (float32)
    """
    pref = (preferred or "auto").lower().strip()

    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        if torch.cuda.is_available():
            return "cuda", torch.float16
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    has_xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
    if pref == "xpu" or (pref == "auto" and has_xpu):
        if has_xpu:
            dtype = torch.bfloat16 if getattr(torch.xpu, "is_bf16_supported", lambda: False)() else torch.float16
            return "xpu", dtype
        raise RuntimeError("Intel XPU requested but torch.xpu.is_available() is False.")

    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if pref == "mps" or (pref == "auto" and has_mps):
        if has_mps:
            return "mps", torch.float16
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")

    return "cpu", torch.float32


def get_device_summary(device: str) -> str:
    """Return a clean human-readable hardware string for logging."""
    if device == "cuda" and torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        return f"CUDA ({name}, {vram:.1f} GB)"
    if device == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        name = torch.xpu.get_device_name(0)
        return f"Intel XPU ({name})"
    if device == "mps":
        return "Apple MPS"
    return "CPU"


def empty_device_cache(device: str) -> None:
    """Release unused accelerator memory across CUDA, Intel XPU, or MPS."""
    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
