import random

import numpy as np
import torch


def get_device() -> str:
    """Select best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_device(device: str | torch.device = "cpu") -> torch.device:
    """Validate and resolve a requested runtime device ('cpu', 'cuda', 'mps', or 'auto')."""
    if isinstance(device, torch.device):
        resolved = device
    else:
        req = str(device).strip().lower()
        if req == "auto":
            req = get_device()
        try:
            resolved = torch.device(req)
        except RuntimeError as exc:
            raise ValueError(f"Invalid torch device specification: {device!r}") from exc
    if resolved.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device type {resolved.type!r}; expected cpu, cuda, mps, or auto")
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested device 'cuda' is not available on this machine")
    if resolved.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Requested device 'mps' is not available on this machine")
    return resolved


def set_seed(seed: int):
    """Set random seeds for reproducibility across all backends."""
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
