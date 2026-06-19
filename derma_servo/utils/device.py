from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def resolve_device(preferred: str | None = None) -> str:
    """
    Resolve compute device from config preference.
    preferred: 'cuda', 'cpu', or 'auto' (default) — falls back to CPU if no GPU.
    """
    pref = (preferred or "auto").lower()
    if pref == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        logger.info("Using GPU: %s", name)
        return "cuda"
    if pref == "cuda":
        logger.warning("CUDA requested but unavailable; falling back to CPU")
    return "cpu"


def dataloader_kwargs(device: str, num_workers: int = 0) -> dict:
    """DataLoader settings tuned for GPU vs CPU."""
    use_cuda = device == "cuda" and torch.cuda.is_available()
    workers = num_workers if num_workers > 0 else (4 if use_cuda else 0)
    return {
        "num_workers": workers,
        "pin_memory": use_cuda,
        "persistent_workers": workers > 0,
    }
