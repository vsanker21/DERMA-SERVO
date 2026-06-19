from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def download_dermamnist(out_dir: Path) -> dict[str, int]:
    """Download DermaMNIST via medmnist (programmatic, ~200MB)."""
    try:
        import medmnist
        from medmnist import DermaMNIST
    except ImportError as e:
        raise ImportError("Install medmnist: pip install medmnist") from e

    target = out_dir / "dermamnist"
    target.mkdir(parents=True, exist_ok=True)

    train = DermaMNIST(split="train", download=True, root=str(target), as_rgb=True)
    val = DermaMNIST(split="val", download=True, root=str(target), as_rgb=True)
    test = DermaMNIST(split="test", download=True, root=str(target), as_rgb=True)

    stats = {
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "root": str(target),
    }
    with (target / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    logger.info("DermaMNIST: train=%d val=%d test=%d", len(train), len(val), len(test))
    return stats
