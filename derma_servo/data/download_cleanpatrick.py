from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def download_cleanpatrick_metadata(out_dir: Path) -> dict[str, int]:
    """
    Download CleanPatrick Fitzpatrick labels + QC flags from Hugging Face.
    Note: this HF release is annotation-only (no image bytes); images must come
    from ISIC/DermaMNIST/synthetic pipelines or a licensed mirror.
    """
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("Install datasets: pip install datasets") from e

    target = out_dir / "cleanpatrick"
    target.mkdir(parents=True, exist_ok=True)

    logger.info("Loading CleanPatrick annotations from Hugging Face...")
    ds = load_dataset("Digital-Dermatology/CleanPatrick", "Combined Annotations", split="test")

    rows = [dict(row) for row in ds]
    import pandas as pd

    df = pd.DataFrame(rows)
    csv_path = target / "cleanpatrick_annotations.csv"
    df.to_csv(csv_path, index=False)

    stats = {"rows": len(df), "csv_path": str(csv_path), "has_images": False}
    with (target / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats
