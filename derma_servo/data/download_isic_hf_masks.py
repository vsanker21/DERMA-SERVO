from __future__ import annotations

import json
import logging
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)

HF_ISIC_SEG = "surajbijjahalli/ISIC2018"


def download_isic_hf_masks(
    out_dir: Path,
    max_items: int = 500,
) -> dict[str, int]:
    """
    Download real ISIC 2018 lesion segmentation masks from Hugging Face.
    Each row: image (JPEG) + label (PNG binary mask).
    """
    img_dir = out_dir / "isic" / "images"
    mask_dir = out_dir / "isic" / "masks"
    meta_dir = out_dir / "isic" / "metadata"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading %s from Hugging Face (max %d)...", HF_ISIC_SEG, max_items)
    ds = load_dataset(HF_ISIC_SEG, split=f"train[:{max_items}]")

    saved = 0
    for i, row in enumerate(tqdm(ds, desc="ISIC HF masks", total=min(max_items, len(ds)))):
        image = row["image"].convert("RGB")
        label = row["label"].convert("L")
        fn = getattr(row["image"], "filename", "") or ""
        stem = Path(fn).stem if fn else f"ISIC_HF_{i:05d}"
        isic_id = stem if stem.startswith("ISIC_") else f"ISIC_HF_{i:05d}"

        img_path = img_dir / f"{isic_id}.jpg"
        mask_path = mask_dir / f"{isic_id}_segmentation.png"
        meta_path = meta_dir / f"{isic_id}.json"

        if not img_path.exists():
            image.save(img_path, quality=95)
        if not mask_path.exists():
            label.save(mask_path)

        meta = {
            "isic_id": isic_id,
            "mask_source": "huggingface:surajbijjahalli/ISIC2018",
            "has_real_mask": True,
        }
        if not meta_path.exists():
            with meta_path.open("w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
        saved += 1

    stats = {"downloaded": saved, "source": HF_ISIC_SEG, "max_requested": max_items}
    with (out_dir / "isic" / "hf_masks_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats
