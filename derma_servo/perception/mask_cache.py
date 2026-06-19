from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from derma_servo.perception.lesion_mask import grabcut_lesion_mask

logger = logging.getLogger(__name__)


def precache_missing_masks(
    public_root: Path,
    sources: tuple[str, ...] = ("ham10000",),
    limit: int | None = None,
) -> dict[str, int]:
    """Write GrabCut masks to disk so training skips on-the-fly CPU work."""
    public_root = Path(public_root)
    stats = {"cached": 0, "skipped_existing": 0, "skipped_real": 0}

    for source in sources:
        img_dir = public_root / source / "images"
        mask_dir = public_root / source / "masks"
        if not img_dir.exists():
            continue
        mask_dir.mkdir(parents=True, exist_ok=True)

        for img_path in tqdm(sorted(img_dir.glob("*.jpg")), desc=f"Precache {source}"):
            if limit is not None and stats["cached"] >= limit:
                break
            mask_path = mask_dir / f"{img_path.stem}_segmentation.png"
            if mask_path.exists():
                stats["skipped_existing"] += 1
                continue
            isic_real = public_root / "isic" / "masks" / f"{img_path.stem}_segmentation.png"
            if isic_real.exists():
                stats["skipped_real"] += 1
                continue
            rgb = Image.open(img_path).convert("RGB")
            grabcut_lesion_mask(rgb).save(mask_path)
            stats["cached"] += 1

    logger.info("Mask precache: %s", stats)
    return stats
