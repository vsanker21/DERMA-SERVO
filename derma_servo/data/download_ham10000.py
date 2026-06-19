from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from derma_servo.data.download_utils import download_file

logger = logging.getLogger(__name__)

HAM_METADATA_URL = "https://raw.githubusercontent.com/uyxela/Skin-Lesion-Classifier/master/HAM10000_metadata.csv"
# Public sample image URLs from HAM10000 figshare mirror (metadata-driven)
HAM_IMAGES_ZIP_PART1 = "https://dataverse.harvard.edu/api/access/datafile/4327259"


def download_ham10000(
    out_dir: Path,
    sample_images: int = 200,
    download_full_zip: bool = False,
) -> dict[str, int]:
    """
    Download HAM10000 metadata CSV and optionally sample or full images.
    Full zip is ~5GB; default downloads metadata + first N images from zip stream.
    """
    ham_dir = out_dir / "ham10000"
    ham_dir.mkdir(parents=True, exist_ok=True)
    meta_path = ham_dir / "HAM10000_metadata.csv"
    download_file(HAM_METADATA_URL, meta_path)

    df = pd.read_csv(meta_path)
    stats = {"metadata_rows": len(df), "images_downloaded": 0}

    if download_full_zip:
        zip_path = ham_dir / "HAM10000_images_part1.zip"
        download_file(HAM_IMAGES_ZIP_PART1, zip_path)
        img_dir = ham_dir / "images"
        img_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [m for m in zf.namelist() if m.lower().endswith(".jpg")][:sample_images]
            for m in tqdm(members, desc="Extract HAM10000"):
                zf.extract(m, img_dir)
                stats["images_downloaded"] += 1
    else:
        # Download sample images via ISIC redirect URLs in metadata (image_id column)
        img_dir = ham_dir / "images"
        img_dir.mkdir(exist_ok=True)
        subset = df.head(sample_images)
        for _, row in tqdm(subset.iterrows(), total=len(subset), desc="HAM10000 sample"):
            image_id = row.get("image_id", "")
            if not image_id or not str(image_id).startswith("ISIC_"):
                continue
            # Resolve via ISIC API v2
            meta_url = f"https://api.isic-archive.com/api/v2/images/{image_id}"
            dest = img_dir / f"{image_id}.jpg"
            if dest.exists():
                stats["images_downloaded"] += 1
                continue
            try:
                mresp = requests.get(meta_url, timeout=30)
                mresp.raise_for_status()
                meta = mresp.json()
                img_url = meta.get("files", {}).get("full", {}).get("url")
                if not img_url:
                    continue
                download_file(img_url, dest)
                stats["images_downloaded"] += 1
            except Exception as e:
                logger.debug("HAM image %s: %s", image_id, e)

    with (ham_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats
