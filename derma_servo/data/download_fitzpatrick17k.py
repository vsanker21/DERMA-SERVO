from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from derma_servo.data.download_utils import download_file

logger = logging.getLogger(__name__)

FITZ_CSV_URL = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"


def download_fitzpatrick17k(
    out_dir: Path,
    max_images: int = 500,
    csv_url: str = FITZ_CSV_URL,
) -> dict[str, int]:
    """Download Fitzpatrick17k CSV and images from URLs in the dataset."""
    fitz_dir = out_dir / "fitzpatrick17k"
    img_dir = fitz_dir / "images"
    fitz_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(exist_ok=True)

    csv_path = fitz_dir / "fitzpatrick17k.csv"
    download_file(csv_url, csv_path)
    df = pd.read_csv(csv_path)
    subset = df.head(max_images * 3)  # extra rows for missing URLs

    downloaded = 0
    failed = 0
    for i, row in tqdm(subset.iterrows(), total=len(subset), desc="Fitzpatrick17k"):
        if downloaded >= max_images:
            break
        url = row.get("url")
        if url is None or (isinstance(url, float) and np.isnan(url)):
            continue
        url = str(url).strip()
        if not url.startswith("http"):
            continue
        md5 = row.get("md5hash", str(i))
        ext = ".jpg"
        dest = img_dir / f"{md5}{ext}"
        if dest.exists():
            downloaded += 1
            continue
        try:
            download_file(str(url), dest)
            downloaded += 1
        except Exception as e:
            failed += 1
            logger.debug("Fitzpatrick image failed: %s", e)

    manifest = {"downloaded": downloaded, "failed": failed, "csv_rows": len(df)}
    with (fitz_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
