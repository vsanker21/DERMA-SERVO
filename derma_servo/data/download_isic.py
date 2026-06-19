from __future__ import annotations

import json
import logging
from pathlib import Path

import requests
from tqdm import tqdm

from derma_servo.data.download_utils import download_file

logger = logging.getLogger(__name__)

ISIC_API = "https://api.isic-archive.com/api/v2"


def download_isic(
    out_dir: Path,
    max_images: int = 500,
) -> dict[str, int]:
    """Download ISIC Archive images + metadata via public REST API."""
    img_dir = out_dir / "isic" / "images"
    meta_dir = out_dir / "isic" / "metadata"
    img_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    skipped = 0
    failed = 0
    offset = 0
    limit = min(100, max_images)

    while downloaded < max_images:
        url = f"{ISIC_API}/images?limit={limit}&offset={offset}"
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results", [])
        if not results:
            break

        for item in tqdm(results, desc="ISIC images"):
            if downloaded >= max_images:
                break
            isic_id = item.get("isic_id") or item.get("name")
            if not isic_id:
                continue
            meta_path = meta_dir / f"{isic_id}.json"
            with meta_path.open("w", encoding="utf-8") as f:
                json.dump(item, f, indent=2)

            img_path = img_dir / f"{isic_id}.jpg"
            if img_path.exists() and img_path.stat().st_size > 0:
                skipped += 1
                downloaded += 1
                continue

            files = item.get("files", {})
            img_url = files.get("full", {}).get("url")
            if not img_url:
                img_url = f"{ISIC_API}/images/{isic_id}/download"
            try:
                download_file(img_url, img_path, skip_if_exists=False)
                downloaded += 1
            except Exception as e:
                failed += 1
                logger.warning("ISIC image %s failed: %s", isic_id, e)

        offset += limit
        if len(results) < limit:
            break

    manifest = {
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "max_requested": max_images,
    }
    with (out_dir / "isic" / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
