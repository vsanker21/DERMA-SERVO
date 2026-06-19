from __future__ import annotations

import json
import logging
from pathlib import Path

from derma_servo.config import load_config
from derma_servo.data.download_cleanpatrick import download_cleanpatrick_metadata
from derma_servo.data.download_dermamnist import download_dermamnist
from derma_servo.data.download_face_parsing import download_celeba_mask_hq
from derma_servo.data.download_fitzpatrick17k import download_fitzpatrick17k
from derma_servo.data.download_ham10000 import download_ham10000
from derma_servo.data.download_isic import download_isic
from derma_servo.data.download_isic_hf_masks import download_isic_hf_masks

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _download_fitzpatrick_or_fallback(out_dir: Path, dl: dict) -> dict:
    max_images = dl["fitzpatrick17k"].get("max_images", 100)
    csv_url = dl["fitzpatrick17k"].get(
        "csv_url",
        "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv",
    )
    result = download_fitzpatrick17k(out_dir, max_images=max_images, csv_url=csv_url)
    if result.get("downloaded", 0) < max(10, max_images // 10):
        logger.warning(
            "Fitzpatrick17k direct URLs mostly broken (%d ok); falling back to Hugging Face CleanPatrick",
            result.get("downloaded", 0),
        )
        cp = download_cleanpatrick_metadata(out_dir)
        result["cleanpatrick_annotations"] = cp
    return result


def download_all_public_data(config_path: Path | None = None) -> dict:
    cfg = load_config(config_path)
    out_dir = Path(cfg["paths"]["public"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dl = cfg.get("downloads", {})
    results = {}

    for name, fn in [
        ("dermamnist", lambda: download_dermamnist(out_dir) if dl.get("dermamnist", {}).get("enabled", True) else None),
        ("isic", lambda: download_isic(out_dir, max_images=dl["isic"].get("max_images", 500)) if dl.get("isic", {}).get("enabled", True) else None),
        ("isic_hf_masks", lambda: download_isic_hf_masks(out_dir, max_items=dl["isic"].get("hf_masks", 500)) if dl.get("isic", {}).get("enabled", True) and dl["isic"].get("hf_masks", 0) > 0 else None),
        ("ham10000", lambda: download_ham10000(out_dir, sample_images=dl["ham10000"].get("sample_images", 1000), download_full_zip=False) if dl.get("ham10000", {}).get("enabled", True) else None),
        ("fitzpatrick17k", lambda: _download_fitzpatrick_or_fallback(out_dir, dl) if dl.get("fitzpatrick17k", {}).get("enabled", True) else None),
    ]:
        try:
            logger.info("=== %s ===", name.upper())
            res = fn()
            if res is not None:
                results[name] = res
        except Exception as e:
            logger.error("%s download failed: %s", name, e)
            results[name] = {"error": str(e)}

    if dl.get("celeba_mask_hq", {}).get("enabled", True):
        logger.info("=== CelebAMask-HQ (face parsing) ===")
        try:
            results["celeba_mask_hq"] = download_celeba_mask_hq(
                out_dir,
                gdrive_file_id=dl["celeba_mask_hq"].get("gdrive_file_id", ""),
            )
        except Exception as e:
            logger.warning("CelebAMask-HQ download failed (optional): %s", e)
            results["celeba_mask_hq"] = {"error": str(e)}

    summary_path = out_dir / "download_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Download summary written to %s", summary_path)
    return results


if __name__ == "__main__":
    download_all_public_data()
