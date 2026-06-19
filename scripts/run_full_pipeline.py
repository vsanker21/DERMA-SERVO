#!/usr/bin/env python3
"""Full computational pipeline: download public data → synth → train → P0 acceptance."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from derma_servo.config import load_config
from derma_servo.data.download_all import download_all_public_data
from derma_servo.perception.segmentation_train import train_segmentation
from run_p0_acceptance import run_p0_acceptance

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO full compute pipeline")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config()

    if not args.skip_download:
        logger.info("Step 1/3: Downloading public datasets...")
        download_all_public_data()

    logger.info("Step 2/3: P0 acceptance suite...")
    p0 = run_p0_acceptance()

    if not args.skip_train:
        logger.info("Step 3/3: Training segmentation on synthetic data...")
        synth = Path(cfg["paths"]["synthetic"])
        models = Path(cfg["paths"]["models"])
        if list(synth.glob("*_rgb.png")):
            public = Path(cfg["paths"]["public"])
            ckpt = train_segmentation(
                synth, models, epochs=args.epochs, public_root=public
            )
            logger.info("Segmentation checkpoint: %s", ckpt)
        else:
            logger.warning("No synthetic data; skipping training")

    logger.info("Pipeline complete. P0 pass=%s", p0.get("overall_pass"))
    return 0 if p0.get("overall_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
