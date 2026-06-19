#!/usr/bin/env python3
"""Phase 2 pipeline: expand synthetic → train on public → demo → motion stress."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from derma_servo.config import load_config
from derma_servo.perception.segmentation_train import train_segmentation
from derma_servo.synthetic.rgbd_generator import generate_rgbd_bundle
from run_motion_stress_test import run_motion_stress_test
from run_p0_acceptance import run_p0_acceptance
from run_perception_demo import run_demo

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P2 pipeline")
    parser.add_argument("--synthetic-count", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    synth = Path(cfg["paths"]["synthetic"])
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    outputs = Path(cfg["paths"]["outputs"])

    logger.info("Step 1/5: Generate %d synthetic samples", args.synthetic_count)
    generate_rgbd_bundle(synth, n_samples=args.synthetic_count, seed=42)

    logger.info("Step 2/5: P0 acceptance (regression)")
    p0 = run_p0_acceptance()
    if not p0.get("overall_pass"):
        logger.error("P0 regression failed")
        return 1

    if not args.skip_train:
        logger.info("Step 3/5: Train segmentation (synthetic + ISIC/HAM)")
        train_segmentation(
            synth,
            models,
            epochs=args.epochs,
            batch_size=cfg["training"].get("batch_size", 32),
            device=cfg["training"].get("device", "auto"),
            num_workers=cfg["training"].get("num_workers", 0),
            public_root=public,
        )

    logger.info("Step 4/5: Perception → plan demo")
    ckpt = models / "segmentation_best.pt"
    if not ckpt.exists():
        ckpt = models / "segmentation_combined.pt"
    isic = sorted((public / "isic" / "images").glob("*.jpg"))
    if isic and ckpt.exists():
        run_demo(isic[0], ckpt, outputs / "p2_demo")
    else:
        logger.warning("Skipping demo (no checkpoint or images)")

    logger.info("Step 5/5: Motion stress test")
    motion = run_motion_stress_test()

    ok = motion.get("pass_zero_fire_under_stress", False)
    logger.info("P2 complete. Motion stress pass=%s", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
