#!/usr/bin/env python3
"""Phase 4: mask precache, real-mask eval, closed-loop demo, QA, regression."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from derma_servo.config import load_config
from derma_servo.perception.eval_segmentation import evaluate_real_mask_holdout
from derma_servo.perception.mask_cache import precache_missing_masks
from derma_servo.perception.segmentation_train import train_segmentation
from derma_servo.telemetry.session_qa import qa_latest_session
from run_closed_loop_demo import run_closed_loop_batch
from run_motion_stress_test import run_motion_stress_test
from run_p0_acceptance import run_p0_acceptance

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P4 pipeline")
    parser.add_argument("--precache-limit", type=int, default=100)
    parser.add_argument("--skip-precache", action="store_true")
    parser.add_argument("--refine-epochs", type=int, default=0, help="Optional GPU fine-tune after precache")
    parser.add_argument("--eval-samples", type=int, default=100)
    args = parser.parse_args()

    cfg = load_config()
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    synth = Path(cfg["paths"]["synthetic"])
    outputs = Path(cfg["paths"]["outputs"])
    p4_out = outputs / "p4"
    p4_out.mkdir(parents=True, exist_ok=True)
    train_cfg = cfg["training"]

    report: dict = {"phase": "P4"}

    if not args.skip_precache:
        logger.info("Step 1/6: Precache HAM GrabCut masks (limit=%d)", args.precache_limit)
        report["precache"] = precache_missing_masks(public, sources=("ham10000",), limit=args.precache_limit)
    else:
        logger.info("Step 1/6: Skipping mask precache")

    ckpt = models / "segmentation_best.pt"
    if args.refine_epochs > 0:
        logger.info("Step 2/6: Fine-tune %d epochs with cached masks", args.refine_epochs)
        train_segmentation(
            synth,
            models,
            epochs=args.refine_epochs,
            batch_size=train_cfg.get("batch_size", 32),
            device=train_cfg.get("device", "auto"),
            num_workers=train_cfg.get("num_workers", 0),
            public_root=public,
            val_split=train_cfg.get("val_split", 0.15),
        )
    else:
        logger.info("Step 2/6: Skipping fine-tune (using existing checkpoint)")

    logger.info("Step 3/6: Real-mask holdout evaluation")
    report["real_mask_eval"] = evaluate_real_mask_holdout(
        ckpt,
        public,
        p4_out,
        device=train_cfg.get("device", "auto"),
        max_samples=args.eval_samples,
    )

    logger.info("Step 4/6: Closed-loop perception→plan demos")
    report["closed_loop"] = run_closed_loop_batch(
        ckpt,
        outputs / "p4_closed_loop",
        public,
        n_images=5,
        device=train_cfg.get("device", "auto"),
    )

    logger.info("Step 5/6: P0 + motion regression")
    report["p0"] = run_p0_acceptance()
    report["motion_stress"] = run_motion_stress_test()

    logger.info("Step 6/6: Phantom telemetry QA")
    capture_dir = outputs / "phantom_capture"
    report["phantom_qa"] = qa_latest_session(
        capture_dir,
        fluence_cv_max_pct=cfg["p0_acceptance"]["fluence_cv_max_pct"],
    )

    cl = report["closed_loop"]
    n_auth = sum(1 for r in cl["results"] if r["fire_authorized"])
    report["closed_loop_pass"] = cl.get("mean_confidence", 0) >= cfg["safety"]["perception_confidence_threshold"]
    report["overall_pass"] = (
        report["p0"].get("overall_pass", False)
        and report["motion_stress"].get("pass_zero_fire_under_stress", False)
        and report["phantom_qa"].get("pass_fluence_cv", False)
        and report["closed_loop_pass"]
        and n_auth >= max(1, cl["n_demos"] - 1)
    )

    with (p4_out / "p4_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P4 complete. real_mask_dice=%.4f overall_pass=%s",
        report["real_mask_eval"]["mean_dice"],
        report["overall_pass"],
    )
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
