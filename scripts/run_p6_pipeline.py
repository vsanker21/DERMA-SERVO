#!/usr/bin/env python3
"""Phase 6: complete HAM precache, fine-tune, 500-image cohort eval, UR-ready bench."""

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
from derma_servo.integration.cohort_eval import run_isic_cohort_eval
from derma_servo.integration.full_session import run_integrated_session
from derma_servo.perception.eval_segmentation import _isic_real_mask_pairs, evaluate_real_mask_holdout
from derma_servo.perception.mask_cache import precache_missing_masks
from derma_servo.perception.segmentation_train import train_segmentation
from run_ur_connectivity_test import run_ur_connectivity_test

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P6 pipeline")
    parser.add_argument("--precache-limit", type=int, default=None, help="Max new HAM masks (default: all missing)")
    parser.add_argument("--skip-precache", action="store_true")
    parser.add_argument("--refine-epochs", type=int, default=None)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--cohort-size", type=int, default=500)
    parser.add_argument("--phantom-sample", type=int, default=10, help="Full bench+phantom on N authorized cases")
    parser.add_argument("--test-ur", action="store_true", help="Run UR connectivity test if backend=ur")
    args = parser.parse_args()

    cfg = load_config()
    p6 = cfg.get("p6", {})
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    synth = Path(cfg["paths"]["synthetic"])
    outputs = Path(cfg["paths"]["outputs"])
    p6_out = outputs / "p6"
    p6_out.mkdir(parents=True, exist_ok=True)
    train_cfg = cfg["training"]
    hw = cfg.get("hardware", {})
    tel = cfg.get("telemetry", {})
    backend = hw.get("backend", "sim")

    precache_limit = args.precache_limit if args.precache_limit is not None else p6.get("precache_remaining", 500)
    refine_epochs = args.refine_epochs if args.refine_epochs is not None else p6.get("refine_epochs", 4)
    cohort_size = args.cohort_size if args.cohort_size else p6.get("cohort_size", 500)
    phantom_sample = args.phantom_sample if args.phantom_sample is not None else p6.get("phantom_on_authorized_sample", 10)

    report: dict = {"phase": "P6", "hardware_backend": backend}

    if backend == "ur" or args.test_ur:
        logger.info("UR connectivity test (backend=%s)", backend)
        report["ur_connectivity"] = run_ur_connectivity_test()
        if backend == "ur" and not report["ur_connectivity"].get("connected"):
            logger.warning("UR not reachable — switch config hardware.backend to sim or fix network")

    if not args.skip_precache:
        logger.info("Step 1/6: Precache remaining HAM masks (limit=%s)", precache_limit)
        report["precache"] = precache_missing_masks(
            public, sources=("ham10000",), limit=precache_limit
        )
    else:
        logger.info("Step 1/6: Skipping mask precache")

    ckpt = models / "segmentation_best.pt"
    if not args.skip_train and refine_epochs > 0:
        logger.info("Step 2/6: GPU fine-tune %d epochs", refine_epochs)
        train_segmentation(
            synth,
            models,
            epochs=refine_epochs,
            batch_size=train_cfg.get("batch_size", 32),
            device=train_cfg.get("device", "auto"),
            num_workers=train_cfg.get("num_workers", 0),
            public_root=public,
            val_split=train_cfg.get("val_split", 0.15),
        )
        ckpt = models / "segmentation_best.pt"
    else:
        logger.info("Step 2/6: Skipping fine-tune")

    logger.info("Step 3/6: Full ISIC holdout evaluation")
    report["real_mask_eval"] = evaluate_real_mask_holdout(
        ckpt, public, p6_out, device=train_cfg.get("device", "auto"), max_samples=None
    )

    logger.info("Step 4/6: 500-image integrated cohort eval (perception + gate)")
    report["cohort"] = run_isic_cohort_eval(
        ckpt,
        public,
        p6_out,
        device=train_cfg.get("device", "auto"),
        confidence_threshold=cfg["safety"]["perception_confidence_threshold"],
        max_samples=cohort_size,
    )

    logger.info("Step 5/6: Bench+phantom on %d authorized cases [%s]", phantom_sample, backend)
    pairs = _isic_real_mask_pairs(public)[:cohort_size]
    cohort_rows_path = p6_out / "cohort_rows.json"
    authorized_stems = set()
    if cohort_rows_path.exists():
        with cohort_rows_path.open(encoding="utf-8") as f:
            for row in json.load(f):
                if row.get("fire_authorized"):
                    authorized_stems.add(Path(row["image"]).stem)

    phantom_runs = []
    count = 0
    for ip, mp in pairs:
        if ip.stem not in authorized_stems:
            continue
        if count >= phantom_sample:
            break
        phantom_runs.append(
            run_integrated_session(
                ip,
                ckpt,
                p6_out / "integrated",
                device=train_cfg.get("device", "auto"),
                gt_mask_path=mp,
                backend=backend,
                robot_ip=hw.get("ur_ip", "192.168.0.10"),
                nominal_standoff_mm=float(hw.get("nominal_standoff_mm", 150.0)),
                pulses_per_tile=int(tel.get("pulses_per_tile", 32)),
                patient_motion_amplitude_mm=float(tel.get("patient_motion_amplitude_mm", 0.2)),
                confidence_threshold=cfg["safety"]["perception_confidence_threshold"],
            )
        )
        count += 1
    report["phantom_sample"] = {"n_requested": phantom_sample, "n_run": len(phantom_runs), "sessions": phantom_runs}

    logger.info("Step 6/6: Write P6 report")
    report["overall_pass"] = (
        report["real_mask_eval"]["mean_dice"] >= 0.85
        and report["cohort"]["n_total"] >= cohort_size - 10
        and report["cohort"]["authorization_rate"] >= 0.5
    )

    with (p6_out / "p6_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P6 complete. dice=%.4f cohort=%d auth=%.1f%% backend=%s pass=%s",
        report["real_mask_eval"]["mean_dice"],
        report["cohort"]["n_total"],
        report["cohort"]["authorization_rate"] * 100,
        backend,
        report["overall_pass"],
    )
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
