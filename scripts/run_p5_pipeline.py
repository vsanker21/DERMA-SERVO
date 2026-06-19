#!/usr/bin/env python3
"""Phase 5: precache masks, GPU refine, full eval, integrated perception→phantom sessions."""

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
from derma_servo.integration.full_session import run_integrated_session
from derma_servo.perception.eval_segmentation import evaluate_real_mask_holdout
from derma_servo.perception.mask_cache import precache_missing_masks
from derma_servo.perception.segmentation_train import train_segmentation
from run_p0_acceptance import run_p0_acceptance

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P5 pipeline")
    parser.add_argument("--precache-limit", type=int, default=400)
    parser.add_argument("--skip-precache", action="store_true")
    parser.add_argument("--refine-epochs", type=int, default=3)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--n-sessions", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config()
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    synth = Path(cfg["paths"]["synthetic"])
    outputs = Path(cfg["paths"]["outputs"])
    p5_out = outputs / "p5"
    p5_out.mkdir(parents=True, exist_ok=True)
    train_cfg = cfg["training"]
    hw = cfg.get("hardware", {})
    tel = cfg.get("telemetry", {})

    report: dict = {"phase": "P5"}

    if not args.skip_precache:
        logger.info("Step 1/5: Precache up to %d more HAM masks", args.precache_limit)
        report["precache"] = precache_missing_masks(
            public, sources=("ham10000",), limit=args.precache_limit
        )
    else:
        logger.info("Step 1/5: Skipping mask precache")

    ckpt = models / "segmentation_best.pt"
    if not args.skip_train and args.refine_epochs > 0:
        logger.info("Step 2/5: GPU fine-tune %d epochs (cached masks)", args.refine_epochs)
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
        ckpt = models / "segmentation_best.pt"
    else:
        logger.info("Step 2/5: Skipping fine-tune")

    logger.info("Step 3/5: Full ISIC real-mask evaluation (500)")
    report["real_mask_eval"] = evaluate_real_mask_holdout(
        ckpt,
        public,
        p5_out,
        device=train_cfg.get("device", "auto"),
        max_samples=None,
    )

    logger.info("Step 4/5: Integrated perception→bench→phantom sessions")
    mask_dir = public / "isic" / "masks"
    img_dir = public / "isic" / "images"
    pairs = []
    for mp in sorted(mask_dir.glob("*_segmentation.png")):
        stem = mp.stem.replace("_segmentation", "")
        ip = img_dir / f"{stem}.jpg"
        if ip.exists():
            pairs.append((ip, mp))
    pairs = pairs[: args.n_sessions]

    sessions = []
    for ip, mp in pairs:
        sessions.append(
            run_integrated_session(
                ip,
                ckpt,
                p5_out / "integrated",
                device=train_cfg.get("device", "auto"),
                gt_mask_path=mp,
                backend=hw.get("backend", "sim"),
                robot_ip=hw.get("ur_ip", "192.168.0.10"),
                nominal_standoff_mm=float(hw.get("nominal_standoff_mm", 150.0)),
                pulses_per_tile=int(tel.get("pulses_per_tile", 32)),
                patient_motion_amplitude_mm=float(tel.get("patient_motion_amplitude_mm", 0.2)),
                confidence_threshold=cfg["safety"]["perception_confidence_threshold"],
            )
        )
    executed = [s for s in sessions if s["status"] == "executed"]
    blocked = [s for s in sessions if s["status"] == "blocked"]
    report["integrated_sessions"] = {
        "n_total": len(sessions),
        "n_executed": len(executed),
        "n_blocked": len(blocked),
        "mean_gt_dice": float(
            sum(s["gt_dice"] for s in sessions if s.get("gt_dice") is not None)
            / max(1, sum(1 for s in sessions if s.get("gt_dice") is not None))
        ),
        "sessions": sessions,
    }

    logger.info("Step 5/5: P0 regression")
    report["p0"] = run_p0_acceptance()

    cv_ok = all(
        s.get("phantom_qa", {}).get("pass_fluence_cv", False) for s in executed
    )
    report["overall_pass"] = (
        report["real_mask_eval"]["mean_dice"] >= 0.85
        and report["p0"].get("overall_pass", False)
        and len(executed) >= max(1, args.n_sessions - 2)
        and (not executed or cv_ok)
    )

    with (p5_out / "p5_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P5 complete. dice=%.4f executed=%d/%d overall_pass=%s",
        report["real_mask_eval"]["mean_dice"],
        len(executed),
        len(sessions),
        report["overall_pass"],
    )
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
