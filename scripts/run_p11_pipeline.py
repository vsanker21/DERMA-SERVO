#!/usr/bin/env python3
"""Phase 11: end-to-end phantom delivery campaign — perception → fluence → boundary QA."""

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
from derma_servo.integration.phantom_campaign import run_phantom_campaign
from derma_servo.perception.calibration_utils import planner_calibration_from_config
from derma_servo.perception.model_paths import resolve_active_checkpoint
from derma_servo.readiness.report import build_readiness_report
from run_p0_acceptance import run_p0_acceptance
from run_ur_connectivity_test import run_ur_connectivity_test

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P11 phantom delivery campaign")
    parser.add_argument("--max-sessions", type=int, default=None)
    parser.add_argument("--test-ur", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    outputs = Path(cfg["paths"]["outputs"])
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    p11_out = outputs / "p11"
    p11_out.mkdir(parents=True, exist_ok=True)

    unc = cfg.get("uncertainty", {})
    hw = cfg.get("hardware", {})
    tel = cfg.get("telemetry", {})
    p11 = cfg.get("p11", {})
    backend = hw.get("backend", "sim")
    ckpt = resolve_active_checkpoint(models)
    planner_cal = planner_calibration_from_config(cfg)
    max_sessions = args.max_sessions if args.max_sessions is not None else p11.get("phantom_campaign_size", 15)

    report: dict = {"phase": "P11", "hardware_backend": backend, "checkpoint": str(ckpt)}

    if backend == "ur" or args.test_ur:
        logger.info("Step 1/4: UR preflight (same perception gate on hardware)")
        report["ur_connectivity"] = run_ur_connectivity_test()

    cohort_rows = outputs / "p10" / "cohort_rows.json"
    if not cohort_rows.exists():
        cohort_rows = outputs / "p8" / "cohort_rows.json"

    logger.info("Step 2/4: Phantom campaign (%d authorized sessions)", max_sessions)
    report["phantom_campaign"] = run_phantom_campaign(
        ckpt,
        public,
        p11_out / "campaign",
        cohort_rows_path=cohort_rows if cohort_rows.exists() else None,
        device=cfg["training"].get("device", "auto"),
        backend=backend,
        robot_ip=hw.get("ur_ip", "192.168.0.10"),
        nominal_standoff_mm=float(hw.get("nominal_standoff_mm", 150.0)),
        pulses_per_tile=int(tel.get("pulses_per_tile", 32)),
        patient_motion_amplitude_mm=float(tel.get("patient_motion_amplitude_mm", 0.2)),
        confidence_threshold=float(unc.get("confidence_threshold", 0.85)),
        variance_threshold=float(unc.get("variance_threshold", 0.02)),
        calibration=planner_cal,
        use_ensemble=bool(unc.get("use_ensemble_gate", True)),
        max_sessions=max_sessions,
        boundary_hd95_max_mm=float(p11.get("boundary_hd95_max_mm", 3.0)),
    )

    logger.info("Step 3/4: P0 regression")
    report["p0"] = run_p0_acceptance()

    logger.info("Step 4/4: Readiness rollup")
    report["readiness"] = build_readiness_report(outputs, models)
    with (p11_out / "readiness_report.json").open("w", encoding="utf-8") as f:
        json.dump(report["readiness"], f, indent=2)
    with (outputs / "readiness_report.json").open("w", encoding="utf-8") as f:
        json.dump(report["readiness"], f, indent=2)

    pc = report["phantom_campaign"]
    report["acceptance"] = {
        "n_executed": pc["n_executed"],
        "boundary_pass_rate": pc["boundary_pass_rate"],
        "mean_boundary_hd95_mm": pc["mean_boundary_hd95_mm"],
        "mean_fluence_cv_pct": pc["mean_fluence_cv_pct"],
        "p0_pass": report["p0"].get("overall_pass", False),
    }
    report["overall_pass"] = (
        pc["n_executed"] >= max(1, max_sessions // 2)
        and pc["boundary_pass_rate"] >= float(p11.get("min_boundary_pass_rate", 0.8))
        and (pc["mean_fluence_cv_pct"] or 999) <= float(cfg["p0_acceptance"]["fluence_cv_max_pct"])
        and report["p0"].get("overall_pass", False)
    )

    with (p11_out / "p11_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P11 complete. executed=%d boundary_pass=%.1f%% mean_hd95=%.2fmm pass=%s",
        pc["n_executed"],
        100 * pc["boundary_pass_rate"],
        pc["mean_boundary_hd95_mm"] or 0.0,
        report["overall_pass"],
    )
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
