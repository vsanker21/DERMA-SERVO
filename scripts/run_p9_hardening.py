#!/usr/bin/env python3
"""Phase 9: software hardening — deploy export, blocked analysis, readiness, calibration."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.config import load_config
from derma_servo.integration.cohort_analysis import analyze_cohort_rows, gate_threshold_sensitivity
from derma_servo.perception.camera_calibration import (
    calibration_summary,
    load_calibration,
    write_calibration_template,
)
from derma_servo.perception.export_model import export_torchscript, verify_export
from derma_servo.readiness.report import build_readiness_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P9 software hardening")
    parser.add_argument("--skip-export", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    models = Path(cfg["paths"]["models"])
    outputs = Path(cfg["paths"]["outputs"])
    p9_out = outputs / "p9"
    p9_out.mkdir(parents=True, exist_ok=True)
    unc = cfg.get("uncertainty", {})

    nnu_ckpt = models / "segmentation_nnu_best.pt"
    deeplab_ckpt = models / "segmentation_best.pt"
    ckpt = nnu_ckpt if nnu_ckpt.exists() else deeplab_ckpt
    deploy_name = "segmentation_nnu_deploy.pt" if nnu_ckpt.exists() else "segmentation_deploy.pt"
    deploy_path = models / deploy_name

    report: dict = {"phase": "P9"}

    if not args.skip_export and ckpt.exists():
        logger.info("Step 1/5: Export TorchScript (%s)", ckpt.name)
        report["export"] = verify_export(
            export_torchscript(ckpt, deploy_path, device="cpu"),
            ckpt,
            device="cpu",
        )
    else:
        logger.info("Step 1/5: Skipping export")
        report["export"] = {"skipped": True, "deploy_path": str(deploy_path)}

    cal_file = Path(cfg.get("calibration", {}).get("file", "data/calibration/camera_calibration.json"))
    if not cal_file.exists():
        logger.info("Step 2/5: Write camera calibration template")
        write_calibration_template(cal_file)
    cal = load_calibration(cfg, cal_file if cal_file.exists() else None)
    report["calibration"] = calibration_summary(cal)
    with (p9_out / "calibration_summary.json").open("w", encoding="utf-8") as f:
        json.dump(report["calibration"], f, indent=2)

    cohort_rows = outputs / "p8" / "cohort_rows.json"
    if cohort_rows.exists():
        logger.info("Step 3/5: Blocked-case analysis (500 cohort)")
        blocked = analyze_cohort_rows(
            cohort_rows,
            confidence_threshold=float(unc.get("confidence_threshold", 0.85)),
            variance_threshold=float(unc.get("variance_threshold", 0.02)),
        )
        blocked["gate_sensitivity"] = gate_threshold_sensitivity(cohort_rows)
        report["blocked_analysis"] = blocked
        with (p9_out / "blocked_analysis.json").open("w", encoding="utf-8") as f:
            json.dump(blocked, f, indent=2)
    else:
        logger.warning("Step 3/5: No P8 cohort_rows.json — run P8 first")

    logger.info("Step 4/5: Readiness rollup (P0–P8 + P9)")
    report["readiness"] = build_readiness_report(outputs, models)
    with (p9_out / "readiness_report.json").open("w", encoding="utf-8") as f:
        json.dump(report["readiness"], f, indent=2)
    with (outputs / "readiness_report.json").open("w", encoding="utf-8") as f:
        json.dump(report["readiness"], f, indent=2)

    logger.info("Step 5/5: Acceptance")
    ba = report.get("blocked_analysis", {})
    bb = ba.get("blocked_breakdown", {})
    rec = ba.get("gate_sensitivity", {}).get("recommended_operating_point")
    report["acceptance"] = {
        "export_verify_pass": report.get("export", {}).get("verify_pass", False),
        "preclinical_ready": report["readiness"]["preclinical_ready"],
        "blocked_total": ba.get("n_blocked"),
        "blocked_high_variance": bb.get("high_variance", 0) + bb.get("both_conf_and_variance", 0),
        "blocked_low_confidence": bb.get("low_confidence", 0) + bb.get("both_conf_and_variance", 0),
        "blocked_empty_field": bb.get("empty_conservative_field", 0),
        "recommended_gate": rec,
        "calibration_source": report["calibration"]["source"],
    }
    report["overall_pass"] = (
        report["acceptance"]["export_verify_pass"]
        and report["readiness"]["preclinical_ready"]
    )

    with (p9_out / "p9_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P9 complete. preclinical_ready=%s export=%s blocked=%s (var=%d conf=%d empty=%d)",
        report["readiness"]["preclinical_ready"],
        report.get("export", {}).get("verify_pass"),
        ba.get("n_blocked"),
        report["acceptance"]["blocked_high_variance"],
        report["acceptance"]["blocked_low_confidence"],
        report["acceptance"]["blocked_empty_field"],
    )
    if rec:
        logger.info(
            "Recommended gate: conf>=%.2f var<=%.3f (auth=%.1f%%)",
            rec["confidence_threshold"],
            rec["variance_threshold"],
            100 * rec["authorization_rate"],
        )
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
