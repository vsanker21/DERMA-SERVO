#!/usr/bin/env python3
"""Phase 7: deploy export, cohort analysis, readiness rollup, operator workflow."""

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
from derma_servo.integration.cohort_analysis import analyze_cohort_rows
from derma_servo.integration.full_session import run_integrated_session
from derma_servo.perception.eval_segmentation import _isic_real_mask_pairs
from derma_servo.perception.export_model import export_torchscript, verify_export
from derma_servo.readiness.report import build_readiness_report
from derma_servo.synthetic.rgbd_generator import generate_rgbd_bundle
from run_p0_acceptance import run_p0_acceptance

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P7 pipeline")
    parser.add_argument("--operator-demos", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config()
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    synth = Path(cfg["paths"]["synthetic"])
    outputs = Path(cfg["paths"]["outputs"])
    p7_out = outputs / "p7"
    p7_out.mkdir(parents=True, exist_ok=True)
    hw = cfg.get("hardware", {})
    tel = cfg.get("telemetry", {})
    ckpt = models / "segmentation_best.pt"

    report: dict = {"phase": "P7"}

    logger.info("Step 1/6: Expand synthetic data (256 Fitzpatrick-diverse samples)")
    generate_rgbd_bundle(synth, n_samples=256, seed=99)
    report["synthetic_samples"] = len(list(synth.glob("*_rgb.png")))

    logger.info("Step 2/6: Export TorchScript deployment model")
    export_path = models / "segmentation_deploy.pt"
    export_torchscript(ckpt, export_path, device="cpu")
    report["export"] = verify_export(export_path, ckpt, device="cpu")

    logger.info("Step 3/6: Stratified cohort analysis (P6 data)")
    cohort_rows = outputs / "p6" / "cohort_rows.json"
    report["cohort_analysis"] = analyze_cohort_rows(
        cohort_rows,
        confidence_threshold=cfg["safety"]["perception_confidence_threshold"],
    )
    with (p7_out / "cohort_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(report["cohort_analysis"], f, indent=2)

    logger.info("Step 4/6: Operator workflow demos (%d cases)", args.operator_demos)
    pairs = _isic_real_mask_pairs(public)[: args.operator_demos]
    operator_runs = []
    for ip, mp in pairs:
        operator_runs.append(
            run_integrated_session(
                ip,
                ckpt,
                p7_out / "operator",
                device=cfg["training"].get("device", "auto"),
                gt_mask_path=mp,
                backend=hw.get("backend", "sim"),
                robot_ip=hw.get("ur_ip", "192.168.0.10"),
                nominal_standoff_mm=float(hw.get("nominal_standoff_mm", 150.0)),
                pulses_per_tile=int(tel.get("pulses_per_tile", 32)),
                execute_bench=True,
                execute_phantom=False,
            )
        )
    report["operator_demos"] = operator_runs

    logger.info("Step 5/6: P0 regression")
    report["p0"] = run_p0_acceptance()

    logger.info("Step 6/6: Pre-clinical readiness rollup")
    report["readiness"] = build_readiness_report(outputs, models)
    with (p7_out / "readiness_report.json").open("w", encoding="utf-8") as f:
        json.dump(report["readiness"], f, indent=2)

    report["overall_pass"] = (
        report["export"]["verify_pass"]
        and report["readiness"]["preclinical_ready"]
        and report["p0"].get("overall_pass", False)
    )

    with (p7_out / "p7_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P7 complete. preclinical_ready=%s export_ok=%s",
        report["readiness"]["preclinical_ready"],
        report["export"]["verify_pass"],
    )
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
