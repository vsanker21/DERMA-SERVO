#!/usr/bin/env python3
"""
Phase 16: Failure-aware deferral gate.

Trains a logistic regression on runtime features to predict boundary failure,
sweeps failure_risk threshold (with P15 clinical gates fixed), and updates
operating mode targeting authorized mean Dice >= 0.95.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.clinical.failure_deferral_analysis import (
    cross_validated_failure_risks,
    sweep_failure_aware_deferral,
)
from derma_servo.clinical.failure_gate import (
    annotate_per_case_with_failure_risk,
    annotate_with_oof_risks,
    load_failure_gate,
    train_failure_gate,
)
from derma_servo.clinical.operating_mode import build_failure_aware_operating_mode, write_clinical_mode
from derma_servo.config import load_config
from derma_servo.integration.cohort_analysis import analyze_cohort_rows
from derma_servo.integration.cohort_eval import run_isic_cohort_eval
from derma_servo.perception.calibration_utils import planner_calibration_from_config
from derma_servo.perception.gated_boundary_eval import evaluate_hybrid_gated_holdout
from derma_servo.perception.medsam_refiner import DEFAULT_MEDSAM_BASE
from derma_servo.readiness.report import build_readiness_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P16 failure-aware deferral pipeline")
    parser.add_argument("--skip-eval", action="store_true", help="Reuse P15 hybrid_per_case.json")
    parser.add_argument("--cohort-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config()
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    outputs = Path(cfg["paths"]["outputs"])
    p15 = cfg.get("p15", {})
    p16 = cfg.get("p16", {})
    p12 = cfg.get("p12", {})
    train_cfg = cfg["training"]
    p15_out = outputs / "p15"
    p16_out = outputs / "p16"
    p16_out.mkdir(parents=True, exist_ok=True)

    expert_nnu = models / "segmentation_expert_best.pt"
    expert_medsam = models / "medsam_expert_best.pt"
    sam_base = models / p15.get("sam_base_checkpoint", DEFAULT_MEDSAM_BASE)
    failure_gate_path = models / p16.get("failure_gate_model", "failure_gate.pkl")

    if not expert_nnu.exists() or not expert_medsam.exists():
        raise FileNotFoundError("Expert checkpoints missing; run P15 first")

    planner_cal = planner_calibration_from_config(cfg)
    cal_file = Path(cfg["calibration"]["file"])
    if cal_file.exists():
        with cal_file.open(encoding="utf-8") as f:
            cal_merged = json.load(f)
        planner_cal["pixels_per_mm"] = cal_merged.get("pixels_per_mm", planner_cal.get("pixels_per_mm"))
        reg = float(cal_merged.get("registration_error_mm", 0.5))
        planner_cal["registration_error_mm"] = reg if reg <= 5.0 else 0.5

    img_px = int(p12.get("image_size_px", 512))
    ppm = float(planner_cal.get("pixels_per_mm") or (img_px / 20.0))
    cohort_size = args.cohort_size if args.cohort_size is not None else int(p16.get("cohort_size", 500))
    conf_t = float(p16.get("confidence_threshold", p15.get("confidence_threshold", 0.85)))
    var_t = float(p16.get("variance_threshold", p15.get("variance_threshold", 0.02)))
    tail_t = float(p16.get("tail_risk_threshold", 0.05))

    report: dict = {"phase": "P16", "rationale": p16.get("rationale", {})}

    per_case_path = p15_out / "hybrid_per_case.json"
    if args.skip_eval and per_case_path.exists():
        logger.info("Step 1/5: Reusing P15 hybrid_per_case.json")
        with per_case_path.open(encoding="utf-8") as f:
            per_case = json.load(f)
        with (p15_out / "hybrid_gated_eval.json").open(encoding="utf-8") as f:
            hybrid = json.load(f)
    else:
        logger.info("Step 1/5: Gated hybrid eval (expert stack, n=%d)", cohort_size)
        hybrid = evaluate_hybrid_gated_holdout(
            expert_nnu,
            public,
            p15_out,
            device=train_cfg.get("device", "auto"),
            max_samples=cohort_size,
            field_of_view_mm=float(planner_cal.get("field_of_view_mm", 20.0)),
            image_size_px=img_px,
            pixels_per_mm=ppm,
            refine_backend="medsam",
            medsam_checkpoint=expert_medsam,
            medsam_base_checkpoint=sam_base,
            confidence_threshold=conf_t,
            variance_threshold=var_t,
            calibrate_tail=False,
            tail_risk_threshold=tail_t,
            calibration=planner_cal,
        )
        with per_case_path.open(encoding="utf-8") as f:
            per_case = json.load(f)

    report["hybrid_eval"] = hybrid

    logger.info("Step 2/5: Cross-validated failure risks for unbiased sweep")
    cv_folds = int(p16.get("cv_folds", 5))
    oof_prob = cross_validated_failure_risks(per_case, cv_folds=cv_folds)
    per_case_oof = annotate_with_oof_risks(per_case, oof_prob)
    with (p16_out / "hybrid_per_case_oof.json").open("w", encoding="utf-8") as f:
        json.dump(per_case_oof, f, indent=2)

    logger.info("Step 3/5: Train final failure gate -> %s", failure_gate_path)
    gate_train = train_failure_gate(per_case, failure_gate_path, cv_folds=cv_folds)
    report["failure_gate_training"] = gate_train
    gate_bundle = load_failure_gate(failure_gate_path)
    per_case_deploy = annotate_per_case_with_failure_risk(per_case, gate_bundle)
    with (p16_out / "hybrid_per_case_deploy.json").open("w", encoding="utf-8") as f:
        json.dump(per_case_deploy, f, indent=2)

    failure_grid = p16.get("failure_grid")
    if failure_grid is not None:
        failure_grid = [float(x) for x in failure_grid]
    else:
        failure_grid = [round(t, 2) for t in __import__("numpy").linspace(0.35, 0.55, 21)]

    logger.info("Step 4/5: Failure-aware deferral sweep (target mean Dice >= %.2f)", float(p16.get("target_mean_dice", 0.95)))
    deferral_oof = sweep_failure_aware_deferral(
        per_case_oof,
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=tail_t,
        failure_grid=failure_grid,
        target_mean_dice=float(p16.get("target_mean_dice", 0.95)),
        target_auth_min=float(p16.get("target_auth_min", 0.60)),
        p95_limit_mm=float(p16.get("p95_hd95_limit_mm", 1.0)),
        under_seg_limit=float(p16.get("under_seg_limit", 0.03)),
    )
    deferral = sweep_failure_aware_deferral(
        per_case_deploy,
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=tail_t,
        failure_grid=failure_grid,
        target_mean_dice=float(p16.get("target_mean_dice", 0.95)),
        target_auth_min=float(p16.get("target_auth_min", 0.60)),
        p95_limit_mm=float(p16.get("p95_hd95_limit_mm", 1.0)),
        under_seg_limit=float(p16.get("under_seg_limit", 0.03)),
    )
    with (p16_out / "failure_deferral_sweep_oof.json").open("w", encoding="utf-8") as f:
        json.dump(deferral_oof, f, indent=2)
    with (p16_out / "failure_deferral_sweep.json").open("w", encoding="utf-8") as f:
        json.dump(deferral, f, indent=2)
    report["failure_deferral_oof"] = deferral_oof
    report["failure_deferral"] = deferral

    clinical_failure = float(deferral["recommended"]["failure_risk_threshold"])
    hybrid["operating_point"]["failure_risk_threshold"] = clinical_failure
    auth_subset = deferral["recommended"]

    logger.info("Step 5/5: Clinical operating mode + cohort authorization")
    mode = build_failure_aware_operating_mode(
        deferral,
        hybrid,
        tail_risk_threshold=tail_t,
        refine_backend="medsam",
        failure_gate_model=str(failure_gate_path),
    )
    mode_path = write_clinical_mode(mode, p16_out, p16_out / "clinical_config_patch.json")

    cohort_dir = p16_out / "cohort"
    report["cohort"] = run_isic_cohort_eval(
        expert_nnu,
        public,
        cohort_dir,
        device=train_cfg.get("device", "auto"),
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=tail_t,
        failure_risk_threshold=clinical_failure,
        failure_gate_bundle=gate_bundle,
        max_samples=cohort_size,
        calibration=planner_cal,
        use_ensemble=True,
        use_sam2=False,
        refine_backend="medsam",
        medsam_checkpoint=expert_medsam,
        medsam_base_checkpoint=sam_base,
    )
    report["blocked_analysis"] = analyze_cohort_rows(
        cohort_dir / "cohort_rows.json",
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=tail_t,
        failure_risk_threshold=clinical_failure,
    )
    report["clinical_operating_mode"] = mode.to_dict()
    report["readiness"] = build_readiness_report(outputs, models)

    report["acceptance"] = {
        "clinical_tail_threshold": tail_t,
        "clinical_failure_threshold": clinical_failure,
        "authorized_mean_dice": auth_subset.get("mean_dice"),
        "authorized_p95_hd95_mm": auth_subset.get("p95_hd95_mm"),
        "authorized_under_seg": auth_subset.get("mean_under_seg"),
        "authorization_rate": auth_subset.get("authorization_rate"),
        "meets_mean_dice": auth_subset.get("meets_mean_dice"),
        "meets_p95": auth_subset.get("meets_p95"),
        "meets_under_seg": auth_subset.get("meets_under_seg"),
        "failure_gate_cv_auc": gate_train.get("cv_auc"),
        "selection_note": deferral.get("selection_note"),
    }
    report["overall_pass"] = bool(
        auth_subset.get("meets_mean_dice")
        and auth_subset.get("meets_p95")
        and auth_subset.get("meets_under_seg")
    )

    with (p16_out / "p16_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P16 complete. failure_thr=%.2f auth=%.1f%% auth_mean_dice=%.3f auth_p95=%.2fmm pass=%s",
        clinical_failure,
        100 * (auth_subset.get("authorization_rate") or 0),
        auth_subset.get("mean_dice") or 0.0,
        auth_subset.get("p95_hd95_mm") or 0.0,
        report["overall_pass"],
    )
    sys.exit(0 if report["overall_pass"] else 1)


if __name__ == "__main__":
    main()
