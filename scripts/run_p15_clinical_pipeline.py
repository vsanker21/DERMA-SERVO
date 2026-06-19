#!/usr/bin/env python3
"""
Phase 15: Clinical precision — expert ISIC training, tighter deferral, operating mode.

Scientific rationale:
1. Expert masks: ISIC 2018 clinician segmentations replace GrabCut pseudo-labels to
   eliminate weak-supervision under-segmentation bias in training.
2. Tighter deferral: Selective prediction at tail_risk 0.05–0.12 targets 75–80%
   authorization to bound p95 HD95 on treated cases (risk-coverage tradeoff).
3. Clinical operating mode: Mandatory multi-gate AND deferral; performance claims
   are conditional on the authorized subset only.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.clinical.deferral_analysis import save_deferral_report, sweep_clinical_deferral
from derma_servo.clinical.operating_mode import build_clinical_operating_mode, write_clinical_mode
from derma_servo.config import load_config
from derma_servo.integration.cohort_analysis import analyze_cohort_rows
from derma_servo.integration.cohort_eval import run_isic_cohort_eval
from derma_servo.perception.calibration_utils import planner_calibration_from_config
from derma_servo.perception.gated_boundary_eval import evaluate_hybrid_gated_holdout
from derma_servo.perception.medsam_refiner import DEFAULT_MEDSAM_BASE
from derma_servo.perception.medsam_train import train_medsam_derm
from derma_servo.perception.model_paths import resolve_active_checkpoint
from derma_servo.perception.train_expert import finetune_precision_expert_isic
from derma_servo.readiness.report import build_readiness_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P15 clinical precision pipeline")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--cohort-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config()
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    synth = Path(cfg["paths"]["synthetic"])
    outputs = Path(cfg["paths"]["outputs"])
    p15 = cfg.get("p15", {})
    p12 = cfg.get("p12", {})
    train_cfg = cfg["training"]
    p15_out = outputs / "p15"
    p15_out.mkdir(parents=True, exist_ok=True)

    base_nnu = models / "segmentation_precision_best.pt"
    if not base_nnu.exists():
        base_nnu = resolve_active_checkpoint(models)
    expert_nnu = models / "segmentation_expert_best.pt"
    expert_medsam = models / "medsam_expert_best.pt"
    sam_base = models / p15.get("sam_base_checkpoint", DEFAULT_MEDSAM_BASE)

    report: dict = {"phase": "P15", "rationale": p15.get("rationale", {})}

    if not args.skip_train:
        logger.info("Step 1/5: Fine-tune nnU-Net on expert ISIC masks (+ synthetic GT)")
        report["expert_nnu"] = str(
            finetune_precision_expert_isic(
                synth,
                public,
                models,
                init_checkpoint=base_nnu,
                epochs=int(p15.get("nnu_epochs", 4)),
                batch_size=int(p15.get("nnu_batch_size", 8)),
                device=train_cfg.get("device", "auto"),
                image_size=int(p12.get("image_size_px", 512)),
            )
        )

        logger.info("Step 2/5: Fine-tune MedSAM on expert ISIC masks only")
        report["expert_medsam"] = str(
            train_medsam_derm(
                synth,
                public,
                models,
                base_checkpoint=sam_base,
                epochs=int(p15.get("medsam_epochs", 3)),
                batch_size=int(p15.get("medsam_batch_size", 2)),
                device=train_cfg.get("device", "auto"),
                img_size=int(p15.get("medsam_img_size", 1024)),
                train_image_encoder=False,
                max_train_samples=None,
                expert_isic_only=True,
                init_checkpoint=models / "medsam_derm_best.pt",
                output_name="medsam_expert_best.pt",
            )
        )
    else:
        logger.info("Steps 1–2/5: Skipping expert training")
        if not expert_nnu.exists() or not expert_medsam.exists():
            raise FileNotFoundError("Expert checkpoints missing; run without --skip-train")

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
    cohort_size = args.cohort_size if args.cohort_size is not None else int(p15.get("cohort_size", 500))
    conf_t = float(p15.get("confidence_threshold", 0.85))
    var_t = float(p15.get("variance_threshold", 0.02))

    logger.info("Step 3/5: Gated hybrid eval (expert-trained stack, n=%d)", cohort_size)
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
        tail_risk_threshold=float(p15.get("initial_tail_threshold", 0.12)),
        calibration=planner_cal,
    )
    report["hybrid_eval"] = hybrid

    per_case_path = p15_out / "hybrid_per_case.json"
    with per_case_path.open(encoding="utf-8") as f:
        per_case = json.load(f)

    logger.info("Step 4/5: Clinical deferral sweep (tail 0.05–0.12, auth 75–80%%)")
    deferral = sweep_clinical_deferral(
        per_case,
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        target_auth_min=float(p15.get("target_auth_min", 0.75)),
        target_auth_max=float(p15.get("target_auth_max", 0.80)),
        p95_limit_mm=float(p15.get("p95_hd95_limit_mm", 1.0)),
        under_seg_limit=float(p15.get("under_seg_limit", 0.03)),
    )
    save_deferral_report(deferral, p15_out / "deferral_sweep.json")
    report["deferral"] = deferral

    clinical_tail = float(deferral["recommended"]["tail_risk_threshold"])
    hybrid["operating_point"]["tail_risk_threshold"] = clinical_tail
    auth_subset = deferral["recommended"]
    auth_subset["authorization_rate"] = auth_subset["n"] / max(len(per_case), 1)

    logger.info("Step 5/5: Clinical operating mode + cohort authorization")
    mode = build_clinical_operating_mode(deferral, hybrid, refine_backend="medsam")
    mode_path = write_clinical_mode(mode, p15_out, p15_out / "clinical_config_patch.json")

    cohort_dir = p15_out / "cohort"
    report["cohort"] = run_isic_cohort_eval(
        expert_nnu,
        public,
        cohort_dir,
        device=train_cfg.get("device", "auto"),
        confidence_threshold=conf_t,
        variance_threshold=var_t,
        tail_risk_threshold=clinical_tail,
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
        tail_risk_threshold=clinical_tail,
    )
    report["clinical_operating_mode"] = mode.to_dict()
    report["readiness"] = build_readiness_report(outputs, models)

    report["acceptance"] = {
        "clinical_tail_threshold": clinical_tail,
        "authorized_p95_hd95_mm": auth_subset.get("p95_hd95_mm"),
        "authorized_p99_hd95_mm": auth_subset.get("p99_hd95_mm"),
        "authorized_under_seg": auth_subset.get("mean_under_seg"),
        "authorization_rate": auth_subset.get("authorization_rate"),
        "meets_p95": auth_subset.get("meets_p95"),
        "meets_under_seg": auth_subset.get("meets_under_seg"),
        "training_mask_policy": "expert_isic_only",
    }
    report["overall_pass"] = bool(
        auth_subset.get("meets_p95")
        and auth_subset.get("meets_under_seg")
        and auth_subset.get("authorization_rate", 0) >= float(p15.get("target_auth_min", 0.75))
    )

    with (p15_out / "p15_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "P15 complete. clinical_tail=%.3f auth=%.1f%% auth_p95=%.2fmm pass=%s",
        clinical_tail,
        100 * (auth_subset.get("authorization_rate") or 0),
        auth_subset.get("p95_hd95_mm") or 0.0,
        report["overall_pass"],
    )
    sys.exit(0 if report["overall_pass"] else 1)


if __name__ == "__main__":
    main()
