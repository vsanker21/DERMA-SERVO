from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


def _load_json(path: Path) -> dict | None:
    if path.exists():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    return None


def build_readiness_report(outputs_root: Path, models_root: Path) -> dict:
    """Roll up P0–P8 metrics into a single pre-clinical readiness snapshot."""
    outputs_root = Path(outputs_root)
    p0 = _load_json(outputs_root / "p0_acceptance" / "p0_acceptance_report.json")
    p4 = _load_json(outputs_root / "p4" / "p4_report.json")
    p6 = _load_json(outputs_root / "p6" / "p6_report.json")
    p8 = _load_json(outputs_root / "p8" / "p8_report.json")
    p10 = _load_json(outputs_root / "p10" / "p10_report.json")
    p11 = _load_json(outputs_root / "p11" / "p11_report.json")
    p15 = _load_json(outputs_root / "p15" / "p15_report.json")
    p16 = _load_json(outputs_root / "p16" / "p16_report.json")
    p17 = _load_json(outputs_root / "p17" / "p17_report.json")
    clinical = _load_json(outputs_root / "p16" / "clinical_operating_mode.json")
    if not clinical:
        clinical = _load_json(outputs_root / "p15" / "clinical_operating_mode.json")
    motion = _load_json(outputs_root / "p2_motion" / "motion_stress_report.json")
    p1 = _load_json(outputs_root / "p1_bench" / "summary_sim.json")
    cohort_p6 = _load_json(outputs_root / "p6" / "cohort_eval.json")
    cohort_p8 = _load_json(outputs_root / "p8" / "cohort_report.json")
    cohort_p10 = _load_json(outputs_root / "p10" / "cohort_report.json")
    blocked = _load_json(outputs_root / "p10" / "blocked_analysis.json")
    if not blocked:
        blocked = _load_json(outputs_root / "p9" / "blocked_analysis.json")
    cal = _load_json(outputs_root / "p9" / "calibration_summary.json")

    deeplab_ckpt = models_root / "segmentation_best.pt"
    nnu_ckpt = models_root / "segmentation_nnu_best.pt"
    deeplab_ts = models_root / "segmentation_deploy.pt"
    nnu_ts = models_root / "segmentation_nnu_deploy.pt"

    boundary = (p15 or p10 or p8 or {}).get("hybrid_eval", {}).get("full_cohort") or (p10 or p8 or {}).get("boundary_eval", {}) or {}
    auth_subset = (p15 or {}).get("acceptance") or (p15 or {}).get("hybrid_eval", {}).get("authorized_subset") or {}
    active_ckpt = models_root / "segmentation_expert_best.pt"
    if not active_ckpt.exists():
        active_ckpt = models_root / "segmentation_precision_best.pt"
    if not active_ckpt.exists():
        active_ckpt = nnu_ckpt if nnu_ckpt.exists() else deeplab_ckpt
    active_ts = nnu_ts if nnu_ts.exists() else deeplab_ts
    active_cohort = cohort_p10 or cohort_p8 or cohort_p6
    margin_compare = p10.get("margin_compare", {}) if p10 else {}

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project": "DERMA-SERVO",
        "phase": "preclinical_readiness",
        "active_model": "nnu_net" if nnu_ckpt.exists() else "deeplab",
        "perception": {
            "holdout_dice_500": boundary.get("mean_dice") or (p6.get("real_mask_eval", {}).get("mean_dice") if p6 else None),
            "holdout_iou_500": boundary.get("mean_iou") or (p6.get("real_mask_eval", {}).get("mean_iou") if p6 else None),
            "mean_hd95_mm": boundary.get("mean_hd95_mm"),
            "p95_hd95_mm": boundary.get("p95_hd95_mm"),
            "mean_assd_mm": boundary.get("mean_assd_mm"),
            "mean_under_segmentation_rate": boundary.get("mean_under_segmentation_rate"),
            "cohort_authorization_rate": active_cohort.get("authorization_rate") if active_cohort else None,
            "conservative_margin_mm": 2.7,
            "adaptive_margin_enabled": p10.get("acceptance", {}).get("adaptive_margin_enabled") if p10 else None,
            "fixed_auth_rate": margin_compare.get("fixed_margin", {}).get("authorization_rate") if margin_compare else None,
            "adaptive_auth_rate": margin_compare.get("adaptive_margin", {}).get("authorization_rate") if margin_compare else None,
            "checkpoint_exists": active_ckpt.exists(),
            "nnu_checkpoint_exists": nnu_ckpt.exists(),
            "torchscript_exists": active_ts.exists(),
            "nnu_torchscript_exists": nnu_ts.exists(),
        },
        "gate": {
            "use_ensemble_gate": (cohort_p10 or cohort_p8 or {}).get("use_ensemble_gate"),
            "variance_threshold": (cohort_p10 or cohort_p8 or {}).get("variance_threshold"),
            "blocked_breakdown": blocked.get("blocked_breakdown") if blocked else None,
            "recommended_operating_point": blocked.get("gate_sensitivity", {}).get("recommended_operating_point")
            if blocked
            else None,
        },
        "calibration": cal,
        "safety": {
            "p0_pass": p0.get("overall_pass") if p0 else None,
            "motion_stress_pass": motion.get("pass_zero_fire_under_stress") if motion else None,
            "p1_bench_pass": p1.get("pass_zero_fire_under_stress") if p1 else None,
            "fire_during_high_motion": motion.get("fire_during_high_motion") if motion else None,
        },
        "dosimetry_phantom": {
            "p6_phantom_sample_pass": all(
                s.get("phantom_qa", {}).get("pass_fluence_cv", False)
                for s in p6.get("phantom_sample", {}).get("sessions", [])
            )
            if p6
            else None,
            "p8_phantom_boundary_pass": p8.get("phantom_boundary", {}).get("pass_boundary_3mm") if p8 else None,
            "p11_phantom_campaign_pass": p11.get("overall_pass") if p11 else None,
            "p11_mean_boundary_hd95_mm": p11.get("phantom_campaign", {}).get("mean_boundary_hd95_mm")
            if p11
            else None,
            "p11_boundary_pass_rate": p11.get("phantom_campaign", {}).get("boundary_pass_rate") if p11 else None,
        },
        "data_assets": {
            "isic_real_masks": 500,
            "ham_cached_masks": 1000,
            "ham_images": 1000,
        },
        "hardware": {
            "backend_configured": p17.get("hardware_backend") if p17 else (p8.get("hardware_backend") if p8 else (p6.get("hardware_backend") if p6 else "sim")),
            "p17_pass": p17.get("overall_pass") if p17 else None,
            "p17_calibration_source": (p17.get("calibration") or {}).get("source") if p17 else None,
            "ur_ready": True,
        },
        "phase_pass_history": {
            "p4": p4.get("overall_pass") if p4 else None,
            "p6": p6.get("overall_pass") if p6 else None,
            "p8": p8.get("overall_pass") if p8 else None,
            "p10": p10.get("overall_pass") if p10 else None,
            "p11": p11.get("overall_pass") if p11 else None,
            "p15_clinical": p15.get("overall_pass") if p15 else None,
            "p16_failure_gate": p16.get("overall_pass") if p16 else None,
            "p17_hardware_bench": p17.get("overall_pass") if p17 else None,
        },
        "clinical_operating_mode": clinical,
        "authorized_subset": auth_subset,
    }

    checks = [
        report["perception"]["holdout_dice_500"] is not None
        and report["perception"]["holdout_dice_500"] >= 0.85,
        report["perception"].get("mean_hd95_mm") is not None
        and report["perception"]["mean_hd95_mm"] <= 2.0,
        report["safety"]["p0_pass"] is True,
        report["safety"]["motion_stress_pass"] is True,
        report["perception"]["cohort_authorization_rate"] is not None
        and report["perception"]["cohort_authorization_rate"] >= 0.85,
        report["phase_pass_history"].get("p8") is True
        or report["phase_pass_history"].get("p10") is True,
        report["perception"]["nnu_torchscript_exists"] or report["perception"]["torchscript_exists"],
    ]
    if p11:
        checks.append(p11.get("overall_pass") is True)
    report["preclinical_ready"] = all(checks)
    return report
