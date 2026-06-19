from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from tqdm import tqdm

from derma_servo.integration.perception_plan import _load_model, infer_treatment_plan
from derma_servo.perception.eval_segmentation import _isic_real_mask_pairs
from derma_servo.utils.device import resolve_device

logger = logging.getLogger(__name__)


def _summary_from_plan(plan: dict) -> dict:
    return {
        "image": plan["image"],
        "perception_confidence": float(plan["perception_confidence"]),
        "ensemble_variance": float(plan.get("ensemble_variance") or 0.0),
        "tail_risk": float(plan.get("tail_risk") or 0.0),
        "failure_risk": float(plan.get("failure_risk") or 0.0),
        "conservative_margin_mm": float(plan.get("conservative_margin_mm") or 0.0),
        "adaptive_margin_applied": bool(plan.get("adaptive_margin_applied", False)),
        "lesion_diameter_mm": float(plan["lesion_diameter_mm"])
        if plan.get("lesion_diameter_mm") is not None
        else None,
        "gt_dice": float(plan["gt_dice"]) if plan["gt_dice"] is not None else None,
        "n_active_tiles": int(plan["n_active_tiles"]),
        "field_coverage_pct": float(plan["field_coverage_pct"]),
        "fire_authorized": bool(plan["fire_authorized"]),
        "block_reasons": plan.get("block_reasons") or [],
        "mean_pulse_energy_j": float(plan["mean_pulse_energy_j"]),
    }


def run_isic_cohort_eval(
    checkpoint: Path,
    public_root: Path,
    output_dir: Path,
    device: str | None = None,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
    tail_risk_threshold: float = 0.35,
    failure_risk_threshold: float = 1.0,
    failure_gate_bundle: dict | None = None,
    max_samples: int | None = None,
    calibration: dict | None = None,
    use_ensemble: bool = True,
    use_sam2: bool = False,
    sam2_model_id: str | None = None,
    refine_backend: str | None = None,
    medsam_checkpoint: Path | None = None,
    medsam_base_checkpoint: Path | None = None,
) -> dict:
    """Perception + conservative margin + ensemble gate on ISIC real-mask cohort."""
    device = resolve_device(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = _isic_real_mask_pairs(public_root)
    if max_samples:
        pairs = pairs[:max_samples]
    if not pairs:
        raise FileNotFoundError("No ISIC image/mask pairs found")

    model, model_type = _load_model(checkpoint, device)
    rows: list[dict] = []

    for img_path, mask_path in tqdm(pairs, desc="Cohort eval"):
        plan = infer_treatment_plan(
            img_path,
            checkpoint,
            device=device,
            gt_mask_path=mask_path,
            confidence_threshold=confidence_threshold,
            variance_threshold=variance_threshold,
            tail_risk_threshold=tail_risk_threshold,
            failure_risk_threshold=failure_risk_threshold,
            failure_gate_bundle=failure_gate_bundle,
            model=model,
            model_type=model_type,
            calibration=calibration,
            use_ensemble=use_ensemble,
            use_sam2=use_sam2,
            sam2_model_id=sam2_model_id,
            refine_backend=refine_backend,
            medsam_checkpoint=medsam_checkpoint,
            medsam_base_checkpoint=medsam_base_checkpoint,
        )
        rows.append(_summary_from_plan(plan))

    authorized = [r for r in rows if r["fire_authorized"]]
    blocked = [r for r in rows if not r["fire_authorized"]]
    gt_dices = [r["gt_dice"] for r in rows if r["gt_dice"] is not None]

    report = {
        "n_total": len(rows),
        "n_authorized": len(authorized),
        "n_blocked": len(blocked),
        "authorization_rate": len(authorized) / max(len(rows), 1),
        "mean_gt_dice": float(np.mean(gt_dices)) if gt_dices else None,
        "std_gt_dice": float(np.std(gt_dices)) if gt_dices else None,
        "mean_confidence": float(np.mean([r["perception_confidence"] for r in rows])),
        "mean_variance": float(np.mean([r["ensemble_variance"] or 0.0 for r in rows])),
        "mean_conservative_margin_mm": float(np.mean([r["conservative_margin_mm"] or 0.0 for r in rows])),
        "mean_confidence_authorized": float(np.mean([r["perception_confidence"] for r in authorized]))
        if authorized
        else None,
        "checkpoint": str(checkpoint),
        "device": device,
        "use_ensemble_gate": use_ensemble,
        "use_sam2": use_sam2,
        "tail_risk_threshold": tail_risk_threshold,
        "failure_risk_threshold": failure_risk_threshold,
        "failure_gate_enabled": failure_gate_bundle is not None,
        "variance_threshold": variance_threshold,
    }

    with (output_dir / "cohort_rows.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    with (output_dir / "cohort_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(
        "Cohort n=%d authorized=%d (%.1f%%) mean_dice=%.3f",
        report["n_total"],
        report["n_authorized"],
        100 * report["authorization_rate"],
        report["mean_gt_dice"] or 0.0,
    )
    return report
