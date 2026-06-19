from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from derma_servo.perception.field_margin import apply_conservative_field, estimate_lesion_diameter_mm
from derma_servo.perception.hybrid_segmentation import hybrid_ensemble_predict
from derma_servo.perception.metrics_boundary import (
    average_symmetric_surface_distance,
    hausdorff_distance_95,
    over_segmentation_rate,
    pixels_to_mm,
    under_segmentation_rate,
)
from derma_servo.perception.model_registry import load_model_from_checkpoint
from derma_servo.perception.medsam_refiner import DEFAULT_MEDSAM_BASE, _load_sam_predictor
from derma_servo.perception.sam2_refiner import DEFAULT_SAM2_MODEL, _load_predictor
from derma_servo.perception.segmentation_train import _dice_coefficient
from derma_servo.perception.tail_risk import calibrate_tail_threshold, passes_tail_risk_gate, tail_risk_score
from derma_servo.perception.eval_segmentation import _isic_real_mask_pairs
from derma_servo.utils.device import resolve_device

logger = logging.getLogger(__name__)


def _case_passes_gates(
    row: dict,
    *,
    confidence_threshold: float,
    variance_threshold: float,
    tail_risk_threshold: float,
) -> bool:
    if not row.get("conservative_field_ok", False):
        return False
    if float(row["perception_confidence"]) < confidence_threshold:
        return False
    if float(row.get("ensemble_variance") or 0.0) > variance_threshold:
        return False
    if float(row.get("tail_risk", 1.0)) > tail_risk_threshold:
        return False
    return True


def evaluate_hybrid_gated_holdout(
    checkpoint: Path,
    public_root: Path,
    output_dir: Path | None = None,
    device: str | None = None,
    max_samples: int | None = None,
    *,
    field_of_view_mm: float = 20.0,
    image_size_px: int = 512,
    pixels_per_mm: float | None = None,
    use_sam2: bool = True,
    sam2_model_id: str = DEFAULT_SAM2_MODEL,
    refine_backend: str = "sam2",
    medsam_checkpoint: Path | None = None,
    medsam_base_checkpoint: Path | None = None,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
    tail_risk_threshold: float | None = None,
    calibrate_tail: bool = True,
    p95_limit_mm: float = 1.0,
    under_seg_limit: float = 0.03,
    min_auth_rate: float = 0.85,
    calibration: dict | None = None,
) -> dict:
    """SAM2-refined segmentation + tail gate calibration on ISIC holdout."""
    device = resolve_device(device)
    pairs = _isic_real_mask_pairs(public_root)
    if max_samples:
        pairs = pairs[:max_samples]
    if not pairs:
        raise FileNotFoundError("No ISIC image/mask pairs found")

    model, model_type, ckpt = load_model_from_checkpoint(checkpoint, device)
    img_px = int(image_size_px or ckpt.get("image_size", 512))
    ppm = pixels_per_mm if pixels_per_mm else img_px / max(field_of_view_mm, 1e-6)

    cal = calibration or {}
    hd95_budget = float(cal.get("hd95_budget_mm", 2.0))
    reg_err = float(cal.get("registration_error_mm", 0.5))
    motion_budget = float(cal.get("motion_budget_mm", 0.2))
    adaptive_margin = bool(cal.get("adaptive_margin", True))
    min_post_diameter = float(cal.get("min_post_erosion_diameter_mm", 4.0))

    sam2_predictor = None
    medsam_predictor = None
    backend = refine_backend if refine_backend in ("sam2", "medsam") else ("sam2" if use_sam2 else "none")
    if backend == "sam2":
        try:
            sam2_predictor = _load_predictor(sam2_model_id, device)
        except Exception as exc:
            logger.warning("SAM2 unavailable (%s) — nnU-Net only", exc)
            backend = "none"
    elif backend == "medsam":
        try:
            base = medsam_base_checkpoint or Path("models") / DEFAULT_MEDSAM_BASE
            medsam_predictor = _load_sam_predictor(
                str(base),
                str(medsam_checkpoint) if medsam_checkpoint else None,
                device,
            )
        except Exception as exc:
            logger.warning("MedSAM unavailable (%s) — nnU-Net only", exc)
            backend = "none"

    per_case: list[dict] = []
    sam2_count = 0

    for img_path, mask_path in tqdm(pairs, desc="Hybrid gated eval"):
        rgb = Image.open(img_path).convert("RGB")
        gt = Image.open(mask_path).convert("L").resize((img_px, img_px))
        gt_np = (np.array(gt) > 127).astype(np.uint8)
        gt_t = torch.from_numpy(gt_np.astype(np.int64)).unsqueeze(0).to(device)

        hybrid = hybrid_ensemble_predict(
            checkpoint,
            rgb,
            device=device,
            model=model,
            model_type=model_type,
            use_sam2=backend == "sam2",
            sam2_model_id=sam2_model_id,
            sam2_predictor=sam2_predictor,
            refine_backend=backend,
            medsam_checkpoint=medsam_checkpoint,
            medsam_base_checkpoint=medsam_base_checkpoint,
            medsam_predictor=medsam_predictor,
        )
        if hybrid.get("sam2_applied") or hybrid.get("medsam_applied"):
            sam2_count += 1

        field_mask = hybrid["field_mask"].astype(np.uint8)
        conservative, margin_meta = apply_conservative_field(
            field_mask,
            field_of_view_mm=field_of_view_mm,
            image_size_px=img_px,
            pixels_per_mm=ppm,
            hd95_budget_mm=hd95_budget,
            registration_error_mm=reg_err,
            motion_budget_mm=motion_budget,
            adaptive_margin=adaptive_margin,
            min_post_erosion_diameter_mm=min_post_diameter,
        )

        lesion_d_mm = estimate_lesion_diameter_mm(field_mask, ppm)
        t_risk = tail_risk_score(
            hybrid["mean_prob"],
            hybrid["var_map"],
            lesion_d_mm,
            float(margin_meta["safety_margin_mm"]),
        )

        pred_np = field_mask.astype(np.uint8)
        pred_conservative = conservative.astype(np.uint8)
        with torch.no_grad():
            logits_proxy = torch.zeros((1, 2, img_px, img_px), device=device)
            logits_proxy[0, 1] = torch.from_numpy(pred_np.astype(np.float32)).to(device)
            dice = _dice_coefficient(logits_proxy, gt_t)

        hd95_px = hausdorff_distance_95(pred_np, gt_np)
        hd95_mm = pixels_to_mm(hd95_px, ppm)
        under = under_segmentation_rate(pred_np, gt_np)
        over = over_segmentation_rate(pred_np, gt_np)
        assd_mm = pixels_to_mm(average_symmetric_surface_distance(pred_np, gt_np), ppm)

        per_case.append(
            {
                "image": str(img_path),
                "dice": float(dice),
                "hd95_mm": float(hd95_mm) if np.isfinite(hd95_mm) else float("nan"),
                "assd_mm": float(assd_mm) if np.isfinite(assd_mm) else float("nan"),
                "under_seg": float(under),
                "over_seg": float(over),
                "tail_risk": float(t_risk),
                "perception_confidence": float(hybrid["calibrated_confidence"]),
                "ensemble_variance": float(hybrid["ensemble_variance"]),
                "conservative_field_ok": bool(pred_conservative.any()),
                "conservative_dice": float(
                    (2 * ((pred_conservative & gt_np).sum()) + 1e-6)
                    / (pred_conservative.sum() + gt_np.sum() + 1e-6)
                ),
                "sam2_applied": bool(hybrid.get("sam2_applied")),
                "segmentation_backend": hybrid.get("segmentation_backend", "nnu_only"),
                "conservative_margin_mm": float(margin_meta["safety_margin_mm"]),
            }
        )

    all_hd95 = [r["hd95_mm"] for r in per_case if np.isfinite(r["hd95_mm"])]
    calib = (
        calibrate_tail_threshold(
            per_case,
            p95_limit_mm=p95_limit_mm,
            under_seg_limit=under_seg_limit,
            min_auth_rate=min_auth_rate,
        )
        if calibrate_tail
        else None
    )
    op_thr = (
        tail_risk_threshold
        if tail_risk_threshold is not None
        else (calib["recommended_threshold"] if calib else 0.25)
    )

    authorized = [
        r
        for r in per_case
        if _case_passes_gates(
            r,
            confidence_threshold=confidence_threshold,
            variance_threshold=variance_threshold,
            tail_risk_threshold=op_thr,
        )
    ]
    auth_hd95 = [r["hd95_mm"] for r in authorized if np.isfinite(r["hd95_mm"])]

    tail_ok, tail_reasons = passes_tail_risk_gate(
        0.0,
        p95_hd95_mm=float(np.percentile(auth_hd95, 95)) if auth_hd95 else None,
        p95_limit_mm=p95_limit_mm,
        under_seg_rate=float(np.mean([r["under_seg"] for r in authorized])) if authorized else None,
        under_seg_limit=under_seg_limit,
    )

    report = {
        "n_samples": len(per_case),
        "model_type": model_type,
        "use_sam2": backend == "sam2",
        "refine_backend": backend,
        "sam2_model_id": sam2_model_id if backend == "sam2" else None,
        "medsam_checkpoint": str(medsam_checkpoint) if medsam_checkpoint else None,
        "sam2_refined_count": sam2_count,
        "sam2_refined_rate": sam2_count / max(len(per_case), 1),
        "full_cohort": {
            "mean_dice": float(np.mean([r["dice"] for r in per_case])),
            "mean_hd95_mm": float(np.nanmean(all_hd95)) if all_hd95 else None,
            "p95_hd95_mm": float(np.percentile(all_hd95, 95)) if all_hd95 else None,
            "mean_under_seg": float(np.mean([r["under_seg"] for r in per_case])),
            "mean_assd_mm": float(np.nanmean([r["assd_mm"] for r in per_case if np.isfinite(r["assd_mm"])])),
        },
        "operating_point": {
            "confidence_threshold": confidence_threshold,
            "variance_threshold": variance_threshold,
            "tail_risk_threshold": op_thr,
        },
        "authorized_subset": {
            "n_authorized": len(authorized),
            "authorization_rate": len(authorized) / max(len(per_case), 1),
            "mean_dice": float(np.mean([r["dice"] for r in authorized])) if authorized else None,
            "mean_hd95_mm": float(np.mean(auth_hd95)) if auth_hd95 else None,
            "p95_hd95_mm": float(np.percentile(auth_hd95, 95)) if auth_hd95 else None,
            "mean_under_seg": float(np.mean([r["under_seg"] for r in authorized])) if authorized else None,
            "mean_assd_mm": float(np.nanmean([r["assd_mm"] for r in authorized if np.isfinite(r["assd_mm"])]))
            if authorized
            else None,
        },
        "tail_calibration": calib,
        "tail_acceptance": tail_ok,
        "tail_reasons": tail_reasons,
        "pixels_per_mm": ppm,
        "field_of_view_mm": field_of_view_mm,
        "image_size_px": img_px,
        "checkpoint": str(checkpoint),
        "device": device,
    }

    logger.info(
        "Hybrid eval n=%d sam2=%d auth=%d (%.1f%%) auth_p95_hd95=%.2fmm tail_pass=%s",
        len(per_case),
        sam2_count,
        len(authorized),
        100 * report["authorized_subset"]["authorization_rate"],
        report["authorized_subset"]["p95_hd95_mm"] or 0.0,
        tail_ok,
    )

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "hybrid_gated_eval.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        with (output_dir / "hybrid_per_case.json").open("w", encoding="utf-8") as f:
            json.dump(per_case, f, indent=2)

    return report
