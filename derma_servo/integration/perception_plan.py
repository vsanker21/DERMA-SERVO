from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from derma_servo.control.firing_gate import FiringAuthorizationGate, FiringConditions
from derma_servo.perception.camera_calibration import load_calibration
from derma_servo.perception.field_margin import apply_conservative_field, estimate_lesion_diameter_mm
from derma_servo.perception.model_registry import load_model_from_checkpoint, model_image_size
from derma_servo.perception.tail_risk import tail_risk_score
from derma_servo.perception.no_fire_landmarks import rasterize_no_fire_mask
from derma_servo.perception.uncertainty_ensemble import ensemble_predict
from derma_servo.sim.dosimetry import DosimetryParams, command_energy_for_target_fluence
from derma_servo.sim.mesh_utils import generate_curved_surface
from derma_servo.sim.planner import plan_tiles_on_surface
from derma_servo.utils.device import resolve_device

logger = logging.getLogger(__name__)


def _load_model(checkpoint: Path, device: str):
    model, model_type, _ = load_model_from_checkpoint(checkpoint, device)
    return model, model_type


def infer_treatment_plan(
    image_path: Path,
    checkpoint: Path,
    device: str | None = None,
    gt_mask_path: Path | None = None,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
    tail_risk_threshold: float = 0.35,
    failure_risk_threshold: float = 1.0,
    failure_gate_bundle: dict | None = None,
    model=None,
    model_type: str | None = None,
    calibration: dict | None = None,
    use_ensemble: bool = True,
    use_sam2: bool = False,
    sam2_model_id: str | None = None,
    refine_backend: str | None = None,
    medsam_checkpoint: Path | None = None,
    medsam_base_checkpoint: Path | None = None,
) -> dict:
    """Perception → conservative field → ensemble gate → tile plan."""
    device = resolve_device(device)
    cfg_dos = DosimetryParams()
    cal = calibration or {}
    if not cal.get("pixels_per_mm"):
        cfg_stub = cal.get("_config", {})
        if cfg_stub:
            cal_obj = load_calibration(cfg_stub)
            cal = {**cal_obj.to_planner_dict(), **cal}

    fov_mm = float(cal.get("field_of_view_mm", 20.0))
    img_px = int(cal.get("image_size_px", model_image_size(checkpoint)))
    hd95_budget = float(cal.get("hd95_budget_mm", 2.0))
    reg_err = float(cal.get("registration_error_mm", 0.5))
    motion_budget = float(cal.get("motion_budget_mm", 0.2))
    ppm = cal.get("pixels_per_mm")
    adaptive_margin = bool(cal.get("adaptive_margin", False))
    min_post_diameter = float(cal.get("min_post_erosion_diameter_mm", 4.0))

    rgb = Image.open(image_path).convert("RGB")

    if model is None:
        model, model_type = _load_model(checkpoint, device)
    elif model_type is None:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        model_type = ckpt.get("model_type", "deeplab")

    sam2_applied = False
    medsam_applied = False
    backend = refine_backend or ("sam2" if use_sam2 else "none")
    if use_ensemble and backend in ("sam2", "medsam"):
        from derma_servo.perception.hybrid_segmentation import hybrid_ensemble_predict
        from derma_servo.perception.sam2_refiner import DEFAULT_SAM2_MODEL

        ens = hybrid_ensemble_predict(
            checkpoint,
            rgb,
            device=device,
            model_type=model_type,
            model=model,
            use_sam2=backend == "sam2",
            sam2_model_id=sam2_model_id or DEFAULT_SAM2_MODEL,
            refine_backend=backend,
            medsam_checkpoint=medsam_checkpoint,
            medsam_base_checkpoint=medsam_base_checkpoint,
        )
        field_mask = ens["field_mask"]
        perception_confidence = ens["calibrated_confidence"]
        ensemble_variance = ens["ensemble_variance"]
        mean_prob = ens["mean_prob"]
        var_map = ens["var_map"]
        sam2_applied = bool(ens.get("sam2_applied"))
        medsam_applied = bool(ens.get("medsam_applied"))
    elif use_ensemble:
        ens = ensemble_predict(
            checkpoint,
            rgb,
            device=device,
            model_type=model_type,
            model=model,
        )
        field_mask = ens["field_mask"]
        perception_confidence = ens["calibrated_confidence"]
        ensemble_variance = ens["ensemble_variance"]
        mean_prob = ens["mean_prob"]
        var_map = ens["var_map"]
    else:
        tf = transforms.Compose([transforms.Resize((img_px, img_px)), transforms.ToTensor()])
        tensor = tf(rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        mean_prob = probs[1]
        field_mask = (mean_prob > 0.5).astype(np.uint8)
        perception_confidence = float(mean_prob[field_mask > 0].mean()) if field_mask.any() else float(mean_prob.mean())
        ensemble_variance = 0.0
        var_map = np.zeros_like(mean_prob)

    ppm_val = float(ppm) if ppm else (img_px / max(fov_mm, 1e-6))

    conservative, margin_meta = apply_conservative_field(
        field_mask,
        field_of_view_mm=fov_mm,
        image_size_px=img_px,
        pixels_per_mm=ppm_val,
        hd95_budget_mm=hd95_budget,
        registration_error_mm=reg_err,
        motion_budget_mm=motion_budget,
        adaptive_margin=adaptive_margin,
        min_post_erosion_diameter_mm=min_post_diameter,
    )

    lesion_d_mm = estimate_lesion_diameter_mm(field_mask, ppm_val)
    t_risk = tail_risk_score(
        mean_prob,
        var_map,
        lesion_d_mm,
        float(margin_meta["safety_margin_mm"]),
    )

    no_fire = rasterize_no_fire_mask(img_px, img_px)
    safe_field = conservative & (no_fire == 0)

    f_risk = 0.0
    if failure_gate_bundle is not None:
        from derma_servo.clinical.failure_gate import predict_failure_risk

        f_risk = predict_failure_risk(
            {
                "perception_confidence": perception_confidence,
                "ensemble_variance": ensemble_variance,
                "tail_risk": t_risk,
                "conservative_margin_mm": margin_meta["safety_margin_mm"],
                "conservative_field_ok": bool(safe_field.any()),
            },
            failure_gate_bundle,
        )

    gt_dice = None
    if gt_mask_path and gt_mask_path.exists():
        gt = Image.open(gt_mask_path).convert("L").resize((img_px, img_px))
        gt_np = (np.array(gt) > 127).astype(np.int64)
        pred_np = safe_field.astype(bool)
        gt_bool = gt_np.astype(bool)
        inter = (pred_np & gt_bool).sum()
        gt_dice = float((2 * inter + 1e-6) / (pred_np.sum() + gt_bool.sum() + 1e-6))

    x, y, z, kappa = generate_curved_surface()
    plan = plan_tiles_on_surface(x, y, z, kappa, nominal_standoff_mm=cfg_dos.nominal_standoff_mm)
    field_fraction = float(safe_field.mean())
    n_active = max(1, int(len(plan.tiles) * field_fraction)) if safe_field.any() else 0
    active_tiles = plan.tiles[:n_active] if n_active else []

    gate = FiringAuthorizationGate(
        confidence_threshold,
        variance_threshold,
        tail_risk_threshold,
        failure_risk_threshold,
    )
    conditions = FiringConditions(
        surgeon_deadman=True,
        plan_approved=True,
        standoff_in_tol=True,
        incidence_in_tol=True,
        inside_treatment_field=safe_field.any(),
        outside_no_fire_geofence=True,
        perception_confidence=perception_confidence,
        perception_variance=ensemble_variance,
        tail_risk=t_risk,
        failure_risk=f_risk,
        tail_risk_threshold=tail_risk_threshold,
        failure_risk_threshold=failure_risk_threshold,
    )
    fire_ok = gate.evaluate(conditions)
    block_reasons = []
    if not safe_field.any():
        block_reasons.append("empty_conservative_field")
    if perception_confidence < confidence_threshold:
        block_reasons.append("low_confidence")
    if ensemble_variance > variance_threshold:
        block_reasons.append("high_variance")
    if t_risk > tail_risk_threshold:
        block_reasons.append("tail_risk")
    if f_risk > failure_risk_threshold:
        block_reasons.append("failure_risk")

    energies = [
        command_energy_for_target_fluence(plan.target_fluence_j_mm2, t.standoff_delta_mm, t.incidence_deg, cfg_dos)
        for t in active_tiles
    ]

    return {
        "image": str(image_path),
        "checkpoint": str(checkpoint),
        "field_coverage_pct": field_fraction * 100,
        "perception_confidence": perception_confidence,
        "ensemble_variance": ensemble_variance,
        "tail_risk": t_risk,
        "failure_risk": f_risk,
        "conservative_margin_mm": margin_meta["safety_margin_mm"],
        "adaptive_margin_applied": margin_meta.get("adaptive_applied", False),
        "lesion_diameter_mm": margin_meta.get("lesion_diameter_mm"),
        "sam2_applied": sam2_applied,
        "medsam_applied": medsam_applied,
        "gt_dice": gt_dice,
        "n_active_tiles": len(active_tiles),
        "mean_pulse_energy_j": float(np.mean(energies)) if energies else 0.0,
        "fire_authorized": fire_ok,
        "block_reasons": block_reasons if not fire_ok else [],
        "device": device,
        "plan": plan,
        "active_tiles": active_tiles,
        "safe_field": safe_field,
    }
