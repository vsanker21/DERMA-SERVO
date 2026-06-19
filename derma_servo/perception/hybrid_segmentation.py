from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

from derma_servo.perception.medsam_refiner import DEFAULT_MEDSAM_BASE, refine_mask_with_medsam
from derma_servo.perception.sam2_refiner import DEFAULT_SAM2_MODEL, refine_mask_with_sam2
from derma_servo.perception.uncertainty_ensemble import ensemble_predict

logger = logging.getLogger(__name__)


def hybrid_ensemble_predict(
    checkpoint: Path,
    rgb: Image.Image,
    *,
    device: str | None = None,
    model=None,
    model_type: str | None = None,
    use_sam2: bool = True,
    sam2_model_id: str = DEFAULT_SAM2_MODEL,
    sam2_predictor=None,
    refine_backend: str = "sam2",
    medsam_checkpoint: Path | None = None,
    medsam_base_checkpoint: Path | None = None,
    medsam_predictor=None,
    n_members: int = 4,
    image_size: int | None = None,
) -> dict:
    """
    nnU-Net TTA ensemble followed by optional SAM2 or MedSAM boundary refinement.
    """
    use_refiner = use_sam2 or refine_backend == "medsam"
    backend = refine_backend if refine_backend in ("sam2", "medsam") else ("sam2" if use_sam2 else "none")

    ens = ensemble_predict(
        checkpoint,
        rgb,
        device=device,
        model_type=model_type,
        model=model,
        n_members=n_members,
        image_size=image_size,
    )
    image_size = ens["image_size"]
    mean_prob = ens["mean_prob"]
    field_mask = ens["field_mask"].astype(np.uint8)

    rgb_sized = rgb
    if rgb.size != (image_size, image_size):
        rgb_sized = rgb.convert("RGB").resize((image_size, image_size), Image.BILINEAR)

    result = {
        **ens,
        "sam2_applied": False,
        "sam2_iou": 0.0,
        "medsam_applied": False,
        "medsam_score": 0.0,
        "segmentation_backend": "nnu_only",
        "refine_backend": backend,
    }

    if not use_refiner or backend == "none":
        return result

    try:
        if backend == "medsam":
            ref_out = refine_mask_with_medsam(
                rgb_sized,
                field_mask,
                base_checkpoint=medsam_base_checkpoint or Path("models") / DEFAULT_MEDSAM_BASE,
                medsam_checkpoint=medsam_checkpoint,
                device=device,
                predictor=medsam_predictor,
            )
            refined = ref_out["mask"].astype(np.uint8)
            ref_score = float(ref_out.get("medsam_score", 0.0))
            ref_applied = bool(ref_out.get("medsam_applied"))
            seg_backend = "nnu_medsam" if ref_applied else "nnu_only"
        else:
            ref_out = refine_mask_with_sam2(
                rgb_sized,
                field_mask,
                model_id=sam2_model_id,
                device=device,
                predictor=sam2_predictor,
            )
            refined = ref_out["mask"].astype(np.uint8)
            ref_score = float(ref_out.get("sam2_iou", 0.0))
            ref_applied = bool(ref_out.get("sam2_applied"))
            seg_backend = "nnu_sam2" if ref_applied else "nnu_only"
    except Exception as exc:
        logger.warning("%s refinement skipped: %s", backend, exc)
        result["refine_error"] = str(exc)
        return result

    var_map = ens["var_map"]
    mean_prob_s = mean_prob.copy()
    if refined.any():
        mean_prob_s = np.where(refined > 0, np.maximum(mean_prob, 0.55), mean_prob)

    if refined.any():
        mean_conf = float(mean_prob_s[refined > 0].mean())
        mean_var = float(var_map[refined > 0].mean())
    else:
        mean_conf = float(mean_prob_s.mean())
        mean_var = float(var_map.mean())

    ref_boost = 0.15 * ref_score
    calibrated = float(min(1.0, ens["calibrated_confidence"] * 0.65 + mean_conf * 0.35 + ref_boost))

    result.update(
        {
            "field_mask": refined,
            "mean_prob": mean_prob_s,
            "perception_confidence": mean_conf,
            "ensemble_variance": mean_var,
            "calibrated_confidence": calibrated,
            "sam2_applied": ref_applied if backend == "sam2" else False,
            "sam2_iou": ref_score if backend == "sam2" else 0.0,
            "medsam_applied": ref_applied if backend == "medsam" else False,
            "medsam_score": ref_score if backend == "medsam" else 0.0,
            "segmentation_backend": seg_backend,
            "image_size": image_size,
        }
    )
    return result
