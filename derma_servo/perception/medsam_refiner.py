from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from segment_anything import SamPredictor, sam_model_registry

from derma_servo.perception.prompt_geometry import mask_bounding_box, mask_centroid
from derma_servo.utils.device import resolve_device

logger = logging.getLogger(__name__)

DEFAULT_MEDSAM_BASE = "sam_vit_b_01ec64.pth"


@lru_cache(maxsize=2)
def _load_sam_predictor(checkpoint_path: str, medsam_ckpt: str | None, device: str):
    if medsam_ckpt and Path(medsam_ckpt).exists():
        ckpt = torch.load(medsam_ckpt, map_location="cpu", weights_only=False)
        sam = sam_model_registry["vit_b"](checkpoint=None)
        sam.load_state_dict(ckpt["sam_state_dict"])
    else:
        sam = sam_model_registry["vit_b"](checkpoint=checkpoint_path)
    sam.to(device)
    sam.eval()
    return SamPredictor(sam)


def refine_mask_with_medsam(
    rgb: Image.Image,
    prompt_mask: np.ndarray,
    *,
    base_checkpoint: Path,
    medsam_checkpoint: Path | None = None,
    device: str | None = None,
    pad_px: int = 12,
    predictor=None,
) -> dict:
    """Refine nnU-Net mask using fine-tuned (or base) MedSAM box + point prompts."""
    device = resolve_device(device)
    prompt_mask = (prompt_mask > 0).astype(np.uint8)
    h, w = prompt_mask.shape[:2]

    rgb_np = np.array(rgb.convert("RGB"))
    if rgb_np.shape[0] != h or rgb_np.shape[1] != w:
        rgb_np = np.array(rgb.convert("RGB").resize((w, h), Image.BILINEAR))

    box = mask_bounding_box(prompt_mask, pad_px=pad_px)
    if box is None:
        return {
            "mask": prompt_mask,
            "medsam_applied": False,
            "medsam_score": 0.0,
            "reason": "empty_prompt",
        }

    if predictor is None:
        medsam_path = str(medsam_checkpoint) if medsam_checkpoint else None
        predictor = _load_sam_predictor(str(base_checkpoint), medsam_path, device)

    centroid = mask_centroid(prompt_mask)
    point_coords = np.array([[centroid[0], centroid[1]]], dtype=np.float32)
    point_labels = np.array([1], dtype=np.int32)

    predictor.set_image(rgb_np)
    masks, scores, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        box=box,
        multimask_output=True,
    )

    best_idx = int(np.argmax(scores))
    refined = masks[best_idx].astype(np.uint8)
    med_score = float(scores[best_idx])

    overlap = float((refined & prompt_mask).sum() / max(prompt_mask.sum(), 1))
    if overlap < 0.15:
        refined = prompt_mask
        med_score = overlap
        reason = "low_overlap_fallback"
    else:
        reason = "medsam_refined"

    return {
        "mask": refined,
        "medsam_applied": reason == "medsam_refined",
        "medsam_score": med_score,
        "prompt_overlap": overlap,
        "reason": reason,
    }
