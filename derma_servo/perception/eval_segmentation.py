from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from derma_servo.perception.metrics_boundary import (
    average_symmetric_surface_distance,
    hausdorff_distance_95,
    over_segmentation_rate,
    pixels_to_mm,
    under_segmentation_rate,
)
from derma_servo.perception.depth_estimation import rgbd_tensor_from_rgb
from derma_servo.perception.model_registry import load_model_from_checkpoint, model_image_size, model_in_channels
from derma_servo.perception.segmentation_train import _dice_coefficient
from derma_servo.perception.tail_risk import passes_tail_risk_gate
from derma_servo.utils.device import resolve_device

logger = logging.getLogger(__name__)


def _isic_real_mask_pairs(public_root: Path) -> list[tuple[Path, Path]]:
    img_dir = public_root / "isic" / "images"
    mask_dir = public_root / "isic" / "masks"
    if not mask_dir.exists():
        return []
    pairs: list[tuple[Path, Path]] = []
    for mask_path in sorted(mask_dir.glob("*_segmentation.png")):
        stem = mask_path.stem.replace("_segmentation", "")
        img_path = img_dir / f"{stem}.jpg"
        if img_path.exists():
            pairs.append((img_path, mask_path))
    return pairs


def _load_eval_model(checkpoint: Path, device: str):
    model, model_type, ckpt = load_model_from_checkpoint(checkpoint, device)
    return model, model_type, ckpt


def evaluate_real_mask_holdout(
    checkpoint: Path,
    public_root: Path,
    output_dir: Path | None = None,
    device: str | None = None,
    max_samples: int | None = None,
    field_of_view_mm: float = 20.0,
    image_size_px: int = 256,
    pixels_per_mm: float | None = None,
) -> dict:
    """Dice/IoU/HD95/ASSD/under-segmentation on ISIC real-mask holdout."""
    device = resolve_device(device)
    pairs = _isic_real_mask_pairs(public_root)
    if max_samples:
        pairs = pairs[:max_samples]
    if not pairs:
        raise FileNotFoundError("No ISIC image/mask pairs found under data/public/isic/")

    model, model_type, ckpt = _load_eval_model(checkpoint, device)
    img_px = int(image_size_px or ckpt.get("image_size", 256))
    in_ch = int(ckpt.get("in_channels", 3))
    ppm = pixels_per_mm if pixels_per_mm else img_px / max(field_of_view_mm, 1e-6)

    tf = transforms.Compose([transforms.Resize((img_px, img_px)), transforms.ToTensor()])
    dices, ious = [], []
    hd95_px, assd_px = [], []
    under_seg, over_seg = [], []

    with torch.no_grad():
        for img_path, mask_path in tqdm(pairs, desc="Real-mask eval"):
            rgb = Image.open(img_path).convert("RGB")
            gt = Image.open(mask_path).convert("L").resize((img_px, img_px))
            gt_np = (np.array(gt) > 127).astype(np.uint8)
            gt_t = torch.from_numpy(gt_np.astype(np.int64)).unsqueeze(0).to(device)
            if in_ch == 4:
                arr = rgbd_tensor_from_rgb(rgb, None, img_px)
                x = torch.from_numpy(arr).unsqueeze(0).to(device)
            else:
                x = tf(rgb).unsqueeze(0).to(device)
            logits = model(x)
            dices.append(_dice_coefficient(logits, gt_t))
            pred_np = (logits.argmax(dim=1)[0].cpu().numpy() == 1).astype(np.uint8)

            inter = (pred_np & gt_np).sum()
            union = pred_np.sum() + gt_np.sum() - inter
            ious.append(float((inter + 1e-6) / (union + 1e-6)))

            hd95_px.append(hausdorff_distance_95(pred_np, gt_np))
            assd_px.append(average_symmetric_surface_distance(pred_np, gt_np))
            under_seg.append(under_segmentation_rate(pred_np, gt_np))
            over_seg.append(over_segmentation_rate(pred_np, gt_np))

    hd95_mm = [pixels_to_mm(v, ppm) for v in hd95_px]
    assd_mm = [pixels_to_mm(v, ppm) for v in assd_px]

    report = {
        "n_samples": len(pairs),
        "model_type": model_type,
        "mean_dice": float(np.mean(dices)),
        "std_dice": float(np.std(dices)),
        "mean_iou": float(np.mean(ious)),
        "mean_hd95_px": float(np.nanmean([v for v in hd95_px if np.isfinite(v)])),
        "mean_hd95_mm": float(np.nanmean([v for v in hd95_mm if np.isfinite(v)])),
        "p95_hd95_mm": float(np.nanpercentile([v for v in hd95_mm if np.isfinite(v)], 95))
        if hd95_mm
        else None,
        "mean_assd_px": float(np.nanmean([v for v in assd_px if np.isfinite(v)])),
        "mean_assd_mm": float(np.nanmean([v for v in assd_mm if np.isfinite(v)])),
        "mean_under_segmentation_rate": float(np.mean(under_seg)),
        "mean_over_segmentation_rate": float(np.mean(over_seg)),
        "pixels_per_mm": ppm,
        "field_of_view_mm": field_of_view_mm,
        "image_size_px": img_px,
        "tail_acceptance": passes_tail_risk_gate(
            0.0,
            p95_hd95_mm=float(np.nanpercentile([v for v in hd95_mm if np.isfinite(v)], 95)) if hd95_mm else None,
            under_seg_rate=float(np.mean(under_seg)),
        )[0],
        "checkpoint": str(checkpoint),
        "device": device,
    }
    logger.info(
        "Holdout n=%d dice=%.4f hd95=%.2fmm assd=%.2fmm under_seg=%.3f",
        report["n_samples"],
        report["mean_dice"],
        report["mean_hd95_mm"],
        report["mean_assd_mm"],
        report["mean_under_segmentation_rate"],
    )

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "real_mask_eval.json").open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return report
