#!/usr/bin/env python3
"""Closed-loop demo: image → segmentation + confidence → plan → dosimetry → firing gate."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.config import load_config
from derma_servo.control.firing_gate import FiringAuthorizationGate, FiringConditions
from derma_servo.perception.no_fire_landmarks import rasterize_no_fire_mask
from derma_servo.perception.segmentation_train import _dice_coefficient, load_segmentation_model
from derma_servo.sim.dosimetry import DosimetryParams, command_energy_for_target_fluence
from derma_servo.sim.mesh_utils import generate_curved_surface
from derma_servo.sim.planner import plan_tiles_on_surface
from derma_servo.utils.device import resolve_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_closed_loop(
    image_path: Path,
    checkpoint: Path,
    out_dir: Path,
    device: str | None = None,
    gt_mask_path: Path | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device)
    cfg_dos = DosimetryParams()

    rgb = Image.open(image_path).convert("RGB")
    tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
    tensor = tf(rgb).unsqueeze(0).to(device)

    model = load_segmentation_model(checkpoint, device=device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        prob_lesion = probs[1]
        field_mask = (prob_lesion > 0.5).astype(np.uint8)

    # Field-mean lesion probability as perception confidence (aligns with firing gate)
    if field_mask.any():
        perception_confidence = float(prob_lesion[field_mask > 0].mean())
    else:
        perception_confidence = float(prob_lesion.mean())

    no_fire = rasterize_no_fire_mask(256, 256)
    safe_field = field_mask & (no_fire == 0)

    gt_dice = None
    if gt_mask_path and gt_mask_path.exists():
        gt = Image.open(gt_mask_path).convert("L").resize((256, 256))
        gt_t = torch.from_numpy((np.array(gt) > 127).astype(np.int64)).unsqueeze(0).to(device)
        gt_dice = _dice_coefficient(logits, gt_t)

    x, y, z, kappa = generate_curved_surface()
    plan = plan_tiles_on_surface(x, y, z, kappa, nominal_standoff_mm=cfg_dos.nominal_standoff_mm)
    field_fraction = float(safe_field.mean())
    n_active_tiles = max(1, int(len(plan.tiles) * field_fraction))
    active_tiles = plan.tiles[:n_active_tiles]

    energies = [
        command_energy_for_target_fluence(
            plan.target_fluence_j_mm2,
            t.standoff_delta_mm,
            t.incidence_deg,
            cfg_dos,
        )
        for t in active_tiles
    ]

    gate = FiringAuthorizationGate()
    fire_ok = gate.evaluate(
        FiringConditions(
            surgeon_deadman=True,
            plan_approved=True,
            standoff_in_tol=True,
            incidence_in_tol=True,
            inside_treatment_field=True,
            outside_no_fire_geofence=True,
            perception_confidence=perception_confidence,
        )
    )

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].imshow(rgb.resize((256, 256)))
    axes[0, 0].set_title("Input")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(safe_field, cmap="Greens")
    axes[0, 1].set_title(f"Field (conf={perception_confidence:.2f})")
    axes[0, 1].axis("off")
    axes[1, 0].plot([t.center_xy[0] for t in active_tiles], [t.center_xy[1] for t in active_tiles], "r.", ms=4)
    axes[1, 0].set_title(f"Active tiles ({len(active_tiles)})")
    axes[1, 0].set_xlabel("x (mm)")
    axes[1, 0].set_ylabel("y (mm)")
    axes[1, 1].bar(range(len(energies)), energies, color="steelblue")
    axes[1, 1].set_title("Pulse energy per tile (J)")
    axes[1, 1].set_xlabel("Tile index")
    fig.tight_layout()
    fig.savefig(out_dir / f"{image_path.stem}_closed_loop.png", dpi=150)
    plt.close(fig)

    result = {
        "image": str(image_path),
        "checkpoint": str(checkpoint),
        "field_coverage_pct": field_fraction * 100,
        "perception_confidence": perception_confidence,
        "gt_dice": gt_dice,
        "n_active_tiles": len(active_tiles),
        "mean_pulse_energy_j": float(np.mean(energies)) if energies else 0.0,
        "fire_authorized": fire_ok,
        "device": device,
    }
    with (out_dir / f"{image_path.stem}_closed_loop.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def run_closed_loop_batch(
    checkpoint: Path,
    out_dir: Path,
    public_root: Path,
    n_images: int = 3,
    device: str | None = None,
    image: Path | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if image:
        images = [image]
    else:
        pairs = []
        mask_dir = public_root / "isic" / "masks"
        img_dir = public_root / "isic" / "images"
        for mp in sorted(mask_dir.glob("*_segmentation.png"))[:n_images]:
            stem = mp.stem.replace("_segmentation", "")
            ip = img_dir / f"{stem}.jpg"
            if ip.exists():
                pairs.append((ip, mp))
        images = [p[0] for p in pairs]

    results = []
    for img_path in images:
        gt = public_root / "isic" / "masks" / f"{img_path.stem}_segmentation.png"
        gt_path = gt if gt.exists() else None
        results.append(run_closed_loop(img_path, checkpoint, out_dir, device=device, gt_mask_path=gt_path))

    summary = {
        "n_demos": len(results),
        "mean_gt_dice": float(np.nanmean([r["gt_dice"] for r in results if r["gt_dice"] is not None]))
        if any(r["gt_dice"] is not None for r in results)
        else None,
        "mean_confidence": float(np.mean([r["perception_confidence"] for r in results])) if results else 0.0,
        "all_fire_authorized": all(r["fire_authorized"] for r in results) if results else False,
        "results": results,
    }
    with (out_dir / "closed_loop_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Closed-loop demos: %d saved to %s", len(results), out_dir)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Closed-loop perception→plan demo")
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--n-images", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config()
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    out_dir = Path(cfg["paths"]["outputs"]) / "p4_closed_loop"
    ckpt = models / "segmentation_best.pt"
    device = cfg["training"].get("device", "auto")

    run_closed_loop_batch(
        ckpt, out_dir, public, n_images=args.n_images, device=device, image=args.image
    )


if __name__ == "__main__":
    main()
