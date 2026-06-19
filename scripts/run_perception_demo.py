#!/usr/bin/env python3
"""End-to-end demo: image → field segmentation → curved-surface coverage plan."""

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
from derma_servo.perception.no_fire_landmarks import rasterize_no_fire_mask
from derma_servo.perception.segmentation_train import load_segmentation_model
from derma_servo.utils.device import resolve_device
from derma_servo.sim.mesh_utils import generate_curved_surface, height_field_to_mesh
from derma_servo.sim.planner import plan_tiles_on_surface

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_demo(image_path: Path, checkpoint: Path, out_dir: Path, device: str | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device)

    rgb = Image.open(image_path).convert("RGB")
    tf = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
    tensor = tf(rgb).unsqueeze(0).to(device)

    model = load_segmentation_model(checkpoint, device=device)
    with torch.no_grad():
        logits = model(tensor)
        prob = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
        field_mask = (prob > 0.5).astype(np.uint8)

    no_fire = rasterize_no_fire_mask(256, 256)
    safe_field = field_mask & (no_fire == 0)

    x, y, z, kappa = generate_curved_surface()
    plan = plan_tiles_on_surface(x, y, z, kappa)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(rgb.resize((256, 256)))
    axes[0].set_title("Input")
    axes[0].axis("off")
    axes[1].imshow(safe_field, cmap="Greens")
    axes[1].set_title("Predicted field (no-fire applied)")
    axes[1].axis("off")
    axes[2].plot([t.center_xy[0] for t in plan.tiles], [t.center_xy[1] for t in plan.tiles], "r.", ms=3)
    axes[2].set_title(f"Tile plan ({len(plan.tiles)} poses)")
    axes[2].set_xlabel("x (mm)")
    axes[2].set_ylabel("y (mm)")
    fig.tight_layout()
    fig.savefig(out_dir / "perception_plan_demo.png", dpi=150)
    plt.close(fig)

    result = {
        "image": str(image_path),
        "field_coverage_pct": float(safe_field.mean() * 100),
        "n_tiles": len(plan.tiles),
        "mean_incidence_deg": float(np.mean([t.incidence_deg for t in plan.tiles])) if plan.tiles else 0.0,
        "checkpoint": str(checkpoint),
    }
    with (out_dir / "perception_plan_demo.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    logger.info("Demo saved to %s", out_dir)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config()
    out_dir = Path(cfg["paths"]["outputs"]) / "p2_demo"
    models = Path(cfg["paths"]["models"])
    ckpt = models / "segmentation_best.pt"
    if not ckpt.exists():
        ckpt = models / "segmentation_combined.pt"
    if not ckpt.exists():
        ckpt = models / "segmentation_synthetic.pt"

    if args.image:
        image_path = args.image
    else:
        public = Path(cfg["paths"]["public"])
        candidates = sorted((public / "isic" / "images").glob("*.jpg"))
        if not candidates:
            candidates = sorted((public / "ham10000" / "images").glob("*.jpg"))
        if not candidates:
            raise FileNotFoundError("No public images; run download first or pass --image")
        image_path = candidates[0]

    run_demo(image_path, ckpt, out_dir)


if __name__ == "__main__":
    main()
