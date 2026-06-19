from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from derma_servo.perception.depth_estimation import rgbd_tensor_from_rgb
from derma_servo.perception.model_registry import load_model_from_checkpoint, model_image_size, model_in_channels
from derma_servo.utils.device import resolve_device

logger = logging.getLogger(__name__)


def _prepare_input(rgb: Image.Image, checkpoint: Path, device: str, model=None, model_type: str | None = None):
    if model is None:
        model, model_type, ckpt = load_model_from_checkpoint(checkpoint, device)
    else:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        model_type = model_type or ckpt.get("model_type", "nnu_net")
    image_size = model_image_size(checkpoint)
    in_ch = model_in_channels(checkpoint)
    if in_ch == 4:
        arr = rgbd_tensor_from_rgb(rgb, None, image_size)
        x = torch.from_numpy(arr).unsqueeze(0).to(device)
    else:
        from torchvision import transforms

        tf = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])
        x = tf(rgb).unsqueeze(0).to(device)
    model.eval()
    return model, model_type, x, image_size


def _tta_variants(model, x: torch.Tensor, variant: int) -> torch.Tensor:
    with torch.no_grad():
        if variant == 0:
            return model(x)
        if variant == 1:
            xf = torch.flip(x, dims=[3])
            return torch.flip(model(xf), dims=[3])
        if variant == 2:
            xf = torch.flip(x, dims=[2])
            return torch.flip(model(xf), dims=[2])
        xf = torch.flip(torch.flip(x, dims=[2]), dims=[3])
        return torch.flip(torch.flip(model(xf), dims=[2]), dims=[3])


def ensemble_predict(
    checkpoint: Path,
    rgb: Image.Image,
    device: str | None = None,
    model_type: str | None = None,
    n_members: int = 4,
    image_size: int | None = None,
    model=None,
    depth_path: Path | None = None,
) -> dict:
    """TTA ensemble with RGB-D support for precision models."""
    device = resolve_device(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    image_size = image_size or int(ckpt.get("image_size", 256))
    in_ch = int(ckpt.get("in_channels", 3))

    if model is None:
        model, model_type, _, _ = _prepare_input(rgb, checkpoint, device)
    model.eval()

    if in_ch == 4:
        arr = rgbd_tensor_from_rgb(rgb, depth_path, image_size)
        x = torch.from_numpy(arr).unsqueeze(0).to(device)
    else:
        from torchvision import transforms

        tf = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])
        x = tf(rgb).unsqueeze(0).to(device)

    prob_stack = []
    for i in range(max(n_members, 1)):
        with torch.no_grad():
            logits = _tta_variants(model, x, i % 4)
            prob = F.softmax(logits, dim=1)[0, 1].cpu().numpy()
            prob_stack.append(prob)

    stack = np.stack(prob_stack, axis=0)
    mean_prob = stack.mean(axis=0)
    var_map = stack.var(axis=0)
    field = mean_prob > 0.5

    if field.any():
        mean_conf = float(mean_prob[field].mean())
        mean_var = float(var_map[field].mean())
    else:
        mean_conf = float(mean_prob.mean())
        mean_var = float(var_map.mean())

    calibrated = float(mean_conf * (1.0 - min(mean_var * 4.0, 0.5)))

    return {
        "mean_prob": mean_prob,
        "var_map": var_map,
        "field_mask": field.astype(np.uint8),
        "perception_confidence": mean_conf,
        "ensemble_variance": mean_var,
        "calibrated_confidence": calibrated,
        "image_size": image_size,
        "model_type": model_type,
    }


def passes_uncertainty_gate(
    calibrated_confidence: float,
    ensemble_variance: float,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
) -> bool:
    return calibrated_confidence >= confidence_threshold and ensemble_variance <= variance_threshold
