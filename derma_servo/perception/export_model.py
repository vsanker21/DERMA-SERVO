from __future__ import annotations

import logging
from pathlib import Path

import torch

from derma_servo.perception.nnu_net_lite import NnUNetLite, load_nnu_net
from derma_servo.perception.segmentation_train import SimpleSegmentationModel, load_segmentation_model

logger = logging.getLogger(__name__)


def _detect_model_type(checkpoint: Path) -> str:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_type = ckpt.get("model_type")
    if model_type:
        return model_type
    keys = ckpt.get("model_state", {})
    return "nnu_net" if any(k.startswith("enc1.") for k in keys) else "deeplab"


def _load_model_for_export(checkpoint: Path, device: str):
    model_type = _detect_model_type(checkpoint)
    if model_type == "nnu_net":
        return load_nnu_net(checkpoint, device), "nnu_net"
    return load_segmentation_model(checkpoint, device), "deeplab"


def export_torchscript(
    checkpoint: Path,
    output_path: Path,
    device: str = "cpu",
    image_size: int | None = None,
) -> Path:
    """Export segmentation model as TorchScript."""
    from derma_servo.perception.model_registry import load_model_from_checkpoint, model_image_size, model_in_channels

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model, _, ckpt = load_model_from_checkpoint(checkpoint, device)
    image_size = image_size or model_image_size(checkpoint)
    in_ch = model_in_channels(checkpoint)
    model.eval()
    example = torch.randn(1, in_ch, image_size, image_size, device=device)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    traced.save(str(output_path))
    logger.info("Exported TorchScript to %s (in_ch=%d size=%d)", output_path, in_ch, image_size)
    return output_path


def verify_export(export_path: Path, checkpoint: Path, device: str = "cpu") -> dict:
    from derma_servo.perception.model_registry import load_model_from_checkpoint, model_image_size, model_in_channels

    model, model_type, _ = load_model_from_checkpoint(checkpoint, device)
    traced = torch.jit.load(str(export_path), map_location=device)
    in_ch = model_in_channels(checkpoint)
    sz = model_image_size(checkpoint)
    x = torch.randn(1, in_ch, sz, sz, device=device)
    with torch.no_grad():
        eager = model(x)
        script = traced(x)
    max_diff = float((eager - script).abs().max())
    ok = max_diff < 1e-4
    return {
        "model_type": model_type,
        "max_output_diff": max_diff,
        "verify_pass": ok,
    }
