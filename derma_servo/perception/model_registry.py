from __future__ import annotations

from pathlib import Path

import torch

from derma_servo.perception.nnu_net_lite import NnUNetLite, load_nnu_net
from derma_servo.perception.nnu_net_precision import NnUNetPrecision, load_nnu_net_precision
from derma_servo.perception.segmentation_train import SimpleSegmentationModel, load_segmentation_model


def detect_model_type(checkpoint: Path) -> str:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    mt = ckpt.get("model_type")
    if mt:
        return mt
    keys = ckpt.get("model_state", {})
    if any(k.startswith("enc1.") for k in keys):
        in_ch = ckpt.get("in_channels", 3)
        image_size = ckpt.get("image_size", 256)
        if in_ch == 4 or image_size >= 512:
            return "nnu_net_precision"
        return "nnu_net"
    return "deeplab"


def load_model_from_checkpoint(checkpoint: Path, device: str = "cpu"):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    mt = detect_model_type(checkpoint)
    if mt == "nnu_net_precision":
        return load_nnu_net_precision(checkpoint, device), mt, ckpt
    if mt == "nnu_net":
        return load_nnu_net(checkpoint, device), mt, ckpt
    return load_segmentation_model(checkpoint, device), "deeplab", ckpt


def model_image_size(checkpoint: Path) -> int:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return int(ckpt.get("image_size", 256))


def model_in_channels(checkpoint: Path) -> int:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return int(ckpt.get("in_channels", 3))
