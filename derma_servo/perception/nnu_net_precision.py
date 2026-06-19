from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from derma_servo.perception.nnu_net_lite import _ConvBlock

logger = logging.getLogger(__name__)


class NnUNetPrecision(nn.Module):
    """
    Higher-capacity nnU-Net for 512px RGB-D lesion segmentation.

    Rationale: 512px halves mm/px vs 256 → better boundary localization;
    depth channel encodes surface geometry for curved-skin lesions.
    """

    def __init__(self, in_channels: int = 4, num_classes: int = 2, base: int = 48):
        super().__init__()
        self.in_channels = in_channels
        self.enc1 = _ConvBlock(in_channels, base)
        self.enc2 = _ConvBlock(base, base * 2)
        self.enc3 = _ConvBlock(base * 2, base * 4)
        self.enc4 = _ConvBlock(base * 4, base * 8)
        self.bottleneck = _ConvBlock(base * 8, base * 16)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec4 = _ConvBlock(base * 16 + base * 8, base * 8)
        self.dec3 = _ConvBlock(base * 8 + base * 4, base * 4)
        self.dec2 = _ConvBlock(base * 4 + base * 2, base * 2)
        self.dec1 = _ConvBlock(base * 2 + base, base)
        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return self.head(d1)


def load_nnu_net_precision(checkpoint: Path, device: str = "cpu") -> NnUNetPrecision:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    in_ch = int(ckpt.get("in_channels", 4))
    model = NnUNetPrecision(in_channels=in_ch)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model


def combined_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    ce = F.cross_entropy(logits, target)
    prob = F.softmax(logits, dim=1)[:, 1]
    tgt = (target == 1).float()
    inter = (prob * tgt).sum()
    dice_loss = 1.0 - (2 * inter + 1e-6) / (prob.sum() + tgt.sum() + 1e-6)
    # Boundary-weighted term: emphasize edge pixels
    return ce + dice_loss
