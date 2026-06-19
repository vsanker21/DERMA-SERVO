from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from tqdm import tqdm

from derma_servo.perception.datasets import SyntheticFieldDataset, build_combined_dataset
from derma_servo.utils.device import dataloader_kwargs, resolve_device

logger = logging.getLogger(__name__)


class SimpleSegmentationModel(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.model = deeplabv3_mobilenet_v3_large(weights="DEFAULT")
        self.model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x):
        return self.model(x)["out"]


def _dice_coefficient(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    pred_bin = (pred.argmax(dim=1) == 1).float()
    target_bin = (target == 1).float()
    inter = (pred_bin * target_bin).sum()
    union = pred_bin.sum() + target_bin.sum()
    return float((2 * inter + eps) / (union + eps))


def train_segmentation(
    data_root: Path,
    output_dir: Path,
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 1e-4,
    device: str | None = None,
    public_root: Path | None = None,
    val_split: float = 0.15,
    num_workers: int = 0,
) -> Path:
    device = resolve_device(device)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    logger.info("Training on device: %s", device)
    output_dir.mkdir(parents=True, exist_ok=True)

    if public_root and public_root.exists():
        dataset = build_combined_dataset(
            data_root, public_root, augment=True, mask_mode="auto"
        )
        logger.info("Combined dataset size: %d", len(dataset))
    else:
        dataset = SyntheticFieldDataset(data_root, augment=True)
        if len(dataset) == 0:
            raise FileNotFoundError(f"No synthetic samples in {data_root}")

    n_val = max(1, int(len(dataset) * val_split))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )

    dl_kw = dataloader_kwargs(device, num_workers)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **dl_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **dl_kw)

    model = SimpleSegmentationModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_dice = 0.0
    history = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for rgb, mask in tqdm(train_loader, desc=f"Train {epoch+1}/{epochs}"):
            rgb, mask = rgb.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            opt.zero_grad()
            logits = model(rgb)
            loss = criterion(logits, mask)
            loss.backward()
            opt.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        dices = []
        with torch.no_grad():
            for rgb, mask in val_loader:
                rgb, mask = rgb.to(device, non_blocking=True), mask.to(device, non_blocking=True)
                logits = model(rgb)
                val_loss += criterion(logits, mask).item()
                dices.append(_dice_coefficient(logits, mask))

        mean_dice = float(np.mean(dices)) if dices else 0.0
        epoch_stats = {
            "epoch": epoch + 1,
            "train_loss": train_loss / max(len(train_loader), 1),
            "val_loss": val_loss / max(len(val_loader), 1),
            "val_dice": mean_dice,
        }
        history.append(epoch_stats)
        logger.info(
            "Epoch %d train_loss=%.4f val_loss=%.4f val_dice=%.4f",
            epoch + 1,
            epoch_stats["train_loss"],
            epoch_stats["val_loss"],
            mean_dice,
        )

        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epochs": epoch + 1,
                    "val_dice": best_dice,
                },
                output_dir / "segmentation_best.pt",
            )

    ckpt = output_dir / "segmentation_combined.pt"
    torch.save({"model_state": model.state_dict(), "epochs": epochs, "history": history}, ckpt)
    with (output_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump({"history": history, "best_dice": best_dice}, f, indent=2)
    return ckpt


def load_segmentation_model(checkpoint: Path, device: str | None = None) -> SimpleSegmentationModel:
    device = resolve_device(device)
    model = SimpleSegmentationModel()
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model
