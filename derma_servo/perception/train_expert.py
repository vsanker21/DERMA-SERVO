from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from derma_servo.perception.datasets import build_combined_rgbd_dataset
from derma_servo.perception.model_registry import load_model_from_checkpoint
from derma_servo.perception.nnu_net_precision import combined_loss
from derma_servo.perception.segmentation_train import _dice_coefficient
from derma_servo.utils.device import dataloader_kwargs, resolve_device

logger = logging.getLogger(__name__)


def finetune_precision_expert_isic(
    synthetic_root: Path,
    public_root: Path,
    output_dir: Path,
    *,
    init_checkpoint: Path,
    epochs: int = 4,
    batch_size: int = 8,
    lr: float = 2e-4,
    device: str | None = None,
    val_split: float = 0.12,
    num_workers: int = 0,
    image_size: int = 512,
    use_rgbd: bool = True,
) -> Path:
    """
    Fine-tune precision nnU-Net on expert ISIC masks (+ synthetic with perfect GT).

    Initializes from P12/P14 checkpoint; avoids GrabCut/HAM pseudo-label contamination.
    """
    device = resolve_device(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_combined_rgbd_dataset(
        synthetic_root,
        public_root,
        size=image_size,
        augment=True,
        use_rgbd=use_rgbd,
        expert_isic_only=True,
    )
    logger.info("Expert ISIC fine-tune dataset: %d samples", len(dataset))

    n_val = max(1, int(len(dataset) * val_split))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    dl_kw = dataloader_kwargs(device, num_workers)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **dl_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **dl_kw)

    model, _, ckpt = load_model_from_checkpoint(init_checkpoint, device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_dice = float(ckpt.get("val_dice", 0.0))
    history = []
    ckpt_name = "segmentation_expert_best.pt"

    for epoch in range(epochs):
        model.train()
        for x, mask in tqdm(train_loader, desc=f"Expert nnU {epoch + 1}/{epochs}"):
            x, mask = x.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            opt.zero_grad()
            combined_loss(model(x), mask).backward()
            opt.step()
        scheduler.step()

        model.eval()
        dices = []
        with torch.no_grad():
            for x, mask in val_loader:
                x, mask = x.to(device, non_blocking=True), mask.to(device, non_blocking=True)
                dices.append(_dice_coefficient(model(x), mask))
        mean_dice = float(np.mean(dices)) if dices else 0.0
        history.append({"epoch": epoch + 1, "val_dice": mean_dice})
        logger.info("Expert nnU epoch %d val_dice=%.4f", epoch + 1, mean_dice)

        if mean_dice >= best_dice:
            best_dice = mean_dice
            in_ch = int(ckpt.get("in_channels", 4 if use_rgbd else 3))
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_type": "nnu_net_precision",
                    "in_channels": in_ch,
                    "image_size": image_size,
                    "use_rgbd": use_rgbd,
                    "val_dice": best_dice,
                    "training_mask_policy": "expert_isic_only",
                },
                output_dir / ckpt_name,
            )

    with (output_dir / "expert_precision_history.json").open("w", encoding="utf-8") as f:
        json.dump({"history": history, "best_dice": best_dice}, f, indent=2)
    return output_dir / ckpt_name
