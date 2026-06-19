from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from derma_servo.perception.medsam_dataset import build_medsam_derm_dataset, medsam_collate
from derma_servo.perception.segmentation_train import _dice_coefficient
from derma_servo.utils.device import dataloader_kwargs, resolve_device

logger = logging.getLogger(__name__)

DEFAULT_SAM_CHECKPOINT = "sam_vit_b_01ec64.pth"
MEDSAM_IMG_SIZE = 1024


def _configure_trainable(sam, *, train_image_encoder: bool = True) -> None:
    for p in sam.prompt_encoder.parameters():
        p.requires_grad = False
    for p in sam.mask_decoder.parameters():
        p.requires_grad = True
    for p in sam.image_encoder.parameters():
        p.requires_grad = train_image_encoder


def _mask_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if logits.dim() == 3:
        logits = logits.unsqueeze(1)
    if target.dim() == 3:
        target = target.unsqueeze(1)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    pred = torch.sigmoid(logits)
    inter = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = 1.0 - (2 * inter + 1.0) / (union + 1.0)
    return bce + dice.mean()


def _forward_batch(sam, transform: ResizeLongestSide, images: list[np.ndarray], boxes: torch.Tensor, device: str):
    logits_list = []
    for i, image in enumerate(images):
        original_size = image.shape[:2]
        input_image = transform.apply_image(image)
        input_torch = torch.as_tensor(input_image, device=device).permute(2, 0, 1).contiguous().float()
        input_torch = sam.preprocess(input_torch.unsqueeze(0))

        box_np = boxes[i].detach().cpu().numpy()[None, :]
        box_transformed = transform.apply_boxes(box_np, original_size)
        box_torch = torch.as_tensor(box_transformed, dtype=torch.float, device=device)

        with torch.set_grad_enabled(sam.training):
            image_emb = sam.image_encoder(input_torch)
            sparse_emb, dense_emb = sam.prompt_encoder(
                points=None,
                boxes=box_torch,
                masks=None,
            )
            low_res, _ = sam.mask_decoder(
                image_embeddings=image_emb,
                image_pe=sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=False,
            )
            upscaled = sam.postprocess_masks(
                low_res,
                input_size=input_image.shape[:2],
                original_size=original_size,
            )
            logits_list.append(upscaled[:, 0])
    return torch.stack(logits_list, dim=0)


def train_medsam_derm(
    synthetic_root: Path,
    public_root: Path,
    output_dir: Path,
    *,
    base_checkpoint: Path,
    epochs: int = 6,
    batch_size: int = 2,
    lr: float = 1e-4,
    encoder_lr: float = 1e-5,
    device: str | None = None,
    val_split: float = 0.12,
    num_workers: int = 0,
    img_size: int = MEDSAM_IMG_SIZE,
    train_image_encoder: bool = False,
    max_train_samples: int | None = 800,
    expert_isic_only: bool = False,
    init_checkpoint: Path | None = None,
    output_name: str = "medsam_derm_best.pt",
) -> Path:
    device = resolve_device(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_medsam_derm_dataset(
        synthetic_root,
        public_root,
        img_size=img_size,
        augment=True,
        real_masks_only=False,
        expert_isic_only=expert_isic_only,
        max_samples=max_train_samples,
    )
    logger.info("MedSAM derm dataset size: %d (img_size=%d)", len(dataset), img_size)

    n_val = max(1, int(len(dataset) * val_split))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42))
    dl_kw = dataloader_kwargs(device, num_workers)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=medsam_collate, **dl_kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=medsam_collate, **dl_kw)

    sam = sam_model_registry["vit_b"](checkpoint=str(base_checkpoint))
    if init_checkpoint and Path(init_checkpoint).exists():
        ck = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
        if "sam_state_dict" in ck:
            sam.load_state_dict(ck["sam_state_dict"], strict=False)
            logger.info("Initialized MedSAM from %s", init_checkpoint)
    _configure_trainable(sam, train_image_encoder=train_image_encoder)
    sam.to(device)
    transform = ResizeLongestSide(img_size)

    decoder_params = list(sam.mask_decoder.parameters())
    encoder_params = [p for p in sam.image_encoder.parameters() if p.requires_grad]
    param_groups = [{"params": decoder_params, "lr": lr}]
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": encoder_lr})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_dice = 0.0
    history: list[dict] = []
    ckpt_path = output_dir / output_name

    for epoch in range(epochs):
        sam.train()
        train_losses = []
        for batch in tqdm(train_loader, desc=f"MedSAM {epoch + 1}/{epochs}"):
            masks = batch["mask"].to(device)
            logits = _forward_batch(sam, transform, batch["image"], batch["box"], device)
            gt = F.interpolate(masks.unsqueeze(1).float(), size=logits.shape[-2:], mode="nearest").squeeze(1)
            if logits.dim() == 4:
                logits = logits.squeeze(1)
            loss = _mask_loss(logits, gt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_losses.append(float(loss.detach().cpu()))

        scheduler.step()
        sam.eval()
        dices = []
        with torch.no_grad():
            for batch in val_loader:
                masks = batch["mask"].to(device)
                logits = _forward_batch(sam, transform, batch["image"], batch["box"], device)
                if logits.dim() == 4:
                    logits = logits.squeeze(1)
                gt = F.interpolate(
                    masks.unsqueeze(1).float(),
                    size=logits.shape[-2:],
                    mode="nearest",
                ).squeeze(1)
                pred = (torch.sigmoid(logits) > 0.5).float()
                inter = (pred * gt).sum(dim=(1, 2))
                union = pred.sum(dim=(1, 2)) + gt.sum(dim=(1, 2))
                batch_dice = ((2 * inter + 1e-6) / (union + 1e-6)).tolist()
                dices.extend(batch_dice)

        mean_dice = float(np.mean(dices)) if dices else 0.0
        mean_loss = float(np.mean(train_losses)) if train_losses else 0.0
        history.append({"epoch": epoch + 1, "train_loss": mean_loss, "val_dice": mean_dice})
        logger.info("MedSAM epoch %d loss=%.4f val_dice=%.4f", epoch + 1, mean_loss, mean_dice)

        if mean_dice >= best_dice:
            best_dice = mean_dice
            torch.save(
                {
                    "model_type": "medsam_derm",
                    "sam_state_dict": sam.state_dict(),
                    "base_checkpoint": str(base_checkpoint),
                    "val_dice": mean_dice,
                    "img_size": img_size,
                    "history": history,
                    "training_mask_policy": "expert_isic_only" if expert_isic_only else "mixed",
                },
                ckpt_path,
            )

    with (output_dir / "medsam_train_history.json").open("w", encoding="utf-8") as f:
        json.dump({"history": history, "best_val_dice": best_dice}, f, indent=2)
    logger.info("MedSAM derm fine-tune complete best_dice=%.4f -> %s", best_dice, ckpt_path)
    return ckpt_path
