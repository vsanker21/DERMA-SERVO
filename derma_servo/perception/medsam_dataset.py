from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset
from torchvision import transforms

from derma_servo.perception.datasets import PublicDermDataset, SyntheticFieldDataset
from derma_servo.perception.lesion_mask import load_mask_for_image
from derma_servo.perception.prompt_geometry import jitter_box, mask_bounding_box


class MedSamDermDataset(Dataset):
    """Dermatology images with box prompts derived from lesion masks (MedSAM protocol)."""

    def __init__(
        self,
        public_root: Path,
        *,
        img_size: int = 1024,
        augment: bool = False,
        real_masks_only: bool = False,
        isic_only: bool = False,
    ):
        self.public_root = Path(public_root)
        self.img_size = img_size
        self.augment = augment
        self.samples: list[Path] = []
        if isic_only or real_masks_only:
            img_dir = self.public_root / "isic" / "images"
            mask_dir = self.public_root / "isic" / "masks"
            if mask_dir.exists():
                for mask_path in sorted(mask_dir.glob("*_segmentation.png")):
                    stem = mask_path.stem.replace("_segmentation", "")
                    img_path = img_dir / f"{stem}.jpg"
                    if img_path.exists():
                        self.samples.append(img_path)
        else:
            for sub in ("isic/images", "ham10000/images"):
                d = self.public_root / sub
                if d.exists():
                    self.samples.extend(sorted(d.glob("*.jpg")))
            if real_masks_only:
                kept = []
                for p in self.samples:
                    mask_dir = self.public_root / "isic" / "masks"
                    stem = p.stem
                    if (mask_dir / f"{stem}_segmentation.png").exists():
                        kept.append(p)
                self.samples = kept

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path = self.samples[idx]
        rgb = Image.open(img_path).convert("RGB")
        field, _ = load_mask_for_image(img_path, self.public_root, prefer_real=True)

        if self.augment and torch.rand(1).item() > 0.5:
            rgb = transforms.functional.hflip(rgb)
            field = transforms.functional.hflip(field)

        rgb_r = rgb.resize((self.img_size, self.img_size), Image.BILINEAR)
        field_r = field.resize((self.img_size, self.img_size), Image.NEAREST)
        image_np = np.array(rgb_r, dtype=np.uint8)
        mask_np = (np.array(field_r) > 127).astype(np.uint8)

        box = mask_bounding_box(mask_np, pad_px=12)
        if box is None:
            h, w = mask_np.shape
            box = np.array([w * 0.25, h * 0.25, w * 0.75, h * 0.75], dtype=np.float32)
        elif self.augment:
            box = jitter_box(box, mask_np.shape, scale=0.12)

        return {
            "image": image_np,
            "mask": mask_np.astype(np.float32),
            "box": box.astype(np.float32),
            "path": str(img_path),
        }


class MedSamSyntheticDataset(Dataset):
    def __init__(self, root: Path, img_size: int = 1024, augment: bool = False):
        self.root = Path(root)
        self.rgb_files = sorted(self.root.glob("*_rgb.png"))
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rgb_files)

    def __getitem__(self, idx: int):
        rgb_path = self.rgb_files[idx]
        field_path = rgb_path.with_name(rgb_path.name.replace("_rgb.png", "_field.png"))
        rgb = Image.open(rgb_path).convert("RGB")
        field = Image.open(field_path).convert("L")
        if self.augment and torch.rand(1).item() > 0.5:
            rgb = transforms.functional.hflip(rgb)
            field = transforms.functional.hflip(field)
        rgb_r = rgb.resize((self.img_size, self.img_size), Image.BILINEAR)
        field_r = field.resize((self.img_size, self.img_size), Image.NEAREST)
        image_np = np.array(rgb_r, dtype=np.uint8)
        mask_np = (np.array(field_r) > 127).astype(np.uint8)
        box = mask_bounding_box(mask_np, pad_px=12)
        if box is None:
            h, w = mask_np.shape
            box = np.array([w * 0.25, h * 0.25, w * 0.75, h * 0.75], dtype=np.float32)
        elif self.augment:
            box = jitter_box(box, mask_np.shape, scale=0.12)
        return {
            "image": image_np,
            "mask": mask_np.astype(np.float32),
            "box": box.astype(np.float32),
            "path": str(rgb_path),
        }


def build_medsam_derm_dataset(
    synthetic_root: Path,
    public_root: Path,
    *,
    img_size: int = 1024,
    augment: bool = True,
    real_masks_only: bool = False,
    expert_isic_only: bool = False,
    max_samples: int | None = None,
) -> Dataset:
    parts: list[Dataset] = []
    if synthetic_root.exists() and list(synthetic_root.glob("*_rgb.png")) and not expert_isic_only:
        parts.append(MedSamSyntheticDataset(synthetic_root, img_size=img_size, augment=augment))
    if expert_isic_only:
        pub = MedSamDermDataset(
            public_root, img_size=img_size, augment=augment, real_masks_only=True, isic_only=True
        )
    else:
        pub = MedSamDermDataset(
            public_root, img_size=img_size, augment=augment, real_masks_only=real_masks_only
        )
    if len(pub) > 0:
        parts.append(pub)
    if not parts:
        raise FileNotFoundError("No MedSAM training data found")
    ds = ConcatDataset(parts) if len(parts) > 1 else parts[0]
    if max_samples and len(ds) > max_samples:
        from torch.utils.data import Subset
        import random

        idx = list(range(len(ds)))
        random.Random(42).shuffle(idx)
        ds = Subset(ds, idx[:max_samples])
    return ds


def medsam_collate(batch: list[dict]) -> dict:
    return {
        "image": [b["image"] for b in batch],
        "mask": torch.stack([torch.from_numpy(b["mask"]) for b in batch]),
        "box": torch.stack([torch.from_numpy(b["box"]) for b in batch]),
        "path": [b["path"] for b in batch],
    }
