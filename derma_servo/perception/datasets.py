from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import ConcatDataset, Dataset
from torchvision import transforms

from derma_servo.perception.lesion_mask import load_mask_for_image

logger = logging.getLogger(__name__)


def _ellipse_field_mask(size: tuple[int, int], scale: float = 0.72) -> Image.Image:
    w, h = size
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    rx, ry = int(w * scale / 2), int(h * scale / 2)
    draw.ellipse((w // 2 - rx, h // 2 - ry, w // 2 + rx, h // 2 + ry), fill=255)
    return mask


class SyntheticFieldDataset(Dataset):
    def __init__(self, root: Path, size: int = 256, augment: bool = False):
        self.root = Path(root)
        self.rgb_files = sorted(self.root.glob("*_rgb.png"))
        self.size = size
        self.augment = augment
        self.base_tf = transforms.Compose(
            [transforms.Resize((size, size)), transforms.ToTensor()]
        )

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
        rgb_t = self.base_tf(rgb)
        field_t = transforms.Resize((self.size, self.size))(field)
        mask = (torch.from_numpy(np.array(field_t)).float() / 255.0 > 0.5).long()
        return rgb_t, mask


class PublicDermDataset(Dataset):
    """ISIC / HAM with real HF masks or GrabCut fallback."""

    def __init__(
        self,
        public_root: Path,
        size: int = 256,
        mask_mode: str = "auto",
        augment: bool = False,
    ):
        self.public_root = Path(public_root)
        self.size = size
        self.mask_mode = mask_mode
        self.augment = augment
        self.samples: list[Path] = []
        self._mask_sources: dict[str, int] = {"real": 0, "grabcut": 0, "ellipse": 0}

        for sub in ("isic/images", "ham10000/images"):
            d = self.public_root / sub
            if d.exists():
                self.samples.extend(sorted(d.glob("*.jpg")))

        self.base_tf = transforms.Compose(
            [transforms.Resize((size, size)), transforms.ToTensor()]
        )

    def mask_source_stats(self) -> dict[str, int]:
        return dict(self._mask_sources)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path = self.samples[idx]
        rgb = Image.open(img_path).convert("RGB")

        if self.mask_mode == "field":
            field, source = _ellipse_field_mask(rgb.size), "ellipse"
        else:
            field, source = load_mask_for_image(img_path, self.public_root, prefer_real=True)

        self._mask_sources[source] = self._mask_sources.get(source, 0) + 1

        if self.augment and torch.rand(1).item() > 0.5:
            rgb = transforms.functional.hflip(rgb)
            field = transforms.functional.hflip(field)

        rgb_t = self.base_tf(rgb)
        field_t = transforms.Resize((self.size, self.size))(field)
        mask = (torch.from_numpy(np.array(field_t)).float() / 255.0 > 0.5).long()
        return rgb_t, mask


def build_combined_dataset(
    synthetic_root: Path,
    public_root: Path,
    size: int = 256,
    augment: bool = True,
    mask_mode: str = "auto",
) -> Dataset:
    parts = []
    if synthetic_root.exists() and list(synthetic_root.glob("*_rgb.png")):
        parts.append(SyntheticFieldDataset(synthetic_root, size=size, augment=augment))
    pub = PublicDermDataset(public_root, size=size, mask_mode=mask_mode, augment=augment)
    if len(pub) > 0:
        parts.append(pub)
    if not parts:
        raise FileNotFoundError("No training data found")
    return ConcatDataset(parts) if len(parts) > 1 else parts[0]


class SyntheticRgbdDataset(SyntheticFieldDataset):
    def __init__(self, root: Path, size: int = 512, augment: bool = False, use_rgbd: bool = True):
        super().__init__(root, size=size, augment=augment)
        self.use_rgbd = use_rgbd

    def __getitem__(self, idx: int):
        rgb_path = self.rgb_files[idx]
        field_path = rgb_path.with_name(rgb_path.name.replace("_rgb.png", "_field.png"))
        depth_path = rgb_path.with_name(rgb_path.name.replace("_rgb.png", "_depth.npy"))
        rgb = Image.open(rgb_path).convert("RGB")
        field = Image.open(field_path).convert("L")
        if self.augment and torch.rand(1).item() > 0.5:
            rgb = transforms.functional.hflip(rgb)
            field = transforms.functional.hflip(field)
        from derma_servo.perception.depth_estimation import load_or_estimate_depth

        rgb_r = rgb.resize((self.size, self.size))
        rgb_t = transforms.ToTensor()(rgb_r)
        if self.use_rgbd:
            depth = load_or_estimate_depth(rgb, depth_path if depth_path.exists() else None, self.size)
            x = torch.cat([rgb_t, torch.from_numpy(depth).unsqueeze(0)], dim=0)
        else:
            x = rgb_t
        field_t = transforms.Resize((self.size, self.size))(field)
        mask = (torch.from_numpy(np.array(field_t)).float() / 255.0 > 0.5).long()
        return x, mask


class PublicRgbdDataset(PublicDermDataset):
    def __init__(
        self,
        public_root: Path,
        size: int = 512,
        mask_mode: str = "auto",
        augment: bool = False,
        use_rgbd: bool = True,
    ):
        super().__init__(public_root, size=size, mask_mode=mask_mode, augment=augment)
        self.use_rgbd = use_rgbd

    def __getitem__(self, idx: int):
        img_path = self.samples[idx]
        rgb = Image.open(img_path).convert("RGB")
        if self.mask_mode == "field":
            field, source = _ellipse_field_mask(rgb.size), "ellipse"
        else:
            field, source = load_mask_for_image(img_path, self.public_root, prefer_real=True)
        self._mask_sources[source] = self._mask_sources.get(source, 0) + 1
        if self.augment and torch.rand(1).item() > 0.5:
            rgb = transforms.functional.hflip(rgb)
            field = transforms.functional.hflip(field)
        from derma_servo.perception.depth_estimation import load_or_estimate_depth

        rgb_r = rgb.resize((self.size, self.size))
        rgb_t = transforms.ToTensor()(rgb_r)
        if self.use_rgbd:
            depth = load_or_estimate_depth(rgb, None, self.size)
            x = torch.cat([rgb_t, torch.from_numpy(depth).unsqueeze(0)], dim=0)
        else:
            x = rgb_t
        field_t = transforms.Resize((self.size, self.size))(field)
        mask = (torch.from_numpy(np.array(field_t)).float() / 255.0 > 0.5).long()
        return x, mask


def build_combined_rgbd_dataset(
    synthetic_root: Path,
    public_root: Path,
    size: int = 512,
    augment: bool = True,
    mask_mode: str = "auto",
    use_rgbd: bool = True,
    expert_isic_only: bool = False,
) -> Dataset:
    parts = []
    if synthetic_root.exists() and list(synthetic_root.glob("*_rgb.png")):
        parts.append(SyntheticRgbdDataset(synthetic_root, size=size, augment=augment, use_rgbd=use_rgbd))
    if expert_isic_only:
        pub = ExpertIsicDataset(public_root, size=size, augment=augment, use_rgbd=use_rgbd)
    else:
        pub = PublicRgbdDataset(public_root, size=size, mask_mode=mask_mode, augment=augment, use_rgbd=use_rgbd)
    if len(pub) > 0:
        parts.append(pub)
    if not parts:
        raise FileNotFoundError("No RGB-D training data found")
    return ConcatDataset(parts) if len(parts) > 1 else parts[0]


class ExpertIsicDataset(Dataset):
    """
    ISIC images with clinician-validated HF masks only (no GrabCut/HAM pseudo-labels).

    Rationale: GrabCut introduces optimistic boundary bias and under-segmentation in
    weakly-supervised training; expert masks align train distribution with eval GT.
    """

    def __init__(self, public_root: Path, size: int = 512, augment: bool = False, use_rgbd: bool = True):
        self.public_root = Path(public_root)
        self.size = size
        self.augment = augment
        self.use_rgbd = use_rgbd
        self.samples: list[tuple[Path, Path]] = []
        img_dir = self.public_root / "isic" / "images"
        mask_dir = self.public_root / "isic" / "masks"
        if mask_dir.exists() and img_dir.exists():
            for mask_path in sorted(mask_dir.glob("*_segmentation.png")):
                stem = mask_path.stem.replace("_segmentation", "")
                img_path = img_dir / f"{stem}.jpg"
                if img_path.exists():
                    self.samples.append((img_path, mask_path))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.samples[idx]
        rgb = Image.open(img_path).convert("RGB")
        field = Image.open(mask_path).convert("L")
        if self.augment and torch.rand(1).item() > 0.5:
            rgb = transforms.functional.hflip(rgb)
            field = transforms.functional.hflip(field)
        from derma_servo.perception.depth_estimation import load_or_estimate_depth

        rgb_r = rgb.resize((self.size, self.size), Image.BILINEAR)
        rgb_t = transforms.ToTensor()(rgb_r)
        if self.use_rgbd:
            depth = load_or_estimate_depth(rgb, None, self.size)
            x = torch.cat([rgb_t, torch.from_numpy(depth).unsqueeze(0)], dim=0)
        else:
            x = rgb_t
        field_t = field.resize((self.size, self.size), Image.NEAREST)
        mask = (torch.from_numpy(np.array(field_t)).float() / 255.0 > 0.5).long()
        return x, mask
