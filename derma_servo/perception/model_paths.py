from __future__ import annotations

from pathlib import Path


def resolve_active_checkpoint(models_root: Path) -> Path:
    models_root = Path(models_root)
    for name in (
        "segmentation_expert_best.pt",
        "segmentation_precision_best.pt",
        "segmentation_nnu_best.pt",
    ):
        p = models_root / name
        if p.exists():
            return p
    return models_root / "segmentation_best.pt"


def resolve_active_deploy(models_root: Path) -> Path:
    models_root = Path(models_root)
    nnu = models_root / "segmentation_nnu_deploy.pt"
    if nnu.exists():
        return nnu
    return models_root / "segmentation_deploy.pt"


def active_model_name(models_root: Path) -> str:
    ckpt = resolve_active_checkpoint(models_root)
    return "nnu_net" if "nnu" in ckpt.name else "deeplab"
