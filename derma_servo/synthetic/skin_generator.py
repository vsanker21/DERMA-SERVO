from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def generate_synthetic_skin_rgb(
    width: int = 512,
    height: int = 512,
    fitzpatrick: int = 3,
    seed: int | None = None,
) -> np.ndarray:
    """Procedural skin-tone RGB with noise and subtle texture."""
    rng = np.random.default_rng(seed)
    base_tones = {
        1: (255, 224, 189),
        2: (241, 194, 125),
        3: (198, 134, 66),
        4: (141, 85, 36),
        5: (74, 46, 22),
        6: (45, 30, 18),
    }
    base = np.array(base_tones.get(fitzpatrick, base_tones[3]), dtype=np.float32)
    img = np.ones((height, width, 3), dtype=np.float32) * base
    noise = rng.normal(0, 8, img.shape)
    img = np.clip(img + noise, 0, 255)
    # Add pores / texture
    texture = rng.random((height // 4, width // 4)) * 20
    texture = np.kron(texture, np.ones((4, 4)))
    texture = texture[:height, :width, np.newaxis]
    img = np.clip(img - texture, 0, 255)
    return img.astype(np.uint8)


def generate_synthetic_depth_from_height(
    height_field: np.ndarray,
    scale_mm: float = 1.0,
) -> np.ndarray:
    """Convert height field to depth map (mm)."""
    return height_field.astype(np.float32) * scale_mm


def generate_treatment_field_mask(
    width: int,
    height: int,
    center: tuple[float, float] = (0.5, 0.5),
    radius: float = 0.35,
) -> np.ndarray:
    ys, xs = np.mgrid[0:height, 0:width]
    cx, cy = center[0] * width, center[1] * height
    r = radius * min(width, height)
    dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    return (dist <= r).astype(np.uint8) * 255


def overlay_treatment_field_on_skin(
    skin_rgb: np.ndarray,
    field_mask: np.ndarray,
    color: tuple[int, int, int] = (0, 200, 100),
    alpha: float = 0.35,
) -> np.ndarray:
    out = skin_rgb.copy().astype(np.float32)
    mask = field_mask.astype(np.float32) / 255.0
    for c in range(3):
        out[:, :, c] = out[:, :, c] * (1 - alpha * mask) + color[c] * alpha * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def save_synthetic_sample(
    out_dir: Path,
    index: int,
    fitzpatrick: int = 3,
    seed: int | None = None,
) -> dict[str, Path]:
    from derma_servo.sim.mesh_utils import generate_curved_surface

    out_dir.mkdir(parents=True, exist_ok=True)
    rng_seed = seed if seed is not None else index
    rgb = generate_synthetic_skin_rgb(seed=rng_seed, fitzpatrick=fitzpatrick)
    x, y, z, _ = generate_curved_surface(resolution=rgb.shape[0])
    depth = generate_synthetic_depth_from_height(z)
    field = generate_treatment_field_mask(rgb.shape[1], rgb.shape[0])
    overlay = overlay_treatment_field_on_skin(rgb, field)

    paths = {
        "rgb": out_dir / f"synth_{index:04d}_rgb.png",
        "depth": out_dir / f"synth_{index:04d}_depth.npy",
        "field_mask": out_dir / f"synth_{index:04d}_field.png",
        "overlay": out_dir / f"synth_{index:04d}_overlay.png",
    }
    Image.fromarray(rgb).save(paths["rgb"])
    np.save(paths["depth"], depth)
    Image.fromarray(field).save(paths["field_mask"])
    Image.fromarray(overlay).save(paths["overlay"])
    return paths
