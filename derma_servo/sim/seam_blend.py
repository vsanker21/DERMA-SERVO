from __future__ import annotations

import numpy as np


def feather_ramp(length: int, overlap: int) -> tuple[np.ndarray, np.ndarray]:
    """Linear ramps for tile A (down) and tile B (up) across overlap."""
    if overlap < 2:
        ramp = np.ones(length)
        return ramp, ramp
    profile = np.ones(length, dtype=np.float64)
    ramp = np.linspace(1.0, 0.0, overlap)
    profile[:overlap] = ramp
    profile[-overlap:] = ramp[::-1]
    return profile, 1.0 - profile


def apply_seam_blending(
    tile_densities: list[np.ndarray],
    overlap_px: int,
) -> np.ndarray:
    """
    Sum feathered tile density maps into a uniform field.
    Each tile is 1D for simplicity; extends to separable 2D in planner.
    """
    if not tile_densities:
        return np.array([])
    length = tile_densities[0].size
    total = np.zeros(length, dtype=np.float64)
    for idx, density in enumerate(tile_densities):
        prof_a, prof_b = feather_ramp(length, overlap_px)
        if idx == 0:
            total += density * prof_a
        elif idx == len(tile_densities) - 1:
            total += density * prof_b
        else:
            total += density * np.minimum(prof_a, prof_b + prof_a)  # middle tiles
    return total


def blend_2d_tiles(
    tiles: list[np.ndarray],
    overlap_px: int,
) -> np.ndarray:
    """Feather-blend 2D pulse-density tiles along x-axis seams."""
    if not tiles:
        raise ValueError("No tiles provided")
    h, w = tiles[0].shape
    out = np.zeros((h, w), dtype=np.float64)
    weight = np.zeros((h, w), dtype=np.float64)
    for i, tile in enumerate(tiles):
        mask = np.ones((h, w), dtype=np.float64)
        if i > 0:
            ramp = np.linspace(0, 1, overlap_px)
            mask[:, :overlap_px] *= ramp
        if i < len(tiles) - 1:
            ramp = np.linspace(1, 0, overlap_px)
            mask[:, -overlap_px:] *= ramp
        out += tile * mask
        weight += mask
    return out / np.clip(weight, 1e-9, None)


def blend_1d_tiles_concatenated(
    n_tiles: int,
    tile_width_px: int,
    overlap_px: int,
    base_density: float = 1.0,
    feathered: bool = True,
) -> np.ndarray:
    """Place 1D tiles side-by-side with overlap; feather or naively stack."""
    if n_tiles <= 0:
        return np.array([])
    stride = max(tile_width_px - overlap_px, 1)
    total_len = tile_width_px + (n_tiles - 1) * stride
    out = np.zeros(total_len, dtype=np.float64)
    weight = np.zeros(total_len, dtype=np.float64)

    for i in range(n_tiles):
        start = i * stride
        end = start + tile_width_px
        tile = np.full(tile_width_px, base_density, dtype=np.float64)
        if feathered:
            mask = np.ones(tile_width_px, dtype=np.float64)
            if i > 0:
                mask[:overlap_px] = np.linspace(0.0, 1.0, overlap_px)
            if i < n_tiles - 1:
                mask[-overlap_px:] = np.linspace(1.0, 0.0, overlap_px)
            out[start:end] += tile * mask
            weight[start:end] += mask
        else:
            out[start:end] += tile

    if feathered:
        return out / np.clip(weight, 1e-9, None)
    return out


def naive_tile_sum(tiles: list[np.ndarray]) -> np.ndarray:
    """Naive overlap without feathering — shows seam stripes."""
    out = np.zeros_like(tiles[0], dtype=np.float64)
    for tile in tiles:
        out += tile
    return out / max(len(tiles), 1)
