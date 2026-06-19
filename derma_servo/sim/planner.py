from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from derma_servo.sim.dosimetry import DosimetryParams, command_energy_for_target_fluence
from derma_servo.sim.mesh_utils import generate_curved_surface, height_field_to_mesh, tile_size_from_curvature
from derma_servo.sim.seam_blend import blend_1d_tiles_concatenated


@dataclass
class TilePlan:
    center_xy: tuple[float, float]
    size_mm: float
    beam_origin: np.ndarray
    beam_direction: np.ndarray
    standoff_delta_mm: float
    incidence_deg: float
    pulse_energy_j: float


@dataclass
class CoveragePlan:
    tiles: list[TilePlan] = field(default_factory=list)
    target_fluence_j_mm2: float = 1.0
    field_mask: np.ndarray | None = None


def compute_beam_pose_for_point(
    point: np.ndarray,
    normal: np.ndarray,
    nominal_standoff_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = normal / (np.linalg.norm(normal) + 1e-9)
    origin = point + n * nominal_standoff_mm
    direction = -n
    return origin, direction


def plan_tiles_on_surface(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    kappa: np.ndarray,
    target_fluence: float = 1.0,
    min_tile_mm: float = 8.0,
    max_tile_mm: float = 25.0,
    nominal_standoff_mm: float = 150.0,
    params: DosimetryParams | None = None,
) -> CoveragePlan:
    p = params or DosimetryParams(nominal_standoff_mm=nominal_standoff_mm)
    vertices, _, normals = height_field_to_mesh(x, y, z)
    tile_sizes = tile_size_from_curvature(kappa, min_tile_mm, max_tile_mm)

    tiles: list[TilePlan] = []
    h, w = z.shape
    step = max(int(w * min_tile_mm / (x.max() - x.min())), 2)
    for i in range(0, h - step, step):
        for j in range(0, w - step, step):
            ci, cj = i + step // 2, j + step // 2
            idx = ci * w + cj
            if idx >= len(vertices):
                continue
            pt = vertices[idx]
            nrm = normals[idx]
            size = float(tile_sizes[ci, cj])
            origin, direction = compute_beam_pose_for_point(pt, nrm, nominal_standoff_mm)
            cos_inc = np.clip(np.dot(nrm, -direction), 0.0, 1.0)
            incidence_deg = float(np.degrees(np.arccos(cos_inc)))
            standoff_delta = 0.0  # by construction at nominal
            energy = command_energy_for_target_fluence(
                target_fluence, standoff_delta, incidence_deg, p
            )
            tiles.append(
                TilePlan(
                    center_xy=(float(x[ci, cj]), float(y[ci, cj])),
                    size_mm=size,
                    beam_origin=origin,
                    beam_direction=direction,
                    standoff_delta_mm=standoff_delta,
                    incidence_deg=incidence_deg,
                    pulse_energy_j=energy,
                )
            )
    return CoveragePlan(tiles=tiles, target_fluence_j_mm2=target_fluence)


def simulate_galvo_tiles_1d(
    n_tiles: int = 6,
    tile_width_px: int = 40,
    overlap_px: int = 8,
    base_density: float = 1.0,
    feathered: bool = True,
) -> np.ndarray:
    if not feathered:
        return simulate_galvo_tiles_1d_naive(
            n_tiles, tile_width_px, overlap_px, base_density
        )
    return blend_1d_tiles_concatenated(
        n_tiles, tile_width_px, overlap_px, base_density, feathered=True
    )


def simulate_galvo_tiles_1d_naive(
    n_tiles: int = 6,
    tile_width_px: int = 40,
    overlap_px: int = 8,
    base_density: float = 1.0,
) -> np.ndarray:
    return blend_1d_tiles_concatenated(
        n_tiles, tile_width_px, overlap_px, base_density, feathered=False
    )


def coverage_coefficient_of_variation(density_map: np.ndarray, mask: np.ndarray | None = None) -> float:
    data = density_map if mask is None else density_map[mask]
    data = data[np.isfinite(data)]
    if data.size == 0:
        return float("inf")
    mean = float(np.mean(data))
    if mean <= 0:
        return float("inf")
    return float(np.std(data) / mean * 100.0)


def seam_stripe_score(density_map: np.ndarray) -> float:
    """Gradient magnitude at seams — lower is better."""
    grad = np.abs(np.gradient(density_map.astype(np.float64)))
    if isinstance(grad, tuple):
        grad = np.hypot(grad[0], grad[1])
    return float(np.mean(grad) / (np.mean(density_map) + 1e-9))
