from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class DosimetryParams:
    nominal_standoff_mm: float = 150.0
    rayleigh_range_mm: float = 2.0
    nominal_spot_area_mm2: float = 0.25
    fluence_tolerance_pct: float = 10.0


def focus_term(standoff_delta_mm: float, z_r_mm: float) -> float:
    """Gaussian beam focus correction vs nominal standoff."""
    if z_r_mm <= 0:
        return 1.0
    return 1.0 / (1.0 + (standoff_delta_mm / z_r_mm) ** 2)


def effective_spot_area_mm2(
    nominal_area_mm2: float,
    standoff_delta_mm: float,
    incidence_deg: float,
    z_r_mm: float,
) -> float:
    theta = math.radians(incidence_deg)
    cos_t = max(math.cos(theta), 1e-6)
    focus = focus_term(standoff_delta_mm, z_r_mm)
    return nominal_area_mm2 * focus / cos_t


def effective_fluence(
    pulse_energy_j: float,
    standoff_delta_mm: float,
    incidence_deg: float,
    params: DosimetryParams | None = None,
) -> float:
    p = params or DosimetryParams()
    area = effective_spot_area_mm2(
        p.nominal_spot_area_mm2,
        standoff_delta_mm,
        incidence_deg,
        p.rayleigh_range_mm,
    )
    return pulse_energy_j / max(area, 1e-9)


def command_energy_for_target_fluence(
    target_fluence_j_mm2: float,
    standoff_delta_mm: float,
    incidence_deg: float,
    params: DosimetryParams | None = None,
) -> float:
    p = params or DosimetryParams()
    area = effective_spot_area_mm2(
        p.nominal_spot_area_mm2,
        standoff_delta_mm,
        incidence_deg,
        p.rayleigh_range_mm,
    )
    return target_fluence_j_mm2 * area


def fluence_map_on_mesh(
    vertices: np.ndarray,
    normals: np.ndarray,
    beam_origin: np.ndarray,
    beam_direction: np.ndarray,
    pulse_energy_j: float,
    params: DosimetryParams | None = None,
) -> np.ndarray:
    """Per-vertex effective fluence for a single beam pose."""
    p = params or DosimetryParams()
    beam_dir = beam_direction / (np.linalg.norm(beam_direction) + 1e-9)
    to_surface = vertices - beam_origin
    standoff = np.einsum("ij,j->i", to_surface, beam_dir)
    standoff_delta = standoff - p.nominal_standoff_mm
    cos_inc = np.clip(np.einsum("ij,j->i", normals, -beam_dir), -1.0, 1.0)
    incidence_deg = np.degrees(np.arccos(cos_inc))
    fluence = np.zeros(len(vertices))
    for i in range(len(vertices)):
        fluence[i] = effective_fluence(
            pulse_energy_j, float(standoff_delta[i]), float(incidence_deg[i]), p
        )
    return fluence
