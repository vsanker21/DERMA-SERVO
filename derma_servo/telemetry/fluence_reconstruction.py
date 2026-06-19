from __future__ import annotations

import numpy as np

from derma_servo.sim.dosimetry import DosimetryParams, effective_fluence
from derma_servo.telemetry.schema import PulseRecord, SessionTelemetry


def reconstruct_fluence_map_1d(
    pulses: list[PulseRecord],
    grid_size: int,
    galvo_to_index_scale: float = 1.0,
) -> np.ndarray:
    """Accumulate delivered fluence onto a 1D grid from galvo commands."""
    field = np.zeros(grid_size, dtype=np.float64)
    counts = np.zeros(grid_size, dtype=np.float64)
    params = DosimetryParams()
    for p in pulses:
        idx = int((p.galvo_x + 1) * 0.5 * (grid_size - 1) * galvo_to_index_scale)
        idx = int(np.clip(idx, 0, grid_size - 1))
        f = effective_fluence(p.energy_measured_j, p.standoff_mm - 150.0, p.incidence_deg, params)
        field[idx] += f
        counts[idx] += 1.0
    mask = counts > 0
    field[mask] /= counts[mask]
    return field


def reconstruct_from_session(session: SessionTelemetry, grid_size: int = 256) -> np.ndarray:
    return reconstruct_fluence_map_1d(session.pulses, grid_size)


def fluence_cv_pct(field: np.ndarray, mask: np.ndarray | None = None) -> float:
    data = field if mask is None else field[mask]
    data = data[data > 0]
    if data.size == 0:
        return float("inf")
    return float(np.std(data) / np.mean(data) * 100.0)
