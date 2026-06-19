from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from derma_servo.hardware.cobot_adapter import Pose6D, SimulatedCobotBackend, create_backend
from derma_servo.sim.dosimetry import DosimetryParams, command_energy_for_target_fluence
from derma_servo.sim.mesh_utils import generate_curved_surface
from derma_servo.sim.planner import plan_tiles_on_surface
from derma_servo.telemetry.fluence_reconstruction import reconstruct_fluence_map_1d
from derma_servo.telemetry.schema import (
    PulseRecord,
    SessionTelemetry,
    new_session_id,
    plan_hash_from_tiles,
)

logger = logging.getLogger(__name__)


def _galvo_raster_pulses(
    n_pulses: int,
    tile_idx: int,
    energy_j: float,
    standoff_mm: float,
    incidence_deg: float,
) -> list[PulseRecord]:
    """Simulate galvo raster within one tile."""
    pulses = []
    t0 = time.time() * 1000
    for j in range(n_pulses):
        gx = -1.0 + 2.0 * (j / max(n_pulses - 1, 1))
        gy = 0.1 * np.sin(j * 0.3)
        pulses.append(
            PulseRecord(
                timestamp_ms=t0 + j * 2.0,
                galvo_x=float(gx),
                galvo_y=float(gy),
                energy_cmd_j=energy_j,
                energy_measured_j=energy_j * (1.0 + np.random.default_rng(j).normal(0, 0.02)),
                standoff_mm=standoff_mm,
                incidence_deg=incidence_deg,
                surface_element_id=tile_idx * 1000 + j,
            )
        )
    return pulses


class PhantomCaptureRig:
    """
    Bench/phantom telemetry capture rig.
    Logs plan → galvo commands → per-pulse energy → delivered fluence map.
    """

    def __init__(
        self,
        output_dir: Path,
        backend: str = "sim",
        robot_ip: str = "192.168.0.10",
        nominal_standoff_mm: float = 150.0,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.backend = create_backend(
            backend,
            robot_ip=robot_ip,
            nominal_standoff_mm=nominal_standoff_mm,
        )
        self.dosimetry = DosimetryParams(nominal_standoff_mm=nominal_standoff_mm)

    def run_phantom_session(
        self,
        n_tiles: int | None = None,
        pulses_per_tile: int = 32,
        patient_motion_amplitude_mm: float = 0.2,
        extra_metadata: dict | None = None,
    ) -> Path:
        session_id = new_session_id()
        self.backend.connect()

        x, y, z, kappa = generate_curved_surface()
        plan = plan_tiles_on_surface(x, y, z, kappa)
        tiles = plan.tiles[:n_tiles] if n_tiles else plan.tiles

        centers = [t.center_xy for t in tiles]
        plan_hash = plan_hash_from_tiles(centers)

        session = SessionTelemetry(
            session_id=session_id,
            plan_hash=plan_hash,
            approved=True,
            approved_by="bench_operator",
            approved_at=session_id,
            metadata={
                "mode": "phantom_sim",
                "n_tiles": len(tiles),
                "pulses_per_tile": pulses_per_tile,
                **(extra_metadata or {}),
            },
        )

        all_pulses: list[PulseRecord] = []

        for i, tile in enumerate(tiles):
            motion = patient_motion_amplitude_mm * np.sin(i * 0.5)
            if isinstance(self.backend, SimulatedCobotBackend):
                self.backend.set_patient_motion_mm(float(motion))

            target = Pose6D(
                x_mm=tile.center_xy[0],
                y_mm=tile.center_xy[1],
                z_mm=self.dosimetry.nominal_standoff_mm,
                rz_deg=tile.incidence_deg,
            )
            self.backend.move_to_pose(target)
            reading = self.backend.read_standoff()

            energy = command_energy_for_target_fluence(
                plan.target_fluence_j_mm2,
                tile.standoff_delta_mm,
                tile.incidence_deg,
                self.dosimetry,
            )
            pulses = _galvo_raster_pulses(
                pulses_per_tile,
                i,
                energy,
                reading.standoff_mm,
                reading.incidence_deg,
            )
            all_pulses.extend(pulses)

        self.backend.stop()
        self.backend.disconnect()

        session.pulses = all_pulses
        session_path = self.output_dir / f"{session_id}.json"
        session.save(session_path)

        fluence_map = reconstruct_fluence_map_1d(all_pulses, grid_size=512)
        np.save(self.output_dir / f"{session_id}_fluence.npy", fluence_map)

        summary = {
            "session_id": session_id,
            "n_pulses": len(all_pulses),
            "n_tiles": len(tiles),
            "plan_hash": plan_hash,
            "fluence_cv_pct": float(np.std(fluence_map[fluence_map > 0]) / np.mean(fluence_map[fluence_map > 0]) * 100)
            if np.any(fluence_map > 0)
            else 0.0,
            "session_path": str(session_path),
        }
        with (self.output_dir / f"{session_id}_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.info("Phantom session saved: %s (%d pulses)", session_path, len(all_pulses))
        return session_path
