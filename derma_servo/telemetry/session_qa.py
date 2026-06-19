from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from derma_servo.telemetry.fluence_reconstruction import fluence_cv_pct, reconstruct_from_session
from derma_servo.telemetry.schema import SessionTelemetry

logger = logging.getLogger(__name__)


def qa_phantom_session(
    session_path: Path,
    fluence_cv_max_pct: float = 10.0,
) -> dict:
    """Validate phantom telemetry against P0 fluence uniformity target."""
    session = SessionTelemetry.load(session_path)
    field = reconstruct_from_session(session, grid_size=512)
    active = field > 0
    cv = fluence_cv_pct(field, active)
    n_pulses = len(session.pulses)
    energies = [p.energy_measured_j for p in session.pulses]

    report = {
        "session_id": session.session_id,
        "plan_hash": session.plan_hash,
        "n_pulses": n_pulses,
        "n_tiles": session.metadata.get("n_tiles"),
        "fluence_cv_pct": cv,
        "fluence_cv_max_pct": fluence_cv_max_pct,
        "pass_fluence_cv": cv <= fluence_cv_max_pct,
        "mean_energy_j": float(np.mean(energies)) if energies else 0.0,
        "approved": session.approved,
    }
    logger.info(
        "Phantom QA %s: fluence CV=%.2f%% pass=%s",
        session.session_id,
        cv,
        report["pass_fluence_cv"],
    )
    return report


def qa_latest_session(capture_dir: Path, **kwargs) -> dict:
    sessions = sorted(capture_dir.glob("DS-*.json"))
    sessions = [p for p in sessions if not p.name.endswith("_summary.json")]
    if not sessions:
        raise FileNotFoundError(f"No phantom sessions in {capture_dir}")
    return qa_phantom_session(sessions[-1], **kwargs)
