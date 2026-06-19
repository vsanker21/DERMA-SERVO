#!/usr/bin/env python3
"""Run P0 acceptance: dosimetry, seam-blending, servo sim, safety gate."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from derma_servo.config import load_config
from derma_servo.control.firing_gate import FiringAuthorizationGate, FiringConditions, IndependentSafetyChannel
from derma_servo.control.state_machine import OperationalStateMachine, SystemState
from derma_servo.control.visual_servo_sim import VisualServoSimulator
from derma_servo.sim.mesh_utils import generate_curved_surface
from derma_servo.sim.planner import (
    coverage_coefficient_of_variation,
    plan_tiles_on_surface,
    seam_stripe_score,
    simulate_galvo_tiles_1d,
)
from derma_servo.sim.seam_blend import naive_tile_sum
from derma_servo.synthetic.rgbd_generator import generate_rgbd_bundle
from derma_servo.telemetry.metrics import compare_feathered_vs_naive

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_p0_acceptance(config_path: Path | None = None) -> dict:
    cfg = load_config(config_path)
    out_dir = Path(cfg["paths"]["outputs"]) / "p0_acceptance"
    out_dir.mkdir(parents=True, exist_ok=True)
    acceptance = cfg.get("p0_acceptance", {})
    results = {}

    # 1. Seam blending vs naive
    feathered = simulate_galvo_tiles_1d(feathered=True)
    naive = simulate_galvo_tiles_1d(feathered=False)
    cv_feather = coverage_coefficient_of_variation(feathered)
    cv_naive = coverage_coefficient_of_variation(naive)
    stripe_feather = seam_stripe_score(feathered)
    stripe_naive = seam_stripe_score(naive)
    results["seam_blending"] = {
        **compare_feathered_vs_naive(cv_naive, cv_feather),
        "stripe_feathered": stripe_feather,
        "stripe_naive": stripe_naive,
        "pass_cv": cv_feather <= acceptance.get("fluence_cv_max_pct", 10.0),
        "pass_stripe": stripe_feather <= acceptance.get("seam_stripe_score_max", 0.15),
    }

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(naive, label=f"naive CV={cv_naive:.1f}%")
    ax[0].plot(feathered, label=f"feathered CV={cv_feather:.1f}%")
    ax[0].set_title("Tile density profiles")
    ax[0].legend()
    ax[1].bar(["naive", "feathered"], [stripe_naive, stripe_feather])
    ax[1].set_title("Seam stripe score (lower=better)")
    fig.tight_layout()
    fig.savefig(out_dir / "seam_blending_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Curved surface tiling
    x, y, z, kappa = generate_curved_surface()
    plan = plan_tiles_on_surface(x, y, z, kappa)
    incidences = [t.incidence_deg for t in plan.tiles]
    results["tiling"] = {
        "n_tiles": len(plan.tiles),
        "mean_incidence_deg": float(np.mean(incidences)) if incidences else 0.0,
        "max_incidence_deg": float(np.max(incidences)) if incidences else 0.0,
        "pass_incidence": float(np.max(incidences)) <= acceptance.get("incidence_mean_max_deg", 5.0)
        if incidences
        else True,
    }

    # 3. Visual servo simulation under motion
    servo = VisualServoSimulator(
        nominal_standoff_mm=cfg["dosimetry"]["nominal_standoff_mm"],
        standoff_tol_mm=cfg["dosimetry"]["standoff_tolerance_mm"],
        incidence_tol_deg=cfg["dosimetry"]["incidence_tolerance_deg"],
    )
    t = np.linspace(0, 10, 1000)
    motion = 0.3 * np.sin(2 * np.pi * 0.5 * t)
    measured = 150.0 + motion + np.random.default_rng(0).normal(0, 0.05, len(t))
    for i in range(len(t)):
        servo.step(float(measured[i]), float(abs(motion[i]) * 2), patient_motion_mm=float(motion[i]))
    results["visual_servo"] = {
        "standoff_rms_mm": servo.rms_standoff_error(),
        "pass_standoff": servo.rms_standoff_error() <= acceptance.get("standoff_rms_max_mm", 0.5),
        "pause_fire_ratio": float(
            np.mean([servo.should_pause_fire(m) for m in motion])
        ),
    }

    # 4. Safety gate + state machine
    gate = FiringAuthorizationGate(confidence_threshold=cfg["safety"]["perception_confidence_threshold"])
    safety = IndependentSafetyChannel()
    ok = gate.evaluate(
        FiringConditions(
            surgeon_deadman=True,
            plan_approved=True,
            standoff_in_tol=True,
            incidence_in_tol=True,
            inside_treatment_field=True,
            outside_no_fire_geofence=True,
            perception_confidence=0.92,
        )
    )
    authorized = safety.authorize(ok)
    fsm = OperationalStateMachine()
    for ev in ("start", "scan_done", "plan_ready", "approved", "arm", "acquire_lock", "in_tolerance"):
        fsm.transition(ev)
    results["safety"] = {
        "firing_gate_ok": ok,
        "safety_channel_authorized": authorized,
        "fsm_at_firing": fsm.state == SystemState.FIRING,
        "fsm_emission_allowed": fsm.is_emission_allowed(),
    }

    # 5. Synthetic dataset generation
    synth_dir = Path(cfg["paths"]["synthetic"])
    n_synth = generate_rgbd_bundle(synth_dir, n_samples=16, seed=42)
    results["synthetic"] = {"n_samples": len(n_synth)}

    results["overall_pass"] = all(
        [
            results["seam_blending"]["pass_cv"],
            results["seam_blending"]["pass_stripe"],
            results["tiling"]["pass_incidence"],
            results["visual_servo"]["pass_standoff"],
            results["safety"]["fsm_emission_allowed"],
        ]
    )

    report_path = out_dir / "p0_acceptance_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("P0 acceptance overall_pass=%s report=%s", results["overall_pass"], report_path)
    return results


if __name__ == "__main__":
    run_p0_acceptance()
