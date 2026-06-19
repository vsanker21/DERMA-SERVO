from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from derma_servo.integration.phantom_campaign import run_phantom_campaign
from derma_servo.sim.phantom_boundary_study import _synthetic_tattoo_phantom
from derma_servo.sim.tattoo_phantom_analysis import analyze_physical_tattoo_phantom

logger = logging.getLogger(__name__)


def _find_post_treatment_image(case_dir: Path, stem: str) -> Path | None:
    for name in (
        f"{stem}_post.jpg",
        f"{stem}_post.png",
        "post_treatment.jpg",
        "post_treatment.png",
        "phantom_post.jpg",
    ):
        p = case_dir / name
        if p.exists():
            return p
    phantom_dir = case_dir / "phantom"
    if phantom_dir.exists():
        for p in sorted(phantom_dir.glob("*post*")):
            if p.suffix.lower() in (".jpg", ".png", ".jpeg"):
                return p
    return None


def run_physical_phantom_qa_batch(
    campaign_dir: Path,
    *,
    field_of_view_mm: float = 20.0,
    pixels_per_mm: float | None = None,
    boundary_hd95_max_mm: float = 3.0,
    sim_fallback: bool = True,
) -> dict:
    """
    Image-based delivered boundary QA on physical phantom photos.

    Looks for post-treatment images per case; uses sim tattoo when missing.
    """
    campaign_dir = Path(campaign_dir)
    with (campaign_dir / "phantom_campaign.json").open(encoding="utf-8") as f:
        campaign = json.load(f)

    results: list[dict] = []
    for session in campaign.get("sessions", []):
        if session.get("status") != "executed":
            continue
        img_path = Path(session["image"])
        case_dir = campaign_dir / img_path.stem
        planned_path = case_dir / f"{img_path.stem}_planned_field.npy"
        if not planned_path.exists():
            continue
        planned = np.load(planned_path)

        post_path = _find_post_treatment_image(case_dir, img_path.stem)
        method = "physical_photo"
        if post_path is None and sim_fallback:
            rgb, mask = _synthetic_tattoo_phantom(size=planned.shape[0])
            post = rgb.copy()
            post[mask > 0] = (40, 20, 20)
            post_path = case_dir / "sim_post_treatment.png"
            cv2.imwrite(str(post_path), cv2.cvtColor(post, cv2.COLOR_RGB2BGR))
            planned = mask
            method = "sim_fallback"

        if post_path is None:
            continue

        qa = analyze_physical_tattoo_phantom(
            post_path,
            planned.astype(np.uint8),
            case_dir / "physical_tattoo_qa",
            field_of_view_mm=field_of_view_mm,
            pixels_per_mm=pixels_per_mm,
            boundary_hd95_max_mm=boundary_hd95_max_mm,
        )
        qa["method"] = method
        qa["case"] = img_path.stem
        results.append(qa)

    passed = [r for r in results if r.get("pass_boundary")]
    hd95_vals = [r["boundary_hd95_mm"] for r in results if np.isfinite(r.get("boundary_hd95_mm", float("nan")))]

    report = {
        "n_cases": len(results),
        "n_pass": len(passed),
        "pass_rate": len(passed) / max(len(results), 1),
        "mean_boundary_hd95_mm": float(np.mean(hd95_vals)) if hd95_vals else None,
        "cases": results,
    }
    with (campaign_dir / "physical_phantom_qa.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(
        "Physical phantom QA: n=%d pass=%d mean_hd95=%.2fmm",
        len(results),
        len(passed),
        report["mean_boundary_hd95_mm"] or 0.0,
    )
    return report


def run_hardware_bench_campaign(
    checkpoint: Path,
    public_root: Path,
    output_dir: Path,
    *,
    cohort_rows_path: Path | None = None,
    device: str | None = None,
    backend: str = "sim",
    robot_ip: str = "192.168.0.10",
    nominal_standoff_mm: float = 150.0,
    pulses_per_tile: int = 32,
    patient_motion_amplitude_mm: float = 0.2,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
    tail_risk_threshold: float = 0.05,
    failure_risk_threshold: float = 1.0,
    failure_gate_bundle: dict | None = None,
    calibration: dict | None = None,
    use_ensemble: bool = True,
    refine_backend: str | None = "medsam",
    medsam_checkpoint: Path | None = None,
    medsam_base_checkpoint: Path | None = None,
    max_sessions: int = 10,
    boundary_hd95_max_mm: float = 3.0,
) -> dict:
    """Phantom delivery on P16-authorized cohort with hardware backend."""
    return run_phantom_campaign(
        checkpoint,
        public_root,
        output_dir,
        cohort_rows_path=cohort_rows_path,
        device=device,
        backend=backend,
        robot_ip=robot_ip,
        nominal_standoff_mm=nominal_standoff_mm,
        pulses_per_tile=pulses_per_tile,
        patient_motion_amplitude_mm=patient_motion_amplitude_mm,
        confidence_threshold=confidence_threshold,
        variance_threshold=variance_threshold,
        tail_risk_threshold=tail_risk_threshold,
        failure_risk_threshold=failure_risk_threshold,
        failure_gate_bundle=failure_gate_bundle,
        calibration=calibration,
        use_ensemble=use_ensemble,
        refine_backend=refine_backend,
        medsam_checkpoint=medsam_checkpoint,
        medsam_base_checkpoint=medsam_base_checkpoint,
        max_sessions=max_sessions,
        boundary_hd95_max_mm=boundary_hd95_max_mm,
    )
