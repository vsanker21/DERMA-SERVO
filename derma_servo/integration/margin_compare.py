from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from derma_servo.integration.cohort_eval import run_isic_cohort_eval

logger = logging.getLogger(__name__)


def compare_margin_modes(
    checkpoint: Path,
    public_root: Path,
    output_dir: Path,
    device: str | None = None,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
    max_samples: int | None = 500,
    calibration_base: dict | None = None,
) -> dict:
    """Compare fixed vs adaptive conservative margin on the same cohort."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cal_base = calibration_base or {}

    fixed_cal = {**cal_base, "adaptive_margin": False}
    adaptive_cal = {**cal_base, "adaptive_margin": True}

    logger.info("Margin compare: fixed 2.7mm erosion")
    fixed = run_isic_cohort_eval(
        checkpoint,
        public_root,
        output_dir / "fixed_margin",
        device=device,
        confidence_threshold=confidence_threshold,
        variance_threshold=variance_threshold,
        max_samples=max_samples,
        calibration=fixed_cal,
    )

    logger.info("Margin compare: adaptive erosion")
    adaptive = run_isic_cohort_eval(
        checkpoint,
        public_root,
        output_dir / "adaptive_margin",
        device=device,
        confidence_threshold=confidence_threshold,
        variance_threshold=variance_threshold,
        max_samples=max_samples,
        calibration=adaptive_cal,
    )

    report = {
        "fixed_margin": fixed,
        "adaptive_margin": adaptive,
        "delta_authorization_rate": adaptive["authorization_rate"] - fixed["authorization_rate"],
        "delta_n_authorized": adaptive["n_authorized"] - fixed["n_authorized"],
        "recommendation": "adaptive"
        if adaptive["authorization_rate"] > fixed["authorization_rate"]
        else "fixed",
    }
    with (output_dir / "margin_compare.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(
        "Margin compare: fixed=%.1f%% adaptive=%.1f%% (+%d authorized)",
        100 * fixed["authorization_rate"],
        100 * adaptive["authorization_rate"],
        report["delta_n_authorized"],
    )
    return report
