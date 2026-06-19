from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from tqdm import tqdm

from derma_servo.integration.full_session import run_integrated_session
from derma_servo.perception.eval_segmentation import _isic_real_mask_pairs

logger = logging.getLogger(__name__)


def _authorized_pairs_from_cohort(cohort_rows_path: Path, public_root: Path) -> list[tuple[Path, Path]]:
    with cohort_rows_path.open(encoding="utf-8") as f:
        rows = json.load(f)
    authorized = {Path(r["image"]).resolve() for r in rows if r.get("fire_authorized")}
    pairs = _isic_real_mask_pairs(public_root)
    return [(ip, mp) for ip, mp in pairs if ip.resolve() in authorized]


def run_phantom_campaign(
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
    tail_risk_threshold: float = 0.35,
    failure_risk_threshold: float = 1.0,
    failure_gate_bundle: dict | None = None,
    calibration: dict | None = None,
    use_ensemble: bool = True,
    refine_backend: str | None = None,
    medsam_checkpoint: Path | None = None,
    medsam_base_checkpoint: Path | None = None,
    max_sessions: int = 15,
    boundary_hd95_max_mm: float = 3.0,
) -> dict:
    """Run bench + phantom + boundary QA on authorized cohort cases."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if cohort_rows_path and cohort_rows_path.exists():
        pairs = _authorized_pairs_from_cohort(cohort_rows_path, public_root)[:max_sessions]
    else:
        pairs = _isic_real_mask_pairs(public_root)[:max_sessions]

    sessions: list[dict] = []
    for img_path, mask_path in tqdm(pairs, desc="Phantom campaign"):
        case_dir = output_dir / img_path.stem
        result = run_integrated_session(
            img_path,
            checkpoint,
            case_dir,
            device=device,
            gt_mask_path=mask_path,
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
            execute_bench=True,
            execute_phantom=True,
            boundary_hd95_max_mm=boundary_hd95_max_mm,
        )
        sessions.append(result)

    executed = [s for s in sessions if s.get("status") == "executed"]
    blocked = [s for s in sessions if s.get("status") == "blocked"]
    with_boundary = [s for s in executed if s.get("boundary_qa")]
    passed_boundary = [s for s in with_boundary if s["boundary_qa"].get("pass_boundary")]

    hd95_vals = [s["boundary_qa"]["boundary_hd95_mm"] for s in with_boundary]
    assd_vals = [s["boundary_qa"]["boundary_assd_mm"] for s in with_boundary]
    cv_vals = [s["phantom_qa"]["fluence_cv_pct"] for s in executed if s.get("phantom_qa")]

    report = {
        "n_attempted": len(sessions),
        "n_executed": len(executed),
        "n_blocked": len(blocked),
        "n_with_boundary_qa": len(with_boundary),
        "n_boundary_pass": len(passed_boundary),
        "boundary_pass_rate": len(passed_boundary) / max(len(with_boundary), 1),
        "mean_boundary_hd95_mm": float(np.mean(hd95_vals)) if hd95_vals else None,
        "mean_boundary_assd_mm": float(np.mean(assd_vals)) if assd_vals else None,
        "mean_fluence_cv_pct": float(np.mean(cv_vals)) if cv_vals else None,
        "sessions": sessions,
    }
    with (output_dir / "phantom_campaign.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(
        "Phantom campaign: executed=%d boundary_pass=%d/%d mean_hd95=%.2fmm",
        len(executed),
        len(passed_boundary),
        len(with_boundary),
        report["mean_boundary_hd95_mm"] or 0.0,
    )
    return report
