from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

CLINICAL_TAIL_GRID = [round(t, 3) for t in np.linspace(0.05, 0.12, 15)]


def _authorized_subset(
    per_case: list[dict],
    *,
    confidence_threshold: float,
    variance_threshold: float,
    tail_risk_threshold: float,
) -> list[dict]:
    out = []
    for r in per_case:
        if not r.get("conservative_field_ok", False):
            continue
        if float(r.get("perception_confidence", 0.0)) < confidence_threshold:
            continue
        if float(r.get("ensemble_variance") or 0.0) > variance_threshold:
            continue
        if float(r.get("tail_risk", 1.0)) > tail_risk_threshold:
            continue
        out.append(r)
    return out


def _subset_metrics(subset: list[dict]) -> dict:
    if not subset:
        return {
            "n": 0,
            "authorization_rate": 0.0,
            "mean_dice": None,
            "mean_hd95_mm": None,
            "p95_hd95_mm": None,
            "p99_hd95_mm": None,
            "mean_under_seg": None,
            "mean_assd_mm": None,
        }
    hd95 = [r["hd95_mm"] for r in subset if np.isfinite(r.get("hd95_mm", float("nan")))]
    assd = [r["assd_mm"] for r in subset if np.isfinite(r.get("assd_mm", float("nan")))]
    return {
        "n": len(subset),
        "mean_dice": float(np.mean([r["dice"] for r in subset])),
        "mean_hd95_mm": float(np.mean(hd95)) if hd95 else None,
        "p95_hd95_mm": float(np.percentile(hd95, 95)) if hd95 else None,
        "p99_hd95_mm": float(np.percentile(hd95, 99)) if hd95 else None,
        "mean_under_seg": float(np.mean([r["under_seg"] for r in subset])),
        "mean_assd_mm": float(np.mean(assd)) if assd else None,
    }


def sweep_clinical_deferral(
    per_case: list[dict],
    *,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
    tail_grid: list[float] | None = None,
    target_auth_min: float = 0.75,
    target_auth_max: float = 0.80,
    p95_limit_mm: float = 1.0,
    under_seg_limit: float = 0.03,
) -> dict:
    """
    Risk-coverage sweep over tail_risk threshold with full multi-gate AND logic.

    Rationale (selective prediction / clinical safety):
    - Boundary error concentrates in the right tail (p95/p99 HD95), not the mean.
    - Deferring high tail-risk cases removes worst-case failures before laser firing.
    - Target 75–80% authorization balances treatable throughput vs tail-bound control.
    - Metrics on the authorized subset are the clinically relevant performance claim.
    """
    n = len(per_case)
    tail_grid = tail_grid or CLINICAL_TAIL_GRID
    grid = []

    for thr in tail_grid:
        auth = _authorized_subset(
            per_case,
            confidence_threshold=confidence_threshold,
            variance_threshold=variance_threshold,
            tail_risk_threshold=thr,
        )
        metrics = _subset_metrics(auth)
        metrics.update(
            {
                "tail_risk_threshold": thr,
                "authorization_rate": len(auth) / max(n, 1),
                "n_deferred": n - len(auth),
            }
        )
        metrics["meets_p95"] = metrics["p95_hd95_mm"] is not None and metrics["p95_hd95_mm"] <= p95_limit_mm
        metrics["meets_under_seg"] = metrics["mean_under_seg"] is not None and metrics["mean_under_seg"] <= under_seg_limit
        grid.append(metrics)

    in_band = [g for g in grid if target_auth_min <= g["authorization_rate"] <= target_auth_max]
    if in_band:
        recommended = min(in_band, key=lambda g: (g["p95_hd95_mm"] or 999.0, -g["authorization_rate"]))
        selection_note = "min_p95_in_target_auth_band"
    else:
        near = sorted(grid, key=lambda g: abs(g["authorization_rate"] - (target_auth_min + target_auth_max) / 2))
        recommended = min(near[:5], key=lambda g: (g["p95_hd95_mm"] or 999.0, -g["authorization_rate"]))
        selection_note = "min_p95_nearest_target_auth"

    feasible = [g for g in grid if g["meets_p95"] and g["meets_under_seg"] and g["authorization_rate"] >= target_auth_min]
    return {
        "rationale": {
            "framework": "selective_prediction_risk_coverage",
            "target_authorization_band": [target_auth_min, target_auth_max],
            "p95_hd95_limit_mm": p95_limit_mm,
            "under_seg_limit": under_seg_limit,
            "gate_logic": "AND(confidence, variance, tail_risk, non_empty_conservative_field)",
            "interpretation": (
                "Reported boundary metrics apply only to authorized cases. "
                "Deferred cases require re-imaging, manual review, or alternative workflow."
            ),
        },
        "grid": grid,
        "recommended": recommended,
        "selection_note": selection_note,
        "feasible_points": feasible,
        "n_cohort": n,
    }


def save_deferral_report(report: dict, output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(
        "Deferral sweep: recommended tail=%.3f auth=%.1f%% p95=%.2fmm",
        report["recommended"]["tail_risk_threshold"],
        100 * report["recommended"]["authorization_rate"],
        report["recommended"]["p95_hd95_mm"] or 0.0,
    )
