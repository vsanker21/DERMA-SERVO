from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def tail_risk_score(
    mean_prob: np.ndarray,
    var_map: np.ndarray,
    lesion_diameter_mm: float,
    conservative_margin_mm: float,
    *,
    small_lesion_mm: float = 6.0,
) -> float:
    """
    Per-case tail-risk proxy (no GT at runtime).

    Rationale: small lesions + high variance + thin remaining margin correlate with
    high p95 HD95 in cohort analysis — defer before firing.
    """
    field = mean_prob > 0.5
    if field.any():
        conf = float(mean_prob[field].mean())
        var = float(var_map[field].mean())
    else:
        conf = float(mean_prob.mean())
        var = float(var_map.mean())

    size_factor = float(np.clip(small_lesion_mm / max(lesion_diameter_mm, 1e-3), 1.0, 3.0))
    margin_factor = float(np.clip(conservative_margin_mm / max(lesion_diameter_mm / 2, 0.5), 0.5, 2.0))
    risk = (1.0 - conf) * 2.0 + var * 8.0 + (size_factor - 1.0) + (margin_factor - 1.0) * 0.5
    return float(np.clip(risk, 0.0, 1.0))


def passes_tail_risk_gate(
    risk_score: float,
    *,
    max_tail_risk: float = 0.35,
    p95_hd95_mm: float | None = None,
    p95_limit_mm: float = 1.0,
    under_seg_rate: float | None = None,
    under_seg_limit: float = 0.03,
) -> tuple[bool, list[str]]:
    """Cohort-level or pre-computed tail criteria for hardening acceptance."""
    reasons = []
    if risk_score > max_tail_risk:
        reasons.append("high_tail_risk")
    if p95_hd95_mm is not None and p95_hd95_mm > p95_limit_mm:
        reasons.append("p95_hd95_exceeded")
    if under_seg_rate is not None and under_seg_rate > under_seg_limit:
        reasons.append("under_segmentation_exceeded")
    return len(reasons) == 0, reasons


def calibrate_tail_threshold(
    per_case: list[dict],
    *,
    p95_limit_mm: float = 1.0,
    under_seg_limit: float = 0.03,
    min_auth_rate: float = 0.85,
    threshold_grid: list[float] | None = None,
) -> dict:
    """
    Sweep tail_risk thresholds; pick operating point where authorized-subset
    p95 HD95 meets limit while preserving minimum authorization rate.
    """
    if not per_case:
        return {
            "recommended_threshold": 0.35,
            "grid": [],
            "authorized_metrics": None,
            "note": "empty_cohort",
        }

    threshold_grid = threshold_grid or [
        round(t, 3) for t in list(np.linspace(0.05, 0.12, 15)) + list(np.linspace(0.14, 0.40, 10))
    ]
    n = len(per_case)
    grid = []

    for thr in threshold_grid:
        auth = [r for r in per_case if float(r.get("tail_risk", 1.0)) <= thr]
        if not auth:
            continue
        hd95 = [r["hd95_mm"] for r in auth if np.isfinite(r.get("hd95_mm", float("nan")))]
        under = [r["under_seg"] for r in auth]
        grid.append(
            {
                "tail_risk_threshold": thr,
                "n_authorized": len(auth),
                "authorization_rate": len(auth) / n,
                "p95_hd95_mm": float(np.percentile(hd95, 95)) if hd95 else None,
                "mean_hd95_mm": float(np.mean(hd95)) if hd95 else None,
                "mean_under_seg": float(np.mean(under)) if under else None,
                "mean_dice": float(np.mean([r["dice"] for r in auth])) if auth else None,
            }
        )

    feasible = [
        g
        for g in grid
        if g["authorization_rate"] >= min_auth_rate
        and g["p95_hd95_mm"] is not None
        and g["p95_hd95_mm"] <= p95_limit_mm
        and (g["mean_under_seg"] or 1.0) <= under_seg_limit
    ]
    if feasible:
        recommended = max(feasible, key=lambda g: g["authorization_rate"])
        note = "feasible_tail_gate"
    else:
        at_min_auth = [g for g in grid if g["authorization_rate"] >= min_auth_rate]
        if at_min_auth:
            recommended = min(
                at_min_auth,
                key=lambda g: (g["p95_hd95_mm"] or 999.0, -g["authorization_rate"]),
            )
            note = "best_p95_at_min_auth"
        else:
            recommended = max(grid, key=lambda g: g["authorization_rate"]) if grid else None
            note = "max_auth_fallback"

    auth_at_rec = []
    rec_thr = recommended["tail_risk_threshold"] if recommended else 0.35
    if recommended:
        auth_at_rec = [r for r in per_case if float(r.get("tail_risk", 1.0)) <= rec_thr]

    hd95_auth = [
        r["hd95_mm"] for r in auth_at_rec if np.isfinite(r.get("hd95_mm", float("nan")))
    ]
    return {
        "recommended_threshold": rec_thr,
        "note": note,
        "grid": grid,
        "authorized_metrics": {
            "n_authorized": len(auth_at_rec),
            "authorization_rate": len(auth_at_rec) / n,
            "p95_hd95_mm": float(np.percentile(hd95_auth, 95)) if hd95_auth else None,
            "mean_hd95_mm": float(np.mean(hd95_auth)) if hd95_auth else None,
            "mean_under_seg": float(np.mean([r["under_seg"] for r in auth_at_rec]))
            if auth_at_rec
            else None,
            "mean_dice": float(np.mean([r["dice"] for r in auth_at_rec])) if auth_at_rec else None,
        },
    }
