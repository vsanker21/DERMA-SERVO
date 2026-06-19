from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def _block_reasons(
    row: dict,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
    tail_risk_threshold: float = 0.35,
    failure_risk_threshold: float = 1.0,
) -> list[str]:
    reasons: list[str] = []
    conf = float(row.get("perception_confidence", 0.0))
    var = float(row.get("ensemble_variance") or 0.0)
    tail = float(row.get("tail_risk") or 0.0)
    failure = float(row.get("failure_risk") or 0.0)
    coverage = float(row.get("field_coverage_pct") or 0.0)
    tiles = int(row.get("n_active_tiles") or 0)

    if coverage <= 0.0 or tiles == 0:
        reasons.append("empty_conservative_field")
    if conf < confidence_threshold:
        reasons.append("low_confidence")
    if var > variance_threshold:
        reasons.append("high_variance")
    if tail > tail_risk_threshold:
        reasons.append("tail_risk")
    if failure > failure_risk_threshold:
        reasons.append("failure_risk")
    return reasons or ["unknown"]


def analyze_cohort_rows(
    cohort_rows_path: Path,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
    tail_risk_threshold: float = 0.35,
    failure_risk_threshold: float = 1.0,
) -> dict:
    """Stratified stats and block-reason breakdown from cohort_rows.json."""
    with cohort_rows_path.open(encoding="utf-8") as f:
        rows = json.load(f)

    has_variance = any("ensemble_variance" in r for r in rows)
    gt_dices = [r["gt_dice"] for r in rows if r.get("gt_dice") is not None]
    authorized = [r for r in rows if r.get("fire_authorized")]
    blocked = [r for r in rows if not r.get("fire_authorized")]

    def _bin_stats(subset: list[dict]) -> dict:
        d = [r["gt_dice"] for r in subset if r.get("gt_dice") is not None]
        return {
            "n": len(subset),
            "mean_gt_dice": float(np.mean(d)) if d else None,
            "mean_confidence": float(np.mean([r["perception_confidence"] for r in subset]))
            if subset
            else None,
            "mean_variance": float(np.mean([float(r.get("ensemble_variance") or 0.0) for r in subset]))
            if subset and has_variance
            else None,
        }

    low_conf = [r for r in rows if r["perception_confidence"] < confidence_threshold]
    mid_conf = [r for r in rows if confidence_threshold <= r["perception_confidence"] < 0.92]
    high_conf = [r for r in rows if r["perception_confidence"] >= 0.92]

    blocked_breakdown: dict[str, int] = {
        "low_confidence": 0,
        "high_variance": 0,
        "empty_conservative_field": 0,
        "tail_risk": 0,
        "failure_risk": 0,
        "both_conf_and_variance": 0,
    }
    blocked_details: list[dict] = []
    for r in blocked:
        reasons = _block_reasons(
            r,
            confidence_threshold,
            variance_threshold,
            tail_risk_threshold,
            failure_risk_threshold,
        )
        blocked_details.append(
            {
                "image": r["image"],
                "perception_confidence": r["perception_confidence"],
                "ensemble_variance": r.get("ensemble_variance"),
                "field_coverage_pct": r.get("field_coverage_pct"),
                "n_active_tiles": r.get("n_active_tiles"),
                "gt_dice": r.get("gt_dice"),
                "block_reasons": reasons,
            }
        )
        has_lc = "low_confidence" in reasons
        has_hv = "high_variance" in reasons
        has_empty = "empty_conservative_field" in reasons
        has_tail = "tail_risk" in reasons
        has_failure = "failure_risk" in reasons
        if has_lc and has_hv:
            blocked_breakdown["both_conf_and_variance"] += 1
        elif has_lc:
            blocked_breakdown["low_confidence"] += 1
        elif has_hv:
            blocked_breakdown["high_variance"] += 1
        if has_empty:
            blocked_breakdown["empty_conservative_field"] += 1
        if has_tail:
            blocked_breakdown["tail_risk"] += 1
        if has_failure:
            blocked_breakdown["failure_risk"] += 1

    report = {
        "n_total": len(rows),
        "n_authorized": len(authorized),
        "n_blocked": len(blocked),
        "authorization_rate": len(authorized) / max(len(rows), 1),
        "mean_gt_dice": float(np.mean(gt_dices)) if gt_dices else None,
        "mean_gt_dice_authorized": float(np.mean([r["gt_dice"] for r in authorized if r.get("gt_dice")]))
        if authorized
        else None,
        "mean_gt_dice_blocked": float(np.mean([r["gt_dice"] for r in blocked if r.get("gt_dice")]))
        if blocked
        else None,
        "confidence_bins": {
            "below_threshold": _bin_stats(low_conf),
            "mid_085_092": _bin_stats(mid_conf),
            "high_ge_092": _bin_stats(high_conf),
        },
        "blocked_breakdown": blocked_breakdown,
        "blocked_details": blocked_details,
        "thresholds": {
            "confidence_threshold": confidence_threshold,
            "variance_threshold": variance_threshold,
            "tail_risk_threshold": tail_risk_threshold,
            "failure_risk_threshold": failure_risk_threshold,
        },
        "legacy_blocked_reason_low_confidence": sum(
            1 for r in blocked if r["perception_confidence"] < confidence_threshold
        ),
    }
    logger.info(
        "Cohort analysis: n=%d auth=%.1f%% blocked=%d (var=%d conf=%d empty=%d)",
        report["n_total"],
        report["authorization_rate"] * 100,
        report["n_blocked"],
        blocked_breakdown["high_variance"] + blocked_breakdown["both_conf_and_variance"],
        blocked_breakdown["low_confidence"] + blocked_breakdown["both_conf_and_variance"],
        blocked_breakdown["empty_conservative_field"],
    )
    return report


def gate_threshold_sensitivity(
    cohort_rows_path: Path,
    confidence_grid: list[float] | None = None,
    variance_grid: list[float] | None = None,
    tail_risk_grid: list[float] | None = None,
) -> dict:
    """
    Sweep confidence/variance/tail thresholds to recommend operating point.
    Uses raw row metrics + field coverage (ignores prior fire_authorized).
    """
    with cohort_rows_path.open(encoding="utf-8") as f:
        rows = json.load(f)

    confidence_grid = confidence_grid or [0.80, 0.82, 0.85, 0.87, 0.90]
    variance_grid = variance_grid or [0.01, 0.015, 0.02, 0.025, 0.03, 0.04]
    tail_risk_grid = tail_risk_grid or [0.20, 0.25, 0.30, 0.35, 0.40]

    grid_results = []
    for conf_t in confidence_grid:
        for var_t in variance_grid:
            for tail_t in tail_risk_grid:
                authorized = 0
                for r in rows:
                    coverage = float(r.get("field_coverage_pct") or 0.0)
                    tiles = int(r.get("n_active_tiles") or 0)
                    if coverage <= 0 or tiles == 0:
                        continue
                    if (
                        float(r["perception_confidence"]) >= conf_t
                        and float(r.get("ensemble_variance") or 0.0) <= var_t
                        and float(r.get("tail_risk") or 0.0) <= tail_t
                    ):
                        authorized += 1
                rate = authorized / max(len(rows), 1)
                grid_results.append(
                    {
                        "confidence_threshold": conf_t,
                        "variance_threshold": var_t,
                        "tail_risk_threshold": tail_t,
                        "n_authorized": authorized,
                        "authorization_rate": rate,
                    }
                )

    at_target = [g for g in grid_results if g["authorization_rate"] >= 0.85]
    recommended = (
        max(at_target, key=lambda g: g["tail_risk_threshold"])
        if at_target
        else None
    )

    current = next(
        (
            g
            for g in grid_results
            if g["confidence_threshold"] == 0.85
            and g["variance_threshold"] == 0.02
            and g["tail_risk_threshold"] == 0.35
        ),
        None,
    )

    return {
        "grid": grid_results,
        "current_operating_point": current,
        "recommended_operating_point": recommended,
        "note": "Recommended = highest tail tolerance with auth rate >= 85%",
    }
