from __future__ import annotations

import logging

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from derma_servo.clinical.deferral_analysis import _subset_metrics
from derma_servo.clinical.failure_gate import build_feature_matrix

logger = logging.getLogger(__name__)


def cross_validated_failure_risks(per_case: list[dict], cv_folds: int = 5) -> np.ndarray:
    x, y = build_feature_matrix(per_case)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            ),
        ]
    )
    return cross_val_predict(
        pipe,
        x,
        y,
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
        method="predict_proba",
    )[:, 1]


def _authorized_with_failure_gate(
    per_case: list[dict],
    *,
    confidence_threshold: float,
    variance_threshold: float,
    tail_risk_threshold: float,
    failure_risk_threshold: float,
    failure_key: str = "failure_risk",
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
        if float(r.get(failure_key, 1.0)) > failure_risk_threshold:
            continue
        out.append(r)
    return out


def sweep_failure_aware_deferral(
    per_case: list[dict],
    *,
    confidence_threshold: float = 0.85,
    variance_threshold: float = 0.02,
    tail_risk_threshold: float = 0.05,
    failure_grid: list[float] | None = None,
    target_mean_dice: float = 0.95,
    target_auth_min: float = 0.60,
    p95_limit_mm: float = 1.0,
    under_seg_limit: float = 0.03,
    failure_key: str = "failure_risk",
) -> dict:
    """
    Sweep failure_risk threshold with clinical gates fixed.

    Rationale: tail_risk alone is weakly correlated with Dice failures; a supervised
    failure predictor on runtime features targets error modes that drive low mean Dice.
    """
    n = len(per_case)
    failure_grid = failure_grid or [round(t, 2) for t in np.linspace(0.15, 0.85, 15)]
    grid = []

    for f_thr in failure_grid:
        auth = _authorized_with_failure_gate(
            per_case,
            confidence_threshold=confidence_threshold,
            variance_threshold=variance_threshold,
            tail_risk_threshold=tail_risk_threshold,
            failure_risk_threshold=f_thr,
            failure_key=failure_key,
        )
        metrics = _subset_metrics(auth)
        metrics.update(
            {
                "failure_risk_threshold": f_thr,
                "tail_risk_threshold": tail_risk_threshold,
                "authorization_rate": len(auth) / max(n, 1),
                "n_deferred": n - len(auth),
            }
        )
        metrics["meets_mean_dice"] = metrics["mean_dice"] is not None and metrics["mean_dice"] >= target_mean_dice
        metrics["meets_p95"] = metrics["p95_hd95_mm"] is not None and metrics["p95_hd95_mm"] <= p95_limit_mm
        metrics["meets_under_seg"] = (
            metrics["mean_under_seg"] is not None and metrics["mean_under_seg"] <= under_seg_limit
        )
        grid.append(metrics)

    dice_feasible = [g for g in grid if g["meets_mean_dice"] and g["authorization_rate"] >= target_auth_min]
    if dice_feasible:
        recommended = max(dice_feasible, key=lambda g: g["authorization_rate"])
        note = "mean_dice_target_with_min_auth"
    else:
        p95_feasible = [g for g in grid if g["meets_p95"] and g["authorization_rate"] >= target_auth_min]
        if p95_feasible:
            recommended = max(p95_feasible, key=lambda g: (g["mean_dice"] or 0.0, g["authorization_rate"]))
            note = "p95_target_fallback"
        else:
            recommended = max(
                grid,
                key=lambda g: (g["mean_dice"] or 0.0, -(g["p95_hd95_mm"] or 999.0)),
            )
            note = "max_mean_dice_fallback"

    return {
        "rationale": {
            "framework": "failure_aware_selective_prediction",
            "failure_predictor": "logistic_regression_on_runtime_features",
            "features": [
                "perception_confidence",
                "ensemble_variance",
                "tail_risk",
                "conservative_margin_mm",
                "conservative_field_ok",
            ],
            "failure_label": "dice<0.90 OR hd95>1mm OR under_seg>0.10",
            "gate_logic": "AND(confidence, variance, tail_risk, failure_risk, non_empty_field)",
            "target_mean_dice": target_mean_dice,
            "target_auth_min": target_auth_min,
        },
        "grid": grid,
        "recommended": recommended,
        "selection_note": note,
        "fully_feasible_points": [
            g for g in grid if g["meets_mean_dice"] and g["meets_p95"] and g["meets_under_seg"]
        ],
        "n_cohort": n,
    }
