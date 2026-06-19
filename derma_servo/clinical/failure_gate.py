from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

FEATURE_NAMES = (
    "perception_confidence",
    "ensemble_variance",
    "tail_risk",
    "conservative_margin_mm",
    "conservative_field_ok",
)


def _row_features(row: dict) -> np.ndarray:
    return np.array(
        [
            float(row.get("perception_confidence", 0.0)),
            float(row.get("ensemble_variance") or 0.0),
            float(row.get("tail_risk", 1.0)),
            float(row.get("conservative_margin_mm") or 0.0),
            1.0 if row.get("conservative_field_ok", False) else 0.0,
        ],
        dtype=np.float64,
    )


def boundary_failure_label(
    row: dict,
    *,
    dice_limit: float = 0.90,
    hd95_limit_mm: float = 1.0,
    under_seg_limit: float = 0.10,
) -> int:
    """Composite boundary failure label for supervised gate calibration."""
    dice = float(row.get("dice", 0.0))
    hd95 = float(row.get("hd95_mm", float("nan")))
    under = float(row.get("under_seg", 1.0))
    if dice < dice_limit:
        return 1
    if np.isfinite(hd95) and hd95 > hd95_limit_mm:
        return 1
    if under > under_seg_limit:
        return 1
    return 0


def build_feature_matrix(per_case: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    x = np.stack([_row_features(r) for r in per_case], axis=0)
    y = np.array([boundary_failure_label(r) for r in per_case], dtype=np.int64)
    return x, y


def train_failure_gate(
    per_case: list[dict],
    output_path: Path,
    *,
    cv_folds: int = 5,
) -> dict:
    """
    Train runtime failure predictor with cross-validated AUC reporting.

    Uses only runtime-available features (no GT at inference). Labels use holdout
    GT during offline calibration on the ISIC cohort.
    """
    x, y = build_feature_matrix(per_case)
    if len(np.unique(y)) < 2:
        raise ValueError("Failure gate needs both positive and negative boundary labels")

    base = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            ),
        ]
    )

    oof_prob = cross_val_predict(
        base,
        x,
        y,
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
        method="predict_proba",
    )[:, 1]

    base.fit(x, y)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": base,
            "feature_names": FEATURE_NAMES,
            "label_definition": {
                "dice_limit": 0.90,
                "hd95_limit_mm": 1.0,
                "under_seg_limit": 0.10,
            },
        },
        output_path,
    )

    auc = float(roc_auc_score(y, oof_prob))
    report = {
        "n_samples": len(per_case),
        "n_failures": int(y.sum()),
        "failure_rate": float(y.mean()),
        "cv_auc": auc,
        "feature_names": list(FEATURE_NAMES),
        "model_path": str(output_path),
        "oof_probabilities": oof_prob.tolist(),
    }
    logger.info(
        "Failure gate trained n=%d failures=%d cv_auc=%.3f -> %s",
        len(per_case),
        int(y.sum()),
        auc,
        output_path,
    )
    return report


def load_failure_gate(model_path: Path) -> dict:
    return joblib.load(model_path)


def predict_failure_risk(row: dict, bundle: dict) -> float:
    x = _row_features(row).reshape(1, -1)
    return float(bundle["model"].predict_proba(x)[0, 1])


def annotate_per_case_with_failure_risk(per_case: list[dict], bundle: dict) -> list[dict]:
    out = []
    for r in per_case:
        row = dict(r)
        row["failure_risk"] = predict_failure_risk(row, bundle)
        out.append(row)
    return out


def annotate_with_oof_risks(per_case: list[dict], oof_prob: np.ndarray) -> list[dict]:
    out = []
    for r, p in zip(per_case, oof_prob):
        row = dict(r)
        row["failure_risk"] = float(p)
        out.append(row)
    return out
