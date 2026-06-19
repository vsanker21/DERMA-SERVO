from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ClinicalOperatingMode:
    """
    Mandatory deferral policy for compute-validated pre-clinical operation.

    Treatment is authorized only when ALL gates pass. Performance claims are
    conditional on the authorized subset (selective prediction).
    """

    mode_id: str = "clinical_v1"
    mandatory_deferral: bool = True
    confidence_threshold: float = 0.85
    variance_threshold: float = 0.02
    tail_risk_threshold: float = 0.09
    failure_risk_threshold: float = 1.0
    failure_gate_model: str | None = None
    p95_hd95_limit_mm: float = 1.0
    under_seg_limit: float = 0.03
    refine_backend: str = "medsam"
    training_mask_policy: str = "expert_isic_only"
    target_authorization_band: list[float] = field(default_factory=lambda: [0.75, 0.80])
    authorized_subset_metrics: dict = field(default_factory=dict)
    full_cohort_metrics: dict = field(default_factory=dict)
    deferral_rationale: str = (
        "High tail-risk lesions correlate with p95 HD95 failures in cohort analysis. "
        "Mandatory deferral implements risk-coverage control: trade throughput for "
        "bounded worst-case boundary error on treated cases."
    )
    expert_mask_rationale: str = (
        "ISIC 2018 expert segmentations replace GrabCut pseudo-labels for training "
        "to remove systematic under-segmentation bias from weak supervision."
    )
    failure_gate_rationale: str = (
        "Logistic regression on runtime features predicts boundary failure modes "
        "(low Dice, high HD95, under-segmentation) to defer cases before firing."
    )
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def gate_summary(self) -> dict:
        return {
            "mandatory_deferral": self.mandatory_deferral,
            "confidence_threshold": self.confidence_threshold,
            "variance_threshold": self.variance_threshold,
            "tail_risk_threshold": self.tail_risk_threshold,
            "failure_risk_threshold": self.failure_risk_threshold,
            "failure_gate_model": self.failure_gate_model,
            "refine_backend": self.refine_backend,
        }

    def to_dict(self) -> dict:
        return asdict(self)


def build_clinical_operating_mode(
    deferral_report: dict,
    hybrid_eval: dict,
    *,
    refine_backend: str = "medsam",
    training_mask_policy: str = "expert_isic_only",
) -> ClinicalOperatingMode:
    rec = deferral_report["recommended"]
    auth_metrics = {
        k: rec.get(k)
        for k in (
            "n",
            "authorization_rate",
            "mean_dice",
            "mean_hd95_mm",
            "p95_hd95_mm",
            "p99_hd95_mm",
            "mean_under_seg",
            "mean_assd_mm",
            "meets_p95",
            "meets_under_seg",
        )
    }
    return ClinicalOperatingMode(
        tail_risk_threshold=float(rec["tail_risk_threshold"]),
        confidence_threshold=float(hybrid_eval["operating_point"]["confidence_threshold"]),
        variance_threshold=float(hybrid_eval["operating_point"]["variance_threshold"]),
        authorized_subset_metrics=auth_metrics,
        full_cohort_metrics=hybrid_eval.get("full_cohort", {}),
        refine_backend=refine_backend,
        training_mask_policy=training_mask_policy,
        target_authorization_band=list(deferral_report["rationale"]["target_authorization_band"]),
    )


def build_failure_aware_operating_mode(
    failure_deferral_report: dict,
    hybrid_eval: dict,
    *,
    tail_risk_threshold: float,
    refine_backend: str = "medsam",
    training_mask_policy: str = "expert_isic_only",
    failure_gate_model: str | None = None,
) -> ClinicalOperatingMode:
    rec = failure_deferral_report["recommended"]
    auth_metrics = {
        k: rec.get(k)
        for k in (
            "n",
            "authorization_rate",
            "mean_dice",
            "mean_hd95_mm",
            "p95_hd95_mm",
            "p99_hd95_mm",
            "mean_under_seg",
            "mean_assd_mm",
            "meets_p95",
            "meets_under_seg",
            "meets_mean_dice",
        )
    }
    return ClinicalOperatingMode(
        mode_id="clinical_v2_failure_gate",
        tail_risk_threshold=float(tail_risk_threshold),
        failure_risk_threshold=float(rec["failure_risk_threshold"]),
        failure_gate_model=failure_gate_model,
        confidence_threshold=float(hybrid_eval["operating_point"]["confidence_threshold"]),
        variance_threshold=float(hybrid_eval["operating_point"]["variance_threshold"]),
        authorized_subset_metrics=auth_metrics,
        full_cohort_metrics=hybrid_eval.get("full_cohort", {}),
        refine_backend=refine_backend,
        training_mask_policy=training_mask_policy,
        target_authorization_band=[
            failure_deferral_report["rationale"]["target_auth_min"],
            1.0,
        ],
    )


def write_clinical_mode(mode: ClinicalOperatingMode, output_dir: Path, config_patch_path: Path | None = None) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "clinical_operating_mode.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(mode.to_dict(), f, indent=2)

    if config_patch_path:
        patch = {
            "uncertainty": {
                "tail_risk_threshold": mode.tail_risk_threshold,
                "confidence_threshold": mode.confidence_threshold,
                "variance_threshold": mode.variance_threshold,
                "use_ensemble_gate": True,
                "mandatory_tail_deferral": mode.mandatory_deferral,
                "failure_risk_threshold": mode.failure_risk_threshold,
            },
            "clinical_operating_mode": mode.to_dict(),
            "failure_gate": {
                "model_path": mode.failure_gate_model,
                "failure_risk_threshold": mode.failure_risk_threshold,
            },
        }
        with Path(config_patch_path).open("w", encoding="utf-8") as f:
            json.dump(patch, f, indent=2)

    logger.info(
        "Clinical mode tail=%.3f auth=%.1f%% auth_p95=%.2fmm",
        mode.tail_risk_threshold,
        100 * (mode.authorized_subset_metrics.get("authorization_rate") or 0.0),
        mode.authorized_subset_metrics.get("p95_hd95_mm") or 0.0,
    )
    return out
