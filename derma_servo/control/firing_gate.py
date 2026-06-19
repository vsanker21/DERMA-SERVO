from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FiringConditions:
    surgeon_deadman: bool = False
    plan_approved: bool = False
    standoff_in_tol: bool = False
    incidence_in_tol: bool = False
    inside_treatment_field: bool = False
    outside_no_fire_geofence: bool = False
    perception_confidence: float = 0.0
    perception_variance: float = 0.0
    tail_risk: float = 0.0
    failure_risk: float = 0.0
    thermal_load_ok: bool = True
    confidence_threshold: float = 0.85
    variance_threshold: float = 0.02
    tail_risk_threshold: float = 0.35
    failure_risk_threshold: float = 1.0

    def all_met(self) -> bool:
        return (
            self.surgeon_deadman
            and self.plan_approved
            and self.standoff_in_tol
            and self.incidence_in_tol
            and self.inside_treatment_field
            and self.outside_no_fire_geofence
            and self.perception_confidence >= self.confidence_threshold
            and self.perception_variance <= self.variance_threshold
            and self.tail_risk <= self.tail_risk_threshold
            and self.failure_risk <= self.failure_risk_threshold
            and self.thermal_load_ok
        )

    def failed_checks(self) -> list[str]:
        checks = {
            "surgeon_deadman": self.surgeon_deadman,
            "plan_approved": self.plan_approved,
            "standoff_in_tol": self.standoff_in_tol,
            "incidence_in_tol": self.incidence_in_tol,
            "inside_treatment_field": self.inside_treatment_field,
            "outside_no_fire_geofence": self.outside_no_fire_geofence,
            "perception_confidence": self.perception_confidence >= self.confidence_threshold,
            "perception_variance": self.perception_variance <= self.variance_threshold,
            "tail_risk": self.tail_risk <= self.tail_risk_threshold,
            "failure_risk": self.failure_risk <= self.failure_risk_threshold,
            "thermal_load_ok": self.thermal_load_ok,
        }
        return [k for k, v in checks.items() if not v]


class FiringAuthorizationGate:
    """8-input AND gate — AI may request but not authorize alone."""

    def __init__(
        self,
        confidence_threshold: float = 0.85,
        variance_threshold: float = 0.02,
        tail_risk_threshold: float = 0.35,
        failure_risk_threshold: float = 1.0,
    ):
        self.confidence_threshold = confidence_threshold
        self.variance_threshold = variance_threshold
        self.tail_risk_threshold = tail_risk_threshold
        self.failure_risk_threshold = failure_risk_threshold
        self.emission_permitted = False

    def evaluate(self, conditions: FiringConditions) -> bool:
        conditions.confidence_threshold = self.confidence_threshold
        conditions.variance_threshold = self.variance_threshold
        conditions.tail_risk_threshold = self.tail_risk_threshold
        conditions.failure_risk_threshold = self.failure_risk_threshold
        self.emission_permitted = conditions.all_met()
        return self.emission_permitted

    def inhibit(self) -> None:
        self.emission_permitted = False


@dataclass
class IndependentSafetyChannel:
    """Architecturally decoupled safety re-check (domain 140)."""

    geofence_ok: bool = True
    standoff_ok: bool = True
    watchdog_alive: bool = True
    shutter_closed: bool = True

    def authorize(self, firing_gate_ok: bool) -> bool:
        if not (self.geofence_ok and self.standoff_ok and self.watchdog_alive):
            self.shutter_closed = True
            return False
        if firing_gate_ok:
            self.shutter_closed = False
            return True
        self.shutter_closed = True
        return False

    def force_safe_stop(self) -> None:
        self.shutter_closed = True
