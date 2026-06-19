from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ServoTargets:
    standoff_mm: float
    incidence_deg: float
    lateral_mm: float = 0.0


@dataclass
class ServoGains:
    kp_standoff: float = 0.8
    kp_incidence: float = 0.5
    kd_standoff: float = 0.1
    max_velocity: float = 5.0


class VisualServoSimulator:
    """Hybrid PBVS standoff + incidence regulator with latency and motion."""

    def __init__(
        self,
        nominal_standoff_mm: float = 150.0,
        standoff_tol_mm: float = 0.5,
        incidence_tol_deg: float = 5.0,
        latency_s: float = 0.035,
        gains: ServoGains | None = None,
    ):
        self.nominal_standoff = nominal_standoff_mm
        self.standoff_tol = standoff_tol_mm
        self.incidence_tol = incidence_tol_deg
        self.latency_s = latency_s
        self.gains = gains or ServoGains()
        self.current = ServoTargets(nominal_standoff_mm, 0.0)
        self._history: list[ServoTargets] = []

    def step(
        self,
        measured_standoff: float,
        measured_incidence_deg: float,
        patient_motion_mm: float = 0.0,
        dt: float = 0.01,
    ) -> ServoTargets:
        err_standoff = (self.nominal_standoff + patient_motion_mm) - measured_standoff
        err_incidence = 0.0 - measured_incidence_deg
        d_standoff = (
            self._history[-1].standoff_mm - measured_standoff if self._history else 0.0
        )
        cmd_standoff_rate = (
            self.gains.kp_standoff * err_standoff + self.gains.kd_standoff * d_standoff
        )
        cmd_incidence_rate = self.gains.kp_incidence * err_incidence
        cmd_standoff_rate = float(np.clip(cmd_standoff_rate, -self.gains.max_velocity, self.gains.max_velocity))
        new_standoff = measured_standoff + cmd_standoff_rate * dt
        new_incidence = measured_incidence_deg + cmd_incidence_rate * dt
        self.current = ServoTargets(new_standoff, new_incidence)
        self._history.append(self.current)
        return self.current

    def in_tolerance(self) -> bool:
        return (
            abs(self.current.standoff_mm - self.nominal_standoff) <= self.standoff_tol
            and abs(self.current.incidence_deg) <= self.incidence_tol
        )

    def rms_standoff_error(self) -> float:
        if not self._history:
            return 0.0
        errs = [abs(h.standoff_mm - self.nominal_standoff) for h in self._history]
        return float(np.sqrt(np.mean(np.square(errs))))

    def should_pause_fire(self, predicted_motion_mm: float, bandwidth_mm: float = 0.5) -> bool:
        """Pause-not-chase policy."""
        return abs(predicted_motion_mm) > bandwidth_mm
