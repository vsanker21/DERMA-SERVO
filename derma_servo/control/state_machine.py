from __future__ import annotations

from enum import Enum, auto


class SystemState(Enum):
    IDLE = auto()
    CAPTURE = auto()
    PLAN = auto()
    REVIEW = auto()
    APPROVED = auto()
    ARMED = auto()
    SERVO_LOCK = auto()
    FIRING = auto()
    PAUSED = auto()
    COMPLETE = auto()
    SAFE_STOP = auto()


VALID_TRANSITIONS: dict[SystemState, dict[str, SystemState]] = {
    SystemState.IDLE: {"start": SystemState.CAPTURE},
    SystemState.CAPTURE: {"scan_done": SystemState.PLAN, "fault": SystemState.SAFE_STOP},
    SystemState.PLAN: {"plan_ready": SystemState.REVIEW, "fault": SystemState.SAFE_STOP},
    SystemState.REVIEW: {"approved": SystemState.APPROVED, "fault": SystemState.SAFE_STOP},
    SystemState.APPROVED: {"arm": SystemState.ARMED, "fault": SystemState.SAFE_STOP},
    SystemState.ARMED: {"acquire_lock": SystemState.SERVO_LOCK, "fault": SystemState.SAFE_STOP},
    SystemState.SERVO_LOCK: {
        "in_tolerance": SystemState.FIRING,
        "fault": SystemState.SAFE_STOP,
    },
    SystemState.FIRING: {
        "field_done": SystemState.COMPLETE,
        "tolerance_breach": SystemState.PAUSED,
        "fault": SystemState.SAFE_STOP,
    },
    SystemState.PAUSED: {
        "recovered": SystemState.FIRING,
        "fault": SystemState.SAFE_STOP,
    },
    SystemState.COMPLETE: {"reset": SystemState.IDLE},
    SystemState.SAFE_STOP: {"operator_reset": SystemState.IDLE},
}


class OperationalStateMachine:
    """FIG. 6 operational state machine."""

    def __init__(self):
        self.state = SystemState.IDLE
        self.fault_latched = False

    def transition(self, event: str) -> SystemState:
        if self.state == SystemState.SAFE_STOP and event != "operator_reset":
            raise RuntimeError(f"SAFE_STOP latched; cannot accept '{event}'")
        mapping = VALID_TRANSITIONS.get(self.state, {})
        if event == "fault":
            self.state = SystemState.SAFE_STOP
            self.fault_latched = True
            return self.state
        if event not in mapping:
            raise ValueError(f"Invalid transition '{event}' from {self.state.name}")
        self.state = mapping[event]
        if self.state == SystemState.IDLE and event == "operator_reset":
            self.fault_latched = False
        return self.state

    def is_emission_allowed(self) -> bool:
        return self.state == SystemState.FIRING
