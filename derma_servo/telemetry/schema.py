from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class PulseRecord:
    timestamp_ms: float
    galvo_x: float
    galvo_y: float
    energy_cmd_j: float
    energy_measured_j: float
    standoff_mm: float
    incidence_deg: float
    surface_element_id: int


@dataclass
class SessionTelemetry:
    session_id: str
    plan_hash: str
    approved: bool
    approved_by: str
    approved_at: str
    pulses: list[PulseRecord] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pulses"] = [asdict(p) for p in self.pulses]
        return d

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> SessionTelemetry:
        with path.open(encoding="utf-8") as f:
            d = json.load(f)
        pulses = [PulseRecord(**p) for p in d.pop("pulses")]
        return cls(pulses=pulses, **d)


def new_session_id() -> str:
    return datetime.now(timezone.utc).strftime("DS-%Y%m%dT%H%M%SZ")


def plan_hash_from_tiles(tile_centers: list[tuple[float, float]]) -> str:
    import hashlib

    payload = json.dumps(tile_centers, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]
