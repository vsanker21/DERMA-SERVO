from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or DEFAULT_CONFIG_PATH
    with cfg_path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("data_root", "public", "synthetic", "outputs", "models"):
        rel = cfg["paths"][key]
        cfg["paths"][key] = (ROOT / rel).resolve()
    return cfg
