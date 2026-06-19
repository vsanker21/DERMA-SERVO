from __future__ import annotations

from pathlib import Path

import numpy as np


def generate_rgbd_bundle(
    out_dir: Path,
    n_samples: int = 32,
    seed: int = 42,
) -> list[dict[str, Path]]:
    from derma_servo.synthetic.skin_generator import save_synthetic_sample

    rng = np.random.default_rng(seed)
    records = []
    for i in range(n_samples):
        fitz = int(rng.integers(1, 7))
        paths = save_synthetic_sample(out_dir, i, fitzpatrick=fitz, seed=int(rng.integers(0, 1_000_000)))
        records.append(paths)
    return records
