#!/usr/bin/env python3
"""Generate expanded synthetic RGB-D training set."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from derma_servo.config import load_config
from derma_servo.synthetic.rgbd_generator import generate_rgbd_bundle

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--count", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config()
    out = Path(cfg["paths"]["synthetic"])
    records = generate_rgbd_bundle(out, n_samples=args.count, seed=args.seed)
    logger.info("Generated %d synthetic samples in %s", len(records), out)


if __name__ == "__main__":
    main()
