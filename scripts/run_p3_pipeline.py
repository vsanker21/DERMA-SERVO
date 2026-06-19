#!/usr/bin/env python3
"""Phase 3: scaled downloads, real masks, re-train, P1 bench, phantom telemetry."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from derma_servo.config import load_config
from derma_servo.data.download_all import download_all_public_data
from derma_servo.perception.segmentation_train import train_segmentation
from derma_servo.synthetic.rgbd_generator import generate_rgbd_bundle
from run_p1_bench_sim import run_p1_bench
from derma_servo.telemetry.capture_rig import PhantomCaptureRig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="DERMA-SERVO P3 pipeline")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config()
    synth = Path(cfg["paths"]["synthetic"])
    public = Path(cfg["paths"]["public"])
    models = Path(cfg["paths"]["models"])
    n_synth = cfg["training"].get("synthetic_samples", 128)
    epochs = args.epochs or cfg["training"].get("epochs", 4)

    if not args.skip_download:
        logger.info("Step 1/5: Scaled public downloads (ISIC 500+, HAM 1000+, HF masks)")
        download_all_public_data()

    logger.info("Step 2/5: Synthetic data (%d samples)", n_synth)
    generate_rgbd_bundle(synth, n_samples=n_synth, seed=42)

    if not args.skip_train:
        logger.info("Step 3/5: Re-train segmentation with real lesion masks")
        train_segmentation(
            synth,
            models,
            epochs=epochs,
            batch_size=cfg["training"].get("batch_size", 32),
            device=cfg["training"].get("device", "auto"),
            num_workers=cfg["training"].get("num_workers", 0),
            public_root=public,
            val_split=cfg["training"].get("val_split", 0.15),
        )
        real_masks = len(list((public / "isic" / "masks").glob("*_segmentation.png"))) if (public / "isic" / "masks").exists() else 0
        logger.info("Real ISIC masks on disk: %d", real_masks)

    logger.info("Step 4/5: P1 bench integration (sim backend)")
    bench = run_p1_bench()

    logger.info("Step 5/5: Phantom telemetry capture rig")
    hw = cfg.get("hardware", {})
    tel = cfg.get("telemetry", {})
    out_dir = Path(cfg["paths"]["outputs"]) / "phantom_capture"
    rig = PhantomCaptureRig(
        out_dir,
        backend=hw.get("backend", "sim"),
        robot_ip=hw.get("ur_ip", "192.168.0.10"),
        nominal_standoff_mm=float(hw.get("nominal_standoff_mm", 150.0)),
    )
    rig.run_phantom_session(
        n_tiles=8,
        pulses_per_tile=int(tel.get("pulses_per_tile", 32)),
        patient_motion_amplitude_mm=float(tel.get("patient_motion_amplitude_mm", 0.2)),
    )

    ok = bench.get("pass_zero_fire_under_stress", False)
    logger.info("P3 complete. P1 bench pass=%s", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
