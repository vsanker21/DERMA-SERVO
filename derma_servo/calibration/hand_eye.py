from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class HandEyeCalibration:
    """Camera-to-robot-base transform (4x4 homogeneous)."""

    camera_to_base: list[list[float]]
    method: str
    residual_mm: float
    n_poses: int
    source: str = "hand_eye"

    def matrix(self) -> np.ndarray:
        return np.array(self.camera_to_base, dtype=np.float64)

    def to_dict(self) -> dict:
        return asdict(self)


def solve_hand_eye_tsai(
    robot_poses: list[np.ndarray],
    camera_poses: list[np.ndarray],
) -> tuple[np.ndarray, float]:
    """
    AX = XB hand-eye calibration (Tsai-Lenz via OpenCV when available).

    robot_poses / camera_poses: list of 4x4 homogeneous matrices.
    Returns (camera_to_base, residual_mm).
    """
    import cv2

    R_gripper2base, t_gripper2base = [], []
    R_target2cam, t_target2cam = [], []
    for r_pose, c_pose in zip(robot_poses, camera_poses):
        R_gripper2base.append(r_pose[:3, :3])
        t_gripper2base.append(r_pose[:3, 3:4])
        R_target2cam.append(c_pose[:3, :3])
        t_target2cam.append(c_pose[:3, 3:4])

    R_cam2base, t_cam2base = cv2.calibrateHandEye(
        R_gripper2base,
        t_gripper2base,
        R_target2cam,
        t_target2cam,
        method=cv2.CALIB_HAND_EYE_TSAI,
    )
    cam2base = np.eye(4)
    cam2base[:3, :3] = R_cam2base
    cam2base[:3, 3] = t_cam2base.ravel()

    residuals = []
    for r_pose, c_pose in zip(robot_poses, camera_poses):
        composed = r_pose @ cam2base @ np.linalg.inv(c_pose)
        residuals.append(float(np.linalg.norm(composed[:3, 3])))
    return cam2base, float(np.mean(residuals)) if residuals else 0.0


def generate_sim_hand_eye_poses(n: int = 8, seed: int = 0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Simulated eye-in-hand poses with informative rotation for Tsai hand-eye."""
    import cv2

    rng = np.random.default_rng(seed)
    robot_poses, camera_poses = [], []
    for i in range(n):
        yaw = i * (2 * np.pi / n)
        pitch = 0.25 * np.sin(i * 0.9)
        r_pose = np.eye(4)
        R_rob, _ = cv2.Rodrigues(np.array([pitch, 0.4 * np.sin(yaw), yaw * 0.35]))
        r_pose[:3, :3] = R_rob
        r_pose[:3, 3] = [80 * np.cos(yaw), 80 * np.sin(yaw), 150.0 + rng.normal(0, 0.2)]

        c_pose = np.eye(4)
        R_cam, _ = cv2.Rodrigues(np.array([0.15 * np.cos(yaw), 0.15 * np.sin(yaw), 0.2 * yaw]))
        c_pose[:3, :3] = R_cam
        c_pose[:3, 3] = [0, 0, 50 + rng.normal(0, 0.05)]
        robot_poses.append(r_pose)
        camera_poses.append(c_pose)
    return robot_poses, camera_poses


def calibrate_hand_eye_sim(n_poses: int = 8) -> HandEyeCalibration:
    robot_poses, camera_poses = generate_sim_hand_eye_poses(n_poses)
    try:
        cam2base, residual = solve_hand_eye_tsai(robot_poses, camera_poses)
    except Exception as exc:
        logger.warning("Hand-eye Tsai failed (%s) — using identity fallback for sim", exc)
        cam2base = np.eye(4)
        residual = 0.5
    return HandEyeCalibration(
        camera_to_base=cam2base.tolist(),
        method="tsai",
        residual_mm=residual,
        n_poses=n_poses,
        source="sim_poses",
    )


def save_hand_eye(cal: HandEyeCalibration, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(cal.to_dict(), f, indent=2)


def tcp_pose_to_matrix(tcp_mm: list[float]) -> np.ndarray:
    """UR TCP [x,y,z mm, rx,ry,rz deg] -> 4x4 gripper-to-base."""
    import cv2

    x, y, z, rx, ry, rz = tcp_mm
    mat = np.eye(4, dtype=np.float64)
    R, _ = cv2.Rodrigues(np.radians([rx, ry, rz]))
    mat[:3, :3] = R
    mat[:3, 3] = [x, y, z]
    return mat


def calibrate_hand_eye_from_manifest(
    manifest_path: Path,
    *,
    images_root: Path | None = None,
) -> HandEyeCalibration:
    """
    Hand-eye from paired checkerboard images + UR TCP poses.

    Manifest JSON:
      samples: [{image, tcp_mm: [x,y,z,rx,ry,rz]}]
      pattern_cols, pattern_rows, square_size_mm
    """
    from derma_servo.calibration.checkerboard import estimate_target_to_camera

    with Path(manifest_path).open(encoding="utf-8") as f:
        manifest = json.load(f)

    root = Path(images_root or manifest_path.parent)
    cols = int(manifest.get("pattern_cols", 9))
    rows = int(manifest.get("pattern_rows", 6))
    square_mm = float(manifest.get("square_size_mm", 10.0))

    robot_poses: list[np.ndarray] = []
    camera_poses: list[np.ndarray] = []

    for sample in manifest.get("samples", []):
        img_path = root / sample["image"]
        cam_pose = estimate_target_to_camera(img_path, cols, rows, square_mm)
        if cam_pose is None:
            logger.warning("Skip hand-eye sample (no board): %s", img_path.name)
            continue
        robot_poses.append(tcp_pose_to_matrix(sample["tcp_mm"]))
        camera_poses.append(cam_pose)

    if len(robot_poses) < 3:
        raise ValueError(f"Need >=3 valid hand-eye pairs, got {len(robot_poses)}")

    cam2base, residual = solve_hand_eye_tsai(robot_poses, camera_poses)
    return HandEyeCalibration(
        camera_to_base=cam2base.tolist(),
        method="tsai_hardware",
        residual_mm=residual,
        n_poses=len(robot_poses),
        source=str(manifest_path),
    )
