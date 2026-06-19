from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NoFireRegions:
    """Geometric exclusion zones in normalized image coordinates [0,1]."""
    left_eye: tuple[float, float, float]  # cx, cy, radius
    right_eye: tuple[float, float, float]
    lips: tuple[float, float, float]
    nostrils: tuple[float, float, float] | None = None


def default_facial_no_fire() -> NoFireRegions:
    """Approximate no-fire zones from typical face proportions."""
    return NoFireRegions(
        left_eye=(0.35, 0.38, 0.08),
        right_eye=(0.65, 0.38, 0.08),
        lips=(0.50, 0.72, 0.12),
        nostrils=(0.50, 0.55, 0.06),
    )


def rasterize_no_fire_mask(
    width: int,
    height: int,
    regions: NoFireRegions | None = None,
) -> np.ndarray:
    """255 = no-fire (exclude), 0 = allowed."""
    regions = regions or default_facial_no_fire()
    mask = np.zeros((height, width), dtype=np.uint8)
    ys, xs = np.mgrid[0:height, 0:width]
    xn = xs / width
    yn = ys / height

    for cx, cy, r in (
        regions.left_eye,
        regions.right_eye,
        regions.lips,
        regions.nostrils or (0, 0, 0),
    ):
        if r <= 0:
            continue
        dist = np.sqrt((xn - cx) ** 2 + (yn - cy) ** 2)
        mask[dist <= r] = 255
    return mask


def detect_no_fire_mediapipe(image_rgb: np.ndarray) -> np.ndarray | None:
    """Optional MediaPipe face mesh → eye/lip exclusion mask."""
    try:
        import cv2
        import mediapipe as mp
    except ImportError:
        return None

    h, w = image_rgb.shape[:2]
    mp_face = mp.solutions.face_mesh
    with mp_face.FaceMesh(static_image_mode=True, max_num_faces=1) as face_mesh:
        results = face_mesh.process(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        if not results.multi_face_landmarks:
            return None
        mask = np.zeros((h, w), dtype=np.uint8)
        lm = results.multi_face_landmarks[0].landmark
        # Eye indices (approximate ovals)
        left_eye_idx = [33, 133, 160, 159, 158, 157, 173, 246]
        right_eye_idx = [362, 263, 387, 386, 385, 384, 398, 466]
        for indices in (left_eye_idx, right_eye_idx):
            pts = np.array([(int(lm[i].x * w), int(lm[i].y * h)) for i in indices])
            import cv2 as cv

            cv.fillPoly(mask, [pts], 255)
        return mask
