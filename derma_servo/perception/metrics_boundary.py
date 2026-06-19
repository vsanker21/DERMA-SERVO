from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def _surface_points(mask: np.ndarray) -> np.ndarray:
    """Coordinates of boundary pixels (mask edge)."""
    mask = mask.astype(bool)
    if not mask.any():
        return np.empty((0, 2), dtype=np.float64)
    eroded = binary_erosion(mask)
    boundary = mask & ~eroded
    ys, xs = np.where(boundary)
    return np.stack([ys, xs], axis=1).astype(np.float64)


def _directed_hausdorff(a_pts: np.ndarray, b_pts: np.ndarray) -> float:
    if a_pts.size == 0 or b_pts.size == 0:
        return float("inf")
    # For each point in a, min distance to any point in b
    dists = []
    for p in a_pts:
        d = np.sqrt(((b_pts - p) ** 2).sum(axis=1)).min()
        dists.append(d)
    return float(np.max(dists))


def hausdorff_distance_95(pred: np.ndarray, gt: np.ndarray) -> float:
    """HD95 in pixel units (symmetric 95th percentile Hausdorff)."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float("inf")

    dt_gt = distance_transform_edt(~gt)
    dt_pred = distance_transform_edt(~pred)
    pred_surf = pred & binary_erosion(pred, iterations=1) | (pred & ~binary_erosion(pred))
    gt_surf = gt & binary_erosion(gt, iterations=1) | (gt & ~binary_erosion(gt))

    pred_pts = np.argwhere(pred_surf if pred_surf.any() else pred)
    gt_pts = np.argwhere(gt_surf if gt_surf.any() else gt)

    d_p_to_g = [float(dt_gt[tuple(p)]) for p in pred_pts]
    d_g_to_p = [float(dt_pred[tuple(p)]) for p in gt_pts]
    all_d = d_p_to_g + d_g_to_p
    if not all_d:
        return 0.0
    return float(np.percentile(all_d, 95))


def average_symmetric_surface_distance(pred: np.ndarray, gt: np.ndarray) -> float:
    """ASSD in pixel units."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float("inf")

    dt_gt = distance_transform_edt(~gt)
    dt_pred = distance_transform_edt(~pred)
    pred_pts = np.argwhere(pred)
    gt_pts = np.argwhere(gt)

    d_p_to_g = [float(dt_gt[tuple(p)]) for p in pred_pts]
    d_g_to_p = [float(dt_pred[tuple(p)]) for p in gt_pts]
    return float((np.mean(d_p_to_g) + np.mean(d_g_to_p)) / 2.0)


def under_segmentation_rate(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Fraction of ground-truth lesion pixels missed by prediction.
    Clinically: undertreatment risk (lesion left behind).
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    gt_area = gt.sum()
    if gt_area == 0:
        return 0.0
    missed = (gt & ~pred).sum()
    return float(missed / gt_area)


def over_segmentation_rate(pred: np.ndarray, gt: np.ndarray) -> float:
    """Fraction of predicted lesion outside GT (overtreatment of healthy tissue)."""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    pred_area = pred.sum()
    if pred_area == 0:
        return 0.0
    excess = (pred & ~gt).sum()
    return float(excess / pred_area)


def pixels_to_mm(value_px: float, pixels_per_mm: float) -> float:
    if not np.isfinite(value_px):
        return float("inf")
    return float(value_px / pixels_per_mm)
