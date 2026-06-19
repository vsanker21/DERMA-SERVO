from __future__ import annotations

import numpy as np


def principal_curvatures_from_height_field(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate mean curvature κ on a regular height-field grid."""
    dzdx = np.gradient(z, x[0, :], axis=1)
    dzdy = np.gradient(z, y[:, 0], axis=0)
    d2zdx2 = np.gradient(dzdx, x[0, :], axis=1)
    d2zdy2 = np.gradient(dzdy, y[:, 0], axis=0)
    d2zdxdy = np.gradient(dzdx, y[:, 0], axis=0)
    denom = (1 + dzdx**2 + dzdy**2) ** 1.5 + 1e-9
    k1 = (d2zdx2 * (1 + dzdy**2) - 2 * dzdx * dzdy * d2zdxdy + d2zdy2 * (1 + dzdx**2)) / (
        2 * denom
    )
    return np.abs(k1), k1


def tile_size_from_curvature(
    kappa: np.ndarray,
    min_tile_mm: float = 8.0,
    max_tile_mm: float = 25.0,
    scale: float = 0.5,
) -> np.ndarray:
    """Smaller tiles on high curvature regions."""
    k = np.clip(kappa, 0.0, None)
    size = max_tile_mm / (1.0 + scale * k * 1000.0)
    return np.clip(size, min_tile_mm, max_tile_mm)


def generate_curved_surface(
    width_mm: float = 80.0,
    height_mm: float = 60.0,
    resolution: int = 80,
    amplitude_mm: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sinusoidal curved skin-mimicking height field."""
    xs = np.linspace(-width_mm / 2, width_mm / 2, resolution)
    ys = np.linspace(-height_mm / 2, height_mm / 2, resolution)
    x, y = np.meshgrid(xs, ys)
    z = amplitude_mm * (
        0.6 * np.sin(2 * np.pi * x / width_mm)
        + 0.4 * np.cos(2 * np.pi * y / height_mm)
    )
    kappa, _ = principal_curvatures_from_height_field(x, y, z)
    return x, y, z, kappa


def height_field_to_mesh(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert grid to vertices, faces, per-vertex normals."""
    h, w = z.shape
    vertices = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    faces = []
    for i in range(h - 1):
        for j in range(w - 1):
            a = i * w + j
            b = a + 1
            c = a + w
            d = c + 1
            faces.append([a, c, b])
            faces.append([b, c, d])
    faces = np.array(faces, dtype=np.int32)

    dzdx = np.gradient(z, x[0, :], axis=1)
    dzdy = np.gradient(z, y[:, 0], axis=0)
    nx = -dzdx.ravel()
    ny = -dzdy.ravel()
    nz = np.ones_like(nx)
    normals = np.column_stack([nx, ny, nz])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.clip(norms, 1e-9, None)
    return vertices, faces, normals
