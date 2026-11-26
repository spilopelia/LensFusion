"""Canonical midpoint discretization helpers for pixelized thin-lens fields.

Physical grid spacing is supplied explicitly in arcseconds per pixel.  FOV is
never used to infer Green-function separations: two samples separated by an
integer number of pixels are separated by that integer times the native pixel
scale.  The same kernels are shared by the runtime forward operator and
production critical-curve diagnostics so those code paths cannot silently drift.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def native_center_coordinates(*, grid_pixels: int, pixel_scale_arcsec: float) -> np.ndarray:
    n = int(grid_pixels)
    scale = float(pixel_scale_arcsec)
    if n < 2:
        raise ValueError(f"grid_pixels must be >= 2, got {grid_pixels!r}")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"pixel_scale_arcsec must be finite and > 0, got {pixel_scale_arcsec!r}")
    return (np.arange(n, dtype=np.float64) - 0.5 * float(n - 1)) * scale


def deflection_green_kernels_numpy(
    *,
    grid_pixels: int,
    pixel_scale_arcsec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return x/y thin-lens Green kernels on exact native-pixel offsets.

    For N sample centres the reachable relative offsets are
    ``-(N-1), ..., +(N-1)`` native pixels, yielding a ``(2N-1)^2`` kernel.
    The self term is exactly zero by symmetry.
    """
    n = int(grid_pixels)
    scale = float(pixel_scale_arcsec)
    if n < 2:
        raise ValueError(f"grid_pixels must be >= 2, got {grid_pixels!r}")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"pixel_scale_arcsec must be finite and > 0, got {pixel_scale_arcsec!r}")
    offsets = np.arange(-(n - 1), n, dtype=np.float64) * scale
    xx, yy = np.meshgrid(offsets, offsets, indexing="xy")
    r2 = xx * xx + yy * yy
    kernel_x = np.divide(-xx, r2, out=np.zeros_like(xx), where=r2 > 0.0)
    kernel_y = np.divide(-yy, r2, out=np.zeros_like(yy), where=r2 > 0.0)
    return kernel_x, kernel_y


def deflection_midpoint_normalization(pixel_scale_arcsec: float) -> float:
    scale = float(pixel_scale_arcsec)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"pixel_scale_arcsec must be finite and > 0, got {pixel_scale_arcsec!r}")
    return scale * scale / math.pi
