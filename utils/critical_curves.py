"""Critical-curve and caustic diagnostics for pixelized convergence maps.

The diagnostic uses the same midpoint-discretized thin-lens Green function as
``forward_operator.physical_model.PhysicalModel`` after the canonical grid
spacing cleanup: kernel separations and integration area are both set by the
physical convergence pixel scale.  The production Einstein radius remains the
mean-convergence definition; the area-equivalent tangential critical radius is
secondary diagnostic metadata only.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np
import contourpy
from matplotlib.path import Path as MplPath
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve
import torch

from forward_operator.lensing_discretization import (
    deflection_green_kernels_numpy,
    deflection_midpoint_normalization,
)
from utils.lensing_quantities import einstein_radius_auto_center_yx


@dataclass(frozen=True)
class CriticalCurveResult:
    radius_arcsec: float
    area_arcsec2: float
    status: str
    num_candidate_loops: int
    num_enclosing_loops: int
    selected_encloses_center: bool
    boundary_valid: bool
    critical_curve_xy_arcsec: Optional[np.ndarray]
    caustic_xy_arcsec: Optional[np.ndarray]

    @property
    def valid(self) -> bool:
        return bool(np.isfinite(self.radius_arcsec) and self.status == "selected_enclosing")


def _validate_kappa(kappa) -> np.ndarray:
    arr = np.asarray(kappa, dtype=np.float64)
    while arr.ndim > 2:
        if arr.shape[0] != 1:
            raise ValueError(f"kappa must resolve to one 2-D map, got shape={arr.shape}")
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"kappa must be one square 2-D map, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("kappa must contain only finite values")
    return arr


def deflection_from_convergence(kappa, *, pixel_scale_arcsec: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return midpoint-discretized deflection on the native convergence grid."""
    arr = _validate_kappa(kappa)
    scale = float(pixel_scale_arcsec)
    kernel_x, kernel_y = deflection_green_kernels_numpy(
        grid_pixels=arr.shape[0], pixel_scale_arcsec=scale
    )
    norm = deflection_midpoint_normalization(scale)
    # PhysicalModel caches FFTs of the spatially flipped kernel so its FFT path
    # matches conv2d cross-correlation semantics. Mirror that exact convention.
    alpha_x = fftconvolve(arr, kernel_x[::-1, ::-1], mode="same") * norm
    alpha_y = fftconvolve(arr, kernel_y[::-1, ::-1], mode="same") * norm
    return alpha_x, alpha_y


def tangential_eigenvalue_from_convergence(kappa, *, pixel_scale_arcsec: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return tangential Jacobian eigenvalue and native-grid deflections."""
    arr = _validate_kappa(kappa)
    scale = float(pixel_scale_arcsec)
    alpha_x, alpha_y = deflection_from_convergence(arr, pixel_scale_arcsec=scale)

    dax_dx = np.gradient(alpha_x, scale, axis=1, edge_order=2)
    dax_dy = np.gradient(alpha_x, scale, axis=0, edge_order=2)
    day_dx = np.gradient(alpha_y, scale, axis=1, edge_order=2)
    day_dy = np.gradient(alpha_y, scale, axis=0, edge_order=2)
    psi_xy = 0.5 * (dax_dy + day_dx)

    # Jacobian A = I - Hessian(psi).  The smaller eigenvalue is the tangential
    # eigenvalue for the ordinary positive-mass strong-lensing branch.
    trace_h = dax_dx + day_dy
    delta_h = np.sqrt((dax_dx - day_dy) ** 2 + 4.0 * psi_xy ** 2)
    lambda_t = 1.0 - 0.5 * (trace_h + delta_h)
    return lambda_t, alpha_x, alpha_y


def _polygon_area_xy(xy: np.ndarray) -> float:
    x = xy[:, 0]
    y = xy[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _raw_peak_center_yx(kappa: np.ndarray, half_width_pixels: int = 10) -> Tuple[float, float]:
    center = einstein_radius_auto_center_yx(
        torch.as_tensor(kappa, dtype=torch.float64)[None],
        half_width_pixels=int(half_width_pixels),
    )[0]
    return float(center[0].item()), float(center[1].item())


def critical_curve_area_einstein_radius(
    kappa,
    *,
    pixel_scale_arcsec: float,
    center_yx: Optional[Tuple[float, float]] = None,
    require_enclosing_center: bool = True,
    reject_boundary_touching: bool = True,
    boundary_margin_pixels: float = 1.0,
) -> CriticalCurveResult:
    """Measure the area-equivalent central tangential critical curve and caustic.

    The selected curve is the largest valid closed tangential critical loop
    enclosing the supplied centre (the maintained raw per-sample kappa peak by
    default).  Unrelated loops are never silently substituted.
    """
    arr = _validate_kappa(kappa)
    scale = float(pixel_scale_arcsec)
    if center_yx is None:
        center_yx = _raw_peak_center_yx(arr)
    center_y, center_x = map(float, center_yx)
    margin = float(boundary_margin_pixels)
    if not np.isfinite(margin) or margin < 0.0:
        raise ValueError("boundary_margin_pixels must be finite and >= 0")

    lambda_t, alpha_x, alpha_y = tangential_eigenvalue_from_convergence(
        arr, pixel_scale_arcsec=scale
    )
    # contourpy returns vertices in (x=column, y=row) index coordinates.
    raw_contours_xy = contourpy.contour_generator(z=lambda_t).lines(0.0)
    candidates = []
    enclosing = []
    n = arr.shape[0]
    for contour_xy in raw_contours_xy:
        contour_xy = np.asarray(contour_xy, dtype=np.float64)
        if contour_xy.shape[0] < 4:
            continue
        # Open contours are boundary structures, not a finite Einstein loop.
        closed = float(np.linalg.norm(contour_xy[0] - contour_xy[-1])) <= 1.5
        cols = contour_xy[:, 0]
        rows = contour_xy[:, 1]
        boundary_touching = bool(
            np.any(rows <= margin)
            or np.any(rows >= float(n - 1) - margin)
            or np.any(cols <= margin)
            or np.any(cols >= float(n - 1) - margin)
        )
        if not closed:
            continue
        xy_pix = contour_xy
        contains = bool(MplPath(xy_pix, closed=True).contains_point((center_x, center_y)))
        area_pix2 = _polygon_area_xy(xy_pix)
        if not np.isfinite(area_pix2) or area_pix2 <= 0.0:
            continue
        item = {
            "xy": contour_xy,
            "xy_pix": xy_pix,
            "contains": contains,
            "boundary_touching": boundary_touching,
            "area_pix2": area_pix2,
        }
        candidates.append(item)
        if contains:
            enclosing.append(item)

    valid = [
        item for item in candidates
        if (not require_enclosing_center or item["contains"])
        and (not reject_boundary_touching or not item["boundary_touching"])
    ]
    if not valid:
        if require_enclosing_center and not enclosing:
            status = "no_enclosing_loop"
        elif reject_boundary_touching and any(item["contains"] for item in candidates):
            status = "enclosing_loop_touches_boundary"
        else:
            status = "no_valid_closed_loop"
        return CriticalCurveResult(
            radius_arcsec=float("nan"), area_arcsec2=float("nan"), status=status,
            num_candidate_loops=len(candidates), num_enclosing_loops=len(enclosing),
            selected_encloses_center=False, boundary_valid=False,
            critical_curve_xy_arcsec=None, caustic_xy_arcsec=None,
        )

    selected = max(valid, key=lambda item: item["area_pix2"])
    contour_xy = selected["xy"]
    cols = contour_xy[:, 0]
    rows = contour_xy[:, 1]
    theta_x = (cols - 0.5 * float(n - 1)) * scale
    theta_y = (rows - 0.5 * float(n - 1)) * scale
    critical_xy = np.column_stack((theta_x, theta_y))

    alpha_x_curve = map_coordinates(alpha_x, [rows, cols], order=1, mode="nearest")
    alpha_y_curve = map_coordinates(alpha_y, [rows, cols], order=1, mode="nearest")
    caustic_xy = np.column_stack((theta_x - alpha_x_curve, theta_y - alpha_y_curve))

    area_arcsec2 = float(selected["area_pix2"] * scale * scale)
    radius = float(math.sqrt(area_arcsec2 / math.pi))
    return CriticalCurveResult(
        radius_arcsec=radius,
        area_arcsec2=area_arcsec2,
        status="selected_enclosing",
        num_candidate_loops=len(candidates),
        num_enclosing_loops=len(enclosing),
        selected_encloses_center=bool(selected["contains"]),
        boundary_valid=not bool(selected["boundary_touching"]),
        critical_curve_xy_arcsec=critical_xy,
        caustic_xy_arcsec=caustic_xy,
    )

def critical_curve_enclosed_kappa_area_arcsec2(
    kappa,
    result: CriticalCurveResult,
    *,
    pixel_scale_arcsec: float,
    supersampling: int = 8,
) -> float:
    """Integrate ``kappa dA`` inside the selected tangential critical curve.

    The selected contour is rasterized with uniform sub-pixel sampling so the
    boundary does not jump by whole native pixels.  The return value has units
    of arcsec^2 because kappa is dimensionless.  Invalid/unselected critical
    curves return NaN rather than substituting another loop.
    """
    arr = _validate_kappa(kappa)
    if result is None or not result.valid or result.critical_curve_xy_arcsec is None:
        return float("nan")
    scale = float(pixel_scale_arcsec)
    nsub = int(supersampling)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("pixel_scale_arcsec must be finite and positive")
    if nsub < 1:
        raise ValueError("supersampling must be >= 1")

    contour = np.asarray(result.critical_curve_xy_arcsec, dtype=float)
    if contour.ndim != 2 or contour.shape[1] != 2 or contour.shape[0] < 4:
        return float("nan")
    path = MplPath(contour, closed=True)
    n = arr.shape[0]
    center = 0.5 * float(n - 1)
    sub = ((np.arange(nsub, dtype=float) + 0.5) / float(nsub) - 0.5) * scale

    # Restrict rasterization to the contour bounding box plus one native pixel.
    # Observation ensembles can contain many samples, so evaluating the full
    # convergence grid at every sub-pixel would make this secondary diagnostic
    # unnecessarily expensive.
    x_min, y_min = np.nanmin(contour, axis=0) - scale
    x_max, y_max = np.nanmax(contour, axis=0) + scale
    col_min = max(0, int(np.floor(x_min / scale + center)))
    col_max = min(n - 1, int(np.ceil(x_max / scale + center)))
    row_min = max(0, int(np.floor(y_min / scale + center)))
    row_max = min(n - 1, int(np.ceil(y_max / scale + center)))
    yy, xx = np.mgrid[row_min:row_max + 1, col_min:col_max + 1]
    x_center = (xx - center) * scale
    y_center = (yy - center) * scale
    coverage = np.zeros_like(x_center, dtype=float)
    for dy in sub:
        for dx in sub:
            points = np.column_stack(((x_center + dx).ravel(), (y_center + dy).ravel()))
            coverage += path.contains_points(points, radius=1.0e-12).reshape(x_center.shape)
    coverage /= float(nsub * nsub)
    local_kappa = arr[row_min:row_max + 1, col_min:col_max + 1]
    return float(np.sum(local_kappa * coverage) * scale * scale)
