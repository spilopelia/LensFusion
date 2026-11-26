"""Effective elliptical power-law compression of pixelated convergence maps.

The EPL is a literature-facing post-processing summary.  It is not part of the
inference parameterization and must never be used to replace the sampled kappa
field in the forward model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Dict, Optional, Sequence, Tuple

import contourpy
import numpy as np
from scipy.optimize import least_squares
from utils.radial_morphology import contour_sequence_status, ISODENSITY_TARGET_RADII_RE, CONTOUR_MIN_RADIUS_PIXELS


# Shared conventional EPL domain; endpoint margins are numerical, not physical cuts.
MASS_SCALAR_VERSION = "epl_host_reference_windows_v3"
# Bump for optimizer/initialization changes even if the scientific definition stays.
EPL_NUMERICAL_VERSION = "robust_fixed_then_free_v1"
EPL_ENDPOINT_MARGIN = 1.0e-3
MASS_Q_MIN = EPL_ENDPOINT_MARGIN
EPL_T_MIN = EPL_ENDPOINT_MARGIN
EPL_T_MAX = 2.0 - EPL_ENDPOINT_MARGIN


@dataclass(frozen=True)
class EffectiveEPLFit:
    success: bool
    center_y_pix: float
    center_x_pix: float
    center_offset_y_arcsec: float
    center_offset_x_arcsec: float
    q: float
    pa_image_deg: float
    t: float
    gamma_prime: float
    normalization_at_re: float
    mismatch_log_rms: float
    fit_r_min_arcsec: float
    fit_r_max_arcsec: float
    fit_pixel_count: int
    message: str = ""
    robust_cost_per_fit_pixel: float = float("nan")

    parameter_diagnostics: Dict[str, object] = field(default_factory=dict)
    mass_scalar_version: str = MASS_SCALAR_VERSION
    fit_requested_r_min_arcsec: float = float("nan")
    fit_requested_r_max_arcsec: float = float("nan")
    fit_max_enclosed_radius_arcsec: float = float("nan")
    fit_center_y_pix: float = float("nan")
    fit_center_x_pix: float = float("nan")

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def resolve_epl_fit_annulus(shape_hw, *, pixel_scale, center_yx, radius_arcsec):
    """Cap a circular data aperture at the nearest pixel-footprint boundary.

    The half-pixel convention matches the complete-circle ER calculation.
    This centre is fixed even when the model centre is subsequently fitted.
    """
    h, w = map(int, shape_hw)
    ps = float(pixel_scale)
    cy, cx = map(float, center_yx)
    lo, requested_hi = map(float, radius_arcsec)
    if min(h, w) < 1 or not np.isfinite(ps) or ps <= 0:
        raise ValueError("EPL aperture requires a nonempty grid and positive finite pixel_scale")
    edge = ps * min(cy + .5, h - .5 - cy, cx + .5, w - .5 - cx)
    hi = min(requested_hi, edge)
    status = "available"
    if not np.all(np.isfinite([cy, cx])) or not np.isfinite(edge) or edge <= 0:
        status = "invalid_reference_center"
    elif not np.all(np.isfinite([lo, requested_hi])) or lo <= 0:
        status = "invalid_reference_radius"
    elif lo >= hi:
        status = "empty_window"
    return dict(status=status, fit_r_min_arcsec=lo, fit_r_max_arcsec=hi,
        fit_requested_r_min_arcsec=lo, fit_requested_r_max_arcsec=requested_hi,
        fit_max_enclosed_radius_arcsec=float(edge), fit_center_y_pix=cy, fit_center_x_pix=cx)


@dataclass(frozen=True)
class IsodensityStructureProfile:
    """Isodensity-contour morphology for one convergence map.

    The supplied ``center_y_pix/x_pix`` is the fixed global reference centre
    (the production free-centre global EPL mass centre). Each requested kappa
    contour is selected as the closed contour enclosing that reference centre.

    Two ellipse fits are then kept deliberately separate:

    * ``free_*`` is the primary isodensity shape fit. Its centre, q, and PA are
      free, so radial centroid drift is not forced into ellipticity or PA.
    * ``fixed_*`` keeps the global reference centre fixed and is used only for
      the fixed-centre m=1 lopsidedness diagnostic.

    Higher-order m=3 and m=4 residuals are measured around the free-centre
    ellipse, after translation/q/PA have been absorbed. Harmonic coefficients
    are fractional radial coefficients in the fitted ellipse frame, not lens
    potential multipole parameters.
    """

    center_y_pix: float
    center_x_pix: float
    target_radius_re: np.ndarray
    contour_level_kappa: np.ndarray
    radius_re: np.ndarray
    radius_arcsec: np.ndarray

    free_fit_success: np.ndarray
    free_center_y_pix: np.ndarray
    free_center_x_pix: np.ndarray
    free_q: np.ndarray
    free_pa_image_deg: np.ndarray
    free_ellipse_mismatch_log_rms: np.ndarray
    free_pa_reliable: np.ndarray
    free_center_offset_arcsec: np.ndarray

    fixed_fit_success: np.ndarray
    fixed_q: np.ndarray
    fixed_pa_image_deg: np.ndarray
    fixed_ellipse_mismatch_log_rms: np.ndarray
    fixed_pa_reliable: np.ndarray

    contour_point_count: np.ndarray
    contour_area_pix2: np.ndarray
    contour_profile_valid: np.ndarray
    contour_profile_status: np.ndarray

    fixed_m1_cos: np.ndarray
    fixed_m1_sin: np.ndarray
    fixed_m1_fractional_amplitude: np.ndarray
    fixed_m1_phase_deg: np.ndarray

    free_m3_cos: np.ndarray
    free_m3_sin: np.ndarray
    free_m3_fractional_amplitude: np.ndarray
    free_m3_phase_deg: np.ndarray

    free_m4_cos: np.ndarray
    free_m4_sin: np.ndarray
    free_m4_fractional_amplitude: np.ndarray
    free_m4_phase_deg: np.ndarray


@dataclass(frozen=True)
class RadialMassStructureProfile:
    """Radially resolved EPL-equivalent structure of one convergence map.

    The centre is fixed for the whole profile.  ``gamma_prime`` is estimated
    independently from the circularized convergence profile.  At each radial
    annulus, only normalization, q, and PA are then fitted with that local slope
    held fixed.  This exposes radial structure without allowing a wandering
    centre or q/slope covariance to manufacture gradients.
    """

    center_y_pix: float
    center_x_pix: float
    radius_re: np.ndarray
    radius_arcsec: np.ndarray
    q: np.ndarray
    pa_image_deg: np.ndarray
    gamma_prime: np.ndarray
    shape_mismatch_log_rms: np.ndarray
    shape_fit_pixel_count: np.ndarray
    slope_fit_bin_count: np.ndarray


def _local_log_slope(
    radius_arcsec: np.ndarray,
    profile: np.ndarray,
    *,
    einstein_radius_arcsec: float,
    center_re: float,
    window_re: float,
    min_bins: int,
) -> Tuple[float, int]:
    re = float(einstein_radius_arcsec)
    half = 0.5 * float(window_re)
    r_re = np.asarray(radius_arcsec, dtype=float) / re
    values = np.asarray(profile, dtype=float)
    valid = (
        np.isfinite(r_re)
        & np.isfinite(values)
        & (r_re > 0.0)
        & (values > 0.0)
        & (r_re >= float(center_re) - half)
        & (r_re <= float(center_re) + half)
    )
    n = int(np.count_nonzero(valid))
    if n < int(min_bins):
        return float("nan"), n
    log_r = np.log(r_re[valid])
    log_k = np.log(values[valid])
    slope_guess = -float(np.polyfit(log_r, log_k, 1)[0]) if n >= 2 else 1.0
    intercept_guess = float(np.median(log_k + slope_guess * log_r))

    def residual(params):
        intercept, slope = params
        return intercept - slope * log_r - log_k

    result = least_squares(
        residual,
        np.asarray([intercept_guess, slope_guess], dtype=float),
        loss="soft_l1",
        f_scale=0.10,
        max_nfev=500,
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        return float("nan"), n
    return float(result.x[1]), n


def _fit_local_shape_at_fixed_slope(
    image: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    circular_radius_arcsec: np.ndarray,
    *,
    einstein_radius_arcsec: float,
    slope_t: float,
    annulus_min_re: float,
    annulus_max_re: float,
    initial_q: float,
    initial_pa_rad: float,
    min_pixels: int,
    pixel_scale: float,
) -> Tuple[float, float, float, int]:
    re = float(einstein_radius_arcsec)
    valid = (
        np.isfinite(image)
        & (image > 0.0)
        & np.isfinite(circular_radius_arcsec)
        & (circular_radius_arcsec >= float(annulus_min_re) * re)
        & (circular_radius_arcsec <= float(annulus_max_re) * re)
    )
    n = int(np.count_nonzero(valid))
    if n < int(min_pixels) or not np.isfinite(slope_t):
        return float("nan"), float("nan"), float("nan"), n

    xv = x[valid]
    yv = y[valid]
    data = image[valid]
    eps = max(1.0e-10, float(np.percentile(data, 1)) * 1.0e-3)
    data_log = np.log(np.maximum(data, eps))
    q0 = float(np.clip(initial_q, MASS_Q_MIN + 1e-8, 0.999999))
    phi0 = float(initial_pa_rad % np.pi)
    phi0 = min(max(phi0, 1.0e-8), np.pi - 1.0e-8)
    amp0 = max(float(np.median(data)), 1.0e-8)

    def residual(params):
        log_amp, q, phi = params
        rell = _elliptical_radius(xv, yv, q, phi)
        safe_r = np.maximum(rell, 0.05 * float(pixel_scale))
        model_log = log_amp - float(slope_t) * np.log(safe_r / re)
        return model_log - data_log

    result = least_squares(
        residual,
        np.asarray([np.log(amp0), q0, phi0], dtype=float),
        bounds=(
            np.asarray([np.log(1.0e-8), MASS_Q_MIN, 0.0], dtype=float),
            np.asarray([np.log(1.0e4), 1.0, np.pi], dtype=float),
        ),
        loss="soft_l1",
        f_scale=0.15,
        max_nfev=1000,
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        return float("nan"), float("nan"), float("nan"), n
    log_resid = residual(result.x)
    mismatch = float(np.sqrt(np.mean(log_resid**2)))
    return (
        float(result.x[1]),
        float(np.degrees(result.x[2] % np.pi)),
        mismatch,
        n,
    )


def radial_mass_structure_profile(
    kappa,
    *,
    pixel_scale: float,
    einstein_radius_arcsec: float,
    center_yx: Tuple[float, float],
    radius_range_re: Sequence[float] = (0.2, 2.2),
    annulus_width_re: float = 0.2,
    slope_window_re: float = 0.4,
    compute_annular_shape: bool = True,
    min_shape_pixels: int = 24,
    min_slope_bins: int = 4,
    initial_q: Optional[float] = None,
    initial_pa_image_deg: Optional[float] = None,
) -> RadialMassStructureProfile:
    """Measure q(R), PA(R), and local effective density slope from pixelated kappa.

    ``compute_annular_shape=False`` retains the identical circular slope grid
    and estimator while leaving annular q/PA unavailable. Contour reporting
    supplies its independent shape, so those optional annular fits are unnecessary.

    Radial shape is not a sequence of fully free EPL fits.  The supplied centre
    remains fixed across all annuli; gamma' is inferred from the circularized
    radial profile; and each annular 2-D fit solves only for normalization, q,
    and PA with that local slope fixed.  Reported density slopes require
    the entire circular slope-fitting window to be inside the sampled map;
    this reporting mask does not change the slope used for annular q/PA fits.
    For a true constant-shape EPL this recovers its q/PA/slope, while real
    radial changes remain visible.
    """
    image = _as_2d(kappa)
    ps = float(pixel_scale)
    re = float(einstein_radius_arcsec)
    cy, cx = map(float, center_yx)
    bounds = tuple(float(v) for v in radius_range_re)
    if len(bounds) != 2 or not (0.0 < bounds[0] < bounds[1]):
        raise ValueError(f"radius_range_re must be (positive min,max), got {radius_range_re}")
    width = float(annulus_width_re)
    slope_window = float(slope_window_re)
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("annulus_width_re must be positive and finite")
    if not np.isfinite(slope_window) or slope_window <= 0.0:
        raise ValueError("slope_window_re must be positive and finite")
    if int(min_shape_pixels) < 3 or int(min_slope_bins) < 2:
        raise ValueError("minimum radial-structure sample counts are too small")
    if not np.isfinite(re) or re <= 0.0:
        empty = np.asarray([], dtype=float)
        return RadialMassStructureProfile(
            cy, cx, empty, empty, empty, empty, empty, empty,
            np.asarray([], dtype=int), np.asarray([], dtype=int),
        )

    centers = np.arange(bounds[0] + 0.5 * width, bounds[1], width, dtype=float)
    centers = centers[centers + 0.5 * width <= bounds[1] + 1.0e-9]
    radius_arcsec = centers * re
    q_values = np.full(centers.shape, np.nan, dtype=float)
    pa_values = np.full(centers.shape, np.nan, dtype=float)
    gamma_values = np.full(centers.shape, np.nan, dtype=float)
    mismatch_values = np.full(centers.shape, np.nan, dtype=float)
    shape_counts = np.zeros(centers.shape, dtype=int)
    slope_counts = np.zeros(centers.shape, dtype=int)

    x, y = _coordinates(image.shape, (cy, cx), ps)
    circular_radius = np.hypot(x, y)
    r_prof, k_prof = radial_profile(image, center_yx=(cy, cx), pixel_scale=ps)
    # Full circular averages require coverage in every direction. Use pixel
    # centres as the conservative map boundary because radial_profile bins
    # the sampled pixel centres, not continuous extrapolated kappa.
    ny, nx = image.shape
    fully_covered_radius = ps * min(cy, cx, ny - 1 - cy, nx - 1 - cx)
    full_mask = (
        np.isfinite(image)
        & (image > 0.0)
        & (circular_radius >= bounds[0] * re)
        & (circular_radius <= bounds[1] * re)
    )
    if initial_q is None or initial_pa_image_deg is None:
        q_seed, phi_seed = _initial_shape(image, x, y, full_mask)
    else:
        q_seed = float(np.clip(initial_q, MASS_Q_MIN, 1.0))
        phi_seed = float(np.radians(initial_pa_image_deg) % np.pi)

    for j, center_re in enumerate(centers):
        slope_t, slope_n = _local_log_slope(
            r_prof,
            k_prof,
            einstein_radius_arcsec=re,
            center_re=float(center_re),
            window_re=slope_window,
            min_bins=int(min_slope_bins),
        )
        slope_counts[j] = int(slope_n)
        # Circular averages must have complete coverage through the entire
        # slope window, including when that slope is used by annular EPL fits.
        slope_outer_radius = (float(center_re) + 0.5 * slope_window) * re
        slope_supported = slope_outer_radius <= fully_covered_radius + 1.0e-10
        if slope_supported and np.isfinite(slope_t):
            gamma_values[j] = float(slope_t + 1.0)
        if not compute_annular_shape:
            continue
        annulus_outer_radius = (float(center_re) + 0.5 * width) * re
        if not slope_supported or annulus_outer_radius > fully_covered_radius + 1.0e-10:
            continue
        q_j, pa_j, mismatch_j, shape_n = _fit_local_shape_at_fixed_slope(
            image,
            x,
            y,
            circular_radius,
            einstein_radius_arcsec=re,
            slope_t=slope_t,
            annulus_min_re=float(center_re - 0.5 * width),
            annulus_max_re=float(center_re + 0.5 * width),
            initial_q=q_seed,
            initial_pa_rad=phi_seed,
            min_pixels=int(min_shape_pixels),
            pixel_scale=ps,
        )
        shape_counts[j] = int(shape_n)
        q_values[j] = q_j
        pa_values[j] = pa_j
        mismatch_values[j] = mismatch_j
        if np.isfinite(q_j) and np.isfinite(pa_j):
            q_seed = q_j
            phi_seed = float(np.radians(pa_j) % np.pi)

    return RadialMassStructureProfile(
        center_y_pix=cy,
        center_x_pix=cx,
        radius_re=centers,
        radius_arcsec=radius_arcsec,
        q=q_values,
        pa_image_deg=pa_values,
        gamma_prime=gamma_values,
        shape_mismatch_log_rms=mismatch_values,
        shape_fit_pixel_count=shape_counts,
        slope_fit_bin_count=slope_counts,
    )


def _as_2d(kappa) -> np.ndarray:
    arr = np.asarray(kappa, dtype=float)
    if arr.ndim == 3:
        arr = np.clip(arr, 0.0, None).sum(axis=0)
    elif arr.ndim == 2:
        arr = np.clip(arr, 0.0, None)
    else:
        raise ValueError(f"kappa must be [C,H,W] or [H,W], got {arr.shape}")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _coordinates(shape: Tuple[int, int], center_yx: Tuple[float, float], pixel_scale: float):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    cy, cx = map(float, center_yx)
    x = (xx - cx) * float(pixel_scale)
    y = (yy - cy) * float(pixel_scale)  # production convention: +y is row-down
    return x, y


def _elliptical_radius(x, y, q: float, phi_rad: float):
    c = np.cos(phi_rad)
    s = np.sin(phi_rad)
    xp = c * x + s * y
    yp = -s * x + c * y
    q = float(q)
    return np.sqrt(np.maximum(q * xp * xp + yp * yp / q, 0.0))


def _initial_shape(kappa: np.ndarray, x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    weights = np.where(mask, np.maximum(kappa, 0.0), 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return 0.9, 0.0
    xx = float(np.sum(weights * x * x) / total)
    yy = float(np.sum(weights * y * y) / total)
    xy = float(np.sum(weights * x * y) / total)
    matrix = np.asarray([[xx, xy], [xy, yy]], dtype=float)
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 1.0e-12)
    major = vectors[:, order[0]]
    q = float(np.sqrt(values[1] / values[0]))
    q = float(np.clip(q, MASS_Q_MIN, 1.0))
    phi = float(np.arctan2(major[1], major[0]) % np.pi)
    return q, phi


def fit_effective_epl(
    kappa,
    *,
    pixel_scale: float,
    einstein_radius_arcsec: float,
    center_yx: Tuple[float, float],
    center_free: bool = False,
    fit_radius_factors: Sequence[float] = (0.5, 1.5),
    max_center_offset_re: float = 0.5,
    einstein_radius_matched: bool = False,
    initial_fit: Optional[EffectiveEPLFit] = None,
    fit_radius_arcsec: Optional[Sequence[float]] = None,
) -> EffectiveEPLFit:
    """Fit an effective 2-D elliptical power-law to one kappa realization.

    Residuals are logarithmic, so the optimization measures fractional profile
    mismatch rather than allowing the high-kappa centre to dominate. Pixels are
    selected by circular radius around the supplied aperture centre, capped at
    the largest contained pixel-footprint circle. Freeing the EPL centre measures
    offset without moving that annulus. The residual count must exceed the number
    of fitted parameters; no scientific minimum-width or area cut is imposed.

    When ``center_free=True``, a successful ``initial_fit`` seeds the shared
    normalization/shape/slope parameters while the centre displacement starts
    at zero.  This is used to nest the free-centre production fit cleanly inside
    the already-optimized fixed-centre solution.

    ``einstein_radius_matched`` is reserved for diagnostics that need a smooth
    null with the same circularized/area-preserving Einstein scale as the input
    reconstruction. In that mode the normalization is not independently fitted:

        kappa(R) = (2 - t) / 2 * (R / R_E)^(-t)

    for the area-preserving elliptical radius used in this module. The historical
    literature-facing effective-EPL compression keeps the default free
    normalization and is therefore unchanged.
    """
    image = _as_2d(kappa)
    re = float(einstein_radius_arcsec)
    ps = float(pixel_scale)
    cy0, cx0 = map(float, center_yx)
    factors = tuple(float(v) for v in fit_radius_factors)
    if len(factors) != 2 or not np.all(np.isfinite(factors)) or not (0.0 < factors[0] < factors[1]):
        raise ValueError(f"fit_radius_factors must be (positive min,max), got {fit_radius_factors}")
    if not np.isfinite(re) or re <= 0.0:
        return _failed_fit(cy0, cx0, re, factors, "nonfinite_einstein_radius")
    if not np.isfinite(ps) or ps <= 0:
        raise ValueError("pixel_scale must be finite and positive")
    requested_radius = tuple(v * re for v in factors)
    if fit_radius_arcsec is not None:
        absolute = tuple(float(v) for v in fit_radius_arcsec)
        if len(absolute) != 2 or not np.all(np.isfinite(absolute)) or not 0 < absolute[0] < absolute[1]:
            raise ValueError("fit_radius_arcsec must contain two positive increasing finite radii")
        factors = tuple(v / re for v in absolute)
        requested_radius = absolute
    fit_window = resolve_epl_fit_annulus(image.shape, pixel_scale=ps, center_yx=(cy0, cx0),
        radius_arcsec=requested_radius)
    if fit_window["status"] != "available":
        return _failed_fit(cy0, cx0, re, factors, fit_window["status"], fit_window=fit_window)
    x0, y0 = _coordinates(image.shape, (cy0, cx0), ps)
    radius = np.hypot(x0, y0)
    rmin = fit_window["fit_r_min_arcsec"]
    rmax = fit_window["fit_r_max_arcsec"]
    valid = (
        np.isfinite(image)
        & (image > 0.0)
        & np.isfinite(radius)
        & (radius >= rmin)
        & (radius <= rmax)
    )
    nfit = int(np.count_nonzero(valid))
    parameter_count = (3 if einstein_radius_matched else 4) + (2 if center_free else 0)
    if nfit <= parameter_count:
        return _failed_fit(cy0, cx0, re, factors,
            f"insufficient_fit_pixels:{nfit};parameters:{parameter_count}",
            fit_window=fit_window, fit_pixel_count=nfit)
    # A free amplitude and a radial slope need distinct sampled radii. This is
    # only an exact degeneracy guard, not a scientific minimum-width cut.
    if not einstein_radius_matched and np.ptp(radius[valid]) == 0:
        return _failed_fit(cy0, cx0, re, factors, "degenerate_radial_support",
            fit_window=fit_window, fit_pixel_count=nfit)

    q0, phi0 = _initial_shape(image, x0, y0, valid)
    r_at_re = valid & (radius >= 0.9 * re) & (radius <= 1.1 * re)
    amp0 = float(np.median(image[r_at_re])) if np.any(r_at_re) else float(np.median(image[valid]))
    amp0 = max(amp0, 1.0e-5)
    eps = max(1.0e-8, float(np.percentile(image[valid], 1)) * 1.0e-3)
    data_log = np.log(np.maximum(image[valid], eps))

    warm_start = bool(
        center_free
        and initial_fit is not None
        and initial_fit.success
        and np.isfinite(initial_fit.t)
        and np.isfinite(initial_fit.q)
        and np.isfinite(initial_fit.pa_image_deg)
    )
    warm_t = float(initial_fit.t) if warm_start else 1.0
    warm_q = float(initial_fit.q) if warm_start else q0
    warm_phi = float(np.radians(initial_fit.pa_image_deg) % np.pi) if warm_start else phi0

    if einstein_radius_matched:
        # A positive finite EPL mass inside R_E requires t < 2. Restrict only
        # this diagnostic branch; the historical free-normalization fit keeps
        # its established bounds below.
        if center_free:
            max_offset_arcsec = max(float(max_center_offset_re) * re, ps)
            max_offset_pix = max_offset_arcsec / ps
            lower = np.asarray([EPL_T_MIN, MASS_Q_MIN, 0.0, -max_offset_pix, -max_offset_pix], dtype=float)
            upper = np.asarray([EPL_T_MAX, 1.0, np.pi, max_offset_pix, max_offset_pix], dtype=float)
            p0 = np.asarray([
                np.clip(warm_t, lower[0], upper[0]),
                np.clip(warm_q, lower[1], upper[1]),
                np.clip(warm_phi, lower[2], np.nextafter(upper[2], lower[2])),
                0.0,
                0.0,
            ], dtype=float)
        else:
            p0 = np.asarray([1.0, q0, phi0], dtype=float)
            lower = np.asarray([EPL_T_MIN, MASS_Q_MIN, 0.0], dtype=float)
            upper = np.asarray([EPL_T_MAX, 1.0, np.pi], dtype=float)
    elif center_free:
        max_offset_arcsec = max(float(max_center_offset_re) * re, ps)
        max_offset_pix = max_offset_arcsec / ps
        lower = np.asarray([np.log(1.0e-6), EPL_T_MIN, MASS_Q_MIN, 0.0, -max_offset_pix, -max_offset_pix])
        upper = np.asarray([np.log(1.0e3), EPL_T_MAX, 1.0, np.pi, max_offset_pix, max_offset_pix])
        warm_amp = (
            float(initial_fit.normalization_at_re)
            if warm_start and np.isfinite(initial_fit.normalization_at_re) and initial_fit.normalization_at_re > 0.0
            else amp0
        )
        p0 = np.asarray([
            np.clip(np.log(warm_amp), lower[0], upper[0]),
            np.clip(warm_t, lower[1], upper[1]),
            np.clip(warm_q, lower[2], upper[2]),
            np.clip(warm_phi, lower[3], np.nextafter(upper[3], lower[3])),
            0.0,
            0.0,
        ], dtype=float)
    else:
        p0 = np.asarray([np.log(amp0), 1.0, q0, phi0], dtype=float)
        lower = np.asarray([np.log(1.0e-6), EPL_T_MIN, MASS_Q_MIN, 0.0])
        upper = np.asarray([np.log(1.0e3), EPL_T_MAX, 1.0, np.pi])

    yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]

    def unpack_params(params):
        if einstein_radius_matched:
            slope, q, phi = params[:3]
            log_amp = float(np.log(max((2.0 - float(slope)) / 2.0, 1.0e-12)))
            offset_start = 3
        else:
            log_amp, slope, q, phi = params[:4]
            offset_start = 4
        if center_free:
            dy_pix, dx_pix = params[offset_start : offset_start + 2]
        else:
            dy_pix = dx_pix = 0.0
        return float(log_amp), float(slope), float(q), float(phi), float(dy_pix), float(dx_pix)

    def model_from_params(params):
        log_amp, slope, q, phi, dy_pix, dx_pix = unpack_params(params)
        x = (xx - (cx0 + dx_pix)) * ps
        y = (yy - (cy0 + dy_pix)) * ps
        rell = _elliptical_radius(x, y, q, phi)
        safe_r = np.maximum(rell, 0.05 * ps)
        model = np.exp(log_amp) * np.power(safe_r / re, -slope)
        return model

    def residual(params):
        model = model_from_params(params)
        return np.log(np.maximum(model[valid], eps)) - data_log

    result = least_squares(
        residual,
        p0,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=0.15,
        max_nfev=2000,
    )
    params = result.x
    model = model_from_params(params)
    log_resid = np.log(np.maximum(model[valid], eps)) - data_log
    mismatch = float(np.sqrt(np.mean(log_resid**2)))
    robust_cost_per_fit_pixel = float(2.0 * result.cost / max(nfit, 1))
    if not result.success or not np.all(np.isfinite(result.x)) or not np.isfinite(mismatch):
        return _failed_fit(cy0, cx0, re, factors, str(result.message),
            fit_window=fit_window, fit_pixel_count=nfit)
    log_amp, t, q, phi, dy_pix, dx_pix = unpack_params(params)
    phi = float(phi % np.pi)
    names = (["t", "q", "pa"] if einstein_radius_matched else ["log_normalization", "t", "q", "pa"])
    if center_free:
        names += ["center_y_pixels", "center_x_pixels"]
    diagnostics = {
        name: dict(value=float(params[i]), lower=float(lower[i]), upper=float(upper[i]),
                   distance_lower=float(params[i] - lower[i]), distance_upper=float(upper[i] - params[i]),
                   active=int(result.active_mask[i]), periodic=(name == "pa"))
        for i, name in enumerate(names)
    }
    return EffectiveEPLFit(
        success=bool(result.success and np.isfinite(mismatch)),
        center_y_pix=cy0 + dy_pix,
        center_x_pix=cx0 + dx_pix,
        center_offset_y_arcsec=dy_pix * ps,
        center_offset_x_arcsec=dx_pix * ps,
        q=q,
        pa_image_deg=float(np.degrees(phi)),
        t=t,
        gamma_prime=t + 1.0,
        normalization_at_re=float(np.exp(log_amp)),
        mismatch_log_rms=mismatch,
        fit_r_min_arcsec=rmin,
        fit_r_max_arcsec=rmax,
        fit_pixel_count=nfit,
        message=str(result.message),
        robust_cost_per_fit_pixel=robust_cost_per_fit_pixel,
        parameter_diagnostics=diagnostics,
        **{k: v for k, v in fit_window.items() if k not in {"status", "fit_r_min_arcsec", "fit_r_max_arcsec"}},
    )


def effective_epl_einstein_radius_arcsec(
    fit: EffectiveEPLFit,
    *,
    reference_einstein_radius_arcsec: float,
) -> float:
    """Return the EPL's area-preserving mean-convergence Einstein radius.

    For ``kappa=A (R/R_ref)^(-t)`` with this module's area-preserving
    elliptical coordinate, ``<kappa>(<R)=2A/(2-t) (R/R_ref)^(-t)``. The
    returned radius is therefore the scale where the enclosed mean convergence
    equals one. It is a diagnostic of mass-normalization consistency; it is not
    substituted for the reconstruction's maintained Einstein-radius estimator.
    """
    re = float(reference_einstein_radius_arcsec)
    if not fit.success or not np.isfinite(re) or re <= 0.0:
        return float("nan")
    t = float(fit.t)
    amp = float(fit.normalization_at_re)
    if not (np.isfinite(t) and np.isfinite(amp) and 0.0 < t < 2.0 and amp > 0.0):
        return float("nan")
    factor = 2.0 * amp / (2.0 - t)
    if not np.isfinite(factor) or factor <= 0.0:
        return float("nan")
    log_radius = math.log(re) + math.log(factor) / t
    if not np.isfinite(log_radius) or log_radius > math.log(np.finfo(float).max) or log_radius < math.log(np.finfo(float).tiny):
        return float("nan")
    return float(math.exp(log_radius))

def _failed_fit(cy: float, cx: float, re: float, factors: Sequence[float], message: str,
                *, fit_window=None, fit_pixel_count=0) -> EffectiveEPLFit:
    rmin = float("nan") if not np.isfinite(re) else factors[0] * re
    rmax = float("nan") if not np.isfinite(re) else factors[1] * re
    return EffectiveEPLFit(
        success=False,
        center_y_pix=float(cy),
        center_x_pix=float(cx),
        center_offset_y_arcsec=0.0,
        center_offset_x_arcsec=0.0,
        q=float("nan"),
        pa_image_deg=float("nan"),
        t=float("nan"),
        gamma_prime=float("nan"),
        normalization_at_re=float("nan"),
        mismatch_log_rms=float("nan"),
        fit_r_min_arcsec=float(rmin) if fit_window is None else fit_window["fit_r_min_arcsec"],
        fit_r_max_arcsec=float(rmax) if fit_window is None else fit_window["fit_r_max_arcsec"],
        fit_pixel_count=int(fit_pixel_count),
        message=str(message),
        robust_cost_per_fit_pixel=float("nan"),
        **({k: v for k, v in fit_window.items() if k not in {"status", "fit_r_min_arcsec", "fit_r_max_arcsec"}}
           if fit_window is not None else dict(fit_center_y_pix=float(cy), fit_center_x_pix=float(cx))),
    )


def evaluate_effective_epl_map(
    shape: Tuple[int, int],
    *,
    fit: EffectiveEPLFit,
    pixel_scale: float,
    einstein_radius_arcsec: float,
) -> np.ndarray:
    """Evaluate a fitted effective EPL on the original convergence grid."""
    if not fit.success:
        return np.full(shape, np.nan, dtype=float)
    x, y = _coordinates(shape, (fit.center_y_pix, fit.center_x_pix), pixel_scale)
    r = _elliptical_radius(x, y, fit.q, np.radians(fit.pa_image_deg))
    r = np.maximum(r, 0.05 * float(pixel_scale))
    return fit.normalization_at_re * np.power(r / float(einstein_radius_arcsec), -fit.t)


def radial_profile(
    image,
    *,
    center_yx: Tuple[float, float],
    pixel_scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return one-pixel annular mean profile, matching final diagnostics."""
    arr = _as_2d(image)
    yy, xx = np.mgrid[: arr.shape[0], : arr.shape[1]]
    rr_pix = np.sqrt((yy - float(center_yx[0])) ** 2 + (xx - float(center_yx[1])) ** 2)
    bins = np.floor(rr_pix).astype(int)
    finite = np.isfinite(arr)
    max_bin = int(bins[finite].max()) if finite.any() else 0
    sums = np.bincount(bins[finite].ravel(), weights=arr[finite].ravel(), minlength=max_bin + 1)
    counts = np.bincount(bins[finite].ravel(), minlength=max_bin + 1)
    profile = np.divide(sums, counts, out=np.full_like(sums, np.nan, dtype=float), where=counts > 0)
    radius = (np.arange(profile.size, dtype=float) + 0.5) * float(pixel_scale)
    return radius, profile


def _polygon_area_xy(vertices: np.ndarray) -> float:
    pts = np.asarray(vertices, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
        return float("nan")
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _point_in_polygon_xy(point_xy: Tuple[float, float], vertices: np.ndarray) -> bool:
    """Ray-casting containment for one closed contour in x/y pixel coordinates."""
    pts = np.asarray(vertices, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
        return False
    x, y = map(float, point_xy)
    xv = pts[:, 0]
    yv = pts[:, 1]
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        yi = float(yv[i]); yj = float(yv[j])
        xi = float(xv[i]); xj = float(xv[j])
        crosses = ((yi > y) != (yj > y))
        if crosses:
            denom = yj - yi
            x_cross = (xj - xi) * (y - yi) / denom + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _select_enclosing_contour(
    image: np.ndarray,
    *,
    level: float,
    center_yx: Tuple[float, float],
    target_radius_pix: float,
    boundary_margin_pix: float = 0.5,
) -> Optional[np.ndarray]:
    """Return the central closed contour whose area best matches the target radius."""
    if not np.isfinite(level):
        return None
    generator = contourpy.contour_generator(z=np.asarray(image, dtype=float), name="serial")
    candidates = []
    cy, cx = map(float, center_yx)
    target_area = math.pi * float(target_radius_pix) ** 2 if target_radius_pix > 0 else float("nan")
    h, w = image.shape
    for line in generator.lines(float(level)):
        vertices = np.asarray(line, dtype=float)
        if vertices.ndim != 2 or vertices.shape[0] < 8:
            continue
        if not np.all(np.isfinite(vertices)):
            continue
        if float(np.hypot(*(vertices[0] - vertices[-1]))) > 1.5:
            continue
        if (
            np.nanmin(vertices[:, 0]) <= boundary_margin_pix
            or np.nanmax(vertices[:, 0]) >= (w - 1 - boundary_margin_pix)
            or np.nanmin(vertices[:, 1]) <= boundary_margin_pix
            or np.nanmax(vertices[:, 1]) >= (h - 1 - boundary_margin_pix)
        ):
            continue
        if not _point_in_polygon_xy((cx, cy), vertices):
            continue
        area = _polygon_area_xy(vertices)
        if not np.isfinite(area) or area <= 0.0:
            continue
        score = abs(math.log(area / target_area)) if np.isfinite(target_area) and target_area > 0.0 else area
        candidates.append((score, area, vertices))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def _fit_isodensity_ellipse(
    vertices_xy_pix: np.ndarray,
    *,
    center_yx: Tuple[float, float],
    pixel_scale: float,
    center_free: bool,
    max_center_offset_arcsec: float,
    initial_q: float,
    initial_pa_image_deg: float,
) -> Tuple[bool, float, float, float, float, float]:
    """Fit one area-preserving ellipse to contour vertices.

    Returns ``success, q, PA_deg, mismatch, dy_pix, dx_pix``. The contour area
    fixes the ellipse's area-equivalent radius, so the fit measures shape rather
    than allowing a radial scale degree of freedom to absorb contour distortion.
    """
    vertices = np.asarray(vertices_xy_pix, dtype=float)
    if vertices.ndim != 2 or vertices.shape[0] < 8:
        return False, np.nan, np.nan, np.nan, 0.0, 0.0
    area_pix2 = _polygon_area_xy(vertices)
    if not np.isfinite(area_pix2) or area_pix2 <= 0.0:
        return False, np.nan, np.nan, np.nan, 0.0, 0.0
    radius_arcsec = math.sqrt(area_pix2 / math.pi) * float(pixel_scale)
    cy0, cx0 = map(float, center_yx)
    x_pix = vertices[:, 0]
    y_pix = vertices[:, 1]
    q0 = float(np.clip(initial_q, MASS_Q_MIN, 0.999999))
    phi0 = float(np.radians(initial_pa_image_deg) % np.pi)
    phi0 = min(max(phi0, 1.0e-8), np.pi - 1.0e-8)

    if center_free:
        max_offset_pix = max(float(max_center_offset_arcsec) / float(pixel_scale), 0.25)
        p0 = np.asarray([q0, phi0, 0.0, 0.0], dtype=float)
        lower = np.asarray([MASS_Q_MIN, 0.0, -max_offset_pix, -max_offset_pix], dtype=float)
        upper = np.asarray([1.0, np.pi, max_offset_pix, max_offset_pix], dtype=float)
    else:
        p0 = np.asarray([q0, phi0], dtype=float)
        lower = np.asarray([MASS_Q_MIN, 0.0], dtype=float)
        upper = np.asarray([1.0, np.pi], dtype=float)

    def unpack(params):
        q = float(params[0]); phi = float(params[1])
        if center_free:
            dy_pix = float(params[2]); dx_pix = float(params[3])
        else:
            dy_pix = dx_pix = 0.0
        return q, phi, dy_pix, dx_pix

    def residual(params):
        q, phi, dy_pix, dx_pix = unpack(params)
        x = (x_pix - (cx0 + dx_pix)) * float(pixel_scale)
        y = (y_pix - (cy0 + dy_pix)) * float(pixel_scale)
        rell = _elliptical_radius(x, y, q, phi)
        return np.log(np.maximum(rell, 1.0e-8) / max(radius_arcsec, 1.0e-8))

    result = least_squares(
        residual,
        p0,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=0.08,
        max_nfev=1000,
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        return False, np.nan, np.nan, np.nan, 0.0, 0.0
    q, phi, dy_pix, dx_pix = unpack(result.x)
    mismatch = float(np.sqrt(np.mean(residual(result.x) ** 2)))
    return True, q, float(np.degrees(phi % np.pi)), mismatch, dy_pix, dx_pix


def _contour_fourier_components(
    vertices_xy_pix: np.ndarray,
    *,
    center_yx: Tuple[float, float],
    pixel_scale: float,
    q: float,
    pa_image_deg: float,
    radius_arcsec: float,
    orders: Sequence[int],
) -> Dict[int, Tuple[float, float, float, float]]:
    """Return fractional radial Fourier components in the fitted ellipse frame.

    For each order m the returned tuple is ``(a_m, b_m, amplitude, phase_deg)``
    for

        delta_r / R = a_m cos(m theta) + b_m sin(m theta) + constant.

    ``phase_deg`` is the orientation phi in ``A cos[m(theta-phi)]`` and is
    reported modulo 360/m degrees. These are contour-shape coefficients, not
    lens-potential multipole parameters.
    """
    vertices = np.asarray(vertices_xy_pix, dtype=float)
    nan_tuple = (float("nan"),) * 4
    out = {int(m): nan_tuple for m in orders}
    if (
        vertices.ndim != 2
        or vertices.shape[0] < 8
        or not np.isfinite(radius_arcsec)
        or radius_arcsec <= 0.0
        or not np.isfinite(q)
        or not np.isfinite(pa_image_deg)
    ):
        return out

    cy, cx = map(float, center_yx)
    x = (vertices[:, 0] - cx) * float(pixel_scale)
    y = (vertices[:, 1] - cy) * float(pixel_scale)
    phi = float(np.radians(pa_image_deg))
    c = np.cos(phi)
    s = np.sin(phi)
    xp = c * x + s * y
    yp = -s * x + c * y
    safe_q = max(float(q), 1.0e-8)
    u = np.sqrt(safe_q) * xp
    v = yp / np.sqrt(safe_q)
    theta = np.arctan2(v, u)
    radial_fraction = np.hypot(u, v) / float(radius_arcsec) - 1.0
    finite = np.isfinite(theta) & np.isfinite(radial_fraction)
    if np.count_nonzero(finite) < 8:
        return out

    theta = theta[finite]
    radial_fraction = radial_fraction[finite]
    for order in orders:
        m = int(order)
        design = np.column_stack([
            np.cos(m * theta),
            np.sin(m * theta),
            np.ones_like(theta),
        ])
        coeff, *_ = np.linalg.lstsq(design, radial_fraction, rcond=None)
        a_m = float(coeff[0])
        b_m = float(coeff[1])
        amplitude = float(np.hypot(a_m, b_m))
        phase = float((np.degrees(np.arctan2(b_m, a_m)) / m) % (360.0 / m))
        out[m] = (a_m, b_m, amplitude, phase)
    return out


def isodensity_structure_profile(
    kappa,
    *,
    pixel_scale: float,
    einstein_radius_arcsec: float,
    center_yx: Tuple[float, float],
    target_radii_re: Sequence[float] = ISODENSITY_TARGET_RADII_RE,
    initial_q: Optional[float] = None,
    initial_pa_image_deg: Optional[float] = None,
    max_center_offset_re: float = 0.25,
    minimum_contour_points: int = 12,
) -> IsodensityStructureProfile:
    """Measure contour shape, centroid drift, and centre-aware harmonics.

    ``center_yx`` is the fixed global mass reference centre. The primary q/PA
    measurements come from a free-centre ellipse fit at every contour. A
    separate fixed-centre ellipse supplies only m=1. m=3 and m=4 are measured
    around the free-centre ellipse. Failed fits remain unavailable; there is no
    fallback that changes the scientific meaning of a point.
    """
    image = _as_2d(kappa)
    ps = float(pixel_scale)
    re = float(einstein_radius_arcsec)
    cy, cx = map(float, center_yx)
    target = np.asarray([float(v) for v in target_radii_re], dtype=float)
    if target.ndim != 1 or target.size == 0 or not np.all(np.isfinite(target)) or np.any(target <= 0.0):
        raise ValueError("target_radii_re must contain positive finite radii")
    if np.any(np.diff(target) <= 0.0):
        raise ValueError("target_radii_re must be strictly increasing")
    if not np.isfinite(max_center_offset_re) or float(max_center_offset_re) <= 0.0:
        raise ValueError("max_center_offset_re must be positive and finite")
    if int(minimum_contour_points) < 8:
        raise ValueError("minimum_contour_points must be >= 8")

    n = int(target.size)
    empty_float = lambda: np.full(n, np.nan, dtype=float)
    empty_bool = lambda: np.zeros(n, dtype=bool)

    def empty_profile(levels=None):
        if levels is None:
            levels = empty_float()
        return IsodensityStructureProfile(
            center_y_pix=cy,
            center_x_pix=cx,
            target_radius_re=target,
            contour_level_kappa=np.asarray(levels, dtype=float),
            radius_re=empty_float(),
            radius_arcsec=empty_float(),
            free_fit_success=empty_bool(),
            free_center_y_pix=empty_float(),
            free_center_x_pix=empty_float(),
            free_q=empty_float(),
            free_pa_image_deg=empty_float(),
            free_ellipse_mismatch_log_rms=empty_float(),
            free_pa_reliable=empty_bool(),
            free_center_offset_arcsec=empty_float(),
            fixed_fit_success=empty_bool(),
            fixed_q=empty_float(),
            fixed_pa_image_deg=empty_float(),
            fixed_ellipse_mismatch_log_rms=empty_float(),
            fixed_pa_reliable=empty_bool(),
            contour_point_count=np.zeros(n, dtype=int),
            contour_area_pix2=empty_float(),
            contour_profile_valid=empty_bool(),
            contour_profile_status=np.full(n, "profile_unavailable", dtype="U40"),
            fixed_m1_cos=empty_float(),
            fixed_m1_sin=empty_float(),
            fixed_m1_fractional_amplitude=empty_float(),
            fixed_m1_phase_deg=empty_float(),
            free_m3_cos=empty_float(),
            free_m3_sin=empty_float(),
            free_m3_fractional_amplitude=empty_float(),
            free_m3_phase_deg=empty_float(),
            free_m4_cos=empty_float(),
            free_m4_sin=empty_float(),
            free_m4_fractional_amplitude=empty_float(),
            free_m4_phase_deg=empty_float(),
        )

    if not np.isfinite(re) or re <= 0.0:
        return empty_profile()

    r_prof, k_prof = radial_profile(image, center_yx=(cy, cx), pixel_scale=ps)
    valid_prof = np.isfinite(r_prof) & np.isfinite(k_prof) & (k_prof > 0.0)
    if np.count_nonzero(valid_prof) < 2:
        levels = np.full(n, np.nan, dtype=float)
    else:
        levels = np.interp(
            target * re,
            r_prof[valid_prof],
            k_prof[valid_prof],
            left=np.nan,
            right=np.nan,
        )

    actual_r_re = empty_float()
    actual_r_arcsec = empty_float()
    free_success = empty_bool()
    free_center_y = empty_float()
    free_center_x = empty_float()
    free_q = empty_float()
    free_pa = empty_float()
    free_mismatch = empty_float()
    free_pa_reliable = empty_bool()
    free_center_offset = empty_float()
    fixed_success = empty_bool()
    fixed_q = empty_float()
    fixed_pa = empty_float()
    fixed_mismatch = empty_float()
    fixed_pa_reliable = empty_bool()
    point_count = np.zeros(n, dtype=int)
    area_pix2 = empty_float()

    fixed_m1_cos = empty_float()
    fixed_m1_sin = empty_float()
    fixed_m1_amp = empty_float()
    fixed_m1_phase = empty_float()
    free_m3_cos = empty_float()
    free_m3_sin = empty_float()
    free_m3_amp = empty_float()
    free_m3_phase = empty_float()
    free_m4_cos = empty_float()
    free_m4_sin = empty_float()
    free_m4_amp = empty_float()
    free_m4_phase = empty_float()

    x, y = _coordinates(image.shape, (cy, cx), ps)
    broad_mask = np.isfinite(image) & (image > 0.0)
    if initial_q is None or initial_pa_image_deg is None:
        q_seed, phi_seed = _initial_shape(image, x, y, broad_mask)
        pa_seed = float(np.degrees(phi_seed))
    else:
        q_seed = float(np.clip(initial_q, MASS_Q_MIN, 1.0))
        pa_seed = float(initial_pa_image_deg % 180.0)

    profile_valid = np.zeros(n, dtype=bool)
    profile_status = np.full(n, "contour_unavailable", dtype="U40")
    previous_contour = None

    # Radial continuation is an optimizer initialization only. Each radius is
    # still fitted independently, and a failed free-centre fit stays failed.
    free_q_seed = q_seed
    free_pa_seed = pa_seed
    fixed_q_seed = q_seed
    fixed_pa_seed = pa_seed

    for j, radius_re_target in enumerate(target):
        contour = _select_enclosing_contour(
            image,
            level=float(levels[j]),
            center_yx=(cy, cx),
            target_radius_pix=float(radius_re_target * re / ps),
        )
        if contour is None or contour.shape[0] < int(minimum_contour_points):
            continue

        point_count[j] = int(contour.shape[0])
        area = _polygon_area_xy(contour)
        area_pix2[j] = area
        if not np.isfinite(area) or np.sqrt(area / np.pi) < CONTOUR_MIN_RADIUS_PIXELS:
            profile_status[j] = 'below_native_resolution_floor'
            continue
        radius_arc = math.sqrt(area / math.pi) * ps
        actual_r_arcsec[j] = radius_arc
        actual_r_re[j] = radius_arc / re
        profile_status[j] = contour_sequence_status(contour, float(levels[j]), area, previous_contour)
        profile_valid[j] = profile_status[j] == 'valid'
        if profile_valid[j]:
            previous_contour = (contour, float(levels[j]), area)

        free_ok, fq, fpa, fmismatch, fdy, fdx = _fit_isodensity_ellipse(
            contour,
            center_yx=(cy, cx),
            pixel_scale=ps,
            center_free=True,
            max_center_offset_arcsec=float(max_center_offset_re) * re,
            initial_q=free_q_seed,
            initial_pa_image_deg=free_pa_seed,
        )
        if free_ok:
            free_success[j] = True
            free_q[j] = fq
            free_pa[j] = fpa
            free_mismatch[j] = fmismatch
            free_center_y[j] = cy + fdy
            free_center_x[j] = cx + fdx
            free_center_offset[j] = float(np.hypot(fdx, fdy) * ps)
            free_pa_reliable[j] = bool(profile_valid[j] and np.isfinite(fpa))
            free_q_seed = fq
            free_pa_seed = fpa

            components = _contour_fourier_components(
                contour,
                center_yx=(free_center_y[j], free_center_x[j]),
                pixel_scale=ps,
                q=fq,
                pa_image_deg=fpa,
                radius_arcsec=radius_arc,
                orders=(3, 4),
            )
            free_m3_cos[j], free_m3_sin[j], free_m3_amp[j], free_m3_phase[j] = components[3]
            free_m4_cos[j], free_m4_sin[j], free_m4_amp[j], free_m4_phase[j] = components[4]

        fixed_ok, qj, paj, mismatchj, _, _ = _fit_isodensity_ellipse(
            contour,
            center_yx=(cy, cx),
            pixel_scale=ps,
            center_free=False,
            max_center_offset_arcsec=float(max_center_offset_re) * re,
            initial_q=fixed_q_seed,
            initial_pa_image_deg=fixed_pa_seed,
        )
        if fixed_ok:
            fixed_success[j] = True
            fixed_q[j] = qj
            fixed_pa[j] = paj
            fixed_mismatch[j] = mismatchj
            fixed_pa_reliable[j] = bool(profile_valid[j] and np.isfinite(paj))
            fixed_q_seed = qj
            fixed_pa_seed = paj

            components = _contour_fourier_components(
                contour,
                center_yx=(cy, cx),
                pixel_scale=ps,
                q=qj,
                pa_image_deg=paj,
                radius_arcsec=radius_arc,
                orders=(1,),
            )
            fixed_m1_cos[j], fixed_m1_sin[j], fixed_m1_amp[j], fixed_m1_phase[j] = components[1]

    return IsodensityStructureProfile(
        center_y_pix=cy,
        center_x_pix=cx,
        target_radius_re=target,
        contour_level_kappa=levels,
        radius_re=actual_r_re,
        radius_arcsec=actual_r_arcsec,
        free_fit_success=free_success,
        free_center_y_pix=free_center_y,
        free_center_x_pix=free_center_x,
        free_q=free_q,
        free_pa_image_deg=free_pa,
        free_ellipse_mismatch_log_rms=free_mismatch,
        free_pa_reliable=free_pa_reliable,
        free_center_offset_arcsec=free_center_offset,
        fixed_fit_success=fixed_success,
        fixed_q=fixed_q,
        fixed_pa_image_deg=fixed_pa,
        fixed_ellipse_mismatch_log_rms=fixed_mismatch,
        fixed_pa_reliable=fixed_pa_reliable,
        contour_point_count=point_count,
        contour_area_pix2=area_pix2,
        contour_profile_valid=profile_valid,
        contour_profile_status=profile_status,
        fixed_m1_cos=fixed_m1_cos,
        fixed_m1_sin=fixed_m1_sin,
        fixed_m1_fractional_amplitude=fixed_m1_amp,
        fixed_m1_phase_deg=fixed_m1_phase,
        free_m3_cos=free_m3_cos,
        free_m3_sin=free_m3_sin,
        free_m3_fractional_amplitude=free_m3_amp,
        free_m3_phase_deg=free_m3_phase,
        free_m4_cos=free_m4_cos,
        free_m4_sin=free_m4_sin,
        free_m4_fractional_amplitude=free_m4_amp,
        free_m4_phase_deg=free_m4_phase,
    )


def extract_central_isodensity_contour(
    kappa,
    *,
    level: float,
    center_yx: Tuple[float, float],
    target_radius_arcsec: float,
    pixel_scale: float,
) -> Optional[np.ndarray]:
    """Return one central closed isodensity contour as ``[x_pix,y_pix]`` vertices."""
    image = _as_2d(kappa)
    ps = float(pixel_scale)
    if not np.isfinite(ps) or ps <= 0.0:
        raise ValueError("pixel_scale must be positive and finite")
    radius_pix = float(target_radius_arcsec) / ps
    if not np.isfinite(radius_pix) or radius_pix <= 0.0:
        return None
    return _select_enclosing_contour(
        image,
        level=float(level),
        center_yx=tuple(map(float, center_yx)),
        target_radius_pix=radius_pix,
    )
