"""Production-owned central-image phenotype and inner-mass diagnostics.

The phenotype is defined from the intrinsic pre-PSF lensed-source image on the
measurement grid, using observation-centred geometry and the canonical arc mask.
The inner convergence profiles remain centred on the maintained per-sample kappa
peak. Keeping those centre semantics separate prevents the profile-centre
convention from deciding whether a reconstruction is labelled bright/faint.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np


CENTRAL_IMAGE_PROFILE_SCHEMA_VERSION = 5
CENTRAL_IMAGE_BRIGHT = "central_image_bright"
CENTRAL_IMAGE_FAINT = "central_image_faint"
CENTRAL_IMAGE_CLASSIFICATION_DOMAIN = "pre_psf"
DEFAULT_PROFILE_MAX_RADIUS_RE = 0.50
DEFAULT_PROFILE_MIN_PIXELS_PER_BIN = 1.0
DEFAULT_PROFILE_RESOLUTION_FLOOR_KAPPA_PIXELS = 2.0
DEFAULT_LOCAL_SLOPE_WINDOW_BINS = 3
MIN_GROUP_SIZE_FOR_BAND = 3


@dataclass(frozen=True)
class CentralImageSignal:
    """One source-only central-image measurement in one forward domain."""

    valid: bool
    failure_reason: str
    phenotype: str
    peak: float
    peak_ratio: float
    positive_flux: float
    peak_offset_pixels: float
    peak_offset_re: float
    aperture_radius_pixels: float


@dataclass(frozen=True)
class CentralImageAnalysisResult:
    """Central-image analysis restricted to the final reviewed primary ER set."""

    sample_indices: np.ndarray
    sample_ids: np.ndarray
    classification_valid: np.ndarray
    classification_failure_reason: np.ndarray
    phenotype: np.ndarray
    pre_psf_peak: np.ndarray
    pre_psf_peak_ratio: np.ndarray
    pre_psf_positive_flux: np.ndarray
    pre_psf_peak_offset_pixels: np.ndarray
    pre_psf_peak_offset_re: np.ndarray
    post_psf_valid: np.ndarray
    post_psf_failure_reason: np.ndarray
    post_psf_peak: np.ndarray
    post_psf_peak_ratio: np.ndarray
    post_psf_positive_flux: np.ndarray
    post_psf_peak_offset_pixels: np.ndarray
    post_psf_peak_offset_re: np.ndarray
    source_aperture_radius_pixels: np.ndarray
    central_aperture_valid: np.ndarray
    central_aperture_failure_reason: np.ndarray
    central_aperture_mean_kappa: np.ndarray
    central_aperture_radius_pixels: np.ndarray
    profile_valid: np.ndarray
    profile_failure_reason: np.ndarray
    profile_resolution_floor_re: np.ndarray
    profile_resolution_floor_arcsec: float
    slope_resolution_floor_re: np.ndarray
    slope_first_valid_radius_pixels: np.ndarray
    slope_first_valid_radius_arcsec: np.ndarray
    inner_effective_slope: np.ndarray
    inner_effective_slope_radius_min_pixels: np.ndarray
    inner_effective_slope_radius_max_pixels: np.ndarray
    inner_effective_slope_radius_min_re: np.ndarray
    inner_effective_slope_radius_max_re: np.ndarray
    inner_effective_slope_radius_min_arcsec: np.ndarray
    inner_effective_slope_radius_max_arcsec: np.ndarray
    radius_kappa_pixels: np.ndarray
    radius_arcsec: np.ndarray
    radius_re_matrix: np.ndarray
    profile_matrix: np.ndarray
    slope_raw_matrix: np.ndarray
    slope_resolved_matrix: np.ndarray
    status: str
    min_group_size_for_band: int
    profile_resolution_floor_kappa_pixels: float
    local_slope_window_bins: int

    @property
    def bright_mask(self) -> np.ndarray:
        return self.classification_valid & (self.phenotype == CENTRAL_IMAGE_BRIGHT)

    @property
    def faint_mask(self) -> np.ndarray:
        return self.classification_valid & (self.phenotype == CENTRAL_IMAGE_FAINT)

    @property
    def bright_profile_mask(self) -> np.ndarray:
        return self.bright_mask & self.profile_valid

    @property
    def faint_profile_mask(self) -> np.ndarray:
        return self.faint_mask & self.profile_valid

def _signal_map2d(value) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        return np.nansum(arr, axis=0)
    raise ValueError(f"Expected source-only [H,W] or [C,H,W], got shape={arr.shape}")


def _kappa_map2d(value) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        return np.nansum(arr, axis=0)
    raise ValueError(f"Expected convergence [H,W] or [C,H,W], got shape={arr.shape}")


def central_aperture_mean_kappa(
    convergence,
    *,
    center_yx: Tuple[float, float],
    radius_pixels: float,
) -> float:
    """Average finite convergence pixels inside a circular kappa-grid aperture.

    The aperture is defined in native convergence-grid pixels and uses pixel
    centres without smoothing, clipping, or a fallback centre.
    """
    image = _kappa_map2d(convergence)
    cy, cx = map(float, center_yx)
    radius = float(radius_pixels)
    if not np.isfinite(cy) or not np.isfinite(cx):
        raise ValueError("kappa_peak_center_unavailable")
    if cy < 0.0 or cy > image.shape[0] - 1 or cx < 0.0 or cx > image.shape[1] - 1:
        raise ValueError("kappa_peak_center_outside_convergence")
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("central_aperture_radius_pixels must be positive and finite")
    yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
    inside = np.hypot(yy - cy, xx - cx) <= radius
    valid = inside & np.isfinite(image)
    if not np.any(valid):
        raise ValueError("central_aperture_has_no_finite_kappa_pixels")
    return float(np.mean(image[valid]))


def central_source_aperture_radius_pixels(
    *,
    aperture_radius_arcsec: float,
    measurement_pixel_scale: float,
) -> float:
    radius_arcsec = float(aperture_radius_arcsec)
    pixel_scale = float(measurement_pixel_scale)
    if not np.isfinite(radius_arcsec) or radius_arcsec <= 0.0:
        raise ValueError("aperture_radius_arcsec must be positive and finite")
    if not np.isfinite(pixel_scale) or pixel_scale <= 0.0:
        raise ValueError("measurement_pixel_scale must be positive and finite")
    return radius_arcsec / pixel_scale


def _arc_mask2d(value, shape_hw: Tuple[int, int]) -> np.ndarray:
    if value is None:
        raise ValueError("arc_mask_unavailable")
    arr = np.asarray(value)
    if arr.ndim == 3:
        arr = np.any(arr > 0, axis=0)
    elif arr.ndim == 2:
        arr = arr > 0
    else:
        raise ValueError(f"arc_mask must be [H,W] or [C,H,W], got shape={arr.shape}")
    if tuple(arr.shape) != tuple(int(v) for v in shape_hw):
        raise ValueError(
            f"arc_mask_shape_mismatch:{tuple(arr.shape)}!={tuple(int(v) for v in shape_hw)}"
        )
    return np.asarray(arr, dtype=bool)


def measure_central_image_signal(
    source_only,
    *,
    center_yx: Tuple[float, float],
    einstein_radius_arcsec: float,
    measurement_pixel_scale: float,
    aperture_radius_arcsec: float,
    peak_ratio_threshold: float,
    arc_mask,
    exclude_arc_mask: bool = True,
) -> CentralImageSignal:
    """Measure source-only central flux relative to the canonical arc peak.

    The central aperture is fixed in angular units and centred on the resolved
    observation centre.  When ``exclude_arc_mask`` is true, canonical arc pixels
    are removed from the central search region so a real arc crossing the core
    cannot be relabelled as a pathological central image.  The denominator is
    always the brightest positive source-only pixel on the canonical arc mask,
    matching the ``relative_arc_peak`` reference used by the inference
    regularizer.
    """
    threshold = float(peak_ratio_threshold)
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("peak_ratio_threshold must be finite and > 0")

    try:
        image = _signal_map2d(source_only)
    except (TypeError, ValueError) as exc:
        return CentralImageSignal(
            False, f"invalid_source_only:{exc}", "", np.nan, np.nan, np.nan,
            np.nan, np.nan, np.nan,
        )

    cy, cx = map(float, center_yx)
    if not np.isfinite(cy) or not np.isfinite(cx):
        return CentralImageSignal(
            False, "measurement_center_unavailable", "", np.nan, np.nan,
            np.nan, np.nan, np.nan, np.nan,
        )
    if cy < 0.0 or cy > image.shape[0] - 1 or cx < 0.0 or cx > image.shape[1] - 1:
        return CentralImageSignal(
            False, "measurement_center_outside_source_only", "", np.nan,
            np.nan, np.nan, np.nan, np.nan, np.nan,
        )

    try:
        radius_pixels = central_source_aperture_radius_pixels(
            aperture_radius_arcsec=aperture_radius_arcsec,
            measurement_pixel_scale=measurement_pixel_scale,
        )
        arc = _arc_mask2d(arc_mask, image.shape)
    except ValueError as exc:
        return CentralImageSignal(
            False, str(exc), "", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
        )

    yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
    rr = np.hypot(yy - cy, xx - cx)
    inside = (rr <= radius_pixels) & np.isfinite(image)
    if bool(exclude_arc_mask):
        inside &= ~arc
    if not np.any(inside):
        return CentralImageSignal(
            False, "central_non_arc_aperture_has_no_finite_pixels", "", np.nan,
            np.nan, np.nan, np.nan, np.nan, radius_pixels,
        )

    masked = np.where(inside, image, -np.inf)
    flat_peak_index = int(np.argmax(masked))
    peak_y, peak_x = np.unravel_index(flat_peak_index, image.shape)
    peak = float(image[peak_y, peak_x])
    peak_offset_pixels = float(np.hypot(float(peak_y) - cy, float(peak_x) - cx))
    er = float(einstein_radius_arcsec)
    pixel_scale = float(measurement_pixel_scale)
    er_pixels = er / pixel_scale if np.isfinite(er) and er > 0.0 and pixel_scale > 0.0 else np.nan
    peak_offset_re = peak_offset_pixels / er_pixels if np.isfinite(er_pixels) and er_pixels > 0.0 else np.nan
    positive_flux = float(np.sum(np.clip(image[inside], 0.0, None)))

    arc_positive = image[arc & np.isfinite(image) & (image > 0.0)]
    if not arc_positive.size:
        return CentralImageSignal(
            False,
            "arc_reference_peak_unavailable",
            "",
            peak,
            np.nan,
            positive_flux,
            peak_offset_pixels,
            float(peak_offset_re),
            float(radius_pixels),
        )
    if not np.isfinite(peak) or peak < 0.0:
        return CentralImageSignal(
            False,
            "central_peak_not_nonnegative",
            "",
            peak,
            np.nan,
            positive_flux,
            peak_offset_pixels,
            float(peak_offset_re),
            float(radius_pixels),
        )

    arc_peak = float(np.max(arc_positive))
    peak_ratio = peak / arc_peak
    phenotype = CENTRAL_IMAGE_BRIGHT if peak_ratio >= threshold else CENTRAL_IMAGE_FAINT
    return CentralImageSignal(
        True,
        "",
        phenotype,
        peak,
        float(peak_ratio),
        positive_flux,
        peak_offset_pixels,
        float(peak_offset_re),
        float(radius_pixels),
    )

def elliptical_inner_profile(
    convergence,
    *,
    center_yx: Tuple[float, float],
    q: float,
    pa_image_deg: float,
    einstein_radius_arcsec: float,
    pixel_scale: float,
    max_radius_re: float = DEFAULT_PROFILE_MAX_RADIUS_RE,
    min_pixels_per_bin: float = DEFAULT_PROFILE_MIN_PIXELS_PER_BIN,
) -> dict:
    """Return the notebook-matched area-preserving elliptical inner κ profile."""
    image = _kappa_map2d(convergence)
    cy, cx = map(float, center_yx)
    axis_ratio = float(q)
    pa = float(pa_image_deg)
    er = float(einstein_radius_arcsec)
    scale = float(pixel_scale)
    rmax = float(max_radius_re)
    min_pixels = float(min_pixels_per_bin)
    if not all(np.isfinite(v) for v in (cy, cx, axis_ratio, pa, er, scale, rmax, min_pixels)):
        raise ValueError("elliptical profile geometry must be finite")
    if axis_ratio <= 0.0:
        raise ValueError("q must be positive")
    if er <= 0.0 or scale <= 0.0 or rmax <= 0.0 or min_pixels <= 0.0:
        raise ValueError("elliptical profile scales/radii must be positive")

    yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
    dx = (xx - cx) * scale
    dy = (yy - cy) * scale
    phi = np.deg2rad(pa)
    cphi, sphi = np.cos(phi), np.sin(phi)
    xp = cphi * dx + sphi * dy
    yp = -sphi * dx + cphi * dy
    rr_re = np.sqrt(np.maximum(axis_ratio * xp * xp + yp * yp / axis_ratio, 0.0)) / er

    pixel_re = scale / er
    bin_width = max(min_pixels * pixel_re, 1.0e-4)
    edges = np.arange(0.0, rmax + bin_width, bin_width)
    if edges.size < 2:
        edges = np.asarray([0.0, rmax], dtype=float)
    elif edges[-1] < rmax:
        edges = np.append(edges, rmax)

    radius = 0.5 * (edges[:-1] + edges[1:])
    median = np.full(radius.shape, np.nan, dtype=float)
    mean = np.full(radius.shape, np.nan, dtype=float)
    count = np.zeros(radius.shape, dtype=int)
    for idx, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        selected = (
            np.isfinite(image)
            & np.isfinite(rr_re)
            & (rr_re >= lo)
            & (rr_re < hi)
        )
        count[idx] = int(np.count_nonzero(selected))
        if count[idx]:
            median[idx] = float(np.median(image[selected]))
            mean[idx] = float(np.mean(image[selected]))

    return {
        "r_re": radius,
        "median": median,
        "mean": mean,
        "count": count,
        "bin_width_re": float(bin_width),
    }


def local_logarithmic_slope(
    radius_re: Sequence[float],
    kappa_profile: Sequence[float],
    *,
    window_bins: int = DEFAULT_LOCAL_SLOPE_WINDOW_BINS,
    min_radius_re: float = 0.0,
) -> np.ndarray:
    """Return ``t_eff=-dln(kappa)/dln(R)`` from a symmetric local log fit.

    ``min_radius_re`` controls which profile bins are allowed to contribute to
    the stencil.  Passing zero intentionally returns the raw pixel-profile
    diagnostic slope, including sub-resolution radii.  Passing the maintained
    profile-resolution floor returns the strictly resolved slope used for
    quantitative interpretation.
    """
    radius = np.asarray(radius_re, dtype=float)
    kappa = np.asarray(kappa_profile, dtype=float)
    if radius.shape != kappa.shape:
        raise ValueError("radius_re and kappa_profile must have the same shape")
    width = int(window_bins)
    if width < 3:
        raise ValueError("window_bins must be >= 3")
    if width % 2 == 0:
        raise ValueError("window_bins must be odd")
    floor = float(min_radius_re)
    if not np.isfinite(floor) or floor < 0.0:
        raise ValueError("min_radius_re must be finite and >= 0")

    half = width // 2
    out = np.full(radius.shape, np.nan, dtype=float)
    for idx in range(half, radius.size - half):
        lo = idx - half
        hi = idx + half + 1
        rr = radius[lo:hi]
        kk = kappa[lo:hi]
        good = (
            np.isfinite(rr)
            & np.isfinite(kk)
            & (rr > 0.0)
            & (kk > 0.0)
            & (rr >= floor)
        )
        if np.count_nonzero(good) != width:
            continue
        slope, _intercept = np.polyfit(np.log(rr), np.log(kk), 1)
        out[idx] = -float(slope)
    return out


def inner_effective_logarithmic_slope(
    radius_re: Sequence[float],
    kappa_profile: Sequence[float],
    *,
    n_bins: int = 3,
) -> Tuple[float, float, float]:
    """Return a finite-baseline inner slope from the first ``n_bins`` bins.

    This quantity is deliberately *not* labelled resolved.  It is a compact
    descriptor of how the reconstructed pixelized kappa profile changes across
    its innermost fixed radial baseline and is used only as a diagnostic
    substitute for a pointwise derivative inside the formal slope resolution.
    """
    radius = np.asarray(radius_re, dtype=float)
    kappa = np.asarray(kappa_profile, dtype=float)
    if radius.shape != kappa.shape:
        raise ValueError("radius_re and kappa_profile must have the same shape")
    width = int(n_bins)
    if width < 2:
        raise ValueError("n_bins must be >= 2")
    if radius.size < width:
        return np.nan, np.nan, np.nan
    rr = radius[:width]
    kk = kappa[:width]
    good = np.isfinite(rr) & np.isfinite(kk) & (rr > 0.0) & (kk > 0.0)
    if np.count_nonzero(good) != width:
        return np.nan, np.nan, np.nan
    slope, _intercept = np.polyfit(np.log(rr), np.log(kk), 1)
    return -float(slope), float(rr[0]), float(rr[-1])


def _interpolate_finite(x: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    out = np.full(grid.shape, np.nan, dtype=float)
    good = np.isfinite(x) & np.isfinite(values)
    if np.count_nonzero(good) < 2:
        return out
    xgood = x[good]
    ygood = values[good]
    order = np.argsort(xgood)
    xgood = xgood[order]
    ygood = ygood[order]
    valid = (grid >= xgood[0]) & (grid <= xgood[-1])
    out[valid] = np.interp(grid[valid], xgood, ygood)
    return out


def analyze_central_image_primary_group(
    *,
    sample_indices: Sequence[int],
    sample_ids: Sequence[str],
    source_only_pre_psf,
    source_only_post_psf,
    convergence,
    arc_masks,
    einstein_radii_arcsec: Sequence[float],
    kappa_peak_center_yx: Sequence[Tuple[float, float]],
    profile_q: Sequence[float],
    profile_pa_image_deg: Sequence[float],
    profile_shape_valid: Sequence[bool],
    measurement_center_yx: Optional[Tuple[float, float]],
    measurement_shape_hw: Optional[Tuple[int, int]],
    measurement_pixel_scale: Optional[float],
    convergence_pixel_scale: float,
    aperture_radius_arcsec: float,
    exclude_arc_mask: bool,
    peak_ratio_threshold: float,
    post_psf_diagnostic: bool = True,
    max_profile_radius_re: float = DEFAULT_PROFILE_MAX_RADIUS_RE,
    min_profile_pixels_per_bin: float = DEFAULT_PROFILE_MIN_PIXELS_PER_BIN,
    profile_resolution_floor_kappa_pixels: float = DEFAULT_PROFILE_RESOLUTION_FLOOR_KAPPA_PIXELS,
    local_slope_window_bins: int = DEFAULT_LOCAL_SLOPE_WINDOW_BINS,
    min_group_size_for_band: int = MIN_GROUP_SIZE_FOR_BAND,
) -> CentralImageAnalysisResult:
    """Classify pre-PSF central-image phenotypes and profile the primary ER set."""
    indices = np.asarray(list(sample_indices), dtype=int)
    ids_all = np.asarray([str(value) for value in sample_ids], dtype=str)
    n_primary = int(indices.size)
    primary_ids = ids_all[indices] if n_primary else np.asarray([], dtype=str)

    classification_valid = np.zeros(n_primary, dtype=bool)
    classification_reason = np.full(n_primary, "", dtype="U128")
    phenotype = np.full(n_primary, "", dtype="U32")
    pre_peak = np.full(n_primary, np.nan, dtype=float)
    pre_peak_ratio = np.full(n_primary, np.nan, dtype=float)
    pre_flux = np.full(n_primary, np.nan, dtype=float)
    pre_peak_offset_pixels = np.full(n_primary, np.nan, dtype=float)
    pre_peak_offset_re = np.full(n_primary, np.nan, dtype=float)
    post_valid = np.zeros(n_primary, dtype=bool)
    post_reason = np.full(n_primary, "disabled" if not post_psf_diagnostic else "", dtype="U128")
    post_peak = np.full(n_primary, np.nan, dtype=float)
    post_peak_ratio = np.full(n_primary, np.nan, dtype=float)
    post_flux = np.full(n_primary, np.nan, dtype=float)
    post_peak_offset_pixels = np.full(n_primary, np.nan, dtype=float)
    post_peak_offset_re = np.full(n_primary, np.nan, dtype=float)
    source_aperture_radius_pixels = np.full(n_primary, np.nan, dtype=float)
    central_aperture_valid = np.zeros(n_primary, dtype=bool)
    central_aperture_reason = np.full(n_primary, "", dtype="U128")
    central_aperture_mean = np.full(n_primary, np.nan, dtype=float)
    central_aperture_radius_pixels = np.full(n_primary, np.nan, dtype=float)
    profile_valid = np.zeros(n_primary, dtype=bool)
    profile_reason = np.full(n_primary, "", dtype="U128")
    profile_resolution_floor_re = np.full(n_primary, np.nan, dtype=float)
    slope_resolution_floor_re = np.full(n_primary, np.nan, dtype=float)
    slope_first_valid_radius_pixels = np.full(n_primary, np.nan, dtype=float)
    slope_first_valid_radius_arcsec = np.full(n_primary, np.nan, dtype=float)
    inner_effective_slope = np.full(n_primary, np.nan, dtype=float)
    inner_effective_slope_radius_min_pixels = np.full(n_primary, np.nan, dtype=float)
    inner_effective_slope_radius_max_pixels = np.full(n_primary, np.nan, dtype=float)
    inner_effective_slope_radius_min_re = np.full(n_primary, np.nan, dtype=float)
    inner_effective_slope_radius_max_re = np.full(n_primary, np.nan, dtype=float)
    inner_effective_slope_radius_min_arcsec = np.full(n_primary, np.nan, dtype=float)
    inner_effective_slope_radius_max_arcsec = np.full(n_primary, np.nan, dtype=float)

    floor_pixels = float(profile_resolution_floor_kappa_pixels)
    slope_window = int(local_slope_window_bins)
    if floor_pixels <= 0.0 or not np.isfinite(floor_pixels):
        raise ValueError("profile_resolution_floor_kappa_pixels must be positive and finite")
    if slope_window < 3 or slope_window % 2 == 0:
        raise ValueError("local_slope_window_bins must be an odd integer >= 3")
    if int(min_group_size_for_band) < 1:
        raise ValueError("min_group_size_for_band must be >= 1")

    empty_grid = np.asarray([], dtype=float)
    empty_matrix = np.full((n_primary, 0), np.nan, dtype=float)

    def empty_result(reason: str) -> CentralImageAnalysisResult:
        if reason:
            classification_reason[:] = reason
            if bool(post_psf_diagnostic):
                post_reason[:] = reason
            central_aperture_reason[:] = reason
            profile_reason[:] = reason
        return CentralImageAnalysisResult(
            sample_indices=indices,
            sample_ids=primary_ids,
            classification_valid=classification_valid,
            classification_failure_reason=classification_reason,
            phenotype=phenotype,
            pre_psf_peak=pre_peak,
            pre_psf_peak_ratio=pre_peak_ratio,
            pre_psf_positive_flux=pre_flux,
            pre_psf_peak_offset_pixels=pre_peak_offset_pixels,
            pre_psf_peak_offset_re=pre_peak_offset_re,
            post_psf_valid=post_valid,
            post_psf_failure_reason=post_reason,
            post_psf_peak=post_peak,
            post_psf_peak_ratio=post_peak_ratio,
            post_psf_positive_flux=post_flux,
            post_psf_peak_offset_pixels=post_peak_offset_pixels,
            post_psf_peak_offset_re=post_peak_offset_re,
            source_aperture_radius_pixels=source_aperture_radius_pixels,
            central_aperture_valid=central_aperture_valid,
            central_aperture_failure_reason=central_aperture_reason,
            central_aperture_mean_kappa=central_aperture_mean,
            central_aperture_radius_pixels=central_aperture_radius_pixels,
            profile_valid=profile_valid,
            profile_failure_reason=profile_reason,
            profile_resolution_floor_re=profile_resolution_floor_re,
            profile_resolution_floor_arcsec=np.nan,
            slope_resolution_floor_re=slope_resolution_floor_re,
            slope_first_valid_radius_pixels=slope_first_valid_radius_pixels,
            slope_first_valid_radius_arcsec=slope_first_valid_radius_arcsec,
            inner_effective_slope=inner_effective_slope,
            inner_effective_slope_radius_min_pixels=inner_effective_slope_radius_min_pixels,
            inner_effective_slope_radius_max_pixels=inner_effective_slope_radius_max_pixels,
            inner_effective_slope_radius_min_re=inner_effective_slope_radius_min_re,
            inner_effective_slope_radius_max_re=inner_effective_slope_radius_max_re,
            inner_effective_slope_radius_min_arcsec=inner_effective_slope_radius_min_arcsec,
            inner_effective_slope_radius_max_arcsec=inner_effective_slope_radius_max_arcsec,
            radius_kappa_pixels=empty_grid,
            radius_arcsec=empty_grid,
            radius_re_matrix=empty_matrix.copy(),
            profile_matrix=empty_matrix.copy(),
            slope_raw_matrix=empty_matrix.copy(),
            slope_resolved_matrix=empty_matrix.copy(),
            status="unavailable",
            min_group_size_for_band=int(min_group_size_for_band),
            profile_resolution_floor_kappa_pixels=floor_pixels,
            local_slope_window_bins=slope_window,
        )

    if n_primary == 0:
        return empty_result("")

    global_reason = ""
    source_pre_array = None if source_only_pre_psf is None else np.asarray(source_only_pre_psf)
    source_post_array = None if source_only_post_psf is None else np.asarray(source_only_post_psf)
    convergence_array = None if convergence is None else np.asarray(convergence)
    arc_array = None if arc_masks is None else np.asarray(arc_masks)
    measurement_shape = None if measurement_shape_hw is None else tuple(int(v) for v in measurement_shape_hw)
    if source_pre_array is None:
        global_reason = "pre_psf_source_only_unavailable"
    elif measurement_center_yx is None:
        global_reason = "measurement_center_unavailable"
    elif measurement_shape is None:
        global_reason = "measurement_shape_unavailable"
    elif measurement_pixel_scale is None or not np.isfinite(float(measurement_pixel_scale)) or float(measurement_pixel_scale) <= 0.0:
        global_reason = "measurement_pixel_scale_unavailable"
    elif tuple(source_pre_array.shape[-2:]) != measurement_shape:
        global_reason = "pre_psf_source_only_shape_does_not_match_measurement_shape"
    elif bool(post_psf_diagnostic) and source_post_array is not None and tuple(source_post_array.shape[-2:]) != measurement_shape:
        global_reason = "post_psf_source_only_shape_does_not_match_measurement_shape"
    elif arc_array is None:
        global_reason = "arc_mask_unavailable"
    elif tuple(arc_array.shape[-2:]) != measurement_shape:
        global_reason = "arc_mask_shape_does_not_match_measurement_shape"
    elif convergence_array is None:
        global_reason = "convergence_unavailable"
    if global_reason:
        return empty_result(global_reason)

    conv_scale = float(convergence_pixel_scale)
    if not np.isfinite(conv_scale) or conv_scale <= 0.0:
        raise ValueError("convergence_pixel_scale must be positive and finite")

    er_all = np.asarray(einstein_radii_arcsec, dtype=float)
    center_all = np.asarray(kappa_peak_center_yx, dtype=float)
    q_all = np.asarray(profile_q, dtype=float)
    pa_all = np.asarray(profile_pa_image_deg, dtype=float)
    shape_valid_all = np.asarray(profile_shape_valid, dtype=bool)

    native_profiles: list[Optional[dict]] = [None] * n_primary
    native_raw_slopes: list[Optional[np.ndarray]] = [None] * n_primary
    native_resolved_slopes: list[Optional[np.ndarray]] = [None] * n_primary
    valid_profile_max_arcsec: list[float] = []
    profile_resolution_floor_arcsec = floor_pixels * conv_scale

    if arc_array.ndim not in (3, 4) or int(arc_array.shape[0]) != int(source_pre_array.shape[0]):
        return empty_result("arc_mask_must_be_sample_aligned")

    for row_index, sample_index in enumerate(indices):
        sample_arc_mask = arc_array[sample_index]
        pre_signal = measure_central_image_signal(
            source_pre_array[sample_index],
            center_yx=measurement_center_yx,
            einstein_radius_arcsec=float(er_all[sample_index]),
            measurement_pixel_scale=float(measurement_pixel_scale),
            aperture_radius_arcsec=float(aperture_radius_arcsec),
            peak_ratio_threshold=float(peak_ratio_threshold),
            arc_mask=sample_arc_mask,
            exclude_arc_mask=bool(exclude_arc_mask),
        )
        classification_valid[row_index] = bool(pre_signal.valid)
        classification_reason[row_index] = str(pre_signal.failure_reason)
        phenotype[row_index] = str(pre_signal.phenotype)
        pre_peak[row_index] = float(pre_signal.peak)
        pre_peak_ratio[row_index] = float(pre_signal.peak_ratio)
        pre_flux[row_index] = float(pre_signal.positive_flux)
        pre_peak_offset_pixels[row_index] = float(pre_signal.peak_offset_pixels)
        pre_peak_offset_re[row_index] = float(pre_signal.peak_offset_re)
        source_aperture_radius_pixels[row_index] = float(pre_signal.aperture_radius_pixels)

        if bool(post_psf_diagnostic):
            if source_post_array is None:
                post_reason[row_index] = "post_psf_source_only_unavailable"
            else:
                post_signal = measure_central_image_signal(
                    source_post_array[sample_index],
                    center_yx=measurement_center_yx,
                    einstein_radius_arcsec=float(er_all[sample_index]),
                    measurement_pixel_scale=float(measurement_pixel_scale),
                    aperture_radius_arcsec=float(aperture_radius_arcsec),
                    peak_ratio_threshold=float(peak_ratio_threshold),
                    arc_mask=sample_arc_mask,
                    exclude_arc_mask=bool(exclude_arc_mask),
                )
                post_valid[row_index] = bool(post_signal.valid)
                post_reason[row_index] = str(post_signal.failure_reason)
                post_peak[row_index] = float(post_signal.peak)
                post_peak_ratio[row_index] = float(post_signal.peak_ratio)
                post_flux[row_index] = float(post_signal.positive_flux)
                post_peak_offset_pixels[row_index] = float(post_signal.peak_offset_pixels)
                post_peak_offset_re[row_index] = float(post_signal.peak_offset_re)

        center = center_all[sample_index]
        if center.shape != (2,) or not np.all(np.isfinite(center)):
            central_aperture_reason[row_index] = "kappa_peak_center_unavailable"
            profile_reason[row_index] = "kappa_peak_center_unavailable"
            continue

        central_aperture_radius_pixels[row_index] = floor_pixels
        try:
            central_aperture_mean[row_index] = central_aperture_mean_kappa(
                convergence_array[sample_index],
                center_yx=(float(center[0]), float(center[1])),
                radius_pixels=floor_pixels,
            )
            central_aperture_valid[row_index] = True
            central_aperture_reason[row_index] = ""
        except (TypeError, ValueError, FloatingPointError) as exc:
            central_aperture_reason[row_index] = str(exc)

        if not pre_signal.valid:
            profile_reason[row_index] = "classification_unavailable"
            continue
        if not bool(shape_valid_all[sample_index]):
            profile_reason[row_index] = "profile_shape_unavailable"
            continue

        er = float(er_all[sample_index])
        q = float(q_all[sample_index])
        pa = float(pa_all[sample_index])
        if not np.isfinite(q) or q <= 0.0 or not np.isfinite(pa):
            profile_reason[row_index] = "profile_shape_unavailable"
            continue
        if not np.isfinite(er) or er <= 0.0:
            profile_reason[row_index] = "einstein_radius_unavailable"
            continue

        pixel_re = conv_scale / er
        sample_profile_floor = floor_pixels * pixel_re
        try:
            profile = elliptical_inner_profile(
                convergence_array[sample_index],
                center_yx=(float(center[0]), float(center[1])),
                q=q,
                pa_image_deg=pa,
                einstein_radius_arcsec=er,
                pixel_scale=conv_scale,
                max_radius_re=float(max_profile_radius_re),
                min_pixels_per_bin=float(min_profile_pixels_per_bin),
            )
            raw_slope = local_logarithmic_slope(
                profile["r_re"],
                profile["median"],
                window_bins=slope_window,
                min_radius_re=0.0,
            )
            resolved_slope = local_logarithmic_slope(
                profile["r_re"],
                profile["median"],
                window_bins=slope_window,
                min_radius_re=sample_profile_floor,
            )
            inner_slope, inner_r_min_re, inner_r_max_re = inner_effective_logarithmic_slope(
                profile["r_re"], profile["median"], n_bins=slope_window
            )
        except (TypeError, ValueError, FloatingPointError) as exc:
            profile_reason[row_index] = f"profile_failed:{exc}"
            continue
        if np.count_nonzero(np.isfinite(profile["median"])) < 2:
            profile_reason[row_index] = "profile_has_too_few_finite_bins"
            continue

        finite_slope = np.flatnonzero(np.isfinite(resolved_slope))
        if finite_slope.size:
            first = int(finite_slope[0])
            first_radius_re = float(np.asarray(profile["r_re"], dtype=float)[first])
            first_radius_arcsec = first_radius_re * er
            slope_resolution_floor_re[row_index] = first_radius_re
            slope_first_valid_radius_pixels[row_index] = first_radius_arcsec / conv_scale
            slope_first_valid_radius_arcsec[row_index] = first_radius_arcsec

        if np.isfinite(inner_slope):
            inner_effective_slope[row_index] = float(inner_slope)
            inner_effective_slope_radius_min_re[row_index] = float(inner_r_min_re)
            inner_effective_slope_radius_max_re[row_index] = float(inner_r_max_re)
            inner_effective_slope_radius_min_arcsec[row_index] = float(inner_r_min_re * er)
            inner_effective_slope_radius_max_arcsec[row_index] = float(inner_r_max_re * er)
            inner_effective_slope_radius_min_pixels[row_index] = float(inner_r_min_re * er / conv_scale)
            inner_effective_slope_radius_max_pixels[row_index] = float(inner_r_max_re * er / conv_scale)

        native_profiles[row_index] = profile
        native_raw_slopes[row_index] = raw_slope
        native_resolved_slopes[row_index] = resolved_slope
        profile_valid[row_index] = True
        profile_reason[row_index] = ""
        profile_resolution_floor_re[row_index] = float(sample_profile_floor)
        native_radius_arcsec = np.asarray(profile["r_re"], dtype=float) * er
        finite_native = np.isfinite(native_radius_arcsec) & np.isfinite(np.asarray(profile["median"], dtype=float))
        finite_native_radius = native_radius_arcsec[finite_native]
        if finite_native_radius.size:
            valid_profile_max_arcsec.append(float(np.max(finite_native_radius)))

    if not valid_profile_max_arcsec:
        radius_kappa_pixels = empty_grid
        radius_arcsec = empty_grid
        radius_re_matrix = empty_matrix.copy()
        profile_matrix = empty_matrix.copy()
        slope_raw_matrix = empty_matrix.copy()
        slope_resolved_matrix = empty_matrix.copy()
    else:
        # Plot/aggregate on the native angular reconstruction scale.  Limit the
        # common grid to the intersection of all valid profile supports so group
        # percentiles at each displayed radius use the same reviewed population.
        common_max_arcsec = float(np.min(valid_profile_max_arcsec))
        common_max_pixels = common_max_arcsec / conv_scale
        radius_kappa_pixels = np.arange(0.5, common_max_pixels + 1.0e-9, 1.0, dtype=float)
        radius_arcsec = radius_kappa_pixels * conv_scale
        radius_re_matrix = np.full((n_primary, radius_arcsec.size), np.nan, dtype=float)
        profile_matrix = np.full((n_primary, radius_arcsec.size), np.nan, dtype=float)
        slope_raw_matrix = np.full((n_primary, radius_arcsec.size), np.nan, dtype=float)
        slope_resolved_matrix = np.full((n_primary, radius_arcsec.size), np.nan, dtype=float)
        for row_index in np.flatnonzero(profile_valid):
            profile = native_profiles[int(row_index)]
            raw_slope = native_raw_slopes[int(row_index)]
            resolved_slope = native_resolved_slopes[int(row_index)]
            if profile is None or raw_slope is None or resolved_slope is None:
                continue
            sample_index = int(indices[row_index])
            er = float(er_all[sample_index])
            r_native_arcsec = np.asarray(profile["r_re"], dtype=float) * er
            radius_re_matrix[row_index] = radius_arcsec / er
            profile_matrix[row_index] = _interpolate_finite(
                r_native_arcsec, np.asarray(profile["median"], dtype=float), radius_arcsec
            )
            slope_raw_matrix[row_index] = _interpolate_finite(
                r_native_arcsec, np.asarray(raw_slope, dtype=float), radius_arcsec
            )
            slope_resolved_matrix[row_index] = _interpolate_finite(
                r_native_arcsec, np.asarray(resolved_slope, dtype=float), radius_arcsec
            )

    bright = classification_valid & (phenotype == CENTRAL_IMAGE_BRIGHT)
    faint = classification_valid & (phenotype == CENTRAL_IMAGE_FAINT)
    n_classified = int(np.count_nonzero(classification_valid))
    n_bright = int(np.count_nonzero(bright))
    n_faint = int(np.count_nonzero(faint))
    n_bright_profile = int(np.count_nonzero(bright & profile_valid))
    n_faint_profile = int(np.count_nonzero(faint & profile_valid))
    if n_classified == 0:
        status = "unavailable"
    elif n_bright == 0 or n_faint == 0:
        status = "single_phenotype"
    elif min(n_bright_profile, n_faint_profile) < int(min_group_size_for_band):
        status = "comparison_sparse"
    else:
        status = "comparison_ready"

    return CentralImageAnalysisResult(
        sample_indices=indices,
        sample_ids=primary_ids,
        classification_valid=classification_valid,
        classification_failure_reason=classification_reason,
        phenotype=phenotype,
        pre_psf_peak=pre_peak,
        pre_psf_peak_ratio=pre_peak_ratio,
        pre_psf_positive_flux=pre_flux,
        pre_psf_peak_offset_pixels=pre_peak_offset_pixels,
        pre_psf_peak_offset_re=pre_peak_offset_re,
        post_psf_valid=post_valid,
        post_psf_failure_reason=post_reason,
        post_psf_peak=post_peak,
        post_psf_peak_ratio=post_peak_ratio,
        post_psf_positive_flux=post_flux,
        post_psf_peak_offset_pixels=post_peak_offset_pixels,
        post_psf_peak_offset_re=post_peak_offset_re,
        source_aperture_radius_pixels=source_aperture_radius_pixels,
        central_aperture_valid=central_aperture_valid,
        central_aperture_failure_reason=central_aperture_reason,
        central_aperture_mean_kappa=central_aperture_mean,
        central_aperture_radius_pixels=central_aperture_radius_pixels,
        profile_valid=profile_valid,
        profile_failure_reason=profile_reason,
        profile_resolution_floor_re=profile_resolution_floor_re,
        profile_resolution_floor_arcsec=float(profile_resolution_floor_arcsec),
        slope_resolution_floor_re=slope_resolution_floor_re,
        slope_first_valid_radius_pixels=slope_first_valid_radius_pixels,
        slope_first_valid_radius_arcsec=slope_first_valid_radius_arcsec,
        inner_effective_slope=inner_effective_slope,
        inner_effective_slope_radius_min_pixels=inner_effective_slope_radius_min_pixels,
        inner_effective_slope_radius_max_pixels=inner_effective_slope_radius_max_pixels,
        inner_effective_slope_radius_min_re=inner_effective_slope_radius_min_re,
        inner_effective_slope_radius_max_re=inner_effective_slope_radius_max_re,
        inner_effective_slope_radius_min_arcsec=inner_effective_slope_radius_min_arcsec,
        inner_effective_slope_radius_max_arcsec=inner_effective_slope_radius_max_arcsec,
        radius_kappa_pixels=radius_kappa_pixels,
        radius_arcsec=radius_arcsec,
        radius_re_matrix=radius_re_matrix,
        profile_matrix=profile_matrix,
        slope_raw_matrix=slope_raw_matrix,
        slope_resolved_matrix=slope_resolved_matrix,
        status=status,
        min_group_size_for_band=int(min_group_size_for_band),
        profile_resolution_floor_kappa_pixels=floor_pixels,
        local_slope_window_bins=slope_window,
    )
