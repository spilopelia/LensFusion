"""Deterministic SciPy MGE estimator for lens-light amplitude initialization.

The production estimator uses one shared elliptical geometry, non-negative
Gaussian coefficients, PSF-convolved likelihood fitting, noise-map weighting,
and a central fitting aperture.  Its image-angle convention is the validated
MGE/PyAutoLens convention with ``dy = center_y - row``; runtime regularizer
geometry uses canonical image-row PA and converts through the shared lens-light
geometry helper exactly once.  The validated recipe is configurable through
``task.operator.amplitudes.lens_light.mge`` without exposing optimizer internals
as routine experiment knobs.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from decimal import Context, Decimal, localcontext
from functools import lru_cache
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from utils.runtime_profiler import profile_mge_operation

import numpy as np
from utils.plot_orientation import imshow_tensor
from scipy.optimize import differential_evolution, lsq_linear
from scipy.signal import fftconvolve

from .mge_cache_integrity import result_sha256, verify_result, validate_result
from .amplitude_config import (
    DEFAULT_LENS_LIGHT_MGE_AMPLITUDE_REFERENCE_MAX_SCALE,
    LensLightMGEConfig,
)


MGE_ANGLE_BOUNDS_DEGREES = (0.0, 180.0)
MGE_OPTIMIZER_SEED = 17
MGE_OPTIMIZER_RESTARTS = 2
MGE_OPTIMIZER_MAXITER = 60
MGE_OPTIMIZER_POPSIZE = 10
MGE_OPTIMIZER_TOL = 1.0e-6
MGE_RESTART_REL_CHI2_TOL = 1.0e-6
MGE_RESTART_CENTER_TOL_PIXELS = 0.05
MGE_RESTART_Q_TOL = 1.0e-3
MGE_RESTART_PA_TOL_DEGREES = 0.1
MGE_AMPLITUDE_RESTART_REL_TOL = 1.0e-3


_MGE_CACHE_SCHEMA = "shared-ellipticity-centerfit-v6"
AMPLITUDE_MGE_CACHE_SCHEMA = "lens-light-amplitude-mge-v4"
AMPLITUDE_REFERENCE_POLICY = "bounded-post-psf-peak-v1"
MGE_SIGMA_GRID_POLICY = "decimal60-geometric-v1"


@lru_cache(maxsize=128)
def geometric_mge_sigmas(sigma_min: float, sigma_max: float, count: int) -> Tuple[float, ...]:
    """Resolve the Gaussian basis without CPU-dependent NumPy power dispatch.

    Decimal ln/exp use a fixed context; only the final conversion rounds to
    binary64. Endpoints retain the exact configured binary64 values. This is
    basis construction, not approximate comparison of scientific settings.
    """
    if (not np.isfinite(sigma_min) or not np.isfinite(sigma_max)
            or sigma_min <= 0 or sigma_max <= sigma_min or count < 2):
        raise ValueError("MGE sigma grid requires 0 < min < max and count >= 2")
    with localcontext(Context(prec=60)):
        lower = Decimal.from_float(float(sigma_min))
        upper = Decimal.from_float(float(sigma_max))
        log_lower, log_upper = lower.ln(), upper.ln()
        middle = tuple(float((log_lower + (log_upper - log_lower)
                              * Decimal(i) / Decimal(count - 1)).exp())
                       for i in range(1, count - 1))
    return (float(sigma_min), *middle, float(sigma_max))


def minimum_mge_fit_pixels(num_gaussians: int) -> int:
    """Minimum usable support for Gaussian coefficients plus four geometry parameters."""
    return int(num_gaussians) + 5


def _require_2d_finite_array(value: Any, *, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _normalize_psf(psf_kernel: Any) -> np.ndarray:
    psf = _require_2d_finite_array(psf_kernel, name="psf_kernel")
    total = float(np.sum(psf))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("psf_kernel must have a finite positive sum")
    return psf / total


def _normalize_angle_degrees(angle_degrees: float) -> float:
    return float(angle_degrees) % 180.0




def _axial_angle_difference_degrees(angle_a: float, angle_b: float) -> float:
    return abs((float(angle_a) - float(angle_b) + 90.0) % 180.0 - 90.0)


def _restart_agreement_metrics(candidates, decode) -> Dict[str, Any]:
    finite = [
        candidate
        for candidate in candidates
        if np.isfinite(candidate.fun) and float(candidate.fun) < 1.0e99
    ]
    if len(finite) < 2:
        return {
            "agree": False,
            "objective_agree": False,
            "geometry_agree": False,
            "relative_chi2_difference": None,
            "center_difference_pixels": None,
            "q_difference": None,
            "pa_difference_degrees": None,
        }

    ordered = sorted(finite, key=lambda candidate: float(candidate.fun))[:2]
    first, second = ordered
    first_center, first_q, first_pa = decode(first.x)
    second_center, second_q, second_pa = decode(second.x)
    first_pa = _normalize_angle_degrees(first_pa)
    second_pa = _normalize_angle_degrees(second_pa)

    scale = max(abs(float(first.fun)), 1.0)
    rel_chi2 = abs(float(second.fun) - float(first.fun)) / scale
    center_diff = float(
        np.hypot(
            float(second_center[0]) - float(first_center[0]),
            float(second_center[1]) - float(first_center[1]),
        )
    )
    q_diff = abs(float(second_q) - float(first_q))
    pa_diff = _axial_angle_difference_degrees(first_pa, second_pa)
    objective_agree = rel_chi2 <= MGE_RESTART_REL_CHI2_TOL
    geometry_agree = (
        center_diff <= MGE_RESTART_CENTER_TOL_PIXELS
        and q_diff <= MGE_RESTART_Q_TOL
        and pa_diff <= MGE_RESTART_PA_TOL_DEGREES
    )
    return {
        # Preserve the maintained acceptance semantics: objective agreement is
        # sufficient to treat a max-iteration result as a stable finite fit.
        # Geometry agreement is recorded separately for diagnostics rather than
        # silently tightening historical observation behavior.
        "agree": bool(objective_agree),
        "objective_agree": bool(objective_agree),
        "geometry_agree": bool(geometry_agree),
        "relative_chi2_difference": float(rel_chi2),
        "center_difference_pixels": float(center_diff),
        "q_difference": float(q_diff),
        "pa_difference_degrees": float(pa_diff),
    }

def resolve_lens_light_mge_recipe(
    mge_config: LensLightMGEConfig,
) -> Dict[str, Any]:
    """Resolve the MGE recipe, including the sigma-max default relation.

    ``sigma_max_pixels=None`` means ``sigma_max_pixels=fit_radius_pixels``.
    An explicit numeric value overrides only the Gaussian basis extent; it does
    not change the likelihood fitting aperture.
    """

    if not isinstance(mge_config, LensLightMGEConfig):
        raise TypeError("mge_config must be an explicit LensLightMGEConfig")
    config = mge_config
    fit_radius = float(config.fit_radius_pixels)
    num_gaussians = int(config.num_gaussians)
    sigma_min = float(config.sigma_min_pixels)
    sigma_max = float(config.resolved_sigma_max_pixels)
    center_half_width = float(config.center_half_width_pixels)
    axis_ratio_min = float(config.axis_ratio_min)

    if not np.isfinite(fit_radius) or fit_radius <= 0.0:
        raise ValueError("MGE fit_radius_pixels must be finite and positive")
    if num_gaussians < 2:
        raise ValueError("MGE num_gaussians must be at least 2")
    if not np.isfinite(sigma_min) or sigma_min <= 0.0:
        raise ValueError("MGE sigma_min_pixels must be finite and positive")
    if not np.isfinite(sigma_max) or sigma_max <= sigma_min:
        raise ValueError(
            "MGE sigma_max_pixels must resolve above sigma_min_pixels: "
            f"sigma_min_pixels={sigma_min}, resolved_sigma_max_pixels={sigma_max}"
        )
    if not np.isfinite(center_half_width) or center_half_width < 0.0:
        raise ValueError("MGE center_half_width_pixels must be finite and non-negative")
    if not np.isfinite(axis_ratio_min) or not 0.0 < axis_ratio_min <= 1.0:
        raise ValueError("MGE axis_ratio_min must lie in (0, 1]")

    sigmas = geometric_mge_sigmas(sigma_min, sigma_max, num_gaussians)
    return {
        "fit_radius_pixels": fit_radius,
        "num_gaussians": num_gaussians,
        "sigma_min_pixels": sigma_min,
        "sigma_max_pixels": None if config.sigma_max_pixels is None else float(config.sigma_max_pixels),
        "resolved_sigma_max_pixels": sigma_max,
        "sigmas_pixels": np.asarray(sigmas, dtype=np.float64),
        "center_half_width_pixels": center_half_width,
        "axis_ratio_min": axis_ratio_min,
    }


def lens_light_mge_cache_contract(mge_config: LensLightMGEConfig) -> Dict[str, Any]:
    """Return the explicit raw-fit/cache identity contract for one MGE recipe.

    This contract is intentionally narrower than the full amplitude configuration.
    It mirrors the expensive raw SciPy fit/cache semantics and therefore excludes
    post-fit amplitude-reference policy such as ``amplitude_reference_max_scale``.
    ``peak_qc_sigma`` remains explicit because its peak-QC diagnostic values
    are stored with the raw fit. It does not change the coefficient objective.
    """

    recipe = resolve_lens_light_mge_recipe(mge_config)
    return {
        "cache_key_schema": _MGE_CACHE_SCHEMA,
        "recipe": {
            "sigma_grid_policy": MGE_SIGMA_GRID_POLICY,
            "fit_radius_pixels": float(recipe["fit_radius_pixels"]),
            "num_gaussians": int(recipe["num_gaussians"]),
            "sigma_min_pixels": float(recipe["sigma_min_pixels"]),
            "sigma_max_pixels": float(recipe["resolved_sigma_max_pixels"]),
            "resolved_sigma_max_pixels": float(recipe["resolved_sigma_max_pixels"]),
            "sigmas_pixels": [float(value) for value in recipe["sigmas_pixels"]],
            "center_half_width_pixels": float(recipe["center_half_width_pixels"]),
            "axis_ratio_min": float(recipe["axis_ratio_min"]),
        },
        "angle_bounds_degrees": [
            float(MGE_ANGLE_BOUNDS_DEGREES[0]),
            float(MGE_ANGLE_BOUNDS_DEGREES[1]),
        ],
        "optimizer": {
            "seed": int(MGE_OPTIMIZER_SEED),
            "restarts": int(MGE_OPTIMIZER_RESTARTS),
            "maxiter": int(MGE_OPTIMIZER_MAXITER),
            "popsize": int(MGE_OPTIMIZER_POPSIZE),
            "tol": float(MGE_OPTIMIZER_TOL),
        },
        "restart_acceptance": {
            "relative_chi2_tol": float(MGE_RESTART_REL_CHI2_TOL),
            "center_tol_pixels": float(MGE_RESTART_CENTER_TOL_PIXELS),
            "axis_ratio_tol": float(MGE_RESTART_Q_TOL),
            "pa_tol_degrees": float(MGE_RESTART_PA_TOL_DEGREES),
        },
        "failure_policy": str(getattr(mge_config, "failure_policy", "error")),
        "extended_retry_maxiter": int(
            getattr(mge_config, "extended_retry_maxiter", 180)
        ),
        "fallback_mode": str(
            getattr(mge_config, "fallback_mode", "measurement_peak")
        ),
        "legacy_cache_key_compatibility": {
            "peak_qc_sigma": float(getattr(mge_config, "peak_qc_sigma", 3.0)),
        },
    }


def amplitude_mge_fit_contract(mge_config: LensLightMGEConfig, *, foreground_mask_policy=None) -> Dict[str, Any]:
    """One fit contract for manifest currentness and content-key reuse."""
    contract = {
        "amplitude_restart_acceptance": {
            "policy": "intrinsic_peak_and_psf_correction_v1",
            "relative_tolerance": float(MGE_AMPLITUDE_RESTART_REL_TOL),
        },
        "cache_schema": AMPLITUDE_MGE_CACHE_SCHEMA,
        "raw_mge": lens_light_mge_cache_contract(mge_config),
        "reference_center_policy": "resolved_gt_lens_light_center",
        "foreground_fit_mask_policy": "detector_valid_and_central_fit_radius_and_not_arc_and_not_reviewed_light_exclusions",
        "foreground_peak_policy": "full_frame_peak_on_foreground_fit_mask",
    }
    if mge_config.recovery_radius_pixels is not None:
        contract["aperture_recovery"] = {
            "policy": "primary_then_larger_aperture_v1",
            "recovery_radius_pixels": float(mge_config.recovery_radius_pixels),
            "fallback_peak_support": "primary",
        }
    if foreground_mask_policy is not None:
        contract["foreground_mask_policy"] = dict(foreground_mask_policy)
        contract["reference_center_policy"] = "resolved_observation_center"
    return contract


class AmplitudeMGERejected(RuntimeError):
    """Finite amplitude candidates rejected by the explicit acceptance policy."""
    def __init__(self, message, candidates):
        super().__init__(message)
        self.restart_candidates = candidates


def _amplitude_restart_agreement(fits, fit_mask):
    """Check the two scalar ingredients of every bounded amplitude reference.

    A_ref = min(max(A_pre, P_meas * A_pre/P_post), cap * A_pre).
    Agreement of A_pre and A_pre/P_post therefore protects the initializer
    without making raw-fit identity depend on the subsequent scalar cap.
    """
    peaks, corrections = [], []
    for fit in fits:
        pre = float(fit["amplitude_peak"])
        post = float(np.max(np.asarray(fit["convolved_model"])[fit_mask]))
        if not np.isfinite(pre) or pre <= 0 or not np.isfinite(post) or post <= 0:
            raise RuntimeError("Amplitude MGE restart has a nonpositive/nonfinite physical peak")
        peaks.append(pre)
        corrections.append(pre / post)
    if len(peaks) != 2:
        raise RuntimeError("Amplitude MGE acceptance requires two usable restart fits")
    peak_difference = abs(peaks[0]-peaks[1]) / min(peaks)
    correction_difference = abs(corrections[0]-corrections[1]) / min(corrections)
    return {
        "optimizer_restart_acceptance": "intrinsic_peak_and_psf_correction_v1",
        "optimizer_restart_amplitude_relative_tolerance": float(MGE_AMPLITUDE_RESTART_REL_TOL),
        "optimizer_restart_amplitude_peak_relative_difference": float(peak_difference),
        "optimizer_restart_psf_correction_relative_difference": float(correction_difference),
        "optimizer_restart_amplitude_agreement": bool(
            peak_difference <= MGE_AMPLITUDE_RESTART_REL_TOL
            and correction_difference <= MGE_AMPLITUDE_RESTART_REL_TOL),
    }


def lens_light_amplitude_reference_contract(
    mge_config: LensLightMGEConfig,
) -> Dict[str, Any]:
    """Return the cheap post-cache scalar-reference policy contract."""

    return {
        "policy": AMPLITUDE_REFERENCE_POLICY,
        "amplitude_reference_max_scale": float(
            getattr(
                mge_config,
                "amplitude_reference_max_scale",
                DEFAULT_LENS_LIGHT_MGE_AMPLITUDE_REFERENCE_MAX_SCALE,
            )
        ),
    }


def _elliptical_gaussian_unit_peak(
    shape: Tuple[int, int],
    center_yx: Tuple[float, float],
    sigma_pixels: float,
    axis_ratio: float,
    angle_degrees: float,
) -> np.ndarray:
    """Return a unit-peak Gaussian in the validated MGE/PyAutoLens PA convention."""
    q = float(axis_ratio)
    if not 0.0 < q <= 1.0:
        raise ValueError(f"axis_ratio must lie in (0, 1], got {q}")
    sigma = float(sigma_pixels)
    if sigma <= 0.0:
        raise ValueError(f"sigma_pixels must be positive, got {sigma}")

    yy, xx = np.indices(shape, dtype=np.float64)
    dy_sky = float(center_yx[0]) - yy
    dx_sky = xx - float(center_yx[1])

    phi = np.deg2rad(_normalize_angle_degrees(angle_degrees))
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    x_major = cos_phi * dx_sky + sin_phi * dy_sky
    y_minor = -sin_phi * dx_sky + cos_phi * dy_sky

    eccentric_radius_squared = q * x_major ** 2 + y_minor ** 2 / q
    return np.exp(-0.5 * q * eccentric_radius_squared / sigma ** 2)


def _build_basis(
    shape: Tuple[int, int],
    center_yx: Tuple[float, float],
    psf_kernel: np.ndarray,
    axis_ratio: float,
    angle_degrees: float,
    sigmas_pixels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    intrinsic = np.stack(
        [
            _elliptical_gaussian_unit_peak(
                shape=shape,
                center_yx=center_yx,
                sigma_pixels=float(sigma),
                axis_ratio=axis_ratio,
                angle_degrees=angle_degrees,
            )
            for sigma in np.asarray(sigmas_pixels, dtype=np.float64)
        ],
        axis=0,
    )
    convolved = np.stack(
        [fftconvolve(component, psf_kernel, mode="same") for component in intrinsic],
        axis=0,
    )
    return intrinsic, convolved


def _central_fit_mask(
    shape: Tuple[int, int],
    reference_center_yx: Tuple[float, float],
    noise_sigma: np.ndarray,
    valid_mask: Optional[np.ndarray],
    *,
    fit_radius_pixels: float,
    num_gaussians: int,
) -> np.ndarray:
    yy, xx = np.indices(shape, dtype=np.float64)
    radius = np.hypot(
        yy - float(reference_center_yx[0]),
        xx - float(reference_center_yx[1]),
    )
    mask = (
        np.isfinite(noise_sigma)
        & (noise_sigma > 0.0)
        & (radius <= float(fit_radius_pixels))
    )
    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != shape:
            raise ValueError(
                f"valid_mask shape {valid.shape} does not match measurement shape {shape}"
            )
        mask &= valid
    if int(np.sum(mask)) < minimum_mge_fit_pixels(num_gaussians):
        raise ValueError(
            "SciPy lens-light MGE fit has insufficient valid central pixels: "
            f"{int(np.sum(mask))} pixels for {num_gaussians} coefficients and 4 geometry parameters"
        )
    return mask


def _fit_fixed_geometry(
    measurement: np.ndarray,
    noise_sigma: np.ndarray,
    psf_kernel: np.ndarray,
    model_center_yx: Tuple[float, float],
    fit_mask: np.ndarray,
    axis_ratio: float,
    angle_degrees: float,
    sigmas_pixels: np.ndarray,
    *,
    return_images: bool,
    fit_weight: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    intrinsic_basis, convolved_basis = _build_basis(
        shape=measurement.shape,
        center_yx=model_center_yx,
        psf_kernel=psf_kernel,
        axis_ratio=axis_ratio,
        angle_degrees=angle_degrees,
        sigmas_pixels=sigmas_pixels,
    )

    if fit_weight is None:
        sqrt_weight = np.ones(int(np.sum(fit_mask)), dtype=np.float64)
    else:
        weight = np.asarray(fit_weight, dtype=np.float64)
        if weight.shape != measurement.shape:
            raise ValueError(f"fit_weight shape {weight.shape} does not match measurement shape {measurement.shape}")
        if np.any(~np.isfinite(weight)) or np.any(weight < 0.0):
            raise ValueError("fit_weight must be finite and non-negative")
        sqrt_weight = np.sqrt(weight[fit_mask])
        if int(np.count_nonzero(sqrt_weight > 0.0)) <= int(len(sigmas_pixels) + 4):
            raise ValueError("fit_weight leaves too few positive-weight pixels for MGE fitting")

    design = convolved_basis[:, fit_mask].T / noise_sigma[fit_mask, None]
    target = measurement[fit_mask] / noise_sigma[fit_mask]
    design = design * sqrt_weight[:, None]
    target = target * sqrt_weight
    n_coefficients = int(len(sigmas_pixels))
    solution = lsq_linear(
        design,
        target,
        bounds=(np.zeros(n_coefficients), np.full(n_coefficients, np.inf)),
        method="trf",
        lsmr_tol="auto",
        max_iter=1000,
    )
    if not bool(solution.success):
        raise RuntimeError(f"SciPy lens-light MGE linear fit failed: {solution.message}")

    coefficients = np.asarray(solution.x, dtype=np.float64)
    convolved_model = np.tensordot(coefficients, convolved_basis, axes=(0, 0))
    residual = measurement - convolved_model
    normalized_residual = np.full_like(measurement, np.nan, dtype=np.float64)
    normalized_residual[fit_mask] = residual[fit_mask] / noise_sigma[fit_mask]
    residual_values = normalized_residual[fit_mask]
    chi2 = float(np.sum((sqrt_weight * residual_values) ** 2))

    result: Dict[str, Any] = {
        "axis_ratio": float(axis_ratio),
        "angle_degrees": _normalize_angle_degrees(angle_degrees),
        "coefficients": coefficients,
        "chi2": chi2,
        "chi2_per_pixel": chi2 / float(np.sum(fit_mask)),
        "n_fit_pixels": int(np.sum(fit_mask)),
        "n_positive_weight_pixels": int(np.count_nonzero(sqrt_weight > 0.0)),
        "fit_weight_sum": float(np.sum(sqrt_weight ** 2)),
    }
    if return_images:
        intrinsic_model = np.tensordot(coefficients, intrinsic_basis, axes=(0, 0))
        result.update(
            {
                "amplitude_peak": float(np.max(intrinsic_model)),
                "psf_convolved_peak": float(np.max(convolved_model)),
                "intrinsic_model": intrinsic_model,
                "convolved_model": convolved_model,
                "normalized_residual": normalized_residual,
                "fit_mask": fit_mask.copy(),
            }
        )
    return result


@profile_mge_operation("fit", "elliptical")
def fit_elliptical_lens_light_mge(
    measurement: Any,
    noise_sigma: Any,
    psf_kernel: Any,
    center_yx: Tuple[float, float],
    valid_mask: Optional[Any] = None,
    *,
    mge_config: LensLightMGEConfig,
    fit_mask_override: Optional[Any] = None,
    fit_weight_override: Optional[Any] = None,
    optimizer_maxiter: Optional[int] = None,
    amplitude_only: bool = False,
) -> Dict[str, Any]:
    """Fit the deterministic shared-ellipticity MGE and return diagnostics.

    The input ``center_yx`` is the reference centre selected from the
    measurement.  The MGE model centre is optimized independently inside the
    configured half-pixel box. ``fit_mask_override`` replaces only the spatial
    fitting support and is used by the production outer-annulus geometry fit.
    Formal SciPy non-convergence preserves the maintained soft-acceptance rule:
    two deterministic finite restarts must agree in objective value. Geometry
    agreement is recorded separately for diagnostics. Otherwise the fitting
    backend raises and higher-level callers may apply an explicit fallback policy.
    With amplitude_only=True, both restarts must instead agree in intrinsic
    peak and intrinsic-to-PSF peak ratio on the exact fitting support. Objective
    and geometry differences remain diagnostics, even after formal convergence.
    """
    image = _require_2d_finite_array(measurement, name="measurement")
    sigma = _require_2d_finite_array(noise_sigma, name="noise_sigma")
    if image.shape != sigma.shape:
        raise ValueError(
            f"measurement shape {image.shape} does not match noise_sigma shape {sigma.shape}"
        )
    if np.any(sigma <= 0.0):
        raise ValueError("noise_sigma must be strictly positive on every pixel")
    psf = _normalize_psf(psf_kernel)
    valid = None if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    recipe = resolve_lens_light_mge_recipe(mge_config)
    sigmas_pixels = recipe["sigmas_pixels"]
    if fit_mask_override is None:
        fit_mask = _central_fit_mask(
            image.shape,
            center_yx,
            sigma,
            valid,
            fit_radius_pixels=recipe["fit_radius_pixels"],
            num_gaussians=recipe["num_gaussians"],
        )
    else:
        fit_mask = np.asarray(fit_mask_override, dtype=bool)
        if fit_mask.shape != image.shape:
            raise ValueError(
                f"fit_mask_override shape {fit_mask.shape} does not match measurement shape {image.shape}"
            )
        fit_mask = fit_mask & np.isfinite(sigma) & (sigma > 0.0)
        if valid is not None:
            if valid.shape != image.shape:
                raise ValueError(
                    f"valid_mask shape {valid.shape} does not match measurement shape {image.shape}"
                )
            fit_mask &= valid
        minimum = minimum_mge_fit_pixels(recipe["num_gaussians"])
        if int(np.sum(fit_mask)) < minimum:
            raise ValueError(
                "SciPy lens-light MGE fit has insufficient pixels in fit_mask_override: "
                f"{int(np.sum(fit_mask))} pixels for {recipe['num_gaussians']} coefficients and 4 geometry parameters"
            )

    fit_weight = None
    if fit_weight_override is not None:
        fit_weight = np.asarray(fit_weight_override, dtype=np.float64)
        if fit_weight.shape != image.shape:
            raise ValueError(
                f"fit_weight_override shape {fit_weight.shape} does not match measurement shape {image.shape}"
            )
        if np.any(~np.isfinite(fit_weight)) or np.any(fit_weight < 0.0):
            raise ValueError("fit_weight_override must be finite and non-negative")

    center_half_width = float(recipe["center_half_width_pixels"])

    def decode(parameters: np.ndarray) -> Tuple[Tuple[float, float], float, float]:
        if center_half_width > 0.0:
            dy, dx, q, angle = (float(value) for value in parameters)
        else:
            q, angle = (float(value) for value in parameters)
            dy = 0.0
            dx = 0.0
        return (
            (float(center_yx[0]) + dy, float(center_yx[1]) + dx),
            q,
            angle,
        )

    def objective(parameters: np.ndarray) -> float:
        model_center, q, angle = decode(parameters)
        try:
            fit = _fit_fixed_geometry(
                image,
                sigma,
                psf,
                model_center,
                fit_mask,
                q,
                angle,
                sigmas_pixels,
                return_images=False,
                fit_weight=fit_weight,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            return 1.0e100
        return float(fit["chi2"])

    if center_half_width > 0.0:
        bounds = (
            (-center_half_width, center_half_width),
            (-center_half_width, center_half_width),
            (float(recipe["axis_ratio_min"]), 1.0),
            MGE_ANGLE_BOUNDS_DEGREES,
        )
    else:
        bounds = (
            (float(recipe["axis_ratio_min"]), 1.0),
            MGE_ANGLE_BOUNDS_DEGREES,
        )

    resolved_maxiter = (
        int(MGE_OPTIMIZER_MAXITER)
        if optimizer_maxiter is None
        else int(optimizer_maxiter)
    )
    if resolved_maxiter < 1:
        raise ValueError("optimizer_maxiter must be >= 1")

    candidates = []
    for restart_index in range(int(MGE_OPTIMIZER_RESTARTS)):
        optimization = differential_evolution(
            objective,
            bounds=bounds,
            seed=int(MGE_OPTIMIZER_SEED + restart_index),
            maxiter=resolved_maxiter,
            popsize=int(MGE_OPTIMIZER_POPSIZE),
            polish=True,
            workers=1,
            updating="immediate",
            tol=float(MGE_OPTIMIZER_TOL),
        )
        candidates.append(optimization)

    finite_candidates = [
        candidate
        for candidate in candidates
        if np.isfinite(candidate.fun) and float(candidate.fun) < 1.0e99
    ]
    if not finite_candidates:
        raise RuntimeError(
            "SciPy lens-light MGE geometry fit failed: no finite restart result"
        )
    best_optimization = min(finite_candidates, key=lambda candidate: float(candidate.fun))

    # Differential evolution may exhaust maxiter after the best polished
    # solution has already stabilized. Preserve the maintained acceptance rule
    # based on independent objective agreement, while recording geometry
    # agreement separately for diagnostics.
    restart_metrics = _restart_agreement_metrics(finite_candidates, decode)
    restart_agreement = bool(restart_metrics["agree"])
    optimizer_success = bool(best_optimization.success)
    amplitude_metrics = {}
    amplitude_fits = []
    if amplitude_only:
        for candidate in sorted(finite_candidates, key=lambda c: float(c.fun))[:2]:
            center, q, angle = decode(candidate.x)
            angle = 0.0 if q > 0.999 else _normalize_angle_degrees(angle)
            amplitude_fits.append(_fit_fixed_geometry(
                image, sigma, psf, center, fit_mask, q, angle, sigmas_pixels,
                return_images=True, fit_weight=fit_weight))
        amplitude_metrics = _amplitude_restart_agreement(amplitude_fits, fit_mask)
        restart_agreement = amplitude_metrics["optimizer_restart_amplitude_agreement"]
    restart_candidates = []
    if amplitude_only:
        for candidate, fit in zip(sorted(finite_candidates, key=lambda c: float(c.fun))[:2], amplitude_fits):
            cyx, q, angle = decode(candidate.x)
            restart_candidates.append(dict(
                center_yx=[float(v) for v in cyx], axis_ratio=float(q), angle_degrees=float(angle),
                coefficients=np.asarray(fit["coefficients"]).tolist(),
                sigmas_pixels=np.asarray(sigmas_pixels).tolist(),
                chi2=float(fit["chi2"]), amplitude_peak=float(fit["amplitude_peak"]),
                supported_postpsf_peak=float(np.max(fit["convolved_model"][fit_mask])),
                optimizer_success=bool(candidate.success), optimizer_nfev=int(candidate.nfev),
                optimizer_message=str(candidate.message)))
    if (amplitude_only and not restart_agreement) or (
        not amplitude_only and not optimizer_success and not restart_agreement
    ):
        error = (
            f"SciPy lens-light MGE {'amplitude' if amplitude_only else 'geometry'} fit did not converge consistently: "
            f"{best_optimization.message}; nfev={int(best_optimization.nfev)}; "
            f"restart_metrics={restart_metrics}; amplitude_metrics={amplitude_metrics}"
        )
        if amplitude_only:
            raise AmplitudeMGERejected(error, restart_candidates)
        raise RuntimeError(error)

    optimizer_status = "converged" if optimizer_success else "stable_nonconverged"
    best_center, best_q, best_angle = decode(best_optimization.x)
    best_angle = _normalize_angle_degrees(best_angle)
    if best_q > 0.999:
        best_angle = 0.0

    result = amplitude_fits[0] if amplitude_only else _fit_fixed_geometry(
        image,
        sigma,
        psf,
        best_center,
        fit_mask,
        best_q,
        best_angle,
        sigmas_pixels,
        return_images=True,
        fit_weight=fit_weight,
    )
    result.update(
        {
            **amplitude_metrics,
            "restart_candidates": restart_candidates,
            "optimizer_restart_objective_agreement": bool(restart_metrics["objective_agree"]),
            "success": True,
            "reference_center_yx": (float(center_yx[0]), float(center_yx[1])),
            "center_yx": (float(best_center[0]), float(best_center[1])),
            "center_shift_pixels": float(
                np.hypot(best_center[0] - float(center_yx[0]), best_center[1] - float(center_yx[1]))
            ),
            "optimizer_message": str(best_optimization.message),
            "optimizer_nfev": int(best_optimization.nfev),
            "optimizer_success": bool(optimizer_success),
            "optimizer_status": str(optimizer_status),
            "optimizer_maxiter": int(resolved_maxiter),
            "optimizer_restart_agreement": bool(restart_agreement),
            "optimizer_restart_geometry_agreement": bool(restart_metrics["geometry_agree"]),
            "optimizer_restart_relative_chi2_difference": restart_metrics["relative_chi2_difference"],
            "optimizer_restart_center_difference_pixels": restart_metrics["center_difference_pixels"],
            "optimizer_restart_q_difference": restart_metrics["q_difference"],
            "optimizer_restart_pa_difference_degrees": restart_metrics["pa_difference_degrees"],
            "optimizer_restarts": int(MGE_OPTIMIZER_RESTARTS),
            "fit_radius_pixels": float(recipe["fit_radius_pixels"]),
            "num_gaussians": int(recipe["num_gaussians"]),
            "sigma_min_pixels": float(recipe["sigma_min_pixels"]),
            "sigma_max_pixels": recipe["sigma_max_pixels"],
            "resolved_sigma_max_pixels": float(recipe["resolved_sigma_max_pixels"]),
            "sigmas_pixels": np.asarray(sigmas_pixels, dtype=np.float64),
            "center_half_width_pixels": float(recipe["center_half_width_pixels"]),
            "axis_ratio_min": float(recipe["axis_ratio_min"]),
            "optimizer_seed": int(MGE_OPTIMIZER_SEED),
        }
    )
    return result


def lens_light_mge_cache_key(
    *,
    measurement: Any,
    noise_sigma: Any,
    psf_kernel: Any,
    center_yx: Tuple[float, float],
    valid_mask: Optional[Any],
    mge_config: LensLightMGEConfig,
    fit_mask_override: Optional[Any] = None,
    foreground_mask_policy: Optional[Dict[str, Any]] = None,
) -> str:
    """Return a deterministic content key for one fitted measurement."""

    image = _require_2d_finite_array(measurement, name="measurement")
    sigma = _require_2d_finite_array(noise_sigma, name="noise_sigma")
    psf = _normalize_psf(psf_kernel)
    if image.shape != sigma.shape:
        raise ValueError(
            f"measurement shape {image.shape} does not match noise_sigma shape {sigma.shape}"
        )
    valid = np.ones(image.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != image.shape:
        raise ValueError(
            f"valid_mask shape {valid.shape} does not match measurement shape {image.shape}"
        )
    recipe = resolve_lens_light_mge_recipe(mge_config)
    fit_mask = None
    if fit_mask_override is not None:
        fit_mask = np.asarray(fit_mask_override, dtype=bool)
        if fit_mask.shape != image.shape:
            raise ValueError(
                f"fit_mask_override shape {fit_mask.shape} does not match measurement shape {image.shape}"
            )

    digest = hashlib.blake2b(digest_size=20)
    contract = amplitude_mge_fit_contract(replace(mge_config, recovery_radius_pixels=None), foreground_mask_policy=foreground_mask_policy)
    digest.update(json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    digest.update(np.asarray(center_yx, dtype="<f8").tobytes())

    for name, array in (
        ("measurement", image),
        ("noise_sigma", sigma),
        ("psf_kernel", psf),
        ("valid_mask", valid.astype(np.uint8, copy=False)),
        (
            "fit_mask_override",
            np.zeros(image.shape, dtype=np.uint8)
            if fit_mask is None
            else fit_mask.astype(np.uint8, copy=False),
        ),
    ):
        contiguous = np.ascontiguousarray(array)
        digest.update(name.encode("utf-8"))
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _cache_json_scalar(value: Any, *, field: str):
    """Convert one explicitly selected cache leaf to a JSON-safe value.

    The amplitude cache intentionally serializes a fixed scientific schema, not
    an arbitrary runtime object graph.  This avoids accidental cycles such as an
    accepted candidate being referenced again from its own attempt history.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.ndim > 1:
            raise TypeError(f"Amplitude MGE cache field {field!r} must be scalar/1D, got {value.shape}")
        return value.tolist()
    if isinstance(value, tuple):
        return [_cache_json_scalar(v, field=field) for v in value]
    if isinstance(value, list):
        return [_cache_json_scalar(v, field=field) for v in value]
    raise TypeError(
        f"Unsupported amplitude MGE cache value at {field!r}: {type(value).__name__}"
    )


_AMPLITUDE_MGE_CANDIDATE_FIELDS = (
    "optimizer_restart_acceptance",
    "optimizer_restart_objective_agreement",
    "optimizer_restart_amplitude_relative_tolerance",
    "optimizer_restart_amplitude_peak_relative_difference",
    "optimizer_restart_psf_correction_relative_difference",
    "optimizer_restart_amplitude_agreement",
    "success",
    "is_mge_result",
    "amplitude_init_method",
    "amplitude_peak",
    "measurement_peak",
    "measurement_peak_yx",
    "psf_convolved_model_peak",
    "psf_convolved_model_peak_yx",
    "peak_noise_sigma",
    "peak_deficit_sigma",
    "peak_qc_sigma_threshold",
    "peak_qc_passed",
    "axis_ratio",
    "angle_degrees",
    "coefficients",
    "chi2",
    "chi2_per_pixel",
    "n_fit_pixels",
    "n_positive_weight_pixels",
    "fit_weight_sum",
    "reference_center_yx",
    "center_yx",
    "center_shift_pixels",
    "fit_radius_pixels",
    "num_gaussians",
    "sigma_min_pixels",
    "sigma_max_pixels",
    "resolved_sigma_max_pixels",
    "sigmas_pixels",
    "center_half_width_pixels",
    "axis_ratio_min",
    "optimizer_seed",
    "optimizer_message",
    "optimizer_nfev",
    "optimizer_success",
    "optimizer_status",
    "optimizer_maxiter",
    "optimizer_restart_agreement",
    "optimizer_restart_geometry_agreement",
    "optimizer_restart_relative_chi2_difference",
    "optimizer_restart_center_difference_pixels",
    "optimizer_restart_q_difference",
    "optimizer_restart_pa_difference_degrees",
    "optimizer_restarts",
    "initial_mge_failure",
)


def _persistent_mge_candidate(candidate: Optional[Dict[str, Any]]):
    if not isinstance(candidate, dict):
        return None
    out: Dict[str, Any] = {}
    for key in _AMPLITUDE_MGE_CANDIDATE_FIELDS:
        if key in candidate:
            out[key] = _cache_json_scalar(candidate[key], field=f"candidate.{key}")
    return out


def _persistent_mge_attempts(attempts: Any):
    """Persist compact attempt summaries without embedding candidate objects."""
    if not isinstance(attempts, (list, tuple)):
        return []
    out = []
    for index, attempt in enumerate(attempts):
        if not isinstance(attempt, dict):
            continue
        row: Dict[str, Any] = {"stage": str(attempt.get("stage", f"attempt_{index}"))}
        if attempt.get("error") is not None:
            row["error"] = str(attempt["error"])
        if attempt.get("restart_candidates") is not None:
            row["restart_candidates"] = attempt["restart_candidates"]
        if attempt.get("optimizer_maxiter") is not None:
            row["optimizer_maxiter"] = int(attempt["optimizer_maxiter"])
        if attempt.get("radius_pixels") is not None:
            row["radius_pixels"] = float(attempt["radius_pixels"])
        candidate = attempt.get("candidate", attempt)
        if isinstance(candidate, dict):
            # Keep only the fields useful for diagnosing convergence/QC.  The
            # full numerical candidate, when needed, is stored exactly once at
            # top level or under rejected_mge_candidate.
            for key in (
                "optimizer_restart_acceptance",
                "optimizer_restart_objective_agreement",
                "optimizer_restart_amplitude_relative_tolerance",
                "optimizer_restart_amplitude_peak_relative_difference",
                "optimizer_restart_psf_correction_relative_difference",
                "optimizer_restart_amplitude_agreement",
                "amplitude_init_method",
                "optimizer_status",
                "optimizer_success",
                "optimizer_nfev",
                "optimizer_maxiter",
                "optimizer_restart_agreement",
                "optimizer_restart_geometry_agreement",
                "optimizer_restart_relative_chi2_difference",
                "optimizer_restart_center_difference_pixels",
                "optimizer_restart_q_difference",
                "optimizer_restart_pa_difference_degrees",
                "peak_deficit_sigma",
                "peak_qc_passed",
                "axis_ratio",
                "angle_degrees",
                "chi2_per_pixel",
            ):
                if key in candidate:
                    row[key] = _cache_json_scalar(
                        candidate[key], field=f"attempts[{index}].{key}"
                    )
        out.append(row)
    return out


def persistent_lens_light_mge_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Build the versioned, cycle-free persistent amplitude-MGE record."""
    if not isinstance(result, dict):
        raise TypeError("Amplitude MGE cache result must be a mapping")

    is_mge_result = bool(result.get("is_mge_result", True))
    if is_mge_result:
        out = _persistent_mge_candidate(result) or {}
        out["is_mge_result"] = True
    else:
        out = {
            "success": bool(result.get("success", True)),
            "is_mge_result": False,
            "amplitude_init_method": str(
                result.get("amplitude_init_method", "measurement_peak_fallback")
            ),
            "amplitude_peak": _cache_json_scalar(
                result.get("amplitude_peak"), field="result.amplitude_peak"
            ),
            "measurement_peak": _cache_json_scalar(
                result.get("measurement_peak"), field="result.measurement_peak"
            ),
            "measurement_peak_yx": _cache_json_scalar(
                result.get("measurement_peak_yx"), field="result.measurement_peak_yx"
            ),
            "fallback_reason": None
            if result.get("fallback_reason") is None
            else str(result.get("fallback_reason")),
            "mge_rejection_reason": None
            if result.get("mge_rejection_reason") is None
            else str(result.get("mge_rejection_reason")),
            "optimizer_status": None
            if result.get("optimizer_status") is None
            else str(result.get("optimizer_status")),
            "optimizer_success": bool(result.get("optimizer_success", False)),
            "optimizer_message": None
            if result.get("optimizer_message") is None
            else str(result.get("optimizer_message")),
            "optimizer_nfev": _cache_json_scalar(
                result.get("optimizer_nfev"), field="result.optimizer_nfev"
            ),
            "optimizer_maxiter": _cache_json_scalar(
                result.get("optimizer_maxiter"), field="result.optimizer_maxiter"
            ),
            "peak_qc_sigma_threshold": _cache_json_scalar(
                result.get("peak_qc_sigma_threshold"),
                field="result.peak_qc_sigma_threshold",
            ),
            "rejected_mge_candidate": _persistent_mge_candidate(
                result.get("rejected_mge_candidate")
            ),
        }
    for name in ("restart_candidates", "aperture_policy", "selected_fit_cache_key", "selected_fit_radius_pixels", "aperture_attempts"):
        if name in result:
            # Nested records are explicitly named, acyclic JSON provenance.
            out[name] = json.loads(json.dumps(result[name], allow_nan=False))
    out["fit_attempts"] = _persistent_mge_attempts(result.get("fit_attempts"))
    if result.get("foreground_support") is not None:
        out["foreground_support"] = {key: _cache_json_scalar(value, field=f"foreground_support.{key}")
                                      for key, value in result["foreground_support"].items()}
        out["fit_support_indices"] = _cache_json_scalar(result["fit_support_indices"], field="fit_support_indices")
        out["fit_support_shape_hw"] = _cache_json_scalar(result["fit_support_shape_hw"], field="fit_support_shape_hw")
    return out




def amplitude_cache_entry_path(cache_directory: Optional[Path], cache_key: str) -> Optional[Path]:
    """Return the sharded persistent amplitude-MGE sidecar path."""
    if cache_directory is None:
        return None
    key = str(cache_key)
    if len(key) < 2:
        raise ValueError("cache_key must contain at least two characters")
    return Path(cache_directory) / key[:2] / f"{key}.json"

@profile_mge_operation("cache_lookup", "amplitude")
def load_persistent_lens_light_mge_result(cache_directory: Optional[Path], cache_key: str):
    if cache_directory is None:
        return None
    path = amplitude_cache_entry_path(cache_directory, cache_key)
    assert path is not None
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    if payload.get("schema") != AMPLITUDE_MGE_CACHE_SCHEMA:
        raise RuntimeError(f"Unsupported lens-light amplitude MGE cache schema in {path}")
    if payload.get("cache_key") != str(cache_key):
        raise RuntimeError(f"Lens-light amplitude MGE cache key mismatch in {path}")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise RuntimeError(f"Lens-light amplitude MGE cache has no result mapping: {path}")
    verify_result(payload, kind="amplitude")
    if result.get('aperture_policy') is not None:
        chain=result.get('aperture_attempts')
        if result['aperture_policy'] != 'primary_then_larger_aperture_v1' or not chain:
            raise RuntimeError('Invalid amplitude aperture policy record')
        selected=None
        for entry in chain:
            raw_path=amplitude_cache_entry_path(cache_directory,entry['fit_cache_key'])
            raw_payload=json.loads(raw_path.read_text())
            if raw_payload.get('schema') != AMPLITUDE_MGE_CACHE_SCHEMA or raw_payload.get('cache_key') != entry['fit_cache_key']:
                raise RuntimeError('Amplitude raw attempt identity mismatch')
            verify_result(raw_payload,kind='amplitude')
            raw=raw_payload['result']
            if raw.get('aperture_policy') is not None or result_sha256(raw) != entry['raw_result_sha256']:
                raise RuntimeError('Amplitude raw attempt differs from policy evidence')
            if entry['fit_cache_key'] == result.get('selected_fit_cache_key'):
                selected=raw
                if float(result['selected_fit_radius_pixels']) != float(entry['radius_pixels']):
                    raise RuntimeError('Selected amplitude aperture differs from its policy record')
                if raw.get('is_mge_result', True) and float(raw['fit_radius_pixels']) != float(entry['radius_pixels']):
                    raise RuntimeError('Selected amplitude aperture differs from fitted geometry')
        if selected is None or any(result.get(k) != v for k,v in selected.items()):
            raise RuntimeError('Selected amplitude result differs from its immutable raw attempt')
    return result


def save_persistent_lens_light_mge_result(
    cache_directory: Optional[Path],
    cache_key: str,
    result: Dict[str, Any],
):
    if cache_directory is None:
        return None
    path = amplitude_cache_entry_path(cache_directory, cache_key)
    assert path is not None
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": AMPLITUDE_MGE_CACHE_SCHEMA,
        "cache_key": str(cache_key),
        "result": persistent_lens_light_mge_result(result),
    }
    validate_result(payload["result"], kind="amplitude")
    payload["result_sha256"] = result_sha256(payload["result"])
    if path.exists():
        load_persistent_lens_light_mge_result(cache_directory, cache_key)
        return path
    tmp = path.parent / f".{cache_key}.{os.getpid()}.{uuid.uuid4().hex}.json.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            load_persistent_lens_light_mge_result(cache_directory, cache_key)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path



def resolve_lens_light_amplitude_reference(
    *,
    measurement_peak: float,
    raw_mge_pre_psf_peak: float,
    raw_mge_post_psf_peak: float,
    max_scale_factor: float,
) -> Dict[str, Any]:
    """Calibrate a raw MGE peak into the scalar lens-light amplitude reference.

    The SciPy MGE remains the raw morphology fit.  Only the scalar amplitude
    reference is raised, by the amount required for the fitted MGE's PSF-space
    peak to reach the measured peak, capped by ``max_scale_factor``.  The fit
    image/coefficients are never rescaled here.
    """

    measurement_peak = float(measurement_peak)
    raw_pre = float(raw_mge_pre_psf_peak)
    raw_post = float(raw_mge_post_psf_peak)
    max_scale = float(max_scale_factor)
    for name, value in (
        ("measurement_peak", measurement_peak),
        ("raw_mge_pre_psf_peak", raw_pre),
        ("raw_mge_post_psf_peak", raw_post),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive, got {value}")
    if not np.isfinite(max_scale) or max_scale < 1.0:
        raise ValueError(
            f"max_scale_factor must be finite and >= 1, got {max_scale_factor}"
        )

    required_scale = max(1.0, measurement_peak / raw_post)
    applied_scale = min(required_scale, max_scale)
    reference = raw_pre * applied_scale
    return {
        "policy": AMPLITUDE_REFERENCE_POLICY,
        "measurement_peak": measurement_peak,
        "raw_mge_pre_psf_peak": raw_pre,
        "raw_mge_post_psf_peak": raw_post,
        "raw_requested_scale": float(measurement_peak / raw_post),
        "required_scale": float(required_scale),
        "applied_scale": float(applied_scale),
        "max_scale_factor": max_scale,
        "scale_clipped": bool(required_scale > max_scale),
        "amplitude_reference": float(reference),
    }

def compact_lens_light_mge_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Strip image-sized diagnostic arrays from a fitted MGE result."""

    required = {
        "success",
        "amplitude_peak",
        "axis_ratio",
        "angle_degrees",
        "coefficients",
        "chi2",
        "chi2_per_pixel",
        "n_fit_pixels",
        "reference_center_yx",
        "center_yx",
        "fit_radius_pixels",
        "sigmas_pixels",
    }
    missing = sorted(required - set(result))
    if missing:
        raise ValueError(f"MGE result is missing required keys: {missing}")

    compact = {
        key: value
        for key, value in result.items()
        if key
        not in {
            "measurement",
            "intrinsic_model",
            "convolved_model",
            "normalized_residual",
            "fit_mask",
        }
    }
    compact["coefficients"] = np.asarray(compact["coefficients"], dtype=np.float64).copy()
    compact["sigmas_pixels"] = np.asarray(compact["sigmas_pixels"], dtype=np.float64).copy()
    compact["reference_center_yx"] = tuple(float(v) for v in compact["reference_center_yx"])
    compact["center_yx"] = tuple(float(v) for v in compact["center_yx"])
    return compact


def materialize_lens_light_mge_diagnostic(
    *,
    measurement: Any,
    noise_sigma: Any,
    psf_kernel: Any,
    valid_mask: Optional[Any],
    compact_result: Dict[str, Any],
    fit_mask_override: Optional[Any] = None,
) -> Dict[str, Any]:
    """Rebuild diagnostic images from a cached compact MGE solution."""

    image = _require_2d_finite_array(measurement, name="measurement")
    sigma = _require_2d_finite_array(noise_sigma, name="noise_sigma")
    if image.shape != sigma.shape:
        raise ValueError(
            f"measurement shape {image.shape} does not match noise_sigma shape {sigma.shape}"
        )
    psf = _normalize_psf(psf_kernel)
    model_center_yx = tuple(float(v) for v in compact_result["center_yx"])
    reference_center_yx = tuple(float(v) for v in compact_result["reference_center_yx"])
    valid = None if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    sigmas_pixels = np.asarray(compact_result["sigmas_pixels"], dtype=np.float64)
    if fit_mask_override is None:
        fit_mask = _central_fit_mask(
            image.shape,
            reference_center_yx,
            sigma,
            valid,
            fit_radius_pixels=float(compact_result["fit_radius_pixels"]),
            num_gaussians=int(len(sigmas_pixels)),
        )
    else:
        fit_mask = np.asarray(fit_mask_override, dtype=bool)
        if fit_mask.shape != image.shape:
            raise ValueError(
                f"fit_mask_override shape {fit_mask.shape} does not match measurement shape {image.shape}"
            )
        fit_mask &= np.isfinite(sigma) & (sigma > 0.0)
        if valid is not None:
            fit_mask &= valid
    intrinsic_basis, convolved_basis = _build_basis(
        shape=image.shape,
        center_yx=model_center_yx,
        psf_kernel=psf,
        axis_ratio=float(compact_result["axis_ratio"]),
        angle_degrees=float(compact_result["angle_degrees"]),
        sigmas_pixels=sigmas_pixels,
    )
    coefficients = np.asarray(compact_result["coefficients"], dtype=np.float64)
    if coefficients.shape != (len(sigmas_pixels),):
        raise ValueError(
            "Cached MGE coefficient shape does not match the cached basis: "
            f"{coefficients.shape} vs {(len(sigmas_pixels),)}"
        )
    intrinsic_model = np.tensordot(coefficients, intrinsic_basis, axes=(0, 0))
    convolved_model = np.tensordot(coefficients, convolved_basis, axes=(0, 0))
    normalized_residual = np.full_like(image, np.nan, dtype=np.float64)
    normalized_residual[fit_mask] = (
        image[fit_mask] - convolved_model[fit_mask]
    ) / sigma[fit_mask]

    diagnostic = dict(compact_result)
    diagnostic.update(
        {
            "measurement": image.copy(),
            "intrinsic_model": intrinsic_model,
            "convolved_model": convolved_model,
            "normalized_residual": normalized_residual,
            "fit_mask": fit_mask.copy(),
        }
    )
    return diagnostic


def resolve_mge_amplitude_interval(
    *,
    measurement_peak: float,
    mge_peak: float,
    amplitude_reference: Optional[float] = None,
    upper_factor: float,
    measurement_upper_floor_factor: Optional[float],
) -> Dict[str, Any]:
    """Resolve safeguard bounds around the calibrated MGE amplitude reference.

    ``mge_peak`` is the raw intrinsic pre-PSF MGE peak.  When supplied,
    ``amplitude_reference`` is the calibrated scalar actually used by the
    inference.  Bounds are intentionally secondary safeguards for configurations
    that later reopen amplitude fitting; a fixed calibrated reference is never
    forced upward merely because it lies below the measured PSF-space peak.
    """
    measurement_peak = float(measurement_peak)
    mge_peak = float(mge_peak)
    reference_peak = mge_peak if amplitude_reference is None else float(amplitude_reference)
    upper_factor = float(upper_factor)

    if not np.isfinite(measurement_peak) or measurement_peak <= 0.0:
        raise ValueError(f"measurement peak must be finite and positive, got {measurement_peak}")
    if not np.isfinite(mge_peak) or mge_peak <= 0.0:
        raise ValueError(f"MGE amplitude must be finite and positive, got {mge_peak}")
    if not np.isfinite(reference_peak) or reference_peak <= 0.0:
        raise ValueError(
            f"amplitude reference must be finite and positive, got {reference_peak}"
        )
    if upper_factor <= 1.0:
        raise ValueError(f"MGE upper_factor must be greater than 1, got {upper_factor}")

    init_peak = reference_peak
    lower = min(measurement_peak, init_peak)
    mge_upper = upper_factor * init_peak
    measurement_upper_floor = None
    if measurement_upper_floor_factor is not None:
        floor_factor = float(measurement_upper_floor_factor)
        if not np.isfinite(floor_factor) or floor_factor <= 1.0:
            raise ValueError(
                "measurement_upper_floor_factor must be null or greater than 1, "
                f"got {measurement_upper_floor_factor}"
            )
        measurement_upper_floor = floor_factor * measurement_peak

    if measurement_upper_floor is None or mge_upper >= measurement_upper_floor:
        upper = mge_upper
        upper_source = "mge_upper"
    else:
        upper = measurement_upper_floor
        upper_source = "measurement_upper_floor"

    if not lower <= init_peak < upper:
        raise ValueError(
            "Invalid MGE amplitude interval: "
            f"lower={lower:.8g}, init={init_peak:.8g}, upper={upper:.8g}"
        )

    return {
        "lower": float(lower),
        "init": float(init_peak),
        "upper": float(upper),
        "measurement_peak": measurement_peak,
        "mge_peak": mge_peak,
        "amplitude_reference": float(reference_peak),
        "init_clamped_to_measurement_peak": False,
        "lower_source": (
            "measurement_peak" if measurement_peak <= init_peak else "amplitude_reference"
        ),
        "upper_factor": upper_factor,
        "mge_upper": float(mge_upper),
        "measurement_upper_floor_factor": (
            None if measurement_upper_floor_factor is None else float(measurement_upper_floor_factor)
        ),
        "measurement_upper_floor": (
            None if measurement_upper_floor is None else float(measurement_upper_floor)
        ),
        "upper_source": upper_source,
    }


def save_lens_light_amplitude_diagnostic(
    output_path: Any,
    *,
    setup: Dict[str, Any],
    mge_result: Optional[Dict[str, Any]] = None,
) -> str:
    """Save one human-readable setup figure without serializing MGE arrays."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if mge_result is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 3.8))
        axes = [ax]
    else:
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
        measurement = np.asarray(mge_result["measurement"], dtype=np.float64)
        convolved = np.asarray(mge_result["convolved_model"], dtype=np.float64)
        normalized_residual = np.asarray(mge_result["normalized_residual"], dtype=np.float64)
        fit_mask = np.asarray(mge_result["fit_mask"], dtype=bool)
        center_yx = mge_result["center_yx"]
        reference_center_yx = mge_result.get("reference_center_yx", center_yx)

        shared_vmin = float(np.nanmin([np.nanmin(measurement), np.nanmin(convolved)]))
        shared_vmax = float(np.nanmax([np.nanmax(measurement), np.nanmax(convolved)]))
        for ax, image, title in (
            (axes[0], measurement, "Measurement"),
            (axes[1], convolved, "PSF-convolved MGE"),
        ):
            im = imshow_tensor(ax, image, vmin=shared_vmin, vmax=shared_vmax)
            ax.scatter([reference_center_yx[1]], [reference_center_yx[0]], marker="x", s=55, label="reference")
            ax.scatter([center_yx[1]], [center_yx[0]], marker="+", s=65, label="MGE centre")
            ax.contour(fit_mask.astype(float), levels=[0.5], linewidths=0.8)
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.046)

        residual_display = np.where(fit_mask, normalized_residual, np.nan)
        im = imshow_tensor(axes[2], residual_display, vmin=-5.0, vmax=5.0)
        axes[2].set_title("MGE normalized residual")
        fig.colorbar(im, ax=axes[2], fraction=0.046)
        axes = [axes[3]]

    ax = axes[-1]
    lower = float(setup["lower"])
    init = float(setup["init"])
    upper = float(setup["upper"])
    span = max(upper - lower, np.finfo(np.float64).eps)
    ax.hlines(0.0, lower, upper, linewidth=3.0)
    ax.scatter([lower, init, upper], [0.0, 0.0, 0.0], s=[70, 95, 70])
    ax.text(lower, 0.08, "lower", ha="center", va="bottom")
    ax.text(init, -0.08, "init", ha="center", va="top")
    ax.text(upper, 0.08, "upper", ha="center", va="bottom")
    ax.set_xlim(lower - 0.12 * span, upper + 0.12 * span)
    ax.set_ylim(-0.35, 0.35)
    ax.set_yticks([])
    ax.set_xlabel("Lens-light amplitude")
    ax.set_title(f"Amplitude setup: {setup['mode']}")

    lines = [
        f"lower = {lower:.6g} [{setup.get('lower_source', 'configured')}]",
        f"init = {init:.6g} [{setup.get('init_source', 'configured')}]",
        f"upper = {upper:.6g} [{setup.get('upper_source', 'configured')}]",
    ]
    if setup.get("amplitude_init_method") is not None:
        lines.append(f"init method = {setup['amplitude_init_method']}")
    if setup.get("amplitude_reference") is not None:
        lines.extend(
            [
                f"raw MGE pre-PSF peak = {float(setup.get('mge_peak', float('nan'))):.6g}",
                f"amplitude reference = {float(setup['amplitude_reference']):.6g}",
                "reference scale = "
                f"{float(setup.get('amplitude_reference_applied_scale', 1.0)):.4g} "
                f"(required {float(setup.get('amplitude_reference_required_scale', 1.0)):.4g}, "
                f"cap {float(setup.get('amplitude_reference_max_scale', 1.0)):.4g})",
            ]
        )
        if bool(setup.get("amplitude_reference_scale_clipped", False)):
            lines.append("reference scale clipped at configured cap")
    if setup.get("optimizer_status") is not None:
        lines.append(f"optimizer status = {setup['optimizer_status']}")
    if setup.get("fallback_reason"):
        reason = str(setup["fallback_reason"])
        if len(reason) > 180:
            reason = reason[:177] + "..."
        lines.append(f"fallback reason = {reason}")
    if setup.get("mge_peak") is not None:
        lines.extend(
            [
                f"MGE q = {float(setup['mge_axis_ratio']):.4f}",
                f"MGE PA = {float(setup['mge_angle_degrees']):.2f} deg",
                f"MGE chi2/pixel = {float(setup['mge_chi2_per_pixel']):.4g}",
                f"MGE centre shift = {float(setup.get('mge_center_shift_pixels', 0.0)):.3f} px",
                f"MGE basis = {int(setup.get('mge_num_gaussians', 0))} Gaussians, "
                f"sigma {float(setup.get('mge_sigma_min_pixels', float('nan'))):.3g}–"
                f"{float(setup.get('mge_resolved_sigma_max_pixels', float('nan'))):.3g} px",
                f"MGE fit radius = {float(setup.get('mge_fit_radius_pixels', float('nan'))):.3g} px",
                f"MGE upper factor = {float(setup['upper_factor']):.4g}",
                "measurement floor factor = "
                + (
                    "disabled"
                    if setup.get("measurement_upper_floor_factor") is None
                    else f"{float(setup['measurement_upper_floor_factor']):.4g}"
                ),
            ]
        )
    ax.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)
