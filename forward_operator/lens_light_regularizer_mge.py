"""Two-anchor SciPy MGE geometry for lens-light radial regularization.

The regularizer uses a compact inner host-light fit and one arc-excluded outer
annulus fit.  Only q and PA are exported; amplitude fitting remains independent.
Compact results can be persisted beside the source data and are reused only
when the complete fitting metadata matches.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from utils.runtime_profiler import profile_mge_operation

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label

from .mge_cache_integrity import result_sha256, verify_result, validate_result
from .amplitude_config import LensLightMGEConfig
from .lens_light_geometry import image_row_pa_to_mge_pa, mge_pa_to_image_row_pa
from .lens_light_fit_mask import select_foreground_light_fit_mask
from .lens_light_mge import minimum_mge_fit_pixels
from .lens_light_mge import (
    fit_elliptical_lens_light_mge,
    lens_light_mge_cache_contract,
)


PROFILE_CACHE_SCHEMA = "lens-light-regularizer-two-anchor-mge-v5"

# Maintained smooth-host geometry recipe.  These are deliberately conservative:
# the host centre is estimated from a mildly smoothed central light peak, while
# only compact high-significance positive residual components are downweighted
# in the outer geometry refinement.  Broad coherent host structure remains part
# of the smooth-light fit.
CENTER_SEARCH_RADIUS_PIXELS = 16.0
CENTER_SMOOTH_SIGMA_PIXELS = 1.0
OUTER_COMPACT_RESIDUAL_SIGMA = 5.0
OUTER_COMPACT_MIN_PIXELS = 3
OUTER_COMPACT_MAX_EQUIV_RADIUS_PIXELS = 6.0
OUTER_COMPACT_DILATION_PIXELS = 1
OUTER_COMPACT_DOWNWEIGHT = 0.1



def _regularizer_inner_mge_identity(inner_config: LensLightMGEConfig) -> Dict[str, Any]:
    """Serialize only fit-relevant MGE fields for the regularizer cache key.

    Only fit-relevant regularizer geometry fields belong in this identity.
    Post-fit amplitude-reference policy knobs are owned by the amplitude stage
    and must not invalidate regularizer fits.
    """
    return {
        "sigma_grid_policy": lens_light_mge_cache_contract(inner_config)["recipe"]["sigma_grid_policy"],
        "fit_radius_pixels": float(inner_config.fit_radius_pixels),
        "num_gaussians": int(inner_config.num_gaussians),
        "sigma_min_pixels": float(inner_config.sigma_min_pixels),
        "sigma_max_pixels": (
            float(inner_config.resolved_sigma_max_pixels)
        ),
        "center_half_width_pixels": float(inner_config.center_half_width_pixels),
        "axis_ratio_min": float(inner_config.axis_ratio_min),
        "failure_policy": str(inner_config.failure_policy),
        "extended_retry_maxiter": int(inner_config.extended_retry_maxiter),
        "fallback_mode": str(inner_config.fallback_mode),
        "peak_qc_sigma": float(inner_config.peak_qc_sigma),
    }


def regularizer_mge_fit_contract(
    inner_config: LensLightMGEConfig,
    *,
    source_mode: str,
    arc_exclusion_scope: str,
    foreground_mask_policy=None,
    persistent_cache_enabled: bool = True,
) -> Dict[str, Any]:
    """Return the explicit two-anchor regularizer fitting contract.

    This manifest-level contract makes phase-level resume decisions auditable
    and sensitive to the complete current fitting recipe.
    """

    source_mode = str(source_mode).strip().lower()
    if source_mode == "auto":
        source_mode = "host_lens_light"
    contract = {
        "profile_cache_schema": PROFILE_CACHE_SCHEMA,
        "source_mode": source_mode,
        "arc_exclusion_scope": str(arc_exclusion_scope).strip().lower(),
        "inner_mge": _regularizer_inner_mge_identity(inner_config),
        "center_recipe": {
            "search_radius_pixels": float(CENTER_SEARCH_RADIUS_PIXELS),
            "smoothing_sigma_pixels": float(CENTER_SMOOTH_SIGMA_PIXELS),
            "source": "resolved_gt_lens_light_center",
        },
        "reviewed_light_exclusion_policy": "exclude_from_all_anchors",
        "outer_robust_recipe": {
            "residual_sigma": float(OUTER_COMPACT_RESIDUAL_SIGMA),
            "minimum_pixels": int(OUTER_COMPACT_MIN_PIXELS),
            "maximum_equivalent_radius_pixels": float(
                OUTER_COMPACT_MAX_EQUIV_RADIUS_PIXELS
            ),
            "dilation_pixels": int(OUTER_COMPACT_DILATION_PIXELS),
            "downweight": float(OUTER_COMPACT_DOWNWEIGHT),
            "outer_center_policy": "fixed_to_inner_fitted_center",
        },
        "raw_mge_fitter": lens_light_mge_cache_contract(inner_config),
    }
    if foreground_mask_policy is not None:
        contract["foreground_mask_policy"] = dict(foreground_mask_policy)
        contract["center_recipe"]["source"] = "resolved_observation_center"
        contract["measurement_identity"] = "exact_noisy_measurement"
    contract["persistent_cache_enabled"] = bool(persistent_cache_enabled)
    return contract


def array_sha256(value: Any) -> str:
    arr = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(arr.shape).encode("ascii"))
    digest.update(arr.dtype.str.encode("ascii"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def _normalized_metadata(value: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(value, sort_keys=True, separators=(",", ":")))


def central_smoothed_light_peak_yx(
    image: Any,
    *,
    valid_mask: Optional[Any] = None,
    search_center_yx: Optional[Tuple[float, float]] = None,
    radius_pixels: float = CENTER_SEARCH_RADIUS_PIXELS,
    smoothing_sigma_pixels: float = CENTER_SMOOTH_SIGMA_PIXELS,
) -> Tuple[float, float]:
    """Return a deterministic central light-peak centre for smooth-host fitting.

    The search is intentionally local so a bright satellite elsewhere in the
    field cannot become the host centre.  Mild smoothing suppresses single-pixel
    noise without moving a resolved central galaxy by several pixels.
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2 or not np.all(np.isfinite(arr)):
        raise ValueError("central light-peak search requires one finite 2D image")
    h, w = arr.shape
    if search_center_yx is None:
        search_center_yx = ((h - 1.0) / 2.0, (w - 1.0) / 2.0)
    cy0, cx0 = float(search_center_yx[0]), float(search_center_yx[1])
    yy, xx = np.indices(arr.shape, dtype=np.float64)
    mask = np.hypot(yy - cy0, xx - cx0) <= float(radius_pixels)
    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != arr.shape:
            raise ValueError("valid_mask shape does not match central light-peak image")
        mask &= valid
    if not bool(mask.any()):
        raise ValueError("central light-peak search has no valid pixels")
    smooth = gaussian_filter(arr, sigma=max(0.0, float(smoothing_sigma_pixels)))
    selected = np.where(mask, smooth, -np.inf)
    flat = int(np.argmax(selected))
    y, x = np.unravel_index(flat, arr.shape)
    return float(y), float(x)


def _compact_positive_outlier_mask(
    *,
    image: np.ndarray,
    model: np.ndarray,
    noise_sigma: np.ndarray,
    fit_mask: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Identify localized positive residual components for outer-geometry reweighting.

    Only high-significance *compact* connected components are selected.  This
    preserves broad ellipticity/isophotal structure while limiting the leverage
    of luminous satellites or other localized bright residuals on the smooth
    host q/PA estimate.
    """
    residual_sigma = np.full_like(image, -np.inf, dtype=np.float64)
    residual_sigma[fit_mask] = (image[fit_mask] - model[fit_mask]) / noise_sigma[fit_mask]
    seed = fit_mask & (residual_sigma >= float(OUTER_COMPACT_RESIDUAL_SIGMA))
    labels, nlabels = label(seed, structure=np.ones((3, 3), dtype=np.uint8))
    keep = np.zeros_like(seed, dtype=bool)
    n_components = 0
    for idx in range(1, int(nlabels) + 1):
        component = labels == idx
        n_pix = int(component.sum())
        if n_pix < int(OUTER_COMPACT_MIN_PIXELS):
            continue
        equiv_radius = float(np.sqrt(n_pix / np.pi))
        if equiv_radius > float(OUTER_COMPACT_MAX_EQUIV_RADIUS_PIXELS):
            continue
        keep |= component
        n_components += 1
    for _ in range(int(OUTER_COMPACT_DILATION_PIXELS)):
        keep = binary_dilation(keep, structure=np.ones((3, 3), dtype=bool))
    keep &= fit_mask
    return keep, int(n_components)


def profile_fit_metadata(
    *,
    source_kind: str,
    source_image: Any,
    noise_sigma: Any,
    psf_kernel: Any,
    valid_mask: Any,
    arc_exclusion_mask: Any,
    target_union_mask: Any,
    center_yx: Tuple[float, float],
    inner_config: LensLightMGEConfig,
    outer_radius_pixels: float,
    inner_arc_exclusion_mask: Any = None,
    protected_core_mask: Any = None,
    inner_admission_mode: str = "off",
    outer_admission_mode: str = "off",
    outer_exclude_arcs: bool = True,
    reviewed_light_exclusion_mask: Any = None,
    arc_exclusion_scope: str = "outer_only",
    foreground_mask_policy=None,
    persistent_cache_enabled: bool = True,
) -> Dict[str, Any]:
    return _normalized_metadata(
        {
            "schema": PROFILE_CACHE_SCHEMA,
            "source_kind": str(source_kind),
            "cache_identity_source_sha256": array_sha256(
                source_image
            ),
            "arc_exclusion_scope": str(arc_exclusion_scope),
            **({"inner_admission_mode": inner_admission_mode, "outer_admission_mode": outer_admission_mode,
                "outer_exclude_arcs": outer_exclude_arcs} if protected_core_mask is not None else {}),
            **({"inner_arc_exclusion_sha256": array_sha256(np.asarray(inner_arc_exclusion_mask, dtype=np.uint8))} if inner_arc_exclusion_mask is not None else {}),
            **({"protected_core_sha256": array_sha256(np.asarray(protected_core_mask, dtype=np.uint8))} if protected_core_mask is not None else {}),
            "noise_sigma_sha256": array_sha256(noise_sigma),
            "psf_sha256": array_sha256(psf_kernel),
            "valid_mask_sha256": array_sha256(np.asarray(valid_mask, dtype=np.uint8)),
            "arc_exclusion_mask_sha256": array_sha256(
                np.asarray(arc_exclusion_mask, dtype=np.uint8)
            ),
            "reviewed_light_exclusion_mask_sha256": array_sha256(
                np.zeros_like(np.asarray(valid_mask, dtype=bool), dtype=np.uint8)
                if reviewed_light_exclusion_mask is None
                else np.asarray(reviewed_light_exclusion_mask, dtype=np.uint8)
            ),
            "target_union_mask_sha256": array_sha256(
                np.asarray(target_union_mask, dtype=np.uint8)
            ),
            "center_yx": [float(center_yx[0]), float(center_yx[1])],
            "fit_contract": regularizer_mge_fit_contract(
                inner_config, source_mode=source_kind, arc_exclusion_scope=arc_exclusion_scope,
                foreground_mask_policy=foreground_mask_policy,
                persistent_cache_enabled=persistent_cache_enabled),
            "inner_mge": _regularizer_inner_mge_identity(inner_config),
            "outer_radius_pixels": float(outer_radius_pixels),
            "outer_robust_recipe": {
                "residual_sigma": float(OUTER_COMPACT_RESIDUAL_SIGMA),
                "minimum_pixels": int(OUTER_COMPACT_MIN_PIXELS),
                "maximum_equivalent_radius_pixels": float(OUTER_COMPACT_MAX_EQUIV_RADIUS_PIXELS),
                "dilation_pixels": int(OUTER_COMPACT_DILATION_PIXELS),
                "downweight": float(OUTER_COMPACT_DOWNWEIGHT),
                "outer_center_policy": "fixed_to_inner_fitted_center",
            },
        }
    )


def profile_cache_key(metadata: Dict[str, Any]) -> str:
    payload = json.dumps(
        _normalized_metadata(metadata), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=20).hexdigest()




def cache_entry_path(cache_directory: Optional[Path], cache_key: str) -> Optional[Path]:
    """Return the sharded content-addressed sidecar path for one cache key."""
    if cache_directory is None:
        return None
    key = str(cache_key)
    if len(key) < 2:
        raise ValueError("cache_key must contain at least two characters")
    return Path(cache_directory) / key[:2] / f"{key}.json"

@profile_mge_operation("cache_lookup", "two_anchor")
def load_cached_profile_by_key(cache_directory: Optional[Path], cache_key: str):
    """Load one regularizer-MGE sidecar by its authoritative indexed key.

    This path is used after the current campaign manifest resolves a stable
    logical sample ID to a content-addressed sidecar. The sidecar still
    validates its own schema/key/fit-metadata hash; runtime-regenerated float
    tensors are not required to reproduce the key byte-for-byte merely to find
    the already-precomputed scientific product.
    """

    if cache_directory is None:
        return None
    key = str(cache_key)
    path = cache_entry_path(cache_directory, key)
    assert path is not None
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    if payload.get("schema") != PROFILE_CACHE_SCHEMA:
        raise RuntimeError(f"Unsupported lens-light MGE profile cache schema in {path}")
    if payload.get("cache_key") != key:
        raise RuntimeError(f"Lens-light MGE profile cache key mismatch in {path}")
    fit_metadata = _normalized_metadata(payload.get("fit_metadata", {}))
    if profile_cache_key(fit_metadata) != key:
        raise RuntimeError(f"Lens-light MGE profile cache metadata mismatch in {path}: fit metadata does not reproduce cache key")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise RuntimeError(f"Lens-light MGE profile cache has no result mapping: {path}")
    verify_result(payload, kind="regularizer")
    return result


def load_cached_profile(cache_directory: Optional[Path], metadata: Dict[str, Any]):
    if cache_directory is None:
        return None
    key = profile_cache_key(metadata)
    result = load_cached_profile_by_key(cache_directory, key)
    if result is None:
        return None
    path = cache_entry_path(cache_directory, key)
    assert path is not None
    payload = json.loads(path.read_text())
    if _normalized_metadata(payload.get("fit_metadata", {})) != _normalized_metadata(metadata):
        raise RuntimeError(f"Lens-light MGE profile cache metadata mismatch in {path}")
    return result


def save_cached_profile(
    cache_directory: Optional[Path],
    metadata: Dict[str, Any],
    result: Dict[str, Any],
    *,
    fit_provenance: Optional[Dict[str, Any]] = None,
):
    if cache_directory is None:
        return None
    key = profile_cache_key(metadata)
    path = cache_entry_path(cache_directory, key)
    assert path is not None
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": PROFILE_CACHE_SCHEMA,
        "cache_key": key,
        "fit_metadata": _normalized_metadata(metadata),
        "fit_provenance": _normalized_metadata(fit_provenance or {}),
        "result": _normalized_metadata(result),
    }
    validate_result(payload["result"], kind="regularizer")
    payload["result_sha256"] = result_sha256(payload["result"])
    if path.exists():
        load_cached_profile_by_key(cache_directory, key)
        return path
    tmp = path.parent / (
        f".{key}.{os.getpid()}.{uuid.uuid4().hex}.json.tmp"
    )
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        # Atomic publication keeps concurrent Slurm jobs from observing a
        # partially written sidecar.  Concurrent writers for the same key are
        # scientifically equivalent because the complete metadata is part of
        # the key and the fitter is deterministic.
        try:
            os.link(tmp, path)
        except FileExistsError:
            load_cached_profile_by_key(cache_directory, key)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def _moment_geometry_fallback(
    *,
    image: np.ndarray,
    noise_sigma: np.ndarray,
    center_yx: Tuple[float, float],
    valid_mask: np.ndarray,
    config: LensLightMGEConfig,
    fit_mask_override: Optional[np.ndarray],
    normal_error: BaseException,
    retry_error: Optional[BaseException],
    anchor_name: str,
) -> Dict[str, Any]:
    """Return deterministic intensity-moment geometry after explicit MGE failure.

    This is deliberately a *geometry-only* last resort for the radial
    regularizer.  It is enabled only by ``failure_policy='robust'`` and is
    always announced through a RuntimeWarning and persisted method metadata.
    The scalar lens-light amplitude initializer has its own independent robust
    fallback and is not routed through this helper.
    """
    image = np.asarray(image, dtype=np.float64)
    sigma = np.asarray(noise_sigma, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    if fit_mask_override is None:
        yy, xx = np.indices(image.shape, dtype=np.float64)
        rr = np.hypot(yy - float(center_yx[0]), xx - float(center_yx[1]))
        fit_mask = valid & (rr <= float(config.fit_radius_pixels))
    else:
        fit_mask = np.asarray(fit_mask_override, dtype=bool) & valid
    fit_mask &= np.isfinite(image) & np.isfinite(sigma) & (sigma > 0.0)
    n_fit = int(np.count_nonzero(fit_mask))
    if n_fit < 3:
        raise RuntimeError(
            f"Robust {anchor_name} lens-light geometry fallback has only {n_fit} valid pixels"
        ) from (retry_error or normal_error)

    # Match the maintained elliptical-moments semantics: positive image flux is
    # the shape weight.  If a pathological input has no positive flux, use
    # absolute finite intensity; if that is also empty, retain a circular shape.
    weights = np.where(fit_mask, np.clip(image, 0.0, None), 0.0)
    if not np.isfinite(weights).all() or float(weights.sum()) <= 0.0:
        weights = np.where(fit_mask, np.abs(image), 0.0)
    weight_sum = float(weights.sum())

    reference_cy, reference_cx = float(center_yx[0]), float(center_yx[1])
    if weight_sum > 0.0 and np.isfinite(weight_sum):
        yy, xx = np.indices(image.shape, dtype=np.float64)
        raw_cy = float(np.sum(weights * yy) / weight_sum)
        raw_cx = float(np.sum(weights * xx) / weight_sum)
        half_width = max(0.0, float(config.center_half_width_pixels))
        fitted_cy = float(np.clip(raw_cy, reference_cy - half_width, reference_cy + half_width))
        fitted_cx = float(np.clip(raw_cx, reference_cx - half_width, reference_cx + half_width))

        dx = xx - fitted_cx
        dy = yy - fitted_cy
        cov_xx = float(np.sum(weights * dx * dx) / weight_sum)
        cov_yy = float(np.sum(weights * dy * dy) / weight_sum)
        cov_xy = float(np.sum(weights * dx * dy) / weight_sum)
        delta = float(np.hypot(cov_xx - cov_yy, 2.0 * cov_xy))
        lam_major = max(0.5 * (cov_xx + cov_yy + delta), 1.0e-12)
        lam_minor = max(0.5 * (cov_xx + cov_yy - delta), 0.0)
        q = float(np.sqrt(lam_minor / lam_major))
        q = float(np.clip(q, float(config.axis_ratio_min), 1.0))
        pa_image_row = float(np.degrees(0.5 * np.arctan2(2.0 * cov_xy, cov_xx - cov_yy))) % 180.0
        if q > 0.999:
            pa_image_row = 0.0
    else:
        fitted_cy, fitted_cx = reference_cy, reference_cx
        q = 1.0
        pa_image_row = 0.0

    retry_text = "none" if retry_error is None else str(retry_error)
    warning_text = (
        f"SciPy lens-light MGE {anchor_name} geometry did not produce a robust fit; "
        "using explicit intensity-moment geometry fallback for this sample/anchor. "
        f"normal={normal_error}; extended={retry_text}"
    )
    warnings.warn(warning_text, RuntimeWarning, stacklevel=3)
    amplitude_peak = float(np.max(np.where(fit_mask, image, -np.inf)))
    if not np.isfinite(amplitude_peak):
        amplitude_peak = 0.0
    return {
        "success": True,
        "fit_method": "intensity_moments_fallback",
        "optimizer_status": "failed_fallback",
        "optimizer_success": False,
        "optimizer_message": retry_text,
        "optimizer_maxiter": int(config.extended_retry_maxiter),
        "fallback_reason": f"normal={normal_error}; extended={retry_text}",
        "axis_ratio": q,
        "angle_degrees": image_row_pa_to_mge_pa(pa_image_row),
        "amplitude_peak": amplitude_peak,
        "reference_center_yx": (reference_cy, reference_cx),
        "center_yx": (fitted_cy, fitted_cx),
        "center_shift_pixels": float(np.hypot(fitted_cy - reference_cy, fitted_cx - reference_cx)),
        "chi2_per_pixel": None,
        "n_fit_pixels": n_fit,
    }


@profile_mge_operation("group", "anchor")
def _fit_anchor_with_policy(
    *,
    image: np.ndarray,
    noise_sigma: np.ndarray,
    psf_kernel: np.ndarray,
    center_yx: Tuple[float, float],
    valid_mask: np.ndarray,
    config: LensLightMGEConfig,
    fit_mask_override: Optional[np.ndarray],
    anchor_name: str,
) -> Dict[str, Any]:
    """Fit one MGE anchor, respecting the explicit configured failure policy."""
    kwargs = dict(
        measurement=image,
        noise_sigma=noise_sigma,
        psf_kernel=psf_kernel,
        center_yx=center_yx,
        valid_mask=valid_mask,
        mge_config=config,
    )
    if fit_mask_override is not None:
        kwargs["fit_mask_override"] = fit_mask_override
    normal_failure: Optional[BaseException] = None
    try:
        result = fit_elliptical_lens_light_mge(**kwargs)
        result.setdefault("fit_method", "mge")
        return result
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        if str(config.failure_policy).strip().lower() != "robust":
            raise
        normal_failure = exc

    assert normal_failure is not None
    retry_error: Optional[BaseException] = None
    try:
        result = fit_elliptical_lens_light_mge(
            **kwargs,
            optimizer_maxiter=int(config.extended_retry_maxiter),
        )
        result["fit_method"] = "mge_extended_retry"
        result["initial_mge_failure"] = str(normal_failure)
        warnings.warn(
            f"Lens-light regularizer {anchor_name} MGE used extended retry after: {normal_failure}",
            RuntimeWarning,
            stacklevel=3,
        )
        return result
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        retry_error = exc

    fallback_mode = str(config.fallback_mode).strip().lower()
    # ``measurement_peak`` is meaningful for the scalar amplitude initializer,
    # but a two-anchor radial regularizer needs q and PA.  Under the same robust
    # policy, use the repository's established intensity-moment shape concept as
    # the explicit geometry analogue rather than aborting the whole batch.
    if fallback_mode not in {"measurement_peak", "intensity_moments", "moments"}:
        raise RuntimeError(
            f"Unsupported robust lens-light regularizer MGE fallback mode {config.fallback_mode!r}"
        ) from retry_error
    return _moment_geometry_fallback(
        image=image,
        noise_sigma=noise_sigma,
        center_yx=center_yx,
        valid_mask=valid_mask,
        config=config,
        fit_mask_override=fit_mask_override,
        normal_error=normal_failure,
        retry_error=retry_error,
        anchor_name=anchor_name,
    )


def _optional_float(value: Any) -> Optional[float]:
    return None if value is None else float(value)


def _compact_anchor_result(result: Dict[str, Any], *, fit_radius_pixels: float) -> Dict[str, Any]:
    compact = {
        "q": float(result["axis_ratio"]),
        "pa_regularizer_deg": mge_pa_to_image_row_pa(result["angle_degrees"]),
        "amplitude_peak": float(result["amplitude_peak"]),
        "reference_center_yx": [float(v) for v in result["reference_center_yx"]],
        "fitted_center_yx": [float(v) for v in result["center_yx"]],
        "center_shift_pixels": float(result["center_shift_pixels"]),
        "chi2_per_pixel": _optional_float(result.get("chi2_per_pixel")),
        "n_fit_pixels": int(result["n_fit_pixels"]),
        "fit_radius_pixels": float(fit_radius_pixels),
        "fit_method": str(result.get("fit_method", "mge")),
        "optimizer_status": str(result.get("optimizer_status", "converged")),
    }
    if result.get("coefficients") is not None:
        compact["coefficients"] = [float(v) for v in np.asarray(result["coefficients"]).reshape(-1)]
    if result.get("sigmas_pixels") is not None:
        compact["sigmas_pixels"] = [float(v) for v in np.asarray(result["sigmas_pixels"]).reshape(-1)]
    compact["axis_ratio"] = float(result["axis_ratio"])
    compact["angle_degrees"] = float(result["angle_degrees"])
    for key in (
        "initial_mge_failure",
        "fallback_reason",
        "robust_refit_applied",
        "robust_outlier_components",
        "robust_downweighted_pixels",
        "outer_center_policy",
    ):
        if result.get(key) is not None:
            value = result[key]
            if isinstance(value, (bool, int, float)):
                compact[key] = value
            else:
                compact[key] = str(value)
    return compact


@profile_mge_operation("group", "two_anchor")
def fit_two_anchor_profile(
    *,
    source_image: Any,
    noise_sigma: Any,
    psf_kernel: Any,
    center_yx: Tuple[float, float],
    valid_mask: Any,
    arc_exclusion_mask: Any,
    inner_arc_exclusion_mask: Any = None,
    protected_core_mask: Any = None,
    inner_admission_mode: str = "off",
    outer_admission_mode: str = "off",
    outer_exclude_arcs: bool = True,
    reviewed_light_exclusion_mask: Any = None,
    outer_radius_pixels: float,
    inner_config: LensLightMGEConfig,
    arc_exclusion_scope: str = "outer_only",
) -> Dict[str, Any]:
    image = np.asarray(source_image, dtype=np.float64)
    sigma = np.asarray(noise_sigma, dtype=np.float64)
    valid = np.asarray(valid_mask, dtype=bool)
    arc = np.asarray(arc_exclusion_mask, dtype=bool)
    reviewed_light = (
        np.zeros_like(valid, dtype=bool)
        if reviewed_light_exclusion_mask is None
        else np.asarray(reviewed_light_exclusion_mask, dtype=bool)
    )
    if (
        image.ndim != 2
        or sigma.shape != image.shape
        or valid.shape != image.shape
        or arc.shape != image.shape
        or reviewed_light.shape != image.shape
    ):
        raise ValueError("Two-anchor MGE inputs must share one 2D image shape")

    inner_radius = float(inner_config.fit_radius_pixels)
    outer_radius = float(outer_radius_pixels)
    if not outer_radius > inner_radius:
        raise ValueError(
            "Two-anchor MGE outer radius must exceed the inner fit radius: "
            f"inner={inner_radius}, outer={outer_radius}"
        )

    scope = str(arc_exclusion_scope or "outer_only").strip().lower()
    if scope not in {"outer_only", "all_anchors"}:
        raise ValueError(
            "arc_exclusion_scope must be 'outer_only' or 'all_anchors', "
            f"got {arc_exclusion_scope!r}"
        )
    valid = valid & np.isfinite(image) & np.isfinite(sigma) & (sigma > 0)
    yy, xx = np.indices(image.shape, dtype=np.float64)
    inner_rr = np.hypot(yy - float(center_yx[0]), xx - float(center_yx[1]))
    inner_arc = arc if scope == "all_anchors" else None
    if inner_arc_exclusion_mask is not None:
        inner_arc = inner_arc_exclusion_mask
    inner_fit_mask, inner_support = select_foreground_light_fit_mask(
        valid, aperture_mask=inner_rr <= inner_radius, arc_exclusion_mask=inner_arc,
        reviewed_light_exclusion_mask=reviewed_light, protected_core_mask=protected_core_mask,
        admission_mode=inner_admission_mode, minimum_support=minimum_mge_fit_pixels(inner_config.num_gaussians),
        protected_core_center_yx=center_yx,
    )
    inner = _fit_anchor_with_policy(
        image=image,
        noise_sigma=sigma,
        psf_kernel=np.asarray(psf_kernel, dtype=np.float64),
        center_yx=center_yx,
        valid_mask=valid,
        config=inner_config,
        fit_mask_override=inner_fit_mask,
        anchor_name="inner",
    )

    # The outer anchor estimates only the *shape* of the smooth host.  Its centre
    # is inherited from the inner light fit so a luminous satellite cannot drag
    # the whole radial coordinate system away from the main galaxy.
    outer_center_yx = tuple(float(v) for v in inner["center_yx"])
    rr = np.hypot(yy - outer_center_yx[0], xx - outer_center_yx[1])
    outer_fit_mask, outer_support = select_foreground_light_fit_mask(
        valid, aperture_mask=(rr >= inner_radius) & (rr <= outer_radius),
        arc_exclusion_mask=arc if outer_exclude_arcs else None,
        reviewed_light_exclusion_mask=reviewed_light, protected_core_mask=protected_core_mask,
        admission_mode=outer_admission_mode, minimum_support=minimum_mge_fit_pixels(inner_config.num_gaussians),
        protected_core_center_yx=center_yx,
    )
    outer_config = LensLightMGEConfig(
        fit_radius_pixels=outer_radius,
        num_gaussians=int(inner_config.num_gaussians),
        sigma_min_pixels=float(inner_config.sigma_min_pixels),
        sigma_max_pixels=None,
        center_half_width_pixels=0.0,
        axis_ratio_min=float(inner_config.axis_ratio_min),
        failure_policy=str(inner_config.failure_policy),
        extended_retry_maxiter=int(inner_config.extended_retry_maxiter),
        fallback_mode=str(inner_config.fallback_mode),
        peak_qc_sigma=float(inner_config.peak_qc_sigma),
    )
    outer = _fit_anchor_with_policy(
        image=image,
        noise_sigma=sigma,
        psf_kernel=np.asarray(psf_kernel, dtype=np.float64),
        center_yx=outer_center_yx,
        valid_mask=valid,
        config=outer_config,
        fit_mask_override=outer_fit_mask,
        anchor_name="outer",
    )

    # One deterministic robust-refinement pass: downweight only compact,
    # high-significance *positive* residual components.  Broad host asymmetry or
    # isophotal twist is intentionally retained in the geometry fit.
    robust_mask = np.zeros_like(outer_fit_mask, dtype=bool)
    robust_components = 0
    robust_refit_applied = False
    if outer.get("convolved_model") is not None and str(outer.get("fit_method", "mge")) != "intensity_moments_fallback":
        robust_mask, robust_components = _compact_positive_outlier_mask(
            image=image,
            model=np.asarray(outer["convolved_model"], dtype=np.float64),
            noise_sigma=sigma,
            fit_mask=outer_fit_mask,
        )
        if bool(robust_mask.any()):
            fit_weight = np.ones_like(image, dtype=np.float64)
            fit_weight[robust_mask] = float(OUTER_COMPACT_DOWNWEIGHT)
            try:
                refined = fit_elliptical_lens_light_mge(
                    measurement=image,
                    noise_sigma=sigma,
                    psf_kernel=np.asarray(psf_kernel, dtype=np.float64),
                    center_yx=outer_center_yx,
                    valid_mask=valid,
                    mge_config=outer_config,
                    fit_mask_override=outer_fit_mask,
                    fit_weight_override=fit_weight,
                )
                refined["fit_method"] = "mge_compact_outlier_reweighted"
                outer = refined
                robust_refit_applied = True
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                warnings.warn(
                    "Lens-light regularizer outer robust reweighting failed; "
                    f"keeping the initial fixed-centre outer fit: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
    outer["robust_refit_applied"] = bool(robust_refit_applied)
    outer["robust_outlier_components"] = int(robust_components)
    outer["robust_downweighted_pixels"] = int(np.count_nonzero(robust_mask))
    outer["outer_center_policy"] = "fixed_to_inner_fitted_center"

    return {
        "radii_pixels": [inner_radius, outer_radius],
        "axis_ratios": [float(inner["axis_ratio"]), float(outer["axis_ratio"])],
        "position_angles_deg": [
            mge_pa_to_image_row_pa(inner["angle_degrees"]),
            mge_pa_to_image_row_pa(outer["angle_degrees"]),
        ],
        "fit_support": {
            "inner_fit_pixels": int(inner_fit_mask.sum()),
            "inner_admission": inner_support, "outer_admission": outer_support,
            "shape_hw": list(image.shape),
            "inner_indices": np.flatnonzero(inner_fit_mask).tolist(),
            "outer_indices": np.flatnonzero(outer_fit_mask).tolist(),
            "outer_fit_pixels": int(outer_fit_mask.sum()),
            "admitted_core_arc_pixels": inner_support["admitted_core_arc_pixels"],
            "inner_fit_mask_sha256": array_sha256(inner_fit_mask.astype(np.uint8)),
            "outer_fit_mask_sha256": array_sha256(outer_fit_mask.astype(np.uint8)),
        },
        "inner": _compact_anchor_result(inner, fit_radius_pixels=inner_radius),
        "outer": _compact_anchor_result(outer, fit_radius_pixels=outer_radius),
    }
