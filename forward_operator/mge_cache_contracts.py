"""Shared manifest-level contracts for precomputed lens-light MGE products."""
from __future__ import annotations

from typing import Any, Dict, Tuple

from .amplitude_config import LensLightMGEConfig
from .lens_light_mge import (
    AMPLITUDE_MGE_CACHE_SCHEMA,
    lens_light_amplitude_reference_contract,
    amplitude_mge_fit_contract,
)
from .lens_light_regularizer_mge import (
    PROFILE_CACHE_SCHEMA,
    regularizer_mge_fit_contract,
)


def build_operator_mge_phase_contracts(operator: Any) -> Tuple[Dict[str, Dict], str]:
    """Return the manifest-level fit contracts for one configured operator.

    The returned contracts deliberately describe only scientific fit semantics.
    Execution provenance, worker count, batch size, and the cheap post-fit scalar
    amplitude-reference cap do not change the raw sidecar identity.
    """

    amplitude_mge = getattr(getattr(operator, "lens_light_amplitude", None), "mge", None)
    if amplitude_mge is None:
        raise RuntimeError("MGE cache contracts require a configured lens-light MGE recipe")

    policy = getattr(operator, "foreground_mask_policy", None)
    amplitude_fit_contract = amplitude_mge_fit_contract(amplitude_mge, foreground_mask_policy=policy)

    amplitude_contract = {
        "fit_contract": amplitude_fit_contract,
        "reference_contract": lens_light_amplitude_reference_contract(amplitude_mge),
    }
    source_mode = str(operator.lens_light_regularizer_mge_source_mode).strip().lower()
    effective_source_mode = "host_lens_light" if source_mode == "auto" else source_mode

    regs = operator._lens_light_mge_profile_regularizers()
    if not regs:
        pointwise = [r for r in operator.regularizers.get("image_plane", [])
                     if getattr(r.get("func"), "mode", None) == "pointwise_mge"]
        if pointwise:
            # A pixelwise full-reference consumer has no two-anchor fit or
            # regularizer sidecar. Full-reference identity is campaign-owned.
            return {"amplitude": amplitude_contract}, effective_source_mode
        raise RuntimeError("MGE cache contracts require elliptical_mge_profile regularizers")
    first = regs[0]["func"]
    profile_signature = (
        float(first.ellipse_mge_profile_inner_radius_pixels),
        int(first.ellipse_mge_profile_num_gaussians),
        float(first.ellipse_mge_profile_sigma_min_pixels),
        first.ellipse_mge_profile_sigma_max_pixels,
        float(first.ellipse_mge_profile_center_half_width_pixels),
        float(first.ellipse_mge_profile_axis_ratio_min),
    )
    for reg in regs[1:]:
        func = reg["func"]
        other = (
            float(func.ellipse_mge_profile_inner_radius_pixels),
            int(func.ellipse_mge_profile_num_gaussians),
            float(func.ellipse_mge_profile_sigma_min_pixels),
            func.ellipse_mge_profile_sigma_max_pixels,
            float(func.ellipse_mge_profile_center_half_width_pixels),
            float(func.ellipse_mge_profile_axis_ratio_min),
        )
        if other != profile_signature:
            raise ValueError("clump/hole elliptical_mge_profile configurations must match")

    regularizer_inner = LensLightMGEConfig(
        fit_radius_pixels=profile_signature[0],
        num_gaussians=profile_signature[1],
        sigma_min_pixels=profile_signature[2],
        sigma_max_pixels=profile_signature[3],
        center_half_width_pixels=profile_signature[4],
        axis_ratio_min=profile_signature[5],
        failure_policy=str(getattr(amplitude_mge, "failure_policy", "error")),
        extended_retry_maxiter=int(getattr(amplitude_mge, "extended_retry_maxiter", 180)),
        fallback_mode=str(getattr(amplitude_mge, "fallback_mode", "measurement_peak")),
    )
    regularizer_fit_contract = regularizer_mge_fit_contract(
        regularizer_inner,
        source_mode=effective_source_mode,
        arc_exclusion_scope=operator.lens_light_regularizer_mge_arc_exclusion_scope,
        foreground_mask_policy=policy, persistent_cache_enabled=first.ellipse_mge_profile_cache,
    )

    return (
        {
            "regularizer": {"fit_contract": regularizer_fit_contract},
            "amplitude": amplitude_contract,
        },
        effective_source_mode,
    )
