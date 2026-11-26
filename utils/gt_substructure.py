"""Deterministic ground-truth substructure injection before measurement rendering.

This module operates only on physical ground-truth fields.  It does not modify
training data, priors, samplers, or forward-operator internals.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple
import hashlib
import json
import warnings

import numpy as np
import torch
from scipy.integrate import quad, trapezoid
from scipy.optimize import brentq
from forward_operator.lensed_source_masks import (
    LensedSourceMaskBuilder,
    LensedSourceMaskReference,
)
from utils.lensing_geometry import DEFAULT_H0_KM_S_MPC, DEFAULT_OMEGA_M
from utils.physical_lensing import (
    PhysicalLensingGeometry,
    critical_surface_density_msun_kpc2,
    kpc_per_arcsec,
    nfw_reference_m200c_parameters,
)

from utils.substructure_position_scoring import (
    local_response_snr_map,
    masked_response_snr,
    percentile_targets,
    sample_map_bilinear,
    score_summary,
    select_diverse_percentile_candidates,
    source_only_local_snr_map,
)
from utils.lensing_quantities import einstein_radius_auto_center_yx, einstein_radius_hard


_SUPERSAMPLING = 8


@dataclass
class GTSubstructureComponentResult:
    name: str
    center_xy_arcsec: Tuple[float, float]
    delta_convergence: Optional[torch.Tensor]
    delta_lens_light_physical: Optional[torch.Tensor]
    metadata: Dict[str, Any]


@dataclass
class GTSubstructureResult:
    convergence_host: torch.Tensor
    lens_light_host_physical: Optional[torch.Tensor]
    convergence: torch.Tensor
    lens_light_physical: Optional[torch.Tensor]
    delta_convergence: torch.Tensor
    delta_lens_light_physical: Optional[torch.Tensor]
    components: List[GTSubstructureComponentResult]
    metadata: Dict[str, Any]


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def substructure_enabled(config: Any) -> bool:
    return bool(_cfg_get(config, "enabled", False))


def _require_finite_positive(value: Any, name: str) -> float:
    if value is None:
        raise ValueError(f"{name} is required and must be positive and finite.")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be positive and finite, got {value!r}."
        ) from exc
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}.")
    return result




def _resolve_physical_lensing_geometry(operator, *, z_lens: float, z_source: float):
    """Resolve one cosmology/reference-source contract for physical injection.

    Multi-source operators own the reference convergence normalization.  A
    physical subhalo added to that shared kappa field must therefore be
    normalized with the same lens redshift, reference source redshift, and
    cosmology.  Ordinary single-source operators use the repository default
    cosmology.
    """
    source_geometry = getattr(operator, "source_plane_geometry", None)
    if source_geometry is not None and bool(getattr(source_geometry, "enabled", False)):
        expected_lens = float(source_geometry.lens_redshift)
        if source_geometry.reference_source_redshift is None:
            expected_source = float(
                source_geometry.source_redshifts[int(source_geometry.reference_plane)]
            )
        else:
            expected_source = float(source_geometry.reference_source_redshift)
        if not np.isclose(float(z_lens), expected_lens, rtol=0.0, atol=1.0e-10):
            raise ValueError(
                "substructure.physical_z_lens must match the active source-plane "
                f"lens_redshift={expected_lens:g}, got {float(z_lens):g}."
            )
        if not np.isclose(float(z_source), expected_source, rtol=0.0, atol=1.0e-10):
            raise ValueError(
                "substructure.physical_z_source must match the source-plane reference "
                "redshift used to normalize the shared convergence field; "
                f"expected {expected_source:g}, got {float(z_source):g}."
            )
        geometry = PhysicalLensingGeometry(
            z_lens=float(z_lens),
            z_source=float(z_source),
            h0=float(source_geometry.h0),
            omega_m=float(source_geometry.omega_m),
        )
        return geometry, "operator_source_plane_reference"

    geometry = PhysicalLensingGeometry(
        z_lens=float(z_lens),
        z_source=float(z_source),
        h0=DEFAULT_H0_KM_S_MPC,
        omega_m=DEFAULT_OMEGA_M,
    )
    return geometry, "repository_default"

def map_xy_arcsec(shape_hw: Sequence[int], fov_arcsec: float):
    h, w = map(int, shape_hw)
    if h != w:
        raise ValueError(f"Substructure injection currently requires square maps, got {(h, w)}.")
    scale = float(fov_arcsec) / float(w - 1)
    x = (np.arange(w, dtype=np.float64) - (w - 1) / 2.0) * scale
    y = (np.arange(h, dtype=np.float64) - (h - 1) / 2.0) * scale
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return xx, yy, scale


def pixel_yx_to_xy_arcsec(center_yx, shape_hw, fov_arcsec):
    h, w = map(int, shape_hw)
    scale = float(fov_arcsec) / float(w - 1)
    y, x = map(float, center_yx)
    return (
        (x - (w - 1) / 2.0) * scale,
        (y - (h - 1) / 2.0) * scale,
    )


def xy_arcsec_to_pixel_yx(center_xy_arcsec, shape_hw, fov_arcsec):
    h, w = map(int, shape_hw)
    scale = float(fov_arcsec) / float(w - 1)
    x, y = map(float, center_xy_arcsec)
    return (
        y / scale + (h - 1) / 2.0,
        x / scale + (w - 1) / 2.0,
    )


def build_einstein_radius_comparison_metadata(
    *,
    convergence_host: torch.Tensor,
    convergence_injected: torch.Tensor,
    pixel_scale_arcsec: float,
    host_center_yx_kappa,
) -> Dict[str, Any]:
    """Build fixed-host-centre and secondary auto-centred ER diagnostics.

    ``convergence_host`` and ``convergence_injected`` must be represented on
    the same grid.  The fixed host centre is the primary comparison reference;
    auto-centred values are retained only as secondary diagnostics.
    """

    def _to_bhw(value, name):
        tensor = torch.as_tensor(value)
        if tensor.ndim == 4:
            if int(tensor.shape[1]) != 1:
                raise ValueError(f"{name} must have one convergence channel")
            tensor = tensor[:, 0]
        if tensor.ndim != 3:
            raise ValueError(f"{name} must have shape [B,H,W] or [B,1,H,W]")
        return tensor

    host = _to_bhw(convergence_host, "convergence_host")
    injected = _to_bhw(convergence_injected, "convergence_injected")
    if tuple(host.shape) != tuple(injected.shape):
        raise ValueError(
            "Host and injected convergence shapes differ: %s vs %s"
            % (tuple(host.shape), tuple(injected.shape))
        )
    center = torch.as_tensor(
        host_center_yx_kappa,
        device=host.device,
        dtype=host.dtype,
    )
    if center.ndim == 1 and int(center.numel()) == 2:
        center = center.reshape(1, 2)
    if center.ndim != 2 or int(center.shape[1]) != 2:
        raise ValueError("host_center_yx_kappa must have shape [2] or [B,2]")
    if int(center.shape[0]) == 1 and int(host.shape[0]) > 1:
        center = center.expand(int(host.shape[0]), 2)
    if int(center.shape[0]) != int(host.shape[0]):
        raise ValueError("host_center_yx_kappa batch size does not match convergence")
    center = center.contiguous()

    host_auto_center = einstein_radius_auto_center_yx(host)
    injected_auto_center = einstein_radius_auto_center_yx(injected)
    host_fixed_er = einstein_radius_hard(
        host,
        float(pixel_scale_arcsec),
        center_yx=center,
    )
    injected_fixed_er = einstein_radius_hard(
        injected,
        float(pixel_scale_arcsec),
        center_yx=center,
    )
    host_auto_er = einstein_radius_hard(
        host,
        float(pixel_scale_arcsec),
        center_yx=host_auto_center,
    )
    injected_auto_er = einstein_radius_hard(
        injected,
        float(pixel_scale_arcsec),
        center_yx=injected_auto_center,
    )
    delta_fixed_er = injected_fixed_er - host_fixed_er
    fractional_delta = []
    for host_value, delta_value in zip(
        host_fixed_er.detach().cpu().tolist(),
        delta_fixed_er.detach().cpu().tolist(),
    ):
        fractional_delta.append(
            None
            if abs(float(host_value)) <= 1.0e-12
            else float(delta_value) / float(host_value)
        )

    return {
        "einstein_radius_primary_center_policy": "fixed_pre_injection_host_center",
        "host_center_yx_kappa": [
            [float(value) for value in row]
            for row in center.detach().cpu().tolist()
        ],
        "host_auto_center_yx_kappa": [
            [float(value) for value in row]
            for row in host_auto_center.detach().cpu().tolist()
        ],
        "injected_auto_center_yx_kappa": [
            [float(value) for value in row]
            for row in injected_auto_center.detach().cpu().tolist()
        ],
        "host_einstein_radius_fixed_host_center_arcsec": [
            float(value) for value in host_fixed_er.detach().cpu().tolist()
        ],
        "injected_einstein_radius_fixed_host_center_arcsec": [
            float(value) for value in injected_fixed_er.detach().cpu().tolist()
        ],
        "delta_einstein_radius_fixed_host_center_arcsec": [
            float(value) for value in delta_fixed_er.detach().cpu().tolist()
        ],
        "fractional_delta_einstein_radius_fixed_host_center": fractional_delta,
        "host_einstein_radius_auto_center_arcsec": [
            float(value) for value in host_auto_er.detach().cpu().tolist()
        ],
        "injected_einstein_radius_auto_center_arcsec": [
            float(value) for value in injected_auto_er.detach().cpu().tolist()
        ],
    }


def _supersampled_pixel_average(shape_hw, fov_arcsec, evaluator, *, supersampling_per_axis=_SUPERSAMPLING):
    h, w = map(int, shape_hw)
    supersampling = int(supersampling_per_axis)
    if supersampling < 1:
        raise ValueError("supersampling_per_axis must be an integer >= 1")
    base_x, base_y, pixel_scale = map_xy_arcsec(shape_hw, fov_arcsec)
    offsets = ((np.arange(supersampling, dtype=np.float64) + 0.5) / supersampling - 0.5) * pixel_scale
    result = np.zeros((h, w), dtype=np.float64)
    for oy in offsets:
        for ox in offsets:
            result += evaluator(base_x + ox, base_y + oy)
    return result / float(supersampling**2)


@lru_cache(maxsize=128)
def _truncated_nfw_radial_table(
    scale_radius_kpc: float,
    truncation_radius_kpc: float,
    max_radius_kpc: float,
    truncation_order: int = 2,
    radial_points: int = 1024,
    los_nodes: int = 256,
):
    rs = _require_finite_positive(scale_radius_kpc, "scale_radius_kpc")
    rt = _require_finite_positive(truncation_radius_kpc, "truncation_radius_kpc")
    max_radius = _require_finite_positive(max_radius_kpc, "max_radius_kpc")
    order = int(truncation_order)
    if rt <= rs:
        raise ValueError("truncation_radius_kpc must exceed scale_radius_kpc.")
    if order not in (1, 2):
        raise ValueError("truncation_order must be exactly 1 or 2.")

    min_radius = max(rs * 1.0e-5, 1.0e-8)
    radii = np.geomspace(min_radius, max(max_radius, min_radius * 10.0), int(radial_points))
    x = np.maximum(radii / rs, 1.0e-8)
    tau = rt / rs
    nodes, weights = np.polynomial.legendre.leggauss(int(los_nodes))
    t = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    u = t / (1.0 - t)
    jacobian = 1.0 / (1.0 - t) ** 2
    spherical_radius = np.sqrt(x[:, None] ** 2 + u[None, :] ** 2)
    nfw = 1.0 / (spherical_radius * (1.0 + spherical_radius) ** 2)
    truncation = (tau**2 / (tau**2 + spherical_radius**2)) ** order
    projected = 2.0 * rs * np.sum(nfw * truncation * (w * jacobian)[None, :], axis=1)
    if not np.all(np.isfinite(projected)) or np.any(projected <= 0.0):
        raise ValueError("Invalid smoothly truncated-NFW projected radial table.")
    return radii, projected


def _projected_mass_from_radial_surface_density(radii_kpc, sigma_msun_kpc2, radius_kpc):
    radius = _require_finite_positive(radius_kpc, "mass.report_aperture_radius_kpc")
    radii = np.asarray(radii_kpc, dtype=np.float64)
    sigma = np.asarray(sigma_msun_kpc2, dtype=np.float64)
    if radius > float(radii[-1]):
        raise ValueError(
            f"Projected-mass reporting radius {radius:g} kpc exceeds radial table maximum "
            f"{float(radii[-1]):g} kpc."
        )
    keep = radii < radius
    r = np.concatenate(([0.0], radii[keep], [radius]))
    sigma_edge = float(np.interp(radius, radii, sigma))
    s = np.concatenate(([float(sigma[0])], sigma[keep], [sigma_edge]))
    return float(trapezoid(2.0 * np.pi * r * s, r))


@lru_cache(maxsize=32)
def _truncated_nfw_dimensionless_mass_integral(tau: float, truncation_order: int) -> float:
    tau_value = _require_finite_positive(tau, "mass.tau")
    order = int(truncation_order)
    if order not in (1, 2):
        raise ValueError("mass.truncation_order must be exactly 1 or 2.")

    def integrand(x):
        return x / (1.0 + x) ** 2 * (tau_value**2 / (tau_value**2 + x**2)) ** order

    value, error = quad(integrand, 0.0, np.inf, epsabs=0.0, epsrel=1.0e-10, limit=256)
    if not np.isfinite(value) or value <= 0.0 or not np.isfinite(error):
        raise ValueError("Invalid smoothly truncated-NFW three-dimensional mass integral.")
    return float(value)


def render_truncated_nfw_m200c_component(
    *,
    shape_hw,
    fov_arcsec,
    center_xy_arcsec,
    z_lens,
    z_source,
    h0,
    omega_m,
    reference_m200_msun,
    c200,
    tau,
    truncation_order,
    report_aperture_radius_kpc,
    supersampling_per_axis=_SUPERSAMPLING,
):
    m200 = _require_finite_positive(reference_m200_msun, "mass.reference_m200_msun")
    c200 = _require_finite_positive(c200, "mass.c200")
    tau = _require_finite_positive(tau, "mass.tau")
    order = int(truncation_order)
    if order not in (1, 2):
        raise ValueError("mass.truncation_order must be exactly 1 or 2.")
    report_radius = _require_finite_positive(
        report_aperture_radius_kpc,
        "mass.report_aperture_radius_kpc",
    )

    params = nfw_reference_m200c_parameters(
        m200c_msun=m200, c200=c200, z_lens=z_lens, h0=h0, omega_m=omega_m
    )
    rs = float(params["scale_radius_kpc"])
    rt = tau * rs
    kpc_per_as = kpc_per_arcsec(z_lens, h0=h0, omega_m=omega_m)
    xx_as, yy_as, pixel_scale_as = map_xy_arcsec(shape_hw, fov_arcsec)
    max_radius_kpc = max(
        float(np.max(np.hypot(
            (xx_as - center_xy_arcsec[0]) * kpc_per_as,
            (yy_as - center_xy_arcsec[1]) * kpc_per_as,
        ))),
        report_radius * 1.05,
    )
    radial_grid, projected_shape = _truncated_nfw_radial_table(
        rs, rt, max_radius_kpc, order
    )
    sigma_grid = projected_shape * float(params["rho_s_msun_kpc3"])
    sigma_crit = critical_surface_density_msun_kpc2(
        z_lens, z_source, h0=h0, omega_m=omega_m
    )

    cx, cy = map(float, center_xy_arcsec)
    def evaluator(x_as, y_as):
        rr_kpc = np.hypot((x_as - cx) * kpc_per_as, (y_as - cy) * kpc_per_as)
        rr_kpc = np.clip(rr_kpc, radial_grid[0], radial_grid[-1])
        return np.interp(rr_kpc, radial_grid, sigma_grid) / sigma_crit

    delta_kappa = np.clip(
        _supersampled_pixel_average(
            shape_hw, fov_arcsec, evaluator, supersampling_per_axis=supersampling_per_axis
        ),
        0.0,
        None,
    )
    projected_mass = _projected_mass_from_radial_surface_density(
        radial_grid, sigma_grid, report_radius
    )
    total_truncated_3d_mass = (
        4.0
        * np.pi
        * float(params["rho_s_msun_kpc3"])
        * rs**3
        * _truncated_nfw_dimensionless_mass_integral(tau, order)
    )
    pixel_area_kpc2 = (pixel_scale_as * kpc_per_as) ** 2
    rendered_projected_mass = sigma_crit * pixel_area_kpc2 * float(delta_kappa.sum())
    return delta_kappa.astype(np.float32), {
        "profile": "truncated_nfw_m200",
        "profile_mass_semantics": "reference_untruncated_nfw_m200c",
        **params,
        "h0_km_s_mpc": float(h0),
        "omega_m": float(omega_m),
        "truncation_radius_kpc": float(rt),
        "tau": float(tau),
        "truncation_order": int(order),
        "report_aperture_radius_kpc": float(report_radius),
        "projected_mass_within_report_aperture_msun": float(projected_mass),
        "total_truncated_3d_mass_msun": float(total_truncated_3d_mass),
        "rendered_projected_mass_on_grid_msun": float(rendered_projected_mass),
        "sigma_crit_msun_kpc2": float(sigma_crit),
        "kpc_per_arcsec": float(kpc_per_as),
        "pixel_scale_arcsec": float(pixel_scale_as),
        "pixel_size_kpc": float(pixel_scale_as * kpc_per_as),
        "supersampling_per_axis": int(supersampling_per_axis),
        "supersampling_subpixels_per_pixel": int(supersampling_per_axis**2),
        "peak_delta_kappa": float(delta_kappa.max()),
        "center_yx_pixel": tuple(
            float(v) for v in xy_arcsec_to_pixel_yx(center_xy_arcsec, shape_hw, fov_arcsec)
        ),
    }


def _measure_local_host_background(
    *,
    host_convergence,
    center_xy_arcsec,
    shape_hw,
    fov_arcsec,
    background_config,
):
    statistic = str(_cfg_get(background_config, "statistic", "median")).strip().lower()
    if statistic != "median":
        raise ValueError("mass.normalization.background.statistic must be exactly 'median'.")
    inner = _require_finite_positive(
        _cfg_get(background_config, "inner_radius_pixels", None),
        "mass.normalization.background.inner_radius_pixels",
    )
    outer = _require_finite_positive(
        _cfg_get(background_config, "outer_radius_pixels", None),
        "mass.normalization.background.outer_radius_pixels",
    )
    if outer <= inner:
        raise ValueError("The local-background outer radius must exceed its inner radius.")
    minimum_pixels = int(_cfg_get(background_config, "minimum_pixels", 20))
    if minimum_pixels < 1:
        raise ValueError("mass.normalization.background.minimum_pixels must be positive.")

    host = torch.as_tensor(host_convergence).detach().cpu().numpy().astype(np.float64, copy=False)
    if tuple(host.shape) != tuple(map(int, shape_hw)):
        raise ValueError(
            f"Host convergence shape {host.shape} does not match the mass grid {tuple(shape_hw)}."
        )
    center_y, center_x = xy_arcsec_to_pixel_yx(center_xy_arcsec, shape_hw, fov_arcsec)
    yy, xx = np.indices(host.shape, dtype=np.float64)
    radius = np.hypot(yy - center_y, xx - center_x)
    annulus = (radius >= inner) & (radius <= outer) & np.isfinite(host)
    count = int(annulus.sum())
    if count < minimum_pixels:
        raise ValueError(
            "Local host-background annulus contains "
            f"{count} finite pixels, fewer than the required {minimum_pixels}."
        )
    values = host[annulus]
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if not np.isfinite(median) or median <= 0.0:
        raise ValueError(
            "Local host-background median must be positive and finite for peak-contrast "
            f"normalization, got {median}."
        )
    pixel_scale_arcsec = float(fov_arcsec) / float(int(shape_hw[1]) - 1)
    return {
        "statistic": statistic,
        "value": median,
        "median_absolute_deviation": mad,
        "finite_pixel_count": count,
        "radius_unit": "native_kappa_pixels",
        "inner_radius_pixels": float(inner),
        "outer_radius_pixels": float(outer),
        "pixel_scale_arcsec": pixel_scale_arcsec,
        "inner_radius_arcsec": float(inner) * pixel_scale_arcsec,
        "outer_radius_arcsec": float(outer) * pixel_scale_arcsec,
        "center_yx_pixel": [float(center_y), float(center_x)],
    }


def _build_m200_truncated_nfw_component(
    *,
    shape_hw,
    fov_arcsec,
    center_xy_arcsec,
    z_lens,
    z_source,
    h0,
    omega_m,
    mass_config,
    host_convergence,
):
    tau = _require_finite_positive(_cfg_get(mass_config, "tau", None), "mass.tau")
    order = int(_cfg_get(mass_config, "truncation_order", None))
    if order not in (1, 2):
        raise ValueError("mass.truncation_order must be exactly 1 or 2.")
    report_radius = _require_finite_positive(
        _cfg_get(mass_config, "report_aperture_radius_kpc", 1.0),
        "mass.report_aperture_radius_kpc",
    )
    normalization_config = _cfg_get(mass_config, "normalization", None)
    if normalization_config is None:
        delta_kappa, metadata = render_truncated_nfw_m200c_component(
            shape_hw=shape_hw,
            fov_arcsec=fov_arcsec,
            center_xy_arcsec=center_xy_arcsec,
            z_lens=z_lens,
            z_source=z_source,
            h0=h0,
            omega_m=omega_m,
            reference_m200_msun=_cfg_get(mass_config, "reference_m200_msun", None),
            c200=_cfg_get(mass_config, "c200", None),
            tau=tau,
            truncation_order=order,
            report_aperture_radius_kpc=report_radius,
        )
        metadata["normalization"] = {"mode": "fixed_physical_parameters"}
        return delta_kappa, metadata

    mode = str(_cfg_get(normalization_config, "mode", "")).strip().lower()
    if mode != "local_delta_kappa_peak_contrast":
        raise ValueError(
            "mass.normalization.mode must be exactly 'local_delta_kappa_peak_contrast'."
        )
    if host_convergence is None:
        raise ValueError("Peak-contrast normalization requires the per-sample host convergence.")
    target_ratio = _require_finite_positive(
        _cfg_get(normalization_config, "target_ratio", None),
        "mass.normalization.target_ratio",
    )
    solve_parameter = str(_cfg_get(normalization_config, "solve_parameter", "")).strip()
    if solve_parameter not in ("reference_m200_msun", "c200"):
        raise ValueError(
            "mass.normalization.solve_parameter must be 'reference_m200_msun' or 'c200'."
        )
    solve_bounds = _cfg_get(normalization_config, "solve_bounds", None)
    if solve_bounds is None or len(solve_bounds) != 2:
        raise ValueError("mass.normalization.solve_bounds must contain exactly [lower, upper].")
    lower = _require_finite_positive(solve_bounds[0], "mass.normalization.solve_bounds[0]")
    upper = _require_finite_positive(solve_bounds[1], "mass.normalization.solve_bounds[1]")
    if upper <= lower:
        raise ValueError("mass.normalization.solve_bounds upper value must exceed lower value.")
    relative_tolerance = _require_finite_positive(
        _cfg_get(normalization_config, "relative_tolerance", 1.0e-3),
        "mass.normalization.relative_tolerance",
    )

    fixed_m200 = _cfg_get(mass_config, "reference_m200_msun", None)
    fixed_c200 = _cfg_get(mass_config, "c200", None)
    if solve_parameter == "reference_m200_msun":
        if fixed_m200 is not None:
            raise ValueError(
                "mass.reference_m200_msun must be null/absent when normalization solves it."
            )
        fixed_c200 = _require_finite_positive(fixed_c200, "mass.c200")
    else:
        if fixed_c200 is not None:
            raise ValueError("mass.c200 must be null/absent when normalization solves it.")
        fixed_m200 = _require_finite_positive(fixed_m200, "mass.reference_m200_msun")

    background = _measure_local_host_background(
        host_convergence=host_convergence,
        center_xy_arcsec=center_xy_arcsec,
        shape_hw=shape_hw,
        fov_arcsec=fov_arcsec,
        background_config=_cfg_get(normalization_config, "background", None),
    )
    target_peak = target_ratio * float(background["value"])
    evaluations = {}

    def render_for_parameter(parameter):
        key = float(parameter)
        if key not in evaluations:
            evaluations[key] = render_truncated_nfw_m200c_component(
                shape_hw=shape_hw,
                fov_arcsec=fov_arcsec,
                center_xy_arcsec=center_xy_arcsec,
                z_lens=z_lens,
                z_source=z_source,
                h0=h0,
                omega_m=omega_m,
                reference_m200_msun=key if solve_parameter == "reference_m200_msun" else fixed_m200,
                c200=key if solve_parameter == "c200" else fixed_c200,
                tau=tau,
                truncation_order=order,
                report_aperture_radius_kpc=report_radius,
            )
        return evaluations[key]

    def objective(log10_parameter):
        parameter = 10.0 ** float(log10_parameter)
        _, candidate_metadata = render_for_parameter(parameter)
        return np.log(float(candidate_metadata["peak_delta_kappa"])) - np.log(target_peak)

    log_lower = float(np.log10(lower))
    log_upper = float(np.log10(upper))
    residual_lower = float(objective(log_lower))
    residual_upper = float(objective(log_upper))
    solver_bracket = [log_lower, log_upper]
    bracket_scan_points = 0
    root_selection = "endpoint_bracket"

    if solve_parameter == "c200":
        # The production observable is the supersampled, pixel-averaged peak
        # convergence.  At fixed M200 it is not guaranteed to be monotonic in
        # c200 once rs/rt become comparable to or smaller than a pixel.  A
        # same-sign pair of endpoint residuals therefore does not prove that
        # no root exists inside the requested interval.  Scan in log-space and
        # deliberately select the first (lowest-c200) sign-changing bracket.
        bracket_scan_points = 33
        root_selection = "lowest_c200_root"
        scan_logs = np.linspace(log_lower, log_upper, bracket_scan_points)
        scan_residuals = []
        sign_change_index = None
        exact_index = None
        for index, scan_log in enumerate(scan_logs):
            residual = float(objective(scan_log))
            scan_residuals.append(residual)
            if residual == 0.0:
                exact_index = index
                break
            if index > 0 and scan_residuals[index - 1] * residual < 0.0:
                sign_change_index = index - 1
                break

        if exact_index is not None:
            resolved_parameter = 10.0 ** float(scan_logs[exact_index])
            solver_bracket = [float(scan_logs[exact_index]), float(scan_logs[exact_index])]
            iterations = 0
            converged = True
        elif sign_change_index is None:
            scan_residuals = np.asarray(scan_residuals, dtype=float)
            max_index = int(np.argmax(scan_residuals))
            max_log_parameter = float(scan_logs[max_index])
            max_parameter = 10.0 ** max_log_parameter
            max_achieved_ratio = float(target_ratio * np.exp(scan_residuals[max_index]))
            raise ValueError(
                "Peak-contrast target has no sampled c200 root within "
                "mass.normalization.solve_bounds: "
                f"target ratio={target_ratio:.6g}, target peak={target_peak:.6g}, "
                f"bounds=[{lower:.6g},{upper:.6g}], scan_points={bracket_scan_points}, "
                f"maximum sampled achievable ratio={max_achieved_ratio:.6g} "
                f"at c200={max_parameter:.6g}, lower residual={residual_lower:.6g}, "
                f"upper residual={residual_upper:.6g}. No clamping is performed."
            )
        else:
            bracket_lower = float(scan_logs[sign_change_index])
            bracket_upper = float(scan_logs[sign_change_index + 1])
            solver_bracket = [bracket_lower, bracket_upper]
            root, solver_result = brentq(
                objective,
                bracket_lower,
                bracket_upper,
                xtol=1.0e-10,
                rtol=1.0e-10,
                full_output=True,
                disp=True,
            )
            resolved_parameter = 10.0 ** float(root)
            iterations = int(solver_result.iterations)
            converged = bool(solver_result.converged)
    elif residual_lower == 0.0:
        resolved_parameter = lower
        iterations = 0
        converged = True
    elif residual_upper == 0.0:
        resolved_parameter = upper
        iterations = 0
        converged = True
    elif residual_lower * residual_upper > 0.0:
        raise ValueError(
            "Peak-contrast target is not bracketed by mass.normalization.solve_bounds: "
            f"target peak={target_peak:.6g}, lower residual={residual_lower:.6g}, "
            f"upper residual={residual_upper:.6g}. No clamping is performed."
        )
    else:
        root, solver_result = brentq(
            objective,
            log_lower,
            log_upper,
            xtol=1.0e-10,
            rtol=1.0e-10,
            full_output=True,
            disp=True,
        )
        resolved_parameter = 10.0 ** float(root)
        iterations = int(solver_result.iterations)
        converged = bool(solver_result.converged)

    delta_kappa, metadata = render_for_parameter(resolved_parameter)
    achieved_ratio = float(metadata["peak_delta_kappa"]) / float(background["value"])
    relative_error = abs(achieved_ratio - target_ratio) / target_ratio
    if not converged or relative_error > relative_tolerance:
        raise ValueError(
            "Peak-contrast normalization did not meet its tolerance: "
            f"target={target_ratio:.6g}, achieved={achieved_ratio:.6g}, "
            f"relative_error={relative_error:.6g}, tolerance={relative_tolerance:.6g}."
        )
    peak_y, peak_x = np.unravel_index(int(np.argmax(delta_kappa)), delta_kappa.shape)
    host_np = torch.as_tensor(host_convergence).detach().cpu().numpy()
    metadata["normalization"] = {
        "mode": mode,
        "target_ratio": float(target_ratio),
        "achieved_ratio": float(achieved_ratio),
        "relative_error": float(relative_error),
        "relative_tolerance": float(relative_tolerance),
        "target_peak_delta_kappa": float(target_peak),
        "solve_parameter": solve_parameter,
        "solve_bounds": [float(lower), float(upper)],
        "resolved_parameter": float(resolved_parameter),
        "solver_iterations": int(iterations),
        "solver_function_evaluations": int(len(evaluations)),
        "solver_root_selection": root_selection,
        "solver_bracket_log10": [float(value) for value in solver_bracket],
        "solver_bracket_scan_points": int(bracket_scan_points),
        "local_host_background": background,
        "peak_yx_pixel": [int(peak_y), int(peak_x)],
        "host_convergence_at_injected_peak": float(host_np[peak_y, peak_x]),
    }
    return delta_kappa, metadata


def _mass_profile_evaluator(mass_config, center_xy_kpc, max_radius_kpc):
    profile = str(_cfg_get(mass_config, "profile", "")).strip().lower()
    cx, cy = map(float, center_xy_kpc)

    def radius(x_kpc, y_kpc):
        return np.hypot(x_kpc - cx, y_kpc - cy)

    if profile == "gaussian":
        sigma = _require_finite_positive(_cfg_get(mass_config, "sigma_kpc", None), "mass.sigma_kpc")
        return lambda x, y: np.exp(-0.5 * (radius(x, y) / sigma) ** 2)

    if profile == "pseudo_jaffe":
        core = float(_cfg_get(mass_config, "core_radius_kpc", None))
        trunc = _require_finite_positive(
            _cfg_get(mass_config, "truncation_radius_kpc", None),
            "mass.truncation_radius_kpc",
        )
        if not np.isfinite(core) or not (0.0 <= core < trunc):
            raise ValueError("Require 0 <= mass.core_radius_kpc < mass.truncation_radius_kpc.")
        return lambda x, y: (
            1.0 / np.sqrt(radius(x, y) ** 2 + core**2)
            - 1.0 / np.sqrt(radius(x, y) ** 2 + trunc**2)
        )

    if profile == "truncated_nfw":
        rs = _require_finite_positive(_cfg_get(mass_config, "scale_radius_kpc", None), "mass.scale_radius_kpc")
        rt = _require_finite_positive(
            _cfg_get(mass_config, "truncation_radius_kpc", None),
            "mass.truncation_radius_kpc",
        )
        radial_grid, surface_grid = _truncated_nfw_radial_table(rs, rt, float(max_radius_kpc), 2)

        def evaluator(x, y):
            r = np.clip(radius(x, y), radial_grid[0], radial_grid[-1])
            return np.interp(r, radial_grid, surface_grid)

        return evaluator

    raise ValueError(
        "mass.profile must be one of gaussian, truncated_nfw, or pseudo_jaffe; "
        f"got {profile!r}."
    )


def _build_mass_component(
    *,
    shape_hw,
    fov_arcsec,
    center_xy_arcsec,
    z_lens,
    z_source,
    h0,
    omega_m,
    mass_config,
    host_convergence=None,
):
    profile = str(_cfg_get(mass_config, "profile", "")).strip().lower()
    if profile == "truncated_nfw_m200":
        return _build_m200_truncated_nfw_component(
            shape_hw=shape_hw,
            fov_arcsec=fov_arcsec,
            center_xy_arcsec=center_xy_arcsec,
            z_lens=z_lens,
            z_source=z_source,
            h0=h0,
            omega_m=omega_m,
            mass_config=mass_config,
            host_convergence=host_convergence,
        )

    aperture_mass = _require_finite_positive(
        _cfg_get(mass_config, "aperture_mass_msun", None),
        "mass.aperture_mass_msun",
    )
    aperture_radius = _require_finite_positive(
        _cfg_get(mass_config, "aperture_radius_kpc", None),
        "mass.aperture_radius_kpc",
    )
    kpc_per_as = kpc_per_arcsec(z_lens, h0=h0, omega_m=omega_m)
    center_xy_kpc = tuple(float(v) * kpc_per_as for v in center_xy_arcsec)
    xx_as, yy_as, pixel_scale_as = map_xy_arcsec(shape_hw, fov_arcsec)
    max_radius_kpc = float(np.max(np.hypot(
        (xx_as - center_xy_arcsec[0]) * kpc_per_as,
        (yy_as - center_xy_arcsec[1]) * kpc_per_as,
    )))
    evaluator_kpc = _mass_profile_evaluator(mass_config, center_xy_kpc, max_radius_kpc)
    raw = _supersampled_pixel_average(
        shape_hw,
        fov_arcsec,
        lambda x_as, y_as: evaluator_kpc(x_as * kpc_per_as, y_as * kpc_per_as),
    )
    raw = np.clip(raw, 0.0, None)
    rr_kpc = np.hypot(
        (xx_as - center_xy_arcsec[0]) * kpc_per_as,
        (yy_as - center_xy_arcsec[1]) * kpc_per_as,
    )
    aperture = rr_kpc <= aperture_radius
    if not bool(aperture.any()):
        raise ValueError("The requested mass aperture contains no convergence pixels.")
    sigma_crit = critical_surface_density_msun_kpc2(
        z_lens, z_source, h0=h0, omega_m=omega_m
    )
    pixel_area_kpc2 = (pixel_scale_as * kpc_per_as) ** 2
    raw_mass = sigma_crit * pixel_area_kpc2 * float(raw[aperture].sum())
    if not np.isfinite(raw_mass) or raw_mass <= 0.0:
        raise ValueError(f"Invalid unnormalized aperture mass: {raw_mass}.")
    delta_kappa = raw * (aperture_mass / raw_mass)
    resolved_mass = sigma_crit * pixel_area_kpc2 * float(delta_kappa[aperture].sum())
    return delta_kappa.astype(np.float32), {
        "profile": str(_cfg_get(mass_config, "profile", "")).strip().lower(),
        "target_aperture_mass_msun": aperture_mass,
        "resolved_aperture_mass_msun": resolved_mass,
        "aperture_radius_kpc": aperture_radius,
        "peak_delta_kappa": float(delta_kappa.max()),
        "center_yx_pixel": tuple(float(v) for v in xy_arcsec_to_pixel_yx(center_xy_arcsec, shape_hw, fov_arcsec)),
    }


def _sersic_bn(n: float) -> float:
    n = _require_finite_positive(n, "light.sersic_index")
    return 2.0 * n - 1.0 / 3.0 + 4.0 / (405.0 * n) + 46.0 / (25515.0 * n**2)


def _build_unit_light_component(*, shape_hw, fov_arcsec, center_xy_arcsec, z_lens, h0, omega_m, light_config):
    re_kpc = _require_finite_positive(
        _cfg_get(light_config, "effective_radius_kpc", None),
        "light.effective_radius_kpc",
    )
    n = _require_finite_positive(_cfg_get(light_config, "sersic_index", None), "light.sersic_index")
    q = float(_cfg_get(light_config, "axis_ratio", 1.0))
    if not np.isfinite(q) or not (0.0 < q <= 1.0):
        raise ValueError(f"light.axis_ratio must be in (0,1], got {q}.")
    angle = float(_cfg_get(light_config, "angle_degrees", 0.0))
    kpc_per_as = kpc_per_arcsec(z_lens, h0=h0, omega_m=omega_m)
    cx, cy = map(float, center_xy_arcsec)
    phi = np.deg2rad(angle)
    bn = _sersic_bn(n)

    def evaluator(x_as, y_as):
        dx = (x_as - cx) * kpc_per_as
        dy = (y_as - cy) * kpc_per_as
        xp = np.cos(phi) * dx + np.sin(phi) * dy
        yp = -np.sin(phi) * dx + np.cos(phi) * dy
        r = np.sqrt(q * xp**2 + yp**2 / q)
        exponent = -bn * ((np.maximum(r, 0.0) / re_kpc) ** (1.0 / n) - 1.0)
        return np.exp(np.clip(exponent, -700.0, 80.0))

    unit = np.clip(_supersampled_pixel_average(shape_hw, fov_arcsec, evaluator), 0.0, None)
    total = float(unit.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Invalid unit Sersic light profile.")
    unit /= total
    return unit.astype(np.float32), {
        "profile": "sersic",
        "effective_radius_kpc": re_kpc,
        "sersic_index": n,
        "axis_ratio": q,
        "angle_degrees": angle,
        "center_yx_pixel": tuple(float(v) for v in xy_arcsec_to_pixel_yx(center_xy_arcsec, shape_hw, fov_arcsec)),
    }


def _measurement_snr(delta_y: torch.Tensor, sigma, eval_mask=None) -> torch.Tensor:
    sigma_t = torch.as_tensor(sigma, device=delta_y.device, dtype=delta_y.dtype)
    if sigma_t.numel() == 1:
        sigma_t = torch.full_like(delta_y, float(sigma_t.reshape(-1)[0]))
    else:
        sigma_t = torch.broadcast_to(sigma_t, delta_y.shape)
    valid = torch.isfinite(delta_y) & torch.isfinite(sigma_t) & (sigma_t > 0)
    if eval_mask is not None:
        valid &= torch.broadcast_to(torch.as_tensor(eval_mask, device=delta_y.device) > 0, delta_y.shape)
    normalized = torch.where(valid, delta_y / sigma_t, torch.zeros_like(delta_y))
    return torch.sqrt(torch.sum(normalized.flatten(1) ** 2, dim=1))


def _render_total(operator, source, convergence, lens_light):
    with torch.no_grad():
        if lens_light is None:
            return operator.forward(
                source,
                convergence,
                gt_input=True,
                mock_gt_already_scaled=True,
            )
        return operator.forward_with_lens_light(
            source,
            convergence,
            lens_light,
            gt_input=True,
            mock_gt_already_scaled=True,
        )


def _resolve_center_yx_image(operator, sigma, explicit_center_yx):
    """Resolve one image-grid host centre per sample as ``[B,2]`` rows.

    Explicit centres may be a single ``(y,x)`` pair or one pair per batch
    item.  Observation/replay callers therefore retain their shared explicit
    centre, while heterogeneous mock batches can supply independently resolved
    pre-injection host centres.
    """

    ref = torch.as_tensor(sigma, device=operator.device)
    if ref.ndim != 4:
        raise ValueError("sigma must be NCHW when resolving substructure host centers.")
    batch_size = int(ref.shape[0])
    height, width = map(int, ref.shape[-2:])

    if explicit_center_yx is not None:
        center = torch.as_tensor(
            explicit_center_yx,
            device=ref.device,
            dtype=ref.dtype,
        )
        if center.ndim == 1 and int(center.numel()) == 2:
            center = center.reshape(1, 2)
        if center.ndim != 2 or int(center.shape[1]) != 2:
            raise ValueError(
                "center_yx_image must have shape [2], [1,2], or [B,2]; "
                f"got {tuple(center.shape)}."
            )
        if int(center.shape[0]) == 1 and batch_size > 1:
            center = center.expand(batch_size, 2)
        if int(center.shape[0]) != batch_size:
            raise ValueError(
                "center_yx_image batch size does not match sigma: "
                f"{int(center.shape[0])} vs {batch_size}."
            )
    elif hasattr(operator, "_observation_center_yx") and getattr(operator, "observation_center", None) is not None:
        center = torch.as_tensor(
            operator._observation_center_yx(ref),
            device=ref.device,
            dtype=ref.dtype,
        )
        if center.ndim == 1 and int(center.numel()) == 2:
            center = center.reshape(1, 2).expand(batch_size, 2)
        if center.ndim != 2 or tuple(center.shape) != (batch_size, 2):
            raise ValueError(
                "operator observation center must resolve to one [y,x] pair per batch item; "
                f"got {tuple(center.shape)}."
            )
    else:
        center = torch.tensor(
            [(height - 1) / 2.0, (width - 1) / 2.0],
            device=ref.device,
            dtype=ref.dtype,
        ).reshape(1, 2).expand(batch_size, 2)

    if not bool(torch.isfinite(center).all()):
        raise ValueError("Substructure host centers must be finite.")
    if bool(
        ((center[:, 0] < 0.0) | (center[:, 0] > height - 1) |
         (center[:, 1] < 0.0) | (center[:, 1] > width - 1)).any()
    ):
        raise ValueError(
            "Substructure host centers must lie inside the measurement image; "
            f"got {center.detach().cpu().tolist()} for shape {(height, width)}."
        )
    return center.detach().cpu().numpy().astype(np.float64, copy=False)


def _resolve_central_radius_pixels(operator, config) -> float:
    explicit = _cfg_get(config, "central_radius_pixels", None)
    if explicit is not None:
        return _require_finite_positive(explicit, "substructure.central_radius_pixels")
    value = getattr(operator, "source_mask_pixel_radius", None)
    if value is None:
        raise ValueError(
            "Could not resolve the central distance limit from task.operator.source_mask_pixel_radius. "
            "Set substructure.central_radius_pixels explicitly."
        )
    return _require_finite_positive(value, "task.operator.source_mask_pixel_radius")


def _position_seed(base_seed: int, policy: str, names: Sequence[str]) -> int:
    payload = json.dumps(
        {"base_seed": int(base_seed), "policy": str(policy), "names": list(names)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


def _position_seed_for_sample(
    base_seed: int,
    policy: str,
    names: Sequence[str],
    sample_seed_id: int,
) -> int:
    payload = json.dumps(
        {
            "base_seed": int(base_seed),
            "policy": str(policy),
            "names": list(names),
            "sample_seed_id": int(sample_seed_id),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


def _parse_ranked_position_spec(position, name: str):
    rmin = float(_cfg_get(position, "radius_min_er", None))
    rmax = float(_cfg_get(position, "radius_max_er", None))
    if not np.isfinite(rmin) or not np.isfinite(rmax) or not (0.0 <= rmin < rmax):
        raise ValueError(
            f"{name}.position requires 0 <= radius_min_er < radius_max_er; "
            f"got {rmin}, {rmax}."
        )
    ranking = _cfg_get(position, "ranking", None)
    if ranking is None:
        raise ValueError(f"{name}.position.ranking is required for ranked_annulus.")
    score_mode = str(_cfg_get(ranking, "score_mode", "")).strip().lower()
    allowed_scores = {"source_only_local_snr", "subhalo_ring_response_snr"}
    if score_mode not in allowed_scores:
        raise ValueError(
            f"{name}.position.ranking.score_mode must be one of {sorted(allowed_scores)}, "
            f"got {score_mode!r}."
        )
    percentile_min = float(_cfg_get(ranking, "percentile_min", None))
    percentile_max = float(_cfg_get(ranking, "percentile_max", None))
    if (
        not np.isfinite(percentile_min)
        or not np.isfinite(percentile_max)
        or not (0.0 <= percentile_min < percentile_max <= 100.0)
    ):
        raise ValueError(
            f"{name}.position.ranking percentiles must satisfy "
            "0 <= percentile_min < percentile_max <= 100."
        )
    candidate_grid = _cfg_get(ranking, "candidate_grid", None)
    candidate_mode = str(_cfg_get(candidate_grid, "mode", "kappa_pixel_centers")).strip().lower()
    if candidate_mode != "kappa_pixel_centers":
        raise ValueError(
            f"{name}.position.ranking.candidate_grid.mode must be 'kappa_pixel_centers'."
        )
    spacing = int(_cfg_get(candidate_grid, "spacing_pixels", 1))
    if spacing < 1:
        raise ValueError(f"{name}.position.ranking.candidate_grid.spacing_pixels must be >= 1.")

    assignment = _cfg_get(ranking, "assignment", None)
    windows = _cfg_get(assignment, "percentile_window_schedule", [1.0, 2.5, 5.0, 10.0, 20.0])
    windows = [float(value) for value in windows]
    if not windows or any((not np.isfinite(value) or value < 0.0) for value in windows):
        raise ValueError(
            f"{name}.position.ranking.assignment.percentile_window_schedule must contain "
            "finite non-negative values."
        )
    if windows != sorted(windows):
        raise ValueError(
            f"{name}.position.ranking.assignment.percentile_window_schedule must be sorted."
        )
    cross_batch_min = float(_cfg_get(assignment, "cross_batch_min_separation_pixels", 6.0))
    if not np.isfinite(cross_batch_min) or cross_batch_min < 0.0:
        raise ValueError(
            f"{name}.position.ranking.assignment.cross_batch_min_separation_pixels "
            "must be finite and non-negative."
        )
    spatial_selection = str(_cfg_get(assignment, "spatial_selection", "farthest_point")).strip().lower()
    if spatial_selection != "farthest_point":
        raise ValueError(
            f"{name}.position.ranking.assignment.spatial_selection must be 'farthest_point'."
        )

    parsed = {
        "mode": "ranked_annulus",
        "radius_min_er": rmin,
        "radius_max_er": rmax,
        "legacy_interface": False,
        "ranking": {
            "score_mode": score_mode,
            "percentile_min": percentile_min,
            "percentile_max": percentile_max,
            "candidate_grid": {
                "mode": candidate_mode,
                "spacing_pixels": spacing,
            },
            "assignment": {
                "percentile_window_schedule": windows,
                "cross_batch_min_separation_pixels": cross_batch_min,
                "spatial_selection": spatial_selection,
            },
        },
    }
    if score_mode == "source_only_local_snr":
        local = _cfg_get(ranking, "local_aperture", None)
        radius_pixels = float(_cfg_get(local, "radius_pixels", None))
        if not np.isfinite(radius_pixels) or radius_pixels <= 0.0:
            raise ValueError(
                f"{name}.position.ranking.local_aperture.radius_pixels must be positive and finite."
            )
        parsed["ranking"]["local_aperture"] = {"radius_pixels": radius_pixels}
    else:
        support = _cfg_get(ranking, "response_support", None)
        support_mode = str(_cfg_get(support, "mode", "pre_injection_source_ring")).strip().lower()
        if support_mode != "pre_injection_source_ring":
            raise ValueError(
                f"{name}.position.ranking.response_support.mode must be "
                "'pre_injection_source_ring'."
            )
        probe = _cfg_get(ranking, "probe", None)
        if probe is None:
            raise ValueError(f"{name}.position.ranking.probe is required for ring-response scoring.")
        probe_profile = str(_cfg_get(probe, "profile", "truncated_nfw_m200")).strip().lower()
        if probe_profile != "truncated_nfw_m200":
            raise ValueError(
                f"{name}.position.ranking.probe.profile must be 'truncated_nfw_m200'."
            )
        peak = _require_finite_positive(
            _cfg_get(probe, "peak_delta_kappa", None),
            f"{name}.position.ranking.probe.peak_delta_kappa",
        )
        reference_m200 = _require_finite_positive(
            _cfg_get(probe, "reference_m200_msun", None),
            f"{name}.position.ranking.probe.reference_m200_msun",
        )
        c200 = _require_finite_positive(
            _cfg_get(probe, "c200", None),
            f"{name}.position.ranking.probe.c200",
        )
        tau = _require_finite_positive(
            _cfg_get(probe, "tau", None),
            f"{name}.position.ranking.probe.tau",
        )
        order = int(_cfg_get(probe, "truncation_order", 1))
        if order not in (1, 2):
            raise ValueError(f"{name}.position.ranking.probe.truncation_order must be 1 or 2.")
        chunk_size = int(_cfg_get(probe, "chunk_size", 32))
        if chunk_size < 1:
            raise ValueError(f"{name}.position.ranking.probe.chunk_size must be >= 1.")
        parsed["ranking"]["response_support"] = {"mode": support_mode}
        parsed["ranking"]["probe"] = {
            "profile": probe_profile,
            "peak_delta_kappa": peak,
            "reference_m200_msun": reference_m200,
            "c200": c200,
            "tau": tau,
            "truncation_order": order,
            "chunk_size": chunk_size,
        }
    return parsed


def _subhalo_position_spec(item, name: str):
    position = _cfg_get(item, "position", None)
    legacy_offset = _cfg_get(item, "position_offset_xy_arcsec", None)
    if position is not None and legacy_offset is not None:
        raise ValueError(
            f"Subhalo {name!r} configures both position and legacy position_offset_xy_arcsec. "
            "Use exactly one position interface."
        )
    if position is None:
        if legacy_offset is None:
            raise ValueError(
                f"Subhalo {name!r} requires position.mode or legacy position_offset_xy_arcsec."
            )
        if len(legacy_offset) != 2:
            raise ValueError(f"{name}.position_offset_xy_arcsec must contain [dx, dy].")
        return {
            "mode": "fixed_offset_arcsec",
            "offset_xy_arcsec": [float(legacy_offset[0]), float(legacy_offset[1])],
            "legacy_interface": True,
        }

    mode = str(_cfg_get(position, "mode", "")).strip().lower()
    if mode in {"fixed", "fixed_offset", "fixed_offset_arcsec"}:
        offset = _cfg_get(position, "offset_xy_arcsec", None)
        if offset is None or len(offset) != 2:
            raise ValueError(f"{name}.position.offset_xy_arcsec must contain [dx, dy].")
        return {
            "mode": "fixed_offset_arcsec",
            "offset_xy_arcsec": [float(offset[0]), float(offset[1])],
            "legacy_interface": False,
        }
    if mode in {"random_annulus_er", "random_er_annulus"}:
        rmin = float(_cfg_get(position, "radius_min_er", None))
        rmax = float(_cfg_get(position, "radius_max_er", None))
        if not np.isfinite(rmin) or not np.isfinite(rmax) or not (0.0 <= rmin < rmax):
            raise ValueError(
                f"{name}.position requires 0 <= radius_min_er < radius_max_er; "
                f"got {rmin}, {rmax}."
            )
        return {
            "mode": "random_annulus_er",
            "radius_min_er": rmin,
            "radius_max_er": rmax,
            "legacy_interface": False,
        }
    if mode in {"ranked_annulus", "ranked_annulus_er"}:
        return _parse_ranked_position_spec(position, name)
    raise ValueError(
        f"{name}.position.mode must be fixed_offset_arcsec, random_annulus_er, or "
        f"ranked_annulus; got {mode!r}."
    )


def _sample_annulus_radius(rng, radius_min: float, radius_max: float) -> float:
    u = float(rng.random())
    return float(np.sqrt(radius_min**2 + u * (radius_max**2 - radius_min**2)))


def _center_inside_required_maps(center_xy, item, operator) -> bool:
    x, y = map(float, center_xy)
    if _cfg_get(item, "mass", None) is not None:
        half = float(operator.kappa_fov) / 2.0
        if abs(x) > half or abs(y) > half:
            return False
    if _cfg_get(item, "light", None) is not None:
        half = float(operator.lens_light_fov) / 2.0
        if abs(x) > half or abs(y) > half:
            return False
    return True


def _pairwise_rows(centers_by_component, names, image_pixel_scale, min_separation_pixels):
    rows = []
    valid = True
    batch_size = int(centers_by_component[0].shape[0]) if centers_by_component else 0
    for sample_index in range(batch_size):
        for i in range(len(centers_by_component)):
            for j in range(i + 1, len(centers_by_component)):
                separation_arcsec = float(np.hypot(*(
                    centers_by_component[i][sample_index] - centers_by_component[j][sample_index]
                )))
                separation_pixels = separation_arcsec / float(image_pixel_scale)
                rows.append({
                    "sample_index": sample_index,
                    "subhalo_a": names[i],
                    "subhalo_b": names[j],
                    "distance_arcsec": separation_arcsec,
                    "distance_pixels": separation_pixels,
                    "minimum_pixels": float(min_separation_pixels),
                })
                if separation_pixels <= float(min_separation_pixels):
                    valid = False
    return valid, rows


def _build_ranked_annulus_candidates(*, item, spec, lens_center_xy, host_er, effective_min_er, operator):
    spacing = int(spec["ranking"]["candidate_grid"]["spacing_pixels"])
    height = int(operator.kappa_pixels)
    width = int(operator.kappa_pixels)
    xx_as, yy_as, _ = map_xy_arcsec((height, width), float(operator.kappa_fov))
    yy_idx, xx_idx = np.indices((height, width), dtype=np.int64)
    grid_keep = (yy_idx % spacing == 0) & (xx_idx % spacing == 0)
    radius_arcsec = np.hypot(xx_as - float(lens_center_xy[0]), yy_as - float(lens_center_xy[1]))
    annulus = (
        (radius_arcsec >= float(effective_min_er) * float(host_er))
        & (radius_arcsec <= float(spec["radius_max_er"]) * float(host_er))
        & grid_keep
    )
    yx = np.stack((yy_idx[annulus], xx_idx[annulus]), axis=1).astype(np.int64, copy=False)
    xy = np.stack((xx_as[annulus], yy_as[annulus]), axis=1).astype(np.float64, copy=False)
    if xy.shape[0] == 0:
        raise ValueError(
            "ranked_annulus produced no kappa-pixel candidate centres after annulus/grid filtering"
        )
    required = np.asarray(
        [_center_inside_required_maps(center, item, operator) for center in xy],
        dtype=bool,
    )
    yx = yx[required]
    xy = xy[required]
    if xy.shape[0] == 0:
        raise ValueError("ranked_annulus produced no candidates inside the required latent maps")
    radius_er = np.hypot(
        xy[:, 0] - float(lens_center_xy[0]),
        xy[:, 1] - float(lens_center_xy[1]),
    ) / float(host_er)
    image_yx = np.asarray(
        [xy_arcsec_to_pixel_yx(center, (int(operator.pixels), int(operator.pixels)), float(operator.image_fov)) for center in xy],
        dtype=np.float64,
    )
    return {
        "yx_kappa": yx,
        "xy_arcsec": xy,
        "yx_image": image_yx,
        "radius_er": radius_er.astype(np.float64, copy=False),
    }


def _build_pre_injection_source_ring_support(
    *,
    operator,
    source_only_image,
    sigma,
    eval_mask,
    center_yx_image,
    host_einstein_radius_arcsec,
):
    config = getattr(operator, "synthetic_lensed_source_mask_config", None)
    if config is None or not bool(config.enabled):
        raise ValueError(
            "subhalo_ring_response_snr requires task.operator.synthetic_lensed_source_masks.enabled=true "
            "so one fixed pre-injection source ring can define the scoring support"
        )
    source = torch.as_tensor(source_only_image)
    sigma_t = torch.as_tensor(sigma, device=source.device, dtype=source.dtype)
    if sigma_t.numel() == 1:
        sigma_t = torch.full_like(source, float(sigma_t.reshape(-1)[0]))
    else:
        sigma_t = torch.broadcast_to(sigma_t, source.shape)
    valid = torch.isfinite(source) & torch.isfinite(sigma_t) & (sigma_t > 0)
    if eval_mask is not None:
        valid &= torch.broadcast_to(torch.as_tensor(eval_mask, device=source.device) > 0, source.shape)
    valid_single = valid.all(dim=1, keepdim=True)
    center = torch.as_tensor(center_yx_image, device=source.device, dtype=source.dtype)
    er_pixels = torch.as_tensor(
        host_einstein_radius_arcsec,
        device=source.device,
        dtype=source.dtype,
    ) / float(operator.image_pixel_scale)
    reference = LensedSourceMaskReference(
        source_only_image=source.detach(),
        noise_sigma=sigma_t.detach(),
        valid_pixel_mask=valid_single.detach(),
        host_center_yx=center.detach(),
        host_einstein_radius_pixels=er_pixels.detach(),
        sample_ids=tuple(f"preinj-position-score-{index:05d}" for index in range(int(source.shape[0]))),
        host_lens_light_image=None,
    )
    bundle = LensedSourceMaskBuilder().build(
        reference, config, pixel_scale_arcsec=float(operator.image_pixel_scale)
    )
    return bundle.arc_ring.detach().contiguous(), bundle.metadata


def _shift_2d_zero(array: np.ndarray, shift_y: int, shift_x: int) -> np.ndarray:
    source = np.asarray(array)
    out = np.zeros_like(source)
    height, width = source.shape
    src_y0 = max(0, -int(shift_y))
    src_y1 = min(height, height - int(shift_y))
    src_x0 = max(0, -int(shift_x))
    src_x1 = min(width, width - int(shift_x))
    if src_y1 <= src_y0 or src_x1 <= src_x0:
        return out
    dst_y0 = src_y0 + int(shift_y)
    dst_y1 = src_y1 + int(shift_y)
    dst_x0 = src_x0 + int(shift_x)
    dst_x1 = src_x1 + int(shift_x)
    out[dst_y0:dst_y1, dst_x0:dst_x1] = source[src_y0:src_y1, src_x0:src_x1]
    return out


def _ranked_probe_template(*, operator, probe_config, z_lens, z_source, h0, omega_m):
    shape_hw = (int(operator.kappa_pixels), int(operator.kappa_pixels))
    center_yx = (shape_hw[0] // 2, shape_hw[1] // 2)
    center_xy = pixel_yx_to_xy_arcsec(center_yx, shape_hw, float(operator.kappa_fov))
    rendered, metadata = render_truncated_nfw_m200c_component(
        shape_hw=shape_hw,
        fov_arcsec=float(operator.kappa_fov),
        center_xy_arcsec=center_xy,
        z_lens=float(z_lens),
        z_source=float(z_source),
        h0=float(h0),
        omega_m=float(omega_m),
        reference_m200_msun=probe_config["reference_m200_msun"],
        c200=probe_config["c200"],
        tau=probe_config["tau"],
        truncation_order=probe_config["truncation_order"],
        report_aperture_radius_kpc=1.0,
    )
    peak = float(np.max(rendered))
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError("Ranked-placement tNFW probe rendered a non-positive peak")
    target_peak = float(probe_config["peak_delta_kappa"])
    template = rendered.astype(np.float64, copy=False) * (target_peak / peak)
    return template.astype(np.float32), center_yx, {
        "profile": "truncated_nfw_m200",
        "mass_definition": "200c",
        "reference_m200c_msun": float(probe_config["reference_m200_msun"]),
        "reference_m200_msun": float(probe_config["reference_m200_msun"]),
        "c200": float(probe_config["c200"]),
        "tau": float(probe_config["tau"]),
        "truncation_order": int(probe_config["truncation_order"]),
        "peak_delta_kappa": target_peak,
        "unscaled_template_peak_delta_kappa": peak,
        "scale_radius_kpc": float(metadata["scale_radius_kpc"]),
        "truncation_radius_kpc": float(metadata["truncation_radius_kpc"]),
        "template_center_yx_kappa": [int(center_yx[0]), int(center_yx[1])],
    }


def _batch_rows_identical(tensor) -> bool:
    if tensor is None:
        return True
    value = torch.as_tensor(tensor)
    if value.ndim < 1 or int(value.shape[0]) <= 1:
        return True
    first = value[0]
    return all(torch.equal(first, value[index]) for index in range(1, int(value.shape[0])))


def _score_ring_response_candidates(
    *,
    operator,
    source_physical,
    convergence_host,
    control_source_only,
    sigma,
    eval_mask,
    ring_support,
    candidate_sets,
    probe_config,
    z_lens,
    z_source,
    h0,
    omega_m,
):
    template, template_center_yx, probe_metadata = _ranked_probe_template(
        operator=operator,
        probe_config=probe_config,
        z_lens=z_lens,
        z_source=z_source,
        h0=h0,
        omega_m=omega_m,
    )
    batch_size = int(convergence_host.shape[0])
    shared_candidates = all(
        np.array_equal(candidate_sets[0]["yx_kappa"], candidate_sets[index]["yx_kappa"])
        and np.allclose(candidate_sets[0]["xy_arcsec"], candidate_sets[index]["xy_arcsec"], rtol=0.0, atol=1.0e-12)
        for index in range(1, batch_size)
    )
    shared_context = (
        shared_candidates
        and _batch_rows_identical(source_physical)
        and _batch_rows_identical(convergence_host)
        and _batch_rows_identical(control_source_only)
        and _batch_rows_identical(sigma)
        and _batch_rows_identical(eval_mask)
        and _batch_rows_identical(ring_support)
    )
    sample_indices = [0] if shared_context else list(range(batch_size))
    scores_cache = {}
    chunk_size = int(probe_config["chunk_size"])
    for sample_index in sample_indices:
        candidate_yx = candidate_sets[sample_index]["yx_kappa"]
        score_chunks = []
        for start in range(0, int(candidate_yx.shape[0]), chunk_size):
            rows = candidate_yx[start : start + chunk_size]
            probe_rows = []
            for center_y, center_x in rows.tolist():
                shifted = _shift_2d_zero(
                    template,
                    int(center_y) - int(template_center_yx[0]),
                    int(center_x) - int(template_center_yx[1]),
                )
                shifted_peak = float(np.max(shifted))
                if not np.isfinite(shifted_peak) or shifted_peak <= 0.0:
                    raise ValueError("Ranked-placement probe lost its positive peak after translation")
                shifted = shifted * (float(probe_config["peak_delta_kappa"]) / shifted_peak)
                probe_rows.append(shifted)
            probe_tensor = torch.as_tensor(
                np.stack(probe_rows, axis=0)[:, None, :, :],
                device=convergence_host.device,
                dtype=convergence_host.dtype,
            )
            count = int(probe_tensor.shape[0])
            source_rows = source_physical[sample_index : sample_index + 1].expand(count, -1, -1, -1)
            convergence_rows = convergence_host[sample_index : sample_index + 1].expand(count, -1, -1, -1) + probe_tensor
            y_probe = _render_total(operator, source_rows, convergence_rows, None)
            delta = y_probe - control_source_only[sample_index : sample_index + 1]
            score = masked_response_snr(
                delta,
                torch.as_tensor(sigma)[sample_index : sample_index + 1],
                ring_support[sample_index : sample_index + 1],
                None if eval_mask is None else torch.as_tensor(eval_mask)[sample_index : sample_index + 1],
            )
            score_chunks.append(score.detach().cpu())
        scores_cache[sample_index] = torch.cat(score_chunks).numpy().astype(np.float64, copy=False)
    if shared_context:
        scores = [scores_cache[0].copy() for _ in range(batch_size)]
    else:
        scores = [scores_cache[index] for index in range(batch_size)]
    return scores, probe_metadata, bool(shared_context)


def _resolve_ranked_centers(
    *,
    subhalos,
    names,
    specs,
    effective_min_by_component,
    fixed_centers,
    lens_centers,
    host_er,
    operator,
    image_pixel_scale,
    min_separation_pixels,
    source_physical,
    convergence_host,
    sigma,
    eval_mask,
    center_yx_image,
    z_lens,
    z_source,
    h0,
    omega_m,
):
    ranked_indices = [index for index, spec in enumerate(specs) if spec["mode"] == "ranked_annulus"]
    if not ranked_indices:
        return [None] * len(specs), [None] * len(specs)
    required = {
        "source_physical": source_physical,
        "convergence_host": convergence_host,
        "sigma": sigma,
        "center_yx_image": center_yx_image,
        "z_lens": z_lens,
        "z_source": z_source,
    }
    missing = [key for key, value in required.items() if value is None]
    if missing:
        raise ValueError(
            "ranked_annulus requires pre-injection scoring context; missing " + ", ".join(missing)
        )
    source = torch.as_tensor(source_physical)
    convergence = torch.as_tensor(convergence_host)
    control_source_only = _render_total(operator, source, convergence, None)
    sigma_t = torch.as_tensor(sigma, device=source.device, dtype=source.dtype)
    if sigma_t.numel() == 1:
        sigma_t = torch.full_like(control_source_only, float(sigma_t.reshape(-1)[0]))
    else:
        sigma_t = torch.broadcast_to(sigma_t, control_source_only.shape)
    if eval_mask is None:
        eval_mask_t = None
    else:
        eval_mask_t = torch.broadcast_to(
            torch.as_tensor(eval_mask, device=source.device) > 0,
            control_source_only.shape,
        )
    local_maps = {}
    need_ring = any(
        specs[index]["ranking"]["score_mode"] == "subhalo_ring_response_snr"
        for index in ranked_indices
    )
    if need_ring:
        ring_support, ring_support_metadata = _build_pre_injection_source_ring_support(
            operator=operator,
            source_only_image=control_source_only,
            sigma=sigma_t,
            eval_mask=eval_mask_t,
            center_yx_image=center_yx_image,
            host_einstein_radius_arcsec=host_er,
        )
    else:
        ring_support = None
        ring_support_metadata = None

    batch_size = int(host_er.size)
    occupied_by_sample = [[] for _ in range(batch_size)]
    for centers in fixed_centers:
        if centers is None:
            continue
        for sample_index in range(batch_size):
            occupied_by_sample[sample_index].append(centers[sample_index].tolist())

    resolved = [None] * len(specs)
    ranking_rows = [None] * len(specs)
    ranked_order = 0
    for index in ranked_indices:
        spec = specs[index]
        item = subhalos[index]
        candidate_sets = [
            _build_ranked_annulus_candidates(
                item=item,
                spec=spec,
                lens_center_xy=lens_centers[sample_index],
                host_er=float(host_er[sample_index]),
                effective_min_er=float(effective_min_by_component[index][sample_index]),
                operator=operator,
            )
            for sample_index in range(batch_size)
        ]
        score_mode = spec["ranking"]["score_mode"]
        if score_mode == "source_only_local_snr":
            radius_pixels = float(spec["ranking"]["local_aperture"]["radius_pixels"])
            cache_key = radius_pixels
            if cache_key not in local_maps:
                local_maps[cache_key] = source_only_local_snr_map(
                    control_source_only,
                    sigma_t,
                    eval_mask_t,
                    radius_pixels=radius_pixels,
                )
            score_map = local_maps[cache_key]
            scores_by_sample = [
                sample_map_bilinear(score_map[sample_index, 0], candidate_sets[sample_index]["yx_image"])
                for sample_index in range(batch_size)
            ]
            probe_metadata = None
            shared_score_reused = bool(
                all(np.array_equal(candidate_sets[0]["yx_kappa"], candidate_sets[j]["yx_kappa"]) for j in range(1, batch_size))
                and _batch_rows_identical(score_map)
            )
            support_meta = None
        else:
            scores_by_sample, probe_metadata, shared_score_reused = _score_ring_response_candidates(
                operator=operator,
                source_physical=source,
                convergence_host=convergence,
                control_source_only=control_source_only,
                sigma=sigma_t,
                eval_mask=eval_mask_t,
                ring_support=ring_support,
                candidate_sets=candidate_sets,
                probe_config=spec["ranking"]["probe"],
                z_lens=z_lens,
                z_source=z_source,
                h0=h0,
                omega_m=omega_m,
            )
            support_meta = {
                "mode": "pre_injection_source_ring",
                "synthetic_mask_config": getattr(operator.synthetic_lensed_source_mask_config, "to_dict")(),
                "items": ring_support_metadata.get("items", []) if ring_support_metadata else [],
            }

        base_targets = percentile_targets(
            batch_size,
            spec["ranking"]["percentile_min"],
            spec["ranking"]["percentile_max"],
        )
        targets = np.roll(base_targets, -ranked_order)
        assignment = spec["ranking"]["assignment"]
        selection = select_diverse_percentile_candidates(
            candidate_xy_arcsec_by_sample=[entry["xy_arcsec"] for entry in candidate_sets],
            scores_by_sample=scores_by_sample,
            target_percentiles=targets,
            percentile_window_schedule=assignment["percentile_window_schedule"],
            image_pixel_scale=image_pixel_scale,
            cross_batch_min_separation_pixels=assignment["cross_batch_min_separation_pixels"],
            occupied_xy_arcsec_by_sample=occupied_by_sample,
            within_sample_min_separation_pixels=min_separation_pixels,
        )
        centers = np.stack(
            [candidate_sets[sample_index]["xy_arcsec"][selection.indices[sample_index]] for sample_index in range(batch_size)],
            axis=0,
        )
        resolved[index] = centers
        for sample_index in range(batch_size):
            occupied_by_sample[sample_index].append(centers[sample_index].tolist())
        ranking_rows[index] = {
            "score_mode": score_mode,
            "percentile_min": float(spec["ranking"]["percentile_min"]),
            "percentile_max": float(spec["ranking"]["percentile_max"]),
            "target_percentile_by_sample": [float(v) for v in selection.target_percentiles],
            "achieved_percentile_by_sample": [float(v) for v in selection.achieved_percentiles],
            "selected_score_by_sample": [float(v) for v in selection.selected_scores],
            "percentile_window_used_by_sample": [float(v) for v in selection.percentile_windows_used],
            "cross_batch_nearest_distance_pixels_by_sample": [
                None if value is None else float(value)
                for value in selection.cross_batch_nearest_distance_pixels
            ],
            "candidate_count_by_sample": [int(entry["xy_arcsec"].shape[0]) for entry in candidate_sets],
            "score_summary_by_sample": [score_summary(scores) for scores in scores_by_sample],
            "selected_candidate_yx_kappa_by_sample": [
                [int(v) for v in candidate_sets[sample_index]["yx_kappa"][selection.indices[sample_index]]]
                for sample_index in range(batch_size)
            ],
            "selected_candidate_yx_image_by_sample": [
                [float(v) for v in candidate_sets[sample_index]["yx_image"][selection.indices[sample_index]]]
                for sample_index in range(batch_size)
            ],
            "candidate_grid": dict(spec["ranking"]["candidate_grid"]),
            "assignment": dict(spec["ranking"]["assignment"]),
            "local_aperture": spec["ranking"].get("local_aperture"),
            "probe": probe_metadata,
            "response_support": support_meta,
            "shared_score_map_reused": bool(shared_score_reused),
            "component_percentile_shift": int(ranked_order),
        }
        ranked_order += 1
    return resolved, ranking_rows


def resolve_substructure_positions(
    *,
    subhalos,
    names,
    lens_center_xy_arcsec,
    host_einstein_radius_arcsec,
    central_radius_arcsec,
    allow_inside_central_radius,
    min_separation_pixels,
    image_pixel_scale,
    operator,
    position_seed,
    batch_position_policy,
    max_position_attempts,
    sample_seed_ids=None,
    source_physical=None,
    convergence_host=None,
    sigma=None,
    eval_mask=None,
    center_yx_image=None,
    z_lens=None,
    z_source=None,
    h0=DEFAULT_H0_KM_S_MPC,
    omega_m=DEFAULT_OMEGA_M,
):
    """Resolve a complete, reproducible multi-subhalo position set."""
    host_er = np.asarray(host_einstein_radius_arcsec, dtype=np.float64)
    if host_er.ndim != 1 or np.any(~np.isfinite(host_er)) or np.any(host_er < 0.0):
        raise ValueError(f"Host Einstein radii must be finite and non-negative, got {host_er.tolist()}.")
    batch_size = int(host_er.size)
    lens_centers = np.asarray(lens_center_xy_arcsec, dtype=np.float64)
    if lens_centers.ndim == 1 and lens_centers.shape == (2,):
        lens_centers = np.repeat(lens_centers[None, :], batch_size, axis=0)
    elif lens_centers.ndim == 2 and lens_centers.shape == (1, 2) and batch_size > 1:
        lens_centers = np.repeat(lens_centers, batch_size, axis=0)
    if lens_centers.ndim != 2 or lens_centers.shape != (batch_size, 2):
        raise ValueError(
            "lens_center_xy_arcsec must have shape [2], [1,2], or [B,2]; "
            f"got {lens_centers.shape} for batch_size={batch_size}."
        )
    if np.any(~np.isfinite(lens_centers)):
        raise ValueError("lens_center_xy_arcsec must be finite for every batch item.")

    if sample_seed_ids is None:
        resolved_sample_seed_ids = None
    else:
        resolved_sample_seed_ids = [int(value) for value in sample_seed_ids]
        if len(resolved_sample_seed_ids) != batch_size:
            raise ValueError(
                "sample_seed_ids must contain one stable identifier per batch item; "
                f"got {len(resolved_sample_seed_ids)} for batch_size={batch_size}."
            )
        if len(set(resolved_sample_seed_ids)) != len(resolved_sample_seed_ids):
            raise ValueError(
                f"sample_seed_ids must be unique within a batch, got {resolved_sample_seed_ids}."
            )
    policy = str(batch_position_policy or "shared_normalized").strip().lower()
    if policy not in {"shared_normalized", "per_sample"}:
        raise ValueError("substructure.batch_position_policy must be shared_normalized or per_sample.")
    max_attempts = int(max_position_attempts)
    if max_attempts < 1:
        raise ValueError("substructure.max_position_attempts must be >= 1.")

    specs = [_subhalo_position_spec(item, name) for item, name in zip(subhalos, names)]
    annulus_modes = {"random_annulus_er", "ranked_annulus"}
    if any(spec["mode"] in annulus_modes for spec in specs) and np.any(host_er <= 0.0):
        bad = np.where(host_er <= 0.0)[0].tolist()
        raise ValueError(
            "Annulus-based subhalo placement requires a finite positive host Einstein radius "
            f"for every sample; invalid samples={bad}."
        )
    central_er = np.divide(
        float(central_radius_arcsec),
        host_er,
        out=np.full_like(host_er, np.inf),
        where=host_er > 0.0,
    )
    effective_min_by_component = []
    for name, spec in zip(names, specs):
        if spec["mode"] not in annulus_modes:
            effective_min_by_component.append(None)
            continue
        requested = float(spec["radius_min_er"])
        if allow_inside_central_radius:
            effective = np.full(batch_size, requested, dtype=np.float64)
        else:
            effective = np.maximum(requested, central_er)
        adjusted = np.where(effective > requested + 1.0e-12)[0].tolist()
        if adjusted:
            warnings.warn(
                f"Subhalo {name!r}: radius_min_er={requested:g} lies inside the central exclusion "
                f"for samples {adjusted}; effective lower limits were raised to "
                f"{[float(effective[i]) for i in adjusted]}.",
                RuntimeWarning,
            )
        if np.any(effective >= float(spec["radius_max_er"])):
            bad = np.where(effective >= float(spec["radius_max_er"]))[0].tolist()
            raise ValueError(
                f"Subhalo {name!r} has no feasible annulus after central exclusion for samples {bad}: "
                f"effective_min={effective.tolist()}, radius_max_er={spec['radius_max_er']}."
            )
        effective_min_by_component.append(effective)

    fixed_centers = [None] * len(subhalos)
    for index, (item, name, spec) in enumerate(zip(subhalos, names, specs)):
        if spec["mode"] != "fixed_offset_arcsec":
            continue
        dx, dy = map(float, spec["offset_xy_arcsec"])
        if not np.isfinite(dx) or not np.isfinite(dy):
            raise ValueError(f"{name} fixed position offset must be finite.")
        distance = float(np.hypot(dx, dy))
        if distance < float(central_radius_arcsec) and not allow_inside_central_radius:
            raise ValueError(
                f"Subhalo {name!r} is inside the central distance limit: "
                f"distance={distance / image_pixel_scale:.3f} px < "
                f"radius={central_radius_arcsec / image_pixel_scale:.3f} px."
            )
        if distance < float(central_radius_arcsec):
            warnings.warn(
                f"Subhalo {name!r} is inside the central radius because the explicit override is enabled.",
                RuntimeWarning,
            )
        centers = lens_centers + np.asarray([dx, dy], dtype=np.float64)[None, :]
        if any(not _center_inside_required_maps(c, item, operator) for c in centers):
            raise ValueError(f"Fixed subhalo {name!r} lies outside a required mass/light map.")
        fixed_centers[index] = centers

    ranked_centers, ranked_metadata = _resolve_ranked_centers(
        subhalos=subhalos,
        names=names,
        specs=specs,
        effective_min_by_component=effective_min_by_component,
        fixed_centers=fixed_centers,
        lens_centers=lens_centers,
        host_er=host_er,
        operator=operator,
        image_pixel_scale=image_pixel_scale,
        min_separation_pixels=min_separation_pixels,
        source_physical=source_physical,
        convergence_host=convergence_host,
        sigma=sigma,
        eval_mask=eval_mask,
        center_yx_image=center_yx_image,
        z_lens=z_lens,
        z_source=z_source,
        h0=h0,
        omega_m=omega_m,
    )

    base_rng = np.random.default_rng(_position_seed(position_seed, policy, names))
    if resolved_sample_seed_ids is None:
        # Preserve the historical per-sample RNG sequence for existing callers.
        per_sample_rng = [
            np.random.default_rng(_position_seed(position_seed + sample_index + 1, policy, names))
            for sample_index in range(batch_size)
        ]
    else:
        per_sample_rng = [
            np.random.default_rng(
                _position_seed_for_sample(position_seed, policy, names, sample_seed_id)
            )
            for sample_seed_id in resolved_sample_seed_ids
        ]
    last_pairwise = []
    for attempt in range(1, max_attempts + 1):
        centers_by_component = []
        geometry = []
        failed_boundary = False
        for index, (item, name, spec) in enumerate(zip(subhalos, names, specs)):
            if fixed_centers[index] is not None or ranked_centers[index] is not None:
                chosen = fixed_centers[index] if fixed_centers[index] is not None else ranked_centers[index]
                centers = chosen.copy()
                offsets = centers - lens_centers
                radius_er = np.divide(
                    np.hypot(offsets[:, 0], offsets[:, 1]),
                    host_er,
                    out=np.full_like(host_er, np.inf),
                    where=host_er > 0.0,
                )
                angle = np.arctan2(offsets[:, 1], offsets[:, 0])
            elif policy == "shared_normalized":
                effective_min = float(np.max(effective_min_by_component[index]))
                radius = _sample_annulus_radius(base_rng, effective_min, float(spec["radius_max_er"]))
                phi = float(base_rng.uniform(0.0, 2.0 * np.pi))
                offsets = np.stack([radius * host_er * np.cos(phi), radius * host_er * np.sin(phi)], axis=1)
                centers = offsets + lens_centers
                radius_er = np.full(batch_size, radius, dtype=np.float64)
                angle = np.full(batch_size, phi, dtype=np.float64)
            else:
                offsets = np.zeros((batch_size, 2), dtype=np.float64)
                radius_er = np.zeros(batch_size, dtype=np.float64)
                angle = np.zeros(batch_size, dtype=np.float64)
                for sample_index in range(batch_size):
                    rng = per_sample_rng[sample_index]
                    radius = _sample_annulus_radius(
                        rng,
                        float(effective_min_by_component[index][sample_index]),
                        float(spec["radius_max_er"]),
                    )
                    phi = float(rng.uniform(0.0, 2.0 * np.pi))
                    radius_er[sample_index] = radius
                    angle[sample_index] = phi
                    offsets[sample_index] = [radius * host_er[sample_index] * np.cos(phi), radius * host_er[sample_index] * np.sin(phi)]
                centers = offsets + lens_centers

            if any(not _center_inside_required_maps(c, item, operator) for c in centers):
                failed_boundary = True
            centers_by_component.append(centers)
            effective_min = effective_min_by_component[index]
            geometry.append({
                "name": name,
                "position_mode": spec["mode"],
                "position_legacy_interface": bool(spec.get("legacy_interface", False)),
                "position_offset_xy_arcsec": [float(v) for v in offsets[0]],
                "position_offset_xy_arcsec_by_sample": [[float(v) for v in row] for row in offsets],
                "center_xy_arcsec": [float(v) for v in centers[0]],
                "center_xy_arcsec_by_sample": [[float(v) for v in row] for row in centers],
                "distance_from_lens_center_arcsec": float(np.hypot(*offsets[0])),
                "distance_from_lens_center_arcsec_by_sample": [float(v) for v in np.hypot(offsets[:, 0], offsets[:, 1])],
                "distance_from_lens_center_pixels_by_sample": [float(v / image_pixel_scale) for v in np.hypot(offsets[:, 0], offsets[:, 1])],
                "radius_er_by_sample": [float(v) for v in radius_er],
                "angle_radians_by_sample": [float(v) for v in angle],
                "radius_min_er_requested": spec.get("radius_min_er"),
                "radius_min_er_effective_by_sample": None if effective_min is None else [float(v) for v in effective_min],
                "radius_max_er_requested": spec.get("radius_max_er"),
                "inside_central_radius_by_sample": [bool(v < central_radius_arcsec) for v in np.hypot(offsets[:, 0], offsets[:, 1])],
                "inside_central_radius": bool(np.hypot(*offsets[0]) < central_radius_arcsec),
                "central_override_used": bool(
                    allow_inside_central_radius and np.hypot(*offsets[0]) < central_radius_arcsec
                ),
                "distance_from_lens_center_pixels": float(np.hypot(*offsets[0]) / image_pixel_scale),
                "position_ranking": ranked_metadata[index],
            })

        pairwise_ok, pairwise = _pairwise_rows(
            centers_by_component,
            names,
            image_pixel_scale,
            min_separation_pixels,
        )
        last_pairwise = pairwise
        if not failed_boundary and pairwise_ok:
            for row in geometry:
                row["position_attempts"] = attempt
            return centers_by_component, geometry, pairwise, specs, policy

        if not any(spec["mode"] == "random_annulus_er" for spec in specs):
            break

    detail = next((row for row in last_pairwise if row["distance_pixels"] <= min_separation_pixels), None)
    if detail is not None:
        raise ValueError(
            f"Subhalos {detail['subhalo_a']!r} and {detail['subhalo_b']!r} are too close after "
            f"{max_attempts} placement attempts: {detail['distance_pixels']:.3f} px <= "
            f"{min_separation_pixels:.3f} px."
        )
    raise ValueError(
        f"Could not place all subhalos inside the required maps after {max_attempts} attempts."
    )


def apply_gt_substructure(
    *,
    source_physical: torch.Tensor,
    convergence_gt: torch.Tensor,
    lens_light_physical: Optional[torch.Tensor],
    operator,
    config,
    sigma,
    eval_mask: Optional[torch.Tensor] = None,
    center_yx_image: Optional[Any] = None,
    position_sample_ids=None,
) -> GTSubstructureResult:
    """Add configured subhaloes to physical GT fields before measurement construction."""

    if source_physical.ndim != 4 or convergence_gt.ndim != 4:
        raise ValueError("source_physical and convergence_gt must be NCHW tensors.")
    if convergence_gt.shape[1] != 1:
        raise ValueError("Substructure mass injection currently requires one convergence channel.")
    if source_physical.shape[0] != convergence_gt.shape[0]:
        raise ValueError("Source and convergence batch sizes do not match.")

    convergence_host = convergence_gt.clone()
    light_host = None if lens_light_physical is None else lens_light_physical.clone()
    if not substructure_enabled(config):
        zero_kappa = torch.zeros_like(convergence_host)
        zero_light = None if light_host is None else torch.zeros_like(light_host)
        return GTSubstructureResult(
            convergence_host=convergence_host,
            lens_light_host_physical=light_host,
            convergence=convergence_host.clone(),
            lens_light_physical=None if light_host is None else light_host.clone(),
            delta_convergence=zero_kappa,
            delta_lens_light_physical=zero_light,
            components=[],
            metadata={"enabled": False},
        )

    subhalos = _cfg_get(config, "subhalos", None)
    if subhalos is None or len(subhalos) < 1:
        raise ValueError("substructure.enabled=true requires at least one substructure.subhalos entry.")

    names = [str(_cfg_get(item, "name", f"subhalo_{index}")) for index, item in enumerate(subhalos)]
    if len(set(names)) != len(names):
        raise ValueError(f"Subhalo names must be unique, got {names}.")

    batch_size = int(convergence_gt.shape[0])
    image_shape = tuple(int(v) for v in torch.as_tensor(sigma).shape[-2:])
    image_fov = float(operator.image_fov)
    image_pixel_scale = float(operator.image_pixel_scale)
    center_yx_by_sample = _resolve_center_yx_image(operator, sigma, center_yx_image)
    center_xy_arcsec_by_sample = np.asarray(
        [
            pixel_yx_to_xy_arcsec(center_yx, image_shape, image_fov)
            for center_yx in center_yx_by_sample
        ],
        dtype=np.float64,
    )
    central_radius_pixels = _resolve_central_radius_pixels(operator, config)
    central_radius_arcsec = central_radius_pixels * image_pixel_scale
    allow_inside = bool(_cfg_get(config, "allow_inside_central_radius", False))
    min_separation_pixels = _require_finite_positive(
        _cfg_get(config, "min_separation_pixels", 4.0),
        "substructure.min_separation_pixels",
    )

    host_center_yx_kappa = torch.as_tensor(
        [
            xy_arcsec_to_pixel_yx(
                center_xy_arcsec,
                convergence_host.shape[-2:],
                float(operator.kappa_fov),
            )
            for center_xy_arcsec in center_xy_arcsec_by_sample
        ],
        device=convergence_host.device,
        dtype=convergence_host.dtype,
    ).contiguous()
    host_einstein = einstein_radius_hard(
        convergence_host[:, 0],
        float(operator.kappa_pixel_scale),
        center_yx=host_center_yx_kappa,
    )
    host_einstein_values = [float(v) for v in host_einstein.detach().cpu().tolist()]

    position_specs = [
        _subhalo_position_spec(item, name) for item, name in zip(subhalos, names)
    ]
    physical_mass_requested = any(
        str(_cfg_get(_cfg_get(item, "mass", None), "profile", "")).strip().lower()
        == "truncated_nfw_m200"
        for item in subhalos
    )
    ranked_ring_requested = any(
        spec["mode"] == "ranked_annulus"
        and spec["ranking"]["score_mode"] == "subhalo_ring_response_snr"
        for spec in position_specs
    )
    physical_geometry_requested = physical_mass_requested or ranked_ring_requested
    if physical_geometry_requested:
        z_lens = _require_finite_positive(
            _cfg_get(config, "physical_z_lens", None),
            "substructure.physical_z_lens",
        )
        z_source = _require_finite_positive(
            _cfg_get(config, "physical_z_source", None),
            "substructure.physical_z_source",
        )
        if z_source <= z_lens:
            raise ValueError("substructure.physical_z_source must exceed physical_z_lens.")
        redshift_semantics = "physical_observation_geometry"
    else:
        z_lens = _require_finite_positive(
            _cfg_get(config, "reference_z_lens", None),
            "substructure.reference_z_lens",
        )
        z_source = _require_finite_positive(
            _cfg_get(config, "reference_z_source", None),
            "substructure.reference_z_source",
        )
        if z_source <= z_lens:
            raise ValueError("substructure.reference_z_source must exceed reference_z_lens.")
        redshift_semantics = "legacy_reference_geometry"

    physical_geometry, cosmology_source = _resolve_physical_lensing_geometry(
        operator, z_lens=z_lens, z_source=z_source
    )

    position_seed = int(_cfg_get(config, "position_seed", 42))
    batch_position_policy = str(_cfg_get(config, "batch_position_policy", "shared_normalized"))
    max_position_attempts = int(_cfg_get(config, "max_position_attempts", 1000))
    resolved_centers_by_component, geometric_rows, pairwise, position_specs, resolved_batch_policy = resolve_substructure_positions(
        subhalos=subhalos,
        names=names,
        lens_center_xy_arcsec=center_xy_arcsec_by_sample,
        host_einstein_radius_arcsec=host_einstein_values,
        central_radius_arcsec=central_radius_arcsec,
        allow_inside_central_radius=allow_inside,
        min_separation_pixels=min_separation_pixels,
        image_pixel_scale=image_pixel_scale,
        operator=operator,
        position_seed=position_seed,
        batch_position_policy=batch_position_policy,
        max_position_attempts=max_position_attempts,
        sample_seed_ids=position_sample_ids,
        source_physical=source_physical,
        convergence_host=convergence_host,
        sigma=sigma,
        eval_mask=eval_mask,
        center_yx_image=center_yx_by_sample,
        z_lens=z_lens,
        z_source=z_source,
        h0=physical_geometry.h0,
        omega_m=physical_geometry.omega_m,
    )
    for row in geometric_rows:
        outside_samples = [
            index
            for index, (distance, radius) in enumerate(zip(
                row["distance_from_lens_center_arcsec_by_sample"],
                host_einstein_values,
            ))
            if distance > radius
        ]
        row["outside_host_einstein_radius_samples"] = outside_samples
        if outside_samples:
            warnings.warn(
                f"Subhalo {row['name']!r} lies outside the host effective Einstein radius "
                f"for samples {outside_samples}; the perturbation may be away from the main arc region.",
                RuntimeWarning,
            )

    delta_kappa_total = torch.zeros_like(convergence_host)
    any_light_requested = any(_cfg_get(item, "light", None) is not None for item in subhalos)
    if light_host is None and any_light_requested:
        light_shape = (batch_size, source_physical.shape[1], int(operator.lens_light_pixels), int(operator.lens_light_pixels))
        working_light_host = torch.zeros(light_shape, device=source_physical.device, dtype=source_physical.dtype)
    else:
        working_light_host = light_host
    delta_light_total = None if working_light_host is None else torch.zeros_like(working_light_host)
    component_results: List[GTSubstructureComponentResult] = []
    ranked_source_local_mass_control = None

    y_light_control = (
        _render_total(operator, source_physical, convergence_host, working_light_host)
        if any_light_requested
        else None
    )

    for item, name, centers_xy, geometry_meta in zip(
        subhalos, names, resolved_centers_by_component, geometric_rows
    ):
        center_xy = tuple(float(v) for v in centers_xy[0])
        mass_config = _cfg_get(item, "mass", None)
        light_config = _cfg_get(item, "light", None)
        if mass_config is None and light_config is None:
            raise ValueError(f"Subhalo {name!r} must define mass, light, or both.")

        component_delta_kappa = None
        component_delta_light = None
        metadata = dict(geometry_meta)
        if metadata.get("position_ranking") is not None:
            metadata["position_ranking"] = dict(metadata["position_ranking"])

        if mass_config is not None:
            delta_rows = []
            mass_rows = []
            for sample_index in range(batch_size):
                delta_np, mass_meta = _build_mass_component(
                    shape_hw=convergence_host.shape[-2:],
                    fov_arcsec=float(operator.kappa_fov),
                    center_xy_arcsec=tuple(float(v) for v in centers_xy[sample_index]),
                    z_lens=z_lens,
                    z_source=z_source,
                    h0=physical_geometry.h0,
                    omega_m=physical_geometry.omega_m,
                    mass_config=mass_config,
                    host_convergence=convergence_host[sample_index, 0],
                )
                delta_rows.append(torch.as_tensor(
                    delta_np,
                    device=convergence_host.device,
                    dtype=convergence_host.dtype,
                ).view(1, *delta_np.shape))
                mass_rows.append(mass_meta)
            component_delta_kappa = torch.stack(delta_rows, dim=0)
            delta_kappa_total = delta_kappa_total + component_delta_kappa
            metadata["mass"] = dict(mass_rows[0])
            metadata["mass"]["per_sample"] = mass_rows

            ranking = metadata.get("position_ranking")
            if ranking is not None and ranking.get("score_mode") == "source_only_local_snr":
                radius_pixels = float(ranking["local_aperture"]["radius_pixels"])
                selected_yx = np.asarray(
                    ranking["selected_candidate_yx_image_by_sample"],
                    dtype=np.float64,
                )
                if selected_yx.shape != (batch_size, 2) or np.any(~np.isfinite(selected_yx)):
                    raise ValueError(
                        "source_only_local_snr selected image coordinates must be finite with shape [B,2]"
                    )
                if ranked_source_local_mass_control is None:
                    ranked_source_local_mass_control = _render_total(
                        operator,
                        source_physical,
                        convergence_host,
                        working_light_host,
                    )
                mass_only_injected = _render_total(
                    operator,
                    source_physical,
                    convergence_host + component_delta_kappa,
                    working_light_host,
                )
                response_map = local_response_snr_map(
                    mass_only_injected - ranked_source_local_mass_control,
                    sigma,
                    eval_mask,
                    radius_pixels=radius_pixels,
                )
                response_snr = []
                for sample_index in range(batch_size):
                    sampled = sample_map_bilinear(
                        response_map[sample_index, 0],
                        selected_yx[sample_index : sample_index + 1],
                    )
                    response_snr.append(float(sampled[0]))
                metadata["actual_injected_response"] = {
                    "scope": "source_only_local_snr_ranked_einstein_ring_only",
                    "signal": "mass_only_clean_measurement_delta",
                    "support": "same_local_image_plane_aperture_as_placement_score",
                    "radius_pixels": float(radius_pixels),
                    "snr_by_sample": response_snr,
                    "ideal_delta_chi2_by_sample": [float(value * value) for value in response_snr],
                }
        else:
            metadata["mass"] = None

        if light_config is not None:
            target_snr = _require_finite_positive(
                _cfg_get(light_config, "target_image_snr", None),
                f"{name}.light.target_image_snr",
            )
            unit_rows = []
            light_rows = []
            for sample_index in range(batch_size):
                unit_np, light_meta = _build_unit_light_component(
                    shape_hw=working_light_host.shape[-2:],
                    fov_arcsec=float(operator.lens_light_fov),
                    center_xy_arcsec=tuple(float(v) for v in centers_xy[sample_index]),
                    z_lens=z_lens,
                    h0=physical_geometry.h0,
                    omega_m=physical_geometry.omega_m,
                    light_config=light_config,
                )
                unit_rows.append(torch.as_tensor(
                    unit_np,
                    device=working_light_host.device,
                    dtype=working_light_host.dtype,
                ).view(1, *unit_np.shape).expand(working_light_host.shape[1], -1, -1))
                light_rows.append(light_meta)
            trial = torch.stack(unit_rows, dim=0)
            light_meta = dict(light_rows[0])
            light_meta["per_sample"] = light_rows
            y_trial = _render_total(
                operator,
                source_physical,
                convergence_host,
                working_light_host + trial,
            )
            trial_snr = _measurement_snr(y_trial - y_light_control, sigma, eval_mask)
            if torch.any(~torch.isfinite(trial_snr)) or torch.any(trial_snr <= 0):
                raise ValueError(f"Subhalo {name!r} has invalid trial light-only SNR: {trial_snr}.")
            scales = torch.full_like(trial_snr, target_snr) / trial_snr
            component_delta_light = trial * scales.view(-1, 1, 1, 1)
            y_resolved = _render_total(
                operator,
                source_physical,
                convergence_host,
                working_light_host + component_delta_light,
            )
            achieved_snr = _measurement_snr(y_resolved - y_light_control, sigma, eval_mask)
            if delta_light_total is None:
                raise RuntimeError("Internal light accumulation state is missing.")
            delta_light_total = delta_light_total + component_delta_light
            light_meta.update({
                "target_image_snr": target_snr,
                "trial_image_snr": [float(v) for v in trial_snr.detach().cpu().tolist()],
                "calibration_scale": [float(v) for v in scales.detach().cpu().tolist()],
                "achieved_image_snr": [float(v) for v in achieved_snr.detach().cpu().tolist()],
                "peak_delta_light_physical": [
                    float(v) for v in component_delta_light.amax(dim=(-2, -1)).amax(dim=1).detach().cpu().tolist()
                ],
            })
            metadata["light"] = light_meta
        else:
            metadata["light"] = None

        component_results.append(GTSubstructureComponentResult(
            name=name,
            center_xy_arcsec=(float(center_xy[0]), float(center_xy[1])),
            delta_convergence=component_delta_kappa,
            delta_lens_light_physical=component_delta_light,
            metadata=metadata,
        ))

    convergence_injected = convergence_host + delta_kappa_total
    light_injected = (
        None
        if working_light_host is None
        else working_light_host + delta_light_total
    )
    er_metadata = build_einstein_radius_comparison_metadata(
        convergence_host=convergence_host,
        convergence_injected=convergence_injected,
        pixel_scale_arcsec=float(operator.kappa_pixel_scale),
        host_center_yx_kappa=host_center_yx_kappa,
    )

    if any(component.delta_lens_light_physical is not None for component in component_results):
        y_light_combined = _render_total(
            operator,
            source_physical,
            convergence_host,
            light_injected,
        )
        combined_light_snr = _measurement_snr(y_light_combined - y_light_control, sigma, eval_mask)
        combined_light_snr_values = [float(v) for v in combined_light_snr.detach().cpu().tolist()]
    else:
        combined_light_snr_values = [0.0] * batch_size

    central_radius_er = [
        (None if radius <= 0.0 else float(central_radius_arcsec) / float(radius))
        for radius in host_einstein_values
    ]

    metadata = {
        "enabled": True,
        "redshift_semantics": redshift_semantics,
        "physical_z_lens": z_lens if physical_geometry_requested else None,
        "physical_z_source": z_source if physical_geometry_requested else None,
        "reference_z_lens": z_lens if not physical_geometry_requested else None,
        "reference_z_source": z_source if not physical_geometry_requested else None,
        "physical_geometry": {
            **physical_geometry.as_metadata(),
            "cosmology_source": cosmology_source,
            "kappa_reference_source_redshift": float(z_source),
        },
        "lens_center_yx_image": [float(value) for value in center_yx_by_sample[0]],
        "lens_center_yx_image_by_sample": [
            [float(value) for value in row] for row in center_yx_by_sample
        ],
        "lens_center_xy_arcsec": [float(value) for value in center_xy_arcsec_by_sample[0]],
        "lens_center_xy_arcsec_by_sample": [
            [float(value) for value in row] for row in center_xy_arcsec_by_sample
        ],
        "lens_center_offset_from_image_center_pixels_by_sample": [
            float(
                np.hypot(
                    row[0] - (image_shape[0] - 1) / 2.0,
                    row[1] - (image_shape[1] - 1) / 2.0,
                )
            )
            for row in center_yx_by_sample
        ],
        "central_radius_pixels": central_radius_pixels,
        "central_radius_arcsec": central_radius_arcsec,
        "central_radius_er_by_sample": central_radius_er,
        "allow_inside_central_radius": allow_inside,
        "min_separation_pixels": min_separation_pixels,
        "position_seed": position_seed,
        "position_sample_ids": (
            None if position_sample_ids is None else [int(value) for value in position_sample_ids]
        ),
        "batch_position_policy": resolved_batch_policy,
        "max_position_attempts": max_position_attempts,
        **er_metadata,
        "combined_light_only_snr": combined_light_snr_values,
        "pairwise_separations": pairwise,
        "components": [component.metadata for component in component_results],
    }

    return GTSubstructureResult(
        convergence_host=convergence_host,
        lens_light_host_physical=light_host,
        convergence=convergence_injected,
        lens_light_physical=light_injected,
        delta_convergence=delta_kappa_total,
        delta_lens_light_physical=delta_light_total,
        components=component_results,
        metadata=metadata,
    )
