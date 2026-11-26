"""Explicit population realization for ordinary strong-lensing mocks.

The raw HDF5 source / convergence / lens-light tensors are morphology templates.
This module owns the scientific transformation from those templates to the
population quantities used by the candidate mock benchmarks: source half-light
radius, Einstein radius, and image-plane source/lens peak contrast.  The
validation workflow supports both a SLACS-weighted target profile and a
uniform-coverage profile over the same maintained parameter ranges.  The legacy independent GT-amplitude sampler remains unchanged and is
used whenever ``mock_population.enabled`` is false.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from statistics import NormalDist
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from utils.lensing_quantities import (
    bright_core_centroid_yx,
    flux_centroid_yx,
    einstein_radius_auto_center_yx,
    einstein_radius_hard,
    mean_convergence_at_radius,
    half_light_radius,
    half_light_radius_about_center,
)
from utils.reproducibility import cpu_per_sample_uniform
from utils.spatial import dilate_field_about_center


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _mapping(value: Any, *, context: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping")
    return value


@dataclass(frozen=True)
class TruncatedNormalConfig:
    mean: float
    sigma: float
    minimum: float
    maximum: float

    def validate(self, *, context: str) -> "TruncatedNormalConfig":
        if not all(math.isfinite(v) for v in (self.mean, self.sigma, self.minimum, self.maximum)):
            raise ValueError(f"{context} values must be finite")
        if self.sigma <= 0.0:
            raise ValueError(f"{context}.sigma must be > 0")
        if self.minimum >= self.maximum:
            raise ValueError(f"{context}.min must be < {context}.max")
        return self


@dataclass(frozen=True)
class MockPopulationConfig:
    enabled: bool
    source_hlr_distribution: str
    source_hlr_log10: TruncatedNormalConfig
    einstein_radius_distribution: str
    einstein_radius: TruncatedNormalConfig
    peak_contrast_log10_min: float
    peak_contrast_log10_max: float
    source_amplitude_min: float
    source_amplitude_max: float
    sampling_design: str
    source_hlr_tolerance_fraction: float = 0.02
    einstein_radius_tolerance_fraction: float = 0.02
    source_hlr_correction_iterations: int = 1


def resolve_mock_population_config(config: Any) -> MockPopulationConfig:
    cfg = _mapping(config, context="mock_population")
    enabled = bool(cfg.get("enabled", False))
    source = _mapping(cfg.get("source_hlr", {}), context="mock_population.source_hlr")
    er = _mapping(cfg.get("einstein_radius", {}), context="mock_population.einstein_radius")
    contrast = _mapping(cfg.get("peak_contrast", {}), context="mock_population.peak_contrast")
    support = _mapping(cfg.get("amplitude_support", {}), context="mock_population.amplitude_support")
    removed_lens_bounds = {"lens_light_min", "lens_light_max"}.intersection(support)
    if removed_lens_bounds:
        raise ValueError(
            "mock_population.amplitude_support no longer accepts lens-light bounds; "
            "lens-light amplitude is derived directly from source amplitude and target peak contrast"
        )
    sampling_design = str(cfg.get("sampling_design", "iid")).strip().lower()
    if sampling_design not in {"iid", "latin_hypercube"}:
        raise ValueError("mock_population.sampling_design must be iid or latin_hypercube")

    source_dist = str(source.get("distribution", "truncated_log10_normal")).strip().lower()
    if source_dist not in {"truncated_log10_normal", "log10_uniform", "uniform", "native_cosmos"}:
        raise ValueError(
            "mock_population.source_hlr.distribution must be truncated_log10_normal, log10_uniform, uniform, or native_cosmos"
        )
    er_dist = str(er.get("distribution", "truncated_normal")).strip().lower()
    if er_dist not in {"truncated_normal", "uniform"}:
        raise ValueError("mock_population.einstein_radius.distribution must be truncated_normal or uniform")
    contrast_dist = str(contrast.get("distribution", "log10_uniform")).strip().lower()
    if contrast_dist != "log10_uniform":
        raise ValueError("mock_population.peak_contrast.distribution must be log10_uniform")
    definition = str(contrast.get("definition", "source_over_lens")).strip().lower()
    if definition != "source_over_lens":
        raise ValueError("mock_population.peak_contrast.definition must be source_over_lens")
    domain = str(contrast.get("domain", "psf_convolved_measurement")).strip().lower()
    if domain != "psf_convolved_measurement":
        raise ValueError("mock_population.peak_contrast.domain must be psf_convolved_measurement")

    out = MockPopulationConfig(
        enabled=enabled,
        source_hlr_distribution=source_dist,
        source_hlr_log10=TruncatedNormalConfig(
            mean=float(source.get("mean_log10_arcsec", -0.852)),
            sigma=float(source.get("sigma_log10_arcsec", 0.324)),
            minimum=math.log10(float(source.get("min_arcsec", 0.03))),
            maximum=math.log10(float(source.get("max_arcsec", 0.83))),
        ).validate(context="mock_population.source_hlr"),
        einstein_radius_distribution=er_dist,
        einstein_radius=TruncatedNormalConfig(
            mean=float(er.get("mean_arcsec", 1.22)),
            sigma=float(er.get("sigma_arcsec", 0.25)),
            minimum=float(er.get("min_arcsec", 0.5)),
            maximum=float(er.get("max_arcsec", 2.0)),
        ).validate(context="mock_population.einstein_radius"),
        peak_contrast_log10_min=float(contrast.get("min_log10", -2.0)),
        peak_contrast_log10_max=float(contrast.get("max_log10", 0.1)),
        source_amplitude_min=float(support.get("source_min", 0.3)),
        source_amplitude_max=float(support.get("source_max", 2.0)),
        sampling_design=sampling_design,
        source_hlr_tolerance_fraction=float(cfg.get("source_hlr_tolerance_fraction", 0.02)),
        einstein_radius_tolerance_fraction=float(cfg.get("einstein_radius_tolerance_fraction", 0.02)),
        source_hlr_correction_iterations=int(cfg.get("source_hlr_correction_iterations", 1)),
    )
    if out.peak_contrast_log10_min >= out.peak_contrast_log10_max:
        raise ValueError("mock_population.peak_contrast min_log10 must be < max_log10")
    if not (
        math.isfinite(out.source_amplitude_min)
        and math.isfinite(out.source_amplitude_max)
        and 0.0 < out.source_amplitude_min < out.source_amplitude_max
    ):
        raise ValueError("mock_population source amplitude support must satisfy 0 < min < max")
    if out.source_hlr_correction_iterations < 0 or out.source_hlr_correction_iterations > 3:
        raise ValueError("mock_population.source_hlr_correction_iterations must be in [0,3]")
    return out


def _truncated_normal_from_uniform(u: torch.Tensor, cfg: TruncatedNormalConfig) -> torch.Tensor:
    """Map U(0,1) deterministically to a truncated normal on CPU."""
    nd = NormalDist(mu=float(cfg.mean), sigma=float(cfg.sigma))
    p_lo = nd.cdf(float(cfg.minimum))
    p_hi = nd.cdf(float(cfg.maximum))
    flat = u.detach().cpu().double().reshape(-1).numpy()
    eps = np.finfo(np.float64).eps
    p = p_lo + np.clip(flat, eps, 1.0 - eps) * (p_hi - p_lo)
    values = np.asarray([nd.inv_cdf(float(v)) for v in p], dtype=np.float64)
    return torch.from_numpy(values.reshape(tuple(u.shape))).to(dtype=torch.float32)



def _latin_hypercube_uniform(
    *,
    base_seed: int,
    purpose: str,
    global_sample_indices: Sequence[int],
    population_size: int,
) -> torch.Tensor:
    """Chunk-stable Latin-hypercube U(0,1) coordinates for global sample IDs.

    Each purpose owns an independent deterministic permutation of the N strata.
    The within-stratum jitter remains per-sample keyed, so chunking/resume order
    cannot change an already assigned scalar target.
    """
    n = int(population_size)
    if n < 1:
        raise ValueError("latin_hypercube population_size must be positive")
    indices = np.asarray([int(v) for v in global_sample_indices], dtype=np.int64)
    if np.any(indices < 0) or np.any(indices >= n):
        raise ValueError(
            "latin_hypercube global sample indices must lie in [0,population_size); "
            f"got range {indices.min(initial=0)}..{indices.max(initial=-1)} for N={n}"
        )
    digest = hashlib.blake2b(
        f"{int(base_seed)}:{purpose}:latin_hypercube".encode("utf-8"), digest_size=8
    ).digest()
    permutation_seed = int.from_bytes(digest, byteorder="little", signed=False)
    permutation = np.random.default_rng(permutation_seed).permutation(n)
    jitter = cpu_per_sample_uniform(
        base_seed=int(base_seed),
        purpose=f"{purpose}_latin_hypercube_jitter",
        global_sample_indices=tuple(int(v) for v in indices.tolist()),
        sample_shape=(1,),
        dtype=torch.float64,
    ).reshape(-1).numpy()
    values = (permutation[indices].astype(np.float64) + jitter) / float(n)
    return torch.from_numpy(values).to(dtype=torch.float32)

def draw_mock_population_targets(
    *,
    config: Any,
    global_sample_indices: Sequence[int],
    base_seed: int,
    population_size: Optional[int] = None,
) -> Mapping[str, torch.Tensor]:
    cfg = resolve_mock_population_config(config)
    if not cfg.enabled:
        raise ValueError("draw_mock_population_targets requires mock_population.enabled=true")
    indices = tuple(int(v) for v in global_sample_indices)
    if cfg.sampling_design == "latin_hypercube":
        if population_size is None:
            raise ValueError(
                "mock_population.sampling_design=latin_hypercube requires population_size"
            )
        u_hlr = _latin_hypercube_uniform(
            base_seed=int(base_seed), purpose="mock_population_source_hlr",
            global_sample_indices=indices, population_size=int(population_size),
        )
        u_er = _latin_hypercube_uniform(
            base_seed=int(base_seed), purpose="mock_population_einstein_radius",
            global_sample_indices=indices, population_size=int(population_size),
        )
        u_contrast = _latin_hypercube_uniform(
            base_seed=int(base_seed), purpose="mock_population_peak_contrast",
            global_sample_indices=indices, population_size=int(population_size),
        )
    else:
        u_hlr = cpu_per_sample_uniform(
            base_seed=int(base_seed), purpose="mock_population_source_hlr", global_sample_indices=indices,
            sample_shape=(1,), dtype=torch.float32,
        ).reshape(-1)
        u_er = cpu_per_sample_uniform(
            base_seed=int(base_seed), purpose="mock_population_einstein_radius", global_sample_indices=indices,
            sample_shape=(1,), dtype=torch.float32,
        ).reshape(-1)
        u_contrast = cpu_per_sample_uniform(
            base_seed=int(base_seed), purpose="mock_population_peak_contrast", global_sample_indices=indices,
            sample_shape=(1,), dtype=torch.float32,
        ).reshape(-1)
    u_amp = cpu_per_sample_uniform(
        base_seed=int(base_seed), purpose="mock_population_amplitude_percentile", global_sample_indices=indices,
        sample_shape=(1,), dtype=torch.float32,
    ).reshape(-1)
    if cfg.source_hlr_distribution == "truncated_log10_normal":
        log_hlr = _truncated_normal_from_uniform(u_hlr, cfg.source_hlr_log10)
        target_hlr = torch.pow(torch.tensor(10.0), log_hlr)
    elif cfg.source_hlr_distribution == "log10_uniform":
        log_hlr = (
            float(cfg.source_hlr_log10.minimum)
            + u_hlr * float(cfg.source_hlr_log10.maximum - cfg.source_hlr_log10.minimum)
        )
        target_hlr = torch.pow(torch.tensor(10.0), log_hlr)
    elif cfg.source_hlr_distribution == "uniform":
        source_min = 10.0 ** float(cfg.source_hlr_log10.minimum)
        source_max = 10.0 ** float(cfg.source_hlr_log10.maximum)
        target_hlr = source_min + u_hlr * (source_max - source_min)
    else:
        # Native-COSMOS mode intentionally keeps each source template on its
        # measured fixed-grid HLR.  The physical target is therefore resolved
        # only after the concrete source morphology has been loaded.
        target_hlr = torch.full_like(u_hlr, float("nan"))
    if cfg.einstein_radius_distribution == "truncated_normal":
        er = _truncated_normal_from_uniform(u_er, cfg.einstein_radius)
    else:
        er = (
            float(cfg.einstein_radius.minimum)
            + u_er * float(cfg.einstein_radius.maximum - cfg.einstein_radius.minimum)
        )
    log_contrast = (
        float(cfg.peak_contrast_log10_min)
        + u_contrast * float(cfg.peak_contrast_log10_max - cfg.peak_contrast_log10_min)
    )
    return {
        "target_source_hlr_arcsec": target_hlr,
        "target_einstein_radius_arcsec": er,
        "target_log10_peak_contrast": log_contrast,
        "amplitude_percentile": u_amp,
    }


def _relative_error(realized: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (realized - target).abs() / target.abs().clamp_min(1.0e-12)


def realize_source_hlr_native(
    source: torch.Tensor,
    *,
    source_fov_arcsec: float,
) -> Tuple[torch.Tensor, Mapping[str, torch.Tensor]]:
    """Return the native fixed-grid source realization unchanged.

    This mode keeps the raw COSMOS morphology and its measured HLR on the
    chosen source-plane grid.  The reported target and realized HLR are both
    the native measurement so downstream provenance and validation tables keep
    the same schema as the explicit-rescaling modes.
    """
    if source.ndim != 4 or int(source.shape[1]) != 1:
        raise ValueError(f"source must have shape [B,1,H,W], got {tuple(source.shape)}")
    pixel_scale = float(source_fov_arcsec) / float(int(source.shape[-1]) - 1)
    native = half_light_radius(source[:, 0], pixel_scale=pixel_scale)
    if torch.any(~torch.isfinite(native) | (native <= 0.0)):
        raise RuntimeError("source HLR realization requires positive native HLR")
    center = bright_core_centroid_yx(source[:, 0])
    flux_center = flux_centroid_yx(source[:, 0])
    batch_size, _, height, width = source.shape
    flat_index = source[:, 0].clamp_min(0).reshape(batch_size, -1).argmax(dim=1)
    brightest_center = torch.stack(
        (
            torch.div(flat_index, width, rounding_mode="floor").to(source.dtype),
            (flat_index % width).to(source.dtype),
        ),
        dim=1,
    )
    image_center = torch.tensor(
        [(height - 1) / 2.0, (width - 1) / 2.0],
        dtype=source.dtype,
        device=source.device,
    ).view(1, 2).expand(batch_size, 2)
    native_hlr_flux = half_light_radius_about_center(
        source[:, 0], pixel_scale, center_yx=flux_center
    )
    native_hlr_brightest = half_light_radius_about_center(
        source[:, 0], pixel_scale, center_yx=brightest_center
    )
    native_hlr_image_center = half_light_radius_about_center(
        source[:, 0], pixel_scale, center_yx=image_center
    )
    core_flux_offset = torch.linalg.vector_norm(center - flux_center, dim=1)
    core_image_offset = torch.linalg.vector_norm(center - image_center, dim=1)
    keep = max(1, int(round(0.02 * height * width)))
    core_threshold = torch.topk(
        source[:, 0].clamp_min(0).reshape(batch_size, -1), keep, dim=1, sorted=True
    ).values[:, -1]
    border = torch.zeros_like(source[:, 0], dtype=torch.bool)
    border[:, 0, :] = True
    border[:, -1, :] = True
    border[:, :, 0] = True
    border[:, :, -1] = True
    positive = source[:, 0].clamp_min(0)
    border_fraction = (positive * border.to(positive.dtype)).sum(dim=(-2, -1)) / positive.sum(dim=(-2, -1)).clamp_min(1e-12)
    return source, {
        "native_source_hlr_arcsec": native.detach(),
        "native_source_hlr_flux_centroid_arcsec": native_hlr_flux.detach(),
        "native_source_hlr_brightest_pixel_arcsec": native_hlr_brightest.detach(),
        "native_source_hlr_image_center_arcsec": native_hlr_image_center.detach(),
        "native_source_peak": source.amax(dim=(-2, -1)).detach(),
        "native_bright_core_center_y": center[:, 0].detach(),
        "native_bright_core_center_x": center[:, 1].detach(),
        "native_flux_center_y": flux_center[:, 0].detach(),
        "native_flux_center_x": flux_center[:, 1].detach(),
        "native_brightest_center_y": brightest_center[:, 0].detach(),
        "native_brightest_center_x": brightest_center[:, 1].detach(),
        "native_core_flux_center_offset_pixels": core_flux_offset.detach(),
        "native_core_image_center_offset_pixels": core_image_offset.detach(),
        "native_bright_core_threshold_nonpositive": (core_threshold <= 0).detach(),
        "target_source_hlr_arcsec": native.detach(),
        "realized_source_hlr_arcsec": native.detach(),
        "source_scale_factor": torch.ones_like(native).detach(),
        "source_hlr_relative_error": torch.zeros_like(native).detach(),
        "source_border_flux_fraction": border_fraction.detach(),
        "source_hlr_rescaled": torch.zeros_like(native, dtype=torch.bool).detach(),
    }


def realize_source_hlr(
    source: torch.Tensor,
    *,
    target_hlr_arcsec: torch.Tensor,
    source_fov_arcsec: float,
    correction_iterations: int = 1,
) -> Tuple[torch.Tensor, Mapping[str, torch.Tensor]]:
    if source.ndim != 4 or int(source.shape[1]) != 1:
        raise ValueError(f"source must have shape [B,1,H,W], got {tuple(source.shape)}")
    pixel_scale = float(source_fov_arcsec) / float(int(source.shape[-1]) - 1)
    target = torch.as_tensor(target_hlr_arcsec, dtype=source.dtype, device=source.device).reshape(-1)
    native = half_light_radius(source[:, 0], pixel_scale=pixel_scale)
    if torch.any(~torch.isfinite(native) | (native <= 0.0)):
        raise RuntimeError("source HLR realization requires positive native HLR")
    center = bright_core_centroid_yx(source[:, 0])
    flux_center = flux_centroid_yx(source[:, 0])
    batch_size, _, height, width = source.shape
    flat_index = source[:, 0].clamp_min(0).reshape(batch_size, -1).argmax(dim=1)
    brightest_center = torch.stack(
        (
            torch.div(flat_index, width, rounding_mode="floor").to(source.dtype),
            (flat_index % width).to(source.dtype),
        ),
        dim=1,
    )
    image_center = torch.tensor(
        [(height - 1) / 2.0, (width - 1) / 2.0],
        dtype=source.dtype,
        device=source.device,
    ).view(1, 2).expand(batch_size, 2)
    native_hlr_flux = half_light_radius_about_center(
        source[:, 0], pixel_scale, center_yx=flux_center
    )
    native_hlr_brightest = half_light_radius_about_center(
        source[:, 0], pixel_scale, center_yx=brightest_center
    )
    native_hlr_image_center = half_light_radius_about_center(
        source[:, 0], pixel_scale, center_yx=image_center
    )
    core_flux_offset = torch.linalg.vector_norm(center - flux_center, dim=1)
    core_image_offset = torch.linalg.vector_norm(center - image_center, dim=1)
    keep = max(1, int(round(0.02 * height * width)))
    core_threshold = torch.topk(
        source[:, 0].clamp_min(0).reshape(batch_size, -1), keep, dim=1, sorted=True
    ).values[:, -1]
    total_scale = target / native
    original_peak = source.amax(dim=(-2, -1), keepdim=True).clamp_min(1.0e-12)
    realized = dilate_field_about_center(source, scale_factor=total_scale, center_yx=flux_center)
    # Preserve surface-brightness normalization: interpolation must not silently
    # redefine the meaning of the later source-amplitude scalar.
    new_peak = realized.amax(dim=(-2, -1), keepdim=True).clamp_min(1.0e-12)
    realized = realized * (original_peak / new_peak)
    measured = half_light_radius(realized[:, 0], pixel_scale=pixel_scale)
    for _ in range(int(correction_iterations)):
        correction = target / measured.clamp_min(1.0e-12)
        total_scale = total_scale * correction
        realized = dilate_field_about_center(source, scale_factor=total_scale, center_yx=flux_center)
        new_peak = realized.amax(dim=(-2, -1), keepdim=True).clamp_min(1.0e-12)
        realized = realized * (original_peak / new_peak)
        measured = half_light_radius(realized[:, 0], pixel_scale=pixel_scale)
    border = torch.zeros_like(realized[:, 0], dtype=torch.bool)
    border[:, 0, :] = True; border[:, -1, :] = True; border[:, :, 0] = True; border[:, :, -1] = True
    positive = realized[:, 0].clamp_min(0)
    border_fraction = (positive * border.to(positive.dtype)).sum(dim=(-2, -1)) / positive.sum(dim=(-2, -1)).clamp_min(1e-12)
    return realized, {
        "native_source_hlr_arcsec": native.detach(),
        "native_source_hlr_flux_centroid_arcsec": native_hlr_flux.detach(),
        "native_source_hlr_brightest_pixel_arcsec": native_hlr_brightest.detach(),
        "native_source_hlr_image_center_arcsec": native_hlr_image_center.detach(),
        "native_source_peak": original_peak.reshape(-1).detach(),
        "native_bright_core_center_y": center[:, 0].detach(),
        "native_bright_core_center_x": center[:, 1].detach(),
        "native_flux_center_y": flux_center[:, 0].detach(),
        "native_flux_center_x": flux_center[:, 1].detach(),
        "native_brightest_center_y": brightest_center[:, 0].detach(),
        "native_brightest_center_x": brightest_center[:, 1].detach(),
        "native_core_flux_center_offset_pixels": core_flux_offset.detach(),
        "native_core_image_center_offset_pixels": core_image_offset.detach(),
        "native_bright_core_threshold_nonpositive": (core_threshold <= 0).detach(),
        "target_source_hlr_arcsec": target.detach(),
        "realized_source_hlr_arcsec": measured.detach(),
        "source_scale_factor": total_scale.detach(),
        "source_hlr_relative_error": _relative_error(measured, target).detach(),
        "source_border_flux_fraction": border_fraction.detach(),
        "source_hlr_rescaled": torch.ones_like(measured, dtype=torch.bool).detach(),
    }


def realize_einstein_radius(
    convergence: torch.Tensor,
    *,
    target_er_arcsec: torch.Tensor,
    kappa_fov_arcsec: float,
) -> Tuple[torch.Tensor, Mapping[str, torch.Tensor]]:
    """Realize target ERs by one global multiplicative kappa normalization.

    The convergence grid, FoV, centre, and morphology are invariant.  For the
    maintained mean-convergence ER definition, multiplying kappa by ``a``
    multiplies the entire radial mean-convergence profile by ``a``.  We
    therefore evaluate the native cumulative-mean profile at the requested
    target radius and choose ``a`` so that ``mean(kappa, <R_target) == 1``.
    No spatial resampling is performed and lens light is not part of this
    operation.
    """
    if convergence.ndim != 4 or int(convergence.shape[1]) != 1:
        raise ValueError(f"convergence must have shape [B,1,H,W], got {tuple(convergence.shape)}")
    if not convergence.is_floating_point():
        raise TypeError("convergence must use a floating dtype")
    batch_size, _, height, width = convergence.shape
    if height != width:
        raise ValueError("convergence must use a square fixed lens-plane grid")
    pixel_scale = float(kappa_fov_arcsec) / float(width - 1)
    if not math.isfinite(pixel_scale) or pixel_scale <= 0.0:
        raise ValueError("kappa_fov_arcsec must define a positive finite pixel scale")

    target = torch.as_tensor(
        target_er_arcsec, dtype=convergence.dtype, device=convergence.device
    ).reshape(-1)
    if target.numel() == 1 and batch_size > 1:
        target = target.expand(batch_size)
    if target.numel() != batch_size:
        raise ValueError(
            f"target_er_arcsec must contain one value per convergence map; got {target.numel()} for B={batch_size}"
        )
    if torch.any(~torch.isfinite(target)) or torch.any(target <= 0.0):
        raise ValueError("target_er_arcsec must contain finite positive values")

    kappa_positive = convergence[:, 0].clamp_min(0)
    center = einstein_radius_auto_center_yx(kappa_positive)
    native = einstein_radius_hard(
        kappa_positive, pixel_scale=pixel_scale, center_yx=center
    )
    if torch.any(~torch.isfinite(native) | (native <= 0.0)):
        raise RuntimeError("Einstein-radius realization requires positive native ER")

    try:
        mean_at_target = mean_convergence_at_radius(
            kappa_positive,
            target,
            pixel_scale=pixel_scale,
            center_yx=center,
        )
    except ValueError as exc:
        raise RuntimeError(
            "target Einstein radius cannot be evaluated on the fixed convergence grid"
        ) from exc
    if torch.any(~torch.isfinite(mean_at_target)) or torch.any(mean_at_target <= 0.0):
        bad = torch.nonzero(
            (~torch.isfinite(mean_at_target)) | (mean_at_target <= 0.0),
            as_tuple=False,
        ).reshape(-1).tolist()
        raise RuntimeError(
            "cannot normalize convergence to the requested Einstein radius because "
            f"the native mean convergence is non-positive/non-finite at batch indices {bad[:12]}"
        )

    kappa_amplitude_scale = mean_at_target.reciprocal()
    realized = convergence * kappa_amplitude_scale.view(batch_size, 1, 1, 1)
    measured = einstein_radius_hard(
        realized[:, 0], pixel_scale=pixel_scale, center_yx=center
    )
    return realized, {
        "native_einstein_radius_arcsec": native.detach(),
        "target_einstein_radius_arcsec": target.detach(),
        "realized_einstein_radius_arcsec": measured.detach(),
        "kappa_amplitude_scale": kappa_amplitude_scale.detach(),
        "einstein_radius_relative_error": _relative_error(measured, target).detach(),
    }


def solve_peak_contrast_amplitudes(
    *,
    unit_source_peak: torch.Tensor,
    unit_lens_light_peak: torch.Tensor,
    target_log10_contrast: torch.Tensor,
    amplitude_percentile: torch.Tensor,
    config: Any,
) -> Mapping[str, torch.Tensor]:
    """Draw source amplitude independently and derive lens-light amplitude exactly.

    Source amplitude is the only bounded nuisance amplitude in the population
    model.  Lens-light amplitude has no scientific support bound; it is the
    positive finite value required to realize the immutable target peak
    contrast for the chosen source/lens morphology pair.
    """
    cfg = resolve_mock_population_config(config)
    source_peak = torch.as_tensor(unit_source_peak, dtype=torch.float64).reshape(-1)
    lens_peak = torch.as_tensor(unit_lens_light_peak, dtype=torch.float64).reshape(-1)
    target_log = torch.as_tensor(target_log10_contrast, dtype=torch.float64).reshape(-1)
    percentile = torch.as_tensor(amplitude_percentile, dtype=torch.float64).reshape(-1)
    if not (source_peak.numel() == lens_peak.numel() == target_log.numel() == percentile.numel()):
        raise ValueError("peak/amplitude target vectors must have the same length")
    if torch.any(~torch.isfinite(source_peak)) or torch.any(source_peak <= 0.0):
        raise RuntimeError("unit source peaks must be finite and positive")
    if torch.any(~torch.isfinite(lens_peak)) or torch.any(lens_peak <= 0.0):
        raise RuntimeError("unit lens-light peaks must be finite and positive")
    if torch.any(~torch.isfinite(target_log)):
        raise RuntimeError("target log10 peak contrast must be finite")
    if torch.any(~torch.isfinite(percentile)) or torch.any((percentile < 0.0) | (percentile > 1.0)):
        raise ValueError("amplitude_percentile must lie in [0,1]")

    source_lo = torch.full_like(percentile, float(cfg.source_amplitude_min))
    source_hi = torch.full_like(percentile, float(cfg.source_amplitude_max))
    source_amplitude = source_lo + percentile * (source_hi - source_lo)
    contrast = torch.pow(torch.tensor(10.0, dtype=torch.float64), target_log)
    unit_peak_ratio = source_peak / lens_peak
    lens_light_amplitude = source_amplitude * unit_peak_ratio / contrast
    if torch.any(~torch.isfinite(lens_light_amplitude)) or torch.any(lens_light_amplitude <= 0.0):
        bad = torch.nonzero(
            (~torch.isfinite(lens_light_amplitude)) | (lens_light_amplitude <= 0.0),
            as_tuple=False,
        ).reshape(-1).tolist()
        raise RuntimeError(
            "derived lens-light amplitude is non-positive or non-finite for batch indices "
            f"{bad[:12]}"
        )

    realized = source_amplitude * source_peak / (lens_light_amplitude * lens_peak)
    return {
        "unit_source_peak": source_peak.to(dtype=torch.float32),
        "unit_lens_light_peak": lens_peak.to(dtype=torch.float32),
        "unit_peak_ratio": unit_peak_ratio.to(dtype=torch.float32),
        "source_amplitude_support_min": source_lo.to(dtype=torch.float32),
        "source_amplitude_support_max": source_hi.to(dtype=torch.float32),
        "source_amplitude": source_amplitude.to(dtype=torch.float32).view(-1, 1, 1, 1),
        "lens_light_amplitude": lens_light_amplitude.to(dtype=torch.float32).view(-1, 1, 1, 1),
        "realized_log10_peak_contrast": torch.log10(realized).to(dtype=torch.float32),
    }
