"""Ordinary-mock measurement noise models.

The maintained observation/replay likelihood consumes an explicit per-pixel
sigma map with ``noise_type='gaussian_varmap'`` and sampler ``tau=1``.  This
module gives ordinary synthetic mocks the same statistical contract without
coupling them to observation-specific FITS calibration.

The historical capped mode parameterizes alpha by sigma at the clip intensity.
The maintained SLACS-like mode draws background sigma and alpha directly and uses
V(I) = sigma_bg^2 + alpha * max(I, 0), with no upper cap. Noise realization and
fixed variance-map likelihood ownership are shared by both modes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import math
import torch

from forward_operator.likelihoods import fixed_plus_signal_variance
from utils.pixel_validity import attach_measurement_context
from utils.reproducibility import cpu_per_sample_standard_normal, cpu_per_sample_uniform


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


@dataclass(frozen=True)
class MockNoiseConfig:
    mode: str = "legacy_gaussian"
    background_sigma: float = 0.008
    background_sigma_mode: str = "fixed"
    background_sigma_min: float = 0.007
    background_sigma_max: float = 0.010
    signal_variance_coefficient_mode: str = "fixed"
    signal_variance_coefficient_value: float = 0.00045
    signal_variance_coefficient_min: float = 0.00035
    signal_variance_coefficient_max: float = 0.00055
    peak_sigma_mode: str = "fixed"
    peak_sigma_value: float = 0.020
    peak_sigma_min: float = 0.015
    peak_sigma_max: float = 0.025
    intensity_clip: float = 0.5
    variance_floor: float = 1.0e-12

    @property
    def uses_variance_map(self) -> bool:
        return self.mode in {"fixed_plus_clipped_signal_gaussian", "fixed_plus_signal_gaussian"}


def resolve_mock_noise_config(config: Any) -> MockNoiseConfig:
    resolved = MockNoiseConfig(
        mode=str(_cfg_get(config, "mode", "legacy_gaussian") or "legacy_gaussian").strip().lower(),
        background_sigma_mode=str(_cfg_get(config, "background_sigma_mode", "fixed")).strip().lower(),
        background_sigma_min=float(_cfg_get(config, "background_sigma_min", 0.007)),
        background_sigma_max=float(_cfg_get(config, "background_sigma_max", 0.010)),
        signal_variance_coefficient_mode=str(_cfg_get(config, "signal_variance_coefficient_mode", "fixed")).strip().lower(),
        signal_variance_coefficient_value=float(_cfg_get(config, "signal_variance_coefficient_value", 0.00045)),
        signal_variance_coefficient_min=float(_cfg_get(config, "signal_variance_coefficient_min", 0.00035)),
        signal_variance_coefficient_max=float(_cfg_get(config, "signal_variance_coefficient_max", 0.00055)),
        background_sigma=float(_cfg_get(config, "background_sigma", 0.008)),
        peak_sigma_mode=str(_cfg_get(config, "peak_sigma_mode", "fixed") or "fixed").strip().lower(),
        peak_sigma_value=float(_cfg_get(config, "peak_sigma_value", 0.020)),
        peak_sigma_min=float(_cfg_get(config, "peak_sigma_min", 0.015)),
        peak_sigma_max=float(_cfg_get(config, "peak_sigma_max", 0.025)),
        intensity_clip=float(_cfg_get(config, "intensity_clip", 0.5)),
        variance_floor=float(_cfg_get(config, "variance_floor", 1.0e-12)),
    )
    if resolved.mode not in {"legacy_gaussian", "fixed_plus_clipped_signal_gaussian", "fixed_plus_signal_gaussian"}:
        raise ValueError(
            "mock_noise.mode must be 'legacy_gaussian' or "
            "'fixed_plus_clipped_signal_gaussian' or 'fixed_plus_signal_gaussian'"
        )
    if resolved.peak_sigma_mode not in {"fixed", "uniform"}:
        raise ValueError("mock_noise.peak_sigma_mode must be 'fixed' or 'uniform'")
    numeric_positive = {
        "background_sigma": resolved.background_sigma,
        "peak_sigma_value": resolved.peak_sigma_value,
        "peak_sigma_min": resolved.peak_sigma_min,
        "peak_sigma_max": resolved.peak_sigma_max,
        "intensity_clip": resolved.intensity_clip,
        "variance_floor": resolved.variance_floor,
    }
    for name, value in numeric_positive.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"mock_noise.{name} must be finite and positive, got {value!r}")
    if resolved.peak_sigma_min > resolved.peak_sigma_max:
        raise ValueError("mock_noise.peak_sigma_min must be <= peak_sigma_max")
    if resolved.mode == "fixed_plus_signal_gaussian":
        for prefix in ("background_sigma", "signal_variance_coefficient"):
            if getattr(resolved, prefix + "_mode") not in {"fixed", "uniform"}:
                raise ValueError(f"mock_noise.{prefix}_mode must be fixed or uniform")
            for suffix in ("_min", "_max"):
                value = getattr(resolved, prefix + suffix)
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"mock_noise.{prefix}{suffix} must be finite and positive")
            if getattr(resolved, prefix + "_min") > getattr(resolved, prefix + "_max"):
                raise ValueError(f"mock_noise.{prefix}_min must be <= {prefix}_max")
        if not math.isfinite(resolved.signal_variance_coefficient_value) or resolved.signal_variance_coefficient_value <= 0:
            raise ValueError("mock_noise.signal_variance_coefficient_value must be finite and positive")
    if resolved.mode == "fixed_plus_clipped_signal_gaussian":
        if resolved.peak_sigma_value < resolved.background_sigma:
            raise ValueError("mock_noise.peak_sigma_value must be >= background_sigma")
        if resolved.peak_sigma_min < resolved.background_sigma:
            raise ValueError("mock_noise.peak_sigma_min must be >= background_sigma")
    return resolved


def sample_mock_noise_parameters(
    batch_size: int,
    *,
    config: Any,
    device,
    dtype: torch.dtype,
    generator: Optional[torch.Generator] = None,
    randomness_policy: str = "legacy_device_stream",
    base_seed: Optional[int] = None,
    global_sample_indices=None,
) -> Dict[str, torch.Tensor]:
    """Sample one noise-model parameter set per physical mock system."""

    cfg = resolve_mock_noise_config(config)
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    if cfg.mode == "fixed_plus_signal_gaussian":
        def draw(prefix, fixed_value):
            if getattr(cfg, prefix + "_mode") == "fixed":
                return torch.full((batch_size, 1, 1, 1), fixed_value, device=device, dtype=dtype)
            policy = str(randomness_policy or "legacy_device_stream").strip().lower()
            if policy == "cpu_per_sample_v1":
                if base_seed is None or global_sample_indices is None:
                    raise ValueError("cpu_per_sample_v1 requires base_seed and global_sample_indices")
                # Independent semantic streams; old capped draws retain their original key.
                u = cpu_per_sample_uniform(base_seed=int(base_seed),
                    purpose="mock_noise_" + prefix, global_sample_indices=global_sample_indices,
                    sample_shape=(1, 1, 1), dtype=dtype).to(device=device)
                if u.shape[0] != batch_size:
                    raise ValueError("global_sample_indices must match batch_size")
            elif policy == "legacy_device_stream":
                u = torch.rand((batch_size, 1, 1, 1), device=device, dtype=dtype, generator=generator)
            else:
                raise ValueError(f"Unsupported mock randomness policy {policy!r}")
            lo, hi = getattr(cfg, prefix + "_min"), getattr(cfg, prefix + "_max")
            return lo + (hi - lo) * u
        return {
            "background_sigma": draw("background_sigma", cfg.background_sigma),
            "signal_variance_coefficient": draw("signal_variance_coefficient", cfg.signal_variance_coefficient_value),
        }

    if cfg.peak_sigma_mode == "uniform":
        policy = str(randomness_policy or "legacy_device_stream").strip().lower()
        if policy == "cpu_per_sample_v1":
            if base_seed is None or global_sample_indices is None:
                raise ValueError(
                    "cpu_per_sample_v1 mock-noise parameter draws require base_seed and global_sample_indices"
                )
            u = cpu_per_sample_uniform(
                base_seed=int(base_seed),
                purpose="mock_noise_parameters",
                global_sample_indices=global_sample_indices,
                sample_shape=(1, 1, 1),
                dtype=dtype,
            ).to(device=device)
        elif policy == "legacy_device_stream":
            u = torch.rand(
                (batch_size, 1, 1, 1),
                device=device,
                dtype=dtype,
                generator=generator,
            )
        else:
            raise ValueError(f"Unsupported mock randomness policy {policy!r}")
        peak_sigma = cfg.peak_sigma_min + (cfg.peak_sigma_max - cfg.peak_sigma_min) * u
    else:
        peak_sigma = torch.full(
            (batch_size, 1, 1, 1),
            cfg.peak_sigma_value,
            device=device,
            dtype=dtype,
        )

    background_sigma = torch.full_like(peak_sigma, cfg.background_sigma)
    alpha = (peak_sigma.square() - background_sigma.square()) / float(cfg.intensity_clip)
    alpha = torch.clamp(alpha, min=0.0)
    return {
        "background_sigma": background_sigma,
        "peak_sigma": peak_sigma,
        "signal_variance_coefficient": alpha,
    }


def build_mock_sigma_map(
    clean_measurement: torch.Tensor,
    *,
    config: Any,
    parameters: Optional[Mapping[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """Construct the per-pixel sigma map for one clean NCHW mock measurement."""

    cfg = resolve_mock_noise_config(config)
    if clean_measurement.ndim != 4:
        raise ValueError(
            "clean_measurement must be NCHW for mock-noise construction, got "
            f"shape={tuple(clean_measurement.shape)}"
        )
    if not cfg.uses_variance_map:
        raise ValueError("build_mock_sigma_map requires a signal-dependent variance-map mode")
    if parameters is None:
        parameters = sample_mock_noise_parameters(
            int(clean_measurement.shape[0]),
            config=cfg,
            device=clean_measurement.device,
            dtype=clean_measurement.dtype,
        )

    background_sigma = torch.as_tensor(
        parameters["background_sigma"],
        device=clean_measurement.device,
        dtype=clean_measurement.dtype,
    )
    alpha = torch.as_tensor(
        parameters["signal_variance_coefficient"],
        device=clean_measurement.device,
        dtype=clean_measurement.dtype,
    )
    clipped_signal = torch.clamp(clean_measurement, min=0.0)
    if cfg.mode == "fixed_plus_clipped_signal_gaussian":
        clipped_signal = torch.clamp(clipped_signal, max=float(cfg.intensity_clip))
    variance = fixed_plus_signal_variance(
        clipped_signal,
        fixed_variance=background_sigma.square(),
        signal_variance_coefficient=alpha,
        variance_floor=cfg.variance_floor,
    )
    sigma = torch.sqrt(variance)
    if not bool(torch.isfinite(sigma).all()) or bool((sigma <= 0).any()):
        raise ValueError("mock noise sigma map contains non-finite or non-positive values")
    return sigma


def realize_mock_measurement(
    clean_measurement: torch.Tensor,
    *,
    config: Any,
    parameters: Mapping[str, torch.Tensor],
    generator: Optional[torch.Generator] = None,
    randomness_policy: str = "legacy_device_stream",
    base_seed: Optional[int] = None,
    global_sample_indices=None,
) -> Dict[str, torch.Tensor]:
    """Draw one noisy measurement while retaining its authoritative sigma map."""

    sigma = build_mock_sigma_map(clean_measurement, config=config, parameters=parameters)
    policy = str(randomness_policy or "legacy_device_stream").strip().lower()
    if policy == "cpu_per_sample_v1":
        if base_seed is None or global_sample_indices is None:
            raise ValueError(
                "cpu_per_sample_v1 mock-noise realization requires base_seed and global_sample_indices"
            )
        noise = cpu_per_sample_standard_normal(
            base_seed=int(base_seed),
            purpose="mock_noise_realization",
            global_sample_indices=global_sample_indices,
            sample_shape=tuple(clean_measurement.shape[1:]),
            dtype=clean_measurement.dtype,
        ).to(device=clean_measurement.device)
    elif policy == "legacy_device_stream":
        noise = torch.randn(
            clean_measurement.shape,
            device=clean_measurement.device,
            dtype=clean_measurement.dtype,
            generator=generator,
        )
    else:
        raise ValueError(f"Unsupported mock randomness policy {policy!r}")
    return {
        "measurement": clean_measurement + noise * sigma,
        "sigma": sigma,
    }


def attach_mock_variance_map(operator, *, sigma: torch.Tensor, valid_pixel_mask=None) -> None:
    """Configure an inference operator to consume the supplied mock sigma map."""

    operator.noise_type = "gaussian_varmap"
    if valid_pixel_mask is None:
        valid_pixel_mask = torch.ones_like(sigma, dtype=torch.bool)
    attach_measurement_context(
        operator,
        noise_err=sigma,
        noise_err_is_variance=False,
        valid_pixel_mask=valid_pixel_mask,
    )


def mock_noise_parameters_to_extra_gt(parameters: Optional[Mapping[str, torch.Tensor]]):
    if parameters is None:
        return None
    extra = {
        "mock_noise_background_sigma": parameters["background_sigma"].detach().cpu(),
        "mock_noise_signal_variance_coefficient": parameters[
            "signal_variance_coefficient"
        ].detach().cpu(),
    }

    if "peak_sigma" in parameters:
        extra["mock_noise_peak_sigma"] = parameters["peak_sigma"].detach().cpu()
    return extra
