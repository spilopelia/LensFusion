"""Measurement-space likelihood energies for strong-lensing inference.

This module owns only measurement statistics.  The strong-lensing operator
remains responsible for ray tracing, amplitudes, PSF rendering, scientific
pixel weights, and latent-domain semantics.

Legacy likelihood modes intentionally retain their historical numerical
conventions.  ``poisson_gaussian_model_var`` is an explicitly documented
heteroscedastic Gaussian data energy and currently supports only
``loss_mode='original'``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class LikelihoodResult:
    data_energy_vec: torch.Tensor
    reference_variance: Optional[torch.Tensor] = None
    effective_variance: Optional[torch.Tensor] = None
    fixed_variance: Optional[torch.Tensor] = None
    fixed_chi2_vec: Optional[torch.Tensor] = None
    model_chi2_vec: Optional[torch.Tensor] = None
    log_variance_ratio_vec: Optional[torch.Tensor] = None


def _as_like(value, ref: torch.Tensor, *, default=0.0) -> torch.Tensor:
    if value is None:
        value = default
    return torch.as_tensor(value, dtype=ref.dtype, device=ref.device)


def _broadcast_like(value, ref: torch.Tensor, *, name: str) -> torch.Tensor:
    """Broadcast scalar/per-band/per-batch/full tensors to ``ref`` NCHW shape."""
    out = torch.as_tensor(value, dtype=ref.dtype, device=ref.device)
    if out.ndim == 0 or out.numel() == 1:
        return torch.ones_like(ref) * out.reshape(1, 1, 1, 1)
    if out.ndim == 1:
        if int(out.numel()) == int(ref.shape[1]):
            out = out.view(1, int(ref.shape[1]), 1, 1)
        elif int(out.numel()) == int(ref.shape[0]):
            out = out.view(int(ref.shape[0]), 1, 1, 1)
        else:
            raise ValueError(
                f"{name} with shape {tuple(out.shape)} is not broadcastable to "
                f"measurement shape {tuple(ref.shape)}"
            )
    elif out.ndim == 2 and tuple(out.shape) == tuple(ref.shape[:2]):
        out = out.view(int(ref.shape[0]), int(ref.shape[1]), 1, 1)
    elif out.ndim == 2 and tuple(out.shape) == tuple(ref.shape[-2:]):
        out = out.view(1, 1, *out.shape)
    elif out.ndim == 3:
        if tuple(out.shape[-2:]) != tuple(ref.shape[-2:]):
            raise ValueError(
                f"{name} spatial shape {tuple(out.shape[-2:])} does not match "
                f"measurement shape {tuple(ref.shape[-2:])}"
            )
        if int(out.shape[0]) in {1, int(ref.shape[1])}:
            out = out.unsqueeze(0)
        elif int(out.shape[0]) == int(ref.shape[0]) and int(ref.shape[1]) == 1:
            out = out.unsqueeze(1)
        else:
            raise ValueError(
                f"Ambiguous {name} shape {tuple(out.shape)} for measurement "
                f"shape {tuple(ref.shape)}"
            )
    elif out.ndim != 4:
        raise ValueError(
            f"{name} must be scalar or rank 1-4, got shape {tuple(out.shape)}"
        )

    if tuple(out.shape[-2:]) != tuple(ref.shape[-2:]) and tuple(out.shape[-2:]) != (1, 1):
        raise ValueError(
            f"{name} spatial shape {tuple(out.shape[-2:])} does not match "
            f"measurement shape {tuple(ref.shape[-2:])}"
        )
    if int(out.shape[0]) == 1 and int(ref.shape[0]) > 1:
        out = out.expand(int(ref.shape[0]), *out.shape[1:])
    elif int(out.shape[0]) != int(ref.shape[0]):
        raise ValueError(
            f"{name} batch size {int(out.shape[0])} does not match {int(ref.shape[0])}"
        )
    if int(out.shape[1]) == 1 and int(ref.shape[1]) > 1:
        out = out.expand(int(out.shape[0]), int(ref.shape[1]), *out.shape[-2:])
    elif int(out.shape[1]) != int(ref.shape[1]):
        raise ValueError(
            f"{name} channel size {int(out.shape[1])} does not match {int(ref.shape[1])}"
        )
    if tuple(out.shape[-2:]) == (1, 1):
        out = out.expand(*out.shape[:2], *ref.shape[-2:])
    return out


def reference_variance_like(
    noise_err,
    ref: torch.Tensor,
    *,
    noise_err_is_variance: bool,
    variance_floor: float,
) -> torch.Tensor:
    if noise_err is None:
        raise ValueError("A reference noise map is required for variance-map likelihoods")
    var = _broadcast_like(noise_err, ref, name="noise_err")
    if not bool(noise_err_is_variance):
        var = var.square()
    if not bool(torch.isfinite(var).all()):
        raise ValueError("Reference variance must be finite")
    floor = float(variance_floor)
    if not torch.isfinite(torch.tensor(floor)) or floor <= 0.0:
        raise ValueError(f"variance_floor must be finite and positive, got {variance_floor!r}")
    if bool((var <= 0).any()):
        raise ValueError("Reference variance must be positive everywhere after observation sanitization")
    return torch.clamp(var, min=floor)


def infer_fixed_variance(
    observation: torch.Tensor,
    reference_variance: torch.Tensor,
    *,
    exposure_time,
    noise_correlation_factor,
    valid_pixel_mask,
    negative_tolerance: float,
) -> torch.Tensor:
    """Infer the model-independent effective variance from the observed image.

    ``reference_variance`` is the supplied effective variance in the science
    image's units.  ``NOISECOR`` is treated as a sigma inflation on the shot
    term only; ``NOISEK`` is deliberately absent because it is an upstream
    units-calibration factor, not a covariance inflation.
    """
    exposure = _broadcast_like(exposure_time, observation, name="exposure_time")
    corr = _broadcast_like(
        noise_correlation_factor,
        observation,
        name="noise_correlation_factor",
    )
    if not bool(torch.isfinite(exposure).all()) or bool((exposure <= 0).any()):
        raise ValueError("Exposure time must be finite and positive")
    if not bool(torch.isfinite(corr).all()) or bool((corr <= 0).any()):
        raise ValueError("NOISECOR must be finite and positive")

    observed_shot = corr.square() * torch.clamp(observation, min=0.0) / exposure
    fixed = reference_variance - observed_shot

    valid = _broadcast_like(valid_pixel_mask, observation, name="valid_pixel_mask") > 0
    if not bool(valid.any()):
        raise ValueError("No valid pixels remain for model-variance likelihood calibration")
    selected = fixed[valid]
    if not bool(torch.isfinite(selected).all()):
        raise ValueError("Inferred fixed variance is non-finite on valid pixels")

    tolerance = float(negative_tolerance)
    if not torch.isfinite(torch.tensor(tolerance)) or tolerance < 0.0:
        raise ValueError(
            f"negative_fixed_variance_tolerance must be finite and non-negative, got {negative_tolerance!r}"
        )
    if bool((selected < -tolerance).any()):
        min_value = float(selected.min().detach().cpu())
        count = int((selected < -tolerance).sum().item())
        raise ValueError(
            "Observed shot variance exceeds the supplied reference variance on "
            f"{count} valid pixel(s); minimum inferred fixed variance={min_value:.6g}. "
            "The infer_from_total decomposition is not valid for this observation."
        )
    fixed = torch.where(fixed < 0.0, torch.zeros_like(fixed), fixed)
    return fixed


def fixed_plus_signal_variance(
    signal: torch.Tensor,
    *,
    fixed_variance,
    signal_variance_coefficient,
    variance_floor: float,
) -> torch.Tensor:
    """Evaluate ``V = V_fixed + alpha * max(signal, 0)`` on an NCHW signal.

    This is the shared scientific primitive used by the calibrated observation
    model-variance likelihood and by reconstruction-replay noise generation.
    Callers own how ``V_fixed`` and ``alpha`` are calibrated.
    """

    fixed = _broadcast_like(fixed_variance, signal, name="fixed_variance")
    coefficient = _broadcast_like(
        signal_variance_coefficient,
        signal,
        name="signal_variance_coefficient",
    )
    if not bool(torch.isfinite(fixed).all()) or bool((fixed < 0).any()):
        raise ValueError("Fixed variance must be finite and non-negative")
    if not bool(torch.isfinite(coefficient).all()) or bool((coefficient < 0).any()):
        raise ValueError("Signal variance coefficient must be finite and non-negative")
    floor = float(variance_floor)
    if not torch.isfinite(torch.tensor(floor)) or floor <= 0.0:
        raise ValueError(f"variance_floor must be finite and positive, got {variance_floor!r}")
    return torch.clamp(
        fixed + coefficient * torch.clamp(signal, min=0.0),
        min=floor,
    )


def model_dependent_variance(
    prediction: torch.Tensor,
    *,
    fixed_variance,
    exposure_time,
    noise_correlation_factor,
    variance_floor: float,
) -> torch.Tensor:
    exposure = _broadcast_like(exposure_time, prediction, name="exposure_time")
    corr = _broadcast_like(
        noise_correlation_factor,
        prediction,
        name="noise_correlation_factor",
    )
    if not bool(torch.isfinite(exposure).all()) or bool((exposure <= 0).any()):
        raise ValueError("Exposure time must be finite and positive")
    if not bool(torch.isfinite(corr).all()) or bool((corr <= 0).any()):
        raise ValueError("NOISECOR must be finite and positive")

    # Keep prediction attached to autograd: the derivative through this term is
    # the scientific reason for introducing this likelihood.
    coefficient = corr.square() / exposure
    return fixed_plus_signal_variance(
        prediction,
        fixed_variance=fixed_variance,
        signal_variance_coefficient=coefficient,
        variance_floor=variance_floor,
    )


def evaluate_data_energy(
    *,
    noise_type: str,
    prediction: torch.Tensor,
    observation: torch.Tensor,
    pixel_weight: torch.Tensor,
    loss_mode: str,
    eps: float,
    noise_err=None,
    noise_err_is_variance: bool = False,
    poisson_rate=1.0,
    poisson_obs_in_count_space: bool = False,
    poisson_background_counts=0.0,
    poisson_var_floor=0.0,
    poisson_extra_var=0.0,
    poisson_surrogate_fix: bool = False,
    model_variance_exposure_time=None,
    model_variance_noise_correlation_factor=None,
    model_variance_fixed_variance=None,
    model_variance_variance_floor: float = 1.0e-12,
) -> LikelihoodResult:
    """Evaluate one per-sample measurement data energy.

    Existing modes intentionally preserve their prior definitions.  The new
    ``poisson_gaussian_model_var`` energy is

        sum w * [ (d-m)^2 / V(m) + log(V(m)/V_ref) ]

    and is therefore a Gaussian-family 2*NLL up to a model-independent constant.
    """
    mode = str(noise_type or "gaussian").strip().lower()
    residual = prediction - observation
    weight = _broadcast_like(pixel_weight, prediction, name="pixel_weight")

    def sum_per_sample(x: torch.Tensor) -> torch.Tensor:
        return x.flatten(1).sum(-1)

    def data_loss_from_weighted_sq(weighted_sq: torch.Tensor) -> torch.Tensor:
        if loss_mode == "original":
            return sum_per_sample(weighted_sq)
        if loss_mode == "dps":
            return torch.sqrt(sum_per_sample(weighted_sq) + float(eps))
        raise ValueError(f"Unknown loss_mode={loss_mode!r}. Use 'original' or 'dps'.")

    if mode == "gaussian":
        return LikelihoodResult(
            data_energy_vec=data_loss_from_weighted_sq(weight * residual.square())
        )

    if mode == "gaussian_varmap":
        if noise_err is None:
            raise ValueError("noise_type='gaussian_varmap' requires self.noise_err to be set.")
        # Preserve the historical gaussian_varmap behavior exactly: unlike the
        # new calibrated model-variance path, legacy variance maps are clamped
        # rather than subjected to stricter observational validation here.
        ref_var = _broadcast_like(noise_err, prediction, name="noise_err")
        if not bool(noise_err_is_variance):
            ref_var = ref_var.square()
        ref_var = torch.clamp(ref_var, min=float(eps))
        fixed_chi2 = sum_per_sample(weight * residual.square() / ref_var)
        data_vec = fixed_chi2 if loss_mode == "original" else torch.sqrt(fixed_chi2 + float(eps))
        if loss_mode not in {"original", "dps"}:
            raise ValueError(f"Unknown loss_mode={loss_mode!r}. Use 'original' or 'dps'.")
        return LikelihoodResult(
            data_energy_vec=data_vec,
            reference_variance=ref_var,
            effective_variance=ref_var,
            fixed_chi2_vec=fixed_chi2,
            model_chi2_vec=fixed_chi2,
            log_variance_ratio_vec=torch.zeros_like(fixed_chi2),
        )

    if mode == "poisson_exact":
        rate = torch.clamp(_as_like(poisson_rate, prediction, default=1.0), min=float(eps))
        bg = _as_like(poisson_background_counts, prediction, default=0.0)
        mu = torch.clamp(prediction, min=0.0)
        lam = torch.clamp(rate * mu + bg, min=float(eps))
        if bool(poisson_obs_in_count_space):
            k = torch.clamp(observation, min=0.0)
        else:
            k = torch.clamp(rate * observation, min=0.0)
        return LikelihoodResult(
            data_energy_vec=sum_per_sample(weight * (lam - k * torch.log(lam)))
        )

    if mode == "poisson_surrogate":
        rate = torch.clamp(_as_like(poisson_rate, prediction, default=1.0), min=float(eps))
        bg = torch.clamp(
            _as_like(poisson_background_counts, prediction, default=0.0),
            min=0.0,
        )
        extra_var = torch.clamp(
            _as_like(poisson_extra_var, prediction, default=0.0),
            min=0.0,
        )
        var_floor = torch.clamp(
            _as_like(poisson_var_floor, prediction, default=0.0),
            min=float(eps),
        )
        mu = torch.clamp(prediction, min=0.0)
        if bool(poisson_obs_in_count_space):
            k = torch.clamp(observation, min=0.0)
            lam = torch.clamp(rate * mu + bg, min=float(eps))
            raw_var_sur = k + extra_var
            var_floor_count = rate.square() * var_floor
            var_sur = torch.clamp(raw_var_sur, min=var_floor_count)
            resid = k - lam
        else:
            mu_flux = mu + bg / rate
            raw_var_sur = torch.clamp(observation, min=0.0) / rate + extra_var / rate.square()
            var_sur = torch.clamp(raw_var_sur, min=var_floor)
            resid = observation - mu_flux
        if bool(poisson_surrogate_fix):
            var_sur = var_floor
        return LikelihoodResult(
            data_energy_vec=data_loss_from_weighted_sq(weight * resid.square() / var_sur)
        )

    if mode == "poisson_gaussian_model_var":
        if loss_mode != "original":
            raise ValueError(
                "noise_type='poisson_gaussian_model_var' currently requires loss_mode='original'"
            )
        ref_var = reference_variance_like(
            noise_err,
            prediction,
            noise_err_is_variance=noise_err_is_variance,
            variance_floor=model_variance_variance_floor,
        )
        if model_variance_fixed_variance is None:
            raise ValueError(
                "noise_type='poisson_gaussian_model_var' requires calibrated fixed variance"
            )
        if model_variance_exposure_time is None:
            raise ValueError(
                "noise_type='poisson_gaussian_model_var' requires exposure time"
            )
        if model_variance_noise_correlation_factor is None:
            raise ValueError(
                "noise_type='poisson_gaussian_model_var' requires NOISECOR"
            )
        fixed = _broadcast_like(
            model_variance_fixed_variance,
            prediction,
            name="model_variance_fixed_variance",
        )
        model_var = model_dependent_variance(
            prediction,
            fixed_variance=fixed,
            exposure_time=model_variance_exposure_time,
            noise_correlation_factor=model_variance_noise_correlation_factor,
            variance_floor=model_variance_variance_floor,
        )
        fixed_chi2 = sum_per_sample(weight * residual.square() / ref_var)
        model_chi2 = sum_per_sample(weight * residual.square() / model_var)
        log_ratio = sum_per_sample(weight * torch.log(model_var / ref_var))
        return LikelihoodResult(
            data_energy_vec=model_chi2 + log_ratio,
            reference_variance=ref_var,
            effective_variance=model_var,
            fixed_variance=fixed,
            fixed_chi2_vec=fixed_chi2,
            model_chi2_vec=model_chi2,
            log_variance_ratio_vec=log_ratio,
        )

    raise ValueError(
        f"Unknown noise_type={mode!r}. Use one of: 'gaussian', 'gaussian_varmap', "
        "'poisson_exact', 'poisson_surrogate', 'poisson_gaussian_model_var'."
    )
