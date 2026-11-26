"""Inference-only controls for the PnP-DM prior update.

The default policy preserves the repository's original split-Gibbs-style
behavior: the same rho is used by the likelihood coupling and the diffusion
prior, and the denoised state replaces the likelihood state completely.
Alternative modes are explicit diagnostics and must not be described as exact
posterior sampling under the original augmented target.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Mapping, Optional, Tuple

import torch


def _cfg_get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(name, default)
    if hasattr(cfg, name):
        return getattr(cfg, name)
    try:
        return cfg[name]
    except Exception:
        return default


def _normalize_choice(value, *, name: str, allowed) -> str:
    normalized = str(value).strip().lower()
    if normalized not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"{name} must be one of {{{choices}}}; got {value!r}")
    return normalized


def _unit_interval(value, *, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be finite and lie in [0, 1]; got {value!r}")
    return value


def _positive_finite(value, *, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive; got {value!r}")
    return value


def _optional_nonnegative_int(value, *, name: str) -> Optional[int]:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer or null; got {value!r}") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be non-negative")
    return parsed


def _optional_nonnegative_float(value, *, name: str) -> Optional[float]:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative number or null; got {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return parsed


def schedule_value(iter_type, initial, decay_rate, minimum, iteration) -> float:
    """Evaluate the scalar schedule used by PnP-DM rho/eta controls."""
    iter_type = _normalize_choice(
        iter_type,
        name="schedule type",
        allowed={"constant", "exponential", "linear", "quadratic", "logarithmic"},
    )
    initial = _positive_finite(initial, name="schedule initial value")
    minimum = _positive_finite(minimum, name="schedule minimum")
    decay_rate = float(decay_rate)
    if not math.isfinite(decay_rate):
        raise ValueError(f"schedule decay_rate must be finite; got {decay_rate!r}")
    iteration = int(iteration)
    if iteration < 0:
        raise ValueError(f"schedule iteration must be non-negative; got {iteration}")

    if iter_type == "constant":
        value = initial
    elif iter_type == "exponential":
        value = initial * (decay_rate ** iteration)
    elif iter_type == "linear":
        value = initial - decay_rate * iteration
    elif iter_type == "quadratic":
        value = initial - decay_rate * (iteration ** 2)
    else:
        value = initial - decay_rate * math.log1p(iteration)
    return max(float(value), minimum)


@dataclass(frozen=True)
class PnPDMUpdatePolicy:
    """Explicit prior-update and denoiser-noise policy for PnP-DM."""

    prior_update_mode: str = "full"
    prior_blend_source: float = 1.0
    prior_blend_lens: float = 1.0
    denoiser_rho_mode: str = "shared"
    denoiser_rho_type: str = "exponential"
    denoiser_rho: float = 0.3
    denoiser_rho_decay_rate: float = 0.9
    denoiser_rho_min: float = 0.03
    lens_light_freeze_mode: str = "none"
    lens_light_freeze_after_iterations: Optional[int] = None
    lens_light_freeze_snapshot: str = "prior_x"
    lens_light_freeze_center_update_mode: str = "none"
    lens_light_freeze_center_radius_pixels: Optional[float] = None

    @classmethod
    def from_config(cls, cfg) -> "PnPDMUpdatePolicy":
        policy = cls(
            prior_update_mode=_normalize_choice(
                _cfg_get(cfg, "prior_update_mode", "full"),
                name="pnpdm_update_config.prior_update_mode",
                allowed={"full", "relaxed"},
            ),
            prior_blend_source=_unit_interval(
                _cfg_get(cfg, "prior_blend_source", 1.0),
                name="pnpdm_update_config.prior_blend_source",
            ),
            prior_blend_lens=_unit_interval(
                _cfg_get(cfg, "prior_blend_lens", 1.0),
                name="pnpdm_update_config.prior_blend_lens",
            ),
            denoiser_rho_mode=_normalize_choice(
                _cfg_get(cfg, "denoiser_rho_mode", "shared"),
                name="pnpdm_update_config.denoiser_rho_mode",
                allowed={"shared", "separate"},
            ),
            denoiser_rho_type=_normalize_choice(
                _cfg_get(cfg, "denoiser_rho_type", "exponential"),
                name="pnpdm_update_config.denoiser_rho_type",
                allowed={"constant", "exponential", "linear", "quadratic", "logarithmic"},
            ),
            denoiser_rho=_positive_finite(
                _cfg_get(cfg, "denoiser_rho", 0.3),
                name="pnpdm_update_config.denoiser_rho",
            ),
            denoiser_rho_decay_rate=float(
                _cfg_get(cfg, "denoiser_rho_decay_rate", 0.9)
            ),
            denoiser_rho_min=_positive_finite(
                _cfg_get(cfg, "denoiser_rho_min", 0.03),
                name="pnpdm_update_config.denoiser_rho_min",
            ),
            lens_light_freeze_mode=_normalize_choice(
                _cfg_get(cfg, "lens_light_freeze_mode", "none"),
                name="pnpdm_update_config.lens_light_freeze_mode",
                allowed={"none", "start", "rho_floor", "after_iterations"},
            ),
            lens_light_freeze_after_iterations=_optional_nonnegative_int(
                _cfg_get(cfg, "lens_light_freeze_after_iterations", None),
                name="pnpdm_update_config.lens_light_freeze_after_iterations",
            ),
            lens_light_freeze_snapshot=_normalize_choice(
                _cfg_get(cfg, "lens_light_freeze_snapshot", "prior_x"),
                name="pnpdm_update_config.lens_light_freeze_snapshot",
                allowed={"prior_x", "likelihood_z"},
            ),
            lens_light_freeze_center_update_mode=_normalize_choice(
                _cfg_get(cfg, "lens_light_freeze_center_update_mode", "none"),
                name="pnpdm_update_config.lens_light_freeze_center_update_mode",
                allowed={"none", "likelihood_only", "likelihood_and_prior"},
            ),
            lens_light_freeze_center_radius_pixels=_optional_nonnegative_float(
                _cfg_get(cfg, "lens_light_freeze_center_radius_pixels", None),
                name="pnpdm_update_config.lens_light_freeze_center_radius_pixels",
            ),
        )
        if not math.isfinite(policy.denoiser_rho_decay_rate):
            raise ValueError(
                "pnpdm_update_config.denoiser_rho_decay_rate must be finite"
            )
        if policy.prior_update_mode == "full" and (
            policy.prior_blend_source != 1.0 or policy.prior_blend_lens != 1.0
        ):
            raise ValueError(
                "prior_blend_source/prior_blend_lens must both equal 1.0 when "
                "prior_update_mode='full'; use prior_update_mode='relaxed' to blend"
            )
        if policy.lens_light_freeze_mode == "after_iterations":
            if policy.lens_light_freeze_after_iterations is None:
                raise ValueError(
                    "pnpdm_update_config.lens_light_freeze_after_iterations is required "
                    "when lens_light_freeze_mode='after_iterations'"
                )
        elif policy.lens_light_freeze_after_iterations is not None:
            raise ValueError(
                "pnpdm_update_config.lens_light_freeze_after_iterations is only valid "
                "when lens_light_freeze_mode='after_iterations'"
            )
        if (
            policy.lens_light_freeze_mode == "none"
            and policy.lens_light_freeze_snapshot != "prior_x"
        ):
            raise ValueError(
                "pnpdm_update_config.lens_light_freeze_snapshot is only meaningful "
                "when lens_light_freeze_mode is active"
            )
        if policy.lens_light_freeze_snapshot == "likelihood_z":
            if policy.lens_light_freeze_mode == "start":
                raise ValueError(
                    "lens_light_freeze_snapshot='likelihood_z' requires at least one "
                    "completed PnP-DM likelihood/MCMC update and cannot be used with "
                    "lens_light_freeze_mode='start'"
                )
            if (
                policy.lens_light_freeze_mode == "after_iterations"
                and policy.lens_light_freeze_after_iterations == 0
            ):
                raise ValueError(
                    "lens_light_freeze_snapshot='likelihood_z' requires "
                    "lens_light_freeze_after_iterations >= 1"
                )
        if policy.lens_light_freeze_center_update_mode == "none":
            if policy.lens_light_freeze_center_radius_pixels is not None:
                raise ValueError(
                    "pnpdm_update_config.lens_light_freeze_center_radius_pixels is only "
                    "valid when lens_light_freeze_center_update_mode is active"
                )
        else:
            if policy.lens_light_freeze_mode == "none":
                raise ValueError(
                    "pnpdm_update_config.lens_light_freeze_center_update_mode requires "
                    "an active lens_light_freeze_mode"
                )
            if policy.lens_light_freeze_center_radius_pixels is None:
                raise ValueError(
                    "pnpdm_update_config.lens_light_freeze_center_radius_pixels is required "
                    "when lens_light_freeze_center_update_mode is active"
                )
        return policy

    @property
    def lens_light_center_updates_enabled(self) -> bool:
        return self.lens_light_freeze_center_update_mode != "none"

    @property
    def lens_light_center_prior_updates_enabled(self) -> bool:
        return self.lens_light_freeze_center_update_mode == "likelihood_and_prior"

    def lens_light_amplitude_runtime_lock_required(self, *, lens_light_frozen: bool) -> bool:
        """Return whether the sampler must hard-lock the lens-light scalar amplitude.

        A complete latent freeze also freezes its scalar normalization.  When the
        configured central region remains active, however, the amplitude follows
        the ordinary PnP-DM amplitude stage policy.  This keeps morphology and
        scalar normalization consistent without overriding an explicit
        ``fit_policy='frozen'`` configuration.
        """
        return bool(lens_light_frozen and not self.lens_light_center_updates_enabled)

    def lens_light_center_update_mask(self, frozen_state: torch.Tensor) -> torch.Tensor:
        """Return a fixed per-sample circular mask around the frozen-state peak.

        The radius is measured in lens-light latent pixels. The spatial peak is
        selected once from the frozen snapshot and therefore cannot drift during
        the conditional refinement.
        """
        if not self.lens_light_center_updates_enabled:
            raise RuntimeError(
                "lens_light_center_update_mask requires an active center-update mode"
            )
        if not torch.is_tensor(frozen_state) or frozen_state.ndim != 4:
            raise ValueError(
                "PnP-DM lens-light center relaxation requires a BCHW tensor"
            )
        radius = float(self.lens_light_freeze_center_radius_pixels)
        batch, channels, height, width = frozen_state.shape
        peak_map = frozen_state.detach().amax(dim=1)
        peak_flat = peak_map.reshape(batch, -1).argmax(dim=1)
        center_y = torch.div(peak_flat, width, rounding_mode="floor")
        center_x = peak_flat.remainder(width)
        yy = torch.arange(height, device=frozen_state.device).view(1, height, 1)
        xx = torch.arange(width, device=frozen_state.device).view(1, 1, width)
        distance_sq = (
            (yy - center_y.view(batch, 1, 1)).to(frozen_state.dtype).square()
            + (xx - center_x.view(batch, 1, 1)).to(frozen_state.dtype).square()
        )
        mask = distance_sq <= (radius * radius + 1.0e-12)
        return mask.unsqueeze(1).expand(batch, channels, height, width)

    @staticmethod
    def merge_lens_light_center(
        current: torch.Tensor,
        frozen_state: torch.Tensor,
        center_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Keep ``current`` inside the center mask and the snapshot outside."""
        if current.shape != frozen_state.shape or center_mask.shape != current.shape:
            raise ValueError(
                "PnP-DM lens-light center merge requires matching state/mask shapes"
            )
        return torch.where(center_mask, current, frozen_state)

    def select_lens_light_freeze_snapshot(
        self,
        *,
        prior_state: torch.Tensor,
        prior_amplitude: torch.Tensor,
        likelihood_state: Optional[torch.Tensor],
        likelihood_amplitude: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return detached state/amplitude tensors for the configured snapshot side."""
        if self.lens_light_freeze_snapshot == "prior_x":
            state = prior_state
            amplitude = prior_amplitude
        else:
            state = likelihood_state
            amplitude = likelihood_amplitude
            if state is None or amplitude is None:
                raise RuntimeError(
                    "lens_light_freeze_snapshot='likelihood_z' requires a completed "
                    "earlier PnP-DM likelihood/MCMC state and its paired amplitude"
                )
        if not torch.is_tensor(state) or not torch.is_tensor(amplitude):
            raise RuntimeError(
                "PnP-DM lens-light freezing requires tensor state and amplitude snapshots"
            )
        return state.clone().detach(), amplitude.clone().detach()

    def lens_light_is_frozen(
        self,
        *,
        iteration: int,
        coupling_rho_lens: float,
        coupling_rho_lens_min: float,
    ) -> bool:
        """Return whether lens light is fully frozen for this outer iteration.

        ``after_iterations=N`` means N complete joint PnP-DM outer updates are
        allowed and the freeze starts at zero-based outer step N.  ``rho_floor``
        freezes at the first outer step whose lens coupling rho has reached its
        configured floor.
        """
        iteration = int(iteration)
        if iteration < 0:
            raise ValueError("PnP-DM outer iteration must be non-negative")
        mode = self.lens_light_freeze_mode
        if mode == "none":
            return False
        if mode == "start":
            return True
        if mode == "after_iterations":
            return iteration >= int(self.lens_light_freeze_after_iterations)
        rho = _positive_finite(coupling_rho_lens, name="lens coupling rho")
        rho_min = _positive_finite(coupling_rho_lens_min, name="lens coupling rho_min")
        tolerance = max(1.0e-12, 1.0e-10 * rho_min)
        return rho <= rho_min + tolerance

    def denoiser_rhos(
        self,
        *,
        iteration: int,
        coupling_rho_source: float,
        coupling_rho_lens: float,
    ) -> Tuple[float, float]:
        """Return (source eta, lens eta) for the diffusion prior step."""
        if self.denoiser_rho_mode == "shared":
            return float(coupling_rho_source), float(coupling_rho_lens)
        eta = schedule_value(
            self.denoiser_rho_type,
            self.denoiser_rho,
            self.denoiser_rho_decay_rate,
            self.denoiser_rho_min,
            iteration,
        )
        return eta, eta

    def apply_prior_update(
        self,
        likelihood_state: Mapping[str, torch.Tensor],
        denoised_state: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Apply full replacement or explicit under-relaxation per semantic block."""
        likelihood_keys = set(likelihood_state)
        denoised_keys = set(denoised_state)
        if likelihood_keys != denoised_keys:
            raise ValueError(
                "PnP-DM prior update requires matching likelihood/denoised semantic keys; "
                f"got {sorted(likelihood_keys)} and {sorted(denoised_keys)}"
            )
        if self.prior_update_mode == "full":
            return {key: denoised_state[key] for key in denoised_state}

        out = {}
        for key in denoised_state:
            beta = self.prior_blend_source if key == "source" else self.prior_blend_lens
            z = likelihood_state[key]
            denoised = denoised_state[key]
            if z.shape != denoised.shape:
                raise ValueError(
                    f"PnP-DM prior update shape mismatch for {key}: "
                    f"{tuple(z.shape)} versus {tuple(denoised.shape)}"
                )
            out[key] = z + beta * (denoised - z)
        return out
