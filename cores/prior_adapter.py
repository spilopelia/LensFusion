"""Semantic prior adapter for strong-lensing source/convergence/lens-light states.

This module is the only place where a coupled lens prior may see a packed
``[convergence, lens_light_channels]`` tensor.  All sampler, MCMC, operator,
regularizer, metric, and plotting code should keep semantic one-channel state
entries instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn


_MODE_ALIASES = {
    "": "none",
    "none": "none",
    "no_light": "none",
    "no-light": "none",
    "nolight": "none",
    "source_convergence": "none",
    "source-convergence": "none",
    "separate": "separate",
    "marginal": "separate",
    "marginals": "separate",
    "coupled": "coupled",
    "joint_lens": "coupled",
    "joint-lens": "coupled",
    "hybrid": "hybrid",
}


def normalize_lens_prior_mode(mode: Optional[str], default: str = "none") -> str:
    raw = default if mode is None else mode
    key = str(raw).strip().lower()
    try:
        return _MODE_ALIASES[key]
    except KeyError as exc:
        valid = "none/no_light, separate, coupled, hybrid"
        raise ValueError(f"Unknown prior mode={raw!r}. Expected one of: {valid}.") from exc


def lens_light_present(mode: Optional[str]) -> bool:
    return normalize_lens_prior_mode(mode) in {"coupled", "separate", "hybrid"}


def coupled_prior_active(mode: Optional[str]) -> bool:
    return normalize_lens_prior_mode(mode) in {"coupled", "hybrid"}


def hybrid_prior_active(mode: Optional[str]) -> bool:
    return normalize_lens_prior_mode(mode) == "hybrid"


def mcmc_variables_for_mode(mode: Optional[str]) -> Tuple[str, ...]:
    mode = normalize_lens_prior_mode(mode)
    if mode == "none":
        return ("source", "convergence")
    return ("source", "convergence", "lens_light")


def _model_in_channels(model) -> Optional[int]:
    if model is None:
        return None
    for attr in ("in_channels", "channels"):
        val = getattr(model, attr, None)
        if val is not None:
            try:
                return int(val)
            except Exception:
                pass
    if hasattr(model, "get_in_shape"):
        try:
            shape = model.get_in_shape()
            if shape is not None and len(shape) >= 1:
                return int(shape[0])
        except Exception:
            pass
    return None



_COUPLED_INPUT_MODES = {"joint", "convergence_only"}


def normalize_coupled_lens_input_mode(mode: Optional[str], default: str = "joint") -> str:
    raw = default if mode is None else mode
    key = str(raw).strip().lower().replace("-", "_")
    aliases = {
        "joint": "joint",
        "coupled": "joint",
        "convergence_only": "convergence_only",
        "kappa_only": "convergence_only",
    }
    try:
        return aliases[key]
    except KeyError as exc:
        raise ValueError(
            f"Unknown coupled lens prior input mode={raw!r}; expected joint or convergence_only."
        ) from exc


class CoupledLensPriorInputView(nn.Module):
    """Fixed joint/kappa-marginal view of one active-mask coupled prior model."""

    def __init__(self, base_model, mode: str = "joint"):
        super().__init__()
        self.base_model = base_model
        self.mode = normalize_coupled_lens_input_mode(mode)
        self.in_channels = _model_in_channels(base_model)
        self.active_channel_mask_channels = int(
            getattr(base_model, "active_channel_mask_channels", 0) or 0
        )
        if self.mode == "convergence_only":
            if self.in_channels is None or int(self.in_channels) < 2:
                raise ValueError("convergence_only coupled prior input requires at least two diffusion channels.")
            if self.active_channel_mask_channels != int(self.in_channels):
                raise ValueError(
                    "convergence_only coupled prior input requires a checkpoint/model trained with "
                    "use_active_channel_mask=True and one active-mask channel per diffusion channel; "
                    f"model has in_channels={self.in_channels}, active_channel_mask_channels={self.active_channel_mask_channels}."
                )

    def _masked_input_and_mode(self, x: torch.Tensor):
        if not torch.is_tensor(x) or x.ndim != 4:
            raise ValueError(
                f"Coupled lens prior input must be [B,C,H,W], got {type(x).__name__} {getattr(x, 'shape', None)}."
            )
        if self.in_channels is not None and int(x.shape[1]) != int(self.in_channels):
            raise ValueError(
                f"Coupled lens prior view expected {self.in_channels} diffusion channels, got {tuple(x.shape)}."
            )
        if self.mode == "joint":
            x_model = x
            if self.active_channel_mask_channels > 0:
                active = x.new_ones((x.shape[0], self.active_channel_mask_channels))
            else:
                active = None
            return x_model, active
        x_model = x.clone()
        x_model[:, 1:] = 0
        active = x.new_zeros((x.shape[0], int(x.shape[1])))
        active[:, 0] = 1
        return x_model, active

    @staticmethod
    def _sigma_sq(sigma, like: torch.Tensor):
        sigma_t = torch.as_tensor(sigma, device=like.device, dtype=like.dtype)
        while sigma_t.ndim < like.ndim:
            sigma_t = sigma_t.reshape(*sigma_t.shape, *([1] * (like.ndim - sigma_t.ndim)))
        return sigma_t ** 2

    def tweedie(self, x, sigma, **kwargs):
        if "active_channel_mask" in kwargs:
            raise ValueError(
                "active_channel_mask is owned by CoupledLensPriorInputView and must not be passed manually."
            )
        x_model, active = self._masked_input_and_mode(x)
        if active is not None:
            kwargs = dict(kwargs)
            kwargs["active_channel_mask"] = active
        return self.base_model.tweedie(x_model, sigma, **kwargs)

    def score(self, x, sigma, **kwargs):
        x_model, _ = self._masked_input_and_mode(x)
        denoised = self.tweedie(x, sigma, **kwargs)
        return (denoised - x_model) / self._sigma_sq(sigma, x_model)

    def forward(self, x, sigma, *args, **kwargs):
        return self.tweedie(x, sigma, **kwargs)

    def get_in_shape(self):
        return self.base_model.get_in_shape()

    def sigma(self, t):
        return self.base_model.sigma(t)

    def sigma_inv(self, sigma):
        return self.base_model.sigma_inv(sigma)

    def round_sigma(self, sigma):
        return self.base_model.round_sigma(sigma)

    @property
    def sigma_min(self):
        return getattr(self.base_model, "sigma_min", None)

    @property
    def sigma_max(self):
        return getattr(self.base_model, "sigma_max", None)

class IndependentSourcePlanePriorView(nn.Module):
    """Apply one existing single-channel source prior independently to P planes."""

    def __init__(self, base_model, plane_count: int):
        super().__init__()
        self.base_model = base_model
        self.plane_count = int(plane_count)
        if self.plane_count < 1:
            raise ValueError("source-plane prior view requires plane_count >= 1")
        got = _model_in_channels(base_model)
        if got is not None and int(got) != 1:
            raise ValueError(
                f"independent source-plane prior requires a one-channel source model, got in_channels={got}"
            )
        self.in_channels = self.plane_count

    def _flatten(self, x):
        if not torch.is_tensor(x) or x.ndim != 4 or int(x.shape[1]) != self.plane_count:
            raise ValueError(
                f"source-plane prior expects [B,{self.plane_count},H,W], got {getattr(x, 'shape', None)}"
            )
        B, P, H, W = x.shape
        return x.reshape(B * P, 1, H, W), B

    def _sigma(self, sigma, batch_size, like):
        if not torch.is_tensor(sigma):
            return sigma
        sig = sigma.to(device=like.device, dtype=like.dtype)
        if sig.ndim == 0 or sig.numel() == 1:
            return sig
        if int(sig.shape[0]) == int(batch_size):
            return sig.repeat_interleave(self.plane_count, dim=0)
        if int(sig.shape[0]) == int(batch_size * self.plane_count):
            return sig
        raise ValueError(
            f"source-plane sigma batch must be 1, B={batch_size}, or B*P={batch_size*self.plane_count}; "
            f"got {tuple(sig.shape)}"
        )

    def _restore(self, y, batch_size):
        if not torch.is_tensor(y) or y.ndim != 4 or int(y.shape[1]) != 1:
            raise ValueError(f"single-channel source prior returned invalid shape {getattr(y, 'shape', None)}")
        return y.reshape(batch_size, self.plane_count, y.shape[-2], y.shape[-1])

    def _call_base_denoise(self, x, sigma, *args, **kwargs):
        """Call either a native prior model or an already-built denoiser view.

        Production source priors expose ``tweedie``/``score`` while the
        repository's PF-ODE and PnP-DM adapters intentionally pass plain
        callables (for example ``Denoiser_EDM`` or a closure).  Source-plane
        independence belongs here, so both interfaces must be supported rather
        than forcing sampler-specific wrappers.
        """
        if hasattr(self.base_model, "tweedie"):
            return self.base_model.tweedie(x, sigma, **kwargs)
        if callable(self.base_model):
            return self.base_model(x, sigma, *args, **kwargs)
        raise AttributeError(
            f"Independent source-plane prior base {type(self.base_model).__name__} "
            "implements neither .tweedie nor a callable denoiser interface."
        )

    def tweedie(self, x, sigma, **kwargs):
        flat, B = self._flatten(x)
        sig = self._sigma(sigma, B, flat)
        return self._restore(self._call_base_denoise(flat, sig, **kwargs), B)

    def score(self, x, sigma, **kwargs):
        flat, B = self._flatten(x)
        sig = self._sigma(sigma, B, flat)
        if hasattr(self.base_model, "score"):
            out = self.base_model.score(flat, sig, **kwargs)
        elif hasattr(self.base_model, "tweedie"):
            x0 = self.base_model.tweedie(flat, sig, **kwargs)
            sig_t = torch.as_tensor(sig, device=flat.device, dtype=flat.dtype)
            while sig_t.ndim < flat.ndim:
                sig_t = sig_t.reshape(*sig_t.shape, *([1] * (flat.ndim - sig_t.ndim)))
            out = (x0 - flat) / (sig_t ** 2)
        else:
            raise AttributeError(
                "A callable-only source-plane denoiser has no score semantics. "
                "Use it through denoise/PF-ODE/PnP-DM, not a score call."
            )
        return self._restore(out, B)

    def forward(self, x, sigma, *args, **kwargs):
        flat, B = self._flatten(x)
        sig = self._sigma(sigma, B, flat)
        return self._restore(self._call_base_denoise(flat, sig, *args, **kwargs), B)

    def get_in_shape(self):
        shape = self.base_model.get_in_shape()
        return (self.plane_count, *tuple(shape)[1:])

    def sigma(self, t):
        return self.base_model.sigma(t)

    def sigma_inv(self, sigma):
        return self.base_model.sigma_inv(sigma)

    def round_sigma(self, sigma):
        return self.base_model.round_sigma(sigma)

    @property
    def sigma_min(self):
        return getattr(self.base_model, "sigma_min", None)

    @property
    def sigma_max(self):
        return getattr(self.base_model, "sigma_max", None)


def wrap_independent_source_plane_prior(base_model, plane_count: Optional[int]):
    if plane_count is None or int(plane_count) == 1:
        # Keep the one-plane control on the exact historical source-prior call
        # path.  The wrapper is only needed when one checkpoint must serve P>1
        # independent semantic source planes.
        return base_model
    if isinstance(base_model, IndependentSourcePlanePriorView):
        if int(base_model.plane_count) != int(plane_count):
            raise ValueError("source-plane prior wrapper count mismatch")
        return base_model
    return IndependentSourcePlanePriorView(base_model, int(plane_count))


def validate_prior_model_channels(
    model_dict: Mapping[str, object], *, bands, mode: Optional[str], source_plane_count: Optional[int] = None
):
    """Validate diffusion-prior input channels against semantic multiband state.

    This is deliberately strict: repeat_single datasets still require models that
    accept C channels, rather than silently applying a one-channel prior to a
    multichannel semantic state.
    """
    mode = normalize_lens_prior_mode(mode)
    if bands is None:
        C = 1
    elif isinstance(bands, str):
        text = bands.strip()
        if text.startswith("[") and text.endswith("]"):
            body = text[1:-1].strip()
            C = 0 if not body else len([x for x in body.split(",") if x.strip()])
        else:
            C = 1
    else:
        C = len(list(bands))
    C = max(int(C), 1)

    expected = {"source": 1 if source_plane_count is not None else C}
    if mode == "none":
        expected["convergence"] = 1
    elif mode == "coupled":
        expected["coupled_lens"] = 1 + C
    elif mode == "separate":
        expected["convergence"] = 1
        expected["lens_light"] = C
    elif mode == "hybrid":
        expected["coupled_lens"] = 1 + C
        expected["convergence"] = 1
        expected["lens_light"] = C

    for key, exp in expected.items():
        model = model_dict.get(key, None)
        got = _model_in_channels(model)
        if got is None:
            continue
        if int(got) != int(exp):
            raise ValueError(
                f"Prior model {key!r} expects in_channels={got}, but the configured semantic state requires {exp} "
                f"model channels in prior.mode={mode!r}."
            )
    return True


@dataclass(frozen=True)
class HybridPriorWeights:
    """Explicit semantic hybrid score weights."""

    coupled: float = 1.0
    convergence: float = 1.0
    lens_light: float = 1.0

    @classmethod
    def from_config(cls, cfg: Optional[Mapping] = None) -> "HybridPriorWeights":
        if cfg is None:
            return cls()
        return cls(
            coupled=float(cfg.get("coupled", 1.0)),
            convergence=float(cfg.get("convergence", 1.0)),
            lens_light=float(cfg.get("lens_light", 1.0)),
        )


class SemanticLensPriorAdapter:
    """Mode-aware adapter from semantic state to semantic prior scores/denoisers.

    The sampler passes a state dictionary with semantic entries:
    ``source``, ``convergence``, and optionally ``lens_light``.  Coupled and
    hybrid modes pack the two lens branches only inside this class for the call
    to the 1+C channel prior, then split the result back into semantic tensors.
    """

    def __init__(
        self,
        mode: Optional[str],
        model_dict: Optional[Mapping[str, object]] = None,
        *,
        hybrid_weights: Optional[HybridPriorWeights] = None,
        coupled_input_mode: str = "joint",
        verbose: bool = False,
    ):
        self.mode = normalize_lens_prior_mode(mode)
        self.model_dict = dict(model_dict or {})
        if hybrid_weights is None:
            hw_cfg = self.model_dict.get("_lens_hybrid_weights", None)
            hybrid_weights = HybridPriorWeights.from_config(hw_cfg)
        self.hybrid_weights = hybrid_weights
        self.coupled_input_mode = normalize_coupled_lens_input_mode(coupled_input_mode)
        if self.coupled_input_mode != "joint" and self.mode != "coupled":
            raise ValueError(
                f"coupled_input_mode={self.coupled_input_mode!r} requires prior.mode='coupled', got {self.mode!r}."
            )
        self._coupled_model_views = {}
        self.source_plane_count = self.model_dict.get("_source_plane_count", None)
        self.physical_band_count = int(self.model_dict.get("_physical_band_count", 1) or 1)
        self._source_plane_model_view = None
        self.verbose = bool(verbose)
        self._packed_calls = 0
        self._marginal_calls = {"source": 0, "convergence": 0, "lens_light": 0}

    @property
    def has_lens_light(self) -> bool:
        return lens_light_present(self.mode)

    @property
    def has_coupled_prior(self) -> bool:
        return coupled_prior_active(self.mode)

    @property
    def has_hybrid_prior(self) -> bool:
        return hybrid_prior_active(self.mode)

    @property
    def packed_call_count(self) -> int:
        return self._packed_calls

    def variables(self) -> Tuple[str, ...]:
        return mcmc_variables_for_mode(self.mode)

    def set_coupled_input_mode(self, mode: str):
        mode = normalize_coupled_lens_input_mode(mode)
        if mode != "joint" and self.mode != "coupled":
            raise ValueError(
                f"coupled_input_mode={mode!r} requires prior.mode='coupled', got {self.mode!r}."
            )
        self.coupled_input_mode = mode
        return self

    def _get_model(self, key: str):
        if key == "coupled_lens":
            model = self.model_dict.get("coupled_lens", None)
            if model is None:
                raise KeyError("Coupled/hybrid lens-prior mode requires model_dict['coupled_lens'].")
            # Real prior models need the active-mask view.  PF-ODE/EDM callables
            # used by sampler denoise adapters already close over the prepared
            # coupled model view, so only semantic zero-packing is needed there.
            if isinstance(model, nn.Module):
                view = self._coupled_model_views.get(self.coupled_input_mode)
                if view is None or getattr(view, "base_model", None) is not model:
                    view = CoupledLensPriorInputView(model, self.coupled_input_mode)
                    self._coupled_model_views[self.coupled_input_mode] = view
                return view
            return model
        model = self.model_dict.get(key, None)
        if model is None:
            raise KeyError(f"Missing prior model for semantic variable {key!r} in mode={self.mode!r}.")
        if key == "source" and self.source_plane_count is not None:
            if int(self.source_plane_count) == 1:
                return model
            if self._source_plane_model_view is None or getattr(self._source_plane_model_view, "base_model", None) is not model:
                self._source_plane_model_view = wrap_independent_source_plane_prior(
                    model, int(self.source_plane_count)
                )
            return self._source_plane_model_view
        return model

    @staticmethod
    def _assert_tensor4(name: str, tensor: torch.Tensor):
        if not torch.is_tensor(tensor):
            raise TypeError(f"state[{name!r}] must be a torch.Tensor, got {type(tensor).__name__}.")
        if tensor.ndim != 4:
            raise ValueError(f"state[{name!r}] must have shape [B,C,H,W], got {tuple(tensor.shape)}.")

    @staticmethod
    def _assert_convergence_channel(tensor: torch.Tensor):
        if int(tensor.shape[1]) != 1:
            raise ValueError(f"state['convergence'] must remain [B,1,H,W], got {tuple(tensor.shape)}.")

    def validate_state(self, state: Mapping[str, torch.Tensor], *, require_all: bool = True):
        if "source" not in state:
            if require_all:
                raise KeyError("Missing state['source'].")
        elif state["source"] is not None:
            self._assert_tensor4("source", state["source"])

        if "convergence" not in state:
            if require_all:
                raise KeyError("Missing state['convergence'].")
        elif state["convergence"] is not None:
            self._assert_tensor4("convergence", state["convergence"])
            self._assert_convergence_channel(state["convergence"])

        src_c = None
        if torch.is_tensor(state.get("source", None)):
            src_c = int(state["source"].shape[1])
            if self.source_plane_count is not None and src_c != int(self.source_plane_count):
                raise ValueError(
                    f"state['source'] must contain P={self.source_plane_count} source planes, got C={src_c}"
                )
        if self.has_lens_light:
            if "lens_light" not in state or state["lens_light"] is None:
                if require_all:
                    raise KeyError(f"mode={self.mode!r} requires semantic state['lens_light'].")
            else:
                self._assert_tensor4("lens_light", state["lens_light"])
                expected_light_c = self.physical_band_count if self.source_plane_count is not None else src_c
                if expected_light_c is not None and int(state["lens_light"].shape[1]) != int(expected_light_c):
                    raise ValueError(
                        f"state['lens_light'] channel count must match physical bands C={expected_light_c}; "
                        f"got {tuple(state['lens_light'].shape)}."
                    )
        elif "lens_light" in state and state.get("lens_light") is not None:
            self._assert_tensor4("lens_light", state["lens_light"])

    def _sigma_lens(self, sigmas: Mapping[str, object]):
        if "lens" in sigmas and sigmas["lens"] is not None:
            return sigmas["lens"]
        if "sigma_lens" in sigmas and sigmas["sigma_lens"] is not None:
            return sigmas["sigma_lens"]
        if "convergence" in sigmas and sigmas["convergence"] is not None:
            return sigmas["convergence"]
        if "lens_light" in sigmas and sigmas["lens_light"] is not None:
            return sigmas["lens_light"]
        raise KeyError("Missing shared sigma_lens for coupled/hybrid mode.")

    def sigma_for_var(self, var_name: str, sigmas: Mapping[str, object]):
        if self.mode in {"coupled", "hybrid"} and var_name in {"convergence", "lens_light"}:
            return self._sigma_lens(sigmas)
        return sigmas[var_name]

    def _pack_lens(self, state: Mapping[str, torch.Tensor]) -> torch.Tensor:
        self.validate_state(state, require_all=False)
        if "convergence" not in state or state.get("convergence") is None:
            raise KeyError("Coupled prior packing requires semantic state['convergence'].")
        if "lens_light" not in state or state.get("lens_light") is None:
            raise KeyError("Coupled prior packing requires semantic state['lens_light'].")
        self._packed_calls += 1
        lens_light = state["lens_light"]
        if self.coupled_input_mode == "convergence_only":
            lens_light = torch.zeros_like(lens_light)
        return torch.cat([state["convergence"], lens_light], dim=1)

    @staticmethod
    def _split_lens(packed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not torch.is_tensor(packed) or packed.ndim != 4 or packed.shape[1] < 2:
            raise ValueError(f"Coupled lens prior must return [B,1+C,H,W], got {tuple(packed.shape) if torch.is_tensor(packed) else type(packed).__name__}.")
        return packed[:, 0:1], packed[:, 1:]

    @staticmethod
    def _sigma_sq(sigma, like: torch.Tensor):
        if torch.is_tensor(sigma):
            sigma_t = sigma.to(device=like.device, dtype=like.dtype)
        else:
            sigma_t = torch.as_tensor(float(sigma), device=like.device, dtype=like.dtype)
        while sigma_t.ndim < like.ndim:
            sigma_t = sigma_t.reshape(*sigma_t.shape, *([1] * (like.ndim - sigma_t.ndim)))
        return sigma_t ** 2

    def _call_score(self, model, x: torch.Tensor, sigma):
        if hasattr(model, "score"):
            return model.score(x, sigma)
        if hasattr(model, "tweedie"):
            x0 = model.tweedie(x, sigma)
            return (x0 - x) / self._sigma_sq(sigma, x)
        raise AttributeError(f"Prior model {type(model).__name__} implements neither .score nor .tweedie.")

    def _call_denoise(self, model, x: torch.Tensor, sigma):
        if hasattr(model, "tweedie"):
            return model.tweedie(x, sigma)
        if callable(model):
            return model(x, sigma)
        return x + self._sigma_sq(sigma, x) * self._call_score(model, x, sigma)

    def _score_source(self, state: Mapping[str, torch.Tensor], sigmas: Mapping[str, object]):
        self._marginal_calls["source"] += 1
        return self._call_score(self._get_model("source"), state["source"], sigmas["source"])

    def _score_coupled_lens(self, state: Mapping[str, torch.Tensor], sigmas: Mapping[str, object]):
        packed = self._pack_lens(state)
        packed_score = self._call_score(self._get_model("coupled_lens"), packed, self._sigma_lens(sigmas))
        return self._split_lens(packed_score)

    def _denoise_coupled_lens(self, state: Mapping[str, torch.Tensor], sigmas: Mapping[str, object]):
        packed = self._pack_lens(state)
        packed_x0 = self._call_denoise(self._get_model("coupled_lens"), packed, self._sigma_lens(sigmas))
        return self._split_lens(packed_x0)

    def marginal_score(self, var_name: str, tensor: torch.Tensor, sigma):
        self._marginal_calls[var_name] = self._marginal_calls.get(var_name, 0) + 1
        return self._call_score(self._get_model(var_name), tensor, sigma)

    def score(
        self,
        state: Mapping[str, torch.Tensor],
        sigmas: Mapping[str, object],
        *,
        solver: str = "score-t",
        xt: Optional[Mapping[str, torch.Tensor]] = None,
        x0hat: Optional[Mapping[str, torch.Tensor]] = None,
        prior_sigma_min: Optional[float] = None,
        include_prior_term: bool = True,
    ) -> Dict[str, torch.Tensor]:
        self.validate_state(state, require_all=False)
        if not include_prior_term:
            return {k: torch.zeros_like(v) for k, v in state.items() if k in self.variables() and v is not None}

        solver = str(solver).lower()
        if solver == "gaussian":
            if xt is None or x0hat is None:
                raise ValueError("Gaussian prior score requires both xt and x0hat semantic dictionaries.")
            scores = {}
            for var in self.variables():
                if var in state and state[var] is not None:
                    sigma = self.sigma_for_var(var, sigmas)
                    scores[var] = (x0hat[var] - xt[var]) / self._sigma_sq(sigma, xt[var])
            return scores

        if solver in {"score-t", "score_t"}:
            eval_state = state
            eval_sigmas = sigmas
        elif solver in {"score-min", "score_min"}:
            eval_state = x0hat if x0hat is not None else state
            eval_sigmas = {k: prior_sigma_min for k in self.variables()}
            if prior_sigma_min is None:
                raise ValueError("score-min prior solver requires prior_sigma_min.")
        elif solver == "exact":
            eval_state = state
            eval_sigmas = {k: prior_sigma_min for k in self.variables()}
            if prior_sigma_min is None:
                raise ValueError("exact prior solver requires prior_sigma_min.")
        else:
            raise ValueError(f"Unknown prior solver {solver!r}.")

        scores: Dict[str, torch.Tensor] = {}
        if "source" in eval_state and eval_state.get("source") is not None:
            scores["source"] = self._call_score(self._get_model("source"), eval_state["source"], eval_sigmas["source"])
            self._marginal_calls["source"] += 1

        if self.mode == "none":
            scores["convergence"] = self.marginal_score("convergence", eval_state["convergence"], eval_sigmas["convergence"])
        elif self.mode == "separate":
            scores["convergence"] = self.marginal_score("convergence", eval_state["convergence"], eval_sigmas["convergence"])
            scores["lens_light"] = self.marginal_score("lens_light", eval_state["lens_light"], eval_sigmas["lens_light"])
        elif self.mode == "coupled":
            conv_s, light_s = self._score_coupled_lens(eval_state, eval_sigmas)
            scores["convergence"] = conv_s
            scores["lens_light"] = light_s
        elif self.mode == "hybrid":
            conv_c, light_c = self._score_coupled_lens(eval_state, eval_sigmas)
            sigma_lens = self._sigma_lens(eval_sigmas)
            conv_m = self.marginal_score("convergence", eval_state["convergence"], sigma_lens)
            light_m = self.marginal_score("lens_light", eval_state["lens_light"], sigma_lens)
            w = self.hybrid_weights
            scores["convergence"] = float(w.coupled) * conv_c + float(w.convergence) * conv_m
            scores["lens_light"] = float(w.coupled) * light_c + float(w.lens_light) * light_m
        else:  # defensive; normalize catches this earlier
            raise ValueError(f"Unknown normalized mode={self.mode!r}.")
        return scores

    def denoise(self, state: Mapping[str, torch.Tensor], sigmas: Mapping[str, object]) -> Dict[str, torch.Tensor]:
        self.validate_state(state)
        out: Dict[str, torch.Tensor] = {}
        if "source" in state and state.get("source") is not None:
            out["source"] = self._call_denoise(self._get_model("source"), state["source"], sigmas["source"])
            self._marginal_calls["source"] += 1

        if self.mode == "none":
            out["convergence"] = self._call_denoise(self._get_model("convergence"), state["convergence"], sigmas["convergence"])
            self._marginal_calls["convergence"] += 1
        elif self.mode == "separate":
            out["convergence"] = self._call_denoise(self._get_model("convergence"), state["convergence"], sigmas["convergence"])
            out["lens_light"] = self._call_denoise(self._get_model("lens_light"), state["lens_light"], sigmas["lens_light"])
            self._marginal_calls["convergence"] += 1
            self._marginal_calls["lens_light"] += 1
        elif self.mode == "coupled":
            conv_x0, light_x0 = self._denoise_coupled_lens(state, sigmas)
            out["convergence"] = conv_x0
            out["lens_light"] = light_x0
        elif self.mode == "hybrid":
            sigma_lens = self._sigma_lens(sigmas)
            conv_c, light_c = self._denoise_coupled_lens(state, sigmas)
            conv_m = self._call_denoise(self._get_model("convergence"), state["convergence"], sigma_lens)
            light_m = self._call_denoise(self._get_model("lens_light"), state["lens_light"], sigma_lens)
            self._marginal_calls["convergence"] += 1
            self._marginal_calls["lens_light"] += 1
            w = self.hybrid_weights
            out["convergence"] = float(w.coupled) * conv_c + float(w.convergence) * conv_m
            out["lens_light"] = float(w.coupled) * light_c + float(w.lens_light) * light_m
        return out

    def denoise_lens(
        self,
        state: Mapping[str, torch.Tensor],
        sigma,
    ) -> Dict[str, torch.Tensor]:
        """Denoise only the semantic lens branches without invoking the source prior.

        This is used by auxiliary coupled-lens reference construction where the
        source branch is intentionally irrelevant.  Coupled packing remains
        private to this adapter and the returned mapping is always semantic.
        """
        self.validate_state(state, require_all=False)
        if state.get("convergence", None) is None:
            raise KeyError("denoise_lens requires state['convergence']")
        if self.has_lens_light and state.get("lens_light", None) is None:
            raise KeyError(f"mode={self.mode!r} requires state['lens_light'] for denoise_lens")

        sigmas = {
            "convergence": sigma,
            "lens_light": sigma,
            "lens": sigma,
        }
        if self.mode == "none":
            self._marginal_calls["convergence"] += 1
            return {
                "convergence": self._call_denoise(
                    self._get_model("convergence"), state["convergence"], sigma
                )
            }
        if self.mode == "separate":
            self._marginal_calls["convergence"] += 1
            self._marginal_calls["lens_light"] += 1
            return {
                "convergence": self._call_denoise(
                    self._get_model("convergence"), state["convergence"], sigma
                ),
                "lens_light": self._call_denoise(
                    self._get_model("lens_light"), state["lens_light"], sigma
                ),
            }
        if self.mode == "coupled":
            conv_x0, light_x0 = self._denoise_coupled_lens(state, sigmas)
            return {"convergence": conv_x0, "lens_light": light_x0}
        if self.mode == "hybrid":
            conv_c, light_c = self._denoise_coupled_lens(state, sigmas)
            conv_m = self._call_denoise(self._get_model("convergence"), state["convergence"], sigma)
            light_m = self._call_denoise(self._get_model("lens_light"), state["lens_light"], sigma)
            self._marginal_calls["convergence"] += 1
            self._marginal_calls["lens_light"] += 1
            w = self.hybrid_weights
            return {
                "convergence": float(w.coupled) * conv_c + float(w.convergence) * conv_m,
                "lens_light": float(w.coupled) * light_c + float(w.lens_light) * light_m,
            }
        raise ValueError(f"Unknown normalized mode={self.mode!r}")

    def describe(self, state: Optional[Mapping[str, torch.Tensor]] = None, sigmas: Optional[Mapping[str, object]] = None) -> str:
        lines = [
            f"Inference/prior mode: {self.mode}",
            f"MCMC variables: {list(self.variables())}",
            f"Forward model has lens light: {self.has_lens_light}",
            f"Coupled prior active: {self.has_coupled_prior}",
            f"Hybrid prior active: {self.has_hybrid_prior}",
            "Coupled prior packing: adapter-only",
            f"Coupled prior input mode: {self.coupled_input_mode}",
            "Reg gradients tau-scaled: False",
        ]
        if state is not None:
            for name in self.variables():
                val = state.get(name, None)
                lines.append(f"{name} shape: {list(val.shape) if torch.is_tensor(val) else 'absent'}")
        if sigmas is not None:
            if self.mode == "none":
                lines.append("Sigma design: sigma_source, sigma_convergence")
            elif self.mode == "separate":
                lines.append("Sigma design: sigma_source, sigma_convergence, sigma_lens_light")
            else:
                lines.append("Sigma design: sigma_source, sigma_lens(shared by convergence and lens_light)")
        return "\n".join(lines)
