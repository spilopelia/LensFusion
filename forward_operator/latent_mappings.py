from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Mapping
from typing import Optional

import torch

from .decompression import _DECOMPRESSION_FUNCS

try:
    from omegaconf import OmegaConf, DictConfig, ListConfig
except Exception:  # pragma: no cover - OmegaConf is available in normal runs.
    OmegaConf = None

    class DictConfig(dict):
        pass

    class ListConfig(list):
        pass


_REQUIRED_LATENTS = ("source", "convergence", "lens_light")
_REQUIRED_MAPPING_KEYS = ("domain", "compression_func", "compression_factor", "clip_min", "clip_max")
_VALID_DOMAINS = {"identity", "zero_centered_unit", "compressed"}
_OBSOLETE_OPERATOR_MAPPING_KEYS = {
    "source_preproc",
    "source_compression_func",
    "source_compression_factor",
    "source_positive",
    "source_clip_max",
    "source_eval_clip_max",
    "convergence_compression_func",
    "convergence_compression_factor",
    "lens_light_preproc",
    "lens_light_compression_func",
    "lens_light_compression_factor",
    "lens_light_positive",
    "lens_light_clip_max",
    "lens_light_eval_clip_max",
}


@dataclass(frozen=True)
class LatentMappingSpec:
    name: str
    domain: str
    compression_func: Optional[str]
    compression_factor: float
    clip_min: Optional[float]
    clip_max: Optional[float]

    def to_dict(self) -> dict:
        return asdict(self)


def _as_plain_mapping(obj):
    if obj is None:
        return {}
    if OmegaConf is not None and isinstance(obj, (DictConfig, ListConfig)):
        return OmegaConf.to_container(obj, resolve=True)
    if isinstance(obj, Mapping):
        return dict(obj)
    return dict(obj)


def _operator_cfg_from_any(cfg):
    cfg = _as_plain_mapping(cfg)
    if "task" in cfg and isinstance(cfg.get("task"), Mapping):
        task_cfg = _as_plain_mapping(cfg["task"])
        if "operator" in task_cfg:
            return _as_plain_mapping(task_cfg["operator"])
    return cfg


def _normalize_optional_token(value, *, field: str) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in {"", "none", "null"}:
        return None
    return text.lower()


def _require_mapping(cfg: Mapping, path: str, key: str):
    if key not in cfg:
        raise ValueError(f"{path}.{key} is required; use null explicitly when no value is intended.")
    return cfg[key]


def _parse_optional_float(value, *, path: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    return float(value)


def parse_operator_latent_mappings(operator_cfg) -> dict[str, LatentMappingSpec]:
    """Parse the required task.operator.latent_mappings block.

    This is the single source of truth for model-space to physical-space
    conversion. Missing values and obsolete flat transform keys fail at startup
    rather than falling back to normalized-image defaults.
    """
    cfg = _operator_cfg_from_any(operator_cfg)
    obsolete = sorted(k for k in _OBSOLETE_OPERATOR_MAPPING_KEYS if k in cfg)
    if obsolete:
        raise ValueError(
            "Obsolete flat latent mapping keys detected under task.operator: "
            f"{obsolete}. Use task.operator.latent_mappings.<latent> instead."
        )

    if "latent_mappings" not in cfg:
        raise ValueError("task.operator.latent_mappings is required.")
    raw_mappings = _as_plain_mapping(cfg["latent_mappings"])
    missing = [name for name in _REQUIRED_LATENTS if name not in raw_mappings]
    if missing:
        raise ValueError(f"task.operator.latent_mappings is missing required entries: {missing}")
    extra = sorted(set(raw_mappings) - set(_REQUIRED_LATENTS))
    if extra:
        raise ValueError(f"task.operator.latent_mappings has unsupported entries: {extra}")

    parsed = {}
    for name in _REQUIRED_LATENTS:
        path = f"task.operator.latent_mappings.{name}"
        raw = _as_plain_mapping(raw_mappings[name])
        missing_keys = [k for k in _REQUIRED_MAPPING_KEYS if k not in raw]
        if missing_keys:
            raise ValueError(f"{path} is missing required keys: {missing_keys}")
        extra_keys = sorted(set(raw) - set(_REQUIRED_MAPPING_KEYS))
        if extra_keys:
            raise ValueError(f"{path} has unsupported keys: {extra_keys}")

        domain = str(_require_mapping(raw, path, "domain")).strip().lower().replace("-", "_")
        if domain not in _VALID_DOMAINS:
            raise ValueError(f"{path}.domain must be one of {sorted(_VALID_DOMAINS)}, got {domain!r}")

        compression_func = _normalize_optional_token(
            _require_mapping(raw, path, "compression_func"), field=f"{path}.compression_func"
        )
        if compression_func is not None and compression_func not in _DECOMPRESSION_FUNCS:
            raise ValueError(
                f"{path}.compression_func must be one of {sorted(_DECOMPRESSION_FUNCS)} or null, "
                f"got {compression_func!r}"
            )
        if domain == "compressed" and compression_func is None:
            raise ValueError(f"{path}.compression_func is required when domain='compressed'.")
        if domain != "compressed" and compression_func is not None:
            raise ValueError(f"{path}.compression_func must be null when domain={domain!r}.")

        compression_factor = float(_require_mapping(raw, path, "compression_factor"))
        if compression_factor == 0.0:
            raise ValueError(f"{path}.compression_factor must be non-zero.")
        if compression_func in {"arcsinh", "soft_power"} and compression_factor <= 0.0:
            raise ValueError(f"{path}.compression_factor must be positive for {compression_func} compression.")

        clip_min = _parse_optional_float(_require_mapping(raw, path, "clip_min"), path=f"{path}.clip_min")
        clip_max = _parse_optional_float(_require_mapping(raw, path, "clip_max"), path=f"{path}.clip_max")
        if clip_min is not None and clip_max is not None and clip_min > clip_max:
            raise ValueError(f"{path}.clip_min must be <= clip_max.")

        parsed[name] = LatentMappingSpec(
            name=name,
            domain=domain,
            compression_func=compression_func,
            compression_factor=compression_factor,
            clip_min=clip_min,
            clip_max=clip_max,
        )
    return parsed


def latent_mapping_specs_to_dict(specs: Mapping[str, LatentMappingSpec]) -> dict[str, dict]:
    return {name: spec.to_dict() for name, spec in specs.items()}


def apply_inverse_latent_mapping(x, spec: LatentMappingSpec, *, detach: bool = False):
    if x is None:
        return None
    if not isinstance(spec, LatentMappingSpec):
        raise TypeError(f"spec must be LatentMappingSpec, got {type(spec).__name__}")

    if spec.domain == "compressed":
        y = _DECOMPRESSION_FUNCS[spec.compression_func](x, spec.compression_factor)
    elif spec.domain == "zero_centered_unit":
        y = (x + 1.0) / 2.0
    elif spec.domain == "identity":
        y = x
    else:  # pragma: no cover - parser enforces this.
        raise ValueError(f"Unknown latent mapping domain {spec.domain!r}")

    if spec.clip_min is not None or spec.clip_max is not None:
        y = torch.clamp(y, min=spec.clip_min, max=spec.clip_max)
    return y.detach() if detach else y



def apply_latent_mapping_from_physical(x, spec: LatentMappingSpec, *, validate_clip: bool = True, tolerance: float = 1.0e-6, detach: bool = False):
    """Map a physical-domain tensor into the configured model/latent domain.

    This is the algebraic inverse of :func:`apply_inverse_latent_mapping` before
    physical clipping.  External reference construction uses it after validating
    that the supplied normalized morphology already lies inside the configured
    physical light domain; materially invalid input is never silently clipped.
    """
    if x is None:
        return None
    if not isinstance(spec, LatentMappingSpec):
        raise TypeError(f"spec must be LatentMappingSpec, got {type(spec).__name__}")
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"Physical tensor for {spec.name!r} contains NaN/Inf")

    tol = float(tolerance)
    if not torch.isfinite(torch.tensor(tol)) or tol < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    if validate_clip:
        if spec.clip_min is not None and bool((x < float(spec.clip_min) - tol).any()):
            actual = float(x.min().detach().cpu())
            raise ValueError(
                f"Physical tensor for {spec.name!r} falls below clip_min={spec.clip_min}: min={actual}"
            )
        if spec.clip_max is not None and bool((x > float(spec.clip_max) + tol).any()):
            actual = float(x.max().detach().cpu())
            raise ValueError(
                f"Physical tensor for {spec.name!r} exceeds clip_max={spec.clip_max}: max={actual}"
            )

    if spec.domain == "identity":
        y = x
    elif spec.domain == "zero_centered_unit":
        y = 2.0 * x - 1.0
    elif spec.domain == "compressed":
        factor = float(spec.compression_factor)
        name = spec.compression_func
        if name == "linear":
            y = x / factor
        elif name == "arcsinh":
            y = torch.asinh(x / factor)
        elif name == "soft_power":
            if bool((x < -tol).any()):
                actual = float(x.min().detach().cpu())
                raise ValueError(
                    f"soft_power physical tensor for {spec.name!r} must be non-negative, min={actual}"
                )
            gamma = factor
            y = torch.clamp(x, min=0.0) ** gamma
        else:  # pragma: no cover - parser enforces this.
            raise ValueError(f"Unknown compression function {name!r}")
    else:  # pragma: no cover - parser enforces this.
        raise ValueError(f"Unknown latent mapping domain {spec.domain!r}")
    return y.detach() if detach else y

def build_inv_latent_transforms_from_operator_config(operator_cfg, *, return_specs: bool = False):
    specs = parse_operator_latent_mappings(operator_cfg)

    def _mk(spec: LatentMappingSpec):
        return lambda x, _spec=spec: apply_inverse_latent_mapping(x, _spec, detach=True)

    out = (_mk(specs["source"]), _mk(specs["convergence"]), _mk(specs["lens_light"]))
    if return_specs:
        return (*out, latent_mapping_specs_to_dict(specs))
    return out
