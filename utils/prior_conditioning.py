"""Runtime prior-label conditioning utilities.

This module keeps semantic label construction outside sampler/model internals.  A
branch declares its conditioning mode (conditional/unconditional_token/none),
the interface it uses (none/redshift/scalar), ordered label names, label value
sources, and optional scalar-label CFG settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import torch

from forward_operator.amplitude_utils import measurement_peak
from forward_operator.regularizers import regularizer_schedule_factor

_ALLOWED_INTERFACES = {"none", "redshift", "scalar"}
_ALLOWED_BRANCH_MODES = {"conditional", "unconditional_token", "none"}
_ALLOWED_LABELS = {"source_amp", "lens_light_amp", "source_redshift", "lens_redshift"}
_ALLOWED_LABEL_MODES = {"scalar", "null", "auto"}
_ALLOWED_CFG_MODES = {"single_model", "model_pair"}
_ALLOWED_LABEL_VALUE_TRANSFORMS = {"identity", "none", "null", "linear", "arcsinh", "log1p"}


def cfg_get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    try:
        return obj.get(key, default)
    except Exception:
        return getattr(obj, key, default)


def cfg_to_dict(obj):
    if obj is None:
        return {}
    try:
        from omegaconf import OmegaConf, DictConfig
        if isinstance(obj, DictConfig):
            return OmegaConf.to_container(obj, resolve=True)
    except Exception:
        pass
    if isinstance(obj, Mapping):
        return dict(obj)
    return {k: getattr(obj, k) for k in dir(obj) if not k.startswith("_")}


def parse_label_names(value):
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"", "none", "null"}:
            return []
        return [x.strip() for x in text.split(",") if x.strip()]
    return [str(x).strip() for x in value if str(x).strip()]


@dataclass(frozen=True)
class LabelCFG:
    enabled: bool
    mode: str
    scale: float
    uncond_value: float


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _as_label_tensor(value, batch_size: int, device, dtype) -> torch.Tensor:
    t = torch.as_tensor(value, device=device, dtype=dtype)
    if t.ndim == 0 or t.numel() == 1:
        return t.reshape(1, 1).expand(batch_size, 1).clone()
    flat = t.reshape(-1)
    if flat.numel() == batch_size:
        return flat.reshape(batch_size, 1).clone()
    raise ValueError(f"Label value with shape {tuple(t.shape)} cannot broadcast to batch_size={batch_size}.")




def _optional_float(value):
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"", "none", "null"}:
            return None
    return float(value)


def _apply_label_value_transform(value: torch.Tensor, spec, *, label: str) -> torch.Tensor:
    d = cfg_to_dict(spec)
    raw_transform = d.get("value_transform", None)
    if raw_transform is None:
        if label in {"source_amp", "lens_light_amp"}:
            raise ValueError(
                f"Label {label!r} requires an explicit value_transform mapping; "
                "use func: identity when no unit conversion is intended."
            )
        return value
    if isinstance(raw_transform, str):
        raise ValueError(
            f"Label {label!r} value_transform must be a mapping with a func field; "
            f"got string {raw_transform!r}."
        )
    transform = cfg_to_dict(raw_transform)
    func = str(transform.get("func", "identity") or "identity").strip().lower()
    if func not in _ALLOWED_LABEL_VALUE_TRANSFORMS:
        raise ValueError(
            f"Label {label!r} has unsupported value_transform.func={func!r}; "
            f"allowed={sorted(_ALLOWED_LABEL_VALUE_TRANSFORMS)}"
        )

    out = value
    if func in {"identity", "none", "null"}:
        pass
    else:
        factor = float(transform.get("factor", 1.0))
        if factor == 0.0:
            raise ValueError(f"Label {label!r} value_transform.factor must be non-zero.")
        if func in {"arcsinh", "log1p"} and factor <= 0.0:
            raise ValueError(f"Label {label!r} value_transform.factor must be positive for {func}.")
        if func == "linear":
            out = out / factor
        elif func == "arcsinh":
            out = torch.asinh(out / factor)
        elif func == "log1p":
            if bool((out < 0).any().item()):
                raise ValueError(f"Label {label!r} value_transform.func='log1p' requires non-negative values.")
            out = torch.log1p(out / factor)

    clip_min = _optional_float(transform.get("clip_min", None))
    clip_max = _optional_float(transform.get("clip_max", None))
    if clip_min is not None or clip_max is not None:
        out = torch.clamp(out, min=clip_min, max=clip_max)
    return out

def _label_from_runtime(label: str, runtime: Mapping[str, Any], batch_size: int, device, dtype):
    if label not in runtime or runtime[label] is None:
        raise ValueError(f"Missing runtime value for label {label!r}.")
    return _as_label_tensor(runtime[label], batch_size, device, dtype)


def _resolve_label(label: str, spec, runtime: Mapping[str, Any], batch_size: int, device, dtype, uncond_value: float) -> torch.Tensor:
    if label not in _ALLOWED_LABELS:
        raise ValueError(f"Unknown prior-conditioning label {label!r}; allowed={sorted(_ALLOWED_LABELS)}")
    d = cfg_to_dict(spec)
    mode = str(d.get("mode", "scalar") or "scalar").strip().lower()
    if mode not in _ALLOWED_LABEL_MODES:
        raise ValueError(f"Label {label!r} has unsupported mode={mode!r}; use scalar, null, or auto.")
    if mode == "null":
        return torch.full((batch_size, 1), float(uncond_value), device=device, dtype=dtype)
    if mode == "scalar":
        if "value" not in d or d.get("value") is None:
            # Redshift values may come from runtime when no fixed value is configured.
            if label in runtime and runtime[label] is not None:
                value = _label_from_runtime(label, runtime, batch_size, device, dtype)
                return _apply_label_value_transform(value, d, label=label)
            raise ValueError(f"Label {label!r} mode=scalar requires a value.")
        value = _as_label_tensor(d.get("value"), batch_size, device, dtype)
        return _apply_label_value_transform(value, d, label=label)
    # auto
    if label != "lens_light_amp":
        raise ValueError("mode=auto is only supported for lens_light_amp.")
    source = str(d.get("source", "measurement_peak") or "measurement_peak").strip().lower()
    if source != "measurement_peak":
        raise ValueError("lens_light_amp auto source must be 'measurement_peak'.")
    y = runtime.get("measurement", None)
    if y is None:
        raise ValueError("lens_light_amp auto label requires runtime measurement tensor.")
    peak_cfg = cfg_to_dict(runtime.get("measurement_peak", {}))
    peak = measurement_peak(
        y,
        mode=peak_cfg.get("mode", "full_frame"),
        center_mode=peak_cfg.get("center_mode", "image_center"),
        center_x=peak_cfg.get("center_x", None),
        center_y=peak_cfg.get("center_y", None),
        radius_pixels=peak_cfg.get("radius_pixels", None),
        radius_arcsec=peak_cfg.get("radius_arcsec", None),
        image_fov=peak_cfg.get("image_fov", None),
        positive_only=_as_bool(peak_cfg.get("positive_only", True)),
        floor=float(peak_cfg.get("floor", 0.0)),
        keepdim=False,
    )
    # Use a single brightness label per sample; reduce over channels by max.
    if peak.ndim == 2:
        peak = peak.amax(dim=1, keepdim=True)
    peak = peak.to(device=device, dtype=dtype)
    return _apply_label_value_transform(peak, d, label=label)


def _cfg_from_branch(branch_cfg, ratio: float = 0.0) -> LabelCFG:
    cfg = cfg_to_dict(cfg_get(branch_cfg, "cfg", {}))
    enabled = _as_bool(cfg.get("enabled", False))
    mode = str(cfg.get("mode", "single_model") or "single_model").strip().lower()
    if mode not in _ALLOWED_CFG_MODES:
        raise ValueError(f"Unsupported label CFG mode {mode!r}; allowed={sorted(_ALLOWED_CFG_MODES)}")
    sched = cfg.get("scale_schedule", None)
    if sched is None:
        scale = float(cfg.get("scale", 1.0))
    else:
        scale = float(regularizer_schedule_factor(cfg_to_dict(sched), float(ratio), default_warmup_mode="linear"))
    return LabelCFG(
        enabled=enabled,
        mode=mode,
        scale=scale,
        uncond_value=float(cfg.get("uncond_value", 0.0)),
    )


def _prior_mode(args) -> str:
    prior_cfg = cfg_get(args, "prior", None)
    mode = str(cfg_get(prior_cfg, "mode", "none") or "none").strip().lower()
    aliases = {
        "": "none",
        "no_light": "none",
        "no-light": "none",
        "nolight": "none",
        "source_convergence": "none",
        "source-convergence": "none",
        "marginal": "separate",
        "marginals": "separate",
        "joint_lens": "coupled",
        "joint-lens": "coupled",
    }
    mode = aliases.get(mode, mode)
    if mode not in {"none", "separate", "coupled", "hybrid"}:
        raise ValueError(f"Unsupported prior.mode={mode!r}; expected none, separate, coupled, or hybrid.")
    return mode


def _active_branches_for_mode(mode: str):
    if mode == "none":
        return {"source", "convergence"}
    if mode == "coupled":
        return {"source", "coupled_lens"}
    if mode == "separate":
        return {"source", "convergence", "lens_light"}
    if mode == "hybrid":
        return {"source", "coupled_lens", "convergence", "lens_light"}
    raise ValueError(f"Unsupported prior.mode={mode!r}.")


def _model_cfg_for_branch(args, branch: str):
    prior_models = cfg_get(args, "prior_models", None)
    if prior_models is None:
        return None
    return cfg_get(prior_models, branch, None)


def _model_scalar_cond_dim(args, branch: str):
    cfg = _model_cfg_for_branch(args, branch)
    if cfg is None:
        return None
    mc = cfg_get(cfg, "model_config", cfg)
    dim = cfg_get(mc, "scalar_cond_dim", None)
    return None if dim is None else int(dim)


def _model_redshift_cond_dim(args, branch: str):
    cfg = _model_cfg_for_branch(args, branch)
    if cfg is None:
        return None
    mc = cfg_get(cfg, "model_config", cfg)
    dim = cfg_get(mc, "redshift_cond_dim", None)
    return None if dim is None else int(dim)


def _branch_mode(branch_cfg, *, branch: str) -> str:
    raw = cfg_get(branch_cfg, "mode", None)
    if raw is None:
        raise ValueError(
            f"task.prior_conditioning.{branch}.mode is required; "
            "use conditional, unconditional_token, or none."
        )
    mode = str(raw).strip().lower()
    if mode not in _ALLOWED_BRANCH_MODES:
        raise ValueError(
            f"task.prior_conditioning.{branch}.mode={mode!r} is invalid; "
            f"allowed={sorted(_ALLOWED_BRANCH_MODES)}"
        )
    return mode


def _branch_interface(branch_cfg, *, branch: str) -> str:
    interface = str(cfg_get(branch_cfg, "interface", "none") or "none").strip().lower()
    if interface not in _ALLOWED_INTERFACES:
        raise ValueError(
            f"task.prior_conditioning.{branch}.interface={interface!r} is invalid; "
            "use none, redshift, or scalar."
        )
    return interface


def _model_requires_conditioning(args, branch: str) -> bool:
    sd = _model_scalar_cond_dim(args, branch)
    rd = _model_redshift_cond_dim(args, branch)
    return (sd is not None and sd > 0) or (rd is not None and rd > 0)


def build_prior_conditioning(args, batch_size: int, device, *, measurement=None, source_redshift=None, lens_redshift=None, ratio: float = 0.0):
    """Build explicit per-branch model conditioning from ``task.prior_conditioning``.

    Each active prior branch declares one of three modes:

    * ``conditional``: build configured labels and pass them to the model once;
      if ``cfg.enabled`` is true, also attach an unconditional-token branch for
      classifier-free guidance.
    * ``unconditional_token``: call a scalar-conditioned model once with its
      dropout/unconditional token.  This is only valid for scalar-conditioned
      checkpoints and never attaches CFG.
    * ``none``: no conditioning is passed; this is only valid for models whose
      conditioning dimensions are zero.

    There is no global conditioning master switch, no checkpoint auto-detection,
    and no implicit redshift fallback.
    """
    mode = _prior_mode(args)
    active_branches = _active_branches_for_mode(mode)

    prior_cfg = cfg_get(args, "prior_conditioning", None)
    if prior_cfg is None:
        prior_cfg = cfg_get(cfg_get(args, "task", None), "prior_conditioning", None)

    requires_conditioning = [branch for branch in sorted(active_branches) if _model_requires_conditioning(args, branch)]
    if prior_cfg is None:
        if requires_conditioning:
            raise ValueError(
                "Conditional prior models require explicit task.prior_conditioning branches with "
                f"mode=conditional or mode=unconditional_token for: {requires_conditioning}"
            )
        return None

    if cfg_get(prior_cfg, "enabled", None) is not None:
        raise ValueError(
            "Obsolete task.prior_conditioning.enabled detected. "
            "Use task.prior_conditioning.<branch>.mode instead."
        )

    for branch in ("source", "coupled_lens", "convergence", "lens_light"):
        branch_cfg = cfg_get(prior_cfg, branch, None)
        if branch_cfg is None:
            continue
        if branch not in active_branches:
            raise ValueError(
                f"prior.mode={mode!r} does not use task.prior_conditioning.{branch}; "
                "remove stale conditioning branches."
            )
        if cfg_get(branch_cfg, "enabled", None) is not None:
            raise ValueError(
                f"Obsolete task.prior_conditioning.{branch}.enabled detected. "
                "Use task.prior_conditioning.<branch>.mode instead."
            )

    missing = []
    for branch in requires_conditioning:
        branch_cfg = cfg_get(prior_cfg, branch, None)
        if branch_cfg is None:
            missing.append(branch)
            continue
        branch_mode = _branch_mode(branch_cfg, branch=branch)
        if branch_mode == "none":
            missing.append(branch)
    if missing:
        raise ValueError(
            "Missing enabled conditioning modes for conditional prior models: "
            f"{missing}. Use mode=conditional or mode=unconditional_token."
        )

    op_cfg = cfg_get(cfg_get(args, "task", None), "operator", None)
    peak_cfg = cfg_to_dict(cfg_get(op_cfg, "measurement_peak", {}))
    # Also support flat operator args, matching StrongLensingOperator_Multi.
    if not peak_cfg:
        peak_cfg = {
            "mode": cfg_get(op_cfg, "measurement_peak_mode", "full_frame"),
            "center_mode": cfg_get(op_cfg, "measurement_peak_center_mode", "image_center"),
            "center_x": cfg_get(op_cfg, "measurement_peak_center_x", None),
            "center_y": cfg_get(op_cfg, "measurement_peak_center_y", None),
            "radius_pixels": cfg_get(op_cfg, "measurement_peak_radius_pixels", None),
            "radius_arcsec": cfg_get(op_cfg, "measurement_peak_radius_arcsec", None),
            "positive_only": cfg_get(op_cfg, "measurement_peak_positive_only", True),
            "floor": cfg_get(op_cfg, "measurement_peak_floor", 0.0),
        }
    peak_cfg["image_fov"] = cfg_get(op_cfg, "image_fov", None)

    runtime = {
        "measurement": measurement,
        "measurement_peak": peak_cfg,
        "source_redshift": source_redshift,
        "lens_redshift": lens_redshift,
    }

    out: Dict[str, Dict[str, Any]] = {}
    for branch in ("source", "coupled_lens", "convergence", "lens_light"):
        branch_cfg = cfg_get(prior_cfg, branch, None)
        if branch_cfg is None:
            continue

        branch_mode = _branch_mode(branch_cfg, branch=branch)
        interface = _branch_interface(branch_cfg, branch=branch)
        cfg = _cfg_from_branch(branch_cfg, ratio=ratio)
        sd = _model_scalar_cond_dim(args, branch)
        rd = _model_redshift_cond_dim(args, branch)
        sd = 0 if sd is None else sd
        rd = 0 if rd is None else rd

        if branch_mode == "none":
            if sd != 0 or rd != 0:
                raise ValueError(
                    f"task.prior_conditioning.{branch}.mode=none is invalid because "
                    f"the model has scalar_cond_dim={sd}, redshift_cond_dim={rd}."
                )
            if interface != "none":
                raise ValueError(f"task.prior_conditioning.{branch}.mode=none requires interface=none.")
            if cfg.enabled:
                raise ValueError(f"task.prior_conditioning.{branch}.mode=none cannot enable CFG.")
            continue

        if branch_mode == "unconditional_token":
            if interface != "scalar":
                raise ValueError(f"task.prior_conditioning.{branch}.mode=unconditional_token requires interface=scalar.")
            if sd <= 0 or rd != 0:
                raise ValueError(
                    f"task.prior_conditioning.{branch}.mode=unconditional_token requires a scalar-only "
                    f"conditional model; got scalar_cond_dim={sd}, redshift_cond_dim={rd}."
                )
            if cfg.enabled:
                raise ValueError(f"task.prior_conditioning.{branch}.mode=unconditional_token cannot enable CFG.")
            names = parse_label_names(cfg_get(branch_cfg, "label_names", []))
            if len(names) != sd:
                raise ValueError(
                    f"task.prior_conditioning.{branch}.mode=unconditional_token requires label_names "
                    f"length={sd} to document the unconditional-token vector; got {len(names)}."
                )
            unknown = [name for name in names if name not in _ALLOWED_LABELS]
            if unknown:
                raise ValueError(f"Unknown prior-conditioning labels for {branch}: {unknown}; allowed={sorted(_ALLOWED_LABELS)}")
            token = torch.full((batch_size, sd), float(cfg.uncond_value), device=device, dtype=torch.float32)
            out[branch] = {"scalar_cond": token}
            continue

        # conditional
        if interface == "none":
            raise ValueError(f"task.prior_conditioning.{branch}.mode=conditional requires interface=scalar or redshift.")
        names = parse_label_names(cfg_get(branch_cfg, "label_names", []))
        if not names:
            raise ValueError(f"task.prior_conditioning.{branch}.label_names must be non-empty for mode=conditional.")
        label_values = cfg_get(branch_cfg, "label_values", {})

        if interface == "redshift":
            if cfg.enabled:
                raise ValueError("label CFG is not supported for interface='redshift'.")
            if sd != 0 or rd != 1:
                raise ValueError(
                    f"{branch} uses interface='redshift' but model has scalar_cond_dim={sd}, redshift_cond_dim={rd}; "
                    "expected scalar_cond_dim=0, redshift_cond_dim=1."
                )
            if len(names) != 1 or names[0] not in {"source_redshift", "lens_redshift"}:
                raise ValueError("interface='redshift' requires exactly one label: source_redshift or lens_redshift.")
            redshift = _resolve_label(
                names[0],
                cfg_get(label_values, names[0], {"mode": "scalar"}),
                runtime,
                batch_size,
                device,
                torch.float32,
                cfg.uncond_value,
            )
            out[branch] = {"redshift": redshift}
            continue

        # scalar conditional
        if rd != 0:
            raise ValueError(f"{branch} uses scalar interface but model redshift_cond_dim={rd}; expected 0.")
        if sd != len(names):
            raise ValueError(f"{branch} scalar_cond_dim={sd} does not match label_names length={len(names)}.")
        vals = []
        for name in names:
            vals.append(
                _resolve_label(
                    name,
                    cfg_get(label_values, name, {"mode": "scalar"}),
                    runtime,
                    batch_size,
                    device,
                    torch.float32,
                    cfg.uncond_value,
                )
            )
        scalar_cond = torch.cat(vals, dim=1)
        branch_out: Dict[str, Any] = {"scalar_cond": scalar_cond}
        if cfg.enabled:
            uncond = torch.full_like(scalar_cond, float(cfg.uncond_value))
            branch_out["_label_cfg"] = {
                "enabled": True,
                "mode": cfg.mode,
                "scale": float(cfg.scale),
                "scale_schedule": cfg_to_dict(cfg_get(cfg_get(branch_cfg, "cfg", {}), "scale_schedule", {})),
                "uncond_scalar_cond": uncond,
            }
        out[branch] = branch_out
    return out or None

