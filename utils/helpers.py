from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

try:
    from astropy.io import fits
except Exception:  # pragma: no cover
    fits = None

from cores.prior_adapter import normalize_lens_prior_mode, validate_prior_model_channels
from forward_operator.geometry import StrongLensingGeometry
from utils.prior_conditioning import build_prior_conditioning
from utils.spatial import build_lens_plane_measurement_crop

from .utils import (
    safe_dir,
    _save_gt_per_sample,
    _save_final_artifacts_per_sample_source,
    _save_final_artifacts_per_sample_conv,
    _save_final_artifacts_per_sample_lens_light,
    _save_final_artifacts_per_sample_measurement,
)

# -----------------------------------------------------------------------------
# Inference entrypoint helpers
# -----------------------------------------------------------------------------

def load_psf_tensor_from_path(psf_path, device=None, dtype=torch.float32):
    """Load a PSF array from .npy/.npz or FITS and normalize its shape.

    Supported normalized output shapes are:
      [kH, kW]
      [N, kH, kW]
      [N, 1, kH, kW]
      [B, C, kH, kW]
      [B, C, 1, kH, kW]
    """
    path = Path(psf_path)
    suffix = path.suffix.lower()
    if suffix in {'.fits', '.fit', '.fts'}:
        if fits is None:
            raise ImportError('astropy is required to read FITS PSF files.')
        arr = fits.getdata(str(path))
    else:
        loaded = np.load(str(path), allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            keys = list(loaded.keys())
            if len(keys) != 1:
                raise ValueError(f'Expected exactly one array in PSF npz {psf_path}, found keys={keys}')
            arr = loaded[keys[0]]
        else:
            arr = loaded

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 0:
        raise ValueError(f'PSF at {psf_path} must be at least 2D, got scalar.')

    while arr.ndim > 2 and 1 in arr.shape:
        if arr.shape[0] == 1:
            arr = arr[0]
            continue
        if arr.shape[-1] == 1 and arr.ndim not in (4, 5):
            arr = arr[..., 0]
            continue
        break

    if arr.ndim not in (2, 3, 4, 5):
        raise ValueError(
            f'Unsupported PSF shape {tuple(arr.shape)} from {psf_path}. '
            'Expected a 2D kernel, a stack [N,kH,kW], [N,1,kH,kW], '
            '[B,C,kH,kW], or [B,C,1,kH,kW].'
        )
    if not np.isfinite(arr).all():
        raise ValueError(f'Non-finite values found in PSF file: {psf_path}')

    psf = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=dtype)
    if device is not None:
        psf = psf.to(device)
    return psf


def _cfg_get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return obj.get(key, default)
    except Exception:
        return getattr(obj, key, default)


def _model_uses_redshift(model_cfg) -> bool:
    if model_cfg is None:
        return False
    mc = _cfg_get(model_cfg, "model_config", None)
    if mc is None:
        mc = model_cfg
    try:
        dim = _cfg_get(mc, "redshift_cond_dim", 0)
    except Exception:
        dim = 0
    try:
        return int(dim) > 0
    except Exception:
        return False


def _ensure_redshift_batch(redshift, batch_size: int, device):
    if redshift is None:
        return None
    if not torch.is_tensor(redshift):
        redshift = torch.as_tensor(redshift, dtype=torch.float32)
    redshift = redshift.to(device=device, dtype=torch.float32)
    if redshift.ndim == 0:
        redshift = redshift.view(1, 1).repeat(batch_size, 1)
    elif redshift.ndim == 1:
        if redshift.numel() == 1:
            redshift = redshift.view(1, 1).repeat(batch_size, 1)
        elif redshift.shape[0] == batch_size:
            redshift = redshift.view(batch_size, 1)
        else:
            raise ValueError(f"Unsupported redshift shape {tuple(redshift.shape)} for batch_size={batch_size}")
    elif redshift.ndim == 2:
        if redshift.shape[0] == 1 and batch_size > 1:
            redshift = redshift.repeat(batch_size, 1)
        elif redshift.shape[0] != batch_size:
            raise ValueError(f"Unsupported redshift shape {tuple(redshift.shape)} for batch_size={batch_size}")
    else:
        raise ValueError(f"Unsupported redshift ndim={redshift.ndim}")
    return redshift


def _cfg_get_nested(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return obj.get(key, default)
    except Exception:
        return getattr(obj, key, default)



def _as_lens_light_enabled(value) -> bool:
    """Return whether lens-light data is explicitly enabled.

    Valid values are False/None for no lens light, or 'together'/'separate'
    for lens-light datasets. Boolean True is intentionally rejected so the
    dataset layout is not inferred silently.
    """
    if value is False or value is None:
        return False
    if isinstance(value, str):
        s = value.strip().lower()
        if s == "false":
            return False
        if s in {"together", "separate"}:
            return True
    raise ValueError("data.load_lens_light must be False, 'together', or 'separate'.")

def _resolve_lens_prior_mode(args, default="none") -> str:
    """Resolve the explicit prior topology from ``prior.mode``.

    The resolved mode is the only source of truth for semantic MCMC variables.
    Model config selection is handled separately under ``prior_models`` so a
    topology setting cannot silently inject stale checkpoint defaults.
    """
    prior_cfg = _cfg_get(args, "prior", None)
    mode = _cfg_get(prior_cfg, "mode", default)
    return normalize_lens_prior_mode(mode, default=default)


def _prior_model_cfg(args, branch: str):
    prior_models = _cfg_get(args, "prior_models", None)
    if prior_models is None:
        return None
    return _cfg_get(prior_models, branch, None)


def _required_prior_model_branches(mode: str):
    mode = normalize_lens_prior_mode(mode)
    if mode == "none":
        return ("source", "convergence")
    if mode == "coupled":
        return ("source", "coupled_lens")
    if mode == "separate":
        return ("source", "convergence", "lens_light")
    if mode == "hybrid":
        return ("source", "coupled_lens", "convergence", "lens_light")
    raise ValueError(f"Unsupported prior.mode={mode!r}.")


def _validate_prior_model_config(args, mode: str, *, lens_light_enabled: bool):
    mode = normalize_lens_prior_mode(mode)
    if mode in {"coupled", "separate", "hybrid"} and not lens_light_enabled:
        raise ValueError(
            f"prior.mode={mode!r} requires lens-light data. "
            "Use prior.mode=none or enable data.load_lens_light."
        )

    prior_models = _cfg_get(args, "prior_models", None)
    if prior_models is None:
        raise ValueError("Missing required prior_models config block.")

    allowed = {"source", "convergence", "coupled_lens", "lens_light"}
    required = _required_prior_model_branches(mode)
    required_set = set(required)

    extra_keys = set()
    if isinstance(prior_models, dict):
        extra_keys = {str(k) for k in prior_models.keys()} - allowed
    else:
        try:
            extra_keys = {str(k) for k in prior_models.keys()} - allowed
        except Exception:
            extra_keys = set()
    if extra_keys:
        raise ValueError(f"prior_models contains unsupported branches: {sorted(extra_keys)}")

    missing = [name for name in required if _prior_model_cfg(args, name) is None]
    if missing:
        raise ValueError(f"prior.mode={mode!r} requires prior_models entries: {missing}")

    forbidden = [
        name for name in sorted(allowed - required_set)
        if _prior_model_cfg(args, name) is not None
    ]
    if forbidden:
        raise ValueError(
            f"prior.mode={mode!r} does not use prior_models entries: {forbidden}. "
            "Remove unused model branches instead of keeping stale configs."
        )

    return required


def _build_model_conditioning(args, batch_size: int, device, *, source_redshift=None, lens_redshift=None, measurement=None):
    source_redshift = _ensure_redshift_batch(source_redshift, batch_size, device)
    lens_redshift = _ensure_redshift_batch(lens_redshift, batch_size, device)

    return build_prior_conditioning(
        args,
        batch_size,
        device,
        measurement=measurement,
        source_redshift=source_redshift,
        lens_redshift=lens_redshift,
    )



def _slice_model_conditioning(model_conditioning, start: int, end: int):
    """Slice per-sample conditioning tensors for the current minibatch.

    Runtime-only conditioning should be passed as a local sampler kwarg rather
    than attached to Hydra/OmegaConf args, which may be in struct mode.
    """
    if model_conditioning is None:
        return None

    def _slice_value(v):
        if torch.is_tensor(v):
            if v.ndim >= 1 and v.shape[0] >= end:
                return v[start:end]
            return v
        if isinstance(v, dict):
            return {kk: _slice_value(vv) for kk, vv in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(_slice_value(vv) for vv in v)
        return v

    if isinstance(model_conditioning, dict):
        return {k: _slice_value(v) for k, v in model_conditioning.items()}
    return model_conditioning

def _unpack_mock_block(block):
    if not isinstance(block, (tuple, list)):
        raise ValueError("Expected tuple/list from mock dataset get_block().")
    if len(block) == 3:
        source, convergence, lens_light = block
        source_redshift = None
        lens_redshift = None
    elif len(block) == 5:
        source, convergence, lens_light, source_redshift, lens_redshift = block
    else:
        raise ValueError(f"Unexpected mock block length={len(block)}")
    return source, convergence, lens_light, source_redshift, lens_redshift


def _unpack_observation_block(block):
    if not isinstance(block, (tuple, list)):
        raise ValueError("Expected tuple/list from observation dataset get_observation_block().")
    lens_light = None
    if len(block) == 6:
        source, convergence, y_n, sigma, eval_mask, obs_meta = block
        source_redshift = None
        lens_redshift = None
    elif len(block) == 8:
        source, convergence, y_n, sigma, eval_mask, source_redshift, lens_redshift, obs_meta = block
    elif len(block) == 9:
        source, convergence, lens_light, y_n, sigma, eval_mask, source_redshift, lens_redshift, obs_meta = block
    else:
        raise ValueError(f"Unexpected observation block length={len(block)}")
    return source, convergence, lens_light, y_n, sigma, eval_mask, source_redshift, lens_redshift, obs_meta


def _normalize_inference_mode(args):
    cand = getattr(args, "inference_mode", None)
    if cand is None:
        return "joint"
    cand = str(cand).strip().lower()
    if cand not in {"joint", "source_only", "lens_only"}:
        raise ValueError(f"Unknown inference_mode={cand!r}; expected joint, source_only, or lens_only.")
    return cand


def _panel_mode_from_inference_mode(mode: str) -> str:
    m = str(mode).strip().lower()
    if m == "source_only":
        return "source"
    if m == "lens_only":
        return "lens"
    if m == "joint":
        return "joint"
    raise ValueError(f"Unknown inference_mode={mode!r}; expected joint, source_only, or lens_only.")


def _build_lens_model(args, device, *, requires_grad=False, has_lens_light_data=True):
    from model import get_model

    lens_prior_mode = _resolve_lens_prior_mode(args)
    lens_light_enabled = bool(has_lens_light_data) if isinstance(has_lens_light_data, bool) else _as_lens_light_enabled(has_lens_light_data)
    required = _validate_prior_model_config(args, lens_prior_mode, lens_light_enabled=lens_light_enabled)

    model = {"_lens_prior_mode": lens_prior_mode}
    for branch in required:
        model[branch] = get_model(**_prior_model_cfg(args, branch), requires_grad=requires_grad).to(device)

    if lens_prior_mode == "hybrid":
        prior_cfg = _cfg_get(args, "prior", None)
        model["_lens_hybrid_weights"] = _cfg_get(prior_cfg, "hybrid_weights", None)

    operator_cfg = _cfg_get(getattr(args, "task", None), "operator", None)
    bands = _cfg_get(operator_cfg, "bands", ["i"])
    source_planes_cfg = _cfg_get(operator_cfg, "source_planes", None)
    source_plane_count = None
    if source_planes_cfg is not None and bool(_cfg_get(source_planes_cfg, "enabled", False)):
        source_redshifts = _cfg_get(source_planes_cfg, "source_redshifts", None)
        if source_redshifts is None:
            raise ValueError("task.operator.source_planes.enabled=true requires source_redshifts")
        source_plane_count = len(list(source_redshifts))
        model["_source_plane_count"] = int(source_plane_count)
        model["_physical_band_count"] = len(list(bands)) if not isinstance(bands, str) else 1
    validate_prior_model_channels(
        model, bands=bands, mode=lens_prior_mode, source_plane_count=source_plane_count
    )
    return model


def _resolve_sigma_for_sample(sigma, sample_idx: int, num_samples: int):
    if isinstance(sigma, (float, int, np.floating, np.integer)):
        return float(sigma)

    s = sigma.detach().cpu() if torch.is_tensor(sigma) else torch.as_tensor(sigma)
    if s.ndim == 0 or s.numel() == 1:
        return float(s.reshape(-1)[0].item())

    if s.ndim == 4:
        if s.shape[0] == 1:
            s = s[0]
        elif s.shape[0] == num_samples:
            s = s[sample_idx]
        else:
            raise ValueError(f"Unsupported sigma shape {tuple(s.shape)} for num_samples={num_samples}")
    elif s.ndim == 3:
        if s.shape[0] == num_samples:
            s = s[sample_idx]
    elif s.ndim == 2:
        pass
    else:
        raise ValueError(f"Unsupported sigma shape {tuple(s.shape)}")
    return s.squeeze()


def _cfg_candidates_for_mock_amp(args):
    """Return explicit task operator config locations for mock amplitudes."""
    task_cfg = getattr(args, "task", None)
    candidates = []

    op_cfg = _cfg_get(task_cfg, "operator", None)
    if op_cfg is not None:
        candidates.append(op_cfg)

    tg = getattr(args, "task_group", None)
    if isinstance(tg, str) and tg and not tg.startswith("["):
        group_cfg = _cfg_get(task_cfg, tg, None)
        if group_cfg is not None:
            group_op_cfg = _cfg_get(group_cfg, "operator", None)
            if group_op_cfg is not None:
                candidates.append(group_op_cfg)

    return candidates


def _cfg_first(candidates, key, default=None):
    for cfg in candidates:
        val = _cfg_get(cfg, key, None)
        if val is not None:
            return val
    return default


def _normalize_amp_mode(mode, *, default="uniform"):
    if mode is None:
        mode = default
    mode = str(mode).strip().lower()
    if mode not in {"uniform", "fixed"}:
        raise ValueError(f"Unsupported mock amplitude mode {mode!r}; use 'uniform' or 'fixed'.")
    return mode


def _parse_simple_list_value(value):
    """Parse scalar/list/Hydra-list strings without depending on OmegaConf at runtime."""
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"none", "null"}:
            return None
        if text.startswith("[") and text.endswith("]"):
            body = text[1:-1].strip()
            if not body:
                return []
            return [float(x.strip().strip("'\"")) for x in body.split(",")]
        return float(text)
    return value


def _as_amp_tensor(value, *, batch_size: int, channels: int, device, dtype=torch.float32, default=1.0):
    value = _parse_simple_list_value(default if value is None else value)
    t = torch.as_tensor(value, device=device, dtype=dtype)
    if t.ndim == 0 or t.numel() == 1:
        return t.reshape(1, 1, 1, 1).expand(batch_size, channels, 1, 1).clone()
    flat = t.reshape(-1)
    if flat.numel() == channels:
        return flat.view(1, channels, 1, 1).expand(batch_size, channels, 1, 1).clone()
    if flat.numel() == batch_size:
        return flat.view(batch_size, 1, 1, 1).expand(batch_size, channels, 1, 1).clone()
    if flat.numel() == batch_size * channels:
        return flat.view(batch_size, channels, 1, 1).clone()
    raise ValueError(f"Amplitude value must be scalar, length C={channels}, length B={batch_size}, or length B*C; got {tuple(t.shape)}.")


def _amp_range_ok(lo, hi) -> bool:
    try:
        return bool(torch.all(torch.as_tensor(_parse_simple_list_value(lo)) <= torch.as_tensor(_parse_simple_list_value(hi))))
    except Exception:
        return True


def _get_mock_amp_config(args, observation_mode: bool, has_light: bool):
    candidates = _cfg_candidates_for_mock_amp(args)
    cfg = {
        "source_gt_amp_mode": _normalize_amp_mode(_cfg_first(candidates, "source_gt_amp_mode", "uniform")),
        "lens_light_gt_amp_mode": _normalize_amp_mode(_cfg_first(candidates, "lens_light_gt_amp_mode", "uniform")),
        "source_gt_amp_value": _parse_simple_list_value(_cfg_first(candidates, "source_gt_amp_value", 1.0)),
        "lens_light_gt_amp_value": _parse_simple_list_value(_cfg_first(candidates, "lens_light_gt_amp_value", 20.0)),
        "source_gt_amp_min": _parse_simple_list_value(_cfg_first(candidates, "source_gt_amp_min", 1.0)),
        "source_gt_amp_max": _parse_simple_list_value(_cfg_first(candidates, "source_gt_amp_max", 3.0)),
        "lens_light_gt_amp_min": _parse_simple_list_value(_cfg_first(candidates, "lens_light_gt_amp_min", 5.0)),
        "lens_light_gt_amp_max": _parse_simple_list_value(_cfg_first(candidates, "lens_light_gt_amp_max", 100.0)),
    }
    if not _amp_range_ok(cfg["source_gt_amp_min"], cfg["source_gt_amp_max"]):
        raise ValueError("source_gt_amp_min must be <= source_gt_amp_max elementwise.")
    if not _amp_range_ok(cfg["lens_light_gt_amp_min"], cfg["lens_light_gt_amp_max"]):
        raise ValueError("lens_light_gt_amp_min must be <= lens_light_gt_amp_max elementwise.")
    if observation_mode:
        cfg["source_gt_amp_mode"] = "fixed"
        cfg["source_gt_amp_value"] = 1.0
        cfg["lens_light_gt_amp_mode"] = "fixed"
        cfg["lens_light_gt_amp_value"] = 1.0
    if not has_light:
        cfg["lens_light_gt_amp_mode"] = "fixed"
        cfg["lens_light_gt_amp_value"] = 0.0
    return cfg


def _sample_gt_amplitudes(
    batch_size: int,
    device,
    *,
    args,
    observation_mode: bool,
    has_light: bool,
    channels: int = 1,
    global_start_index: int = 0,
    randomness_policy: str = "legacy_device_stream",
    randomness_base_seed: Optional[int] = None,
):
    cfg = _get_mock_amp_config(args, observation_mode, has_light)
    C = int(channels)
    policy = str(randomness_policy or "legacy_device_stream").strip().lower()

    if policy == "cpu_per_sample_v1":
        from utils.reproducibility import cpu_per_sample_uniform

        indices = range(int(global_start_index), int(global_start_index) + int(batch_size))
        mock_seed = int(getattr(args, "seed", 0) if randomness_base_seed is None else randomness_base_seed)
        source_u = cpu_per_sample_uniform(
            base_seed=mock_seed,
            purpose="mock_source_gt_amplitude",
            global_sample_indices=indices,
            sample_shape=(C, 1, 1),
            dtype=torch.float32,
        ).to(device=device)
        lens_u = cpu_per_sample_uniform(
            base_seed=mock_seed,
            purpose="mock_lens_light_gt_amplitude",
            global_sample_indices=range(int(global_start_index), int(global_start_index) + int(batch_size)),
            sample_shape=(C, 1, 1),
            dtype=torch.float32,
        ).to(device=device)
    elif policy == "legacy_device_stream":
        g = torch.Generator(device=device)
        try:
            g.manual_seed(int(getattr(args, "seed", 0)))
        except Exception:
            pass
        source_u = torch.rand((batch_size, C, 1, 1), generator=g, device=device)
        lens_u = torch.rand((batch_size, C, 1, 1), generator=g, device=device)
    else:
        raise ValueError(f"Unsupported mock randomness policy {policy!r}")

    if cfg["source_gt_amp_mode"] == "uniform":
        lo = _as_amp_tensor(cfg["source_gt_amp_min"], batch_size=batch_size, channels=C, device=device)
        hi = _as_amp_tensor(cfg["source_gt_amp_max"], batch_size=batch_size, channels=C, device=device)
        a = lo + (hi - lo) * source_u
    else:
        a = _as_amp_tensor(cfg["source_gt_amp_value"], batch_size=batch_size, channels=C, device=device)

    if has_light:
        if cfg["lens_light_gt_amp_mode"] == "uniform":
            lo = _as_amp_tensor(cfg["lens_light_gt_amp_min"], batch_size=batch_size, channels=C, device=device)
            hi = _as_amp_tensor(cfg["lens_light_gt_amp_max"], batch_size=batch_size, channels=C, device=device)
            b = lo + (hi - lo) * lens_u
        else:
            b = _as_amp_tensor(cfg["lens_light_gt_amp_value"], batch_size=batch_size, channels=C, device=device)
    else:
        b = torch.zeros((batch_size, C, 1, 1), device=device)
    return a, b

def _broadcast_amp_like(amp, ref):
    if amp is None:
        return None
    if torch.is_tensor(amp):
        a = amp.detach().to(device=ref.device, dtype=ref.dtype)
    else:
        a = torch.as_tensor(_parse_simple_list_value(amp), device=ref.device, dtype=ref.dtype)
    B = ref.shape[0]
    C = ref.shape[1] if ref.ndim >= 2 else 1
    if a.ndim == 0 or a.numel() == 1:
        return a.reshape(1, 1, 1, 1).expand(B, C, 1, 1)
    if a.ndim >= 4:
        while a.ndim > 4 and a.shape[0] == 1:
            a = a.squeeze(0)
        if a.shape[0] == 1 and B > 1:
            a = a.expand(B, *a.shape[1:])
        if a.shape[1] == 1 and C > 1:
            a = a.expand(a.shape[0], C, *a.shape[2:])
        return a[..., :1, :1]
    flat = a.reshape(-1)
    if flat.numel() == C:
        return flat.view(1, C, 1, 1).expand(B, C, 1, 1)
    if flat.numel() == B:
        return flat.view(B, 1, 1, 1).expand(B, C, 1, 1)
    if flat.numel() == B * C:
        return flat.view(B, C, 1, 1)
    raise ValueError(f"Amplitude shape {tuple(a.shape)} is not broadcastable to [B={B},C={C},1,1].")


def _get_current_amp_tensors(operator, ref_source, ref_light=None):
    a = getattr(operator, "last_amp_a", None)
    b = getattr(operator, "last_amp_b", None)
    a = _broadcast_amp_like(a, ref_source) if a is not None else torch.ones((ref_source.shape[0], 1, 1, 1), device=ref_source.device, dtype=ref_source.dtype)
    if ref_light is None:
        b = None
    else:
        b = _broadcast_amp_like(b, ref_light) if b is not None else torch.ones((ref_light.shape[0], 1, 1, 1), device=ref_light.device, dtype=ref_light.dtype)
    return a, b


def _broadcast_amp_like_run_batch(amp, ref):
    """Broadcast amplitudes to a stacked ``[R,B,C,1,1]`` tensor.

    Final evaluation stores reconstructed light-like tensors as
    ``[num_runs, batch, channels, height, width]``.  The regular per-batch
    amplitude helper intentionally interprets the first two tensor dimensions
    as ``[B,C]`` and therefore must not be applied directly to this stacked
    layout: doing so can duplicate the batch dimension when ``num_runs == 1``.
    """
    if ref.ndim != 5:
        raise ValueError(
            f"Stacked run/batch amplitude broadcasting expects ref [R,B,C,H,W], "
            f"got {tuple(ref.shape)}"
        )
    if torch.is_tensor(amp):
        a = amp.detach().to(device=ref.device, dtype=ref.dtype)
    else:
        a = torch.as_tensor(
            _parse_simple_list_value(amp), device=ref.device, dtype=ref.dtype
        )

    runs, batch, channels = (int(ref.shape[0]), int(ref.shape[1]), int(ref.shape[2]))
    target_shape = (runs, batch, channels, 1, 1)
    if a.ndim == 0 or a.numel() == 1:
        return a.reshape(1, 1, 1, 1, 1).expand(target_shape)

    if a.ndim == 4:
        # A single-run stacked result may carry amplitudes as [B,C,1,1].
        if runs != 1:
            raise ValueError(
                f"Amplitude shape {tuple(a.shape)} omits the run dimension for "
                f"a {runs}-run tensor."
            )
        a = a.unsqueeze(0)
    elif a.ndim < 4:
        flat = a.reshape(-1)
        if flat.numel() == channels:
            a = flat.view(1, 1, channels, 1, 1)
        elif flat.numel() == batch:
            a = flat.view(1, batch, 1, 1, 1)
        elif flat.numel() == runs * batch:
            a = flat.view(runs, batch, 1, 1, 1)
        elif flat.numel() == runs * batch * channels:
            a = flat.view(runs, batch, channels, 1, 1)
        else:
            raise ValueError(
                f"Amplitude shape {tuple(a.shape)} is not broadcastable to "
                f"[R={runs},B={batch},C={channels},1,1]."
            )
    elif a.ndim != 5:
        raise ValueError(
            f"Amplitude shape {tuple(a.shape)} is not broadcastable to "
            f"[R={runs},B={batch},C={channels},1,1]."
        )

    a = a[..., :1, :1]
    for dim, (actual, expected) in enumerate(zip(a.shape, target_shape)):
        if int(actual) not in (1, int(expected)):
            raise ValueError(
                f"Amplitude shape {tuple(a.shape)} is not broadcastable to "
                f"{target_shape}: dimension {dim} is {actual}, expected 1 or {expected}."
            )
    return a.expand(target_shape)


def _scale_lightlike_for_display(x, amp):
    if x is None:
        return None
    if amp is None:
        return x
    if x.ndim == 5:
        return x * _broadcast_amp_like_run_batch(amp, x)
    if x.ndim != 4:
        raise ValueError(
            "Amplitude-scaled light-like tensors must have shape [B,C,H,W] or "
            f"[R,B,C,H,W], got {tuple(x.shape)}"
        )
    return x * _broadcast_amp_like(amp, x)



def _detach_amp_for_storage(amp, ref):
    """Return an amplitude tensor detached and broadcast to (B,1,1,1)."""
    if amp is None:
        return None
    return _broadcast_amp_like(amp, ref).detach()


def _forward_measurement_components_with_explicit_amplitudes(
    operator,
    source_raw,
    convergence,
    lens_light_raw=None,
    amp_a=None,
    amp_b=None,
):
    """Return non-mutating source, lens-light, and total measurement forwards."""
    if not hasattr(operator, "forward_measurement_components_with_amplitudes"):
        raise RuntimeError(
            "Explicit evaluation forwards require "
            "operator.forward_measurement_components_with_amplitudes"
        )
    return operator.forward_measurement_components_with_amplitudes(
        source_raw,
        convergence,
        lens_light=lens_light_raw,
        source_amplitude=1.0 if amp_a is None else amp_a,
        lens_light_amplitude=(
            None
            if lens_light_raw is None
            else (1.0 if amp_b is None else amp_b)
        ),
        gt_input=True,
    )


def _forward_with_explicit_amplitudes(
    operator,
    source_raw,
    convergence,
    lens_light_raw=None,
    amp_a=None,
    amp_b=None,
):
    """Forward raw physical fields with explicit amplitudes and no cache mutation."""
    return _forward_measurement_components_with_explicit_amplitudes(
        operator,
        source_raw,
        convergence,
        lens_light_raw,
        amp_a,
        amp_b,
    )["total"]


def _make_observation_placeholder_gt(source, convergence, has_light: bool, lens_light=None):
    gt_source = torch.ones_like(source)
    gt_convergence = torch.ones_like(convergence)
    if not has_light:
        gt_lens_light = None
    elif lens_light is not None:
        gt_lens_light = torch.ones_like(lens_light)
    else:
        # Historical multiband observation paths use matching source/light channels.
        gt_lens_light = torch.ones_like(source)
    return gt_source, gt_convergence, gt_lens_light


def _save_gt_block(
    *,
    root: Path,
    start_idx: int,
    source: torch.Tensor,
    convergence: torch.Tensor,
    y: torch.Tensor,
    y_n: torch.Tensor,
    lens_light: torch.Tensor = None,
    y_source_only: torch.Tensor = None,
    y_n_source_only: torch.Tensor = None,
):
    gt_root = safe_dir(root / "gt")
    B = int(source.shape[0])
    for i in range(B):
        abs_idx = start_idx + i
        gt_dir = safe_dir(gt_root / f"{abs_idx:05d}")
        _save_gt_per_sample(
            gt_dir,
            source[i].detach().squeeze().cpu().numpy(),
            convergence[i].detach().squeeze().cpu().numpy(),
            y[i].detach().squeeze().cpu().numpy(),
            y_n[i].detach().squeeze().cpu().numpy(),
            None if lens_light is None else lens_light[i].detach().squeeze().cpu().numpy(),
            None if y_source_only is None else y_source_only[i].detach().squeeze().cpu().numpy(),
            None if y_n_source_only is None else y_n_source_only[i].detach().squeeze().cpu().numpy(),
        )


def _save_final_artifacts_block_batch(
    *,
    root: Path,
    sampler_mode: str,
    run_id: int,
    start_idx: int,
    batch_local_offset: int,
    gt_source_b: torch.Tensor,
    gt_conv_b: torch.Tensor,
    gt_y_b: torch.Tensor,
    y_n_b: torch.Tensor,
    sigma,
    src_phys_b: torch.Tensor,
    conv_phys_b: torch.Tensor,
    yhat_b: torch.Tensor,
    geometry: StrongLensingGeometry,
    gt_light_b: torch.Tensor = None,
    light_phys_b: torch.Tensor = None,
    yhat_source_only_b: torch.Tensor = None,
    gt_y_source_only_b: torch.Tensor = None,
    y_n_source_only_b: torch.Tensor = None,
):
    """Save final per-sample artifacts for sweep runs.

    Supports source, convergence, and optional lens light. Sigma can be a scalar
    or a per-sample/per-pixel map; residual_y_n is computed with the matching
    sample-specific sigma.
    """
    conv_measurement_crop = build_lens_plane_measurement_crop(geometry, "convergence")
    lens_light_measurement_crop = build_lens_plane_measurement_crop(geometry, "lens_light")
    B = int(src_phys_b.shape[0])

    for j in range(B):
        abs_idx = start_idx + batch_local_offset + j
        sample_tag = f"{abs_idx:05d}/run{run_id:04d}"
        final_dir = safe_dir(root / "final" / sample_tag / sampler_mode)

        src_x0hat_np = src_phys_b[j].detach().squeeze().cpu().numpy()
        conv_x0hat_np = conv_phys_b[j].detach().squeeze().cpu().numpy()
        yhat_np = yhat_b[j].detach().squeeze().cpu().numpy()

        src_np = gt_source_b[j].detach().squeeze().cpu().numpy()
        conv_np = gt_conv_b[j].detach().squeeze().cpu().numpy()
        y_np = gt_y_b[j].detach().squeeze().cpu().numpy()
        y_n_np = y_n_b[j].detach().squeeze().cpu().numpy()

        sigma_this = _resolve_sigma_for_sample(sigma, j, B)
        if torch.is_tensor(sigma_this):
            sigma_np = sigma_this.detach().cpu().numpy()
        else:
            sigma_np = float(sigma_this)

        resid_src_np = np.nan_to_num(src_x0hat_np - src_np)
        resid_conv_np = np.nan_to_num(conv_x0hat_np - conv_np)
        resid_y_np = np.nan_to_num(yhat_np - y_np)
        resid_yn_np = np.nan_to_num((yhat_np - y_n_np) / sigma_np)

        yhat_source_only_np = None if yhat_source_only_b is None else yhat_source_only_b[j].detach().squeeze().cpu().numpy()
        gt_y_source_only_np = None if gt_y_source_only_b is None else gt_y_source_only_b[j].detach().squeeze().cpu().numpy()
        y_n_source_only_np = None if y_n_source_only_b is None else y_n_source_only_b[j].detach().squeeze().cpu().numpy()
        resid_y_source_only_np = None
        if yhat_source_only_np is not None and gt_y_source_only_np is not None:
            resid_y_source_only_np = np.nan_to_num(yhat_source_only_np - gt_y_source_only_np)

        _save_final_artifacts_per_sample_source(
            final_dir,
            x0hat_np=src_x0hat_np,
            yhat_np=yhat_np,
            resid_src_np=resid_src_np,
            resid_y_np=resid_y_np,
            resid_yn_np=resid_yn_np,
        )
        _save_final_artifacts_per_sample_conv(
            final_dir,
            measurement_crop=conv_measurement_crop,
            x0hat_np=conv_x0hat_np,
            yhat_np=yhat_np,
            resid_conv_np=resid_conv_np,
            resid_y_np=resid_y_np,
            resid_yn_np=resid_yn_np,
        )
        _save_final_artifacts_per_sample_measurement(
            final_dir,
            yhat_np=yhat_np,
            resid_y_np=resid_y_np,
            resid_yn_np=resid_yn_np,
            yhat_source_only_np=yhat_source_only_np,
            ygt_source_only_np=gt_y_source_only_np,
            y_n_source_only_np=y_n_source_only_np,
            resid_y_source_only_np=resid_y_source_only_np,
            valid_pixel_mask_np=None,
        )

        if gt_light_b is not None and light_phys_b is not None:
            light_x0hat_np = light_phys_b[j].detach().squeeze().cpu().numpy()
            light_np = gt_light_b[j].detach().squeeze().cpu().numpy()
            resid_light_np = np.nan_to_num(light_x0hat_np - light_np)
            _save_final_artifacts_per_sample_lens_light(
                final_dir,
                measurement_crop=lens_light_measurement_crop,
                x0hat_np=light_x0hat_np,
                yhat_np=yhat_np,
                resid_light_np=resid_light_np,
                resid_y_np=resid_y_np,
                resid_yn_np=resid_yn_np,
            )
