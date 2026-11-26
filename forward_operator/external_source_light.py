"""Loading and materialization of fixed external source-plane light profiles."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import torch

from utils.spatial import resample_centered_field_to_fov
from forward_operator.latent_mappings import apply_inverse_latent_mapping, apply_latent_mapping_from_physical

try:
    from astropy.io import fits
except Exception:  # pragma: no cover
    fits = None

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None

try:
    from omegaconf import OmegaConf
except Exception:  # pragma: no cover
    OmegaConf = None


def _plain_mapping(value):
    if value is None:
        return {}
    if OmegaConf is not None:
        try:
            if OmegaConf.is_config(value):
                return OmegaConf.to_container(value, resolve=True)
        except Exception:
            pass
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(
        "task.external_source_light must be a mapping or null, got %s"
        % type(value).__name__
    )


def _bool_value(value, default=False):
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", "none", "null", ""}:
        return False
    raise ValueError("Boolean config value expected, got %r" % (value,))


def external_source_light_source(config):
    """Return the configured external-reference provider for an enabled config."""
    cfg = _plain_mapping(config)
    if not cfg or not _bool_value(cfg.get("enabled", False), default=False):
        return None
    source_name = str(cfg.get("source", "file") or "file").strip().lower()
    if source_name not in {"file", "mock_gt"}:
        raise ValueError("task.external_source_light.source must be file or mock_gt")
    return source_name


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_state_for_mode(mode):
    mode = str(mode).strip().lower()
    if mode in {"pnpdm", "both"}:
        return "x0hat"
    if mode == "daps":
        return "x0y"
    if mode == "dps":
        return "xt"
    raise ValueError(
        "result_sampler_mode must be daps, pnpdm, both, dps, or auto; got %r" % mode
    )


def _normalize_sample_indices(value):
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"none", "null"}:
            return None
        value = [part.strip() for part in text.strip("[]").split(",") if part.strip()]
    if isinstance(value, (int, np.integer)):
        return [int(value)]
    out = [int(item) for item in value]
    if len(set(out)) != len(out):
        raise ValueError("result_sample_indices contains duplicate sample IDs")
    return out


def _nearest_result_config(path):
    current = Path(path).resolve()
    if current.is_file():
        current = current.parent
    for directory in (current,) + tuple(current.parents):
        candidate = directory / "config.yaml"
        if not candidate.is_file():
            continue
        if yaml is None:
            raise ImportError("PyYAML is required to read saved result config.yaml")
        payload = yaml.safe_load(candidate.read_text())
        if not isinstance(payload, Mapping):
            raise ValueError("Saved result config must be a mapping: %s" % candidate)
        try:
            fov = payload["task"]["operator"]["source_fov"]
        except Exception:
            fov = None
        if fov is None:
            raise ValueError(
                "Saved result config does not define task.operator.source_fov: %s" % candidate
            )
        fov = float(fov)
        if not math.isfinite(fov) or fov <= 0.0:
            raise ValueError("Saved result source_fov must be finite and positive: %s" % candidate)
        return fov, candidate
    return None, None


def _resolve_result_files(path, cfg):
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        return None

    run_id = int(cfg.get("result_run_id", 0))
    requested_mode = str(cfg.get("result_sampler_mode", "auto") or "auto").strip().lower()
    requested_state = str(cfg.get("result_state", "canonical") or "canonical").strip().lower()
    requested_samples = _normalize_sample_indices(cfg.get("result_sample_indices"))

    if root.name == "recon":
        parent_mode = root.parent.name.strip().lower()
        mode = requested_mode
        if mode == "auto" and parent_mode in {"daps", "pnpdm", "dps"}:
            mode = parent_mode
        if requested_state == "canonical":
            if mode == "auto":
                candidates = sorted(root.glob("source_*_final.npy"))
                if len(candidates) != 1:
                    raise RuntimeError(
                        "Cannot resolve canonical source state from direct recon directory %s; "
                        "set result_sampler_mode or result_state explicitly. Candidates=%s"
                        % (root, [p.name for p in candidates])
                    )
                files = candidates
                state = candidates[0].name[len("source_") : -len("_final.npy")]
            else:
                state = _canonical_state_for_mode(mode)
                files = [root / ("source_%s_final.npy" % state)]
        else:
            state = requested_state
            files = [root / ("source_%s_final.npy" % state)]
        missing = [str(p) for p in files if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing saved source artifact(s): %s" % missing)
        if requested_samples not in (None, [0]):
            raise ValueError(
                "A direct recon directory represents one artifact; result_sample_indices must be null or [0]"
            )
        return files, {
            "source_kind": "saved_result",
            "result_root": str(root),
            "result_sampler_mode": mode,
            "result_state": state,
            "result_sample_indices": [0],
        }

    final_root = root / "final"
    if not final_root.is_dir():
        return None
    mode_candidates = [requested_mode] if requested_mode != "auto" else ["pnpdm", "daps", "dps"]
    selected_mode = None
    recon_dirs = None
    for mode in mode_candidates:
        found = sorted(final_root.glob("*/run%04d/%s/recon" % (run_id, mode)))
        if found:
            selected_mode = mode
            recon_dirs = found
            break
    if not recon_dirs:
        raise FileNotFoundError(
            "No saved source recon directories found under %s for run%04d and sampler_mode=%r"
            % (final_root, run_id, requested_mode)
        )
    sample_map = {int(p.parents[2].name): p for p in recon_dirs}
    sample_ids = sorted(sample_map) if requested_samples is None else list(requested_samples)
    missing_samples = [sample_id for sample_id in sample_ids if sample_id not in sample_map]
    if missing_samples:
        raise FileNotFoundError(
            "Saved result samples %s not found under %s; available=%s"
            % (missing_samples, root, sorted(sample_map))
        )
    state = _canonical_state_for_mode(selected_mode) if requested_state == "canonical" else requested_state
    files = [sample_map[sample_id] / ("source_%s_final.npy" % state) for sample_id in sample_ids]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing saved source artifact(s): %s" % missing)
    return files, {
        "source_kind": "saved_result",
        "result_root": str(root),
        "result_sampler_mode": selected_mode,
        "result_state": state,
        "result_sample_indices": sample_ids,
    }


def _resolve_input_files(path, cfg):
    input_path = Path(str(path)).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError("External source-light path does not exist: %s" % input_path)
    if input_path.is_file():
        return [input_path], {"source_kind": "file"}
    result = _resolve_result_files(input_path, cfg)
    if result is None:
        raise ValueError(
            "External source-light directory is not a recognized completed result/recon directory: %s. "
            "For standalone profiles, point path directly at the FITS/NPY/NPZ source-plane image."
            % input_path
        )
    return result


def _load_one(path, *, fmt="auto", array_key=None, hdu=None):
    path = Path(path)
    format_name = str(fmt or "auto").strip().lower()
    if format_name == "auto":
        suffix = path.suffix.lower()
        if suffix == ".npy":
            format_name = "npy"
        elif suffix == ".npz":
            format_name = "npz"
        elif suffix in {".fits", ".fit", ".fts"}:
            format_name = "fits"
        else:
            raise ValueError(
                "format='auto' cannot infer parser from extension %r for %s" % (suffix, path)
            )
    if format_name == "npy":
        array = np.load(str(path), allow_pickle=False)
    elif format_name == "npz":
        with np.load(str(path), allow_pickle=False) as payload:
            keys = list(payload.files)
            if array_key is None:
                if len(keys) != 1:
                    raise ValueError(
                        "NPZ external source-light input contains %d arrays %s; set array_key explicitly"
                        % (len(keys), keys)
                    )
                key = keys[0]
            else:
                key = str(array_key)
                if key not in payload:
                    raise KeyError("array_key=%r not found in %s; keys=%s" % (key, path, keys))
            array = payload[key]
    elif format_name == "fits":
        if fits is None:
            raise ImportError("astropy is required to load FITS external source-light models")
        with fits.open(str(path), memmap=False) as hdul:
            if hdu is None:
                candidates = [
                    idx for idx, item in enumerate(hdul)
                    if getattr(item, "data", None) is not None and np.asarray(item.data).ndim >= 2
                ]
                if len(candidates) != 1:
                    raise ValueError(
                        "FITS external source-light input has %d image HDUs %s; set hdu explicitly"
                        % (len(candidates), candidates)
                    )
                index = candidates[0]
            else:
                index = hdu
            data = hdul[index].data
            if data is None:
                raise ValueError("Selected FITS HDU %r has no image data: %s" % (hdu, path))
            array = np.asarray(data)
    else:
        raise ValueError("format must be auto, npy, npz, or fits; got %r" % format_name)
    array = np.asarray(array)
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("External source-light array must be numeric, got dtype=%s" % array.dtype)
    if not np.isfinite(array).all():
        raise ValueError("External source-light array contains NaN/Inf: %s" % path)
    return array.astype(np.float32, copy=False), format_name


def _candidate_layouts(array, *, batch_size, channels):
    shape = tuple(int(v) for v in array.shape)
    candidates = []
    if array.ndim == 2:
        candidates.append(("hw", array[None, None]))
    elif array.ndim == 3:
        if shape[0] == channels:
            candidates.append(("chw", array[None]))
        if shape[2] == channels:
            candidates.append(("hwc", np.moveaxis(array, -1, 0)[None]))
        if channels == 1 and shape[0] in {1, batch_size}:
            candidates.append(("bhw", array[:, None]))
    elif array.ndim == 4:
        if shape[0] in {1, batch_size} and shape[1] == channels:
            candidates.append(("bchw", array))
        if shape[0] in {1, batch_size} and shape[3] == channels:
            candidates.append(("bhwc", np.moveaxis(array, -1, 1)))
    return candidates


def _normalize_layout(array, *, layout, batch_size, channels, source_label):
    layout_name = str(layout or "auto").strip().lower()
    valid = {"auto", "hw", "chw", "hwc", "bhw", "bchw", "bhwc"}
    if layout_name not in valid:
        raise ValueError("layout must be one of %s, got %r" % (sorted(valid), layout_name))
    if layout_name == "auto":
        raw = _candidate_layouts(array, batch_size=batch_size, channels=channels)
        normalized = []
        for name, value in raw:
            if not any(
                tuple(existing[1].shape) == tuple(value.shape) and np.array_equal(existing[1], value)
                for existing in normalized
            ):
                normalized.append((name, value))
        if len(normalized) != 1:
            raise ValueError(
                "layout='auto' is %s for external source-light shape %s from %s with target B=%d, C=%d. "
                "Valid interpretations=%s; set layout explicitly."
                % (
                    "unsupported" if not normalized else "ambiguous",
                    tuple(array.shape), source_label, batch_size, channels,
                    [name for name, _ in normalized],
                )
            )
        return normalized[0][1], normalized[0][0]
    expected_ndim = {"hw": 2, "chw": 3, "hwc": 3, "bhw": 3, "bchw": 4, "bhwc": 4}[layout_name]
    if array.ndim != expected_ndim:
        raise ValueError(
            "layout=%r expects rank %d, got shape %s from %s"
            % (layout_name, expected_ndim, tuple(array.shape), source_label)
        )
    if layout_name == "hw":
        normalized = array[None, None]
    elif layout_name == "chw":
        normalized = array[None]
    elif layout_name == "hwc":
        normalized = np.moveaxis(array, -1, 0)[None]
    elif layout_name == "bhw":
        normalized = array[:, None]
    elif layout_name == "bchw":
        normalized = array
    else:
        normalized = np.moveaxis(array, -1, 1)
    return normalized, layout_name


@dataclass(frozen=True)
class ExternalSourceLightReference:
    """Coherent external source representation on the source/model grid."""

    original_physical: torch.Tensor
    model_normalized_physical: torch.Tensor
    model_domain_target: torch.Tensor
    reference_amplitude: torch.Tensor
    reference_amplitude_source: str
    metadata: Dict[str, Any]

    def __post_init__(self):
        tensors = {
            "original_physical": self.original_physical,
            "model_normalized_physical": self.model_normalized_physical,
            "model_domain_target": self.model_domain_target,
            "reference_amplitude": self.reference_amplitude,
        }
        for name, tensor in tensors.items():
            if not torch.is_tensor(tensor):
                raise TypeError("External source-light %s must be a torch.Tensor" % name)
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError("External source-light %s contains NaN/Inf" % name)
        for name in ("original_physical", "model_normalized_physical", "model_domain_target"):
            if tensors[name].ndim != 4:
                raise ValueError("External source-light %s must be BCHW" % name)
        if tuple(self.model_normalized_physical.shape) != tuple(self.model_domain_target.shape):
            raise ValueError("External source-light model physical/latent target shapes must match")
        if self.reference_amplitude.ndim != 4 or tuple(self.reference_amplitude.shape[-2:]) != (1, 1):
            raise ValueError("External source-light reference_amplitude must have shape [B,C,1,1]")
        if bool((self.reference_amplitude <= 0).any()):
            raise ValueError("External source-light reference_amplitude must be strictly positive")
        batches = {
            int(self.original_physical.shape[0]),
            int(self.model_domain_target.shape[0]),
            int(self.reference_amplitude.shape[0]),
        }
        if len(batches) != 1:
            raise ValueError("External source-light reference batch dimensions are inconsistent: %s" % sorted(batches))

    @property
    def batch_size(self):
        return int(self.model_domain_target.shape[0])

    @property
    def model_physical(self):
        return self.model_normalized_physical * self.reference_amplitude

    def evaluation_views(self, num_runs):
        num_runs = int(num_runs)
        if num_runs <= 0:
            raise ValueError("num_runs must be positive")
        return {
            "model_physical": self.model_physical.unsqueeze(0).repeat(num_runs, 1, 1, 1, 1),
        }

    def slice(self, start, stop):
        start, stop = int(start), int(stop)
        if not (0 <= start < stop <= self.batch_size):
            raise IndexError(
                "External source-light slice [%d:%d] is outside batch size %d"
                % (start, stop, self.batch_size)
            )
        meta = dict(self.metadata)
        meta["materialized_batch_slice"] = [start, stop]
        return ExternalSourceLightReference(
            original_physical=self.original_physical[start:stop],
            model_normalized_physical=self.model_normalized_physical[start:stop],
            model_domain_target=self.model_domain_target[start:stop],
            reference_amplitude=self.reference_amplitude[start:stop],
            reference_amplitude_source=self.reference_amplitude_source,
            metadata=meta,
        )

    def repeat_runs(self, num_runs):
        num_runs = int(num_runs)
        if num_runs <= 0:
            raise ValueError("num_runs must be positive")
        meta = dict(self.metadata)
        meta["materialized_run_repetitions"] = num_runs
        return ExternalSourceLightReference(
            original_physical=self.original_physical.repeat(num_runs, 1, 1, 1),
            model_normalized_physical=self.model_normalized_physical.repeat(num_runs, 1, 1, 1),
            model_domain_target=self.model_domain_target.repeat(num_runs, 1, 1, 1),
            reference_amplitude=self.reference_amplitude.repeat(num_runs, 1, 1, 1),
            reference_amplitude_source=self.reference_amplitude_source,
            metadata=meta,
        )

    def state_dict(self):
        return {
            "original_physical": self.original_physical.detach().cpu(),
            "model_normalized_physical": self.model_normalized_physical.detach().cpu(),
            "model_domain_target": self.model_domain_target.detach().cpu(),
            "reference_amplitude": self.reference_amplitude.detach().cpu(),
            "reference_amplitude_source": self.reference_amplitude_source,
            "metadata": dict(self.metadata),
        }


def _resolve_batch_tensor(tensor, *, batch_size, channels, batch_policy, source_label):
    if not torch.is_tensor(tensor):
        tensor = torch.as_tensor(tensor)
    if tensor.ndim != 4:
        raise ValueError(
            "External source-light physical tensor must be BCHW, got shape %s from %s"
            % (tuple(tensor.shape), source_label)
        )
    b, c, h, w = [int(value) for value in tensor.shape]
    if c != int(channels):
        raise ValueError(
            "External source-light channels C=%d do not match configured bands C=%d: %s"
            % (c, channels, source_label)
        )
    if h != w:
        raise ValueError("External source-light image must be square, got %dx%d: %s" % (h, w, source_label))
    policy_name = str(batch_policy or "auto").strip().lower()
    if policy_name not in {"auto", "broadcast", "per_sample"}:
        raise ValueError("batch_policy must be auto, broadcast, or per_sample")
    if policy_name == "auto":
        if b == int(batch_size):
            resolved = "per_sample"
        elif b == 1:
            tensor = tensor.repeat(int(batch_size), 1, 1, 1)
            resolved = "broadcast"
        else:
            raise ValueError(
                "batch_policy='auto' cannot map external source-light batch B=%d to target B=%d: %s"
                % (b, int(batch_size), source_label)
            )
    elif policy_name == "broadcast":
        if b != 1:
            raise ValueError("batch_policy='broadcast' requires input B=1, got B=%d" % b)
        tensor = tensor.repeat(int(batch_size), 1, 1, 1)
        resolved = "broadcast"
    else:
        if b != int(batch_size):
            raise ValueError(
                "batch_policy='per_sample' requires input B=%d, got B=%d" % (int(batch_size), b)
            )
        resolved = "per_sample"
    return tensor, resolved


def _resample_reference_grid(tensor, *, source_fov_arcsec, target_pixels, target_fov_arcsec):
    source_fov = float(source_fov_arcsec)
    target_fov = float(target_fov_arcsec)
    if not math.isfinite(source_fov) or source_fov <= 0.0:
        raise ValueError("External source-light source FOV must be finite and positive")
    if not math.isfinite(target_fov) or target_fov <= 0.0:
        raise ValueError("External source-light target FOV must be finite and positive")
    tolerance = 1.0e-10 * max(1.0, abs(source_fov), abs(target_fov))
    if source_fov + tolerance < target_fov:
        raise ValueError(
            "External source-light FOV %.9g arcsec is smaller than source-model FOV %.9g arcsec; "
            "the reference must cover the complete inference source footprint."
            % (source_fov, target_fov)
        )
    if int(tensor.shape[-1]) == int(target_pixels) and math.isclose(
        source_fov, target_fov, rel_tol=0.0, abs_tol=1.0e-12
    ):
        return tensor, False
    return resample_centered_field_to_fov(
        tensor,
        source_fov_arcsec=source_fov,
        target_pixels=int(target_pixels),
        target_fov_arcsec=target_fov,
    ), True


def _reference_amplitude_config(cfg):
    raw = _plain_mapping(cfg.get("reference_amplitude"))
    mode = str(raw.get("mode", "auto") or "auto").strip().lower()
    if mode not in {"auto", "explicit", "max_pixel"}:
        raise ValueError(
            "task.external_source_light.reference_amplitude.mode must be auto, explicit, or max_pixel"
        )
    value = raw.get("value")
    if mode == "explicit":
        if value is None:
            raise ValueError("reference_amplitude.mode=explicit requires value")
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("reference_amplitude explicit value must be finite and positive")
    elif value not in (None, "", "null", "None"):
        raise ValueError("reference_amplitude.value must be null unless mode=explicit")
    return mode, value


def _saved_result_identity(path):
    path = Path(path).resolve()
    if path.parent.name != "recon":
        return None
    mode_dir = path.parent.parent
    run_dir = mode_dir.parent
    sample_dir = run_dir.parent
    final_dir = sample_dir.parent
    if final_dir.name != "final" or not run_dir.name.startswith("run"):
        return None
    try:
        sample_id = int(sample_dir.name)
        run_id = int(run_dir.name[3:])
    except Exception:
        return None
    if mode_dir.name not in {"daps", "pnpdm", "dps"}:
        return None
    root = final_dir.parent
    amp_path = root / "amplitudes.pt"
    if not amp_path.is_file():
        return None
    return root, amp_path, run_id, sample_id, mode_dir.name


def _saved_amplitude_matches_selected_stage(path, *, stage):
    path = Path(path).resolve()
    mode_dir = path.parent.parent
    run_dir = mode_dir.parent
    if mode_dir.name != stage or not mode_dir.is_dir():
        return False
    sibling_modes = {
        name for name in ("daps", "pnpdm", "dps")
        if (run_dir / name / "recon").is_dir()
    }
    if stage == "daps" and "pnpdm" in sibling_modes:
        return False
    if stage == "dps" and ("daps" in sibling_modes or "pnpdm" in sibling_modes):
        return False
    return stage in sibling_modes


def _recover_one_saved_amplitude(path, *, channels):
    identity = _saved_result_identity(path)
    if identity is None:
        return None
    _root, amp_path, run_id, sample_id, stage = identity
    if not _saved_amplitude_matches_selected_stage(path, stage=stage):
        return None
    try:
        payload = torch.load(str(amp_path), map_location="cpu")
    except Exception:
        return None
    if not isinstance(payload, Mapping) or payload.get("amp_a") is None:
        return None
    amp = payload["amp_a"]
    if not torch.is_tensor(amp):
        return None
    try:
        if amp.ndim == 5:
            item = amp[run_id, sample_id]
            index_desc = "amp_a[%d,%d]" % (run_id, sample_id)
        elif amp.ndim == 4 and run_id == 0:
            item = amp[sample_id]
            index_desc = "amp_a[%d]" % sample_id
        else:
            return None
    except Exception:
        return None
    item = torch.as_tensor(item, dtype=torch.float32).reshape(-1)
    if item.numel() == 1 and int(channels) > 1:
        item = item.repeat(int(channels))
    if item.numel() != int(channels) or not bool(torch.isfinite(item).all()) or bool((item <= 0).any()):
        return None
    return item.view(int(channels), 1, 1), "%s:%s:%s" % (amp_path, stage, index_desc)


def _recover_saved_result_amplitude(files, *, native_batch, channels):
    if len(files) != int(native_batch):
        return None
    values, provenance = [], []
    for path in files:
        recovered = _recover_one_saved_amplitude(path, channels=channels)
        if recovered is None:
            return None
        value, source = recovered
        values.append(value)
        provenance.append(source)
    return torch.stack(values, dim=0), provenance


def _resolve_reference_amplitude(cfg, *, original_native, files, channels, batch_size, resolved_batch_policy):
    mode, explicit_value = _reference_amplitude_config(cfg)
    if mode in {"auto", "max_pixel"}:
        max_native = original_native.amax(dim=(-2, -1), keepdim=True)
        if not bool(torch.isfinite(max_native).all()) or bool((max_native <= 0).any()):
            raise ValueError(
                "External source-light original physical artifact must have a positive finite max pixel in every sample/band"
            )
    if mode == "explicit":
        amp_native = torch.full(
            (int(original_native.shape[0]), int(channels), 1, 1),
            float(explicit_value), dtype=torch.float32,
        )
        source = "explicit"
        provenance = ["task.external_source_light.reference_amplitude.value"]
    elif mode == "max_pixel":
        amp_native = max_native.to(dtype=torch.float32)
        source = "max_pixel"
        provenance = ["original_artifact_pre_resampling_max"]
    else:
        recovered = _recover_saved_result_amplitude(
            files, native_batch=int(original_native.shape[0]), channels=int(channels)
        )
        if recovered is None:
            amp_native = max_native.to(dtype=torch.float32)
            source = "max_pixel"
            provenance = ["auto_fallback_original_artifact_pre_resampling_max"]
        else:
            amp_native, provenance = recovered
            source = "saved_result"
    if resolved_batch_policy == "broadcast" and int(amp_native.shape[0]) == 1:
        amp = amp_native.repeat(int(batch_size), 1, 1, 1)
    elif int(amp_native.shape[0]) == int(batch_size):
        amp = amp_native
    else:
        raise RuntimeError("Reference amplitude batch resolution does not match external source reference")
    return amp, source, provenance


def _build_external_reference(
    *, cfg, operator, original_native, source_fov_arcsec, batch_size, channels,
    batch_policy, source_label, files, metadata, normalized_native=None,
    known_reference_amplitude=None, known_reference_amplitude_source=None,
):
    original_native = torch.as_tensor(original_native, dtype=torch.float32)
    if not bool(torch.isfinite(original_native).all()):
        raise ValueError("External source-light original physical artifact contains NaN/Inf: %s" % source_label)
    original, resolved_batch_policy = _resolve_batch_tensor(
        original_native,
        batch_size=batch_size,
        channels=channels,
        batch_policy=batch_policy,
        source_label=source_label,
    )
    original = original.to(device=operator.device, dtype=torch.float32).contiguous()

    if known_reference_amplitude is None:
        amp, amp_source, amp_provenance = _resolve_reference_amplitude(
            cfg,
            original_native=original_native,
            files=files,
            channels=channels,
            batch_size=batch_size,
            resolved_batch_policy=resolved_batch_policy,
        )
        amp = amp.to(device=operator.device, dtype=torch.float32)
    else:
        amp = torch.as_tensor(known_reference_amplitude, dtype=torch.float32)
        if amp.ndim == 0:
            amp = amp.view(1, 1, 1, 1)
        elif amp.ndim == 1:
            amp = amp.view(-1, 1, 1, 1)
        elif amp.ndim == 2:
            amp = amp[:, :, None, None]
        if amp.ndim != 4 or tuple(amp.shape[-2:]) != (1, 1):
            raise ValueError("Known mock GT source amplitude must be scalar, [B], [B,C], or [B,C,1,1]")
        if int(amp.shape[1]) == 1 and int(channels) > 1:
            amp = amp.repeat(1, int(channels), 1, 1)
        if int(amp.shape[0]) == 1 and int(batch_size) > 1:
            amp = amp.repeat(int(batch_size), 1, 1, 1)
        if tuple(amp.shape[:2]) != (int(batch_size), int(channels)):
            raise ValueError("Known mock GT source amplitude batch/channel shape is incompatible with external reference")
        if not bool(torch.isfinite(amp).all()) or bool((amp <= 0).any()):
            raise ValueError("Known mock GT source amplitude must be finite and positive")
        amp = amp.to(device=operator.device)
        amp_source = str(known_reference_amplitude_source or "explicit")
        amp_provenance = ["canonical_mock_gt_amplitude"]

    if normalized_native is None:
        normalized = original / amp
    else:
        normalized_native = torch.as_tensor(normalized_native, dtype=torch.float32)
        normalized, normalized_policy = _resolve_batch_tensor(
            normalized_native,
            batch_size=batch_size,
            channels=channels,
            batch_policy=batch_policy,
            source_label=source_label + ":normalized",
        )
        if normalized_policy != resolved_batch_policy:
            raise RuntimeError("Mock GT normalized and physical source reference batch policies disagree")
        normalized = normalized.to(device=operator.device, dtype=torch.float32).contiguous()
        reconstructed_original = normalized * amp
        if not torch.allclose(reconstructed_original, original, rtol=2.0e-5, atol=2.0e-6):
            max_err = float((reconstructed_original - original).abs().max().detach().cpu())
            raise ValueError(
                "Mock GT external source morphology/amplitude do not factorize the supplied physical source; "
                "max_abs_error=%.6g" % max_err
            )

    source_spec = operator.latent_mapping_specs["source"]
    apply_latent_mapping_from_physical(normalized, source_spec, validate_clip=True, detach=True)
    model_normalized, model_resampled = _resample_reference_grid(
        normalized,
        source_fov_arcsec=source_fov_arcsec,
        target_pixels=int(operator.src_pixels),
        target_fov_arcsec=float(operator.source_fov),
    )
    model_target = apply_latent_mapping_from_physical(
        model_normalized, source_spec, validate_clip=True, detach=True
    )
    reconstructed_model = apply_inverse_latent_mapping(model_target, source_spec, detach=True)
    if not torch.allclose(reconstructed_model, model_normalized, rtol=2.0e-5, atol=2.0e-6):
        max_err = float((reconstructed_model - model_normalized).abs().max().detach().cpu())
        raise ValueError(
            "External source-light model-domain factorization failed for %s; max_abs_error=%.6g"
            % (source_label, max_err)
        )

    materialized_metadata = dict(metadata)
    materialized_metadata.update(
        {
            "schema_version": 1,
            "convention": "coherent_external_source_light_endpoint_reference",
            "batch_policy": resolved_batch_policy,
            "source_fov_arcsec": float(source_fov_arcsec),
            "source_spatial_pixels": int(original.shape[-1]),
            "model_fov_arcsec": float(operator.source_fov),
            "model_pixels": int(operator.src_pixels),
            "model_resampled": bool(model_resampled),
            "reference_amplitude_source": amp_source,
            "reference_amplitude_provenance": amp_provenance,
            "rendering": "source_plane_reference_ray_traced_through_current_convergence",
        }
    )
    return ExternalSourceLightReference(
        original_physical=original.detach(),
        model_normalized_physical=model_normalized.detach(),
        model_domain_target=model_target.detach(),
        reference_amplitude=amp.detach(),
        reference_amplitude_source=amp_source,
        metadata=materialized_metadata,
    )


def materialize_external_source_light_from_mock_gt(
    config, *, operator, physical_source, normalized_physical, reference_amplitude,
    source_fov_arcsec, batch_size, channels, source_metadata=None,
):
    """Materialize a canonical mock-GT source endpoint from known morphology/amplitude."""
    cfg = _plain_mapping(config)
    if not cfg or not _bool_value(cfg.get("enabled", False), default=False):
        return None
    if external_source_light_source(cfg) != "mock_gt":
        raise ValueError(
            "materialize_external_source_light_from_mock_gt requires task.external_source_light.source=mock_gt"
        )
    if cfg.get("path") not in (None, "", "null", "None"):
        raise ValueError("task.external_source_light.source=mock_gt uses the canonical in-memory mock GT; path must be null")
    if physical_source is None or normalized_physical is None or reference_amplitude is None:
        raise ValueError("mock_gt external source light requires physical source, normalized morphology, and GT amplitude")
    amp_mode, amp_value = _reference_amplitude_config(cfg)
    if amp_mode != "auto" or amp_value is not None:
        raise ValueError(
            "task.external_source_light.source=mock_gt requires reference_amplitude.mode=auto and value=null"
        )
    grid_cfg = _plain_mapping(cfg.get("grid"))
    if str(grid_cfg.get("mode", "auto") or "auto").strip().lower() != "auto" or grid_cfg.get("fov_arcsec") not in (None, "", "null", "None"):
        raise ValueError(
            "mock_gt external source light takes geometry from the canonical mock operator; "
            "leave grid.mode=auto and grid.fov_arcsec=null"
        )
    metadata = {
        "source_kind": "mock_gt",
        "source_path": None,
        "resolved_files": [],
        "resolved_file_sha256": [],
        "resolved_formats": [],
        "resolved_layouts": ["bchw_runtime"],
        "grid_mode_requested": "mock_gt_runtime",
        "grid_mode_used": "centered_fov",
        "inferred_result_config": None,
    }
    if source_metadata:
        metadata.update(dict(source_metadata))
    return _build_external_reference(
        cfg=cfg,
        operator=operator,
        original_native=physical_source,
        normalized_native=normalized_physical,
        known_reference_amplitude=reference_amplitude,
        known_reference_amplitude_source="explicit",
        source_fov_arcsec=float(source_fov_arcsec),
        batch_size=int(batch_size),
        channels=int(channels),
        batch_policy=cfg.get("batch_policy", "auto"),
        source_label="mock_gt",
        files=[],
        metadata=metadata,
    )


def materialize_external_source_light(config, *, operator, batch_size, channels):
    """Load one file/saved-result source-plane reference and materialize it."""
    cfg = _plain_mapping(config)
    if not cfg or not _bool_value(cfg.get("enabled", False), default=False):
        return None
    if external_source_light_source(cfg) == "mock_gt":
        raise ValueError(
            "task.external_source_light.source=mock_gt must be materialized from canonical mock tensors"
        )
    path_value = cfg.get("path")
    if path_value in (None, "", "null", "None"):
        raise ValueError("task.external_source_light.source=file requires path")

    files, source_meta = _resolve_input_files(path_value, cfg)
    arrays, formats, resolved_layouts = [], [], []
    for path in files:
        array, format_name = _load_one(
            path, fmt=cfg.get("format", "auto"), array_key=cfg.get("array_key"), hdu=cfg.get("hdu")
        )
        normalized, layout_name = _normalize_layout(
            array,
            layout=cfg.get("layout", "auto"),
            batch_size=int(batch_size),
            channels=int(channels),
            source_label=str(path),
        )
        arrays.append(normalized)
        formats.append(format_name)
        resolved_layouts.append(layout_name)
    if len(arrays) == 1:
        combined = arrays[0]
    else:
        if any(int(array.shape[0]) != 1 for array in arrays):
            raise ValueError("A saved-result directory must resolve one source image per sample")
        shapes = {tuple(array.shape[1:]) for array in arrays}
        if len(shapes) != 1:
            raise ValueError("Saved external source result samples have inconsistent shapes: %s" % sorted(shapes))
        combined = np.concatenate(arrays, axis=0)

    grid_cfg = _plain_mapping(cfg.get("grid"))
    grid_mode = str(grid_cfg.get("mode", "auto") or "auto").strip().lower()
    if grid_mode not in {"auto", "centered_fov"}:
        raise ValueError("external source-light grid mode must be auto or centered_fov")
    inferred_config_path = None
    if grid_mode == "auto":
        if source_meta.get("source_kind") != "saved_result":
            raise ValueError("grid.mode='auto' is supported only for recognized saved-result source products")
        source_fov, inferred_config_path = _nearest_result_config(files[0])
        if source_fov is None:
            raise ValueError("Could not infer source FOV from the saved result; configure centered_fov explicitly")
        grid_mode_used = "centered_fov"
    else:
        fov_value = grid_cfg.get("fov_arcsec")
        if fov_value is None:
            raise ValueError("grid.mode='centered_fov' requires fov_arcsec")
        source_fov = float(fov_value)
        grid_mode_used = "centered_fov"

    metadata = {
        "source_kind": source_meta.get("source_kind"),
        "source_path": str(Path(str(path_value)).expanduser().resolve()),
        "resolved_files": [str(path) for path in files],
        "resolved_file_sha256": [_sha256_file(path) for path in files],
        "resolved_formats": formats,
        "resolved_layouts": resolved_layouts,
        "grid_mode_requested": grid_mode,
        "grid_mode_used": grid_mode_used,
        "inferred_result_config": None if inferred_config_path is None else str(inferred_config_path),
    }
    metadata.update(source_meta)
    return _build_external_reference(
        cfg=cfg,
        operator=operator,
        original_native=torch.as_tensor(combined, dtype=torch.float32),
        source_fov_arcsec=float(source_fov),
        batch_size=int(batch_size),
        channels=int(channels),
        batch_policy=cfg.get("batch_policy", "auto"),
        source_label=str(path_value),
        files=files,
        metadata=metadata,
    )


def persist_external_source_light_reference(output_dir, reference):
    if reference is None:
        return None
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tensor_path = output / "reference.pt"
    temp_tensor = output / ".reference.pt.tmp"
    torch.save(reference.state_dict(), temp_tensor)
    temp_tensor.replace(tensor_path)
    manifest = dict(reference.metadata)
    manifest.update(
        {
            "original_shape": [int(v) for v in reference.original_physical.shape],
            "model_shape": [int(v) for v in reference.model_domain_target.shape],
            "reference_amplitude": reference.reference_amplitude.detach().cpu().reshape(reference.batch_size, -1).tolist(),
            "reference_amplitude_source": reference.reference_amplitude_source,
            "reference_tensor_file": tensor_path.name,
            "reference_tensor_sha256": _sha256_file(tensor_path),
        }
    )
    manifest_path = output / "manifest.json"
    temp_manifest = output / ".manifest.json.tmp"
    temp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temp_manifest.replace(manifest_path)
    return manifest
