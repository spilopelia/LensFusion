"""Recover observation aggregate evaluation from durable final inference artifacts.

This compatibility path is for historical observation runs where inference and
per-sample final persistence completed, but aggregate evaluation is missing or
needs to be rebuilt coherently.

Recovery never reruns a sampler.  Canonical source/convergence/lens-light maps
are loaded from ``final/`` and re-forwarded through the production operator.
Historical ``final/.../measurement/y_hat*.npy`` files are audit provenance only;
they are never copied into a recovered evaluation cache.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from data import get_dataset
from forward_operator import get_operator
from forward_operator.external_lens_light import ExternalLensLightReference
from forward_operator.external_source_light import ExternalSourceLightReference
from utils.helpers import (
    _panel_mode_from_inference_mode,
    _unpack_observation_block,
    load_psf_tensor_from_path,
)
from utils.observation_evaluation import (
    resolve_source_init_values_from_config,
    save_observation_evaluation,
)
from utils.observation_likelihood import configure_observation_likelihood
from utils.final_state_coherence import (
    DEFAULT_FINAL_STATE_REL_RMS_TOL,
    FinalStateCoherenceReport,
    build_coherence_report,
    deterministic_smoke_indices,
    write_coherence_report,
    write_migration_manifest,
)


@dataclass(frozen=True)
class ObservationRecoveryInspection:
    recoverable: bool
    reason: str
    runs: int = 0
    batch: int = 0
    sampler_dir: str = ""
    canonical_state: str = ""


def _cfg_get(obj: Any, key: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    try:
        return obj.get(key, default)
    except Exception:
        return getattr(obj, key, default)


def _load_config(result_root: Path):
    config_path = Path(result_root) / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing result config: {config_path}")
    payload = yaml.safe_load(config_path.read_text())
    if not isinstance(payload, Mapping):
        raise TypeError(f"Result config must contain a mapping: {config_path}")
    return OmegaConf.create(payload)


def _sampling_layout(config) -> Tuple[str, str, str, str]:
    sampling = str(_cfg_get(_cfg_get(config, "sampler", None), "sampling_mode", "DAPS") or "DAPS")
    token = sampling.strip().upper().replace("-", "").replace("_", "").replace(" ", "")
    if token == "BOTH":
        return "pnpdm", "both_pnpdm_x", "Joint recon", "x0hat"
    if "PNP" in token:
        return "pnpdm", "pnpdm_x", "PnPDM recon", "x0hat"
    if token == "DPS":
        return "dps", "dps_final", "DPS recon", "x0hat"
    if token == "DAPS":
        # DAPS final/ files produced with a recorded trajectory include x0y,
        # which is the canonical likelihood-corrected endpoint. Historical
        # no-trajectory runs store the returned canonical endpoint as x0hat.
        return "daps", "daps_x0y", "DAPS recon", "x0y_or_x0hat"
    raise ValueError(f"Unsupported sampling_mode for final-artifact recovery: {sampling!r}")


def _expected_shape_config(config) -> Tuple[int, int]:
    runs = int(_cfg_get(config, "num_runs", 0) or 0)
    batch = int(_cfg_get(config, "batch_size", 0) or 0)
    if runs < 1 or batch < 1:
        raise ValueError(f"Recovery requires positive num_runs and batch_size; got runs={runs}, batch={batch}")
    return runs, batch


def _final_dir(result_root: Path, sample_index: int, run_id: int, sampler_dir: str) -> Path:
    return Path(result_root) / "final" / f"{int(sample_index):05d}" / f"run{int(run_id):04d}" / sampler_dir


def _canonical_recon_file(final_dir: Path, component: str, selector: str) -> Path:
    recon = final_dir / "recon"
    stems = {
        "source": "source",
        "convergence": "conv",
        "lens_light": "lens_light",
    }
    stem = stems[component]
    if selector == "x0y_or_x0hat":
        x0y = recon / f"{stem}_x0y_final.npy"
        if x0y.is_file():
            return x0y
    return recon / f"{stem}_x0hat_final.npy"


def _as_chw(array: np.ndarray, *, path: Path) -> torch.Tensor:
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    elif arr.ndim != 3:
        raise ValueError(f"Expected saved final array [H,W] or [C,H,W], got {arr.shape} at {path}")
    return torch.from_numpy(np.ascontiguousarray(arr))


def _load_chw(path: Path) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(f"Missing final artifact: {path}")
    return _as_chw(np.load(path, allow_pickle=False), path=path)


def inspect_observation_final_recovery(result_root: Path) -> ObservationRecoveryInspection:
    """Cheap but strict check for whether final artifacts can seed recovery."""
    root = Path(result_root)
    try:
        config = _load_config(root)
        runs, batch = _expected_shape_config(config)
        sampler_dir, canonical_state, _label, selector = _sampling_layout(config)
    except Exception as exc:
        return ObservationRecoveryInspection(False, f"config/layout error: {type(exc).__name__}: {exc}")

    data_name = str(_cfg_get(_cfg_get(config, "data", None), "name", "") or "").lower()
    # The dataset instance is the authoritative observation marker during full
    # recovery, but this inspection must remain cheap and side-effect free.
    # Current observation configs use observation-specific data names; otherwise
    # the presence of the aggregate postprocess failure plus final layout is
    # sufficient to attempt the authoritative dataset check later.
    failure_path = root / "postprocess_failures.jsonl"
    aggregate_failure = False
    if failure_path.is_file():
        try:
            for line in failure_path.read_text().splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if str(record.get("stage", "")) == "aggregate_evaluation_and_visualization":
                    aggregate_failure = True
                    break
        except Exception:
            pass

    require_light = False
    amp_path = root / "amplitudes.pt"
    if amp_path.is_file():
        try:
            try:
                amp_payload = torch.load(amp_path, map_location="cpu", weights_only=False)
            except TypeError:
                amp_payload = torch.load(amp_path, map_location="cpu")
            require_light = isinstance(amp_payload, Mapping) and amp_payload.get("amp_b") is not None
        except Exception:
            # A corrupt amplitude payload is handled authoritatively during
            # recovery; inspection should still validate the durable final tree.
            pass

    missing = []
    for run_id in range(runs):
        for sample_index in range(batch):
            final_dir = _final_dir(root, sample_index, run_id, sampler_dir)
            components = ["source", "convergence"] + (["lens_light"] if require_light else [])
            for component in components:
                path = _canonical_recon_file(final_dir, component, selector)
                if not path.is_file():
                    missing.append(path)
            if len(missing) >= 5:
                break
        if len(missing) >= 5:
            break
    if missing:
        detail = "; ".join(str(path.relative_to(root)) for path in missing[:5])
        return ObservationRecoveryInspection(
            False,
            f"missing canonical final reconstruction artifacts: {detail}",
            runs=runs,
            batch=batch,
            sampler_dir=sampler_dir,
            canonical_state=canonical_state,
        )

    signal = "aggregate postprocess failure recorded" if aggregate_failure else f"final artifacts present (data.name={data_name or 'unknown'})"
    return ObservationRecoveryInspection(
        True,
        signal,
        runs=runs,
        batch=batch,
        sampler_dir=sampler_dir,
        canonical_state=canonical_state,
    )


def _load_optional_chw(path: Path) -> Optional[torch.Tensor]:
    if not path.is_file():
        return None
    return _load_chw(path)


def _stack_final_artifacts(result_root: Path, config) -> Dict[str, Optional[torch.Tensor]]:
    """Load canonical persisted maps plus historical measurement provenance.

    Historical y/y_source_only files are optional and are never treated as
    canonical recovery inputs.  They are retained only so coherence audits can
    compare them with a fresh production forward of the canonical maps.
    """
    root = Path(result_root)
    runs, batch = _expected_shape_config(config)
    sampler_dir, canonical_state, sampler_label, selector = _sampling_layout(config)

    source_runs, conv_runs, light_runs = [], [], []
    historical_y_runs, historical_ysrc_runs = [], []
    all_have_light = True
    all_have_historical_y = True
    all_have_historical_ysrc = True

    for run_id in range(runs):
        source_batch, conv_batch, light_batch = [], [], []
        historical_y_batch, historical_ysrc_batch = [], []
        for sample_index in range(batch):
            final_dir = _final_dir(root, sample_index, run_id, sampler_dir)
            source_batch.append(_load_chw(_canonical_recon_file(final_dir, "source", selector)))
            conv_batch.append(_load_chw(_canonical_recon_file(final_dir, "convergence", selector)))

            light = _load_optional_chw(_canonical_recon_file(final_dir, "lens_light", selector))
            if light is None:
                all_have_light = False
            else:
                light_batch.append(light)

            hist_y = _load_optional_chw(final_dir / "measurement" / "y_hat_final.npy")
            hist_ysrc = _load_optional_chw(final_dir / "measurement" / "y_hat_source_only_final.npy")
            if hist_y is None:
                all_have_historical_y = False
            else:
                historical_y_batch.append(hist_y)
            if hist_ysrc is None:
                all_have_historical_ysrc = False
            else:
                historical_ysrc_batch.append(hist_ysrc)

        source_runs.append(torch.stack(source_batch, dim=0))
        conv_runs.append(torch.stack(conv_batch, dim=0))
        if all_have_light:
            light_runs.append(torch.stack(light_batch, dim=0))
        if all_have_historical_y:
            historical_y_runs.append(torch.stack(historical_y_batch, dim=0))
        if all_have_historical_ysrc:
            historical_ysrc_runs.append(torch.stack(historical_ysrc_batch, dim=0))

    source = torch.stack(source_runs, dim=0)
    convergence = torch.stack(conv_runs, dim=0)
    lens_light = torch.stack(light_runs, dim=0) if all_have_light and len(light_runs) == runs else None
    historical_y = torch.stack(historical_y_runs, dim=0) if all_have_historical_y and len(historical_y_runs) == runs else None
    historical_y_source_only = (
        torch.stack(historical_ysrc_runs, dim=0)
        if all_have_historical_ysrc and len(historical_ysrc_runs) == runs
        else None
    )

    amp_a = amp_b = None
    amp_path = root / "amplitudes.pt"
    amp_meta: Dict[str, Any] = {}
    if amp_path.is_file():
        try:
            amp_payload = torch.load(amp_path, map_location="cpu", weights_only=False)
        except TypeError:
            amp_payload = torch.load(amp_path, map_location="cpu")
        if not isinstance(amp_payload, Mapping):
            raise TypeError(f"Expected amplitudes.pt mapping, got {type(amp_payload).__name__}")
        amp_a = amp_payload.get("amp_a")
        amp_b = amp_payload.get("amp_b")
        amp_meta = dict(amp_payload)
        for name, value in (("amp_a", amp_a), ("amp_b", amp_b)):
            if value is not None and tuple(value.shape[:2]) != (runs, batch):
                raise ValueError(
                    f"{name} in amplitudes.pt has first dimensions {tuple(value.shape[:2])}; expected {(runs, batch)}"
                )

    return {
        "source": source,
        "convergence": convergence,
        "lens_light": lens_light,
        "historical_y": historical_y,
        "historical_y_source_only": historical_y_source_only,
        "amp_a": amp_a,
        "amp_b": amp_b,
        "amp_meta": amp_meta,
        "canonical_state": canonical_state,
        "sampler_label": sampler_label,
        "sampler_dir": sampler_dir,
    }


def _load_persisted_reference(path: Path, *, device: str, target_batch: int) -> Optional[ExternalLensLightReference]:
    tensor_path = Path(path) / "reference.pt"
    if not tensor_path.is_file():
        return None
    try:
        state = torch.load(tensor_path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(tensor_path, map_location="cpu")
    if not isinstance(state, Mapping):
        raise TypeError(f"Persisted lens-light reference must be a mapping: {tensor_path}")

    def tensor(name):
        value = state.get(name)
        if value is None:
            raise ValueError(f"Persisted lens-light reference missing {name}: {tensor_path}")
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    derived = state.get("derived_geometry")
    if derived is not None:
        derived = {
            str(name): torch.as_tensor(value, dtype=torch.float32, device=device)
            for name, value in dict(derived).items()
        }
    reference = ExternalLensLightReference(
        original_physical=tensor("original_physical"),
        model_normalized_physical=tensor("model_normalized_physical"),
        model_domain_target=tensor("model_domain_target"),
        measurement_pre_psf_physical=tensor("measurement_pre_psf_physical"),
        measurement_post_psf_physical=tensor("measurement_post_psf_physical"),
        reference_amplitude=tensor("reference_amplitude"),
        reference_amplitude_source=str(state.get("reference_amplitude_source", "persisted")),
        metadata=dict(state.get("metadata") or {}),
        derived_geometry=derived,
    )
    if int(reference.batch_size) == 1 and int(target_batch) > 1:
        reference = reference.repeat_runs(int(target_batch))
    elif int(reference.batch_size) != int(target_batch):
        # Observation final recovery must preserve exact per-sample reference
        # ownership; unlike replay we do not silently reshape a non-singleton
        # persisted reference.
        raise ValueError(
            f"Persisted lens-light reference batch={reference.batch_size} does not match observation batch={target_batch}"
        )
    return reference



def _load_persisted_source_reference(path: Path, *, device: str, target_batch: int) -> Optional[ExternalSourceLightReference]:
    tensor_path = Path(path) / "reference.pt"
    if not tensor_path.is_file():
        return None
    try:
        state = torch.load(tensor_path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(tensor_path, map_location="cpu")
    if not isinstance(state, Mapping):
        raise TypeError(f"Persisted source-light reference must be a mapping: {tensor_path}")

    def tensor(name):
        value = state.get(name)
        if value is None:
            raise ValueError(f"Persisted source-light reference missing {name}: {tensor_path}")
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    reference = ExternalSourceLightReference(
        original_physical=tensor("original_physical"),
        model_normalized_physical=tensor("model_normalized_physical"),
        model_domain_target=tensor("model_domain_target"),
        reference_amplitude=tensor("reference_amplitude"),
        reference_amplitude_source=str(state.get("reference_amplitude_source", "persisted")),
        metadata=dict(state.get("metadata") or {}),
    )
    if int(reference.batch_size) == 1 and int(target_batch) > 1:
        reference = reference.repeat_runs(int(target_batch))
    elif int(reference.batch_size) != int(target_batch):
        raise ValueError(
            f"Persisted source-light reference batch={reference.batch_size} does not match observation batch={target_batch}"
        )
    return reference

def _prepare_recovery_context(result_root: Path, *, include_final: bool = True) -> Dict[str, Any]:
    root = Path(result_root).expanduser().resolve()
    config = _load_config(root)
    if include_final:
        inspection = inspect_observation_final_recovery(root)
        if not inspection.recoverable:
            raise RuntimeError(f"Result is not recoverable from final artifacts: {inspection.reason}")

    operator_cfg = OmegaConf.to_container(config.task.operator, resolve=True)
    if not isinstance(operator_cfg, dict):
        raise TypeError("task.operator must resolve to a mapping")
    operator_cfg = dict(operator_cfg)
    operator_cfg["device"] = "cpu"
    operator = get_operator(**operator_cfg)

    data_cfg = OmegaConf.to_container(config.data, resolve=True)
    if not isinstance(data_cfg, dict):
        raise TypeError("data must resolve to a mapping")
    dataset = get_dataset(**data_cfg)
    if not bool(getattr(dataset, "is_observation_dataset", False)):
        raise RuntimeError(
            "Final-artifact evaluation recovery is currently restricted to observation datasets; "
            f"data.name={data_cfg.get('name')!r}"
        )

    from utils.observation_arc_mask import bind_observation_arc_mask
    bind_observation_arc_mask(operator, dataset)
    operator.set_observation_spatial_context(getattr(dataset, "observation_spatial_context", None))
    if hasattr(operator, "set_observation_center_metadata"):
        operator.set_observation_center_metadata(getattr(dataset, "meta", None))
    source_plane_masks = getattr(dataset, "source_plane_forbidden_masks", None)
    if bool(getattr(operator, "source_planes_enabled", False)):
        if source_plane_masks is None:
            raise ValueError(
                "source-plane observation recovery requires data.source_plane_forbidden_mask_paths"
            )
        operator.set_source_plane_forbidden_masks(source_plane_masks)

    psf_path = data_cfg.get("psf_path")
    if psf_path is not None:
        operator.psf = load_psf_tensor_from_path(psf_path, device="cpu", dtype=torch.float32)
        operator._psf_is_custom = True

    batch = int(config.batch_size)
    block = dataset.get_observation_block(int(config.start_idx), batch)
    source, convergence, lens_light, y_n, sigma, eval_mask, _source_z, _lens_z, obs_meta = _unpack_observation_block(block)
    y_n = torch.as_tensor(y_n, dtype=torch.float32, device="cpu")
    sigma = torch.as_tensor(sigma, dtype=torch.float32, device="cpu")
    eval_mask = None if eval_mask is None else torch.as_tensor(eval_mask, device="cpu")
    operator.validate_tensor_geometry(
        image=y_n,
        source=torch.as_tensor(source),
        convergence=torch.as_tensor(convergence),
        lens_light=None if lens_light is None else torch.as_tensor(lens_light),
        context="observation_recovery",
    )
    configure_observation_likelihood(
        operator=operator,
        config=_cfg_get(config, "observation_likelihood", None),
        dataset=dataset,
        measurement=y_n,
        sigma=sigma,
        valid_pixel_mask=eval_mask,
        observation_meta=obs_meta,
    )

    # DAPS handoffs are independent of the later canonical PnP-DM final tree.
    tensors = _stack_final_artifacts(root, config) if include_final else {}
    amp_meta = dict(tensors.get("amp_meta") or {})
    final_source_owner = str(amp_meta.get("final_source_likelihood_source", "latent") or "latent")
    final_lens_owner = str(amp_meta.get("final_lens_light_likelihood_source", "latent") or "latent")
    if final_source_owner not in {"latent", "external"}:
        raise ValueError(f"Unsupported final source likelihood owner: {final_source_owner!r}")
    if final_lens_owner not in {"latent", "external"}:
        raise ValueError(f"Unsupported final lens-light likelihood owner: {final_lens_owner!r}")

    external_source_reference = _load_persisted_source_reference(
        root / "external_source_light_reference", device="cpu", target_batch=batch
    )
    fitted_reference = _load_persisted_reference(
        root / "lens_light_reference", device="cpu", target_batch=batch
    )
    external_reference = _load_persisted_reference(
        root / "external_lens_light_reference", device="cpu", target_batch=batch
    )

    if include_final and final_source_owner == "external":
        if external_source_reference is None:
            raise RuntimeError(
                "amplitudes.pt records final external source ownership but "
                "external_source_light_reference/reference.pt is missing"
            )
        tensors["source"] = external_source_reference.model_physical.unsqueeze(0).repeat(
            int(config.num_runs), 1, 1, 1, 1
        )
    if include_final and final_lens_owner == "external":
        if external_reference is None:
            raise RuntimeError(
                "amplitudes.pt records final external lens-light ownership but "
                "external_lens_light_reference/reference.pt is missing"
            )
        tensors["lens_light"] = external_reference.model_physical.unsqueeze(0).repeat(
            int(config.num_runs), 1, 1, 1, 1
        )

    production_reference = external_reference if final_lens_owner == "external" else fitted_reference
    source_init_values = resolve_source_init_values_from_config(config, int(config.num_runs))
    inference_mode = str(_cfg_get(config, "inference_mode", "joint") or "joint")

    observation_center_yx = None
    if isinstance(obs_meta, Mapping):
        center = obs_meta.get("center_yx_pixel")
        if center is not None:
            observation_center_yx = (float(center[0]), float(center[1]))
    observation_shape_hw = (int(y_n.shape[-2]), int(y_n.shape[-1]))

    component_ownership = {
        "source": {
            "final_owner": final_source_owner,
            "external_reference_configured": external_source_reference is not None,
        },
        "convergence": {"final_owner": "latent", "external_reference_configured": False},
        "lens_light": {
            "final_owner": final_lens_owner,
            "external_reference_configured": external_reference is not None,
        },
    }

    production_arc_mask = None
    lens_mask_type = str(getattr(operator, "lens_light_mask_type", "none") or "none").lower()
    if lens_mask_type in {"annulus", "default_arc", "default_baseline_arc"}:
        try:
            production_arc_mask = operator._diagnostic_arc_mask(y_n).detach().cpu()
        except Exception as exc:
            print(
                "[recovery] warning: could not reconstruct production arc mask; "
                f"continuing without it: {type(exc).__name__}: {exc}",
                flush=True,
            )

    return {
        "root": root,
        "config": config,
        "operator": operator,
        "dataset": dataset,
        "source_plane_masks": source_plane_masks,
        "y_n": y_n,
        "sigma": sigma,
        "eval_mask": eval_mask,
        "obs_meta": obs_meta,
        "tensors": tensors,
        "final_source_owner": final_source_owner,
        "final_lens_owner": final_lens_owner,
        "external_source_reference": external_source_reference,
        "fitted_reference": fitted_reference,
        "external_reference": external_reference,
        "production_reference": production_reference,
        "source_init_values": source_init_values,
        "inference_mode": inference_mode,
        "observation_center_yx": observation_center_yx,
        "observation_shape_hw": observation_shape_hw,
        "component_ownership": component_ownership,
        "production_arc_mask": production_arc_mask,
    }


def _configure_final_ownership(context: Mapping[str, Any], *, start: int = 0, stop: Optional[int] = None) -> None:
    operator = context["operator"]
    batch = int(context["config"].batch_size)
    stop = batch if stop is None else int(stop)
    start = int(start)

    masks = context.get("source_plane_masks")
    if bool(getattr(operator, "source_planes_enabled", False)) and masks is not None:
        operator.set_source_plane_forbidden_masks(masks[start:stop])

    fitted = context.get("fitted_reference")
    if fitted is not None and hasattr(operator, "set_lens_light_reference"):
        operator.set_lens_light_reference(fitted.slice(start, stop))

    ext_source = context.get("external_source_reference")
    if ext_source is not None:
        operator.set_external_source_light_reference(ext_source.slice(start, stop))
    elif hasattr(operator, "clear_external_source_light_reference"):
        operator.clear_external_source_light_reference()
    if hasattr(operator, "set_source_likelihood_source"):
        operator.set_source_likelihood_source(context["final_source_owner"])

    ext_lens = context.get("external_reference")
    if ext_lens is not None:
        operator.set_external_lens_light_reference(ext_lens.slice(start, stop))
    elif hasattr(operator, "clear_external_lens_light_reference"):
        operator.clear_external_lens_light_reference()
    if hasattr(operator, "set_lens_light_likelihood_source"):
        operator.set_lens_light_likelihood_source(context["final_lens_owner"])


def _configure_daps_ownership(context: Mapping[str, Any], *, start: int = 0, stop: Optional[int] = None) -> None:
    """Bind shared spatial/reference context without importing final-stage ownership."""
    operator = context["operator"]
    batch = int(context["config"].batch_size)
    stop = batch if stop is None else int(stop)
    masks = context.get("source_plane_masks")
    if bool(getattr(operator, "source_planes_enabled", False)) and masks is not None:
        operator.set_source_plane_forbidden_masks(masks[int(start):stop])
    fitted = context.get("fitted_reference")
    if fitted is not None and hasattr(operator, "set_lens_light_reference"):
        operator.set_lens_light_reference(fitted.slice(int(start), stop))
    for key, setter, clearer in (
        ("external_source_reference", "set_external_source_light_reference", "clear_external_source_light_reference"),
        ("external_reference", "set_external_lens_light_reference", "clear_external_lens_light_reference"),
    ):
        ref = context.get(key)
        if ref is not None and hasattr(operator, setter):
            getattr(operator, setter)(ref.slice(int(start), stop))
        elif hasattr(operator, clearer):
            getattr(operator, clearer)()
    if hasattr(operator, "set_source_likelihood_source"):
        operator.set_source_likelihood_source("latent")
    if hasattr(operator, "set_lens_light_likelihood_source"):
        operator.set_lens_light_likelihood_source("latent")


def _render_physical_batch(operator, source, convergence, lens_light):
    source = source.to(device="cpu", dtype=torch.float32)
    convergence = convergence.to(device="cpu", dtype=torch.float32)
    lens_light = None if lens_light is None else lens_light.to(device="cpu", dtype=torch.float32)
    with torch.no_grad():
        components = operator.forward_measurement_components_with_amplitudes(
            source,
            convergence,
            lens_light=lens_light,
            source_amplitude=1.0,
            lens_light_amplitude=(None if lens_light is None else 1.0),
            gt_input=True,
        )
    return {
        "source": components["source"].detach().cpu(),
        "source_pre_psf": components["source_pre_psf"].detach().cpu(),
        "total": components["total"].detach().cpu(),
        "total_full": components.get("total_full", components["total"]).detach().cpu(),
    }


def _rerender_all_final_artifacts(context: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
    tensors = context["tensors"]
    runs, batch = _expected_shape_config(context["config"])
    source_runs, source_pre_psf_runs, total_runs, display_runs = [], [], [], []
    for run_id in range(runs):
        _configure_final_ownership(context, start=0, stop=batch)
        rendered = _render_physical_batch(
            context["operator"],
            tensors["source"][run_id],
            tensors["convergence"][run_id],
            None if tensors["lens_light"] is None else tensors["lens_light"][run_id],
        )
        source_runs.append(rendered["source"])
        source_pre_psf_runs.append(rendered["source_pre_psf"])
        total_runs.append(rendered["total"])
        display_runs.append(rendered["total_full"])
    return {
        "source": torch.stack(source_runs, dim=0),
        "source_pre_psf": torch.stack(source_pre_psf_runs, dim=0),
        "total": torch.stack(total_runs, dim=0),
        "total_full": torch.stack(display_runs, dim=0),
    }


def _rerender_selected_final_artifacts(
    context: Mapping[str, Any],
    indices: Sequence[Tuple[int, int]],
) -> Dict[Tuple[int, int], Dict[str, torch.Tensor]]:
    """Fresh-forward only the requested logical samples.

    Smoke auditing must remain cheap: it should not materialize the full
    ensemble merely to report a deterministic subset.  Ownership references and
    source-plane masks are sliced to the single sample before every forward so
    the production operator sees exactly the same per-sample context as normal
    evaluation.
    """
    tensors = context["tensors"]
    runs, batch = _expected_shape_config(context["config"])
    rendered: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}
    for run_id, sample_index in indices:
        run_id = int(run_id)
        sample_index = int(sample_index)
        if not (0 <= run_id < runs and 0 <= sample_index < batch):
            raise IndexError(
                f"coherence audit sample {(run_id, sample_index)} outside "
                f"configured shape runs={runs}, batch={batch}"
            )
        _configure_final_ownership(
            context, start=sample_index, stop=sample_index + 1
        )
        sample = _render_physical_batch(
            context["operator"],
            tensors["source"][run_id, sample_index : sample_index + 1],
            tensors["convergence"][run_id, sample_index : sample_index + 1],
            (
                None
                if tensors["lens_light"] is None
                else tensors["lens_light"][run_id, sample_index : sample_index + 1]
            ),
        )
        rendered[(run_id, sample_index)] = {
            key: value[0].detach().cpu() for key, value in sample.items()
        }
    return rendered


def _historical_mapping(tensor: Optional[torch.Tensor], indices: Sequence[Tuple[int, int]]) -> Dict[Tuple[int, int], Optional[torch.Tensor]]:
    if tensor is None:
        return {tuple(key): None for key in indices}
    return {tuple(key): tensor[int(key[0]), int(key[1])] for key in indices}


def audit_observation_final_state_coherence(
    result_root: Path,
    *,
    audit_mode: str = "smoke",
    tolerance_rel_rms: float = DEFAULT_FINAL_STATE_REL_RMS_TOL,
    write_diagnostics: bool = True,
) -> FinalStateCoherenceReport:
    """Audit historical final measurements against a fresh canonical-map forward."""
    context = _prepare_recovery_context(result_root)
    runs, batch = _expected_shape_config(context["config"])
    mode = str(audit_mode).strip().lower()
    if mode == "smoke":
        indices = deterministic_smoke_indices(runs, batch)
        rendered = _rerender_selected_final_artifacts(context, indices)
        fresh_source = {key: value["source"] for key, value in rendered.items()}
        fresh_total = {key: value["total"] for key, value in rendered.items()}
    elif mode == "full":
        indices = tuple((r, b) for r in range(runs) for b in range(batch))
        rendered_all = _rerender_all_final_artifacts(context)
        fresh_source = {(r, b): rendered_all["source"][r, b] for r, b in indices}
        fresh_total = {(r, b): rendered_all["total"][r, b] for r, b in indices}
    else:
        raise ValueError(f"audit_mode must be 'smoke' or 'full', got {audit_mode!r}")
    tensors = context["tensors"]
    report = build_coherence_report(
        audit_mode=audit_mode,
        canonical_state=str(tensors["canonical_state"]),
        runs=runs,
        batch=batch,
        audited_indices=indices,
        fresh_source_only=fresh_source,
        fresh_total=fresh_total,
        historical_source_only=_historical_mapping(tensors.get("historical_y_source_only"), indices),
        historical_total=_historical_mapping(tensors.get("historical_y"), indices),
        tolerance_rel_rms=tolerance_rel_rms,
    )
    if write_diagnostics:
        write_coherence_report(context["root"], report)
    return report


def recover_observation_evaluation_from_final_artifacts(
    result_root: Path,
    *,
    copy_notebook: bool = True,
    write_migration: bool = True,
) -> Dict[str, Any]:
    """Recreate a coherent evaluation cache without rerunning inference.

    Canonical persisted maps are always re-forwarded through the production
    operator. Historical final y/y_source_only files are audit provenance only
    and are never copied into the recovered cache.
    """
    context = _prepare_recovery_context(result_root)
    root = context["root"]
    config = context["config"]
    operator = context["operator"]
    tensors = context["tensors"]
    rendered = _rerender_all_final_artifacts(context)

    runs, batch = _expected_shape_config(config)
    indices = tuple((r, b) for r in range(runs) for b in range(batch))
    report = build_coherence_report(
        audit_mode="full",
        canonical_state=str(tensors["canonical_state"]),
        runs=runs,
        batch=batch,
        audited_indices=indices,
        fresh_source_only={(r, b): rendered["source"][r, b] for r, b in indices},
        fresh_total={(r, b): rendered["total"][r, b] for r, b in indices},
        historical_source_only=_historical_mapping(tensors.get("historical_y_source_only"), indices),
        historical_total=_historical_mapping(tensors.get("historical_y"), indices),
        tolerance_rel_rms=DEFAULT_FINAL_STATE_REL_RMS_TOL,
    )
    write_coherence_report(root, report)

    production_reference = context["production_reference"]
    result = save_observation_evaluation(
        observation_arc_mask_correction=getattr(context["dataset"], "observation_arc_mask_correction", None),
        root=root,
        y_n=context["y_n"],
        sigma=context["sigma"],
        eval_mask=context["eval_mask"],
        full_y_samples=rendered["total"],
        full_y_source_only_samples=rendered["source"],
        full_y_source_only_pre_psf_samples=rendered["source_pre_psf"],
        full_source_samples=tensors["source"],
        full_convergence_samples=tensors["convergence"],
        full_lens_light_samples=tensors["lens_light"],
        full_source_amplitudes=tensors["amp_a"],
        full_lens_light_amplitudes=tensors["amp_b"],
        source_init_values=context["source_init_values"],
        source_pixel_scale=float(operator.source_pixel_scale),
        convergence_pixel_scale=float(operator.kappa_pixel_scale),
        lens_light_pixel_scale=float(operator.lens_light_pixel_scale),
        source_fov=float(operator.source_fov),
        source_grid_center=(float(operator.geometry.source_center_x), float(operator.geometry.source_center_y)),
        convergence_fov=float(operator.kappa_fov),
        lens_light_fov=float(operator.lens_light_fov),
        measurement_fov=float(operator.image_fov),
        panel_mode=_panel_mode_from_inference_mode(context["inference_mode"]),
        sampler_label=str(tensors["sampler_label"]),
        top_k=10,
        canonical_state=str(tensors["canonical_state"]),
        measurement_center_yx=context["observation_center_yx"],
        measurement_shape_hw=context["observation_shape_hw"],
        lens_light_reference=(None if production_reference is None else production_reference.model_physical.detach().cpu()),
        lens_light_reference_label=("External lens light (active)" if context["final_lens_owner"] == "external" else "Full lens-light reference"),
        source_plane_labels=(
            [f"Source {idx + 1}" for idx in range(int(getattr(operator, "source_plane_count", 1)))]
            if bool(getattr(operator, "source_planes_enabled", False)) else None
        ),
        display_y_n=(
            getattr(operator, "display_observation", None)
            if torch.is_tensor(getattr(operator, "display_observation", None))
            else context["y_n"]
        ),
        full_y_display_samples=rendered["total_full"],
        display_valid_mask=getattr(operator, "detector_valid_pixel_mask", None),
        production_config=_cfg_get(config, "production", None),
        observation_meta=context["obs_meta"],
        lens_light_reference_geometry=(None if production_reference is None else production_reference.derived_geometry),
        lens_light_reference_measurement=(None if production_reference is None else production_reference.measurement_post_psf_physical.detach().cpu()),
        production_arc_mask=context["production_arc_mask"],
        component_ownership=context["component_ownership"],
        final_state_coherence={
            **report.summary_payload(),
            "evaluation_state_coherent": True,
            "evaluation_forward_source": "rerendered_from_canonical_final_maps",
        },
        build_production=False,
        copy_notebook=bool(copy_notebook),
    )
    cache_path = root / "evaluation" / "evaluation_data.pt"
    if not cache_path.is_file():
        raise RuntimeError(f"Recovery completed without writing canonical cache: {cache_path}")
    if write_migration:
        write_migration_manifest(
            root,
            {
                "status": "migrated_coherent_evaluation",
                "canonical_state": str(tensors["canonical_state"]),
                "historical_audit_status": report.status,
                "historical_max_source_rel_rms": report.max_source_rel_rms,
                "historical_max_total_rel_rms": report.max_total_rel_rms,
                "evaluation_forward_source": "rerendered_from_canonical_final_maps",
                "historical_final_tree_modified": False,
                "evaluation_rebuilt": True,
            },
        )
    result["recovered_from_final_artifacts"] = True
    result["recovery_cache_path"] = cache_path
    result["final_state_coherence"] = report.summary_payload()
    return result


def recover_observation_evaluation_from_daps_handoffs(result_root: Path) -> Dict[str, Any]:
    """Build the SLACS DAPS evaluation cache from saved stage endpoints only.

    This is intentionally separate from the historical final-state coherence
    migration. Neither the final evaluation cache nor final reconstruction files
    are modified.
    """
    from forward_operator.latent_mappings import build_inv_latent_transforms_from_operator_config
    from utils.helpers import _forward_measurement_components_with_explicit_amplitudes

    context = _prepare_recovery_context(result_root, include_final=False)
    root, config, operator = context["root"], context["config"], context["operator"]
    runs, batch = _expected_shape_config(config)
    handoff_dir = root / "stage_handoffs" / "daps"
    if not (handoff_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing DAPS manifest: {handoff_dir / 'manifest.json'}")
    from utils.daps_handoff import SCHEMA_VERSION, STATE_CONTRACT_VERSION
    manifest = json.loads((handoff_dir / "manifest.json").read_text())
    if (manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("stage") != "daps"
            or int(manifest.get("state_contract_version", 1)) != STATE_CONTRACT_VERSION):
        raise ValueError(f"Incompatible DAPS handoff manifest: {handoff_dir / 'manifest.json'}")

    config_operator = OmegaConf.to_container(config.task.operator, resolve=True)
    to_src, to_conv, to_light = build_inv_latent_transforms_from_operator_config(config_operator)
    src_runs, conv_runs, light_runs, amp_a_runs, amp_b_runs = [], [], [], [], []
    for run_id in range(runs):
        path = handoff_dir / f"run{run_id:04d}.pth"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if (payload.get("schema_version") != SCHEMA_VERSION
                or int(payload.get("state_contract_version", 1)) != STATE_CONTRACT_VERSION
                or int(payload.get("run_id", -1)) != run_id):
            raise ValueError(f"Incompatible DAPS handoff: {path}")
        state, amps = payload["state"], payload["amplitudes"]
        src = to_src(state["source"])
        conv = to_conv(state["convergence"])
        light = to_light(state.get("lens_light"))
        if int(src.shape[0]) != batch or int(conv.shape[0]) != batch:
            raise ValueError(f"DAPS handoff batch mismatch: {path}")

        def amplitude(value, image):
            if image is None:
                return None
            if value is None:
                return torch.ones((batch, image.shape[1], 1, 1), dtype=image.dtype)
            value = torch.as_tensor(value, dtype=image.dtype)
            if value.ndim == 1:
                value = value[:, None, None, None]
            if value.ndim == 2:
                value = value[:, :, None, None]
            if tuple(value.shape[:1]) != (batch,):
                raise ValueError(f"DAPS amplitude batch mismatch: {path}")
            return value

        a = amplitude(amps.get("source"), src)
        b = amplitude(amps.get("lens_light"), light)
        src_runs.append(src.detach().cpu())
        conv_runs.append(conv.detach().cpu())
        light_runs.append(None if light is None else light.detach().cpu())
        amp_a_runs.append(a)
        amp_b_runs.append(b)

    if any(x is None for x in light_runs) and not all(x is None for x in light_runs):
        raise ValueError("DAPS lens-light state is inconsistent between runs")
    src = torch.stack(src_runs)
    conv = torch.stack(conv_runs)
    light = None if all(x is None for x in light_runs) else torch.stack(light_runs)
    a = torch.stack(amp_a_runs)
    b = None if light is None else torch.stack(amp_b_runs)

    # Rendering must use the DAPS likelihood ownership, not the PnP-DM final
    # ownership persisted in amplitudes.pt. DAPS handoffs describe latent fields.
    rendered = {key: [] for key in ("total", "source", "source_pre_psf", "total_full")}
    for run_id in range(runs):
        _configure_daps_ownership(context, start=0, stop=batch)
        if hasattr(operator, "set_source_likelihood_source"):
            operator.set_source_likelihood_source("latent")
        if hasattr(operator, "set_lens_light_likelihood_source"):
            operator.set_lens_light_likelihood_source("latent")
        with torch.no_grad():
            components = _forward_measurement_components_with_explicit_amplitudes(
                operator, src[run_id], conv[run_id],
                None if light is None else light[run_id], a[run_id],
                None if b is None else b[run_id],
            )
        for key in rendered:
            value = components.get(key, components["total"] if key == "total_full" else None)
            rendered[key].append(value.detach().cpu())
    rendered = {key: torch.stack(values) for key, values in rendered.items()}
    scaled_src = src * a
    scaled_light = None if light is None else light * b

    production_reference = context["production_reference"]
    output_dir = root / "evaluation" / "daps"
    result = save_observation_evaluation(
        root=root, output_dir=output_dir, build_production=False, copy_notebook=False,
        observation_arc_mask_correction=getattr(context["dataset"], "observation_arc_mask_correction", None),
        y_n=context["y_n"], sigma=context["sigma"], eval_mask=context["eval_mask"],
        full_y_samples=rendered["total"],
        full_y_source_only_samples=rendered["source"],
        full_y_source_only_pre_psf_samples=rendered["source_pre_psf"],
        full_source_samples=scaled_src, full_convergence_samples=conv,
        full_lens_light_samples=scaled_light,
        full_source_amplitudes=a, full_lens_light_amplitudes=b,
        source_init_values=context["source_init_values"],
        source_pixel_scale=float(operator.source_pixel_scale),
        convergence_pixel_scale=float(operator.kappa_pixel_scale),
        lens_light_pixel_scale=float(operator.lens_light_pixel_scale),
        source_fov=float(operator.source_fov),
        source_grid_center=(float(operator.geometry.source_center_x), float(operator.geometry.source_center_y)),
        convergence_fov=float(operator.kappa_fov), lens_light_fov=float(operator.lens_light_fov),
        measurement_fov=float(operator.image_fov),
        panel_mode=_panel_mode_from_inference_mode(context["inference_mode"]),
        sampler_label="DAPS", canonical_state="daps_x0y",
        measurement_center_yx=context["observation_center_yx"],
        measurement_shape_hw=context["observation_shape_hw"],
        lens_light_reference=None if production_reference is None else production_reference.model_physical.detach().cpu(),
        source_plane_labels=(
            [f"Source {idx + 1}" for idx in range(int(operator.source_plane_count))]
            if bool(getattr(operator, "source_planes_enabled", False)) else None
        ),
        display_y_n=(getattr(operator, "display_observation", None)
                     if torch.is_tensor(getattr(operator, "display_observation", None)) else context["y_n"]),
        full_y_display_samples=rendered["total_full"],
        display_valid_mask=getattr(operator, "detector_valid_pixel_mask", None),
        production_config=_cfg_get(config, "production", None),
        observation_meta=context["obs_meta"],
        lens_light_reference_geometry=None if production_reference is None else production_reference.derived_geometry,
        lens_light_reference_measurement=None if production_reference is None else production_reference.measurement_post_psf_physical.detach().cpu(),
        production_arc_mask=context["production_arc_mask"],
        component_ownership={key: {"final_owner": "latent", "external_reference_configured": False}
                             for key in ("source", "convergence", "lens_light")},
    )
    result["recovery_cache_path"] = output_dir / "evaluation_data.pt"
    return result
