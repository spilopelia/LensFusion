"""Strict DAPS-to-PnPDM stage handoff persistence.

A handoff stores the raw model-domain DAPS final state and fitted amplitudes.
Loading is allowed only when a DAPS-only resolved-config fingerprint and the
runtime measurement fingerprint match exactly.  PnPDM-only and output-only
configuration are deliberately excluded so second-stage experiments can reuse
one DAPS result without weakening scientific provenance.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import torch
from omegaconf import OmegaConf


SCHEMA_VERSION = 2
STATE_CONTRACT_VERSION = 1
RNG_STATE_SCHEMA_VERSION = 2


class DapsHandoffCompatibilityError(RuntimeError):
    """Raised when a persisted DAPS handoff cannot be reused safely."""


_HANDOFF_DIR = Path("stage_handoffs") / "daps"
_MANIFEST_NAME = "manifest.json"

_OUTPUT_ONLY_TOP_LEVEL = {
    "artifacts",
    "daps_handoff",
    "daps_bundle_path",
    "eval_fid",
    "eval_fn_list",
    "name",
    "num_runs",
    "project_name",
    "run_output",
    "save_dir",
    "save_final_artifacts",
    "save_samples",
    "save_traj",
    "save_traj_raw_data",
    "save_traj_video",
    "save_traj_video_allband_only",
    "show_eval",
    "trajectory",
    "verbose",
    "wandb",
}

_DIAGNOSTIC_ONLY_CONFIG_KEYS = {
    "gradient_balance_diagnostics",
    "individual_regularizer_gradient_diagnostics",
}

_NON_DAPS_EXECUTION_CONFIG_KEYS = {
    # PnP-DM stage seeding does not alter an already-completed DAPS endpoint.
    # Excluding it keeps historical DAPS handoffs reusable when the resume
    # policy moves from opaque continuous-stream restoration to stage-keyed RNG.
    "inference_randomness",
}


def capture_rng_state() -> Dict[str, Any]:
    """Capture the current process RNG state for legacy stream continuation.

    New handoffs persist only the CUDA generator owned by the current worker.
    Stage-keyed resume does not depend on this payload, but keeping it preserves
    explicit legacy-continuous-stream reuse and backward compatibility.
    """

    cuda_state = None
    cuda_device_index = None
    if torch.cuda.is_available():
        cuda_device_index = int(torch.cuda.current_device())
        cuda_state = torch.cuda.get_rng_state(cuda_device_index).cpu()
    return {
        "rng_schema_version": RNG_STATE_SCHEMA_VERSION,
        "python": random.getstate(),
        "numpy": __import__("numpy").random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda_current": cuda_state,
        "torch_cuda_device_index": cuda_device_index,
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore a cached RNG stream without requiring identical GPU topology.

    Schema-v2 states restore the saved worker-local CUDA generator onto the
    *current* CUDA device.  Historical schema-v1 payloads stored every visible
    device; for those we select the state corresponding to the current index
    when possible and otherwise the first saved state.  This removes a purely
    scheduler/topology-driven resume failure while preserving legacy stream
    semantics as closely as the old payload permits.
    """

    if not isinstance(state, Mapping):
        raise TypeError("DAPS handoff rng_state must be a mapping")
    required = {"python", "numpy", "torch_cpu"}
    missing = sorted(required - set(state.keys()))
    if missing:
        raise RuntimeError(f"DAPS handoff rng_state is missing keys: {missing}")
    random.setstate(state["python"])
    __import__("numpy").random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())

    if "torch_cuda_current" in state:
        cuda_state = state.get("torch_cuda_current")
        if cuda_state is None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError(
                "DAPS handoff contains CUDA RNG state but CUDA is unavailable in the current run"
            )
        torch.cuda.set_rng_state(cuda_state.cpu(), device=torch.cuda.current_device())
        return

    # Historical schema-v1 payload: one state per then-visible CUDA device.
    cuda_states = list(state.get("torch_cuda", []))
    if not cuda_states:
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            "DAPS handoff contains CUDA RNG state but CUDA is unavailable in the current run"
        )
    current = int(torch.cuda.current_device())
    source_index = current if current < len(cuda_states) else 0
    torch.cuda.set_rng_state(cuda_states[source_index].cpu(), device=current)



def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _strip_non_daps(value: Any, *, top_level: bool = False) -> Any:
    """Remove configuration that cannot affect the DAPS stage.

    Recursive removal is intentional: stage-specific dictionaries such as
    ``stage_policy.pnpdm`` and ``stage_weight.pnpdm`` must not invalidate a
    reusable DAPS handoff.
    """

    if isinstance(value, Mapping):
        out: Dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            key = str(raw_key)
            lower = key.lower()
            if top_level and key in _OUTPUT_ONLY_TOP_LEVEL:
                continue
            if key in _DIAGNOSTIC_ONLY_CONFIG_KEYS or key in _NON_DAPS_EXECUTION_CONFIG_KEYS:
                continue
            if lower in {"pnpdm", "dps"} or lower.startswith("pnpdm_") or lower.startswith("dps_"):
                continue
            if lower == "sampling_mode":
                continue
            out[key] = _strip_non_daps(raw_value, top_level=False)
        return out
    if isinstance(value, (list, tuple)):
        return [_strip_non_daps(item, top_level=False) for item in value]
    return value


def build_daps_config_payload(args: Any, *, entrypoint: str) -> Dict[str, Any]:
    resolved = OmegaConf.to_container(args, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("Resolved Hydra config must be a mapping")
    payload = _strip_non_daps(resolved, top_level=True)
    run_execution = payload.get("run_execution")
    if isinstance(run_execution, Mapping):
        mode = str(run_execution.get("mode", "serial")).strip().lower()
        if mode == "serial":
            # Serial execution is the historical DAPS scheduling semantics.
            # Omitting the new explicit default preserves compatibility with
            # handoffs created before run_execution was introduced, while a
            # flattened DAPS execution remains fingerprinted as scientifically
            # distinct stochastic scheduling.
            payload.pop("run_execution", None)
    task_group = payload.get("task_group")
    daps_task_group = task_group[0] if isinstance(task_group, list) and task_group else task_group
    if isinstance(task_group, list):
        if not task_group:
            raise ValueError("task_group must contain the DAPS task for sampling_mode=Both")
        payload["task_group"] = daps_task_group

    # An external source reference used only by the post-DAPS handoff override
    # cannot affect DAPS.  Excluding it here lets a handoff-only PnP experiment
    # reuse the exact same persisted DAPS stage.  As soon as the DAPS source
    # likelihood owns the external endpoint for any nonzero fraction, the
    # reference remains fingerprinted because it changes the DAPS likelihood.
    task_payload = payload.get("task")
    if isinstance(task_payload, dict) and daps_task_group in task_payload:
        daps_cfg = task_payload.get(daps_task_group)
        try:
            source_freeze = float(
                daps_cfg["mcmc_sampler_config"]["source_likelihood_freeze_until_fraction"]
            )
        except Exception:
            source_freeze = 0.0
        if source_freeze <= 0.0:
            task_payload.pop("external_source_light", None)

    payload["_entrypoint"] = str(entrypoint)
    return payload


def _tensor_digest(tensor: Optional[torch.Tensor]) -> Optional[Dict[str, Any]]:
    if tensor is None:
        return None
    if not torch.is_tensor(tensor):
        tensor = torch.as_tensor(tensor)
    cpu = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(cpu.dtype).encode("ascii"))
    digest.update(str(tuple(int(v) for v in cpu.shape)).encode("ascii"))
    digest.update(cpu.numpy().tobytes(order="C"))
    return {
        "shape": [int(v) for v in cpu.shape],
        "dtype": str(cpu.dtype),
        "sha256": digest.hexdigest(),
    }


def _digest_nested_tensors(value: Any) -> Any:
    if value is None or torch.is_tensor(value):
        return _tensor_digest(value)
    if isinstance(value, Mapping):
        return {str(k): _digest_nested_tensors(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_digest_nested_tensors(item) for item in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported runtime fingerprint value type: {type(value).__name__}")


def build_daps_runtime_payload(
    *,
    measurement: torch.Tensor,
    sigma: torch.Tensor,
    eval_mask: Optional[torch.Tensor],
    psf: Optional[torch.Tensor],
    source_redshift: Optional[torch.Tensor],
    lens_redshift: Optional[torch.Tensor],
    model_conditioning: Any,
    observation_mode: bool,
) -> Dict[str, Any]:
    return {
        "observation_mode": bool(observation_mode),
        "measurement": _tensor_digest(measurement),
        "sigma": _tensor_digest(sigma),
        "eval_mask": _tensor_digest(eval_mask),
        "psf": _tensor_digest(psf),
        "source_redshift": _tensor_digest(source_redshift),
        "lens_redshift": _tensor_digest(lens_redshift),
        "model_conditioning": _digest_nested_tensors(model_conditioning),
    }


def _normalized_config_payload_for_compat(payload: Any) -> Any:
    """Normalize historical/new DAPS payloads for safe resume compatibility.

    Older handoff manifests fingerprinted diagnostic-only MCMC controls and did
    not know about the per-run output journal.  Those fields cannot alter the
    DAPS endpoint, so resume may ignore them while keeping every scientific and
    runtime field strict.
    """

    normalized = _strip_non_daps(payload, top_level=True)
    if isinstance(normalized, dict):
        run_execution = normalized.get("run_execution")
        if isinstance(run_execution, Mapping):
            mode = str(run_execution.get("mode", "serial")).strip().lower()
            if mode == "serial":
                normalized.pop("run_execution", None)
    return normalized


def _config_payloads_compatible(expected: Any, loaded: Any) -> bool:
    return _normalized_config_payload_for_compat(expected) == _normalized_config_payload_for_compat(loaded)


def build_manifest(*, config_payload: Dict[str, Any], runtime_payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "state_contract_version": STATE_CONTRACT_VERSION,
        "stage": "daps",
        "config_fingerprint": _sha256_json(config_payload),
        "runtime_fingerprint": _sha256_json(runtime_payload),
        "config_payload": config_payload,
        "runtime_payload": runtime_payload,
    }


def _first_differences(expected: Any, actual: Any, *, path: str = "", limit: int = 20) -> Iterable[str]:
    found = []

    def visit(left: Any, right: Any, current: str) -> None:
        if len(found) >= limit:
            return
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            keys = sorted(set(left.keys()) | set(right.keys()), key=str)
            for key in keys:
                child = f"{current}.{key}" if current else str(key)
                if key not in left:
                    found.append(f"{child}: missing from expected/current config")
                elif key not in right:
                    found.append(f"{child}: missing from loaded handoff")
                else:
                    visit(left[key], right[key], child)
                if len(found) >= limit:
                    break
            return
        if isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                found.append(f"{current}: length {len(left)} != {len(right)}")
                return
            for index, (l_item, r_item) in enumerate(zip(left, right)):
                visit(l_item, r_item, f"{current}[{index}]")
                if len(found) >= limit:
                    break
            return
        if left != right:
            found.append(f"{current}: current={left!r}, loaded={right!r}")

    visit(expected, actual, path)
    return found


def _atomic_json_dump(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(str(tmp), str(path))


def _atomic_torch_save(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(path))


def _cpu_tensor(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError(f"DAPS handoff tensor must be torch.Tensor, got {type(value).__name__}")
    return value.detach().cpu().contiguous()


def daps_handoff_exists(result_root: Path, run_id: int) -> bool:
    handoff_dir = Path(result_root) / _HANDOFF_DIR
    return (handoff_dir / _MANIFEST_NAME).is_file() and (
        handoff_dir / f"run{int(run_id):04d}.pth"
    ).is_file()


def save_daps_handoff(
    *,
    result_root: Path,
    run_id: int,
    manifest: Dict[str, Any],
    source: torch.Tensor,
    convergence: torch.Tensor,
    lens_light: Optional[torch.Tensor],
    source_amplitude: Optional[torch.Tensor],
    lens_light_amplitude: Optional[torch.Tensor],
    trajectory: Any = None,
    rng_state: Optional[Mapping[str, Any]] = None,
    producer_execution: Optional[Mapping[str, Any]] = None,
) -> Path:
    handoff_dir = Path(result_root) / _HANDOFF_DIR
    manifest_path = handoff_dir / _MANIFEST_NAME
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text())
        existing_contract = int(existing.get("state_contract_version", 1))
        expected_contract = int(manifest.get("state_contract_version", STATE_CONTRACT_VERSION))
        if existing_contract != expected_contract:
            raise RuntimeError(
                "Refusing to mix incompatible DAPS state contracts in one result root: "
                f"existing={existing_contract}, current={expected_contract}"
            )
        if existing != manifest:
            runtime_matches = (
                existing.get("runtime_fingerprint") == manifest.get("runtime_fingerprint")
            )
            config_compatible = _config_payloads_compatible(
                manifest.get("config_payload"), existing.get("config_payload")
            )
            if not (runtime_matches and config_compatible):
                differences = list(
                    _first_differences(
                        _normalized_config_payload_for_compat(manifest.get("config_payload")),
                        _normalized_config_payload_for_compat(existing.get("config_payload")),
                    )
                )
                if not runtime_matches:
                    differences.insert(0, "runtime_fingerprint: current != loaded handoff")
                detail = "\n".join(f"  - {item}" for item in differences)
                raise RuntimeError(
                    "Refusing to mix incompatible DAPS handoffs in one result root.\n" + detail
                )
    else:
        _atomic_json_dump(manifest_path, manifest)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "state_contract_version": STATE_CONTRACT_VERSION,
        "stage": "daps",
        "run_id": int(run_id),
        "producer_execution": dict(producer_execution or {}),
        "state": {
            "source": _cpu_tensor(source),
            "convergence": _cpu_tensor(convergence),
            "lens_light": _cpu_tensor(lens_light),
        },
        "amplitudes": {
            "source": _cpu_tensor(source_amplitude),
            "lens_light": _cpu_tensor(lens_light_amplitude),
        },
        "trajectory": trajectory,
        "rng_state": dict(rng_state) if rng_state is not None else capture_rng_state(),
    }
    # Optional diagnostics never gate the scientific handoff.
    from utils.intensity_diagnostics import load_endpoints
    from utils.postprocess_guard import run_nonfatal_postprocess

    endpoint_statistics = run_nonfatal_postprocess(
        load_endpoints, result_root, root=result_root, stage="handoff.intensity_statistics", default=None
    )
    if endpoint_statistics is not None:
        payload["intensity_endpoint_statistics"] = {
            "schema_version": endpoint_statistics["schema_version"],
            "records": [row for row in endpoint_statistics["records"]
                        if row["stage"] == "daps" and row["run_id"] == int(run_id)],
        }
    out_path = handoff_dir / f"run{int(run_id):04d}.pth"
    _atomic_torch_save(out_path, payload)
    return out_path


def load_daps_handoff(
    *,
    source_root: Path,
    run_id: int,
    expected_manifest: Dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    require_trajectory: bool = False,
) -> Dict[str, Any]:
    handoff_dir = Path(source_root) / _HANDOFF_DIR
    manifest_path = handoff_dir / _MANIFEST_NAME
    run_path = handoff_dir / f"run{int(run_id):04d}.pth"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing DAPS handoff manifest: {manifest_path}")
    if not run_path.is_file():
        raise FileNotFoundError(f"Missing DAPS handoff for run {run_id}: {run_path}")

    loaded_manifest = json.loads(manifest_path.read_text())
    if loaded_manifest.get("schema_version") != SCHEMA_VERSION:
        raise DapsHandoffCompatibilityError(
            f"Unsupported DAPS handoff schema {loaded_manifest.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION}"
        )
    loaded_contract = int(loaded_manifest.get("state_contract_version", 1))
    expected_contract = int(expected_manifest.get("state_contract_version", STATE_CONTRACT_VERSION))
    if loaded_contract != expected_contract:
        raise DapsHandoffCompatibilityError(
            "DAPS handoff state-contract mismatch: "
            f"loaded={loaded_contract}, expected={expected_contract}"
        )
    if loaded_manifest.get("runtime_fingerprint") != expected_manifest.get("runtime_fingerprint"):
        differences = list(
            _first_differences(
                expected_manifest.get("runtime_payload"),
                loaded_manifest.get("runtime_payload"),
            )
        )
        detail = "\n".join(f"  - {item}" for item in differences)
        raise DapsHandoffCompatibilityError(
            f"DAPS handoff runtime_fingerprint mismatch for {source_root}.\n{detail}"
        )
    if loaded_manifest.get("config_fingerprint") != expected_manifest.get("config_fingerprint"):
        if not _config_payloads_compatible(
            expected_manifest.get("config_payload"), loaded_manifest.get("config_payload")
        ):
            differences = list(
                _first_differences(
                    _normalized_config_payload_for_compat(expected_manifest.get("config_payload")),
                    _normalized_config_payload_for_compat(loaded_manifest.get("config_payload")),
                )
            )
            detail = "\n".join(f"  - {item}" for item in differences)
            raise DapsHandoffCompatibilityError(
                f"DAPS handoff config_fingerprint mismatch for {source_root}.\n{detail}"
            )

    payload = torch.load(str(run_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"Invalid DAPS handoff payload: {run_path}")
    payload_contract = int(payload.get("state_contract_version", 1))
    if payload_contract != STATE_CONTRACT_VERSION:
        raise RuntimeError(
            f"Unsupported DAPS handoff state contract {payload_contract}: {run_path}"
        )
    if int(payload.get("run_id", -1)) != int(run_id):
        raise RuntimeError(
            f"DAPS handoff run id mismatch: requested {run_id}, payload has {payload.get('run_id')}"
        )
    state = payload.get("state")
    amplitudes = payload.get("amplitudes")
    if not isinstance(state, dict) or not isinstance(amplitudes, dict):
        raise RuntimeError(f"DAPS handoff is missing state/amplitudes mappings: {run_path}")
    for required in ("source", "convergence"):
        if not torch.is_tensor(state.get(required)):
            raise RuntimeError(f"DAPS handoff is missing tensor state[{required!r}]: {run_path}")

    trajectory = payload.get("trajectory")
    rng_state = payload.get("rng_state")
    if not isinstance(rng_state, Mapping):
        raise RuntimeError(f"DAPS handoff is missing rng_state: {run_path}")
    if require_trajectory and trajectory is None:
        raise RuntimeError(
            "The loaded DAPS handoff does not contain a trajectory, but "
            "trajectory.save_raw=true requires a complete DAPS+PnPDM trajectory. "
            "Regenerate the source handoff with daps_handoff.include_trajectory=true."
        )

    def move(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return None if value is None else value.to(device=device, dtype=dtype).detach()

    return {
        "source": move(state.get("source")),
        "convergence": move(state.get("convergence")),
        "lens_light": move(state.get("lens_light")),
        "source_amplitude": move(amplitudes.get("source")),
        "lens_light_amplitude": move(amplitudes.get("lens_light")),
        "trajectory": trajectory,
        "intensity_endpoint_statistics": payload.get("intensity_endpoint_statistics"),
        "rng_state": rng_state,
        "state_contract_version": payload_contract,
        "producer_execution": dict(payload.get("producer_execution") or {}),
        "manifest": {**loaded_manifest, "state_contract_version": loaded_contract},
        "path": run_path,
    }


def write_reuse_provenance(
    *,
    result_root: Path,
    source_root: Path,
    manifest: Dict[str, Any],
) -> Path:
    path = Path(result_root) / "daps_handoff_provenance.json"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "source_root": str(Path(source_root).resolve()),
        "config_fingerprint": manifest["config_fingerprint"],
        "runtime_fingerprint": manifest["runtime_fingerprint"],
    }
    _atomic_json_dump(path, payload)
    return path


def apply_pnp_source_handoff_override(
    *,
    source: torch.Tensor,
    source_amplitude: Optional[torch.Tensor],
    mode: str,
    external_source_reference: Any = None,
) -> Dict[str, Optional[torch.Tensor]]:
    """Resolve the one-time source state used to initialize PnP-DM.

    This is deliberately an initialization-only operation.  It never mutates
    the persisted DAPS handoff and does not imply external source likelihood
    ownership during PnP-DM.
    """
    mode_name = str(mode or "none").strip().lower()
    if mode_name not in {"none", "external_reference"}:
        raise ValueError(
            "daps_handoff.source_override.mode must be 'none' or 'external_reference'"
        )
    if not torch.is_tensor(source):
        raise TypeError("PnP source handoff state must be a torch.Tensor")
    if mode_name == "none":
        return {
            "source": source.detach(),
            "source_amplitude": None if source_amplitude is None else source_amplitude.detach(),
            "source_override_mode": "none",
        }
    if external_source_reference is None:
        raise RuntimeError(
            "daps_handoff.source_override.mode=external_reference requires a materialized "
            "task.external_source_light reference"
        )
    target = getattr(external_source_reference, "model_domain_target", None)
    amplitude = getattr(external_source_reference, "reference_amplitude", None)
    if not torch.is_tensor(target) or not torch.is_tensor(amplitude):
        raise TypeError("External source-light reference is missing model_domain_target/reference_amplitude")
    if tuple(target.shape) != tuple(source.shape):
        raise ValueError(
            "External source handoff target shape %s does not match DAPS source shape %s"
            % (tuple(target.shape), tuple(source.shape))
        )
    if int(amplitude.shape[0]) != int(source.shape[0]):
        raise ValueError(
            "External source handoff amplitude batch %d does not match source batch %d"
            % (int(amplitude.shape[0]), int(source.shape[0]))
        )
    return {
        "source": target.to(device=source.device, dtype=source.dtype).detach().clone(),
        "source_amplitude": amplitude.to(device=source.device, dtype=source.dtype).detach().clone(),
        "source_override_mode": "external_reference",
    }
