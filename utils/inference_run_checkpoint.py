"""Durable per-run endpoint checkpoints for resumable trajectory-free inference.

These checkpoints are an execution journal, not an alternative canonical output
format. Each file stores the canonical sampler-return endpoint for one logical
run together with fitted amplitudes and strict provenance. Schema v2 can also
store the completed DAPS stage endpoint required to resume full-output BOTH runs.
Bundle-only chunks still write the ordinary inference bundle consumed by
:mod:`post_eval`; full-output runs rematerialize canonical final artifacts from
the checkpointed sampler endpoints rather than from trajectory tensors.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import torch


SCHEMA_VERSION = 2
_SUPPORTED_SCHEMA_VERSIONS = {1, 2}
STATE_CONTRACT_VERSION = 1


class FinalRunCheckpointCompatibilityError(RuntimeError):
    """Raised when a persisted final-run checkpoint cannot be reused safely."""


_CHECKPOINT_DIR = Path("run_checkpoints") / "final"


def _cpu_tensor(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError(
            f"run checkpoint tensor must be torch.Tensor, got {type(value).__name__}"
        )
    return value.detach().cpu().contiguous()


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    try:
        torch.save(dict(payload), tmp_name)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)




def new_recovery_archive_tag() -> str:
    """Return one compact provenance namespace for a resume-recovery session."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"resume_{stamp}_p{os.getpid()}"


def archive_incompatible_recovery_path(
    *,
    result_root: Path,
    source_path: Path,
    archive_tag: str,
    reason: str,
) -> Path:
    """Move incompatible same-root recovery state aside without deleting provenance."""

    root = Path(result_root).resolve()
    source = Path(source_path).resolve()
    try:
        relative = source.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Recovery archive source must live inside result root: {source} vs {root}"
        ) from exc
    if not source.exists():
        raise FileNotFoundError(f"Recovery archive source does not exist: {source}")
    archive_root = root / "recovery_archive" / str(archive_tag)
    destination = archive_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite archived recovery provenance: {destination}"
        )
    shutil.move(str(source), str(destination))
    reason_path = destination.parent / f"{destination.name}.archive.json"
    _atomic_json(
        reason_path,
        {
            "schema_version": 1,
            "original_path": str(source),
            "archived_path": str(destination),
            "reason": str(reason),
        },
    )
    return destination

def checkpoint_path(result_root: Path, run_id: int) -> Path:
    return Path(result_root) / _CHECKPOINT_DIR / f"run{int(run_id):04d}.pth"


def checkpoint_exists(result_root: Path, run_id: int) -> bool:
    return checkpoint_path(result_root, run_id).is_file()


def _shape(value: Optional[torch.Tensor]):
    return None if value is None else [int(v) for v in value.shape]


def save_final_run_checkpoint(
    *,
    result_root: Path,
    run_id: int,
    sample_ids: Sequence[int] | torch.Tensor,
    inference_seed: int,
    scientific_config_sha256: str,
    runtime_fingerprint: str,
    sampling_mode: str,
    inference_mode: str,
    source: torch.Tensor,
    convergence: torch.Tensor,
    lens_light: Optional[torch.Tensor],
    source_amplitude: Optional[torch.Tensor],
    lens_light_amplitude: Optional[torch.Tensor],
    final_source_likelihood_source: str,
    final_lens_light_likelihood_source: str,
    daps_source: Optional[torch.Tensor] = None,
    daps_convergence: Optional[torch.Tensor] = None,
    daps_lens_light: Optional[torch.Tensor] = None,
    daps_source_amplitude: Optional[torch.Tensor] = None,
    daps_lens_light_amplitude: Optional[torch.Tensor] = None,
    daps_source_likelihood_source: Optional[str] = None,
    daps_lens_light_likelihood_source: Optional[str] = None,
    producer_execution: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically save one completed logical run endpoint."""

    sample_ids_t = torch.as_tensor(sample_ids, dtype=torch.int64).detach().cpu().reshape(-1)
    batch = int(sample_ids_t.numel())
    if batch < 1:
        raise ValueError("run checkpoint sample_ids must be non-empty")
    if int(source.shape[0]) != batch or int(convergence.shape[0]) != batch:
        raise ValueError(
            "run checkpoint sample identity does not match endpoint batch: "
            f"ids={batch}, source={int(source.shape[0])}, convergence={int(convergence.shape[0])}"
        )
    if lens_light is not None and int(lens_light.shape[0]) != batch:
        raise ValueError("run checkpoint lens_light batch does not match sample_ids")

    likelihood_sources = {
        "source": str(final_source_likelihood_source),
        "lens_light": str(final_lens_light_likelihood_source),
    }
    for name, value in likelihood_sources.items():
        if value not in {"latent", "external"}:
            raise ValueError(
                f"final {name} likelihood source must be 'latent' or 'external', got {value!r}"
            )

    daps_stage = None
    if daps_source is not None or daps_convergence is not None or daps_lens_light is not None:
        if daps_source is None or daps_convergence is None:
            raise ValueError("DAPS checkpoint payload requires both source and convergence")
        if int(daps_source.shape[0]) != batch or int(daps_convergence.shape[0]) != batch:
            raise ValueError("DAPS checkpoint endpoint batch does not match sample_ids")
        if daps_lens_light is not None and int(daps_lens_light.shape[0]) != batch:
            raise ValueError("DAPS checkpoint lens_light batch does not match sample_ids")
        daps_sources = {
            "source": str(daps_source_likelihood_source or "latent"),
            "lens_light": str(daps_lens_light_likelihood_source or "latent"),
        }
        for name, value in daps_sources.items():
            if value not in {"latent", "external"}:
                raise ValueError(
                    f"DAPS {name} likelihood source must be 'latent' or 'external', got {value!r}"
                )
        daps_stage = {
            "samples": {
                "source": _cpu_tensor(daps_source),
                "convergence": _cpu_tensor(daps_convergence),
                "lens_light": _cpu_tensor(daps_lens_light),
            },
            "amplitudes": {
                "source": _cpu_tensor(daps_source_amplitude),
                "lens_light": _cpu_tensor(daps_lens_light_amplitude),
            },
            "likelihood_source": daps_sources,
        }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "state_contract_version": STATE_CONTRACT_VERSION,
        "kind": "final_run_endpoint",
        "run_id": int(run_id),
        "sample_ids": sample_ids_t,
        "inference_seed": int(inference_seed),
        "scientific_config_sha256": str(scientific_config_sha256),
        "scientific_config_hash_version": 2,
        "runtime_fingerprint": str(runtime_fingerprint),
        "sampling_mode": str(sampling_mode),
        "inference_mode": str(inference_mode),
        "final_likelihood_source": likelihood_sources,
        "producer_execution": dict(producer_execution or {}),
        "samples": {
            "source": _cpu_tensor(source),
            "convergence": _cpu_tensor(convergence),
            "lens_light": _cpu_tensor(lens_light),
        },
        "amplitudes": {
            "source": _cpu_tensor(source_amplitude),
            "lens_light": _cpu_tensor(lens_light_amplitude),
        },
        "daps_stage": daps_stage,
    }
    path = checkpoint_path(result_root, run_id)
    _atomic_torch_save(path, payload)
    _atomic_json(
        path.with_suffix(".json"),
        {
            "schema_version": SCHEMA_VERSION,
            "state_contract_version": STATE_CONTRACT_VERSION,
            "kind": payload["kind"],
            "checkpoint_file": path.name,
            "run_id": int(run_id),
            "sample_ids": [int(v) for v in sample_ids_t.tolist()],
            "inference_seed": int(inference_seed),
            "scientific_config_sha256": str(scientific_config_sha256),
            "scientific_config_hash_version": 2,
            "runtime_fingerprint": str(runtime_fingerprint),
            "sampling_mode": str(sampling_mode),
            "inference_mode": str(inference_mode),
            "final_likelihood_source": likelihood_sources,
            "producer_execution": dict(producer_execution or {}),
            "tensor_shapes": {
                "source": _shape(payload["samples"]["source"]),
                "convergence": _shape(payload["samples"]["convergence"]),
                "lens_light": _shape(payload["samples"]["lens_light"]),
                "source_amplitude": _shape(payload["amplitudes"]["source"]),
                "lens_light_amplitude": _shape(payload["amplitudes"]["lens_light"]),
            },
            "daps_stage_tensor_shapes": None if daps_stage is None else {
                "source": _shape(daps_stage["samples"]["source"]),
                "convergence": _shape(daps_stage["samples"]["convergence"]),
                "lens_light": _shape(daps_stage["samples"]["lens_light"]),
                "source_amplitude": _shape(daps_stage["amplitudes"]["source"]),
                "lens_light_amplitude": _shape(daps_stage["amplitudes"]["lens_light"]),
            },
        },
    )
    return path


def _expected_checkpoint_config_hash(payload, current, legacy=None):
    version = payload.get("scientific_config_hash_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise FinalRunCheckpointCompatibilityError(
            f"Unsupported scientific config hash version: {version!r}")
    return legacy if version == 1 and legacy is not None else current


def load_final_run_checkpoint(
    *,
    result_root: Path,
    run_id: int,
    expected_sample_ids: Sequence[int] | torch.Tensor,
    expected_inference_seed: int,
    expected_scientific_config_sha256: str,
    expected_runtime_fingerprint: str,
    expected_sampling_mode: str,
    expected_inference_mode: str,
    device: torch.device,
    dtype: torch.dtype,
    require_daps_stage: bool = False,
    expected_legacy_scientific_config_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Load one final-run checkpoint after strict identity/provenance validation.

    ``require_daps_stage`` is an output/rematerialization requirement, not a
    scientific compatibility key.  Missing historical DAPS payloads are
    surfaced as a typed compatibility failure so same-root recovery policy can
    archive the old execution journal and recompute the logical run.
    """

    path = checkpoint_path(result_root, run_id)
    if not path.is_file():
        raise FileNotFoundError(f"Missing final-run checkpoint: {path}")
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise RuntimeError(f"Invalid final-run checkpoint payload: {path}")
    schema_version = int(payload.get("schema_version", -1))
    if schema_version not in _SUPPORTED_SCHEMA_VERSIONS:
        raise FinalRunCheckpointCompatibilityError(
            f"Unsupported final-run checkpoint schema {payload.get('schema_version')!r}; "
            f"supported={sorted(_SUPPORTED_SCHEMA_VERSIONS)}"
        )
    if payload.get("kind") != "final_run_endpoint":
        raise RuntimeError(f"Invalid final-run checkpoint kind in {path}")

    state_contract = int(payload.get("state_contract_version", 1))
    if state_contract != STATE_CONTRACT_VERSION:
        raise FinalRunCheckpointCompatibilityError(
            f"Unsupported final-run state contract {state_contract}; "
            f"expected {STATE_CONTRACT_VERSION}: {path}"
        )

    expected_ids = torch.as_tensor(
        expected_sample_ids, dtype=torch.int64
    ).detach().cpu().reshape(-1)
    saved_ids = torch.as_tensor(payload.get("sample_ids"), dtype=torch.int64).reshape(-1)
    checks = {
        "run_id": (int(payload.get("run_id", -1)), int(run_id)),
        "inference_seed": (int(payload.get("inference_seed", -1)), int(expected_inference_seed)),
        "scientific_config_sha256": (
            str(payload.get("scientific_config_sha256", "")),
            str(_expected_checkpoint_config_hash(payload, expected_scientific_config_sha256,
                                                 expected_legacy_scientific_config_sha256)),
        ),
        "runtime_fingerprint": (
            str(payload.get("runtime_fingerprint", "")),
            str(expected_runtime_fingerprint),
        ),
        "sampling_mode": (str(payload.get("sampling_mode", "")), str(expected_sampling_mode)),
        "inference_mode": (str(payload.get("inference_mode", "")), str(expected_inference_mode)),
    }
    mismatches = [
        f"{name}: saved={saved!r}, expected={expected!r}"
        for name, (saved, expected) in checks.items()
        if saved != expected
    ]
    if not torch.equal(saved_ids, expected_ids):
        mismatches.append(
            f"sample_ids: saved={saved_ids.tolist()}, expected={expected_ids.tolist()}"
        )
    if mismatches:
        raise FinalRunCheckpointCompatibilityError(
            f"Final-run checkpoint provenance mismatch for {path}:\n  - "
            + "\n  - ".join(mismatches)
        )

    samples = payload.get("samples")
    amplitudes = payload.get("amplitudes")
    likelihood_sources = payload.get("final_likelihood_source")
    if not isinstance(samples, Mapping) or not isinstance(amplitudes, Mapping):
        raise RuntimeError(f"Final-run checkpoint lacks samples/amplitudes mappings: {path}")
    if not isinstance(likelihood_sources, Mapping):
        raise RuntimeError(f"Final-run checkpoint lacks likelihood ownership: {path}")
    for key in ("source", "convergence"):
        if not torch.is_tensor(samples.get(key)):
            raise RuntimeError(f"Final-run checkpoint is missing samples.{key}: {path}")
    batch = int(expected_ids.numel())
    for key in ("source", "convergence", "lens_light"):
        value = samples.get(key)
        if value is not None and int(value.shape[0]) != batch:
            raise RuntimeError(
                f"Final-run checkpoint samples.{key} batch={int(value.shape[0])} != {batch}: {path}"
            )

    def move(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        return None if value is None else value.to(device=device, dtype=dtype).detach()

    daps_stage = payload.get("daps_stage") if schema_version >= 2 else None
    if require_daps_stage and not isinstance(daps_stage, Mapping):
        raise FinalRunCheckpointCompatibilityError(
            "Final-run checkpoint predates the DAPS-stage endpoint required for "
            f"full-output rematerialization: {path}"
        )
    daps_samples = daps_stage.get("samples") if isinstance(daps_stage, Mapping) else None
    daps_amplitudes = daps_stage.get("amplitudes") if isinstance(daps_stage, Mapping) else None
    daps_likelihood = daps_stage.get("likelihood_source") if isinstance(daps_stage, Mapping) else None
    if daps_samples is not None:
        if not isinstance(daps_amplitudes, Mapping) or not isinstance(daps_likelihood, Mapping):
            raise RuntimeError(f"Final-run checkpoint has malformed DAPS stage payload: {path}")
        for key in ("source", "convergence"):
            if not torch.is_tensor(daps_samples.get(key)):
                raise RuntimeError(f"Final-run checkpoint is missing daps_stage.samples.{key}: {path}")
        for key in ("source", "convergence", "lens_light"):
            value = daps_samples.get(key)
            if value is not None and int(value.shape[0]) != batch:
                raise RuntimeError(
                    f"Final-run checkpoint daps_stage.samples.{key} batch={int(value.shape[0])} != {batch}: {path}"
                )

    return {
        "source": move(samples.get("source")),
        "convergence": move(samples.get("convergence")),
        "lens_light": move(samples.get("lens_light")),
        "source_amplitude": move(amplitudes.get("source")),
        "lens_light_amplitude": move(amplitudes.get("lens_light")),
        "final_source_likelihood_source": str(likelihood_sources.get("source", "")),
        "final_lens_light_likelihood_source": str(likelihood_sources.get("lens_light", "")),
        "state_contract_version": state_contract,
        "daps_source": None if daps_samples is None else move(daps_samples.get("source")),
        "daps_convergence": None if daps_samples is None else move(daps_samples.get("convergence")),
        "daps_lens_light": None if daps_samples is None else move(daps_samples.get("lens_light")),
        "daps_source_amplitude": None if daps_amplitudes is None else move(daps_amplitudes.get("source")),
        "daps_lens_light_amplitude": None if daps_amplitudes is None else move(daps_amplitudes.get("lens_light")),
        "daps_source_likelihood_source": None if daps_likelihood is None else str(daps_likelihood.get("source", "")),
        "daps_lens_light_likelihood_source": None if daps_likelihood is None else str(daps_likelihood.get("lens_light", "")),
        "schema_version": schema_version,
        "producer_execution": dict(payload.get("producer_execution") or {}),
        "path": path,
    }
