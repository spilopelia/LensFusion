"""Logical-run to GPU-execution batch orchestration.

This module changes only execution scheduling.  Scientific sample/run semantics
remain explicit: ``batch_size`` is the number of distinct physical samples and
``num_runs`` is the number of independent logical inference realizations.
``flatten_into_batch`` materializes their Cartesian product as one execution
batch and restores the logical [run, sample, ...] layout afterwards.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist


_SERIAL = "serial"
_FLATTEN = "flatten_into_batch"
_SUPPORTED = {_SERIAL, _FLATTEN}
_PARALLEL_BACKEND = "torchrun"
_PARALLEL_SHARD_AXIS = "runs_first"


@dataclass(frozen=True)
class ParallelRunContext:
    """One-process-per-GPU logical-run sharding context.

    Phase 1 deliberately shards only complete logical runs.  The physical
    sample batch remains intact on every worker, which preserves ranked replay
    placement, cross-batch constraints, and the DAPS -> PnPDM handoff.  Sample
    sharding is intentionally a separate future execution mode because it must
    happen only after the full physical batch has been materialized.
    """

    enabled: bool
    backend: str
    shard_axis: str
    rank: int
    local_rank: int
    world_size: int
    global_num_runs: int
    run_ids: Tuple[int, ...]
    cleanup_shards: bool = False

    @property
    def is_primary(self) -> bool:
        return self.rank == 0

    @property
    def worker_name(self) -> str:
        return f"rank{self.rank:04d}"

    def worker_root(self, canonical_root: Path) -> Path:
        if not self.enabled:
            return Path(canonical_root)
        return Path(canonical_root) / "execution_shards" / self.worker_name

    def metadata(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "backend": self.backend,
            "shard_axis": self.shard_axis,
            "rank": int(self.rank),
            "local_rank": int(self.local_rank),
            "world_size": int(self.world_size),
            "global_num_runs": int(self.global_num_runs),
            "run_ids": [int(x) for x in self.run_ids],
            "cleanup_shards": bool(self.cleanup_shards),
            "sample_sharding_supported": False,
        }


@dataclass(frozen=True)
class RunExecutionPlan:
    mode: str
    logical_num_runs: int
    logical_batch_size: int
    logical_run_ids: Tuple[int, ...] = ()

    def __post_init__(self):
        if not self.logical_run_ids:
            object.__setattr__(self, "logical_run_ids", tuple(range(self.logical_num_runs)))
        if len(self.logical_run_ids) != int(self.logical_num_runs):
            raise ValueError(
                "logical_run_ids length must match logical_num_runs: "
                f"{len(self.logical_run_ids)} != {self.logical_num_runs}"
            )

    @property
    def flattened(self) -> bool:
        return self.mode == _FLATTEN

    @property
    def execution_batch_size(self) -> int:
        if self.flattened:
            return self.logical_num_runs * self.logical_batch_size
        return self.logical_batch_size

    def identities(self) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """Return flat-index -> (logical run, logical sample) vectors."""
        if self.flattened:
            run_ids = tuple(
                run_id
                for run_id in self.logical_run_ids
                for _ in range(self.logical_batch_size)
            )
            sample_ids = tuple(
                sample_id
                for _ in range(self.logical_num_runs)
                for sample_id in range(self.logical_batch_size)
            )
        else:
            run_id = int(self.logical_run_ids[0]) if self.logical_run_ids else 0
            run_ids = tuple(run_id for _ in range(self.logical_batch_size))
            sample_ids = tuple(range(self.logical_batch_size))
        return run_ids, sample_ids

    def metadata(self) -> dict:
        return {
            "mode": self.mode,
            "logical_num_runs": self.logical_num_runs,
            "logical_run_ids": [int(x) for x in self.logical_run_ids],
            "logical_batch_size": self.logical_batch_size,
            "execution_batch_size": self.execution_batch_size,
            "serial_flatten_bitwise_equivalence_expected": False,
        }


def _cfg_get(config: Any, name: str, default=None):
    if config is None:
        return default
    try:
        return config.get(name, default)
    except AttributeError:
        return getattr(config, name, default)




@dataclass(frozen=True)
class StageBatchSizes:
    daps: int
    pnpdm: int

    def metadata(self) -> dict:
        return {"daps": int(self.daps), "pnpdm": int(self.pnpdm)}


def resolve_stage_batch_sizes(config: Any, *, logical_batch_size: int) -> StageBatchSizes:
    """Resolve stage-local execution micro-batches without changing logical identity.

    ``None`` preserves the full logical batch. Explicit values must be in
    ``[1, logical_batch_size]`` so recorded producer execution metadata always
    describes the batch size that can actually be executed. The value remains
    execution provenance and is deliberately non-scientific.
    """

    logical = int(logical_batch_size)
    if logical < 1:
        raise ValueError(f"logical_batch_size must be positive, got {logical_batch_size!r}")
    stage_cfg = _cfg_get(config, "stage_batch_size", None)

    def resolve(name: str) -> int:
        raw = _cfg_get(stage_cfg, name, None)
        if raw in (None, "", "null", "None"):
            return logical
        value = int(raw)
        if value < 1:
            raise ValueError(f"run_execution.stage_batch_size.{name} must be >= 1 when set")
        if value > logical:
            raise ValueError(
                f"run_execution.stage_batch_size.{name}={value} exceeds "
                f"logical_batch_size={logical}; use null for the full logical batch"
            )
        return value

    return StageBatchSizes(daps=resolve("daps"), pnpdm=resolve("pnpdm"))


def _partition_contiguous_run_ids(num_runs: int, world_size: int, rank: int) -> Tuple[int, ...]:
    runs = int(num_runs)
    workers = int(world_size)
    worker = int(rank)
    if runs < 1:
        raise ValueError(f"num_runs must be positive, got {num_runs!r}")
    if workers < 1:
        raise ValueError(f"world_size must be positive, got {world_size!r}")
    if not (0 <= worker < workers):
        raise ValueError(f"rank must be in [0,{workers}), got {rank!r}")
    if workers > runs:
        raise ValueError(
            "run-sharded multi-GPU execution requires world_size <= num_runs; "
            f"got world_size={workers}, num_runs={runs}. Sample-axis sharding "
            "is intentionally not part of phase 1."
        )
    base, extra = divmod(runs, workers)
    start = worker * base + min(worker, extra)
    count = base + (1 if worker < extra else 0)
    return tuple(range(start, start + count))


def resolve_parallel_run_context(config: Any, *, num_runs: int) -> ParallelRunContext:
    parallel = _cfg_get(config, "parallel", None)
    enabled = bool(_cfg_get(parallel, "enabled", False))
    runs = int(num_runs)
    if not enabled:
        return ParallelRunContext(
            enabled=False,
            backend=_PARALLEL_BACKEND,
            shard_axis=_PARALLEL_SHARD_AXIS,
            rank=0,
            local_rank=0,
            world_size=1,
            global_num_runs=runs,
            run_ids=tuple(range(runs)),
            cleanup_shards=bool(_cfg_get(parallel, "cleanup_shards", False)),
        )

    backend = str(_cfg_get(parallel, "backend", _PARALLEL_BACKEND)).strip().lower()
    if backend != _PARALLEL_BACKEND:
        raise ValueError(
            f"run_execution.parallel.backend must be {_PARALLEL_BACKEND!r}, got {backend!r}"
        )
    shard_axis = str(_cfg_get(parallel, "shard_axis", _PARALLEL_SHARD_AXIS)).strip().lower()
    if shard_axis != _PARALLEL_SHARD_AXIS:
        raise ValueError(
            "Phase-1 multi-GPU execution supports only shard_axis='runs_first'; "
            f"got {shard_axis!r}."
        )

    world_size = int(os.environ.get("WORLD_SIZE", _cfg_get(parallel, "world_size", 1)))
    rank = int(os.environ.get("RANK", _cfg_get(parallel, "rank", 0)))
    local_rank = int(os.environ.get("LOCAL_RANK", _cfg_get(parallel, "local_rank", rank)))
    if world_size > 1 and "RANK" not in os.environ:
        raise ValueError(
            "Multi-GPU run sharding with world_size>1 must be launched with torchrun "
            "so RANK/LOCAL_RANK/WORLD_SIZE and rendezvous environment variables are defined."
        )
    run_ids = _partition_contiguous_run_ids(runs, world_size, rank)
    return ParallelRunContext(
        enabled=True,
        backend=backend,
        shard_axis=shard_axis,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        global_num_runs=runs,
        run_ids=run_ids,
        cleanup_shards=bool(_cfg_get(parallel, "cleanup_shards", False)),
    )


def initialize_parallel_process_group(context: ParallelRunContext) -> None:
    if not context.enabled or context.world_size <= 1 or dist.is_initialized():
        return
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(
        backend=backend,
        init_method="env://",
        rank=context.rank,
        world_size=context.world_size,
    )


def parallel_barrier(context: ParallelRunContext) -> None:
    if context.enabled and context.world_size > 1:
        if not dist.is_initialized():
            raise RuntimeError("parallel process group is not initialized")
        dist.barrier()


def finalize_parallel_process_group(context: ParallelRunContext) -> None:
    if context.enabled and dist.is_initialized():
        dist.destroy_process_group()


def resolve_run_execution_plan(
    config: Any,
    *,
    num_runs: int,
    batch_size: int,
    run_ids: Optional[Sequence[int]] = None,
) -> RunExecutionPlan:
    mode = str(_cfg_get(config, "mode", _SERIAL)).strip().lower()
    if mode not in _SUPPORTED:
        raise ValueError(
            "run_execution.mode must be one of %s, got %r"
            % (sorted(_SUPPORTED), mode)
        )
    global_runs = int(num_runs)
    batch = int(batch_size)
    if global_runs < 1:
        raise ValueError(f"num_runs must be positive, got {num_runs!r}")
    if batch < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size!r}")
    selected_run_ids = (
        tuple(range(global_runs))
        if run_ids is None
        else tuple(int(x) for x in run_ids)
    )
    if not selected_run_ids:
        raise ValueError("run_ids must contain at least one logical run")
    if len(set(selected_run_ids)) != len(selected_run_ids):
        raise ValueError(f"run_ids must be unique, got {selected_run_ids}")
    if min(selected_run_ids) < 0 or max(selected_run_ids) >= global_runs:
        raise ValueError(
            f"run_ids must be within [0,{global_runs}), got {selected_run_ids}"
        )
    return RunExecutionPlan(
        mode=mode,
        logical_num_runs=len(selected_run_ids),
        logical_batch_size=batch,
        logical_run_ids=selected_run_ids,
    )


_SHARD_TENSOR_FIELDS = (
    "source",
    "convergence",
    "lens_light",
    "source_amplitude",
    "lens_light_amplitude",
    "daps_source",
    "daps_convergence",
    "daps_lens_light",
    "daps_source_amplitude",
    "daps_lens_light_amplitude",
)


def save_parallel_run_shard(
    path: Path,
    *,
    run_ids: Sequence[int],
    tensors: Mapping[str, Optional[torch.Tensor]],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = tuple(int(x) for x in run_ids)
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "run_ids": list(ids),
        "metadata": dict(metadata or {}),
    }
    for field in _SHARD_TENSOR_FIELDS:
        value = tensors.get(field, None)
        if value is not None:
            if not torch.is_tensor(value):
                raise TypeError(f"parallel shard field {field!r} must be a tensor or None")
            if int(value.shape[0]) != len(ids):
                raise ValueError(
                    f"parallel shard field {field!r} has R={int(value.shape[0])}; "
                    f"expected {len(ids)} for run_ids={ids}"
                )
            payload[field] = value.detach().cpu()
        else:
            payload[field] = None
    torch.save(payload, path)
    return path


def merge_parallel_run_shards(
    shard_paths: Sequence[Path],
    *,
    global_num_runs: int,
) -> Dict[str, Optional[torch.Tensor]]:
    runs = int(global_num_runs)
    by_run: Dict[int, Dict[str, Optional[torch.Tensor]]] = {}
    for path in shard_paths:
        payload = torch.load(Path(path), map_location="cpu")
        ids = tuple(int(x) for x in payload.get("run_ids", ()))
        for local_index, run_id in enumerate(ids):
            if run_id in by_run:
                raise ValueError(f"duplicate logical run {run_id} across parallel shards")
            row: Dict[str, Optional[torch.Tensor]] = {}
            for field in _SHARD_TENSOR_FIELDS:
                value = payload.get(field, None)
                row[field] = None if value is None else value[local_index]
            by_run[run_id] = row
    expected = set(range(runs))
    if set(by_run) != expected:
        missing = sorted(expected - set(by_run))
        extra = sorted(set(by_run) - expected)
        raise ValueError(f"parallel run shards do not cover global runs; missing={missing}, extra={extra}")

    merged: Dict[str, Optional[torch.Tensor]] = {}
    for field in _SHARD_TENSOR_FIELDS:
        values = [by_run[r][field] for r in range(runs)]
        present = [value is not None for value in values]
        if any(present) and not all(present):
            raise ValueError(f"parallel shard field {field!r} is present for only some runs")
        merged[field] = None if not any(present) else torch.stack(values, dim=0)
    return merged


def merge_parallel_worker_artifacts(
    canonical_root: Path,
    *,
    world_size: int,
    cleanup_shards: bool = False,
) -> None:
    """Merge non-conflicting worker-local diagnostics into the canonical root."""
    canonical_root = Path(canonical_root)
    shard_root = canonical_root / "execution_shards"
    worker_roots = []
    for rank in range(int(world_size)):
        worker_root = shard_root / f"rank{rank:04d}"
        if not worker_root.is_dir():
            raise FileNotFoundError(f"missing parallel worker directory: {worker_root}")
        worker_roots.append(worker_root)
        for source in worker_root.rglob("*"):
            if source.is_dir() or source.name == "run_shard.pt":
                continue
            if source.relative_to(worker_root).as_posix() in {
                "postprocess_failures.jsonl",
                "diagnostics/manifest.json",
            }:
                continue
            rel = source.relative_to(worker_root)
            destination = canonical_root / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                continue
            shutil.copy2(source, destination)

    failure_lines = []
    for worker_root in worker_roots:
        failure_path = worker_root / "postprocess_failures.jsonl"
        if failure_path.is_file():
            failure_lines.extend(
                line for line in failure_path.read_text(encoding="utf-8").splitlines() if line.strip()
            )
    if failure_lines:
        (canonical_root / "postprocess_failures.jsonl").write_text(
            "\n".join(failure_lines) + "\n",
            encoding="utf-8",
        )

    diagnostic_manifests = []
    for worker_root in worker_roots:
        manifest_path = worker_root / "diagnostics" / "manifest.json"
        if manifest_path.is_file():
            diagnostic_manifests.append(json.loads(manifest_path.read_text(encoding="utf-8")))
    if diagnostic_manifests:
        merged_manifest = dict(diagnostic_manifests[0])
        for list_key in ("artifacts", "regularizers"):
            merged_items = []
            seen = set()
            for manifest in diagnostic_manifests:
                for item in manifest.get(list_key, []):
                    identity = json.dumps(item, sort_keys=True, default=str)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    merged_items.append(item)
            merged_manifest[list_key] = merged_items
        manifest_path = canonical_root / "diagnostics" / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(merged_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if cleanup_shards:
        shutil.rmtree(shard_root)


def repeat_batch_tensor(value: Optional[torch.Tensor], *, num_runs: int, logical_batch_size: int):
    """Repeat a BCHW/B... scientific batch run-major without changing values."""
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError(f"repeat_batch_tensor expects torch.Tensor or None, got {type(value).__name__}")
    if value.ndim < 1:
        raise ValueError("repeat_batch_tensor requires a leading batch dimension")
    batch = int(value.shape[0])
    logical = int(logical_batch_size)
    if batch == 1 and logical > 1:
        value = value.expand(logical, *value.shape[1:])
        batch = logical
    if batch != logical:
        raise ValueError(
            f"Cannot repeat batch with B={batch}; expected logical batch size {logical}"
        )
    return value.repeat(int(num_runs), *([1] * (value.ndim - 1)))


def repeat_nested_batch(value: Any, *, num_runs: int, logical_batch_size: int):
    """Repeat tensor leaves in nested conditioning dictionaries/lists."""
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.ndim >= 1 and int(value.shape[0]) in {1, int(logical_batch_size)}:
            return repeat_batch_tensor(
                value,
                num_runs=num_runs,
                logical_batch_size=logical_batch_size,
            )
        return value
    if isinstance(value, Mapping):
        return {
            key: repeat_nested_batch(item, num_runs=num_runs, logical_batch_size=logical_batch_size)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return tuple(
            repeat_nested_batch(item, num_runs=num_runs, logical_batch_size=logical_batch_size)
            for item in value
        )
    if isinstance(value, list):
        return [
            repeat_nested_batch(item, num_runs=num_runs, logical_batch_size=logical_batch_size)
            for item in value
        ]
    return value


def concatenate_run_starts(run_starts: Sequence[Mapping[str, torch.Tensor]]) -> dict:
    if not run_starts:
        raise ValueError("run_starts must contain at least one logical run")
    reference_keys = tuple(run_starts[0].keys())
    if not reference_keys:
        raise ValueError("run start mappings must not be empty")
    for run_index, start in enumerate(run_starts):
        if tuple(start.keys()) != reference_keys:
            raise ValueError(
                f"run start {run_index} keys {tuple(start.keys())} do not match {reference_keys}"
            )
    return {
        key: torch.cat([start[key] for start in run_starts], dim=0)
        for key in reference_keys
    }


def split_flat_runs(value: Optional[torch.Tensor], *, num_runs: int, logical_batch_size: int):
    if value is None:
        return [None] * int(num_runs)
    if not torch.is_tensor(value):
        raise TypeError(f"split_flat_runs expects torch.Tensor or None, got {type(value).__name__}")
    runs = int(num_runs)
    batch = int(logical_batch_size)
    expected = runs * batch
    if int(value.shape[0]) != expected:
        raise ValueError(
            f"Flattened tensor has B={int(value.shape[0])}; expected {runs}x{batch}={expected}"
        )
    return [value[r * batch : (r + 1) * batch] for r in range(runs)]


_OPERATOR_BATCH_ATTRIBUTES = (
    "noise_err",
    "valid_pixel_mask",
    "detector_noise_err",
    "detector_valid_pixel_mask",
    "model_variance_exposure_time",
    "model_variance_noise_correlation_factor",
    "model_variance_fixed_variance",
    "gradient_mask",
    "source_gradient_mask",
    "convergence_gradient_mask",
    "lens_light_gradient_mask",
    "_resolved_observation_center_yx",
)


@contextmanager
def repeated_operator_batch_context(operator, *, num_runs: int, logical_batch_size: int):
    """Temporarily repeat operator-owned batch tensors for flattened execution.

    Only a fixed allowlist of measurement/gradient-context attributes is
    touched.  Geometry, scientific latents, masks generated inside the operator,
    and sampler state are deliberately not transformed here.
    """
    saved = {}
    for name in _OPERATOR_BATCH_ATTRIBUTES:
        if not hasattr(operator, name):
            continue
        value = getattr(operator, name)
        saved[name] = value
        if isinstance(value, tuple) and len(value) == 2:
            repeated = []
            can_repeat = True
            for item in value:
                if not torch.is_tensor(item) or item.ndim < 1:
                    can_repeat = False
                    break
                if int(item.shape[0]) not in {1, int(logical_batch_size)}:
                    can_repeat = False
                    break
                repeated.append(
                    repeat_batch_tensor(
                        item,
                        num_runs=num_runs,
                        logical_batch_size=logical_batch_size,
                    )
                )
            if can_repeat:
                setattr(operator, name, tuple(repeated))
            continue
        if torch.is_tensor(value) and value.ndim >= 1:
            first = int(value.shape[0])
            if first in {1, int(logical_batch_size)}:
                setattr(
                    operator,
                    name,
                    repeat_batch_tensor(
                        value,
                        num_runs=num_runs,
                        logical_batch_size=logical_batch_size,
                    ),
                )
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(operator, name, value)


def validate_flattened_run_execution_contract(
    *,
    total_samples: int,
    logical_batch_size: int,
    daps_load_root,
    daps_handoff_include_trajectory: bool,
    trajectory_save_raw: bool,
    amplitude_init_sweeps: Any,
):
    """Fail explicitly for run-dependent features not vectorized by this patch."""
    if int(total_samples) != int(logical_batch_size):
        raise ValueError(
            "run_execution.mode='flatten_into_batch' currently requires the logical "
            "batch_size to equal the materialized sample count; got "
            f"batch_size={logical_batch_size}, samples={total_samples}."
        )
    if daps_load_root is not None:
        raise ValueError(
            "run_execution.mode='flatten_into_batch' does not support daps_handoff.load_root; "
            "loaded handoffs retain serial run-specific RNG ownership."
        )
    if bool(daps_handoff_include_trajectory):
        raise ValueError(
            "run_execution.mode='flatten_into_batch' does not support "
            "daps_handoff.include_trajectory=true."
        )
    if bool(trajectory_save_raw):
        raise ValueError(
            "run_execution.mode='flatten_into_batch' does not currently support "
            "trajectory.save_raw=true; static/video trajectory diagnostics remain supported."
        )
    if amplitude_init_sweeps is not None:
        for name in ("source", "lens_light"):
            cfg = _cfg_get(amplitude_init_sweeps, name, None)
            if cfg is not None and bool(_cfg_get(cfg, "enabled", False)):
                raise ValueError(
                    "run_execution.mode='flatten_into_batch' does not support run-dependent "
                    f"amplitude_init_sweeps.{name}.enabled=true."
                )
