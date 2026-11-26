"""Sample-chunk work planning for large independent mock datasets.

This module owns only orchestration metadata.  Each work unit keeps the complete
logical run set for one contiguous mock-sample chunk, so mock preprocessing is
materialized once and then reused by every inference repeat in that chunk.
Cross-node scheduling is intentionally delegated to Slurm (or another batch
scheduler); local GPUs run independent child processes and never require DDP or
NCCL communication.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


_MAX_NUMPY_SEED = 2**32 - 1


@dataclass(frozen=True)
class SampleChunkWorkUnit:
    """One contiguous physical-sample chunk executed on one GPU."""

    chunk_id: int
    start_idx: int
    count: int
    num_runs: int
    seed: int

    @property
    def stop_idx(self) -> int:
        return int(self.start_idx) + int(self.count)

    @property
    def name(self) -> str:
        return (
            f"chunk{int(self.chunk_id):04d}_"
            f"start{int(self.start_idx):06d}_n{int(self.count):06d}"
        )

    def metadata(self) -> Dict[str, int]:
        return {
            "chunk_id": int(self.chunk_id),
            "start_idx": int(self.start_idx),
            "stop_idx": int(self.stop_idx),
            "count": int(self.count),
            "num_runs": int(self.num_runs),
            "seed": int(self.seed),
        }


def derive_sample_chunk_seed(base_seed: int, start_idx: int) -> int:
    """Derive a stable per-chunk seed without mixing in inference run ID.

    A chunk is prepared once and all logical runs reuse that same physical mock
    realization.  Distinct chunks receive distinct startup/preprocessing RNG
    streams, avoiding repeated batch-position noise/amplitude patterns across a
    large dataset sweep.  This is deterministic for a fixed chunk partition;
    it does not claim chunk-boundary-independent bitwise equivalence.
    """

    base = int(base_seed)
    start = int(start_idx)
    if not (0 <= base <= _MAX_NUMPY_SEED):
        raise ValueError(
            f"base_seed must be in [0, {_MAX_NUMPY_SEED}], got {base_seed!r}"
        )
    if start < 0:
        raise ValueError(f"start_idx must be non-negative, got {start_idx!r}")
    payload = f"strong-lensing-sampling|sample-chunk|{base}|{start}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**32)


def build_sample_chunk_work_units(
    *,
    start_idx: int,
    total_images: int,
    samples_per_gpu: int,
    num_runs: int,
    base_seed: int,
) -> Tuple[SampleChunkWorkUnit, ...]:
    """Build contiguous chunks covering the requested global mock sample range."""

    start = int(start_idx)
    total = int(total_images)
    chunk = int(samples_per_gpu)
    runs = int(num_runs)
    if start < 0:
        raise ValueError(f"start_idx must be non-negative, got {start_idx!r}")
    if total < 1:
        raise ValueError(f"total_images must be positive, got {total_images!r}")
    if chunk < 1:
        raise ValueError(
            f"samples_per_gpu must be positive, got {samples_per_gpu!r}"
        )
    if runs < 1:
        raise ValueError(f"num_runs must be positive, got {num_runs!r}")

    units: List[SampleChunkWorkUnit] = []
    offset = 0
    chunk_id = 0
    while offset < total:
        count = min(chunk, total - offset)
        absolute_start = start + offset
        units.append(
            SampleChunkWorkUnit(
                chunk_id=chunk_id,
                start_idx=absolute_start,
                count=count,
                num_runs=runs,
                seed=derive_sample_chunk_seed(base_seed, absolute_start),
            )
        )
        chunk_id += 1
        offset += count
    return tuple(units)


def select_array_work_units(
    units: Sequence[SampleChunkWorkUnit],
    *,
    array_index: int,
    array_count: int,
) -> Tuple[SampleChunkWorkUnit, ...]:
    """Deterministically stride chunks across independent Slurm array jobs."""

    index = int(array_index)
    count = int(array_count)
    if count < 1:
        raise ValueError(f"array_count must be positive, got {array_count!r}")
    if index < 0 or index >= count:
        raise ValueError(
            f"array_index must be in [0,{count}), got {array_index!r}"
        )
    return tuple(unit for unit in units if int(unit.chunk_id) % count == index)


def validate_complete_array_partition(
    units: Sequence[SampleChunkWorkUnit],
    partitions: Iterable[Sequence[SampleChunkWorkUnit]],
) -> None:
    """Validate that a set of array-job partitions covers every chunk once."""

    expected = [int(unit.chunk_id) for unit in units]
    observed: List[int] = []
    for part in partitions:
        observed.extend(int(unit.chunk_id) for unit in part)
    if sorted(observed) != sorted(expected):
        raise ValueError(
            "array partitions must cover every chunk exactly once: "
            f"expected={sorted(expected)}, observed={sorted(observed)}"
        )
    if len(observed) != len(set(observed)):
        raise ValueError(f"array partitions contain duplicate chunk IDs: {observed}")


def build_sample_chunk_command(args, unit: SampleChunkWorkUnit) -> List[str]:
    parallel_runs = int(getattr(args, "parallel_run_workers", 0)) > 0
    command = [
        str(args.python),
        str(Path(args.entrypoint)),
        f"num_images={int(unit.count)}",
        f"batch_size={int(unit.count)}",
        f"num_runs={int(unit.num_runs)}",
        f"start_idx={int(unit.start_idx)}",
        f"seed={int(unit.seed)}",
        f"save_dir={str(args.chunk_root)}",
        f"name={unit.name}",
        "run_execution.mode=serial",
        f"run_execution.sample_chunk_child={str(not parallel_runs).lower()}",
        f"run_execution.parallel.enabled={str(parallel_runs).lower()}",
        f"run_output.mode={str(args.run_output_mode)}",
        "trajectory.record=false",
        "trajectory.save_video=false",
        "trajectory.save_raw=false",
        "show_eval=False",
        f"mock_measurement_selection.global_sample_count={int(args.start_idx) + int(args.total_images)}",
        *[str(value) for value in args.hydra_overrides],
    ]
    if str(args.execution_device) == "cpu":
        # Hiding CUDA makes the canonical runner choose a CPU runtime device,
        # but StrongLensingOperator_Multi historically defaults its own
        # constructor to ``device='cuda'`` when the Hydra operator mapping does
        # not contain a device field.  CPU materialization therefore must pin
        # the operator configuration as well; the separate mock operator, when
        # enabled, inherits this same task.operator mapping.
        command.append("++task.operator.device=cpu")
    return command
