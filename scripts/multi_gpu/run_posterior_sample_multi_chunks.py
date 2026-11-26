#!/usr/bin/env python3
"""Run large independent mock datasets as one complete-run-set chunk per GPU.

This launcher deliberately avoids torch.distributed.  Each local GPU receives an
independent ``posterior_sample_multi.py`` child process for one contiguous mock
sample chunk, and that child executes *all* requested logical runs serially on
that GPU.  Slurm arrays may distribute chunks across nodes without any NCCL/DDP
rendezvous.

Example (5000 mocks, 3 repeats, 250 samples/GPU, up to eight Slurm jobs):

    #SBATCH --array=0-7
    #SBATCH --gres=gpu:2

    python scripts/multi_gpu/run_posterior_sample_multi_chunks.py \
      --total-images 5000 \
      --samples-per-gpu 250 \
      --num-runs 3 \
      --array-count 8 \
      --chunk-root results/mock5000_chunks \
      -- \
      data=<mock-config> task=<task-config> task.sampling_mode=Both ...

If ``--array-index`` is omitted, ``SLURM_ARRAY_TASK_ID`` is used when present.
If ``--array-count`` is omitted, ``SLURM_ARRAY_TASK_COUNT`` is used when
present, otherwise one scheduler job owns the complete chunk plan.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.sample_chunk_execution import (  # noqa: E402
    SampleChunkWorkUnit,
    build_sample_chunk_work_units,
    build_sample_chunk_command,
    select_array_work_units,
)
from utils.mock_campaign import validate_materialized_bundle  # noqa: E402
from utils.mge_cache_generation import cache_lock  # noqa: E402


_OWNED_HYDRA_PREFIXES = (
    "num_images=",
    "batch_size=",
    "num_runs=",
    "start_idx=",
    "seed=",
    "save_dir=",
    "name=",
    "run_execution.mode=",
    "run_execution.sample_chunk_child=",
    "run_execution.parallel.",
    "run_output.mode=",
    "trajectory.record=",
    "trajectory.save_video=",
    "trajectory.save_raw=",
    "show_eval=",
    "mock_measurement_selection.global_sample_count=",
)


def _parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(
        description=(
            "Schedule contiguous ordinary-mock sample chunks over the GPUs visible "
            "inside one Slurm job. Each chunk keeps all logical runs together."
        )
    )
    parser.add_argument("--total-images", type=int, required=True)
    parser.add_argument("--samples-per-gpu", type=int, required=True)
    parser.add_argument("--num-runs", type=int, required=True)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--chunk-root", type=Path, required=True)
    parser.add_argument("--array-index", type=int, default=None)
    parser.add_argument("--array-count", type=int, default=None)
    parser.add_argument("--max-local-workers", type=int, default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--entrypoint", type=Path, default=REPO_ROOT / "posterior_sample_multi.py")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--run-output-mode",
        choices=("bundle_only", "mge_materialize"),
        default="bundle_only",
        help="Child run-output mode. mge_materialize saves MGE fit inputs and stops before diffusion/sampling.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--execution-device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help=(
            "Worker device policy. auto/cuda preserve the historical visible-GPU scheduler; "
            "cpu runs the same canonical child path with CUDA hidden and is intended for "
            "mge_materialize precompute only."
        ),
    )
    parser.add_argument(
        "hydra_overrides",
        nargs=argparse.REMAINDER,
        help="Hydra overrides after '--'. Launcher-owned execution keys are rejected.",
    )
    args = parser.parse_args(argv)
    if args.hydra_overrides and args.hydra_overrides[0] == "--":
        args.hydra_overrides = args.hydra_overrides[1:]
    return args


def _resolve_array_identity(args) -> Tuple[int, int]:
    env_index = os.environ.get("SLURM_ARRAY_TASK_ID")
    env_count = os.environ.get("SLURM_ARRAY_TASK_COUNT")
    index = int(args.array_index) if args.array_index is not None else int(env_index or 0)
    count = int(args.array_count) if args.array_count is not None else int(env_count or 1)
    if count < 1:
        raise ValueError(f"array_count must be positive, got {count}")
    if index < 0 or index >= count:
        raise ValueError(f"array_index must be in [0,{count}), got {index}")
    return index, count


def _visible_gpu_tokens() -> Tuple[str, ...]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() != "":
        tokens = tuple(token.strip() for token in visible.split(",") if token.strip())
        if tokens:
            return tokens
    try:
        import torch

        count = int(torch.cuda.device_count())
    except Exception as exc:  # pragma: no cover - environment-specific import failure
        raise RuntimeError("Unable to determine visible CUDA devices") from exc
    return tuple(str(index) for index in range(count))


def _worker_tokens(execution_device: str) -> Tuple[str, ...]:
    mode = str(execution_device).strip().lower()
    if mode == "cpu":
        return ("cpu",)
    tokens = _visible_gpu_tokens()
    if mode == "cuda" and not tokens:
        raise RuntimeError("--execution-device=cuda requires at least one visible CUDA device")
    if mode == "auto" and not tokens:
        raise RuntimeError(
            "No CUDA devices are visible. Use --execution-device=cpu only for the maintained "
            "ordinary-mock materialization path."
        )
    return tokens


def _validate_hydra_overrides(overrides: Sequence[str]) -> None:
    for item in overrides:
        text = str(item).lstrip("+")
        if any(text.startswith(prefix) for prefix in _OWNED_HYDRA_PREFIXES):
            raise ValueError(
                "The chunk launcher owns num_images/batch_size/num_runs/start_idx/seed/"
                "save_dir/name/run_execution/run_output and trajectory-policy keys; remove conflicting override "
                f"{item!r}."
            )


def _atomic_write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _new_attempt_id() -> str:
    """Return the compact per-process attempt leaf used under launcher history."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_p{os.getpid()}"


def _launcher_root(chunk_root: Path) -> Path:
    return Path(chunk_root) / "_launcher"


def _job_directory_name() -> str:
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    return f"job_{job_id}" if job_id else "local"


def _attempt_id(args) -> str:
    value = getattr(args, "attempt_id", None)
    if value is None:
        value = _new_attempt_id()
        setattr(args, "attempt_id", value)
    return str(value)


def _attempt_root(chunk_root: Path, *, array_index: int, attempt_id: str) -> Path:
    return (
        _launcher_root(chunk_root)
        / "attempts"
        / _job_directory_name()
        / f"array_{int(array_index):04d}"
        / str(attempt_id)
    )


def _latest_array_status_path(chunk_root: Path, array_index: int) -> Path:
    return _launcher_root(chunk_root) / "latest" / "arrays" / f"array_{int(array_index):04d}.json"


def _latest_chunk_status_path(chunk_root: Path, chunk_id: int) -> Path:
    return _launcher_root(chunk_root) / "latest" / "chunks" / f"chunk_{int(chunk_id):04d}.json"


def _write_attempt_and_latest_json(
    *,
    attempt_path: Path,
    latest_path: Path,
    payload: Dict,
) -> None:
    """Persist immutable attempt history plus a replaceable latest-status view."""
    if attempt_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite launcher attempt provenance: {attempt_path}"
        )
    _atomic_write_json(attempt_path, payload)
    _atomic_write_json(latest_path, payload)

def _plan_payload(args, all_units: Sequence[SampleChunkWorkUnit]) -> Dict:
    return {
        "schema_version": 1,
        "execution_kind": "ordinary_mock_sample_chunks",
        "entrypoint": str(Path(args.entrypoint)),
        "global_start_idx": int(args.start_idx),
        "total_images": int(args.total_images),
        "samples_per_gpu": int(args.samples_per_gpu),
        "num_runs": int(args.num_runs),
        "base_seed": int(args.base_seed),
        "run_output_mode": str(args.run_output_mode),
        "chunk_count": len(all_units),
        "chunks": [unit.metadata() for unit in all_units],
        "notes": {
            "all_runs_kept_with_each_chunk": True,
            "distributed_process_group_used": False,
            "cross_node_coordination": "slurm_array_only",
            "bitwise_equivalence_across_different_chunk_boundaries": False,
        },
    }


def _validate_existing_plan(existing: Dict, expected: Dict) -> None:
    immutable_fields = (
        "schema_version",
        "execution_kind",
        "global_start_idx",
        "total_images",
        "samples_per_gpu",
        "num_runs",
        "base_seed",
        "run_output_mode",
        "chunk_count",
        "chunks",
    )
    mismatches = []
    for key in immutable_fields:
        if existing.get(key) != expected.get(key):
            mismatches.append(
                f"{key}: existing={existing.get(key)!r}, requested={expected.get(key)!r}"
            )
    if mismatches:
        raise RuntimeError(
            "Refusing to resume with a different logical campaign partition. "
            "Keep samples_per_gpu/sample ranges/run identity unchanged and change only "
            "child execution micro-batching.\n  - " + "\n  - ".join(mismatches)
        )


def _prepare_chunk_plan(args, all_units: Sequence[SampleChunkWorkUnit]) -> Dict:
    plan_path = Path(args.chunk_root) / "chunk_plan.json"
    expected = _plan_payload(args, all_units)
    # Array tasks own disjoint chunks, but share this one immutable plan. Keep
    # only plan creation/validation serialized, not the chunk subprocesses.
    with cache_lock(plan_path.parent / ".chunk_plan.lock", exclusive=True, blocking=True):
        if plan_path.is_file():
            existing = json.loads(plan_path.read_text(encoding="utf-8"))
            _validate_existing_plan(existing, expected)
            return existing
        if args.resume:
            raise FileNotFoundError(
                f"--resume requires an existing immutable campaign plan: {plan_path}"
            )
        _atomic_write_json(plan_path, expected)
        return expected


def _completion_path(chunk_root: Path, unit: SampleChunkWorkUnit) -> Path:
    """Return the canonical latest launcher status for one logical chunk."""
    return _latest_chunk_status_path(chunk_root, int(unit.chunk_id))


def _legacy_completion_path(chunk_root: Path, unit: SampleChunkWorkUnit) -> Path:
    return Path(chunk_root) / unit.name / "chunk_execution.json"


def _read_completion_payload(chunk_root: Path, unit: SampleChunkWorkUnit):
    for path in (_completion_path(chunk_root, unit), _legacy_completion_path(chunk_root, unit)):
        if not path.is_file():
            continue
        try:
            return path, json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return path, {}
    return None, {}


def _expected_output_paths(args, unit: SampleChunkWorkUnit) -> Tuple[Path, ...]:
    result_root = Path(args.chunk_root) / unit.name
    if str(args.run_output_mode) == "bundle_only":
        block_tag = f"start{int(unit.start_idx):06d}_n{int(unit.count):06d}"
        bundle_dir = result_root / "bundle"
        return (
            bundle_dir / f"bundle_{block_tag}.pth",
            bundle_dir / f"bundle_{block_tag}_meta.json",
        )
    if str(args.run_output_mode) == "mge_materialize":
        return (result_root / "mge_fit_inputs.pt",)
    raise ValueError(f"Unsupported run_output_mode={args.run_output_mode!r}")



def _run_one_unit(
    *,
    args,
    unit: SampleChunkWorkUnit,
    gpu_token: str,
    array_index: int,
) -> Dict:
    completion = _completion_path(args.chunk_root, unit)
    completion_source, prior = _read_completion_payload(args.chunk_root, unit)
    if args.resume:
        # A finalize-only campaign must never spawn a child that could start a
        # missing logical run. Incomplete chunks remain available to ordinary
        # checkpoint resume; complete chunks are checked again by the child
        # against strict scientific/runtime checkpoint fingerprints.
        finalize_only = "run_output.checkpoint.finalize_only=true" in args.hydra_overrides
        if finalize_only:
            from utils.inference_run_checkpoint import checkpoint_exists

            result_root = Path(args.chunk_root) / unit.name
            missing = [r for r in range(int(unit.num_runs)) if not checkpoint_exists(result_root, r)]
            if missing:
                print(
                    f"[chunk-recovery] chunk={unit.chunk_id} incomplete final checkpoints; "
                    f"missing_run_ids={missing}; skipping without sampling",
                    flush=True,
                )
                return {
                    "chunk_id": int(unit.chunk_id),
                    "status": "skipped_incomplete_sampling",
                    "missing_run_ids": missing,
                    "gpu_token": str(gpu_token),
                    "result_root": str(result_root),
                }
        expected_outputs = _expected_output_paths(args, unit)
        if str(args.run_output_mode) == "mge_materialize":
            bundle = expected_outputs[0]
            if bundle.is_file():
                try:
                    validate_materialized_bundle(
                        bundle,
                        expected_start=int(unit.start_idx),
                        expected_count=int(unit.count),
                    )
                except Exception as exc:
                    print(
                        "[chunk-resume] materialized output exists but is invalid; "
                        f"rerunning chunk={unit.chunk_id} error={exc}",
                        flush=True,
                    )
                else:
                    status = (
                        "skipped_complete"
                        if completion_source is not None and prior.get("status") == "complete"
                        else "skipped_valid_materialized_output"
                    )
                    return {
                        "chunk_id": int(unit.chunk_id),
                        "status": status,
                        "gpu_token": str(gpu_token),
                        "result_root": str(Path(args.chunk_root) / unit.name),
                    }
        elif completion_source is not None and prior.get("status") == "complete":
            missing_outputs = [path for path in expected_outputs if not path.is_file()]
            if not missing_outputs:
                return {
                    "chunk_id": int(unit.chunk_id),
                    "status": "skipped_complete",
                    "gpu_token": str(gpu_token),
                    "result_root": str(Path(args.chunk_root) / unit.name),
                }
            print(
                "[chunk-resume] complete marker exists but canonical output is missing; "
                f"rerunning chunk={unit.chunk_id} missing={[str(path) for path in missing_outputs]}",
                flush=True,
            )

    command = build_sample_chunk_command(args, unit)
    attempt_id = _attempt_id(args)
    attempt_root = _attempt_root(
        args.chunk_root, array_index=int(array_index), attempt_id=attempt_id
    )
    chunk_attempt_dir = attempt_root / "chunks" / f"chunk_{int(unit.chunk_id):04d}"
    chunk_attempt_dir.mkdir(parents=True, exist_ok=True)
    log_path = chunk_attempt_dir / "stdout.log"
    env = os.environ.copy()
    if str(gpu_token) == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_token)
    env.pop("RANK", None)
    env.pop("LOCAL_RANK", None)
    env.pop("WORLD_SIZE", None)
    env.pop("MASTER_ADDR", None)
    env.pop("MASTER_PORT", None)

    started = time.time()
    print(
        f"[chunk-launch] worker={gpu_token} chunk={unit.chunk_id} "
        f"samples=[{unit.start_idx},{unit.stop_idx}) runs={unit.num_runs} "
        f"seed={unit.seed}",
        flush=True,
    )
    if args.dry_run:
        return {
            "chunk_id": int(unit.chunk_id),
            "status": "dry_run",
            "gpu_token": str(gpu_token),
            "command": command,
        }

    with open(log_path, "w", encoding="utf-8") as log_handle:
        log_handle.write("COMMAND: " + shlex.join(command) + "\n")
        log_handle.flush()
        proc = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=False,
        )

    payload = {
        "schema_version": 1,
        "status": "complete" if proc.returncode == 0 else "failed",
        "returncode": int(proc.returncode),
        "gpu_token": str(gpu_token),
        "array_index": int(array_index),
        "attempt_id": str(attempt_id),
        "elapsed_seconds": float(time.time() - started),
        "result_root": str(args.chunk_root / unit.name),
        "log_path": str(log_path),
        "work_unit": unit.metadata(),
        "command": command,
    }
    chunk_attempt_path = chunk_attempt_dir / "status.json"
    _write_attempt_and_latest_json(
        attempt_path=chunk_attempt_path,
        latest_path=completion,
        payload=payload,
    )
    print(
        f"[chunk-launch] chunk={unit.chunk_id} status={payload['status']} "
        f"elapsed={payload['elapsed_seconds']:.1f}s log={log_path}",
        flush=True,
    )
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    args.chunk_root = Path(args.chunk_root).expanduser().resolve()
    args.entrypoint = Path(args.entrypoint).expanduser().resolve()
    if not args.entrypoint.is_file():
        raise FileNotFoundError(f"posterior entrypoint does not exist: {args.entrypoint}")
    _validate_hydra_overrides(args.hydra_overrides)

    all_units = build_sample_chunk_work_units(
        start_idx=int(args.start_idx),
        total_images=int(args.total_images),
        samples_per_gpu=int(args.samples_per_gpu),
        num_runs=int(args.num_runs),
        base_seed=int(args.base_seed),
    )
    array_index, array_count = _resolve_array_identity(args)
    args.attempt_id = _new_attempt_id()
    selected_units = select_array_work_units(
        all_units,
        array_index=array_index,
        array_count=array_count,
    )
    args.chunk_root.mkdir(parents=True, exist_ok=True)
    campaign_plan = _prepare_chunk_plan(args, all_units)

    if str(args.execution_device) == "cpu" and str(args.run_output_mode) != "mge_materialize":
        raise ValueError(
            "--execution-device=cpu is currently supported only for run_output.mode=mge_materialize; "
            "inference remains GPU-owned"
        )
    tokens = _worker_tokens(args.execution_device)
    worker_limit = len(tokens)
    if args.max_local_workers is not None:
        if int(args.max_local_workers) < 1:
            raise ValueError("max_local_workers must be >= 1")
        worker_limit = min(worker_limit, int(args.max_local_workers))
    worker_tokens = tokens[:worker_limit]

    job_manifest = {
        "schema_version": 1,
        "array_index": int(array_index),
        "array_count": int(array_count),
        "attempt_id": str(args.attempt_id),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "execution_device": str(args.execution_device),
        # Preserve historical GPU provenance keys for existing readers. CPU
        # materialization additionally records the generic worker token below.
        "visible_gpu_tokens": (list(_visible_gpu_tokens()) if str(args.execution_device) != "cpu" else []),
        "worker_gpu_tokens": (list(worker_tokens) if str(args.execution_device) != "cpu" else []),
        "worker_tokens": list(worker_tokens),
        "selected_chunk_ids": [int(unit.chunk_id) for unit in selected_units],
        "selected_chunks": [unit.metadata() for unit in selected_units],
        "run_output_mode": str(args.run_output_mode),
        "campaign_plan_schema_version": int(campaign_plan["schema_version"]),
        "samples_per_gpu": int(campaign_plan["samples_per_gpu"]),
        "dry_run": bool(args.dry_run),
    }
    latest_array_path = _latest_array_status_path(args.chunk_root, int(array_index))
    legacy_array_plan = args.chunk_root / f"array_job_{int(array_index):04d}_plan.json"
    if (latest_array_path.is_file() or legacy_array_plan.is_file()) and not args.resume:
        existing_path = latest_array_path if latest_array_path.is_file() else legacy_array_plan
        raise RuntimeError(
            f"Array-job state already exists at {existing_path}. Re-submit this array "
            "element with --resume or use a new campaign root."
        )
    attempt_root = _attempt_root(
        args.chunk_root, array_index=int(array_index), attempt_id=str(args.attempt_id)
    )
    running_payload = {**job_manifest, "status": "running"}
    _write_attempt_and_latest_json(
        attempt_path=attempt_root / "plan.json",
        latest_path=latest_array_path,
        payload=running_payload,
    )

    print(
        f"[chunk-launch] global chunks={len(all_units)} array={array_index}/{array_count} "
        f"selected={len(selected_units)} workers={list(worker_tokens)} device={args.execution_device}",
        flush=True,
    )
    if not selected_units:
        empty_done = {**job_manifest, "status": "complete", "results": []}
        _write_attempt_and_latest_json(
            attempt_path=attempt_root / "done.json",
            latest_path=latest_array_path,
            payload=empty_done,
        )
        return 0

    results: List[Dict] = []
    failures: List[Dict] = []
    # Each worker thread is permanently associated with one execution token
    # (a visible GPU for inference, or the single CPU token for materialization)
    # and processes a strided subset of this Slurm job's chunks sequentially.
    assignments = [selected_units[index::len(worker_tokens)] for index in range(len(worker_tokens))]

    def _worker(worker_token: str, units: Sequence[SampleChunkWorkUnit]) -> List[Dict]:
        return [
            _run_one_unit(
                args=args,
                unit=unit,
                gpu_token=worker_token,
                array_index=array_index,
            )
            for unit in units
        ]

    with ThreadPoolExecutor(max_workers=len(worker_tokens)) as pool:
        future_to_worker = {
            pool.submit(_worker, worker_token, units): worker_token
            for worker_token, units in zip(worker_tokens, assignments)
            if units
        }
        for future in as_completed(future_to_worker):
            worker_token = future_to_worker[future]
            try:
                worker_results = future.result()
            except Exception as exc:
                failures.append(
                    {
                        "status": "launcher_exception",
                        "gpu_token": str(worker_token),
                        "error": repr(exc),
                    }
                )
                continue
            results.extend(worker_results)
            failures.extend(
                item
                for item in worker_results
                if item.get("status") not in {
                    "complete",
                    "skipped_complete",
                    "skipped_valid_materialized_output",
                    "skipped_incomplete_sampling",  # recover-only; keep for ordinary resume
                    "dry_run",
                }
            )

    done_payload = {
        **job_manifest,
        "status": "failed" if failures else "complete",
        "results": sorted(results, key=lambda item: int(item.get("chunk_id", -1))),
        "failures": failures,
    }
    _write_attempt_and_latest_json(
        attempt_path=attempt_root / "done.json",
        latest_path=latest_array_path,
        payload=done_payload,
    )
    if failures:
        print(
            f"[chunk-launch] array job {array_index} completed with {len(failures)} failure(s).",
            flush=True,
        )
        return 1
    print(
        f"[chunk-launch] array job {array_index} completed {len(results)} chunk(s).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
