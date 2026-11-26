#!/usr/bin/env python3
"""Run one Slurm-array lane of a READY-gated generic mock campaign."""
from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path
import subprocess
import sys
import time
from typing import Sequence
from types import SimpleNamespace

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.mock_campaign import forwarded_hydra_overrides, resolve_mock_campaign, validate_ready, atomic_write_json
from utils.mock_curation import persist_frozen_registry_for_child
from utils.mock_observation_curation import persist_for_child, child_overrides
from utils.sample_chunk_execution import build_sample_chunk_work_units, build_sample_chunk_command


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolved-config", type=Path, required=True)
    parser.add_argument("--array-index", type=int, default=None)
    parser.add_argument("--array-count", type=int, default=None)
    parser.add_argument("--max-local-workers", type=int, default=1)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.overrides and args.overrides[0] == "--":
        args.overrides = args.overrides[1:]
    if args.max_local_workers < 1:
        parser.error("--max-local-workers must be >= 1")
    return args


def _run(command: list[str]) -> None:
    print("[mock-inference] RUN " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def resolve_run_rendezvous(campaign, *, nodes, node_rank, workers, timeout_seconds=3600):
    """Publish node-zero's endpoint on shared storage for one Slurm array.

    A new array ID selects a new rendezvous scope. This is a fixed-size gang:
    retry the entire array after failure, never a subset of its tasks.
    """
    job_id = os.environ.get("SLURM_ARRAY_JOB_ID", "")
    if nodes < 2 or not 0 <= node_rank < nodes or workers < 1:
        raise ValueError("invalid multi-job run rendezvous topology")
    if not job_id.isdecimal():
        raise ValueError("multi-job run sharding requires SLURM_ARRAY_JOB_ID")
    if timeout_seconds <= 0:
        raise ValueError("rendezvous timeout must be positive")
    path = campaign.inference_root / "run_rendezvous" / f"array{job_id}.json"
    identity = {"array_job_id": job_id, "nodes": nodes, "workers_per_node": workers}
    if node_rank == 0:
        # Reserve a currently free TCP port long enough to choose the endpoint;
        # torchrun takes ownership immediately after command construction.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("", 0))
            port = sock.getsockname()[1]
        atomic_write_json(path, {**identity, "master_addr": socket.getfqdn(), "master_port": port})
    deadline = time.monotonic() + timeout_seconds
    while not path.is_file() or (node_rank != 0 and not (campaign.inference_root / "chunk_plan.json").is_file()):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"node-zero rendezvous was not published within {timeout_seconds}s: {path}")
        time.sleep(1)
    payload = json.loads(path.read_text())
    if any(payload.get(key) != value for key, value in identity.items()):
        raise ValueError(f"run rendezvous identity mismatch: {path}")
    address, port = payload.get("master_addr"), payload.get("master_port")
    if not isinstance(address, str) or not address or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f"invalid run rendezvous endpoint: {path}")
    return address, port


def build_run_sharded_command(campaign, *, workers, science_overrides,
                              nodes=1, node_rank=0, master_addr=None, master_port=None):
    """Reuse the canonical physical-chunk command; torchrun owns complete run shards."""
    if campaign.total_images != campaign.inference_batch_size:
        raise ValueError("run-sharded generic inference requires one complete physical batch")
    if workers < 1 or nodes < 1 or workers * nodes > campaign.num_runs:
        raise ValueError("total run-sharded workers must lie between 1 and num_runs")
    if not 0 <= node_rank < nodes:
        raise ValueError("node_rank must lie within the run-sharded job count")
    if nodes > 1 and (not master_addr or not isinstance(master_port, int) or not 1 <= master_port <= 65535):
        raise ValueError("multi-job run sharding requires a valid master endpoint")
    units = build_sample_chunk_work_units(start_idx=0, total_images=campaign.total_images,
        samples_per_gpu=campaign.inference_batch_size, num_runs=campaign.num_runs, base_seed=campaign.base_seed)
    unit = units[0]
    plan = {"schema_version": 1, "execution_kind": "ordinary_mock_sample_chunks",
            "global_start_idx": 0, "total_images": campaign.total_images,
            "samples_per_gpu": campaign.inference_batch_size, "num_runs": campaign.num_runs,
            "base_seed": campaign.base_seed, "run_output_mode": "bundle_only",
            "chunk_count": 1, "chunks": [unit.metadata()]}
    path = campaign.inference_root / "chunk_plan.json"
    if path.is_file():
        if json.loads(path.read_text()) != plan:
            raise ValueError("existing inference plan has a different physical partition or execution mode")
    else:
        if nodes > 1 and node_rank != 0:
            raise FileNotFoundError("node zero must publish the inference plan before other jobs start")
        atomic_write_json(path, plan)
    child_args = SimpleNamespace(python=sys.executable, entrypoint="posterior_sample_multi.py",
        chunk_root=campaign.inference_root, run_output_mode="bundle_only", execution_device="cuda",
        start_idx=0, total_images=campaign.total_images, parallel_run_workers=workers,
        hydra_overrides=[*science_overrides, "run_output.checkpoint.enabled=false",
                         "run_output.checkpoint.resume=false"])
    child = build_sample_chunk_command(child_args, unit)
    topology = ["--standalone"] if nodes == 1 else [
        f"--nnodes={nodes}", f"--node_rank={node_rank}",
        f"--master_addr={master_addr}", f"--master_port={master_port}",
        "--rdzv_backend=static", "--rdzv_conf=timeout=3600", "--max_restarts=0",
    ]
    return [sys.executable, "-m", "torch.distributed.run", *topology,
            f"--nproc_per_node={workers}", *child[1:]]


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = OmegaConf.to_container(OmegaConf.load(args.resolved_config), resolve=True)
    campaign = resolve_mock_campaign(cfg, repo_root=REPO_ROOT)
    from utils.mge_cache_generation import cache_lock
    with cache_lock(campaign.precompute_version_root / ".materialization.lock", exclusive=False), \
         cache_lock(campaign.mge_cache_root / ".lifecycle.lock", exclusive=False):
        validate_ready(campaign)
        return _main(args, cfg, campaign)


def _main(args, cfg, campaign) -> int:
    curation_registry_path = persist_frozen_registry_for_child(
        cfg,
        repo_root=REPO_ROOT,
        target_path=campaign.precompute_version_root / "curation" / "registry.yaml",
    )
    observation_registry_path = persist_for_child(cfg, repo_root=REPO_ROOT,
        target_path=campaign.precompute_version_root / "curation" / "observation_centres.yaml")
    array_index = args.array_index
    if array_index is None:
        array_index = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    array_count = args.array_count
    if array_count is None:
        array_count = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1"))
    if array_count < 1 or array_index < 0 or array_index >= array_count:
        raise ValueError(f"invalid Slurm array identity {array_index}/{array_count}")

    resume = (campaign.inference_root / "chunk_plan.json").is_file()
    finalize_only = bool(cfg.get("run_output", {}).get("checkpoint", {}).get("finalize_only", False))
    if finalize_only and not resume:
        raise FileNotFoundError(
            f"Finalize-only requires the existing inference chunk plan: {campaign.inference_root / 'chunk_plan.json'}"
        )
    command = [
        sys.executable,
        "scripts/multi_gpu/run_posterior_sample_multi_chunks.py",
        "--total-images",
        str(campaign.total_images),
        "--samples-per-gpu",
        str(campaign.inference_batch_size),
        "--num-runs",
        str(campaign.num_runs),
        "--array-index",
        str(array_index),
        "--array-count",
        str(array_count),
        "--max-local-workers",
        str(args.max_local_workers),
        "--base-seed",
        str(campaign.base_seed),
        "--chunk-root",
        str(campaign.inference_root),
        "--execution-device",
        "cuda",
    ]
    if resume:
        command.append("--resume")
    science_overrides = forwarded_hydra_overrides(args.overrides) + child_overrides(observation_registry_path)
    if curation_registry_path is not None:
        science_overrides.append(
            f"mock_precompute_curation.registry_path={curation_registry_path}"
        )
    if finalize_only and cfg.get("run_execution", {}).get("parallel", {}).get("enabled", False):
        raise ValueError("Finalize-only checkpoint recovery requires serial per-chunk run execution")
    if cfg.get("run_execution", {}).get("parallel", {}).get("enabled", False):
        if cfg.get("run_execution", {}).get("mode", "serial") != "serial":
            raise ValueError("generic run-sharded inference requires serial local runs")
        if any(v is not None for v in cfg.get("run_execution", {}).get("stage_batch_size", {}).values()):
            raise ValueError("run sharding cannot use sample-axis stage micro-batches")
        science_overrides.extend([f"++mock_randomness.base_seed={campaign.base_seed}",
            f"++mge_cache.root={campaign.mge_cache_root}",
            f"++mock_precomputed_inputs.root={campaign.materialized_root}",
            "mge_cache.lookup=manifest_index", "mge_cache.policy=require"])
        endpoint = {}
        if array_count > 1:
            if array_count * args.max_local_workers > campaign.num_runs:
                raise ValueError("total run-sharded GPU workers exceeds num_runs")
            address, port = resolve_run_rendezvous(campaign, nodes=array_count,
                node_rank=array_index, workers=args.max_local_workers)
            endpoint = {"master_addr": address, "master_port": port}
        command = build_run_sharded_command(campaign, workers=args.max_local_workers,
            science_overrides=science_overrides, nodes=array_count, node_rank=array_index, **endpoint)
        print(f"[mock-inference] coordinated jobs={array_count}, GPUs/job={args.max_local_workers}, "
              f"total workers={array_count * args.max_local_workers}, runs={campaign.num_runs}", flush=True)
        print("[mock-inference] run sharding: stage/run checkpoint resume is unavailable; interrupted jobs recompute all assigned runs", flush=True)
        _run(command)
        return 0
    command.extend(
        [
            "--",
            *science_overrides,
            f"++mock_randomness.base_seed={campaign.base_seed}",
            f"++mge_cache.root={campaign.mge_cache_root}",
            f"++mock_precomputed_inputs.root={campaign.materialized_root}",
            "mge_cache.lookup=manifest_index",
            "mge_cache.policy=require",
            "run_output.checkpoint.enabled=true",
            f"run_output.checkpoint.resume={'true' if resume else 'false'}",
            "run_output.checkpoint.incompatible_policy=" + ("error" if finalize_only else "archive_and_restart"),
            f"run_output.checkpoint.finalize_only={'true' if finalize_only else 'false'}",
        ]
    )
    _run(command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
