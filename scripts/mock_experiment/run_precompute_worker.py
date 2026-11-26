#!/usr/bin/env python3
"""One CPU Slurm-array worker for mock materialization + MGE precompute.

Each worker owns a deterministic strided subset of the canonical materialization
chunks.  It reuses the existing chunk launcher for scientific construction and
then refreshes only stale MGE phases for the bundles it owns.  Global cache
validation, host-centre audit, and READY publication are finalizer-only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Sequence

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.mock_precompute_timing import precompute_timer, timed_precompute
from utils.postprocess_guard import run_nonfatal_postprocess
from utils.mock_population_summary import write_bundle_population_rows
from utils.mge_precompute import assess_bundle_phase_currentness  # noqa: E402
from utils.mock_curation import persist_frozen_registry_for_child  # noqa: E402
from utils.mock_observation_curation import persist_for_child, child_overrides  # noqa: E402
from utils.mock_campaign import (  # noqa: E402
    forwarded_hydra_overrides,
    resolve_mock_campaign,
    validate_materialized_bundle,
    validate_ready,
)
from utils.sample_chunk_execution import (  # noqa: E402
    build_sample_chunk_work_units,
    select_array_work_units,
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolved-config", type=Path, required=True)
    parser.add_argument("--array-index", type=int, required=True)
    parser.add_argument("--array-count", type=int, required=True)
    parser.add_argument("--precompute-batch-size", type=int, default=100)
    parser.add_argument("--mge-workers", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.overrides and args.overrides[0] == "--":
        args.overrides = args.overrides[1:]
    if args.array_count < 1:
        raise ValueError("--array-count must be >= 1")
    if args.array_index < 0 or args.array_index >= args.array_count:
        raise ValueError("--array-index must satisfy 0 <= index < count")
    if args.precompute_batch_size < 1:
        raise ValueError("--precompute-batch-size must be >= 1")
    if args.mge_workers < 1:
        raise ValueError("--mge-workers must be >= 1")
    return args


def _run(command: list[str], *, env: dict[str, str] | None = None, check: bool = True):
    print("[mock-precompute-worker] RUN " + " ".join(command), flush=True)
    return subprocess.run(command, cwd=REPO_ROOT, env=env, check=check)


def _resolve_materialization_batch_size(campaign, requested: int) -> int:
    requested = min(int(requested), campaign.total_images)
    plan_path = campaign.materialized_root / "chunk_plan.json"
    if not plan_path.is_file():
        return requested
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    expected = {
        "total_images": campaign.total_images,
        "base_seed": campaign.base_seed,
        "run_output_mode": "mge_materialize",
    }
    for key, value in expected.items():
        if plan.get(key) != value:
            raise RuntimeError(
                f"existing materialization chunk plan mismatch for {key}: "
                f"expected={value!r} got={plan.get(key)!r}"
            )
    existing = int(plan.get("samples_per_gpu", 0))
    if existing < 1:
        raise RuntimeError(f"existing materialization chunk plan has invalid samples_per_gpu: {plan_path}")
    if existing != requested:
        print(
            "[mock-precompute-worker] preserving immutable existing materialization chunk size "
            f"samples_per_gpu={existing}; requested={requested}",
            flush=True,
        )
    return existing


def _materialize_assigned_chunks(
    campaign,
    *,
    precompute_batch_size: int,
    array_index: int,
    array_count: int,
    overrides: Sequence[str],
    curation_registry_path: Path | None = None,
    observation_registry_path: Path | None = None,
) -> tuple[int, tuple]:
    science_overrides = forwarded_hydra_overrides(overrides) + child_overrides(observation_registry_path)
    if curation_registry_path is not None:
        science_overrides.append(
            f"mock_precompute_curation.registry_path={curation_registry_path}"
        )
    units = build_sample_chunk_work_units(
        start_idx=0,
        total_images=campaign.total_images,
        samples_per_gpu=precompute_batch_size,
        num_runs=1,
        base_seed=campaign.base_seed,
    )
    selected = select_array_work_units(
        units,
        array_index=array_index,
        array_count=array_count,
    )
    command = [
        sys.executable,
        "scripts/multi_gpu/run_posterior_sample_multi_chunks.py",
        "--total-images",
        str(campaign.total_images),
        "--samples-per-gpu",
        str(precompute_batch_size),
        "--num-runs",
        "1",
        "--array-index",
        str(array_index),
        "--array-count",
        str(array_count),
        "--max-local-workers",
        "1",
        "--base-seed",
        str(campaign.base_seed),
        "--chunk-root",
        str(campaign.materialized_root),
        "--run-output-mode",
        "mge_materialize",
        "--execution-device",
        "cpu",
    ]
    if (campaign.materialized_root / "chunk_plan.json").is_file():
        command.append("--resume")
    command.extend(
        [
            "--",
            *science_overrides,
            f"++mock_randomness.base_seed={campaign.base_seed}",
            f"++mge_cache.root={campaign.mge_cache_root}",
        ]
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    result = _run(command, env=env, check=False)
    return int(result.returncode), selected


def _refresh_bundle_mge(campaign, bundle: Path, *, workers: int) -> tuple[bool, list[str]]:
    """Refresh stale phases independently so one successful phase survives another failure."""

    payload, _ids = validate_materialized_bundle(bundle)
    _descriptors, decisions, _prior = assess_bundle_phase_currentness(
        payload, cache_root=campaign.mge_cache_root
    )
    command_failures: list[str] = []
    if "regularizer" not in decisions:
        print("[mock-precompute-worker] skip two-anchor MGE: geometry=full_reference",flush=True)
    for phase in decisions:
        with precompute_timer("mge_phase", phase=phase, bundle=bundle) as timing:
            current, reason = decisions[phase]
            if current:
                print(
                    f"[mock-precompute-worker] MGE current bundle={bundle} phase={phase}",
                    flush=True,
                )
                continue
            print(
                f"[mock-precompute-worker] refreshing MGE bundle={bundle} "
                f"phase={phase} reason={reason}",
                flush=True,
            )
            try:
                _run(
                    [
                        sys.executable,
                        "scripts/cpu/precompute_mock5000_mge_from_inputs.py",
                        "--input",
                        str(bundle),
                        "--cache-root",
                        str(campaign.mge_cache_root),
                        "--workers",
                        str(workers),
                        "--phase",
                        phase,
                        "--resume",
                    ]
                )
            except subprocess.CalledProcessError as exc:
                timing["status"] = "failed"
                command_failures.append(f"{phase}:returncode={exc.returncode}")

    # Currentness, not process history, is authoritative.  A command may fail
    # after atomically publishing a complete phase; conversely a zero exit must
    # not allow a missing/corrupt sidecar to pass.
    payload, _ids = validate_materialized_bundle(bundle)
    _descriptors, final_decisions, _prior = assess_bundle_phase_currentness(
        payload, cache_root=campaign.mge_cache_root
    )
    stale = [
        f"{phase}:{reason}"
        for phase, (current, reason) in final_decisions.items()
        if not current
    ]
    if stale:
        return False, command_failures + stale
    if command_failures:
        print(
            "[mock-precompute-worker] MGE commands reported failure but final currentness is valid: "
            + ", ".join(command_failures),
            flush=True,
        )
    return True, []


@timed_precompute("worker_total", exit_code=True)
def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = OmegaConf.to_container(OmegaConf.load(args.resolved_config), resolve=True)
    campaign = resolve_mock_campaign(cfg, repo_root=REPO_ROOT)
    from utils.mge_cache_generation import cache_lock, initialize_generation
    with cache_lock(campaign.mge_cache_root / ".lifecycle.lock", exclusive=False):
        if campaign.ready_path.exists():
            validate_ready(campaign)
            print("[mock-precompute-worker] certified generation is already complete", flush=True)
            return 0
        initialize_generation(campaign)
        with cache_lock(campaign.generation_root / f".worker_{args.array_index}.lock", exclusive=True):
            return _main(args, cfg, campaign)


def _main(args, cfg, campaign) -> int:
    campaign.precompute_version_root.mkdir(parents=True, exist_ok=True)
    curation_registry_path = persist_frozen_registry_for_child(
        cfg,
        repo_root=REPO_ROOT,
        target_path=campaign.precompute_version_root / "curation" / "registry.yaml",
    )

    observation_registry_path = persist_for_child(cfg, repo_root=REPO_ROOT,
        target_path=campaign.precompute_version_root / "curation" / "observation_centres.yaml")

    precompute_batch = _resolve_materialization_batch_size(
        campaign, int(args.precompute_batch_size)
    )
    units = build_sample_chunk_work_units(start_idx=0, total_images=campaign.total_images,
        samples_per_gpu=precompute_batch, num_runs=1, base_seed=campaign.base_seed)
    selected_units = select_array_work_units(units, array_index=args.array_index, array_count=args.array_count)
    def inputs_complete():
        try:
            for unit in selected_units:
                validate_materialized_bundle(campaign.materialized_root / unit.name / "mge_fit_inputs.pt",
                    expected_start=unit.start_idx, expected_count=unit.count)
            return True
        except (ValueError, RuntimeError, OSError):
            return False
    with precompute_timer("materialization", array_index=args.array_index) as timing:
        materialize_rc = 0
        if not inputs_complete():
            # Per-array worker ownership and disjoint chunk assignments protect
            # output writes; the child launcher locks only shared plan creation.
            if any((campaign.precompute_version_root / "generations").glob("*/READY.json")):
                raise RuntimeError("Certified physical inputs are missing/corrupt; restore them or use a new campaign")
            materialize_rc, selected_units = _materialize_assigned_chunks(
                campaign, precompute_batch_size=precompute_batch,
                array_index=int(args.array_index), array_count=int(args.array_count),
                overrides=args.overrides, curation_registry_path=curation_registry_path,
                observation_registry_path=observation_registry_path)
        if materialize_rc != 0:
            timing["status"] = "failed"


    failures: list[str] = []
    for unit in selected_units:
        bundle = campaign.materialized_root / unit.name / "mge_fit_inputs.pt"
        try:
            validate_materialized_bundle(
                bundle,
                expected_start=int(unit.start_idx),
                expected_count=int(unit.count),
            )
        except Exception as exc:
            failures.append(f"chunk={unit.chunk_id} materialization={exc}")
            continue
        run_nonfatal_postprocess(
            write_bundle_population_rows, bundle, root=bundle.parent, stage="precompute_population_rows"
        )
        try:
            with precompute_timer("mge_phases", chunk=unit.chunk_id) as timing:
                current, reasons = _refresh_bundle_mge(
                    campaign, bundle, workers=int(args.mge_workers)
                )
                if not current:
                    timing["status"] = "failed"
        except Exception as exc:
            failures.append(f"chunk={unit.chunk_id} mge_exception={exc!r}")
            continue
        if current and campaign.full_reference_config:
            try:
                from utils.mock_full_reference import prepare_full_reference
                with precompute_timer("full_reference", chunk=unit.chunk_id):
                    prepare_full_reference(campaign, bundle, workers=int(args.mge_workers))
            except Exception as exc:
                failures.append(f"chunk={unit.chunk_id} full_reference={exc!r}")
        if not current:
            failures.append(
                f"chunk={unit.chunk_id} mge_stale={'|'.join(reasons) if reasons else 'unknown'}"
            )

    if materialize_rc != 0:
        failures.append(f"materialization_launcher_returncode={materialize_rc}")

    if failures:
        print(
            f"[mock-precompute-worker] FAILED array={args.array_index}/{args.array_count} "
            f"issues={len(failures)}",
            flush=True,
        )
        for failure in failures:
            print(f"  - {failure}", flush=True)
        return 1

    print(
        f"[mock-precompute-worker] COMPLETE array={args.array_index}/{args.array_count} "
        f"bundles={len(selected_units)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
