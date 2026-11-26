#!/usr/bin/env python3
"""Populate persistent MGE caches from one materialized mock chunk on CPU."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forward_operator import get_operator  # noqa: E402
from forward_operator.lens_light_mge import (  # noqa: E402
    AMPLITUDE_MGE_CACHE_SCHEMA,
    AMPLITUDE_REFERENCE_POLICY,
)
from forward_operator.lens_light_regularizer_mge import (  # noqa: E402
    PROFILE_CACHE_SCHEMA,
)
from forward_operator.lensed_source_masks import LensedSourceMaskBundle  # noqa: E402
from utils.mge_precompute import (  # noqa: E402
    assess_bundle_phase_currentness,
    build_current_phase_descriptor,
    build_phase_contracts,
    build_phase_input_fingerprint,
    load_mge_fit_inputs,
    phase_resume_decision,
    resolve_prior_phases,
    sample_tasks_from_materialized,
)
from utils.mock_mge_worker import MockMGEWorker  # noqa: E402

MGE_PRECOMPUTE_MANIFEST_SCHEMA_VERSION = 3
MGE_PRECOMPUTE_CONTRACT = "mock5000-mge-precompute-contract-v1"

_WORKER_OPERATOR = None
_WORKER_WORKER: Optional[MockMGEWorker] = None

def _atomic_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _worker_init(operator_config: Dict, cache_root: str) -> None:
    global _WORKER_OPERATOR, _WORKER_WORKER
    _WORKER_WORKER = MockMGEWorker(operator_config, cache_root)
    _WORKER_OPERATOR = _WORKER_WORKER.operator


def _prepare_sample(task: Dict, *, needs_bundle: bool) -> torch.Tensor:
    if _WORKER_WORKER is None:
        raise RuntimeError("CPU MGE worker was not initialized")
    return _WORKER_WORKER.prepare_sample(task, needs_bundle=needs_bundle)


def _fit_regularizer(task: Dict) -> Dict:
    op = _WORKER_OPERATOR
    measurement = _prepare_sample(task, needs_bundle=True)
    op._lens_light_regularizer_mge_profile = None
    op.prepare_lens_light_regularizer_mge_profile(measurement)
    summary = dict(getattr(op, "_lens_light_regularizer_mge_cache_summary", {}) or {})
    keys = list(summary.get("cache_keys", []))
    return {
        "global_sample_index": int(task["global_sample_index"]),
        "regularizer_cache_key": None if not keys else str(keys[0]),
        "regularizer_cache_hit": bool(int(summary.get("cache_hits", 0)) > 0),
        "regularizer_source_kind": summary.get("source_kind"),
        "regularizer_arc_exclusion_scope": summary.get("arc_exclusion_scope"),
    }


def _fit_amplitude(task: Dict) -> Dict:
    op = _WORKER_OPERATOR
    measurement = _prepare_sample(task, needs_bundle=True)
    op.clear_lens_light_mge_fit_cache()
    op._lens_light_mge_initial_value(1, measurement[:, :1], measurement)
    summaries = list((getattr(op, "_lens_light_mge_cache", None) or {}).get("summaries", []))
    if len(summaries) != 1:
        raise RuntimeError(f"Expected one amplitude-MGE summary, got {len(summaries)}")
    row = summaries[0]
    return {
        "global_sample_index": int(task["global_sample_index"]),
        "amplitude_cache_key": str(row.get("cache_key")),
        "amplitude_cache_hit": bool(row.get("persistent_cache_hit", False)),
        "amplitude_method": str(row.get("amplitude_init_method", "unknown")),
        "amplitude_policy": row.get("aperture_policy"),
        "selected_fit_cache_key": row.get("selected_fit_cache_key"),
        "selected_fit_radius_pixels": row.get("selected_fit_radius_pixels"),
        "aperture_attempts": row.get("aperture_attempts", []),
        "amplitude_rejection_reason": row.get("mge_rejection_reason"),
        "amplitude_foreground_fit_pixels": row.get("foreground_fit_pixel_count"),
        "amplitude_admitted_core_arc_pixels": row.get("admitted_core_arc_pixel_count"),
        "amplitude_foreground_fit_mask_sha256": row.get("foreground_fit_mask_sha256"),
        "amplitude_foreground_support": row.get("foreground_support"),
        "amplitude_reference_policy": row.get("amplitude_reference_policy"),
        "amplitude_reference_raw_requested_scale": row.get("amplitude_reference_raw_requested_scale"),
        "amplitude_reference_required_scale": row.get("amplitude_reference_required_scale"),
        "amplitude_reference_applied_scale": row.get("amplitude_reference_applied_scale"),
        "amplitude_reference_scale_clipped": row.get("amplitude_reference_scale_clipped"),
    }


def _progress(phase: str, done: int, total: int, *, last_printed: int) -> int:
    if total <= 0:
        return last_printed
    percent = int(round(100.0 * float(done) / float(total)))
    if done != total and percent < last_printed + 5:
        return last_printed
    if sys.stdout.isatty():
        width = 20
        filled = int(round(width * done / total))
        bar = "#" * filled + "-" * (width - filled)
        end = "\n" if done == total else "\r"
        print(f"[mge-precompute] {phase:<11} [{bar}] {done:4d}/{total} {percent:3d}%", end=end, flush=True)
    else:
        print(f"[mge-precompute] {phase:<11} {done:4d}/{total} {percent:3d}%", flush=True)
    return percent




def _run_phase(pool: ProcessPoolExecutor, phase: str, tasks: list[Dict]) -> list[Dict]:
    func = _fit_regularizer if phase == "regularizer" else _fit_amplitude
    futures = [pool.submit(func, task) for task in tasks]
    out = []
    last = -5
    for done, future in enumerate(as_completed(futures), start=1):
        out.append(future.result())
        last = _progress(phase, done, len(futures), last_printed=last)
    return sorted(out, key=lambda row: row["global_sample_index"])


def _phase_summary(phase: str, rows: list[Dict]) -> Dict[str, Any]:
    hit_key = f"{phase}_cache_hit"
    hits = sum(bool(row.get(hit_key, False)) for row in rows)
    summary: Dict[str, Any] = {
        "samples": int(len(rows)),
        "cache_hits": int(hits),
        "cache_misses": int(len(rows) - hits),
    }
    return summary


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--phase",
        choices=("all", "regularizer", "amplitude"),
        default="all",
        help="Run both cache phases or only one phase.",
    )
    parser.add_argument(
        "--smoke-samples",
        type=int,
        default=0,
        help=(
            "Exercise the exact cache lookup/fitting path on only the first N materialized "
            "samples. Smoke mode ignores manifest fast-skip, does not rewrite the chunk "
            "manifest, and may populate missing sidecars if a lookup misses."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    from utils.mge_cache_generation import cache_lock
    payload = load_mge_fit_inputs(args.input)
    raw_root = args.cache_root or payload.get("cache_root")
    if raw_root is None:
        raise ValueError("CPU MGE precompute requires a cache root")
    root = Path(raw_root).expanduser().resolve()
    chunk = f"{int(payload['start_idx'])}_{int(payload['num_images'])}"
    with cache_lock(root / ".lifecycle.lock", exclusive=False):
        if (root.parent / "READY.json").exists():
            raise RuntimeError("Certified generation is sealed; select a new recipe generation before fitting")
        with cache_lock(root / ".locks" / (chunk + ".lock"), exclusive=True):
            _main(args)


def _main(args) -> None:
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.smoke_samples < 0:
        raise ValueError("--smoke-samples must be non-negative")
    smoke_mode = args.smoke_samples > 0
    payload = load_mge_fit_inputs(args.input)
    cache_root_value = args.cache_root if args.cache_root is not None else payload.get("cache_root")
    if cache_root_value is None:
        raise ValueError("CPU MGE precompute requires --cache-root or bundle cache_root")
    cache_root = Path(cache_root_value).expanduser().resolve()
    from utils.mge_cache_generation import effective_fit_payload
    payload = effective_fit_payload(payload, cache_root)
    start_idx = int(payload["start_idx"])
    count = int(payload["num_images"])
    manifest_path = cache_root / "manifests" / f"chunk_start{start_idx:06d}_n{count:06d}.json"
    prior = {}
    if manifest_path.is_file():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))

    from utils.mock_full_reference import required_mge_phases
    required_phases = required_mge_phases(cache_root)
    requested_phases = required_phases if args.phase == "all" else (args.phase,)
    if any(phase not in required_phases for phase in requested_phases):
        raise ValueError("two-anchor MGE is not requested by this full-reference generation")
    current_descriptors, assessed_decisions, prior = assess_bundle_phase_currentness(
        payload, cache_root=cache_root, prior_manifest=prior
    )
    prior_phases = resolve_prior_phases(prior)

    decisions: Dict[str, tuple[bool, str]] = {}
    for phase in requested_phases:
        if smoke_mode:
            decisions[phase] = (False, "smoke_forced_lookup")
        elif not args.resume:
            decisions[phase] = (False, "resume_disabled")
        else:
            decisions[phase] = assessed_decisions[phase]
        can_skip, reason = decisions[phase]
        action = (
            "smoke_lookup"
            if smoke_mode
            else ("skip" if can_skip else ("validate_sidecars" if args.resume else "run"))
        )
        print(
            f"[mge-precompute] phase={phase} action={action} reason={reason}",
            flush=True,
        )

    if args.resume and not prior.get("phases") and prior_phases:
        migrated = ",".join(sorted(prior_phases))
        print(
            "[mge-precompute] legacy whole-chunk manifest detected: "
            f"legacy_phases={migrated} action=validate_sidecars manifest={manifest_path}",
            flush=True,
        )

    phases_to_run = [phase for phase in requested_phases if not decisions[phase][0]]
    if not phases_to_run:
        print(
            f"[mge-precompute] skip current phases={','.join(requested_phases)} "
            f"manifest={manifest_path}",
            flush=True,
        )
        return

    tasks = sample_tasks_from_materialized(payload)
    if smoke_mode:
        requested = min(int(args.smoke_samples), len(tasks))
        tasks = tasks[:requested]
        print(
            "[mge-precompute] smoke mode: "
            f"samples={len(tasks)} manifest_write=disabled "
            "sidecar_writes=enabled_on_miss",
            flush=True,
        )
    print(
        f"[mge-precompute] input={args.input} samples={len(tasks)} workers={args.workers} "
        f"cache_root={cache_root} phases={','.join(phases_to_run)}",
        flush=True,
    )
    phase_rows = {}
    with ProcessPoolExecutor(
        max_workers=int(args.workers),
        initializer=_worker_init,
        initargs=(payload["operator_config"], str(cache_root)),
    ) as pool:
        for phase in phases_to_run:
            phase_rows[phase] = _run_phase(pool, phase, tasks)
            summary = _phase_summary(phase, phase_rows[phase])
            print(
                f"[mge-precompute] phase={phase} complete "
                f"samples={summary['samples']} cache_hits={summary['cache_hits']} "
                f"cache_misses={summary['cache_misses']}"
,
                flush=True,
            )

    if smoke_mode:
        smoke_summaries = {
            phase: _phase_summary(phase, rows) for phase, rows in phase_rows.items()
        }
        failures = [
            phase
            for phase, summary in smoke_summaries.items()
            if int(summary.get("cache_misses", 0)) > 0
        ]
        print(
            "[mge-precompute] smoke complete "
            f"status={'cache_miss_detected' if failures else 'all_hits'} "
            f"phases={','.join(phases_to_run)} manifest_write=disabled",
            flush=True,
        )
        if failures:
            raise SystemExit(5)
        return

    by_index = {
        int(row["global_sample_index"]): dict(row)
        for row in list(prior.get("samples", []) or [])
        if isinstance(row, dict) and row.get("global_sample_index") is not None
    }
    for rows in phase_rows.values():
        for row in rows:
            by_index.setdefault(row["global_sample_index"], {}).update(row)
    if payload["operator_config"].get("foreground_mask_policy") is not None:
        for task in tasks:
            state = dict(task["observation_center"])
            state["center_yx"] = torch.as_tensor(state["center_yx"]).tolist()
            by_index[task["global_sample_index"]]["observation_center"] = state
    rows = [by_index[index] for index in sorted(by_index)]

    phases = dict(prior_phases)
    for phase, run_rows in phase_rows.items():
        record = {
            "status": "complete",
            **current_descriptors[phase],
            "summary": _phase_summary(phase, run_rows),
        }
        phases[phase] = record

    all_current = all(
        phase_resume_decision(phase, phases.get(phase), current_descriptors[phase])[0]
        for phase in required_phases
    )
    manifest = {
        "schema_version": MGE_PRECOMPUTE_MANIFEST_SCHEMA_VERSION,
        "manifest_contract": MGE_PRECOMPUTE_CONTRACT,
        "required_phases": list(required_phases),
        "status": "complete" if all_current else "partial",
        "input_schema": payload["schema"],
        "start_idx": start_idx,
        "num_images": count,
        "seed": int(payload["seed"]),
        "mock_randomness_policy": payload.get("mock_randomness_policy"),
        "mock_randomness_base_seed": payload.get("mock_randomness_base_seed"),
        "regularizer_cache_schema": PROFILE_CACHE_SCHEMA,
        "amplitude_cache_schema": AMPLITUDE_MGE_CACHE_SCHEMA,
        "amplitude_reference_policy": AMPLITUDE_REFERENCE_POLICY,
        "phases": phases,
        "samples": rows,
        "provenance": {
            "input_path": str(Path(args.input).expanduser().resolve()),
            "workers": int(args.workers),
        },
    }
    _atomic_json(manifest_path, manifest)
    print(f"[mge-precompute] complete manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
