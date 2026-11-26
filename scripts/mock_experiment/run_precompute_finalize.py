#!/usr/bin/env python3
"""Finalize parallel mock precompute into READY or REVIEW_REQUIRED.

All routine validation/audit/review-package generation is owned here.  The
standalone validation scripts remain read-only diagnostic utilities but are not
required user steps in the production workflow.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Sequence

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.mock_precompute_timing import precompute_timer, timed_precompute
from utils.postprocess_guard import run_nonfatal_postprocess
from utils.mock_population_summary import render_population_summary
from utils.mock_amplitude_review import review_precompute_amplitudes
from utils.mock_campaign import (  # noqa: E402
    MOCK_PRECOMPUTE_READY_SCHEMA_VERSION,
    atomic_write_json,
    current_mge_phase_contract_identity_sha256,
    materialization_contract_payload,
    mge_index_sha256,
    resolve_mock_campaign,
    validate_materialized_coverage,
    validate_ready,
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolved-config", type=Path, required=True)
    return parser.parse_args(argv)


def _run(command: list[str]) -> None:
    print("[mock-precompute-finalize] RUN " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


@timed_precompute("cache_validation")
def _validate_cache(campaign) -> None:
    _run(
        [
            sys.executable,
            "scripts/validation/validate_mge_cache_campaign.py",
            "--cache-root", str(campaign.mge_cache_root),
            "--expected-samples", str(campaign.total_images),
            "--materialized-root", str(campaign.materialized_root),
            "--start-index", "0",
            "--expected-randomness-policy", "cpu_per_sample_v1",
            "--expected-base-seed", str(campaign.base_seed),
        ]
    )


@timed_precompute("host_center_audit")
def _run_audit(campaign) -> dict:
    _run(
        [
            sys.executable,
            "scripts/validation/audit_mock_campaign_host_centers.py",
            "--materialized-root", str(campaign.materialized_root),
            "--cache-root", str(campaign.mge_cache_root),
            "--output-dir", str(campaign.audit_root),
            "--materialization-contract-sha256", campaign.materialization_sha256,
        ]
    )
    certificate_path = campaign.audit_root / "host_center_audit.json"
    if not certificate_path.is_file():
        raise RuntimeError(f"automatic precompute audit did not write {certificate_path}")
    payload = json.loads(certificate_path.read_text(encoding="utf-8"))
    if payload.get("status") not in {"pass", "review_required"}:
        raise RuntimeError(f"automatic precompute audit has invalid status: {certificate_path}")
    return payload


@timed_precompute("review_package")
def _build_review_package(campaign, audit: dict) -> dict:
    review_root = campaign.audit_root / "review_package"
    curation_review = review_root / "curation_review"
    visual_review = review_root / "visual_review"
    audit_csv = Path(str(audit["csv"]))
    _run(
        [
            sys.executable,
            "scripts/validation/build_mock_curation_review.py",
            "--audit-csv", str(audit_csv),
            "--materialized-root", str(campaign.materialized_root),
            "--output-dir", str(curation_review),
        ]
    )
    _run(
        [
            sys.executable,
            "scripts/validation/render_mock_campaign_host_center_review.py",
            "--audit-csv", str(audit_csv),
            "--materialized-root", str(campaign.materialized_root),
            "--cache-root", str(campaign.mge_cache_root),
            "--output-dir", str(visual_review),
        ]
    )
    manifest = {
        "status": "review_required",
        "audit_certificate": str(campaign.audit_root / "host_center_audit.json"),
        "audit_csv": str(audit_csv),
        "curation_review": str(curation_review),
        "visual_review": str(visual_review),
        "unresolved_global_sample_ids": list(audit.get("unresolved_global_sample_ids", []) or []),
        "unresolved_component_counts": dict(audit.get("unresolved_component_counts", {}) or {}),
    }
    atomic_write_json(review_root / "review_package.json", manifest)
    archive_base = campaign.audit_root / "review_package"
    archive_path = Path(shutil.make_archive(str(archive_base), "zip", root_dir=review_root))
    manifest["archive"] = str(archive_path)
    atomic_write_json(review_root / "review_package.json", manifest)
    return manifest


@timed_precompute("review_publication")
def _write_review_required(campaign, audit: dict, review_package: dict) -> None:
    if campaign.ready_path.exists():
        campaign.ready_path.unlink()
    marker = {
        "schema_version": 1,
        "status": "review_required",
        "materialization_contract_sha256": campaign.materialization_sha256,
        "sample_count": campaign.total_images,
        "audit_identity_sha256": audit.get("audit_identity_sha256"),
        "certificate": str(campaign.audit_root / "host_center_audit.json"),
        "unresolved_global_sample_ids": list(audit.get("unresolved_global_sample_ids", []) or []),
        "unresolved_component_counts": dict(audit.get("unresolved_component_counts", {}) or {}),
        "review_package": review_package,
        "curation_instruction": (
            "Review the generated package, edit the version-controlled mock curation YAML, "
            "then rerun the same submit_precompute command. The changed curation hash creates "
            "a new immutable precompute version."
        ),
    }
    atomic_write_json(campaign.review_required_path, marker)
    print(f"[mock-precompute-finalize] REVIEW_REQUIRED: {campaign.review_required_path}", flush=True)


@timed_precompute("ready_publication")
def _write_ready(campaign, audit: dict) -> None:
    if campaign.review_required_path.exists():
        campaign.review_required_path.unlink()
    ready = {
        "schema_version": MOCK_PRECOMPUTE_READY_SCHEMA_VERSION,
        "status": "ready",
        "sample_count": campaign.total_images,
        "mock_randomness_base_seed": campaign.base_seed,
        "generation_sha256": campaign.generation_sha256,
        "materialization_contract_sha256": campaign.materialization_sha256,
        "materialized_root": str(campaign.materialized_root),
        "mge_cache_root": str(campaign.mge_cache_root),
        "mge_phase_contract_identity_sha256": current_mge_phase_contract_identity_sha256(
            campaign.materialized_root, cache_root=campaign.mge_cache_root
        ),
        "mge_index_sha256": mge_index_sha256(campaign.mge_cache_root),
        "precompute_audit": {
            "status": "pass",
            "certificate": str(campaign.audit_root / "host_center_audit.json"),
            "audit_identity_sha256": audit.get("audit_identity_sha256"),
        },
    }
    from utils.mge_cache_generation import certification_inventory, file_sha256
    ready["content_inventory"] = certification_inventory(campaign)
    candidate = campaign.ready_path.with_name("READY.pending.json")
    atomic_write_json(candidate, ready)
    validate_ready(campaign, ready_path=candidate)
    candidate.replace(campaign.ready_path)
    # Convenience pointer is published last and is never inference authority.
    atomic_write_json(campaign.precompute_root / "READY.json", {
        "schema": "mock-precompute-generation-pointer-v1", "status": "ready",
        "generation_ready_path": str(campaign.ready_path),
        "generation_ready_sha256": file_sha256(campaign.ready_path)})
    print(f"[mock-precompute-finalize] READY: {campaign.ready_path}", flush=True)


@timed_precompute("finalizer_total", exit_code=True)
def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = OmegaConf.to_container(OmegaConf.load(args.resolved_config), resolve=True)
    campaign = resolve_mock_campaign(cfg, repo_root=REPO_ROOT)
    from utils.mge_cache_generation import cache_lock, initialize_generation
    with cache_lock(campaign.precompute_version_root / ".materialization.lock", exclusive=False), \
         cache_lock(campaign.mge_cache_root / ".lifecycle.lock", exclusive=True):
        if campaign.ready_path.exists():
            validate_ready(campaign)
            print("[mock-precompute-finalize] certified generation is already complete", flush=True)
            return 0
        initialize_generation(campaign)
        return _main(cfg, campaign)


def _main(cfg, campaign) -> int:
    recovery = campaign.precompute_version_root / "ER_FIRST_CROSSING_RECOVERY.json"
    if recovery.exists():
        from scripts.mock_experiment.preflight_mock5000_er_recovery import verify_inventory
        verify_inventory(campaign.precompute_version_root)
    campaign.precompute_version_root.mkdir(parents=True, exist_ok=True)
    contract_path = campaign.precompute_version_root / "materialization_contract.json"
    contract = materialization_contract_payload(cfg, repo_root=REPO_ROOT)
    if contract_path.exists():
        if json.loads(contract_path.read_text()) != contract:
            raise RuntimeError(f"Physical materialization contract drift: {contract_path}")
    else:
        atomic_write_json(contract_path, contract)

    with precompute_timer("coverage_validation"):
        bundles = validate_materialized_coverage(
            campaign.materialized_root, expected_samples=campaign.total_images
        )
    run_nonfatal_postprocess(
        timed_precompute("population_summary")(render_population_summary), campaign.materialized_root,
        campaign.generation_root / "population_summary",
        expected_samples=campaign.total_images, root=campaign.precompute_version_root,
        mge_cache_root=campaign.mge_cache_root,
        stage="precompute_population_summary",
    )
    run_nonfatal_postprocess(
        timed_precompute("amplitude_review")(review_precompute_amplitudes), campaign.generation_root,
        campaign.generation_root / "population_summary" / "amplitude_review",
        expected_samples=campaign.total_images, require_ready=False,
        root=campaign.precompute_version_root, stage="precompute_amplitude_review",
    )
    _validate_cache(campaign)
    from utils.mock_full_reference import validate_full_references
    with precompute_timer("full_reference_validation"):
        validate_full_references(campaign)
    audit = _run_audit(campaign)
    if audit.get("status") == "review_required":
        review_package = _build_review_package(campaign, audit)
        _write_review_required(campaign, audit, review_package)
        print(
            f"[mock-precompute-finalize] COMPLETE status=review_required "
            f"samples={campaign.total_images} bundles={len(bundles)}",
            flush=True,
        )
        return 0

    _write_ready(campaign, audit)
    validate_ready(campaign)
    print(
        f"[mock-precompute-finalize] COMPLETE status=ready "
        f"samples={campaign.total_images} bundles={len(bundles)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
