#!/usr/bin/env python3
"""Inspect an already-composed mock workflow config for shell/Python orchestration."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import shlex
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

with redirect_stdout(sys.stderr):
    from omegaconf import OmegaConf
    from utils.mock_campaign import resolved_config_sha256, resolve_mock_campaign, validate_ready


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolved-config", type=Path, required=True)
    parser.add_argument("--format", choices=("json", "shell", "sha256"), default="json")
    parser.add_argument("--require-ready", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    # stdout is a machine-readable interface; dependency diagnostics use stderr.
    with redirect_stdout(sys.stderr):
        cfg = OmegaConf.to_container(OmegaConf.load(args.resolved_config), resolve=True)
        campaign = resolve_mock_campaign(cfg, repo_root=REPO_ROOT)
        ready = validate_ready(campaign) if args.require_ready else None
        config_sha256 = resolved_config_sha256(cfg)
    payload = {
        "resolved_config_sha256": config_sha256,
        "total_images": campaign.total_images,
        "batch_size": campaign.inference_batch_size,
        "num_runs": campaign.num_runs,
        "base_seed": campaign.base_seed,
        "campaign_root": str(campaign.campaign_root),
        "precompute_root": str(campaign.precompute_root),
        "precompute_version_root": str(campaign.precompute_version_root),
        "materialized_root": str(campaign.materialized_root),
        "mge_cache_root": str(campaign.mge_cache_root),
        "audit_root": str(campaign.audit_root),
        "generation_root": str(campaign.generation_root),
        "generation_sha256": campaign.generation_sha256,
        "ready_path": str(campaign.ready_path),
        "inference_root": str(campaign.inference_root),
        "materialization_contract_sha256": campaign.materialization_sha256,
        "inference_contract_sha256": campaign.inference_sha256,
        "ready": ready,
    }
    if args.format == "json":
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    if args.format == "sha256":
        print(config_sha256)
        return 0
    names = {
        "MOCK_RESOLVED_CONFIG_SHA256": config_sha256,
        "MOCK_TOTAL_IMAGES": payload["total_images"],
        "MOCK_BATCH_SIZE": payload["batch_size"],
        "MOCK_NUM_RUNS": payload["num_runs"],
        "MOCK_RUN_SHARDING": str(bool(cfg.get("run_execution", {}).get("parallel", {}).get("enabled", False))).lower(),
        "MOCK_BASE_SEED": payload["base_seed"],
        "MOCK_CAMPAIGN_ROOT": payload["campaign_root"],
        "MOCK_PRECOMPUTE_ROOT": payload["precompute_root"],
        "MOCK_PRECOMPUTE_VERSION_ROOT": payload["precompute_version_root"],
        "MOCK_MATERIALIZED_ROOT": payload["materialized_root"],
        "MOCK_MGE_CACHE_ROOT": payload["mge_cache_root"],
        "MOCK_AUDIT_ROOT": payload["audit_root"],
        "MOCK_READY_PATH": payload["ready_path"],
        "MOCK_INFERENCE_ROOT": payload["inference_root"],
        "MOCK_MATERIALIZATION_SHA256": payload["materialization_contract_sha256"],
        "MOCK_INFERENCE_SHA256": payload["inference_contract_sha256"],
    }
    for key, value in names.items():
        print(f"{key}={shlex.quote(str(value))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
