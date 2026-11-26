#!/usr/bin/env python3
"""Read-only strict preflight for one manifest-indexed MGE campaign cache."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forward_operator.lens_light_mge import (  # noqa: E402
    AMPLITUDE_MGE_CACHE_SCHEMA,
    load_persistent_lens_light_mge_result,
)
from forward_operator.lens_light_regularizer_mge import (  # noqa: E402
    PROFILE_CACHE_SCHEMA,
    load_cached_profile_by_key,
)
from utils.mge_cache_index import load_mge_cache_index  # noqa: E402
from utils.mge_precompute import (  # noqa: E402
    assess_bundle_phase_currentness,
    load_mge_fit_inputs,
)
from utils.mock_campaign import validate_materialized_coverage  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    parser.add_argument("--materialized-root", type=Path, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--expected-randomness-policy", default=None)
    parser.add_argument("--expected-base-seed", type=int, default=None)
    parser.add_argument("--max-errors", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.expected_samples <= 0:
        raise ValueError("--expected-samples must be positive")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")

    index = load_mge_cache_index(args.cache_root)
    expected = set(range(args.start_index, args.start_index + args.expected_samples))
    actual = set(int(value) for value in index.samples)
    missing_manifest_ids = sorted(expected - actual)
    unexpected_ids = sorted(actual - expected)

    regularizer_dir = index.cache_root / "regularizer" / PROFILE_CACHE_SCHEMA
    amplitude_dir = index.cache_root / "amplitude" / AMPLITUDE_MGE_CACHE_SCHEMA
    missing_keys = {"regularizer": [], "amplitude": []}
    invalid_sidecars = {"regularizer": [], "amplitude": []}
    valid = Counter()

    for sample_id in sorted(expected & actual):
        row = index.samples[sample_id]
        for phase in index.required_phases:
            key = row.get(f"{phase}_cache_key")
            if not key:
                missing_keys[phase].append(sample_id)
                continue
            try:
                if phase == "regularizer":
                    result = load_cached_profile_by_key(regularizer_dir, str(key))
                else:
                    result = load_persistent_lens_light_mge_result(amplitude_dir, str(key))
            except Exception as exc:
                invalid_sidecars[phase].append((sample_id, str(key), str(exc)))
                continue
            if result is None:
                missing_keys[phase].append(sample_id)
            else:
                valid[phase] += 1

    bad_provenance = []
    for manifest_path in index.manifest_paths:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        policy = manifest.get("mock_randomness_policy")
        base_seed = manifest.get("mock_randomness_base_seed")
        if args.expected_randomness_policy is not None and str(policy) != str(args.expected_randomness_policy):
            bad_provenance.append(
                {"manifest": str(manifest_path), "mock_randomness_policy": policy, "mock_randomness_base_seed": base_seed}
            )
            continue
        if args.expected_base_seed is not None and (base_seed is None or int(base_seed) != int(args.expected_base_seed)):
            bad_provenance.append(
                {"manifest": str(manifest_path), "mock_randomness_policy": policy, "mock_randomness_base_seed": base_seed}
            )

    print("Indexed MGE campaign preflight")
    print("------------------------------")
    print(f"cache_root:                    {index.cache_root}")
    print(f"manifests:                     {len(index.manifest_paths)}")
    print(f"expected samples:              {len(expected)}")
    print(f"manifest indexed:              {len(expected & actual)} / {len(expected)}")
    print(f"requested raw phases:          {','.join(index.required_phases)}")
    if "regularizer" in index.required_phases:
        print(f"regularizer sidecars valid:    {valid['regularizer']} / {len(expected)}")
    print(f"amplitude sidecars valid:      {valid['amplitude']} / {len(expected)}")
    print(f"missing manifest IDs:          {len(missing_manifest_ids)}")
    print(f"missing regularizer entries:   {len(missing_keys['regularizer'])}")
    print(f"missing amplitude entries:     {len(missing_keys['amplitude'])}")
    print(f"invalid regularizer sidecars:  {len(invalid_sidecars['regularizer'])}")
    print(f"invalid amplitude sidecars:    {len(invalid_sidecars['amplitude'])}")
    stale_phase_records = []
    if args.materialized_root is not None:
        bundle_paths = validate_materialized_coverage(
            args.materialized_root,
            expected_samples=args.expected_samples,
            start_index=args.start_index,
        )
        for bundle_path in bundle_paths:
            payload = load_mge_fit_inputs(bundle_path)
            _descriptors, decisions, _prior = assess_bundle_phase_currentness(
                payload, cache_root=index.cache_root
            )
            for phase, (current, reason) in decisions.items():
                if not current:
                    stale_phase_records.append(
                        {
                            "bundle": str(bundle_path),
                            "phase": str(phase),
                            "reason": str(reason),
                        }
                    )

    print(f"bad manifest provenance:       {len(bad_provenance)}")
    print(f"unexpected indexed IDs:        {len(unexpected_ids)}")
    if args.materialized_root is not None:
        print(f"stale current phase records:   {len(stale_phase_records)}")

    errors = []
    if missing_manifest_ids:
        errors.append(f"missing manifest IDs: {missing_manifest_ids[:args.max_errors]}")
    for phase in index.required_phases:
        if missing_keys[phase]:
            errors.append(f"missing {phase} entries: {missing_keys[phase][:args.max_errors]}")
        if invalid_sidecars[phase]:
            errors.append(f"invalid {phase} sidecars: {invalid_sidecars[phase][:args.max_errors]}")
    if bad_provenance:
        errors.append(f"manifest provenance mismatch: {bad_provenance[:args.max_errors]}")
    if unexpected_ids:
        errors.append(f"unexpected indexed IDs: {unexpected_ids[:args.max_errors]}")
    if stale_phase_records:
        errors.append(
            f"stale current MGE phase records: {stale_phase_records[:args.max_errors]}"
        )
    if errors:
        print("NOT READY FOR INFERENCE")
        for message in errors:
            print(f"  - {message}")
        raise SystemExit(5)
    print("READY FOR INFERENCE")


if __name__ == "__main__":
    main()
