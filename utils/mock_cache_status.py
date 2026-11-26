"""Read-only explanation of physical, fit, reference and audit currentness."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping


def field_differences(saved, current, prefix="") -> list[dict]:
    if isinstance(saved, Mapping) and isinstance(current, Mapping):
        return [change for key in sorted(set(saved) | set(current))
                for change in field_differences(saved.get(key), current.get(key),
                                               f"{prefix}.{key}" if prefix else str(key))]
    if isinstance(saved, (list, tuple)) and isinstance(current, (list, tuple)) and len(saved) == len(current):
        return [change for i, (a, b) in enumerate(zip(saved, current))
                for change in field_differences(a, b, f"{prefix}[{i}]" )]
    return [] if saved == current else [{"field": prefix, "saved": saved, "current": current}]


def explain_mock_cache(campaign, config, *, repo_root: Path, compare_generation: Path | None = None):
    from utils.mock_campaign import materialization_contract_payload, validate_materialized_coverage, validate_ready
    from utils.mge_precompute import load_mge_fit_inputs, build_phase_contracts, assess_bundle_phase_currentness
    from utils.mge_cache_generation import effective_fit_payload

    out = {"schema": "mock-cache-status-v1", "physical_version": str(campaign.precompute_version_root),
           "generation": str(campaign.generation_root), "ready_path": str(campaign.ready_path),
           "actions": [], "differences": [], "chunks": []}
    def action(value):
        if value not in out["actions"]:
            out["actions"].append(value)
    contract = campaign.precompute_version_root / "materialization_contract.json"
    if contract.exists():
        diff = field_differences(json.loads(contract.read_text()), materialization_contract_payload(config, repo_root=repo_root), "physical_inputs")
        out["differences"].extend(diff)
        if diff:
            action("rematerialize")
    try:
        bundles = validate_materialized_coverage(campaign.materialized_root, expected_samples=campaign.total_images)
    except (ValueError, RuntimeError, OSError) as exc:
        action("rematerialize")
        out["input_error"] = str(exc)
        out["status"] = "stale"
        return out
    current_contracts, _ = build_phase_contracts({"operator_config": campaign.operator_config})
    baseline = compare_generation
    if baseline is None and not campaign.mge_cache_root.is_dir():
        pointer = campaign.precompute_root / "READY.json"
        if pointer.exists():
            record = json.loads(pointer.read_text())
            if record.get("schema") == "mock-precompute-generation-pointer-v1":
                baseline = Path(record["generation_ready_path"]).parent
    root = campaign.mge_cache_root if baseline is None else Path(baseline) / "mge_cache"
    manifests = sorted((root / "manifests").glob("*.json"))
    persisted = json.loads(manifests[0].read_text()).get("phases", {}) if manifests else {}
    explained_contracts = False
    for bundle in bundles:
        payload = load_mge_fit_inputs(bundle)
        current = dict(payload, operator_config=campaign.operator_config)
        saved = effective_fit_payload(payload, root)
        old_contracts, _ = build_phase_contracts(saved)
        if not explained_contracts:
            for phase in (("amplitude",) if campaign.full_reference_config else ("regularizer","amplitude")):
                for field in current_contracts[phase]:
                    prior_value = persisted.get(phase, {}).get(field, old_contracts[phase].get(field))
                    diff = field_differences(prior_value, current_contracts[phase][field], f"{phase}.{field}")
                    out["differences"].extend(diff)
                    if diff:
                        action("recalibrate" if field == "reference_contract" else "refit")
            explained_contracts = True
        _, decisions, _ = assess_bundle_phase_currentness(current, cache_root=campaign.mge_cache_root)
        out["chunks"].append({"bundle": str(bundle), "phases": {
            phase: {"current": ok, "reason": reason} for phase, (ok, reason) in decisions.items()}})
        for phase, (ok, reason) in decisions.items():
            if not ok:
                # A fresh cap-only generation has no manifest yet, but owns reusable raw fits.
                only_reference = out["differences"] and all("reference_contract" in row["field"] for row in out["differences"])
                action("recalibrate" if reason == "reference_contract_changed" or only_reference else "refit")
    if not campaign.ready_path.exists():
        action("reaudit")
    else:
        try:
            validate_ready(campaign)
        except (ValueError, RuntimeError, OSError) as exc:
            out["ready_error"] = str(exc)
            action("reaudit")
            if "contents changed" in str(exc):
                out["rebuild_instruction"] = "Restore certified bytes or increment mge_cache.generation_revision; never refresh this sealed generation."
    if not (campaign.generation_root / "population_summary" / "population.csv").exists():
        action("regenerate_diagnostics")
    out["status"] = "ready" if not [a for a in out["actions"] if a != "regenerate_diagnostics"] else "stale"
    return out
