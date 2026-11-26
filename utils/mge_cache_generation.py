"""Lifecycle, effective recipes and byte certification for mock MGE generations."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Mapping


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def cache_lock(path: Path, *, exclusive: bool, blocking: bool = False):
    """Advisory locks release on process exit; never unlink a lock inode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        try:
            fcntl.flock(handle.fileno(), mode | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise RuntimeError(f"Cache generation is in use; retry after the active job finishes: {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def effective_fit_payload(payload: Mapping, cache_root: Path) -> dict:
    """Apply the pinned generation recipe without changing shared input bytes."""
    out = dict(payload)
    path = Path(cache_root) / "operator_config.json"
    if path.is_file():
        out["operator_config"] = json.loads(path.read_text(encoding="utf-8"))
    return out


def validate_certified_physical_inputs(campaign) -> None:
    """A recipe refresh must not recertify rewritten shared physical inputs."""
    expected = {}
    for ready in sorted((campaign.precompute_version_root / "generations").glob("*/READY.json")):
        inventory = json.loads(ready.read_text()).get("content_inventory", {})
        for key, digest in inventory.items():
            if key.startswith(("materialized/", "curation/")) or key == "materialization_contract.json":
                if key in expected and expected[key] != digest:
                    raise RuntimeError(f"Certified physical generations disagree on {key}")
                expected[key] = digest
    for key, digest in expected.items():
        if file_sha256(campaign.precompute_version_root / key) != digest:
            raise RuntimeError(f"Certified physical input changed: {key}; restore it or use a new campaign")


def initialize_generation(campaign) -> None:
    from utils.mock_campaign import atomic_write_json
    from forward_operator.lens_light_mge import AMPLITUDE_MGE_CACHE_SCHEMA, load_persistent_lens_light_mge_result
    from forward_operator.lens_light_regularizer_mge import PROFILE_CACHE_SCHEMA, load_cached_profile_by_key

    campaign.mge_cache_root.mkdir(parents=True, exist_ok=True)
    path = campaign.mge_cache_root / "operator_config.json"
    # Array workers can initialize simultaneously, but share one immutable recipe.
    with cache_lock(campaign.generation_root / ".initialize.lock", exclusive=True, blocking=True):
        validate_certified_physical_inputs(campaign)
        if campaign.full_reference_config:
            from utils.mock_full_reference import full_reference_config_path
            reference_path = full_reference_config_path(campaign.mge_cache_root)
            if reference_path.exists():
                from utils.mge_precompute import stable_json_sha256
                if stable_json_sha256(json.loads(reference_path.read_text())) != stable_json_sha256(campaign.full_reference_config):
                    raise RuntimeError(f"Full-reference recipe drift: {reference_path}")
            else:
                atomic_write_json(reference_path, campaign.full_reference_config)
        if path.exists():
            from utils.mge_precompute import build_phase_contracts
            if build_phase_contracts({"operator_config": json.loads(path.read_text())}) != build_phase_contracts({"operator_config": campaign.operator_config}):
                raise RuntimeError(f"Generation recipe drift: {path}")
            return
        if campaign.full_reference_config:
            from utils.mock_full_reference import seed_full_reference_fits
            seed_full_reference_fits(campaign)
        for sibling in sorted((campaign.precompute_version_root / "generations").glob("*/mge_cache")):
            if sibling == campaign.mge_cache_root:
                continue
            ready = sibling.parent / "READY.json"
            certified = json.loads(ready.read_text()).get("content_inventory", {}) if ready.exists() else {}
            for kind, schema, loader in (("amplitude", AMPLITUDE_MGE_CACHE_SCHEMA, load_persistent_lens_light_mge_result),
                                          ("regularizer", PROFILE_CACHE_SCHEMA, load_cached_profile_by_key)):
                if kind == "regularizer" and campaign.full_reference_config:
                    continue
                source = sibling / kind / schema
                for entry in sorted(source.glob("*/*.json")):
                    # Only current, structurally valid content-addressed fits are reused.
                    try:
                        relative = str(entry.resolve().relative_to(campaign.precompute_version_root.resolve()))
                        if relative in certified and file_sha256(entry) != certified[relative]:
                            raise ValueError("Parent fit no longer matches its certified bytes")
                        loader(source, entry.stem)
                    except (ValueError, RuntimeError, OSError) as exc:
                        # A new generation may refit a corrupt product. The sealed
                        # source generation is preserved, and rejection is explicit.
                        import warnings
                        warnings.warn(f"Skipping invalid parent fit {entry}: {exc}", RuntimeWarning)
                        continue
                    target = campaign.mge_cache_root / kind / schema / entry.relative_to(source)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists():
                        if file_sha256(target) != file_sha256(entry):
                            raise RuntimeError(f"Conflicting immutable sidecars: {target}")
                        continue
                    try:
                        os.link(entry, target)
                    except OSError:
                        shutil.copy2(entry, target)
        atomic_write_json(path, campaign.operator_config)


def certification_inventory(campaign) -> dict[str, str]:
    """Bind exact inputs, manifests, fitted results and audit; exclude diagnostics."""
    from utils.mge_cache_index import load_mge_cache_index
    from utils.mock_campaign import materialized_bundle_paths
    from forward_operator.lens_light_mge import (
        AMPLITUDE_MGE_CACHE_SCHEMA, amplitude_cache_entry_path,
        load_persistent_lens_light_mge_result,
    )
    from forward_operator.lens_light_regularizer_mge import PROFILE_CACHE_SCHEMA, cache_entry_path
    index = load_mge_cache_index(campaign.mge_cache_root)
    paths = set(materialized_bundle_paths(campaign.materialized_root)) | set(index.manifest_paths)
    paths.add(campaign.mge_cache_root / "operator_config.json")
    paths.update(path.with_name("mock_measurement_selection.json") for path in materialized_bundle_paths(campaign.materialized_root))
    plan = campaign.materialized_root / "chunk_plan.json"
    if plan.exists():
        paths.add(plan)
    recovery = campaign.precompute_version_root / "ER_FIRST_CROSSING_RECOVERY.json"
    if recovery.exists():
        paths.add(recovery)
    paths.add(campaign.audit_root / "host_center_audit.json")
    paths.add(campaign.precompute_version_root / "materialization_contract.json")
    paths.update((campaign.precompute_version_root / "curation").glob("*.yaml"))
    for row in index.samples.values():
        for kind, schema, path_for in (("amplitude", AMPLITUDE_MGE_CACHE_SCHEMA, amplitude_cache_entry_path),
                                       ("regularizer", PROFILE_CACHE_SCHEMA, cache_entry_path)):
            if kind not in index.required_phases:
                continue
            key = row.get(kind + "_cache_key")
            if not key:
                raise RuntimeError(f"Certification lacks {kind} sidecar key")
            paths.add(path_for(campaign.mge_cache_root / kind / schema, key))
            if kind == 'amplitude':
                selected=load_persistent_lens_light_mge_result(campaign.mge_cache_root/kind/schema,key)
                if selected is None:
                    raise RuntimeError('Missing selected amplitude sidecar')
                for attempt in selected.get('aperture_attempts', []):
                    paths.add(amplitude_cache_entry_path(campaign.mge_cache_root/kind/schema,attempt['fit_cache_key']))
    from utils.mock_full_reference import reference_inventory_paths
    paths.update(reference_inventory_paths(campaign))
    root = campaign.precompute_version_root.resolve()
    inventory = {}
    for path in sorted(paths):
        try:
            relative = path.resolve().relative_to(root)
        except ValueError as exc:
            raise RuntimeError(f"Certification path escapes its physical version: {path}") from exc
        inventory[str(relative)] = file_sha256(path)
    return inventory


def validate_inventory(campaign, inventory: Mapping) -> None:
    current = certification_inventory(campaign)
    if dict(inventory) != current:
        changed = sorted(key for key in set(inventory) | set(current) if inventory.get(key) != current.get(key))
        raise RuntimeError(f"Certified cache contents changed; keep this generation sealed and rebuild: {changed[:8]}")
