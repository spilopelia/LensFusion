"""Manifest-indexed lookup for precomputed MGE sidecars.

Large synthetic campaigns own stable logical sample IDs.  Their precompute
manifests map those IDs to immutable content-addressed sidecars.  Inference can
therefore resolve a sidecar by sample identity first, while retaining exact
content hashes in the sidecars/manifests as provenance rather than requiring a
bitwise-identical regenerated tensor merely to discover the key.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping

from forward_operator.lens_light_mge import AMPLITUDE_MGE_CACHE_SCHEMA, amplitude_cache_entry_path
from forward_operator.lens_light_regularizer_mge import PROFILE_CACHE_SCHEMA, cache_entry_path
from utils.mge_precompute import stable_json_sha256

MGE_PRECOMPUTE_MANIFEST_SCHEMA_VERSION = 3
MGE_PRECOMPUTE_CONTRACT = "mock5000-mge-precompute-contract-v1"


@dataclass(frozen=True)
class MGECacheIndex:
    cache_root: Path
    samples: Mapping[int, Mapping[str, Any]]
    manifest_paths: tuple[Path, ...]
    fit_contract_sha256: Mapping[str, str]
    required_phases: tuple[str, ...] = ("regularizer", "amplitude")

    def sample(self, global_sample_index: int) -> Mapping[str, Any] | None:
        return self.samples.get(int(global_sample_index))


def _validated_phase_record(manifest: Mapping[str, Any], phase: str, path: Path) -> Mapping[str, Any]:
    phases = manifest.get("phases", {}) or {}
    record = phases.get(phase)
    if not isinstance(record, Mapping):
        raise RuntimeError(f"MGE manifest {path} has no {phase!r} phase record")
    if str(record.get("status", "")).lower() != "complete":
        raise RuntimeError(f"MGE manifest {path} phase {phase!r} is not complete")
    contract = record.get("fit_contract")
    digest = record.get("fit_contract_sha256")
    if not isinstance(contract, Mapping) or not digest:
        raise RuntimeError(f"MGE manifest {path} phase {phase!r} lacks a fit contract")
    actual = stable_json_sha256(contract)
    if actual != str(digest):
        raise RuntimeError(
            f"MGE manifest {path} phase {phase!r} fit-contract hash is corrupt: "
            f"stored={digest} actual={actual}"
        )
    return record



def load_mge_cache_index(cache_root: Path) -> MGECacheIndex:
    """Load and structurally validate schema-v3 precompute manifests.

    The manifest is an authoritative logical-sample -> sidecar-key index for
    precomputed campaigns.  This low-level loader verifies schema and stored
    fit-contract hashes for internal integrity/provenance only; it deliberately
    does not construct the current operator.  Generic precompute/READY currentness
    is checked separately through ``utils.mge_precompute`` and
    ``utils.mock_campaign`` before inference is submitted.
    """

    root = Path(cache_root).expanduser().resolve()
    manifest_dir = root / "manifests"
    paths = tuple(sorted(manifest_dir.glob("chunk_start*_n*.json")))
    if not paths:
        raise RuntimeError(f"No schema-v3 MGE manifests found under {manifest_dir}")

    from utils.mock_full_reference import required_mge_phases
    required_phases = required_mge_phases(root)
    samples: Dict[int, Dict[str, Any]] = {}
    observed_contract_hashes: Dict[str, str] = {}
    for path in paths:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if int(manifest.get("schema_version", -1)) != MGE_PRECOMPUTE_MANIFEST_SCHEMA_VERSION:
            raise RuntimeError(
                f"MGE manifest {path} uses schema {manifest.get('schema_version')!r}; "
                f"schema {MGE_PRECOMPUTE_MANIFEST_SCHEMA_VERSION} is required for indexed lookup"
            )
        if manifest.get("manifest_contract") != MGE_PRECOMPUTE_CONTRACT:
            raise RuntimeError(f"MGE manifest {path} has unsupported manifest contract")
        if manifest.get("regularizer_cache_schema") != PROFILE_CACHE_SCHEMA:
            raise RuntimeError(f"MGE manifest {path} regularizer schema does not match current code")
        if manifest.get("amplitude_cache_schema") != AMPLITUDE_MGE_CACHE_SCHEMA:
            raise RuntimeError(f"MGE manifest {path} amplitude schema does not match current code")

        if tuple(manifest.get("required_phases", ("regularizer", "amplitude"))) != required_phases:
            raise RuntimeError(f"MGE manifest {path} phase selection differs from the generation recipe")
        phase_records = {
            phase: _validated_phase_record(manifest, phase, path)
            for phase in required_phases
        }
        for phase, record in phase_records.items():
            digest = str(record["fit_contract_sha256"])
            prior = observed_contract_hashes.setdefault(phase, digest)
            if prior != digest:
                raise RuntimeError(
                    f"MGE cache root mixes {phase} fit contracts: {prior} vs {digest} in {path}"
                )

        start_idx = int(manifest.get("start_idx", -1))
        num_images = int(manifest.get("num_images", -1))
        if start_idx < 0 or num_images <= 0:
            raise RuntimeError(f"MGE manifest {path} has invalid sample range")
        for row in list(manifest.get("samples", []) or []):
            if not isinstance(row, Mapping) or row.get("global_sample_index") is None:
                continue
            sample_id = int(row["global_sample_index"])
            if not (start_idx <= sample_id < start_idx + num_images):
                raise RuntimeError(
                    f"MGE manifest {path} contains sample {sample_id} outside its declared range"
                )
            amplitude_key = row.get("amplitude_cache_key")
            regularizer_key = row.get("regularizer_cache_key")
            record = {
                "global_sample_index": sample_id,
                "amplitude_cache_key": None if not amplitude_key else str(amplitude_key),
                "regularizer_cache_key": None if not regularizer_key else str(regularizer_key),
                "manifest_path": str(path),
            }
            if phase_records["amplitude"]["fit_contract"].get("foreground_mask_policy") is not None:
                state = row.get("observation_center")
                if not isinstance(state, Mapping):
                    raise RuntimeError(f"MGE manifest {path} sample {sample_id} has no persisted observation centre")
                centre = state.get("center_yx")
                shape = state.get("shape_hw")
                metadata = state.get("metadata")
                gt_policy = isinstance(metadata, Mapping) and metadata.get("center_mode") == "mock_gt_lens_light"
                provenance_valid = (isinstance(metadata, Mapping) and (
                    (gt_policy and metadata.get("truth_assisted") is True
                     and metadata.get("center_search_performed") is False)
                    or (not gt_policy and isinstance(metadata.get("foreground_support"), list)
                        and len(metadata["foreground_support"]) == 1
                        and isinstance(metadata["foreground_support"][0], Mapping))))
                if (not isinstance(centre, list) or len(centre) != 1
                        or not isinstance(centre[0], list) or len(centre[0]) != 2
                        or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in centre[0])
                        or not isinstance(shape, list) or len(shape) != 2
                        or not all(isinstance(v, int) and v > 0 for v in shape)
                        or not provenance_valid):
                    raise RuntimeError(f"MGE manifest {path} sample {sample_id} has invalid observation-centre state")
                record["observation_center"] = dict(state)
            previous = samples.get(sample_id)
            if previous is not None and (
                previous.get("amplitude_cache_key") != record["amplitude_cache_key"]
                or previous.get("regularizer_cache_key") != record["regularizer_cache_key"]
                or previous.get("observation_center") != record.get("observation_center")
            ):
                raise RuntimeError(
                    f"Conflicting MGE manifest mappings for global sample {sample_id}: "
                    f"{previous.get('manifest_path')} vs {path}"
                )
            samples[sample_id] = record

    return MGECacheIndex(
        cache_root=root,
        samples=samples,
        manifest_paths=paths,
        fit_contract_sha256=observed_contract_hashes,
        required_phases=required_phases,
    )


def validate_indexed_sidecar_paths(index: MGECacheIndex) -> Dict[str, list[int]]:
    """Return missing indexed sidecar IDs without fitting or modifying caches."""

    missing = {"regularizer": [], "amplitude": []}
    regularizer_dir = index.cache_root / "regularizer" / PROFILE_CACHE_SCHEMA
    amplitude_dir = index.cache_root / "amplitude" / AMPLITUDE_MGE_CACHE_SCHEMA
    for sample_id, row in sorted(index.samples.items()):
        rkey = row.get("regularizer_cache_key")
        akey = row.get("amplitude_cache_key")
        if "regularizer" in index.required_phases and (not rkey or not cache_entry_path(regularizer_dir, str(rkey)).is_file()):
            missing["regularizer"].append(int(sample_id))
        if not akey or not amplitude_cache_entry_path(amplitude_dir, str(akey)).is_file():
            missing["amplitude"].append(int(sample_id))
    return missing
