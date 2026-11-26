"""Offline MGE precompute payload helpers.

The GPU materialization stage writes one CPU-only bundle per canonical mock
chunk.  CPU workers later consume that bundle and populate the same persistent
MGE caches used by inference.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

import torch

from forward_operator import get_operator
from forward_operator.lens_light_mge import (
    AMPLITUDE_MGE_CACHE_SCHEMA,
    AMPLITUDE_REFERENCE_POLICY,
    load_persistent_lens_light_mge_result,
)
from forward_operator.lens_light_regularizer_mge import (
    PROFILE_CACHE_SCHEMA,
    load_cached_profile_by_key,
)
from forward_operator.lensed_source_masks import LensedSourceMaskBundle
from forward_operator.mge_cache_contracts import build_operator_mge_phase_contracts

MGE_FIT_INPUTS_SCHEMA = "mock5000-mge-fit-inputs-v2"


def stable_json_sha256(value: Any) -> str:
    """Return a stable SHA-256 for a JSON-compatible semantic contract."""

    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def tensor_content_sha256(
    value: Any,
    *,
    dtype: torch.dtype | None = None,
) -> str:
    """Hash canonical CPU tensor content without unrelated Python metadata."""

    tensor = torch.as_tensor(value).detach().cpu()
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    tensor = tensor.contiguous()
    array = tensor.numpy()
    digest = hashlib.sha256()
    digest.update(str(tuple(array.shape)).encode("ascii"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def atomic_torch_save(payload: Mapping[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        torch.save(dict(payload), tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def load_mge_fit_inputs(path: Path) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"MGE fit-input bundle must be a mapping: {path}")
    if payload.get("schema") != MGE_FIT_INPUTS_SCHEMA:
        raise ValueError(
            f"Unsupported MGE fit-input schema {payload.get('schema')!r} in {path}"
        )
    return payload



def _normalized_psf_batch(value: Any) -> torch.Tensor:
    psf = torch.as_tensor(value, dtype=torch.float32).detach().cpu()
    if psf.ndim < 2:
        raise ValueError(f"Materialized PSF must have spatial dimensions, got {tuple(psf.shape)}")
    totals = psf.sum(dim=(-2, -1), keepdim=True)
    if bool((~torch.isfinite(totals)).any()) or bool((totals <= 0).any()):
        raise ValueError("Materialized PSF contains a non-finite/non-positive normalization")
    return (psf / totals).contiguous()


def _phase_curation_payload(payload: Mapping[str, Any], phase: str) -> list[dict[str, Any]]:
    rows = list(payload.get("mock_curation_rows", []) or [])
    if not rows:
        return []
    section = "regularizer_mge" if phase == "regularizer" else "amplitude_mge"
    out = []
    for raw in rows:
        row = dict(raw)
        out.append(
            {
                "kappa_stream_index": row.get("kappa_stream_index"),
                "lens_light_stream_index": row.get("lens_light_stream_index"),
                "light_center": dict(row.get("light_center", {}) or {}),
                "mge": dict(row.get(section, {}) or {}),
            }
        )
    return out


def build_phase_input_fingerprint(
    payload: Mapping[str, Any],
    phase: str,
    *,
    regularizer_source_mode: str,
) -> str:
    """Fingerprint scientific materialized inputs consumed by one MGE phase."""

    if phase not in {"regularizer", "amplitude"}:
        raise ValueError(f"Unknown MGE precompute phase {phase!r}")
    fields: dict[str, Any] = {
        "input_schema": str(payload.get("schema")),
        "global_sample_indices": tensor_content_sha256(
            payload["global_sample_indices"], dtype=torch.int64
        ),
        "light_center_yx": tensor_content_sha256(
            payload["light_center_yx"], dtype=torch.float32
        ),
        "reviewed_light_exclusion_mask": tensor_content_sha256(
            payload["reviewed_light_exclusion_mask"], dtype=torch.uint8
        ),
    }
    if payload.get("operator_config", {}).get("foreground_mask_policy") is not None:
        state = payload.get("observation_center")
        if state is None:
            raise ValueError("foreground mask policy requires persisted observation centre")
        fields["observation_center"] = tensor_content_sha256(state["center_yx"], dtype=torch.float32)
        fields["foreground_mask_policy"] = stable_json_sha256(payload["operator_config"]["foreground_mask_policy"])
    curation = _phase_curation_payload(payload, phase)
    if curation:
        fields["mock_curation"] = stable_json_sha256(curation)

    bundle = LensedSourceMaskBundle.from_state_dict(payload["mask_bundle"])
    common_mask_fields = {
        "arc_pixels": tensor_content_sha256(bundle.arc_pixels, dtype=torch.uint8),
        "valid_pixel_mask": tensor_content_sha256(
            bundle.valid_pixel_mask, dtype=torch.uint8
        ),
    }
    if phase == "amplitude":
        fields.update(
            {
                "measurement": tensor_content_sha256(
                    payload["measurement"], dtype=torch.float32
                ),
                "noise_sigma": tensor_content_sha256(
                    payload["noise_sigma"], dtype=torch.float32
                ),
                "normalized_psf": tensor_content_sha256(
                    _normalized_psf_batch(payload["psf"]), dtype=torch.float32
                ),
                **common_mask_fields,
            }
        )
        return stable_json_sha256(fields)

    source_mode = str(regularizer_source_mode).strip().lower()
    if source_mode == "auto":
        source_mode = "host_lens_light"
    fields.update(
        {
            "regularizer_source_mode": source_mode,
            "noise_sigma": tensor_content_sha256(
                payload["noise_sigma"], dtype=torch.float32
            ),
            "psf": tensor_content_sha256(payload["psf"], dtype=torch.float32),
            "arc_ring": tensor_content_sha256(bundle.arc_ring, dtype=torch.uint8),
            **common_mask_fields,
        }
    )
    if bundle.host_lens_light_image is None:
        raise ValueError("Regularizer MGE materialized bundle is missing host_lens_light_image")
    fields["host_lens_light_image"] = tensor_content_sha256(
        bundle.host_lens_light_image, dtype=torch.float32
    )
    if source_mode in {"observation", "measurement_arc_excluded"} or payload.get("operator_config", {}).get("foreground_mask_policy") is not None:
        fields["measurement"] = tensor_content_sha256(
            payload["measurement"], dtype=torch.float32
        )
    elif source_mode not in {"host_lens_light", "measurement_arc_excluded"}:
        fields["measurement"] = tensor_content_sha256(
            payload["measurement"], dtype=torch.float32
        )
    return stable_json_sha256(fields)


def build_phase_contracts(payload: Mapping[str, Any]) -> tuple[dict[str, dict], str]:
    """Resolve phase contracts from the same operator config used by CPU workers."""

    cfg = dict(payload["operator_config"])
    cfg["device"] = "cpu"
    op = get_operator(**cfg)
    return build_operator_mge_phase_contracts(op)


def build_current_phase_descriptor(
    phase: str,
    *,
    contracts: Mapping[str, Mapping[str, Any]],
    input_fingerprint: str,
) -> dict[str, Any]:
    fit_contract = dict(contracts[phase]["fit_contract"])
    descriptor: dict[str, Any] = {
        "cache_schema": (
            PROFILE_CACHE_SCHEMA if phase == "regularizer" else AMPLITUDE_MGE_CACHE_SCHEMA
        ),
        "fit_contract": fit_contract,
        "fit_contract_sha256": stable_json_sha256(fit_contract),
        "input_fingerprint": str(input_fingerprint),
    }
    if phase == "amplitude":
        reference_contract = dict(contracts[phase]["reference_contract"])
        descriptor.update(
            {
                "reference_policy": AMPLITUDE_REFERENCE_POLICY,
                "reference_contract": reference_contract,
                "reference_contract_sha256": stable_json_sha256(reference_contract),
            }
        )
    return descriptor


def phase_resume_decision(
    phase: str,
    prior_info: Any,
    current: Mapping[str, Any],
) -> tuple[bool, str]:
    """Return ``(can_skip, reason)`` for one manifest phase contract/input state."""

    if not isinstance(prior_info, Mapping):
        return False, "missing_phase"
    if prior_info.get("status") != "complete":
        return False, "phase_incomplete"
    if prior_info.get("cache_schema") != current["cache_schema"]:
        return False, "cache_schema_changed"
    prior_contract = prior_info.get("fit_contract")
    prior_contract_hash = prior_info.get("fit_contract_sha256")
    prior_input = prior_info.get("input_fingerprint")
    if not isinstance(prior_contract, Mapping) or not prior_contract_hash or not prior_input:
        return False, "legacy_manifest_missing_contract"
    if stable_json_sha256(prior_contract) != str(prior_contract_hash):
        return False, "manifest_fit_contract_corrupt"
    if str(prior_contract_hash) != str(current["fit_contract_sha256"]):
        return False, "fit_contract_changed"
    if str(prior_input) != str(current["input_fingerprint"]):
        return False, "materialized_inputs_changed"
    if phase == "amplitude":
        if prior_info.get("reference_policy") != current["reference_policy"]:
            return False, "reference_policy_changed"
        prior_reference = prior_info.get("reference_contract")
        prior_reference_hash = prior_info.get("reference_contract_sha256")
        if not isinstance(prior_reference, Mapping) or not prior_reference_hash:
            return False, "legacy_manifest_missing_reference_contract"
        if stable_json_sha256(prior_reference) != str(prior_reference_hash):
            return False, "manifest_reference_contract_corrupt"
        if str(prior_reference_hash) != str(current["reference_contract_sha256"]):
            return False, "reference_contract_changed"
    return True, "contract_and_inputs_match"


def resolve_prior_phases(prior: Mapping[str, Any]) -> dict[str, dict]:
    """Return prior phase records without granting legacy records skip authority."""

    phases = dict(prior.get("phases", {}) or {})
    if phases:
        return phases
    if str(prior.get("status", "")).strip().lower() != "complete":
        return {}
    migrated: dict[str, dict] = {}
    if prior.get("regularizer_cache_schema") == PROFILE_CACHE_SCHEMA:
        migrated["regularizer"] = {
            "status": "complete",
            "cache_schema": PROFILE_CACHE_SCHEMA,
            "migrated_from_legacy_manifest": True,
        }
    return migrated


def current_phase_descriptors(payload: Mapping[str, Any], *, phases=("regularizer", "amplitude")) -> dict[str, dict[str, Any]]:
    """Build current regularizer/amplitude descriptors for one materialized bundle."""

    contracts, regularizer_source_mode = build_phase_contracts(payload)
    descriptors: dict[str, dict[str, Any]] = {}
    for phase in phases:
        descriptors[phase] = build_current_phase_descriptor(
            phase,
            contracts=contracts,
            input_fingerprint=build_phase_input_fingerprint(
                payload,
                phase,
                regularizer_source_mode=regularizer_source_mode,
            ),
        )
    return descriptors


def current_phase_contract_identity_sha256(payload: Mapping[str, Any]) -> str:
    """Hash the current code-owned MGE recipe/reference contracts, excluding inputs."""

    contracts, regularizer_source_mode = build_phase_contracts(payload)
    return phase_contract_identity_sha256(contracts, regularizer_source_mode)


def phase_contract_identity_sha256(contracts: Mapping[str, Mapping[str, Any]],
                                  regularizer_source_mode: str) -> str:
    """Hash explicit phase contracts, also used to verify migration provenance."""
    amplitude_fit = dict(contracts["amplitude"]["fit_contract"])
    amplitude_reference = dict(contracts["amplitude"]["reference_contract"])
    identity = {
        "regularizer_source_mode": str(regularizer_source_mode),
        "amplitude": {
            "cache_schema": AMPLITUDE_MGE_CACHE_SCHEMA,
            "fit_contract_sha256": stable_json_sha256(amplitude_fit),
            "reference_policy": AMPLITUDE_REFERENCE_POLICY,
            "reference_contract_sha256": stable_json_sha256(amplitude_reference),
        },
    }
    if "regularizer" in contracts:
        identity["regularizer"] = {
            "cache_schema": PROFILE_CACHE_SCHEMA,
            "fit_contract_sha256": stable_json_sha256(dict(contracts["regularizer"]["fit_contract"])),
        }
    return stable_json_sha256(identity)


def manifest_path_for_payload(payload: Mapping[str, Any], cache_root: Path) -> Path:
    start_idx = int(payload["start_idx"])
    count = int(payload["num_images"])
    return Path(cache_root).expanduser().resolve() / "manifests" / (
        f"chunk_start{start_idx:06d}_n{count:06d}.json"
    )


def _phase_sidecars_current(
    phase: str,
    *,
    samples: Any,
    cache_root: Path,
    expected_sample_ids: list[int],
) -> tuple[bool, str]:
    rows = [row for row in list(samples or []) if isinstance(row, Mapping)]
    by_id = {
        int(row["global_sample_index"]): row
        for row in rows
        if row.get("global_sample_index") is not None
    }
    if sorted(by_id) != sorted(expected_sample_ids):
        return False, "manifest_sample_coverage_changed"

    root = Path(cache_root).expanduser().resolve()
    if phase == "regularizer":
        directory = root / "regularizer" / PROFILE_CACHE_SCHEMA
        key_name = "regularizer_cache_key"
        loader = load_cached_profile_by_key
    elif phase == "amplitude":
        directory = root / "amplitude" / AMPLITUDE_MGE_CACHE_SCHEMA
        key_name = "amplitude_cache_key"
        loader = load_persistent_lens_light_mge_result
    else:
        raise ValueError(f"Unknown MGE precompute phase {phase!r}")

    for sample_id in expected_sample_ids:
        key = by_id[sample_id].get(key_name)
        if not key:
            return False, f"missing_{phase}_cache_key"
        try:
            result = loader(directory, str(key))
        except Exception:
            return False, f"invalid_{phase}_sidecar"
        if result is None:
            return False, f"missing_{phase}_sidecar"
    return True, "sidecars_current"


def assess_bundle_phase_currentness(
    payload: Mapping[str, Any],
    *,
    cache_root: Path,
    prior_manifest: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[bool, str]], dict[str, Any]]:
    """Assess whether each MGE phase can be reused for one materialized bundle.

    Reuse requires the current fit/input/reference contract *and* readable indexed
    sidecars for every sample in the bundle.  This makes a missing/corrupt sidecar
    a resumable phase refresh instead of a later cache-validation dead end.
    """

    from utils.mge_cache_generation import effective_fit_payload
    payload = effective_fit_payload(payload, cache_root)
    manifest_path = manifest_path_for_payload(payload, cache_root)
    prior = dict(prior_manifest or {})
    if not prior and manifest_path.is_file():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
    from utils.mock_full_reference import required_mge_phases
    phases = required_mge_phases(cache_root)
    descriptors = current_phase_descriptors(payload,phases=phases)
    prior_phases = resolve_prior_phases(prior)
    expected_ids = [
        int(v)
        for v in torch.as_tensor(payload["global_sample_indices"], dtype=torch.int64).tolist()
    ]
    decisions: dict[str, tuple[bool, str]] = {}
    for phase in phases:
        can_skip, reason = phase_resume_decision(
            phase, prior_phases.get(phase), descriptors[phase]
        )
        if can_skip:
            sidecars_ok, sidecar_reason = _phase_sidecars_current(
                phase,
                samples=prior.get("samples"),
                cache_root=cache_root,
                expected_sample_ids=expected_ids,
            )
            if not sidecars_ok:
                can_skip, reason = False, sidecar_reason
        decisions[phase] = (can_skip, reason)
    return descriptors, decisions, prior


def sample_tasks_from_materialized(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    measurement = torch.as_tensor(payload["measurement"]).cpu()
    sigma = torch.as_tensor(payload["noise_sigma"]).cpu()
    psf = torch.as_tensor(payload["psf"]).cpu()
    indices = torch.as_tensor(payload["global_sample_indices"]).cpu().tolist()
    bundle = LensedSourceMaskBundle.from_state_dict(payload["mask_bundle"])
    curation_rows = list(payload.get("mock_curation_rows", []) or [])
    if measurement.shape[0] != len(indices):
        raise ValueError("Materialized MGE bundle sample count mismatch")
    if curation_rows and len(curation_rows) != len(indices):
        raise ValueError("Materialized MGE curation row count mismatch")
    tasks = []
    for i, global_index in enumerate(indices):
        state = payload.get("observation_center")
        metadata = dict(state.get("metadata", {})) if state is not None else {}
        if "foreground_support" in metadata:
            metadata["foreground_support"] = [metadata["foreground_support"][i]]
        if "center_yx_pixel" in metadata:
            metadata["center_yx_pixel"] = torch.as_tensor(state["center_yx"])[i:i+1].tolist()
        tasks.append(
            {
                "global_sample_index": int(global_index),
                "measurement": measurement[i],
                "noise_sigma": sigma[i],
                "psf": psf[i],
                "mask_bundle": bundle.slice(i, i + 1).state_dict(),
                "observation_center": None if payload.get("observation_center") is None else {
                    "center_yx": torch.as_tensor(payload["observation_center"]["center_yx"])[i:i+1].cpu(),
                    "shape_hw": payload["observation_center"]["shape_hw"],
                    "metadata": metadata,
                },
                "light_center_yx": torch.as_tensor(payload["light_center_yx"])[i].cpu(),
                "reviewed_light_exclusion_mask": torch.as_tensor(
                    payload["reviewed_light_exclusion_mask"], dtype=torch.bool
                )[i].cpu(),
                "mock_curation": None if not curation_rows else curation_rows[i],
            }
        )
    return tasks
