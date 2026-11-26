"""Authoritative materialized mock inputs for certified MGE-indexed inference.

Construction belongs to posterior_sample_multi's ordinary mock materialization.
This module resolves that immutable physical realization and validates its
association with the explicitly selected fitting generation at inference.
"""
from __future__ import annotations

from pathlib import Path

import torch

from forward_operator.lensed_source_masks import LensedSourceMaskBundle
from utils.mock_campaign import materialized_selection_index, validate_materialized_bundle


REQUIRED_REALIZATION_FIELDS = (
    "source", "convergence", "lens_light", "source_redshift", "lens_redshift",
    "source_amplitude", "lens_light_amplitude", "clean_measurement",
    "source_gt_evaluation", "source_only_measurement", "mass_center_inference",
)


def load_prepared_mock_chunk(root: Path, *, start_idx: int, count: int):
    """Load a certified materialized physical chunk; never regenerate any mock data.

    The generic submitter has already pinned and validated READY. An exact
    contiguous global-ID/shape check guards the sample-to-MGE association here.
    """
    if int(start_idx) < 0 or int(count) < 1:
        raise ValueError("prepared mock requires a nonnegative start and positive count")
    wanted = set(range(int(start_idx), int(start_idx) + int(count)))
    index = materialized_selection_index(root, sample_ids=wanted)
    bundle_paths = {path for path, _row in index.values()}
    if len(bundle_paths) != 1:
        raise RuntimeError("prepared inference batch crosses canonical materialization chunks")
    path = bundle_paths.pop()
    payload, actual_ids = validate_materialized_bundle(
        path, expected_start=int(start_idx), expected_count=int(count)
    )
    if actual_ids != tuple(sorted(wanted)):
        raise RuntimeError("prepared mock global sample IDs differ from inference chunk")
    realization = payload.get("inference_inputs")
    if not isinstance(realization, dict):
        raise RuntimeError(
            "certified materialization lacks inference_inputs; rematerialize with the "
            "current prepared-input contract, never regenerate on the GPU"
        )
    missing = sorted(set(REQUIRED_REALIZATION_FIELDS) - set(realization))
    if missing:
        raise ValueError(f"materialized inference inputs are incomplete: {missing}")
    measurement = torch.as_tensor(payload["measurement"])
    sigma = torch.as_tensor(payload["noise_sigma"])
    clean = torch.as_tensor(realization["clean_measurement"])
    if measurement.ndim != 4 or measurement.shape[0] != int(count) or measurement.shape != sigma.shape or clean.shape != measurement.shape:
        raise ValueError("materialized mock measurement/clean/sigma shapes disagree")
    if not torch.isfinite(measurement).all() or not torch.isfinite(sigma).all() or not (sigma > 0).all():
        raise ValueError("materialized mock measurement or sigma contains invalid values")
    masks = LensedSourceMaskBundle.from_state_dict(payload["mask_bundle"])
    if masks.batch_size != int(count) or tuple(masks.arc_pixels.shape) != tuple(measurement.shape):
        raise ValueError("materialized mock arc mask batch/grid differs from the observation")
    expected_sample_ids = tuple(f"mock_{sample_id:06d}" for sample_id in actual_ids)
    if tuple(masks.sample_ids) != expected_sample_ids:
        raise ValueError("materialized mock mask identities differ from global sample IDs")
    for field in ("source", "convergence", "source_gt_evaluation", "source_only_measurement"):
        t = torch.as_tensor(realization[field])
        if t.ndim != 4 or t.shape[0] != int(count) or not torch.isfinite(t).all():
            raise ValueError(f"materialized mock {field} must be a finite NCHW batch")
    for field in ("source_amplitude", "lens_light_amplitude"):
        value = torch.as_tensor(realization[field])
        if value.shape[0] != int(count) or not torch.isfinite(value).all():
            raise ValueError(f"materialized mock {field} does not match the sample batch")
    if payload.get("observation_center") is None:
        raise ValueError("materialized mock has no resolved foreground observation centre")
    psf = torch.as_tensor(payload["psf"])
    if psf.ndim != 3 or psf.shape[0] != int(count) or not torch.isfinite(psf).all():
        raise ValueError("materialized mock PSF does not match the sample batch")
    records = [index[sample_id][1] for sample_id in actual_ids]
    return payload, realization, masks, records, path


def validate_prepared_mock_mge_contract(payload, *, cache_root: Path, operator, bundle_path: Path):
    """Compare the pinned generation recipe with the live inference operator.

    The bundle's original operator config is physical-construction provenance,
    not the current fitting recipe. Keep it and the physical payload untouched.
    READY/inventory validation and persisted full-reference validation remain
    separate mandatory owners; this check does not grant cache certification.
    """
    import json
    from collections.abc import Mapping
    from utils.mge_cache_generation import effective_fit_payload

    if cache_root is None:
        raise ValueError("prepared mock contract validation requires an explicit MGE cache root")
    recipe_path = Path(cache_root) / "operator_config.json"
    if not recipe_path.is_file():
        raise FileNotFoundError(f"prepared inference requires the pinned generation recipe: {recipe_path}")
    effective = effective_fit_payload(payload, Path(cache_root))
    if not isinstance(effective["operator_config"], Mapping):
        raise ValueError(f"pinned generation operator recipe must be a mapping: {recipe_path}")

    from forward_operator.mge_cache_contracts import build_operator_mge_phase_contracts
    from utils.mge_precompute import build_phase_contracts, stable_json_sha256
    from utils.mock_cache_status import field_differences

    saved_contracts, saved_mode = build_phase_contracts(effective)
    live_contracts, live_mode = build_operator_mge_phase_contracts(operator)
    saved_hash, live_hash = map(stable_json_sha256, (saved_contracts, live_contracts))
    if saved_hash != live_hash or saved_mode != live_mode:
        differences = field_differences(
            dict(phase_contracts=saved_contracts, source_mode=saved_mode),
            dict(phase_contracts=live_contracts, source_mode=live_mode),
        )
        raise RuntimeError(
            "certified mock MGE fit/reference settings differ from the inference operator; "
            f"materialization={bundle_path}; generation_recipe={recipe_path}; "
            f"saved_contract_sha256={saved_hash}; live_contract_sha256={live_hash}; "
            f"differences={json.dumps(differences, sort_keys=True)}"
        )
