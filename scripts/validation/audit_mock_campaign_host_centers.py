#!/usr/bin/env python3
"""Automatic multi-domain audit for ordinary mock precompute campaigns.

The script name is retained as a supported diagnostic entry point.  The audit
itself no longer treats one overloaded "host centre" as truth: mass centre,
light centre, regularizer MGE, amplitude MGE, and their cross-domain offsets are
reported independently.  Findings are evidence/review candidates; persistent
scientific decisions live only in the version-controlled curation registry.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forward_operator.lens_light_regularizer_mge import (  # noqa: E402
    PROFILE_CACHE_SCHEMA,
    load_cached_profile_by_key,
)
from forward_operator.lens_light_mge import (  # noqa: E402
    AMPLITUDE_MGE_CACHE_SCHEMA,
    load_persistent_lens_light_mge_result,
)
from forward_operator.lensed_source_masks import LensedSourceMaskBundle  # noqa: E402
from utils.mge_cache_index import load_mge_cache_index  # noqa: E402
from utils.mge_precompute import load_mge_fit_inputs  # noqa: E402
from utils.mock_campaign import atomic_write_json, mge_index_sha256  # noqa: E402
from utils.mock_host_center_audit import (  # noqa: E402
    AUDIT_ALGORITHM,
    AUDIT_SCHEMA_VERSION,
    DEFAULT_ALIGNMENT_THRESHOLD_PIXELS,
    OBSERVATION_LIGHT_REVIEW_THRESHOLD_PIXELS,
    audit_identity_sha256,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialized-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--materialization-contract-sha256", required=True)
    parser.add_argument(
        "--alignment-threshold-pixels",
        type=float,
        default=DEFAULT_ALIGNMENT_THRESHOLD_PIXELS,
    )
    parser.add_argument(
        "--fail-on-review-required",
        action="store_true",
        help="Diagnostic mode: exit non-zero when unresolved review items remain.",
    )
    return parser.parse_args()


def _bundle_paths(root: Path) -> list[Path]:
    paths = sorted(Path(root).expanduser().resolve().rglob("mge_fit_inputs.pt"))
    if not paths:
        raise FileNotFoundError(f"no mge_fit_inputs.pt bundles found under {root}")
    return paths


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def _ranked_mass_peaks(
    image: Any, *, search_radius_pixels: float = 16.0, n_candidates: int = 4, nms_radius_pixels: float = 4.0
) -> list[list[float]]:
    """Return deterministic bounded kappa candidates for audit visualization only."""
    arr = np.asarray(torch.as_tensor(image).detach().cpu(), dtype=np.float64)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim != 2 or not np.isfinite(arr).all():
        return []
    h, w = arr.shape
    yy, xx = np.indices(arr.shape, dtype=np.float64)
    cy, cx = (h - 1.0) / 2.0, (w - 1.0) / 2.0
    available = np.hypot(yy - cy, xx - cx) <= float(search_radius_pixels)
    peaks: list[list[float]] = []
    for _ in range(max(1, int(n_candidates))):
        if not bool(available.any()):
            break
        score = np.where(available, arr, -np.inf)
        flat = int(np.argmax(score))
        y, x = np.unravel_index(flat, arr.shape)
        peaks.append([float(y), float(x)])
        available &= np.hypot(yy - float(y), xx - float(x)) > float(nms_radius_pixels)
    return peaks


def _curation_rows(payload: Mapping[str, Any], count: int) -> list[dict[str, Any]]:
    rows = list(payload.get("mock_curation_rows", []) or [])
    if not rows:
        return [{} for _ in range(count)]
    if len(rows) != count:
        raise ValueError(
            f"materialized mock_curation_rows count {len(rows)} does not match sample count {count}"
        )
    return [dict(row) for row in rows]


def _as_centers(payload: Mapping[str, Any], key: str, count: int) -> np.ndarray:
    if payload.get(key) is None:
        raise ValueError(f"materialized payload is missing required {key}")
    value = torch.as_tensor(payload[key], dtype=torch.float64).cpu().numpy()
    if value.shape != (count, 2):
        raise ValueError(f"{key} must have shape ({count},2), got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{key} contains non-finite values")
    return value


def _mass_repair_applied_ids(payload: Mapping[str, Any]) -> set[int]:
    metadata = payload.get("mock_mass_center_metadata")
    exclusion = metadata.get("mock_mass_center_peak_exclusion") if isinstance(metadata, Mapping) else None
    if not isinstance(exclusion, Mapping):
        return set()
    return {
        int(item["global_sample_index"])
        for item in list(exclusion.get("applied", []) or [])
        if isinstance(item, Mapping) and item.get("global_sample_index") is not None
    }


def _accepted_components(policy: Mapping[str, Any]) -> set[str]:
    if not bool(policy.get("reviewed", False)):
        return set()
    if str(policy.get("action", "")).strip().lower() != "accept":
        return set()
    return {str(value) for value in list(policy.get("components", []) or [])}


def _phase_reviewed(policy: Mapping[str, Any]) -> bool:
    # Applying reviewed settings is not acceptance: if the resulting fit still
    # trips the audit it must remain reviewable. Only an explicit reviewed
    # no-repair decision (or audit_acceptance below) suppresses repeat review.
    return bool(policy.get("reviewed", False)) and str(
        policy.get("action", "default")
    ).strip().lower() == "no_repair"


def _center_reviewed(policy: Mapping[str, Any]) -> bool:
    # Likewise, a requested centre repair must be verified by the audit rather
    # than self-accepting merely because curation requested it.
    return bool(policy.get("reviewed", False)) and str(
        policy.get("action", "default")
    ).strip().lower() == "no_repair"


def _hint(unresolved_components: list[str], *, mass_light_offset: bool) -> str:
    if unresolved_components:
        if len(unresolved_components) == 1:
            return unresolved_components[0]
        return "+".join(unresolved_components)
    if mass_light_offset:
        return "reviewed_physical_or_benign_mass_light_offset"
    return "reviewed_good"


def _json_value(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def main() -> int:
    args = _parse_args()
    threshold = float(args.alignment_threshold_pixels)
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("--alignment-threshold-pixels must be finite and positive")

    materialized_root = args.materialized_root.expanduser().resolve()
    cache_root = args.cache_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    certificate_path = output_dir / "host_center_audit.json"
    csv_path = output_dir / "host_center_audit.csv"
    samples_json_path = output_dir / "host_center_audit_samples.json"

    paths = _bundle_paths(materialized_root)
    first = load_mge_fit_inputs(paths[0])
    mge_sha = mge_index_sha256(cache_root)
    identity = audit_identity_sha256(
        materialization_sha256=args.materialization_contract_sha256,
        mge_sha256=mge_sha,
        threshold=threshold,
    )
    if certificate_path.is_file():
        prior = json.loads(certificate_path.read_text(encoding="utf-8"))
        if prior.get("audit_identity_sha256") == identity:
            print(
                f"[mock-precompute-audit] cached status={prior.get('status')} reused: {certificate_path}",
                flush=True,
            )
            if args.fail_on_review_required and prior.get("status") != "pass":
                return 4
            return 0

    index = load_mge_cache_index(cache_root)
    regularizer_dir = cache_root / "regularizer" / PROFILE_CACHE_SCHEMA
    amplitude_dir = cache_root / "amplitude" / AMPLITUDE_MGE_CACHE_SCHEMA
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()

    for bundle_path in paths:
        payload = load_mge_fit_inputs(bundle_path)
        bundle = LensedSourceMaskBundle.from_state_dict(payload["mask_bundle"])
        if bundle.host_lens_light_image is None:
            raise ValueError(f"{bundle_path} has no host_lens_light_image")
        global_ids = [
            int(v) for v in torch.as_tensor(payload["global_sample_indices"], dtype=torch.int64).tolist()
        ]
        count = len(global_ids)
        curation_rows = _curation_rows(payload, count)
        mass_centers = _as_centers(payload, "mass_center_yx", count)
        light_centers = _as_centers(payload, "light_center_yx", count)
        light_metadata = list(payload.get("mock_light_center_metadata", []) or [])
        if light_metadata and len(light_metadata) != count:
            raise ValueError("mock_light_center_metadata count does not match materialized sample count")
        light_exclusions = torch.as_tensor(
            payload.get("reviewed_light_exclusion_mask"), dtype=torch.bool
        ).cpu()
        if light_exclusions.ndim == 3:
            light_exclusions = light_exclusions[:, None]
        if int(light_exclusions.shape[0]) != count:
            raise ValueError("reviewed_light_exclusion_mask count does not match materialized samples")
        mass_repair_applied = _mass_repair_applied_ids(payload)
        mass_reference = torch.as_tensor(payload["mass_reference_kappa"]).cpu()
        if int(mass_reference.shape[0]) != count:
            raise ValueError("mass_reference_kappa count does not match materialized samples")
        mass_meta = payload.get("mock_mass_center_metadata") or {}
        candidate_radius = float(
            mass_meta.get("mock_mass_center_search_radius_inference_pixels") or 16.0
        ) if isinstance(mass_meta, Mapping) else 16.0

        from utils.mock_full_reference import load_full_reference_samples
        full_samples = (load_full_reference_samples(cache_root, bundle_path)
                        if "regularizer" not in index.required_phases else None)
        for local_index, sample_id in enumerate(global_ids):
            if sample_id in seen:
                raise RuntimeError(f"duplicate global sample {sample_id} across materialized bundles")
            seen.add(sample_id)
            curation = curation_rows[local_index]
            mass_policy = dict(curation.get("mass_center", {}) or {})
            light_policy = dict(curation.get("light_center", {}) or {})
            regularizer_policy = dict(curation.get("regularizer_mge", {}) or {})
            amplitude_policy = dict(curation.get("amplitude_mge", {}) or {})
            audit_policy = dict(curation.get("audit_acceptance", {}) or {})
            accepted = _accepted_components(audit_policy)

            indexed = index.sample(sample_id)
            if indexed is None:
                raise RuntimeError(f"sample {sample_id}: missing indexed MGE sample")
            if full_samples is not None:
                full = full_samples[sample_id]
                regularizer_center = np.asarray(full["center_yx"],dtype=np.float64)
                regularizer_fit_method = "scipy_full_mge"
                regularizer_optimizer_status = ("success" if full["summary"]["optimizer_success"] else "finite_optimum")
                regularizer_inner, regularizer_outer = {}, {}
                regularizer_fallback = False
            else:
                if indexed is None or not indexed.get("regularizer_cache_key"):
                    raise RuntimeError(f"sample {sample_id}: missing indexed regularizer MGE sidecar")
                profile = load_cached_profile_by_key(regularizer_dir, str(indexed["regularizer_cache_key"]))
                if profile is None:
                    raise RuntimeError(f"sample {sample_id}: indexed regularizer sidecar is unavailable")
                regularizer_inner = dict(profile.get("inner", {}) or {})
                if regularizer_inner.get("fitted_center_yx") is None:
                    raise RuntimeError(f"sample {sample_id}: regularizer sidecar has no fitted centre")
                regularizer_center = np.asarray(regularizer_inner["fitted_center_yx"], dtype=np.float64)
                regularizer_fit_method = str(regularizer_inner.get("fit_method", "unknown"))
                regularizer_optimizer_status = str(regularizer_inner.get("optimizer_status", "unknown"))
                regularizer_outer = dict(profile.get("outer", {}) or {})
                regularizer_fallback = bool(
                    regularizer_fit_method == "intensity_moments_fallback"
                    or regularizer_optimizer_status == "failed_fallback"
                )
            amplitude_key = indexed.get("amplitude_cache_key")
            if not amplitude_key:
                raise RuntimeError(f"sample {sample_id}: missing indexed amplitude MGE sidecar")
            amplitude_result = load_persistent_lens_light_mge_result(amplitude_dir, str(amplitude_key))
            if amplitude_result is None:
                raise RuntimeError(f"sample {sample_id}: indexed amplitude sidecar is unavailable")
            amplitude_method = str(amplitude_result.get("amplitude_init_method", "unknown"))
            amplitude_rejection_reason = amplitude_result.get("mge_rejection_reason")
            amplitude_is_mge = bool(amplitude_result.get("is_mge_result", True))
            amplitude_center = None
            if amplitude_is_mge and amplitude_result.get("center_yx") is not None:
                amplitude_center = np.asarray(amplitude_result["center_yx"], dtype=np.float64)
            amplitude_fallback = bool(
                not amplitude_is_mge
                or amplitude_method == "measurement_peak_fallback"
                or amplitude_rejection_reason not in (None, "")
            )

            mass_center = np.asarray(mass_centers[local_index], dtype=np.float64)
            light_center = np.asarray(light_centers[local_index], dtype=np.float64)
            mass_to_light = _distance(mass_center, light_center)
            regularizer_to_light = _distance(regularizer_center, light_center)
            amplitude_to_light = None if amplitude_center is None else _distance(amplitude_center, light_center)
            regularizer_to_amplitude = (
                None if amplitude_center is None else _distance(regularizer_center, amplitude_center)
            )

            mass_action = str(mass_policy.get("action", "default"))
            mass_repair_missing = bool(
                mass_action == "exclude_first_peak" and sample_id not in mass_repair_applied
            )
            mass_light_candidate = bool(mass_to_light > threshold)
            observation_center = None
            if payload["operator_config"].get("foreground_mask_policy") is not None:
                observation_center = np.asarray(torch.as_tensor(payload["observation_center"]["center_yx"])[local_index])
            fit_anchor = light_center if observation_center is None else observation_center
            regularizer_to_anchor = _distance(regularizer_center, fit_anchor)
            amplitude_to_anchor = None if amplitude_center is None else _distance(amplitude_center, fit_anchor)
            regularizer_warning = bool(regularizer_fallback or regularizer_to_anchor > threshold)
            amplitude_center_warning = bool(
                amplitude_center is not None and amplitude_to_anchor is not None and amplitude_to_anchor > threshold
            )
            amplitude_warning = bool(amplitude_fallback or amplitude_center_warning)

            raw_components = {
                # Independent of fit-to-anchor agreement: two successful MGE
                # fits following a bad seed cannot clear this review item.
                "observation_center": observation_center is not None and _distance(
                    observation_center, light_center) > OBSERVATION_LIGHT_REVIEW_THRESHOLD_PIXELS,
                "mass_center": mass_repair_missing,
                "light_center": False,
                # This is a cross-domain review candidate, not an automatic
                # physical failure/classification.
                "mass_light_offset": mass_light_candidate,
                "regularizer_mge": regularizer_warning,
                "amplitude_mge": amplitude_warning,
            }
            resolved_components = set(accepted)
            if _center_reviewed(mass_policy):
                resolved_components.add("mass_center")
            if _center_reviewed(light_policy):
                resolved_components.add("light_center")
            if _phase_reviewed(regularizer_policy):
                resolved_components.add("regularizer_mge")
            if _phase_reviewed(amplitude_policy):
                resolved_components.add("amplitude_mge")

            unresolved_components = sorted(
                component
                for component, flagged in raw_components.items()
                if flagged and component not in resolved_components
            )
            raw_review_components = sorted(component for component, flagged in raw_components.items() if flagged)
            unresolved = bool(unresolved_components)

            light_meta = dict(light_metadata[local_index]) if light_metadata else {}
            exclusion_count = int(light_exclusions[local_index].sum().item())
            mass_candidates = _ranked_mass_peaks(
                mass_reference[local_index], search_radius_pixels=candidate_radius
            )
            arc_count = int(bundle.arc_pixels[local_index].to(dtype=torch.bool).sum().item())
            row = {
                "global_sample_index": sample_id,
                "kappa_stream_index": curation.get("kappa_stream_index"),
                "lens_light_stream_index": curation.get("lens_light_stream_index"),
                "lens_subhalo_id": curation.get("lens_subhalo_id"),
                "lens_camera": curation.get("lens_camera"),
                "mass_curation_scope": mass_policy.get("scope"),
                "mass_curation_action": mass_action,
                "light_curation_scope": light_policy.get("scope"),
                "light_curation_action": light_policy.get("action", "default"),
                "regularizer_curation_action": regularizer_policy.get("action", "default"),
                "amplitude_curation_action": amplitude_policy.get("action", "default"),
                "audit_acceptance_components": _json_value(sorted(accepted)),
                "mass_center_y": float(mass_center[0]),
                "mass_center_x": float(mass_center[1]),
                "mass_candidate_peaks_yx": _json_value(mass_candidates),
                "light_center_y": float(light_center[0]),
                "light_center_x": float(light_center[1]),
                "light_candidate_peaks_yx": _json_value(light_meta.get("candidate_peaks_yx", [])),
                "light_excluded_peaks_yx": _json_value(light_meta.get("excluded_peaks_yx", [])),
                "reviewed_light_excluded_pixel_count": exclusion_count,
                "regularizer_center_y": float(regularizer_center[0]),
                "regularizer_center_x": float(regularizer_center[1]),
                "amplitude_center_y": None if amplitude_center is None else float(amplitude_center[0]),
                "amplitude_center_x": None if amplitude_center is None else float(amplitude_center[1]),
                "observation_center_y": None if observation_center is None else float(observation_center[0]),
                "observation_center_x": None if observation_center is None else float(observation_center[1]),
                "observation_to_light_pixels": None if observation_center is None else _distance(observation_center, light_center),
                "observation_center_review_threshold_pixels": OBSERVATION_LIGHT_REVIEW_THRESHOLD_PIXELS,
                "observation_center_curation": _json_value((payload.get("observation_center") or {}).get("metadata", {}).get("reviewed_campaign_centres", {})),
                "regularizer_to_fit_anchor_pixels": regularizer_to_anchor,
                "amplitude_to_fit_anchor_pixels": amplitude_to_anchor,
                "mass_to_light_offset_pixels": mass_to_light,
                "regularizer_to_light_pixels": regularizer_to_light,
                "amplitude_to_light_pixels": amplitude_to_light,
                "regularizer_to_amplitude_pixels": regularizer_to_amplitude,
                "mass_repair_missing": mass_repair_missing,
                "mass_light_offset_review_candidate": mass_light_candidate,
                "regularizer_geometry_source": "full_reference" if full_samples is not None else "two_anchor",
                "regularizer_fit_method": regularizer_fit_method,
                "regularizer_optimizer_status": regularizer_optimizer_status,
                "regularizer_inner_q": regularizer_inner.get("q"),
                "regularizer_inner_pa_deg": regularizer_inner.get("pa_regularizer_deg"),
                "regularizer_inner_chi2_per_pixel": regularizer_inner.get("chi2_per_pixel"),
                "regularizer_inner_fit_radius_pixels": regularizer_inner.get("fit_radius_pixels"),
                "regularizer_outer_q": regularizer_outer.get("q"),
                "regularizer_outer_pa_deg": regularizer_outer.get("pa_regularizer_deg"),
                "regularizer_outer_chi2_per_pixel": regularizer_outer.get("chi2_per_pixel"),
                "regularizer_outer_fit_radius_pixels": regularizer_outer.get("fit_radius_pixels"),
                "regularizer_outer_robust_refit_applied": regularizer_outer.get("robust_refit_applied"),
                "regularizer_outer_robust_downweighted_pixels": regularizer_outer.get("robust_downweighted_pixels"),
                "regularizer_fit_warning": regularizer_warning,
                "amplitude_method": amplitude_method,
                "amplitude_rejection_reason": amplitude_rejection_reason,
                "amplitude_q": amplitude_result.get("axis_ratio"),
                "amplitude_pa_deg": amplitude_result.get("angle_degrees"),
                "amplitude_chi2_per_pixel": amplitude_result.get("chi2_per_pixel"),
                "amplitude_fit_radius_pixels": amplitude_result.get("fit_radius_pixels"),
                "amplitude_arc_excluded_pixel_count": arc_count,
                "amplitude_reviewed_light_excluded_pixel_count": exclusion_count,
                "amplitude_fit_warning": amplitude_warning,
                "amplitude_center_warning": amplitude_center_warning,
                "raw_review_components": _json_value(raw_review_components),
                "resolved_review_components": _json_value(sorted(resolved_components)),
                "unresolved_components": _json_value(unresolved_components),
                "failure_mode_hint": _hint(
                    unresolved_components, mass_light_offset=mass_light_candidate
                ),
                "suspicious_raw": bool(raw_review_components),
                "review_resolved": bool(raw_review_components) and not unresolved,
                "unresolved": unresolved,
            }
            rows.append(row)

    unresolved_ids = sorted(int(row["global_sample_index"]) for row in rows if row["unresolved"])
    raw_ids = sorted(int(row["global_sample_index"]) for row in rows if row["suspicious_raw"])
    status = "pass" if not unresolved_ids else "review_required"

    if not rows:
        raise RuntimeError("automatic precompute audit produced no rows")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    atomic_write_json(
        samples_json_path,
        {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "algorithm": AUDIT_ALGORITHM,
            "samples": rows,
        },
    )

    component_counts: dict[str, int] = {}
    for row in rows:
        for component in json.loads(str(row["unresolved_components"])):
            component_counts[component] = component_counts.get(component, 0) + 1

    certificate = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "algorithm": AUDIT_ALGORITHM,
        "status": status,
        "audit_identity_sha256": identity,
        "materialization_contract_sha256": str(args.materialization_contract_sha256),
        "mge_index_sha256": mge_sha,
        "sample_count": len(rows),
        "alignment_threshold_pixels": threshold,
        "curation_registry_sha256": first.get("mock_curation_registry_sha256"),
        "raw_review_global_sample_ids": raw_ids,
        "unresolved_global_sample_ids": unresolved_ids,
        "unresolved_component_counts": component_counts,
        "csv": str(csv_path),
        "samples_json": str(samples_json_path),
        "note": (
            "Mass/light separation is a cross-domain review candidate, not an automatic wrong-host "
            "classification. Review resolution is component-specific; audit output is evidence only."
        ),
    }
    atomic_write_json(certificate_path, certificate)
    print(
        "[mock-precompute-audit] "
        f"samples={len(rows)} raw_review={len(raw_ids)} unresolved={len(unresolved_ids)} "
        f"status={status} certificate={certificate_path}",
        flush=True,
    )
    if args.fail_on_review_required and status != "pass":
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
