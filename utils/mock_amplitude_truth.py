"""Authoritative saved mock GT/MGE scalar export shared by CLI and review.

No import of the scripts namespace; heavy cache dependencies are loaded only
when exporting actual cache rows. No fitting or truth resampling occurs here.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "mock-amplitude-cap-truth-export-v1"
COLUMNS = (
    "global_sample_index",
    "gt_amp",
    "mge_peak",
    "amplitude_reference_raw_requested_scale",
    "amplitude_reference_applied_scale",
    "amplitude_reference_scale_clipped",
    "peak_contrast_log10",
    "unit_lens_light_postpsf_peak",
    "amplitude_cache_key",
    "source_stream_index",
    "lens_stream_index",
)


def _positive_number(value: Any, *, label: str, sample_id: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"sample {sample_id}: missing or invalid {label}: {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"sample {sample_id}: {label} must be finite and positive: {number!r}")
    return number


def _optional_number(value: Any, *, label: str, sample_id: int) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"sample {sample_id}: invalid {label}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"sample {sample_id}: non-finite {label}: {number!r}")
    return number


def export_rows(
    selections: Mapping[int, tuple[Path, Mapping[str, Any]]],
    indexed: Mapping[int, Mapping[str, Any]],
    *,
    amplitude_dir: Path,
    expected_samples: int,
    include_fallbacks: bool = False,
) -> list[dict[str, Any]]:
    """One-to-one ID-validated join, with no GT imputation or fit fallbacks."""
    from forward_operator.lens_light_mge import load_persistent_lens_light_mge_result

    expected = set(range(expected_samples))
    if set(selections) != expected or set(indexed) != expected:
        for label, got in (("selection", set(selections)), ("MGE index", set(indexed))):
            if got != expected:
                raise ValueError(
                    f"{label} sample coverage mismatch: expected {expected_samples}, "
                    f"observed {len(got)}, missing_head={sorted(expected - got)[:12]}, "
                    f"unexpected_head={sorted(got - expected)[:12]}"
                )
    rows = []
    manifest_rows: dict[Path, dict[int, Mapping[str, Any]]] = {}
    for sample_id in sorted(expected):
        _bundle, selection = selections[sample_id]
        if int(selection.get("experiment_sample_id", -1)) != sample_id:
            raise ValueError(f"sample {sample_id}: selection ID mismatch")
        reference = indexed[sample_id]
        key = reference.get("amplitude_cache_key")
        if not key:
            raise ValueError(f"sample {sample_id}: no indexed amplitude sidecar")
        fitted = load_persistent_lens_light_mge_result(amplitude_dir, str(key))
        if fitted is None:
            raise ValueError(f"sample {sample_id}: missing amplitude MGE sidecar: {key}")
        rejected = (not bool(fitted.get("is_mge_result", True))
                or not bool(fitted.get("success", False))
                or fitted.get("mge_rejection_reason") not in (None, "")
                or fitted.get("amplitude_init_method") == "measurement_peak_fallback")

        if rejected:
            if not include_fallbacks:
                raise ValueError(f"sample {sample_id}: amplitude MGE is fallback/rejected; cannot sweep caps")
            rows.append(dict(global_sample_index=sample_id,
                gt_amp=_positive_number(selection.get('lens_light_amplitude'),label='GT scalar',sample_id=sample_id),
                mge_peak=None, amplitude_reference_raw_requested_scale=None,
                amplitude_reference_applied_scale=None,amplitude_reference_scale_clipped=0,
                peak_contrast_log10=_optional_number(selection.get('realized_log10_peak_contrast'),label='contrast',sample_id=sample_id),
                unit_lens_light_postpsf_peak=_optional_number(selection.get('unit_lens_light_peak'),label='unit lens peak',sample_id=sample_id),
                amplitude_cache_key=str(key),source_stream_index=selection.get('source_stream_index'),
                lens_stream_index=selection.get('lens_stream_index'),
                initializer_amplitude=_positive_number(fitted.get('amplitude_peak'),label='fallback initializer',sample_id=sample_id),
                outcome='measurement_peak_fallback',selected_fit_radius_pixels=fitted.get('selected_fit_radius_pixels'),
                rejection_reason=fitted.get('mge_rejection_reason')))
            continue
        # The uncapped ratio is a *per-sample* property, not persisted in the
        # reusable content-addressed shape sidecar. Read it from the manifest.
        manifest_path = Path(reference["manifest_path"])
        if manifest_path not in manifest_rows:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            local_rows: dict[int, Mapping[str, Any]] = {}
            for entry in manifest.get("samples", []):
                sid = int(entry["global_sample_index"])
                if sid in local_rows:
                    raise ValueError(f"Duplicate sample {sid} in {manifest_path}")
                local_rows[sid] = entry
            manifest_rows[manifest_path] = local_rows
        row = manifest_rows[manifest_path].get(sample_id)
        if row is None:
            raise ValueError(f"sample {sample_id}: missing amplitude manifest row at {manifest_path}")
        ratio = _positive_number(row.get("amplitude_reference_raw_requested_scale"), label="uncapped ratio", sample_id=sample_id)
        raw_peak = _positive_number(fitted.get("amplitude_peak"), label="MGE pre-PSF amplitude peak", sample_id=sample_id)
        truth = _positive_number(selection.get("lens_light_amplitude"), label="injected GT scalar", sample_id=sample_id)
        applied = _positive_number(row.get("amplitude_reference_applied_scale"), label="applied scale", sample_id=sample_id)
        # Do not assume the configured upper cap is always 1.2: use the actual
        # persisted applied/required values for cross-record consistency.
        required = _positive_number(row.get("amplitude_reference_required_scale"), label="required scale", sample_id=sample_id)
        if not math.isclose(required, max(1.0, ratio), rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f"sample {sample_id}: required and uncapped ratios disagree")
        if applied > required + 1e-5:
            raise ValueError(f"sample {sample_id}: applied calibration exceeds required scale")
        rows.append({
            "global_sample_index": sample_id,
            **(dict(initializer_amplitude=raw_peak*applied,
                outcome='recovered_mge' if len(fitted.get('aperture_attempts', [])) > 1 else 'primary_mge',
                selected_fit_radius_pixels=fitted.get('selected_fit_radius_pixels',fitted.get('fit_radius_pixels')),
                rejection_reason=None) if include_fallbacks else {}),
            "gt_amp": truth,
            "mge_peak": raw_peak,
            "amplitude_reference_raw_requested_scale": ratio,
            "amplitude_reference_applied_scale": applied,
            "amplitude_reference_scale_clipped": int(bool(row.get("amplitude_reference_scale_clipped", False))),
            "peak_contrast_log10": _optional_number(selection.get("realized_log10_peak_contrast"), label="contrast", sample_id=sample_id),
            "unit_lens_light_postpsf_peak": _optional_number(selection.get("unit_lens_light_peak"), label="unit post-PSF lens peak", sample_id=sample_id),
            "amplitude_cache_key": str(key),
            "source_stream_index": selection.get("source_stream_index"),
            "lens_stream_index": selection.get("lens_stream_index"),
        })
    return rows


def export(version_root: Path, output: Path, *, require_ready: bool = True) -> list[dict[str, Any]]:
    from forward_operator.lens_light_mge import AMPLITUDE_MGE_CACHE_SCHEMA
    from utils.mge_cache_index import load_mge_cache_index
    from utils.mock_campaign import materialized_selection_index

    version_root = version_root.expanduser().resolve()
    materialized_root = version_root.parent.parent / "materialized"
    cache_root = version_root / "mge_cache"
    ready_path = version_root / "READY.json"
    if not materialized_root.is_dir() or not cache_root.is_dir():
        raise FileNotFoundError(f"Not a complete versioned precompute root: {version_root}")
    ready = None
    if require_ready:
        if not ready_path.is_file():
            raise FileNotFoundError(f"Precompute is not READY: {ready_path}")
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        if ready.get("status") != "ready":
            raise RuntimeError(f"Precompute status is not ready: {ready_path}")
        if Path(ready.get("materialized_root", "")).resolve() != materialized_root or Path(ready.get("mge_cache_root", "")).resolve() != cache_root:
            raise RuntimeError(f"READY points to a different precompute version: {ready_path}")
    index = load_mge_cache_index(cache_root)
    selections = materialized_selection_index(materialized_root)
    count = int(ready["sample_count"]) if ready is not None else len(selections)
    rows = export_rows(selections, index.samples, amplitude_dir=cache_root / "amplitude" / AMPLITUDE_MGE_CACHE_SCHEMA, expected_samples=count)
    if not rows:
        raise ValueError("No amplitude MGE rows exported")
    output = output.expanduser().resolve()
    if output.is_relative_to(version_root):
        raise ValueError("Export destination must be outside immutable versioned precompute root")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    try:
        with tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"[amplitude-export] sample_count={len(rows)} output={output}")
    return rows
