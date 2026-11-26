#!/usr/bin/env python3
"""Render the read-only visual review package for the multi-domain mock audit.

The historical script name is retained as a diagnostic utility.  Figures now
show the distinct mass/light centres, reviewed light exclusions, source-arc
mask, and both MGE model/residual pairs.  Nothing in this script mutates
curation, materialized inputs, MGE sidecars, audit state, or READY state.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forward_operator.lens_light_geometry import image_row_pa_to_mge_pa  # noqa: E402
from forward_operator.lens_light_mge import (  # noqa: E402
    AMPLITUDE_MGE_CACHE_SCHEMA,
    load_persistent_lens_light_mge_result,
    materialize_lens_light_mge_diagnostic,
)
from forward_operator.lens_light_regularizer_mge import (  # noqa: E402
    PROFILE_CACHE_SCHEMA,
    load_cached_profile_by_key,
)
from forward_operator.lensed_source_masks import LensedSourceMaskBundle  # noqa: E402
from utils.mge_cache_index import load_mge_cache_index  # noqa: E402
from utils.mge_precompute import load_mge_fit_inputs  # noqa: E402
from utils.mock_campaign import materialized_selection_index  # noqa: E402

DEFAULT_ALIGNMENT_THRESHOLD_PIXELS = 4.0
DEFAULT_SYSTEMS_PER_CONTACT_SHEET = 10


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument("--materialized-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--alignment-threshold-pixels", type=float, default=DEFAULT_ALIGNMENT_THRESHOLD_PIXELS
    )
    parser.add_argument(
        "--include-repair-configured",
        action="store_true",
        help="Also render rows with non-default reviewed mass-centre curation.",
    )
    parser.add_argument("--include-sample-ids", type=int, nargs="*", default=())
    parser.add_argument(
        "--systems-per-contact-sheet", type=int, default=DEFAULT_SYSTEMS_PER_CONTACT_SHEET
    )
    parser.add_argument("--no-system-details", action="store_true")
    return parser.parse_args()


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _optional_float(value: Any) -> float | None:
    if value in (None, "", "None", "nan"):
        return None
    return float(value)


def _read_audit_rows(path: Path) -> list[dict[str, Any]]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8", newline="") as handle:
        raw = list(csv.DictReader(handle))
    if not raw:
        raise ValueError(f"audit CSV is empty: {path}")
    required = {
        "global_sample_index",
        "mass_center_y",
        "mass_center_x",
        "light_center_y",
        "light_center_x",
        "regularizer_center_y",
        "regularizer_center_x",
        "mass_to_light_offset_pixels",
        "regularizer_to_light_pixels",
        "unresolved",
    }
    missing = sorted(required - set(raw[0]))
    if missing:
        raise ValueError(f"audit CSV is missing required columns {missing}: {path}")
    rows = []
    for item in raw:
        row = dict(item)
        row["global_sample_index"] = int(row["global_sample_index"])
        for key in (
            "suspicious_raw", "review_resolved", "unresolved", "mass_repair_missing",
            "mass_light_offset_review_candidate", "regularizer_fit_warning",
            "amplitude_fit_warning", "amplitude_center_warning",
        ):
            if key in row:
                row[key] = _bool(row[key])
        for key in (
            "mass_center_y", "mass_center_x", "light_center_y", "light_center_x",
            "regularizer_center_y", "regularizer_center_x", "mass_to_light_offset_pixels",
            "regularizer_to_light_pixels", "amplitude_center_y", "amplitude_center_x",
            "amplitude_to_light_pixels", "regularizer_to_amplitude_pixels", "observation_center_y", "observation_center_x",
            "observation_to_light_pixels", "regularizer_to_fit_anchor_pixels", "amplitude_to_fit_anchor_pixels",
        ):
            if key in row:
                row[key] = _optional_float(row[key])
        deltas = [
            value for value in (
                row.get("mass_to_light_offset_pixels"),
                row.get("regularizer_to_light_pixels"),
                row.get("amplitude_to_light_pixels"),
                row.get("regularizer_to_amplitude_pixels"),
            ) if value is not None
        ]
        row["max_center_delta_pixels"] = max(deltas, default=0.0)
        rows.append(row)
    return rows


def _selection_rows(
    rows: Iterable[Mapping[str, Any]], *, include_repair_configured: bool, include_sample_ids: Iterable[int]
) -> list[dict[str, Any]]:
    extras = {int(v) for v in include_sample_ids}
    selected = []
    for row in rows:
        reviewed_mass = str(row.get("mass_curation_action", "default")) != "default"
        if bool(row.get("unresolved")) or (include_repair_configured and reviewed_mass) or int(row["global_sample_index"]) in extras:
            selected.append(dict(row))
    missing = extras - {int(r["global_sample_index"]) for r in selected}
    if missing:
        raise ValueError(f"requested --include-sample-ids are absent from audit CSV: {sorted(missing)}")
    if not selected:
        raise ValueError("no rows selected for precompute review")
    selected.sort(key=lambda r: (-float(r["max_center_delta_pixels"]), int(r["global_sample_index"])))
    return selected


def _image2d(value: Any, *, bool_reduce: str = "sum") -> np.ndarray:
    arr = torch.as_tensor(value).detach().cpu().numpy()
    while arr.ndim > 2:
        if arr.dtype == np.bool_ and bool_reduce == "any":
            arr = arr.any(axis=0)
        else:
            arr = arr.sum(axis=0)
    return np.asarray(arr)


def _limits(image: np.ndarray) -> tuple[float | None, float | None]:
    finite = np.asarray(image, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None, None
    lo, hi = np.percentile(finite, [1.0, 99.7])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return None, None
    return float(lo), float(hi)


def _overlay_centers(ax, row: Mapping[str, Any]) -> None:
    ax.plot(float(row["mass_center_x"]), float(row["mass_center_y"]), "+", ms=11, mew=2, label="mass")
    ax.plot(float(row["light_center_x"]), float(row["light_center_y"]), "x", ms=9, mew=2, label="light")
    if row.get("observation_center_x") is not None:
        ax.plot(float(row["observation_center_x"]), float(row["observation_center_y"]), "s", ms=8, mfc="none", label="observation")

    ax.plot(float(row["regularizer_center_x"]), float(row["regularizer_center_y"]), "o", ms=8, mfc="none", mew=1.8, label="regularizer MGE")
    if row.get("amplitude_center_x") is not None:
        ax.plot(float(row["amplitude_center_x"]), float(row["amplitude_center_y"]), "D", ms=7, mfc="none", mew=1.5, label="amplitude MGE")


def _show(ax, image: np.ndarray, title: str, *, cmap: str = "gray") -> None:
    vmin, vmax = _limits(image)
    ax.imshow(image, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def _regularizer_compact(profile: Mapping[str, Any]) -> dict[str, Any] | None:
    inner = dict(profile.get("inner", {}) or {})
    required = {"coefficients", "sigmas_pixels", "q", "pa_regularizer_deg", "fitted_center_yx", "reference_center_yx", "fit_radius_pixels"}
    if not required.issubset(inner):
        return None
    return {
        "center_yx": inner["fitted_center_yx"],
        "reference_center_yx": inner["reference_center_yx"],
        "fit_radius_pixels": inner["fit_radius_pixels"],
        "axis_ratio": inner["q"],
        "angle_degrees": image_row_pa_to_mge_pa(float(inner["pa_regularizer_deg"])),
        "coefficients": inner["coefficients"],
        "sigmas_pixels": inner["sigmas_pixels"],
    }


def _diagnostic(
    *, measurement: np.ndarray, sigma: np.ndarray, psf: np.ndarray, valid: np.ndarray,
    compact: Mapping[str, Any] | None, fit_mask: np.ndarray | None = None,
) -> dict[str, Any] | None:
    if compact is None or compact.get("coefficients") is None:
        return None
    try:
        return materialize_lens_light_mge_diagnostic(
            measurement=measurement,
            noise_sigma=sigma,
            psf_kernel=psf,
            valid_mask=valid,
            compact_result=compact,
            fit_mask_override=fit_mask,
        )
    except Exception:
        return None


def _load_sidecars(cache_root: Path, index, sample_id: int):
    indexed = index.sample(sample_id)
    if indexed is None:
        raise RuntimeError(f"sample {sample_id}: missing MGE index row")
    reg = (load_cached_profile_by_key(cache_root / "regularizer" / PROFILE_CACHE_SCHEMA,
        str(indexed.get("regularizer_cache_key"))) if "regularizer" in index.required_phases else None)
    amp = load_persistent_lens_light_mge_result(
        cache_root / "amplitude" / AMPLITUDE_MGE_CACHE_SCHEMA,
        str(indexed.get("amplitude_cache_key")),
    )
    if ("regularizer" in index.required_phases and reg is None) or amp is None:
        raise RuntimeError(f"sample {sample_id}: MGE sidecar missing")
    return reg, amp


def _family(record: Mapping[str, Any]) -> str | None:
    if record.get("lens_subhalo_id") is None or record.get("lens_camera") in (None, ""):
        return None
    return f"subhalo={record['lens_subhalo_id']}/camera={record['lens_camera']}"


def _lens_identity(record: Mapping[str, Any]) -> str:
    return f"kappa={record.get('kappa_stream_index')}/light={record.get('lens_light_stream_index')}"


def _render_detail(record: Mapping[str, Any], output_path: Path) -> None:
    row = record["audit_row"]
    payload = record["payload"]
    bundle = record["bundle"]
    i = record["local_index"]
    reg = record["regularizer"]
    amp = record["amplitude"]

    measurement = _image2d(payload["measurement"][i])
    sigma = _image2d(payload["noise_sigma"][i])
    psf = _image2d(payload["psf"][i])
    valid = _image2d(bundle.valid_pixel_mask[i], bool_reduce="any").astype(bool)
    arc = _image2d(bundle.arc_pixels[i], bool_reduce="any").astype(bool)
    light_exclusion = _image2d(payload["reviewed_light_exclusion_mask"][i], bool_reduce="any").astype(bool)
    foreground_fit = valid & (~arc) & (~light_exclusion)

    reg_diag = (record["full_reference"] if record.get("full_reference") is not None else _diagnostic(
        measurement=measurement,sigma=sigma,psf=psf,valid=valid,
        compact=_regularizer_compact(reg),fit_mask=foreground_fit))
    amp_diag = _diagnostic(
        measurement=measurement, sigma=sigma, psf=psf, valid=valid,
        compact=amp if bool(amp.get("is_mge_result", True)) else None,
        fit_mask=foreground_fit,
    )

    kappa = _image2d(payload["mass_reference_kappa"][i])
    light = _image2d(bundle.host_lens_light_image[i])
    fig, axes = plt.subplots(2, 4, figsize=(15.2, 7.4), constrained_layout=True)
    _show(axes[0, 0], kappa, "κ / mass reference")
    _overlay_centers(axes[0, 0], row)
    try:
        mass_candidates = json.loads(str(row.get("mass_candidate_peaks_yx", "[]")))
    except Exception:
        mass_candidates = []
    for rank, peak in enumerate(mass_candidates):
        if isinstance(peak, (list, tuple)) and len(peak) == 2:
            axes[0, 0].plot(float(peak[1]), float(peak[0]), ".", ms=5)
            axes[0, 0].text(float(peak[1]) + 0.8, float(peak[0]) + 0.8, str(rank), fontsize=6)
    _show(axes[0, 1], light, "clean foreground light")
    _overlay_centers(axes[0, 1], row)
    if light_exclusion.any():
        axes[0, 1].contour(light_exclusion.astype(float), levels=[0.5], linewidths=1.2)
    _show(axes[0, 2], measurement, "measurement + source-arc mask")
    if arc.any():
        axes[0, 2].contour(arc.astype(float), levels=[0.5], linewidths=1.0)
    _overlay_centers(axes[0, 2], row)
    mask_context = np.zeros((*valid.shape, 3), dtype=float)
    mask_context[..., 0] = light_exclusion.astype(float)
    mask_context[..., 1] = foreground_fit.astype(float) * 0.55
    mask_context[..., 2] = arc.astype(float)
    axes[0, 3].imshow(mask_context, origin="upper")
    axes[0, 3].set_title("mask: light excl / fit / arc", fontsize=9)
    axes[0, 3].set_xticks([]); axes[0, 3].set_yticks([])

    for ax, diag, which in ((axes[1, 0], reg_diag, "regularizer model"), (axes[1, 2], amp_diag, "amplitude model")):
        if diag is None:
            ax.text(0.5, 0.5, "no MGE model\n(fallback/unavailable)", ha="center", va="center")
            ax.set_axis_off()
        else:
            _show(ax, np.asarray(diag["convolved_model"]), which)
    for ax, diag, which in ((axes[1, 1], reg_diag, "regularizer normalized residual"), (axes[1, 3], amp_diag, "amplitude normalized residual")):
        if diag is None:
            ax.set_axis_off()
        else:
            _show(ax, np.asarray(diag["normalized_residual"]), which, cmap="coolwarm")

    fig.suptitle(
        f"sample {row['global_sample_index']} | {_lens_identity(record['provenance'])} | "
        f"{_family(record['provenance']) or 'exact-row only'} | unresolved={row.get('unresolved_components')}",
        fontsize=11,
    )
    handles, labels = axes[0, 1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _render_contacts(records: list[dict[str, Any]], output_dir: Path, per_page: int) -> list[Path]:
    if per_page <= 0:
        raise ValueError("--systems-per-contact-sheet must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    cols = 5
    for page_no, start in enumerate(range(0, len(records), per_page), start=1):
        page = records[start:start + per_page]
        nrows = int(np.ceil(len(page) / cols))
        fig, axes = plt.subplots(nrows, cols, figsize=(3.2 * cols, 3.4 * nrows), squeeze=False)
        for ax in axes.flat:
            ax.set_axis_off()
        for ax, rec in zip(axes.flat, page):
            row = rec["audit_row"]
            light = _image2d(rec["bundle"].host_lens_light_image[rec["local_index"]])
            _show(ax, light, "")
            _overlay_centers(ax, row)
            ax.set_title(
                f"ID {row['global_sample_index']} ΔML={float(row['mass_to_light_offset_pixels']):.1f}px\n"
                f"R-L={float(row['regularizer_to_light_pixels']):.1f} "
                f"A-L={row.get('amplitude_to_light_pixels')}\n{row.get('failure_mode_hint', '')}",
                fontsize=7,
            )
        fig.suptitle("Precompute review: mass +, light ×, regularizer ○, amplitude ◇", fontsize=10)
        fig.tight_layout()
        path = output_dir / f"precompute_review_{page_no:03d}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def _write_queue(path: Path, records: list[dict[str, Any]], lens_counts, family_counts) -> None:
    fields = list(records[0]["audit_row"].keys()) + [
        "lens_identity", "lens_identity_group_size", "physical_family_identity",
        "physical_family_group_size", "human_category", "human_action", "human_note",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rec in records:
            out = dict(rec["audit_row"])
            lid = _lens_identity(rec["provenance"])
            fam = _family(rec["provenance"])
            out.update({
                "lens_identity": lid,
                "lens_identity_group_size": lens_counts[lid],
                "physical_family_identity": fam,
                "physical_family_group_size": 0 if fam is None else family_counts[fam],
                "human_category": "", "human_action": "", "human_note": "",
            })
            writer.writerow(out)


def main() -> int:
    args = _parse_args()
    rows = _read_audit_rows(args.audit_csv)
    selected = _selection_rows(
        rows,
        include_repair_configured=bool(args.include_repair_configured),
        include_sample_ids=args.include_sample_ids,
    )
    ids = {int(row["global_sample_index"]) for row in selected}
    selection = materialized_selection_index(args.materialized_root, sample_ids=ids)
    cache_root = Path(args.cache_root).expanduser().resolve()
    cache_index = load_mge_cache_index(cache_root)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows_by_bundle: dict[Path, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        bundle_path, _ = selection[int(row["global_sample_index"])]
        rows_by_bundle[bundle_path].append(row)

    records = []
    for bundle_path, bundle_rows in sorted(rows_by_bundle.items()):
        payload = load_mge_fit_inputs(bundle_path)
        sample_ids = [int(v) for v in torch.as_tensor(payload["global_sample_indices"]).tolist()]
        bundle = LensedSourceMaskBundle.from_state_dict(payload["mask_bundle"]).to(device="cpu", dtype=torch.float32)
        from utils.mock_full_reference import load_full_reference_samples
        full_samples = (load_full_reference_samples(cache_root,bundle_path)
                        if "regularizer" not in cache_index.required_phases else None)
        for row in bundle_rows:
            sample_id = int(row["global_sample_index"])
            local_index = sample_ids.index(sample_id)
            reg, amp = _load_sidecars(cache_root, cache_index, sample_id)
            _, provenance = selection[sample_id]
            record = {
                "audit_row": row,
                "payload": payload,
                "bundle": bundle,
                "local_index": local_index,
                "regularizer": reg,
                "full_reference": None if full_samples is None else full_samples[sample_id],
                "amplitude": amp,
                "provenance": provenance,
            }
            records.append(record)
            if not args.no_system_details:
                _render_detail(record, output_dir / "systems" / f"sample_{sample_id:06d}.png")

    records.sort(key=lambda rec: (-float(rec["audit_row"]["max_center_delta_pixels"]), int(rec["audit_row"]["global_sample_index"])))
    lens_counts = Counter(_lens_identity(rec["provenance"]) for rec in records)
    family_counts = Counter(_family(rec["provenance"]) for rec in records if _family(rec["provenance"]) is not None)
    _write_queue(output_dir / "review_queue.csv", records, lens_counts, family_counts)
    contacts = _render_contacts(records, output_dir / "contact_sheets", int(args.systems_per_contact_sheet))
    summary = {
        "schema_version": 2,
        "selected_sample_count": len(records),
        "unresolved_sample_count": sum(bool(rec["audit_row"].get("unresolved")) for rec in records),
        "physical_family_group_count": len(family_counts),
        "contact_sheets": [str(path) for path in contacts],
        "system_details_written": not bool(args.no_system_details),
        "note": "Read-only review evidence. Human decisions must be written to the version-controlled curation registry, never to generated audit output.",
    }
    (output_dir / "review_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[mock-precompute-review] selected={len(records)} output={output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
