#!/usr/bin/env python3
"""Collapse sample-level mock audit findings into physical lens review groups.

This is a migration/review aid only.  It never edits the production curation
registry.  Exact kappa/light stream rows remain the safe coordinate-sensitive
identity; optional subhalo/camera metadata groups transformed views for humans.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import h5py

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.mock_campaign import materialized_selection_index  # noqa: E402


def _decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "item"):
        value = value.item()
        if isinstance(value, bytes):
            return value.decode("utf-8")
    return value


def _h5_metadata(path: Path | None):
    if path is None:
        return None
    path = path.expanduser().resolve()
    with h5py.File(path, "r") as handle:
        sub = handle["subhalo_id"][:] if "subhalo_id" in handle else None
        cam = handle["camera"][:] if "camera" in handle else None
    return sub, cam


def _float_or_none(row, key):
    value = row.get(key)
    if value in (None, "", "None", "nan"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bool(row, key):
    return str(row.get(key, "false")).strip().lower() == "true"


def _row_max_delta(row):
    values = [
        _float_or_none(row, "mass_to_light_offset_pixels"),
        _float_or_none(row, "regularizer_to_light_pixels"),
        _float_or_none(row, "amplitude_to_light_pixels"),
        _float_or_none(row, "regularizer_to_amplitude_pixels"),
    ]
    finite = [value for value in values if value is not None]
    return max(finite, default=0.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-csv", type=Path, required=True)
    parser.add_argument("--materialized-root", type=Path, required=True)
    parser.add_argument("--lens-h5", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-repair-configured", action="store_true")
    args = parser.parse_args()

    audit_rows = list(csv.DictReader(args.audit_csv.expanduser().resolve().open()))
    selected = []
    for row in audit_rows:
        suspicious = str(row.get("unresolved", row.get("suspicious", "false"))).lower() == "true"
        reviewed_mass = str(row.get("mass_curation_action", "default")).lower() != "default"
        if suspicious or (args.include_repair_configured and reviewed_mass):
            selected.append(row)
    ids = {int(row["global_sample_index"]) for row in selected}
    selection = materialized_selection_index(args.materialized_root, sample_ids=ids)
    h5_meta = _h5_metadata(args.lens_h5)

    exact = defaultdict(lambda: {"global_ids": [], "rows": []})
    for audit in selected:
        gid = int(audit["global_sample_index"])
        _bundle_path, selection_record = selection[gid]
        record = dict(selection_record)
        kappa = int(record["kappa_stream_index"])
        light = record.get("lens_light_stream_index")
        light = None if light is None else int(light)
        subhalo = record.get("lens_subhalo_id")
        camera = record.get("lens_camera")
        if h5_meta is not None:
            sub, cam = h5_meta
            if subhalo is None and sub is not None:
                subhalo = int(_decode(sub[kappa]))
            if camera in (None, "") and cam is not None:
                camera = str(_decode(cam[kappa]))
        key = (kappa, light)
        exact[key]["global_ids"].append(gid)
        exact[key]["rows"].append((audit, subhalo, camera))

    exact_rows = []
    family_map = defaultdict(list)
    for (kappa, light), group in sorted(exact.items()):
        audit_group = [item[0] for item in group["rows"]]
        subhalo = next((item[1] for item in group["rows"] if item[1] is not None), None)
        camera = next((item[2] for item in group["rows"] if item[2] not in (None, "")), None)
        max_delta = max(_row_max_delta(row) for row in audit_group)
        hints = sorted({row.get("failure_mode_hint", "legacy_center_disagreement") for row in audit_group})
        item = {
            "kappa_stream_index": kappa,
            "lens_light_stream_index": light,
            "subhalo_id": subhalo,
            "camera": camera,
            "global_sample_ids": sorted(group["global_ids"]),
            "sample_count": len(group["global_ids"]),
            "worst_center_delta_pixels": max_delta,
            "failure_mode_hints": hints,
            "regularizer_fit_methods": sorted({str(row.get("regularizer_fit_method", "")) for row in audit_group if row.get("regularizer_fit_method") not in (None, "")}),
            "amplitude_fit_methods": sorted({str(row.get("amplitude_method", row.get("amplitude_init_method", ""))) for row in audit_group if row.get("amplitude_method", row.get("amplitude_init_method", "")) not in (None, "")}),
            "regularizer_fit_warning": any(_bool(row, "regularizer_fit_warning") for row in audit_group),
            "amplitude_fit_warning": any(_bool(row, "amplitude_fit_warning") for row in audit_group),
            "amplitude_center_warning": any(_bool(row, "amplitude_center_warning") for row in audit_group),
            "mass_center_decision": "",
            "light_center_decision": "",
            "regularizer_mge_decision": "",
            "amplitude_mge_decision": "",
            "audit_acceptance_components": "",
            "human_note": "",
        }
        exact_rows.append(item)
        family_key = (
            "family", subhalo, camera
        ) if subhalo is not None and camera not in (None, "") else (
            "exact", kappa, light
        )
        family_map[family_key].append(item)

    family_rows = []
    for key, items in family_map.items():
        family_rows.append(
            {
                "group_kind": key[0],
                "subhalo_id": items[0]["subhalo_id"],
                "camera": items[0]["camera"],
                "kappa_stream_indices": sorted({int(x["kappa_stream_index"]) for x in items}),
                "lens_light_stream_indices": sorted({int(x["lens_light_stream_index"]) for x in items if x["lens_light_stream_index"] is not None}),
                "global_sample_ids": sorted({gid for x in items for gid in x["global_sample_ids"]}),
                "exact_row_count": len(items),
                "sample_count": sum(int(x["sample_count"]) for x in items),
                "worst_center_delta_pixels": max(float(x["worst_center_delta_pixels"]) for x in items),
                "regularizer_fit_warning": any(bool(x["regularizer_fit_warning"]) for x in items),
                "amplitude_fit_warning": any(bool(x["amplitude_fit_warning"]) for x in items),
                "amplitude_center_warning": any(bool(x["amplitude_center_warning"]) for x in items),
                "mass_center_family_policy": "",
                "light_center_family_policy": "",
                "regularizer_mge_family_policy": "",
                "amplitude_mge_family_policy": "",
                "audit_acceptance_components": "",
                "human_note": "",
            }
        )
    family_rows.sort(key=lambda x: (-float(x["worst_center_delta_pixels"]), str(x["subhalo_id"]), str(x["camera"])))

    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    exact_csv = out / "exact_lens_row_review.csv"
    with exact_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(exact_rows[0].keys()) if exact_rows else ["kappa_stream_index"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in exact_rows:
            writer.writerow({**row, "global_sample_ids": json.dumps(row["global_sample_ids"]), "failure_mode_hints": json.dumps(row["failure_mode_hints"])})
    family_csv = out / "physical_family_review.csv"
    with family_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(family_rows[0].keys()) if family_rows else ["group_kind"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in family_rows:
            writer.writerow({
                **row,
                "kappa_stream_indices": json.dumps(row["kappa_stream_indices"]),
                "lens_light_stream_indices": json.dumps(row["lens_light_stream_indices"]),
                "global_sample_ids": json.dumps(row["global_sample_ids"]),
            })
    (out / "curation_review.json").write_text(
        json.dumps(
            {
                "sample_findings": len(selected),
                "exact_lens_rows": len(exact_rows),
                "physical_groups": len(family_rows),
                "metadata_grouping_available": any(row["group_kind"] == "family" for row in family_rows),
                "exact_rows": exact_rows,
                "physical_groups_detail": family_rows,
                "note": "Family grouping transfers review context/policies only; exact stream rows remain coordinate-sensitive identity unless transformation metadata is explicit. Decisions are component-specific: mass centre, light centre, regularizer MGE, amplitude MGE, and explicit audit acceptance components.",
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    print(
        f"[mock-curation-review] samples={len(selected)} exact_rows={len(exact_rows)} "
        f"physical_groups={len(family_rows)} output={out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
