"""Read-only, paginated literature reconstruction exports from saved production.

Production owns physical grouping. Export sample overrides never alter it.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
from utils.publication_style import PUBLICATION_RC
from utils.slacs_display_names import slacs_display_name
import numpy as np
import torch

from utils.plot_orientation import imshow_tensor
from utils.plot_style import semantic_panel_style
from utils.production_report import (
    _display2d, _map2d, _sample_aligned_payload_item,
    _weighted_residual_for_collection,
)

_COLUMNS = (
    ("Source plane", "source"), ("Convergence κ", "convergence"),
    ("Lens light", "lens_light"), ("Lensed source", "source"),
    ("Total model", "measurement"), ("Weighted residual", "residual"),
)


def _true(value):
    if str(value).lower() in {"true", "1"}:
        return True
    if str(value).lower() in {"false", "0"}:
        return False
    raise ValueError(f"Expected a persisted boolean, got {value!r}")


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_paper_system(spec):
    """Select one sample and summarize a frozen, persisted primary ensemble.

    Uses saved physical, amplitude-scaled endpoint maps without inverse mappings,
    amplitude multiplication, refitting, recentering or new forward evaluation.
    A current completed production report must already exist.
    """
    unknown = set(spec) - {"result_root", "sample_id", "label"}
    if unknown:
        raise ValueError(f"Unknown system options: {sorted(unknown)}")
    root = Path(spec["result_root"]).expanduser().resolve()
    cache_path = root / "evaluation/evaluation_data.pt"
    table_path = root / "production/samples.tsv"
    capability_path = root / "production/capabilities.json"
    for path in (cache_path, table_path, capability_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; complete production review/rebuild before export")
    # Prevent using a report that predates a changed cache or saved review.
    for path in (cache_path, root / "production/review.yaml", root / "production/selection.yaml"):
        if path.is_file() and path.stat().st_mtime_ns > table_path.stat().st_mtime_ns:
            raise ValueError(f"{path} is newer than samples.tsv; rebuild production before export")
    with table_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    capabilities = json.loads(capability_path.read_text())
    system_id = str(capabilities.get("system_id", "")).strip()
    if not system_id:
        raise ValueError(f"Missing saved system identity in {capability_path}")
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    if cache.get("sample_maps_are_amplitude_scaled_physical") is False:
        raise ValueError("Paper export requires amplitude-scaled physical endpoint maps")
    model = cache["full_y_samples"]
    runs, batch = model.shape[:2]
    if len(rows) != runs * batch:
        raise ValueError("Production table and cached ensemble have different sample counts")
    # Parse scientific identities; never treat TSV row number as tensor index.
    indices = {}
    for row in rows:
        sid = row["sample_id"]
        match = re.fullmatch(r"run(\d+)_sample(\d+)", sid)
        if match is None:
            raise ValueError(f"Unrecognized canonical sample ID: {sid}")
        run, sample = map(int, match.groups())
        if run >= runs or sample >= batch or sid in indices:
            raise ValueError(f"Duplicate or out-of-range sample ID: {sid}")
        index = run * batch + sample
        if index in indices.values():
            raise ValueError(f"Duplicate tensor identity: {sid}")
        indices[sid] = index
    candidates = cache.get("production_candidate_rows")
    if candidates is not None:
        cache_rows = {row["sample_id"]: row for row in candidates}
        if set(cache_rows) != set(indices):
            raise ValueError("Production/cache sample identities disagree")
        for row in rows:
            base = cache_rows[row["sample_id"]]
            if not np.isclose(float(row["chi2"]), float(base["chi2"]), equal_nan=True):
                raise ValueError("Production/cache chi-square values disagree; rebuild production")
    primary = [row for row in rows if _true(row["reviewed_primary_selected"])]
    if not primary:
        raise ValueError(f"{system_id}: reviewed primary group is empty")
    for row in primary:
        if not _true(row["hard_valid"]) or row.get("manual_state") == "exclude":
            raise ValueError("Persisted primary group includes invalid/excluded samples")
    primary.sort(key=lambda row: indices[row["sample_id"]])
    eligible = [row for row in primary if np.isfinite(float(row["chi2"]))]
    if not eligible:
        raise ValueError(f"{system_id}: no primary sample has finite chi-square")
    override = spec.get("sample_id")
    if override is None:
        selected = min(eligible, key=lambda row: float(row["chi2"]))
    else:
        matches = [row for row in eligible if row["sample_id"] == override]
        if not matches:
            raise ValueError(f"{system_id}: override {override!r} is not a finite-fit primary-group sample")
        selected = matches[0]
    # A per-pixel summary requires common physical grids, not just equal arrays.
    for name in ("source_grid_center_x_arcsec", "source_grid_center_y_arcsec"):
        values = [float(row.get(name, 0.0) or 0.0) for row in primary]
        if not np.allclose(values, values[0], rtol=0, atol=1e-12):
            raise ValueError(f"{system_id}: primary source grids differ ({name}); median is undefined")
    member_indices = [indices[row["sample_id"]] for row in primary]
    selected_index = indices[selected["sample_id"]]
    fields = ("full_source_samples", "full_convergence_samples", "full_lens_light_samples",
              "full_y_source_only_samples", "full_y_samples")
    representative, median = [], []
    for col, name in enumerate(fields):
        values = cache.get(name)
        if values is None:
            representative.append(None)
            if col < 4:
                median.append(None)
            continue
        if tuple(values.shape[:2]) != (runs, batch):
            raise ValueError(f"Unaligned cached field: {name}")
        flat = values.reshape(runs * batch, *values.shape[2:])
        convert = _display2d if col == 4 else _map2d
        representative.append(convert(flat[selected_index]))
        if col < 4:
            maps = np.stack([convert(flat[i]) for i in member_indices])
            if not np.isfinite(maps).all():
                raise ValueError(f"Nonfinite primary maps in {name}")
            median.append(np.median(maps, axis=0))
    if any(representative[i] is None for i in (0, 1, 4)):
        raise ValueError("Missing required source, convergence or total-model maps")
    sigma = cache.get("sigma")
    if sigma is None:
        raise ValueError("Weighted residual export requires the saved sigma map")
    def observation_item(name):
        values = cache.get(name)
        if values is not None and values.ndim == 5 and tuple(values.shape[:2]) == (runs, batch):
            values = values.reshape(runs * batch, *values.shape[2:])
        return _sample_aligned_payload_item(
            values, index=selected_index, row=selected, total_rows=runs * batch,
        )
    representative.append(_weighted_residual_for_collection(
        model.reshape(runs * batch, *model.shape[2:])[selected_index],
        observation_item("y_n"), sigma=observation_item("sigma"),
        valid_mask=observation_item("eval_mask"),
    ))
    styles = []
    for col, (_, quantity) in enumerate(_COLUMNS):
        images = [representative[col]] + ([median[col]] if col < 4 else [])
        available = [image.ravel() for image in images if image is not None]
        styles.append(semantic_panel_style(np.concatenate(available), quantity) if available else None)
    provenance = {
        "system_id": system_id, "label": str(spec.get("label", system_id)),
        "result_root": str(root), "sample_id": selected["sample_id"],
        "selection": "minimum_primary_chi2" if override is None else "display_override",
        "chi2": float(selected["chi2"]), "primary_count": len(primary),
        "primary_sample_ids": [row["sample_id"] for row in primary],
        "primary_mode": selected.get("mode_id", ""),
        "component_ownership": capabilities.get("component_ownership", {}),
        "pixel_scales": cache.get("pixel_scales", {}),
        "source_grid_center": cache.get("source_grid_center"),
        "display_normalizations": [None if style is None else {
            "column": _COLUMNS[i][0], "cmap": style.cmap,
            "vmin": float(style.norm.vmin), "vmax": float(style.norm.vmax),
            "normalization": type(style.norm).__name__,
        } for i, style in enumerate(styles)],
        "input_sha256": {str(path.relative_to(root)): _hash(path) for path in
                         (cache_path, table_path, capability_path, root / "production/review.yaml",
                          root / "production/selection.yaml") if path.is_file()},
    }
    return {"provenance": provenance, "representative": representative, "median": median, "styles": styles}


def prepare_paper_systems(specs):
    """Load in caller order. No writes to the results or export folder."""
    if not specs:
        raise ValueError("Add at least one result root to SYSTEMS")
    systems = [load_paper_system(spec) for spec in specs]
    identities = [system["provenance"]["system_id"] for system in systems]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate system identities; choose one result root per system")
    return systems


def render_paper_page(systems, *, kind, page_number=1, page_count=1):
    """Return an open figure; caller owns display, saving and closing."""
    if kind not in {"representative", "median"} or not systems:
        raise ValueError("Choose representative/median and at least one system")
    columns = _COLUMNS if kind == "representative" else _COLUMNS[:4]
    # Physical panel size is identical in both figure families. Missing optional
    # fields keep their slot, so columns cannot silently shift between systems.
    with plt.rc_context({**PUBLICATION_RC, "font.size": 9, "axes.titlesize": 10, "pdf.fonttype": 42}):
        panel, bar_width, bar_pad, column_gap = 1.65, 0.055, 0.04, 0.42
        left, right, top, bottom, row_gap = 0.48, 0.28, 0.47, 0.08, 0.15
        width = left + right + len(columns) * (panel + bar_pad + bar_width) + (len(columns) - 1) * column_gap
        height = top + bottom + len(systems) * panel + (len(systems) - 1) * row_gap
        fig = plt.figure(figsize=(width, height))
        widths = []
        for col in range(len(columns)):
            widths.extend([panel, bar_pad, bar_width])
            if col < len(columns) - 1:
                widths.append(column_gap)
        grid = fig.add_gridspec(len(systems), len(widths), width_ratios=widths,
                                left=left / width, right=1 - right / width,
                                top=1 - top / height, bottom=bottom / height,
                                wspace=0, hspace=row_gap / panel)
        title = "Selected-sample reconstructions" if kind == "representative" else "Pixelwise median reconstructions"
        # Page identity remains in the export metadata; no in-figure suptitle.
        for row, system in enumerate(systems):
            for col, (label, _) in enumerate(columns):
                ax = fig.add_subplot(grid[row, 4 * col])
                colorbar_ax = fig.add_subplot(grid[row, 4 * col + 2])
                image = system[kind][col]
                if image is None:
                    ax.text(0.5, 0.5, "Unavailable", ha="center", va="center", transform=ax.transAxes, color="0.5")
                    ax.set_box_aspect(1)
                    colorbar_ax.axis("off")
                else:
                    style = system["styles"][col]
                    artist = imshow_tensor(ax, image, cmap=style.cmap, norm=style.norm)
                    bar = fig.colorbar(artist, cax=colorbar_ax)
                    bar.set_ticks(style.ticks, labels=style.ticklabels)
                    bar.ax.tick_params(labelsize=6)
                ax.set_xticks([]); ax.set_yticks([])
                if row == 0:
                    ax.set_title(label, pad=7)
                if col == 0:
                    ax.set_ylabel(slacs_display_name(system["provenance"]["system_id"]),
                                  fontsize=10, fontweight="bold", labelpad=9)
        return fig


def export_paper_systems(systems, output_dir, *, rows_per_figure=3, dpi=300):
    """Write separate selected-sample/median PNG+PDF pages and provenance."""
    if isinstance(rows_per_figure, bool) or not isinstance(rows_per_figure, int) or rows_per_figure < 1:
        raise ValueError("rows_per_figure must be a positive integer")
    if not systems:
        raise ValueError("No prepared systems to export")
    output_dir = Path(output_dir).expanduser().resolve()
    for system in systems:
        result = Path(system["provenance"]["result_root"])
        if output_dir == result or result in output_dir.parents:
            raise ValueError("Choose an export directory outside the source result roots")
    output_dir.mkdir(parents=True, exist_ok=True)
    pages = [systems[i:i + rows_per_figure] for i in range(0, len(systems), rows_per_figure)]
    paths = []
    for kind in ("representative", "median"):
        for number, page in enumerate(pages, start=1):
            fig = render_paper_page(page, kind=kind, page_number=number, page_count=len(pages))
            try:
                for extension in ("png", "pdf"):
                    path = output_dir / f"{kind}_{number:02d}.{extension}"
                    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.06)
                    paths.append(path)
            finally:
                plt.close(fig)
    manifest = {
        "schema_version": 1, "rows_per_figure": rows_per_figure, "dpi": dpi,
        "median_definition": "pixelwise median of saved maps in the frozen reviewed primary group",
        "median_lensed_source": "median of saved post-PSF lensed-source images; no new forward model",
        "display": "QC semantic normalization shared within each system/column across both families; residual [-5,5]",
        "systems": [system["provenance"] for system in systems],
        "pages": [{"number": i, "system_ids": [s["provenance"]["system_id"] for s in page]}
                  for i, page in enumerate(pages, 1)],
        "files": [path.name for path in paths],
    }
    (output_dir / "export_provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (output_dir / "selection.tsv").open("w", newline="") as stream:
        fields = ["system_id", "label", "sample_id", "selection", "chi2", "primary_count", "primary_mode", "result_root"]
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader(); writer.writerows(manifest["systems"])
    return paths
