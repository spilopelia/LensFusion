"""Human-facing precompute population plots from authoritative materialized inputs.

No rerendering, fitting, inference repeats or sample selection occurs here. Each
chunk writes scalar rows before MGE; aggregation can include failed-fit systems.
"""
from __future__ import annotations

import csv
from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from forward_operator.lens_light_fit_mask import select_foreground_light_fit_mask
from forward_operator.lens_light_mge import minimum_mge_fit_pixels
from utils.mge_precompute import load_mge_fit_inputs
from utils.mock_campaign import atomic_write_json

SCHEMA = "mock-population-summary-v6"


def _array(value):
    return torch.as_tensor(value).detach().cpu().numpy()


def _support_row(row, phase, info):
    for key, field in (("fit_pixels", "fit_pixels"), ("strict_fit_pixels", "strict_fit_pixels"),
                       ("admission_activated", "activated"), ("core_arc_pixels", "admitted_core_arc_pixels"),
                       ("core_center_arc_occluded", "core_center_arc_occluded")):
        row[f"{phase}_{key}"] = None if info is None or field not in info else int(info[field])
    row[f"{phase}_trigger_reason"] = None if info is None else info["trigger_reason"]


def _cached_support_rows(rows, cache_root):
    from utils.mge_cache_index import load_mge_cache_index
    from forward_operator.lens_light_regularizer_mge import PROFILE_CACHE_SCHEMA, load_cached_profile_by_key
    from forward_operator.lens_light_mge import AMPLITUDE_MGE_CACHE_SCHEMA, load_persistent_lens_light_mge_result
    index = load_mge_cache_index(Path(cache_root))
    full_by_manifest = {}
    for row in rows:
        cached = index.sample(row["sample_id"])
        if cached is None:
            raise ValueError(f"missing fitted support index for sample {row['sample_id']}")
        amp = load_persistent_lens_light_mge_result(Path(cache_root) / "amplitude" / AMPLITUDE_MGE_CACHE_SCHEMA, cached["amplitude_cache_key"])
        if "regularizer" not in index.required_phases:
            manifest = cached["manifest_path"]
            if manifest not in full_by_manifest:
                from utils.mock_full_reference import load_full_reference_samples
                import json
                bundle = json.loads(Path(manifest).read_text())["provenance"]["input_path"]
                full_by_manifest[manifest] = load_full_reference_samples(cache_root,bundle)
            full = full_by_manifest[manifest][row["sample_id"]]
            count = int(full["fit_mask"].sum())
            _support_row(row,"amplitude",amp["foreground_support"])
            _support_row(row,"regularizer",dict(fit_pixels=count,strict_fit_pixels=count,
                activated=False,admitted_core_arc_pixels=0,core_center_arc_occluded=False,
                trigger_reason="full_image_strict_arc_exclusion"))
            _support_row(row,"outer_regularizer",None)
            continue
        reg = load_cached_profile_by_key(Path(cache_root) / "regularizer" / PROFILE_CACHE_SCHEMA, cached["regularizer_cache_key"])
        if amp is None or reg is None:
            raise ValueError(f"missing indexed fitted support sidecar for sample {row['sample_id']}")
        for phase, info in (("amplitude", amp["foreground_support"]),
                            ("regularizer", reg["fit_support"]["inner_admission"]),
                            ("outer_regularizer", reg["fit_support"]["outer_admission"])):
            # Compare recomputed inner support to the authoritative fit product.
            if phase != "outer_regularizer" and row[f"{phase}_fit_pixels"] != info["fit_pixels"]:
                raise ValueError(f"population/fitted support mismatch for sample {row['sample_id']} phase {phase}")
            _support_row(row, phase, info)


def bundle_population_rows(bundle: Path, *, mge_cache_root: Path | None = None) -> list[dict[str, Any]]:
    payload = load_mge_fit_inputs(bundle)
    if mge_cache_root is not None:
        from utils.mge_cache_generation import effective_fit_payload
        payload = effective_fit_payload(payload, mge_cache_root)
    op = payload["operator_config"]
    masks = payload["mask_bundle"]
    measurement = _array(payload["measurement"])
    sigma = _array(payload["noise_sigma"])
    arc = _array(masks["arc_pixels"]).astype(bool)
    valid = _array(masks["valid_pixel_mask"]).astype(bool)
    reviewed = _array(payload["reviewed_light_exclusion_mask"]).astype(bool)
    centres = _array(payload["light_center_yx"])
    ids = _array(payload["global_sample_indices"]).reshape(-1)
    selection_path = Path(bundle).with_name("mock_measurement_selection.json")
    selection = {}
    if selection_path.is_file():
        records = json.loads(selection_path.read_text())["records"]
        selection = {int(r["experiment_sample_id"]): r for r in records}
        if len(selection) != len(records) or set(selection) != set(map(int, ids)):
            raise ValueError("Population selection records must match bundle sample identities")
    parameters = payload.get("mock_noise_parameters", {}) or {}
    pixel_scale = float(op["image_fov"]) / (measurement.shape[-2] - 1)
    policy = op.get("foreground_mask_policy")
    if policy is None:
        raise ValueError("population support plots require the persisted foreground mask policy")
    observation = payload["observation_center"]
    light_centres = centres
    centres = _array(observation["center_yx"])
    core_radius = policy.get("core_radius_pixels")
    if core_radius is None:
        core_radius = float(policy["core_radius_arcsec"]) / pixel_scale
    mge = op["amplitudes"]["lens_light"]["mge"]
    regs = [r for r in op["regularizers"]["image_plane"] if r.get("radial_geometry") == "elliptical_mge_profile"]
    reg_fit_radius = float(regs[0]["ellipse_mge_profile_inner_radius_pixels"])
    curation = payload.get("mock_curation_rows", []) or []
    rows = []
    yy, xx = np.indices(measurement.shape[-2:])
    for i, sample_id in enumerate(ids):
        record = selection.get(int(sample_id), {})
        row = {"sample_id": int(sample_id), "pixel_scale_arcsec": pixel_scale}
        for key in ("realized_einstein_radius_arcsec", "realized_source_hlr_arcsec", "source_amplitude",
                    "lens_light_amplitude", "realized_log10_peak_contrast", "source_over_lens_arc_flux_ratio",
                    "significant_connected_component_count", "acceptance_reason",
                    "arc_angular_coverage_deg", "arc_annular_flux_fraction",
                    "arc_dominant_flux_fraction", "arc_radial_scatter_fraction"):
            row[key] = record.get(key)
        for key in ("background_sigma", "signal_variance_coefficient"):
            row[key] = None if key not in parameters else float(_array(parameters[key]).reshape(-1)[i])
        good = valid[i, 0] & np.isfinite(measurement[i, 0]) & np.isfinite(sigma[i, 0]) & (sigma[i, 0] > 0)
        noise = sigma[i, 0][good]
        for q, value in zip((0, 50, 95, 100), np.percentile(noise, (0, 50, 95, 100)) if noise.size else [None]*4):
            row[f"pixel_sigma_p{q}"] = None if value is None else float(value)
        row["observation_center_policy"] = observation.get("metadata", {}).get("center_mode", "unknown")
        row["center_search_performed"] = int(observation.get("metadata", {}).get("center_search_performed", True))
        search_rows = observation.get("metadata", {}).get("foreground_support")
        if search_rows is not None and len(search_rows) != len(ids):
            raise ValueError("Population centre-support metadata must match bundle samples")
        search_info = None if search_rows is None else search_rows[i]
        _support_row(row, "center_search", search_info)
        applied = observation.get("metadata", {}).get("reviewed_campaign_centres", {}).get("applied", [])
        row["reviewed_campaign_center_applied"] = int(any(int(e["sample_id"]) == int(sample_id) for e in applied))
        source = masks.get("source_only_image")
        foreground = payload.get("foreground_only_image", masks.get("host_lens_light_image"))
        row["source_fraction_at_observation_center"] = None
        row["source_snr_at_observation_center"] = None
        row["source_dominated_observation_center"] = None
        if source is not None and foreground is not None:
            cy, cx = np.floor(centres[i] + .5).astype(int)
            src = max(0., float(_array(source)[i, 0, cy, cx]))
            fore = max(0., float(_array(foreground)[i, 0, cy, cx]))
            row["source_fraction_at_observation_center"] = src / (src + fore) if src + fore > 0 else None
            row["source_snr_at_observation_center"] = src / float(sigma[i, 0, cy, cx])
            row["source_dominated_observation_center"] = int(src > fore and src >= 5 * float(sigma[i, 0, cy, cx]))
        # Outer support depends on the fitted inner centre. Never estimate it
        # from a pre-fit seed; indexed sidecars populate these fields later.
        _support_row(row, "outer_regularizer", None)
        rr = np.hypot(yy - centres[i, 0], xx - centres[i, 1])
        row["light_center_y"], row["light_center_x"] = map(float, light_centres[i])
        row["observation_center_y"], row["observation_center_x"] = map(float, centres[i])
        row["observation_to_light_pixels"] = float(np.linalg.norm(centres[i] - light_centres[i]))
        for phase, component, fit_radius, num_gaussians in (
            ("amplitude", "amplitude_mge", float(mge["fit_radius_pixels"]), int(mge["num_gaussians"])),
            ("regularizer", "regularizer_inner_mge", reg_fit_radius, int(regs[0]["ellipse_mge_profile_num_gaussians"])),
        ):
            phase_curation = curation[i].get(phase + "_mge", {}) if curation else {}
            settings = phase_curation.get("settings", {})
            fit_radius = float(settings.get("fit_radius_pixels", fit_radius))
            num_gaussians = int(settings.get("num_gaussians", num_gaussians))
            setting = policy[component]
            core = rr <= core_radius
            fit, support = select_foreground_light_fit_mask(good, aperture_mask=rr <= fit_radius,
                arc_exclusion_mask=arc[i, 0] if setting["exclude_arcs"] else None,
                reviewed_light_exclusion_mask=reviewed[i, 0], protected_core_mask=core,
                admission_mode=setting["core_admission"], minimum_support=minimum_mge_fit_pixels(num_gaussians),
                protected_core_center_yx=centres[i])
            _support_row(row, phase, support)
            row[f"{phase}_fit_pixels"] = int(fit.sum())
            row[f"{phase}_strict_fit_pixels"] = support["strict_fit_pixels"]
            row[f"{phase}_admission_activated"] = int(support["activated"])
            row[f"{phase}_core_arc_pixels"] = support["admitted_core_arc_pixels"]
            row[f"{phase}_core_radius_pixels"] = core_radius
            row[f"{phase}_core_arc_fraction"] = float((core & arc[i, 0]).sum() / max(1, int(core.sum())))
        rows.append(row)
    return rows


def write_bundle_population_rows(bundle: Path) -> Path:
    """Publish chunk-owned rows atomically, before either MGE phase runs."""
    path = Path(bundle).with_name("population_summary_rows.json")
    atomic_write_json(path, {"schema": SCHEMA, "rows": bundle_population_rows(bundle)})
    return path


def render_population_summary(materialized_root: Path, output_dir: Path, *, expected_samples: int,
                              allow_incomplete: bool = False, mge_cache_root: Path | None = None) -> dict:
    """Read materialized chunks directly; missing coverage must be explicit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for bundle in sorted(Path(materialized_root).glob("**/mge_fit_inputs.pt")):
        # Refresh directly from scientific input bytes, never trust stale summary rows.
        rows.extend(bundle_population_rows(bundle, mge_cache_root=mge_cache_root))
    if not rows:
        raise ValueError("No materialized population is available for plotting")
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids) or any(i < 0 or i >= expected_samples for i in ids):
        raise ValueError("Population summary has duplicate or out-of-range sample identities")
    complete = set(ids) == set(range(expected_samples))
    if not complete and not allow_incomplete:
        raise ValueError("Incomplete population coverage; pass --allow-incomplete for a labelled partial summary")
    rows.sort(key=lambda r: r["sample_id"])
    if mge_cache_root is not None:
        _cached_support_rows(rows, mge_cache_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    title = f"Materialized population: {len(rows):,}/{expected_samples:,} systems" + (" (INCOMPLETE)" if not complete else "")
    def values(key):
        return np.asarray([np.nan if r.get(key) is None else float(r[key]) for r in rows])
    def histogram(ax, key, label):
        data = values(key); data = data[np.isfinite(data)]
        if data.size:
            bins = min(40, max(8, int(np.sqrt(data.size))))
            if key in {"lens_light_amplitude", "source_over_lens_arc_flux_ratio"} and np.all(data > 0) and data.max() > data.min():
                bins = np.geomspace(data.min(), data.max(), bins + 1)
                ax.set_xscale("log")
            ax.hist(data, bins=bins, color="#3b6b91", alpha=.9)
        else:
            ax.text(.5, .5, "Unavailable in saved inputs", ha="center", transform=ax.transAxes)
        ax.set_xlabel(label); ax.set_ylabel("Systems")
        ax.set_title(f"Available: {len(data):,}/{len(rows):,}", fontsize=9)
        ax.grid(alpha=.15)
    def figure_hist(filename, items):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
        for ax, (key, label) in zip(axes.flat, items): histogram(ax, key, label)
        fig.suptitle(title + "\nCounts describe physical systems, including failed MGE fits", fontsize=12)
        fig.savefig(out / filename, dpi=160, bbox_inches="tight", pad_inches=.2); plt.close(fig)
    figure_hist("population_overview.png", [
        ("realized_einstein_radius_arcsec", "Realized Einstein radius [arcsec]"),
        ("realized_source_hlr_arcsec", "Native COSMOS source HLR [arcsec]"),
        ("source_amplitude", "GT source amplitude"), ("lens_light_amplitude", "GT lens-light amplitude"),
        ("realized_log10_peak_contrast", "Post-PSF log10(source/lens peak)"),
        ("source_over_lens_arc_flux_ratio", "Integrated source/lens flux inside arcs"),
    ])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, key, label in zip(axes.flat[:2], ("background_sigma", "signal_variance_coefficient"),
                             ("Background sigma", "Signal variance coefficient")):
        histogram(ax, key, label)
    for q in (0, 50, 95, 100):
        data = values(f"pixel_sigma_p{q}"); data = data[np.isfinite(data)]
        if data.size: axes[0, 2].hist(data, bins=30, histtype="step", label=f"p{q}")
    axes[0, 2].set_xlabel("Per-system pixel sigma quantiles"); axes[0, 2].set_ylabel("Systems"); axes[0, 2].legend()
    histogram(axes[1, 0], "regularizer_core_arc_fraction", "Fraction of protected core marked as arc")
    for ax, suffix in ((axes[1, 1], "fit_pixels"), (axes[1, 2], "core_arc_pixels")):
        amplitude, regularizer = values(f"amplitude_{suffix}"), values(f"regularizer_{suffix}")
        _, edges = np.histogram(np.concatenate((amplitude, regularizer)), bins=30)
        if np.array_equal(amplitude, regularizer):
            ax.hist(amplitude, bins=edges, histtype="step", label="amplitude = regularizer")
        else:
            ax.hist(amplitude, bins=edges, histtype="step", label="amplitude")
            ax.hist(regularizer, bins=edges, histtype="step", label="regularizer")
    for ax, label in zip(axes[1, 1:], ("Eligible regularizer MGE pixels", "Admitted central arc pixels")):
        ax.set_xlabel(label); ax.set_ylabel("Systems"); ax.legend()
    fig.suptitle(title + "\nProtected core admission is a foreground-contamination assumption", fontsize=12)
    fig.savefig(out / "noise_and_foreground_support.png", dpi=160, bbox_inches="tight", pad_inches=.2); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    pairs = [("realized_einstein_radius_arcsec", "realized_source_hlr_arcsec", r"$\theta_{\rm E}$ [arcsec]", "Source HLR [arcsec]"),
             ("realized_log10_peak_contrast", "source_over_lens_arc_flux_ratio", "log10(source/lens peak)", "Arc source/lens flux ratio"),
             ("regularizer_core_arc_fraction", "regularizer_fit_pixels", "Core arc overlap fraction", "Eligible regularizer MGE pixels")]
    for ax, (xkey, ykey, xlabel, ylabel) in zip(axes, pairs):
        x, y = values(xkey), values(ykey); valid_pair = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[valid_pair], y[valid_pair], s=7, alpha=.35, rasterized=True)
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.grid(alpha=.15)
        if ykey == "source_over_lens_arc_flux_ratio" and valid_pair.any() and np.all(y[valid_pair] > 0):
            ax.set_yscale("log")
    fig.suptitle(title, fontsize=12); fig.savefig(out / "population_relations.png", dpi=160, bbox_inches="tight", pad_inches=.2); plt.close(fig)
    figure_hist("centres_and_admission.png", [
        ("observation_to_light_pixels", "Observation–supplied light offset [pixels]"),
        ("amplitude_strict_fit_pixels", "Amplitude strict support [pixels]"),
        ("regularizer_strict_fit_pixels", "Inner regularizer strict support [pixels]"),
        ("amplitude_admission_activated", "Amplitude core admission (0/1)"),
        ("regularizer_admission_activated", "Inner regularizer core admission (0/1)"),
        ("regularizer_core_arc_pixels", "Restored inner arc pixels"),
    ])
    with (out / "population.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    contamination_rows = [r for r in rows if r["source_dominated_observation_center"] == 1 and any(
        r[f"{phase}_admission_activated"] == 1 for phase in ("center_search", "amplitude", "regularizer"))]
    with (out / "core_contamination_review.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(contamination_rows)
    summary = {"schema": SCHEMA, "systems": len(rows), "expected_systems": expected_samples,
               "coverage": "complete" if complete else "incomplete", "source": str(materialized_root),
               "notes": "GT population, not inference outcomes. Core arc admission permits source contamination.",
               "quantiles": {key: dict(zip(("p0", "p50", "p95", "p100"), map(float, np.percentile(v, (0,50,95,100)))))
                             for key in rows[0] if key not in {"sample_id", "observation_center_policy", "acceptance_reason"} and not key.endswith("_trigger_reason") and (v := values(key)[np.isfinite(values(key))]).size}}
    summary["selection_acceptance_reasons"] = dict(Counter(r["acceptance_reason"] for r in rows if r["acceptance_reason"] is not None))
    summary["observation_center_policies"] = dict(Counter(r["observation_center_policy"] for r in rows))
    summary["center_search_performed_systems"] = sum(r["center_search_performed"] for r in rows)
    summary["source_contamination_review"] = {"available_systems": sum(r["source_dominated_observation_center"] is not None for r in rows),
        "review_systems": len(contamination_rows), "sample_ids": [r["sample_id"] for r in contamination_rows],
        "rule": "Admitted search or inner support; GT source dominates the observation-centre pixel and source >= 5 sigma. Human review diagnostic, not automatic MGE failure or READY clearance."}
    summary["admission_counts"] = {
        phase: {"available_systems": sum(r[f"{phase}_admission_activated"] is not None for r in rows),
                "activated_systems": sum(r[f"{phase}_admission_activated"] == 1 for r in rows),
                "trigger_reasons": dict(Counter(r[f"{phase}_trigger_reason"] for r in rows if r[f"{phase}_trigger_reason"] is not None))}
        for phase in ("center_search", "amplitude", "regularizer", "outer_regularizer")}
    # Boundary rejection statistics are recorded during candidate selection;
    # accepted-source flux metrics alone cannot reconstruct rejected attempts.
    boundary_attempts = []
    manifests = sorted(Path(materialized_root).rglob('mock_measurement_selection.json'))
    for manifest in manifests:
        info = json.loads(manifest.read_text())
        diag = info.get('config', {}).get('source_boundary_diagnostics', {})
        boundary_attempts.extend(diag.get('attempts', []))
    if boundary_attempts:
        discarded = [row for row in boundary_attempts if row['rejected']]
        with (out / 'source_boundary_attempts.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(boundary_attempts[0]))
            writer.writeheader(); writer.writerows(boundary_attempts)
        boundary_summary = dict(attempted=len(boundary_attempts), rejected=len(discarded),
            rejection_fraction=len(discarded)/len(boundary_attempts),
            unique_rejected_sources=len({r['source_logical_index'] for r in discarded}),
            affected_systems=len({r['experiment_sample_id'] for r in discarded}),
            counted_manifests=len(manifests),
            note='Candidate attempts are not independent sources; accepted population remains fixed by retry policy')
        atomic_write_json(out / 'source_boundary_summary.json', boundary_summary)
        summary['source_boundary'] = boundary_summary
        fig, axes = plt.subplots(1, 2, figsize=(11,4), constrained_layout=True)
        for ax, key in zip(axes, ('border_flux_fraction','border_peak_fraction')):
            for subset, label in (([r for r in boundary_attempts if not r['rejected']], 'retained at boundary gate'),
                                  (discarded, 'rejected')):
                if subset:
                    ax.hist([r[key] for r in subset], bins=np.linspace(0, 1, 81),
                        histtype='step', label=label)
            ax.set(xlabel=key, ylabel='Candidate attempts'); ax.legend()
        fig.savefig(out / 'source_boundary_rejections.png', dpi=160)
        plt.close(fig)
    atomic_write_json(out / "summary.json", summary)
    if mge_cache_root is not None:
        render_foreground_support_overlays(materialized_root, mge_cache_root, out, rows)
    return summary


def render_foreground_support_overlays(materialized_root, cache_root, output_dir, rows):
    """Overlay persisted production supports, including the post-inner-fit outer annulus."""
    import matplotlib.pyplot as plt
    from utils.plot_orientation import imshow_tensor
    from utils.mge_cache_index import load_mge_cache_index
    from forward_operator.lens_light_regularizer_mge import PROFILE_CACHE_SCHEMA, load_cached_profile_by_key
    from forward_operator.lens_light_mge import AMPLITUDE_MGE_CACHE_SCHEMA, load_persistent_lens_light_mge_result

    index = load_mge_cache_index(Path(cache_root))
    # Representative extremes plus an admitted case; selection is diagnostic only.
    priority = [max(rows, key=lambda r: r["observation_to_light_pixels"])["sample_id"],
                max(rows, key=lambda r: r.get("source_fraction_at_observation_center") or 0)["sample_id"],
                min(rows, key=lambda r: r["amplitude_strict_fit_pixels"])["sample_id"], rows[0]["sample_id"]]
    priority.extend(r["sample_id"] for r in rows if r["center_search_admission_activated"] or r["amplitude_admission_activated"] or r["regularizer_admission_activated"])
    selected = list(dict.fromkeys(priority))[:6]
    fig, axes = plt.subplots(len(selected), 4, figsize=(14, 3.4 * len(selected)), squeeze=False, layout="constrained")
    targets = {sample_id: i for i, sample_id in enumerate(selected)}
    for bundle in sorted(Path(materialized_root).glob("**/mge_fit_inputs.pt")):
        payload = load_mge_fit_inputs(bundle)
        for local, sample_id in enumerate(_array(payload["global_sample_indices"]).reshape(-1)):
            sample_id = int(sample_id)
            if sample_id not in targets:
                continue
            cached = index.sample(sample_id)
            if cached is None:
                raise ValueError(f"missing fitted support index for sample {sample_id}")
            reg = (load_cached_profile_by_key(Path(cache_root) / "regularizer" / PROFILE_CACHE_SCHEMA, cached["regularizer_cache_key"])
                   if "regularizer" in index.required_phases else None)
            amp = load_persistent_lens_light_mge_result(Path(cache_root) / "amplitude" / AMPLITUDE_MGE_CACHE_SCHEMA, cached["amplitude_cache_key"])
            image = _array(payload["measurement"])[local, 0]
            arc = _array(payload["mask_bundle"]["arc_pixels"])[local, 0].astype(bool)
            state = payload["observation_center"]
            obs = _array(state["center_yx"])[local]
            light = _array(payload["light_center_yx"])[local]
            def support(indices):
                mask = np.zeros(image.size, dtype=bool)
                mask[np.asarray(indices, dtype=int)] = True
                return mask.reshape(image.shape)
            search_rows = state["metadata"].get("foreground_support")
            search = np.zeros_like(arc) if search_rows is None else support(search_rows[local]["eligible_indices"])
            search_title = "GT anchor (no search)" if search_rows is None else "Centre search"
            if reg is None:
                from utils.mock_full_reference import load_full_reference_samples
                full = load_full_reference_samples(cache_root,bundle)[sample_id]
                masks = [search,support(amp["fit_support_indices"]),full["fit_mask"],np.zeros_like(arc)]
                titles = (search_title,"Amplitude fit","Full-image fit","Two-anchor fit not requested")
            else:
                masks = [search,support(amp["fit_support_indices"]),
                         support(reg["fit_support"]["inner_indices"]),support(reg["fit_support"]["outer_indices"])]
                titles = (search_title,"Amplitude fit","Inner fit","Outer fit")
            for ax, mask, title in zip(axes[targets[sample_id]],masks,titles):
                imshow_tensor(ax, image, cmap="gray")
                if mask.any() and not mask.all():
                    ax.contour(mask.astype(float), levels=[.5], colors=["lime"], linewidths=.7)
                ax.contour(arc.astype(float), levels=[.5], colors=["cyan"], linewidths=.5)
                restored = mask & arc
                if restored.any():
                    ax.contour(restored.astype(float), levels=[.5], colors=["orange"], linewidths=1)
                ax.plot(light[1], light[0], "x", color="red", label="Supplied light")
                ax.plot(obs[1], obs[0], "+", color="yellow", label="Observation")
                ax.set_title(f"#{sample_id} {title}: {mask.sum()} pixels; arcs {restored.sum()}", fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
            axes[targets[sample_id], 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Persisted production support: green eligible, cyan complete arcs, orange eligible arcs", fontsize=12)
    fig.savefig(Path(output_dir) / "foreground_support_overlays.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
