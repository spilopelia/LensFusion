"""Endpoint intensity diagnostics; no sampler updates or prior normalization.

The JSON sidecar is optional, scalar-only, and keyed by scientific identity.
The evaluation cache snapshots it so rebuilds need no trajectories or raw maps.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1


def _array(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _finite(value):
    if value is None:
        return None
    array = np.asarray(value)
    if array.size != 1:
        return None
    value = float(array.reshape(-1)[0])
    return value if np.isfinite(value) else None


def endpoint_path(root):
    return Path(root) / "evaluation" / "intensity_endpoints.json"


def load_endpoints(root):
    path = endpoint_path(root)
    if not path.is_file():
        return {"schema_version": SCHEMA_VERSION, "records": []}
    payload = json.loads(path.read_text())
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported intensity endpoint schema")
    return payload


def summarize_component(raw, basis, physical, amplitude, *, mapping, lower=None,
                        upper=None, unclipped_basis=None, frozen=None, owner="latent"):
    """One record per sample/channel; clipping is checked before physical clipping."""
    raw, basis, physical = map(_array, (raw, basis, physical))
    if raw.ndim != 4 or basis.shape != raw.shape or physical.shape != raw.shape:
        raise ValueError("Intensity endpoint maps must share [B,C,H,W] shape")
    b, c = raw.shape[:2]

    def scalars(value):
        if value is None:
            return np.full((b, c), np.nan)
        value = _array(value).reshape(b, -1)
        return np.broadcast_to(value, (b, c))

    amp, lo, hi = map(scalars, (amplitude, lower, upper))
    unclipped = _array(unclipped_basis)
    rows = []
    for i in range(b):
        for channel in range(c):
            x, u, image = raw[i, channel], basis[i, channel], physical[i, channel]
            finite_x = x[np.isfinite(x)]
            row = {
                "channel": channel, "owner": owner, "frozen": frozen,
                "mapping": dict(mapping), "amplitude": _finite(amp[i, channel]),
                "lower": _finite(lo[i, channel]), "upper": _finite(hi[i, channel]),
                "raw_min": _finite(finite_x.min()) if finite_x.size else None,
                "raw_max": _finite(finite_x.max()) if finite_x.size else None,
                "raw_nonfinite_fraction": float(np.mean(~np.isfinite(x))),
                "basis_peak": _finite(np.max(u)), "physical_peak": _finite(np.max(image)),
                "below_clip_fraction": None, "above_clip_fraction": None,
                "provenance": "saved_raw_endpoint",
            }
            if unclipped is not None:
                v = unclipped[i, channel]
                for field, key, compare in (("below_clip_fraction", "clip_min", np.less),
                                             ("above_clip_fraction", "clip_max", np.greater)):
                    limit = mapping.get(key)
                    if limit is not None:
                        row[field] = float(np.mean(compare(v, float(limit))))
            rows.append(row)
    return rows


def capture_endpoints(root, stage, operator, raw_states, basis_states, physical_states,
                      amplitudes, identities, external_components=()):
    """Called inside nonfatal postprocessing with the current micro-batch context."""
    from dataclasses import replace
    from forward_operator.latent_mappings import apply_inverse_latent_mapping

    payload = load_endpoints(root)
    existing = {(r["stage"], r["run_id"], r["sample_index"], r["component"], r["channel"]): r
                for r in payload["records"]}
    for name, amp_key in (("source", "a"), ("lens_light", "b")):
        raw = raw_states.get(name)
        if raw is None or name in external_components:
            continue  # External physical grids need not match the semantic grid.
        spec = operator.latent_mapping_specs[name]
        unclipped = apply_inverse_latent_mapping(raw.detach(), replace(spec, clip_min=None, clip_max=None))
        component_rows = summarize_component(
            raw, basis_states[name], physical_states[name], amplitudes.get(name),
            mapping=spec.to_dict(), unclipped_basis=unclipped,
            lower=getattr(operator, f"last_amp_{amp_key}_lower", None),
            upper=getattr(operator, f"last_amp_{amp_key}_upper", None),
            frozen=getattr(operator, f"last_amp_{amp_key}_frozen", None),
        )
        channels = int(raw.shape[1])
        for i, (run_id, sample_index) in enumerate(identities):
            for row in component_rows[i * channels:(i + 1) * channels]:
                row.update(stage=str(stage), run_id=int(run_id), sample_index=int(sample_index), component=name)
                key = (str(stage), int(run_id), int(sample_index), name, row["channel"])
                existing[key] = row
    payload["records"] = [existing[key] for key in sorted(existing)]
    path = endpoint_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def resolve_intensity_rows(rows, source, lens_light, *, endpoint_statistics=None,
                           run_config=None, ownership=None, amplitudes=None):
    """Join by run/sample/channel, never by ER rank. Do not invert clipped maps."""
    payload = endpoint_statistics or {"schema_version": SCHEMA_VERSION, "records": []}
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported intensity endpoint schema")
    saved = {}
    for record in payload.get("records", []):
        key = (int(record["run_id"]), int(record["sample_index"]), record["component"], int(record["channel"]))
        saved.setdefault(key, []).append(record)
    operator_cfg = (run_config or {}).get("task", {}).get("operator", {})
    final_mode = str((run_config or {}).get("sampler", {}).get("sampling_mode", "")).upper()
    final_stage = {"BOTH": "pnpdm", "PNPDM": "pnpdm", "DAPS": "daps", "DPS": "dps"}.get(final_mode)
    output = []
    for name, maps in (("source", source), ("lens_light", lens_light)):
        maps = _array(maps)
        if maps is None:
            continue
        amplitude_tensor = _array((amplitudes or {}).get(name))
        if amplitude_tensor is not None:
            amplitude_tensor = amplitude_tensor.reshape(len(rows), -1)
        cfg = operator_cfg.get("amplitudes", {}).get(name, {})
        mapping = operator_cfg.get("latent_mappings", {}).get(name, {})
        bounds = cfg.get("bounds") or {}
        owner = (ownership or {}).get(name, {}).get("final_owner", "unknown")
        ordinary = owner == "latent" and cfg.get("mode", "fit") != "absorbed"
        for i, base in enumerate(rows):
            sample_index = int(str(base["sample_id"]).rsplit("sample", 1)[-1])
            amp = _finite(base.get(f"{name}_amplitude"))
            for channel in range(maps.shape[1]):
                channel_amp = amp
                if amplitude_tensor is not None:
                    if amplitude_tensor.shape[1] not in (1, maps.shape[1]):
                        raise ValueError("Amplitude channels do not match intensity maps")
                    channel_amp = _finite(amplitude_tensor[i, 0 if amplitude_tensor.shape[1] == 1 else channel])
                peak = _finite(np.max(maps[i, channel]))
                record = {
                    "component": name, "channel": channel, "sample_id": str(base["sample_id"]),
                    "run_id": int(base["run_id"]), "sample_index": sample_index,
                    "er_group": str(base.get("er_mode") or "unassigned"),
                    "amplitude": channel_amp, "physical_peak": peak, "basis_peak": None,
                    "raw_min": None, "raw_max": None, "below_clip_fraction": None,
                    "above_clip_fraction": None, "raw_nonfinite_fraction": None,
                    "lower": None, "upper": None, "frozen": None, "owner": owner,
                    "mapping": mapping, "provenance": "unavailable",
                    "initial_amplitude": _finite(base.get("source_init_amplitude")) if name == "source" and base.get("source_init_amplitude") is not None else (
                        _finite((cfg.get("init") or {}).get("value"))
                        if (cfg.get("init") or {}).get("mode") == "constant" else None
                    ),
                }
                key = (record["run_id"], sample_index, name, channel)
                candidates = [r for r in saved.get(key, [])
                              if final_stage is not None and r["stage"] == final_stage and ordinary]
                # Check endpoint coherence before using a sidecar from a resumed/stale run.
                for candidate in sorted(candidates, key=lambda r: r["stage"] == "pnpdm", reverse=True):
                    if peak is not None and candidate.get("physical_peak") is not None and np.isclose(
                        peak, candidate["physical_peak"], rtol=1e-5, atol=1e-7
                    ) and channel_amp is not None and candidate.get("amplitude") is not None and np.isclose(
                        channel_amp, candidate["amplitude"], rtol=1e-5, atol=1e-7
                    ):
                        record.update(candidate)
                        break
                if record["provenance"] == "unavailable" and ordinary and channel_amp is not None and channel_amp > 0 and peak is not None:
                    # A scalar row is safe only for a scalar parameterization.
                    if amplitude_tensor is not None or cfg.get("parameterization") == "shared_scalar":
                        record["basis_peak"] = peak / channel_amp
                        record["provenance"] = "recovered_effective_basis"
                if record["frozen"] is None:
                    policy = (cfg.get("stage_policy") or {}).get(final_stage, {})
                    if policy.get("fit_policy") in ("fit", "frozen"):
                        record["frozen"] = policy["fit_policy"] == "frozen"
                if record["lower"] is None and ordinary and bounds.get("mode") == "absolute":
                    def channel_bound(value):
                        a = np.asarray(value) if value is not None else np.asarray([])
                        return _finite(a.reshape(-1)[channel]) if a.size == maps.shape[1] else _finite(value)
                    record["lower"], record["upper"] = channel_bound(bounds.get("min")), channel_bound(bounds.get("max"))
                for label in ("lower", "upper"):
                    value, bound = record["amplitude"], record[label]
                    record[f"at_{label}"] = None if value is None or bound is None else bool(np.isclose(value, bound, rtol=1e-6, atol=1e-7))
                output.append(record)
    return output


def summarize_groups(records):
    groups = sorted({(r["component"], r["channel"], r["er_group"]) for r in records})
    summaries = []
    for component, channel, group in groups:
        subset = [r for r in records if (r["component"], r["channel"], r["er_group"]) == (component, channel, group)]
        summary = dict(component=component, channel=channel, er_group=group, n=len(subset))
        for field in ("amplitude", "basis_peak", "physical_peak", "raw_min", "raw_max",
                      "below_clip_fraction", "above_clip_fraction", "raw_nonfinite_fraction"):
            values = [r[field] for r in subset if r.get(field) is not None]
            summary[field + "_n_available"] = len(values)
            quantiles = np.percentile(values, [16, 50, 84]) if values else [None] * 3
            summary.update({f"{field}_p{p}": _finite(v) for p, v in zip((16, 50, 84), quantiles)})
        for label in ("lower", "upper"):
            known = [r[f"at_{label}"] for r in subset if r[f"at_{label}"] is not None]
            summary[f"at_{label}_n_known"] = len(known)
            summary[f"at_{label}_count"] = sum(known)
            summary[f"at_{label}_fraction"] = sum(known) / len(known) if known else None
        summaries.append(summary)
    return summaries


def plot_intensity_diagnostics(path, records, *, colors, representative_id=None):
    import matplotlib.pyplot as plt

    components = sorted({(r["component"], r["channel"]) for r in records}, key=lambda k: (k[0] != "source", k[1]))
    if not components:
        return
    fig = plt.figure(figsize=(16, 5.1 * len(components)), layout="constrained")
    grid = fig.add_gridspec(len(components), 3, width_ratios=[1.0, 1.05, 1.25])
    for row_index, (component, channel) in enumerate(components):
        subset = [r for r in records if (r["component"], r["channel"]) == (component, channel)]
        groups = sorted({r["er_group"] for r in subset})
        ax_amp = fig.add_subplot(grid[row_index, 0])
        ax_joint = fig.add_subplot(grid[row_index, 1])
        ax_physical = fig.add_subplot(grid[row_index, 2])
        physical_values = [r["physical_peak"] for r in subset
                           if _finite(r["physical_peak"]) is not None]
        bins = None
        if physical_values:
            lo, hi = min(physical_values), max(physical_values)
            if lo == hi:
                pad = max(abs(lo) * .05, .01)
                lo, hi = lo - pad, hi + pad
            bin_count = max(6, min(24, int(np.ceil(np.sqrt(len(physical_values))))))
            bins = np.linspace(lo, hi, bin_count + 1)
        for j, group in enumerate(groups):
            members = [r for r in subset if r["er_group"] == group]
            color = colors.get(group, "0.5")
            for ax, field in ((ax_amp, "amplitude"),):
                values = [r[field] for r in members if r[field] is not None]
                if values:
                    ax.boxplot([values], positions=[j], widths=.45, showfliers=False,
                               patch_artist=True, boxprops={"facecolor": color, "alpha": .25},
                               medianprops={"color": "0.2"})
                    ax.scatter(j + np.linspace(-.13, .13, len(values)), values, s=10, color=color, alpha=.65)
                for member in members:
                    if member["sample_id"] == representative_id and member[field] is not None:
                        ax.scatter(j, member[field], marker="*", s=140, color="black", zorder=5)
                ax.set_xticks(range(len(groups)), [f"{g}\nN={sum(r['er_group'] == g for r in subset)}" for g in groups])
                ax.grid(axis="y", alpha=.2)
            peaks = [r["physical_peak"] for r in members
                     if _finite(r["physical_peak"]) is not None]
            if peaks:
                p16, p50, p84 = np.percentile(peaks, [16, 50, 84])
                ax_physical.hist(peaks, bins=bins, density=True, histtype="step",
                                 color=color, linewidth=1.6,
                                 label=f"{group}: N={len(peaks)}/{len(members)}; median {p50:.3g}\n"
                                       f"p16–p84: {p16:.3g}–{p84:.3g}")
                ax_physical.axvspan(p16, p84, color=color, alpha=.08)
                ax_physical.axvline(p50, color=color, lw=1.2)
            else:
                ax_physical.plot([], [], color=color,
                                 label=f"{group}: N=0/{len(members)}; peak unavailable")
            for member in members:
                if member["sample_id"] == representative_id and _finite(member["physical_peak"]) is not None:
                    ax_physical.axvline(member["physical_peak"], color="black", ls="--", lw=1.5,
                                        label=f"Representative: {member['physical_peak']:.3g}")
            pairs = [r for r in members if r["basis_peak"] is not None and r["amplitude"] is not None]
            ax_joint.scatter([r["basis_peak"] for r in pairs], [r["amplitude"] for r in pairs],
                             color=color, s=22, alpha=.65, label=group)
            for member in pairs:
                if member["sample_id"] == representative_id:
                    ax_joint.scatter(member["basis_peak"], member["amplitude"], marker="*", s=140, color="black", zorder=5)
        for field, linestyle in (("lower", ":"), ("upper", "--")):
            limits = sorted({r[field] for r in subset if r[field] is not None})
            for ax in (ax_amp, ax_joint):
                if len(limits) == 1:
                    ax.axhline(limits[0], ls=linestyle, color="0.3", lw=1)
                elif limits:
                    ax.axhspan(min(limits), max(limits), color="0.7", alpha=.12)
        initials = sorted({r["initial_amplitude"] for r in subset if r.get("initial_amplitude") is not None})
        if len(initials) == 1:
            ax_amp.axhline(initials[0], ls="-.", color="0.5", lw=1)
        hits = []
        for group in groups:
            members = [r for r in subset if r["er_group"] == group]
            lower = sum(r["at_lower"] is True for r in members)
            upper = sum(r["at_upper"] is True for r in members)
            known = sum(r["at_upper"] is not None for r in members)
            hits.append(f"{group}: lower {lower}, upper {upper} ({known} bounds known)")
        raw = [r for r in subset if r["raw_min"] is not None and r["raw_max"] is not None]
        if raw:
            def mean_fraction(field):
                v = [r[field] for r in raw if r[field] is not None]
                return "n/a" if not v else f"{100 * np.mean(v):.1f}%"
            note = (f"Raw endpoints available: {len(raw)}/{len(subset)}; range {min(r['raw_min'] for r in raw):.4g} to "
                    f"{max(r['raw_max'] for r in raw):.4g}\nMean pixel fraction below/above clip: "
                    f"{mean_fraction('below_clip_fraction')} / {mean_fraction('above_clip_fraction')}")
        else:
            note = "Raw model range and clipping fractions unavailable"
        fixed = all(r["frozen"] is True for r in subset)
        constant = len({r["amplitude"] for r in subset if r["amplitude"] is not None}) == 1
        name = component.replace("_", " ").title() + f" — channel {channel}"
        ax_amp.set_title(name + (" (frozen)" if fixed else " (constant amplitude)" if constant else ""))
        ax_amp.set_ylabel("Amplitude coefficient")
        ax_amp.set_xlabel("Bounds: lower dotted / upper dashed; init dash-dot\n" + "\n".join(hits), fontsize=8)
        ax_joint.set_title("Amplitude versus mapped basis peak")
        ax_joint.set_xlabel("Mapped basis peak\n" + note, fontsize=9)
        ax_joint.set_ylabel("Amplitude coefficient")
        ax_joint.grid(alpha=.2)
        handles, labels = ax_joint.get_legend_handles_labels()
        if handles:
            ax_joint.legend(fontsize=8)
        for ax, field in ((ax_amp, "amplitude"),):
            if not any(r[field] is not None for r in subset):
                ax.text(.5, .5, "Unavailable for this component", transform=ax.transAxes,
                        ha="center", va="center", color="0.4")
        if not physical_values:
            ax_physical.text(.5, .5, "Physical peak unavailable", transform=ax_physical.transAxes,
                             ha="center", va="center", color="0.4")
        ownership = {r.get("owner", "unknown") for r in subset}
        qualifier = "amplitude included" if ownership == {"latent"} else (
            "external physical map" if ownership == {"external"} else "physical map")
        ax_physical.set_title(f"Reconstructed {component.replace('_', ' ')} peak\n({qualifier})")
        domain = "Source plane, before lensing / PSF" if component == "source" else "Foreground light, before PSF"
        ax_physical.set_xlabel(domain + "\nInput-image intensity units")
        ax_physical.set_ylabel("Probability density within each ER group")
        ax_physical.grid(alpha=.2)
        ax_physical.legend(fontsize=8, loc="best")
    fig.suptitle("Intensity diagnostics by ER group\nModel x → mapped basis u → physical image a·u; ★ amplitude/scatter representative; dashed black: peak representative; boxes: median / IQR; points: individual reconstructions\nPeak histograms: shared bins, each group normalized; solid: median, shading: p16–p84\nEnsemble percentiles are not calibrated credible intervals", fontsize=11)
    fig.savefig(path, dpi=170)
    plt.close(fig)
