"""Read-only amplitude review from saved GT draws and production MGE products.

Scalar accuracy, agreement with the contaminated observation, and fit quality
are separate diagnostics. This module never constructs mocks or refits an MGE.
"""
from __future__ import annotations

import csv
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np


def render_amplitude_rows(rows, output_dir, *, population_rows=(), fit_quality=None):
    """Render already ID-validated truth-export rows; count physical systems once."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [dict(r) for r in rows]
    ids = [int(r["global_sample_index"]) for r in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError("Amplitude review requires nonempty, unique physical sample IDs")
    population = {int(r["sample_id"]): r for r in population_rows}
    if len(population) != len(population_rows) or (population and set(population) != set(ids)):
        raise ValueError("Population/amplitude review sample identities disagree")
    quality = fit_quality or {}
    for row in rows:
        sid = int(row["global_sample_index"])
        gt=float(row['gt_amp'])
        if not np.isfinite(gt) or gt <= 0:
            raise ValueError(f'Invalid GT amplitude for sample {sid}')
        eligible=row.get('mge_peak') is not None
        if eligible:
            raw,scale,ratio=(float(row[k]) for k in ('mge_peak','amplitude_reference_applied_scale','amplitude_reference_raw_requested_scale'))
            if not all(np.isfinite(v) and v>0 for v in (raw,scale,ratio)) or scale<1:
                raise ValueError(f'Invalid MGE review values for sample {sid}')
        else:
            raw=scale=ratio=np.nan
        actual=float(row.get('initializer_amplitude',raw*scale))
        if not np.isfinite(actual) or actual <= 0:
            raise ValueError(f'Invalid selected initializer for sample {sid}')
        row.update(initializer_amplitude=actual,initializer_relative_error=actual/gt-1,
            fitted_reference=raw*scale,raw_relative_error=raw/gt-1,
            reference_relative_error=raw*scale/gt-1,
            observed_peak_raw_relative_error=1/ratio-1,
            observed_peak_calibrated_proxy_relative_error=scale/ratio-1,
            outcome=row.get('outcome','primary_mge'))
        p = population.get(sid, {})
        row.update(source_fraction_at_observation_center=p.get("source_fraction_at_observation_center"),
            amplitude_strict_fit_pixels=p.get("amplitude_strict_fit_pixels"),
            amplitude_admission_activated=p.get("amplitude_admission_activated"),
            mge_chi2_per_pixel=quality.get(sid, {}).get("chi2_per_pixel"),
            mge_optimizer_status=quality.get(sid, {}).get("optimizer_status"))
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    def values(key):
        return np.asarray([np.nan if r.get(key) in (None, "") else float(r[key]) for r in rows])
    def stats(key, outcome=None):
        e = values(key)
        if outcome is not None: e=e[np.asarray([r["outcome"]==outcome for r in rows])]
        e=e[np.isfinite(e)]; a = np.abs(e)
        if not len(e): return {"count": 0}
        return {"count": len(e), "median_signed_error": float(np.median(e)),
            "median_absolute_error": float(np.median(a)), "p90_absolute_error": float(np.percentile(a, 90)),
            "p99_absolute_error": float(np.percentile(a, 99)),
            **{f"within_{p}_percent": int(np.sum(a <= p / 100)) for p in (10, 30, 50)},
            **{f"{direction}_{p}_percent": int(np.sum(e < -p / 100) if direction == "under" else np.sum(e > p / 100))
               for direction in ("under", "over") for p in (30, 50)}}
    summary = {"schema": "mock-precompute-amplitude-review-v2", "systems": len(rows),
        "outcome_counts": dict(Counter(r["outcome"] for r in rows)),
        "selected_initializer": stats("initializer_relative_error"),
        "mge_cap_eligible_systems": sum(r.get("mge_peak") is not None for r in rows),
        "raw_mge": stats("raw_relative_error"), "calibrated_reference": stats("reference_relative_error"),
        "observed_peak_raw": stats("observed_peak_raw_relative_error"),
        "observed_peak_calibrated_proxy": stats("observed_peak_calibrated_proxy_relative_error"),
        "calibration_clipped_systems": sum(int(r["amplitude_reference_scale_clipped"]) for r in rows),
        "fit_quality_available_systems": sum(r["mge_chi2_per_pixel"] is not None for r in rows),
        "optimizer_status_counts": dict(Counter(r["mge_optimizer_status"] for r in rows if r["mge_optimizer_status"] is not None)),
        "notes": "GT injected scalar versus MGE pre-PSF peak/reference. Global normalized morphology and selected host can differ. Observed-peak agreement is not foreground purity; calibration rescales only the scalar, not the stored MGE image."}
    summary["outcome_initializer_errors"] = {
        outcome: stats("initializer_relative_error", outcome)
        for outcome in sorted({r['outcome'] for r in rows})}
    with (out / "amplitude_fitting_review.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); writer.writeheader(); writer.writerows(rows)
    (out / "amplitude_fitting_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    title = f"Precompute amplitude review: {len(rows):,} physical systems"
    gt, raw, ref = values("gt_amp"), values("mge_peak"), values("fitted_reference")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    all_amp = np.concatenate([gt, raw, ref]); all_amp=all_amp[np.isfinite(all_amp)]; lo, hi = all_amp.min(), all_amp.max()
    if lo == hi: lo, hi = lo * .9, hi * 1.1
    bins = np.geomspace(lo, hi, min(40, max(8, int(np.sqrt(len(rows))))) + 1)
    for data, label in ((gt, "GT injected scalar"), (raw, "Raw pre-PSF MGE peak"), (ref, "Calibrated reference")):
        axes[0].hist(data[np.isfinite(data)], bins=bins, histtype="step", label=label)
    axes[0].hist(values("initializer_amplitude"),bins=bins,histtype="step",label="Selected initializer (all)")
    axes[0].set(xscale="log", xlabel="Amplitude", ylabel="Systems"); axes[0].legend(fontsize=8)
    axes[1].scatter(gt, raw, s=10, alpha=.4, label="Raw MGE")
    axes[1].scatter(gt, ref, s=10, alpha=.4, label="Calibrated reference")
    axes[1].plot([lo, hi], [lo, hi], color="gray", lw=1)
    axes[1].set(xscale="log", yscale="log", xlabel="GT injected scalar", ylabel="Fitted pre-PSF amplitude")
    axes[1].legend(fontsize=8)
    fig.suptitle(title); fig.savefig(out / "amplitude_distributions.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    errors = [values(k)[np.isfinite(values(k))] * 100 for k in ("raw_relative_error", "reference_relative_error")]
    edges = np.histogram_bin_edges(np.concatenate(errors), bins=30)
    for e, label in zip(errors, ("Raw MGE", "Calibrated reference")):
        axes[0].hist(e, bins=edges, histtype="step", label=label)
        a = np.sort(np.abs(e)); axes[1].step(a, np.arange(1, len(a) + 1) / len(a), where="post", label=label)
    axes[0].axvline(0, color="gray", lw=1); axes[0].set(xlabel="Signed scalar error (%)", ylabel="Systems")
    axes[1].set(xlabel="Absolute scalar error (%)", ylabel="Fraction at or below error")
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle(title); fig.savefig(out / "amplitude_error_distributions.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for key, label in (("observed_peak_raw_relative_error", "Raw post-PSF fit"),
                      ("observed_peak_calibrated_proxy_relative_error", "Calibrated proxy (scalar only)")):
        axes[0, 0].hist(values(key)[np.isfinite(values(key))] * 100, bins=30, histtype="step", label=label)
    axes[0, 0].set(xlabel="Error versus observed eligible peak (%)", ylabel="Systems")
    axes[0, 0].legend(fontsize=8)
    chi = values("mge_chi2_per_pixel"); chi = chi[np.isfinite(chi) & (chi > 0)]
    if chi.size:
        axes[0, 1].hist(np.log10(chi), bins=30)
    else: axes[0, 1].text(.5, .5, "Fit-quality values unavailable", ha="center", transform=axes[0, 1].transAxes)
    axes[0, 1].set(xlabel="log10(MGE chi² per fitted pixel)", ylabel="Systems")
    for ax, key, label in ((axes[1, 0], "source_fraction_at_observation_center", "Source fraction at observation-centre pixel"),
                           (axes[1, 1], "amplitude_strict_fit_pixels", "Strict amplitude support (pixels)")):
        x = values(key); good = np.isfinite(x)
        if good.any(): ax.scatter(x[good], values("reference_relative_error")[good] * 100, s=10, alpha=.4)
        else: ax.text(.5, .5, "Population diagnostic unavailable", ha="center", transform=ax.transAxes)
        ax.axhline(0, color="gray", lw=1); ax.set(xlabel=label, ylabel="Calibrated scalar error (%)")
    fig.suptitle(title + "\nObserved-peak agreement does not establish foreground accuracy")
    fig.savefig(out / "amplitude_fitting_diagnostics.png", dpi=160); plt.close(fig)
    return summary


def review_precompute_amplitudes(version_root, output_dir, *, expected_samples=None, require_ready=True):
    """Reuse the strict truth/index/manifest join; derived plots are not READY gates."""
    from utils.mock_amplitude_truth import export_rows
    from forward_operator.lens_light_mge import AMPLITUDE_MGE_CACHE_SCHEMA, load_persistent_lens_light_mge_result
    from utils.mge_cache_index import load_mge_cache_index
    from utils.mock_campaign import materialized_selection_index

    version = Path(version_root).expanduser().resolve(); out = Path(output_dir).expanduser().resolve()
    if require_ready:
        ready=json.loads((version/'READY.json').read_text())
        if ready.get('status') != 'ready':
            raise ValueError('Amplitude review requires READY when require_ready=True')
        if expected_samples is None:
            expected_samples=int(ready['sample_count'])
        if Path(ready['materialized_root']).resolve() != version.parent.parent/'materialized':
            raise ValueError('READY materialization root mismatch')
        if Path(ready['mge_cache_root']).resolve() != version/'mge_cache':
            raise ValueError('READY cache root mismatch')
    selections = materialized_selection_index(version.parent.parent / 'materialized')
    index = load_mge_cache_index(version/'mge_cache')
    rows = export_rows(selections,index.samples,
        amplitude_dir=version/'mge_cache/amplitude'/AMPLITUDE_MGE_CACHE_SCHEMA,
        expected_samples=len(selections) if expected_samples is None else expected_samples,
        include_fallbacks=True)
    if expected_samples is not None and len(rows) != expected_samples:
        raise ValueError("Amplitude review cohort count does not match expected samples")
    quality = {int(r["global_sample_index"]): load_persistent_lens_light_mge_result(
        version / "mge_cache/amplitude" / AMPLITUDE_MGE_CACHE_SCHEMA, r["amplitude_cache_key"]) for r in rows}
    population_path = version / "population_summary/population.csv"
    with population_path.open(newline="") if population_path.is_file() else nullcontext(None) as handle:
        population = list(csv.DictReader(handle)) if handle else []
    summary = render_amplitude_rows(rows, out, population_rows=population, fit_quality=quality)
    attempt_records=[]
    for row in rows:
        sid=int(row['global_sample_index'])
        selected=quality[sid]
        chain=selected.get('aperture_attempts', [])
        stages=[]
        for entry in chain:
            raw=load_persistent_lens_light_mge_result(
                version/'mge_cache/amplitude'/AMPLITUDE_MGE_CACHE_SCHEMA, entry['fit_cache_key'])
            if raw is None:
                raise ValueError(f'Missing raw aperture attempt for sample {sid}')
            stages.append(dict(**entry,fit_attempts=raw.get('fit_attempts',[]),
                restart_candidates=raw.get('restart_candidates'),foreground_support=raw.get('foreground_support')))
        attempt_records.append(dict(sample_id=sid,gt_amp=row['gt_amp'],outcome=row['outcome'],
            selected_cache_key=row['amplitude_cache_key'],apertures=stages,
            fit_attempts=selected.get('fit_attempts',[]),fallback_reason=selected.get('fallback_reason')))
    (out/'amplitude_attempts.json').write_text(json.dumps(attempt_records,indent=2)+'\n')
    summary["version_root"] = str(version)
    summary["ready_path_checked"] = require_ready
    (out / "amplitude_fitting_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
