"""Validation-only Gaussian-count sweeps of production-consumed radial baselines."""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np


REFERENCE_MODEL = "full_2x30"


def parse_basis_models(tokens):
    """Keep explicit one/two-family counts; always include the 2x30 reference."""
    models = [(2, 30)]
    for token in tokens:
        match = re.fullmatch(r"([12])x([0-9]+)", token)
        if match is None or int(match[2]) < 2:
            raise ValueError(f"Invalid basis model {token!r}; expected 1xN or 2xN with N >= 2")
        model = tuple(map(int, match.groups()))
        if model not in models:
            models.append(model)
    return models


def consumed_baseline_metrics(candidate, reference, *, require_same_baseline_mask=True):
    """Compare owner-produced baseline/threshold maps at identical target pixels.

    Bin labels are not spatial correspondences when q/PA or cover radii change.
    Always gather each arm's own profile using its own production pixel partition.
    """
    names=("target_mask", "baseline_mask") if require_same_baseline_mask else ("target_mask",)
    for name in names:
        if not np.array_equal(candidate[name], reference[name]):
            raise ValueError(f"Consumed-baseline comparison requires identical {name}")
    target = np.asarray(reference["target_mask"]) > 0
    if not target.any():
        raise ValueError("Consumed-baseline comparison has no target pixels")
    maps = []
    for item in (candidate, reference):
        bins = np.asarray(item["bin_index"], dtype=int)
        if bins.shape != target.shape:
            raise ValueError("Consumed-baseline partition and target shapes differ")
        if not np.asarray(item["supported"], dtype=bool)[bins[target]].all():
            raise ValueError("Consumed-baseline target touches an unsupported bin")
        values = {name: np.asarray(item[name], dtype=float)[bins[target]]
                  for name in ("brightness", "lower", "upper", "margin")}
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError("Consumed-baseline target has non-finite values")
        maps.append(values)
    a, b = maps
    delta = a["brightness"] - b["brightness"]
    # Mathematical division floor only; no brightness cuts or pixel exclusions.
    eps = 1e-12
    margin_defined = bool((b["margin"] > 0).all())
    bins_a, bins_b = (np.asarray(item["bin_index"], dtype=int)[target]
                      for item in (candidate, reference))
    return dict(
        target_pixels=int(target.sum()),
        baseline_relative_l1=float(np.abs(delta).sum() / max(np.abs(b["brightness"]).sum(), eps)),
        baseline_relative_l2=float(np.linalg.norm(delta) / max(np.linalg.norm(b["brightness"]), eps)),
        signed_relative_change=float(delta.sum() / max(np.abs(b["brightness"]).sum(), eps)),
        baseline_shift_margin_p95=(float(np.percentile(np.abs(delta) / b["margin"], 95))
                                   if margin_defined else None),
        margin_comparison_defined=margin_defined,
        threshold_relative_l1=float((np.abs(a["lower"]-b["lower"]).sum()
                                     + np.abs(a["upper"]-b["upper"]).sum()) /
                                    max(np.abs(b["lower"]).sum()+np.abs(b["upper"]).sum(), eps)),
        allowed_intervals_disjoint_fraction=float(np.mean(
            np.minimum(a["upper"], b["upper"]) < np.maximum(a["lower"], b["lower"]))),
        target_bin_disagreement_fraction=float(np.mean(bins_a != bins_b)),
        candidate_interpolated_target_fraction=float(np.mean(
            ~np.asarray(candidate["direct"], dtype=bool)[bins_a])),
        reference_interpolated_target_fraction=float(np.mean(
            ~np.asarray(reference["direct"], dtype=bool)[bins_b])),
    )


def _screen(metrics, tolerances):
    return bool(metrics["margin_comparison_defined"]
                and metrics["baseline_relative_l1"] <= tolerances["relative_l1"]
                and metrics["baseline_shift_margin_p95"] <= tolerances["margin_shift_p95"])


def _smallest(models):
    if not models:
        return []
    counts = {model: np.prod(tuple(map(int, model.removeprefix("full_").split("x"))))
              for model in models}
    minimum = min(counts.values())
    return sorted(model for model in models if counts[model] == minimum)


def run_basis_sweep(case, operator, measurement, inputs, recipe, original, heldout, output_dir):
    """Fit matched-count arms and call the existing production-profile replay."""
    from utils.mge_family_validation import (
        _fit_variant, _full_reference_regularizer_profiles, _write_result,
    )
    models, fits, errors = {}, {}, {}
    requested = [f"full_{families}x{count}" for families, count in case["basis_sweep_models"]]
    tolerances = case["basis_sweep_tolerances"]
    sampling_modes=case.get("basis_sweep_sampling", ["literature"])
    state = dict(reference_model=REFERENCE_MODEL, requested_models=requested, sampling_modes=sampling_modes,
                 tolerances=tolerances, fits=fits, errors=errors, comparisons=[], screening={})
    for families, count in case["basis_sweep_models"]:
        arm = f"full_{families}x{count}"
        try:
            result, manifest, elapsed = _fit_variant(
                inputs, recipe, families, original, output_dir, gaussians=count)
            residual = (inputs["image"] - result["convolved_model"]) / inputs["noise"]
            fits[arm] = dict(cache_key=result["cache_key"], cache_dir=result["cache_dir"],
                cache_hit=bool(result["cache_hit"]), operation_seconds=elapsed,
                optimizer_success=manifest["fit_summary"].get("optimizer_success"),
                optimizer_message=manifest["fit_summary"].get("optimizer_message"),
                original_optimizer_seconds=manifest["fit_summary"].get("runtime_seconds"),
                num_bases=families, gaussians_per_basis=count, total_gaussians=families*count,
                maxiter=recipe.resolved_scipy_maxiter, tol=recipe.resolved_scipy_tol,
                fit_chi2_per_pixel=float(np.mean(residual[original]**2)))
            models[arm] = result
            if heldout.any():
                check, check_manifest, check_elapsed = _fit_variant(
                    inputs, recipe, families, original & ~heldout, output_dir, gaussians=count)
                z = (inputs["image"] - check["convolved_model"]) / inputs["noise"]
                fits[arm].update(heldout_chi2_per_pixel=float(np.mean(z[heldout]**2)),
                    heldout_fit_operation_seconds=check_elapsed,
                    heldout_optimizer_success=check_manifest["fit_summary"].get("optimizer_success"))
        except Exception as exc:
            errors[arm] = f"{type(exc).__name__}: {exc}"
        _write_result(Path(output_dir)/"basis_sweep.json", state)
    state["regularizer_radial"]={}
    state["smallest_screening_matches"]={}
    state["smallest_converged_screening_matches"]={}
    sampled_by_mode={}
    for sampling in sampling_modes:
        try:
            replay, sampled = _full_reference_regularizer_profiles(
                operator, measurement, inputs, recipe, models,
                Path(output_dir)/"consumed"/sampling,
                reference_model=REFERENCE_MODEL, isolate_model_errors=True,
                baseline_sampling=sampling, return_profiles=True,
                geometry_cache_root=Path(output_dir)/"derived_geometry")
            state["regularizer_radial"][sampling] = replay
            sampled_by_mode[sampling]=sampled
            errors.update({f"{sampling}/{key}":value for key,value in replay["model_errors"].items()})
            for pair in replay["consumed_pairs"]:
                row = dict(pair, baseline_sampling=sampling)
                row["screening_match"] = _screen(row, tolerances)
                state["comparisons"].append(row)
            regularizers = replay["regularizer_ids"]
            decisions={}
            for arm in requested:
                rows = [r for r in state["comparisons"]
                        if r["model"] == arm and r["baseline_sampling"] == sampling]
                decisions[arm] = bool(regularizers and len(rows) == len(regularizers)
                    and all(r["screening_match"] for r in rows) and arm not in errors
                    and arm not in replay["model_errors"])
            state["screening"][sampling]=decisions
            state["smallest_screening_matches"][sampling] = _smallest(
                [m for m, passed in decisions.items() if passed])
            state["smallest_converged_screening_matches"][sampling] = _smallest(
                [m for m, passed in decisions.items() if passed
                 and fits.get(m, {}).get("optimizer_success") is True
                 and fits.get(REFERENCE_MODEL, {}).get("optimizer_success") is True])
        except Exception as exc:
            errors[f"{sampling}/consumed_replay"] = f"{type(exc).__name__}: {exc}"
    if all(mode in sampled_by_mode for mode in ("literature", "fitted_model")):
        changes=[]
        legacy,direct=(sampled_by_mode[mode] for mode in ("literature", "fitted_model"))
        for model in sorted(set(legacy)&set(direct)):
            for reg in legacy[model]["profiles"]:
                changes.append(dict(model=model, regularizer=reg,
                    candidate_sampling="fitted_model", reference_sampling="literature",
                    **consumed_baseline_metrics(direct[model]["profiles"][reg],
                        legacy[model]["profiles"][reg], require_same_baseline_mask=False)))
        state["sampling_changes"]=changes
    if state["comparisons"]:
        _plot_sweep(state, Path(output_dir)/"basis_sweep.png")
    _write_result(Path(output_dir)/"basis_sweep.json", state)
    return state


def _plot_sweep(state, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = state["requested_models"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    groups=sorted({(r["baseline_sampling"],r["regularizer"]) for r in state["comparisons"]})
    for sampling,reg in groups:
        rows = {r["model"]: r for r in state["comparisons"]
                if r["regularizer"] == reg and r["baseline_sampling"] == sampling}
        for ax, metric in zip(axes, ("baseline_relative_l1", "baseline_shift_margin_p95")):
            values = [rows.get(label, {}).get(metric, np.nan) for label in labels]
            ax.plot(range(len(labels)), values, "o-", label=f"{sampling}/{reg}")
    for ax, metric in zip(axes, ("relative_l1", "margin_shift_p95")):
        ax.axhline(state["tolerances"][metric], color="0.3", ls="--", label="screening tolerance")
        ax.set_xticks(range(len(labels)), [m.removeprefix("full_") for m in labels], rotation=45)
        ax.set_xlabel("Families × Gaussians per family")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Target-pixel baseline relative L1")
    axes[1].set_ylabel("95th-percentile shift / reference margin")
    fig.suptitle("Consumed-baseline agreement with 2×30; no posterior-equivalence claim")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_basis_sweep_summary(reports, output_dir):
    """Keep every requested case, including missing/failed comparisons, in coverage."""
    from utils.mge_family_validation import _write_result
    rows, cohorts = [], {}
    for report in reports:
        state = report.get("basis_sweep", {})
        for model in state.get("requested_models", []):
            for sampling in state.get("sampling_modes", []):
                matches = [r for r in state.get("comparisons", [])
                           if r["model"] == model and r["baseline_sampling"] == sampling]
                if not matches:
                    matches = [dict(model=model, reference_model=REFERENCE_MODEL,
                        regularizer="", baseline_sampling=sampling,
                        screening_match=False, comparison_missing=True)]
                fit=state.get("fits",{}).get(model,{})
                timing={key:fit.get(key) for key in ("num_bases","gaussians_per_basis","total_gaussians",
                    "maxiter","tol","optimizer_success","original_optimizer_seconds","operation_seconds","cache_hit")}
                for comparison in matches:
                    rows.append(dict(cohort=report["cohort"], case_id=report["case_id"],
                                     **timing, **comparison))
    for cohort in sorted({r["cohort"] for r in reports}):
        selected = [r for r in reports if r["cohort"] == cohort]
        models = sorted({m for r in selected for m in r.get("basis_sweep", {}).get("requested_models", [])})
        modes=sorted({mode for r in selected for mode in r.get("basis_sweep",{}).get("sampling_modes",[])})
        by_mode={}
        for sampling in modes:
            coverage = {}
            for model in models:
                def matches(report):
                    return report.get("basis_sweep",{}).get("screening",{}).get(sampling,{}).get(model,False)
                passed = sum(matches(r) for r in selected)
                converged = sum(matches(r)
                    and r["basis_sweep"]["fits"].get(model, {}).get("optimizer_success") is True
                    and r["basis_sweep"]["fits"].get(REFERENCE_MODEL, {}).get("optimizer_success") is True
                    for r in selected)
                coverage[model] = dict(requested_cases=len(selected), screening_matches=int(passed),
                    converged_screening_matches=int(converged), all_cases_match=passed == len(selected))
            by_mode[sampling]=dict(models=coverage,
                smallest_all_case_screening_matches=_smallest([m for m, v in coverage.items() if v["all_cases_match"]]),
                smallest_all_case_converged_matches=_smallest([m for m, v in coverage.items()
                    if v["converged_screening_matches"] == len(selected)]))
        cohorts[cohort] = dict(sampling_modes=by_mode)
    output = dict(reference_model=REFERENCE_MODEL, cohorts=cohorts,
        note="Screening tolerances describe consumed baseline agreement, not posterior equivalence. Failed cases remain in denominators.")
    keys = sorted({key for row in rows for key in row})
    with (Path(output_dir)/"basis_sweep.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)
    changes=[dict(cohort=r["cohort"],case_id=r["case_id"],**change)
             for r in reports for change in r.get("basis_sweep",{}).get("sampling_changes",[])]
    with (Path(output_dir)/"basis_sweep_sampling_changes.csv").open("w",newline="") as handle:
        fields=sorted({key for row in changes for key in row})
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader();writer.writerows(changes)
    _write_result(Path(output_dir)/"basis_sweep_summary.json", output)
    return output
