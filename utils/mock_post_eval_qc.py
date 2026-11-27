"""Deterministic QC galleries for aggregate mock post-evaluation.

Scientific classification and canonical run selection are owned by
``mock_evaluation_report``.  This module only selects representative systems
and renders authoritative payloads using the shared mock grid renderer.
"""

from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import torch

from utils.mock_evaluation_report import (
    RECOVERY_STATE_SLUGS,
    SOURCE_FRAGMENTATION_DELTA_FAILURE_THRESHOLD,
    build_recovery_structure_metrics,
)
from utils.utils import plot_chi2_ranked_grid


def _as_numpy(value, *, dtype=None):
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _representative_indices(mask, score, *, max_samples: int) -> np.ndarray:
    """Choose deterministic quantile-spaced representatives from a population."""
    mask = np.asarray(mask, dtype=bool).ravel()
    idx = np.flatnonzero(mask)
    if idx.size <= int(max_samples):
        return idx
    score = np.asarray(score, dtype=float).ravel()
    if score.size != mask.size:
        raise ValueError("representative score size does not match mask")
    finite = np.isfinite(score[idx])
    if np.any(finite):
        finite_idx = idx[finite]
        finite_idx = finite_idx[np.argsort(score[finite_idx], kind="stable")]
        if finite_idx.size >= int(max_samples):
            pos = np.round(np.linspace(0, finite_idx.size - 1, int(max_samples))).astype(int)
            return finite_idx[pos]
        remainder = idx[~finite]
        return np.concatenate([finite_idx, remainder[: int(max_samples) - finite_idx.size]])
    return idx[: int(max_samples)]


def _ranked_indices(mask, score, *, max_samples: int, descending: bool) -> np.ndarray:
    """Return the deterministic finite-score tail of a diagnostic population."""
    mask = np.asarray(mask, dtype=bool).ravel()
    score = np.asarray(score, dtype=float).ravel()
    if score.size != mask.size:
        raise ValueError("ranked score size does not match mask")
    idx = np.flatnonzero(mask & np.isfinite(score))
    if idx.size == 0:
        return np.asarray([], dtype=int)
    order = np.argsort(score[idx], kind="stable")
    if bool(descending):
        order = order[::-1]
    return idx[order[: int(max_samples)]]


def select_mock_qc_samples(metrics: Mapping[str, Any], *, max_samples_per_mode: int = 50) -> Dict[str, np.ndarray]:
    """Return representatives for exact three-gate primary states and secondary QC tags.

    Primary folders are hierarchical: the four ER/R50 scalar states are split
    by the exact selected fragmentation pass/fail bit.  The canonical six-state
    ``recovery_state_code`` remains unchanged and continues to own downstream
    state-conditioned summaries.
    """
    metrics = build_recovery_structure_metrics(metrics)
    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=np.int64).ravel()
    n = sample_ids.size

    def vec(key, *, default, dtype):
        value = metrics.get(key)
        if value is None:
            value = np.full(n, default)
        arr = np.asarray(value, dtype=dtype).ravel()
        if arr.size != n:
            raise ValueError(f"QC metric {key!r} has size {arr.size}, expected {n}")
        return arr

    recovery_gt = vec("recovery_gt_eligible", default=False, dtype=bool)
    state = vec("recovery_state_code", default=-1, dtype=int)
    source_gt = vec("source_r50_gt", default=np.nan, dtype=float)
    er_err = np.abs(vec("er_fractional_error_selected", default=np.nan, dtype=float))
    src_err = np.abs(vec("source_r50_log10_ratio_selected", default=np.nan, dtype=float))
    topology_delta = vec("source_fragmented_significant_flux_fraction_delta_selected", default=np.nan, dtype=float)
    mass_assessable = vec("mass_structure_assessable", default=False, dtype=bool)
    mass_percentile = vec("mass_structure_scalar_joint_reference_percentile", default=np.nan, dtype=float)
    n_joint = vec("n_recovery_pass", default=-1, dtype=int)
    chi2_miss = vec("chi2_recovery_miss", default=False, dtype=bool)
    source_fidelity_error = vec("deflected_source_arc_normalized_l1_error_selected", default=np.nan, dtype=float)
    frag_threshold = float(metrics.get(
        "source_fragmentation_delta_failure_threshold",
        SOURCE_FRAGMENTATION_DELTA_FAILURE_THRESHOLD,
    ))
    num_runs = int(metrics.get("num_runs", 0))

    selections: Dict[str, np.ndarray] = {}
    criteria_code = vec("recovery_criteria_code_selected", default=-1, dtype=int)
    scalar_error_score = np.nan_to_num(er_err, nan=0.0) + np.nan_to_num(src_err, nan=0.0)
    primary_specs = (
        ("primary/er_r50_recovered/fragmentation_pass", 7, source_gt),
        ("primary/er_r50_recovered/fragmentation_fail", 6, topology_delta),
        ("primary/er_recovered_r50_failed/fragmentation_pass", 5, src_err),
        ("primary/er_recovered_r50_failed/fragmentation_fail", 4, src_err),
        ("primary/r50_recovered_er_failed/fragmentation_pass", 3, er_err),
        ("primary/r50_recovered_er_failed/fragmentation_fail", 2, er_err),
        ("primary/er_r50_failed/fragmentation_pass", 1, scalar_error_score),
        ("primary/er_r50_failed/fragmentation_fail", 0, scalar_error_score),
    )
    for mode, code, score in primary_specs:
        selections[mode] = _representative_indices(
            recovery_gt & (criteria_code == int(code)), score, max_samples=max_samples_per_mode
        )
    selections["primary/non_evaluable"] = _representative_indices(
        recovery_gt & (criteria_code < 0),
        vec("chi2_norm_selected", default=np.nan, dtype=float),
        max_samples=max_samples_per_mode,
    )

    selections["secondary/r50_only_mass_structure_examples"] = _representative_indices(
        recovery_gt & (state == 3) & mass_assessable & np.isfinite(mass_percentile),
        mass_percentile,
        max_samples=max_samples_per_mode,
    )
    selections["secondary/scalar_mismatch_structural_counterexamples"] = _ranked_indices(
        recovery_gt & (state == 4) & mass_assessable,
        mass_percentile,
        max_samples=max_samples_per_mode,
        descending=False,
    )
    selections["secondary/fragmentation_failure_extremes"] = _ranked_indices(
        recovery_gt & np.isfinite(topology_delta) & (topology_delta >= frag_threshold),
        topology_delta,
        max_samples=max_samples_per_mode,
        descending=True,
    )
    selections["secondary/measurement_fidelity_extremes"] = _ranked_indices(
        recovery_gt,
        source_fidelity_error,
        max_samples=max_samples_per_mode,
        descending=True,
    )

    unstable = recovery_gt & (n_joint > 0) & (n_joint < num_runs) if num_runs > 1 else np.zeros(n, dtype=bool)
    selections["secondary/stochastic_instability"] = _representative_indices(
        unstable, source_gt, max_samples=max_samples_per_mode
    )
    selections["secondary/chi2_recovery_miss"] = _representative_indices(
        recovery_gt & chi2_miss,
        np.nan_to_num(er_err, nan=0.0) + np.nan_to_num(src_err, nan=0.0),
        max_samples=max_samples_per_mode,
    )
    return selections



def _qc_mode_title(mode: str) -> str:
    titles = {
        "primary/er_r50_recovered/fragmentation_pass": "ER + R50 recovered\nfragmentation pass",
        "primary/er_r50_recovered/fragmentation_fail": "ER + R50 recovered\nfragmentation mismatch",
        "primary/er_recovered_r50_failed/fragmentation_pass": "ER recovered · R50 mismatch\nfragmentation pass",
        "primary/er_recovered_r50_failed/fragmentation_fail": "ER recovered · R50 mismatch\nfragmentation mismatch",
        "primary/r50_recovered_er_failed/fragmentation_pass": "R50 recovered · ER mismatch\nfragmentation pass",
        "primary/r50_recovered_er_failed/fragmentation_fail": "R50 recovered · ER mismatch\nfragmentation mismatch",
        "primary/er_r50_failed/fragmentation_pass": "ER + R50 mismatch\nfragmentation pass",
        "primary/er_r50_failed/fragmentation_fail": "ER + R50 mismatch\nfragmentation mismatch",
        "primary/non_evaluable": "Non-evaluable",
        "secondary/r50_only_mass_structure_examples": "R50-only\nmass structure",
        "secondary/scalar_mismatch_structural_counterexamples": "Scalar mismatch\nstructural counterexamples",
        "secondary/fragmentation_failure_extremes": "Fragmentation failure\nextremes",
        "secondary/measurement_fidelity_extremes": "Measurement fidelity\nextremes",
        "secondary/chi2_recovery_miss": "Minimum-chi2\nrecovery miss",
    }
    return titles.get(str(mode), str(mode).split("/")[-1].replace("_", " "))

def _row_label(metrics: Mapping[str, Any], index: int, mode: str) -> str:
    """Compact category-aware QC label; detailed metrics remain in TSV output."""
    sid = int(np.asarray(metrics["sample_ids"])[index])
    selected = int(np.asarray(metrics["selected_run_idx"])[index])
    er = np.asarray(metrics.get("er_fractional_error_selected", []), dtype=float)
    src = np.asarray(metrics.get("source_r50_raw_fractional_error_selected", []), dtype=float)
    n_gt = np.asarray(metrics.get("source_connected_component_count_gt", []), dtype=float)
    n_rec = np.asarray(metrics.get("selected_source_connected_component_count", []), dtype=float)
    frag_delta = np.asarray(metrics.get("source_fragmented_significant_flux_fraction_delta_selected", []), dtype=float)
    shape = np.asarray(metrics.get("mass_shape_tensor_error_selected", []), dtype=float)
    slope = np.asarray(metrics.get("mass_abs_gamma_prime_error_selected", []), dtype=float)
    center = np.asarray(metrics.get("mass_center_error_over_gt_er_selected", []), dtype=float)
    fidelity = np.asarray(metrics.get("deflected_source_arc_normalized_l1_error_selected", []), dtype=float)
    flux_gt = np.asarray(metrics.get("deflected_source_arc_flux_gt", []), dtype=float)
    flux_rec = np.asarray(metrics.get("deflected_source_arc_flux_selected", []), dtype=float)
    n_joint = np.asarray(metrics.get("n_recovery_pass", []), dtype=float)
    chi2_norm = np.asarray(metrics.get("chi2_norm_selected", []), dtype=float)
    nruns = int(metrics.get("num_runs", 0))

    def fmt(arr, scale=1.0, digits=2):
        if arr.size <= index or not np.isfinite(arr[index]):
            return "NA"
        return f"{scale * float(arr[index]):.{digits}f}"

    delta_n = "NA"
    if n_gt.size > index and n_rec.size > index and np.isfinite(n_gt[index]) and np.isfinite(n_rec[index]):
        delta_n = f"{int(n_rec[index] - n_gt[index]):+d}"
    flux_ratio = "NA"
    if flux_gt.size > index and flux_rec.size > index and np.isfinite(flux_gt[index]) and np.isfinite(flux_rec[index]) and flux_gt[index] > 0:
        flux_ratio = f"{float(flux_rec[index] / flux_gt[index]):.2f}"

    criteria = np.asarray(metrics.get("recovery_criteria_code_selected", []), dtype=int)
    criteria_code = int(criteria[index]) if criteria.size > index else -1
    er_flag = "✓" if criteria_code >= 0 and bool(criteria_code & 4) else ("✗" if criteria_code >= 0 else "NA")
    r50_flag = "✓" if criteria_code >= 0 and bool(criteria_code & 2) else ("✗" if criteria_code >= 0 else "NA")
    frag_flag = "✓" if criteria_code >= 0 and bool(criteria_code & 1) else ("✗" if criteria_code >= 0 else "NA")
    bit_label = f"{criteria_code:03b}" if criteria_code >= 0 else "---"
    line1 = f"ID {sid} · selected run {selected} · criteria {bit_label}"
    line2 = f"ER {er_flag} {fmt(er, 100.0, 1)}% · HLR {r50_flag} {fmt(src, 100.0, 1)}% · Frag {frag_flag} {fmt(frag_delta, digits=2)}"
    if "mass_structure" in mode or "structural_counterexamples" in mode:
        line3 = f"dQ={fmt(shape, digits=2)} |dgamma'|={fmt(slope, digits=2)} dc/RE={fmt(center, digits=2)}"
    elif "measurement_fidelity" in mode:
        line3 = f"Frec/Fgt={flux_ratio} source-nL1={fmt(fidelity, digits=2)}"
    elif "fragmentation_failure" in mode:
        line3 = f"dNcomp={delta_n} | chi2/N={fmt(chi2_norm, digits=2)} | full={fmt(n_joint, digits=0)}/{nruns}"
    else:
        line3 = f"chi2/N={fmt(chi2_norm, digits=2)} | full={fmt(n_joint, digits=0)}/{nruns}"
    return "\n".join((line1, line2, line3))

def _slice_gt(value, indices):
    if value is None:
        return None
    indices = np.ascontiguousarray(np.asarray(indices, dtype=np.int64))
    if torch.is_tensor(value):
        return value.index_select(0, torch.as_tensor(indices, dtype=torch.long, device=value.device))
    return np.asarray(value)[indices]


def _slice_runs(value, indices):
    if value is None:
        return None
    indices = np.ascontiguousarray(np.asarray(indices, dtype=np.int64))
    if torch.is_tensor(value):
        return value.index_select(1, torch.as_tensor(indices, dtype=torch.long, device=value.device))
    return np.asarray(value)[:, indices]


def _slice_per_sample(value, indices, *, sample_count: int):
    if value is None or np.isscalar(value):
        return value
    arr = _as_numpy(value)
    if arr.ndim >= 1 and arr.shape[0] == int(sample_count):
        indices = np.ascontiguousarray(np.asarray(indices, dtype=np.int64))
        return arr[indices]
    return value


def generate_mock_qc_galleries(
    *,
    out_dir,
    metrics: Mapping[str, Any],
    source,
    convergence,
    gt_lens_light,
    y_gt,
    y_n,
    gt_y_source_only,
    full_src_samples,
    full_conv_samples,
    full_lens_light_samples,
    full_y_samples,
    full_y_source_only_samples,
    sigma,
    eval_mask,
    selected_chi2_raw,
    selected_chi2_per_valid,
    selected_nvalid,
    chi2_raw_all,
    chi2_per_valid_all,
    nvalid_all,
    panel_mode: str,
    sampler_label: str,
    fov_source_arcsec: float,
    fov_conv_arcsec: float,
    fov_light_arcsec: float,
    fov_meas_arcsec: float,
    rows_per_page: int = 10,
    max_samples_per_mode: int = 50,
    manifest_path=None,
    artifact_recorder=None,
) -> Dict[str, Any]:
    """Render primary/secondary QC galleries using one authoritative grid."""
    metrics = build_recovery_structure_metrics(metrics)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selections = select_mock_qc_samples(metrics, max_samples_per_mode=max_samples_per_mode)

    # Stale collection retirement is owned by the aggregate post-eval artifact
    # manifest after the full generation succeeds.  Do not delete prior pages
    # here: this renderer is non-fatal, so eager cleanup could destroy the last
    # complete QC generation before a replacement exists.
    manifest = Path(manifest_path) if manifest_path is not None else (out_dir / "qc_manifest.tsv")

    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=int)
    best = np.asarray(metrics.get("selected_run_idx", []), dtype=int)
    state = np.asarray(metrics.get("recovery_state_code", np.full(sample_ids.size, -1)), dtype=int)

    def selected_vector(value, *, name):
        arr = np.asarray(value, dtype=float).ravel()
        if arr.size != sample_ids.size:
            raise ValueError(f"{name} has size {arr.size}, expected {sample_ids.size}")
        return arr

    chi2_best = selected_vector(selected_chi2_raw, name="selected_chi2_raw")
    chi2_per_valid_best = selected_vector(selected_chi2_per_valid, name="selected_chi2_per_valid")
    nvalid_best = selected_vector(selected_nvalid, name="selected_nvalid")

    manifest_rows = []
    outputs: Dict[str, Any] = {}
    for mode, indices in selections.items():
        # Stochastic instability is inherently a cross-run property.  Rendering
        # only its selected run discards the information that defines the tag,
        # so it is represented solely by the dedicated per-run gallery below.
        if mode == "secondary/stochastic_instability" or indices.size == 0:
            continue
        mode_dir = out_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        outputs[mode] = []
        for page, start in enumerate(range(0, indices.size, max(1, int(rows_per_page)))):
            if page >= 5:
                break
            page_idx = indices[start : start + max(1, int(rows_per_page))]
            local_best = best[page_idx]
            labels = {j: _row_label(metrics, int(global_idx), mode) for j, global_idx in enumerate(page_idx)}
            out_name = f"collection_{page:03d}.png"
            rendered_png = plot_chi2_ranked_grid(
                root=mode_dir,
                source=_slice_gt(source, page_idx),
                convergence=_slice_gt(convergence, page_idx),
                gt_lens_light=_slice_gt(gt_lens_light, page_idx),
                y_gt=_slice_gt(y_gt, page_idx),
                y_n=_slice_gt(y_n, page_idx),
                gt_y_source_only=_slice_gt(gt_y_source_only, page_idx),
                full_src_samples=_slice_runs(full_src_samples, page_idx),
                full_conv_samples=_slice_runs(full_conv_samples, page_idx),
                full_lens_light_samples=_slice_runs(full_lens_light_samples, page_idx),
                full_y_samples=_slice_runs(full_y_samples, page_idx),
                full_y_source_only_samples=_slice_runs(full_y_source_only_samples, page_idx),
                sigma=_slice_per_sample(sigma, page_idx, sample_count=sample_ids.size),
                eval_mask=_slice_gt(eval_mask, page_idx),
                best_run_per_sample=local_best,
                chi2_per_sample=chi2_best[page_idx],
                chi2_per_valid_sample=chi2_per_valid_best[page_idx],
                valid_pixel_count_per_sample=nvalid_best[page_idx],
                sample_indices=np.arange(page_idx.size),
                row_labels=labels,
                sort_selected_by_rank=False,
                n_samples=page_idx.size,
                sampler_label=sampler_label,
                panel_mode=panel_mode,
                out_name=out_name,
                rank_column_title=_qc_mode_title(mode),
                rank_column_title_fontsize=18.0,
                rank_column_width_ratio=1.85,
                rank_text_fontsize=10.5,
                rank_text_ha="left",
                rank_text_x=0.04,
                rank_text_linespacing=1.15,
                rank_text_clip_on=True,
                separate_format_dirs=True,
                show_psnr=False,
                light_display_mode="shared_pair_peak",
                invalid_pixel_color=None,
                include_gt_columns=True,
                include_measurement_decomposition=True,
                fov_source_arcsec=fov_source_arcsec,
                fov_conv_arcsec=fov_conv_arcsec,
                fov_light_arcsec=fov_light_arcsec,
                fov_meas_arcsec=fov_meas_arcsec,
            )
            outputs[mode].append(str(rendered_png))
            if artifact_recorder is not None:
                artifact_recorder(str(rendered_png))
            for global_idx in page_idx:
                criteria_code = int(np.asarray(metrics.get("recovery_criteria_code_selected"), dtype=int)[global_idx])
                manifest_rows.append((
                    mode, page, int(global_idx), int(sample_ids[global_idx]), int(best[global_idx]),
                    criteria_code,
                    RECOVERY_STATE_SLUGS.get(int(state[global_idx]), "unknown"),
                    int(np.asarray(metrics.get("n_recovery_pass"))[global_idx]),
                ))

    # Smaller per-run view for stochastic instability, nested under its tag.
    unstable = selections.get("secondary/stochastic_instability", np.asarray([], dtype=int))[:5]
    if unstable.size:
        detail_dir = out_dir / "secondary/stochastic_instability/per_run"
        detail_dir.mkdir(parents=True, exist_ok=True)
        outputs["secondary/stochastic_instability/per_run"] = []
        R = int(metrics.get("num_runs", 0))
        run_success = np.asarray(metrics.get("recovery_pass_runs"), dtype=bool)
        er_runs = np.asarray(metrics.get("er_runs"), dtype=float)
        er_gt = np.asarray(metrics.get("er_gt"), dtype=float)
        src_runs = np.asarray(metrics.get("source_r50_raw_runs"), dtype=float)
        src_gt = np.asarray(metrics.get("source_r50_gt"), dtype=float)
        chi2_per_valid_runs = np.asarray(chi2_per_valid_all, dtype=float)
        nvalid_runs = np.asarray(nvalid_all, dtype=float)
        chi2_runs = np.asarray(chi2_raw_all, dtype=float)

        def repeat_gt(value, global_idx):
            one = _slice_gt(value, [global_idx])
            if one is None:
                return None
            if torch.is_tensor(one):
                return one.repeat((R,) + (1,) * (one.ndim - 1))
            return np.repeat(np.asarray(one), R, axis=0)

        def runs_as_samples(value, global_idx):
            if value is None:
                return None
            arr = value.detach().cpu() if torch.is_tensor(value) else np.asarray(value)
            chosen = arr[:, global_idx]
            return chosen.unsqueeze(0) if torch.is_tensor(chosen) else chosen[None, ...]

        for page, global_idx in enumerate(unstable):
            labels = {}
            for r in range(R):
                er_frac = ((er_runs[r, global_idx] - er_gt[global_idx]) / er_gt[global_idx]) if np.isfinite(er_runs[r, global_idx]) and np.isfinite(er_gt[global_idx]) and er_gt[global_idx] != 0 else np.nan
                src_log = np.log10(src_runs[r, global_idx] / src_gt[global_idx]) if np.isfinite(src_runs[r, global_idx]) and np.isfinite(src_gt[global_idx]) and src_runs[r, global_idx] > 0 and src_gt[global_idx] > 0 else np.nan
                labels[r] = f"id={int(sample_ids[global_idx])} run={r} ER+R50={int(run_success[r, global_idx])} chi2/N={chi2_per_valid_runs[r, global_idx]:.2f}\ndER={100*er_frac:.1f}% dlogR50={src_log:.2f}"
            sigma_one = _slice_per_sample(sigma, [global_idx], sample_count=sample_ids.size)
            if sigma_one is not None and not np.isscalar(sigma_one):
                sigma_arr = np.asarray(sigma_one)
                sigma_rows = np.repeat(sigma_arr, R, axis=0) if sigma_arr.ndim >= 1 and sigma_arr.shape[0] == 1 else sigma_one
            else:
                sigma_rows = sigma_one
            out_name = f"collection_{page:03d}_sample_{int(sample_ids[global_idx])}.png"
            rendered_png = plot_chi2_ranked_grid(
                root=detail_dir,
                source=repeat_gt(source, global_idx),
                convergence=repeat_gt(convergence, global_idx),
                gt_lens_light=repeat_gt(gt_lens_light, global_idx),
                y_gt=repeat_gt(y_gt, global_idx),
                y_n=repeat_gt(y_n, global_idx),
                gt_y_source_only=repeat_gt(gt_y_source_only, global_idx),
                full_src_samples=runs_as_samples(full_src_samples, global_idx),
                full_conv_samples=runs_as_samples(full_conv_samples, global_idx),
                full_lens_light_samples=runs_as_samples(full_lens_light_samples, global_idx),
                full_y_samples=runs_as_samples(full_y_samples, global_idx),
                full_y_source_only_samples=runs_as_samples(full_y_source_only_samples, global_idx),
                sigma=sigma_rows,
                eval_mask=repeat_gt(eval_mask, global_idx),
                best_run_per_sample=np.zeros(R, dtype=int),
                chi2_per_sample=chi2_runs[:, global_idx],
                chi2_per_valid_sample=chi2_per_valid_runs[:, global_idx],
                valid_pixel_count_per_sample=nvalid_runs[:, global_idx],
                sample_indices=np.arange(R),
                row_labels=labels,
                sort_selected_by_rank=False,
                n_samples=R,
                sampler_label=sampler_label,
                panel_mode=panel_mode,
                out_name=out_name,
                rank_column_title="Stochastic\nper-run",
                rank_column_title_fontsize=18.0,
                rank_column_width_ratio=1.85,
                rank_text_fontsize=10.5,
                rank_text_ha="left",
                rank_text_x=0.04,
                rank_text_linespacing=1.15,
                rank_text_clip_on=True,
                separate_format_dirs=True,
                show_psnr=False,
                light_display_mode="shared_pair_peak",
                invalid_pixel_color=None,
                include_gt_columns=True,
                include_measurement_decomposition=True,
                fov_source_arcsec=fov_source_arcsec,
                fov_conv_arcsec=fov_conv_arcsec,
                fov_light_arcsec=fov_light_arcsec,
                fov_meas_arcsec=fov_meas_arcsec,
            )
            outputs["secondary/stochastic_instability/per_run"].append(str(rendered_png))
            if artifact_recorder is not None:
                artifact_recorder(str(rendered_png))

    manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest, "w", encoding="utf-8") as handle:
        handle.write("qc_mode\tcollection\tlocal_index\tsample_id\tbest_run\tcriteria_code\trecovery_state\tn_recovery_pass\n")
        for row in manifest_rows:
            handle.write("\t".join(str(value) for value in row) + "\n")
    outputs["manifest"] = str(manifest)
    if artifact_recorder is not None:
        artifact_recorder(str(manifest))
    return outputs

# Compact publication products use the same canonical metrics and image renderer.
PUBLICATION_QC_DEFAULTS = dict(
    ranked_quantiles=[.02, .20, .40, .60, .80, .95],
    passing_quantiles=[.10, .50, .90], failure_quantiles=[0., .50, .90],
    rows_per_page=6, rank_jitter=0, rank_jitter_seed=42,
    ranked_system_ids=[], category_system_ids={}, show_psnr=True,
)


def publication_qc_config(config=None):
    result = dict(PUBLICATION_QC_DEFAULTS)
    unknown = set(config or {}) - set(result)
    if unknown:
        raise ValueError(f"Unknown publication QC settings: {sorted(unknown)}")
    result.update(config or {})
    if not isinstance(result['show_psnr'], bool):
        raise ValueError("show_psnr must be a boolean")
    for key in ('ranked_quantiles', 'passing_quantiles', 'failure_quantiles'):
        q = np.asarray(result[key], dtype=float)
        if q.ndim != 1 or not q.size or np.any(~np.isfinite(q)) or np.any((q < 0) | (q > 1)) or np.any(np.diff(q) < 0):
            raise ValueError(f"{key} must be nonempty sorted quantiles in [0,1]")
        result[key] = q.tolist()
    if len(result['passing_quantiles']) != len(result['failure_quantiles']):
        raise ValueError("Passing and failing subgroups need the same number of targets")
    rows = result['rows_per_page']
    if int(rows) != rows or not 1 <= rows <= 6:
        raise ValueError("rows_per_page must be an integer between 1 and 6")
    result['rows_per_page'] = int(rows)
    for key in ('rank_jitter', 'rank_jitter_seed'):
        if isinstance(result[key], bool) or not isinstance(result[key], (int,np.integer)) or result[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
        result[key] = int(result[key])
    def manual_ids(value, length):
        if not isinstance(value, (list,tuple)) or len(value) not in (0,length):
            raise ValueError(f"Manual ID lists must be empty or contain {length} slots (None means automatic)")
        if any(v is not None and (isinstance(v,bool) or not isinstance(v,(int,np.integer))) for v in value):
            raise ValueError("Manual system IDs must be integers or None")
        present = [int(v) for v in value if v is not None]
        if len(set(present)) != len(present):
            raise ValueError("Duplicate manual system IDs within a gallery subgroup")
        return [None if v is None else int(v) for v in value]
    result['ranked_system_ids'] = manual_ids(result['ranked_system_ids'],len(result['ranked_quantiles']))
    categories = result['category_system_ids']
    if not isinstance(categories,dict) or len({str(k) for k in categories}) != len(categories) or any(str(k) not in {str(v) for v in range(8)} for k in categories):
        raise ValueError("category_system_ids must map criteria codes 0..7 to ID lists")
    result['category_system_ids'] = {str(k):manual_ids(v,len(result['passing_quantiles'])) for k,v in categories.items()}
    return result


def select_publication_qc(metrics, chi2_raw, nvalid, config=None):
    """Illustrative selections only: consume canonical codes without reclassifying."""
    if 'source_r50_recovery_abs_log10_threshold' in metrics:
        raise ValueError("Retired log-HLR criteria: rerun canonical post-eval from saved bundles")
    cfg = publication_qc_config(config)
    ids = np.asarray(metrics['sample_ids'], dtype=np.int64)
    runs = np.asarray(metrics['selected_run_idx'], dtype=int)
    codes = np.asarray(metrics['recovery_criteria_code_selected'], dtype=int)
    eligible = np.asarray(metrics['recovery_gt_eligible'], dtype=bool)
    values = dict(
        er=np.asarray(metrics['er_fractional_error_selected'], dtype=float),
        hlr=np.asarray(metrics['source_r50_raw_fractional_error_selected'], dtype=float),
        fragmentation=np.asarray(metrics['source_fragmented_significant_flux_fraction_delta_selected'], dtype=float),
        image_fit=np.abs(np.asarray(chi2_raw, dtype=float)-np.asarray(nvalid, dtype=float)),
    )
    if len(np.unique(ids)) != len(ids) or any(a.shape != ids.shape for a in [runs,codes,eligible,*values.values()]):
        raise ValueError("Publication QC requires unique, aligned canonical sample metrics")

    random = np.random.default_rng(cfg["rank_jitter_seed"])
    def choose(mask, quantity, quantiles, manual=None, jitter=0):
        scores = np.abs(values[quantity]) if quantity in ('er','hlr') else values[quantity]
        members = np.flatnonzero(mask)
        finite = members[np.isfinite(scores[members])]
        ordered = sorted(finite.tolist(), key=lambda i: (scores[i], int(ids[i]), int(runs[i])))
        rank_positions = {index:rank for rank,index in enumerate(ordered)}
        manual = manual or [None]*len(quantiles)
        by_id = {int(ids[i]):i for i in ordered}
        for sid in manual:
            if sid is not None and sid not in by_id:
                raise ValueError(f"System {sid} is absent, outside this canonical category, or has a non-finite {quantity} rank")
        reserved = {by_id[sid] for sid in manual if sid is not None}
        remaining = set(ordered)-reserved
        rows = []
        for q, sid in zip(quantiles,manual):
            target = float(np.quantile(scores[ordered], q)) if ordered else None
            offset = int(random.integers(-jitter,jitter+1)) if jitter and sid is None else 0
            if sid is not None:
                index = by_id[sid]
            elif remaining and jitter:
                anchor = min(range(len(ordered)),key=lambda j:(abs(scores[ordered[j]]-target),int(ids[ordered[j]]),int(runs[ordered[j]])))
                rank_target = int(np.clip(anchor+offset,0,len(ordered)-1))
                index = min(remaining,key=lambda i:(abs(rank_positions[i]-rank_target),int(ids[i]),int(runs[i])))
            else:
                index = min(remaining, key=lambda i: (abs(scores[i]-target), int(ids[i]), int(runs[i]))) if remaining else None
            if index is not None and sid is None:
                remaining.remove(index)
            rows.append(dict(index=index, requested_quantile=q, target_value=target,
                             selection_mode='manual' if sid is not None else 'jitter' if jitter else 'quantile',
                             rank_jitter_offset=offset,
                             realized_rank=None if index is None else rank_positions[index]+1,
                             realized_quantile=None if index is None else (rank_positions[index]+.5)/len(ordered)))
        return dict(rows=rows, population_count=len(members), finite_count=len(finite),
                    excluded_ids=ids[members[~np.isfinite(values[quantity][members])]].tolist(),
                    shortfall=sum(r['index'] is None for r in rows), primary_quantity=quantity)

    groups = {'ranked': choose(np.ones(len(ids),dtype=bool), 'image_fit', cfg['ranked_quantiles'], cfg['ranked_system_ids'], cfg['rank_jitter'])}
    for code in range(8):
        quantity = 'er' if not code & 4 else 'hlr' if not code & 2 else 'fragmentation' if not code & 1 else 'image_fit'
        groups[str(code)] = choose(eligible & (codes == code), quantity,
                                  cfg['passing_quantiles'] if code == 7 else cfg['failure_quantiles'], cfg['category_system_ids'].get(str(code)))
    return groups, values, cfg


def _publication_error_label(values, index):
    def signed(value, scale, threshold, digits):
        if not np.isfinite(value):
            return 'NA'
        # Prevent rounded text on either side from appearing exactly at a gate.
        while digits < 8 and abs(value) != threshold and round(abs(value)*scale, digits) == threshold*scale:
            digits += 1
        return f'{value*scale:+.{digits}f}'
    er, hlr, frag = (values[k][index] for k in ('er','hlr','fragmentation'))
    return '\n'.join((
        'ER '+signed(er,100,.1,1)+r'$\%$',
        'HLR '+signed(hlr,100,.1,1)+r'$\%$',
        r'$\Delta f_{\rm frag}$ '+signed(frag,1,.1,3)))


def _cached_publication_page(render_kwargs, indices, n_systems):
    """Select cached canonical images *before* entering the gallery renderer.

    Image arrays are indexed by physical system, unlike scalar geometry options.
    The original population ranking and canonical run identities stay outside
    this function and are preserved in the selection tables and captions.
    """
    from utils.publication_qc_cache import GT_FIELDS, RUN_FIELDS

    page = np.asarray(indices, dtype=np.int64)
    if page.ndim != 1 or np.any(page < 0) or np.any(page >= n_systems):
        raise ValueError("Cached page indices are outside the physical system range")
    local = {}
    for name, value in render_kwargs.items():
        if value is None:
            local[name] = None
        elif name in RUN_FIELDS:
            if value.shape[1] != n_systems:
                raise ValueError(f"Cached field {name} does not match sample count")
            # Cache is [one canonical run, systems, ...]. Read only page rows.
            local[name] = np.asarray(value[:, page])
        elif name in GT_FIELDS and name not in ("sigma", "eval_mask"):
            if value.shape[0] != n_systems:
                raise ValueError(f"Cached field {name} does not match sample count")
            local[name] = np.asarray(value[page])
        elif name in ("sigma", "eval_mask"):
            arr = np.asarray(value)
            # A shared HW map is never a system batch, even when H == N.
            # Valid-mask broadcasting gives CHW precedence over NHW when
            # its leading dimension matches the measurement channel count.
            measurement = render_kwargs.get("y_n")
            if measurement is None:
                measurement = render_kwargs.get("y_gt")
            channels = measurement.shape[1] if measurement is not None and measurement.ndim == 4 else 1
            shared_mask = name == "eval_mask" and arr.ndim == 3 and arr.shape[0] in (1, channels)
            if name == "eval_mask" and page.size == 0 and measurement is not None:
                # The shared-mask broadcaster intentionally rejects B=0.
                # Empty publication categories have no pixels to validate.
                local[name] = np.empty((0, channels, *measurement.shape[-2:]), dtype=bool)
            elif arr.ndim in (3, 4) and arr.shape[0] == n_systems and not shared_mask:
                local[name] = arr[page]
            else:
                local[name] = value
        else:
            local[name] = value
    return local


def generate_publication_mock_qc(*, out_dir, metrics, selected_chi2_raw,
        selected_nvalid, render_kwargs, config=None, provenance=None, artifact_recorder=None,
        render_run_indices=None, page_local_render=False):
    """Write compact primary galleries and a traceable selection for every page."""
    import csv
    import json
    from utils.image_metrics import PSNR_POLICY
    groups, values, cfg = select_publication_qc(metrics, selected_chi2_raw, selected_nvalid, config)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(metrics['sample_ids']); runs = np.asarray(metrics['selected_run_idx'])
    codes = np.asarray(metrics['recovery_criteria_code_selected'])
    outputs = []
    from utils.mock_qc_paper_export import QC_PAPER_FIGURES, file_sha256
    specs = [(spec['stem'], spec['title'], spec['subgroups']) for spec in QC_PAPER_FIGURES]
    for stem, title, keys in specs:
        rows = [dict(r, subgroup=key) for key in keys for r in groups[key]['rows']]
        for page, start in enumerate(range(0,len(rows),cfg['rows_per_page'])):
            page_rows = rows[start:start+cfg['rows_per_page']]
            indices = [r['index'] for r in page_rows if r['index'] is not None]
            labels = {}
            for row in page_rows:
                i = row['index']
                if i is not None:
                    labels[i] = (f"{100*row['realized_quantile']:.0f}" if stem == 'ranked' else _publication_error_label(values,i))
            filename = f'mock_qc_{stem}_{page:03d}.png'
            if page_local_render:
                # The global metrics still own page selection. Remap only the
                # renderer's image indices, including empty publication slots.
                page_indices = list(dict.fromkeys(indices))
                page_lookup = {global_idx: local_idx for local_idx, global_idx in enumerate(page_indices)}
                page_images = _cached_publication_page(render_kwargs, page_indices, len(ids))
                page_runs = np.zeros(len(page_indices), dtype=np.int64)
                page_chi2 = np.asarray(selected_chi2_raw)[page_indices]
                page_nvalid = np.asarray(selected_nvalid)[page_indices]
                page_labels = {page_lookup[i]: label for i, label in labels.items()}
                page_slots = [None if r['index'] is None else page_lookup[r['index']] for r in page_rows]
                render_indices = list(range(len(page_indices)))
            else:
                page_images = render_kwargs
                page_runs = runs if render_run_indices is None else render_run_indices
                page_chi2 = selected_chi2_raw
                page_nvalid = selected_nvalid
                page_labels = labels
                page_slots = [r['index'] for r in page_rows]
                render_indices = indices
            rendered = plot_chi2_ranked_grid(root=root, out_name=filename,
                best_run_per_sample=page_runs,
                chi2_per_sample=page_chi2,
                valid_pixel_count_per_sample=page_nvalid,
                sample_indices=render_indices, n_samples=len(render_indices), sort_selected_by_rank=False,
                row_labels=page_labels, rank_column_title='Percentile' if stem=='ranked' else 'Errors',
                rank_column_width_ratio=.4 if stem=='ranked' else 1.05,
                rank_text_fontsize=7, rank_column_title_fontsize=7, rank_text_linespacing=1.5,
                publication_title=title, publication_slots=page_slots,
                publication_group_break=next((j for j,r in enumerate(page_rows) if j and r['subgroup'] != page_rows[j-1]['subgroup']),None),
                separate_format_dirs=True, show_psnr=cfg['show_psnr'], psnr_fontsize=5,
                light_display_mode='shared_pair_peak', invalid_pixel_color=None, **page_images)
            table = root/(Path(filename).stem+'.selection.tsv')
            records = []
            for row_num, r in enumerate(page_rows,1):
                i = r['index']; group = groups[r['subgroup']]
                record = dict(figure=filename,row=row_num,subgroup=r['subgroup'],
                    sample_id=None if i is None else int(ids[i]), selected_run=None if i is None else int(runs[i]),
                    criteria_code=None if i is None else int(codes[i]),
                    er_pass=None if i is None or codes[i]<0 else bool(codes[i]&4),
                    hlr_pass=None if i is None or codes[i]<0 else bool(codes[i]&2),
                    fragmentation_pass=None if i is None or codes[i]<0 else bool(codes[i]&1),
                    **{k:None if i is None or not np.isfinite(v[i]) else float(v[i]) for k,v in values.items()},
                    chi2_raw=None if i is None or not np.isfinite(selected_chi2_raw[i]) else float(selected_chi2_raw[i]),
                    nvalid=None if i is None or not np.isfinite(selected_nvalid[i]) else float(selected_nvalid[i]),
                    primary_quantity=group['primary_quantity'], requested_quantile=r['requested_quantile'],
                    selection_mode=r['selection_mode'], rank_jitter_offset=r['rank_jitter_offset'],
                    target_value=r['target_value'], realized_rank=r['realized_rank'], realized_quantile=r['realized_quantile'],
                    population_count=group['population_count'], finite_count=group['finite_count'],shortfall=group['shortfall'])
                records.append(record)
            with table.open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0]),delimiter='\t'); writer.writeheader(); writer.writerows(records)
            meta=root/(Path(filename).stem+'.caption.json')
            meta.write_text(json.dumps(dict(title=title, config=cfg, provenance=provenance,
                figure_files={ext:dict(path=f'{ext}/{Path(filename).stem}.{ext}',
                    sha256=file_sha256(root/ext/(Path(filename).stem+'.'+ext))) for ext in ('png','pdf')},
                psnr_policy=dict(version=PSNR_POLICY, enabled=cfg['show_psnr'],
                    normalization='per-image GT peak; linear physical maps; no clipping',
                    measurement_reference='clean GT observation', measurement_support='existing valid-pixel mask'),
                ranking='abs(chi2 - N_valid); canonical selected run',
                policy='Failures: nearest failing threshold, median and upper quantile; all-pass: image-fit quantiles; ties by sample/run identity; distinct samples. Optional manual overrides retain the canonical run/category. Ranked jitter is a seeded integer offset in the finite image-fit ordering',
                caption=r'ER and HLR row labels are signed fractional errors in percent, $100\,\Delta \theta_{\rm E}/\theta_{\rm E,GT}$ and $100\,\Delta r_{50}/r_{50,\rm GT}$, respectively. Rows show canonical selected reconstructions. Radius errors are signed fractional differences: $\Delta \theta_{\rm E}=\theta_{\rm E,rec}-\theta_{\rm E,GT}$ and $\Delta r_{50}=r_{50,\rm rec}-r_{50,\rm GT}$. The dimensionless excess fragmentation is $\Delta f_{\rm frag}=f_{\rm frag,rec}-f_{\rm frag,GT}$. Radius pass flags use the canonical absolute fractional thresholds (with their numerical boundary tolerance); fragmentation uses the strict excess threshold. Thresholds are recorded below. Category top/bottom subgroups are fragmentation pass/fail, independently selected. Empty slots indicate insufficient finite candidates.',
                thresholds=dict(er=float(metrics.get('er_recovery_abs_frac_threshold', .10)),
                    hlr=float(metrics.get('source_r50_recovery_abs_frac_threshold', .10)),
                    fragmentation=float(metrics.get('source_fragmentation_delta_failure_threshold', .10)),
                    radius_boundary_tolerance=1e-12),
                groups={key:groups[key] for key in keys}, rows=records),indent=2,allow_nan=False)+'\n')
            paths=[rendered, str(root/'pdf'/Path(filename).with_suffix('.pdf').name),str(table),str(meta)]
            outputs.extend(paths)
            if artifact_recorder:
                for path in paths: artifact_recorder(path)
    return outputs
