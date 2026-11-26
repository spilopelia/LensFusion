"""Saved-fit summaries and render adapters; no scientific fitting in renderers."""
from pathlib import Path
import json
import numpy as np

from utils.lens_mass_scalars import signed_pa_difference_deg


def _number(row, key):
    value = row.get(key)
    return float(value) if value is not None else float("nan")


def _restricted(row):
    return any(v.get("active", 0) and not v.get("periodic", False)
               and not (k == "q" and v.get("active") == 1)
               for k, v in row.get("parameter_diagnostics", {}).items())


def comparison_summary(rows):
    reference = {(r["system_id"], r["run_id"], r["role"], r["fit_kind"]): r
                 for r in rows if r["window"] == "reference"}
    windows = list(dict.fromkeys(r["window"] for r in rows))
    successful_keys = [{(r["system_id"],r["run_id"],r["role"],r["fit_kind"])
                        for r in rows if r["window"] == window and r.get("success")}
                       for window in windows]
    common_all = set.intersection(*successful_keys) if successful_keys else set()
    output = {}
    for window in dict.fromkeys(r["window"] for r in rows):
        selected = [r for r in rows if r["window"] == window]
        groups = {}
        for role, kind in dict.fromkeys((r["role"], r["fit_kind"]) for r in selected):
            group = [r for r in selected if r["role"] == role and r["fit_kind"] == kind]
            valid = [r for r in group if r.get("success", False)]
            paired = [(r, reference[(r["system_id"], r["run_id"], role, kind)]) for r in valid
                      if reference.get((r["system_id"], r["run_id"], role, kind), {}).get("success", False)]
            stats = dict(requested=len(group), successful=len(valid), boundary_limited=sum(_restricted(r) for r in valid),
                         statuses={s: sum(r["status"] == s for r in group) for s in dict.fromkeys(r["status"] for r in group)},
                         common_reference_count=len(paired),
                         common_all_windows_count=sum((r["system_id"],r["run_id"],role,kind) in common_all for r in valid))
            for key in ("q", "gamma_prime", "pa_image_deg"):
                values = [_number(r, key) for r in valid]
                delta = [signed_pa_difference_deg(_number(r, key), _number(b, key)) if key == "pa_image_deg"
                         else _number(r, key)-_number(b, key) for r, b in paired]
                stats[key] = dict(median=float(np.median(values)) if values and key != "pa_image_deg" else None,
                                  paired_delta_percentiles=np.percentile(delta, [16, 50, 84]).tolist() if delta else [])
                common_delta = [signed_pa_difference_deg(_number(r,key),_number(b,key)) if key == "pa_image_deg"
                                else _number(r,key)-_number(b,key) for r,b in paired
                                if (r["system_id"],r["run_id"],role,kind) in common_all]
                stats[key]["common_all_windows_delta_percentiles"] = np.percentile(common_delta,[16,50,84]).tolist() if common_delta else []
            groups[f"{role}/{kind}"] = stats
        gt = {(r["system_id"], r["fit_kind"]): r for r in selected if r["role"] == "gt" and r.get("success")}
        for kind in ("fixed", "free"):
            paired_gt = [(r, gt[(r["system_id"], kind)]) for r in selected
                         if r["role"] == "reconstruction" and r["fit_kind"] == kind
                         and r.get("success") and r.get("selected") and r.get("keep", True)
                         and (r["system_id"], kind) in gt]
            errors = {}
            for key in ("q", "gamma_prime", "pa_image_deg"):
                values = [signed_pa_difference_deg(_number(r, key), _number(g, key)) if key == "pa_image_deg"
                          else _number(r, key)-_number(g, key) for r, g in paired_gt]
                errors[key] = dict(n=len(values), percentiles=np.percentile(values, [16,50,84]).tolist() if values else [])
            groups["selected_recovery/"+kind] = errors
        output[window] = groups
    return output


def render_mock_mass_windows(rows, directory, *, plot_sample_ids, pa_max_gt_axis_ratio=.85, artifact_recorder=None):
    from utils.mock_lens_scalar_evaluation import (
        _plot_mass_scalar_recovery, _plot_mass_conditional_errors,
        _plot_mass_error_distributions, _plot_mass_centre_recovery, _mass_display_audit)
    plot_ids = set(map(str, plot_sample_ids))
    paths = {}
    reference_gt = {r["system_id"]: r for r in rows
                    if r["window"] == "reference" and r["role"] == "gt" and r["fit_kind"] == "fixed"}
    for window in dict.fromkeys(r["window"] for r in rows):
        part = [r for r in rows if r["window"] == window]
        gt = {(r["system_id"], r["fit_kind"]): r for r in part if r["role"] == "gt"}
        rec = [r for r in part if r["role"] == "reconstruction" and r["fit_kind"] == "fixed"
               and r.get("selected") and r.get("keep", True) and str(r["system_id"]) in plot_ids]
        paired = [(gt[(r["system_id"], "fixed")], r) for r in rec
                  if r.get("success") and gt[(r["system_id"], "fixed")].get("success")]
        # Keep unavailable status in the table; no spurious empty scientific figures.
        if not paired:
            continue
        def values(side, key):
            return np.asarray([_number(pair[side], key) for pair in paired])
        pa_error = np.asarray([signed_pa_difference_deg(_number(r, "pa_image_deg"), _number(g, "pa_image_deg"))
                               for g, r in paired])
        reference_q = np.asarray([_number(reference_gt[g["system_id"]], "q") for g, _ in paired])
        parameters = dict(gt_q=values(0, "q"), rec_q=values(1, "q"),
            gt_gamma=values(0, "gamma_prime"), rec_gamma=values(1, "gamma_prime"),
            gt_pa=values(0, "pa_image_deg"), rec_pa=values(1, "pa_image_deg"),
            gt_q_for_pa=reference_q, pa_error=pa_error, pa_max_gt_axis_ratio=pa_max_gt_axis_ratio)
        out = Path(directory)/window
        out.mkdir(parents=True, exist_ok=True)
        pa_valid = np.isfinite(reference_q) & (reference_q < pa_max_gt_axis_ratio)
        made = dict(calibration=_plot_mass_scalar_recovery(out/"effective_epl_calibration.png", window_label=window.replace("_", " "), **parameters),
            bias=_plot_mass_conditional_errors(out/"effective_epl_bias_vs_gt.png", window_label=window.replace("_", " "), **parameters),
            errors=_plot_mass_error_distributions(out/"effective_epl_error_distributions.png",
                parameters["rec_q"]-parameters["gt_q"], parameters["rec_gamma"]-parameters["gt_gamma"], pa_error[pa_valid], window_label=window.replace("_", " ")))
        free_gt = {r["system_id"]: r for r in part if r["role"] == "gt" and r["fit_kind"] == "free"}
        centers = [(free_gt[r["system_id"]], r) for r in part if r["role"] == "reconstruction"
                   and r["fit_kind"] == "free" and r.get("selected") and r.get("keep", True)
                   and r.get("success") and free_gt[r["system_id"]].get("success")]
        if centers:
            offset = [np.hypot(_number(r, "center_offset_x_arcsec")-_number(g, "center_offset_x_arcsec"),
                               _number(r, "center_offset_y_arcsec")-_number(g, "center_offset_y_arcsec")) for g, r in centers]
            made["centre"] = _plot_mass_centre_recovery(out/"mass_centre_recovery.png",
                np.asarray([g["reference_er_arcsec"] for g, _ in centers]), np.asarray(offset), window_label=window.replace("_", " "))
        audit = out/"figure_display.json"
        audit.write_text(json.dumps(dict(_mass_display_audit(**parameters), plot_sample_ids=sorted(plot_ids)), indent=2)+"\n")
        made["display"] = str(audit)
        paths[window] = made
        if artifact_recorder:
            for path in made.values():
                artifact_recorder(path)
    return paths


def record_owned_window_outputs(directory, paths):
    """Retire only explicitly owned preceding outputs after successful generation."""
    import shutil
    from datetime import datetime, timezone
    root = Path(directory)
    manifest = root/"window_artifacts.json"
    current = sorted({str(Path(p).relative_to(root)) for p in paths if Path(p).is_file()})
    previous = json.loads(manifest.read_text()) if manifest.exists() else []
    retirement = root/"retired"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    for name in set(previous)-set(current):
        path = root/name
        if path.resolve().is_relative_to(root.resolve()) and path.is_file():
            destination = retirement/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), destination)
    manifest.write_text(json.dumps(current, indent=2)+"\n")
