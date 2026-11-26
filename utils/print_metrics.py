from pathlib import Path
from typing import Union, Sequence, Optional, Dict, Tuple
import json, numpy as np
def save_metric(metrics_json_path: Union[str, Path],
                out_txt_path: Union[str, Path],
                *,
                targets: Optional[Sequence[str]] = None,
                metrics: Optional[Sequence[str]] = ("psnr", "ssim"),
                runs: Optional[int] = None,
                batch: Optional[int] = None,
                precision: int = 6,
                add_run_mean: bool = False,
                include_stats_rows: bool = True,
                row_mode: str = "per_sample"  # "per_sample" or "per_run"
                ) -> None:
    """
    Single ASCII table for all targets+metrics with multi-run support.

    row_mode="per_sample": rows = B, columns expand per run: target.METRIC#r0..#r{R-1} (optionally #mean)
    row_mode="per_run"   : rows = B*R with idx "i (runK)", columns = target.METRIC (no #r suffix)
                           Values are ordered sample-then-run: 0(run1), 0(run2), ..., 1(run1), 1(run2), ...
    Adds extra stats rows:
      - "Mean(best)" computed by:
          For each sample i, choose run r* with highest PSNR using priority:
            source.PSNR > convergence.PSNR > any *.PSNR (first found).
          For each metric column, take that sample’s value at r*, then average across samples.
      - "Std(best)" computed the same way, but taking std across samples.
    """
    def _fmt(x: float) -> str:
        try:
            xf = float(x)
            if np.isnan(xf) or np.isinf(xf): return "nan"
            return f"{xf:.{precision}f}"
        except Exception:
            return "nan"

    def _metric_sort_key(n: str):
        nl = n.lower()
        if nl == "psnr": return (0, n)
        if nl == "ssim": return (1, n)
        return (2, n)

    metrics_json_path = Path(metrics_json_path); out_txt_path = Path(out_txt_path)
    data = json.loads(Path(metrics_json_path).read_text())
    if not isinstance(data, dict):
        raise ValueError("metrics_json must be dict {target: {metric: {...}}}")

    def _target_sort_key(t: str):
        tl = str(t).lower()
        if tl == "source":
            return (0, t)
        if tl == "convergence":
            return (1, t)
        if tl == "lens_light":
            return (2, t)
        if tl == "measurement":
            return (3, t)
        return (4, t)

    present_targets = sorted([t for t, v in data.items() if isinstance(v, dict)], key=_target_sort_key)
    targets_sel = present_targets if targets is None else [t for t in targets if t in data]

    if metrics is None:
        all_m = set()
        for t in targets_sel: all_m.update([m for m in data[t].keys()])
        metrics_sel = sorted(all_m, key=_metric_sort_key)
    else:
        metrics_sel = list(metrics)

    # Collect flat arrays per (target, metric)
    cols_info = []  # [(target, metric_actual_key, flat_arr)]
    lengths = []
    for t in targets_sel:
        lower_map = {k.lower(): k for k in data[t].keys() if isinstance(data[t].get(k), dict)}
        for m in metrics_sel:
            key = lower_map.get(str(m).lower())
            arr = np.asarray(data[t][key]["sample"], dtype=float).reshape(-1) if key else np.array([], dtype=float)
            cols_info.append((t, key if key else m, arr))
            lengths.append(arr.size)

    nonzero_lengths = [L for L in lengths if L > 0]
    if not nonzero_lengths:
        title = "Per-sample metrics (single table)\n"
        Path(out_txt_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_txt_path).write_text(title + "="*(len(title)-1) + "\n\nNo data found.\n")
        return

    # Infer runs (R) and batch (B) if not provided
    def _infer_R_B(length, R_hint, B_hint):
        if R_hint and B_hint: return int(R_hint), int(B_hint)
        if R_hint and not B_hint: return int(R_hint), max(1, length // int(R_hint))
        if B_hint and not R_hint: return max(1, length // int(B_hint)), int(B_hint)
        from math import gcd
        g = 0
        for n in nonzero_lengths: g = gcd(g, n) if g else n
        R = g if g > 1 else 1
        B = max(1, nonzero_lengths[0] // R)
        return int(R), int(B)

    R, B = _infer_R_B(nonzero_lengths[0], runs, batch)
    need = R * B

    # Helper to pad/trim to RB then [B,R]
    def _to_mat(arr: np.ndarray) -> np.ndarray:
        a = arr
        if a.size < need:
            pad = np.full(need - a.size, np.nan, float)
            a = np.concatenate([a, pad])
        else:
            a = a[:need]
        return a.reshape(R, B).T  # [B, R]

    # Build an arr_map[(target, metric)] -> [B,R] for later "Mean(best)" computation
    arr_map: Dict[Tuple[str, str], np.ndarray] = {}
    for (t, m, arr) in cols_info:
        arr_map[(t.lower(), str(m).lower())] = _to_mat(arr)

    # Decide best-run selector: prefer source.PSNR, then convergence.PSNR, then any *.PSNR
    selector_key = None
    if ("source", "psnr") in arr_map and np.isfinite(arr_map[("source","psnr")]).any():
        selector_key = ("source", "psnr")
    elif ("convergence", "psnr") in arr_map and np.isfinite(arr_map[("convergence","psnr")]).any():
        selector_key = ("convergence", "psnr")
    else:
        # fallback to first available PSNR
        for (tkey, mkey) in arr_map.keys():
            if mkey == "psnr" and np.isfinite(arr_map[(tkey, mkey)]).any():
                selector_key = (tkey, mkey)
                break

    r_best = None  # shape [B], best run index per sample
    if selector_key is not None:
        sel_mat = arr_map[selector_key]  # [B, R]
        r_best = np.zeros(B, dtype=int)
        for i in range(B):
            row = sel_mat[i]
            if np.all(np.isnan(row)):
                r_best[i] = 0  # degenerate row -> pick 0
            else:
                r_best[i] = int(np.nanargmax(row))

    title = "Per-sample metrics (single table with runs)\n"
    lines = [title, "=" * (len(title) - 1) + "\n\n"]

    # Build table according to row_mode
    headers = ["idx"]; widths = []
    table_cols = []   # list[(header, list[str])]
    stats_cols = []   # list[np.ndarray] aligned with table_cols (for Mean/Std/Min/Max)
    col_keys = []     # list[(t_lower, m_lower)] per displayed column (for Mean(best)/Std(best))

    if row_mode == "per_sample":
        for (t, m, arr) in cols_info:
            disp_metric = (m if isinstance(m, str) else "metric").upper()
            mat = _to_mat(arr)  # [B, R]
            for r in range(R):
                col_name = f"{t}.{disp_metric}#r{r}"
                table_cols.append((col_name, [_fmt(v) for v in mat[:, r]]))
                stats_cols.append(mat.reshape(-1))  # flatten RB for std/min/max like before
                col_keys.append((t.lower(), str(m).lower()))
            if add_run_mean:
                mean_vals = np.nanmean(mat, axis=1)  # [B]
                col_name = f"{t}.{disp_metric}#mean"
                table_cols.append((col_name, [_fmt(v) for v in mean_vals]))
                stats_cols.append(mean_vals)
                col_keys.append((t.lower(), str(m).lower()))

        widths = [max(len("idx"),
                      len(str(B-1)),
                      len("Mean"), len("Std"), len("Min"), len("Max"),
                      len("Mean(best)"), len("Std(best)"))]

    elif row_mode == "per_run":
        idx_vals = [f"{i} (run{r+1})" for i in range(B) for r in range(R)]  # length RB
        widths = [max(len("idx"),
                      max(len(s) for s in idx_vals),
                      len("Mean"), len("Std"), len("Min"), len("Max"),
                      len("Mean(best)"), len("Std(best)"))]

        for (t, m, arr) in cols_info:
            disp_metric = (m if isinstance(m, str) else "metric").upper()
            mat = _to_mat(arr)  # [B, R]
            arr_sample_then_run = mat.reshape(-1)  # [B*R]
            col_name = f"{t}.{disp_metric}"
            table_cols.append((col_name, [_fmt(v) for v in arr_sample_then_run]))
            stats_cols.append(arr_sample_then_run)
            col_keys.append((t.lower(), str(m).lower()))
    else:
        raise ValueError("row_mode must be 'per_sample' or 'per_run'")

    # Compute column widths
    for h, col_vals in table_cols:
        widths.append(max(len(h), max((len(v) for v in col_vals), default=0)))

    def _sep(char="-", junction="+"):
        parts = [junction]
        for w in widths: parts.append(char * (w + 2)); parts.append(junction)
        return "".join(parts) + "\n"

    # Header row
    headers += [h for h, _ in table_cols]
    lines += [_sep("-", "+"),
              "|" + "|".join(f" {h:<{w}} " for h, w in zip(headers, widths)) + "|\n",
              _sep("=", "+")]

    # Data rows
    n_rows = B if row_mode == "per_sample" else (B * R)
    if row_mode == "per_sample":
        for i in range(n_rows):
            row_vals = [str(i)] + [col[i] for _, col in table_cols]
            lines.append("|" + "|".join(f" {v:>{w}} " for v, w in zip(row_vals, widths)) + "|\n")
    else:
        for i in range(n_rows):
            row_vals = [idx_vals[i]] + [col[i] for _, col in table_cols]
            lines.append("|" + "|".join(f" {v:>{w}} " for v, w in zip(row_vals, widths)) + "|\n")

    # Stats rows
    if include_stats_rows:
        lines.append(_sep("-", "+"))
        stat_names = ["Mean", "Std", "Min", "Max"]
        stat_funcs  = [
            lambda a: np.nanmean(a) if np.size(a) else np.nan,
            lambda a: np.nanstd(a)  if np.size(a) else np.nan,
            lambda a: np.nanmin(a)  if np.size(a) else np.nan,
            lambda a: np.nanmax(a)  if np.size(a) else np.nan,
        ]
        for sname, fn in zip(stat_names, stat_funcs):
            row_vals = [sname] + [_fmt(fn(arr)) for arr in stats_cols]
            cell0 = f" {row_vals[0]:<{widths[0]}} "
            rest  = [f" {v:>{w}} " for v, w in zip(row_vals[1:], widths[1:])]
            lines.append("|" + cell0 + "|".join(rest) + "|\n")

        # Mean(best) and Std(best): computed across samples after picking each sample's best run r_best[i]
        if r_best is not None:
            idx = np.arange(B)

            best_mean_map = {}
            best_std_map  = {}
            for key, mat in arr_map.items():  # key=(t_lower, m_lower), mat=[B,R]
                pick = mat[idx, r_best]  # [B]
                best_mean_map[key] = np.nanmean(pick) if pick.size else np.nan
                best_std_map[key]  = np.nanstd(pick)  if pick.size else np.nan

            # Mean(best)
            best_vals = [_fmt(best_mean_map.get(key, np.nan)) for key in col_keys]
            row_vals = ["Mean(best)"] + best_vals
            cell0 = f" {row_vals[0]:<{widths[0]}} "
            rest  = [f" {v:>{w}} " for v, w in zip(row_vals[1:], widths[1:])]
            lines.append("|" + cell0 + "|".join(rest) + "|\n")

            # Std(best)
            best_vals = [_fmt(best_std_map.get(key, np.nan)) for key in col_keys]
            row_vals = ["Std(best)"] + best_vals
            cell0 = f" {row_vals[0]:<{widths[0]}} "
            rest  = [f" {v:>{w}} " for v, w in zip(row_vals[1:], widths[1:])]
            lines.append("|" + cell0 + "|".join(rest) + "|\n")

    lines += [_sep("-", "+"), "\n"]
    out_txt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt_path, "w") as f:
        f.writelines(lines)


def save_staged_metric_table(
    stages,
    out_txt_path: Union[str, Path],
    **save_metric_kwargs,
) -> None:
    """Write multiple existing metrics JSON payloads as labelled table sections.

    ``stages`` is an ordered sequence of ``(label, metrics_json_path)`` pairs.
    Each section uses :func:`save_metric` with identical formatting options, so
    staged output does not change the metric-table calculation itself.
    """
    from tempfile import TemporaryDirectory

    stage_items = [(str(label), Path(path)) for label, path in stages]
    if not stage_items:
        raise ValueError("save_staged_metric_table requires at least one stage")
    missing = [str(path) for _, path in stage_items if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot build staged metric table; missing metrics JSON: " + ", ".join(missing)
        )

    sections = []
    with TemporaryDirectory(prefix="strong_lensing_metrics_") as tmpdir:
        tmp_root = Path(tmpdir)
        for idx, (label, metrics_path) in enumerate(stage_items):
            tmp_table = tmp_root / f"stage_{idx:02d}.txt"
            save_metric(metrics_path, tmp_table, **save_metric_kwargs)
            table_text = tmp_table.read_text().rstrip()
            sections.append(f"{label}\n{'=' * len(label)}\n\n{table_text}")

    out_txt_path = Path(out_txt_path)
    out_txt_path.parent.mkdir(parents=True, exist_ok=True)
    out_txt_path.write_text("\n\n".join(sections) + "\n")
