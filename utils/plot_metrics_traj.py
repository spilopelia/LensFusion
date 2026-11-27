import numpy as np
import matplotlib.pyplot as plt
import re
from pathlib import Path


def _to_numpy_safe(x):
    """Best-effort conversion to numpy without assuming scalar input."""
    try:
        import torch
        if hasattr(torch, "is_tensor") and torch.is_tensor(x):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def _first_finite_scalar(x, default=np.nan):
    """Return a scalar from scalar/list/tensor/array input, or default.

    Plotting helpers often receive single-band values as [value] after Hydra or
    Trajectory compilation.  Avoid float([value]) failures and also tolerate
    per-band vectors by selecting the first finite entry for scalar-only plots.
    """
    try:
        arr = np.asarray(_to_numpy_safe(x), dtype=float).reshape(-1)
    except Exception:
        try:
            return float(x)
        except Exception:
            return default
    if arr.size == 0:
        return default
    finite = np.isfinite(arr)
    if finite.any():
        return float(arr[np.where(finite)[0][0]])
    return default



def _is_unity_placeholder_gt_map(gt_map, sample_idx=None, *, atol=1e-6):
    """Return True for observation-mode placeholder GT maps.

    Observation runs keep the mock/evaluation pipeline alive by passing unity
    tensors as source/convergence/lens-light GT placeholders.  Metrics computed
    from these tensors are finite but are not physical ground truth, so trend
    plots should not draw GT reference lines or GT-error panels for them.
    """
    if gt_map is None:
        return False
    try:
        arr = np.asarray(_to_numpy_safe(gt_map), dtype=float)
    except Exception:
        return False
    if arr.size == 0:
        return False

    # Prefer the requested sample when a batch axis is present, but fall back to
    # the full tensor if indexing is ambiguous.
    if sample_idx is not None and arr.ndim >= 3 and 0 <= int(sample_idx) < arr.shape[0]:
        arr = arr[int(sample_idx)]
    if not np.all(np.isfinite(arr)):
        return False
    return bool(np.all(np.abs(arr - 1.0) <= float(atol)))

def per_sample_series(value_data: dict, key: str, sample_idx: int):
    """
    Return a 1D numpy array of length T (iterations) for a single sample.

    Supports value_data[key] being:
      - a torch.Tensor stacked as (T, B) or (T,) or (B,)
      - a numpy.ndarray stacked as (T, B) or (T,) or (B,)
      - a list/tuple over time, where each element can be:
          * tensor/ndarray with a batch dimension
          * list/tuple with batch dimension
          * scalar

    This is compatible with:
      - compiled trajectories (tensor/array [T, B])
      - concatenated trajectories (list-of-steps from concat_daps_pnp_trajectories)
    """
    if key not in value_data:
        return None

    import numpy as np
    try:
        import torch
        torch_available = True
    except Exception:
        torch_available = False

    obj = value_data[key]

    # Case A: compiled into a stacked torch tensor already
    if torch_available and hasattr(torch, "is_tensor") and torch.is_tensor(obj):
        t = obj.detach().cpu()
        if t.ndim == 2:           # (T, B)
            T, B = t.shape
            if 0 <= sample_idx < B:
                return t[:, sample_idx].float().numpy()
            else:
                return np.full((T,), np.nan, dtype=float)
        elif t.ndim == 1:         # (T,) or (B,)
            # We don't know if it's T or B; just return it as-is.
            return t.float().numpy()
        elif t.ndim == 0:         # scalar
            return np.asarray([float(t.item())], dtype=float)
        else:
            # unexpected shape
            return None

    # Case B: numpy array stacked
    if isinstance(obj, np.ndarray):
        a = obj
        if a.ndim == 2:           # (T, B)
            T, B = a.shape
            if 0 <= sample_idx < B:
                return a[:, sample_idx].astype(float)
            else:
                return np.full((T,), np.nan, dtype=float)
        elif a.ndim == 1:         # (T,) or (B,)
            return a.astype(float)
        elif a.ndim == 0:         # scalar
            return np.asarray([float(a)], dtype=float)
        else:
            return None

    # Case C: list/tuple over steps (this is what concat_daps_pnp_trajectories produces)
    if isinstance(obj, (list, tuple)):
        ys = []
        for elem in obj:
            # elem is the payload at a single iteration; can have batch dim
            if elem is None:
                ys.append(np.nan)
                continue

            if torch_available and hasattr(torch, "is_tensor") and torch.is_tensor(elem):
                e = elem.detach().cpu().flatten()
                val = float(e[sample_idx].item()) if sample_idx < e.numel() else np.nan
                ys.append(val)
            elif isinstance(elem, np.ndarray):
                e = elem.ravel()
                val = float(e[sample_idx]) if sample_idx < e.size else np.nan
                ys.append(val)
            elif isinstance(elem, (list, tuple)):
                # Treat as a batch list.  elem[sample_idx] may itself be a
                # per-band list/tensor, so coerce robustly instead of calling
                # float(...) directly.
                val = _first_finite_scalar(elem[sample_idx]) if sample_idx < len(elem) else np.nan
                ys.append(val)
            else:
                # scalar or scalar-like list/tensor
                ys.append(_first_finite_scalar(elem))
        return np.asarray(ys, dtype=float)

    # Case D: scalar or other
    try:
        return np.asarray([float(obj)], dtype=float)
    except Exception:
        return None


def _plot_metrics_for_sample(cur_trajs, sample_idx: int, out_path, run_id=None, sample_tag=None, dpi=120):
    """
    Plot per-iteration latent/image metrics for one sample.

    The available latent targets are detected from trajectory value_data.  This
    intentionally includes lens_light when the sampler records keys such as
    x0hat_psnr_lens_light / x0y_ssim_lens_light / z_psnr_lens_light.  The final
    column is the shared image-plane measurement metric y_psnr/y_ssim; it is not
    split into fake per-latent data-loss/measurement rows.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- fetch value_data ----
    value_data = getattr(cur_trajs, "value_data", None)
    if value_data is None and isinstance(cur_trajs, dict):
        value_data = cur_trajs.get("value_data", None)
    if value_data is None:
        print("[_plot_metrics_for_sample] No value_data found; skip.")
        return

    metric_names = ["psnr", "ssim"]
    # Preserve the historical source/convergence ordering and append lens light
    # as an extra latent panel when present.
    variables = ["convergence", "source", "lens_light"]
    var_labels = {
        "source": "Source",
        "convergence": "Convergence",
        "lens_light": "Lens light",
    }

    # Order: universal first, then DAPS, then PnPDM
    prefixes = ["x0hat", "x0y", "z"]

    # ---- detect available variables (any metric/prefix present for that var) ----
    available_vars = []
    for var in variables:
        for m in metric_names:
            for pre in prefixes:
                if f"{pre}_{m}_{var}" in value_data:
                    available_vars.append(var)
                    break
            if var in available_vars:
                break
    available_vars = sorted(set(available_vars), key=lambda v: variables.index(v))

    has_y_metric = any(f"y_{m}" in value_data for m in metric_names)
    if not available_vars and not has_y_metric:
        print("[_plot_metrics_for_sample] No PSNR/SSIM keys found for this sample; skip.")
        return

    n_latent_cols = max(1, len(available_vars))
    n_cols = n_latent_cols + 1  # + shared measurement column
    fig_width = max(8.8, 3.35 * n_cols)
    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=(fig_width, 6.7),
        dpi=dpi,
        sharex='col',
        constrained_layout=True,
    )
    if n_cols == 1:
        axes = axes.reshape(2, 1)

    ax_map = {}
    for j, var in enumerate(available_vars):
        for i, metric in enumerate(metric_names):
            ax_map[(metric, var)] = axes[i, j]
    ax_y = {metric: axes[i, n_cols - 1] for i, metric in enumerate(metric_names)}

    # If no latent metrics exist but y metrics do, hide the spare latent column.
    if not available_vars:
        for i, metric in enumerate(metric_names):
            axes[i, 0].set_visible(False)

    def _fmt(v, metric):
        if v is None or not np.isfinite(v):
            return "n/a"
        return f"{v:.3f}" + (" dB" if metric == "psnr" else "")

    def _last_valid(y):
        if y is None:
            return None
        y = np.asarray(y, dtype=float)
        if y.size == 0:
            return None
        finite = np.isfinite(y)
        if not finite.any():
            return None
        return float(y[np.where(finite)[0][-1]])

    def _draw_panel(ax, metric: str, var: str):
        """Draw metric vs iteration for a latent variable."""
        any_drawn = False
        plotted_ys = []
        last_vals = {}

        for pre in prefixes:
            key = f"{pre}_{metric}_{var}"
            ys = per_sample_series(value_data, key, sample_idx)
            if ys is None or ys.size == 0 or np.all(np.isnan(ys)):
                continue
            ys = np.asarray(ys, dtype=float)
            xs = np.arange(1, len(ys) + 1)

            if pre == "x0hat":
                ls, lw, alp = "--", 1.6, 0.95
            elif pre == "x0y":
                ls, lw, alp = "-", 1.6, 1.0
            else:
                ls, lw, alp = ":", 1.6, 0.9

            ax.plot(xs, ys, linestyle=ls, linewidth=lw, alpha=alp, label=pre)
            plotted_ys.append(ys)
            last_vals[pre] = _last_valid(ys)
            any_drawn = True

        if any_drawn:
            finite_chunks = [y[np.isfinite(y)] for y in plotted_ys if np.isfinite(y).any()]
            ys_stack = np.concatenate(finite_chunks) if finite_chunks else np.array([])
            max_val = float(np.nanmax(ys_stack)) if ys_stack.size else None

            t_metric = metric.upper()
            t_var = var_labels.get(var, var)
            last_parts = []
            for pre in prefixes:
                if pre in last_vals and last_vals[pre] is not None:
                    last_parts.append(f"{pre}={_fmt(last_vals[pre], metric)}")
            last_str = " | ".join(last_parts) if last_parts else "n/a"
            ax.set_title(f"{t_metric} — {t_var}\nmax: {_fmt(max_val, metric)} | last: {last_str}", pad=8, fontsize=10, wrap=True)
            ax.legend(loc="best", fontsize=8)
        else:
            ax.set_title(f"{metric.upper()} — {var_labels.get(var, var)}\nno data", pad=8, fontsize=10, wrap=True)

        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
        ax.set_ylabel("PSNR (dB)" if metric == "psnr" else "SSIM")
        return any_drawn

    def _draw_y_panel(ax, metric: str):
        """Draw metric vs iteration for the shared measurement y."""
        key = f"y_{metric}"
        ys = per_sample_series(value_data, key, sample_idx)
        if ys is None or ys.size == 0 or np.all(np.isnan(ys)):
            ax.set_title(f"{metric.upper()} — Measurement (y)\nno data", pad=8, fontsize=10, wrap=True)
            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
            ax.set_ylabel("PSNR (dB)" if metric == "psnr" else "SSIM")
            return False

        ys = np.asarray(ys, dtype=float)
        xs = np.arange(1, len(ys) + 1)
        ax.plot(xs, ys, linestyle="-", linewidth=1.6, alpha=1.0, label="y")

        finite_chunks = ys[np.isfinite(ys)]
        max_val = float(np.nanmax(finite_chunks)) if finite_chunks.size else None
        last_val = _last_valid(ys)
        ax.set_title(f"{metric.upper()} — Measurement (y)\nmax: {_fmt(max_val, metric)} | last: {_fmt(last_val, metric)}", pad=8, fontsize=10, wrap=True)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
        ax.legend(loc="best", fontsize=8)
        ax.set_ylabel("PSNR (dB)" if metric == "psnr" else "SSIM")
        return True

    # ---- draw latent panels ----
    for m in metric_names:
        for v in available_vars:
            ax = ax_map.get((m, v))
            if ax is not None:
                _draw_panel(ax, m, v)

    # ---- draw shared image-plane measurement panels ----
    for m in metric_names:
        _draw_y_panel(ax_y[m], m)

    for j in range(n_cols):
        axes[-1, j].set_xlabel("Iteration")

    suptitle = "Per-sample metrics across iterations"
    parts = []
    if run_id is not None:
        parts.append(f"run {run_id}")
    if sample_tag is not None:
        parts.append(sample_tag)
    if parts:
        suptitle += " — " + " | ".join(parts)
    fig.suptitle(suptitle, fontsize=11)

    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved per-sample metric figure: {out_path}")

def _plot_hlr_trend_for_sample(
    cur_trajs,
    sample_idx: int,
    out_path,
    run_id=None,
    sample_tag=None,
    target="source",
    dpi=120,
    gt_map=None,
    pixel_scale=None,
    eps=1e-12,
):
    """
    Plot per-iteration half-light radius trend for one sample.
    Expects keys (per iteration) under tensor_data/value_data:
      - "r_half_x0hat_source"
      - "r_half_x0y_source"   (optional, DAPS)
      - "r_half_z_source"     (optional, PnPDM)
      - "r_half_gt_source"    (either per-iter or a single value)
    Saves a figure to `out_path`.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # ---- resolve containers ----
    tensor_data = getattr(cur_trajs, "tensor_data", None)
    value_data  = getattr(cur_trajs, "value_data", None)
    if tensor_data is None and isinstance(cur_trajs, dict):
        tensor_data = cur_trajs.get("tensor_data", None)
        if value_data is None:
            value_data = cur_trajs.get("value_data", None)

    if tensor_data is None and value_data is None:
        print("[_plot_hlr_trend_for_sample] No tensor_data/value_data found; skip.")
        return

    # ---- helpers ----
    def _to_numpy(x):
        try:
            import torch
            if hasattr(torch, "is_tensor") and torch.is_tensor(x):
                return x.detach().cpu().numpy()
        except Exception:
            pass
        return np.asarray(x)

    def _series_from_list_of_steps(step_list, idx):
        if step_list is None:
            return None
        seq = []
        for item in step_list:
            if item is None:
                seq.append(np.nan)
                continue
            a = _to_numpy(item).squeeze()
            if a.ndim == 0:
                try:
                    seq.append(float(a))
                except Exception:
                    seq.append(np.nan)
                continue
            flat = a.reshape(-1)
            seq.append(_first_finite_scalar(flat[idx]) if idx < flat.size else np.nan)
        return np.asarray(seq, dtype=float)

    def _per_sample_series_from_tensor_data(td, key, idx):
        if td is None or key not in td:
            return None
        return _series_from_list_of_steps(td[key], idx)

    def _per_sample_series_from_value_data(vd, key, idx):
        if vd is None or key not in vd:
            return None
        arr = vd[key]
        a = _to_numpy(arr)
        if isinstance(arr, (list, tuple)):
            return _series_from_list_of_steps(arr, idx)
        if a.ndim == 1:
            return a.astype(float)
        if a.ndim == 2:
            T, B = a.shape[0], a.shape[1]
            if idx < B:
                return a[:, idx].astype(float)
            if idx < a.shape[0]:
                return a[idx, :].astype(float)
        return None

    # ---- gather series ----
    target = str(target or "source").lower()
    if target in {"light", "lenslight", "lens_light"}:
        target_key = "lens_light"
        target_label = "lens light"
    elif target == "source":
        target_key = "source"
        target_label = "source"
    else:
        raise ValueError(f"Unsupported HLR target={target!r}. Expected 'source' or 'lens_light'.")

    key_map = {
        "x0hat": f"r_half_x0hat_{target_key}",
        "x0y":   f"r_half_x0y_{target_key}",
        "z":     f"r_half_z_{target_key}",
        "gt":    f"r_half_gt_{target_key}",
    }
    series = {}
    for name, k in key_map.items():
        s = _per_sample_series_from_tensor_data(tensor_data, k, sample_idx)
        if s is None:
            s = _per_sample_series_from_value_data(value_data, k, sample_idx)
        series[name] = s

    if all(series.get(n) is None for n in ("x0y", "x0hat", "z")):
        print("[_plot_hlr_trend_for_sample] No HLR series (x0y/x0hat/z) found; skip.")
        return

    # GT value.  Observation runs use unity placeholder GT maps to keep the
    # shared mock/evaluation pipeline alive; those placeholders must not produce
    # a GT reference line or GT-error panel.
    ignore_gt_reference = _is_unity_placeholder_gt_map(gt_map, sample_idx)
    gt_series = series.get("gt")
    r_half_gt = None
    if (not ignore_gt_reference) and gt_series is not None:
        gt_arr = np.asarray(gt_series, dtype=float).reshape(-1)
        finite = np.isfinite(gt_arr)
        if finite.any():
            step_lengths = {
                int(np.asarray(series[n]).reshape(-1).size)
                for n in ("x0y", "x0hat", "z")
                if series.get(n) is not None and np.asarray(series[n]).reshape(-1).size > 0
            }
            if gt_arr.size in step_lengths:
                # Per-iteration GT record: use the last finite value.
                r_half_gt = float(gt_arr[np.where(finite)[0][-1]])
            elif 0 <= sample_idx < gt_arr.size and np.isfinite(gt_arr[sample_idx]):
                # Per-batch GT vector: use this sample's GT value.
                r_half_gt = float(gt_arr[sample_idx])
            else:
                r_half_gt = float(gt_arr[np.where(finite)[0][-1]])

    # Optional direct GT-map fallback.  This makes the plotting path robust even
    # if a sampler forgot to record r_half_gt_lens_light in tensor_data.
    if (not ignore_gt_reference) and r_half_gt is None and gt_map is not None and pixel_scale is not None:
        try:
            import torch
            from utils.utils import half_light_radius
            gt_t = gt_map
            if not torch.is_tensor(gt_t):
                gt_t = torch.as_tensor(gt_t)
            # Accept [B,C,H,W], [B,H,W], [C,H,W], or [H,W].
            if gt_t.ndim == 2:
                gt_t = gt_t.unsqueeze(0).unsqueeze(0)
            elif gt_t.ndim == 3:
                if gt_t.shape[0] == 1 and sample_idx == 0:
                    gt_t = gt_t.unsqueeze(0)
                else:
                    gt_t = gt_t.unsqueeze(1)
            if gt_t.ndim == 4 and 0 <= sample_idx < gt_t.shape[0]:
                hlr = half_light_radius(
                    gt_t.float(),
                    float(pixel_scale),
                    eps=float(eps),
                ).detach().cpu().reshape(-1)
                if sample_idx < hlr.numel() and torch.isfinite(hlr[sample_idx]):
                    r_half_gt = float(hlr[sample_idx].item())
        except Exception as exc:
            print(f"[_plot_hlr_trend_for_sample] Could not compute GT HLR fallback for {target_key}: {exc}")

    # ---- layout ----
    have_gt = (r_half_gt is not None)
    if have_gt:
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.0), dpi=dpi, sharex=True, constrained_layout=True)
        ax_top, ax_bot = axes[0], axes[1]
    else:
        fig, ax_top = plt.subplots(1, 1, figsize=(8.5, 4.0), dpi=dpi, constrained_layout=True)
        ax_bot = None

    draw_order = ["x0y", "x0hat", "z"]
    styles = {
        "x0y":   ("-",  1.8, 1.0),
        "x0hat": ("--", 1.4, 0.95),
        "z":     (":",  1.6, 0.9),
    }

    def _last_finite(y):
        if y is None:
            return None
        y = np.asarray(y, dtype=float)
        if y.size == 0:
            return None
        finite = np.isfinite(y)
        if not finite.any():
            return None
        return float(y[np.where(finite)[0][-1]])

    # ---- TOP: r_half vs iteration (+ GT) ----
    any_top = False
    last_vals = {}
    for name in draw_order:
        ys = series.get(name)
        if ys is None or ys.size == 0 or np.all(np.isnan(ys)):
            continue
        xs = np.arange(1, len(ys) + 1)
        ls, lw, alp = styles[name]
        ax_top.plot(xs, ys, linestyle=ls, linewidth=lw, alpha=alp, label=name)
        last_vals[name] = _last_finite(ys)
        any_top = True

    if r_half_gt is not None:
        ax_top.axhline(r_half_gt, linestyle='-.', linewidth=1.4, alpha=0.9, label="gt")

    if any_top:
        parts = []
        for nm in draw_order:
            if nm in last_vals and last_vals[nm] is not None:
                if r_half_gt is not None:
                    parts.append(f"{nm}={last_vals[nm]:.3f}″ (Δ={abs(last_vals[nm]-r_half_gt):.3f})")
                else:
                    parts.append(f"{nm}={last_vals[nm]:.3f}″")
        if r_half_gt is not None:
            parts.append(f"gt={r_half_gt:.3f}″")
        title = f"Half-light radius per iteration ({target_label}) — " + (" | ".join(parts) if parts else "n/a")
        ax_top.set_title(title, pad=8, fontsize=11, wrap=True)
        ax_top.set_ylabel(r"$r_{1/2}$ (arcsec)")
        ax_top.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
        ax_top.legend(loc="best", fontsize=8)

    # ---- BOTTOM: absolute error vs GT ----
    if have_gt and ax_bot is not None:
        any_bot = False
        for name in draw_order:
            ys = series.get(name)
            if ys is None or ys.size == 0 or np.all(np.isnan(ys)):
                continue
            xs = np.arange(1, len(ys) + 1)
            err = np.abs(ys - r_half_gt)
            ls, lw, alp = styles[name]
            ax_bot.plot(xs, err, linestyle=ls, linewidth=lw, alpha=alp, label=f"|{name}−gt|")
            any_bot = True

        if any_bot:
            ax_bot.set_title("Absolute error to ground truth", pad=6, fontsize=10)
            ax_bot.set_ylabel(r"|$r_{1/2} - r_{1/2,\mathrm{gt}}$| (arcsec)")
            ax_bot.set_xlabel("Iteration")
            ax_bot.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
            ax_bot.legend(loc="best", fontsize=8)
    else:
        ax_top.set_xlabel("Iteration")

    # ---- suptitle & save ----
    suptitle = f"Half-light radius trend ({target_label}, per-sample)"
    parts = []
    if run_id is not None:
        parts.append(f"run {run_id}")
    if sample_tag is not None:
        parts.append(sample_tag)
    if parts:
        suptitle += " — " + " | ".join(parts)
    fig.suptitle(suptitle, fontsize=11)

    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved HLR trend figure: {out_path}")

def _plot_er_trend_for_sample(cur_trajs, sample_idx: int, out_path, run_id=None, sample_tag=None, dpi=120, gt_map=None):
    """
    Plot the per-iteration Einstein radius trend for a single sample (index=sample_idx),
    comparing x0y/x0hat/z to the ground truth (if present).

    Expects (per iteration) the keys recorded in Trajectory:
      - "thetaE_x0hat_kappa" : list of (B,) arrays/tensors
      - "thetaE_x0y_kappa"   : list of (B,) arrays/tensors  (optional, DAPS)
      - "thetaE_z_kappa"     : list of (B,) arrays/tensors  (optional, PnPDM)
      - "thetaE_gt_kappa"    : list of (B,) arrays/tensors OR a single (B,) array/tensor

    Saves a figure to `out_path`.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- resolve data containers ----
    tensor_data = getattr(cur_trajs, "tensor_data", None)
    value_data  = getattr(cur_trajs, "value_data", None)
    if tensor_data is None and isinstance(cur_trajs, dict):
        tensor_data = cur_trajs.get("tensor_data", None)
        if value_data is None:
            value_data = cur_trajs.get("value_data", None)

    if tensor_data is None and value_data is None:
        print("[_plot_er_trend_for_sample] No tensor_data/value_data found; skip.")
        return

    # ---- helpers ----
    def _to_numpy(x):
        try:
            import torch
            if hasattr(torch, "is_tensor") and torch.is_tensor(x):
                return x.detach().cpu().numpy()
        except Exception:
            pass
        return np.asarray(x)

    def _series_from_list_of_steps(step_list, idx):
        if step_list is None:
            return None
        seq = []
        for item in step_list:
            if item is None:
                seq.append(np.nan)
                continue
            a = _to_numpy(item).squeeze()
            if a.ndim == 0:
                try:
                    seq.append(float(a))
                except Exception:
                    seq.append(np.nan)
                continue
            flat = a.reshape(-1)
            seq.append(_first_finite_scalar(flat[idx]) if idx < flat.size else np.nan)
        return np.asarray(seq, dtype=float)

    def _per_sample_series_from_tensor_data(td, key, idx):
        if td is None or key not in td:
            return None
        return _series_from_list_of_steps(td[key], idx)

    def _per_sample_series_from_value_data(vd, key, idx):
        if vd is None or key not in vd:
            return None
        arr = vd[key]
        a = _to_numpy(arr)
        if isinstance(arr, (list, tuple)):
            return _series_from_list_of_steps(arr, idx)
        if a.ndim == 1:
            return a.astype(float)
        if a.ndim == 2:
            T, B = a.shape[0], a.shape[1]
            if idx < B:
                return a[:, idx].astype(float)
            if idx < a.shape[0]:
                return a[idx, :].astype(float)
        return None

    # ---- gather series ----
    key_map = {
        "x0hat": "thetaE_x0hat_kappa",
        "x0y":   "thetaE_x0y_kappa",
        "z":     "thetaE_z_kappa",
        "gt":    "thetaE_gt_kappa",
    }
    series = {}
    for name, k in key_map.items():
        s = _per_sample_series_from_tensor_data(tensor_data, k, sample_idx)
        if s is None:
            s = _per_sample_series_from_value_data(value_data, k, sample_idx)
        series[name] = s

    # Need at least one curve to draw
    if all(series.get(n) is None for n in ("x0y", "x0hat", "z")):
        print("[_plot_er_trend_for_sample] No ER series (x0y/x0hat/z) found; skip.")
        return

    # Ground truth value (use last finite if per-iter logged).  Observation
    # mode passes unity GT placeholders for source/convergence/lens-light; any
    # metric derived from those placeholders is not a physical GT reference.
    ignore_gt_reference = _is_unity_placeholder_gt_map(gt_map, sample_idx)
    gt_series = series.get("gt")
    thetaE_gt = None
    if (not ignore_gt_reference) and gt_series is not None:
        finite = np.isfinite(gt_series)
        if finite.any():
            thetaE_gt = float(gt_series[np.where(finite)[0][-1]])

    # ---- figure layout ----
    have_gt = (thetaE_gt is not None)
    if have_gt:
        fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.0), dpi=dpi, sharex=True, constrained_layout=True)
        ax_top, ax_bot = axes[0], axes[1]
    else:
        fig, ax_top = plt.subplots(1, 1, figsize=(8.5, 4.0), dpi=dpi, constrained_layout=True)
        ax_bot = None

    draw_order = ["x0y", "x0hat", "z"]
    styles = {
        "x0y":   ("-",  1.8, 1.0),
        "x0hat": ("--", 1.4, 0.95),
        "z":     (":",  1.6, 0.9),
    }

    def _last_finite(y):
        if y is None:
            return None
        y = np.asarray(y, dtype=float)
        if y.size == 0:
            return None
        finite = np.isfinite(y)
        if not finite.any():
            return None
        return float(y[np.where(finite)[0][-1]])

    # ---- TOP: θ_E vs iteration (+ GT) ----
    any_top = False
    last_vals = {}
    for name in draw_order:
        ys = series.get(name)
        if ys is None or ys.size == 0 or np.all(np.isnan(ys)):
            continue
        xs = np.arange(1, len(ys) + 1)
        ls, lw, alp = styles[name]
        ax_top.plot(xs, ys, linestyle=ls, linewidth=lw, alpha=alp, label=name)
        last_vals[name] = _last_finite(ys)
        any_top = True

    if thetaE_gt is not None:
        ax_top.axhline(thetaE_gt, linestyle='-.', linewidth=1.4, alpha=0.9, label="gt")

    if any_top:
        parts = []
        for nm in draw_order:
            if nm in last_vals and last_vals[nm] is not None:
                if thetaE_gt is not None:
                    parts.append(f"{nm}={last_vals[nm]:.3f}″ (Δ={abs(last_vals[nm]-thetaE_gt):.3f})")
                else:
                    parts.append(f"{nm}={last_vals[nm]:.3f}″")
        if thetaE_gt is not None:
            parts.append(f"gt={thetaE_gt:.3f}″")
        title = "Einstein radius per iteration — " + (" | ".join(parts) if parts else "n/a")
        ax_top.set_title(title, pad=8, fontsize=11, wrap=True)
        ax_top.set_ylabel(r"$\theta_{\rm E}$ (arcsec)")
        ax_top.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
        ax_top.legend(loc="best", fontsize=8)

    # ---- BOTTOM: absolute error vs GT ----
    if have_gt and ax_bot is not None:
        any_bot = False
        for name in draw_order:
            ys = series.get(name)
            if ys is None or ys.size == 0 or np.all(np.isnan(ys)):
                continue
            xs = np.arange(1, len(ys) + 1)
            err = np.abs(ys - thetaE_gt)
            ls, lw, alp = styles[name]
            ax_bot.plot(xs, err, linestyle=ls, linewidth=lw, alpha=alp, label=f"|{name}−gt|")
            any_bot = True

        if any_bot:
            ax_bot.set_title("Absolute error to ground truth", pad=6, fontsize=10)
            ax_bot.set_ylabel(r"|$\theta_{\rm E} - \theta_{\rm E,gt}$| (arcsec)")
            ax_bot.set_xlabel("Iteration")
            ax_bot.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
            ax_bot.legend(loc="best", fontsize=8)
    else:
        ax_top.set_xlabel("Iteration")

    # ---- suptitle & save ----
    suptitle = "Einstein radius trend (per-sample)"
    parts = []
    if run_id is not None:
        parts.append(f"run {run_id}")
    if sample_tag is not None:
        parts.append(sample_tag)
    if parts:
        suptitle += " — " + " | ".join(parts)
    fig.suptitle(suptitle, fontsize=11)

    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved ER trend figure: {out_path}")


def _plot_amp_trend_for_sample(
    cur_trajs,
    sample_idx: int,
    out_path,
    run_id=None,
    sample_tag=None,
    gt_amp_a=None,
    gt_amp_b=None,
    dpi=120,
):
    """
    Plot fitted amplitude trajectories for a single sample.

    Supports both single-band and multiband amplitudes:
      - tensor_data["amp_a"] / value_data["amp_a"] may be [T], [T,B], or [T,B,C,1,1]
      - tensor_data["amp_b"] / value_data["amp_b"] may be [T], [T,B], or [T,B,C,1,1]

    For multiband amplitudes, all per-band curves for the requested sample are
    plotted in the same source/lens-light panel.  Optional GT baselines may be
    scalars or per-band lists/tensors.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tensor_data = getattr(cur_trajs, "tensor_data", None)
    value_data = getattr(cur_trajs, "value_data", None)
    if tensor_data is None and isinstance(cur_trajs, dict):
        tensor_data = cur_trajs.get("tensor_data", None)
        if value_data is None:
            value_data = cur_trajs.get("value_data", None)

    if tensor_data is None and value_data is None:
        print("[_plot_amp_trend_for_sample] No tensor_data/value_data found; skip.")
        return

    def _to_numpy(x):
        try:
            import torch
            if hasattr(torch, "is_tensor") and torch.is_tensor(x):
                return x.detach().cpu().numpy()
        except Exception:
            pass
        return np.asarray(x)

    def _sample_vector_from_step(item, idx):
        """Return one step as a 1D vector of amplitudes for sample idx."""
        if item is None:
            return np.asarray([np.nan], dtype=float)
        a = _to_numpy(item)
        if a.size == 0:
            return np.asarray([np.nan], dtype=float)
        if a.ndim == 0:
            try:
                return np.asarray([float(a)], dtype=float)
            except Exception:
                return np.asarray([np.nan], dtype=float)

        # Common recorded amplitude shape before compile: [B,C,1,1] or [B,1,1,1].
        # Index the batch dimension first, then flatten all remaining band/spatial
        # singleton dimensions.  This avoids treating C as part of the batch.
        if a.ndim >= 2 and idx < a.shape[0]:
            return np.asarray(a[idx], dtype=float).reshape(-1)

        # Fallback for non-batched vector data.  Preserve all entries rather than
        # forcing a scalar; this is useful for already-selected per-band GT/values.
        return np.asarray(a, dtype=float).reshape(-1)

    def _stack_step_vectors(step_vectors):
        if not step_vectors:
            return None
        width = max((v.size for v in step_vectors), default=1)
        if width <= 0:
            width = 1
        rows = []
        for v in step_vectors:
            vv = np.asarray(v, dtype=float).reshape(-1)
            if vv.size == width:
                rows.append(vv)
            elif vv.size == 1:
                rows.append(np.full((width,), float(vv[0]), dtype=float))
            else:
                row = np.full((width,), np.nan, dtype=float)
                n = min(width, vv.size)
                row[:n] = vv[:n]
                rows.append(row)
        arr = np.stack(rows, axis=0)  # [T,K]
        if arr.shape[1] == 1:
            return arr[:, 0]
        return arr

    def _series_from_list_of_steps(step_list, idx):
        if step_list is None:
            return None
        return _stack_step_vectors([_sample_vector_from_step(item, idx) for item in step_list])

    def _series_from_array(obj, idx):
        a = _to_numpy(obj)
        if a.size == 0:
            return None
        if a.ndim == 0:
            return np.asarray([float(a)], dtype=float)
        if a.ndim == 1:
            # Time-only scalar series [T].
            return a.astype(float)
        # Compiled trajectory values/tensors normally have a leading time axis,
        # then batch, then optional band/channel singleton dims: [T,B,C,1,1].
        if a.ndim >= 2 and idx < a.shape[1]:
            arr = np.asarray(a[:, idx, ...], dtype=float).reshape(a.shape[0], -1)
            if arr.shape[1] == 1:
                return arr[:, 0]
            return arr
        # Fallback to the historical flattened-index behavior.
        flat = a.reshape(a.shape[0], -1)
        if idx >= flat.shape[1]:
            return None
        return flat[:, idx].astype(float)

    def _per_sample_series(td, vd, key, idx):
        if td is not None and key in td:
            obj = td[key]
            if isinstance(obj, (list, tuple)):
                return _series_from_list_of_steps(obj, idx)
            return _series_from_array(obj, idx)
        if vd is not None and key in vd:
            obj = vd[key]
            if isinstance(obj, (list, tuple)):
                return _series_from_list_of_steps(obj, idx)
            return _series_from_array(obj, idx)
        if vd is not None:
            # Last fallback for older scalar/vector value_data handled by the
            # generic helper used elsewhere in this file.
            return per_sample_series(vd, key, idx)
        return None

    def _as_2d_series(y):
        if y is None:
            return None
        arr = np.asarray(y, dtype=float)
        if arr.size == 0:
            return None
        if arr.ndim == 0:
            arr = arr.reshape(1, 1)
        elif arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        else:
            arr = arr.reshape(arr.shape[0], -1)
        return arr

    def _gt_vector(gt, n_band):
        if gt is None:
            return None
        try:
            arr = np.asarray(_to_numpy(gt), dtype=float).reshape(-1)
        except Exception:
            return None
        if arr.size == 0:
            return None
        n_band = int(max(n_band, 1))
        if arr.size == 1:
            return np.full((n_band,), float(arr[0]), dtype=float)
        out = np.full((n_band,), np.nan, dtype=float)
        n = min(n_band, arr.size)
        out[:n] = arr[:n]
        return out

    amp_specs = [
        ("amp_a", "amp_source", gt_amp_a),
        ("amp_b", "amp_lens_light", gt_amp_b),
    ]
    available = []
    for key, label, gt in amp_specs:
        ys = _as_2d_series(_per_sample_series(tensor_data, value_data, key, sample_idx))
        if ys is None or ys.size == 0 or np.all(np.isnan(ys)):
            continue
        gt_vec = _gt_vector(gt, ys.shape[1])
        available.append((key, label, ys, gt_vec))

    if not available:
        print("[_plot_amp_trend_for_sample] No amplitude trajectories found; skip.")
        return

    have_any_gt = any(gt is not None and np.isfinite(gt).any() for _, _, _, gt in available)
    ncols = len(available)
    nrows = 2 if have_any_gt else 1
    figsize = (5.2 * ncols, 6.0 if have_any_gt else 4.0)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=dpi, squeeze=False, sharex='col', constrained_layout=True)

    styles = {
        "amp_a": ("-", 1.8, 1.0),
        "amp_b": ("-", 1.8, 1.0),
    }

    def _last_finite(y):
        if y is None:
            return None
        y = np.asarray(y, dtype=float)
        finite = np.isfinite(y)
        if not finite.any():
            return None
        return float(y[np.where(finite)[0][-1]])

    def _fmt_vec(vals, max_items=4):
        if vals is None:
            return "n/a"
        arr = np.asarray(vals, dtype=float).reshape(-1)
        parts = []
        for v in arr[:max_items]:
            parts.append("nan" if not np.isfinite(v) else f"{v:.4g}")
        if arr.size > max_items:
            parts.append("...")
        return "[" + ", ".join(parts) + "]"

    for j, (key, label, ys, gt_vec) in enumerate(available):
        ax_top = axes[0, j]
        xs = np.arange(1, ys.shape[0] + 1)
        ls, lw, alp = styles[key]
        n_band = ys.shape[1]
        for c in range(n_band):
            curve_label = label if n_band == 1 else f"{label}[band {c}]"
            ax_top.plot(xs, ys[:, c], linestyle=ls, linewidth=lw, alpha=alp, label=curve_label)
            if gt_vec is not None and c < gt_vec.size and np.isfinite(gt_vec[c]):
                ax_top.axhline(gt_vec[c], linestyle='-.', linewidth=1.1, alpha=0.7, label=("gt" if n_band == 1 else f"gt[band {c}]"))

        optional_series = [
            (f"{key}_unclipped", "unclipped", "--", 1.2),
            (f"{key}_lower", "lower bound", ":", 1.0),
            (f"{key}_upper", "upper bound", ":", 1.0),
        ]
        for optional_key, optional_label, optional_style, optional_width in optional_series:
            extra = _as_2d_series(_per_sample_series(tensor_data, value_data, optional_key, sample_idx))
            if extra is None or extra.shape[0] != ys.shape[0]:
                continue
            if extra.shape[1] == 1 and n_band > 1:
                extra = np.repeat(extra, n_band, axis=1)
            if extra.shape[1] != n_band:
                continue
            for c in range(n_band):
                curve_label = optional_label if n_band == 1 else f"{optional_label}[band {c}]"
                ax_top.plot(
                    xs,
                    extra[:, c],
                    linestyle=optional_style,
                    linewidth=optional_width,
                    alpha=0.8,
                    label=curve_label,
                )

        last_vals = []
        for c in range(n_band):
            last_vals.append(_last_finite(ys[:, c]))
        if n_band == 1:
            last_val = last_vals[0]
            gt_val = None if gt_vec is None or gt_vec.size == 0 else gt_vec[0]
            parts = []
            if last_val is not None:
                if gt_val is not None and np.isfinite(gt_val):
                    parts.append(f"last={last_val:.4g} (Δ={abs(last_val-gt_val):.4g})")
                else:
                    parts.append(f"last={last_val:.4g}")
            if gt_val is not None and np.isfinite(gt_val):
                parts.append(f"gt={gt_val:.4g}")
        else:
            parts = [f"last={_fmt_vec(last_vals)}"]
            if gt_vec is not None and np.isfinite(gt_vec).any():
                parts.append(f"gt={_fmt_vec(gt_vec)}")
        ax_top.set_title(f"{label} per iteration\n" + (" | ".join(parts) if parts else "n/a"), pad=8, fontsize=11, wrap=True)
        ax_top.set_ylabel("Amplitude")
        ax_top.grid(True, linestyle='--', linewidth=0.6, alpha=0.6)
        ax_top.legend(loc='best', fontsize=8)

        if have_any_gt:
            ax_bot = axes[1, j]
            if gt_vec is not None and np.isfinite(gt_vec).any():
                for c in range(n_band):
                    if c < gt_vec.size and np.isfinite(gt_vec[c]):
                        err = np.abs(ys[:, c] - gt_vec[c])
                        label_err = f"|{label}−gt|" if n_band == 1 else f"|{label}[band {c}]−gt|"
                        ax_bot.plot(xs, err, linestyle=ls, linewidth=lw, alpha=alp, label=label_err)
                ax_bot.set_title("Absolute error to ground truth", pad=6, fontsize=10)
                ax_bot.set_ylabel("Absolute error")
                ax_bot.grid(True, linestyle='--', linewidth=0.6, alpha=0.6)
                ax_bot.legend(loc='best', fontsize=8)
            else:
                ax_bot.set_title("Absolute error to ground truth\nno ground-truth baseline", pad=6, fontsize=10, wrap=True)
                ax_bot.grid(True, linestyle='--', linewidth=0.6, alpha=0.6)
                ax_bot.set_ylabel("Absolute error")
            ax_bot.set_xlabel("Iteration")
        else:
            ax_top.set_xlabel("Iteration")

    suptitle = "Amplitude trend (per-sample)"
    parts = []
    if run_id is not None:
        parts.append(f"run {run_id}")
    if sample_tag is not None:
        parts.append(sample_tag)
    if parts:
        suptitle += " — " + " | ".join(parts)
    fig.suptitle(suptitle, fontsize=11)

    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved amplitude trend figure: {out_path}")

def _plot_physical_range_trend_for_sample(cur_trajs, sample_idx: int, out_path, run_id=None, sample_tag=None, dpi=120):
    """Plot compact model/physical [min,max] ranges per state.

    One panel is used per component/state pair, and each panel overlays
    model-space and physical-space min/max curves.  This keeps the plot compact
    while still separating DAPS x0hat/x0y and PnPDM/DPS x/z states.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    value_data = getattr(cur_trajs, "value_data", None)
    if value_data is None and isinstance(cur_trajs, dict):
        value_data = cur_trajs.get("value_data", None)
    if value_data is None:
        print("[_plot_physical_range_trend_for_sample] No value_data found; skip.")
        return

    # Compact grouping: each panel combines model and physical ranges for one
    # component/state.  x0hat is labelled as x0hat/x because it is the same
    # denoised sample convention used as x in PnPDM/DPS plots.
    specs = [
        ("source", "x0hat", "Source x0hat/x"),
        ("source", "x0y", "Source x0y"),
        ("source", "x", "Source x"),
        ("source", "z", "Source z"),
        ("source", "xt", "Source xt"),
        ("lens_light", "x0hat", "Lens light x0hat/x"),
        ("lens_light", "x0y", "Lens light x0y"),
        ("lens_light", "x", "Lens light x"),
        ("lens_light", "z", "Lens light z"),
        ("lens_light", "xt", "Lens light xt"),
    ]

    def _series(prefix, suffix):
        return per_sample_series(value_data, f"{prefix}_{suffix}", sample_idx)

    def _valid(y):
        return y is not None and y.size > 0 and not np.all(np.isnan(y))

    panels = []
    for comp, state, label in specs:
        model_prefix = f"{comp}_{state}_model"
        phys_prefix = f"{comp}_{state}_phys"
        data = {
            "model_min": _series(model_prefix, "min"),
            "model_max": _series(model_prefix, "max"),
            "phys_min": _series(phys_prefix, "min"),
            "phys_max": _series(phys_prefix, "max"),
        }
        if any(_valid(v) for v in data.values()):
            panels.append((label, data))

    if not panels:
        print("[_plot_physical_range_trend_for_sample] No model/physical min-max range keys found; skip.")
        return

    ncols = min(2, len(panels))
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(7.0 * ncols, 3.9 * nrows),
        dpi=dpi,
        squeeze=False,
        constrained_layout=True,
    )

    def _last_finite(y):
        if y is None:
            return None
        y = np.asarray(y, dtype=float)
        finite = np.isfinite(y)
        if not finite.any():
            return None
        return float(y[np.where(finite)[0][-1]])

    def _pad(y, T):
        if y is None:
            return np.full(T, np.nan, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(y) == T:
            return y
        if len(y) < T:
            return np.pad(y, (0, T - len(y)), constant_values=np.nan)
        return y[:T]

    for ax, (label, data) in zip(axes.ravel(), panels):
        lengths = [len(v) for v in data.values() if v is not None]
        T = max(lengths) if lengths else 1
        xs = np.arange(1, T + 1)
        mmn = _pad(data.get("model_min"), T)
        mmx = _pad(data.get("model_max"), T)
        pmn = _pad(data.get("phys_min"), T)
        pmx = _pad(data.get("phys_max"), T)

        if _valid(mmn):
            ax.plot(xs, mmn, linestyle="--", linewidth=1.4, alpha=0.9, label="model min")
        if _valid(mmx):
            ax.plot(xs, mmx, linestyle="-", linewidth=1.4, alpha=0.9, label="model max")
        if _valid(pmn):
            ax.plot(xs, pmn, linestyle=":", linewidth=1.6, alpha=0.9, label="phys min")
        if _valid(pmx):
            ax.plot(xs, pmx, linestyle="-.", linewidth=1.6, alpha=0.9, label="phys max")

        last_parts = []
        l_mn, l_mx = _last_finite(mmn), _last_finite(mmx)
        l_pn, l_px = _last_finite(pmn), _last_finite(pmx)
        if l_mn is not None and l_mx is not None:
            last_parts.append(f"model=[{l_mn:.3g},{l_mx:.3g}]")
        if l_pn is not None and l_px is not None:
            last_parts.append(f"phys=[{l_pn:.3g},{l_px:.3g}]")
        title = label
        if last_parts:
            title += "\n" + " | ".join(last_parts)
        ax.set_title(title, fontsize=10, wrap=True)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Value")
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
        ax.legend(loc="best", fontsize=8)

    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")

    suptitle = "Model/physical [min,max] range trend (per-sample)"
    parts = []
    if run_id is not None:
        parts.append(f"run {run_id}")
    if sample_tag is not None:
        parts.append(sample_tag)
    if parts:
        suptitle += " — " + " | ".join(parts)
    fig.suptitle(suptitle, fontsize=11)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved model/physical range trend figure: {out_path}")


def _debug_print_metric_shapes(cur_trajs, max_keys=20):
    vd = getattr(cur_trajs, "value_data", None)
    if vd is None and isinstance(cur_trajs, dict):
        vd = cur_trajs.get("value_data", None)
    if vd is None:
        print("[debug] No value_data in trajectory.")
        return

    print("[debug] value_data keys:", len(vd))
    shown = 0
    for k, v in vd.items():
        if shown >= max_keys:
            print("... (truncated)")
            break
        try:
            import torch
            if torch.is_tensor(v):
                print(f"  {k:32s} tensor shape={tuple(v.shape)} dtype={v.dtype} device={v.device}")
            elif isinstance(v, (list, tuple)):
                s = len(v)
                head = v[0] if s > 0 else None
                if head is not None and torch.is_tensor(head):
                    print(f"  {k:32s} list len={s}, first elem tensor shape={tuple(head.shape)}")
                else:
                    print(f"  {k:32s} list len={s}, first elem type={type(head)}")
            elif isinstance(v, np.ndarray):
                print(f"  {k:32s} ndarray shape={v.shape} dtype={v.dtype}")
            else:
                print(f"  {k:32s} type={type(v)} value={v if isinstance(v,(int,float)) else '...'}")
        except Exception as e:
            print(f"  {k:32s} (introspection error: {e})")
        shown += 1

import json
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from utils.utils import apply_eval_mask, einstein_radius_hard, half_light_radius, hlr_if_single_galaxy

import json
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from utils.utils import apply_eval_mask, einstein_radius_hard, half_light_radius, hlr_if_single_galaxy

def evaluate_runs_select_and_summarize(
    *,
    results,
    full_y_samples,                 # [R,B,C,H,W]
    y_n,                            # [B,C,H,W]
    sigma,                          # scalar or broadcastable to [B,C,H,W]
    out_dir,
    eval_mask=None,
    # optional reconstructions for ER / HLR:
    full_kappa_samples=None,        # [R,B,H,W] or [R,B,1,H,W]
    gt_kappa=None,                  # [B,H,W]  or [B,1,H,W]
    full_source_samples=None,       # [R,B,H,W] or [R,B,1,H,W]
    gt_source=None,                 # [B,H,W]  or [B,1,H,W]
    full_lens_light_samples=None,   # [R,B,H,W] or [R,B,1,H,W]
    gt_lens_light=None,             # [B,H,W]  or [B,1,H,W]
    # pixel scales (use only when the corresponding quantities are provided)
    pixel_scale_source=None,        # arcsec/pixel for SOURCE (HLR)
    pixel_scale_lens_light=None,    # arcsec/pixel for lens light (HLR)
    pixel_scale_kappa=None,         # arcsec/pixel for κ (ER)
    einstein_radius_center_yx=None, # optional [2] or [B,2] fixed centre in kappa pixels
    substructure_einstein_radius_metadata=None,
    # misc
    sample_ids=None,                # len B; defaults to range(B)
    bins=60,                        # used as n_bins for fractional plots
    title=None,
    eps=1e-12,
    save_json=False,
    # fractional y-limit behavior
    frac_ylim_clip=(0.05, 1.00),    # clip ymax into [0.05, 1.00]
    frac_tick_decimals=2,           # format y ticks with decimals
    # choose statistic for fractional-error curve
    frac_curve_stat: str = "median",  # "mean" or "median"
    profile_curve_stats: str = "median",   # "mean" | "median" | "both"
    thetaE_mode = "auto", #automatically rescale x axis to the Einstein radius of the GT convergence in the radial plot (or None or a float)
    # global GT filtering (optional)
    global_filter_mode: str = "er",        # "none" | "er" | "hlr" | "er+hlr"
    discard_gt_hlr_below_arcsec: float = 0.15, # e.g. 0.0 disables GT-HLR thresholding
    # discard samples by small GT Einstein radius (enable if > 0 and ER filtering is active)
    discard_gt_er_below_arcsec: float = 0.5,   # e.g. 0.5
    # best-run selection criterion
    best_run_selection: str = "chi2",          # "psnr" or "chi2"
    # HLR filtering rule selector
    #   - "all":          filter if (multigal_mismatch) AND (abs_frac_err_ER > thr_er) AND (abs_frac_err_HLR > thr_hlr)
    #                    if ER is not available, fall back to "hlr+multigal"
    #   - "er_only":      filter if (abs_frac_err_ER > thr_er)
    #   - "multigal":     filter if (multigal_mismatch)
    #   - "none":         never filter by these rules
    #   - "er+hlr":       filter if (abs_frac_err_ER > thr_er) AND (abs_frac_err_HLR > thr_hlr)
    #   - "hlr+multigal": filter if (multigal_mismatch) AND (abs_frac_err_HLR > thr_hlr)
    hlr_filter_mode: str = "all",
    hlr_abs_frac_er_thr: float = 0.15,
    hlr_abs_frac_hlr_thr: float = 0.3,
    chunk_size: int = 100,
    numerical_cache=None,
):
    """
    Select best run per sample, compute χ², and optionally compute / plot ER and HLR
    comparing ONLY GT vs best-run.

    Global GT filtering:
      - "none"   : keep all samples
      - "er"     : require finite GT Einstein radius and, if threshold > 0, GT ER >= threshold
      - "hlr"    : require finite GT half-light radius and, if threshold > 0, GT HLR >= threshold
      - "er+hlr" : require both GT ER and GT HLR conditions

    HLR filtering:
      - Adds "hlr+multigal": (multigal_mismatch) & (abs_frac_err_HLR > thr_hlr)
      - If hlr_filter_mode="all" but ER is not available, falls back to "hlr+multigal".
    """
    import json
    import math
    from pathlib import Path

    import numpy as np
    import torch
    import matplotlib.pyplot as plt

    from utils.measurement_metrics import measurement_chi2_batched
    from utils.utils import apply_eval_mask, einstein_radius_hard, half_light_radius, hlr_if_single_galaxy
    from utils.post_eval_numeric_reuse import legacy_cached_call

    def _cached_tensor(function, *args, **kwargs):
        return legacy_cached_call(numerical_cache, function, *args, tensor_device=y_n.device, **kwargs)

    def _cached_hlr(*args, **kwargs):
        return _cached_tensor(half_light_radius, *args, **kwargs)

    # ---------- helpers ----------
    def _strip_to_bhw(x):
        if x is None:
            return None
        if x.dim() == 5:  # [R,B,C,H,W]
            return x[:, :, 0] if x.shape[2] == 1 else x.sum(dim=2)
        if x.dim() == 4:  # [B,C,H,W]
            return x[:, 0] if x.shape[1] == 1 else x.sum(dim=1)
        if x.dim() == 3:  # [B,H,W]
            return x
        raise ValueError("Unsupported tensor with dim={}.".format(x.dim()))

    def _strip_to_rbchw(x):
        if x is None:
            return None
        if x.dim() == 5:  # [R,B,C,H,W]
            return x
        if x.dim() == 4:  # [R,B,H,W]
            return x[:, :, None]
        raise ValueError("Unsupported run tensor with dim={} shape={}.".format(x.dim(), tuple(x.shape)))

    def _strip_to_bchw(x):
        if x is None:
            return None
        if x.dim() == 4:  # [B,C,H,W]
            return x
        if x.dim() == 3:  # [B,H,W]
            return x[:, None]
        raise ValueError("Unsupported GT tensor with dim={} shape={}.".format(x.dim(), tuple(x.shape)))

    def _align_gt_channels_t(gt, C, name):
        if gt.shape[1] == C:
            return gt
        if gt.shape[1] == 1 and C > 1:
            return gt.expand(-1, C, -1, -1)
        raise ValueError(f"{name} channel mismatch: GT has C={gt.shape[1]}, recon has C={C}.")

    def fov_half_diagonal_arcsec(H, W, pixel_scale):
        # center at ((H-1)/2, (W-1)/2), farthest point is a corner
        half_diag_pix = np.hypot((H - 1) / 2.0, (W - 1) / 2.0)
        return float(half_diag_pix) * float(pixel_scale)

    def _pick_metric_psnr(results_dict):
        device_ = y_n.device

        def _grab(key):
            return results_dict.get(key, {}).get("psnr", {}).get("sample", None)

        lst = _grab("source")
        metric_used_ = "source" if lst is not None else "convergence"
        if lst is None:
            lst = _grab("convergence")
        if lst is None:
            raise ValueError("No PSNR 'sample' under 'source' or 'convergence'.")

        R_, B_ = full_y_samples.shape[0], full_y_samples.shape[1]
        psnr = torch.tensor(lst, dtype=torch.float32, device=device_)
        if psnr.numel() != R_ * B_:
            raise ValueError("PSNR length {} != R*B ({}*{}).".format(psnr.numel(), R_, B_))

        psnr_bR_ = psnr.view(R_, B_).transpose(0, 1)  # [B,R]
        return metric_used_, psnr_bR_

    def _broadcast_sigma(sig_like):
        if isinstance(sig_like, (float, int)):
            return torch.full_like(y_n, float(sig_like))
        s = sig_like.to(y_n.device)
        if s.dim() == 1:   # [B]
            s = s.view(y_n.shape[0], 1, 1, 1)
        if s.dim() == 3:   # [C,H,W]
            s = s.unsqueeze(0).expand(y_n.shape[0], -1, -1, -1)
        return torch.broadcast_to(s, y_n.shape)

    def _auto_thetaE_if_shared_gt_kappa(gt_kappa_any, *, pixel_scale_kappa, R, B, device):
        if gt_kappa_any is None:
            return None

        g = gt_kappa_any.to(device)

        # Normalize to [N,H,W] where N is B or (R*B)
        if g.dim() == 3:  # [B,H,W]
            nhw = g
        elif g.dim() == 4:
            if g.shape[1] == 1:                 # [B,1,H,W]
                nhw = g[:, 0]
            elif g.shape[0] == R and g.shape[1] == B:  # [R,B,H,W]
                nhw = g.reshape(R * B, *g.shape[2:])
            else:
                raise ValueError(f"Unsupported gt_kappa shape {tuple(g.shape)}")
        elif g.dim() == 5:
            if g.shape[2] != 1:
                raise ValueError("gt_kappa 5D must have channel=1 at dim=2.")
            g = g[:, :, 0]                      # [R,B,H,W]
            nhw = g.reshape(R * B, *g.shape[2:])
        else:
            raise ValueError(f"Unsupported gt_kappa dim={g.dim()}")

        ref = nhw[0]
        for i in range(1, nhw.shape[0]):
            if not torch.equal(nhw[i], ref):
                return None

        center = None
        if er_center_yx is not None:
            center_ref = er_center_yx[0:1]
            if not torch.allclose(er_center_yx, center_ref.expand_as(er_center_yx)):
                return None
            center = center_ref.to(device=ref.device, dtype=ref.dtype)
        thetaE = _cached_tensor(einstein_radius_hard,
            ref.unsqueeze(0),
            float(pixel_scale_kappa),
            center_yx=center,
        )[0]
        if not torch.isfinite(thetaE) or float(thetaE.item()) <= 0:
            return None
        return float(thetaE.item())

    def _chi2_all_runs(full_y, y_meas, sig_like, mask_like):
        chi2_rb, nvalid_rb, chi2_per_valid_rb = _cached_tensor(measurement_chi2_batched,
            full_y,
            y_meas,
            sig_like,
            mask=mask_like,
            eps=float(eps), chunk_size=int(chunk_size),
        )
        return chi2_rb, nvalid_rb, chi2_per_valid_rb

    def _plot_chi2_hist_with_pdf(
        vals, nu, out_path, label,
        *, bins=30, xmin=None, xmax=None, assume_reduced=False,
        density_mode="unconditional",
    ):
        v = np.asarray(vals, float)
        if assume_reduced:
            v = v * float(nu)

        lo = float(nu - 500) if xmin is None else float(xmin)
        hi = float(1.5 * nu) if xmax is None else float(xmax)
        lo = max(1.0, lo)

        edges = np.logspace(np.log10(lo), np.log10(hi),
                            int(bins) if isinstance(bins, int) else len(bins))

        m = (v >= edges[0]) & (v <= edges[-1])
        v_in = v[m]
        if v_in.size == 0:
            return None

        x = np.logspace(np.log10(lo), np.log10(hi), 1000)
        logZ = (nu / 2.0) * math.log(2.0) + math.lgamma(nu / 2.0)
        x_clip = np.clip(x, 1e-300, None)
        pdf = np.exp((nu / 2.0 - 1.0) * np.log(x_clip) - 0.5 * x_clip - logZ)

        N = int(v.size)
        plt.figure(figsize=(7.0, 4.5), dpi=120)

        if density_mode == "conditional":
            plt.hist(v_in, bins=edges, histtype="stepfilled", color="k",
                     alpha=0.75, density=True, label=label)
        elif density_mode == "unconditional":
            counts, _ = np.histogram(v_in, bins=edges)
            widths = np.diff(edges)
            dens = counts / (N * widths)
            plt.stairs(dens, edges, fill=True, color="k", alpha=0.75, label=label)
        else:
            raise ValueError("density_mode must be 'conditional' or 'unconditional'")

        plt.plot(x, pdf, "k--", lw=2.5, label=r"$\chi^2$ p.d.f.")
        plt.xlim(lo, hi)
        plt.xlabel(r"$\chi^2$")
        plt.ylabel("Density")
        plt.title(r"Distribution of best-run $\chi^2$")
        plt.text(0.02, 0.95, rf"$\nu = {nu}$", transform=plt.gca().transAxes,
                 ha="left", va="top")
        plt.legend(loc=1)
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()
        return str(out_path)

    def _plot_gt_vs_best_hexbin_and_fractional(
        gt, best, out_path,
        xlabel_hex=r"$x_{\rm GT}$",
        ylabel_hex=r"$x_{\rm rec}$",
        title_hex=None,
        title_frac=None,
        gridsize=40,
        n_bins=20,
        frac_ylim=None,
        frac_curve_stat: str = "mean",
    ):
        from matplotlib.ticker import FormatStrFormatter

        gt = np.asarray(gt, dtype=float).ravel()
        best = np.asarray(best, dtype=float).ravel()

        m_fin = np.isfinite(gt) & np.isfinite(best)
        gt = gt[m_fin]
        best = best[m_fin]
        if gt.size == 0:
            return None

        frac_curve_stat = str(frac_curve_stat).strip().lower()
        if frac_curve_stat not in ("mean", "median"):
            raise ValueError("frac_curve_stat must be 'mean' or 'median'")

        # Hexbin limits: BOTH
        min_val_hex = float(min(gt.min(), best.min()))
        max_val_hex = float(max(gt.max(), best.max()))
        span_hex = (max_val_hex - min_val_hex) if (max_val_hex > min_val_hex) else 1.0
        margin_hex = 0.05 * span_hex
        lo_hex = min_val_hex - margin_hex
        hi_hex = max_val_hex + margin_hex

        # Fractional x-limits: GT ONLY
        min_val_gt = float(gt.min())
        max_val_gt = float(gt.max())
        span_gt = (max_val_gt - min_val_gt) if (max_val_gt > min_val_gt) else 1.0
        margin_gt = 0.05 * span_gt
        lo_gt = min_val_gt - margin_gt
        hi_gt = max_val_gt + margin_gt

        m = np.abs(gt) > 1e-8
        gt_f = gt[m]
        best_f = best[m]
        frac = (best_f - gt_f) / gt_f if gt_f.size > 0 else np.array([], dtype=float)

        curve = lo_band = hi_band = bin_centers = np.array([], dtype=float)
        if gt_f.size > 0:
            bin_edges = np.linspace(gt_f.min(), gt_f.max(), int(n_bins) + 1)
            centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

            curve_tmp = np.full(int(n_bins), np.nan, dtype=float)
            lo_tmp = np.full(int(n_bins), np.nan, dtype=float)
            hi_tmp = np.full(int(n_bins), np.nan, dtype=float)
            cnts = np.zeros(int(n_bins), dtype=int)

            for i in range(int(n_bins)):
                mi = (gt_f >= bin_edges[i]) & (gt_f < bin_edges[i + 1])
                cnts[i] = int(mi.sum())
                if cnts[i] > 0:
                    vals = frac[mi]
                    if frac_curve_stat == "mean":
                        mu = float(vals.mean())
                        sd = float(vals.std(ddof=0))
                        curve_tmp[i] = mu
                        lo_tmp[i] = mu - sd
                        hi_tmp[i] = mu + sd
                    else:
                        med = float(np.median(vals))
                        q16 = float(np.quantile(vals, 0.16))
                        q84 = float(np.quantile(vals, 0.84))
                        curve_tmp[i] = med
                        lo_tmp[i] = q16
                        hi_tmp[i] = q84

            valid = cnts > 0
            bin_centers = centers[valid]
            curve = curve_tmp[valid]
            lo_band = lo_tmp[valid]
            hi_band = hi_tmp[valid]

        if frac_ylim is None:
            ymax = float(np.nanmax(np.abs(frac))) if frac.size > 0 else 0.0
            lo_clip, hi_clip = float(frac_ylim_clip[0]), float(frac_ylim_clip[1])
            ymax = float(np.clip(ymax, lo_clip, hi_clip))
            pad = max(0.02, 0.10 * ymax)
            ylo, yhi = -(ymax + pad), +(ymax + pad)
        else:
            ylo, yhi = float(frac_ylim[0]), float(frac_ylim[1])

        fig, (ax0, ax1) = plt.subplots(
            2, 1, figsize=(7.0, 9.0), dpi=120, sharex=False,
            gridspec_kw={"height_ratios": [3.0, 2.0]},
        )

        hb = ax0.hexbin(
            gt, best, gridsize=gridsize,
            extent=(lo_hex, hi_hex, lo_hex, hi_hex),
            cmap="viridis", mincnt=1,
        )
        ax0.plot([lo_hex, hi_hex], [lo_hex, hi_hex], "k--", lw=2, label="perfect")
        ax0.set_xlim(lo_hex, hi_hex)
        ax0.set_ylim(lo_hex, hi_hex)
        ax0.set_ylabel(ylabel_hex)
        ax0.set_xlabel(xlabel_hex)
        if title_hex:
            ax0.set_title(title_hex)
        ax0.set_aspect("equal", adjustable="box")
        ax0.grid(True, linestyle=":", alpha=0.4)
        ax0.legend(loc="best")
        fig.colorbar(hb, ax=ax0, label="count", pad=0.02)

        ax1.axhline(0.0, color="k", linestyle="--", lw=1.5, label="no bias")
        if bin_centers.size > 0:
            if frac_curve_stat == "mean":
                line_label = "mean fractional error"
                band_label = r"$\pm 1\sigma$"
            else:
                line_label = "median fractional error"
                band_label = "16–84%"

            ax1.plot(bin_centers, curve, "-o", lw=2, ms=4, label=line_label)
            ax1.fill_between(bin_centers, lo_band, hi_band, alpha=0.25, label=band_label)

        ax1.set_xlabel(xlabel_hex)
        ax1.set_ylabel(r"(recon − GT) / GT")
        ax1.set_ylim(ylo, yhi)
        ax1.set_xlim(lo_gt, hi_gt)
        ax1.yaxis.set_major_formatter(FormatStrFormatter(f"%.{int(frac_tick_decimals)}f"))
        if title_frac:
            ax1.set_title(title_frac)
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="best")

        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)
        return str(out_path)

    def _write_ascii_table(headers, rows, out_path, fmts=None, sep=" | ", mode="w"):
        def _fmt_cell(x, spec):
            if spec is None:
                return str(x)
            return ("{:" + spec + "}").format(x)

        fmts = fmts or [None] * len(headers)
        str_rows = [
            [_fmt_cell(row[i], fmts[i] if i < len(fmts) else None)
             for i in range(len(headers))]
            for row in rows
        ]
        widths = [
            max(len(headers[i]), max((len(r[i]) for r in str_rows), default=0))
            for i in range(len(headers))
        ]

        def _justify(cells):
            return sep.join(cells[i].ljust(widths[i]) for i in range(len(cells)))

        header_line = _justify(headers)
        sep_line = sep.join("-" * w for w in widths)
        body_lines = [_justify(r) for r in str_rows]

        with open(out_path, mode) as f:
            f.write(header_line + "\n")
            f.write(sep_line + "\n")
            for line in body_lines:
                f.write(line + "\n")

    def _json_default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)

    def _safe_mean_std(x_t):
        if x_t is None or x_t.numel() == 0:
            return float("nan"), float("nan")
        return float(x_t.mean().item()), float(x_t.std(unbiased=False).item())

    def _set_log_ticks_like_paper(ax):
        xt = np.array([0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 2.00, 5.00, 10.0])
        yt = np.array([0.05, 0.10, 0.20, 0.50, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0])

        xlim = ax.get_xlim()
        ylim = ax.get_ylim()

        xt = xt[(xt >= xlim[0]) & (xt <= xlim[1])]
        yt = yt[(yt >= ylim[0]) & (yt <= ylim[1])]

        if len(xt) > 0:
            ax.set_xticks(xt)
            ax.set_xticklabels([f"{t:g}" for t in xt])
        if len(yt) > 0:
            ax.set_yticks(yt)
            ax.set_yticklabels([f"{t:g}" for t in yt])


    def _stacked_radial_profile_brightest_center(
        maps_bhw,
        *,
        pixel_scale=1.0,
        r_max_plot=None,            # arcsec; None = keep all bins
        min_frac_support=None,      # e.g. 0.2 keeps bins with n_prof >= 20% of max
        cache_centers=True,
        max_cache=2048,
    ):
        """
        maps_bhw: np array [B,H,W] (float)
        Returns: radii_arcsec [n], mean [n], std [n], n_prof [n]
        """
        maps = np.asarray(maps_bhw)
        assert maps.ndim == 3
        B, H, W = maps.shape
        assert H == W
        N = H

        # integer radius bins in pixels up to corner distance
        rmax = int(np.floor(np.sqrt((N - 1) ** 2 + (N - 1) ** 2)))
        n_bins = rmax + 1
        radii_pix = np.arange(n_bins, dtype=np.float64)
        radii = radii_pix * float(pixel_scale)

        sum_prof   = np.zeros(n_bins, dtype=np.float64)
        sumsq_prof = np.zeros(n_bins, dtype=np.float64)
        n_prof     = np.zeros(n_bins, dtype=np.int64)

        coord = np.arange(N, dtype=np.int32)
        rbin_cache = {}

        def get_rbin_flat(cy, cx):
            key = (int(cy), int(cx))
            if cache_centers and key in rbin_cache:
                return rbin_cache[key]
            dy = (coord - int(cy)).astype(np.int32)
            dx = (coord - int(cx)).astype(np.int32)
            rb = np.sqrt((dy * dy)[:, None] + (dx * dx)[None, :]).astype(np.int16).ravel()
            if cache_centers:
                if len(rbin_cache) >= int(max_cache):
                    rbin_cache.clear()
                rbin_cache[key] = rb
            return rb

        # brightest pixel center per map (robust to NaN)
        flat = maps.reshape(B, -1)
        flat2 = np.nan_to_num(flat, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
        argmax = np.argmax(flat2, axis=1)
        cy = (argmax // N).astype(np.int32)
        cx = (argmax %  N).astype(np.int32)

        for i in range(B):
            rb = get_rbin_flat(cy[i], cx[i])
            w  = maps[i].ravel().astype(np.float64)

            mfin = np.isfinite(w)
            rb_m = rb[mfin]
            w_m  = w[mfin]

            sums = np.bincount(rb_m, weights=w_m, minlength=n_bins)
            cnts = np.bincount(rb_m, minlength=n_bins)

            valid = cnts > 0
            prof = np.full(n_bins, np.nan, dtype=np.float64)
            prof[valid] = sums[valid] / cnts[valid]

            sum_prof[valid]   += prof[valid]
            sumsq_prof[valid] += prof[valid] ** 2
            n_prof[valid]     += 1

        mean = np.full(n_bins, np.nan, dtype=np.float64)
        ok = n_prof > 0
        mean[ok] = sum_prof[ok] / n_prof[ok]

        std = np.full(n_bins, np.nan, dtype=np.float64)
        ok2 = n_prof > 1
        var = (sumsq_prof[ok2] - (sum_prof[ok2] ** 2) / n_prof[ok2]) / (n_prof[ok2] - 1)
        std[ok2] = np.sqrt(np.maximum(var, 0.0))

        # trim by r_max_plot and/or support
        keep = np.isfinite(mean)
        if r_max_plot is not None:
            keep &= (radii <= float(r_max_plot))
        if min_frac_support is not None:
            min_count = int(float(min_frac_support) * np.max(n_prof))
            keep &= (n_prof >= min_count)

        return radii[keep], mean[keep], std[keep], n_prof[keep]

    def _stacked_radial_profiles_and_frac_brightest_center(
        gt_bhw,
        best_bhw,
        *,
        centers_yx=None,
        pixel_scale=1.0,
        r_max_plot=None,
        min_frac_support=None,
        cache_centers=True,
        max_cache=2048,
        eps_frac=1e-8,
        frac_curve_stat="mean",      # "mean" or "median"
        profile_curve_stats="mean",  # "mean" | "median" | "both"
    ):
        """
        gt_bhw, best_bhw: np arrays [B,H,W]
        Centering: uses ``centers_yx`` for BOTH GT and best when supplied;
        otherwise uses the GT brightest pixel per sample.

        Returns trimmed arrays:
        r,
        mean_gt, std_gt, n_gt,
        mean_best, std_best, n_best,
        med_gt, q16_gt, q84_gt (or None if not requested),
        med_best, q16_best, q84_best (or None if not requested),
        frac_curve, frac_lo, frac_hi, n_frac
        """
        gt = np.asarray(gt_bhw, dtype=np.float64)
        best = np.asarray(best_bhw, dtype=np.float64)
        assert gt.ndim == 3 and best.ndim == 3 and gt.shape == best.shape
        B, H, W = gt.shape
        assert H == W
        N = H

        frac_curve_stat = str(frac_curve_stat).strip().lower()
        if frac_curve_stat not in ("mean", "median"):
            raise ValueError("frac_curve_stat must be 'mean' or 'median'")

        profile_curve_stats = str(profile_curve_stats).strip().lower()
        if profile_curve_stats not in ("mean", "median", "both"):
            raise ValueError("profile_curve_stats must be 'mean', 'median', or 'both'")

        need_profile_median = profile_curve_stats in ("median", "both")

        # integer radius bins in pixels up to corner distance
        rmax = int(np.floor(np.sqrt((N - 1) ** 2 + (N - 1) ** 2)))
        n_bins = rmax + 1
        radii_pix = np.arange(n_bins, dtype=np.float64)
        radii = radii_pix * float(pixel_scale)

        # accumulators for mean/std across samples (per bin)
        sum_gt   = np.zeros(n_bins, dtype=np.float64)
        sumsq_gt = np.zeros(n_bins, dtype=np.float64)
        n_gt     = np.zeros(n_bins, dtype=np.int64)

        sum_b   = np.zeros(n_bins, dtype=np.float64)
        sumsq_b = np.zeros(n_bins, dtype=np.float64)
        n_b     = np.zeros(n_bins, dtype=np.int64)

        # optional storage for median/quantiles across samples (per bin)
        gt_mat = b_mat = None
        if need_profile_median:
            gt_mat = np.full((B, n_bins), np.nan, dtype=np.float32)
            b_mat  = np.full((B, n_bins), np.nan, dtype=np.float32)

        # fractional error accumulators
        sum_f   = np.zeros(n_bins, dtype=np.float64)
        sumsq_f = np.zeros(n_bins, dtype=np.float64)
        n_f     = np.zeros(n_bins, dtype=np.int64)

        frac_lists = None
        if frac_curve_stat == "median":
            frac_lists = [[] for _ in range(n_bins)]

        coord = np.arange(N, dtype=np.float64)
        rbin_cache = {}

        def get_rbin_flat(cy, cx):
            key = (round(float(cy), 6), round(float(cx), 6))
            if cache_centers and key in rbin_cache:
                return rbin_cache[key]
            dy = coord - float(cy)
            dx = coord - float(cx)
            rb = np.sqrt((dy * dy)[:, None] + (dx * dx)[None, :]).astype(np.int16).ravel()
            if cache_centers:
                if len(rbin_cache) >= int(max_cache):
                    rbin_cache.clear()
                rbin_cache[key] = rb
            return rb

        if centers_yx is None:
            # GT brightest pixel center per map (robust to NaN)
            flat_gt = gt.reshape(B, -1)
            flat2 = np.nan_to_num(flat_gt, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
            argmax = np.argmax(flat2, axis=1)
            cy = (argmax // N).astype(np.float64)
            cx = (argmax % N).astype(np.float64)
        else:
            centers = np.asarray(centers_yx, dtype=np.float64)
            if centers.ndim == 1 and centers.size == 2:
                centers = centers.reshape(1, 2)
            if centers.shape == (1, 2) and B > 1:
                centers = np.repeat(centers, B, axis=0)
            if centers.shape != (B, 2):
                raise ValueError(
                    "centers_yx must have shape [2] or [B,2], got %s"
                    % (centers.shape,)
                )
            if not np.all(np.isfinite(centers)):
                raise ValueError("centers_yx contains non-finite values")
            cy = centers[:, 0]
            cx = centers[:, 1]

        prof_gt = np.full(n_bins, np.nan, dtype=np.float64)
        prof_b  = np.full(n_bins, np.nan, dtype=np.float64)

        for i in range(B):
            rb = get_rbin_flat(cy[i], cx[i])

            # --- GT profile ---
            wgt = gt[i].ravel()
            mgt = np.isfinite(wgt)
            if mgt.any():
                rb_m = rb[mgt]
                w_m  = wgt[mgt]
                sums = np.bincount(rb_m, weights=w_m, minlength=n_bins)
                cnts = np.bincount(rb_m, minlength=n_bins)
                valid = cnts > 0

                prof_gt.fill(np.nan)
                prof_gt[valid] = sums[valid] / cnts[valid]

                sum_gt[valid]   += prof_gt[valid]
                sumsq_gt[valid] += prof_gt[valid] ** 2
                n_gt[valid]     += 1

                if need_profile_median:
                    gt_mat[i, valid] = prof_gt[valid].astype(np.float32)
            else:
                prof_gt.fill(np.nan)

            # --- Best profile (same center/rb) ---
            wb = best[i].ravel()
            mb = np.isfinite(wb)
            if mb.any():
                rb_m = rb[mb]
                w_m  = wb[mb]
                sums = np.bincount(rb_m, weights=w_m, minlength=n_bins)
                cnts = np.bincount(rb_m, minlength=n_bins)
                valid = cnts > 0

                prof_b.fill(np.nan)
                prof_b[valid] = sums[valid] / cnts[valid]

                sum_b[valid]   += prof_b[valid]
                sumsq_b[valid] += prof_b[valid] ** 2
                n_b[valid]     += 1

                if need_profile_median:
                    b_mat[i, valid] = prof_b[valid].astype(np.float32)
            else:
                prof_b.fill(np.nan)

            # --- Fractional error per bin for this sample ---
            v = np.isfinite(prof_gt) & np.isfinite(prof_b) & (np.abs(prof_gt) > float(eps_frac))
            if v.any():
                frac_i = (prof_b[v] - prof_gt[v]) / prof_gt[v]
                idxs = np.nonzero(v)[0]

                if frac_curve_stat == "mean":
                    sum_f[idxs]   += frac_i
                    sumsq_f[idxs] += frac_i ** 2
                    n_f[idxs]     += 1
                else:
                    for j, val in zip(idxs.tolist(), frac_i.tolist()):
                        frac_lists[j].append(float(val))

        # ---- mean/std profiles ----
        mean_gt = np.full(n_bins, np.nan, dtype=np.float64)
        std_gt  = np.full(n_bins, np.nan, dtype=np.float64)
        ok = n_gt > 0
        mean_gt[ok] = sum_gt[ok] / n_gt[ok]
        ok2 = n_gt > 1
        var = (sumsq_gt[ok2] - (sum_gt[ok2] ** 2) / n_gt[ok2]) / (n_gt[ok2] - 1)
        std_gt[ok2] = np.sqrt(np.maximum(var, 0.0))

        mean_b = np.full(n_bins, np.nan, dtype=np.float64)
        std_b  = np.full(n_bins, np.nan, dtype=np.float64)
        ok = n_b > 0
        mean_b[ok] = sum_b[ok] / n_b[ok]
        ok2 = n_b > 1
        var = (sumsq_b[ok2] - (sum_b[ok2] ** 2) / n_b[ok2]) / (n_b[ok2] - 1)
        std_b[ok2] = np.sqrt(np.maximum(var, 0.0))

        # ---- median/quantiles profiles (optional) ----
        med_gt = q16_gt = q84_gt = None
        med_b  = q16_b  = q84_b  = None
        if need_profile_median:
            # nanmedian/nanquantile are computed across samples for each radius-bin
            med_gt = np.nanmedian(gt_mat, axis=0).astype(np.float64)
            q16_gt = np.nanquantile(gt_mat, 0.16, axis=0).astype(np.float64)
            q84_gt = np.nanquantile(gt_mat, 0.84, axis=0).astype(np.float64)

            med_b  = np.nanmedian(b_mat, axis=0).astype(np.float64)
            q16_b  = np.nanquantile(b_mat, 0.16, axis=0).astype(np.float64)
            q84_b  = np.nanquantile(b_mat, 0.84, axis=0).astype(np.float64)

        # ---- fractional curve aggregation ----
        frac_curve = np.full(n_bins, np.nan, dtype=np.float64)
        frac_lo    = np.full(n_bins, np.nan, dtype=np.float64)
        frac_hi    = np.full(n_bins, np.nan, dtype=np.float64)

        if frac_curve_stat == "mean":
            ok = n_f > 0
            frac_curve[ok] = sum_f[ok] / n_f[ok]
            ok2 = n_f > 1
            var = (sumsq_f[ok2] - (sum_f[ok2] ** 2) / n_f[ok2]) / (n_f[ok2] - 1)
            sd = np.sqrt(np.maximum(var, 0.0))
            frac_lo[ok2] = frac_curve[ok2] - sd
            frac_hi[ok2] = frac_curve[ok2] + sd
            one = (n_f == 1)
            frac_lo[one] = frac_curve[one]
            frac_hi[one] = frac_curve[one]
        else:
            for j in range(n_bins):
                vals = frac_lists[j]
                if len(vals) == 0:
                    continue
                a = np.asarray(vals, dtype=np.float64)
                frac_curve[j] = float(np.median(a))
                frac_lo[j]    = float(np.quantile(a, 0.16))
                frac_hi[j]    = float(np.quantile(a, 0.84))
                n_f[j]        = int(len(vals))

        # ---- trimming ----
        keep = np.zeros(n_bins, dtype=bool)
        keep |= np.isfinite(mean_gt) | np.isfinite(mean_b)
        keep |= np.isfinite(frac_curve)
        if need_profile_median:
            keep |= np.isfinite(med_gt) | np.isfinite(med_b)

        if r_max_plot is not None:
            keep &= (radii <= float(r_max_plot))

        if min_frac_support is not None:
            base = np.minimum(n_gt, n_b)
            min_count = int(float(min_frac_support) * np.max(base)) if np.max(base) > 0 else 0
            keep &= (base >= min_count)

        keep &= (n_f > 0) | (~np.isfinite(frac_curve))

        def _trim(x):
            if x is None:
                return None
            return x[keep]

        return (
            radii[keep],
            mean_gt[keep], std_gt[keep], n_gt[keep],
            mean_b[keep],  std_b[keep],  n_b[keep],
            _trim(med_gt), _trim(q16_gt), _trim(q84_gt),
            _trim(med_b),  _trim(q16_b),  _trim(q84_b),
            frac_curve[keep], frac_lo[keep], frac_hi[keep], n_f[keep],
        )

    def _plot_radial_profiles_gt_vs_best_and_frac(
        *,
        gt_bhw,
        best_bhw,
        pixel_scale,
        out_path_png,
        out_path_npz=None,
        title="Radial profile",
        xlabel="Radius (arcsec)",
        ylabel="Mean value (annuli)",
        sigma_level=1.0,
        logx=False,
        logy=False,
        r_max_plot=None,
        min_frac_support=None,
        styles=None,
        centers_yx=None,
        cache_centers=True,
        max_cache=2048,
        eps=1e-12,
        eps_frac=1e-8,
        set_log_ticks=False,
        frac_curve_stat="median",        # "mean" or "median"
        profile_curve_stats="median",    # "mean" | "median"   (NO "both")
        frac_ylim=None,
        profile_ylim=(0.025, None),
        xlim=None,
        x_scale=None,                   # None or positive float; x := r / x_scale
    ):
        from matplotlib.ticker import FormatStrFormatter

        styles = styles or {}
        st_gt   = styles.get("gt",   dict(ls="-",  lw=3.2, color="k", label="GT"))
        st_best = styles.get("best", dict(ls="--", lw=2.8,            label="Best"))

        profile_curve_stats = str(profile_curve_stats).strip().lower()
        if profile_curve_stats not in ("mean", "median"):
            raise ValueError("profile_curve_stats must be 'mean' or 'median'.")

        (
            r,
            m_gt, s_gt, n_gt,
            m_b,  s_b,  n_b,
            med_gt, q16_gt, q84_gt,
            med_b,  q16_b,  q84_b,
            f, f_lo, f_hi, n_f,
        ) = legacy_cached_call(numerical_cache, _stacked_radial_profiles_and_frac_brightest_center,
            gt_bhw, best_bhw,
            centers_yx=centers_yx,
            pixel_scale=float(pixel_scale),
            r_max_plot=r_max_plot,
            min_frac_support=min_frac_support,
            cache_centers=cache_centers,
            max_cache=max_cache,
            eps_frac=float(eps_frac),
            frac_curve_stat=frac_curve_stat,
            profile_curve_stats=profile_curve_stats,
        )

        # --- x rescaling for plotting only ---
        x = r
        x_scale_used = None
        if x_scale is not None:
            x_scale_used = float(x_scale)
            if not (np.isfinite(x_scale_used) and x_scale_used > 0.0):
                raise ValueError(f"x_scale must be a positive finite float. Got {x_scale}.")
            x = r / x_scale_used

        if out_path_npz is not None:
            payload = dict(
                r=r,
                mean_gt=m_gt, std_gt=s_gt, n_gt=n_gt,
                mean_best=m_b, std_best=s_b, n_best=n_b,
                frac=f, frac_lo=f_lo, frac_hi=f_hi, n_frac=n_f,
                pixel_scale=float(pixel_scale),
                sigma_level=float(sigma_level),
                r_max_plot=None if r_max_plot is None else float(r_max_plot),
                min_frac_support=None if min_frac_support is None else float(min_frac_support),
                frac_curve_stat=str(frac_curve_stat),
                profile_curve_stats=str(profile_curve_stats),
                eps_frac=float(eps_frac),
                x_scale=None if x_scale_used is None else float(x_scale_used),
            )
            if x_scale_used is not None:
                payload["x"] = x
                payload["xlabel"] = xlabel
            if med_gt is not None:
                payload.update(
                    median_gt=med_gt, q16_gt=q16_gt, q84_gt=q84_gt,
                    median_best=med_b, q16_best=q16_b, q84_best=q84_b,
                )
            np.savez_compressed(out_path_npz, **payload)

        fig, (ax0, ax1) = plt.subplots(
            2, 1, figsize=(9.2, 8.2), dpi=150, sharex=True,
            gridspec_kw={"height_ratios": [3.0, 2.0]},
            constrained_layout=True,
        )

        def _mask(x_, y_):
            mm = np.isfinite(x_) & np.isfinite(y_)
            if logx:
                mm &= (x_ > 0)
            if logy:
                mm &= (y_ > 0)
            return mm

        # ---------- top: profiles (single line style regardless of mean/median) ----------
        if profile_curve_stats == "mean":
            y_gt, y_b = m_gt, m_b
            lo_gt = (m_gt - float(sigma_level) * s_gt)
            hi_gt = (m_gt + float(sigma_level) * s_gt)
            lo_b  = (m_b  - float(sigma_level) * s_b)
            hi_b  = (m_b  + float(sigma_level) * s_b)
            band_label_gt = fr"GT ± {sigma_level:g}$\sigma$"
            band_label_b  = fr"Best ± {sigma_level:g}$\sigma$"
        else:
            if med_gt is None or med_b is None:
                raise RuntimeError("Median requested but med_* arrays are missing.")
            y_gt, y_b = med_gt, med_b
            lo_gt, hi_gt = q16_gt, q84_gt
            lo_b,  hi_b  = q16_b,  q84_b
            band_label_gt = "GT 16–84%"
            band_label_b  = "Best 16–84%"

        mg = _mask(x, y_gt)
        mb = _mask(x, y_b)

        line_gt, = ax0.plot(x[mg], y_gt[mg], **{**st_gt, "label": "GT"})
        c_gt = line_gt.get_color()

        line_b, = ax0.plot(x[mb], y_b[mb], **{**st_best, "label": "Best"})
        c_b = line_b.get_color()

        # bands (clip for logy if needed)
        def _clip_for_log(arr):
            return np.maximum(arr, float(eps)) if logy else arr

        ax0.fill_between(
            x[mg],
            _clip_for_log(lo_gt[mg]),
            _clip_for_log(hi_gt[mg]),
            alpha=0.18 if profile_curve_stats == "mean" else 0.10,
            color=c_gt,
            label=band_label_gt,
        )
        ax0.fill_between(
            x[mb],
            _clip_for_log(lo_b[mb]),
            _clip_for_log(hi_b[mb]),
            alpha=0.18 if profile_curve_stats == "mean" else 0.10,
            color=c_b,
            label=band_label_b,
        )

        if logx:
            ax0.set_xscale("log")
            ax1.set_xscale("log")
        if logy:
            ax0.set_yscale("log")

        if profile_ylim is not None:
            y0, y1 = profile_ylim
            if y0 is not None and logy:
                y0 = max(float(y0), float(eps))
            ax0.set_ylim(bottom=y0, top=y1)

        # x-limits (in the same units as plotted x)
        if xlim is not None:
            ax1.set_xlim(float(xlim[0]), float(xlim[1]))
        elif r_max_plot is not None:
            right = float(r_max_plot) / x_scale_used if (x_scale_used is not None) else float(r_max_plot)
            left = (np.nanmin(x[x > 0]) if logx else 0.0)
            ax1.set_xlim(left, right)

        ax0.set_title(title)
        ax0.set_ylabel(ylabel)
        ax0.grid(True, linestyle=":", alpha=0.4)
        ax0.legend(loc="best")

        # ---------- bottom: fractional error ----------
        ax1.axhline(0.0, color="k", linestyle="--", lw=1.5, label="no bias")
        mf = np.isfinite(x) & np.isfinite(f)
        if logx:
            mf &= (x > 0)

        if mf.any():
            if str(frac_curve_stat).lower() == "mean":
                line_label = "mean fractional error"
                band_label = r"$\pm 1\sigma$"
            else:
                line_label = "median fractional error"
                band_label = "16–84%"

            ax1.plot(x[mf], f[mf], "-o", lw=2, ms=3, label=line_label)
            mband = np.isfinite(f_lo) & np.isfinite(f_hi) & mf
            if mband.any():
                ax1.fill_between(x[mband], f_lo[mband], f_hi[mband], alpha=0.25, label=band_label)

            if frac_ylim is None:
                ymax = float(np.nanmax(np.abs(np.r_[f[mf], f_lo[mband], f_hi[mband]]))) if mf.any() else 0.0
                lo_clip, hi_clip = float(frac_ylim_clip[0]), float(frac_ylim_clip[1])
                ymax = float(np.clip(ymax, lo_clip, hi_clip))
                pad = max(0.02, 0.10 * ymax)
                ax1.set_ylim(-(ymax + pad), +(ymax + pad))
            else:
                ax1.set_ylim(float(frac_ylim[0]), float(frac_ylim[1]))

        ax1.set_xlabel(xlabel)
        ax1.set_ylabel(r"(best − GT) / GT")
        ax1.yaxis.set_major_formatter(FormatStrFormatter(f"%.{int(frac_tick_decimals)}f"))
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="best")

        if set_log_ticks and (logx or logy):
            _set_log_ticks_like_paper(ax0)

        fig.savefig(out_path_png)
        plt.close(fig)
        return str(out_path_png)

    def _plot_multiband_radial_profiles_gt_vs_best_and_frac(
        *,
        gt_bchw,
        best_bchw,
        pixel_scale,
        out_path_png,
        out_path_npz=None,
        title="Radial profile",
        xlabel="Radius (arcsec)",
        ylabel="Mean value (annuli)",
        logx=False,
        logy=False,
        r_max_plot=None,
        min_frac_support=None,
        eps=1e-12,
        eps_frac=1e-8,
        set_log_ticks=False,
        frac_curve_stat="median",
        profile_curve_stats="median",
        frac_ylim=None,
        xlim=None,
    ):
        """Stacked best-vs-GT radial profiles with one curve pair per band."""
        from matplotlib.ticker import FormatStrFormatter
        gt = np.asarray(gt_bchw, dtype=np.float64)
        best = np.asarray(best_bchw, dtype=np.float64)
        if gt.ndim == 3:
            gt = gt[:, None]
        if best.ndim == 3:
            best = best[:, None]
        if gt.ndim != 4 or best.ndim != 4:
            raise ValueError(f"Expected [B,C,H,W] for multiband radial plot, got {gt.shape} vs {best.shape}")
        if gt.shape[0] != best.shape[0] or gt.shape[-2:] != best.shape[-2:]:
            raise ValueError(f"GT/best shape mismatch for multiband radial plot: {gt.shape} vs {best.shape}")
        C = max(gt.shape[1], best.shape[1])
        if gt.shape[1] == 1 and C > 1:
            gt = np.repeat(gt, C, axis=1)
        if best.shape[1] == 1 and C > 1:
            best = np.repeat(best, C, axis=1)
        if gt.shape[1] != C or best.shape[1] != C:
            raise ValueError(f"Channel mismatch for multiband radial plot: {gt.shape} vs {best.shape}")
        band_names = ["g", "r", "i", "z"][:C] if C <= 4 else [f"band{c}" for c in range(C)]

        fig, (ax0, ax1) = plt.subplots(
            2, 1, figsize=(9.6, 8.4), dpi=150, sharex=True,
            gridspec_kw={"height_ratios": [3.0, 2.0]},
            constrained_layout=True,
        )
        payload = {"pixel_scale": float(pixel_scale), "band_names": np.asarray(band_names, dtype=object)}
        frac_vals = []

        for c in range(C):
            (
                r,
                m_gt, s_gt, n_gt,
                m_b, s_b, n_b,
                med_gt, q16_gt, q84_gt,
                med_b, q16_b, q84_b,
                f, f_lo, f_hi, n_f,
            ) = legacy_cached_call(numerical_cache, _stacked_radial_profiles_and_frac_brightest_center,
                gt[:, c], best[:, c],
                pixel_scale=float(pixel_scale),
                r_max_plot=r_max_plot,
                min_frac_support=min_frac_support,
                cache_centers=True,
                max_cache=2048,
                eps_frac=float(eps_frac),
                frac_curve_stat=frac_curve_stat,
                profile_curve_stats=profile_curve_stats,
            )
            x = r
            payload.update({
                f"r_{band_names[c]}": r,
                f"mean_gt_{band_names[c]}": m_gt,
                f"mean_best_{band_names[c]}": m_b,
                f"frac_{band_names[c]}": f,
                f"frac_lo_{band_names[c]}": f_lo,
                f"frac_hi_{band_names[c]}": f_hi,
                f"n_frac_{band_names[c]}": n_f,
            })
            if med_gt is not None:
                payload.update({
                    f"median_gt_{band_names[c]}": med_gt,
                    f"median_best_{band_names[c]}": med_b,
                    f"q16_gt_{band_names[c]}": q16_gt,
                    f"q84_gt_{band_names[c]}": q84_gt,
                    f"q16_best_{band_names[c]}": q16_b,
                    f"q84_best_{band_names[c]}": q84_b,
                })

            if str(profile_curve_stats).lower() == "mean":
                y_gt, y_b = m_gt, m_b
            else:
                y_gt = med_gt if med_gt is not None else m_gt
                y_b = med_b if med_b is not None else m_b

            def _mask(x_, y_):
                mm = np.isfinite(x_) & np.isfinite(y_)
                if logx:
                    mm &= (x_ > 0)
                if logy:
                    mm &= (y_ > 0)
                return mm

            mg = _mask(x, y_gt)
            mb = _mask(x, y_b)
            line, = ax0.plot(x[mg], y_gt[mg], ls="-", lw=2.0, label=f"GT {band_names[c]}")
            color = line.get_color()
            ax0.plot(x[mb], y_b[mb], ls="--", lw=1.9, color=color, label=f"Best {band_names[c]}")

            mf = np.isfinite(x) & np.isfinite(f)
            if logx:
                mf &= (x > 0)
            if mf.any():
                ax1.plot(x[mf], f[mf], ls="-", marker="o", ms=2.3, lw=1.5, color=color, label=f"frac {band_names[c]}")
                frac_vals.append(f[mf])

        if out_path_npz is not None:
            np.savez_compressed(out_path_npz, **payload)

        if logx:
            ax0.set_xscale("log")
            ax1.set_xscale("log")
        if logy:
            ax0.set_yscale("log")
        if xlim is not None:
            ax1.set_xlim(float(xlim[0]), float(xlim[1]))

        ax0.set_title(title)
        ax0.set_ylabel(ylabel)
        ax0.grid(True, linestyle=":", alpha=0.4)
        ax0.legend(loc="best", fontsize=8, ncol=2)

        ax1.axhline(0.0, color="k", linestyle="--", lw=1.2, label="no bias")
        if frac_vals:
            vals = np.concatenate(frac_vals)
            if frac_ylim is None:
                ymax = float(np.nanmax(np.abs(vals))) if vals.size else 0.0
                ymax = float(np.clip(ymax, 0.05, 1.0))
                pad = max(0.02, 0.10 * ymax)
                ax1.set_ylim(-(ymax + pad), +(ymax + pad))
            else:
                ax1.set_ylim(float(frac_ylim[0]), float(frac_ylim[1]))
        ax1.set_xlabel(xlabel)
        ax1.set_ylabel(r"(best − GT) / GT")
        ax1.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="best", fontsize=8, ncol=2)

        if set_log_ticks and (logx or logy):
            _set_log_ticks_like_paper(ax0)

        fig.savefig(out_path_png)
        plt.close(fig)
        return str(out_path_png)

    def _count_components_and_best_cluster(adj_rr, best_r):
        # adj_rr: numpy bool [R,R], undirected; best_r: int
        R_ = adj_rr.shape[0]
        seen = np.zeros(R_, dtype=bool)

        # components count
        comps = 0
        comp_id = -np.ones(R_, dtype=int)

        for s in range(R_):
            if seen[s]:
                continue
            comps += 1
            stack = [s]
            seen[s] = True
            comp_id[s] = comps - 1
            while stack:
                u = stack.pop()
                nbrs = np.where(adj_rr[u])[0]
                for v in nbrs:
                    if not seen[v]:
                        seen[v] = True
                        comp_id[v] = comps - 1
                        stack.append(v)

        best_comp = comp_id[int(best_r)]
        best_cluster_size = int((comp_id == best_comp).sum())
        best_cluster_other = best_cluster_size - 1  # exclude best itself
        return comps, best_cluster_other

    # ---------- main ----------
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frac_curve_stat = str(frac_curve_stat).strip().lower()
    if frac_curve_stat not in ("mean", "median"):
        raise ValueError("frac_curve_stat must be 'mean' or 'median'")

    profile_curve_stats = str(profile_curve_stats).strip().lower()
    if profile_curve_stats not in ("mean", "median", "both"):
        raise ValueError("profile_curve_stats must be 'mean', 'median', or 'both'")

    R, B = full_y_samples.shape[:2]
    y_n_eval = apply_eval_mask(y_n, eval_mask)
    device = y_n.device
    batch_idx = torch.arange(B, device=device)
    sample_ids = list(range(B)) if sample_ids is None else list(sample_ids)

    er_center_yx = None
    er_center_policy = "auto_center"
    if einstein_radius_center_yx is not None:
        er_center_yx = torch.as_tensor(
            einstein_radius_center_yx,
            device=device,
            dtype=torch.float32,
        )
        if er_center_yx.ndim == 1 and int(er_center_yx.numel()) == 2:
            er_center_yx = er_center_yx.reshape(1, 2)
        if er_center_yx.ndim != 2 or int(er_center_yx.shape[1]) != 2:
            raise ValueError(
                "einstein_radius_center_yx must have shape [2] or [B,2]"
            )
        if int(er_center_yx.shape[0]) == 1 and B > 1:
            er_center_yx = er_center_yx.expand(B, 2)
        if int(er_center_yx.shape[0]) != B:
            raise ValueError(
                "einstein_radius_center_yx batch size %d does not match B=%d"
                % (int(er_center_yx.shape[0]), B)
            )
        if torch.any(~torch.isfinite(er_center_yx)):
            raise ValueError("einstein_radius_center_yx contains non-finite values")
        er_center_yx = er_center_yx.contiguous()
        er_center_policy = "fixed_pre_injection_host_center"

    def _einstein_radius_primary(kappa_bhw):
        center = None
        if er_center_yx is not None:
            center = er_center_yx.to(
                device=kappa_bhw.device,
                dtype=kappa_bhw.dtype,
            )
        return _cached_tensor(einstein_radius_hard,
            kappa_bhw,
            float(pixel_scale_kappa),
            center_yx=center,
        )

    if sigma is None:
        raise ValueError("sigma is required (chi2 computation and/or best-run selection needs it).")

    # χ² for all runs.  ν_image is the exact number of valid image-plane
    # likelihood elements, including finite/positive-noise and optional-mask
    # rules.  It is a goodness-of-fit reference count, not a latent-parameter-
    # subtracted formal model degree of freedom.
    chi2_all, nvalid_all, chi2_per_valid_all = _chi2_all_runs(
        full_y_samples,
        y_n,
        sigma,
        eval_mask,
    )
    nvalid_flat = nvalid_all.reshape(-1)
    dof_uniform = bool(torch.all(nvalid_flat == nvalid_flat[0]).item()) if nvalid_flat.numel() else False
    dof = int(nvalid_flat[0].item()) if dof_uniform and nvalid_flat.numel() else None

    # PSNR matrix (optional)
    metric_used_psnr = None
    psnr_bR = None
    try:
        metric_used_psnr, psnr_bR = _pick_metric_psnr(results)  # [B,R]
    except Exception:
        metric_used_psnr, psnr_bR = None, None

    # best run selection
    sel = str(best_run_selection).strip().lower()
    if sel not in ("psnr", "chi2"):
        raise ValueError("best_run_selection must be 'psnr' or 'chi2'")

    if sel == "chi2":
        best_run_idx = torch.argmin(chi2_all, dim=0)  # [B]
        metric_used = "chi2"
        if psnr_bR is not None:
            best_psnr = psnr_bR.gather(1, best_run_idx[:, None]).squeeze(1)
        else:
            best_psnr = torch.full((B,), float("nan"), device=device)
    else:
        if psnr_bR is None:
            raise ValueError(
                "best_run_selection='psnr' but PSNR is missing under "
                "results['source'/'convergence']['psnr']['sample']."
            )
        best_run_idx = torch.argmax(psnr_bR, dim=1)  # [B]
        best_psnr = psnr_bR.gather(1, best_run_idx[:, None]).squeeze(1)
        metric_used = metric_used_psnr

    # χ² for selected best run
    chi2_best_full = chi2_all[best_run_idx.to(device), batch_idx]       # [B]
    nvalid_best_full = nvalid_all[best_run_idx.to(device), batch_idx]     # [B]
    chi2_per_valid_best_full = chi2_per_valid_all[best_run_idx.to(device), batch_idx]
    chi2_minus_nvalid_best_full = chi2_best_full - nvalid_best_full.to(chi2_best_full.dtype)
    # Retain the historical output key for downstream readers, but compute it
    # from the exact per-sample ν_image rather than C*H*W.
    red_chi2_best_full = chi2_per_valid_best_full

    # ------------------------------------------------------------------
    # global GT filtering (optional): keep_mask is used for all kept-only stats/plots.
    # ------------------------------------------------------------------
    keep_mask = torch.ones(B, dtype=torch.bool, device=device)
    er_gt_full = None
    er_rec_full = None
    hlr_gt_full_for_gtfilter = None
    gt_filter_report_path = None

    gt_mode_req = str(global_filter_mode).strip().lower()
    if gt_mode_req not in ("none", "er", "hlr", "er+hlr"):
        raise ValueError("global_filter_mode must be one of: 'none', 'er', 'hlr', 'er+hlr'.")

    use_gt_er = gt_mode_req in ("er", "er+hlr")
    use_gt_hlr = gt_mode_req in ("hlr", "er+hlr")
    discard_requested = gt_mode_req != "none"
    discard_applied = discard_requested
    discard_skip_reason = None

    bad_er = torch.zeros(B, dtype=torch.bool, device=device)
    if use_gt_er:
        if (gt_kappa is None) or (pixel_scale_kappa is None):
            raise ValueError("global_filter_mode requires GT ER but gt_kappa or pixel_scale_kappa is missing.")
        kappa_gt = _strip_to_bhw(gt_kappa.to(device))
        er_gt_full = _einstein_radius_primary(kappa_gt)
        bad_er = ~torch.isfinite(er_gt_full)
        thr_er = float(discard_gt_er_below_arcsec)
        if thr_er > 0.0:
            bad_er = bad_er | (er_gt_full < thr_er)
        keep_mask = keep_mask & (~bad_er)

    bad_hlr = torch.zeros(B, dtype=torch.bool, device=device)
    if use_gt_hlr:
        if (gt_source is None) or (pixel_scale_source is None):
            raise ValueError("global_filter_mode requires GT HLR but gt_source or pixel_scale_source is missing.")
        src_gt_for_filter = _strip_to_bhw(gt_source.to(device))
        hlr_gt_full_for_gtfilter = _cached_hlr(
            src_gt_for_filter, float(pixel_scale_source), eps=float(eps)
        )
        bad_hlr = ~torch.isfinite(hlr_gt_full_for_gtfilter)
        thr_hlr = float(discard_gt_hlr_below_arcsec)
        if thr_hlr > 0.0:
            bad_hlr = bad_hlr | (hlr_gt_full_for_gtfilter < thr_hlr)
        keep_mask = keep_mask & (~bad_hlr)

    if gt_mode_req != "none":
        gt_filter_report_path = out_dir / "global_gt_filter_report.txt"
        with open(gt_filter_report_path, "w") as f:
            f.write(f"# global_filter_mode = {gt_mode_req}\n")
            f.write(f"# thr_er = {float(discard_gt_er_below_arcsec)} (applied only if >0 and ER in mode)\n")
            f.write(f"# thr_hlr = {float(discard_gt_hlr_below_arcsec)} (applied only if >0 and HLR in mode)\n")
            f.write(f"# total_B = {B}\n")
            f.write(f"# kept = {int(keep_mask.sum().item())}\n")
            f.write(f"# discarded_any = {int((~keep_mask).sum().item())}\n")
            if use_gt_er:
                f.write(f"# discarded_by_er = {int(bad_er.sum().item())}\n")
            if use_gt_hlr:
                f.write(f"# discarded_by_hlr = {int(bad_hlr.sum().item())}\n")
            f.write("\n")

        rows = []
        for b in range(B):
            rows.append((
                int(sample_ids[b]),
                int(b),
                int(best_run_idx[b].item()),
                int(keep_mask[b].item()),
                float(er_gt_full[b].item()) if (er_gt_full is not None and torch.isfinite(er_gt_full[b])) else float("nan"),
                float(hlr_gt_full_for_gtfilter[b].item()) if (hlr_gt_full_for_gtfilter is not None and torch.isfinite(hlr_gt_full_for_gtfilter[b])) else float("nan"),
                int(bad_er[b].item()) if use_gt_er else -1,
                int(bad_hlr[b].item()) if use_gt_hlr else -1,
            ))
        _write_ascii_table(
            headers=["sample", "batch", "best_run", "keep", "thetaE_gt_arcsec", "r_half_gt_arcsec", "bad_er", "bad_hlr"],
            rows=rows,
            out_path=gt_filter_report_path,
            fmts=["d", "d", "d", "d", ".6g", ".6g", "d", "d"],
            mode="a",
        )

    kept_idx = torch.nonzero(keep_mask, as_tuple=False).reshape(-1)
    B_kept = int(kept_idx.numel())
    sample_ids_kept = [sample_ids[int(b)] for b in kept_idx.detach().cpu().tolist()]

    y_hat_best = apply_eval_mask(full_y_samples[best_run_idx.to(device), batch_idx], eval_mask)              # [B,C,H,W]
    y_hat_best_kept = y_hat_best[keep_mask]                                      # [B_kept,C,H,W]

    chi2_best = chi2_best_full[keep_mask]
    nvalid_best = nvalid_best_full[keep_mask]
    chi2_minus_nvalid_best = chi2_minus_nvalid_best_full[keep_mask]
    red_chi2_best = red_chi2_best_full[keep_mask]

    # χ² table (kept only)
    chi2_table_path = out_dir / "chi2_best_table.txt"
    chi2_rows = [
        (int(sample_ids[int(b)]),
         int(best_run_idx[int(b)].item()),
         float(chi2_best_full[int(b)].item()),
         int(nvalid_best_full[int(b)].item()),
         float(chi2_minus_nvalid_best_full[int(b)].item()),
         abs(float(chi2_minus_nvalid_best_full[int(b)].item())),
         float(red_chi2_best_full[int(b)].item()))
        for b in kept_idx.detach().cpu().tolist()
    ]
    _write_ascii_table(
        headers=["sample", "best_run", "chi2", "nu", "chi2_minus_nu", "abs_chi2_minus_nu", "chi2_over_nu"],
        rows=chi2_rows,
        out_path=chi2_table_path,
        fmts=["d", "d", ".6g", "d", ".6g", ".6g", ".6g"],
    )

    # χ² hist (kept only)
    chi2_hist_path = out_dir / "chi2_hist_best.png"
    chi2_hist_saved = None
    kept_nvalid_uniform = bool(
        nvalid_best.numel() > 0 and torch.all(nvalid_best == nvalid_best[0]).item()
    )
    if B_kept > 0 and kept_nvalid_uniform:
        nu_hist = int(nvalid_best[0].item())
        chi2_hist_saved = _plot_chi2_hist_with_pdf(
            np.array([float(v) for v in chi2_best.detach().cpu()]),
            nu_hist,
            chi2_hist_path,
            label=f"best run per sample (kept only), selector={sel}",
            bins=bins,
            xmin=nu_hist - 500,
            xmax=1.5 * nu_hist,
            assume_reduced=False,
        )

    chi2_m, chi2_s = _safe_mean_std(chi2_best)
    rchi2_m, rchi2_s = _safe_mean_std(red_chi2_best)

    summary = {
        "best_run_selection": sel,
        "metric_used": metric_used,
        "metric_used_psnr": metric_used_psnr,
        "dof": None if dof is None else int(dof),
        "dof_definition": "nu = valid image-plane likelihood elements; no latent-parameter subtraction",
        "dof_uniform_across_samples": bool(dof_uniform),
        "B_total": int(B),
        "B_kept": int(B_kept),
        "B_discarded": int(B - B_kept),
        "chi2_best_mean_kept": chi2_m,
        "chi2_best_std_kept": chi2_s,
        "chi2_over_nu_best_mean_kept": rchi2_m,
        "chi2_over_nu_best_std_kept": rchi2_s,
        "red_chi2_best_mean_kept": rchi2_m,
        "red_chi2_best_std_kept": rchi2_s,
        "frac_curve_stat": frac_curve_stat,
        "einstein_radius_center_policy": er_center_policy,
    }

    # ----- ER: GT vs best (optional) (kept only) -----
    er_result = None
    if full_kappa_samples is not None and gt_kappa is not None:
        if pixel_scale_kappa is None:
            raise ValueError("Provide pixel_scale_kappa when computing ER.")

        kappa_runs = _strip_to_bhw(full_kappa_samples.to(device))  # [R,B,H,W]
        kappa_gt = _strip_to_bhw(gt_kappa.to(device))              # [B,H,W]
        kappa_best_map = kappa_runs[best_run_idx.to(device), batch_idx]  # [B,H,W]
        if er_gt_full is None or er_rec_full is None:
            er_gt_full = _einstein_radius_primary(kappa_gt)
            er_rec_full = _einstein_radius_primary(kappa_best_map)

        er_gt_auto_full = None
        er_rec_auto_full = None
        if er_center_yx is not None:
            er_gt_auto_full = einstein_radius_hard(
                kappa_gt,
                float(pixel_scale_kappa),
            )
            er_rec_auto_full = einstein_radius_hard(
                kappa_best_map,
                float(pixel_scale_kappa),
            )

        er_gt = er_gt_full[keep_mask]
        er_best = er_rec_full[keep_mask]

        er_table_path = out_dir / "er_gt_best_table.txt"
        if er_center_yx is None:
            er_rows = [
                (int(sample_ids[int(b)]),
                 int(best_run_idx[int(b)].item()),
                 float(er_gt_full[int(b)].item()) if torch.isfinite(er_gt_full[int(b)]) else float("nan"),
                 float(er_rec_full[int(b)].item()) if torch.isfinite(er_rec_full[int(b)]) else float("nan"))
                for b in kept_idx.detach().cpu().tolist()
            ]
            _write_ascii_table(
                headers=["sample", "best_run", "thetaE_gt_arcsec", "thetaE_rec_arcsec"],
                rows=er_rows,
                out_path=er_table_path,
                fmts=["d", "d", ".6g", ".6g"],
            )
        else:
            er_rows = [
                (
                    int(sample_ids[int(b)]),
                    int(best_run_idx[int(b)].item()),
                    float(er_center_yx[int(b), 0].item()),
                    float(er_center_yx[int(b), 1].item()),
                    float(er_gt_full[int(b)].item()) if torch.isfinite(er_gt_full[int(b)]) else float("nan"),
                    float(er_rec_full[int(b)].item()) if torch.isfinite(er_rec_full[int(b)]) else float("nan"),
                    float(er_gt_auto_full[int(b)].item()) if torch.isfinite(er_gt_auto_full[int(b)]) else float("nan"),
                    float(er_rec_auto_full[int(b)].item()) if torch.isfinite(er_rec_auto_full[int(b)]) else float("nan"),
                )
                for b in kept_idx.detach().cpu().tolist()
            ]
            _write_ascii_table(
                headers=[
                    "sample",
                    "best_run",
                    "host_center_y_kappa",
                    "host_center_x_kappa",
                    "thetaE_gt_fixed_host_center_arcsec",
                    "thetaE_rec_fixed_host_center_arcsec",
                    "thetaE_gt_auto_center_arcsec",
                    "thetaE_rec_auto_center_arcsec",
                ],
                rows=er_rows,
                out_path=er_table_path,
                fmts=["d", "d", ".6g", ".6g", ".6g", ".6g", ".6g", ".6g"],
            )

        er_combo_path = out_dir / "er_gt_vs_best_hexbin_and_fractional.png"
        er_plot_saved = None
        if B_kept > 0:
            er_plot_saved = _plot_gt_vs_best_hexbin_and_fractional(
                er_gt.detach().cpu().numpy(),
                er_best.detach().cpu().numpy(),
                er_combo_path,
                xlabel_hex=(
                    r"$\theta_{E,\mathrm{GT}}$ [arcsec]"
                    if er_center_yx is None
                    else r"$\theta_{E,\mathrm{GT}}$ [arcsec, fixed host centre]"
                ),
                ylabel_hex=(
                    r"$\theta_{E,\mathrm{rec}}$ [arcsec]"
                    if er_center_yx is None
                    else r"$\theta_{E,\mathrm{rec}}$ [arcsec, fixed host centre]"
                ),
                title_hex=(
                    title
                    or (
                        "Einstein radius: reconstruction vs ground truth"
                        if er_center_yx is None
                        else "Einstein radius at fixed pre-injection host centre"
                    )
                ),
                title_frac="Einstein radius fractional error",
                gridsize=40,
                n_bins=int(bins) if isinstance(bins, int) else 20,
                frac_curve_stat=frac_curve_stat,
            )

        er_m_gt, er_s_gt = _safe_mean_std(er_gt)
        er_m_rec, er_s_rec = _safe_mean_std(er_best)

        er_result = {
            "combined_plot": er_plot_saved,
            "table_path": str(er_table_path),
            "center_policy": er_center_policy,
            "gt_full": er_gt_full.detach().cpu().tolist(),
            "best_full": er_rec_full.detach().cpu().tolist(),
            "stats_kept": {
                "gt_mean": er_m_gt,
                "gt_std": er_s_gt,
                "rec_mean": er_m_rec,
                "rec_std": er_s_rec,
            },
        }

        if substructure_einstein_radius_metadata is not None:
            metadata = dict(substructure_einstein_radius_metadata)
            required_keys = (
                "einstein_radius_primary_center_policy",
                "host_center_yx_kappa",
                "host_einstein_radius_fixed_host_center_arcsec",
                "injected_einstein_radius_fixed_host_center_arcsec",
                "delta_einstein_radius_fixed_host_center_arcsec",
                "fractional_delta_einstein_radius_fixed_host_center",
                "host_einstein_radius_auto_center_arcsec",
                "injected_einstein_radius_auto_center_arcsec",
            )
            missing = [key for key in required_keys if key not in metadata]
            if missing:
                raise ValueError(
                    "substructure_einstein_radius_metadata is missing fields: %s"
                    % missing
                )
            if str(metadata["einstein_radius_primary_center_policy"]) != er_center_policy:
                raise ValueError(
                    "Substructure Einstein-radius center policy %r does not match evaluation policy %r"
                    % (
                        metadata["einstein_radius_primary_center_policy"],
                        er_center_policy,
                    )
                )
            for key in required_keys[1:]:
                if len(metadata[key]) != B:
                    raise ValueError(
                        "Substructure Einstein-radius field %s has length %d, expected %d"
                        % (key, len(metadata[key]), B)
                    )
            injected_fixed = torch.as_tensor(
                metadata["injected_einstein_radius_fixed_host_center_arcsec"],
                device=device,
                dtype=er_gt_full.dtype,
            )
            if not torch.allclose(
                er_gt_full,
                injected_fixed,
                rtol=1.0e-5,
                atol=1.0e-6,
                equal_nan=True,
            ):
                raise ValueError(
                    "Injected Einstein-radius metadata does not match the materialized GT convergence"
                )
            substructure_er_table = out_dir / "substructure_einstein_radius_table.txt"
            rows = []
            for b in kept_idx.detach().cpu().tolist():
                fractional = metadata[
                    "fractional_delta_einstein_radius_fixed_host_center"
                ][int(b)]
                rows.append(
                    (
                        int(sample_ids[int(b)]),
                        int(best_run_idx[int(b)].item()),
                        float(metadata["host_einstein_radius_fixed_host_center_arcsec"][int(b)]),
                        float(metadata["injected_einstein_radius_fixed_host_center_arcsec"][int(b)]),
                        float(er_rec_full[int(b)].item()),
                        float(metadata["delta_einstein_radius_fixed_host_center_arcsec"][int(b)]),
                        float("nan") if fractional is None else float(fractional),
                        float(metadata["host_einstein_radius_auto_center_arcsec"][int(b)]),
                        float(metadata["injected_einstein_radius_auto_center_arcsec"][int(b)]),
                        float(er_rec_auto_full[int(b)].item()),
                    )
                )
            _write_ascii_table(
                headers=[
                    "sample",
                    "best_run",
                    "thetaE_host_fixed_arcsec",
                    "thetaE_injected_fixed_arcsec",
                    "thetaE_rec_fixed_arcsec",
                    "delta_thetaE_injected_minus_host_fixed_arcsec",
                    "fractional_delta_thetaE_fixed",
                    "thetaE_host_auto_arcsec",
                    "thetaE_injected_auto_arcsec",
                    "thetaE_rec_auto_arcsec",
                ],
                rows=rows,
                out_path=substructure_er_table,
                fmts=["d", "d", ".6g", ".6g", ".6g", ".6g", ".6g", ".6g", ".6g", ".6g"],
            )
            er_result["substructure_table_path"] = str(substructure_er_table)

    # ----- HLR: GT vs best (optional) -----
    hlr_result = None
    keep_mask_hlr = None  # keep for SSIM mask option
    if full_source_samples is not None and gt_source is not None:
        if pixel_scale_source is None:
            raise ValueError("Provide pixel_scale_source when computing HLR.")

        src_runs = _strip_to_bhw(full_source_samples.to(device))  # [R,B,H,W]
        src_gt = _strip_to_bhw(gt_source.to(device))              # [B,H,W]
        src_best_map = src_runs[best_run_idx.to(device), batch_idx]  # [B,H,W]

        hlr_gt_full = _cached_hlr(src_gt, float(pixel_scale_source), eps=float(eps))
        hlr_rec_full = _cached_hlr(src_best_map, float(pixel_scale_source), eps=float(eps))

        denom_hlr = torch.clamp(hlr_gt_full.abs(), min=float(eps))
        abs_frac_err_hlr = (hlr_rec_full - hlr_gt_full).abs() / denom_hlr  # [B]

        n_gal_rec = None
        n_gal_gt = None
        try:
            _, n_gal_rec = hlr_if_single_galaxy(src_best_map, float(pixel_scale_source))
            try:
                _, n_gal_gt = hlr_if_single_galaxy(src_gt, float(pixel_scale_source))
            except Exception:
                n_gal_gt = None
        except Exception as exc:
            # Component-count filtering is diagnostic-only and depends on the
            # optional astrodendro package.  Do not let it break multiband or
            # headless evaluation; fall back to no multigalaxy mismatch.
            n_gal_rec = torch.zeros((B,), dtype=torch.long, device=device)
            n_gal_gt = None

        if n_gal_gt is not None:
            multigal_mismatch = (n_gal_rec >= 2) & (n_gal_rec != n_gal_gt)
        else:
            multigal_mismatch = (n_gal_rec >= 2)

        both_mode = (full_kappa_samples is not None) and (gt_kappa is not None)
        er_available = both_mode and (pixel_scale_kappa is not None)

        abs_frac_err_er = torch.full((B,), float("nan"), device=device, dtype=torch.float32)
        if er_available:
            if er_gt_full is None or er_rec_full is None:
                kappa_runs = _strip_to_bhw(full_kappa_samples.to(device))  # [R,B,H,W]
                kappa_gt = _strip_to_bhw(gt_kappa.to(device))              # [B,H,W]
                kappa_best_map = kappa_runs[best_run_idx.to(device), batch_idx]
                er_gt_full = _einstein_radius_primary(kappa_gt)
                er_rec_full = _einstein_radius_primary(kappa_best_map)

            denom = torch.clamp(er_gt_full.abs(), min=float(eps))
            abs_frac_err_er = (er_rec_full - er_gt_full).abs() / denom

        mode_req = str(hlr_filter_mode).strip().lower()
        if mode_req not in ("all", "er_only", "multigal", "none", "er+hlr", "hlr+multigal"):
            raise ValueError(
                "hlr_filter_mode must be one of: 'all', 'er_only', 'multigal', 'none', 'er+hlr', 'hlr+multigal'."
            )

        mode_eff = mode_req
        hlr_filter_note = None
        filter_mask_hlr = torch.zeros((B,), dtype=torch.bool, device=device)

        # fallback: if "all" requested but ER not available -> "hlr+multigal"
        if mode_req == "all" and not er_available:
            mode_eff = "hlr+multigal"
            hlr_filter_note = (
                "hlr_filter_mode='all' requested but ER is not available; "
                "fell back to 'hlr+multigal' (multigal_mismatch & HLR_bad)."
            )

        if mode_eff == "none":
            filter_mask_hlr = torch.zeros((B,), dtype=torch.bool, device=device)

        elif mode_eff == "multigal":
            filter_mask_hlr = multigal_mismatch

        elif mode_eff == "hlr+multigal":
            hlr_bad = torch.isfinite(abs_frac_err_hlr) & (abs_frac_err_hlr > float(hlr_abs_frac_hlr_thr))
            filter_mask_hlr = multigal_mismatch & hlr_bad

        elif mode_eff == "er_only":
            if not er_available:
                hlr_filter_note = (
                    "hlr_filter_mode='er_only' but ER is not available "
                    "(need full_kappa_samples, gt_kappa, pixel_scale_kappa)."
                )
            else:
                er_bad = torch.isfinite(abs_frac_err_er) & (abs_frac_err_er > float(hlr_abs_frac_er_thr))
                filter_mask_hlr = er_bad

        elif mode_eff == "all":
            # ER available here
            er_bad = torch.isfinite(abs_frac_err_er) & (abs_frac_err_er > float(hlr_abs_frac_er_thr))
            hlr_bad = torch.isfinite(abs_frac_err_hlr) & (abs_frac_err_hlr > float(hlr_abs_frac_hlr_thr))
            filter_mask_hlr = multigal_mismatch & er_bad & hlr_bad

        elif mode_eff == "er+hlr":
            if not er_available:
                hlr_filter_note = (
                    "hlr_filter_mode='er+hlr' but ER is not available "
                    "(need full_kappa_samples, gt_kappa, pixel_scale_kappa)."
                )
            else:
                er_bad = torch.isfinite(abs_frac_err_er) & (abs_frac_err_er > float(hlr_abs_frac_er_thr))
                hlr_bad = torch.isfinite(abs_frac_err_hlr) & (abs_frac_err_hlr > float(hlr_abs_frac_hlr_thr))
                filter_mask_hlr = er_bad & hlr_bad

        keep_mask_hlr = (
            keep_mask
            & torch.isfinite(hlr_gt_full)
            & torch.isfinite(hlr_rec_full)
            & (~filter_mask_hlr)
        )
        kept_idx_hlr = torch.nonzero(keep_mask_hlr, as_tuple=False).reshape(-1)
        B_hlr_kept = int(kept_idx_hlr.numel())

        hlr_discard_report_path = out_dir / "hlr_discard_report.txt"
        with open(hlr_discard_report_path, "w") as f:
            f.write("# keep_er: after ER-threshold discard (if enabled)\n")
            f.write("# keep_hlr: keep_er & finite(HLR gt/rec) & not filtered_by_hlr_rule\n")
            f.write(f"# hlr_filter_mode_requested = {mode_req}\n")
            f.write(f"# hlr_filter_mode_effective  = {mode_eff}\n")
            f.write(f"# hlr_abs_frac_er_thr = {float(hlr_abs_frac_er_thr)}\n")
            f.write(f"# hlr_abs_frac_hlr_thr = {float(hlr_abs_frac_hlr_thr)}\n")
            f.write(f"# ER available for filtering = {bool(er_available)}\n")
            f.write(f"# n_gal_gt available = {bool(n_gal_gt is not None)}\n")
            f.write("# multigal_mismatch := (n_gal_rec>=2) & (n_gal_rec!=n_gal_gt) if n_gal_gt is available else (n_gal_rec>=2)\n")
            if hlr_filter_note is not None:
                f.write(f"# NOTE: {hlr_filter_note}\n")
            f.write("\n")

        rows = []
        for b in range(B):
            er_gt_b = float(er_gt_full[b].item()) if (er_gt_full is not None and torch.isfinite(er_gt_full[b])) else float("nan")
            er_rc_b = float(er_rec_full[b].item()) if (er_rec_full is not None and torch.isfinite(er_rec_full[b])) else float("nan")
            afe_er_b = float(abs_frac_err_er[b].item()) if torch.isfinite(abs_frac_err_er[b]) else float("nan")
            afe_hlr_b = float(abs_frac_err_hlr[b].item()) if torch.isfinite(abs_frac_err_hlr[b]) else float("nan")
            n_gt_b = int(n_gal_gt[b].item()) if (n_gal_gt is not None) else -1
            mm_b = int(multigal_mismatch[b].item())
            rows.append((
                int(keep_mask[b].item()),
                int(keep_mask_hlr[b].item()),
                int(filter_mask_hlr[b].item()),
                int(sample_ids[b]),
                int(b),
                int(best_run_idx[b].item()),
                int(n_gal_rec[b].item()),
                int(n_gt_b),
                int(mm_b),
                er_gt_b,
                er_rc_b,
                afe_er_b,
                float(hlr_gt_full[b].item()) if torch.isfinite(hlr_gt_full[b]) else float("nan"),
                float(hlr_rec_full[b].item()) if torch.isfinite(hlr_rec_full[b]) else float("nan"),
                afe_hlr_b,
            ))

        _write_ascii_table(
            headers=[
                "keep_er", "keep_hlr", "filtered",
                "sample", "batch", "best_run",
                "n_gal_rec", "n_gal_gt", "multigal_mismatch",
                "thetaE_gt", "thetaE_rec", "abs_frac_err_ER",
                "r_half_gt", "r_half_rec", "abs_frac_err_HLR",
            ],
            rows=rows,
            out_path=hlr_discard_report_path,
            fmts=["d", "d", "d", "d", "d", "d", "d", "d", "d", ".6g", ".6g", ".6g", ".6g", ".6g", ".6g"],
            mode="a",
        )

        hlr_filtered_list_path = out_dir / "hlr_filtered.txt"
        filt_idx = torch.nonzero(keep_mask & filter_mask_hlr, as_tuple=False).reshape(-1)
        rows = []
        for b in filt_idx.detach().cpu().tolist():
            n_gt_b = int(n_gal_gt[b].item()) if (n_gal_gt is not None) else -1
            rows.append((
                int(sample_ids[b]),
                int(b),
                int(best_run_idx[b].item()),
                int(n_gal_rec[b].item()),
                int(n_gt_b),
                int(multigal_mismatch[b].item()),
                float(er_gt_full[b].item()) if (er_gt_full is not None and torch.isfinite(er_gt_full[b])) else float("nan"),
                float(er_rec_full[b].item()) if (er_rec_full is not None and torch.isfinite(er_rec_full[b])) else float("nan"),
                float(abs_frac_err_er[b].item()) if torch.isfinite(abs_frac_err_er[b]) else float("nan"),
                float(hlr_gt_full[b].item()) if torch.isfinite(hlr_gt_full[b]) else float("nan"),
                float(hlr_rec_full[b].item()) if torch.isfinite(hlr_rec_full[b]) else float("nan"),
                float(abs_frac_err_hlr[b].item()) if torch.isfinite(abs_frac_err_hlr[b]) else float("nan"),
            ))
        if len(rows) > 0:
            _write_ascii_table(
                headers=[
                    "sample", "batch", "best_run",
                    "n_gal_rec", "n_gal_gt", "multigal_mismatch",
                    "thetaE_gt", "thetaE_rec", "abs_frac_err_ER",
                    "r_half_gt", "r_half_rec", "abs_frac_err_HLR",
                ],
                rows=rows,
                out_path=hlr_filtered_list_path,
                fmts=["d", "d", "d", "d", "d", "d", ".6g", ".6g", ".6g", ".6g", ".6g", ".6g"],
            )
        else:
            with open(hlr_filtered_list_path, "w") as f:
                f.write("# No samples filtered by hlr_filter_mode among ER-kept.\n")

        hlr_gt = hlr_gt_full[keep_mask_hlr]
        hlr_best = hlr_rec_full[keep_mask_hlr]

        hlr_table_path = out_dir / "hlr_gt_best_table.txt"
        hlr_rows = [
            (int(sample_ids[int(b)]),
             int(best_run_idx[int(b)].item()),
             float(hlr_gt_full[int(b)].item()) if torch.isfinite(hlr_gt_full[int(b)]) else float("nan"),
             float(hlr_rec_full[int(b)].item()) if torch.isfinite(hlr_rec_full[int(b)]) else float("nan"),
             float(abs_frac_err_hlr[int(b)].item()) if torch.isfinite(abs_frac_err_hlr[int(b)]) else float("nan"))
            for b in kept_idx_hlr.detach().cpu().tolist()
        ]
        _write_ascii_table(
            headers=["sample", "best_run", "r_half_gt_arcsec", "r_half_rec_arcsec", "abs_frac_err_HLR"],
            rows=hlr_rows,
            out_path=hlr_table_path,
            fmts=["d", "d", ".6g", ".6g", ".6g"],
        )

        hlr_combo_path = out_dir / "hlr_gt_vs_best_hexbin_and_fractional.png"
        hlr_plot_saved = None
        if B_hlr_kept > 0:
            hlr_plot_saved = _plot_gt_vs_best_hexbin_and_fractional(
                hlr_gt.detach().cpu().numpy(),
                hlr_best.detach().cpu().numpy(),
                hlr_combo_path,
                xlabel_hex=r"$r_{\mathrm{half,GT}}$ [arcsec]",
                ylabel_hex=r"$r_{\mathrm{half,rec}}$ [arcsec]",
                title_hex=title or "Half-light radius: reconstruction vs ground truth",
                title_frac=f"Half-light radius fractional error ({B_hlr_kept}/{B} kept)",
                gridsize=40,
                n_bins=int(bins) if isinstance(bins, int) else 20,
                frac_curve_stat=frac_curve_stat,
            )

        hlr_m_gt, hlr_s_gt = _safe_mean_std(hlr_gt)
        hlr_m_rec, hlr_s_rec = _safe_mean_std(hlr_best)

        hlr_result = {
            "combined_plot": hlr_plot_saved,
            "table_path": str(hlr_table_path),
            "keep_mask": keep_mask_hlr.detach().cpu().tolist(),
            "filter_mask": filter_mask_hlr.detach().cpu().tolist(),
            "gt_full": hlr_gt_full.detach().cpu().tolist(),
            "best_full": hlr_rec_full.detach().cpu().tolist(),
            "abs_fractional_error_full": abs_frac_err_hlr.detach().cpu().tolist(),
            "hlr_discard_report_path": str(hlr_discard_report_path),
            "hlr_filtered_list_path": str(hlr_filtered_list_path),
            "stats_kept": {
                "gt_mean": hlr_m_gt,
                "gt_std": hlr_s_gt,
                "rec_mean": hlr_m_rec,
                "rec_std": hlr_s_rec,
            },
            "B_hlr_kept": int(B_hlr_kept),
            "B_hlr_filtered": int(filt_idx.numel()),
            "hlr_filter_mode_requested": mode_req,
            "hlr_filter_mode_effective": mode_eff,
            "hlr_filter_note": hlr_filter_note,
            "hlr_abs_frac_er_thr": float(hlr_abs_frac_er_thr),
            "hlr_abs_frac_hlr_thr": float(hlr_abs_frac_hlr_thr),
            "er_available_for_filtering": bool(er_available),
            "n_gal_gt_available": bool(n_gal_gt is not None),
        }


    # ----- Lens-light HLR: GT vs best (optional) -----
    lens_light_hlr_result = None
    if (full_lens_light_samples is not None) and (gt_lens_light is not None):
        if pixel_scale_lens_light is None:
            raise ValueError("Provide pixel_scale_lens_light when computing lens-light HLR.")

        light_runs = _strip_to_bhw(full_lens_light_samples.to(device))  # [R,B,H,W]
        light_gt_maps = _strip_to_bhw(gt_lens_light.to(device))         # [B,H,W]
        light_best_map = light_runs[best_run_idx.to(device), batch_idx] # [B,H,W]

        light_hlr_gt_full = _cached_hlr(
            light_gt_maps, float(pixel_scale_lens_light), eps=float(eps)
        )
        light_hlr_rec_full = _cached_hlr(
            light_best_map, float(pixel_scale_lens_light), eps=float(eps)
        )
        denom_light = torch.clamp(light_hlr_gt_full.abs(), min=float(eps))
        abs_frac_err_light_hlr = (light_hlr_rec_full - light_hlr_gt_full).abs() / denom_light

        keep_mask_light_hlr = keep_mask & torch.isfinite(light_hlr_gt_full) & torch.isfinite(light_hlr_rec_full)
        kept_idx_light_hlr = torch.nonzero(keep_mask_light_hlr, as_tuple=False).reshape(-1)
        B_light_hlr_kept = int(kept_idx_light_hlr.numel())

        light_hlr_table_path = out_dir / "lens_light_hlr_gt_best_table.txt"
        light_hlr_rows = [
            (int(sample_ids[int(b)]),
             int(best_run_idx[int(b)].item()),
             float(light_hlr_gt_full[int(b)].item()) if torch.isfinite(light_hlr_gt_full[int(b)]) else float("nan"),
             float(light_hlr_rec_full[int(b)].item()) if torch.isfinite(light_hlr_rec_full[int(b)]) else float("nan"),
             float(abs_frac_err_light_hlr[int(b)].item()) if torch.isfinite(abs_frac_err_light_hlr[int(b)]) else float("nan"))
            for b in kept_idx_light_hlr.detach().cpu().tolist()
        ]
        _write_ascii_table(
            headers=["sample", "best_run", "r_half_lens_light_gt_arcsec", "r_half_lens_light_rec_arcsec", "abs_frac_err_lens_light_HLR"],
            rows=light_hlr_rows,
            out_path=light_hlr_table_path,
            fmts=["d", "d", ".6g", ".6g", ".6g"],
        )

        light_hlr_gt = light_hlr_gt_full[keep_mask_light_hlr]
        light_hlr_best = light_hlr_rec_full[keep_mask_light_hlr]
        light_hlr_combo_path = out_dir / "lens_light_hlr_gt_vs_best_hexbin_and_fractional.png"
        light_hlr_plot_saved = None
        if B_light_hlr_kept > 0:
            light_hlr_plot_saved = _plot_gt_vs_best_hexbin_and_fractional(
                light_hlr_gt.detach().cpu().numpy(),
                light_hlr_best.detach().cpu().numpy(),
                light_hlr_combo_path,
                xlabel_hex=r"$r_{\mathrm{half,lens\ light,GT}}$ [arcsec]",
                ylabel_hex=r"$r_{\mathrm{half,lens\ light,rec}}$ [arcsec]",
                title_hex=title or "Lens-light half-light radius: reconstruction vs ground truth",
                title_frac=f"Lens-light half-light radius fractional error ({B_light_hlr_kept}/{B} kept)",
                gridsize=40,
                n_bins=int(bins) if isinstance(bins, int) else 20,
                frac_curve_stat=frac_curve_stat,
            )

        light_m_gt, light_s_gt = _safe_mean_std(light_hlr_gt)
        light_m_rec, light_s_rec = _safe_mean_std(light_hlr_best)
        lens_light_hlr_result = {
            "combined_plot": light_hlr_plot_saved,
            "table_path": str(light_hlr_table_path),
            "keep_mask": keep_mask_light_hlr.detach().cpu().tolist(),
            "gt_full": light_hlr_gt_full.detach().cpu().tolist(),
            "best_full": light_hlr_rec_full.detach().cpu().tolist(),
            "abs_fractional_error_full": abs_frac_err_light_hlr.detach().cpu().tolist(),
            "stats_kept": {
                "gt_mean": light_m_gt,
                "gt_std": light_s_gt,
                "rec_mean": light_m_rec,
                "rec_std": light_s_rec,
            },
            "B_hlr_kept": int(B_light_hlr_kept),
        }

    radial_plots = {}

    # ---- Convergence κ radial profile (GT vs best) ----
    if (full_kappa_samples is not None) and (gt_kappa is not None) and (pixel_scale_kappa is not None) and (B_kept > 0):
        kappa_runs = _strip_to_bhw(full_kappa_samples.to(device))  # [R,B,H,W]
        kappa_gt   = _strip_to_bhw(gt_kappa.to(device))            # [B,H,W]
        kappa_best = kappa_runs[best_run_idx.to(device), batch_idx]  # [B,H,W]

        kmask = keep_mask
        gt_np   = kappa_gt[kmask].detach().cpu().numpy()
        best_np = kappa_best[kmask].detach().cpu().numpy()
        radial_center_yx = (
            None
            if er_center_yx is None
            else er_center_yx[kmask].detach().cpu().numpy()
        )

        out_png = out_dir / "radprof_kappa_gt_vs_best.png"   # same name OK (now 2-panel)
        out_npz = out_dir / "radprof_kappa_gt_vs_best.npz"   # now also stores frac arrays

        H, W = gt_np.shape[-2], gt_np.shape[-1]
        xmax = fov_half_diagonal_arcsec(H, W, pixel_scale_kappa)

        xmin = float(pixel_scale_kappa) 
        xlim = (xmin, xmax)

        if thetaE_mode == "auto":
            thetaE_scale = _auto_thetaE_if_shared_gt_kappa(
                gt_kappa, pixel_scale_kappa=float(pixel_scale_kappa), R=R, B=B, device=device
            )
        else:
            try:
                thetaE_scale = float(thetaE_mode) if thetaE_mode is not None else None
            except Exception:
                thetaE_scale = None
        if thetaE_scale is not None and (not np.isfinite(thetaE_scale) or thetaE_scale <= 0.0):
            thetaE_scale = None

        xlabel_eff = r"$\theta/\theta_E$" if thetaE_scale is not None else r"lens-plane radius $\theta$ [arcsec]"

        radial_plots["kappa"] = _plot_radial_profiles_gt_vs_best_and_frac(
            gt_bhw=gt_np,
            best_bhw=best_np,
            pixel_scale=float(pixel_scale_kappa),
            out_path_png=out_png,
            out_path_npz=out_npz,
            title=(
                "Convergence radial profiles (GT vs best)"
                if radial_center_yx is None
                else "Convergence radial profiles at fixed pre-injection host centre"
            ),
            xlabel=xlabel_eff,
            ylabel=r"$\kappa$ (annuli mean)",
            sigma_level=1.0,
            logx=True,
            logy=True,
            r_max_plot=None,
            min_frac_support=None,
            centers_yx=radial_center_yx,
            cache_centers=True,
            max_cache=2048,
            eps=float(eps),
            eps_frac=1e-8,                 # adjust if you want
            set_log_ticks=True,
            frac_curve_stat=frac_curve_stat,
            profile_curve_stats=profile_curve_stats,
            frac_ylim=None,                # auto + clip
            xlim=xlim,
            x_scale=thetaE_scale,      # rescale the x axis in Einstein radius
        )

    # ---- Source radial profile (GT vs best) ----
    if (full_source_samples is not None) and (gt_source is not None) and (pixel_scale_source is not None) and (B_kept > 0):
        src_runs = _strip_to_rbchw(full_source_samples.to(device))  # [R,B,C,H,W]
        src_gt   = _strip_to_bchw(gt_source.to(device))             # [B,C,H,W]
        src_gt = _align_gt_channels_t(src_gt, src_runs.shape[2], "source")
        src_best = src_runs[best_run_idx.to(device), batch_idx]     # [B,C,H,W]

        smask = keep_mask_hlr if (keep_mask_hlr is not None) else keep_mask
        gt_np   = src_gt[smask].detach().cpu().numpy()
        best_np = src_best[smask].detach().cpu().numpy()

        out_png = out_dir / "radprof_source_gt_vs_best.png"
        out_npz = out_dir / "radprof_source_gt_vs_best.npz"

        H, W = gt_np.shape[-2], gt_np.shape[-1]
        xmax = fov_half_diagonal_arcsec(H, W, pixel_scale_source)
        xlim = (0.0, xmax)

        radial_plots["source"] = _plot_multiband_radial_profiles_gt_vs_best_and_frac(
            gt_bchw=gt_np,
            best_bchw=best_np,
            pixel_scale=float(pixel_scale_source),
            out_path_png=out_png,
            out_path_npz=out_npz,
            title="Source radial profiles per band (GT vs best)",
            xlabel=r"source-plane radius $|\beta|$ [arcsec]",
            ylabel="mean brightness (annuli)",
            logx=False,
            logy=False,
            r_max_plot=None,
            min_frac_support=None,
            eps=float(eps),
            eps_frac=1e-6,
            set_log_ticks=False,
            frac_curve_stat=frac_curve_stat,
            profile_curve_stats=profile_curve_stats,
            frac_ylim=None,
            xlim=xlim,
        )


    # ---- Lens-light radial profile (GT vs best) ----
    if (full_lens_light_samples is not None) and (gt_lens_light is not None) and (pixel_scale_lens_light is not None) and (B_kept > 0):
        light_runs = _strip_to_rbchw(full_lens_light_samples.to(device))  # [R,B,C,H,W]
        light_gt = _strip_to_bchw(gt_lens_light.to(device))               # [B,C,H,W]
        light_gt = _align_gt_channels_t(light_gt, light_runs.shape[2], "lens_light")
        light_best = light_runs[best_run_idx.to(device), batch_idx]       # [B,C,H,W]

        lmask = keep_mask
        gt_np = light_gt[lmask].detach().cpu().numpy()
        best_np = light_best[lmask].detach().cpu().numpy()

        out_png = out_dir / "radprof_lens_light_gt_vs_best.png"
        out_npz = out_dir / "radprof_lens_light_gt_vs_best.npz"

        H, W = gt_np.shape[-2], gt_np.shape[-1]
        xmax = fov_half_diagonal_arcsec(H, W, pixel_scale_lens_light)
        xlim = (0.0, xmax)

        radial_plots["lens_light"] = _plot_multiband_radial_profiles_gt_vs_best_and_frac(
            gt_bchw=gt_np,
            best_bchw=best_np,
            pixel_scale=float(pixel_scale_lens_light),
            out_path_png=out_png,
            out_path_npz=out_npz,
            title="Lens-light radial profiles per band (GT vs best)",
            xlabel=r"lens-light plane radius [arcsec]",
            ylabel="mean brightness (annuli)",
            logx=False,
            logy=False,
            r_max_plot=None,
            min_frac_support=None,
            eps=float(eps),
            eps_frac=1e-6,
            set_log_ticks=False,
            frac_curve_stat=frac_curve_stat,
            profile_curve_stats=profile_curve_stats,
            frac_ylim=None,
            xlim=xlim,
        )

    # ------------------------------------------------------------------
    out = {
        "best_run_selection": sel,
        "metric_used": metric_used,
        "metric_used_psnr": metric_used_psnr,
        "frac_curve_stat": frac_curve_stat,

        "best_run_idx": best_run_idx.detach().cpu().tolist(),     # length B
        "best_psnr": best_psnr.detach().cpu().tolist(),           # length B (NaN if PSNR unavailable)

        "dof": None if dof is None else int(dof),
        "dof_definition": "nu = valid image-plane likelihood elements; no latent-parameter subtraction",
        "dof_uniform_across_samples": bool(dof_uniform),

        # discard bookkeeping
        "keep_mask": keep_mask.detach().cpu().tolist(),           # length B
        "kept_sample_ids": sample_ids_kept,

        "discard": {
            "requested": bool(discard_requested),
            "enabled": bool(discard_applied),
            "threshold_arcsec": float(discard_gt_er_below_arcsec),
            "global_filter_mode": str(gt_mode_req),
            "global_gt_filter_report_path": str(gt_filter_report_path) if gt_filter_report_path is not None else None,
            "discard_gt_hlr_below_arcsec": float(discard_gt_hlr_below_arcsec),
            "report_path": str(gt_filter_report_path) if gt_filter_report_path is not None else None,
            "skip_reason": discard_skip_reason,
        },

        # χ²: full arrays + kept-only arrays used for plots/stats
        "chi2_best": [float(v) for v in chi2_best_full.detach().cpu().tolist()],
        "chi2_per_valid_all": chi2_per_valid_all.detach().cpu().tolist(),
        "nvalid_all": nvalid_all.detach().cpu().tolist(),
        "nvalid_best": [int(v) for v in nvalid_best_full.detach().cpu().tolist()],
        "chi2_minus_nvalid_best": [float(v) for v in chi2_minus_nvalid_best_full.detach().cpu().tolist()],
        "abs_chi2_minus_nvalid_best": [abs(float(v)) for v in chi2_minus_nvalid_best_full.detach().cpu().tolist()],
        "chi2_per_valid_best": [float(v) for v in red_chi2_best_full.detach().cpu().tolist()],
        "red_chi2_best": [float(v) for v in red_chi2_best_full.detach().cpu().tolist()],
        "chi2_best_kept": [float(v) for v in chi2_best.detach().cpu().tolist()],
        "nvalid_best_kept": [int(v) for v in nvalid_best.detach().cpu().tolist()],
        "chi2_minus_nvalid_best_kept": [float(v) for v in chi2_minus_nvalid_best.detach().cpu().tolist()],
        "abs_chi2_minus_nvalid_best_kept": [abs(float(v)) for v in chi2_minus_nvalid_best.detach().cpu().tolist()],
        "chi2_per_valid_best_kept": [float(v) for v in red_chi2_best.detach().cpu().tolist()],
        "red_chi2_best_kept": [float(v) for v in red_chi2_best.detach().cpu().tolist()],

        "summary": summary,

        "chi2_table_path": str(chi2_table_path),
        "plots": {
            "chi2_best": str(chi2_hist_path) if chi2_hist_saved is not None else None,
        },
        "hlr": hlr_result,
        "lens_light_hlr": lens_light_hlr_result,
        "er": er_result,

        "radial_plots": radial_plots,

        # tensors for downstream plotting
        "y_hat_best": y_hat_best,                 # [B,C,H,W]
        "y_hat_best_kept": y_hat_best_kept,       # [B_kept,C,H,W]
    }

    if save_json:
        with open(out_dir / "best_selection_and_stats.json", "w") as f:
            json.dump(
                {k: v for k, v in out.items() if k not in ("y_hat_best", "y_hat_best_kept")},
                f, indent=2, default=_json_default
            )

    return out




def _regularizer_catalog_from_trajectory(trajectory):
    static_data = getattr(trajectory, "static_data", None)
    if static_data is None and isinstance(trajectory, dict):
        static_data = trajectory.get("static_data", None)
    if not isinstance(static_data, dict):
        return {}
    catalog = static_data.get("regularizer_catalog", {})
    return catalog if isinstance(catalog, dict) else {}


def _semantic_regularizer_label(detail, catalog=None):
    """Resolve one regularizer detail key to a concise scientific label."""
    detail = str(detail)
    catalog = catalog or {}
    meta = catalog.get(detail)
    if isinstance(meta, dict):
        label = str(meta.get("display_label") or "").strip()
        if label:
            return label
    for key in sorted(catalog, key=len, reverse=True):
        if not detail.startswith(str(key) + "_"):
            continue
        meta = catalog.get(key)
        if not isinstance(meta, dict):
            continue
        label = str(meta.get("display_label") or "").strip()
        suffix = detail[len(str(key)) + 1:].replace("_", " ").strip()
        if label:
            return f"{label}: {suffix}" if suffix else label

    # Backward-readable fallback for older raw trajectories that predate the
    # explicit regularizer catalog. Match scientific semantics, not fragile
    # concatenated machine-key word deletion.
    token = detail.lower()
    if "source_arc_support_from_backprojection" in token:
        return "Source support"
    if "source_centroid_position" in token:
        return "Source centroid"
    if "arc_backprojection_compactness" in token or "kappa_backproject_compact" in token:
        return "κ arc compactness"
    if "source_lens_light_swap" in token:
        return "Source ↔ lens-light swap"
    if "lens_light_arc_clump_suppression" in token:
        return "Lens-light hole" if "hole" in token else "Lens-light clump"
    if "hole_arc" in token:
        return "Lens-light hole"
    if "clump_arc" in token:
        return "Lens-light clump"
    label = re.sub(r"\s+", " ", detail.replace("_", " ")).strip(" /:_-")
    return label or "Regularizer"


def _plot_per_regularizer_mcmc_diagnostics_for_sample(cur_trajs, sample_idx: int, out_path, run_id=None, sample_tag=None, dpi=120):
    """Plot per-regularizer MCMC diagnostics for one sample.

    Sparse diagnostic runs evaluate individual-regularizer VJPs at five
    inner-MCMC checkpoints (0/25/50/75/100%) and average those five samples.
    Cheap loss/schedule/activity quantities remain all-inner-step means.

    The primary view intentionally follows the historical six-panel layout.
    Color identifies a regularizer consistently across panels; line style
    identifies its differentiated latent when one regularizer acts on multiple
    variables. Trajectories without sparse individual-gradient keys retain the
    optimized aggregate-production fallback rather than drawing empty panels.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    value_data = getattr(cur_trajs, "value_data", None)
    if value_data is None and isinstance(cur_trajs, dict):
        value_data = cur_trajs.get("value_data", None)
    if value_data is None or not isinstance(value_data, dict):
        return
    regularizer_catalog = _regularizer_catalog_from_trajectory(cur_trajs)

    def _clean(y):
        if y is None:
            return None
        y = np.asarray(y, dtype=float)
        if y.size == 0:
            return None
        return np.where(np.isfinite(y), y, np.nan)

    def _x_for(y):
        y = np.asarray(y, dtype=float)
        x = _clean(per_sample_series(value_data, "mcmc_outer_iter", sample_idx))
        if x is not None and len(x) == len(y):
            return x
        ratio = _clean(per_sample_series(value_data, "mcmc_outer_ratio", sample_idx))
        if ratio is not None and len(ratio) == len(y):
            return ratio * float(max(len(y) - 1, 1))
        return np.arange(len(y), dtype=float)

    def _compact_detail(detail):
        return _semantic_regularizer_label(detail, regularizer_catalog)

    var_labels = {"source": "SRC", "convergence": "kappa", "kappa": "kappa", "lens_light": "LL"}
    var_linestyles = {"source": "-", "convergence": "--", "kappa": "--", "lens_light": ":"}

    known_grad_suffixes = tuple(sorted((
        "_support_data_active_reg_over_data_p99", "_support_data_active_reg_over_data_p90",
        "_support_data_active_reg_over_data_p50", "_mask_data_active_reg_over_data_p99",
        "_mask_data_active_reg_over_data_p90", "_mask_data_active_reg_over_data_p50",
        "_data_active_reg_over_data_p99", "_data_active_reg_over_data_p90",
        "_data_active_reg_over_data_p50", "_support_reg_over_data_p99",
        "_support_reg_over_data_p90", "_support_reg_over_data_p50",
        "_mask_reg_over_data_p99", "_mask_reg_over_data_p90", "_mask_reg_over_data_p50",
        "_reg_over_data_p99", "_reg_over_data_p90", "_reg_over_data_p50", "_reg_over_data",
        "_support_data_active_cosine", "_mask_data_active_cosine", "_data_active_cosine",
        "_support_cosine", "_mask_cosine", "_cosine",
        "_support_data_active_frac", "_mask_data_active_frac", "_support_frac", "_mask_frac",
        "_data_active_frac", "_active",
    ), key=len, reverse=True))

    def _grad_raw_names():
        names = set()
        for key in value_data:
            if not (str(key).startswith("mcmc_grad_") and str(key).endswith("_mean")):
                continue
            raw = str(key)[len("mcmc_grad_"):-len("_mean")]
            if "__" not in raw:
                continue
            for suffix in known_grad_suffixes:
                if raw.endswith(suffix):
                    names.add(raw[:-len(suffix)])
                    break
        return sorted(names)

    def _split_grad_raw(raw):
        return str(raw).split("__", 1)

    def _series(key):
        if key not in value_data:
            return None
        return _clean(per_sample_series(value_data, key, sample_idx))

    def _mask_inactive(y, raw_name=None, detail=None):
        if y is None:
            return None
        out = np.array(y, dtype=float, copy=True)
        active = None
        if raw_name is not None:
            a = _series(f"mcmc_grad_{raw_name}_active_mean")
            if a is not None and len(a) == len(out):
                active = np.isfinite(a) & (a > 0.0)
        if active is None and detail is not None:
            sched = _series(f"mcmc_loss_reg_detail_{detail}_schedule_mean")
            if sched is not None and len(sched) == len(out):
                active = np.isfinite(sched) & (sched > 0.0)
        if active is not None:
            out[~active] = np.nan
        return out

    def _collect_detail_losses():
        out = []
        for key in sorted(value_data):
            key = str(key)
            if not (key.startswith("mcmc_loss_reg_detail_") and key.endswith("_mean")):
                continue
            if key.endswith("_raw_mean") or key.endswith("_schedule_mean"):
                continue
            detail = key[len("mcmc_loss_reg_detail_"):-len("_mean")]
            y = _series(key)
            if y is None or not np.isfinite(y).any():
                continue
            out.append({"y": _mask_inactive(y, detail=detail), "detail": detail, "var": None})
        return out

    def _collect_grad_best(metric_groups):
        out = []
        for raw_name in _grad_raw_names():
            var_name, detail = _split_grad_raw(raw_name)
            chosen = None
            for group in metric_groups:
                for suffix in group:
                    y = _series(f"mcmc_grad_{raw_name}{suffix}_mean")
                    if y is None or not np.isfinite(y).any():
                        continue
                    y = _mask_inactive(y, raw_name=raw_name, detail=detail)
                    if y is not None and np.isfinite(y).any():
                        chosen = y
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                out.append({"y": chosen, "detail": detail, "var": var_name})
        return out

    detail_losses = _collect_detail_losses()
    grad_rms = _collect_grad_best([["_reg_over_data"]])
    grad_p90 = _collect_grad_best([
        ["_support_data_active_reg_over_data_p90", "_mask_data_active_reg_over_data_p90"],
        ["_data_active_reg_over_data_p90"],
        ["_support_reg_over_data_p90", "_mask_reg_over_data_p90"],
        ["_reg_over_data_p90"],
    ])
    grad_p50 = _collect_grad_best([
        ["_support_data_active_reg_over_data_p50", "_mask_data_active_reg_over_data_p50"],
        ["_data_active_reg_over_data_p50"],
        ["_support_reg_over_data_p50", "_mask_reg_over_data_p50"],
        ["_reg_over_data_p50"],
    ])
    active_frac = _collect_grad_best([
        ["_support_data_active_frac", "_mask_data_active_frac"],
        ["_support_frac", "_mask_frac"], ["_data_active_frac"],
    ])
    cosine = _collect_grad_best([
        ["_support_data_active_cosine", "_mask_data_active_cosine"],
        ["_data_active_cosine"], ["_support_cosine", "_mask_cosine"], ["_cosine"],
    ])

    has_sparse = bool(grad_rms or grad_p90 or grad_p50 or active_frac or cosine)

    if not has_sparse:
        def _exact(key, label):
            y = _series(key)
            if y is None or not np.isfinite(y).any():
                return None
            return y, label

        schedules, activity, strength = [], [], []
        for key in sorted(value_data):
            key = str(key)
            if key.startswith("mcmc_loss_reg_detail_") and key.endswith("_schedule_mean"):
                detail = key[len("mcmc_loss_reg_detail_"):-len("_schedule_mean")]
                item = _exact(key, _compact_detail(detail))
                if item is not None:
                    schedules.append(item)
            elif key.startswith("mcmc_reg_diag_") and key.endswith("_mean"):
                raw = key[len("mcmc_reg_diag_"):-len("_mean")]
                item = _exact(key, _compact_detail(raw))
                if item is not None:
                    if "fraction" in raw.lower() or raw.lower().endswith("_frac"):
                        activity.append(item)
                    else:
                        strength.append(item)
        grad_ratio, grad_cos = [], []
        for raw, label in (("source", "source"), ("convergence", "kappa"), ("lens_light", "lens light")):
            item = _exact(f"mcmc_grad_{raw}_reg_over_data_mean", label + " reg/data")
            if item is not None:
                grad_ratio.append(item)
            item = _exact(f"mcmc_grad_{raw}_cosine_mean", label + " cosine")
            if item is not None:
                grad_cos.append(item)
        losses = [(i["y"], _compact_detail(i["detail"])) for i in detail_losses]
        if not any((losses, schedules, activity, strength, grad_ratio, grad_cos)):
            return
        fig, axes = plt.subplots(2, 3, figsize=(22.0, 8.8), dpi=dpi, constrained_layout=False)
        fig.subplots_adjust(left=0.055, right=0.99, bottom=0.075, top=0.90, wspace=0.32, hspace=0.36)
        axes = axes.ravel()
        title = "Regularizer MCMC diagnostics — optimized production summary"
        tags = []
        if run_id is not None:
            tags.append(f"run {run_id}")
        if sample_tag is not None:
            tags.append(str(sample_tag))
        if tags:
            title += " (" + ", ".join(tags) + ")"
        fig.suptitle(title)

        def _fallback_panel(ax, data, title, ylabel, ymode="linear", ylim=None, ref=None):
            for y, label in data:
                ax.plot(_x_for(y), y, label=label)
            ax.set_title(title); ax.set_xlabel("Outer iteration"); ax.set_ylabel(ylabel)
            ax.grid(True, ls="--", alpha=0.45)
            if ref is not None:
                ax.axhline(ref, color="0.5", lw=0.8, alpha=0.7)
            if ylim is not None:
                ax.set_ylim(*ylim)
            if ymode == "nonnegative":
                positives = [float(np.nanmin(y[np.isfinite(y) & (y > 0)])) for y, _ in data if np.any(np.isfinite(y) & (y > 0))]
                if positives:
                    ax.set_yscale("symlog", linthresh=max(min(positives) * 0.1, 1e-18), linscale=0.5)
                    ax.set_ylim(bottom=0.0)
            if data:
                ax.legend(fontsize=6, ncol=1 if len(data) <= 4 else 2, framealpha=0.85, loc="best")
            else:
                ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)

        _fallback_panel(axes[0], losses, "Scaled regularizer losses", "loss", "nonnegative")
        _fallback_panel(axes[1], schedules, "Effective schedule weights", "schedule weight", ylim=(-0.02, 1.02))
        _fallback_panel(axes[2], activity, "Regularizer activity", "fraction", ylim=(-0.02, 1.02))
        _fallback_panel(axes[3], strength, "Regularizer-specific strength / temporal diagnostics", "diagnostic value", "nonnegative")
        _fallback_panel(axes[4], grad_ratio, "Aggregate total-regularizer / data gradient", "RMS ratio", "nonnegative", ref=1.0)
        _fallback_panel(axes[5], grad_cos, "Aggregate data-vs-total-regularizer direction", "cos(data, total reg)", ylim=(-1.05, 1.05), ref=0.0)
        fig.savefig(out_path); plt.close(fig)
        return

    panel_series = [detail_losses, grad_rms, grad_p90, grad_p50, active_frac, cosine]
    details = sorted({item["detail"] for series in panel_series for item in series})
    cycle = plt.rcParams.get("axes.prop_cycle", None)
    colors = [] if cycle is None else list(cycle.by_key().get("color", []))
    if not colors:
        colors = [f"C{i}" for i in range(10)]
    detail_colors = {detail: colors[i % len(colors)] for i, detail in enumerate(details)}
    detail_vars = {}
    for series in panel_series[1:]:
        for item in series:
            detail_vars.setdefault(item["detail"], set()).add(item["var"])

    fig, axes = plt.subplots(2, 3, figsize=(22.0, 9.5), dpi=dpi, constrained_layout=False)
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.15, top=0.86, wspace=0.30, hspace=0.34)
    axes = axes.ravel()
    title = "Per-regularizer MCMC diagnostics"
    tags = []
    if run_id is not None:
        tags.append(f"run {run_id}")
    if sample_tag is not None:
        tags.append(str(sample_tag))
    if tags:
        title += " (" + ", ".join(tags) + ")"
    fig.suptitle(title, y=0.975)
    fig.text(0.5, 0.935,
             "Loss: all inner steps. Gradient metrics: five-point mean at 0/25/50/75/100% of each inner MCMC chain.",
             ha="center", va="center", fontsize=9)

    legend_handles = {}

    def _legend_label(item):
        detail, var = item["detail"], item.get("var")
        label = _compact_detail(detail)
        if var is not None and len(detail_vars.get(detail, set())) > 1:
            label += f" [{var_labels.get(var, var)}]"
        return label

    def _panel(ax, data, title, ylabel, ymode="linear", ylim=None, ref=None):
        for item in data:
            y = item["y"]
            if y is None or not np.isfinite(y).any():
                continue
            detail, var = item["detail"], item.get("var")
            line, = ax.plot(_x_for(y), y, color=detail_colors[detail],
                            linestyle=var_linestyles.get(var, "-"), linewidth=1.45, alpha=0.92)
            legend_handles.setdefault(_legend_label(item), line)
        ax.set_title(title); ax.set_xlabel("Outer iteration"); ax.set_ylabel(ylabel)
        ax.grid(True, ls="--", alpha=0.42)
        if ref is not None:
            ax.axhline(ref, color="0.5", lw=0.8, alpha=0.75)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if ymode == "nonnegative":
            positives = [float(np.nanmin(i["y"][np.isfinite(i["y"]) & (i["y"] > 0)])) for i in data if i["y"] is not None and np.any(np.isfinite(i["y"]) & (i["y"] > 0))]
            if positives:
                ax.set_yscale("symlog", linthresh=max(min(positives) * 0.1, 1e-18), linscale=0.5)
                ax.set_ylim(bottom=0.0)
        if not data:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)

    _panel(axes[0], detail_losses, "Scaled individual regularizer losses", "loss", "nonnegative")
    _panel(axes[1], grad_rms, "RMS regularizer / data gradient", "RMS ratio", "nonnegative", ref=1.0)
    _panel(axes[2], grad_p90, "Target/support data-active p90", "|reg| / |data| p90", "nonnegative", ref=1.0)
    _panel(axes[3], grad_p50, "Target/support data-active p50", "|reg| / |data| p50", "nonnegative", ref=1.0)
    _panel(axes[4], active_frac, "Active support / mask fraction", "fraction", ylim=(-0.02, 1.02))
    _panel(axes[5], cosine, "Data–regularizer direction agreement", "cos(data, regularizer)", ylim=(-1.05, 1.05), ref=0.0)

    if legend_handles:
        ncol = min(4, max(1, int(np.ceil(len(legend_handles) / 2.0))))
        fig.legend(list(legend_handles.values()), list(legend_handles.keys()), loc="lower center",
                   bbox_to_anchor=(0.5, 0.025), ncol=ncol, fontsize=8, framealpha=0.9,
                   handlelength=2.4, columnspacing=1.2)
    fig.savefig(out_path)
    plt.close(fig)
