"""Compact human-facing trajectory diagnostics."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch


def _series_from_trajectory(trajectory, key: str, sample_idx: int) -> Optional[np.ndarray]:
    if trajectory is None:
        return None
    tensor_data = getattr(trajectory, "tensor_data", {}) or {}
    value_data = getattr(trajectory, "value_data", {}) or {}
    value = tensor_data.get(key, None)
    if value is None:
        value = value_data.get(key, None)
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.ndim >= 2:
        if sample_idx >= arr.shape[1]:
            return None
        arr = arr[:, sample_idx]
    return np.asarray(arr, dtype=float).reshape(-1)


def _chi2_linear_display_parameters(series_values, reference_values, likelihood_values):
    """Return a readable linear chi-square display range for one run.

    The lower limit remains fixed at zero. The horizontal reference is the
    common valid image-element count ``nu``; when that count varies, its median
    is used and the caller annotates that fact explicitly. With a valid
    reference, the display is intentionally capped so an enormous prior-side
    startup spike cannot flatten the scientifically useful likelihood-side
    trajectory. The upper limit is the largest of ``1.05 * nu`` and the
    smallest finite value among ``1.02 * traj_max``, ``2 * nu``, and
    ``2 * likelihood_max``. High outliers are still shown with boundary
    markers by the caller. A data-derived fallback is used only when no valid
    element reference is available.
    """
    finite_series = []
    for values in series_values:
        arr = np.asarray(values, dtype=float).reshape(-1)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            finite_series.append(arr)
    finite_reference = []
    for values in reference_values:
        arr = np.asarray(values, dtype=float).reshape(-1)
        arr = arr[np.isfinite(arr) & (arr > 0.0)]
        if arr.size:
            finite_reference.append(arr)

    reference_values_all = (
        np.concatenate(finite_reference)
        if finite_reference
        else np.asarray([], dtype=float)
    )
    reference = (
        float(np.nanmedian(reference_values_all))
        if reference_values_all.size
        else 0.0
    )
    reference_varies = bool(
        reference_values_all.size
        and not np.allclose(reference_values_all, reference, rtol=0.0, atol=0.5)
    )
    if reference > 0.0:
        traj_max = (
            float(np.nanmax(np.concatenate(finite_series)))
            if finite_series
            else float("-inf")
        )
        finite_likelihood = []
        for values in likelihood_values:
            arr = np.asarray(values, dtype=float).reshape(-1)
            arr = arr[np.isfinite(arr)]
            if arr.size:
                finite_likelihood.append(arr)
        likelihood_max = (
            float(np.nanmax(np.concatenate(finite_likelihood)))
            if finite_likelihood
            else float("inf")
        )
        cap_candidates = [2.0 * reference]
        if np.isfinite(traj_max):
            cap_candidates.append(1.02 * traj_max)
        if np.isfinite(likelihood_max):
            cap_candidates.append(2.0 * likelihood_max)
        upper = max(1.05 * reference, min(cap_candidates))
        return reference, (0.0, upper), reference_varies

    if not finite_series:
        return reference, (0.0, 1.0), reference_varies
    data_max = float(np.nanmax(np.concatenate(finite_series)))
    return reference, (0.0, max(1.0, 1.08 * data_max)), reference_varies


def save_chi2_trend(
    trajectory,
    *,
    sample_idx: int,
    sampler_mode: str,
    out_path,
) -> Optional[str]:
    """Plot raw chi-square with a valid-element reference on a linear axis."""
    mode = str(sampler_mode).strip().lower()
    if mode == "daps":
        specs = [
            ("chi2_x0hat", "nvalid_x0hat", "x0hat / prior"),
            ("chi2_x0y", "nvalid_x0y", "x0y / corrected"),
        ]
    elif mode == "pnpdm":
        specs = [
            ("chi2_x", "nvalid_x", "x / denoised prior"),
            ("chi2_z", "nvalid_z", "z / likelihood step"),
        ]
    else:
        return None

    series = []
    references = []
    for chi2_key, nvalid_key, label in specs:
        chi2 = _series_from_trajectory(trajectory, chi2_key, sample_idx)
        nvalid = _series_from_trajectory(trajectory, nvalid_key, sample_idx)
        if chi2 is None or nvalid is None or not chi2.size or not nvalid.size:
            continue
        if chi2.size != nvalid.size:
            raise ValueError(
                f"Trajectory length mismatch for {chi2_key}/{nvalid_key}: "
                f"{chi2.size} versus {nvalid.size}"
            )
        series.append((label, chi2))
        references.append(nvalid)
    if not series:
        return None

    likelihood_series = [
        values for label, values in series
        if label in {"x0y / corrected", "z / likelihood step"}
    ]
    nu_reference, (ymin, ymax), nu_varies = _chi2_linear_display_parameters(
        [values for _, values in series], references, likelihood_series
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    clipped_any = False
    for label, values in series:
        x_values = np.arange(1, values.size + 1)
        line, = ax.plot(x_values, values, label=label)
        finite = np.isfinite(values)
        above = finite & (values > ymax)
        if np.any(above):
            clipped_any = True
            ax.scatter(
                x_values[above],
                np.full(int(np.sum(above)), ymax),
                marker="^",
                s=22,
                color=line.get_color(),
                zorder=4,
            )
    nu_label = (
        f"nu reference (median valid elements) = {nu_reference:.0f}"
        if nu_varies
        else f"nu (valid elements) = {nu_reference:.0f}"
    )
    ax.axhline(nu_reference, linestyle="--", linewidth=1.1, label=nu_label)
    ax.set_yscale("linear")
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("iteration")
    ax.set_ylabel("chi2")
    ax.set_title("Measurement chi2 trajectory")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    if clipped_any:
        ax.text(
            0.99,
            0.02,
            "Boundary markers indicate clipped high outliers",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)



def _robust_positive_upper(values, *, quantile=0.99, pad=1.05):
    """Return a display-only robust upper limit for non-negative trajectories."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if not finite.size:
        return None
    if finite.size >= 20:
        upper = float(np.nanquantile(finite, float(quantile)))
    else:
        upper = float(np.nanmax(finite))
    finite_min = float(np.nanmin(finite))
    if not np.isfinite(upper):
        return None
    upper = float(pad) * upper
    if upper <= finite_min:
        upper = finite_min + max(1.0e-12, 0.05 * max(abs(finite_min), 1.0))
    return upper


def _plot_with_robust_upper_clip(ax, x_values, values, *, label=None):
    """Plot a trajectory and mark display-clipped high outliers at the boundary."""
    values = np.asarray(values, dtype=float).reshape(-1)
    line, = ax.plot(x_values, values, label=label)
    upper = _robust_positive_upper(values)
    clipped = False
    if upper is not None:
        finite = np.isfinite(values)
        above = finite & (values > upper)
        if np.any(above):
            clipped = True
            ax.scatter(
                np.asarray(x_values)[above],
                np.full(int(np.sum(above)), upper),
                marker="^",
                s=22,
                color=line.get_color(),
                zorder=4,
            )
            current_bottom, _ = ax.get_ylim()
            finite_vals = values[finite]
            lower = 0.0 if finite_vals.size and np.nanmin(finite_vals) >= 0.0 else current_bottom
            ax.set_ylim(lower, upper)
    return clipped

def save_measurement_likelihood_diagnostics(
    trajectory,
    *,
    sample_idx: int,
    out_path,
) -> Optional[str]:
    """Plot the model-variance likelihood decomposition in a compact 2x2 grid.

    The common ``chi2_trend`` artifact remains the fixed-HST reconstruction
    comparison.  This companion figure is emitted only when the trajectory
    contains model-dependent variance diagnostics recorded by the strong-
    lensing sampler.
    """
    fixed_chi2 = _series_from_trajectory(
        trajectory, "mcmc_measurement_chi2_fixed_varmap_mean", sample_idx
    )
    model_chi2 = _series_from_trajectory(
        trajectory, "mcmc_measurement_chi2_model_var_mean", sample_idx
    )
    log_ratio = _series_from_trajectory(
        trajectory, "mcmc_measurement_log_variance_ratio_mean", sample_idx
    )
    data_energy = _series_from_trajectory(
        trajectory, "mcmc_measurement_data_energy_2nll_mean", sample_idx
    )
    sigma_ratio = _series_from_trajectory(
        trajectory, "mcmc_measurement_sigma_ratio_mean", sample_idx
    )
    valid_count = _series_from_trajectory(
        trajectory, "mcmc_measurement_valid_count", sample_idx
    )

    required = (fixed_chi2, model_chi2, log_ratio, data_energy, sigma_ratio, valid_count)
    if any(series is None or not series.size for series in required):
        return None
    lengths = {int(series.size) for series in required}
    if len(lengths) != 1:
        raise ValueError(
            "Model-variance trajectory diagnostics have inconsistent lengths: "
            + ", ".join(str(int(series.size)) for series in required)
        )
    if not np.all(np.isfinite(valid_count)) or np.any(valid_count <= 0.0):
        raise ValueError("Model-variance trajectory valid-pixel counts must be finite and positive")

    outer_iter = _series_from_trajectory(trajectory, "mcmc_outer_iter", sample_idx)
    n_points = int(fixed_chi2.size)
    if outer_iter is not None and outer_iter.size == n_points and np.isfinite(outer_iter).all():
        x_values = outer_iter
        x_label = "outer iteration"
    else:
        x_values = np.arange(1, n_points + 1, dtype=float)
        x_label = "recorded outer iteration"

    fixed_per_valid = fixed_chi2 / valid_count
    model_per_valid = model_chi2 / valid_count
    log_per_valid = log_ratio / valid_count
    energy_per_valid = data_energy / valid_count

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.4), sharex=True)

    ax = axes[0, 0]
    chi2_clipped = False
    chi2_clipped |= _plot_with_robust_upper_clip(
        ax, x_values, fixed_per_valid, label="fixed HST variance"
    )
    chi2_clipped |= _plot_with_robust_upper_clip(
        ax, x_values, model_per_valid, label="model variance"
    )
    ax.axhline(1.0, linestyle="--", linewidth=1.0, label="chi2/valid = 1")
    ax.set_ylabel("chi2 / valid pixel")
    ax.set_title("Residual-weighted chi2")
    ax.legend(loc="best")
    if chi2_clipped:
        ax.text(
            0.99, 0.02, "Boundary markers = clipped high outliers",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
        )

    ax = axes[0, 1]
    ax.plot(x_values, log_per_valid)
    ax.axhline(0.0, linestyle="--", linewidth=1.0)
    ax.set_ylabel("log variance ratio / valid pixel")
    ax.set_title("Log-variance contribution")

    ax = axes[1, 0]
    energy_clipped = _plot_with_robust_upper_clip(ax, x_values, energy_per_valid)
    ax.set_xlabel(x_label)
    ax.set_ylabel("data energy / valid pixel")
    ax.set_title("Model-variance data energy")
    if energy_clipped:
        ax.text(
            0.99, 0.02, "Boundary markers = clipped high outliers",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
        )

    ax = axes[1, 1]
    ax.plot(x_values, sigma_ratio)
    ax.axhline(1.0, linestyle="--", linewidth=1.0)
    ax.set_xlabel(x_label)
    ax.set_ylabel("mean sigma_lik / sigma_ref")
    ax.set_title("Effective sigma ratio")

    for ax in axes.reshape(-1):
        ax.grid(alpha=0.25)

    fig.suptitle("Measurement likelihood diagnostics (inner-MCMC mean)")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)

def _as_2d(image) -> np.ndarray:
    arr = np.asarray(image, dtype=float).squeeze()
    if arr.ndim == 3:
        arr = np.nansum(np.clip(arr, 0.0, None), axis=0)
    if arr.ndim != 2:
        raise ValueError(f"radial profile expects a 2D image after channel reduction, got {arr.shape}")
    return arr


def brightest_center(image) -> Tuple[float, float]:
    image_2d = _as_2d(image)
    finite = np.where(np.isfinite(image_2d), image_2d, -np.inf)
    if not np.isfinite(finite).any():
        return (0.5 * (image_2d.shape[0] - 1), 0.5 * (image_2d.shape[1] - 1))
    y, x = np.unravel_index(int(np.argmax(finite)), finite.shape)
    return float(y), float(x)


def _radial_profile(image: np.ndarray, center_yx: Tuple[float, float], pixel_scale: float):
    yy, xx = np.indices(image.shape, dtype=float)
    rr_pix = np.sqrt((yy - center_yx[0]) ** 2 + (xx - center_yx[1]) ** 2)
    bins = np.floor(rr_pix).astype(int)
    finite = np.isfinite(image)
    max_bin = int(bins[finite].max()) if finite.any() else 0
    sums = np.bincount(bins[finite].ravel(), weights=image[finite].ravel(), minlength=max_bin + 1)
    counts = np.bincount(bins[finite].ravel(), minlength=max_bin + 1)
    profile = np.divide(sums, counts, out=np.full_like(sums, np.nan, dtype=float), where=counts > 0)
    radius = (np.arange(profile.size, dtype=float) + 0.5) * float(pixel_scale)
    return radius, profile


def save_final_radial_profile(
    *,
    canonical,
    diagnostic=None,
    gt=None,
    pixel_scale: float,
    out_path,
    title: str,
    canonical_label: str,
    diagnostic_label: Optional[str] = None,
    center_yx: Optional[Tuple[float, float]] = None,
    log_y: bool = True,
    show_effective_epl: bool = False,
) -> Optional[str]:
    """Save radial profiles for already amplitude-scaled physical maps."""
    if canonical is None:
        return None
    canonical_2d = _as_2d(canonical)
    center = brightest_center(canonical_2d) if center_yx is None else (float(center_yx[0]), float(center_yx[1]))
    curves = [(canonical_label, *_radial_profile(canonical_2d, center, pixel_scale), "-")]
    if diagnostic is not None:
        diagnostic_2d = _as_2d(diagnostic)
        curves.append((diagnostic_label or "diagnostic", *_radial_profile(diagnostic_2d, center, pixel_scale), "--"))
    if gt is not None:
        gt_2d = _as_2d(gt)
        curves.append(("GT", *_radial_profile(gt_2d, center, pixel_scale), ":"))

    epl_fit = None
    if show_effective_epl:
        # The fit itself is owned by utils.effective_epl and is the same
        # deterministic 2-D post-processing definition used by production/.
        # This diagnostic only renders that canonical payload.
        from utils.effective_epl import evaluate_effective_epl_map, fit_effective_epl
        from utils.utils import einstein_radius_hard

        kappa_t = torch.as_tensor(canonical_2d, dtype=torch.float32).unsqueeze(0)
        einstein_radius = float(einstein_radius_hard(kappa_t, float(pixel_scale))[0].item())
        epl_fit = fit_effective_epl(
            canonical_2d,
            pixel_scale=float(pixel_scale),
            einstein_radius_arcsec=einstein_radius,
            center_yx=center,
            center_free=False,
        )
        if epl_fit.success:
            epl_map = evaluate_effective_epl_map(
                canonical_2d.shape,
                fit=epl_fit,
                pixel_scale=float(pixel_scale),
                einstein_radius_arcsec=einstein_radius,
            )
            curves.append((
                "effective EPL",
                *_radial_profile(epl_map, center, pixel_scale),
                "--",
            ))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    positive_found = False
    for label, radius, profile, linestyle in curves:
        plot_profile = np.asarray(profile, dtype=float)
        if log_y:
            plot_profile = np.where(np.isfinite(plot_profile) & (plot_profile > 0), plot_profile, np.nan)
            positive_found = positive_found or bool(np.isfinite(plot_profile).any())
        ax.plot(radius, plot_profile, linestyle=linestyle, label=label)
    if log_y and positive_found:
        ax.set_yscale("log")
    elif log_y:
        ax.text(0.5, 0.5, "No positive finite radial bins", transform=ax.transAxes, ha="center", va="center")
    if epl_fit is not None and epl_fit.success:
        ax.axvspan(
            epl_fit.fit_r_min_arcsec,
            epl_fit.fit_r_max_arcsec,
            alpha=0.10,
            label="EPL fit region",
        )
        einstein_radius = epl_fit.fit_r_min_arcsec / 0.5
        ax.axvline(einstein_radius, linestyle=":", linewidth=1.0, label=r"$\theta_{\rm E}$")
        ax.text(
            0.98,
            0.96,
            f"effective EPL\nt={epl_fit.t:.3f}, gamma'={epl_fit.gamma_prime:.3f}\nq={epl_fit.q:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )
    ax.set_xlabel(r"$\theta$ [arcsec]")
    ax.set_ylabel("azimuthal mean")
    ax.set_title(f"{title}\ncenter=(y={center[0]:.2f}, x={center[1]:.2f}) px")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)
