"""Rendering helpers for regularizer diagnostics.

These functions are presentation-only.  Callers must pass authoritative,
already-prepared diagnostic tensors; no mask construction, ray tracing, MGE
fitting, latent mapping or inference-side preprocessing is performed here.
Ellipse position angles are already canonical image-row PAs; rendering code
must not reinterpret or reconvert their orientation.
"""
from pathlib import Path

import numpy as np
from utils.plot_orientation import imshow_tensor


def _to_np(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _ellipse(ax, cx, cy, radius, q, pa_deg, *, color, linestyle="-"):
    import matplotlib.patches as patches

    ax.add_patch(
        patches.Ellipse(
            (float(cx), float(cy)),
            width=2.0 * float(radius),
            height=2.0 * float(radius) * float(q),
            angle=float(pa_deg),
            fill=False,
            edgecolor=color,
            linewidth=1.3,
            linestyle=linestyle,
        )
    )


def render_two_anchor_mge_geometry(
    output_path,
    *,
    reference,
    target_union,
    arc_exclusion,
    valid_mask,
    center_yx,
    radii_pixels,
    axis_ratios,
    position_angles_deg,
    source_kind,
):
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = np.squeeze(_to_np(reference))
    target = np.squeeze(_to_np(target_union)).astype(float)
    exclusion = np.squeeze(_to_np(arc_exclusion)).astype(float)
    valid = np.squeeze(_to_np(valid_mask)).astype(float)
    cy, cx = _to_np(center_yx).reshape(-1)[:2]
    radii = _to_np(radii_pixels).reshape(-1)
    qs = _to_np(axis_ratios).reshape(-1)
    pas = _to_np(position_angles_deg).reshape(-1)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2))
    panels = [
        (image, "MGE reference", "gray"),
        (target, "target union", "gray"),
        (exclusion, "outer-fit arc exclusion", "gray"),
        (valid, "valid fit support", "gray"),
    ]
    for ax, (arr, title, cmap) in zip(axes, panels):
        imshow_tensor(ax, arr, cmap=cmap)
        # Matplotlib patches expand data limits by default.  Preserve the image
        # viewport so a pathological diagnostic ellipse cannot shrink the
        # 128x128 image into one corner of a large white canvas.
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        ax.scatter([cx], [cy], marker="+", c="lime", s=55)
        for j, (radius, q, pa) in enumerate(zip(radii, qs, pas)):
            _ellipse(
                ax, cx, cy, radius, q, pa,
                color="cyan" if j == 0 else "yellow",
                linestyle="-" if j == 0 else "--",
            )
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Two-anchor lens-light MGE | "
        f"source={source_kind} | "
        f"inner: r={radii[0]:.2f}, q={qs[0]:.3f}, PA={pas[0]:.2f}° | "
        f"outer: r={radii[-1]:.2f}, q={qs[-1]:.3f}, PA={pas[-1]:.2f}°"
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return str(output_path)


def render_radial_regularizer_geometry(
    output_path,
    *,
    reference,
    target_mask,
    baseline_mask,
    radial_bin_index,
    center_yx,
    regularizer_name,
    diagnostic_id,
    central_exclusion_radius_pixels=None,
):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = np.squeeze(_to_np(reference))
    target = np.squeeze(_to_np(target_mask)).astype(float)
    baseline = np.squeeze(_to_np(baseline_mask)).astype(float)
    bins = np.squeeze(_to_np(radial_bin_index))
    cy, cx = _to_np(center_yx).reshape(-1)[:2]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2))
    imshow_tensor(axes[0], image, cmap="gray")
    try:
        axes[0].contour(target, levels=[0.5], colors="yellow", linewidths=1.0)
        axes[0].contour(baseline, levels=[0.5], colors="cyan", linewidths=0.8)
    except Exception:
        pass
    axes[0].set_title("reference + masks")
    imshow_tensor(axes[1], target, cmap="gray")
    axes[1].set_title(f"target ({int(target.sum())} px)")
    imshow_tensor(axes[2], baseline, cmap="gray")
    axes[2].set_title(f"baseline ({int(baseline.sum())} px)")
    # The integer bin-index image is produced by the regularizer itself.
    # Overlay a sparse set of its exact boundaries so the ellipticity /
    # isophotal warp of the production bins is visible without reconstructing
    # the geometry in plotting code.
    finite_bins = bins[np.isfinite(bins)]
    if finite_bins.size:
        unique_bins = np.unique(finite_bins.astype(int))
        boundary_levels = unique_bins[:-1].astype(float) + 0.5
        if boundary_levels.size > 8:
            pick = np.linspace(0, boundary_levels.size - 1, 8).round().astype(int)
            boundary_levels = boundary_levels[np.unique(pick)]
        if boundary_levels.size:
            try:
                axes[0].contour(
                    bins, levels=boundary_levels, colors="white",
                    linewidths=0.45, alpha=0.70,
                )
            except Exception:
                pass

    im = imshow_tensor(axes[3], bins, cmap="viridis")
    if finite_bins.size and boundary_levels.size:
        try:
            axes[3].contour(
                bins, levels=boundary_levels, colors="white",
                linewidths=0.45, alpha=0.75,
            )
        except Exception:
            pass
    axes[3].set_title("exact radial-bin index")
    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    radius = central_exclusion_radius_pixels
    for ax in axes:
        ax.scatter([cx], [cy], marker="+", c="lime", s=45)
        if radius is not None and float(radius) > 0:
            ax.add_patch(
                patches.Circle(
                    (cx, cy), float(radius), fill=False,
                    edgecolor="magenta", linewidth=1.0, linestyle="--",
                )
            )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"{regularizer_name}:{diagnostic_id} | yellow=target, cyan=baseline, "
        "white=selected production-bin boundaries"
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return str(output_path)


def render_source_forbidden_flux_diagnostic(
    output_path,
    *,
    observation,
    source_flux,
    forbidden_mask,
    forbidden_source_flux,
    regularizer_name,
    diagnostic_id,
    plane_index=None,
):
    """Render the exact image-plane inputs used by forbidden-source leakage loss.

    Callers own all scientific preparation.  In particular, ``source_flux`` is
    already the amplitude-scaled positive pre-PSF source flux used by the loss,
    ``forbidden_mask`` is the exact production mask, and
    ``forbidden_source_flux`` is their product.  This renderer does not rebuild
    masks, apply amplitudes, ray trace, or reinterpret source-plane ownership.
    """
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    obs = np.squeeze(_to_np(observation))
    flux = np.squeeze(_to_np(source_flux))
    forbidden = np.squeeze(_to_np(forbidden_mask)).astype(float)
    leaked = np.squeeze(_to_np(forbidden_source_flux))

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2))
    imshow_tensor(axes[0], obs, cmap="gray")
    try:
        axes[0].contour(forbidden, levels=[0.5], colors="red", linewidths=0.9)
    except Exception:
        pass
    axes[0].set_title("observation + forbidden")

    im1 = imshow_tensor(axes[1], flux, cmap="magma")
    axes[1].set_title("amplitude-scaled positive\npre-PSF source flux")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    imshow_tensor(axes[2], forbidden, cmap="gray", vmin=0.0, vmax=1.0)
    axes[2].set_title(f"forbidden mask ({int(np.rint(forbidden).sum())} px)")

    im3 = imshow_tensor(axes[3], leaked, cmap="magma")
    axes[3].set_title(
        "penalized forbidden flux\n"
        f"sum={float(np.nansum(leaked)):.4g}"
    )
    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plane_suffix = "" if plane_index is None else f" | source plane {int(plane_index)}"
    fig.suptitle(f"{regularizer_name}:{diagnostic_id}{plane_suffix}")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return str(output_path)


def render_spatial_regularizer_diagnostic(
    output_path,
    *,
    field,
    raw_penalty,
    spatial_weights,
    regularizer_mask,
    effective_support,
    weighted_penalty,
    raw_penalty_sum,
    weighted_penalty_sum,
    support_fraction,
    loss_fraction_50,
    loss_fraction_90,
    effective_weight,
    base_weight,
    pixel_scale_weight_factor,
    final_multiplier,
    penalty_type,
    norm,
    spatial_mode,
    regularizer_name,
    diagnostic_id,
    channel_index=None,
):
    """Render exact production tensors for a final spatial regularizer.

    Scientific preparation belongs to ``SpatialRegularizer`` and the operator.
    This function only renders the supplied field, raw penalty, support weights,
    and final weighted loss density.  It also writes the same payload to a
    sibling NPZ for quantitative comparisons across regularizer-weight sweeps.
    """
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = output_path.with_suffix(".npz")

    field_np = np.squeeze(_to_np(field))
    raw_np = np.squeeze(_to_np(raw_penalty))
    spatial_np = np.squeeze(_to_np(spatial_weights))
    mask_np = np.squeeze(_to_np(regularizer_mask))
    support_np = np.squeeze(_to_np(effective_support))
    weighted_np = np.squeeze(_to_np(weighted_penalty))

    raw_sum = float(np.asarray(_to_np(raw_penalty_sum)).reshape(-1)[0])
    weighted_sum = float(np.asarray(_to_np(weighted_penalty_sum)).reshape(-1)[0])
    support_frac = float(np.asarray(_to_np(support_fraction)).reshape(-1)[0])
    f50 = float(np.asarray(_to_np(loss_fraction_50)).reshape(-1)[0])
    f90 = float(np.asarray(_to_np(loss_fraction_90)).reshape(-1)[0])

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.4))
    im0 = imshow_tensor(axes[0], field_np, cmap="gray")
    axes[0].set_title("final physical field")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = imshow_tensor(axes[1], raw_np, cmap="magma")
    axes[1].set_title(f"raw {penalty_type}/{norm} penalty\nsum={raw_sum:.4g}")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = imshow_tensor(axes[2], support_np, cmap="viridis")
    axes[2].set_title(
        "effective spatial support\n"
        f"nonzero={100.0 * support_frac:.1f}%"
    )
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    im3 = imshow_tensor(axes[3], weighted_np, cmap="magma")
    axes[3].set_title(
        "actual weighted loss density\n"
        f"sum={weighted_sum:.4g}"
    )
    fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    channel_suffix = "" if channel_index is None else f" | channel {int(channel_index)}"
    fig.suptitle(
        f"{regularizer_name}:{diagnostic_id}{channel_suffix} | mode={spatial_mode} | "
        f"base w={float(base_weight):g}, pixel-scale x{float(pixel_scale_weight_factor):g}, "
        f"final schedule/stage x{float(final_multiplier):g}, effective w={float(effective_weight):g} | "
        f"50% loss from {100.0 * f50:.2f}% px, 90% from {100.0 * f90:.2f}% px"
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    np.savez_compressed(
        npz_path,
        field=field_np,
        raw_penalty=raw_np,
        spatial_weights=spatial_np,
        regularizer_mask=mask_np,
        effective_support=support_np,
        weighted_penalty=weighted_np,
        raw_penalty_sum=np.asarray(raw_sum),
        weighted_penalty_sum=np.asarray(weighted_sum),
        support_fraction=np.asarray(support_frac),
        loss_fraction_50=np.asarray(f50),
        loss_fraction_90=np.asarray(f90),
        base_weight=np.asarray(float(base_weight)),
        pixel_scale_weight_factor=np.asarray(float(pixel_scale_weight_factor)),
        final_multiplier=np.asarray(float(final_multiplier)),
        effective_weight=np.asarray(float(effective_weight)),
        penalty_type=np.asarray(str(penalty_type)),
        norm=np.asarray(str(norm)),
        spatial_mode=np.asarray(str(spatial_mode)),
    )
    return str(output_path), str(npz_path)


def _radial_bin_edges_from_centers(radius_pixels):
    """Return display bin edges from ordered radial-bin representative radii.

    The production loss owns the bin assignment.  These edges are used only
    to shade the corresponding bins in a 1-D diagnostic and never feed back
    into inference.
    """
    radius = np.asarray(radius_pixels, dtype=float).reshape(-1)
    if radius.size == 0:
        return np.empty(0, dtype=float)
    if radius.size == 1:
        width = max(abs(float(radius[0])) * 0.05, 0.5)
        return np.asarray([max(0.0, radius[0] - width), radius[0] + width])

    edges = np.empty(radius.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (radius[:-1] + radius[1:])
    edges[0] = radius[0] - 0.5 * (radius[1] - radius[0])
    edges[-1] = radius[-1] + 0.5 * (radius[-1] - radius[-2])
    edges[0] = max(0.0, float(edges[0]))
    return edges


def _regularized_radius_spans(radius_pixels, target_bin_coverage):
    """Return contiguous display spans for bins touched by the target mask."""
    radius = np.asarray(radius_pixels, dtype=float).reshape(-1)
    coverage = np.asarray(target_bin_coverage, dtype=float).reshape(-1)
    if radius.size != coverage.size:
        raise ValueError("radius_pixels and target_bin_coverage must have equal length")
    active = np.isfinite(radius) & np.isfinite(coverage) & (coverage > 0.0)
    if not np.any(active):
        return np.empty((0, 2), dtype=float)
    edges = _radial_bin_edges_from_centers(radius)
    spans = []
    start = None
    for i, is_active in enumerate(active):
        if is_active and start is None:
            start = i
        if start is not None and (not is_active or i == active.size - 1):
            end = i if is_active and i == active.size - 1 else i - 1
            spans.append((float(edges[start]), float(edges[end + 1])))
            start = None
    return np.asarray(spans, dtype=float)


def render_lens_light_radial_baseline_diagnostic(
    output_path,
    *,
    radius_pixels,
    current_profile,
    raw_reference_profile,
    effective_baseline_profile,
    lower_threshold,
    upper_threshold,
    direct_valid_bins,
    supported_bins,
    target_bin_coverage,
    baseline_reference,
    current_lens_light,
    target_mask,
    baseline_mask,
    regularizer_name,
    diagnostic_id,
    baseline_reference_name,
    pixel_scale_arcsec=None,
    baseline_profile_evaluation="bin_constant",
    profile_knot_radius_pixels=None,
    evaluated_baseline_image=None,
    evaluated_lower_threshold_image=None,
    evaluated_upper_threshold_image=None,
    continuous_radius_image=None,
):
    """Render the exact final radial baseline used by the loss.

    Spatial mask/reference images are intentionally kept in the dedicated mask
    and MGE-geometry diagnostics.  This artifact owns only the radial quantities
    so the scientifically relevant outer profile is not compressed beside image
    panels.  Log scaling is display-only; the saved NPZ retains exact values.
    """
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    radius = np.squeeze(_to_np(radius_pixels)).reshape(-1)
    profile_radius = radius if profile_knot_radius_pixels is None else np.squeeze(_to_np(profile_knot_radius_pixels)).reshape(-1)
    current = np.squeeze(_to_np(current_profile)).reshape(-1)
    raw_reference = np.squeeze(_to_np(raw_reference_profile)).reshape(-1)
    effective = np.squeeze(_to_np(effective_baseline_profile)).reshape(-1)
    lower = np.squeeze(_to_np(lower_threshold)).reshape(-1)
    upper = np.squeeze(_to_np(upper_threshold)).reshape(-1)
    direct_valid = np.squeeze(_to_np(direct_valid_bins)).reshape(-1).astype(bool)
    supported = np.squeeze(_to_np(supported_bins)).reshape(-1).astype(bool)
    coverage = np.squeeze(_to_np(target_bin_coverage)).reshape(-1)

    fig, ax = plt.subplots(1, 1, figsize=(8.6, 5.4))
    series = (
        (current, "final lens-light profile", "-", 2.0),
        (raw_reference, "raw reference profile", "-", 1.5),
        (effective, "effective baseline in loss", "-", 2.0),
        (lower, "hole threshold B-margin", "--", 1.1),
        (upper, "clump threshold B+margin+floor", "--", 1.1),
    )
    positive_seen = False
    for values, label, linestyle, linewidth in series:
        values = np.asarray(values, dtype=float)
        plot_radius = radius if label == "final lens-light profile" else profile_radius
        valid = np.isfinite(plot_radius) & np.isfinite(values) & (values > 0.0)
        if not np.any(valid):
            continue
        positive_seen = True
        ax.plot(
            plot_radius[valid], values[valid], label=label,
            linestyle=linestyle, linewidth=linewidth,
        )

    regularized_spans = _regularized_radius_spans(radius, coverage)
    for span_index, (r_lo, r_hi) in enumerate(regularized_spans):
        ax.axvspan(
            r_lo, r_hi, alpha=0.12,
            label="regularized target-bin range" if span_index == 0 else None,
            zorder=0,
        )

    target_bins = (coverage > 0) & np.isfinite(effective) & (effective > 0.0)
    if target_bins.any():
        positive_seen = True
        ax.scatter(
            profile_radius[target_bins],
            effective[target_bins],
            s=20.0 + 140.0 * coverage[target_bins]
            / max(float(np.nanmax(coverage[target_bins])), 1.0e-12),
            facecolors="none",
            edgecolors="black",
            linewidths=0.7,
            label="target-bin coverage",
        )
    if positive_seen:
        ax.set_yscale("log")
    else:
        ax.text(
            0.5, 0.5, "No positive finite radial-profile values to show on log scale",
            transform=ax.transAxes, ha="center", va="center",
        )

    ax.set_xlabel("radius [pixels]")
    ax.set_ylabel("physical lens light")
    ax.grid(alpha=0.2)
    if ax.lines or ax.collections:
        ax.legend(fontsize=8)
    ax.set_title(
        f"{regularizer_name}:{diagnostic_id} | {baseline_reference_name}, {baseline_profile_evaluation}"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    npz_path = output_path.with_suffix(".npz")
    save_payload = {
        "radius_pixels": radius,
        "current_profile": current,
        "raw_reference_profile": raw_reference,
        "effective_baseline_profile": effective,
        "lower_threshold": lower,
        "upper_threshold": upper,
        "direct_valid_bins": direct_valid.astype(np.uint8),
        "supported_bins": supported.astype(np.uint8),
        "target_bin_coverage": coverage,
        "regularized_bin_mask": (coverage > 0.0).astype(np.uint8),
        "regularized_radius_spans_pixels": regularized_spans,
    }
    save_payload["baseline_profile_evaluation"] = np.asarray(baseline_profile_evaluation)
    save_payload["profile_knot_radius_pixels"] = profile_radius
    for name, value in (("evaluated_baseline_image", evaluated_baseline_image),
                        ("evaluated_lower_threshold_image", evaluated_lower_threshold_image),
                        ("evaluated_upper_threshold_image", evaluated_upper_threshold_image),
                        ("continuous_radius_image", continuous_radius_image)):
        if value is not None:
            save_payload[name] = _to_np(value)
    if pixel_scale_arcsec is not None:
        scale = float(pixel_scale_arcsec)
        save_payload["radius_arcsec"] = radius * scale
        save_payload["regularized_radius_spans_arcsec"] = regularized_spans * scale
    np.savez_compressed(npz_path, **save_payload)
    return str(output_path), str(npz_path)


def render_central_exclusion_spatial_diagnostic(
    output_path,
    *,
    kappa,
    kappa_gradient_support,
    source_measurement,
    central_image_mask,
    observation,
    model,
    data_gradient_kappa,
    regularizer_gradient_kappa_raw,
    regularizer_gradient_kappa_effective,
    observation_center_image_yx,
    observation_center_kappa_yx,
    support_center_kappa_yx,
    support_full_radius_pixels,
    support_zero_radius_pixels,
    kappa_pixel_scale_arcsec,
    raw_central_core_mask=None,
    observed_arc_mask=None,
    loss_density=None,
    kappa_gradient_support_mode="full",
    fitted_light_center_image_yx=None,
    center_source=None,
    center_search_radius_pixels=None,
    core_radius_pixels=None,
    source_floor_mode="absolute",
    source_floor_absolute=0.0,
    source_floor_relative_arc_peak=0.0,
    effective_source_floor=None,
    source_floor_reference_peak=None,
    regularizer_weight=None,
    effective_stage_multiplier=1.0,
    penalty_type=None,
    normalize_by_mask=None,
    mask_mode=None,
    source_field_domain="post_psf",
    kappa_gradient_policy="raw",
    kappa_gradient_gaussian_sigma_pixels=None,
    profile_center_update_mode=None,
    profile_center_kappa_yx=None,
    profile_basis=None,
    profile_reference_stage=None,
    profile_reference_outer_iter=None,
    profile_center_search_radius_pixels=None,
    profile_center_smoothing_sigma_pixels=None,
    profile_full_radius_pixels=None,
    profile_zero_radius_pixels=None,
    profile_projection_coefficient=None,
    regularizer_name="central_lensed_source_exclusion",
    diagnostic_id="central_kappa_exclusion",
):
    """Render central-exclusion geometry, fit, and raw/effective kappa gradients."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.lines import Line2D

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def img2d(value):
        arr = np.squeeze(_to_np(value))
        if arr.ndim == 3:
            arr = np.nanmean(arr, axis=0)
        if arr.ndim != 2:
            raise ValueError(f"central-exclusion diagnostic expects 2D image-like tensors, got {arr.shape}")
        return arr

    def center2(value):
        if value is None:
            return None
        arr = np.asarray(_to_np(value), dtype=float).reshape(-1, 2)
        return arr[0]

    def signed_limit(arr):
        finite = np.abs(arr[np.isfinite(arr)])
        if not finite.size:
            return 1.0
        vmax = float(np.nanpercentile(finite, 99.0))
        return max(vmax, 1.0e-12)

    kappa_np = img2d(kappa)
    support_np = img2d(kappa_gradient_support)
    source_np = img2d(source_measurement)
    effective_mask_np = img2d(central_image_mask)
    raw_core_np = effective_mask_np.copy() if raw_central_core_mask is None else img2d(raw_central_core_mask)
    arc_np = np.zeros_like(effective_mask_np) if observed_arc_mask is None else img2d(observed_arc_mask)
    loss_density_np = np.abs(source_np) * effective_mask_np if loss_density is None else img2d(loss_density)
    obs_np = img2d(observation)
    model_np = img2d(model)
    residual_np = obs_np - model_np
    data_grad_signed_np = img2d(data_gradient_kappa)
    raw_grad_np = img2d(regularizer_gradient_kappa_raw)
    effective_grad_np = img2d(regularizer_gradient_kappa_effective)
    delta_grad_np = effective_grad_np - raw_grad_np
    profile_basis_np = None if profile_basis is None else img2d(profile_basis)

    obs_img_yx = center2(observation_center_image_yx)
    obs_k_yx = center2(observation_center_kappa_yx)
    support_yx = center2(support_center_kappa_yx)
    profile_yx = center2(profile_center_kappa_yx)
    light_yx = center2(fitted_light_center_image_yx)
    offset_pix = float(np.hypot(*(support_yx - obs_k_yx))) if support_yx is not None else 0.0
    offset_arcsec = offset_pix * float(kappa_pixel_scale_arcsec)
    profile_offset_pix = (
        float(np.hypot(*(profile_yx - obs_k_yx)))
        if profile_yx is not None and obs_k_yx is not None
        else np.nan
    )

    raw_bool = raw_core_np > 0.0
    eff_bool = effective_mask_np > 0.0
    arc_bool = arc_np > 0.0
    active_pixels = int(np.count_nonzero(eff_bool))
    raw_pixels = int(np.count_nonzero(raw_bool))
    arc_removed_pixels = int(np.count_nonzero(raw_bool & arc_bool))
    arc_overlap_pixels = int(np.count_nonzero(eff_bool & arc_bool))
    light_offset_pixels = None
    if light_yx is not None and obs_img_yx is not None:
        light_offset_pixels = float(np.hypot(*(light_yx - obs_img_yx)))

    source_floor_mode_norm = str(source_floor_mode or "absolute").strip().lower()
    source_field_domain_norm = str(source_field_domain or "post_psf").strip().lower()
    gradient_policy_norm = str(kappa_gradient_policy or "raw").strip().lower()
    profile_update_norm = "" if profile_center_update_mode is None else str(profile_center_update_mode)
    effective_floor_np = (
        np.asarray([float(source_floor_absolute)], dtype=float)
        if effective_source_floor is None
        else np.asarray(_to_np(effective_source_floor), dtype=float).reshape(-1)
    )
    reference_peak_np = (
        np.asarray([], dtype=float)
        if source_floor_reference_peak is None
        else np.asarray(_to_np(source_floor_reference_peak), dtype=float).reshape(-1)
    )
    projection_np = (
        np.asarray([], dtype=float)
        if profile_projection_coefficient is None
        else np.asarray(_to_np(profile_projection_coefficient), dtype=float).reshape(-1)
    )
    effective_floor_display = float(np.nanmax(effective_floor_np)) if effective_floor_np.size else float(source_floor_absolute)
    reference_peak_display = float(np.nanmax(reference_peak_np)) if reference_peak_np.size else np.nan
    if source_floor_mode_norm == "relative_arc_peak":
        floor_desc = (
            f"floor={100.0 * float(source_floor_relative_arc_peak):g}% arc peak "
            f"({effective_floor_display:.3g}; arc peak={reference_peak_display:.3g})"
        )
    else:
        floor_desc = f"absolute floor={effective_floor_display:.3g}"

    fig, axes = plt.subplots(4, 3, figsize=(14.6, 17.0))

    # A1: image-plane definition stays observation-centred for all gradient policies.
    ax = axes[0, 0]
    im = imshow_tensor(ax, obs_np, cmap="gray")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    if np.any(arc_bool):
        ax.contour(arc_bool.astype(float), levels=[0.5], linewidths=1.2, linestyles="--")
    if np.any(raw_bool):
        ax.contour(raw_bool.astype(float), levels=[0.5], linewidths=1.1, linestyles=":")
    if np.any(eff_bool):
        ax.contour(eff_bool.astype(float), levels=[0.5], linewidths=1.5)
    if obs_img_yx is not None:
        ax.scatter([obs_img_yx[1]], [obs_img_yx[0]], marker="x", s=70, linewidths=1.5)
    grid_yx = np.asarray([(obs_np.shape[0] - 1) / 2.0, (obs_np.shape[1] - 1) / 2.0])
    ax.scatter([grid_yx[1]], [grid_yx[0]], marker="+", s=55, linewidths=1.2)
    if light_yx is not None:
        ax.scatter([light_yx[1]], [light_yx[0]], marker="o", facecolors="none", s=60, linewidths=1.2)
    handles = []
    if np.any(arc_bool):
        handles.append(Line2D([0], [0], linestyle="--", label="observed arc"))
    if np.any(raw_bool):
        handles.append(Line2D([0], [0], linestyle=":", label="raw r≤core"))
    if np.any(eff_bool):
        handles.append(Line2D([0], [0], linestyle="-", label="effective mask"))
    handles.append(Line2D([0], [0], marker="x", linestyle="None", label="observation centre"))
    handles.append(Line2D([0], [0], marker="+", linestyle="None", label="grid centre"))
    if light_yx is not None:
        handles.append(Line2D([0], [0], marker="o", markerfacecolor="none", linestyle="None", label="fitted light centre"))
    ax.legend(handles=handles, fontsize=7, loc="best")
    ax.set_title("Observation + fixed exclusion geometry")

    ax = axes[0, 1]
    im = imshow_tensor(ax, source_np, cmap="magma")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    if np.any(eff_bool):
        ax.contour(eff_bool.astype(float), levels=[0.5], linewidths=1.3)
    ax.set_title(f"Central-loss source field ({source_field_domain_norm})\n{floor_desc}")

    ax = axes[0, 2]
    im = imshow_tensor(ax, effective_mask_np, cmap="viridis", vmin=0.0, vmax=max(float(np.nanmax(effective_mask_np)), 1.0))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax.set_title(f"Effective exclusion mask\nactive={active_pixels} | arc removed={arc_removed_pixels} | overlap={arc_overlap_pixels}")

    # B1: physical kappa plus either historical support or the new profile basis.
    ax = axes[1, 0]
    im = imshow_tensor(ax, kappa_np, cmap="viridis")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    support_mode = str(kappa_gradient_support_mode or "full").strip().lower()
    if obs_k_yx is not None:
        ax.scatter([obs_k_yx[1]], [obs_k_yx[0]], marker="+", s=70, linewidths=1.4, label="observation centre")
    if gradient_policy_norm == "profile_mode":
        if profile_yx is not None:
            ax.scatter([profile_yx[1]], [profile_yx[0]], marker="x", s=70, linewidths=1.4, label="profile centre")
            for radius, ls, label in (
                (profile_full_radius_pixels, "--", "profile full"),
                (profile_zero_radius_pixels, ":", "profile zero"),
            ):
                if radius is not None:
                    ax.add_patch(patches.Circle((profile_yx[1], profile_yx[0]), radius=float(radius), fill=False, linestyle=ls, linewidth=1.2, label=label))
        if profile_basis_np is not None and np.nanmax(np.abs(profile_basis_np)) > 0.0:
            levels = [0.25, 0.5, 0.75]
            scale = float(np.nanmax(np.abs(profile_basis_np)))
            ax.contour(np.abs(profile_basis_np) / scale, levels=levels, linewidths=0.8)
        ax.set_title(f"κ + frozen-profile geometry\ncentre={profile_update_norm or 'unspecified'}")
        ax.legend(fontsize=7, loc="best")
    elif support_mode != "full":
        if support_yx is not None:
            ax.scatter([support_yx[1]], [support_yx[0]], marker="x", s=70, linewidths=1.4, label="κ-support centre")
            for radius, ls, label in (
                (float(support_full_radius_pixels), "--", "full support"),
                (float(support_zero_radius_pixels), ":", "zero-support boundary"),
            ):
                ax.add_patch(patches.Circle((support_yx[1], support_yx[0]), radius=radius, fill=False, linestyle=ls, linewidths=1.2, label=label))
        if np.any(np.isfinite(support_np)):
            levels = [v for v in (0.01, 0.5, 0.99) if np.nanmin(support_np) < v < np.nanmax(support_np)]
            if levels:
                ax.contour(support_np, levels=levels, linewidths=0.8)
        ax.set_title("κ + historical localized-gradient support")
        ax.legend(fontsize=7, loc="best")
    else:
        ax.set_title("κ reconstruction | full κ support")

    ax = axes[1, 1]
    im = imshow_tensor(ax, model_np, cmap="gray")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax.set_title("Final forward model")

    ax = axes[1, 2]
    vmax = signed_limit(residual_np)
    im = imshow_tensor(ax, residual_np, cmap="bwr", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax.set_title("Observation − model")

    # C: scalar objective plus magnitudes of the data and effective central directions.
    ax = axes[2, 0]
    im = imshow_tensor(ax, loss_density_np, cmap="magma")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax.set_title("Central-regularizer loss density")

    ax = axes[2, 1]
    im = imshow_tensor(ax, np.abs(data_grad_signed_np), cmap="magma")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax.set_title("|∂Ldata / ∂κphys|")

    ax = axes[2, 2]
    im = imshow_tensor(ax, np.abs(effective_grad_np), cmap="magma")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax.set_title("|∂Lcentral, effective / ∂κphys|")

    # D: signed causal view. Gradient descent increases kappa where these values are negative.
    for ax, arr, title in (
        (axes[3, 0], raw_grad_np, "Signed raw central κ gradient"),
        (axes[3, 1], effective_grad_np, "Signed effective central κ gradient"),
        (axes[3, 2], delta_grad_np, "Policy delta: effective − raw"),
    ):
        vmax = signed_limit(arr)
        im = imshow_tensor(ax, arr, cmap="bwr", vmin=-vmax, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_title(title)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    centre_desc = str(center_source or "observation_center")
    if center_search_radius_pixels is not None:
        centre_desc += f" / search≤{float(center_search_radius_pixels):g}px"
    radius_desc = "?" if core_radius_pixels is None else f"{float(core_radius_pixels):g}px"
    weight_desc = "?" if regularizer_weight is None else f"{float(regularizer_weight):g}"
    light_desc = "" if light_offset_pixels is None else f" | light-centre Δ={light_offset_pixels:.2f}px"
    mask_mode_norm = str(mask_mode or "none").strip().lower()
    geometry_desc = "core × outside-arc" if mask_mode_norm == "outside_arc" else "core support"
    if gradient_policy_norm == "gaussian_lowpass":
        policy_desc = f"gaussian σ={float(kappa_gradient_gaussian_sigma_pixels):g} κpx"
    elif gradient_policy_norm == "profile_mode":
        proj = float(projection_np[0]) if projection_np.size else np.nan
        policy_desc = (
            f"profile {profile_update_norm or '?'} r={profile_full_radius_pixels:g}→{profile_zero_radius_pixels:g} κpx "
            f"| centre Δ={profile_offset_pix:.2f}px | coeff={proj:.3g}"
        )
    else:
        policy_desc = "raw κ gradient"
    fig.suptitle(
        f"{regularizer_name} [{diagnostic_id}]\n"
        f"image centre={centre_desc} | core r≤{radius_desc} | {geometry_desc} | field={source_field_domain_norm} | "
        f"{penalty_type or 'loss'} | {floor_desc} | w={weight_desc} × stage={float(effective_stage_multiplier):g} | "
        f"policy={policy_desc}{light_desc}",
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.945))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    npz_path = output_path.with_suffix(".npz")
    np.savez_compressed(
        npz_path,
        kappa=kappa_np,
        kappa_gradient_support=support_np,
        source_measurement=source_np,
        source_field_domain=np.asarray(source_field_domain_norm),
        raw_central_core_mask=raw_core_np,
        observed_arc_mask=arc_np,
        central_image_mask=effective_mask_np,
        effective_exclusion_mask=effective_mask_np,
        loss_density=loss_density_np,
        observation=obs_np,
        model=model_np,
        residual=residual_np,
        data_gradient_kappa=data_grad_signed_np,
        regularizer_gradient_kappa_raw=raw_grad_np,
        regularizer_gradient_kappa_effective=effective_grad_np,
        regularizer_gradient_kappa_delta=delta_grad_np,
        observation_center_image_yx=obs_img_yx,
        observation_center_kappa_yx=obs_k_yx,
        support_center_kappa_yx=support_yx,
        profile_center_kappa_yx=(np.asarray([], dtype=float) if profile_yx is None else profile_yx),
        profile_basis=(np.asarray([], dtype=float) if profile_basis_np is None else profile_basis_np),
        fitted_light_center_image_yx=(np.asarray([], dtype=float) if light_yx is None else light_yx),
        support_center_offset_pixels=np.asarray(offset_pix),
        support_center_offset_arcsec=np.asarray(offset_arcsec),
        profile_center_offset_pixels=np.asarray(profile_offset_pix),
        fitted_light_center_offset_pixels=np.asarray(np.nan if light_offset_pixels is None else light_offset_pixels),
        support_full_radius_pixels=np.asarray(float(support_full_radius_pixels)),
        support_zero_radius_pixels=np.asarray(float(support_zero_radius_pixels)),
        kappa_gradient_support_mode=np.asarray(support_mode),
        kappa_gradient_policy=np.asarray(gradient_policy_norm),
        kappa_gradient_gaussian_sigma_pixels=np.asarray(np.nan if kappa_gradient_gaussian_sigma_pixels is None else float(kappa_gradient_gaussian_sigma_pixels)),
        profile_center_update_mode=np.asarray(profile_update_norm),
        profile_center_search_radius_pixels=np.asarray(np.nan if profile_center_search_radius_pixels is None else float(profile_center_search_radius_pixels)),
        profile_center_smoothing_sigma_pixels=np.asarray(np.nan if profile_center_smoothing_sigma_pixels is None else float(profile_center_smoothing_sigma_pixels)),
        profile_full_radius_pixels=np.asarray(np.nan if profile_full_radius_pixels is None else float(profile_full_radius_pixels)),
        profile_zero_radius_pixels=np.asarray(np.nan if profile_zero_radius_pixels is None else float(profile_zero_radius_pixels)),
        profile_reference_stage=np.asarray("" if profile_reference_stage is None else str(profile_reference_stage)),
        profile_reference_outer_iter=np.asarray(-1 if profile_reference_outer_iter is None else int(profile_reference_outer_iter)),
        profile_projection_coefficient=projection_np,
        center_source=np.asarray(str(center_source or "observation_center")),
        center_description=np.asarray(centre_desc),
        center_search_radius_pixels=np.asarray(np.nan if center_search_radius_pixels is None else float(center_search_radius_pixels)),
        core_radius_pixels=np.asarray(np.nan if core_radius_pixels is None else float(core_radius_pixels)),
        source_floor_mode=np.asarray(source_floor_mode_norm),
        source_floor_absolute=np.asarray(float(source_floor_absolute)),
        source_floor_relative_arc_peak=np.asarray(float(source_floor_relative_arc_peak)),
        effective_source_floor=effective_floor_np,
        source_floor_reference_peak=reference_peak_np,
        regularizer_weight=np.asarray(np.nan if regularizer_weight is None else float(regularizer_weight)),
        effective_stage_multiplier=np.asarray(float(effective_stage_multiplier)),
        penalty_type=np.asarray("" if penalty_type is None else str(penalty_type)),
        normalize_by_mask=np.asarray(bool(normalize_by_mask)),
        mask_mode=np.asarray(mask_mode_norm),
        raw_core_pixel_count=np.asarray(raw_pixels),
        active_core_pixel_count=np.asarray(active_pixels),
        arc_removed_pixel_count=np.asarray(arc_removed_pixels),
        arc_overlap_pixel_count=np.asarray(arc_overlap_pixels),
    )
    return str(output_path), str(npz_path)

def render_central_exclusion_trajectory_diagnostic(
    output_path,
    *,
    prior_flux,
    endpoint_flux,
    prior_kappa_mean_r1,
    prior_kappa_mean_r2,
    prior_kappa_mean_r4,
    endpoint_kappa_mean_r1,
    endpoint_kappa_mean_r2,
    endpoint_kappa_mean_r4,
    prior_center_offset_pixels,
    endpoint_center_offset_pixels,
    prior_label,
    endpoint_label,
):
    """Plot causal central-image observables from canonical recorded sampler states."""
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        name: np.asarray(_to_np(value), dtype=float).reshape(-1)
        for name, value in {
            "prior_flux": prior_flux,
            "endpoint_flux": endpoint_flux,
            "prior_kappa_mean_r1": prior_kappa_mean_r1,
            "prior_kappa_mean_r2": prior_kappa_mean_r2,
            "prior_kappa_mean_r4": prior_kappa_mean_r4,
            "endpoint_kappa_mean_r1": endpoint_kappa_mean_r1,
            "endpoint_kappa_mean_r2": endpoint_kappa_mean_r2,
            "endpoint_kappa_mean_r4": endpoint_kappa_mean_r4,
            "prior_center_offset_pixels": prior_center_offset_pixels,
            "endpoint_center_offset_pixels": endpoint_center_offset_pixels,
        }.items()
    }
    n = min(v.size for v in arrays.values())
    step = np.arange(n)
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4))
    axes[0].plot(step, arrays["prior_flux"][:n], marker="o", markersize=2.5, label=prior_label)
    axes[0].plot(step, arrays["endpoint_flux"][:n], marker="o", markersize=2.5, label=endpoint_label)
    axes[0].set_title("Central physical source-only flux")
    axes[0].set_xlabel("recorded outer step"); axes[0].set_ylabel("L1 flux in fixed image aperture")
    axes[0].grid(alpha=0.2); axes[0].legend(fontsize=8)

    for radius, suffix in ((1, "r1"), (2, "r2"), (4, "r4")):
        axes[1].plot(step, arrays[f"prior_kappa_mean_{suffix}"][:n], linewidth=1.4, label=f"{prior_label} <κ> r≤{radius}")
        axes[1].plot(step, arrays[f"endpoint_kappa_mean_{suffix}"][:n], linestyle="--", linewidth=1.2, label=f"{endpoint_label} <κ> r≤{radius}")
    axes[1].set_title("κ core normalization around dynamic support centre")
    axes[1].set_xlabel("recorded outer step"); axes[1].set_ylabel("mean κ")
    axes[1].grid(alpha=0.2); axes[1].legend(fontsize=6.8, ncol=2)

    axes[2].plot(step, arrays["prior_center_offset_pixels"][:n], marker="o", markersize=2.5, label=prior_label)
    axes[2].plot(step, arrays["endpoint_center_offset_pixels"][:n], marker="o", markersize=2.5, label=endpoint_label)
    axes[2].set_title("κ-support centre offset from observation centre")
    axes[2].set_xlabel("recorded outer step"); axes[2].set_ylabel("κ pixels")
    axes[2].grid(alpha=0.2); axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return str(output_path)


def render_lens_light_pointwise_baseline_diagnostic(output_path, *, baseline_reference_image,
        current_lens_light_image, target_mask, lower_threshold_image, upper_threshold_image,
        mode="pointwise_mge"):
    """Render and persist the authoritative pixel reference without radial compression."""
    import matplotlib.pyplot as plt
    path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
    baseline = np.squeeze(_to_np(baseline_reference_image))
    current = np.squeeze(_to_np(current_lens_light_image))
    target = np.squeeze(_to_np(target_mask)) > 0
    difference = 100*(current-baseline)/np.maximum(np.abs(baseline), 1e-12)
    fig, axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
    scale = max(float(np.max(baseline[target])) if target.any() else 0.,
                float(np.max(current[target])) if target.any() else 0., 1e-12)
    for j,(value,title) in enumerate(zip((baseline,current,difference),
            ("Pointwise fitted MGE", "Reconstructed lens light", "(Light-reference)/reference (%)"))):
        artist = imshow_tensor(axes[j], np.where(target,value,np.nan),
            cmap="RdBu_r" if j==2 else "viridis", vmin=-20 if j==2 else 0,
            vmax=20 if j==2 else scale)
        axes[j].set_title(title);fig.colorbar(artist,ax=axes[j],shrink=.8)
    fig.savefig(path,dpi=150);plt.close(fig)
    np.savez_compressed(path.with_suffix(".npz"), mode=np.asarray(mode),
        baseline_reference_image=_to_np(baseline_reference_image),
        current_lens_light_image=_to_np(current_lens_light_image),target_mask=_to_np(target_mask),
        lower_threshold_image=_to_np(lower_threshold_image), upper_threshold_image=_to_np(upper_threshold_image))
    return str(path),str(path.with_suffix(".npz"))
