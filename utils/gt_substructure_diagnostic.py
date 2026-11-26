"""Saved human-facing diagnostics for deterministic GT substructure injection."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from utils.plot_orientation import imshow_tensor
import torch

from utils.gt_substructure import xy_arcsec_to_pixel_yx


def _safe_array(tensor, sample_index):
    if tensor is None:
        return None
    return tensor[sample_index, 0].detach().cpu().numpy()


def _limits(images, *, symmetric=False):
    values = np.concatenate([
        np.asarray(image)[np.isfinite(image)].reshape(-1)
        for image in images
        if image is not None and np.asarray(image).size
    ])
    if values.size == 0:
        return None, None
    if symmetric:
        vmax = float(np.percentile(np.abs(values), 99.5))
        return (-max(vmax, 1.0e-12), max(vmax, 1.0e-12))
    lo, hi = np.percentile(values, [0.5, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(values.min()), float(values.max())
    return float(lo), float(hi)


def _show(ax, image, title, *, vmin=None, vmax=None, cmap=None):
    if image is None:
        ax.set_axis_off()
        ax.set_title(title)
        return
    cmap_obj = copy.copy(plt.get_cmap(cmap))
    cmap_obj.set_bad(color="0.65")
    im = imshow_tensor(ax, image, vmin=vmin, vmax=vmax, cmap=cmap_obj)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)


def _overlay_kappa_geometry(ax, *, result, operator, sample_index):
    shape_hw = result.convergence.shape[-2:]
    fov = float(operator.kappa_fov)
    center_xy = result.metadata["lens_center_xy_arcsec_by_sample"][sample_index]
    cy, cx = xy_arcsec_to_pixel_yx(center_xy, shape_hw, fov)
    scale = float(operator.kappa_pixel_scale)
    central_r = float(result.metadata["central_radius_arcsec"]) / scale
    host_er_arcsec = float(
        result.metadata["host_einstein_radius_fixed_host_center_arcsec"][sample_index]
    )
    injected_er_arcsec = float(
        result.metadata["injected_einstein_radius_fixed_host_center_arcsec"][sample_index]
    )
    delta_er_arcsec = float(
        result.metadata["delta_einstein_radius_fixed_host_center_arcsec"][sample_index]
    )
    fractional_delta = result.metadata[
        "fractional_delta_einstein_radius_fixed_host_center"
    ][sample_index]
    host_er = host_er_arcsec / scale
    injected_er = injected_er_arcsec / scale
    ax.add_patch(
        Circle(
            (cx, cy),
            central_r,
            fill=False,
            linewidth=1.2,
            linestyle="--",
            label="central exclusion",
        )
    )
    if host_er > 0:
        ax.add_patch(
            Circle(
                (cx, cy),
                host_er,
                fill=False,
                linewidth=1.2,
                label=r"$\theta_{\rm E,host}$ fixed centre",
            )
        )
    if injected_er > 0:
        ax.add_patch(
            Circle(
                (cx, cy),
                injected_er,
                fill=False,
                linewidth=1.0,
                linestyle=":",
                label=r"$\theta_{\rm E,inj}$ fixed centre",
            )
        )
    ax.plot(cx, cy, marker="+", markersize=7, label="fixed host centre")
    for component in result.components:
        centers = component.metadata.get("center_xy_arcsec_by_sample", None)
        center_xy_component = (
            component.center_xy_arcsec
            if centers is None
            else tuple(float(v) for v in centers[sample_index])
        )
        sy, sx = xy_arcsec_to_pixel_yx(center_xy_component, shape_hw, fov)
        ax.plot(sx, sy, marker="x", markersize=6)
        ax.text(sx + 1.5, sy + 1.5, component.name, fontsize=7)
    fractional_text = "undefined" if fractional_delta is None else f"{float(fractional_delta):+.3%}"
    ax.text(
        0.02,
        0.02,
        (
            f"host={host_er_arcsec:.4g}\"\n"
            f"injected={injected_er_arcsec:.4g}\"\n"
            f"delta={delta_er_arcsec:+.3g}\" ({fractional_text})"
        ),
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=7,
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
    )
    ax.legend(loc="upper right", fontsize=6, frameon=True)


def _overlay_local_background_annuli(ax, *, result, sample_index):
    for component in result.components:
        mass = component.metadata.get("mass")
        if not mass:
            continue
        per_sample = mass.get("per_sample")
        sample_mass = mass if per_sample is None else per_sample[sample_index]
        normalization = sample_mass.get("normalization", {})
        background = normalization.get("local_host_background")
        if not background:
            continue
        center_y, center_x = background["center_yx_pixel"]
        for radius in (
            background["inner_radius_pixels"],
            background["outer_radius_pixels"],
        ):
            ax.add_patch(
                Circle(
                    (center_x, center_y),
                    float(radius),
                    fill=False,
                    linewidth=0.8,
                    linestyle="--",
                    color="white",
                    alpha=0.75,
                )
            )


def _actual_injected_response(component, sample_index):
    ranking = component.metadata.get("position_ranking")
    if not ranking or ranking.get("score_mode") != "source_only_local_snr":
        return None
    response = component.metadata.get("actual_injected_response")
    if not response:
        return None
    snr_values = response.get("snr_by_sample")
    dchi2_values = response.get("ideal_delta_chi2_by_sample")
    if snr_values is None or dchi2_values is None:
        return None
    return {
        "snr": float(snr_values[sample_index]),
        "ideal_delta_chi2": float(dchi2_values[sample_index]),
        "radius_pixels": float(response["radius_pixels"]),
        "scope": response.get("scope"),
    }


def _sample_actual_injected_response(result, sample_index):
    responses = []
    for component in result.components:
        response = _actual_injected_response(component, sample_index)
        if response is not None:
            responses.append((component.name, response))
    return responses


def _sample_ranked_image_positions(result, sample_index):
    """Return finite selected ranked positions in image-pixel coordinates.

    The ranked-placement metadata owns the image-plane coordinate used by the
    score map.  Reusing that coordinate keeps the marker/aperture aligned with
    the actual placement diagnostic even when image and kappa grids differ.
    """

    rows = []
    for component in result.components:
        ranking = component.metadata.get("position_ranking")
        if not ranking:
            continue
        centers = ranking.get("selected_candidate_yx_image_by_sample")
        if centers is None or sample_index >= len(centers):
            continue
        center_yx = np.asarray(centers[sample_index], dtype=np.float64)
        if center_yx.shape != (2,) or np.any(~np.isfinite(center_yx)):
            continue
        local = ranking.get("local_aperture") or {}
        radius = local.get("radius_pixels")
        radius = None if radius is None else float(radius)
        if radius is not None and (not np.isfinite(radius) or radius <= 0):
            radius = None
        rows.append((component.name, center_yx, radius))
    return rows


def _overlay_ranked_image_positions(ax, *, result, sample_index, draw_aperture=True):
    """Mark selected subhalo sky positions on image-plane diagnostics."""

    for _, center_yx, radius in _sample_ranked_image_positions(result, sample_index):
        center_y, center_x = map(float, center_yx)
        ax.plot(center_x, center_y, marker="x", color="black", ms=6, mew=1.2)
        if draw_aperture and radius is not None:
            ax.add_patch(
                Circle(
                    (center_x, center_y),
                    radius,
                    fill=False,
                    linewidth=1.0,
                    linestyle="--",
                    color="black",
                    alpha=0.85,
                )
            )


def _mass_summary_lines(result, sample_index):
    lines = []
    for component in result.components:
        mass = component.metadata.get("mass")
        if not mass:
            continue
        per_sample = mass.get("per_sample")
        sample_mass = mass if per_sample is None else per_sample[sample_index]
        normalization = sample_mass.get("normalization", {})
        ranking = component.metadata.get("position_ranking")
        if ranking:
            lines.append(
                "Placement: "
                f"{ranking['score_mode']} | "
                f"target p={ranking['target_percentile_by_sample'][sample_index]:.4g} | "
                f"achieved p={ranking['achieved_percentile_by_sample'][sample_index]:.4g} | "
                f"score={ranking['selected_score_by_sample'][sample_index]:.4g}"
            )
            actual_response = _actual_injected_response(component, sample_index)
            if actual_response is not None:
                lines.append(
                    "Actual mass response: "
                    f"local SNR={actual_response['snr']:.4g} | "
                    f"ideal Δχ²={actual_response['ideal_delta_chi2']:.4g} | "
                    f"aperture r={actual_response['radius_pixels']:.3g} px"
                )
        radius_er_values = component.metadata.get("radius_er_by_sample")
        radius_er = None if radius_er_values is None else float(radius_er_values[sample_index])
        radius_text = "n/a" if radius_er is None else f"{radius_er:.3f}"
        if normalization.get("mode") == "local_delta_kappa_peak_contrast":
            background = normalization["local_host_background"]
            contrast = (
                f"Contrast: target Δκpk/κbg={normalization['target_ratio']:.4g} | "
                f"achieved={normalization['achieved_ratio']:.4g} | "
                f"κbg={background['value']:.4g} | r/RE={radius_text}"
            )
        else:
            contrast = f"Normalization: fixed physical parameters | r/RE={radius_text}"
        if sample_mass.get("profile") == "truncated_nfw_m200":
            profile = (
                f"Profile: M200,ref={sample_mass['reference_m200_msun']:.4g} Msun | "
                f"c200={sample_mass['c200']:.4g} | τ={sample_mass['tau']:.4g}, "
                f"order={sample_mass['truncation_order']} | "
                f"Δκpk={sample_mass['peak_delta_kappa']:.4g}"
            )
            scales = (
                f"Scales: r200={sample_mass['r200_kpc']:.4g} kpc | "
                f"rs={sample_mass['scale_radius_kpc']:.4g} kpc | "
                f"rt={sample_mass['truncation_radius_kpc']:.4g} kpc | "
                f"Mtrunc,3D={sample_mass['total_truncated_3d_mass_msun']:.4g} Msun | "
                f"M2D(<{sample_mass['report_aperture_radius_kpc']:.4g} kpc)="
                f"{sample_mass['projected_mass_within_report_aperture_msun']:.4g} Msun"
            )
        else:
            profile = (
                f"Profile: {sample_mass.get('profile', 'unknown')} | "
                f"Δκpk={sample_mass.get('peak_delta_kappa', float('nan')):.4g}"
            )
            scales = (
                f"Aperture mass={sample_mass.get('resolved_aperture_mass_msun', float('nan')):.4g} Msun | "
                f"radius={sample_mass.get('aperture_radius_kpc', float('nan')):.4g} kpc"
            )
        lines.extend([f"{component.name} — {contrast}", profile, scales])
    return lines


def _tsv_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def _json_safe(value: Any):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def save_gt_substructure_diagnostic(
    *,
    output_dir,
    result,
    source_physical,
    measurement_control_clean,
    measurement_injected_clean,
    sigma,
    eval_mask,
    operator,
):
    """Save one PNG/JSON/NPZ diagnostic per GT batch item."""

    output_dir = Path(output_dir)
    saved = []
    sigma_t = torch.as_tensor(sigma, device=measurement_injected_clean.device, dtype=measurement_injected_clean.dtype)
    if sigma_t.numel() == 1:
        sigma_t = torch.full_like(measurement_injected_clean, float(sigma_t.reshape(-1)[0]))
    else:
        sigma_t = torch.broadcast_to(sigma_t, measurement_injected_clean.shape)
    valid = torch.isfinite(sigma_t) & (sigma_t > 0)
    if eval_mask is not None:
        valid &= torch.broadcast_to(torch.as_tensor(eval_mask, device=valid.device) > 0, valid.shape)
    delta_sigma = torch.where(
        valid,
        (measurement_injected_clean - measurement_control_clean) / sigma_t,
        torch.zeros_like(measurement_injected_clean),
    )

    substructure_summary_rows = []
    for b in range(int(result.convergence.shape[0])):
        sample_dir = output_dir / f"sample{b:05d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        source = _safe_array(source_physical, b)
        kappa_host = _safe_array(result.convergence_host, b)
        delta_kappa = _safe_array(result.delta_convergence, b)
        kappa_new = _safe_array(result.convergence, b)
        light_host = _safe_array(result.lens_light_host_physical, b)
        delta_light = _safe_array(result.delta_lens_light_physical, b)
        light_new = _safe_array(result.lens_light_physical, b)
        y_control = _safe_array(measurement_control_clean, b)
        y_new = _safe_array(measurement_injected_clean, b)
        dy_sigma = _safe_array(delta_sigma, b)
        valid_display = valid[b, 0].detach().cpu().numpy().astype(bool, copy=False)
        y_control_display = np.where(valid_display, y_control, np.nan)
        y_new_display = np.where(valid_display, y_new, np.nan)
        dy_sigma_display = np.where(valid_display, dy_sigma, np.nan)

        kappa_limits = _limits([kappa_host, kappa_new])
        light_limits = _limits([light_host, light_new])
        measurement_limits = _limits([y_control_display, y_new_display])
        dk_limits = _limits([delta_kappa])
        dl_limits = _limits([delta_light])
        dy_limits = _limits([dy_sigma_display], symmetric=True)

        fig = plt.figure(figsize=(22, 10), constrained_layout=True)
        grid = fig.add_gridspec(3, 5, height_ratios=(1.0, 1.0, 0.28))
        panels = [fig.add_subplot(grid[row, column]) for row in range(2) for column in range(5)]
        _show(panels[0], source, "Source GT")
        _show(panels[1], kappa_host, "Host convergence", vmin=kappa_limits[0], vmax=kappa_limits[1])
        _overlay_kappa_geometry(panels[1], result=result, operator=operator, sample_index=b)
        _overlay_local_background_annuli(panels[1], result=result, sample_index=b)
        _show(panels[2], delta_kappa, "Injected total $\\Delta\\kappa$", vmin=dk_limits[0], vmax=dk_limits[1])
        _overlay_kappa_geometry(panels[2], result=result, operator=operator, sample_index=b)
        _show(panels[3], kappa_new, "Injected convergence", vmin=kappa_limits[0], vmax=kappa_limits[1])
        _overlay_kappa_geometry(panels[3], result=result, operator=operator, sample_index=b)
        _show(panels[4], light_host, "Host lens light", vmin=light_limits[0], vmax=light_limits[1])
        _show(panels[5], delta_light, "Injected total $\\Delta L$", vmin=dl_limits[0], vmax=dl_limits[1])
        _show(panels[6], light_new, "Injected lens light", vmin=light_limits[0], vmax=light_limits[1])
        _show(panels[7], y_control_display, "Control clean measurement", vmin=measurement_limits[0], vmax=measurement_limits[1])
        _overlay_ranked_image_positions(panels[7], result=result, sample_index=b, draw_aperture=True)
        _show(panels[8], y_new_display, "Injected clean measurement", vmin=measurement_limits[0], vmax=measurement_limits[1])
        _overlay_ranked_image_positions(panels[8], result=result, sample_index=b, draw_aperture=True)
        response_rows = _sample_actual_injected_response(result, b)
        response_title = r"$(y_{inj}-y_{ctrl})/\sigma$"
        if len(response_rows) == 1:
            response_title += f"\nactual local mass SNR={response_rows[0][1]['snr']:.3g}"
        elif len(response_rows) > 1:
            response_title += "\nactual local mass SNR: " + ", ".join(
                f"{name}={response['snr']:.3g}" for name, response in response_rows
            )
        _show(
            panels[9],
            dy_sigma_display,
            response_title,
            vmin=dy_limits[0],
            vmax=dy_limits[1],
            cmap="coolwarm",
        )
        _overlay_ranked_image_positions(panels[9], result=result, sample_index=b, draw_aperture=True)
        summary_ax = fig.add_subplot(grid[2, :])
        summary_ax.set_axis_off()
        summary_lines = _mass_summary_lines(result, b)
        summary_ax.text(
            0.01,
            0.98,
            "\n".join(summary_lines) if summary_lines else "No injected mass component",
            transform=summary_ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            family="monospace",
        )
        component_names = ", ".join(component.name for component in result.components)
        fig.suptitle(
            f"GT substructure injection | {component_names} | "
            f"central r={result.metadata['central_radius_pixels']:.2f} px",
            fontsize=13,
        )
        png_path = sample_dir / "substructure_injection.png"
        fig.savefig(png_path, dpi=150)
        plt.close(fig)

        sample_metadata = dict(result.metadata)
        sample_metadata["sample_index"] = b
        for key in (
            "host_center_yx_kappa",
            "host_auto_center_yx_kappa",
            "injected_auto_center_yx_kappa",
            "host_einstein_radius_fixed_host_center_arcsec",
            "injected_einstein_radius_fixed_host_center_arcsec",
            "delta_einstein_radius_fixed_host_center_arcsec",
            "fractional_delta_einstein_radius_fixed_host_center",
            "host_einstein_radius_auto_center_arcsec",
            "injected_einstein_radius_auto_center_arcsec",
        ):
            sample_metadata[key] = result.metadata[key][b]
        sample_metadata["combined_light_only_snr"] = result.metadata["combined_light_only_snr"][b]
        sample_metadata["valid_measurement_pixel_count"] = int(valid[b].sum().item())
        sample_metadata["invalid_measurement_pixel_count"] = int((~valid[b]).sum().item())
        (sample_dir / "metadata.json").write_text(json.dumps(_json_safe(sample_metadata), indent=2, sort_keys=True))

        payload = {
            "source_physical": source,
            "convergence_host": kappa_host,
            "delta_convergence": delta_kappa,
            "convergence_injected": kappa_new,
            "measurement_control_clean": y_control,
            "measurement_injected_clean": y_new,
            "measurement_delta_sigma": dy_sigma,
            "valid_pixel_mask": valid_display,
        }
        if light_host is not None:
            payload["lens_light_host_physical"] = light_host
        if delta_light is not None:
            payload["delta_lens_light_physical"] = delta_light
        if light_new is not None:
            payload["lens_light_injected_physical"] = light_new
        for component in result.components:
            if component.delta_convergence is not None:
                payload[f"{component.name}_delta_convergence"] = _safe_array(component.delta_convergence, b)
            if component.delta_lens_light_physical is not None:
                payload[f"{component.name}_delta_lens_light_physical"] = _safe_array(component.delta_lens_light_physical, b)
        np.savez_compressed(sample_dir / "arrays.npz", **payload)
        saved.append(str(png_path))

        stable_ids = result.metadata.get("position_sample_ids")
        stable_id = None if stable_ids is None else stable_ids[b]
        for component in result.components:
            mass = component.metadata.get("mass")
            if not mass:
                continue
            per_sample = mass.get("per_sample")
            sample_mass = mass if per_sample is None else per_sample[b]
            normalization = sample_mass.get("normalization", {})
            background = normalization.get("local_host_background", {})
            radius_values = component.metadata.get("radius_er_by_sample")
            ranking = component.metadata.get("position_ranking")
            actual_response = _actual_injected_response(component, b)
            substructure_summary_rows.append({
                "sample_index": b,
                "stable_sample_id": stable_id,
                "component": component.name,
                "profile": sample_mass.get("profile"),
                "radius_er": None if radius_values is None else radius_values[b],
                "position_mode": component.metadata.get("position_mode"),
                "position_score_mode": None if ranking is None else ranking.get("score_mode"),
                "position_target_percentile": None if ranking is None else ranking["target_percentile_by_sample"][b],
                "position_achieved_percentile": None if ranking is None else ranking["achieved_percentile_by_sample"][b],
                "position_score": None if ranking is None else ranking["selected_score_by_sample"][b],
                "position_percentile_window_used": None if ranking is None else ranking["percentile_window_used_by_sample"][b],
                "position_cross_batch_nearest_distance_pixels": (
                    None if ranking is None else ranking["cross_batch_nearest_distance_pixels_by_sample"][b]
                ),
                "injected_response_local_snr": (
                    None if actual_response is None else actual_response["snr"]
                ),
                "injected_response_local_delta_chi2": (
                    None if actual_response is None else actual_response["ideal_delta_chi2"]
                ),
                "injected_response_aperture_radius_pixels": (
                    None if actual_response is None else actual_response["radius_pixels"]
                ),
                "normalization_mode": normalization.get("mode"),
                "target_ratio": normalization.get("target_ratio"),
                "achieved_ratio": normalization.get("achieved_ratio"),
                "background_kappa": background.get("value"),
                "background_mad": background.get("median_absolute_deviation"),
                "background_pixel_count": background.get("finite_pixel_count"),
                "solve_parameter": normalization.get("solve_parameter"),
                "resolved_parameter": normalization.get("resolved_parameter"),
                "reference_m200_msun": sample_mass.get("reference_m200_msun"),
                "c200": sample_mass.get("c200"),
                "tau": sample_mass.get("tau"),
                "truncation_order": sample_mass.get("truncation_order"),
                "r200_kpc": sample_mass.get("r200_kpc"),
                "scale_radius_kpc": sample_mass.get("scale_radius_kpc"),
                "truncation_radius_kpc": sample_mass.get("truncation_radius_kpc"),
                "total_truncated_3d_mass_msun": sample_mass.get("total_truncated_3d_mass_msun"),
                "rendered_projected_mass_on_grid_msun": sample_mass.get("rendered_projected_mass_on_grid_msun"),
                "report_aperture_radius_kpc": sample_mass.get("report_aperture_radius_kpc"),
                "projected_mass_within_report_aperture_msun": sample_mass.get("projected_mass_within_report_aperture_msun"),
                "peak_delta_kappa": sample_mass.get("peak_delta_kappa"),
            })

    substructure_summary_path = output_dir / "substructure_summary.tsv"
    summary_columns = [
        "sample_index", "stable_sample_id", "component", "profile", "radius_er",
        "position_mode", "position_score_mode", "position_target_percentile",
        "position_achieved_percentile", "position_score", "position_percentile_window_used",
        "position_cross_batch_nearest_distance_pixels",
        "injected_response_local_snr", "injected_response_local_delta_chi2",
        "injected_response_aperture_radius_pixels",
        "normalization_mode", "target_ratio", "achieved_ratio", "background_kappa",
        "background_mad", "background_pixel_count", "solve_parameter", "resolved_parameter",
        "reference_m200_msun", "c200", "tau", "truncation_order", "r200_kpc",
        "scale_radius_kpc", "truncation_radius_kpc", "total_truncated_3d_mass_msun",
        "rendered_projected_mass_on_grid_msun", "report_aperture_radius_kpc",
        "projected_mass_within_report_aperture_msun", "peak_delta_kappa",
    ]
    with substructure_summary_path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(summary_columns) + "\n")
        for row in substructure_summary_rows:
            handle.write("\t".join(_tsv_value(row[column]) for column in summary_columns) + "\n")

    summary_path = output_dir / "einstein_radius_summary.tsv"
    position_sample_ids = result.metadata.get("position_sample_ids")
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write(
            "sample_index\tstable_sample_id\thost_center_y_kappa\thost_center_x_kappa\t"
            "host_er_fixed_arcsec\tinjected_er_fixed_arcsec\tdelta_er_fixed_arcsec\t"
            "fractional_delta_er_fixed\thost_er_auto_arcsec\tinjected_er_auto_arcsec\t"
            "host_auto_center_y_kappa\thost_auto_center_x_kappa\t"
            "injected_auto_center_y_kappa\tinjected_auto_center_x_kappa\n"
        )
        for b in range(int(result.convergence.shape[0])):
            stable_id = "" if position_sample_ids is None else str(position_sample_ids[b])
            fixed_center = result.metadata["host_center_yx_kappa"][b]
            host_auto_center = result.metadata["host_auto_center_yx_kappa"][b]
            injected_auto_center = result.metadata["injected_auto_center_yx_kappa"][b]
            fractional = result.metadata[
                "fractional_delta_einstein_radius_fixed_host_center"
            ][b]
            fractional_text = "" if fractional is None else f"{float(fractional):.12g}"
            handle.write(
                "\t".join(
                    [
                        str(b),
                        stable_id,
                        f"{float(fixed_center[0]):.12g}",
                        f"{float(fixed_center[1]):.12g}",
                        f"{float(result.metadata['host_einstein_radius_fixed_host_center_arcsec'][b]):.12g}",
                        f"{float(result.metadata['injected_einstein_radius_fixed_host_center_arcsec'][b]):.12g}",
                        f"{float(result.metadata['delta_einstein_radius_fixed_host_center_arcsec'][b]):.12g}",
                        fractional_text,
                        f"{float(result.metadata['host_einstein_radius_auto_center_arcsec'][b]):.12g}",
                        f"{float(result.metadata['injected_einstein_radius_auto_center_arcsec'][b]):.12g}",
                        f"{float(host_auto_center[0]):.12g}",
                        f"{float(host_auto_center[1]):.12g}",
                        f"{float(injected_auto_center[0]):.12g}",
                        f"{float(injected_auto_center[1]):.12g}",
                    ]
                )
                + "\n"
            )
    return saved
