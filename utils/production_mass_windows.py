"""Production adapter for the shared mass-window estimator.

Selection, WCS and plots stay production-owned; numerical fitting stays shared.
"""
from utils.radial_morphology import extended_contour_targets
from utils.numerical_cache import cached_epl_pair, cached_profile
from pathlib import Path
import numpy as np

from utils.effective_epl import (
    fit_effective_epl, radial_mass_structure_profile, isodensity_structure_profile,
    effective_epl_einstein_radius_arcsec, resolve_epl_fit_annulus, _failed_fit)
from utils.lens_mass_scalars import (
    mass_window_config, fit_mass_windows, mass_window_rows, save_mass_window_rows,
    folded_pa_difference_deg)


def _isodensity(image, fit, re, ps, config, numerical_cache=None):
    cfg = dict(config.get("isodensity_structure", {}) or {})
    if not fit.success or not cfg.get("enabled", True):
        return None
    return cached_profile(numerical_cache, isodensity_structure_profile, image, pixel_scale=ps, einstein_radius_arcsec=re,
        center_yx=(fit.center_y_pix, fit.center_x_pix), initial_q=fit.q, initial_pa_image_deg=fit.pa_image_deg,
        target_radii_re=extended_contour_targets(cfg.get("target_radii_re")),
        max_center_offset_re=float(cfg.get("max_center_offset_re", .25)),
        minimum_contour_points=int(cfg.get("minimum_contour_points", 12)))


def _radial(image, fit, re, ps, config, numerical_cache=None):
    cfg = dict(config.get("radial_mass_structure", {}) or {})
    if not fit.success or not cfg.get("enabled", True):
        return None
    return cached_profile(numerical_cache, radial_mass_structure_profile, image, pixel_scale=ps, einstein_radius_arcsec=re,
        center_yx=(fit.center_y_pix, fit.center_x_pix), initial_q=fit.q, initial_pa_image_deg=fit.pa_image_deg,
        radius_range_re=cfg.get("radius_range_re", (.2, 2.2)),
        annulus_width_re=float(cfg.get("annulus_width_re", .2)),
        slope_window_re=float(cfg.get("slope_window_re", .4)),
        min_shape_pixels=int(cfg.get("min_shape_pixels", 24)), min_slope_bins=int(cfg.get("min_slope_bins", 4)))


def prepare_ensemble_mass_payload(kappa, indices, fixed_fits, er, pixel_scale, config, *, fit_cache=None, numerical_cache=None):
    """Fit aggregate maps using aperture geometry, independently of fit success."""
    from utils.production_report import _map2d
    indices = np.asarray(indices, dtype=int)
    maps = np.stack([_map2d(kappa[i]) for i in indices])
    centers = np.asarray([(fixed_fits[i].fit_center_y_pix, fixed_fits[i].fit_center_x_pix)
                          for i in indices], dtype=float).reshape(-1, 2)
    centers = centers[np.isfinite(centers).all(axis=1)]
    radii = np.asarray(er)[indices]
    radii = radii[np.isfinite(radii) & (radii > 0)]
    limits = np.asarray([(fixed_fits[i].fit_requested_r_min_arcsec,
                          fixed_fits[i].fit_requested_r_max_arcsec) for i in indices], dtype=float).reshape(-1, 2)
    limits = limits[np.isfinite(limits).all(axis=1)]
    result = {}
    for role, reduce in (("median", np.nanmedian), ("mean", np.nanmean)):
        image = reduce(maps, axis=0)
        center = tuple(reduce(centers, axis=0)) if centers.size else (np.nan, np.nan)
        re = float(reduce(radii)) if radii.size else float("nan")
        bounds = tuple(reduce(limits, axis=0)) if limits.size else (np.nan, np.nan)
        aperture = resolve_epl_fit_annulus(image.shape, pixel_scale=pixel_scale,
                                          center_yx=center, radius_arcsec=bounds)
        factors = config.get("epl", {}).get("fit_radius_re", (.5, 1.5))
        if not np.isfinite(re) or re <= 0 or aperture["status"] != "available":
            reason = "invalid_reference_er" if not np.isfinite(re) or re <= 0 else aperture["status"]
            fixed = _failed_fit(*center, re, factors, reason, fit_window=aperture)
            free = fixed
        else:
            kwargs = dict(pixel_scale=pixel_scale, einstein_radius_arcsec=re, center_yx=center,
                          fit_radius_arcsec=bounds,
                          max_center_offset_re=float(config.get("epl", {}).get("max_center_offset_re", .5)))
            fixed, free = cached_epl_pair(fit_cache, fit_effective_epl, image, **kwargs)
        result[role] = dict(fixed=fixed, free=free, reference_er_arcsec=re,
                            isodensity=_isodensity(image, free, re, pixel_scale, config, numerical_cache))
    return result


def _window_plot_row(row, fixed, free, re, ps, shape, system_info):
    from utils.production_report import image_pa_to_sky_pa_deg, image_offset_to_sky_offsets_arcsec
    updated = dict(row)
    for key in ("q", "t", "gamma_prime", "pa_image_deg"):
        updated["effective_epl_"+key] = getattr(fixed, key)
        updated["effective_epl_free_"+key] = getattr(free, key)
    sky_pa = image_pa_to_sky_pa_deg(fixed.pa_image_deg, system_info) if fixed.success else None
    updated.update(effective_epl_fit_r_min_arcsec=fixed.fit_r_min_arcsec,
                   effective_epl_fit_r_max_arcsec=fixed.fit_r_max_arcsec,
                   effective_epl_mismatch=fixed.mismatch_log_rms,
                   effective_epl_implied_einstein_radius_arcsec=effective_epl_einstein_radius_arcsec(
                       fixed, reference_einstein_radius_arcsec=re),
                   effective_epl_pa_sky_deg=np.nan if sky_pa is None else sky_pa)
    x = (free.center_x_pix-(shape[-1]-1)/2)*ps if free.success else np.nan
    y = (free.center_y_pix-(shape[-2]-1)/2)*ps if free.success else np.nan
    dx = x-float(row.get("lens_light_center_x_arcsec", np.nan))
    dy = y-float(row.get("lens_light_center_y_arcsec", np.nan))
    sky = image_offset_to_sky_offsets_arcsec(dx, dy, system_info) if free.success else None
    updated.update(effective_mass_center_x_arcsec=x, effective_mass_center_y_arcsec=y,
        mass_light_offset_x_arcsec=dx, mass_light_offset_y_arcsec=dy, mass_light_offset_arcsec=float(np.hypot(dx, dy)),
        mass_light_offset_east_arcsec=np.nan if sky is None else sky[0],
        mass_light_offset_north_arcsec=np.nan if sky is None else sky[1],
        source_mass_offset_x_arcsec=float(row.get("source_centroid_x_arcsec", np.nan))-x,
        source_mass_offset_y_arcsec=float(row.get("source_centroid_y_arcsec", np.nan))-y,
        mass_light_pa_offset_deg=folded_pa_difference_deg(fixed.pa_image_deg,
                                                        float(row.get("lens_light_pa_einstein_image_deg", np.nan))))
    updated["source_mass_offset_arcsec"] = float(np.hypot(updated["source_mass_offset_x_arcsec"], updated["source_mass_offset_y_arcsec"]))
    return updated


def build_production_mass_windows(directory, kappa, rows, primary, representative, pixel_scale, config, system_info, *, arc_mask=None, reference_fits, fit_cache=None, numerical_cache=None):
    from utils.production_report import (
        _physical_sample_index, _map2d, _plot_parameter_distributions, _plot_mass_profile,
        _plot_mass_shape_structure, _arc_mask_2d_for_batch, _arc_azimuth_support_profile)
    from utils.mass_window_reporting import record_owned_window_outputs
    comparison = mass_window_config(config.get("epl", {}))
    directory = Path(directory)/"mass_windows"
    if not comparison["enabled"]:
        if directory.exists():
            record_owned_window_outputs(directory, [])
        return dict(enabled=False)
    ids = [_physical_sample_index(row) for row in rows]
    references = [(float(row["einstein_radius_arcsec"]),
                   (float(row["effective_epl_reference_center_y_pix"]),
                    float(row["effective_epl_reference_center_x_pix"]))) for row in rows]
    raw, fitted = [], []
    for i, row in enumerate(rows):
        re, center = references[i]
        result = fit_mass_windows(_map2d(kappa[i]), pixel_scale=pixel_scale,
            reference_er_arcsec=re, reference_center_yx=center, comparison=comparison,
            max_center_offset_re=float(config.get("epl", {}).get("max_center_offset_re", .5)),
            reference_fits=(reference_fits[0][i], reference_fits[1][i]), fit_cache=fit_cache)
        fitted.append(result)
        raw.extend(mass_window_rows(result, system_id=row["sample_id"], run_id=row.get("run_id", 0),
            role="reconstruction", selected=bool(row.get("effective_selected", False)), primary=bool(primary[i]),
            mode_id=str(row.get("mode_id", "")), aperture_convention="per_map_host_reference",
            reference_center_source=row["lens_light_center_source"]))
    indices = np.flatnonzero(primary)
    made = []
    for definition in comparison["windows"]:
        window = definition["id"]
        if representative is None or indices.size == 0:
            continue
        fits, free, updated, radial, iso, support = [], [], [], [], [], []
        er = np.asarray([item[0] for item in references])
        for i, row in enumerate(rows):
            result = fitted[i][window]
            fixed = result["fixed"]
            floating = result["free"]
            fits.append(fixed); free.append(floating)
            image = _map2d(kappa[i])
            updated.append(_window_plot_row(row, fixed, floating, er[i], pixel_scale, image.shape, system_info))
            # Only selected profiles are displayed; avoid unnecessary full-cohort work.
            radial.append(_radial(image, floating, er[i], pixel_scale, config, numerical_cache) if primary[i] else None)
            iso.append(_isodensity(image, floating, er[i], pixel_scale, config, numerical_cache) if primary[i] else None)
            icfg = config.get("isodensity_structure", {})
            mask = _arc_mask_2d_for_batch(arc_mask, ids[i], tuple(kappa.shape[-2:]))
            support.append(_arc_azimuth_support_profile(mask, center_yx=(floating.center_y_pix, floating.center_x_pix),
                einstein_radius_arcsec=er[i], pixel_scale=pixel_scale,
                radii_re=extended_contour_targets(icfg.get("target_radii_re")),
                annulus_half_width_re=float(icfg.get("arc_support_half_width_re", .1)),
                azimuth_bins=int(icfg.get("arc_azimuth_bins", 72))) if primary[i] and floating.success else None)
        ensemble = prepare_ensemble_mass_payload(kappa, indices, fits, er, pixel_scale, config, fit_cache=fit_cache, numerical_cache=numerical_cache)
        for role, value in ensemble.items():
            ref_center = (value["fixed"].fit_center_y_pix, value["fixed"].fit_center_x_pix)
            result = {window: dict(status="available", r_min_arcsec=value["fixed"].fit_r_min_arcsec,
                r_max_arcsec=value["fixed"].fit_r_max_arcsec, reference_er_arcsec=value["reference_er_arcsec"],
                reference_center_y_pix=ref_center[0], reference_center_x_pix=ref_center[1],
                fixed=value["fixed"], free=value["free"])}
            raw.extend(mass_window_rows(result, system_id=system_info.system_id, run_id=-1, role=role,
                                       aperture_convention="aggregate_map_reference"))
        if not any(fits[i].success or free[i].success for i in indices) and not any(
                value["fixed"].success or value["free"].success for value in ensemble.values()):
            continue
        out = directory/window
        out.mkdir(parents=True, exist_ok=True)
        path = out/"parameter_distributions.png"
        _plot_parameter_distributions(path, updated, primary, representative, window_label=window.replace("_", " ")); made.append(str(path))
        path = out/"mass_profile.png"
        _plot_mass_profile(path, kappa, indices, representative, fits, er, pixel_scale, updated, radial,
                           ensemble_payload=ensemble, window_label=window.replace("_", " "), epl_fit_radius_re=definition["radius_re"])
        made.append(str(path))
        if config.get("isodensity_structure", {}).get("enabled", True):
            path = out/"mass_shape_structure.png"
            icfg = config.get("isodensity_structure", {})
            _plot_mass_shape_structure(path, kappa, indices, representative, fits, free, er, pixel_scale,
                radial, iso, support, ensemble_payload=ensemble, window_label=window.replace("_", " "), epl_fit_radius_re=definition["radius_re"],
                iso_target_radii_re=extended_contour_targets(icfg.get("target_radii_re")),
                iso_max_center_offset_re=float(icfg.get("max_center_offset_re", .25)),
                iso_min_contour_points=int(icfg.get("minimum_contour_points", 12)))
            made.append(str(path))
    # Sky PA is derived once during analysis, never synthesized by a renderer.
    from utils.production_report import image_pa_to_sky_pa_deg
    for row in raw:
        row["pa_sky_deg"] = image_pa_to_sky_pa_deg(row["pa_image_deg"], system_info) if row.get("success") else np.nan
    output = save_mass_window_rows(directory, raw, comparison)
    made.extend(output.values())
    record_owned_window_outputs(directory, made)
    return dict(enabled=True, **output, figures=made[:-2])
