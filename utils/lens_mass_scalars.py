"""Shared angular/dimensionless mass-structure compression for lens diagnostics.

This module owns the scalar definitions shared by observation production and
mock post-evaluation.  It deliberately contains no cosmological/physical-unit
conversion and no observation-mode grouping/selection logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from utils.effective_epl import (
    EffectiveEPLFit,
    resolve_epl_fit_annulus, _failed_fit,
    RadialMassStructureProfile,
    effective_epl_einstein_radius_arcsec,
    fit_effective_epl,
    radial_mass_structure_profile,
    MASS_SCALAR_VERSION,
)


def folded_pa_difference_deg(a: float, b: float) -> float:
    """Absolute axial-angle difference in [0, 90] degrees."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    d = abs(float(a) - float(b)) % 180.0
    return float(min(d, 180.0 - d))


def signed_pa_difference_deg(a: float, b: float) -> float:
    """Signed axial-angle difference in [-90, 90) degrees."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    return float(((float(a) - float(b) + 90.0) % 180.0) - 90.0)


def axial_mean_deg(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    doubled = np.radians(2.0 * arr)
    s = float(np.mean(np.sin(doubled)))
    c = float(np.mean(np.cos(doubled)))
    if abs(s) + abs(c) <= 1.0e-15:
        return float("nan")
    return float((0.5 * np.degrees(np.arctan2(s, c))) % 180.0)



def align_axial_to_reference_deg(values, reference) -> np.ndarray:
    """Place orientations on the continuous 180-degree branch of a reference."""
    vv, rr = np.broadcast_arrays(np.asarray(values, dtype=float), np.asarray(reference, dtype=float))
    out = np.full(vv.shape, np.nan, dtype=float)
    valid = np.isfinite(vv) & np.isfinite(rr)
    out[valid] = rr[valid] + ((vv[valid] - rr[valid] + 90.0) % 180.0) - 90.0
    return out


@dataclass(frozen=True)
class AxialAngleStatistics:
    """Continuous PA quantiles; only the median is constrained to [0,180).

    The interval and reference share the median's branch. Endpoints may be
    negative or exceed 180; wrapping them separately would break their ordering.
    An exactly undefined doubled-angle mean has no invented reporting branch.
    """

    n: int
    status: str
    reference_deg: float
    resultant_length: float
    p16: float
    p50: float
    p84: float
    aligned_values: np.ndarray


def axial_angle_statistics_deg(values: Sequence[float]) -> AxialAngleStatistics:
    """Summarize an ensemble independently of its chosen representative."""
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    n = int(np.count_nonzero(finite))
    unavailable = np.full(arr.shape, np.nan, dtype=float)
    if n == 0:
        return AxialAngleStatistics(0, "empty", np.nan, np.nan, np.nan, np.nan, np.nan, unavailable)
    canonical = arr[finite] % 180.0
    doubled = np.radians(2.0 * canonical)
    resultant = float(np.hypot(np.mean(np.sin(doubled)), np.mean(np.cos(doubled))))
    reference = axial_mean_deg(canonical)
    if not np.isfinite(reference):
        return AxialAngleStatistics(n, "undefined_reference", np.nan, resultant,
                                    np.nan, np.nan, np.nan, unavailable)
    normalized = np.full(arr.shape, np.nan, dtype=float)
    normalized[finite] = canonical
    aligned = align_axial_to_reference_deg(normalized, reference)
    p16, p50, p84 = np.percentile(aligned[finite], [16.0, 50.0, 84.0])
    # Translate the entire branch together, preserving interval order and width.
    shift = 180.0 * np.floor(p50 / 180.0)
    aligned = aligned - shift
    return AxialAngleStatistics(n, "available", float(reference - shift), resultant,
                                float(p16 - shift), float(p50 - shift), float(p84 - shift), aligned)

def radial_profile_region_summary(
    profile: Optional[RadialMassStructureProfile],
    radius_range_re: Sequence[float],
) -> Dict[str, float]:
    if profile is None:
        return {"q": np.nan, "pa_image_deg": np.nan, "gamma_prime": np.nan, "mismatch": np.nan}
    lo, hi = map(float, radius_range_re)
    radius = np.asarray(profile.radius_re, dtype=float)
    mask = np.isfinite(radius) & (radius >= lo) & (radius <= hi)
    if not np.any(mask):
        return {"q": np.nan, "pa_image_deg": np.nan, "gamma_prime": np.nan, "mismatch": np.nan}
    q = np.asarray(profile.q, dtype=float)[mask]
    gamma = np.asarray(profile.gamma_prime, dtype=float)[mask]
    mismatch = np.asarray(profile.shape_mismatch_log_rms, dtype=float)[mask]
    q = q[np.isfinite(q)]
    gamma = gamma[np.isfinite(gamma)]
    mismatch = mismatch[np.isfinite(mismatch)]
    pa = axial_mean_deg(np.asarray(profile.pa_image_deg, dtype=float)[mask])
    return {
        "q": float(np.median(q)) if q.size else np.nan,
        "pa_image_deg": pa,
        "gamma_prime": float(np.median(gamma)) if gamma.size else np.nan,
        "mismatch": float(np.median(mismatch)) if mismatch.size else np.nan,
    }


def flux_centroid_model_xy(image, pixel_scale: float) -> Optional[Tuple[float, float]]:
    """Return positive-flux centroid as model-frame (x,y) arcsec from map centre."""
    if image is None:
        return None
    arr = np.asarray(image, dtype=float)
    if arr.ndim == 3:
        arr = np.clip(arr, 0.0, None).sum(axis=0)
    elif arr.ndim == 2:
        arr = np.clip(arr, 0.0, None)
    else:
        raise ValueError(f"image must be [C,H,W] or [H,W], got {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    total = float(arr.sum())
    if total <= 0.0:
        return None
    h, w = arr.shape
    yy, xx = np.mgrid[:h, :w]
    cy = 0.5 * (h - 1)
    cx = 0.5 * (w - 1)
    x = float(np.sum(arr * (xx - cx)) / total) * float(pixel_scale)
    y = float(np.sum(arr * (yy - cy)) / total) * float(pixel_scale)
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return x, y


def model_xy_to_grid_yx(
    xy_arcsec: Tuple[float, float],
    *,
    shape_hw: Tuple[int, int],
    pixel_scale: float,
) -> Tuple[float, float]:
    """Map model-frame (x,y) arcsec to target-grid (y,x) pixel coordinates."""
    x_arcsec, y_arcsec = map(float, xy_arcsec)
    h, w = map(int, shape_hw)
    cy = 0.5 * (h - 1)
    cx = 0.5 * (w - 1)
    return (
        cy + y_arcsec / float(pixel_scale),
        cx + x_arcsec / float(pixel_scale),
    )


@dataclass(frozen=True)
class LensMassScalarSummary:
    fixed_fit: EffectiveEPLFit
    free_fit: EffectiveEPLFit
    radial_profile: Optional[RadialMassStructureProfile]
    radial_regions: Mapping[str, Mapping[str, float]]
    values: Mapping[str, float]


def summarize_lens_mass_map(
    kappa,
    *,
    pixel_scale: float,
    einstein_radius_arcsec: float,
    epl_center_yx: Tuple[float, float],
    lens_center_xy_arcsec: Optional[Tuple[float, float]] = None,
    epl_fit_radius_re: Sequence[float] = (0.5, 1.5),
    epl_max_center_offset_re: float = 0.5,
    radial_enabled: bool = True,
    radial_range_re: Sequence[float] = (0.2, 2.2),
    radial_annulus_width_re: float = 0.2,
    radial_slope_window_re: float = 0.4,
    radial_min_shape_pixels: int = 24,
    radial_min_slope_bins: int = 4,
    radial_summary_regions: Optional[Mapping[str, Sequence[float]]] = None,
    reference_fits=None,
) -> LensMassScalarSummary:
    """Compress one pixelated kappa map using maintained production semantics."""

    if radial_summary_regions is None:
        radial_summary_regions = {
            "inner": (0.2, 0.5),
            "einstein": (0.8, 1.2),
            "outer": (1.5, 2.0),
        }
    if reference_fits is not None:
        fixed, free = reference_fits
    else:
        fixed = fit_effective_epl(
            kappa,
            pixel_scale=float(pixel_scale),
            einstein_radius_arcsec=float(einstein_radius_arcsec),
            center_yx=tuple(map(float, epl_center_yx)),
            center_free=False,
            fit_radius_factors=epl_fit_radius_re,
            max_center_offset_re=float(epl_max_center_offset_re),
        )
        free = fit_effective_epl(
            kappa,
            pixel_scale=float(pixel_scale),
            einstein_radius_arcsec=float(einstein_radius_arcsec),
            center_yx=tuple(map(float, epl_center_yx)),
            center_free=True,
            fit_radius_factors=epl_fit_radius_re,
            max_center_offset_re=float(epl_max_center_offset_re),
            initial_fit=fixed if fixed.success else None,
        )

    radial_profile_result: Optional[RadialMassStructureProfile] = None
    if radial_enabled and free.success and np.isfinite(einstein_radius_arcsec) and float(einstein_radius_arcsec) > 0.0:
        radial_profile_result = radial_mass_structure_profile(
            kappa,
            pixel_scale=float(pixel_scale),
            einstein_radius_arcsec=float(einstein_radius_arcsec),
            center_yx=(free.center_y_pix, free.center_x_pix),
            radius_range_re=radial_range_re,
            annulus_width_re=float(radial_annulus_width_re),
            slope_window_re=float(radial_slope_window_re),
            min_shape_pixels=int(radial_min_shape_pixels),
            min_slope_bins=int(radial_min_slope_bins),
            initial_q=free.q,
            initial_pa_image_deg=free.pa_image_deg,
        )
    radial_regions = {
        str(name): radial_profile_region_summary(radial_profile_result, region)
        for name, region in radial_summary_regions.items()
    }

    lens_x = lens_y = float("nan")
    if lens_center_xy_arcsec is not None:
        lens_x, lens_y = map(float, lens_center_xy_arcsec)
    mass_x = lens_x + float(free.center_offset_x_arcsec) if free.success and np.isfinite(lens_x) else float("nan")
    mass_y = lens_y + float(free.center_offset_y_arcsec) if free.success and np.isfinite(lens_y) else float("nan")

    fixed_free_delta_q = free.q - fixed.q if fixed.success and free.success else np.nan
    fixed_free_delta_pa = folded_pa_difference_deg(free.pa_image_deg, fixed.pa_image_deg)
    fixed_free_delta_gamma = free.gamma_prime - fixed.gamma_prime if fixed.success and free.success else np.nan
    fixed_free_mismatch_improvement = (
        fixed.mismatch_log_rms - free.mismatch_log_rms
        if fixed.success and free.success
        and np.isfinite(fixed.mismatch_log_rms) and np.isfinite(free.mismatch_log_rms)
        else np.nan
    )
    fixed_free_mismatch_improvement_fraction = (
        fixed_free_mismatch_improvement / fixed.mismatch_log_rms
        if np.isfinite(fixed_free_mismatch_improvement)
        and np.isfinite(fixed.mismatch_log_rms)
        and fixed.mismatch_log_rms > 0.0
        else np.nan
    )
    fixed_free_robust_cost_improvement = (
        fixed.robust_cost_per_fit_pixel - free.robust_cost_per_fit_pixel
        if fixed.success and free.success
        and np.isfinite(fixed.robust_cost_per_fit_pixel)
        and np.isfinite(free.robust_cost_per_fit_pixel)
        else np.nan
    )
    fixed_implied_re = effective_epl_einstein_radius_arcsec(
        fixed, reference_einstein_radius_arcsec=float(einstein_radius_arcsec)
    )
    fixed_implied_delta = (
        fixed_implied_re - float(einstein_radius_arcsec)
        if np.isfinite(fixed_implied_re) and np.isfinite(einstein_radius_arcsec) else np.nan
    )
    fixed_implied_fraction = (
        fixed_implied_delta / float(einstein_radius_arcsec)
        if np.isfinite(fixed_implied_delta) and float(einstein_radius_arcsec) != 0.0 else np.nan
    )

    values: Dict[str, float] = {
        "effective_epl_q": fixed.q,
        "effective_epl_pa_image_deg": fixed.pa_image_deg,
        "effective_epl_t": fixed.t,
        "effective_epl_gamma_prime": fixed.gamma_prime,
        "effective_epl_fit_r_min_arcsec": fixed.fit_r_min_arcsec,
        "effective_epl_fit_r_max_arcsec": fixed.fit_r_max_arcsec,
        "effective_epl_mismatch": fixed.mismatch_log_rms,
        "effective_epl_robust_cost_per_fit_pixel": fixed.robust_cost_per_fit_pixel,
        "effective_epl_implied_einstein_radius_arcsec": fixed_implied_re,
        "effective_epl_implied_minus_mean_arcsec": fixed_implied_delta,
        "effective_epl_implied_minus_mean_fraction": fixed_implied_fraction,
        "effective_epl_free_q": free.q,
        "effective_epl_free_pa_image_deg": free.pa_image_deg,
        "effective_epl_free_t": free.t,
        "effective_epl_free_gamma_prime": free.gamma_prime,
        "effective_epl_free_mismatch": free.mismatch_log_rms,
        "effective_epl_free_robust_cost_per_fit_pixel": free.robust_cost_per_fit_pixel,
        "effective_epl_fixed_free_mismatch_improvement": fixed_free_mismatch_improvement,
        "effective_epl_fixed_free_mismatch_improvement_fraction": fixed_free_mismatch_improvement_fraction,
        "effective_epl_fixed_free_robust_cost_improvement": fixed_free_robust_cost_improvement,
        "effective_epl_fixed_free_delta_q": fixed_free_delta_q,
        "effective_epl_fixed_free_delta_pa_deg": fixed_free_delta_pa,
        "effective_epl_fixed_free_delta_gamma_prime": fixed_free_delta_gamma,
        "lens_light_center_x_arcsec": lens_x,
        "lens_light_center_y_arcsec": lens_y,
        "effective_mass_center_x_arcsec": mass_x,
        "effective_mass_center_y_arcsec": mass_y,
        "mass_light_offset_x_arcsec": float(free.center_offset_x_arcsec) if free.success and np.isfinite(lens_x) else np.nan,
        "mass_light_offset_y_arcsec": float(free.center_offset_y_arcsec) if free.success and np.isfinite(lens_y) else np.nan,
        "mass_light_offset_arcsec": (
            float(np.hypot(free.center_offset_x_arcsec, free.center_offset_y_arcsec))
            if free.success and np.isfinite(lens_x) and np.isfinite(lens_y)
            else np.nan
        ),
    }
    for name, region in radial_regions.items():
        values[f"mass_q_{name}"] = float(region["q"])
        values[f"mass_pa_{name}_image_deg"] = float(region["pa_image_deg"])
        values[f"mass_gamma_prime_{name}"] = float(region["gamma_prime"])
        values[f"mass_shape_mismatch_{name}"] = float(region["mismatch"])

    inner = radial_regions.get("inner", {})
    outer = radial_regions.get("outer", {})
    values["mass_delta_q_outer_minus_inner"] = (
        float(outer.get("q", np.nan)) - float(inner.get("q", np.nan))
        if np.isfinite(float(outer.get("q", np.nan))) and np.isfinite(float(inner.get("q", np.nan)))
        else np.nan
    )
    values["mass_pa_twist_inner_outer_deg"] = folded_pa_difference_deg(
        float(outer.get("pa_image_deg", np.nan)),
        float(inner.get("pa_image_deg", np.nan)),
    )
    values["mass_delta_gamma_prime_outer_minus_inner"] = (
        float(outer.get("gamma_prime", np.nan)) - float(inner.get("gamma_prime", np.nan))
        if np.isfinite(float(outer.get("gamma_prime", np.nan))) and np.isfinite(float(inner.get("gamma_prime", np.nan)))
        else np.nan
    )
    return LensMassScalarSummary(
        fixed_fit=fixed,
        free_fit=free,
        radial_profile=radial_profile_result,
        radial_regions=radial_regions,
        values=values,
    )


DEFAULT_MASS_WINDOWS = (
    dict(id="reference", radius_re=(0.5, 1.5), inner_rule="relative"),
    dict(id="adaptive", radius_re=(0.5, 1.5), inner_rule="adaptive",
         inner_floor_arcsec=0.4, inner_cap_arcsec=0.8, inner_max_re=0.8),
)


def mass_window_config(epl_config):
    """Validate the shared reference/adaptive comparison without retired modes."""
    cfg = dict(epl_config.get("window_comparison", {}) or {})
    unknown = set(cfg) - {"enabled", "windows"}
    if unknown:
        raise ValueError(
            f"Unknown mass-window options: {sorted(unknown)}. Replace the entire "
            "production.epl.window_comparison mapping explicitly with the current "
            "reference/adaptive definition (for example {'enabled': True}); "
            "retired settings are not migrated or ignored. For bulk rebuilds use "
            "--mass-window-config configs/post_eval/mass_windows.yaml."
        )
    enabled = cfg.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("window_comparison.enabled must be boolean")
    windows, ids = [], set()
    for item in cfg.get("windows", DEFAULT_MASS_WINDOWS):
        rule = str(item.get("inner_rule", "relative"))
        adaptive = {"inner_floor_arcsec", "inner_cap_arcsec", "inner_max_re"}
        allowed = {"id", "radius_re", "inner_rule"} | (adaptive if rule == "adaptive" else set())
        if set(item) - allowed or rule not in {"relative", "adaptive"}:
            raise ValueError("Unknown window definition fields or inner_rule")
        ident = str(item["id"])
        if not ident or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in ident) or ident in ids:
            raise ValueError("Window ids must be unique lowercase path-safe identifiers")
        radii = tuple(float(v) for v in item["radius_re"])
        if len(radii) != 2 or not np.all(np.isfinite(radii)) or not 0 < radii[0] < radii[1]:
            raise ValueError("Window radius_re must be finite, positive and increasing")
        result = dict(id=ident, radius_re=list(radii), inner_rule=rule)
        if rule == "adaptive":
            if not adaptive <= set(item):
                raise ValueError("Adaptive windows require explicit inner_floor_arcsec, inner_cap_arcsec and inner_max_re")
            floor, cap, fraction = (float(item[k]) for k in ("inner_floor_arcsec", "inner_cap_arcsec", "inner_max_re"))
            if not np.all(np.isfinite([floor, cap, fraction])) or not 0 < floor <= cap or not radii[0] < fraction < min(1., radii[1]):
                raise ValueError("Adaptive inner limits must be finite, positive and ordered, with radius_re[0] < inner_max_re < min(1, radius_re[1])")
            result.update(inner_floor_arcsec=floor, inner_cap_arcsec=cap, inner_max_re=fraction)
        ids.add(ident); windows.append(result)
    if not windows or windows[0]["id"] != "reference" or windows[0]["inner_rule"] != "relative":
        raise ValueError("The first window must be the relative reference")
    primary = list(map(float, epl_config.get("fit_radius_re", (0.5, 1.5))))
    if windows[0]["radius_re"] != primary:
        raise ValueError("Comparison reference radius_re must match production.epl.fit_radius_re")
    return dict(enabled=enabled, windows=windows, mass_scalar_version=MASS_SCALAR_VERSION)


def fit_mass_windows(kappa, *, pixel_scale, reference_er_arcsec, reference_center_yx,
                     comparison, max_center_offset_re=0.5, reference_fits=None, fit_cache=None):
    """Fit per-map apertures; reuse headline fits for the reference window."""
    results = {}
    image = np.asarray(kappa)
    shape = image.shape[-2:]
    re = float(reference_er_arcsec)
    for definition in comparison["windows"]:
        lo, hi = np.asarray(definition["radius_re"]) * re
        if definition["inner_rule"] == "adaptive" and np.isfinite(re) and re > 0:
            lo = max(lo, definition["inner_floor_arcsec"],
                     min(definition["inner_cap_arcsec"], definition["inner_max_re"] * re))
        aperture = resolve_epl_fit_annulus(shape, pixel_scale=pixel_scale,
            center_yx=reference_center_yx, radius_arcsec=(lo, hi))
        status = "invalid_reference_er" if not np.isfinite(re) or re <= 0 else aperture["status"]
        if definition["id"] == "reference" and reference_fits is not None:
            fixed, free = reference_fits
        elif status == "available":
            kwargs = dict(pixel_scale=float(pixel_scale), einstein_radius_arcsec=re,
                center_yx=tuple(reference_center_yx), fit_radius_arcsec=(lo, hi),
                max_center_offset_re=float(max_center_offset_re))
            def measure():
                fixed = fit_effective_epl(kappa, center_free=False, **kwargs)
                free = fit_effective_epl(kappa, center_free=True, initial_fit=fixed if fixed.success else None, **kwargs)
                return fixed, free
            fixed, free = measure() if fit_cache is None else fit_cache.get_or_compute(image, kwargs, measure)
        else:
            fixed = _failed_fit(*reference_center_yx, re, definition["radius_re"], status, fit_window=aperture)
            free = fixed
        results[definition["id"]] = dict(status=status,
            r_min_arcsec=aperture["fit_r_min_arcsec"], r_max_arcsec=aperture["fit_r_max_arcsec"],
            reference_er_arcsec=re, reference_center_y_pix=float(reference_center_yx[0]),
            reference_center_x_pix=float(reference_center_yx[1]), fixed=fixed, free=free)
    return results


def mass_window_rows(results, *, system_id, run_id, role, selected=True, **metadata):
    """Flatten every fit, including unavailable windows, without losing status."""
    rows = []
    for window, result in results.items():
        for kind in ("fixed", "free"):
            fit = result[kind]
            row = {k: v for k, v in result.items() if k not in ("fixed", "free")}
            row.update(window=window, system_id=str(system_id), run_id=int(run_id), role=role,
                       fit_kind=kind, selected=bool(selected), mass_scalar_version=MASS_SCALAR_VERSION, **metadata)
            row.update(fit.to_dict())
            if not fit.success and result["status"] == "available":
                row["status"] = "fit_failed"
            rows.append(row)
    return rows


def save_mass_window_rows(directory, rows, comparison):
    """Single raw table and definition/summary payload, shared by both adapters."""
    import csv
    import json
    from pathlib import Path
    from utils.mass_window_reporting import comparison_summary
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    table = directory / "window_fits.tsv"
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list, tuple)) else v
                             for k, v in row.items()})
    payload = directory / "window_definitions.json"
    payload.write_text(json.dumps(dict(comparison=comparison, summary=comparison_summary(rows)),
                                  indent=2, sort_keys=True, allow_nan=True) + "\n")
    return dict(table=str(table), definitions=str(payload))


def load_mass_window_rows(table):
    import csv
    import json
    with open(table, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    text_fields = {"window", "system_id", "role", "fit_kind", "mass_scalar_version", "status", "message",
                   "aperture_convention", "mode_id", "reference_center_source"}
    for row in rows:
        if row["mass_scalar_version"] != MASS_SCALAR_VERSION:
            raise ValueError("Mass-window definition changed; recompute fits from physical maps")
        for key, value in list(row.items()):
            if key == "parameter_diagnostics":
                row[key] = json.loads(value)
            elif key in {"success", "selected", "primary", "pa_eligible", "keep"}:
                row[key] = value == "True"
            elif key not in text_fields:
                row[key] = float(value) if value not in ("", "None") else None
    return rows
