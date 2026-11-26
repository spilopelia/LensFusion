from __future__ import annotations

import numpy as np

from utils.effective_epl import radial_mass_structure_profile


def _elliptical_power_law(
    *,
    size: int = 160,
    pixel_scale: float = 0.02,
    re_arcsec: float = 1.0,
    q: float = 0.72,
    pa_deg: float = 37.0,
    t: float = 0.92,
):
    cy = cx = 0.5 * (size - 1)
    yy, xx = np.mgrid[:size, :size]
    x = (xx - cx) * pixel_scale
    y = (yy - cy) * pixel_scale
    phi = np.radians(pa_deg)
    c = np.cos(phi)
    s = np.sin(phi)
    xp = c * x + s * y
    yp = -s * x + c * y
    rell = np.sqrt(q * xp * xp + yp * yp / q)
    kappa = np.power(np.maximum(rell, 0.005) / re_arcsec, -t)
    return kappa, (cy, cx)


def _folded_pa_difference(a, b):
    return abs(((float(a) - float(b) + 90.0) % 180.0) - 90.0)


def test_radial_mass_structure_recovers_constant_epl_shape_and_slope():
    kappa, center = _elliptical_power_law()
    profile = radial_mass_structure_profile(
        kappa,
        pixel_scale=0.02,
        einstein_radius_arcsec=1.0,
        center_yx=center,
        radius_range_re=(0.2, 1.5),
        annulus_width_re=0.2,
        slope_window_re=0.4,
        initial_q=0.8,
        initial_pa_image_deg=20.0,
    )

    valid = np.isfinite(profile.q) & np.isfinite(profile.pa_image_deg) & np.isfinite(profile.gamma_prime)
    assert np.count_nonzero(valid) >= 5
    assert np.nanmax(np.abs(profile.q[valid] - 0.72)) < 0.01
    assert max(_folded_pa_difference(v, 37.0) for v in profile.pa_image_deg[valid]) < 0.2
    assert np.nanmax(np.abs(profile.gamma_prime[valid] - 1.92)) < 0.02
    assert np.nanmax(profile.shape_mismatch_log_rms[valid]) < 0.01


def test_radial_shape_and_density_slope_require_full_slope_window():
    kappa, center = _elliptical_power_law(size=128, pixel_scale=0.02)
    kwargs = dict(
        pixel_scale=0.02,
        einstein_radius_arcsec=1.0,
        center_yx=center,
        radius_range_re=(0.2, 1.5),
        annulus_width_re=0.2,
        slope_window_re=0.4,
        initial_q=0.8,
        initial_pa_image_deg=20.0,
    )
    profile = radial_mass_structure_profile(kappa, **kwargs)
    # Nearest sampled map edge is 63.5 * 0.02 = 1.27 arcsec.
    # At R=1.1 R_E the slope window ends at 1.3 arcsec.
    inside = np.flatnonzero(np.isclose(profile.radius_re, 0.9))[0]
    outside = np.flatnonzero(np.isclose(profile.radius_re, 1.1))[0]
    assert np.isfinite(profile.gamma_prime[inside])
    assert np.isnan(profile.gamma_prime[outside])
    assert np.isnan(profile.q[outside])
    assert np.isnan(profile.pa_image_deg[outside])
    assert np.isnan(profile.shape_mismatch_log_rms[outside])
    assert profile.shape_fit_pixel_count[outside] == 0
    assert profile.slope_fit_bin_count[outside] >= 4


def test_radial_mass_structure_keeps_center_fixed():
    kappa, center = _elliptical_power_law()
    shifted_center = (center[0] + 1.25, center[1] - 0.75)
    profile = radial_mass_structure_profile(
        kappa,
        pixel_scale=0.02,
        einstein_radius_arcsec=1.0,
        center_yx=shifted_center,
        radius_range_re=(0.2, 1.0),
        annulus_width_re=0.2,
        slope_window_re=0.4,
    )
    assert profile.center_y_pix == shifted_center[0]
    assert profile.center_x_pix == shifted_center[1]


def test_screening_epl_can_be_constrained_to_reconstruction_einstein_radius():
    from utils.effective_epl import (
        effective_epl_einstein_radius_arcsec,
        fit_effective_epl,
    )

    t = 0.9
    kappa, center = _elliptical_power_law(t=t)
    kappa = kappa * ((2.0 - t) / 2.0)
    fit = fit_effective_epl(
        kappa,
        pixel_scale=0.02,
        einstein_radius_arcsec=1.0,
        center_yx=center,
        fit_radius_factors=(0.5, 1.5),
        einstein_radius_matched=True,
    )
    assert fit.success
    assert abs(fit.t - t) < 0.02
    assert abs(fit.normalization_at_re - (2.0 - fit.t) / 2.0) < 1e-10
    inferred = effective_epl_einstein_radius_arcsec(
        fit, reference_einstein_radius_arcsec=1.0
    )
    assert abs(inferred - 1.0) < 1e-10
    assert fit.mismatch_log_rms < 0.02


def test_free_normalization_epl_reports_implied_einstein_radius_mismatch():
    from utils.effective_epl import (
        effective_epl_einstein_radius_arcsec,
        fit_effective_epl,
    )

    t = 1.0
    kappa, center = _elliptical_power_law(t=t)
    kappa = 0.8 * kappa
    fit = fit_effective_epl(
        kappa,
        pixel_scale=0.02,
        einstein_radius_arcsec=1.0,
        center_yx=center,
        fit_radius_factors=(0.5, 1.5),
        einstein_radius_matched=False,
    )
    assert fit.success
    inferred = effective_epl_einstein_radius_arcsec(
        fit, reference_einstein_radius_arcsec=1.0
    )
    # For t=1 and A=0.8 the area-preserving mean-kappa Einstein radius is 1.6.
    assert abs(inferred - 1.6) < 0.03


def test_free_center_global_epl_recovers_translation_without_shape_bias():
    from utils.effective_epl import fit_effective_epl

    true_center = (83.5, 75.5)
    reference_center = (79.5, 79.5)
    kappa, _ = _elliptical_power_law(q=0.68, pa_deg=29.0, t=0.88)
    # Rebuild the same analytic field around an offset centre.
    size = kappa.shape[0]
    pixel_scale = 0.02
    yy, xx = np.mgrid[:size, :size]
    x = (xx - true_center[1]) * pixel_scale
    y = (yy - true_center[0]) * pixel_scale
    phi = np.radians(29.0)
    xp = np.cos(phi) * x + np.sin(phi) * y
    yp = -np.sin(phi) * x + np.cos(phi) * y
    rell = np.sqrt(0.68 * xp * xp + yp * yp / 0.68)
    shifted = np.power(np.maximum(rell, 0.005) / 1.0, -0.88)

    fit = fit_effective_epl(
        shifted,
        pixel_scale=pixel_scale,
        einstein_radius_arcsec=1.0,
        center_yx=reference_center,
        center_free=True,
        fit_radius_factors=(0.5, 1.5),
        max_center_offset_re=0.5,
    )
    assert fit.success
    assert abs(fit.center_y_pix - true_center[0]) < 0.15
    assert abs(fit.center_x_pix - true_center[1]) < 0.15
    assert abs(fit.q - 0.68) < 0.01
    assert _folded_pa_difference(fit.pa_image_deg, 29.0) < 0.2
    assert abs(fit.gamma_prime - 1.88) < 0.02


def test_free_center_epl_warm_starts_from_fixed_fit_and_reports_robust_cost():
    from utils.effective_epl import fit_effective_epl

    true_center = (82.0, 77.0)
    reference_center = (79.5, 79.5)
    size = 160
    pixel_scale = 0.02
    yy, xx = np.mgrid[:size, :size]
    x = (xx - true_center[1]) * pixel_scale
    y = (yy - true_center[0]) * pixel_scale
    phi = np.radians(24.0)
    xp = np.cos(phi) * x + np.sin(phi) * y
    yp = -np.sin(phi) * x + np.cos(phi) * y
    rell = np.sqrt(0.74 * xp * xp + yp * yp / 0.74)
    shifted = 0.62 * np.power(np.maximum(rell, 0.005), -0.94)

    fixed = fit_effective_epl(
        shifted,
        pixel_scale=pixel_scale,
        einstein_radius_arcsec=1.0,
        center_yx=reference_center,
        center_free=False,
        fit_radius_factors=(0.5, 1.5),
    )
    free = fit_effective_epl(
        shifted,
        pixel_scale=pixel_scale,
        einstein_radius_arcsec=1.0,
        center_yx=reference_center,
        center_free=True,
        fit_radius_factors=(0.5, 1.5),
        max_center_offset_re=0.5,
        initial_fit=fixed,
    )

    assert fixed.success and free.success
    assert np.isfinite(fixed.robust_cost_per_fit_pixel)
    assert np.isfinite(free.robust_cost_per_fit_pixel)
    assert fixed.robust_cost_per_fit_pixel >= 0.0
    assert free.robust_cost_per_fit_pixel >= 0.0
    # The free model contains the warm-started fixed solution at zero centre
    # displacement.  Its optimized soft-L1 objective should therefore not be
    # materially worse than the embedded fixed solution.
    assert free.robust_cost_per_fit_pixel <= fixed.robust_cost_per_fit_pixel + 1.0e-10
    assert abs(free.center_y_pix - true_center[0]) < 0.2
    assert abs(free.center_x_pix - true_center[1]) < 0.2
    # The scientific RMS mismatch is descriptive, not the optimized objective.
    assert np.isfinite(free.mismatch_log_rms)


def test_extended_grid_and_annular_coverage_without_changing_inner_fits():
    small, center = _elliptical_power_law(size=128, pixel_scale=0.035)
    large, center_large = _elliptical_power_law(size=256, pixel_scale=0.035)
    kwargs = dict(pixel_scale=0.035, einstein_radius_arcsec=1.0,
                  annulus_width_re=0.2, slope_window_re=0.4,
                  initial_q=0.8, initial_pa_image_deg=20.0)
    limited = radial_mass_structure_profile(small, center_yx=center, **kwargs)
    complete = radial_mass_structure_profile(large, center_yx=center_large, **kwargs)
    assert np.isclose(complete.radius_re[-1], 2.1)
    assert np.isfinite(complete.gamma_prime[-1])
    assert np.isfinite(complete.q[-1])
    assert np.isfinite(complete.pa_image_deg[-1])
    assert np.isnan(limited.gamma_prime[-1])
    assert np.isnan(limited.q[-1])
    assert np.isnan(limited.pa_image_deg[-1])
    # A smaller map still produces the same inner EPL shape and slope.
    np.testing.assert_allclose(limited.gamma_prime[:4], complete.gamma_prime[:4], atol=0.02)
    np.testing.assert_allclose(limited.q[:4], complete.q[:4], atol=0.02)
