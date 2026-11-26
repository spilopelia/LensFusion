import numpy as np

from utils.effective_epl import (
    EffectiveEPLFit,
    _contour_fourier_components,
    evaluate_effective_epl_map,
    isodensity_structure_profile,
)


def _angle_diff(a, b):
    d = abs(float(a) - float(b)) % 180.0
    return min(d, 180.0 - d)


def _elliptical_powerlaw(shape=(160, 160), *, q=0.72, pa=31.0, center=(79.5, 79.5), re=30.0, t=1.0):
    fit = EffectiveEPLFit(
        success=True,
        center_y_pix=float(center[0]), center_x_pix=float(center[1]),
        center_offset_y_arcsec=0.0, center_offset_x_arcsec=0.0,
        q=float(q), pa_image_deg=float(pa), t=float(t), gamma_prime=float(t + 1.0),
        normalization_at_re=float((2.0 - t) / 2.0),
        mismatch_log_rms=0.0,
        fit_r_min_arcsec=0.5 * re, fit_r_max_arcsec=1.5 * re,
        fit_pixel_count=1, message="synthetic",
    )
    return evaluate_effective_epl_map(shape, fit=fit, pixel_scale=1.0, einstein_radius_arcsec=re)


def test_isodensity_profile_recovers_exact_elliptical_shape_and_zero_harmonics():
    image = _elliptical_powerlaw(q=0.72, pa=31.0)
    profile = isodensity_structure_profile(
        image, pixel_scale=1.0, einstein_radius_arcsec=30.0,
        center_yx=(79.5, 79.5), target_radii_re=(0.6, 0.8, 1.0, 1.2),
        initial_q=0.72, initial_pa_image_deg=31.0,
    )
    valid = profile.free_fit_success
    assert valid.sum() == 4
    assert np.nanmax(np.abs(profile.free_q[valid] - 0.72)) < 0.02
    assert max(_angle_diff(v, 31.0) for v in profile.free_pa_image_deg[valid]) < 1.0
    assert np.all(profile.free_pa_reliable[valid])
    assert np.nanmax(profile.free_center_offset_arcsec[valid]) < 0.1
    assert np.nanmax(profile.fixed_m1_fractional_amplitude[valid]) < 0.02
    assert np.nanmax(profile.free_m3_fractional_amplitude[valid]) < 0.02
    assert np.nanmax(profile.free_m4_fractional_amplitude[valid]) < 0.02


def test_translated_ellipse_separates_centroid_drift_from_recentred_higher_harmonics():
    true_center = (82.0, 76.5)
    global_center = (79.5, 79.5)
    image = _elliptical_powerlaw(q=0.70, pa=24.0, center=true_center)
    profile = isodensity_structure_profile(
        image, pixel_scale=1.0, einstein_radius_arcsec=30.0,
        center_yx=global_center, target_radii_re=(0.8, 1.0, 1.2),
        initial_q=0.70, initial_pa_image_deg=24.0,
        max_center_offset_re=0.25,
    )
    valid = profile.free_fit_success
    assert valid.any()
    assert np.nanmedian(profile.free_center_offset_arcsec[valid]) > 2.0
    assert np.nanmedian(np.hypot(
        profile.free_center_y_pix[valid] - true_center[0],
        profile.free_center_x_pix[valid] - true_center[1],
    )) < 0.25
    assert np.nanmax(np.abs(profile.free_q[valid] - 0.70)) < 0.03
    assert np.nanmax(profile.free_m3_fractional_amplitude[valid]) < 0.03
    assert np.nanmax(profile.free_m4_fractional_amplitude[valid]) < 0.03
    assert np.nanmedian(profile.fixed_m1_fractional_amplitude[profile.fixed_fit_success]) > 0.03


def test_isodensity_pa_is_available_for_successful_nearly_round_contour():
    image = _elliptical_powerlaw(q=0.985, pa=47.0)
    profile = isodensity_structure_profile(
        image, pixel_scale=1.0, einstein_radius_arcsec=30.0,
        center_yx=(79.5, 79.5), target_radii_re=(0.8, 1.0, 1.2),
        initial_q=0.985, initial_pa_image_deg=47.0,
    )
    assert profile.free_fit_success.all()
    assert np.all(profile.free_pa_reliable)
    assert np.isfinite(profile.free_pa_image_deg).all()


def test_high_mismatch_success_does_not_disqualify_contour_pa():
    from unittest.mock import patch
    import utils.effective_epl as module
    real_fit = module._fit_isodensity_ellipse

    def high_mismatch_fit(*args, **kwargs):
        success, q, pa, mismatch, dy, dx = real_fit(*args, **kwargs)
        return success, q, pa, 0.6 if success else mismatch, dy, dx

    image = _elliptical_powerlaw(q=0.72, pa=31.0)
    with patch.object(module, '_fit_isodensity_ellipse', side_effect=high_mismatch_fit):
        profile = isodensity_structure_profile(image, pixel_scale=1., einstein_radius_arcsec=30.,
            center_yx=(79.5, 79.5), target_radii_re=(.8, 1., 1.2),
            initial_q=.72, initial_pa_image_deg=31.)
    assert profile.free_fit_success.all()
    assert np.all(profile.free_ellipse_mismatch_log_rms > 0.15)
    assert np.all(profile.free_pa_reliable)


def test_isodensity_profile_tracks_radial_orientation_twist():
    h = w = 180
    cy = cx = 89.5
    yy, xx = np.mgrid[:h, :w]
    x = xx - cx
    y = yy - cy
    r = np.hypot(x, y)
    pa = np.deg2rad(10.0 + 35.0 / (1.0 + np.exp(-(r - 30.0) / 6.0)))
    q = 0.72
    xp = np.cos(pa) * x + np.sin(pa) * y
    yp = -np.sin(pa) * x + np.cos(pa) * y
    rell = np.sqrt(q * xp**2 + yp**2 / q)
    image = 0.5 * (30.0 / np.maximum(rell, 0.5))
    profile = isodensity_structure_profile(
        image, pixel_scale=1.0, einstein_radius_arcsec=30.0,
        center_yx=(cy, cx), target_radii_re=(0.4, 0.6, 0.8, 1.0, 1.2, 1.4),
        initial_q=q, initial_pa_image_deg=20.0,
    )
    reliable = np.flatnonzero(profile.free_pa_reliable & np.isfinite(profile.free_pa_image_deg))
    assert reliable.size >= 4
    first = profile.free_pa_image_deg[reliable[0]]
    last = profile.free_pa_image_deg[reliable[-1]]
    assert _angle_diff(first, last) > 20.0


def _harmonic_contour(*, m, amplitude, phase_deg, radius=30.0, center=(50.0, 50.0), n=720):
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    phase = np.radians(phase_deg)
    rr = radius * (1.0 + amplitude * np.cos(m * (theta - phase)))
    x = center[1] + rr * np.cos(theta)
    y = center[0] + rr * np.sin(theta)
    return np.column_stack([x, y])


def test_fourier_components_recover_m3_amplitude_and_phase():
    contour = _harmonic_contour(m=3, amplitude=0.07, phase_deg=17.0)
    comp = _contour_fourier_components(
        contour, center_yx=(50.0, 50.0), pixel_scale=1.0,
        q=1.0, pa_image_deg=0.0, radius_arcsec=30.0, orders=(3,),
    )[3]
    a, b, amp, phase = comp
    np.testing.assert_allclose(amp, 0.07, atol=2e-3)
    assert abs(((phase - 17.0 + 60.0) % 120.0) - 60.0) < 0.5
    assert np.isfinite(a) and np.isfinite(b)


def test_fourier_components_preserve_signed_m4_cosine_coefficient():
    contour = _harmonic_contour(m=4, amplitude=0.05, phase_deg=0.0)
    a, b, amp, phase = _contour_fourier_components(
        contour, center_yx=(50.0, 50.0), pixel_scale=1.0,
        q=1.0, pa_image_deg=0.0, radius_arcsec=30.0, orders=(4,),
    )[4]
    assert a > 0.045
    assert abs(b) < 2e-3
    assert abs(amp - 0.05) < 2e-3
    assert min(abs(phase), abs(phase - 90.0)) < 0.5


def test_translation_invariance_when_map_and_reference_center_move_together():
    a = isodensity_structure_profile(
        _elliptical_powerlaw(center=(79.5, 79.5)), pixel_scale=1.0,
        einstein_radius_arcsec=30.0, center_yx=(79.5, 79.5),
        target_radii_re=(0.8, 1.0, 1.2), initial_q=0.72, initial_pa_image_deg=31.0,
    )
    b = isodensity_structure_profile(
        _elliptical_powerlaw(center=(84.5, 75.5)), pixel_scale=1.0,
        einstein_radius_arcsec=30.0, center_yx=(84.5, 75.5),
        target_radii_re=(0.8, 1.0, 1.2), initial_q=0.72, initial_pa_image_deg=31.0,
    )
    np.testing.assert_allclose(a.free_q, b.free_q, atol=3e-3, equal_nan=True)
    np.testing.assert_allclose(a.free_m3_fractional_amplitude, b.free_m3_fractional_amplitude, atol=3e-3, equal_nan=True)
    np.testing.assert_allclose(a.free_m4_fractional_amplitude, b.free_m4_fractional_amplitude, atol=3e-3, equal_nan=True)


def test_boundary_touching_contour_stays_unavailable_without_fixed_center_fallback():
    image = _elliptical_powerlaw(shape=(80, 80), center=(39.5, 39.5), re=30.0)
    profile = isodensity_structure_profile(
        image, pixel_scale=1.0, einstein_radius_arcsec=30.0,
        center_yx=(39.5, 39.5), target_radii_re=(1.5,),
        initial_q=0.72, initial_pa_image_deg=31.0,
    )
    assert not profile.free_fit_success[0]
    assert not profile.fixed_fit_success[0]
    assert np.isnan(profile.free_q[0])
    assert np.isnan(profile.fixed_m1_fractional_amplitude[0])
