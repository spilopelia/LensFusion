from pathlib import Path

import numpy as np

from utils.effective_epl import EffectiveEPLFit, evaluate_effective_epl_map, isodensity_structure_profile
from utils.production_report import _isodensity_region_summary, _write_isodensity_structure_profiles


def _synthetic_profile():
    fit = EffectiveEPLFit(
        success=True,
        center_y_pix=63.5,
        center_x_pix=63.5,
        center_offset_y_arcsec=0.0,
        center_offset_x_arcsec=0.0,
        q=0.75,
        pa_image_deg=22.0,
        t=1.0,
        gamma_prime=2.0,
        normalization_at_re=0.5,
        mismatch_log_rms=0.0,
        fit_r_min_arcsec=15.0,
        fit_r_max_arcsec=45.0,
        fit_pixel_count=1,
        message="synthetic",
    )
    image = evaluate_effective_epl_map(
        (128, 128), fit=fit, pixel_scale=1.0, einstein_radius_arcsec=30.0
    )
    return isodensity_structure_profile(
        image,
        pixel_scale=1.0,
        einstein_radius_arcsec=30.0,
        center_yx=(63.5, 63.5),
        target_radii_re=(0.8, 1.0, 1.2),
        initial_q=0.75,
        initial_pa_image_deg=22.0,
    )


def test_isodensity_summary_uses_free_shape_fixed_m1_and_recentred_higher_modes():
    profile = _synthetic_profile()
    summary = _isodensity_region_summary(profile, (0.8, 1.2))
    assert np.isfinite(summary["free_q"])
    assert np.isfinite(summary["free_pa_image_deg"])
    assert np.isfinite(summary["fixed_m1"])
    assert np.isfinite(summary["free_m3"])
    assert np.isfinite(summary["free_m4"])
    assert abs(summary["free_q"] - 0.75) < 0.03


def test_isodensity_npz_schema_v3_has_explicit_center_semantics(tmp_path: Path):
    profile = _synthetic_profile()
    out = tmp_path / "mass_isodensity_profiles.npz"
    ok = _write_isodensity_structure_profiles(
        out,
        rows=[{"sample_id": "run0000_sample0000"}],
        profiles=[profile],
        arc_support_profiles=[np.asarray([0.4, 0.8, 0.5])],
    )
    assert ok and out.is_file()
    with np.load(out) as payload:
        assert int(payload["schema_version"]) == 3
        expected = {
            "free_q",
            "free_pa_image_deg",
            "free_center_y_pix",
            "free_center_x_pix",
            "free_center_offset_arcsec",
            "fixed_m1_fractional_amplitude",
            "fixed_m1_cos",
            "fixed_m1_sin",
            "fixed_m1_phase_deg",
            "free_m3_fractional_amplitude",
            "free_m4_fractional_amplitude",
            "free_m4_cos",
            "free_m4_phase_deg",
            "arc_azimuth_support_fraction",
        }
        assert expected.issubset(payload.files)
        assert "q" not in payload.files
        assert "pa_image_deg" not in payload.files
        assert "m1_fractional_amplitude" not in payload.files
        assert "m3_fractional_amplitude" not in payload.files
        assert "m4_fractional_amplitude" not in payload.files
