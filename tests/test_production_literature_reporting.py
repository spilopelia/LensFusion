from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import utils.production_report as production_report

from utils.critical_curves import CriticalCurveResult, critical_curve_enclosed_kappa_area_arcsec2
from utils.physical_lensing import circularized_einstein_mass_msun, projected_mass_from_kappa_area_msun
from utils.production_report import (
    _format_primary_interval,
    _lens_light_shape_at_radius,
    _plot_parameter_distributions,
    _write_literature_parameters,
)
from utils.system_info import SystemInfo, image_offset_to_sky_offsets_arcsec, image_pa_to_sky_pa_deg


def _linear_wcs_info(*, crval1=10.0, crval2=20.0, cd11=-1.0 / 3600.0, cd12=0.0, cd21=0.0, cd22=1.0 / 3600.0):
    return SystemInfo(
        system_id="testlens",
        has_celestial_wcs=True,
        has_absolute_radec=True,
        has_sky_orientation=True,
        wcs_header={
            "WCSAXES": 2,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "RADESYS": "ICRS",
            "CRVAL1": crval1,
            "CRVAL2": crval2,
            "CRPIX1": 16.0,
            "CRPIX2": 16.0,
            "CD1_1": cd11,
            "CD1_2": cd12,
            "CD2_1": cd21,
            "CD2_2": cd22,
        },
    )


def test_wcs_offset_conversion_reports_east_north_and_reuses_same_pa_basis():
    info = _linear_wcs_info()
    east_north = image_offset_to_sky_offsets_arcsec(0.30, 0.20, info)
    assert east_north is not None
    east, north = east_north
    assert east == pytest.approx(-0.30, abs=2.0e-5)
    assert north == pytest.approx(0.20, abs=2.0e-5)

    # Image +x points west for this ordinary north-up HST-like WCS.
    assert image_pa_to_sky_pa_deg(0.0, info) == pytest.approx(90.0, abs=2.0e-3)


def test_wcs_offset_conversion_handles_rotation_and_ra_wrap():
    # +x -> north, +y -> east.
    info = _linear_wcs_info(
        crval1=359.999,
        cd11=0.0,
        cd12=1.0 / 3600.0,
        cd21=1.0 / 3600.0,
        cd22=0.0,
    )
    east_north = image_offset_to_sky_offsets_arcsec(0.40, 0.25, info)
    assert east_north is not None
    east, north = east_north
    assert east == pytest.approx(0.25, abs=3.0e-5)
    assert north == pytest.approx(0.40, abs=3.0e-5)
    assert image_pa_to_sky_pa_deg(0.0, info) == pytest.approx(0.0, abs=2.0e-3)


def test_lens_light_shape_interpolation_is_axial_across_180_degree_seam():
    geometry = {
        "radii_arcsec": np.asarray([[1.0, 2.0]], dtype=float),
        "axis_ratios": np.asarray([[0.8, 0.6]], dtype=float),
        "position_angles_deg": np.asarray([[179.0, 1.0]], dtype=float),
    }
    q, pa = _lens_light_shape_at_radius(geometry, 0, 1.5)
    assert q == pytest.approx(0.7)
    folded_zero = min(abs(pa), abs(pa - 180.0))
    assert folded_zero < 1.0e-6


def test_critical_curve_kappa_integral_and_projected_mass_are_consistent():
    n = 32
    scale = 0.1
    # A 1.0 x 1.0 arcsec square centred on the grid.
    curve = np.asarray([
        [-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5]
    ])
    result = CriticalCurveResult(
        radius_arcsec=np.sqrt(1.0 / np.pi),
        area_arcsec2=1.0,
        status="selected_enclosing",
        num_candidate_loops=1,
        num_enclosing_loops=1,
        selected_encloses_center=True,
        boundary_valid=True,
        critical_curve_xy_arcsec=curve,
        caustic_xy_arcsec=None,
    )
    kappa = np.full((n, n), 2.0, dtype=float)
    integral = critical_curve_enclosed_kappa_area_arcsec2(
        kappa, result, pixel_scale_arcsec=scale, supersampling=8
    )
    assert integral == pytest.approx(2.0, rel=0.015)

    z_l, z_s = 0.2, 0.6
    mass_from_integral = projected_mass_from_kappa_area_msun(np.pi, z_l, z_s)
    mass_from_re = circularized_einstein_mass_msun(1.0, z_l, z_s)
    assert mass_from_integral == pytest.approx(mass_from_re, rel=1.0e-12)


def test_primary_interval_and_literature_parameters_use_p50_p16_p84(tmp_path: Path):
    summary = {
        "system_id": "testlens",
        "primary_mode": "er00",
        "n_reviewed_primary_selected": 3,
        "einstein_radius_arcsec_primary_p16": 1.0,
        "einstein_radius_arcsec_primary_p50": 1.1,
        "einstein_radius_arcsec_primary_p84": 1.2,
    }
    assert _format_primary_interval(summary, "einstein_radius_arcsec") == "1.100 [1.000, 1.200]"
    rows = [{"sample_id": "run0000_sample0000", "einstein_radius_arcsec": 1.08, "critical_curve_status": "selected_enclosing"}]
    path = tmp_path / "literature_parameters.tsv"
    _write_literature_parameters(path, summary=summary, rows=rows, representative=0)
    text = path.read_text()
    assert "einstein_radius_arcsec_representative" in text
    assert "einstein_radius_arcsec_p16" in text
    assert "1.08" in text


def test_parameter_distribution_plot_accepts_literature_focused_16_panel_contract(tmp_path: Path):
    rows = []
    for i in range(6):
        rows.append({
            "einstein_radius_arcsec": 1.0 + 0.01 * i,
            "einstein_radius_critical_arcsec": 0.98 + 0.012 * i,
            "einstein_mass_log10_msun": 11.0 + 0.01 * i,
            "effective_epl_gamma_prime": 2.0 + 0.01 * i,
            "effective_epl_q": 0.8 - 0.01 * i,
            "lens_light_q_einstein": 0.75 - 0.005 * i,
            "mass_light_pa_offset_deg": 2.0 + i,
            "lens_light_r50_over_einstein_radius": 0.6 + 0.01 * i,
            "mass_light_offset_east_arcsec": -0.02 + 0.002 * i,
            "mass_light_offset_north_arcsec": 0.01 + 0.002 * i,
            "mass_light_offset_arcsec": 0.03 + 0.001 * i,
            "effective_epl_pa_sky_deg": 45.0 + i,
            "lens_light_hlr_arcsec": 0.65 + 0.01 * i,
            "source_hlr_arcsec": 0.16 + 0.005 * i,
            "source_mass_offset_arcsec": 0.08 + 0.003 * i,
            "effective_epl_mismatch": 0.05 + 0.002 * i,
        })
    path = tmp_path / "parameter_distributions.png"
    _plot_parameter_distributions(path, rows, np.ones(len(rows), dtype=bool), representative_index=2)
    assert path.is_file()
    assert path.stat().st_size > 0


def test_parameter_distribution_plot_preserves_first_12_panels_and_appends_new_row(monkeypatch, tmp_path: Path):
    rows = []
    pa_values = [178.0, 179.0, 1.0, 2.0, 3.0, 177.0]
    for i in range(6):
        rows.append({
            "einstein_radius_arcsec": 1.0 + 0.01 * i,
            "einstein_radius_critical_arcsec": np.nan if i == 0 else 0.98 + 0.012 * i,
            "einstein_mass_log10_msun": 11.0 + 0.01 * i,
            "effective_epl_gamma_prime": 2.0 + 0.01 * i,
            "effective_epl_q": 0.8 - 0.01 * i,
            "lens_light_q_einstein": 0.75 - 0.005 * i,
            "mass_light_pa_offset_deg": 2.0 + i,
            "lens_light_r50_over_einstein_radius": 0.6 + 0.01 * i,
            "mass_light_offset_east_arcsec": -0.02 + 0.002 * i,
            "mass_light_offset_north_arcsec": 0.01 + 0.002 * i,
            "mass_light_offset_arcsec": 0.03 + 0.001 * i,
            "effective_epl_pa_sky_deg": pa_values[i],
            "lens_light_hlr_arcsec": 0.65 + 0.01 * i,
            "source_hlr_arcsec": 0.16 + 0.005 * i,
            "source_mass_offset_arcsec": 0.08 + 0.003 * i,
            "effective_epl_mismatch": 0.05 + 0.002 * i,
        })

    calls = []
    original_subplots = production_report.plt.subplots
    subplot_call = {}

    def recording_subplots(*args, **kwargs):
        subplot_call["args"] = args
        subplot_call["kwargs"] = dict(kwargs)
        return original_subplots(*args, **kwargs)

    def recording_hist_panel(ax, values, *, label, representative_value, statistics=None):
        calls.append((label, np.asarray(values, dtype=float).copy(), float(representative_value)))
        return {"n": int(np.count_nonzero(np.isfinite(values))), "p16": np.nan, "p50": np.nan, "p84": np.nan}

    monkeypatch.setattr(production_report.plt, "subplots", recording_subplots)
    monkeypatch.setattr(production_report, "_hist_panel", recording_hist_panel)

    path = tmp_path / "parameter_distributions.png"
    production_report._plot_parameter_distributions(
        path, rows, np.ones(len(rows), dtype=bool), representative_index=2
    )

    assert subplot_call["args"] == (4, 4)
    assert subplot_call["kwargs"]["figsize"] == (16.8, 13.6)
    assert [label for label, _, _ in calls] == [
        "R_E(mean κ) [arcsec]",
        "R_E(critical area) [arcsec]",
        "log10 M_E(circ) [Msun]",
        "Effective γ'",
        "Effective mass q",
        "Lens-light q at R_E",
        "Mass-light |ΔPA| [deg]",
        "Lens-light map R50 / R_E",
        "Mass-light ΔEast [arcsec]",
        "Mass-light ΔNorth [arcsec]",
        "Mass-light |Δr| [arcsec]",
        "Effective mass PA sky [deg E of N]",
        "Lens-light map R50 [arcsec]",
        "Source R50 [arcsec]",
        "Source-mass |Δr| [arcsec]",
        "Effective EPL mismatch",
    ]
    assert np.count_nonzero(np.isfinite(calls[1][1])) == 5
    pa_values_aligned = calls[11][1]
    assert np.nanmax(pa_values_aligned) - np.nanmin(pa_values_aligned) < 10.0
    assert calls[11][2] == pytest.approx(1.0)


def test_production_pa_dispatch_excludes_folded_angle_magnitudes():
    angles = [178., 179., 1., 2.]
    for key in production_report.AXIAL_PA_FIELDS:
        stats = production_report._scalar_distribution_statistics(key, angles)
        assert stats['p84'] - stats['p16'] < 4.
        assert stats['status'] == 'available'
    for key in ('mass_light_pa_offset_deg', 'effective_epl_fixed_free_delta_pa_deg',
                'mass_pa_twist_inner_outer_deg', 'mass_isodensity_pa_twist_span_deg'):
        stats = production_report._scalar_distribution_statistics(key, [1., 2., 88., 89.])
        assert stats['p50'] == pytest.approx(45.)
        assert 'reference_deg' not in stats


def test_pa_histogram_uses_export_statistics_independently_of_representative(monkeypatch, tmp_path):
    rows = [{'effective_epl_pa_sky_deg': value} for value in [178., 179., 1., 2.]]
    expected = production_report._scalar_distribution_statistics(
        'effective_epl_pa_sky_deg', [row['effective_epl_pa_sky_deg'] for row in rows]
    )
    calls = []
    original = production_report._hist_panel

    def record(ax, values, *, label, representative_value, statistics=None):
        result = original(ax, values, label=label, representative_value=representative_value,
                          statistics=statistics)
        if label == 'Effective mass PA sky [deg E of N]':
            calls.append((np.asarray(values).copy(), result, representative_value))
        return result

    monkeypatch.setattr(production_report, '_hist_panel', record)
    for representative in (0, 2):
        production_report._plot_parameter_distributions(
            tmp_path / f'pa_rep{representative}.png', rows, np.ones(4, dtype=bool), representative
        )
    for values, result, marker in calls:
        np.testing.assert_allclose(values, expected['values'])
        for key in ('p16', 'p50', 'p84'):
            assert result[key] == pytest.approx(expected[key])
    assert calls[0][1] == calls[1][1]
    assert abs(calls[0][2] - calls[1][2]) == pytest.approx(3.)


def test_literature_pa_interval_preserves_unwrapped_endpoints(tmp_path):
    stats = production_report._scalar_distribution_statistics(
        'effective_epl_pa_sky_deg', [178., 179., 1., 2.]
    )
    summary = {'system_id': 'testlens'}
    for key in ('p16', 'p50', 'p84'):
        summary[f'effective_epl_pa_sky_deg_primary_{key}'] = stats[key]
    text = _format_primary_interval(summary, 'effective_epl_pa_sky_deg', digits=2)
    assert text == '0.00 [-1.52, 1.52]'
    path = tmp_path / 'literature_parameters.tsv'
    _write_literature_parameters(path, summary=summary, rows=[], representative=None)
    import csv
    row = next(csv.DictReader(path.open(), delimiter='\t'))
    for key in ('p16', 'p50', 'p84'):
        assert float(row[f'effective_epl_pa_sky_deg_{key}']) == pytest.approx(stats[key])
