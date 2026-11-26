from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from utils.production_modes import (
    ModeClusteringConfig,
    build_er_modes,
    build_reviewed_er_modes,
    cluster_scalar_modes,
    order_mode_collection_indices,
    select_gallery_indices,
)
from utils.production_report import (
    _apply_reviewed_primary_membership_overrides,
    _primary_mode_pixel_statistics,
    _plot_mode_collection_page,
    _plot_mode_representatives,
    _plot_representative_gallery,
    _production_lens_light_center,
    _read_or_create_review,
    _reviewed_primary_er_selection,
    _sample_aligned_payload_item,
    _stack_common_radial_profiles,
    _weighted_residual_for_collection,
    build_production_report,
)
from utils.critical_curves import CriticalCurveResult


def test_er_only_clustering_ignores_source_hlr_for_membership():
    rows = []
    for i, (er, hlr) in enumerate([(1.0, 0.8), (1.01, 0.2), (0.99, 0.5), (1.4, 0.2), (1.41, 0.8), (1.39, 0.5)]):
        rows.append({"sample_id": f"run0000_sample{i:04d}", "einstein_radius_arcsec": er, "source_hlr_arcsec": hlr})
    cfg = ModeClusteringConfig(minimum_mode_size=3, minimum_silhouette=0.4, minimum_er_gap_iqr=0.5)
    info = build_er_modes(rows, candidate_mask=np.ones(6, dtype=bool), config=cfg)
    assert set(info["er_labels"][:3]) == {0}
    assert set(info["er_labels"][3:]) == {1}
    assert set(info["mode_labels"][:3]) == {"er00"}
    assert set(info["mode_labels"][3:]) == {"er01"}


def test_er_gap_guard_prevents_partitioning_a_continuous_cloud():
    values = np.linspace(1.390, 1.410, 24)
    labels, meta = cluster_scalar_modes(
        values, max_modes=4, minimum_mode_size=3, minimum_silhouette=0.35, minimum_gap_iqr=0.75,
    )
    assert set(labels) == {0}
    assert meta["selected_mode_count"] == 1


def test_er_gap_override_can_merge_or_split_same_candidate_set():
    values = np.r_[np.linspace(1.390, 1.398, 8), np.linspace(1.420, 1.428, 8)]
    loose, _ = cluster_scalar_modes(values, max_modes=3, minimum_mode_size=3, minimum_silhouette=0.35, minimum_gap_iqr=0.2)
    strict, _ = cluster_scalar_modes(values, max_modes=3, minimum_mode_size=3, minimum_silhouette=0.35, minimum_gap_iqr=2.0)
    assert len(set(loose)) == 2
    assert len(set(strict)) == 1


def test_minimum_mode_size_override_can_suppress_small_er_branch():
    values = np.r_[np.linspace(1.00, 1.03, 7), np.linspace(1.40, 1.42, 3)]
    permissive, permissive_meta = cluster_scalar_modes(
        values, max_modes=3, minimum_mode_size=3, minimum_silhouette=0.35, minimum_gap_iqr=0.2,
    )
    strict, strict_meta = cluster_scalar_modes(
        values, max_modes=3, minimum_mode_size=4, minimum_silhouette=0.35, minimum_gap_iqr=0.2,
    )
    assert len(set(permissive)) == 2
    assert permissive_meta["selected_mode_count"] == 2
    assert permissive_meta["candidate_mode_sizes"]["2"] == [7, 3]
    assert len(set(strict)) == 1
    assert strict_meta["selected_mode_count"] == 1
    assert strict_meta["candidate_mode_sizes"]["2"] == [7, 3]


def test_er_grouping_metadata_reports_iqr_and_physical_gap():
    values = np.r_[np.linspace(1.00, 1.03, 5), np.linspace(1.20, 1.23, 5)]
    _, meta = cluster_scalar_modes(
        values, max_modes=3, minimum_mode_size=3, minimum_silhouette=0.35, minimum_gap_iqr=0.5,
    )
    q25, q50, q75 = np.percentile(values, [25.0, 50.0, 75.0])
    assert np.isclose(meta["q25"], q25)
    assert np.isclose(meta["median"], q50)
    assert np.isclose(meta["q75"], q75)
    assert np.isclose(meta["iqr"], q75 - q25)
    assert meta["gap_scale_source"] == "iqr"
    assert np.isclose(
        meta["candidate_min_gap_value"]["2"],
        meta["candidate_min_gap_iqr"]["2"] * meta["gap_scale"],
    )


def test_review_file_accepts_minimum_mode_size_override(tmp_path: Path):
    path = tmp_path / "review.yaml"
    path.write_text(yaml.safe_dump({
        "schema_version": 1,
        "representative_sample": None,
        "representative_reason": "",
        "er_gap_iqr_override": 1.1,
        "minimum_mode_size_override": 5,
    }, sort_keys=False))
    review = _read_or_create_review(path)
    assert review["er_gap_iqr_override"] == 1.1
    assert review["minimum_mode_size_override"] == 5


def test_reviewed_primary_explicit_window_is_separate_from_automatic_mode():
    rows = [
        {"einstein_radius_arcsec": value}
        for value in [1.10, 1.14, 1.18, 1.24, 1.35, 1.55]
    ]
    candidate = np.ones(len(rows), dtype=bool)
    automatic = np.ones(len(rows), dtype=bool)  # one broad continuous automatic mode
    review = {
        "reviewed_primary_er": {
            "mode": "explicit_window",
            "min_arcsec": 1.10,
            "max_arcsec": 1.25,
            "auto_local_fraction": 0.25,
            "auto_mad_scale": 1.5,
            "auto_min_fraction_of_representative": 0.05,
            "auto_max_fraction_of_representative": 0.15,
        }
    }
    selected, meta = _reviewed_primary_er_selection(
        rows,
        candidate_mask=candidate,
        representative_index=1,
        automatic_primary_mask=automatic,
        review=review,
    )
    assert selected.tolist() == [True, True, True, True, False, False]
    assert meta["selection_source"] == "explicit_window"
    assert meta["min_arcsec"] == 1.10
    assert meta["max_arcsec"] == 1.25


def test_review_file_accepts_primary_membership_lists(tmp_path: Path):
    path = tmp_path / "review.yaml"
    path.write_text(yaml.safe_dump({
        "schema_version": 1,
        "reviewed_primary_include": ["sample01", "sample04"],
        "reviewed_primary_exclude": ["sample03"],
    }, sort_keys=False))
    review = _read_or_create_review(path)
    assert review["reviewed_primary_include"] == ["sample01", "sample04"]
    assert review["reviewed_primary_exclude"] == ["sample03"]


def test_primary_membership_lists_edit_only_primary_group():
    rows = [
        {"sample_id": f"sample{i:02d}", "einstein_radius_arcsec": 1.0 + 0.1 * i}
        for i in range(6)
    ]
    candidate = np.ones(6, dtype=bool)
    base = np.asarray([True, True, True, False, False, False])
    final, meta = _apply_reviewed_primary_membership_overrides(
        rows,
        candidate_mask=candidate,
        representative_index=0,
        base_primary_mask=base,
        review={
            "reviewed_primary_include": ["sample04"],
            "reviewed_primary_exclude": ["sample02"],
        },
        metadata={"selection_source": "automatic_mode"},
    )
    assert final.tolist() == [True, True, False, False, True, False]
    assert meta["base_selection_source"] == "automatic_mode"
    assert meta["selection_source"] == "manual_membership_override"
    assert meta["base_primary_count"] == 3
    assert meta["manual_include"] == ["sample04"]
    assert meta["manual_exclude"] == ["sample02"]


def test_primary_membership_exclude_cannot_remove_representative():
    rows = [
        {"sample_id": "sample00", "einstein_radius_arcsec": 1.0},
        {"sample_id": "sample01", "einstein_radius_arcsec": 1.1},
    ]
    candidate = np.ones(2, dtype=bool)
    base = np.ones(2, dtype=bool)
    import pytest
    with pytest.raises(ValueError, match="representative"):
        _apply_reviewed_primary_membership_overrides(
            rows,
            candidate_mask=candidate,
            representative_index=0,
            base_primary_mask=base,
            review={"reviewed_primary_exclude": ["sample00"]},
            metadata={"selection_source": "automatic_mode"},
        )


def test_primary_membership_override_reclusters_automatic_remainder():
    values = [1.00, 1.01, 1.02, 1.20, 1.40, 1.41, 1.42]
    rows = [
        {"sample_id": f"sample{i:02d}", "einstein_radius_arcsec": value, "source_hlr_arcsec": 0.2}
        for i, value in enumerate(values)
    ]
    candidate = np.ones(len(rows), dtype=bool)
    cfg = ModeClusteringConfig(minimum_mode_size=2, minimum_silhouette=0.2, minimum_er_gap_iqr=0.1)
    automatic = build_er_modes(rows, candidate_mask=candidate, config=cfg)
    base = np.asarray(automatic["mode_labels"], dtype=object) == str(automatic["mode_labels"][0])
    edited, meta = _apply_reviewed_primary_membership_overrides(
        rows,
        candidate_mask=candidate,
        representative_index=0,
        base_primary_mask=base,
        review={"reviewed_primary_include": ["sample03"]},
        metadata={"selection_source": "automatic_mode"},
    )
    reviewed = build_reviewed_er_modes(
        rows,
        candidate_mask=candidate,
        automatic_mode_info=automatic,
        reviewed_primary_mask=edited,
        reviewed_primary_selection_source=meta["selection_source"],
        config=cfg,
    )
    labels = np.asarray(reviewed["mode_labels"], dtype=object)
    assert len(set(labels[edited])) == 1
    assert reviewed["reviewed_override_applied"] is True
    assert labels[3] == labels[0]


def test_reviewed_primary_auto_window_uses_local_mad_and_fractional_bounds():
    rows = [
        {"einstein_radius_arcsec": value}
        for value in [1.10, 1.12, 1.14, 1.16, 1.18, 1.35, 1.55, 1.85]
    ]
    candidate = np.ones(len(rows), dtype=bool)
    automatic = np.ones(len(rows), dtype=bool)
    review = {
        "reviewed_primary_er": {
            "mode": "auto_window",
            "min_arcsec": None,
            "max_arcsec": None,
            "auto_local_fraction": 0.50,
            "auto_mad_scale": 1.5,
            "auto_min_fraction_of_representative": 0.05,
            "auto_max_fraction_of_representative": 0.15,
        }
    }
    selected, meta = _reviewed_primary_er_selection(
        rows,
        candidate_mask=candidate,
        representative_index=2,
        automatic_primary_mask=automatic,
        review=review,
    )
    assert meta["selection_source"] == "auto_local_mad_window"
    assert meta["auto_local_count"] == 4
    assert np.isclose(meta["auto_half_width_arcsec"], 0.05 * 1.14)
    assert selected[2]
    assert not selected[-1]


def test_reviewed_window_becomes_one_group_and_reclusters_remainder():
    values = [1.10, 1.12, 1.15, 1.18, 1.22, 1.40, 1.42, 1.44, 1.80, 1.82, 1.84]
    rows = [
        {"sample_id": f"sample{i:02d}", "einstein_radius_arcsec": value, "source_hlr_arcsec": 0.2}
        for i, value in enumerate(values)
    ]
    candidate = np.ones(len(rows), dtype=bool)
    cfg = ModeClusteringConfig(
        max_er_modes=4,
        minimum_mode_size=3,
        minimum_silhouette=0.35,
        minimum_er_gap_iqr=0.2,
    )
    automatic = build_er_modes(rows, candidate_mask=candidate, config=cfg)
    reviewed_primary = np.asarray([True, True, True, True, True, False, False, False, False, False, False])
    reviewed = build_reviewed_er_modes(
        rows,
        candidate_mask=candidate,
        automatic_mode_info=automatic,
        reviewed_primary_mask=reviewed_primary,
        reviewed_primary_selection_source="explicit_window",
        config=cfg,
    )
    labels = np.asarray(reviewed["mode_labels"], dtype=object)
    assert len(set(labels[reviewed_primary])) == 1
    assert reviewed["reviewed_primary_mode"] == labels[0]
    # The remaining two well-separated ER clouds are regrouped independently of
    # the primary window and remain distinct reviewed modes.
    assert len(set(labels[5:8])) == 1
    assert len(set(labels[8:])) == 1
    assert labels[5] != labels[8]
    assert labels[0] != labels[5]
    assert reviewed["reviewed_override_applied"] is True


def test_reviewed_automatic_mode_preserves_original_labels_exactly():
    rows = [
        {"sample_id": f"sample{i:02d}", "einstein_radius_arcsec": value, "source_hlr_arcsec": 0.2}
        for i, value in enumerate([1.0, 1.01, 1.02, 1.4, 1.41, 1.42])
    ]
    candidate = np.ones(len(rows), dtype=bool)
    cfg = ModeClusteringConfig(minimum_mode_size=3, minimum_silhouette=0.35, minimum_er_gap_iqr=0.2)
    automatic = build_er_modes(rows, candidate_mask=candidate, config=cfg)
    primary = np.asarray(automatic["mode_labels"], dtype=object) == "er00"
    reviewed = build_reviewed_er_modes(
        rows,
        candidate_mask=candidate,
        automatic_mode_info=automatic,
        reviewed_primary_mask=primary,
        reviewed_primary_selection_source="automatic_mode",
        config=cfg,
    )
    assert np.array_equal(reviewed["mode_labels"], automatic["mode_labels"])
    assert np.array_equal(reviewed["er_labels"], automatic["er_labels"])
    assert reviewed["reviewed_override_applied"] is False


def test_manual_representative_reanchors_primary_er_mode(tmp_path: Path, monkeypatch):
    from utils.effective_epl import EffectiveEPLFit, RadialMassStructureProfile
    import utils.production_report as production_report
    seen_fit_ranges = []

    def fake_fit(kappa, *, pixel_scale, einstein_radius_arcsec, center_yx, center_free=False, **kwargs):
        cy, cx = center_yx
        factors = tuple(kwargs.get("fit_radius_factors", (0.5, 1.5)))
        seen_fit_ranges.append(factors)
        return EffectiveEPLFit(True, cy, cx, 0.0, 0.0, 0.9, 0.0, 1.0, 2.0, 1.0, 0.01,
                               factors[0]*einstein_radius_arcsec, factors[1]*einstein_radius_arcsec, 100, "test")

    def fake_radial_structure(kappa, *, center_yx, einstein_radius_arcsec, **kwargs):
        radius_re = np.asarray([0.3, 0.5, 0.9, 1.1, 1.6, 1.9])
        return RadialMassStructureProfile(
            center_y_pix=float(center_yx[0]),
            center_x_pix=float(center_yx[1]),
            radius_re=radius_re,
            radius_arcsec=radius_re * float(einstein_radius_arcsec),
            q=np.asarray([0.86, 0.85, 0.82, 0.81, 0.78, 0.77]),
            pa_image_deg=np.asarray([10.0, 11.0, 13.0, 14.0, 18.0, 19.0]),
            gamma_prime=np.asarray([2.15, 2.10, 2.02, 1.99, 1.92, 1.90]),
            shape_mismatch_log_rms=np.full(6, 0.03),
            shape_fit_pixel_count=np.full(6, 40, dtype=int),
            slope_fit_bin_count=np.full(6, 6, dtype=int),
        )

    monkeypatch.setattr(production_report, "fit_effective_epl", fake_fit)
    monkeypatch.setattr(production_report, "radial_mass_structure_profile", fake_radial_structure)
    n = 12
    size = 32
    yy, xx = np.mgrid[:size, :size]
    source = []; conv = []; light = []; yhat = []; candidate_rows = []; geometry_rows = []
    for i in range(n):
        minority = i >= 8
        er = (1.42 if minority else 1.00) + 0.002 * (i % 4)
        hlr = (0.30 if minority else 0.18) + 0.003 * (i % 3)
        g = np.exp(-((xx - (15 + (i % 2))) ** 2 + (yy - 16) ** 2) / 18.0)
        k = (1.0 + 0.02 * i) * np.exp(-np.hypot(xx - 15.5, yy - 15.5) / 7.0)
        l = 0.6 * np.exp(-np.hypot(xx - 15.5, yy - 15.5) / 5.0)
        source.append(g[None]); conv.append(k[None]); light.append(l[None]); yhat.append((g + l)[None])
        sid = f"run0000_sample{i:04d}"
        candidate_rows.append({
            "sample_id": sid, "run_id": 0, "accepted": not minority,
            "rejection_reason": "einstein_radius_outlier" if minority else "",
            "chi2": 100.0 + i, "nu": 100, "chi2_per_valid_pixel": 1.0,
            "einstein_radius": er, "source_hlr": hlr, "lens_light_hlr": 0.7,
            "source_amplitude": 1.0, "lens_light_amplitude": 1.0,
        })
        geometry_rows.append({
            "sample_id": sid,
            "source_flux_centroid_x_arcsec": 0.05 + 0.002 * i,
            "source_flux_centroid_y_arcsec": -0.03 + 0.001 * i,
            "flux_centroid_offset_x_arcsec": 0.01,
            "flux_centroid_offset_y_arcsec": -0.01,
            "flux_centroid_offset_radius_arcsec": 2.0 ** 0.5 * 0.01,
        })
    src, kap, ll, model = [torch.tensor(np.asarray(v), dtype=torch.float32) for v in (source, conv, light, yhat)]
    cfg = {
        "enabled": True,
        "system_info": {"system_id": "testlens", "sources": [{"type": "explicit", "lens_redshift": 0.2, "source_redshift": 0.6}]},
        "mode_review": {"minimum_mode_size": 3, "minimum_silhouette": 0.4, "minimum_er_gap_iqr": 0.5, "gallery_size": 3},
        "qc": {"mode_collection_size": 3, "fractional_support_floor": 1.0e-3},
        "critical_curve": {"enabled": False},
        "epl": {"fit_radius_re": [0.6, 1.4]},
        "central_image": {
            "enabled": True,
            "aperture_radius_arcsec": 0.20,
            "exclude_arc_mask": True,
            "post_psf_diagnostic": True,
            "peak_ratio_threshold": 0.01,
        },
    }
    kwargs = dict(
        root=tmp_path, candidate_rows=candidate_rows, source_geometry_rows=geometry_rows,
        y_target_flat=model.clone(), sigma_flat=torch.ones_like(model), mask_flat=torch.ones_like(model), full_y_flat=model,
        source_only_pre_psf_flat=src, source_only_flat=src, source_flat=src, convergence_flat=kap, lens_light_flat=ll,
        source_pixel_scale=0.05, convergence_pixel_scale=0.05, lens_light_pixel_scale=0.05,
        measurement_center_yx=(15.5, 15.5), measurement_shape_hw=(size, size),
        measurement_pixel_scale=0.05,
        production_config=cfg, observation_meta={}, lens_light_reference_geometry=None,
        lens_light_reference_measurement=None,
        arc_mask=torch.nn.functional.one_hot(torch.tensor(16 * size + 28), num_classes=size * size).reshape(size, size).bool(),
        component_ownership={
            "source": {"final_owner": "external", "external_reference_configured": True},
            "convergence": {"final_owner": "latent", "external_reference_configured": False},
            "lens_light": {"final_owner": "external", "external_reference_configured": True},
        },
    )
    first = build_production_report(**kwargs)
    assert first["primary_mode"] == "er00"
    assert seen_fit_ranges and set(seen_fit_ranges) == {(0.6, 1.4)}
    assert (tmp_path / "production" / "mode_representatives.png").is_file()
    assert not (tmp_path / "production" / "position_diagnostics.png").exists()
    capabilities = __import__("json").loads((tmp_path / "production" / "capabilities.json").read_text())
    assert capabilities["schema_version"] == 11
    assert capabilities["component_ownership"]["source"]["final_owner"] == "external"
    assert capabilities["component_ownership"]["lens_light"]["final_owner"] == "external"
    assert capabilities["position_coordinates"]["absolute_radec_reported"] is False
    assert capabilities["einstein_radius"]["primary"]["used_for_mode_grouping"] is True
    assert capabilities["einstein_radius"]["critical_area"]["used_for_mode_grouping"] is False
    assert capabilities["einstein_radius"]["critical_area"]["used_for_einstein_mass"] is False
    assert capabilities["radial_mass_structure"]["used_for_selection"] is False
    assert capabilities["radial_mass_structure"]["used_for_er_modes"] is False
    assert capabilities["epl"]["implied_einstein_radius_field"] == "effective_epl_implied_einstein_radius_arcsec"
    assert capabilities["isodensity_structure"]["enabled"] is True
    assert capabilities["isodensity_structure"]["used_for_selection"] is False
    assert capabilities["central_image_analysis"]["enabled"] is True
    assert capabilities["central_image_analysis"]["used_for_selection"] is False
    assert capabilities["central_image_analysis"]["used_for_er_modes"] is False
    assert capabilities["central_image_analysis"]["used_for_representative_selection"] is False
    assert (tmp_path / "production" / "central_image_profiles.npz").is_file()
    assert (tmp_path / "production" / "central_image_structure.png").is_file()
    with np.load(tmp_path / "production" / "central_image_profiles.npz") as central_npz:
        assert int(central_npz["schema_version"]) == 5
        assert str(central_npz["analysis_status"]) == "single_phenotype"
        assert set(central_npz["phenotype"].tolist()) == {"central_image_bright"}
    assert (tmp_path / "production" / "mass_structure_profiles.npz").is_file()
    assert (tmp_path / "production" / "mass_isodensity_profiles.npz").is_file()
    with np.load(tmp_path / "production" / "mass_isodensity_profiles.npz") as iso_npz:
        assert int(iso_npz["schema_version"]) == 3
        assert "free_q" in iso_npz.files
        assert "fixed_m1_fractional_amplitude" in iso_npz.files
        assert "free_m3_fractional_amplitude" in iso_npz.files
        assert "free_m4_cos" in iso_npz.files
        assert "q" not in iso_npz.files
        assert "m1_fractional_amplitude" not in iso_npz.files
    assert (tmp_path / "production" / "review.ipynb").is_file()
    assert (tmp_path / "production" / "subhalo_screen.ipynb").is_file()
    assert (tmp_path / "production" / "literature_parameters.tsv").is_file()
    first_rows = first["sample_rows"]
    assert "einstein_radius_critical_arcsec" in first_rows[0]
    assert "critical_curve_status" in first_rows[0]
    assert "critical_curve_mass_msun" in first_rows[0]
    assert "critical_curve_mean_kappa" in first_rows[0]
    assert "einstein_mass_log10_msun" in first_rows[0]
    assert "mass_light_offset_east_arcsec" in first_rows[0]
    assert "mass_light_offset_north_arcsec" in first_rows[0]
    assert "lens_light_q_einstein" in first_rows[0]
    assert "effective_epl_implied_einstein_radius_arcsec" in first_rows[0]
    assert "mass_isodensity_free_q_einstein" in first_rows[0]
    assert "mass_pa_einstein_reliable_fraction" in first_rows[0]
    assert first_rows[0]["central_image_in_primary"] is True
    assert first_rows[0]["central_image_phenotype"] == "central_image_bright"
    assert first_rows[0]["source_centroid_x_arcsec"] == 0.05
    assert first_rows[0]["lens_light_center_source"] == "final_lens_light_flux_centroid"
    assert np.isclose(first_rows[0]["mass_light_offset_x_arcsec"], 0.0)
    assert np.isclose(first_rows[0]["mass_light_offset_y_arcsec"], 0.0)
    assert np.isclose(first_rows[0]["source_mass_offset_x_arcsec"], 0.05)
    assert np.isclose(first_rows[0]["source_mass_offset_y_arcsec"], -0.03)
    assert np.isclose(first_rows[0]["source_mass_offset_arcsec"], np.hypot(0.05, -0.03))
    assert first_rows[0]["source_final_owner"] == "external"
    er00_pages = sorted((tmp_path / "production" / "qc" / "mode_er00").glob("collection_*.png"))
    er01_pages = sorted((tmp_path / "production" / "qc" / "mode_er01").glob("collection_*.png"))
    assert len(er00_pages) == 3
    assert len(er01_pages) == 2
    assert not (tmp_path / "production" / "qc" / "mode_gallery_er00.png").exists()

    stale_dir = tmp_path / "production" / "qc" / "mode_er99"
    stale_dir.mkdir(parents=True)
    (stale_dir / "collection_999.png").write_text("stale")
    (tmp_path / "production" / "qc" / "mode_gallery_er99.png").write_text("stale")

    review = {
        "schema_version": 1,
        "representative_sample": "run0000_sample0008",
        "representative_reason": "minority physical branch",
        "er_gap_iqr_override": 0.5,
    }
    (tmp_path / "production" / "review.yaml").write_text(yaml.safe_dump(review, sort_keys=False))
    second = build_production_report(**kwargs)
    assert second["review_status"] == "manual_reviewed"
    assert second["primary_mode"] == "er01"
    assert second["representative_index"] == 8
    assert (tmp_path / "production" / "representative_gallery.png").is_file()
    assert (tmp_path / "production" / "mass_profile.png").is_file()
    assert (tmp_path / "production" / "mass_shape_structure.png").is_file()
    assert (tmp_path / "production" / "mode_structure.png").is_file()
    assert (tmp_path / "production" / "literature_report.md").is_file()
    assert not (tmp_path / "production" / "ensemble.png").exists()
    assert not (tmp_path / "production" / "qc" / "ensemble_spread.png").exists()
    assert (tmp_path / "production" / "qc" / "primary_mode_stability.png").is_file()
    assert not stale_dir.exists()
    assert not (tmp_path / "production" / "qc" / "mode_gallery_er99.png").exists()



def test_mass_profile_stack_truncates_all_samples_to_joint_radial_support():
    # A moving lens-light/fixed-EPL centre changes the maximum radius available
    # before a finite image boundary.  All already-collected profiles must be
    # truncated to the final common support, not only later profiles.
    pairs = [
        (np.asarray([0.05, 0.15, 0.25, 0.35]), np.asarray([4.0, 3.0, 2.0, 1.0])),
        (np.asarray([0.05, 0.15, 0.25]), np.asarray([5.0, 4.0, 3.0])),
        (np.asarray([0.05, 0.15]), np.asarray([6.0, 5.0])),
    ]
    radius, profiles = _stack_common_radial_profiles(pairs, pixel_scale=0.1)
    assert np.allclose(radius, [0.05, 0.15])
    assert profiles.shape == (3, 2)
    assert np.allclose(profiles, [[4.0, 3.0], [5.0, 4.0], [6.0, 5.0]])


def test_mass_profile_stack_rejects_inconsistent_radius_grid():
    pairs = [
        (np.asarray([0.05, 0.15]), np.asarray([2.0, 1.0])),
        (np.asarray([0.05, 0.16]), np.asarray([3.0, 2.0])),
    ]
    with np.testing.assert_raises_regex(ValueError, "radius grid"):
        _stack_common_radial_profiles(pairs, pixel_scale=0.1)

def test_mode_collection_order_is_complete_and_deterministic_best_chi2_first():
    rows = [
        {"sample_id": "sample_c", "einstein_radius_arcsec": 1.02, "chi2": 13.0},
        {"sample_id": "sample_a", "einstein_radius_arcsec": 1.00, "chi2": 9.0},
        {"sample_id": "sample_b", "einstein_radius_arcsec": 1.00, "chi2": 9.0},
        {"sample_id": "outside", "einstein_radius_arcsec": 0.8, "chi2": 1.0},
    ]
    ordered = order_mode_collection_indices(rows, mode_mask=[1, 1, 1, 0])
    assert ordered == [1, 2, 0]
    assert len(set(ordered)) == 3


def test_mode_collection_order_places_missing_chi2_last():
    rows = [
        {"sample_id": "finite_high", "chi2": 12.0},
        {"sample_id": "missing", "chi2": np.nan},
        {"sample_id": "finite_low", "chi2": 4.0},
    ]
    ordered = order_mode_collection_indices(rows, mode_mask=[1, 1, 1])
    assert ordered == [2, 0, 1]


def test_primary_mode_pixel_statistics_exposes_absolute_and_fractional_variation():
    values = np.asarray([
        [[[0.0, 2.0], [4.0, 8.0]]],
        [[[0.0, 4.0], [6.0, 8.0]]],
        [[[0.0, 6.0], [8.0, 8.0]]],
    ], dtype=float)
    stats = _primary_mode_pixel_statistics(values, [0, 1, 2], support_floor_fraction=0.1)
    assert np.allclose(stats["p50"], [[0.0, 4.0], [6.0, 8.0]])
    assert stats["absolute_dispersion"][0, 1] > 0.0
    assert np.isnan(stats["fractional_dispersion"][0, 0])
    assert stats["fractional_dispersion"][0, 1] > 0.0
    assert np.isfinite(stats["fractional_median"])


def test_primary_mode_pixel_statistics_identical_maps_have_zero_dispersion():
    values = np.ones((3, 1, 4, 4), dtype=float)
    stats = _primary_mode_pixel_statistics(values, [0, 1, 2])
    assert np.allclose(stats["absolute_dispersion"], 0.0)
    assert np.allclose(stats["fractional_dispersion"], 0.0)


def test_mode_collection_weighted_residual_uses_sigma_and_valid_mask():
    model = np.asarray([[[3.0, 4.0], [5.0, 6.0]]])
    observation = np.asarray([[[1.0, 2.0], [1.0, 2.0]]])
    sigma = np.asarray([[[2.0, 1.0], [2.0, 2.0]]])
    valid = np.asarray([[[1.0, 0.0], [1.0, 1.0]]])
    residual = _weighted_residual_for_collection(model, observation, sigma=sigma, valid_mask=valid)
    assert np.allclose(residual[[0, 1, 1], [0, 0, 1]], [1.0, 2.0, 2.0])
    assert np.isnan(residual[0, 1])


def test_mode_collection_observation_payload_can_use_physical_sample_suffix():
    payload = np.arange(3 * 4, dtype=float).reshape(3, 1, 2, 2)
    row = {"sample_id": "run0007_sample0002"}
    item = _sample_aligned_payload_item(payload, index=7, row=row, total_rows=10)
    assert np.array_equal(item, payload[2])


def test_mode_collection_residual_has_colorbar_for_every_row(tmp_path: Path, monkeypatch):
    import utils.production_report as production_report

    calls = []
    real_imshow = production_report._imshow_quantity
    def fake_imshow(fig, ax, image, quantity, *, add_colorbar=True):
        calls.append((quantity, bool(add_colorbar)))
        return real_imshow(fig, ax, image, quantity, add_colorbar=add_colorbar)

    monkeypatch.setattr(production_report, "_imshow_quantity", fake_imshow)
    values = np.ones((2, 1, 4, 4), dtype=float)
    rows = [
        {"sample_id": "run0000_sample0000", "einstein_radius_arcsec": 1.0, "source_hlr_arcsec": 0.1, "effective_epl_gamma_prime": 2.0, "weighted_residual_statistic": 1.0},
        {"sample_id": "run0000_sample0001", "einstein_radius_arcsec": 1.1, "source_hlr_arcsec": 0.1, "effective_epl_gamma_prime": 2.0, "weighted_residual_statistic": 1.0},
    ]
    _plot_mode_collection_page(
        tmp_path / "collection.png", [0, 1], rows, values, values, values, values, values,
        values, values, values, title="test",
    )
    residual_calls = [add for quantity, add in calls if quantity == "residual"]
    assert residual_calls == [True, True]


def test_production_lens_light_center_prefers_reference_geometry_over_map_centroid():
    geometry = {"center_yx": torch.tensor([[6.0, 8.0]], dtype=torch.float32)}
    light = np.zeros((1, 5, 5), dtype=float)
    light[0, 0, 0] = 1.0  # deliberately inconsistent fallback centroid
    resolved = _production_lens_light_center(
        geometry=geometry, batch_index=0,
        measurement_center_yx=(5.0, 5.0), measurement_shape_hw=(11, 11),
        measurement_pixel_scale=0.1,
        convergence_shape_hw=(11, 11), convergence_center_yx=(5.0, 5.0),
        convergence_pixel_scale=0.1, lens_light_image=light, lens_light_pixel_scale=0.1,
    )
    assert resolved["source"] == "active_lens_light_reference_geometry"
    assert resolved["center_yx_convergence"] == (6.0, 8.0)
    assert np.isclose(resolved["x_arcsec"], 0.3)
    assert np.isclose(resolved["y_arcsec"], 0.1)


def test_production_lens_light_center_uses_final_light_flux_centroid_fallback():
    light = np.zeros((1, 5, 5), dtype=float)
    light[0, 2, 3] = 1.0
    resolved = _production_lens_light_center(
        geometry=None, batch_index=0,
        measurement_center_yx=(5.0, 5.0), measurement_shape_hw=(11, 11),
        measurement_pixel_scale=0.1,
        convergence_shape_hw=(11, 11), convergence_center_yx=(5.5, 5.5),
        convergence_pixel_scale=0.1, lens_light_image=light, lens_light_pixel_scale=0.2,
    )
    assert resolved["source"] == "final_lens_light_flux_centroid"
    assert np.isclose(resolved["x_arcsec"], 0.2)
    assert np.isclose(resolved["y_arcsec"], 0.0)
    assert np.allclose(resolved["center_yx_convergence"], (5.0, 7.0))


def test_production_light_center_uses_physical_grid_origin_with_embedded_fov():
    # The fitted light point is (x,y)=(0.10,0.05) arcsec. The observation
    # anchor differs from the grid origin; it must not redefine model offsets.
    resolved = _production_lens_light_center(
        geometry={"center_yx": torch.tensor([[6.0, 7.0]])}, batch_index=0,
        measurement_center_yx=(6.0, 5.0), measurement_shape_hw=(11, 11),
        measurement_pixel_scale=0.05,
        convergence_shape_hw=(11, 11), convergence_center_yx=(5.5, 5.0),
        convergence_pixel_scale=0.1,
    )
    assert resolved["center_yx_convergence"] == (5.5, 6.0)
    assert np.isclose(resolved["x_arcsec"], 0.10)
    assert np.isclose(resolved["y_arcsec"], 0.05)


def test_gallery_weights_er_more_than_hlr_without_using_hlr_for_grouping():
    rows = [
        {"sample_id": "rep", "einstein_radius_arcsec": 1.0, "source_hlr_arcsec": 0.5},
        {"sample_id": "same_er", "einstein_radius_arcsec": 1.001, "source_hlr_arcsec": 0.8},
        {"sample_id": "same_hlr", "einstein_radius_arcsec": 1.08, "source_hlr_arcsec": 0.501},
    ]
    selected = select_gallery_indices(rows, primary_mask=[1,1,1], representative_index=0, gallery_size=3, er_weight=4.0)
    assert selected[0] == 0
    assert set(selected) == {0,1,2}


def test_representative_figures_accept_critical_curve_and_caustic_overlays(tmp_path: Path):
    size = 16
    yy, xx = np.mgrid[:size, :size]
    source = np.asarray([
        [np.exp(-((xx - 8.5) ** 2 + (yy - 8.0) ** 2) / 10.0)],
        [np.exp(-((xx - 7.0) ** 2 + (yy - 8.5) ** 2) / 10.0)],
    ], dtype=float)
    kappa = np.asarray([
        [1.0 + 0.2 * np.exp(-((xx - 7.5) ** 2 + (yy - 7.5) ** 2) / 14.0)],
        [1.0 + 0.15 * np.exp(-((xx - 8.5) ** 2 + (yy - 8.0) ** 2) / 14.0)],
    ], dtype=float)
    lens_light = 0.5 * source
    rows = [
        {
            "sample_id": "run0000_sample0000",
            "einstein_radius_arcsec": 1.20,
            "source_hlr_arcsec": 0.21,
            "source_grid_center_x_arcsec": 0.00,
            "source_grid_center_y_arcsec": 0.00,
        },
        {
            "sample_id": "run0000_sample0001",
            "einstein_radius_arcsec": 1.42,
            "source_hlr_arcsec": 0.24,
            "source_grid_center_x_arcsec": 0.05,
            "source_grid_center_y_arcsec": -0.03,
        },
    ]
    curve = np.asarray([[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1], [-0.1, -0.1]], dtype=float)
    caustic = np.asarray([[-0.05, 0.00], [0.00, -0.04], [0.04, 0.01], [0.00, 0.05], [-0.05, 0.00]], dtype=float)
    critical_curves = [
        CriticalCurveResult(1.2, 4.5, "selected_enclosing", 1, 1, True, True, curve, caustic),
        CriticalCurveResult(1.4, 5.0, "selected_enclosing", 1, 1, True, True, curve, caustic),
    ]
    mode_info = {
        "summaries": [
            {"mode_id": "er00", "count": 1, "er_median_arcsec": 1.20},
            {"mode_id": "er01", "count": 1, "er_median_arcsec": 1.42},
        ]
    }

    _plot_representative_gallery(
        tmp_path / "representative_gallery.png",
        [0, 1],
        rows,
        source,
        kappa,
        lens_light,
        title="test gallery",
        critical_curves=critical_curves,
        source_pixel_scale=0.05,
        convergence_pixel_scale=0.06,
    )
    _plot_mode_representatives(
        tmp_path / "mode_representatives.png",
        mode_representatives={"er00": 0, "er01": 1},
        primary_mode="er00",
        mode_info=mode_info,
        rows=rows,
        source=source,
        kappa=kappa,
        lens_light=lens_light,
        critical_curves=critical_curves,
        source_pixel_scale=0.05,
        convergence_pixel_scale=0.06,
    )
    assert (tmp_path / "representative_gallery.png").is_file()
    assert (tmp_path / "mode_representatives.png").is_file()


def test_mass_diagnostic_visual_contract_separates_global_epl_and_shape_estimators():
    import inspect
    import utils.production_report as production_report

    profile_source = inspect.getsource(production_report._plot_mass_profile)
    shape_source = inspect.getsource(production_report._plot_mass_shape_structure)

    assert "Representative effective EPL" in profile_source
    assert "Effective EPL fit directly to pixelwise-p50 κ" in profile_source
    assert "Effective EPL fit directly to pixelwise-mean κ" in profile_source
    assert "Representative log κ − log effective EPL" in profile_source
    assert "Pixelwise-p50 log κ − log effective EPL" in profile_source
    assert "Pixelwise-mean log κ − log effective EPL" in profile_source
    assert "figsize=(22.0, 20.6)" in profile_source
    assert "GridSpec(4, 1" in profile_source
    assert "width_ratios=[1.75, 1.0]" in profile_source
    assert "bottom_right = bottom[1].subgridspec(2, 1" in profile_source
    assert "— comparison region" in profile_source
    assert "primary κ mean" in profile_source
    assert "pixelwise-mean κ" in profile_source
    assert "pixelwise-mean fit" in profile_source

    assert "GridSpec(5, 1" in shape_source
    assert "figsize=(22.0, 25.0)" in shape_source
    assert "Pixelwise mean κ: contours + fitted ellipses" in shape_source
    assert "Pixelwise-p50 log κ − log global effective EPL" in shape_source
    assert "Pixelwise-mean log κ − log global effective EPL" in shape_source
    assert "Annular EPL-equivalent ellipticity q(R)" in shape_source
    assert "Fixed-centre isodensity ellipticity q(R)" in shape_source
    assert "direct pixelwise-mean map" in shape_source
    assert 'label=f"{label} direct pixelwise-p50 map"' in shape_source
    assert 'label=f"{label} direct pixelwise-mean map"' in shape_source
    assert "Isodensity departure from best ellipse" in shape_source
    assert "Arc azimuthal data support" in shape_source
    assert "width_ratios=[1.0, 1.0]" in shape_source
    assert "np.nanpercentile(stack, [16, 50, 84]" in shape_source
    assert "ax_mult.fill_between" in shape_source
    # The actual contour + fitted-ellipse overlay is intentionally preserved on
    # the representative, p50-kappa and mean-kappa maps, and deliberately absent
    # from the global-EPL residual panels.
    assert shape_source.count("_add_isodensity_overlay(") == 3



def test_observation_import_resolves_mass_window_dependencies_before_sampling():
    """Exercise both a coherent and a stale loaded owner before sampling starts."""
    import importlib
    import multiprocessing
    import sys
    ctx = multiprocessing.get_context('fork')
    for stale in (False, True):
        reader, writer = ctx.Pipe(duplex=False)
        def check_import():
            for name in ('utils.observation_evaluation', 'utils.production_report',
                         'utils.production_mass_windows'):
                sys.modules.pop(name, None)
            if stale:
                import utils.effective_epl as owner
                del owner.resolve_epl_fit_annulus
            try:
                importlib.import_module('utils.observation_evaluation')
            except ImportError as exc:
                writer.send(str(exc))
            else:
                writer.send(None)
            finally:
                writer.close()
        process = ctx.Process(target=check_import)
        process.start()
        writer.close()
        process.join(timeout=30)
        if process.is_alive():
            process.terminate()
            process.join()
            raise AssertionError('Mass-window startup import did not finish')
        assert process.exitcode == 0
        result = reader.recv()
        reader.close()
        assert ('resolve_epl_fit_annulus' in result) if stale else result is None
