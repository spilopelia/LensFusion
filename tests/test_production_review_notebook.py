import json
from pathlib import Path

import numpy as np


def test_production_review_notebook_rebuild_contract():
    path = Path(__file__).resolve().parents[1] / "notebooks" / "production_review.ipynb"
    nb = json.loads(path.read_text())
    source = "\n".join("".join(cell.get("source", [])) for cell in nb.get("cells", []))
    assert "FORCE_INCLUDE" in source
    assert "FORCE_EXCLUDE" in source
    assert "REPRESENTATIVE_SAMPLE" in source
    assert "REPRESENTATIVE_REASON" in source
    assert "ER_GAP_IQR_OVERRIDE" in source
    assert "MINIMUM_MODE_SIZE_OVERRIDE" in source
    assert "PRIMARY_GROUP_MODE" in source
    assert "PRIMARY_ER_MIN_ARCSEC" in source
    assert "PRIMARY_ER_MAX_ARCSEC" in source
    assert "PRIMARY_INCLUDE" in source
    assert "PRIMARY_EXCLUDE" in source
    assert "AUTO_WINDOW_LOCAL_FRACTION" in source
    assert "AUTO_WINDOW_MAD_SCALE" in source
    assert "AUTO_WINDOW_MIN_FRACTION_OF_REPRESENTATIVE" in source
    assert "AUTO_WINDOW_MAX_FRACTION_OF_REPRESENTATIVE" in source
    assert "auto_window" in source
    assert "explicit_window" in source
    assert "automatic_mode" in source
    assert "reviewed_primary_er" in source
    assert "authoritative for this execution" in source
    assert "reference only" in source
    assert "lock" in source.lower()
    assert "regroup" in source.lower()
    assert "inspect_er_mode_grouping_from_cache" in source
    assert "Final reviewed grouping" in source
    assert "selection.yaml" in source
    assert "review.yaml" in source
    assert "STRONG_LENSING_REPO_ROOT" in source
    assert "sys.path.insert" in source
    assert "rebuild_production_report_from_cache" in source
    assert "refresh_review_notebook=False" in source
    assert "STRONG_LENSING_RESULT_ROOT" in source
    assert "PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)" in source
    assert source.index("sys.path.insert") < source.index("from utils.production_report import")
    for artifact in ("literature_report.md", "summary.tsv", "modes.tsv", "samples.tsv", "mode_er", "collection_"):
        assert artifact in source
    assert "PRODUCTION_DIR.glob('*.png')" in source
    assert "central_image_structure.png" in source
    assert "central_image_profiles.npz" in source
    assert "single_phenotype" in source
    assert "threshold is never moved" in source
    assert "maintained kappa peak" in source
    assert "inner_effective_slope" in source
    assert "central_aperture_mean_kappa" in source
    assert "arcseconds" in source
    assert "p16-p84 spread is retained" in source
    assert "position_diagnostics.png" not in source
    assert "MODE_ASSIGNMENTS" not in source
    assert "subhalo_screen.ipynb" in source


def test_generated_review_notebook_stays_inside_production(tmp_path):
    from utils.production_report import _copy_review_notebook, _copy_subhalo_screen_notebook

    production_dir = tmp_path / "result" / "production"
    production_dir.mkdir(parents=True)
    _copy_review_notebook(production_dir)
    _copy_subhalo_screen_notebook(production_dir)

    assert (production_dir / "review.ipynb").is_file()
    assert (production_dir / "subhalo_screen.ipynb").is_file()
    assert not (production_dir.parent / "review.ipynb").exists()
    assert not (production_dir.parent / "subhalo_screen.ipynb").exists()


def test_notebook_folder_keeps_only_canonical_maintained_replacements():
    notebook_dir = Path(__file__).resolve().parents[1] / "notebooks"
    assert (notebook_dir / "production_review.ipynb").is_file()
    assert (notebook_dir / "production_subhalo_screen.ipynb").is_file()
    assert (notebook_dir / "forward_mock_measurement_preview.ipynb").is_file()
    assert (notebook_dir / "physical_units_validation.ipynb").is_file()
    assert (notebook_dir / "ranked_subhalo_actual_response_replot.ipynb").is_file()
    assert not list(notebook_dir.glob("*FULL_REPLACEMENT*.ipynb"))


def test_production_review_notebook_bootstraps_missing_production_dir(tmp_path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    result_root = tmp_path / "legacy_result"
    (result_root / "evaluation").mkdir(parents=True)
    # Discovery only checks for the canonical cache path in the bootstrap cell;
    # the cache is not loaded until the explicit rebuild cell.
    (result_root / "evaluation" / "evaluation_data.pt").write_bytes(b"placeholder")

    monkeypatch.setenv("STRONG_LENSING_REPO_ROOT", str(repo_root))
    monkeypatch.setenv("STRONG_LENSING_RESULT_ROOT", str(result_root))
    monkeypatch.chdir(tmp_path)

    path = repo_root / "notebooks" / "production_review.ipynb"
    nb = json.loads(path.read_text())
    bootstrap = "".join(nb["cells"][1].get("source", []))
    namespace = {}
    exec(bootstrap, namespace, namespace)

    assert namespace["RESULT_DIR"] == result_root.resolve()
    assert namespace["PRODUCTION_DIR"] == (result_root / "production").resolve()
    assert (result_root / "production").is_dir()


def test_rebuild_production_report_recovers_legacy_cache_without_production_rows(tmp_path, monkeypatch):
    import torch
    import yaml
    import utils.production_report as production_report

    result_root = tmp_path / "legacy_result"
    (result_root / "evaluation").mkdir(parents=True)
    (result_root / ".hydra").mkdir(parents=True)
    hydra_cfg = {
        "production": {
            "enabled": True,
            "central_image": {"enabled": False},
            "system_info": {"system_id": "legacytest", "sources": [{"type": "explicit", "lens_redshift": 0.2, "source_redshift": 0.6}]},
            "mode_review": {}, "qc": {}, "epl": {"fit_radius_re": [0.5, 1.5]},
        },
        "data": {"image_paths": "legacytest.fits"},
    }
    (result_root / ".hydra" / "config.yaml").write_text(yaml.safe_dump(hydra_cfg, sort_keys=False))

    source = torch.zeros((1, 2, 1, 5, 5), dtype=torch.float32)
    source[0, 0, 0, 2, 2] = 1.0
    source[0, 1, 0, 2, 3] = 1.0
    cache = {
        "y_n": torch.ones((1, 1, 5, 5), dtype=torch.float32),
        "full_y_samples": torch.ones((1, 2, 1, 5, 5), dtype=torch.float32),
        "full_y_source_only_samples": torch.ones((1, 2, 1, 5, 5), dtype=torch.float32),
        "full_source_samples": source,
        "full_convergence_samples": torch.ones((1, 2, 1, 5, 5), dtype=torch.float32),
        "full_lens_light_samples": torch.ones((1, 2, 1, 5, 5), dtype=torch.float32),
        "sigma": torch.ones((2, 1, 5, 5), dtype=torch.float32),
        "eval_mask": torch.ones((2, 1, 5, 5), dtype=torch.float32),
        "pixel_scales": {"source": 0.1, "convergence": 0.1, "lens_light": 0.1},
        "fovs": {"source": 0.4, "convergence": 0.4, "lens_light": 0.4, "measurement": 0.4},
        "source_grid_center": [0.0, 0.0],
        "measurement_center_yx": (2.0, 2.0),
        "measurement_shape_hw": (5, 5),
    }
    # Resolve real finite crossings, rather than relying on stale scalar rows.
    cache["full_convergence_samples"].zero_()
    cache["full_convergence_samples"][0, 0, 0, 2, 2] = 3.0
    cache["full_convergence_samples"][0, 1, 0, 2, 2] = 3.1
    torch.save(cache, result_root / "evaluation" / "evaluation_data.pt")

    header = [
        "run_id", "sample_id", "accepted", "rejection_reason", "chi2", "nu", "chi2_minus_nu",
        "abs_chi2_minus_nu", "chi2_per_valid_pixel", "einstein_radius", "source_hlr", "lens_light_hlr",
        "source_amplitude", "lens_light_amplitude", "source_init_amplitude",
    ]
    rows = [
        [0, "run0000_sample0001", True, "", 10, 9, 1, 1, 1.1, 1.01, 0.2, 0.7, 1.0, 1.0, 1.0],
        [0, "run0000_sample0000", True, "", 9, 9, 0, 0, 1.0, 1.00, 0.2, 0.7, 1.0, 1.0, 1.0],
    ]
    with (result_root / "chi2_ranking.tsv").open("w", newline="") as handle:
        import csv
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)

    captured = {}
    def fake_build(**kwargs):
        captured.update(kwargs)
        return {"enabled": True}
    monkeypatch.setattr(production_report, "build_production_report", fake_build)

    result = production_report.rebuild_production_report_from_cache(result_root)
    assert result["legacy_cache_compatibility_used"] is True
    assert [row["sample_id"] for row in captured["candidate_rows"]] == ["run0000_sample0000", "run0000_sample0001"]
    assert all(row["source_hlr"] == 0.0 for row in captured["candidate_rows"])
    assert all(row["einstein_radius"] < 0.2 for row in captured["candidate_rows"])
    assert len(captured["source_geometry_rows"]) == 2
    assert captured["source_geometry_rows"][0]["source_flux_centroid_x_arcsec"] == 0.0
    assert captured["source_geometry_rows"][1]["source_flux_centroid_x_arcsec"] > 0.0
    assert captured["production_config"]["system_info"]["system_id"] == "legacytest"
    assert captured["observation_meta"]["image_paths"] == "legacytest.fits"
    assert np.isclose(captured["measurement_pixel_scale"], 0.1)

    # Central-image classification must not silently borrow convergence-grid
    # geometry when a historical cache lacks an exact measurement FoV. The
    # subhalo screen owns its narrower plotting/QC compatibility fallback.
    cache_without_measurement_fov = dict(cache)
    cache_without_measurement_fov["fovs"] = {
        key: value for key, value in cache["fovs"].items() if key != "measurement"
    }
    torch.save(cache_without_measurement_fov, result_root / "evaluation" / "evaluation_data.pt")
    captured.clear()
    production_report.rebuild_production_report_from_cache(result_root)
    assert captured["measurement_pixel_scale"] is None

    # Restore the exact cache before exercising the grouping preview helper.
    torch.save(cache, result_root / "evaluation" / "evaluation_data.pt")
    preview = production_report.inspect_er_mode_grouping_from_cache(
        result_root, er_gap_iqr_override=1.25, minimum_mode_size_override=2,
    )
    assert preview["candidate_count"] == 2
    from utils.lensing_quantities import einstein_radius_hard
    measured_er = einstein_radius_hard(cache["full_convergence_samples"][0,:,0], .1).numpy()
    assert np.isclose(preview["iqr_arcsec"], np.subtract(*np.percentile(measured_er, [75,25])))
    assert preview["effective_minimum_er_gap_iqr"] == 1.25
    assert preview["effective_minimum_mode_size"] == 2
    assert np.isclose(preview["required_gap_arcsec"], 1.25 * preview["gap_scale_arcsec"])


def test_production_subhalo_screen_notebook_contract():
    import json
    path = Path(__file__).resolve().parents[1] / "notebooks" / "production_subhalo_screen.ipynb"
    nb = json.loads(path.read_text())
    source = "\n".join("".join(cell.get("source", [])) for cell in nb.get("cells", []))
    assert "production-owned diagnostic" in source
    assert "arc mask is **not a hard search" in source.lower()
    assert "summary.json" in source
    assert "candidates.tsv" in source
    assert "mode_summary.tsv" in source
    assert "*01_mode_diagnostic.png" in source
    assert "*candidate_C*_detail.png" in source
    assert "screen_class" in source
    assert "qc_status" in source
    assert "support_region" in source
    assert "light_qc_status" in source
    # Scientific screening belongs to utils.subhalo_screen / production_report,
    # not to notebook execution.
    assert "fit_epl_residual_stack(" not in source
    assert "propose_candidates(" not in source
    assert "MEASUREMENT_DISPLAY_MODE" not in source


def test_rebuild_rejects_insufficient_cache_before_rendering(tmp_path):
    import pytest
    import torch
    import utils.production_report as production_report

    result_root = tmp_path / "stale_result"
    (result_root / "evaluation").mkdir(parents=True)
    tensor = torch.ones((1, 1, 1, 5, 5), dtype=torch.float32)
    torch.save(
        {
            "y_n": torch.ones((1, 1, 5, 5), dtype=torch.float32),
            "full_y_samples": tensor,
            "full_y_source_only_samples": tensor,
            "full_source_samples": tensor,
            "full_convergence_samples": tensor,
            "pixel_scales": {"source": 0.1, "convergence": 0.1, "lens_light": 0.1},
            "fovs": {"source": 0.4, "convergence": 0.4, "lens_light": 0.4, "measurement": 0.4},
            "measurement_center_yx": (2.0, 2.0),
            "measurement_shape_hw": (5, 5),
            "production_arc_mask": torch.ones((1, 1, 5, 5), dtype=torch.bool),
            "production_config": {"central_image": {"enabled": True}},
        },
        result_root / "evaluation" / "evaluation_data.pt",
    )

    with pytest.raises(RuntimeError, match="Evaluation cache is insufficient") as exc:
        production_report.rebuild_production_report_from_cache(result_root)
    assert "source_only_pre_psf" in str(exc.value)


def test_result_local_notebook_lifecycle_preserves_edits_and_refreshes_explicitly(tmp_path):
    from utils.production_report import _ensure_production_notebooks
    production = tmp_path / "production"
    production.mkdir()
    review, screen = _ensure_production_notebooks(production)
    canonical_review, canonical_screen = review.read_bytes(), screen.read_bytes()
    review.write_bytes(b"user review controls")
    screen.write_bytes(b"user screening notes")
    _ensure_production_notebooks(production)
    assert review.read_bytes() == b"user review controls"
    assert screen.read_bytes() == b"user screening notes"
    screen.unlink()
    _ensure_production_notebooks(production)
    assert review.read_bytes() == b"user review controls"
    assert screen.read_bytes() == canonical_screen
    _ensure_production_notebooks(production, refresh=True)
    assert review.read_bytes() == canonical_review
    assert screen.read_bytes() == canonical_screen
