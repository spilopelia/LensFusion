from pathlib import Path

import numpy as np
import torch

import utils.mock_post_eval_qc as qc


def _metrics():
    # Eight systems spanning the four primary recovery states, non-evaluable,
    # secondary component mismatch, stochastic instability, and chi2 miss.
    n = 8
    return {
        "sample_ids": np.arange(100, 100 + n),
        "selected_run_idx": np.zeros(n, dtype=int),
        "num_runs": 3,
        "base_gt_eligible": np.ones(n, dtype=bool),
        "recovery_gt_eligible": np.ones(n, dtype=bool),
        "selected_run_success": np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=bool),
        "recovery_state_code": np.array([0, 1, 2, 3, 4, 5, 4, 2], dtype=int),
        "er_selected_pass": np.array([1, 1, 1, 0, 0, 0, 0, 1], dtype=bool),
        "source_r50_selected_pass": np.array([1, 1, 0, 1, 0, 0, 0, 0], dtype=bool),
        "source_fragmentation_selected_pass": np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=bool),
        "recovery_criteria_code_selected": np.array([7, 6, 5, 3, 0, -1, 0, 4], dtype=np.int8),
        "source_fragmentation_delta_failure_threshold": 0.10,
        "selected_source_topology_assessable": np.ones(n, dtype=bool),
        "source_connected_component_count_gt": np.ones(n, dtype=int),
        "selected_source_connected_component_count": np.array([1, 2, 1, 1, 2, 1, 1, 2], dtype=int),
        "source_fragmented_significant_flux_fraction_gt": np.array([0.0, 0.0, 0.05, 0.0, 0.1, 0.0, 0.02, 0.0]),
        "selected_source_fragmented_significant_flux_fraction": np.array([0.0, 0.6, 0.08, 0.02, 0.4, 0.0, 0.7, 0.1]),
        "source_fragmented_significant_flux_fraction_delta_selected": np.array([0.0, 0.6, 0.03, 0.02, 0.3, 0.0, 0.68, 0.1]),
        "source_r50_gt": np.linspace(0.1, 0.8, n),
        "er_fractional_error_selected": np.array([0.0, 0.01, 0.01, 0.4, 0.4, np.nan, 0.4, 0.02]),
        "source_r50_log10_ratio_selected": np.array([0.0, 0.02, 0.3, 0.02, 0.3, np.nan, 0.4, 0.2]),
        "magnification_log10_ratio_selected": np.zeros(n),
        "lens_r50_fractional_error_selected": np.linspace(0.0, 0.7, n),
        "arc_source_fraction_error_selected": np.linspace(0.0, 0.35, n),
        "deflected_source_arc_normalized_l1_error_selected": np.array([0.01, 0.4, 0.2, 0.3, 0.8, np.nan, 0.9, 0.1]),
        "deflected_source_arc_flux_gt": np.ones(n),
        "deflected_source_arc_flux_selected": np.linspace(0.8, 1.2, n),
        "lens_scalar_effective_epl_shape_tensor_error_best": np.array([0.10, 0.20, 0.15, 0.18, 0.30, 0.10, 0.05, 0.16]),
        "lens_scalar_effective_epl_gamma_prime_error_best": np.array([0.10, 0.20, 0.15, 0.18, 0.30, 0.10, 0.05, 0.16]),
        "lens_scalar_mass_center_error_over_gt_er_best": np.array([0.10, 0.20, 0.15, 0.18, 0.30, 0.10, 0.05, 0.16]),
        "n_recovery_pass": np.array([3, 2, 1, 1, 0, 0, 0, 1]),
        "chi2_recovery_miss": np.array([0, 0, 0, 0, 0, 0, 1, 0], dtype=bool),
        "chi2_norm_selected": np.linspace(1.0, 2.0, n),
        "chi2_norm_all": np.tile(np.linspace(1.0, 2.0, n), (3, 1)),
        "recovery_pass_runs": np.array([
            [1, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 1],
            [1, 0, 0, 0, 0, 0, 0, 0],
        ], dtype=bool),
        "er_runs": np.ones((3, n)),
        "er_gt": np.ones(n),
        "source_r50_raw_runs": np.ones((3, n)),
        "source_r50_gt": np.ones(n),
        "magnification_log10_ratio_runs": np.zeros((3, n)),
        "source_n_comp_gt": np.ones(n, dtype=int),
        "source_n_comp_runs": np.ones((3, n), dtype=int),
    }


def test_qc_selection_separates_primary_states_and_secondary_tags():
    selected = qc.select_mock_qc_samples(_metrics(), max_samples_per_mode=50)
    assert selected["primary/er_r50_recovered/fragmentation_pass"].tolist() == [0]
    assert selected["primary/er_r50_recovered/fragmentation_fail"].tolist() == [1]
    assert selected["primary/er_recovered_r50_failed/fragmentation_pass"].tolist() == [2]
    assert selected["primary/er_recovered_r50_failed/fragmentation_fail"].tolist() == [7]
    assert selected["primary/r50_recovered_er_failed/fragmentation_pass"].tolist() == [3]
    assert selected["primary/r50_recovered_er_failed/fragmentation_fail"].tolist() == []
    assert selected["primary/er_r50_failed/fragmentation_pass"].tolist() == []
    assert selected["primary/er_r50_failed/fragmentation_fail"].tolist() == [4, 6]
    assert selected["primary/non_evaluable"].tolist() == [5]
    assert selected["secondary/r50_only_mass_structure_examples"].tolist() == [3]
    assert selected["secondary/scalar_mismatch_structural_counterexamples"].tolist() == [6, 4]
    assert selected["secondary/fragmentation_failure_extremes"].tolist() == [6, 1, 4, 7]
    assert selected["secondary/measurement_fidelity_extremes"].tolist() == [6, 4, 1, 3, 2, 7, 0]
    assert "secondary/joint_recovery_added_source_components" not in selected
    assert "secondary/er_only_source_topology_agreement" not in selected
    assert "secondary/er_only_added_source_components" not in selected
    assert "secondary/joint_mismatch_source_topology_agreement" not in selected
    assert "secondary/source_fragmentation_extremes" not in selected
    assert selected["secondary/stochastic_instability"].tolist() == [1, 2, 3, 7]
    assert selected["secondary/chi2_recovery_miss"].tolist() == [6]

def test_qc_renderer_reuses_ranked_grid_and_passes_lens_light(monkeypatch, tmp_path):
    calls = []

    def fake_ranked_grid(**kwargs):
        calls.append(kwargs)
        root = Path(kwargs["root"])
        target = root / ("png" if kwargs.get("separate_format_dirs") else "") / kwargs["out_name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"png")
        return str(target)

    monkeypatch.setattr(qc, "plot_chi2_ranked_grid", fake_ranked_grid)
    metrics = _metrics()
    n = len(metrics["sample_ids"])
    runs = 3
    gt = torch.ones(n, 1, 8, 8)
    run_maps = torch.ones(runs, n, 1, 8, 8)

    result = qc.generate_mock_qc_galleries(
        out_dir=tmp_path / "supplementary" / "qc",
        metrics=metrics,
        source=gt,
        convergence=gt,
        gt_lens_light=gt * 2,
        y_gt=gt * 3,
        y_n=gt * 3,
        gt_y_source_only=gt,
        full_src_samples=run_maps,
        full_conv_samples=run_maps,
        full_lens_light_samples=run_maps * 2,
        full_y_samples=run_maps * 3,
        full_y_source_only_samples=run_maps,
        sigma=0.1,
        eval_mask=torch.ones_like(gt, dtype=torch.bool),
        selected_chi2_raw=np.full(n, 16.0),
        selected_chi2_per_valid=np.full(n, 1.0),
        selected_nvalid=np.full(n, 16.0),
        chi2_raw_all=np.full((runs, n), 16.0),
        chi2_per_valid_all=np.ones((runs, n)),
        nvalid_all=np.full((runs, n), 16.0),
        panel_mode="joint",
        sampler_label="Joint recon",
        fov_source_arcsec=1.0,
        fov_conv_arcsec=7.68,
        fov_light_arcsec=7.68,
        fov_meas_arcsec=7.68,
        rows_per_page=4,
        max_samples_per_mode=8,
        manifest_path=tmp_path / "diagnostics" / "qc_manifest.tsv",
    )

    assert calls
    assert all(call["gt_lens_light"] is not None for call in calls)
    assert all(call["full_lens_light_samples"] is not None for call in calls)
    assert all(call["include_measurement_decomposition"] for call in calls)
    assert all(call["gt_y_source_only"] is not None for call in calls)
    assert all(np.allclose(call["valid_pixel_count_per_sample"], 16.0) for call in calls)
    assert all(np.allclose(call["chi2_per_valid_sample"], 1.0) for call in calls)
    assert all(call["separate_format_dirs"] is True for call in calls)
    assert all("twilight" not in str(call) for call in calls)
    assert all(1.80 <= float(call["rank_column_width_ratio"]) <= 1.90 for call in calls)
    assert all(17.5 <= float(call["rank_column_title_fontsize"]) <= 18.5 for call in calls)
    assert all(10.0 <= float(call["rank_text_fontsize"]) <= 11.0 for call in calls)
    assert all(call["rank_text_ha"] == "left" for call in calls)
    assert all(call["show_psnr"] is False for call in calls)
    assert all(call["light_display_mode"] == "shared_pair_peak" for call in calls)
    assert all(call["invalid_pixel_color"] is None for call in calls)
    stochastic_calls = [call for call in calls if "stochastic_instability" in str(call["root"])]
    assert stochastic_calls
    assert all("per_run" in str(call["root"]) for call in stochastic_calls)
    assert "secondary/stochastic_instability" not in result
    assert "secondary/stochastic_instability/per_run" in result
    assert Path(result["manifest"]).is_file()


def test_qc_renderer_does_not_eagerly_delete_previous_pages(monkeypatch, tmp_path):
    calls = []

    def fake_ranked_grid(**kwargs):
        calls.append(kwargs)
        root = Path(kwargs["root"])
        target = root / ("png" if kwargs.get("separate_format_dirs") else "") / kwargs["out_name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"current")
        return str(target)

    monkeypatch.setattr(qc, "plot_chi2_ranked_grid", fake_ranked_grid)
    metrics = _metrics()
    n = len(metrics["sample_ids"])
    runs = 3
    gt = torch.ones(n, 1, 8, 8)
    run_maps = torch.ones(runs, n, 1, 8, 8)
    qc_root = tmp_path / "supplementary" / "qc"
    stale_dir = qc_root / "primary" / "joint_recovery"
    stale_dir.mkdir(parents=True)
    stale = stale_dir / "png" / "collection_998.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale")
    unrelated = stale_dir / "manual_note.png"
    unrelated.write_bytes(b"keep")
    manifest = tmp_path / "diagnostics" / "qc_manifest.tsv"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("stale manifest\n")

    qc.generate_mock_qc_galleries(
        out_dir=qc_root,
        metrics=metrics,
        source=gt,
        convergence=gt,
        gt_lens_light=gt * 2,
        y_gt=gt * 3,
        y_n=gt * 3,
        gt_y_source_only=gt,
        full_src_samples=run_maps,
        full_conv_samples=run_maps,
        full_lens_light_samples=run_maps * 2,
        full_y_samples=run_maps * 3,
        full_y_source_only_samples=run_maps,
        sigma=0.1,
        eval_mask=torch.ones_like(gt, dtype=torch.bool),
        selected_chi2_raw=np.full(n, 16.0),
        selected_chi2_per_valid=np.full(n, 1.0),
        selected_nvalid=np.full(n, 16.0),
        chi2_raw_all=np.full((runs, n), 16.0),
        chi2_per_valid_all=np.ones((runs, n)),
        nvalid_all=np.full((runs, n), 16.0),
        panel_mode="joint",
        sampler_label="Joint recon",
        fov_source_arcsec=1.0,
        fov_conv_arcsec=7.68,
        fov_light_arcsec=7.68,
        fov_meas_arcsec=7.68,
        rows_per_page=4,
        max_samples_per_mode=8,
        manifest_path=manifest,
    )

    # Stale-page retirement is deliberately deferred to the aggregate artifact
    # manifest after the full post-eval generation commits successfully.
    assert stale.read_bytes() == b"stale"
    assert unrelated.read_bytes() == b"keep"
    assert manifest.read_text().startswith("qc_mode\tcollection")


def test_qc_category_rows_route_each_system_to_its_selected_run(monkeypatch, tmp_path):
    calls = []

    def fake_ranked_grid(**kwargs):
        calls.append(kwargs)
        root = Path(kwargs["root"])
        target = root / ("png" if kwargs.get("separate_format_dirs") else "") / kwargs["out_name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"png")
        return str(target)

    monkeypatch.setattr(qc, "plot_chi2_ranked_grid", fake_ranked_grid)
    metrics = _metrics()
    metrics["selected_run_idx"] = np.array([2, 1, 0, 2, 1, 0, 2, 1], dtype=int)
    n = len(metrics["sample_ids"])
    runs = 3
    gt = torch.ones(n, 1, 8, 8)
    run_maps = torch.stack([torch.full_like(gt, float(r + 1)) for r in range(runs)], dim=0)

    qc.generate_mock_qc_galleries(
        out_dir=tmp_path / "supplementary" / "qc", metrics=metrics,
        source=gt, convergence=gt, gt_lens_light=gt, y_gt=gt, y_n=gt,
        gt_y_source_only=gt, full_src_samples=run_maps, full_conv_samples=run_maps,
        full_lens_light_samples=run_maps, full_y_samples=run_maps,
        full_y_source_only_samples=run_maps, sigma=0.1,
        eval_mask=torch.ones_like(gt, dtype=torch.bool),
        selected_chi2_raw=np.ones(n), selected_chi2_per_valid=np.ones(n),
        selected_nvalid=np.full(n, 64.0), chi2_raw_all=np.ones((runs, n)),
        chi2_per_valid_all=np.ones((runs, n)), nvalid_all=np.full((runs, n), 64.0),
        panel_mode="joint", sampler_label="LensFusion", fov_source_arcsec=1.0,
        fov_conv_arcsec=7.68, fov_light_arcsec=7.68, fov_meas_arcsec=7.68,
        rows_per_page=10, max_samples_per_mode=50,
        manifest_path=tmp_path / "diagnostics" / "qc_manifest.tsv",
    )

    ordinary_calls = [call for call in calls if "stochastic_instability" not in str(call["root"])]
    assert ordinary_calls
    for call in ordinary_calls:
        routed = np.asarray(call["best_run_per_sample"], dtype=int).tolist()
        labels = [str(call["row_labels"][i]) for i in range(len(routed))]
        for run, label in zip(routed, labels):
            assert f"selected run {run}" in label


def test_ranked_grid_uses_shared_semantic_colormap_owner():
    import inspect
    from utils.utils import plot_chi2_ranked_grid

    source = inspect.getsource(plot_chi2_ranked_grid)
    assert 'cmap_for_quantity("source")' in source or "cmap_for_quantity('source')" in source
    assert 'cmap_for_quantity("lens_light")' in source or "cmap_for_quantity('lens_light')" in source
    assert 'cmap_for_quantity("convergence")' in source or "cmap_for_quantity('convergence')" in source
    assert "cmap_for_quantity('measurement')" in source or 'cmap_for_quantity("measurement")' in source
    assert "cmap_for_quantity('residual')" in source or 'cmap_for_quantity("residual")' in source
    assert "twilight" not in source
    assert "seismic" not in source
    assert 'light_display_mode == "shared_pair_peak"' in source
    assert "img2d / max(peak" in source
    assert "img2d <= 0.0" in source
    assert "cmap_obj.set_bad(alpha=0.0)" in source
    assert "kind='residual'" in source or 'kind="residual"' in source


def test_ranked_grid_defaults_keep_rank_column_full_width_and_remove_intercolumn_gap():
    import inspect
    from utils.utils import plot_chi2_ranked_grid

    source = inspect.getsource(plot_chi2_ranked_grid)
    assert "rank_column_width_ratio=1.0" in source
    assert "wspace=0.0" in source
    assert "label_fontsize = (20 if" in source and "row_label else 28)" in source
