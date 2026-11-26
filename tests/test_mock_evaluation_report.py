from pathlib import Path
import json
import numpy as np
import pytest
import torch

import utils.mock_evaluation_report as report_mod
from utils.mock_evaluation_report import (
    _recovery_pass_matrix,
    build_recovery_structure_metrics,
    compute_mock_evaluation_metrics,
    save_mock_evaluation_report,
    select_mock_run_indices,
)


def _gaussian_batch(batch, size, sigmas, amplitudes=None):
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    cy = cx = (size - 1) / 2.0
    rr2 = (yy - cy) ** 2 + (xx - cx) ** 2
    if amplitudes is None:
        amplitudes = torch.ones(batch)
    return torch.stack([
        float(amp) * torch.exp(-0.5 * rr2 / float(sigma) ** 2)
        for sigma, amp in zip(sigmas, amplitudes)
    ], dim=0)[:, None]


def _fixture(batch=6, runs=3, size=33):
    source = _gaussian_batch(batch, size, torch.linspace(2.2, 4.2, batch), torch.linspace(0.8, 1.3, batch))
    lens = _gaussian_batch(batch, size, torch.linspace(6.0, 8.0, batch), torch.linspace(1.5, 2.2, batch))
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    rr = torch.sqrt((yy - (size - 1) / 2.0) ** 2 + (xx - (size - 1) / 2.0) ** 2)
    kappa = (1.8 * torch.exp(-rr / 7.0) + 0.1)[None, None].repeat(batch, 1, 1, 1)
    gt_y_source = source.clone()
    gt_y = source + lens
    arc_mask = source > (0.15 * source.amax(dim=(-2, -1), keepdim=True))

    source_runs = source.unsqueeze(0).repeat(runs, 1, 1, 1, 1)
    lens_runs = lens.unsqueeze(0).repeat(runs, 1, 1, 1, 1)
    kappa_runs = kappa.unsqueeze(0).repeat(runs, 1, 1, 1, 1)
    y_source_runs = gt_y_source.unsqueeze(0).repeat(runs, 1, 1, 1, 1)
    y_runs = gt_y.unsqueeze(0).repeat(runs, 1, 1, 1, 1)
    for r in range(1, runs):
        # Amplitude changes preserve source R50 and effective magnification.
        scale = 1.0 + 0.01 * r
        source_runs[r] *= scale
        y_source_runs[r] *= scale
        lens_runs[r] *= 2.0 - scale
        y_runs[r] = y_source_runs[r] + lens_runs[r]
        kappa_runs[r] *= 1.0 + 0.005 * r

    return {
        "sample_ids": np.arange(batch),
        "chi2_best_run_idx": np.zeros(batch, dtype=int),
        "gt_eligible_mask": np.ones(batch, dtype=bool),
        "full_y_samples": y_runs,
        "full_y_source_only_samples": y_source_runs,
        "y_n": gt_y.clone(),
        "sigma": torch.full_like(gt_y, 0.05),
        "eval_mask": torch.ones_like(gt_y, dtype=torch.bool),
        "gt_y": gt_y,
        "gt_y_source_only": gt_y_source,
        "arc_mask": arc_mask,
        "full_kappa_samples": kappa_runs,
        "gt_kappa": kappa,
        "full_source_samples": source_runs,
        "gt_source": source,
        "full_lens_light_samples": lens_runs,
        "gt_lens_light": lens,
        "pixel_scale_image": 0.06,
        "pixel_scale_kappa": 0.06,
        "pixel_scale_source": 0.01,
        "pixel_scale_lens_light": 0.06,
    }


@pytest.fixture(autouse=True)
def _single_component_stub(monkeypatch):
    def run_counts(samples, *, chunk_size=128):
        shape = tuple(samples.shape) if torch.is_tensor(samples) else np.asarray(samples).shape
        return np.ones((shape[0], shape[1]), dtype=np.int64)

    def gt_counts(samples, *, chunk_size=128):
        shape = tuple(samples.shape) if torch.is_tensor(samples) else np.asarray(samples).shape
        return np.ones(shape[0], dtype=np.int64)

    monkeypatch.setattr(report_mod, "_run_source_component_counts", run_counts)
    monkeypatch.setattr(report_mod, "_gt_source_component_counts", gt_counts)


def test_mock_metrics_use_normalized_chi2_magnification_and_arc_flux_ownership():
    metrics = compute_mock_evaluation_metrics(**_fixture())
    assert metrics["chi2_norm_all"].shape == (3, 6)
    assert np.allclose(metrics["chi2_norm_selected"], 0.0, atol=1e-12)
    assert np.allclose(metrics["arc_source_fraction_error_selected"], 0.0, atol=1e-7)
    assert np.allclose(metrics["magnification_log10_ratio_selected"], 0.0, atol=1e-7)
    assert metrics["recovery_pass_runs"].shape == (3, 6)


def test_effective_magnification_includes_image_and_source_pixel_area(monkeypatch):
    fixture = _fixture(batch=1, runs=1, size=9)
    fixture["pixel_scale_image"] = 0.06
    fixture["pixel_scale_source"] = 0.01
    # Equal image/source values -> flux ratio is the pixel-area ratio 36.
    fixture["full_y_source_only_samples"] = torch.ones(1, 1, 1, 9, 9)
    fixture["full_source_samples"] = torch.ones(1, 1, 1, 9, 9)
    fixture["gt_y_source_only"] = torch.ones(1, 1, 9, 9)
    fixture["gt_source"] = torch.ones(1, 1, 9, 9)
    metrics = compute_mock_evaluation_metrics(**fixture)
    assert metrics["effective_fov_magnification_gt"][0] == pytest.approx(36.0)
    assert metrics["effective_fov_magnification_runs"][0, 0] == pytest.approx(36.0)


def test_legacy_astrodendro_component_mismatch_is_audit_only_and_does_not_veto_recovery_success(monkeypatch):
    fixture = _fixture(batch=1, runs=3, size=25)
    monkeypatch.setattr(report_mod, "_run_source_component_counts", lambda samples, chunk_size=128: np.array([[2], [1], [1]]))
    monkeypatch.setattr(report_mod, "_gt_source_component_counts", lambda samples, chunk_size=128: np.array([1]))
    metrics = compute_mock_evaluation_metrics(**fixture)
    assert bool(metrics["selected_source_component_mismatch"][0])
    assert bool(metrics["selected_run_success"][0])
    assert int(metrics["recovery_state_code"][0]) == 0


def test_full_recovery_requires_er_and_source_on_same_run(monkeypatch):
    fixture = _fixture(batch=1, runs=3, size=25)
    monkeypatch.setattr(report_mod, "_run_einstein_radius", lambda *args, **kwargs: np.array([[1.0], [2.0], [1.0]]))
    monkeypatch.setattr(report_mod, "_gt_einstein_radius", lambda *args, **kwargs: np.array([1.0]))
    monkeypatch.setattr(report_mod, "_run_hlr", lambda *args, **kwargs: np.array([[2.0], [1.0], [2.0]]))
    monkeypatch.setattr(report_mod, "_gt_hlr", lambda *args, **kwargs: np.array([1.0]))
    metrics = compute_mock_evaluation_metrics(**fixture)
    assert metrics["n_er_recovery_pass"].tolist() == [2]
    assert metrics["n_source_r50_recovery_pass"].tolist() == [1]
    assert metrics["n_recovery_pass"].tolist() == [0]


def test_magnification_mismatch_cannot_veto_er_source_recovery():
    fixture = _fixture(batch=1, runs=1, size=25)
    fixture["full_y_source_only_samples"] = fixture["full_y_source_only_samples"].clone()
    fixture["full_y_source_only_samples"][0] *= 3.0
    metrics = compute_mock_evaluation_metrics(**fixture)
    assert abs(float(metrics["magnification_log10_ratio_selected"][0])) > 0.1
    assert bool(metrics["er_selected_pass"][0])
    assert bool(metrics["source_r50_selected_pass"][0])
    assert bool(metrics["selected_run_success"][0])
    assert int(metrics["recovery_state_code"][0]) == 0


def test_canonical_er_and_hlr_thresholds_are_fractional_10_percent(monkeypatch):
    fixture = _fixture(batch=3, runs=1, size=25)
    monkeypatch.setattr(report_mod, "_run_einstein_radius", lambda *a, **k: np.array([[1.10, 1.10001, 0.90]]))
    monkeypatch.setattr(report_mod, "_gt_einstein_radius", lambda *a, **k: np.ones(3))
    monkeypatch.setattr(report_mod, "_run_hlr", lambda *a, **k: np.array([[1.10, 1.10001, 0.90]]))
    monkeypatch.setattr(report_mod, "_gt_hlr", lambda *a, **k: np.ones(3))
    metrics = compute_mock_evaluation_metrics(**fixture)
    assert metrics["er_selected_pass"].tolist() == [True, False, True]
    assert metrics["source_r50_selected_pass"].tolist() == [True, False, True]
    assert metrics["er_recovery_abs_frac_threshold"] == pytest.approx(0.10)
    assert metrics["source_r50_recovery_abs_frac_threshold"] == pytest.approx(0.10)


def test_fragmentation_threshold_is_one_sided_and_10_percent(monkeypatch):
    fixture = _fixture(batch=2, runs=1, size=25)
    run_payload = {
        "significant_connected_component_count": np.ones((1, 2), dtype=int),
        "significant_flux_fraction_of_total": np.ones((1, 2)),
        "largest_significant_component_fraction_of_significant_flux": np.array([[0.900001, 0.90]]),
        "fragmented_significant_flux_fraction": np.array([[0.099999, 0.10]]),
    }
    gt_payload = {
        "significant_connected_component_count": np.ones(2, dtype=int),
        "significant_flux_fraction_of_total": np.ones(2),
        "largest_significant_component_fraction_of_significant_flux": np.ones(2),
        "fragmented_significant_flux_fraction": np.zeros(2),
    }
    monkeypatch.setattr(report_mod, "_run_source_topology_metrics", lambda *a, **k: run_payload)
    monkeypatch.setattr(report_mod, "_gt_source_topology_metrics", lambda *a, **k: gt_payload)
    metrics = compute_mock_evaluation_metrics(**fixture)
    assert metrics["source_fragmentation_delta_failure_threshold"] == pytest.approx(0.10)
    assert metrics["source_fragmentation_selected_pass"].tolist() == [True, False]
    assert metrics["selected_run_success"].tolist() == [True, False]
    assert metrics["recovery_criteria_code_selected"].tolist() == [7, 6]
    assert metrics["recovery_state_code"].tolist() == [0, 1]


def test_oracle_selector_prioritizes_er_then_r50_then_fragmentation_then_chi2():
    # Codes are 4*ER + 2*R50 + fragmentation.
    # B0: full recovery (111=7) beats lower-chi2 scalar-only recovery (110=6).
    # B1: scalar-only recovery (110=6) beats ER+fragmentation (101=5).
    # B2: within the same code, lowest chi2 wins.
    tiers = np.array([
        [6, 5, 7],
        [7, 3, 7],
        [4, 6, 6],
    ], dtype=np.int8)
    chi2 = np.array([
        [0.5, 0.01, 1.2],
        [1.0, 0.1, 0.9],
        [0.2, 5.0, 0.1],
    ])
    out = select_mock_run_indices(
        chi2_best_run_idx=np.array([2, 0, 2]),
        chi2_per_valid_all=chi2,
        recovery_criteria_code_runs=tiers,
        recovery_gt_eligible=np.array([True, True, True]),
    )
    assert out["selected_run_idx"].tolist() == [1, 2, 1]
    assert out["selected_recovery_criteria_code"].tolist() == [7, 6, 7]
    assert out["chi2_recovery_miss"].tolist() == [True, True, True]

def test_oracle_selector_uses_run_index_as_final_tie_break_and_chi2_fallback_for_gt_ineligible():
    out = select_mock_run_indices(
        chi2_best_run_idx=np.array([2, 1]),
        chi2_per_valid_all=np.array([[1.0, 2.0], [1.0, 0.9], [0.5, 1.0]]),
        recovery_criteria_code_runs=np.array([[7, -1], [7, -1], [6, -1]], dtype=np.int8),
        recovery_gt_eligible=np.array([True, False]),
    )
    assert out["selected_run_idx"].tolist() == [0, 1]
    assert out["selected_recovery_criteria_code"].tolist() == [7, -1]


def test_chi2_recovery_miss_is_supplementary_under_oracle_selection(monkeypatch):
    fixture = _fixture(batch=1, runs=3, size=25)
    fixture["chi2_best_run_idx"] = np.array([0])
    # Explicit chi2 makes run 0 the minimum-chi2 run.
    fixture["chi2_per_valid_all"] = np.array([[0.8], [1.0], [1.1]])
    monkeypatch.setattr(report_mod, "_run_einstein_radius", lambda *a, **k: np.array([[2.0], [1.0], [1.0]]))
    monkeypatch.setattr(report_mod, "_gt_einstein_radius", lambda *a, **k: np.array([1.0]))
    monkeypatch.setattr(report_mod, "_run_hlr", lambda *a, **k: np.ones((3, 1)))
    monkeypatch.setattr(report_mod, "_gt_hlr", lambda *a, **k: np.ones(1))
    metrics = compute_mock_evaluation_metrics(**fixture)
    assert metrics["selected_run_idx"].tolist() == [1]
    assert bool(metrics["selected_run_success"][0])
    assert not bool(metrics["selected_success_chi2"][0])
    assert bool(metrics["chi2_recovery_miss"][0])
    assert int(metrics["recovery_state_code"][0]) == 0


def test_legacy_20260923_criteria_remain_auditable(monkeypatch):
    fixture = _fixture(batch=1, runs=1, size=25)
    monkeypatch.setattr(report_mod, "_run_einstein_radius", lambda *a, **k: np.array([[1.12]]))
    monkeypatch.setattr(report_mod, "_gt_einstein_radius", lambda *a, **k: np.array([1.0]))
    monkeypatch.setattr(report_mod, "_run_hlr", lambda *a, **k: np.array([[1.2]]))
    monkeypatch.setattr(report_mod, "_gt_hlr", lambda *a, **k: np.array([1.0]))
    metrics = compute_mock_evaluation_metrics(**fixture)
    assert not bool(metrics["selected_run_success"][0])
    assert bool(metrics["legacy_20260923_selected_success_chi2"][0])


def test_recovery_structure_uses_exact_source_relation_and_joint_mass_reference():
    metrics = {
        "sample_ids": np.arange(6),
        "recovery_gt_eligible": np.ones(6, dtype=bool),
        "recovery_state_code": np.array([0, 1, 2, 3, 4, 4], dtype=int),
        "er_selected_pass": np.array([1, 1, 1, 0, 0, 0], dtype=bool),
        "source_r50_selected_pass": np.array([1, 1, 0, 1, 0, 0], dtype=bool),
        "selected_source_topology_assessable": np.ones(6, dtype=bool),
        "source_connected_component_count_gt": np.ones(6, dtype=int),
        "selected_source_connected_component_count": np.array([1, 2, 1, 1, 2, 0]),
        "lens_scalar_effective_epl_shape_tensor_error_best": np.array([0.10, 0.20, 0.15, 0.18, 0.30, 0.05]),
        "lens_scalar_effective_epl_gamma_prime_error_best": np.array([0.10, -0.20, 0.15, 0.18, 0.30, 0.05]),
        "lens_scalar_mass_center_error_over_gt_er_best": np.array([0.10, 0.20, 0.15, 0.18, 0.30, 0.05]),
        "kappa_radial_profile_error_selected": np.array([0.02, 0.04, 0.03, 0.05, 0.08, 0.01]),
        "lens_scalar_effective_epl_mismatch_gt": np.array([0.05, 0.07, 0.06, 0.08, 0.09, 0.04]),
        "lens_scalar_effective_epl_mismatch_best": np.array([0.06, 0.08, 0.07, 0.10, 0.13, 0.04]),
    }
    out = build_recovery_structure_metrics(metrics)
    assert out["selected_source_component_relation_code"].tolist() == [0, 1, 0, 0, 1, 2]
    assert out["selected_source_topology_agreement"].tolist() == [True, False, True, True, False, False]
    # The scalar-joint reference includes both full recovery and scalar recovery
    # with fragmentation failure: errors 0.10 and 0.20 in all three dimensions.
    # The R50-only system at 0.18 lies at the 80th percentile of the
    # linearly interpolated empirical reference, while the first scalar mismatch
    # at 0.30 sits at 100%.
    assert out["mass_structure_scalar_joint_reference_percentile"][3] == pytest.approx(80.0)
    assert out["mass_structure_scalar_joint_reference_percentile"][4] == pytest.approx(100.0)
    assert out["mass_structure_scalar_joint_reference_percentile"][5] == pytest.approx(0.0)
    assert out["kappa_radial_profile_error_selected"].tolist() == pytest.approx([0.02, 0.04, 0.03, 0.05, 0.08, 0.01])
    assert out["effective_epl_mismatch_gt_selected"].tolist() == pytest.approx([0.05, 0.07, 0.06, 0.08, 0.09, 0.04])
    assert out["effective_epl_mismatch_rec_selected"].tolist() == pytest.approx([0.06, 0.08, 0.07, 0.10, 0.13, 0.04])


def test_recovery_pass_matrix_keeps_gt_eligibility_separate_from_run_failures():
    runs = np.asarray([[1.00, 2.00, np.nan, 4.00], [1.20, 2.10, 3.00, 5.00], [0.90, 2.50, 3.00, 4.10]])
    gt = np.asarray([1.0, 2.0, 3.0, 4.0])
    eligible = np.asarray([True, True, False, True])
    evaluable, passed, gt_ok = _recovery_pass_matrix(runs, gt, eligible, abs_frac_threshold=0.15)
    assert gt_ok.tolist() == [True, True, False, True]
    assert evaluable.sum(axis=0).tolist() == [3, 3, 0, 3]
    assert passed.sum(axis=0).tolist() == [2, 2, 0, 2]


def test_gt_ineligible_system_does_not_enter_recovery_success_denominator():
    fixture = _fixture(batch=3, runs=3, size=25)
    fixture["gt_eligible_mask"] = np.array([True, False, True])
    summary = report_mod._build_summary(compute_mock_evaluation_metrics(**fixture))
    assert summary["populations"]["recovery_gt_eligible"] == 2
    assert summary["populations"]["full_recovery"] == 2


def _tile_metrics(base, target=60):
    tiled = {}
    base_n = len(base["sample_ids"])
    repeats = target // base_n
    for key, value in base.items():
        if value is None:
            tiled[key] = None
            continue
        if key == "num_runs" or isinstance(value, str):
            tiled[key] = value
            continue
        arr = np.asarray(value)
        if arr.ndim == 0:
            tiled[key] = value
        elif arr.ndim >= 2 and arr.shape[0] == base["num_runs"] and arr.shape[1] == base_n:
            tiled[key] = np.tile(arr, (1, repeats) + (1,) * (arr.ndim - 2))
        elif arr.shape[0] == base_n:
            tiled[key] = np.tile(arr, (repeats,) + (1,) * (arr.ndim - 1))
        else:
            tiled[key] = value
    tiled["sample_ids"] = np.arange(target)
    return tiled


def _install_fast_figure_writer(monkeypatch):
    from utils.post_eval_figure_io import figure_output_paths

    def _save(fig, path, *, bbox_inches=None):
        png, pdf = figure_output_paths(path, separate_format_dirs=True)
        png.parent.mkdir(parents=True, exist_ok=True)
        pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=40, bbox_inches=bbox_inches)
        fig.savefig(pdf, dpi=40, bbox_inches=bbox_inches)
        return str(png), str(pdf)
    monkeypatch.setattr(report_mod, "save_analytic_figure", _save)



def test_small_mock_report_writes_canonical_and_supplementary_products(tmp_path, monkeypatch):
    _install_fast_figure_writer(monkeypatch)
    metrics = compute_mock_evaluation_metrics(**_fixture())
    # Exercise retained structure/QC machine payloads with finite authoritative mass metrics.
    metrics["lens_scalar_effective_epl_shape_tensor_error_best"] = np.array([0.03, 0.05, 0.07, 0.10, 0.02, 0.09])
    metrics["lens_scalar_effective_epl_gamma_prime_error_best"] = np.array([0.04, -0.06, 0.08, -0.11, 0.03, 0.10])
    metrics["lens_scalar_mass_center_error_over_gt_er_best"] = np.array([0.02, 0.04, 0.06, 0.12, 0.03, 0.10])
    metrics["lens_scalar_effective_epl_mismatch_gt"] = np.array([0.05, 0.06, 0.07, 0.08, 0.04, 0.09])
    metrics["lens_scalar_effective_epl_mismatch_best"] = np.array([0.05, 0.08, 0.09, 0.14, 0.05, 0.13])
    from utils.post_eval_artifacts import PostEvalArtifactTracker
    tracker = PostEvalArtifactTracker.start(tmp_path, generation_id="report-registration")
    recorded = []
    def record(value):
        recorded.append(value)
        tracker.record_result(value)
    result = save_mock_evaluation_report(
        out_root=tmp_path,
        metrics=metrics,
        report_prefix="mock_batch",
        large_population=False,
        artifact_recorder=record,
    )
    assert Path(result["overview"]).is_file()
    summary = json.loads(Path(result['summary_json']).read_text())
    assert 'repeated_run_reliability' in summary
    assert summary['lens_light_ratio_reporting']['domain'] == 'post_psf_measurement_source_over_foreground_peaks'
    assert (tmp_path/'diagnostics/repeated_run_reliability.tsv').is_file()
    assert 'Fully assessable:' in Path(result['summary_txt']).read_text()

    assert (tmp_path / "supplementary" / "source_quality" / "png" / "source_quality_distributions.png").is_file()
    assert (tmp_path / "supplementary" / "source_degeneracy" / "png" / "magnification_recovery.png").is_file()
    bias = Path(result["supplementary"]["magnification_bias_vs_gt"])
    assert bias.is_file()
    tracker.commit()
    manifest = json.loads((tmp_path / "provenance/post_eval_artifacts.json").read_text())
    artifact_paths = {item["path"] for item in manifest["artifacts"]}
    count_hist = Path(result['recovery_count_distributions'])
    count_cdf = Path(result['recovery_count_cdf'])
    assert count_hist != count_cdf
    for path in (count_hist, count_cdf, Path(result['recovery_reliability']), Path(result['signed_error_tails'])):
        assert path.is_file() and path.relative_to(tmp_path).as_posix() in artifact_paths
        pdf = path.parent.parent/'pdf'/path.with_suffix('.pdf').name
        assert pdf.is_file() and pdf.relative_to(tmp_path).as_posix() in artifact_paths
    assert bias.relative_to(tmp_path).as_posix() in artifact_paths
    assert (bias.parent.parent / "pdf" / bias.with_suffix('.pdf').name).relative_to(tmp_path).as_posix() in artifact_paths
    assert (tmp_path / "supplementary" / "fidelity" / "png" / "measurement_plane_fidelity.png").is_file()
    assert (tmp_path / "supplementary" / "fidelity" / "png" / "measurement_fidelity_sensitivity.png").is_file()
    assert not (tmp_path / "supplementary" / "selection").exists()
    assert not (tmp_path / "supplementary" / "systematics").exists()
    assert not (tmp_path / "supplementary" / "structure" / "mass_systematics").exists()
    assert (tmp_path / "diagnostics" / "recovery_structure_per_system.tsv").is_file()
    assert (tmp_path / "diagnostics" / "recovery_criteria_counts.tsv").is_file()
    assert (tmp_path / "diagnostics" / "source_topology_by_state.tsv").is_file()
    assert (tmp_path / "diagnostics" / "mass_structure_reference_curve.tsv").is_file()
    assert (tmp_path / "diagnostics" / "deflected_source_recovery.tsv").is_file()
    assert not (tmp_path / "supplementary" / "latent_structure").exists()
    for retired_name in ("fit", "failure", "recovery_interpretation", "selection", "systematics"):
        assert not (tmp_path / "supplementary" / retired_name).exists()
    assert not (tmp_path / "report" / "literature_style").exists()
    recorded_paths = {Path(value).resolve() for value in recorded if isinstance(value, (str, Path))}
    assert (tmp_path / "supplementary" / "source_quality" / "png" / "source_quality_distributions.png").resolve() in recorded_paths
    assert (tmp_path / "supplementary" / "fidelity" / "png" / "measurement_plane_fidelity.png").resolve() in recorded_paths
    assert (tmp_path / "supplementary" / "fidelity" / "png" / "measurement_fidelity_sensitivity.png").resolve() in recorded_paths
    assert bias.resolve() in recorded_paths
    assert (bias.parent.parent / "pdf" / bias.with_suffix(".pdf").name).is_file()
    assert (tmp_path / "diagnostics" / "recovery_structure_per_system.tsv").resolve() in recorded_paths
    text = (tmp_path / "report" / "mock_batch_summary.txt").read_text()
    assert "Canonical run selector:" in text
    assert "mock-only best-of-N" in text
    assert "Minimum-chi2 selection audit" in text


def test_large_mock_report_recovery_overview_uses_two_scalar_criteria(tmp_path, monkeypatch):
    _install_fast_figure_writer(monkeypatch)
    tiled = _tile_metrics(compute_mock_evaluation_metrics(**_fixture()), target=60)
    result = save_mock_evaluation_report(out_root=tmp_path, metrics=tiled, report_prefix="mock5000", large_population=True)
    assert Path(result["overview"]).is_file()
    summary = json.loads(Path(result['summary_json']).read_text())
    assert 'repeated_run_reliability' in summary
    assert summary['lens_light_ratio_reporting']['domain'] == 'post_psf_measurement_source_over_foreground_peaks'
    assert (tmp_path/'diagnostics/repeated_run_reliability.tsv').is_file()
    assert 'Fully assessable:' in Path(result['summary_txt']).read_text()

    recovery = tmp_path / "report" / "png" / "mock5000_recovery_overview.png"
    assert recovery.is_file()
    names = {p.name for p in (tmp_path / "report" / "panels" / "recovery" / "png").glob("*.png")}
    assert names == {"er_gt_vs_reconstruction.png", "source_r50_gt_vs_reconstruction.png"}
    import matplotlib.image as mpimg
    combined = mpimg.imread(recovery)
    single = mpimg.imread(tmp_path / "report" / "panels" / "recovery" / "png" / "er_gt_vs_reconstruction.png")
    # The standalone version reserves extra height for its wrapped legend.
    assert combined.shape[1] == 2 * single.shape[1]
    full = result["summary"]["repeated_run_recovery"]["full"]
    assert full["eligible_systems"] == 60
    assert not (tmp_path / "report" / "literature_style").exists()



def test_fragmentation_is_canonical_and_can_change_oracle_selection(monkeypatch):
    fixture = _fixture(batch=2, runs=3, size=25)
    fixture["chi2_best_run_idx"] = np.array([0, 0])

    run_payload = {
        "significant_connected_component_count": np.array([[2, 2], [1, 1], [3, 3]]),
        "significant_flux_fraction_of_total": np.ones((3, 2)),
        "largest_significant_component_fraction_of_significant_flux": np.array([[0.8, 0.8], [1.0, 1.0], [0.4, 0.4]]),
        "fragmented_significant_flux_fraction": np.array([[0.2, 0.2], [0.0, 0.0], [0.6, 0.6]]),
    }
    gt_payload = {
        "significant_connected_component_count": np.ones(2, dtype=int),
        "significant_flux_fraction_of_total": np.ones(2),
        "largest_significant_component_fraction_of_significant_flux": np.ones(2),
        "fragmented_significant_flux_fraction": np.zeros(2),
    }
    monkeypatch.setattr(report_mod, "_run_source_topology_metrics", lambda *a, **k: run_payload)
    monkeypatch.setattr(report_mod, "_gt_source_topology_metrics", lambda *a, **k: gt_payload)
    changed = compute_mock_evaluation_metrics(**fixture)

    # Run 0 has the best chi2 but fails the canonical fragmentation criterion.
    # Run 1 passes ER, R50 and fragmentation, so the oracle must select it.
    assert changed["selected_run_idx"].tolist() == [1, 1]
    assert changed["recovery_criteria_code_selected"].tolist() == [7, 7]
    assert changed["recovery_state_code"].tolist() == [0, 0]
    assert changed["selected_run_success"].tolist() == [True, True]
    assert np.all(changed["source_fragmented_significant_flux_fraction_delta_selected"] < 0.10)

def test_recovery_difficulty_curves_are_full_scalar_joint_and_er():
    import matplotlib.pyplot as plt

    x = np.zeros(40)
    er = np.tile([1, 1, 1, 0], 10).astype(bool)[None]
    hlr = np.tile([1, 1, 0, 0], 10).astype(bool)[None]
    frag = np.tile([1, 0, 0, 0], 10).astype(bool)[None]
    metrics = dict(recovery_gt_eligible=np.ones(40, dtype=bool),
        er_recovery_pass_runs=er, source_r50_recovery_pass_runs=hlr,
        source_fragmentation_recovery_pass_runs=frag,
        er_evaluable_runs=np.ones_like(er), source_r50_evaluable_runs=np.ones_like(er),
        source_fragmentation_evaluable_runs=np.ones_like(er))
    fig, ax = plt.subplots()
    report_mod.plot_recovery_difficulty_axis(ax, x, metrics, xlabel="x", title="t", n_bins=1)
    recovery_lines = [line for line in ax.lines if line.get_label() and not line.get_label().startswith("_")]
    by_label = {line.get_label(): float(line.get_ydata()[0]) for line in recovery_lines}
    assert by_label["ER + HLR + fragmentation"] == pytest.approx(0.25)
    assert by_label["ER + HLR"] == pytest.approx(0.50)
    assert by_label["ER"] == pytest.approx(0.75)
    plt.close(fig)



def test_recovery_overview_upper_panels_use_shared_square_bounds(monkeypatch, tmp_path):
    metrics = compute_mock_evaluation_metrics(**_fixture())
    captured = {}

    def capture_save(fig, path, **kwargs):
        fig.canvas.draw()
        axes = list(fig.axes)
        captured["limits"] = [
            (
                tuple(float(v) for v in axes[4 * i].get_xlim()),
                tuple(float(v) for v in axes[4 * i].get_ylim()),
                tuple(float(v) for v in axes[4 * i + 2].get_xlim()),
            )
            for i in range(2)
        ]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")
        path.with_suffix(".pdf").write_bytes(b"pdf")
        return str(path), str(path.with_suffix(".pdf"))

    monkeypatch.setattr(report_mod, "save_analytic_figure", capture_save)
    report_mod._save_recovery_overview(metrics, tmp_path / "overview.png")
    for xlim, ylim, _ in captured["limits"]:
        assert xlim == pytest.approx(ylim)
    # Each lower panel shares its own GT coordinate, not an error coordinate.
    for upper_x, _, lower_x in captured["limits"]:
        assert upper_x == pytest.approx(lower_x)

def test_recovery_overview_upper_and_lower_science_axes_have_equal_width(monkeypatch, tmp_path):
    metrics = compute_mock_evaluation_metrics(**_fixture())
    captured = {}

    def capture_save(fig, path, **kwargs):
        fig.canvas.draw()
        captured["size"] = tuple(float(v) for v in fig.get_size_inches())
        axes = list(fig.axes)
        # Each canonical column is created as science-upper, colorbar, science-lower.
        captured["widths"] = [
            (axes[4 * i].get_position().width, axes[4 * i + 2].get_position().width)
            for i in range(2)
        ]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")
        pdf = path.with_suffix(".pdf")
        pdf.write_bytes(b"pdf")
        return str(path), str(pdf)

    monkeypatch.setattr(report_mod, "save_analytic_figure", capture_save)
    report_mod._save_recovery_overview(metrics, tmp_path / "overview.png")
    assert len(captured["widths"]) == 2
    for upper, lower in captured["widths"]:
        assert upper == pytest.approx(lower, abs=1.0e-4)


def test_repeatability_requires_at_least_two_evaluable_runs():
    runs = np.array([[1.0, 1.0], [np.nan, 1.2], [np.nan, np.nan]])
    gt = np.array([1.0, 1.0])
    spread = report_mod._relative_run_spread(runs, gt, evaluable_runs=np.isfinite(runs), gt_eligible=np.array([True, True]))
    assert np.isnan(spread[0])
    assert np.isfinite(spread[1])


def test_selected_recovery_state_axis_uses_four_scalar_bars_split_by_fragmentation():
    import matplotlib.pyplot as plt

    metrics = {
        "recovery_gt_eligible": np.ones(9, dtype=bool),
        "recovery_criteria_code_selected": np.array([7, 6, 5, 4, 3, 2, 1, 0, -1], dtype=np.int8),
    }
    fig, ax = plt.subplots(figsize=(7, 3))
    report_mod.plot_recovery_state_axis(ax, metrics)
    try:
        # Four scalar categories are separate bars.  Each bar contains one
        # solid fragmentation-pass segment and one hatched failure segment.
        assert len(ax.patches) == 8
        assert sum(float(patch.get_height()) for patch in ax.patches) == pytest.approx(1.0)
        assert sum(bool(patch.get_hatch()) for patch in ax.patches) == 4
        assert len(ax.get_xticks()) == 4
        assert "assessable" in ax.get_ylabel() and "GT-eligible" in ax.get_ylabel()
        text_values = [text.get_text() for text in ax.texts]
        assert any(value == "N=8" for value in text_values)
        assert any("25.0%/12.5%" in value for value in text_values)
        legend_labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert legend_labels == ["Fragmentation pass", "Fragmentation mismatch"]
    finally:
        plt.close(fig)


def test_selected_psnr_category_summary_uses_oracle_runs_and_gt_pa_gate():
    # Deliberately highest PSNR on a *different* run from mock selection.
    metrics = dict(sample_ids=np.array([1, 2, 3]), selected_run_idx=np.array([1, 0, 1]),
                   recovery_gt_eligible=np.array([True, True, True]),
                   recovery_criteria_code_selected=np.array([7, 7, 0]),
                   er_gt=np.array([1., 2., 3.]), er_selected=np.array([1.1, 2., 4.]),
                   er_fractional_error_selected=np.array([.1, 0., 1./3]),
                   source_r50_gt=np.array([.1, .2, .3]),
                   source_r50_raw_selected=np.array([.11, .21, .4]),
                   source_r50_raw_fractional_error_selected=np.array([.1, .05, 1./3]),
                   lens_scalar_effective_epl_pa_image_deg_gt=np.array([178., 20., 30.]),
                   lens_scalar_effective_epl_pa_image_deg_best=np.array([2., 25., 35.]),
                   lens_scalar_effective_epl_pa_error_deg_best=np.array([4., 5., 5.]),
                   lens_scalar_effective_epl_pa_eligible_best=np.array([True, False, True]))
    results = {'source': {'PSNR': {'sample': [99., 22., 5., 10., 2., 3.]}}}
    selected = report_mod.attach_selected_evaluator_psnr(metrics, results, num_runs=2)
    assert np.array_equal(selected['psnr_source_selected'], [10., 22., 3.])
    rows = report_mod._recovery_category_scalar_rows(selected)
    pa = next(r for r in rows if r['criteria_code']==7 and r['parameter']=='effective_epl_pa')
    assert pa['paired_n'] == 1 and pa['deviation_p50'] == 4.
    er = next(r for r in rows if r['criteria_code']==7 and r['parameter']=='einstein_radius')
    assert er['paired_n'] == 2 and er['deviation_units'] == 'fraction'
    assert er['reconstruction_p50'] == 1.55
    psnr = next(r for r in rows if r['criteria_code']==7 and r['parameter']=='psnr_source')
    assert psnr['reconstruction_p50'] == 16. and psnr['paired_n'] == 2
    with pytest.raises(ValueError, match='shape'):
        report_mod.attach_selected_evaluator_psnr(metrics, {'source':{'PSNR':{'sample':[1.,2.]}}}, num_runs=2)


def test_manuscript_seven_category_absolute_error_percentiles_use_selected_scalars():
    """Catch signed-vs-absolute, fractional-unit, and subgroup-aggregation bugs."""
    from utils.mock_evaluation_report import _manuscript_recovery_absolute_error_rows
    codes = np.arange(8)
    gt = np.full(8, 2.0)
    rec_er = gt * (1 + np.array([.2, -.1, .1, -.2, -.3, .3, -.4, .0]))
    rec_hlr = gt * (1 + np.array([.1, -.2, .2, -.1, -.1, .1, -.3, .0]))
    data = dict(sample_ids=np.arange(8), recovery_gt_eligible=np.ones(8,dtype=bool),
                recovery_criteria_code_selected=codes, er_gt=gt, er_selected=rec_er,
                source_r50_gt=gt, source_r50_raw_selected=rec_hlr)
    rows = _manuscript_recovery_absolute_error_rows(data)
    assert len(rows) == 14
    lookup = {(r['category'],r['parameter']):r for r in rows}
    assert lookup['full_recovery','einstein_radius']['absolute_fractional_error_p50'] == 0
    er_only = lookup['einstein_radius_only','einstein_radius']
    assert er_only['category_n'] == 2
    assert er_only['paired_n'] == 2
    assert np.isclose(er_only['absolute_fractional_error_p50'], 30.)
    # The median absolute error differs from abs(median signed error).
    all_errors = 100*np.abs((rec_er - gt)/gt)
    assert np.isclose(lookup['all_selected','einstein_radius']['absolute_fractional_error_p16'],
                      np.percentile(all_errors,16))
    assert np.isclose(lookup['all_selected','einstein_radius']['absolute_fractional_error_p50'],
                      np.median(all_errors))
    assert lookup['not_fully_recovered','source_r50']['category_n'] == 7
