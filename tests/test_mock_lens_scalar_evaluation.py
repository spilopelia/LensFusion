from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from utils.mock_lens_scalar_evaluation import (
    effective_epl_shape_tensor_mismatch,
    evaluate_mock_lens_scalars,
)


def _synthetic_epl(size=96, pixel_scale=0.03, re_arcsec=0.8, q=0.75, pa_deg=30.0):
    cy = cx = 0.5 * (size - 1)
    yy, xx = np.mgrid[:size, :size]
    x = (xx - cx) * pixel_scale
    y = (yy - cy) * pixel_scale
    phi = np.radians(pa_deg)
    c, s = np.cos(phi), np.sin(phi)
    xp = c * x + s * y
    yp = -s * x + c * y
    rell = np.sqrt(q * xp * xp + yp * yp / q)
    # Isothermal-like normalization; the test only requires a finite canonical
    # ER because reconstruction and GT maps are intentionally identical.
    kappa = 0.5 * np.power(np.maximum(rell, pixel_scale / 4.0) / re_arcsec, -1.0)
    light = np.exp(-(x * x + y * y) / (2.0 * 0.15**2))
    return kappa.astype(np.float32), light.astype(np.float32)


def _read_tsv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_mock_mass_scalar_diagnostics_identical_gt_and_reconstruction(tmp_path: Path):
    kappa, light = _synthetic_epl()
    gt_kappa = torch.from_numpy(kappa)[None, None]
    rec_kappa = gt_kappa.unsqueeze(0).repeat(2, 1, 1, 1, 1)
    gt_light = torch.from_numpy(light)[None, None]
    rec_light = gt_light.unsqueeze(0).repeat(2, 1, 1, 1, 1)
    config = {
        "production": {
            "epl": {"fit_radius_re": [0.5, 1.5], "max_center_offset_re": 0.5},
            "radial_mass_structure": {
                "radius_range_re": [0.2, 1.5],
                "annulus_width_re": 0.2,
                "slope_window_re": 0.4,
                "min_shape_pixels": 24,
                "min_slope_bins": 4,
                "summary_regions": {
                    "inner": [0.2, 0.5],
                    "einstein": [0.8, 1.2],
                    "outer": [1.2, 1.5],
                },
            },
        }
    }

    result = evaluate_mock_lens_scalars(
        out_dir=tmp_path,
        config=config,
        sample_ids=[17],
        best_run_idx=[0],
        selected_run_success=[True], keep_mask=[True],
        gt_convergence=gt_kappa,
        full_convergence_samples=rec_kappa,
        convergence_pixel_scale=0.03,
        gt_lens_light=gt_light,
        full_lens_light_samples_eval=rec_light,
        lens_light_pixel_scale=0.03,
    )

    assert result["enabled"] is True
    assert result["gt_effective_epl_success_fraction"] == 1.0
    assert result["best_run_effective_epl_success_fraction"] == 1.0
    for name in ("effective_epl_calibration.png", "radial_mass_structure.png"):
        assert (tmp_path / "png" / name).is_file()
        assert (tmp_path / "pdf" / Path(name).with_suffix(".pdf")).is_file()
    for name in ("lens_scalars_per_run.tsv", "lens_scalars_per_system.tsv", "lens_scalar_summary.tsv"):
        assert (tmp_path / name).is_file()

    rows = _read_tsv(tmp_path / "lens_scalar_summary.tsv")
    by_name = {row["scalar"]: row for row in rows}
    for name in (
        "effective_epl_q",
        "effective_epl_shape_tensor",
        "effective_epl_gamma_prime",
        "effective_epl_pa_deg",
        "mass_center_error_over_gt_er",
    ):
        assert abs(float(by_name[name]["best_median_error"])) < 1.0e-8
        assert abs(float(by_name[name]["all_runs_mae"])) < 1.0e-8


def test_round_mass_shape_tensor_mismatch_is_pa_invariant():
    assert effective_epl_shape_tensor_mismatch(1.0, 0.0, 1.0, 73.0) == pytest.approx(0.0, abs=1.0e-12)


def test_mock_mass_scalar_can_skip_large_detail_tables(tmp_path: Path):
    kappa, light = _synthetic_epl(size=64, pixel_scale=0.04)
    gt_kappa = torch.from_numpy(kappa)[None, None]
    rec_kappa = gt_kappa.unsqueeze(0)
    gt_light = torch.from_numpy(light)[None, None]
    rec_light = gt_light.unsqueeze(0)
    result = evaluate_mock_lens_scalars(
        out_dir=tmp_path,
        config={"production": {"epl": {"fit_radius_re": [0.5, 1.5], "max_center_offset_re": 0.5}}},
        sample_ids=[3],
        best_run_idx=[0],
        selected_run_success=[True], keep_mask=[True],
        gt_convergence=gt_kappa,
        full_convergence_samples=rec_kappa,
        convergence_pixel_scale=0.04,
        gt_lens_light=gt_light,
        full_lens_light_samples_eval=rec_light,
        lens_light_pixel_scale=0.04,
        save_detailed_tables=False,
    )
    assert result["enabled"] is True
    assert result["per_run_table"] is None
    assert result["per_system_table"] is None
    assert result["summary_table"] is None
    assert not list(tmp_path.glob("lens_scalars_*.tsv"))
    assert (tmp_path / "png" / "effective_epl_calibration.png").is_file()
    assert (tmp_path / "pdf" / "effective_epl_calibration.pdf").is_file()


def test_selected_scope_matches_all_runs_for_canonical_mass_metrics(tmp_path: Path, monkeypatch):
    import utils.mock_lens_scalar_evaluation as mod

    kappa, light = _synthetic_epl(size=64, pixel_scale=0.04)
    gt_kappa = torch.from_numpy(np.stack([kappa, kappa * 1.02], axis=0))[:, None]
    rec_kappa = gt_kappa.unsqueeze(0).repeat(3, 1, 1, 1, 1)
    rec_kappa[1, 0] *= 0.98
    rec_kappa[2, 1] *= 1.01
    gt_light = torch.from_numpy(np.stack([light, light], axis=0))[:, None]
    rec_light = gt_light.unsqueeze(0).repeat(3, 1, 1, 1, 1)
    best = np.asarray([1, 2], dtype=int)
    keep = np.asarray([True, True])
    cfg = {"production": {"epl": {"fit_radius_re": [0.5, 1.5], "max_center_offset_re": 0.5}}}

    original = mod.summarize_lens_mass_map
    counts = {"all": 0, "selected": 0}
    phase = {"name": "all"}
    def counted(*args, **kwargs):
        counts[phase["name"]] += 1
        return original(*args, **kwargs)
    monkeypatch.setattr(mod, "summarize_lens_mass_map", counted)

    all_result = evaluate_mock_lens_scalars(
        out_dir=tmp_path / "all", config=cfg, sample_ids=[1, 2], best_run_idx=best,
        selected_run_success=keep, keep_mask=keep, gt_convergence=gt_kappa, full_convergence_samples=rec_kappa,
        convergence_pixel_scale=0.04, gt_lens_light=gt_light,
        full_lens_light_samples_eval=rec_light, lens_light_pixel_scale=0.04,
        evaluation_scope="all_runs", compute_radial_structure=False,
        save_detailed_tables=False,
    )
    phase["name"] = "selected"
    selected_result = evaluate_mock_lens_scalars(
        out_dir=tmp_path / "selected", config=cfg, sample_ids=[1, 2], best_run_idx=best,
        selected_run_success=keep, keep_mask=keep, gt_convergence=gt_kappa, full_convergence_samples=rec_kappa,
        convergence_pixel_scale=0.04, gt_lens_light=gt_light,
        full_lens_light_samples_eval=rec_light, lens_light_pixel_scale=0.04,
        evaluation_scope="selected", compute_radial_structure=False,
        save_detailed_tables=False,
    )
    assert counts["all"] == 2 * (1 + 3)
    assert counts["selected"] == 2 * 2
    for key in (
        "effective_epl_q_error_best", "effective_epl_shape_tensor_error_best",
        "effective_epl_gamma_prime_error_best", "effective_epl_pa_error_deg_best",
        "mass_center_error_over_gt_er_best", "effective_epl_q_best",
        "effective_epl_gamma_prime_best", "effective_epl_mismatch_best",
    ):
        assert np.allclose(
            np.asarray(selected_result["metrics"][key], dtype=float),
            np.asarray(all_result["metrics"][key], dtype=float),
            equal_nan=True,
        )
    assert "effective_epl_q_error_all" in all_result["metrics"]
    assert "effective_epl_q_error_all" not in selected_result["metrics"]
    assert selected_result["radial_mass_structure"] is None
