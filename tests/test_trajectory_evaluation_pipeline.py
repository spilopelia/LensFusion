from pathlib import Path

import matplotlib
import numpy as np
import pytest
import torch

matplotlib.use("Agg")

from cores.trajectory import Trajectory
from forward_operator.operators import StrongLensingOperator_Multi
from utils.helpers import (
    _forward_measurement_components_with_explicit_amplitudes,
    _scale_lightlike_for_display,
)
from utils.measurement_metrics import measurement_chi2_torch
from utils.plot_metrics_traj import evaluate_runs_select_and_summarize
from utils.utils import einstein_radius_hard
from utils.observation_evaluation import (
    _plot_profile_summary,
    _radial_profile_batch,
    save_observation_evaluation,
)
from utils.trajectory_diagnostics import (
    _chi2_linear_display_parameters,
    save_chi2_trend,
    save_measurement_likelihood_diagnostics,
)
from utils.trajectory_contract import build_two_field_trajectory_view
from utils.spatial import map_center_yx_between_grids
from utils.utils import (
    _normalized_residual_delta,
    _trajectory_video_title,
    plot_observation_chi2_ranked_grid,
    save_mp4_video_multi,
)


class _SourceOnlyDiagnosticHarness:
    forward_source_only_with_amplitude = (
        StrongLensingOperator_Multi.forward_source_only_with_amplitude
    )
    _broadcast_batch_scalar = StrongLensingOperator_Multi._broadcast_batch_scalar

    def __init__(self):
        self.source_planes_enabled = False
        self.last_amp_a = torch.tensor([[[[2.0]]]])
        self.last_amp_b = torch.tensor([[[[7.0]]]])

    def _forward_components(
        self, source, convergence, lens_light=None, gt_input=False, **kwargs
    ):
        assert lens_light is None
        return {"source_conv": source + 0.0 * convergence}


def test_source_only_diagnostic_forward_is_amplitude_scaled_and_non_mutating():
    operator = _SourceOnlyDiagnosticHarness()
    source = torch.ones(2, 1, 4, 4)
    convergence = torch.zeros_like(source)
    original_source_amp = operator.last_amp_a.clone()
    original_lens_amp = operator.last_amp_b.clone()

    rendered = operator.forward_source_only_with_amplitude(
        source,
        convergence,
        amplitude=torch.tensor([3.0, 4.0]),
    )

    assert torch.allclose(rendered[0], torch.full_like(rendered[0], 3.0))
    assert torch.allclose(rendered[1], torch.full_like(rendered[1], 4.0))
    assert torch.equal(operator.last_amp_a, original_source_amp)
    assert torch.equal(operator.last_amp_b, original_lens_amp)


def test_video_rejects_misaligned_amplitude_trajectory_before_encoding(tmp_path):
    t = 2
    latent = np.ones((t, 1, 4, 4), dtype=np.float32)
    measurement = np.ones((t, 1, 4, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="amp_source_pre_traj.*expected 2.*got 1"):
        save_mp4_video_multi(
            mode="daps",
            gt_source=np.ones((1, 4, 4), dtype=np.float32),
            gt_conv=np.ones((1, 4, 4), dtype=np.float32),
            y_n=np.ones((1, 4, 4), dtype=np.float32),
            y_gt=np.ones((1, 4, 4), dtype=np.float32),
            src_x0hat_traj=latent,
            conv_x0hat_traj=latent,
            y_hat_traj=measurement,
            sigma=1.0,
            output_path=tmp_path / "should_not_encode.mp4",
            amp_a_pre_traj=np.ones((1, 1, 1, 1), dtype=np.float32),
            amp_a_post_traj=np.ones((t, 1, 1, 1), dtype=np.float32),
        )


def test_center_mapping_uses_endpoint_aligned_pixel_coordinates():
    mapped = map_center_yx_between_grids(
        (57.0, 55.0), (115, 115), (128, 128),
        source_pixel_scale=6.45 / 114, target_pixel_scale=6.45 / 127,
    )
    assert mapped[0] == pytest.approx(57.0 * 127.0 / 114.0)
    assert mapped[1] == pytest.approx(55.0 * 127.0 / 114.0)


@pytest.mark.parametrize("target_shape,target_scale,expected", [
    ((65, 65), 0.1, (32.5, 33.0)),  # same shape, twice the angular extent
    ((129, 129), 0.05, (65.0, 66.0)),  # larger field at the same sampling
    ((129, 129), 0.025, (66.0, 68.0)),  # same field with finer sampling
])
def test_center_mapping_preserves_physical_offsets(target_shape, target_scale, expected):
    mapped = map_center_yx_between_grids(
        (33.0, 34.0), (65, 65), target_shape,
        source_pixel_scale=0.05, target_pixel_scale=target_scale,
    )
    assert mapped == pytest.approx(expected)


def test_center_mapping_rejects_missing_physical_scale():
    with pytest.raises(ValueError, match="positive pixel scales"):
        map_center_yx_between_grids(
            (32.0, 32.0), (65, 65), (65, 65),
            source_pixel_scale=float("nan"), target_pixel_scale=0.1,
        )




def test_radial_extent_is_measured_from_the_selected_center():
    maps = torch.ones(1, 1, 8, 8)
    radius, profiles = _radial_profile_batch(
        maps, 0.1, bins=20, center_yx=(3.5, 3.5)
    )
    assert profiles.shape == (1, 20)
    assert radius[-1] < 0.55

def test_observation_evaluation_writes_per_run_rankings_and_root_profiles(tmp_path):
    runs, batch, channels, height, width = 2, 2, 1, 8, 8
    y_n = torch.full((1, channels, height, width), 0.2)
    sigma = torch.full_like(y_n, 0.1)
    source = torch.full((runs, batch, channels, height, width), 0.1)
    convergence = torch.full((runs, batch, channels, height, width), 0.5)
    lens_light = torch.full((runs, batch, channels, height, width), 0.2)
    source_amp = torch.tensor([0.3, 0.4, 0.3, 0.4]).view(
        runs, batch, 1, 1, 1
    )
    lens_amp = torch.tensor([2.0, 2.5, 2.0, 2.5]).view(
        runs, batch, 1, 1, 1
    )
    source_only = torch.stack(
        [
            torch.full((channels, height, width), 0.05),
            torch.full((channels, height, width), 0.08),
            torch.full((channels, height, width), 0.06),
            torch.full((channels, height, width), 0.09),
        ]
    ).view(runs, batch, channels, height, width)
    full_y = source_only + lens_light
    source_only_pre_psf = source_only * 1.25

    result = save_observation_evaluation(
        root=tmp_path,
        y_n=y_n,
        sigma=sigma,
        eval_mask=None,
        full_y_samples=full_y,
        full_y_source_only_samples=source_only,
        full_y_source_only_pre_psf_samples=source_only_pre_psf,
        full_source_samples=source,
        full_convergence_samples=convergence,
        full_lens_light_samples=lens_light,
        full_source_amplitudes=source_amp,
        full_lens_light_amplitudes=lens_amp,
        source_init_values=[0.2, 0.4],
        source_pixel_scale=0.1,
        convergence_pixel_scale=0.1,
        lens_light_pixel_scale=0.1,
        source_fov=0.8,
        convergence_fov=0.8,
        lens_light_fov=0.8,
        measurement_fov=0.8,
        panel_mode="joint",
        sampler_label="test",
        top_k=2,
        measurement_center_yx=(3.5, 3.5),
        measurement_shape_hw=(height, width),
        copy_notebook=False,
    )

    table = Path(result["ranking_table"]).read_text().splitlines()
    header = table[0].split("\t")
    assert "rank_abs_chi2_minus_nu_global" in header
    assert "rank_abs_chi2_minus_nu_in_run" in header
    assert "chi2_minus_nu" in header
    assert "abs_chi2_minus_nu" in header
    assert "nu" in header
    run_col = header.index("run_id")
    rank_col = header.index("rank_abs_chi2_minus_nu_in_run")
    rows = [line.split("\t") for line in table[1:]]
    ranks_by_run = {}
    for row in rows:
        ranks_by_run.setdefault(int(row[run_col]), []).append(int(row[rank_col]))
    assert {run: sorted(ranks) for run, ranks in ranks_by_run.items()} == {0: [1, 2], 1: [1, 2]}

    for grid_name in ("ranked_grid_top10.png", "ranked_grid_percentile.png"):
        assert (tmp_path / grid_name).is_file()
        assert (tmp_path / "evaluation" / "run0000" / grid_name).is_file()
        assert (tmp_path / "evaluation" / "run0001" / grid_name).is_file()

    for filename in (
        "source_radial_profiles.png",
        "convergence_radial_profiles.png",
        "lens_light_radial_profiles.png",
    ):
        assert (tmp_path / filename).is_file()
        assert (tmp_path / "evaluation" / "run0000" / filename).is_file()
        assert (tmp_path / "evaluation" / "run0001" / filename).is_file()

    cache = torch.load(tmp_path / "evaluation" / "evaluation_data.pt", map_location="cpu")
    assert torch.equal(cache["full_y_source_only_pre_psf_samples"], source_only_pre_psf)
    contract = cache["evaluation_cache_contract"]
    assert contract["schema_version"] == 1
    assert "source_only_pre_psf" in contract["capabilities"]
    assert "measurement_geometry" in contract["capabilities"]

def test_observation_evaluation_preserves_single_run_batch_axis_after_amplitude_scaling(tmp_path):
    runs, batch, channels, height, width = 1, 10, 1, 8, 8
    raw_source = torch.full((runs, batch, channels, height, width), 0.1)
    raw_light = torch.full((runs, batch, channels, height, width), 0.2)
    source_amp = torch.linspace(0.2, 0.5, batch).view(runs, batch, 1, 1, 1)
    light_amp = torch.linspace(1.0, 2.0, batch).view(runs, batch, 1, 1, 1)
    source = _scale_lightlike_for_display(raw_source, source_amp)
    lens_light = _scale_lightlike_for_display(raw_light, light_amp)

    assert source.shape == (runs, batch, channels, height, width)
    assert lens_light.shape == (runs, batch, channels, height, width)
    assert torch.allclose(source[0, :, 0, 0, 0], 0.1 * source_amp[0, :, 0, 0, 0])
    assert torch.allclose(lens_light[0, :, 0, 0, 0], 0.2 * light_amp[0, :, 0, 0, 0])

    convergence = torch.full_like(source, 0.5)
    source_only = source.clone()
    full_y = source_only + lens_light
    y_n = torch.full((1, channels, height, width), 0.3)
    sigma = torch.full_like(y_n, 0.1)

    result = save_observation_evaluation(
        root=tmp_path,
        y_n=y_n,
        sigma=sigma,
        eval_mask=None,
        full_y_samples=full_y,
        full_y_source_only_samples=source_only,
        full_source_samples=source,
        full_convergence_samples=convergence,
        full_lens_light_samples=lens_light,
        full_source_amplitudes=source_amp,
        full_lens_light_amplitudes=light_amp,
        source_init_values=[0.2],
        source_pixel_scale=0.1,
        convergence_pixel_scale=0.1,
        lens_light_pixel_scale=0.1,
        source_fov=0.8,
        convergence_fov=0.8,
        lens_light_fov=0.8,
        measurement_fov=0.8,
        panel_mode="joint",
        sampler_label="test",
        top_k=2,
        measurement_center_yx=(3.5, 3.5),
        measurement_shape_hw=(height, width),
        copy_notebook=False,
    )

    assert Path(result["ranking_table"]).is_file()
    assert (tmp_path / "ranked_grid_top10.png").is_file()
    assert (tmp_path / "evaluation" / "run0000" / "ranked_grid_top10.png").is_file()

class _ExplicitFullForwardHarness:
    forward_measurement_components_with_amplitudes = (
        StrongLensingOperator_Multi.forward_measurement_components_with_amplitudes
    )
    _broadcast_batch_scalar = StrongLensingOperator_Multi._broadcast_batch_scalar

    def __init__(self):
        self.source_planes_enabled = False
        self.last_amp_a = torch.tensor([[[[11.0]]]])
        self.last_amp_b = torch.tensor([[[[13.0]]]])

    def _forward_components(
        self, source, convergence, lens_light=None, gt_input=False, **kwargs
    ):
        out = {
            "source_conv": source + 0.0 * convergence,
            "source_image_pre_psf": source + 0.0 * convergence,
        }
        if lens_light is not None:
            out["light_conv"] = 2.0 * lens_light
        return out


def test_explicit_full_forward_uses_both_amplitudes_and_preserves_cache():
    operator = _ExplicitFullForwardHarness()
    source = torch.stack((torch.ones(1, 4, 4), torch.full((1, 4, 4), 2.0)))
    convergence = torch.zeros_like(source)
    lens_light = torch.full_like(source, 3.0)
    amp_source = torch.tensor([3.0, 4.0])
    amp_lens_light = torch.tensor([5.0, 6.0])
    original_a = operator.last_amp_a.clone()
    original_b = operator.last_amp_b.clone()

    components = _forward_measurement_components_with_explicit_amplitudes(
        operator,
        source,
        convergence,
        lens_light,
        amp_source,
        amp_lens_light,
    )

    expected_source = source * amp_source.view(2, 1, 1, 1)
    expected_light = (2.0 * lens_light) * amp_lens_light.view(2, 1, 1, 1)
    assert torch.allclose(components["source"], expected_source)
    assert torch.allclose(components["lens_light"], expected_light)
    assert torch.allclose(components["total"], expected_source + expected_light)
    assert torch.equal(operator.last_amp_a, original_a)
    assert torch.equal(operator.last_amp_b, original_b)


def test_trajectory_contract_detects_the_historical_missing_first_amplitude_frame():
    trajectory = Trajectory()
    for _ in range(2):
        trajectory.add_tensor("y_hat_x0hat", torch.ones(1, 1, 2, 2))
        trajectory.add_tensor("y_hat_x0y", torch.ones(1, 1, 2, 2))
        trajectory.add_tensor("amp_post_a", torch.ones(1, 1, 1, 1))
    trajectory.add_tensor("amp_pre_a", torch.ones(1, 1, 1, 1))

    with pytest.raises(ValueError, match="DAPS trajectory.*frame-count mismatch"):
        trajectory.validate_time_alignment(
            ["y_hat_x0hat", "y_hat_x0y", "amp_pre_a", "amp_post_a"],
            group_name="DAPS trajectory",
        )


def test_chi2_image_reference_count_respects_mask_and_noise_validity():
    prediction = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    measurement = torch.zeros_like(prediction)
    sigma = torch.tensor([[[[1.0, 1.0], [0.0, float("nan")]]]])
    mask = torch.tensor([[[[1.0, 0.0], [1.0, 1.0]]]])

    chi2, nvalid, chi2_over_nu = measurement_chi2_torch(
        prediction, measurement, sigma, mask=mask
    )

    assert int(nvalid.item()) == 1
    assert float(chi2.item()) == pytest.approx(1.0)
    assert float(chi2_over_nu.item()) == pytest.approx(1.0)


def test_mock_evaluation_uses_per_sample_image_plane_nu(tmp_path):
    full_y = torch.tensor(
        [
            [[[[1.0, 0.0], [0.0, 0.0]]], [[[2.0, 0.0], [0.0, 0.0]]]],
            [[[[0.5, 0.0], [0.0, 0.0]]], [[[1.0, 0.0], [0.0, 0.0]]]],
        ]
    )
    measurement = torch.zeros(2, 1, 2, 2)
    sigma = torch.ones_like(measurement)
    mask = torch.tensor(
        [
            [[[1.0, 0.0], [0.0, 0.0]]],
            [[[1.0, 1.0], [0.0, 0.0]]],
        ]
    )
    result = evaluate_runs_select_and_summarize(
        results={},
        full_y_samples=full_y,
        y_n=measurement,
        sigma=sigma,
        eval_mask=mask,
        out_dir=tmp_path,
        global_filter_mode="none",
        best_run_selection="chi2",
    )
    assert result["best_run_idx"] == [1, 1]
    assert result["nvalid_best"] == [1, 2]
    assert result["chi2_best"] == pytest.approx([0.25, 1.0])
    assert result["chi2_minus_nvalid_best"] == pytest.approx([-0.75, -1.0])
    assert result["chi2_per_valid_best"] == pytest.approx([0.25, 0.5])
    assert np.asarray(result["chi2_per_valid_all"]).shape == (2, 2)
    assert np.asarray(result["nvalid_all"]).shape == (2, 2)
    assert result["dof"] is None
    table = (tmp_path / "chi2_best_table.txt").read_text()
    assert "nu" in table
    assert "chi2_minus_nu" in table
    assert "abs_chi2_minus_nu" in table


def test_substructure_er_evaluation_uses_fixed_host_center_and_writes_secondary_auto_metrics(tmp_path):
    size = 33
    coord = torch.arange(size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coord, coord, indexing="ij")
    center = torch.tensor([[16.0, 16.0]])
    host = torch.where(
        torch.sqrt((yy - 16.0) ** 2 + (xx - 16.0) ** 2) <= 5.0,
        torch.tensor(2.0),
        torch.tensor(0.0),
    )[None]
    injected = host.clone()
    injected[0, 10, 10] = 50.0
    reconstructed = injected.clone()
    host_fixed = einstein_radius_hard(host, 0.1, center_yx=center)
    injected_fixed = einstein_radius_hard(injected, 0.1, center_yx=center)
    host_auto = einstein_radius_hard(host, 0.1)
    injected_auto = einstein_radius_hard(injected, 0.1)
    metadata = {
        "einstein_radius_primary_center_policy": "fixed_pre_injection_host_center",
        "host_center_yx_kappa": center.tolist(),
        "host_einstein_radius_fixed_host_center_arcsec": host_fixed.tolist(),
        "injected_einstein_radius_fixed_host_center_arcsec": injected_fixed.tolist(),
        "delta_einstein_radius_fixed_host_center_arcsec": (injected_fixed - host_fixed).tolist(),
        "fractional_delta_einstein_radius_fixed_host_center": [
            float((injected_fixed[0] - host_fixed[0]) / host_fixed[0])
        ],
        "host_einstein_radius_auto_center_arcsec": host_auto.tolist(),
        "injected_einstein_radius_auto_center_arcsec": injected_auto.tolist(),
    }
    full_y = torch.zeros(1, 1, 1, 2, 2)
    result = evaluate_runs_select_and_summarize(
        results={},
        full_y_samples=full_y,
        y_n=torch.zeros(1, 1, 2, 2),
        sigma=torch.ones(1, 1, 2, 2),
        out_dir=tmp_path,
        full_kappa_samples=reconstructed.unsqueeze(0).unsqueeze(2),
        gt_kappa=injected,
        pixel_scale_kappa=0.1,
        einstein_radius_center_yx=center,
        substructure_einstein_radius_metadata=metadata,
        global_filter_mode="none",
        best_run_selection="chi2",
        profile_curve_stats="mean",
    )
    assert result["er"]["center_policy"] == "fixed_pre_injection_host_center"
    er_table = (tmp_path / "er_gt_best_table.txt").read_text()
    assert "thetaE_gt_fixed_host_center_arcsec" in er_table
    assert "thetaE_gt_auto_center_arcsec" in er_table
    substructure_table = (tmp_path / "substructure_einstein_radius_table.txt").read_text()
    assert "thetaE_host_fixed_arcsec" in substructure_table
    assert "thetaE_injected_auto_arcsec" in substructure_table


def test_trajectory_video_title_is_ascii_and_state_specific():
    title = _trajectory_video_title(
        mode="daps",
        iteration=100,
        amp_source_aux=1.019,
        amp_source_final=0.953,
        amp_lens_light_aux=20.72,
        amp_lens_light_final=20.68,
        chi2_aux=41190,
        chi2_final=18320,
        nvalid_aux=16384,
        nvalid_final=16384,
    )
    assert "amp_source[x0hat/x0y]=1.019/0.953" in title
    assert "amp_lens_light[x0hat/x0y]=20.72/20.68" in title
    assert "chi2_prior=41190" in title
    assert "chi2_corrected=18320" in title
    assert "e+" not in title.lower()
    assert all(ord(character) < 128 for character in title)


def test_pnpdm_trajectory_title_uses_prior_then_likelihood_order():
    title = _trajectory_video_title(
        mode="pnpdm",
        iteration=40,
        amp_source_aux=0.463,
        amp_source_final=0.4572,
        amp_lens_light_aux=14.6,
        amp_lens_light_final=14.62,
        chi2_aux=10980,
        chi2_final=16744,
        nvalid_aux=16641,
        nvalid_final=16641,
    )
    assert "amp_source[x/z]=0.4572/0.463" in title
    assert "amp_lens_light[x/z]=14.62/14.6" in title
    assert title.index("chi2_denoised=16744") < title.index("chi2_data=10980")
    assert "e+" not in title.lower()


def test_pnpdm_video_places_x_before_z_in_latent_and_measurement_rows(tmp_path, monkeypatch):
    import utils.utils as utils_module
    from PIL import Image as PILImage

    titles = []

    def recording_plot(data, cmap="hot", title="", colorbar_label=None, **kwargs):
        titles.append(str(title))
        return PILImage.new("RGB", (24, 24), "white")

    class _Writer:
        def append_data(self, frame):
            pass

        def close(self):
            pass

    monkeypatch.setattr(utils_module, "_plot_array_to_image", recording_plot)
    monkeypatch.setattr(utils_module, "_make_mp4_writer", lambda *args, **kwargs: _Writer())

    latent = np.ones((1, 1, 4, 4), dtype=np.float32)
    z_latent = np.full((1, 1, 4, 4), 2.0, dtype=np.float32)
    y_x = np.full((1, 1, 4, 4), 1.5, dtype=np.float32)
    y_z = np.full((1, 1, 4, 4), 1.0, dtype=np.float32)
    save_mp4_video_multi(
        mode="pnpdm",
        gt_source=np.ones((1, 4, 4), dtype=np.float32),
        gt_conv=np.ones((1, 4, 4), dtype=np.float32),
        y_n=np.full((1, 4, 4), 0.5, dtype=np.float32),
        y_gt=np.full((1, 4, 4), 0.5, dtype=np.float32),
        src_x0hat_traj=latent,
        conv_x0hat_traj=latent,
        src_z_traj=z_latent,
        conv_z_traj=z_latent,
        y_hat_traj=y_x,
        y_hat_aux_traj=y_z,
        sigma=0.5,
        output_path=tmp_path / "pnp_order.mp4",
    )

    assert titles.index("x src [prior]") < titles.index("z src [likelihood]")
    assert titles.index("x κ [prior]") < titles.index("z κ [likelihood]")
    assert titles.index("ŷ(x)") < titles.index("ŷ(z)")
    assert titles.index("(ŷ(x)-yₙ)/σ") < titles.index("(ŷ(z)-yₙ)/σ")



def test_daps_video_pairs_prior_and_likelihood_gt_residuals_and_keeps_xt(tmp_path, monkeypatch):
    import json
    import utils.utils as utils_module
    from PIL import Image as PILImage

    titles = []

    def recording_plot(data, cmap="hot", title="", colorbar_label=None, **kwargs):
        titles.append(str(title))
        return PILImage.new("RGB", (24, 24), "white")

    class _Writer:
        def append_data(self, frame):
            pass
        def close(self):
            pass

    monkeypatch.setattr(utils_module, "_plot_array_to_image", recording_plot)
    monkeypatch.setattr(utils_module, "_make_mp4_writer", lambda *args, **kwargs: _Writer())

    prior = np.full((1, 1, 4, 4), 0.8, dtype=np.float32)
    like = np.full((1, 1, 4, 4), 1.0, dtype=np.float32)
    xt = np.full((1, 1, 4, 4), 0.6, dtype=np.float32)
    out = tmp_path / "daps_pairs.mp4"
    save_mp4_video_multi(
        mode="daps",
        gt_source=np.ones((1, 4, 4), dtype=np.float32),
        gt_conv=np.ones((1, 4, 4), dtype=np.float32),
        gt_lens_light=np.full((1, 4, 4), 0.5, dtype=np.float32),
        y_n=np.full((1, 4, 4), 0.5, dtype=np.float32),
        y_gt=np.full((1, 4, 4), 0.5, dtype=np.float32),
        src_x0hat_traj=prior, conv_x0hat_traj=prior, light_x0hat_traj=prior,
        src_x0y_traj=like, conv_x0y_traj=like, light_x0y_traj=like,
        src_xt_traj=xt, conv_xt_traj=xt, light_xt_traj=xt,
        y_hat_traj=np.full((1, 1, 4, 4), 0.5, dtype=np.float32),
        sigma=0.5,
        output_path=out,
    )

    assert titles.index("x0hat src [prior]") < next(i for i,t in enumerate(titles) if t.startswith("x0hat − GT src"))
    assert next(i for i,t in enumerate(titles) if t.startswith("x0hat − GT src")) < titles.index("x0y src [likelihood]")
    assert titles.index("x0y src [likelihood]") < next(i for i,t in enumerate(titles) if t.startswith("x0y − GT src"))
    assert next(i for i,t in enumerate(titles) if t.startswith("x0y − GT src")) < titles.index("xt src")
    assert "x0hat light [prior]" in titles
    assert "x0y light [likelihood]" in titles

    scales = json.loads((tmp_path / "daps_pairs.residual_scales.json").read_text())
    assert scales["source"]["norm"] == "linear"
    assert scales["source"]["vmax"] == pytest.approx(0.2)
    assert scales["lens_light"]["vmax"] == pytest.approx(0.1)
    assert scales["convergence"]["norm"] == "symlog"
    assert scales["convergence"]["linthresh"] == pytest.approx(0.01)


def test_normalized_residual_delta_is_final_minus_auxiliary():
    final_prediction = np.array([[3.0, 1.0], [2.0, 4.0]], dtype=np.float32)
    auxiliary_prediction = np.array([[1.0, 2.0], [1.5, 3.5]], dtype=np.float32)
    measurement = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32)
    sigma = np.array([[0.5, 0.25], [1.0, 0.5]], dtype=np.float32)
    delta = _normalized_residual_delta(
        final_prediction, auxiliary_prediction, measurement, sigma
    )
    expected = (final_prediction - auxiliary_prediction) / sigma
    assert np.allclose(delta, expected)


def test_video_delta_panel_uses_measurement_noise_normalization(tmp_path, monkeypatch):
    import utils.utils as utils_module

    captured = []
    original_plot = utils_module._plot_array_to_image

    def recording_plot(data, cmap="hot", title="", colorbar_label=None, **kwargs):
        if str(title) == "delta_r/sigma":
            captured.append((np.asarray(data, dtype=float), str(title), dict(kwargs)))
        return original_plot(data, cmap, title, colorbar_label, **kwargs)

    class _Writer:
        def append_data(self, frame):
            pass

        def close(self):
            pass

    monkeypatch.setattr(utils_module, "_plot_array_to_image", recording_plot)
    monkeypatch.setattr(utils_module, "_make_mp4_writer", lambda *args, **kwargs: _Writer())

    latent = np.ones((1, 1, 4, 4), dtype=np.float32)
    final_prediction = np.full((1, 1, 4, 4), 3.0, dtype=np.float32)
    auxiliary_prediction = np.full((1, 1, 4, 4), 1.0, dtype=np.float32)
    save_mp4_video_multi(
        mode="daps",
        gt_source=np.ones((1, 4, 4), dtype=np.float32),
        gt_conv=np.ones((1, 4, 4), dtype=np.float32),
        y_n=np.full((1, 4, 4), 0.5, dtype=np.float32),
        y_gt=np.full((1, 4, 4), 0.5, dtype=np.float32),
        src_x0hat_traj=latent,
        conv_x0hat_traj=latent,
        y_hat_traj=final_prediction,
        y_hat_aux_traj=auxiliary_prediction,
        sigma=0.5,
        output_path=tmp_path / "delta.mp4",
    )

    assert len(captured) == 1
    delta_data, delta_title, delta_kwargs = captured[0]
    assert np.allclose(delta_data, 4.0)
    assert delta_title == "delta_r/sigma"
    delta_norm = delta_kwargs["norm_override"]
    assert delta_norm.vmin == pytest.approx(-5.0)
    assert delta_norm.vmax == pytest.approx(5.0)
    assert delta_kwargs["ticks_override"] == [-5.0, 0.0, 5.0]
    assert delta_kwargs["ticklabels_override"] == ["≤-5", "0", "≥5"]



def test_model_variance_video_appends_sigma_ratio_panel_with_fixed_trajectory_scale(tmp_path, monkeypatch):
    import utils.utils as utils_module
    from PIL import Image as PILImage

    captured = []
    titles = []

    def recording_plot(data, cmap="hot", title="", colorbar_label=None, **kwargs):
        titles.append(str(title))
        if str(title) == "sigma_lik/sigma_ref":
            captured.append((np.asarray(data, dtype=float), dict(kwargs)))
        return PILImage.new("RGB", (24, 24), "white")

    class _Writer:
        def append_data(self, frame):
            pass

        def close(self):
            pass

    monkeypatch.setattr(utils_module, "_plot_array_to_image", recording_plot)
    monkeypatch.setattr(utils_module, "_make_mp4_writer", lambda *args, **kwargs: _Writer())

    latent = np.ones((2, 1, 4, 4), dtype=np.float32)
    final_prediction = np.full((2, 1, 4, 4), 2.0, dtype=np.float32)
    auxiliary_prediction = np.full((2, 1, 4, 4), 1.0, dtype=np.float32)
    sigma_ratio = np.stack(
        [
            np.full((1, 4, 4), 1.02, dtype=np.float32),
            np.full((1, 4, 4), 1.50, dtype=np.float32),
        ],
        axis=0,
    )
    save_mp4_video_multi(
        mode="daps",
        gt_source=np.ones((1, 4, 4), dtype=np.float32),
        gt_conv=np.ones((1, 4, 4), dtype=np.float32),
        y_n=np.full((1, 4, 4), 0.5, dtype=np.float32),
        y_gt=np.full((1, 4, 4), 0.5, dtype=np.float32),
        src_x0hat_traj=latent,
        conv_x0hat_traj=latent,
        y_hat_traj=final_prediction,
        y_hat_aux_traj=auxiliary_prediction,
        sigma=0.5,
        likelihood_sigma_ratio_traj=sigma_ratio,
        output_path=tmp_path / "sigma_ratio.mp4",
    )

    assert len(captured) == 2
    first_norm = captured[0][1]["norm_override"]
    second_norm = captured[1][1]["norm_override"]
    assert first_norm.vmin == pytest.approx(second_norm.vmin)
    assert first_norm.vmax == pytest.approx(second_norm.vmax)
    assert first_norm.vmin < 1.0 < first_norm.vmax
    assert captured[0][1]["ticks_override"][1] == pytest.approx(1.0)
    assert titles.index("delta_r/sigma") < titles.index("sigma_lik/sigma_ref")


def test_measurement_likelihood_diagnostics_uses_separate_subplots(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import matplotlib.figure

    trajectory = SimpleNamespace(
        tensor_data={},
        value_data={
            "mcmc_measurement_chi2_fixed_varmap_mean": torch.tensor([[20.0], [18.0], [16.0]]),
            "mcmc_measurement_chi2_model_var_mean": torch.tensor([[19.0], [16.0], [14.0]]),
            "mcmc_measurement_log_variance_ratio_mean": torch.tensor([[1.0], [0.5], [-0.2]]),
            "mcmc_measurement_data_energy_2nll_mean": torch.tensor([[20.0], [16.5], [13.8]]),
            "mcmc_measurement_sigma_ratio_mean": torch.tensor([[1.02], [1.05], [1.03]]),
            "mcmc_measurement_valid_count": torch.tensor([[10.0], [10.0], [10.0]]),
            "mcmc_outer_iter": torch.tensor([0.0, 1.0, 2.0]),
        },
    )
    axis_counts = []
    original_savefig = matplotlib.figure.Figure.savefig

    def recording_savefig(self, *args, **kwargs):
        axis_counts.append(len(self.axes))
        return original_savefig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", recording_savefig)
    out = tmp_path / "measurement_likelihood.png"
    result = save_measurement_likelihood_diagnostics(
        trajectory, sample_idx=0, out_path=out
    )
    assert result == str(out)
    assert out.is_file()
    assert axis_counts == [4]

    gaussian_like = SimpleNamespace(tensor_data={}, value_data={})
    assert save_measurement_likelihood_diagnostics(
        gaussian_like, sample_idx=0, out_path=tmp_path / "absent.png"
    ) is None
    assert not (tmp_path / "absent.png").exists()

def test_chi2_linear_limits_cap_prior_outliers_at_two_times_nu_using_likelihood_scale():
    prior = np.concatenate(([3.8e6], np.linspace(1.2e5, 2.0e3, 249)))
    corrected = np.linspace(2.0e4, 1.0e3, 250)
    prior[7] = np.nan
    corrected[11] = np.inf
    nu_reference, (ymin, ymax), nu_varies = _chi2_linear_display_parameters(
        [prior, corrected],
        [np.full(250, 16641.0), np.full(250, 16641.0)],
        [corrected],
    )
    assert nu_reference == pytest.approx(16641.0)
    assert not nu_varies
    assert ymin == pytest.approx(0.0)
    assert ymax == pytest.approx(2.0 * nu_reference)
    assert ymax < np.nanmax(prior[np.isfinite(prior)])




def test_chi2_linear_limits_can_zoom_below_two_nu_when_likelihood_is_well_behaved():
    nu = 100.0
    prior = np.array([9000.0, 120.0, 110.0])
    likelihood = np.array([70.0, 60.0, 55.0])
    _nu, (_ymin, ymax), _varies = _chi2_linear_display_parameters(
        [prior, likelihood], [np.full(3, nu), np.full(3, nu)], [likelihood]
    )
    # min(1.02*traj_max, 2*nu, 2*likelihood_max)=140, above 1.05*nu.
    assert ymax == pytest.approx(140.0)

def test_chi2_trend_plots_raw_chi2_with_linear_axis_and_nu_line(tmp_path, monkeypatch):
    trajectory = Trajectory()
    for chi2_prior, chi2_corrected, nu in ((12.0, 8.0, 10.0), (9.0, 11.0, 10.0)):
        trajectory.add_tensor("chi2_x0hat", torch.tensor([chi2_prior]))
        trajectory.add_tensor("chi2_x0y", torch.tensor([chi2_corrected]))
        trajectory.add_tensor("nvalid_x0hat", torch.tensor([nu]))
        trajectory.add_tensor("nvalid_x0y", torch.tensor([nu]))

    captured = []
    captured_scales = []
    captured_hlines = []
    captured_ylims = []
    import matplotlib.axes

    original_plot = matplotlib.axes.Axes.plot
    original_set_yscale = matplotlib.axes.Axes.set_yscale
    original_axhline = matplotlib.axes.Axes.axhline
    original_set_ylim = matplotlib.axes.Axes.set_ylim

    def recording_plot(self, *args, **kwargs):
        if len(args) >= 2:
            captured.append(np.asarray(args[1], dtype=float))
        return original_plot(self, *args, **kwargs)

    def recording_set_yscale(self, value, **kwargs):
        captured_scales.append((value, dict(kwargs)))
        return original_set_yscale(self, value, **kwargs)

    def recording_axhline(self, y=0, *args, **kwargs):
        captured_hlines.append(float(y))
        return original_axhline(self, y, *args, **kwargs)

    def recording_set_ylim(self, *args, **kwargs):
        if len(args) >= 2:
            captured_ylims.append((float(args[0]), float(args[1])))
        return original_set_ylim(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", recording_plot)
    monkeypatch.setattr(matplotlib.axes.Axes, "set_yscale", recording_set_yscale)
    monkeypatch.setattr(matplotlib.axes.Axes, "axhline", recording_axhline)
    monkeypatch.setattr(matplotlib.axes.Axes, "set_ylim", recording_set_ylim)
    save_chi2_trend(
        trajectory,
        sample_idx=0,
        sampler_mode="daps",
        out_path=tmp_path / "chi2.png",
    )
    assert np.allclose(captured[0], [12.0, 9.0])
    assert np.allclose(captured[1], [8.0, 11.0])
    assert captured_scales == [("linear", {})]
    assert captured_hlines == [pytest.approx(10.0)]
    assert captured_ylims[-1][0] == pytest.approx(0.0)
    assert captured_ylims[-1][1] == pytest.approx(1.02 * 12.0)
    assert (tmp_path / "chi2.png").is_file()



def test_ranked_grid_top_mode_uses_abs_chi2_minus_nu_and_clean_tag(tmp_path, monkeypatch):
    # nu=16. The absolute distances are [4, 1, 3], so top ordering is 1, 2, 0.
    chi2 = np.array([20.0, 15.0, 13.0])
    y_n = torch.zeros(3, 1, 4, 4)
    full_y = torch.stack(
        (
            torch.full((1, 4, 4), 1.0),
            torch.full((1, 4, 4), 2.0),
            torch.full((1, 4, 4), 3.0),
        )
    ).unsqueeze(0)
    latents = torch.ones(1, 3, 1, 4, 4)

    annotations = []
    import matplotlib.axes

    original_annotate = matplotlib.axes.Axes.annotate

    def recording_annotate(self, text, *args, **kwargs):
        if str(text).startswith(r"$|\chi^2-\nu|"):
            annotations.append((str(text), kwargs.get("xy")))
        return original_annotate(self, text, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "annotate", recording_annotate)
    plot_observation_chi2_ranked_grid(
        root=tmp_path,
        y_n=y_n,
        full_y_samples=full_y,
        full_y_source_only_samples=full_y,
        sigma=torch.ones_like(y_n),
        best_run_per_sample=np.zeros(3, dtype=int),
        chi2_per_sample=chi2,
        valid_pixel_count_per_sample=np.full(3, 16.0),
        n_samples=3,
        full_src_samples=latents,
        full_conv_samples=latents,
        full_lens_light_samples=latents,
        sampler_label="test",
        panel_mode="joint",
        out_name="ranked.png",
        rank_mode="top",
        rank_by="abs_chi2_minus_nu",
        fov_source_arcsec=1.0,
        fov_conv_arcsec=1.0,
        fov_light_arcsec=1.0,
        fov_meas_arcsec=1.0,
    )

    assert [item[0] for item in annotations] == [
        r"$|\chi^2-\nu| = 1$",
        r"$|\chi^2-\nu| = 3$",
        r"$|\chi^2-\nu| = 4$",
    ]
    assert all(item[1] == (0.5, 0.97) for item in annotations)
    assert (tmp_path / "ranked.png").is_file()

def test_radial_profile_summary_never_adds_ranked_best_curve(tmp_path, monkeypatch):
    captured_labels = []
    import matplotlib.axes

    original_plot = matplotlib.axes.Axes.plot

    def recording_plot(self, *args, **kwargs):
        captured_labels.append(str(kwargs.get("label", "")))
        return original_plot(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", recording_plot)
    _plot_profile_summary(
        tmp_path / "radial.png",
        torch.ones(4, 1, 8, 8),
        np.ones(4, dtype=bool),
        np.array([0, 0, 1, 1]),
        [0.2, 0.4],
        0.1,
        "profiles",
        include_pooled=True,
        include_run_medians=True,
    )
    assert not any("chi2" in label.lower() or "best" in label.lower() for label in captured_labels)


@pytest.mark.parametrize(
    "relative_path,is_observation",
    [
        ("scripts/pipeline_smoke_tests/01_observation_slacs0252_both_r2_n2_b2.sh", True),
        ("scripts/pipeline_smoke_tests/02_mock_existing_source_both_r2_n2_b2.sh", False),
    ],
)
def test_pipeline_smoke_launchers_exercise_joint_both_two_by_two(relative_path, is_observation):
    repo_root = Path(__file__).resolve().parents[1]
    text = (repo_root / relative_path).read_text()
    assert 'num_runs="2"' in text
    assert 'num_images="2"' in text
    assert 'batch_size="2"' in text
    assert "sampling_mode=Both" in text or 'sampling_mode="Both"' in text
    assert (
        "inference_mode=joint" in text
        or '"inference_mode=joint"' in text
        or 'inference_mode="joint"' in text
    )
    assert "num_steps=100" in text or 'daps_diffusion_step="100"' in text
    assert "num_steps=40" in text or 'pnpdm_outer_step="40"' in text
    if is_observation:
        assert 'timestep_poly="poly-7"' in text


def test_frozen_pnpdm_lens_light_records_zero_gradients_for_every_remaining_outer_step():
    trajectory = Trajectory()
    reference = torch.ones(2, 1, 4, 4)
    for _ in range(90):
        trajectory.add_tensor("lens_light_grad_f", torch.full_like(reference, 2.0))
        trajectory.add_tensor("lens_light_grad_l", torch.full_like(reference, 3.0))
        trajectory.add_value("lens_light_loss", torch.full((reference.shape[0],), 4.0))
    for _ in range(10):
        trajectory.add_inactive_mcmc_diagnostics(
            "lens_light",
            reference,
        )

    trajectory.compile()
    assert trajectory.tensor_data["lens_light_grad_f"].shape[0] == 100
    assert trajectory.tensor_data["lens_light_grad_l"].shape[0] == 100
    assert trajectory.value_data["lens_light_loss"].shape[0] == 100
    assert torch.count_nonzero(trajectory.tensor_data["lens_light_grad_f"][90:]) == 0
    assert torch.count_nonzero(trajectory.tensor_data["lens_light_grad_l"][90:]) == 0
    assert torch.count_nonzero(trajectory.value_data["lens_light_loss"][90:]) == 0


def test_trajectory_summary_mode_records_gradient_statistics_without_dense_maps():
    trajectory = Trajectory(gradient_storage_mode="summary")
    grad_first = torch.arange(2 * 1 * 2 * 2, dtype=torch.float32).reshape(2, 1, 2, 2)
    grad_last = grad_first + 10.0
    trajectory.add_mcmc_gradient_pair("source", grad_first, grad_last)
    trajectory.add_value("source_loss", torch.ones(2))
    trajectory.compile()

    assert "source_grad_f" not in trajectory.tensor_data
    assert "source_grad_l" not in trajectory.tensor_data
    assert trajectory.static_data["gradient_storage_mode"] == "summary"
    assert trajectory.value_data["source_grad_f_rms"].shape == (1, 2, 1)
    expected = torch.sqrt(torch.mean(grad_first.float() ** 2, dim=(2, 3)))
    assert torch.allclose(trajectory.value_data["source_grad_f_rms"][0], expected)


def test_trajectory_off_mode_omits_gradient_representation_but_keeps_loss():
    trajectory = Trajectory(gradient_storage_mode="off")
    grad = torch.ones(2, 1, 2, 2)
    trajectory.add_mcmc_gradient_pair("source", grad, grad)
    trajectory.add_value("source_loss", torch.ones(2))
    trajectory.compile()

    assert trajectory.tensor_data == {}
    assert "source_grad_f_rms" not in trajectory.value_data
    assert trajectory.value_data["source_loss"].shape == (1, 2)


def test_two_field_trajectory_view_accepts_summary_mode_without_dense_gradients():
    base = torch.ones(3, 2, 1, 4, 4)
    tensor_data = {
        "y_hat": base,
        "x0hat_source": base,
        "x0y_source": base,
        "xt_source": base,
        "x0hat_kappa": base,
        "x0y_kappa": base,
        "xt_kappa": base,
    }
    view = build_two_field_trajectory_view(
        tensor_data,
        sampler_mode="daps",
        inference_mode="joint",
        final_source=base[-1],
        final_convergence=base[-1],
        inv_source_transform=lambda value: value,
        inv_convergence_transform=lambda value: value,
    )

    assert view.gradient_storage_mode == "off"
    assert view.source_grad_f is None
    assert view.convergence_grad_l is None
    assert view.source_x0hat.shape == base.shape


def test_trajectory_merge_rejects_mixed_gradient_storage_modes():
    full = Trajectory(gradient_storage_mode="full")
    summary = Trajectory(gradient_storage_mode="summary")
    state_full = torch.ones(1, 1, 2, 2)
    state_summary = torch.ones(1, 1, 2, 2)
    full.add_tensor("state", state_full)
    summary.add_tensor("state", state_summary)
    full.compile()
    summary.compile()

    with pytest.raises(ValueError, match="gradient_storage_mode"):
        Trajectory.merge([full, summary])


def test_nonfatal_postprocess_logs_failure_and_returns_default(tmp_path):
    import json

    from utils.postprocess_guard import run_nonfatal_postprocess

    def _fail():
        raise ValueError("diagnostic failed")

    result = run_nonfatal_postprocess(
        _fail,
        root=tmp_path,
        stage="trajectory_video.run0000.sample00000",
        default="continued",
    )

    assert result == "continued"
    log_path = tmp_path / "postprocess_failures.jsonl"
    assert log_path.is_file()
    rows = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert rows[-1]["stage"] == "trajectory_video.run0000.sample00000"
    assert rows[-1]["exception_type"] == "ValueError"
    assert rows[-1]["message"] == "diagnostic failed"
    assert "ValueError: diagnostic failed" in rows[-1]["traceback"]


def test_measurement_likelihood_diagnostics_clips_large_startup_energy_for_display_only(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import matplotlib.axes

    n = 30
    energy = torch.tensor([[1.0e6]] + [[20.0 - 0.2 * i] for i in range(n - 1)])
    trajectory = SimpleNamespace(
        tensor_data={},
        value_data={
            "mcmc_measurement_chi2_fixed_varmap_mean": torch.tensor([[1.0e6]] + [[18.0 - 0.1 * i] for i in range(n - 1)]),
            "mcmc_measurement_chi2_model_var_mean": torch.tensor([[8.0e5]] + [[17.0 - 0.1 * i] for i in range(n - 1)]),
            "mcmc_measurement_log_variance_ratio_mean": torch.zeros(n, 1),
            "mcmc_measurement_data_energy_2nll_mean": energy,
            "mcmc_measurement_sigma_ratio_mean": torch.ones(n, 1),
            "mcmc_measurement_valid_count": torch.full((n, 1), 10.0),
            "mcmc_outer_iter": torch.arange(n, dtype=torch.float32),
        },
    )
    limits = []
    original_set_ylim = matplotlib.axes.Axes.set_ylim

    def recording_set_ylim(self, *args, **kwargs):
        result = original_set_ylim(self, *args, **kwargs)
        limits.append(self.get_ylim())
        return result

    monkeypatch.setattr(matplotlib.axes.Axes, "set_ylim", recording_set_ylim)
    out = tmp_path / "clipped.png"
    assert save_measurement_likelihood_diagnostics(trajectory, sample_idx=0, out_path=out) == str(out)
    assert out.is_file()
    assert limits
    # The raw startup value is 100000 per valid pixel; the display upper bound
    # should instead follow the stable trajectory and remain far below it.
    assert any(ylim[1] < 1.0e4 for ylim in limits)
    assert float(trajectory.value_data["mcmc_measurement_data_energy_2nll_mean"][0, 0]) == pytest.approx(1.0e6)
