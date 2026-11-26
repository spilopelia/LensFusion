"""Small synthetic end-to-end checks for data -> inference artifacts -> evaluation.

These tests deliberately do not run a diffusion sampler.  They load data through
production dataset classes, construct the measurement in the same tensor
convention as a run, create plausible final sampler outputs, and send those
outputs through the production evaluation, plotting, and trajectory contracts.
"""

from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cores.trajectory import Trajectory
from data import get_dataset
from utils.observation_evaluation import (
    resolve_source_init_values_from_config,
    save_observation_evaluation,
)
from utils.plot_metrics_traj import evaluate_runs_select_and_summarize
from utils.reconstruction_replay import (
    load_reconstruction_replay_realization,
    prepare_reconstruction_replay_batch,
    save_reconstruction_replay_realization,
)
from forward_operator.lensed_source_masks import (
    LensedSourceMaskConfig,
    load_lensed_source_mask_bundle,
)
from utils.synthetic_lensed_source_masks import (
    build_materialized_lensed_source_mask_bundle,
    persist_materialized_lensed_source_masks,
)
from utils.trajectory_contract import build_two_field_trajectory_view
from utils.trajectory_diagnostics import save_chi2_trend, save_final_radial_profile
from utils.utils import plot_chi2_ranked_grid, save_radial_profiles_all_runs


class _LinearStrongLensingOperator:
    """Shape-faithful CPU forward harness for pipeline integration tests."""

    def __init__(self, pixels=8, fov=0.7):
        self.device = torch.device("cpu")
        self.pixels = int(pixels)
        self.src_pixels = int(pixels)
        self.kappa_pixels = int(pixels)
        self.lens_light_pixels = int(pixels)
        self.image_fov = float(fov)
        self.source_fov = float(fov)
        self.kappa_fov = float(fov)
        self.lens_light_fov = float(fov)
        self.image_pixel_scale = self.image_fov / (pixels - 1)
        self.source_pixel_scale = self.source_fov / (pixels - 1)
        self.kappa_pixel_scale = self.kappa_fov / (pixels - 1)
        self.lens_light_pixel_scale = self.lens_light_fov / (pixels - 1)
        self.source_mask_pixel_radius = 1.0
        self.observation_center = None
        self.bands = ["i"]
        self.noise_type = None
        self.noise_err = None
        self.noise_err_is_variance = None
        self.gradient_mask = None
        self.synthetic_lensed_source_mask_config = LensedSourceMaskConfig.parse({
            "enabled": True,
            "threshold_mode": "relative",
            "relative_threshold": 0.03,
            "minimum_radius_pixels": 1.0,
            "dilation_pixels": 0,
            "ring_inner_percentile": 5.0,
            "ring_outer_percentile": 95.0,
            "ring_margin_pixels": 1.0,
            "ring_minimum_radius_pixels": 1.0,
            "baseline_arc_buffer_pixels": 0,
            "minimum_selected_pixels": 1,
            "insufficient_arc_policy": "error",
            "persist_bundle": True,
        })

    def required_lensed_source_mask_bundle(self):
        return True

    def validate_tensor_geometry(self, **kwargs):
        for name in ("source", "convergence", "lens_light", "image"):
            tensor = kwargs.get(name)
            if tensor is not None:
                assert tensor.shape[-2:] == (self.pixels, self.pixels)

    def forward(self, source, convergence, **kwargs):
        return source + 0.15 * convergence

    def forward_with_lens_light(self, source, convergence, lens_light, **kwargs):
        return source + 0.15 * convergence + lens_light

    def forward_measurement_components_with_amplitudes(
        self, source, convergence, lens_light, *, source_amplitude, lens_light_amplitude, **kwargs
    ):
        return {
            "source": source * source_amplitude,
            "source_pre_psf": source * source_amplitude,
            "lens_light": lens_light * lens_light_amplitude,
        }


def _write_map(path: Path, array) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(array, dtype=np.float32))


def _smooth_field(pixels: int, *, peak: float, width: float, offset=(0.0, 0.0)) -> np.ndarray:
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, pixels),
        np.linspace(-1.0, 1.0, pixels),
        indexing="ij",
    )
    rr2 = (xx - offset[0]) ** 2 + (yy - offset[1]) ** 2
    return (peak * np.exp(-rr2 / (2.0 * width**2))).astype(np.float32)


def _replay_dataset(tmp_path: Path, pixels=8):
    experiment = "obs_system_l11_freeze_start_center4_mcmc_o100"
    recon = (
        tmp_path
        / "mission"
        / experiment
        / "final"
        / "00000"
        / "run0000"
        / "pnpdm"
        / "recon"
    )
    source = _smooth_field(pixels, peak=0.3, width=0.35, offset=(0.15, 0.0))
    convergence = 0.7 + _smooth_field(pixels, peak=0.9, width=0.55)
    lens_light = _smooth_field(pixels, peak=0.4, width=0.30)
    _write_map(recon / "source_x0hat_final.npy", source)
    _write_map(recon / "conv_x0hat_final.npy", convergence)
    _write_map(recon / "lens_light_x0hat_final.npy", lens_light)

    image_path = tmp_path / "observation.npy"
    noise_path = tmp_path / "noise.npy"
    observation = source + 0.15 * convergence + lens_light
    fixed_variance = 0.0025
    signal_variance_coefficient = 0.0015
    observation_sigma = np.sqrt(
        fixed_variance + signal_variance_coefficient * np.clip(observation, 0.0, None)
    ).astype(np.float32)
    _write_map(image_path, observation)
    _write_map(noise_path, observation_sigma)

    dataset = get_dataset(
        name="reconstruction_replay",
        reference_root=str(tmp_path / "mission"),
        reference_origin="observation",
        reference_format="auto",
        reference_experiment_name=experiment,
        reference_run_id=0,
        reference_sampler_mode="pnpdm",
        reference_state="canonical",
        reference_sample_indices=None,
        reference_channel_axis="first",
        artifact_convention="amplitude_scaled_physical",
        bands=["i"],
        image_paths=str(image_path),
        noise_paths=str(noise_path),
        noise_kind="std",
        noise_mode="resample",
        replay_noise_model="empirical_signal_gaussian",
        noise_seed=17,
        noise_sigma_scale=0.3,
        center_yx=[pixels // 2, pixels // 2],
        load_lens_light="together",
    )
    return dataset


def _single_subhalo_config():
    return {
        "enabled": True,
        "reference_z_lens": 0.5,
        "reference_z_source": 1.5,
        "central_radius_pixels": 1.0,
        "allow_inside_central_radius": False,
        "min_separation_pixels": 2.0,
        "subhalos": [
            {
                "name": "subhalo_0",
                "position_offset_xy_arcsec": [0.25, 0.0],
                "mass": {
                    "profile": "pseudo_jaffe",
                    "aperture_mass_msun": 1.0e9,
                    "aperture_radius_kpc": 1.0,
                    "core_radius_kpc": 0.1,
                    "truncation_radius_kpc": 1.5,
                },
                "light": {
                    "target_image_snr": 5.0,
                    "effective_radius_kpc": 0.25,
                    "sersic_index": 1.0,
                    "axis_ratio": 0.7,
                    "angle_degrees": 30.0,
                },
            }
        ],
    }


def _pretend_inference_outputs(operator, source, convergence, lens_light):
    """Return two run outputs in the exact [R,B,C,H,W] evaluation convention."""
    source_runs = torch.stack((source * 0.98, source * 1.02), dim=0)
    kappa_runs = torch.stack((convergence * 0.99, convergence * 1.01), dim=0)
    light_runs = torch.stack((lens_light * 0.97, lens_light * 1.03), dim=0)
    r, b = source_runs.shape[:2]
    source_flat = source_runs.reshape(r * b, *source_runs.shape[2:])
    kappa_flat = kappa_runs.reshape(r * b, *kappa_runs.shape[2:])
    light_flat = light_runs.reshape(r * b, *light_runs.shape[2:])
    y_source_flat = operator.forward(source_flat, kappa_flat)
    y_flat = operator.forward_with_lens_light(source_flat, kappa_flat, light_flat)
    full_y = y_flat.view(r, b, *y_flat.shape[1:])
    full_y_source = y_source_flat.view(r, b, *y_source_flat.shape[1:])
    amplitudes = torch.ones((r, b, 1, 1, 1), dtype=source.dtype)
    return source_runs, kappa_runs, light_runs, full_y, full_y_source, amplitudes


def _compiled_daps_trajectory(source, convergence, measurement):
    trajectory = Trajectory()
    batch = source.shape[0]
    nvalid = torch.full((batch,), float(measurement[0].numel()))
    for step, scale in enumerate((0.90, 0.97, 1.00)):
        source_state = source * scale
        convergence_state = convergence * scale
        y_state = measurement * scale
        zero_source = torch.zeros_like(source)
        zero_kappa = torch.zeros_like(convergence)
        for key, tensor in (
            ("x0hat_source", source_state),
            ("x0y_source", source_state),
            ("xt_source", source_state),
            ("source_grad_f", zero_source),
            ("source_grad_l", zero_source),
            ("x0hat_kappa", convergence_state),
            ("x0y_kappa", convergence_state),
            ("xt_kappa", convergence_state),
            ("convergence_grad_f", zero_kappa),
            ("convergence_grad_l", zero_kappa),
            ("y_hat", y_state),
        ):
            trajectory.add_tensor(key, tensor)
        chi2 = torch.full((batch,), float((3 - step) * 10))
        trajectory.add_value("chi2_x0hat", chi2)
        trajectory.add_value("chi2_x0y", chi2 * 0.8)
        trajectory.add_value("nvalid_x0hat", nvalid)
        trajectory.add_value("nvalid_x0y", nvalid)
    return trajectory.compile()


def test_replay_substructure_flows_through_observation_evaluation_and_trajectory(tmp_path):
    operator = _LinearStrongLensingOperator()
    replay = prepare_reconstruction_replay_batch(
        dataset=_replay_dataset(tmp_path),
        operator=operator,
        start=0,
        count=1,
        seed=123,
        substructure_config=_single_subhalo_config(),
    )
    assert replay["substructure_result"] is not None
    assert replay["meta"]["noise_sigma_scale"] == 0.3
    assert replay["meta"]["replay_noise_model"] == "empirical_signal_gaussian"
    assert torch.isfinite(replay["sigma"]).all()
    assert torch.all(replay["sigma"] > 0)
    assert not torch.allclose(replay["sigma"], torch.full_like(replay["sigma"], replay["sigma"].mean()))
    assert replay["lensed_source_mask_bundle"] is not None
    assert replay["lensed_source_mask_bundle"].sample_ids == ("run000_sample000",)
    realization_dir = tmp_path / "replay_realization"
    save_reconstruction_replay_realization(realization_dir, replay)
    reloaded = load_reconstruction_replay_realization(realization_dir, operator=operator)
    assert torch.equal(
        reloaded["lensed_source_mask_bundle"].arc_pixels,
        replay["lensed_source_mask_bundle"].arc_pixels,
    )

    source_runs, kappa_runs, light_runs, full_y, full_y_source, amplitudes = (
        _pretend_inference_outputs(
            operator,
            replay["source"],
            replay["convergence"],
            replay["lens_light"],
        )
    )

    eval_root = tmp_path / "observation_evaluation"
    # Exercise the same legal lower_bound + null tombstone configuration that
    # observation experiments use after OmegaConf merge. This prevents the E2E
    # from bypassing config-to-evaluation resolution with hard-coded labels.
    from types import SimpleNamespace
    eval_args = SimpleNamespace(
        task=SimpleNamespace(
            operator=SimpleNamespace(
                amplitudes=SimpleNamespace(
                    source=SimpleNamespace(
                        init=SimpleNamespace(mode="lower_bound", value=None),
                        bounds=SimpleNamespace(mode="absolute", min=0.3, max=2.0),
                    )
                )
            )
        ),
        amplitude_init_sweeps=SimpleNamespace(
            source=SimpleNamespace(enabled=False, mode="cycle", values=[])
        ),
    )
    source_init_values = resolve_source_init_values_from_config(eval_args, 2)
    result = save_observation_evaluation(
        root=eval_root,
        y_n=replay["y_n"],
        sigma=replay["sigma"],
        eval_mask=replay["eval_mask"],
        full_y_samples=full_y,
        full_y_source_only_samples=full_y_source,
        full_source_samples=source_runs,
        full_convergence_samples=kappa_runs,
        full_lens_light_samples=light_runs,
        full_source_amplitudes=amplitudes,
        full_lens_light_amplitudes=amplitudes,
        source_init_values=source_init_values,
        source_pixel_scale=operator.source_pixel_scale,
        convergence_pixel_scale=operator.kappa_pixel_scale,
        lens_light_pixel_scale=operator.lens_light_pixel_scale,
        source_fov=operator.source_fov,
        convergence_fov=operator.kappa_fov,
        lens_light_fov=operator.lens_light_fov,
        measurement_fov=operator.image_fov,
        panel_mode="joint",
        sampler_label="Synthetic replay",
        top_k=2,
        canonical_state="both_pnpdm_x",
        measurement_center_yx=(3.5, 3.5),
        measurement_shape_hw=(8, 8),
        copy_notebook=False,
    )
    assert Path(result["ranking_table"]).is_file()
    cache = torch.load(eval_root / "evaluation" / "evaluation_data.pt", map_location="cpu")
    assert cache["source_init_values"] == [0.3, 0.3]
    assert (eval_root / "ranked_grid_top10.png").is_file()
    assert (eval_root / "evaluation" / "run0000" / "source_radial_profiles.png").is_file()

    trajectory = _compiled_daps_trajectory(
        replay["source"], replay["convergence"], replay["y"]
    )
    trajectory.validate_time_alignment(
        ["y_hat", "x0hat_source", "x0hat_kappa"], group_name="synthetic DAPS"
    )
    raw_path = tmp_path / "trajectory" / "raw" / "trajectory_run0000.pth"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trajectory, raw_path)
    loaded = torch.load(raw_path, weights_only=False)
    view = build_two_field_trajectory_view(
        loaded.tensor_data,
        sampler_mode="daps",
        inference_mode="joint",
        final_source=replay["source"],
        final_convergence=replay["convergence"],
        inv_source_transform=lambda value: value,
        inv_convergence_transform=lambda value: value,
    )
    assert view.y_hat.shape[:2] == (3, 1)
    assert view.source_x0y.shape == view.source_x0hat.shape

    chi2_path = tmp_path / "trajectory" / "chi2.png"
    assert save_chi2_trend(
        loaded, sample_idx=0, sampler_mode="daps", out_path=chi2_path
    ) == str(chi2_path)
    assert chi2_path.is_file()
    radial_path = tmp_path / "trajectory" / "final_kappa_profile.png"
    assert save_final_radial_profile(
        canonical=view.convergence_x0hat[-1, 0],
        gt=replay["convergence"][0],
        pixel_scale=operator.kappa_pixel_scale,
        out_path=radial_path,
        title="Synthetic replay convergence",
        canonical_label="reconstruction",
    ) == str(radial_path)
    assert radial_path.is_file()
    plt.close("all")


def _mock_dataset(tmp_path: Path, pixels=8, batch=2):
    path = tmp_path / "mock.h5"
    source = np.stack(
        [_smooth_field(pixels, peak=0.25 + 0.05 * i, width=0.30, offset=(0.2, 0.0)) for i in range(batch)]
    )
    kappa = np.stack(
        [0.65 + _smooth_field(pixels, peak=0.8, width=0.55, offset=(0.0, 0.0)) for _ in range(batch)]
    )
    lens_light = np.stack(
        [_smooth_field(pixels, peak=0.35, width=0.28, offset=(0.0, 0.0)) for _ in range(batch)]
    )
    with h5py.File(path, "w") as handle:
        handle.create_dataset("source", data=source)
        handle.create_dataset("kappa", data=kappa)
        handle.create_dataset("lens_light", data=lens_light)
    return get_dataset(
        name="hdf5_lens",
        root=str(path),
        load_lens_light="together",
        bands=["i"],
        in_memory=True,
    )


def test_mock_dataset_flows_through_selection_ranked_grid_and_radial_visualization(tmp_path):
    operator = _LinearStrongLensingOperator()
    dataset = _mock_dataset(tmp_path)
    try:
        source, convergence, lens_light, _, _ = dataset.get_block(0, 2)
    finally:
        dataset.close()
    source_physical = source * 0.8
    lens_light_physical = lens_light * 1.5
    source_only = operator.forward(source_physical, convergence)
    y_clean = operator.forward_with_lens_light(
        source_physical, convergence, lens_light_physical
    )
    sigma = torch.full_like(y_clean, 0.05)
    mask_bundle = build_materialized_lensed_source_mask_bundle(
        operator=operator,
        source_only_image=source_only,
        source_physical=source_physical,
        convergence_host=convergence,
        host_lens_light_physical=lens_light_physical,
        valid_pixel_mask=torch.ones_like(y_clean, dtype=torch.bool),
        noise_sigma=sigma,
        sample_ids=("mock_000000", "mock_000001"),
        host_center_yx=None,
    )
    mask_root = tmp_path / "mock_materialized_masks"
    persist_materialized_lensed_source_masks(mask_root, mask_bundle)
    reloaded_masks = load_lensed_source_mask_bundle(
        mask_root / "synthetic_lensed_source_masks"
    )
    assert torch.equal(reloaded_masks.arc_pixels, mask_bundle.arc_pixels)
    y_n = y_clean + 0.01

    source_runs, kappa_runs, light_runs, full_y, full_y_source, _ = (
        _pretend_inference_outputs(
            operator, source_physical, convergence, lens_light_physical
        )
    )
    out_dir = tmp_path / "mock_evaluation"
    summary = evaluate_runs_select_and_summarize(
        results={},
        full_y_samples=full_y,
        y_n=y_n,
        sigma=sigma,
        eval_mask=torch.ones_like(y_n),
        out_dir=out_dir,
        full_kappa_samples=kappa_runs,
        gt_kappa=convergence,
        full_source_samples=source_runs,
        gt_source=source_physical,
        full_lens_light_samples=light_runs,
        gt_lens_light=lens_light_physical,
        pixel_scale_source=operator.source_pixel_scale,
        pixel_scale_kappa=operator.kappa_pixel_scale,
        pixel_scale_lens_light=operator.lens_light_pixel_scale,
        global_filter_mode="none",
        discard_gt_er_below_arcsec=0.0,
        discard_gt_hlr_below_arcsec=0.0,
        best_run_selection="chi2",
        profile_curve_stats="mean",
    )
    assert len(summary["best_run_idx"]) == 2
    assert (out_dir / "chi2_best_table.txt").is_file()

    save_radial_profiles_all_runs(
        image_dir=out_dir / "samples",
        full_source_samples=source_runs,
        full_kappa_samples=kappa_runs,
        full_lens_light_samples=light_runs,
        gt_source=source_physical,
        gt_kappa=convergence,
        gt_lens_light=lens_light_physical,
        pixel_scale_source=operator.source_pixel_scale,
        pixel_scale_kappa=operator.kappa_pixel_scale,
        pixel_scale_lens_light=operator.lens_light_pixel_scale,
        file_tag="synthetic_mock",
        frac_curve_stat="median",
    )
    assert any((out_dir / "samples" / "00000").glob("*.png"))

    plot_chi2_ranked_grid(
        root=out_dir,
        source=source_physical,
        convergence=convergence,
        gt_lens_light=lens_light_physical,
        y_gt=y_clean,
        y_n=y_n,
        full_src_samples=source_runs,
        full_conv_samples=kappa_runs,
        full_lens_light_samples=light_runs,
        full_y_samples=full_y,
        full_y_source_only_samples=full_y_source,
        sigma=sigma,
        best_run_per_sample=np.asarray(summary["best_run_idx"], dtype=int),
        chi2_per_sample=np.asarray(summary["chi2_best"], dtype=float),
        chi2_per_valid_sample=np.asarray(summary["chi2_per_valid_best"], dtype=float),
        valid_pixel_count_per_sample=np.asarray(summary["nvalid_best"], dtype=float),
        n_samples=2,
        sampler_label="Synthetic mock",
        panel_mode="joint",
        out_name="synthetic_mock_ranked_grid.png",
        rank_mode="top",
        rank_by="abs_chi2_minus_nu",
        fov_source_arcsec=operator.source_fov,
        fov_conv_arcsec=operator.kappa_fov,
        fov_light_arcsec=operator.lens_light_fov,
        fov_meas_arcsec=operator.image_fov,
        show_psnr=False,
    )
    assert (out_dir / "synthetic_mock_ranked_grid.png").is_file()
    plt.close("all")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("replay", "mock"))
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "replay":
        test_replay_substructure_flows_through_observation_evaluation_and_trajectory(
            args.output_dir
        )
    else:
        test_mock_dataset_flows_through_selection_ranked_grid_and_radial_visualization(
            args.output_dir
        )
    (args.output_dir / f"{args.mode}_e2e_complete.txt").write_text("ok\n")


if __name__ == "__main__":
    main()
