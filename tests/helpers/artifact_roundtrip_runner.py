"""CPU sampler -> canonical persisted artifact -> real evaluation/trajectory consumers.

Not a Hydra/Slurm or posterior_sample_multi.py bootstrap test: this deliberately
reuses the production sampler and bundle writer with inexpensive numerical kernels.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from daps_raw_trajectory_runtime_runner import (
    _DeterministicMCMC, _Model, _Operator, _RuntimeSmokeDAPS,
)
from pipeline_end_to_end_runner import _LinearStrongLensingOperator
from utils.inference_bundle import (
    build_inference_bundle, discover_inference_bundles, load_inference_bundle,
    save_inference_bundle, validate_bundle_collection,
)
from utils.plot_metrics_traj import evaluate_runs_select_and_summarize
from utils.trajectory_diagnostics import save_chi2_trend


def _field(size: int, scale: float, spread: float, offset=0.0):
    coord = torch.linspace(-1, 1, size)
    yy, xx = torch.meshgrid(coord, coord, indexing="ij")
    return (scale * torch.exp(-((xx - offset) ** 2 + yy ** 2) / (2 * spread ** 2)))[None, None]


def run(root: Path, *, kind: str, record: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    size = 16
    source = _field(size, 0.8, 0.34, 0.10)
    kappa = 1.0 + _field(size, 1.6, 0.45)
    light = _field(size, 0.7, 0.38)
    sampler_operator = _Operator(1)
    y = sampler_operator.forward(source, kappa, light)
    schedule = {"name": "edm", "num_steps": 2, "sigma_max": 0.3,
                "sigma_min": 0.015, "timestep": "poly-7"}
    sampler = _RuntimeSmokeDAPS(
        annealing_scheduler_config=dict(schedule),
        diffusion_scheduler_config={"name": "edm", "num_steps": 2,
                                    "sigma_min": 0.01, "timestep": "poly-7",
                                    "terminal_projection": "none"},
        annealing_scheduler_source_config=dict(schedule),
        annealing_scheduler_convergence_config=dict(schedule),
        mcmc_sampler_config={"num_steps": 1, "lr": 1e-5, "lr_light": 1e-5,
                             "tau": 1.0, "tau_light": 1.0},
        prior_polish_config={"mode": "none"},
    )
    sampler.mcmc_sampler = _DeterministicMCMC()
    result = sampler.sample(
        {"source": _Model(), "coupled_lens": _Model(), "_lens_prior_mode": "coupled"},
        operator=sampler_operator, measurement=y,
        x_source=source, x_kappa=kappa, x_lens_light=light,
        mode="joint", record=record, verbose=False,
        skip_first_diffusion=True, lens_prior_mode="coupled",
    )
    assert set(result) >= {"source", "convergence", "lens_light"}
    assert (sampler.trajectory is not None) == record

    # Build the endpoint images from the actual sampler result, never from
    # a separately fabricated final state or an independently generated bundle.
    source_out = result["source"].detach()
    conv_out = result["convergence"].detach()
    light_out = result["lens_light"].detach()
    evaluator_operator = _LinearStrongLensingOperator(pixels=size, fov=1.5)
    y_out = evaluator_operator.forward_with_lens_light(source_out, conv_out, light_out)
    y_source = evaluator_operator.forward(source_out, conv_out)
    def run_dim(t):
        return t.unsqueeze(0)
    one = torch.ones((1, 1, 1, 1, 1))
    noise = torch.full_like(y_out, 0.05)
    config = {"task": {"operator": {"name": "strong_lensing_multi"}},
              "eval_fn_list": [], "num_runs": 1, "run_output": {"mode": "bundle_only"}}
    bundle = build_inference_bundle(
        config=config, block_tag="start000000_n000001", start_idx=0,
        num_images=1, num_runs=1, sampling_mode="DAPS", name=f"{kind}_smoke",
        inference_mode="joint", lens_prior_mode="coupled",
        gt_source=source, gt_convergence=kappa, gt_lens_light=light,
        gt_y=evaluator_operator.forward_with_lens_light(source, kappa, light),
        gt_y_source_only=evaluator_operator.forward(source, kappa),
        y_n=y_out + 0.01, sigma=noise,
        eval_mask=torch.ones_like(y_out, dtype=torch.bool),
        full_source_samples=run_dim(source_out),
        full_source_samples_eval=run_dim(source_out),
        full_convergence_samples=run_dim(conv_out),
        full_lens_light_samples=run_dim(light_out),
        full_lens_light_samples_eval=run_dim(light_out),
        full_y_samples=run_dim(y_out),
        full_y_source_only_samples=run_dim(y_source),
        source_amplitudes=one, lens_light_amplitudes=one,
        final_source_likelihood_source="latent",
        final_lens_light_likelihood_source="latent",
    )
    saved_path, metadata_path = save_inference_bundle(root, bundle=bundle)
    assert saved_path.is_file() and metadata_path.is_file()
    saved = [(p, load_inference_bundle(p)) for p in discover_inference_bundles(root)]
    info = validate_bundle_collection(saved, root=root)
    assert info["sample_count"] == 1
    consumed = saved[0][1]
    from utils.lensing_quantities import SCALAR_MEASUREMENT_VERSION
    assert consumed["meta"]["scalar_measurement_version"] == SCALAR_MEASUREMENT_VERSION
    assert torch.equal(consumed["samples"]["source"][0], source_out.cpu())
    assert torch.equal(consumed["samples"]["y"][0], y_out.cpu())
    assert torch.equal(consumed["identity"]["sample_ids"], torch.tensor([0]))

    # Consume only the persisted artifact, never the unsaved sampler return.
    s = consumed["samples"]
    g = consumed["gt"]
    if kind == "observation":
        from utils.observation_evaluation import save_observation_evaluation
        observation = save_observation_evaluation(
            root=root / "observation_evaluation",
            y_n=g["y_n"], sigma=g["sigma"], eval_mask=g["eval_mask"],
            full_y_samples=s["y"], full_y_source_only_samples=s["y_source_only"],
            full_source_samples=s["source"],
            full_convergence_samples=s["convergence"],
            full_lens_light_samples=s["lens_light"],
            full_source_amplitudes=consumed["amplitudes"]["amp_a"],
            full_lens_light_amplitudes=consumed["amplitudes"]["amp_b"],
            source_init_values=[1.0],
            source_pixel_scale=evaluator_operator.source_pixel_scale,
            convergence_pixel_scale=evaluator_operator.kappa_pixel_scale,
            lens_light_pixel_scale=evaluator_operator.lens_light_pixel_scale,
            source_fov=evaluator_operator.source_fov,
            convergence_fov=evaluator_operator.kappa_fov,
            lens_light_fov=evaluator_operator.lens_light_fov,
            measurement_fov=evaluator_operator.image_fov,
            panel_mode="joint", sampler_label="CPU smoke",
            top_k=1, canonical_state="daps_x0y",
            measurement_center_yx=((size - 1) / 2, (size - 1) / 2),
            measurement_shape_hw=(size, size), copy_notebook=False,
        )
        assert Path(observation["ranking_table"]).is_file()
        assert (root / "observation_evaluation" / "evaluation" / "evaluation_data.pt").is_file()
    else:
        evaluation = evaluate_runs_select_and_summarize(
            results={}, full_y_samples=s["y"], y_n=g["y_n"], sigma=g["sigma"],
            eval_mask=g["eval_mask"], out_dir=root / "evaluation",
            full_kappa_samples=s["convergence"], gt_kappa=g["convergence"],
            full_source_samples=s["source"], gt_source=g["source"],
            full_lens_light_samples=s["lens_light"], gt_lens_light=g["lens_light"],
            pixel_scale_source=evaluator_operator.source_pixel_scale,
            pixel_scale_kappa=evaluator_operator.kappa_pixel_scale,
            pixel_scale_lens_light=evaluator_operator.lens_light_pixel_scale,
            global_filter_mode="none", discard_gt_er_below_arcsec=0.0,
            discard_gt_hlr_below_arcsec=0.0, best_run_selection="chi2",
            profile_curve_stats="mean",
        )
        assert len(evaluation["best_run_idx"]) == 1
        assert (root / "evaluation" / "chi2_best_table.txt").is_file()

    if record:
        raw_dir = root / "trajectory" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        from posterior_sample_multi import _save_raw_trajectory
        _save_raw_trajectory(root, 0, sampler.trajectory.compile())
        raw = torch.load(raw_dir / "trajectory_run0000.pth", map_location="cpu", weights_only=False)
        raw.validate_time_alignment(["x0hat_source", "x0hat_kappa"], group_name="smoke")
        path = root / "trajectory" / "chi2.png"
        assert save_chi2_trend(raw, sample_idx=0, sampler_mode="daps", out_path=path) == str(path)
        assert path.is_file()
    else:
        assert not (root / "trajectory" / "raw").exists()
    (root / "complete.json").write_text(json.dumps({"kind": kind, "record": record}) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), kind=sys.argv[2], record=(sys.argv[3] == "true"))
