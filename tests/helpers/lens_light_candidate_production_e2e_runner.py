"""Production-path CPU smoke for the maintained lens-light candidate series.

This runner intentionally keeps production orchestration and regularizer dispatch:
real StrongLensingMulti operator, real DAPS/PnPDM samplers, real production MCMC,
two-anchor MGE preparation, temporal regularizer history, raw trajectory capture,
and DAPS -> PnPDM stage transition.  Only the expensive diffusion denoisers are
replaced by identity maps and the numeric grid/iteration sizes are reduced so the
smoke can run on CPU in CI.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import yaml

from forward_operator.operators import get_operator
from forward_operator.lensed_source_masks import (
    LensedSourceMaskBuilder,
    LensedSourceMaskReference,
)
from posterior_sample_multi import sample_in_batch
from sampler import StrongLensingDAPS, StrongLensingPnPDM
from utils.pixel_validity import attach_measurement_context


REPO_ROOT = Path(__file__).resolve().parents[2]


class _IdentityDAPS(StrongLensingDAPS):
    @torch.no_grad()
    def _pf_ode(self, model, x, sigma_max, *, which="source"):
        return x.clone()


class _IdentityEDM:
    def __call__(self, value, sigma):
        return value


class _IdentityPnPDM(StrongLensingPnPDM):
    def _get_edm(self, var_name, model):
        return _IdentityEDM()

    @classmethod
    def _build_edm_from_config(cls, cfg, model, device):
        return _IdentityEDM()


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))


def _adapted_operator(output_dir: Path, candidate_name="median_handoff"):
    base_path = REPO_ROOT / "configs" / "task" / "strong_lensing_absorbed_both.yaml"
    candidate_path = (
        REPO_ROOT
        / "configs"
        / "experiment"
        / "lens_light_regularizer_candidates"
        / "observation"
        / "slacs1627"
        / f"{candidate_name}.yaml"
    )
    base = yaml.safe_load(base_path.read_text())["operator"]
    regs = copy.deepcopy(
        yaml.safe_load(candidate_path.read_text())["task"]["operator"]["regularizers"]
    )

    measurement_pixels = 33
    model_pixels = 32
    center = 16
    yy, xx = np.mgrid[:measurement_pixels, :measurement_pixels]
    radius = np.sqrt((yy - center) ** 2 + (xx - center) ** 2)
    arc = ((radius >= 6) & (radius <= 10)).astype(np.float32)
    arc_path = output_dir / "arc.npy"
    np.save(arc_path, arc)

    # Keep the actual candidate regularizer set and temporal semantics, but scale
    # radii/weights to the tiny synthetic geometry so the smoke is numerically
    # stable and fast.  The production config remains untouched.
    for reg in regs["image_plane"]:
        reg["weight"] = min(float(reg.get("weight", 1.0)), 1.0)
        for key in list(reg):
            if key.endswith("_path") and reg[key] is not None:
                reg[key] = str(arc_path)
        for key in ("center_x", "arc_mask_exclude_center_x", "baseline_center_x"):
            if key in reg:
                reg[key] = center
        for key in ("center_y", "arc_mask_exclude_center_y", "baseline_center_y"):
            if key in reg:
                reg[key] = center
        for key in (
            "arc_mask_exclude_outer_radius_pixels",
            "baseline_arc_mask_inner_radius_pixels",
            "baseline_fit_min_radius_pixels",
            "diagnostic_central_exclusion_radius_pixels",
        ):
            if key in reg:
                reg[key] = 4
        if "arc_mask_inner_radius_pixels" in reg:
            reg["arc_mask_inner_radius_pixels"] = 4
        if "arc_mask_outer_radius_pixels" in reg:
            reg["arc_mask_outer_radius_pixels"] = 12
        if "radial_bins" in reg:
            reg["radial_bins"] = 12
        if reg.get("radial_geometry") == "elliptical_mge_profile":
            reg["ellipse_mge_profile_inner_radius_pixels"] = 4.0
            reg["ellipse_mge_profile_num_gaussians"] = 4
            reg["ellipse_mge_profile_sigma_min_pixels"] = 1.0
            reg["ellipse_mge_profile_sigma_max_pixels"] = None
            reg["ellipse_mge_profile_center_half_width_pixels"] = 0.5
            reg["ellipse_mge_profile_axis_ratio_min"] = 0.2
            reg["ellipse_mge_profile_cache"] = False
            reg["ellipse_print_moments"] = False
            reg["ellipse_save_diagnostic"] = False
            reg["mask_save_diagnostic"] = False
        if reg.get("radial_reference_mode") in {
            "rolling_median",
            "rolling_trimmed_mean",
            "rolling_profile_trimmed_mean",
            "asymmetric_rolling_median",
        }:
            reg["history_window"] = 2

    base.update(
        {
            "device": "cpu",
            "pixels": measurement_pixels,
            "src_pixels": model_pixels,
            "kappa_pixels": model_pixels,
            "lens_light_pixels": model_pixels,
            "image_fov": 3.2,
            "source_fov": 3.2,
            "kappa_fov": 3.2,
            "lens_light_fov": 3.2,
            "geometry_mode": "native_lens_measurement_grid",
            "render_grid_mode": "measurement",
            "psf_cutout_size": 5,
            "regularizers": regs,
            "observation_center": {"mode": "given_pixel", "x": center, "y": center},
        }
    )
    base["latent_mappings"]["source"] = {
        "domain": "zero_centered_unit",
        "compression_func": None,
        "compression_factor": 1.0,
        "clip_min": 0.0,
        "clip_max": 1.0,
    }
    base["latent_mappings"]["convergence"] = {
        "domain": "identity",
        "compression_func": None,
        "compression_factor": 1.0,
        "clip_min": 0.0,
        "clip_max": None,
    }
    base["latent_mappings"]["lens_light"] = {
        "domain": "zero_centered_unit",
        "compression_func": None,
        "compression_factor": 1.0,
        "clip_min": 0.0,
        "clip_max": 1.0,
    }
    # Scalar MGE amplitude initialization is independently exercised by the real
    # cluster smoke.  Absorbed amplitudes keep this CPU E2E self-contained while
    # retaining the same lens-light morphology regularizers and MGE geometry.
    for name in ("source", "lens_light"):
        base["amplitudes"][name].update(
            {
                "mode": "absorbed",
                "init": {"mode": "constant", "value": 1.0},
                "fixed": True,
                "fit_mask": {"mode": "full", "arc_mask": None},
            }
        )
        for key in ("bounds", "stage_policy", "mge"):
            base["amplitudes"][name].pop(key, None)
    return get_operator(**base)



def _adapted_mock_operator():
    """Tiny operator using the retained mock baseline candidate mask semantics."""
    base_path = REPO_ROOT / "configs" / "task" / "strong_lensing_source_fov_trilatent.yaml"
    candidate_path = (
        REPO_ROOT
        / "configs"
        / "experiment"
        / "lens_light_regularizer_candidates"
        / "mock"
        / "old_baseline.yaml"
    )
    base = copy.deepcopy(yaml.safe_load(base_path.read_text())["operator"])
    regs = copy.deepcopy(
        yaml.safe_load(candidate_path.read_text())["task"]["operator"]["regularizers"]
    )

    pixels = 24
    for reg in regs["image_plane"]:
        reg["weight"] = min(float(reg.get("weight", 1.0)), 1.0)
        if "radial_bins" in reg:
            reg["radial_bins"] = 20
        if reg.get("radial_geometry") == "elliptical_mge_profile":
            reg["ellipse_mge_profile_inner_radius_pixels"] = 8.0
            reg["ellipse_mge_profile_num_gaussians"] = 4
            reg["ellipse_mge_profile_sigma_min_pixels"] = 1.0
            reg["ellipse_mge_profile_sigma_max_pixels"] = None
            reg["ellipse_mge_profile_center_half_width_pixels"] = 0.5
            reg["ellipse_mge_profile_axis_ratio_min"] = 0.2
            reg["ellipse_mge_profile_cache"] = False
            reg["ellipse_print_moments"] = False
            reg["ellipse_save_diagnostic"] = False
            reg["mask_save_diagnostic"] = False

    base.update(
        {
            "device": "cpu",
            "pixels": pixels,
            "src_pixels": pixels,
            "kappa_pixels": pixels,
            "lens_light_pixels": pixels,
            "image_fov": 4.0,
            "source_fov": 4.0,
            "kappa_fov": 4.0,
            "lens_light_fov": 4.0,
            "geometry_mode": "single_plane",
            "render_grid_mode": "measurement",
            "psf_cutout_size": 5,
            "regularizers": regs,
        }
    )
    base["synthetic_lensed_source_masks"].update(
        {
            "minimum_radius_pixels": 4.0,
            "ring_minimum_radius_pixels": 4.0,
            "baseline_arc_buffer_pixels": 1,
            "dilation_pixels": 0,
        }
    )
    for reg in regs["image_plane"]:
        for key in (
            "baseline_fit_min_radius_pixels",
            "diagnostic_central_exclusion_radius_pixels",
        ):
            if key in reg:
                reg[key] = 4
        if "ellipse_mge_profile_inner_radius_pixels" in reg:
            reg["ellipse_mge_profile_inner_radius_pixels"] = 4.0
            reg["ellipse_mge_profile_num_gaussians"] = 3
        if "radial_bins" in reg:
            reg["radial_bins"] = 10

    for name in ("source", "lens_light"):
        base["amplitudes"][name].update(
            {
                "mode": "absorbed",
                "init": {"mode": "constant", "value": 1.0},
                "fixed": True,
                "fit_mask": {"mode": "full", "arc_mask": None},
            }
        )
        for key in ("bounds", "stage_policy", "mge"):
            base["amplitudes"][name].pop(key, None)
    return get_operator(**base)


def _mock_inner_annulus_bundle(operator, measurement):
    """Build the real synthetic-mask bundle for an inner-annulus stress case."""
    pixels = int(operator.pixels)
    center = torch.tensor([[11.5, 11.5]], dtype=torch.float32)
    yy, xx = torch.meshgrid(
        torch.arange(pixels, dtype=torch.float32),
        torch.arange(pixels, dtype=torch.float32),
        indexing="ij",
    )
    radius = torch.sqrt((yy - center[0, 0]) ** 2 + (xx - center[0, 1]) ** 2)
    source_only = torch.zeros((1, 1, pixels, pixels), dtype=torch.float32)
    # Dense first allowed annulus: this is the production geometry that exposed
    # the old baseline r>=minimum_radius coupling.
    source_only[0, 0][(radius >= 4.0) & (radius <= 7.0)] = 1.0
    host_light = torch.exp(-0.5 * (radius / 4.0) ** 2)[None, None]
    valid = torch.ones_like(source_only, dtype=torch.bool)
    reference = LensedSourceMaskReference(
        source_only_image=source_only,
        noise_sigma=torch.full_like(source_only, 0.05),
        valid_pixel_mask=valid,
        host_center_yx=center,
        host_einstein_radius_pixels=torch.tensor([6.0]),
        sample_ids=("mock_inner_annulus",),
        host_lens_light_image=host_light,
    )
    bundle = LensedSourceMaskBuilder().build(
        reference,
        operator.synthetic_lensed_source_mask_config,
    )
    core = radius < float(operator.synthetic_lensed_source_mask_config.minimum_radius_pixels)
    assert not bool(bundle.arc_pixels[0, 0][core].any())
    assert bool(bundle.baseline_support[0, 0][core].any())
    return bundle


def _run_mock_synthetic_mask_e2e(output_dir: Path):
    operator = _adapted_mock_operator()
    pixels = int(operator.pixels)
    yy, xx = torch.meshgrid(
        torch.arange(pixels, dtype=torch.float32),
        torch.arange(pixels, dtype=torch.float32),
        indexing="ij",
    )
    rr = (yy - (pixels - 1) / 2) ** 2 + (xx - (pixels - 1) / 2) ** 2
    source = (torch.exp(-rr / 18) * 0.2)[None, None]
    kappa = (torch.exp(-rr / 100) * 0.25)[None, None]
    lens_light = (torch.exp(-rr / 45) * 0.35)[None, None]
    measurement = operator.forward(source, kappa, lens_light, update_ab=False)
    sigma = torch.full_like(measurement, 0.05)
    attach_measurement_context(
        operator,
        noise_err=sigma,
        noise_err_is_variance=False,
        valid_pixel_mask=torch.ones_like(measurement, dtype=torch.bool),
    )
    bundle = _mock_inner_annulus_bundle(operator, measurement)
    model = {
        "source": _TinyModel(),
        "coupled_lens": _TinyModel(),
        "_lens_prior_mode": "coupled",
    }
    gt = (source, kappa, measurement, lens_light, sigma)
    out = sample_in_batch(
        _daps_sampler(),
        "daps",
        model,
        {"source": source, "convergence": kappa, "lens_light": lens_light},
        operator,
        measurement,
        None,
        False,
        True,
        1,
        gt,
        _mock_args(),
        output_dir / "mock_synthetic_mask",
        0,
        lambda x: x,
        lambda x: x,
        None,
        True,
        return_raw=True,
        observation_mode=False,
        inv_lens_light_transform=lambda x: x,
        inference_mode="joint",
        lensed_source_mask_bundle=bundle,
        gt_source_pixel_scale=float(operator.source_pixel_scale),
        gt_kappa_center_yx=bundle.center_yx,
    )
    assert out[3] is not None


def _fields():
    n = 32
    yy, xx = torch.meshgrid(
        torch.arange(n, dtype=torch.float32),
        torch.arange(n, dtype=torch.float32),
        indexing="ij",
    )
    rr = (yy - (n - 1) / 2) ** 2 + (xx - (n - 1) / 2) ** 2
    source = (torch.exp(-rr / 10) * 0.2)[None, None]
    kappa = (torch.exp(-rr / 80) * 0.3)[None, None]
    lens_light = (torch.exp(-rr / 30) * 0.4)[None, None]
    return source, kappa, lens_light


def _args():
    return SimpleNamespace(
        start_idx=0,
        trajectory=SimpleNamespace(record=True, save_raw=True, save_video=False, video_allband_only=True),
        artifacts=SimpleNamespace(sample_previews=False, per_sample_final=True),
        er_thresh=0.5,
        er_guard_steps=-1,
        extra_diffusion_steps=0,
        extra_diffusion_sigma=0.05,
        extra_add_noise=False,
        prior=SimpleNamespace(mode="coupled"),
        task=SimpleNamespace(operator=SimpleNamespace(bands=["i"], video_bands=None)),
        runtime_profiling=SimpleNamespace(
            enabled=True,
            detail_sample_every=1,
            regularizer_breakdown=True,
        ),
    )


def _mock_args():
    args = _args()
    args.trajectory.save_raw = False
    return args


def _daps_sampler(num_steps=2):
    schedule = {
        "name": "edm",
        "num_steps": int(num_steps),
        "sigma_max": 0.3,
        "sigma_min": 0.015,
        "timestep": "poly-7",
    }
    diffusion = {
        "name": "edm",
        "num_steps": 2,
        "sigma_min": 0.01,
        "timestep": "poly-7",
        "terminal_projection": "none",
    }
    return _IdentityDAPS(
        annealing_scheduler_config=dict(schedule),
        diffusion_scheduler_config=dict(diffusion),
        annealing_scheduler_source_config=dict(schedule),
        annealing_scheduler_convergence_config=dict(schedule),
        mcmc_sampler_config={
            "num_steps": 1,
            "lr": 1e-6,
            "lr_light": 1e-6,
            "tau": 1.0,
            "tau_source_start": 1.0,
            "tau_source_final": 1.0,
            "tau_conv_start": 1.0,
            "tau_conv_final": 1.0,
            "tau_light_start": 1.0,
            "tau_light_final": 1.0,
            "mc_algo": "langevin",
            "langevin_noise_mode": "deterministic",
            "include_xt_term": False,
            "include_prior_term": False,
            "update_mode": "jacobi",
            "individual_regularizer_gradient_diagnostics": {
                "enabled": True,
                "inner_step_sampling": "five_point",
            },
        },
        prior_polish_config={"mode": "none"},
    )


def _pnpdm_sampler():
    schedule = SimpleNamespace(
        num_steps=1,
        rho_type="constant",
        rho=0.3,
        rho_decay_rate=1.0,
        rho_min=0.03,
    )
    return _IdentityPnPDM(
        pnpdm_annealing_scheduler_config=schedule,
        pnpdm_diffusion_scheduler_config={},
        pnpdm_update_config={
            "lens_light_freeze_mode": "none",
            "lens_light_freeze_snapshot": "prior_x",
            "lens_light_freeze_center_update_mode": "none",
        },
        mcmc_sampler_config={
            "num_steps": 1,
            "lr": 1e-6,
            "lr_source": 1e-6,
            "lr_conv": 1e-6,
            "lr_light": 1e-6,
            "tau": 1.0,
            "tau_source": 1.0,
            "tau_conv": 1.0,
            "tau_light": 1.0,
            "tau_source_start": 1.0,
            "tau_source_final": 1.0,
            "tau_conv_start": 1.0,
            "tau_conv_final": 1.0,
            "tau_light_start": 1.0,
            "tau_light_final": 1.0,
            "langevin_noise_mode": "deterministic",
            "update_mode": "jacobi",
            "individual_regularizer_gradient_diagnostics": {
                "enabled": True,
                "inner_step_sampling": "five_point",
            },
        },
    )


def run(output_dir: Path, *, candidate_name="median_handoff", daps_num_steps=2) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    operator = _adapted_operator(output_dir, candidate_name=candidate_name)
    source, kappa, lens_light = _fields()
    measurement = operator.forward(source, kappa, lens_light, update_ab=False)
    sigma = torch.full_like(measurement, 0.05)
    attach_measurement_context(
        operator,
        noise_err=sigma,
        noise_err_is_variance=False,
        valid_pixel_mask=torch.ones_like(measurement, dtype=torch.bool),
    )
    measurement = operator.forward(source, kappa, lens_light, update_ab=False)
    model = {
        "source": _TinyModel(),
        "coupled_lens": _TinyModel(),
        "_lens_prior_mode": "coupled",
    }
    args = _args()
    gt = (source, kappa, measurement, lens_light, sigma)

    daps_out = sample_in_batch(
        _daps_sampler(daps_num_steps),
        "daps",
        model,
        {"source": source, "convergence": kappa, "lens_light": lens_light},
        operator,
        measurement,
        None,
        False,
        True,
        1,
        gt,
        args,
        output_dir / "daps",
        0,
        lambda x: x,
        lambda x: x,
        None,
        True,
        return_raw=True,
        observation_mode=True,
        inv_lens_light_transform=lambda x: x,
        inference_mode="joint",
        observation_center_yx=(16.0, 16.0),
        observation_shape_hw=(33, 33),
    )
    _, _, _, daps_traj, raw_source, raw_kappa, raw_light, _, _ = daps_out
    assert daps_traj is not None
    assert bool(daps_traj.static_data)
    regularizer_catalog = daps_traj.static_data.get("regularizer_catalog")
    assert isinstance(regularizer_catalog, dict) and regularizer_catalog
    hole_regs = [
        reg for reg in operator.regularizers.get("image_plane", [])
        if str(reg.get("diagnostic_id", "")) == "hole_arc"
    ]
    assert len(hole_regs) == 2
    assert len({str(reg.get("diag_key")) for reg in hole_regs}) == 2
    assert {regularizer_catalog[str(reg["diag_key"])]["display_label"] for reg in hole_regs} == {"Lens-light hole"}
    sparse_grad_keys = [
        key
        for key in daps_traj.value_data
        if str(key).startswith("mcmc_grad_") and "__" in str(key)
    ]
    assert sparse_grad_keys, "production DAPS trajectory is missing sparse per-regularizer gradient diagnostics"
    daps_runtime_path = output_dir / "daps" / "diagnostics" / "runtime" / "run0000" / "daps.json"
    daps_runtime = json.loads(daps_runtime_path.read_text())
    assert daps_runtime["sections"]["regularizer_preparation"]["calls"] > 0
    assert daps_runtime["sections"]["mcmc_total"]["calls"] > 0
    assert daps_runtime["sections"]["mcmc/operator_gradient"]["calls"] > 0
    assert daps_runtime["sections"]["operator/loss_forward"]["calls"] > 0
    assert daps_runtime["sections"]["operator/data_vjp"]["calls"] > 0
    assert daps_runtime["sections"]["operator/regularizer_shared_vjp"]["calls"] > 0
    assert any(
        key.startswith("regularizer_forward/")
        for key in daps_runtime["sections"]
    )
    sparse_vjp_sections = {
        key: value
        for key, value in daps_runtime["sections"].items()
        if key.startswith("operator/sparse_individual_vjp/")
    }
    assert sparse_vjp_sections
    assert all(section["timed_calls"] == section["calls"] for section in sparse_vjp_sections.values())
    daps_runtime_txt = output_dir / "daps" / "diagnostics" / "runtime" / "run0000" / "daps.txt"
    assert daps_runtime_txt.exists()
    assert "ISOLATED REGULARIZER BACKWARD / VJP PROBES" in daps_runtime_txt.read_text()
    daps_regdiag = output_dir / "daps" / "trajectory" / "daps_00000" / "run0000_mcmc_diagnostics.png"
    assert daps_regdiag.exists()
    assert not (
        output_dir
        / "daps"
        / "diagnostics"
        / "regularizers"
        / "all_regularizers"
        / "sample00000"
        / "run0000"
        / "daps"
        / "mcmc_diagnostics.png"
    ).exists()
    history = list(getattr(operator, "_regularizer_outer_history", []))
    assert len(history) == 2
    assert all(str(item.get("stage", "daps")).lower() == "daps" for item in history)
    temporal_holes = [
        reg.get("func")
        for reg in operator.regularizers.get("image_plane", [])
        if str(reg.get("diagnostic_id", "")) == "hole_arc"
        and float((reg.get("stage_weight") or {}).get("daps", {}).get("weight", 0.0)) > 0.0
    ]
    assert len(temporal_holes) == 1
    temporal_hole = temporal_holes[0]
    expected_reference_mode = (
        "asymmetric_rolling_median"
        if candidate_name.startswith("asymmetric_median_")
        else "rolling_median"
    )
    assert getattr(temporal_hole, "radial_reference_mode", None) == expected_reference_mode
    assert getattr(temporal_hole, "_temporal_reference_cache_key", None) is not None
    assert isinstance(getattr(temporal_hole, "_temporal_reference_cache", None), dict)
    assert float(temporal_hole.last_diagnostics["history_frames_used"].item()) >= 1.0
    assert float(temporal_hole.last_diagnostics["reference_available"].item()) == 1.0
    if expected_reference_mode == "asymmetric_rolling_median":
        assert getattr(temporal_hole, "_asymmetric_reference_state", None) is not None
        assert int(getattr(temporal_hole, "_asymmetric_reference_outer_iter", -1)) == daps_num_steps - 1
        assert float(temporal_hole.last_diagnostics["asymmetric_reference_initialized"].item()) == 1.0
        assert abs(float(temporal_hole.last_diagnostics["asymmetric_downward_update_rate"].item()) - 0.05) < 1.0e-6
    pnpdm_out = sample_in_batch(
        _pnpdm_sampler(),
        "pnpdm",
        model,
        {"source": raw_source, "convergence": raw_kappa, "lens_light": raw_light},
        operator,
        measurement,
        None,
        False,
        True,
        1,
        gt,
        args,
        output_dir / "pnpdm",
        0,
        lambda x: x,
        lambda x: x,
        None,
        False,
        return_raw=False,
        observation_mode=True,
        inv_lens_light_transform=lambda x: x,
        inference_mode="joint",
        observation_center_yx=(16.0, 16.0),
        observation_shape_hw=(33, 33),
    )
    assert pnpdm_out[3] is not None
    pnp_sparse_grad_keys = [
        key
        for key in pnpdm_out[3].value_data
        if str(key).startswith("mcmc_grad_") and "__" in str(key)
    ]
    assert pnp_sparse_grad_keys, "production PnP trajectory is missing sparse per-regularizer gradient diagnostics"
    pnp_runtime_path = output_dir / "pnpdm" / "diagnostics" / "runtime" / "run0000" / "pnpdm.json"
    pnp_runtime = json.loads(pnp_runtime_path.read_text())
    assert pnp_runtime["sections"]["mcmc_total"]["calls"] > 0
    assert pnp_runtime["sections"]["mcmc/operator_gradient"]["calls"] > 0
    assert pnp_runtime["sections"]["prior_denoise"]["calls"] > 0
    pnp_regdiag = output_dir / "pnpdm" / "trajectory" / "pnpdm_00000" / "run0000_mcmc_diagnostics.png"
    assert pnp_regdiag.exists()
    (output_dir / "lens_light_candidate_production_e2e_complete.txt").write_text("ok\n")


if __name__ == "__main__":
    if len(sys.argv) not in {2, 3}:
        raise SystemExit(
            "usage: lens_light_candidate_production_e2e_runner.py OUTPUT_DIR [observation|asymmetric|mock]"
        )
    output = Path(sys.argv[1]).resolve()
    scenario = "observation" if len(sys.argv) == 2 else str(sys.argv[2]).strip().lower()
    if scenario == "observation":
        run(output)
    elif scenario == "asymmetric":
        run(
            output,
            candidate_name="asymmetric_median_eta0p05",
            daps_num_steps=4,
        )
    elif scenario == "mock":
        output.mkdir(parents=True, exist_ok=True)
        _run_mock_synthetic_mask_e2e(output)
        (output / "mock_lens_light_candidate_production_e2e_complete.txt").write_text("ok\n")
    else:
        raise SystemExit(f"unknown E2E scenario: {scenario!r}")
