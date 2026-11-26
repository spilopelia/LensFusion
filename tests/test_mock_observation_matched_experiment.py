from pathlib import Path

from omegaconf import OmegaConf

from forward_operator import get_operator
from forward_operator.amplitude_config import parse_amplitudes
from utils.observation_evaluation import resolve_source_init_values_from_config


REPO_ROOT = Path(__file__).resolve().parents[1]
TASK_PATH = REPO_ROOT / "configs" / "task" / "strong_lensing_source_fov_trilatent.yaml"
EXPERIMENT_PATH = REPO_ROOT / "configs" / "experiment" / "mock_observation_matched_both.yaml"


def _merged_task():
    base = OmegaConf.load(TASK_PATH)
    experiment = OmegaConf.load(EXPERIMENT_PATH)
    return OmegaConf.merge(base, experiment.task), experiment


def test_mock_configuration_resolves_valid_amplitude_and_noise_contract():
    task, experiment = _merged_task()
    noise = experiment.mock_noise
    assert float(noise.background_sigma) > 0
    if noise.peak_sigma_mode == "uniform":
        assert 0 < float(noise.peak_sigma_min) <= float(noise.peak_sigma_max)
    assert float(noise.intensity_clip) > 0
    selection = experiment.mock_measurement_selection
    assert int(selection.minimum_lensed_source_components) >= 1
    assert float(selection.minimum_einstein_radius_arcsec) > 0

    parsed = parse_amplitudes(task.operator.amplitudes)
    assert parsed.source.bounds.minimum < parsed.source.bounds.maximum
    if parsed.source.init.mode == "lower_bound":
        assert parsed.source.init.value is None
    assert parsed.lens_light.init.mode == "mge"
    assert parsed.lens_light.mge.amplitude_reference_max_scale >= 1
    assert parsed.lens_light.mge.fit_radius_pixels > 0
    assert parsed.lens_light.bounds.measurement_upper_floor_factor > 0

    # Value derived from the configured source bound, never a frozen campaign
    # numerical value; the evaluator must handle a null lower-bound initializer.
    default_cfg = OmegaConf.load(REPO_ROOT / "configs/default.yaml")
    eval_args = OmegaConf.create({"task": task, "amplitude_init_sweeps": default_cfg.amplitude_init_sweeps})
    resolved = resolve_source_init_values_from_config(eval_args, 2)
    assert len(resolved) == 2
    if parsed.source.init.mode == "lower_bound":
        assert resolved == [float(parsed.source.bounds.minimum)] * 2


def test_mock_samplers_have_valid_positive_budgets_and_noise_schedules():
    task, experiment = _merged_task()
    assert int(experiment.sampler.annealing_scheduler_config.num_steps) >= 1
    assert int(experiment.sampler.pnpdm_annealing_scheduler_config.num_steps) >= 1
    assert int(task.pixel.mcmc_sampler_config.num_steps) >= 1
    assert int(task.pnpdm.mcmc_sampler_config.num_steps) >= 1
    for mcmc in (task.pixel.mcmc_sampler_config, task.pnpdm.mcmc_sampler_config):
        assert float(mcmc.lr) > 0
        assert float(mcmc.tau) > 0
    rho = experiment.sampler.pnpdm_annealing_scheduler_config
    assert 0 < float(rho.rho_min) <= float(rho.rho)


def test_mock_masks_use_existing_canonical_arc_and_valid_regularizer_dispatch():
    task, _ = _merged_task()
    op = task.operator
    assert float(op.source_fov) > 0
    assert bool(op.synthetic_lensed_source_masks.enabled)
    assert str(op.default_arc_mask_type).startswith("synthetic_lensed_source_")
    assert str(op.default_baseline_arc_mask_type).startswith("synthetic_lensed_source_")
    regs = [OmegaConf.to_container(item, resolve=True) for item in op.regularizers.image_plane]
    assert regs
    for reg in regs:
        assert reg["name"]
        assert float(reg["weight"]) >= 0
        if "stage_weight" in reg and isinstance(reg["stage_weight"], dict):
            for stage in ("daps", "pnpdm"):
                if stage in reg["stage_weight"]:
                    weight = reg["stage_weight"][stage]
                    if isinstance(weight, (int, float)):
                        assert float(weight) >= 0
    # Exact regularizer mask routing and geometry are covered by owner tests;
    # experiment tests should not duplicate every configured weight and radius.


def test_operator_level_non_nested_policy_reaches_both_mge_regularizers():
    task, _ = _merged_task()
    operator_cfg = OmegaConf.to_container(task.operator, resolve=True)
    operator_cfg["device"] = "cpu"

    strict = get_operator(**operator_cfg)
    strict_policies = [
        reg["func"].ellipse_mge_profile_non_nested_policy
        for reg in strict.regularizers["image_plane"]
        if reg["name"] == "lens_light_arc_clump_suppression"
    ]
    assert strict_policies == ["error", "error"]

    operator_cfg["lens_light_regularizer_mge_non_nested_policy"] = "single_outer"
    fallback = get_operator(**operator_cfg)
    fallback_policies = [
        reg["func"].ellipse_mge_profile_non_nested_policy
        for reg in fallback.regularizers["image_plane"]
        if reg["name"] == "lens_light_arc_clump_suppression"
    ]
    assert fallback_policies == ["single_outer", "single_outer"]
