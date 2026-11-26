import json
import logging
from pathlib import Path
import shutil

import hydra
import numpy as np
import setproctitle
import torch
import wandb
import yaml
import matplotlib.pyplot as plt
from omegaconf import ListConfig, OmegaConf
from hydra.utils import to_absolute_path


from data import get_dataset
from eval import Evaluator, get_eval_fn
from forward_operator import get_operator
from forward_operator import build_inv_latent_transforms_from_operator_config
from forward_operator.lens_light_mge import AMPLITUDE_MGE_CACHE_SCHEMA
from forward_operator.lens_light_regularizer_mge import PROFILE_CACHE_SCHEMA
from utils.mge_cache_index import load_mge_cache_index
from forward_operator.external_lens_light import (
    external_lens_light_source,
    materialize_external_lens_light,
    materialize_external_lens_light_from_mock_gt,
    persist_external_lens_light_reference,
)
from forward_operator.lens_light_reference import (
    copy_reference_diagnostics_to_run,
    materialize_fitted_lens_light_reference,
    materialize_persisted_lens_light_reference,
    resolve_lens_light_reference_config,
)
from forward_operator.external_source_light import (
    external_source_light_source,
    materialize_external_source_light,
    materialize_external_source_light_from_mock_gt,
    persist_external_source_light_reference,
)
from sampler import Trajectory, get_sampler
from utils.observation_likelihood import configure_observation_likelihood
from utils.observation_geometry import (
    apply_resolved_observation_geometry,
    observation_geometry_mode,
    resolved_observation_geometry_payload,
)
from utils.plot_metrics_traj import (
    _plot_amp_trend_for_sample,
    _plot_er_trend_for_sample,
    _plot_hlr_trend_for_sample,
    _plot_metrics_for_sample,
    _plot_per_regularizer_mcmc_diagnostics_for_sample,
    _plot_physical_range_trend_for_sample,
    evaluate_runs_select_and_summarize,
)
from utils.print_metrics import save_metric, save_staged_metric_table
from utils.mock_operator import build_mock_operator_from_task_config
from utils.mock_observation_curation import load_registry as load_observation_curation, apply_reviewed_centres
from forward_operator.amplitude_utils import measurement_peak_mask
from utils.mge_precompute import MGE_FIT_INPUTS_SCHEMA, atomic_torch_save
from utils.mock_prepared_inputs import load_prepared_mock_chunk
from utils.mock_measurement_selection import (
    resolve_mock_measurement_selection_config,
    select_mock_measurement_block,
    selection_records_to_extra_gt,
    save_mock_measurement_selection_manifest,
)
from utils.mock_noise import (
    attach_mock_variance_map,
    mock_noise_parameters_to_extra_gt,
    realize_mock_measurement,
    resolve_mock_noise_config,
    sample_mock_noise_parameters,
)
from utils.reconstruction_replay import (
    prepare_reconstruction_replay_batch,
    save_reconstruction_replay_realization,
)
from utils.mock_substructure import prepare_mock_substructure_fields
from utils.mock_light_center import (
    resolve_mock_light_center_config,
    resolve_mock_light_centers,
)
from utils.mock_curation import (
    attach_resolved_centers,
    expand_mock_curation_for_execution,
    load_mock_curation_registry,
    resolve_mock_curation_rows,
)
from utils.synthetic_lensed_source_masks import (
    build_materialized_lensed_source_mask_bundle,
    persist_materialized_lensed_source_masks,
    save_lensed_source_mask_diagnostics,
    validate_synthetic_lensed_source_mask_runtime_contract,
)
from utils.gt_substructure_diagnostic import save_gt_substructure_diagnostic
from utils.replay_noise_diagnostic import save_replay_noise_diagnostic
from utils.trajectory_contract import build_strong_lensing_trajectory_view
from utils.video_pipeline import load_optional_font, render_videos_for_sample, select_video_display_context
from utils.postprocess_guard import run_nonfatal_postprocess
from utils.regularizer_diagnostics import render_central_exclusion_trajectory_diagnostic
from utils.runtime_profiler import RuntimeProfiler, configure_observation_mge_profiling
from utils.runtime_diagnostics import resolve_runtime_diagnostic_selection
from utils.reproducibility import (
    configure_runtime_reproducibility,
    derive_auxiliary_seed,
    derive_inference_run_seed,
    derive_inference_stage_seed,
    resolve_inference_randomness_policy,
    resolve_mock_randomness_base_seed,
    resolve_mock_randomness_policy,
    seed_all,
)
from utils.run_execution import (
    concatenate_run_starts,
    finalize_parallel_process_group,
    initialize_parallel_process_group,
    merge_parallel_run_shards,
    merge_parallel_worker_artifacts,
    parallel_barrier,
    repeat_batch_tensor,
    repeat_nested_batch,
    repeated_operator_batch_context,
    resolve_parallel_run_context,
    resolve_run_execution_plan,
    resolve_stage_batch_sizes,
    save_parallel_run_shard,
    split_flat_runs,
    validate_flattened_run_execution_contract,
)
from utils.diagnostic_artifacts import DiagnosticArtifactRegistry
from utils.output_policy import resolve_output_artifact_policy
from utils.inference_bundle import (
    build_inference_bundle,
    save_inference_bundle,
    scientific_config_sha256,
)
from utils.inference_endpoint import render_endpoint_runs
from utils.inference_run_checkpoint import (
    FinalRunCheckpointCompatibilityError,
    archive_incompatible_recovery_path,
    checkpoint_exists as final_run_checkpoint_exists,
    checkpoint_path as final_run_checkpoint_path,
    load_final_run_checkpoint,
    new_recovery_archive_tag,
    save_final_run_checkpoint,
)
from utils.mock_lens_scalar_evaluation import evaluate_mock_lens_scalars
from utils.mock_evaluation_report import compute_mock_evaluation_metrics, save_mock_evaluation_report
from utils.daps_handoff import (
    DapsHandoffCompatibilityError,
    build_daps_config_payload,
    build_daps_runtime_payload,
    build_manifest as build_daps_handoff_manifest,
    daps_handoff_exists,
    load_daps_handoff,
    capture_rng_state,
    restore_rng_state,
    save_daps_handoff,
    write_reuse_provenance,
    apply_pnp_source_handoff_override,
)
from utils.trajectory_diagnostics import (
    brightest_center,
    save_chi2_trend,
    save_measurement_likelihood_diagnostics,
    save_final_radial_profile,
)
from utils.observation_evaluation import save_observation_evaluation, resolve_source_init_values_from_config
from utils.production_report import validate_production_mass_windows
from utils.final_state_coherence import (
    DEFAULT_FINAL_STATE_REL_RMS_TOL,
    append_trajectory_coherence_warning,
    relative_rms,
)
from utils.operator_batch_context import temporary_operator_batch_context
from utils.source_plane_diagnostics import save_source_plane_final_diagnostic
from utils.spatial import (
    map_center_yx_between_grids,
    apply_spatial_crop,
    build_lens_plane_measurement_crop,
    resample_centered_field_to_fov,
)
from utils.helpers import (
    _as_lens_light_enabled,
    _cfg_get,
    _build_lens_model,
    _build_model_conditioning,
    _ensure_redshift_batch,
    _get_current_amp_tensors,
    _detach_amp_for_storage,
    _forward_measurement_components_with_explicit_amplitudes,
    _forward_with_explicit_amplitudes,
    _make_observation_placeholder_gt,
    _normalize_inference_mode,
    _panel_mode_from_inference_mode,
    _resolve_sigma_for_sample,
    _sample_gt_amplitudes,
    load_psf_tensor_from_path,
    _slice_model_conditioning,
    _scale_lightlike_for_display,
    _unpack_mock_block,
    _resolve_lens_prior_mode,
    _unpack_observation_block,
)
from cores.prior_adapter import lens_light_present, normalize_lens_prior_mode
from utils.utils import (
    _save_final_artifacts_per_sample_conv,
    _save_final_artifacts_per_sample_lens_light,
    _save_final_artifacts_per_sample_measurement,
    _save_final_artifacts_per_sample_source,
    _save_gt_per_sample,
    apply_eval_mask,
    concat_daps_pnp_trajectories,
    einstein_radius_hard,
    half_light_radius,
    plot_chi2_ranked_grid,
    plot_observation_chi2_ranked_grid,
    ranked_grid_band_specs,
    save_radial_profiles_all_runs,
    safe_dir,
    tensor_to_pils_single,
    tensor_to_pils_single_by_band,
)

logging.getLogger("matplotlib").setLevel(logging.ERROR)


def _pipeline_progress(args, label, **fields):
    """Emit sparse flushed top-level stage markers for explicit smoke/debug runs."""
    cfg = getattr(args, "runtime_profiling", None)
    if not bool(_cfg_get(cfg, "live_progress", False)):
        return
    detail = " ".join(f"{key}={value}" for key, value in fields.items())
    suffix = f" {detail}" if detail else ""
    print(f"[pipeline-progress] label={label}{suffix}", flush=True)


def _resolve_run_output_mode(args) -> str:
    mode = str(_cfg_get(getattr(args, "run_output", None), "mode", "full")).strip().lower()
    if mode not in {"full", "bundle_only", "mge_materialize"}:
        raise ValueError(
            "run_output.mode must be 'full', 'bundle_only', or 'mge_materialize', "
            f"got {mode!r}"
        )
    return mode


def _resolve_checkpoint_policy(args, *, run_output_mode: str) -> tuple[bool, bool, str, bool]:
    cfg = _cfg_get(getattr(args, "run_output", None), "checkpoint", None)
    enabled = bool(_cfg_get(cfg, "enabled", False))
    resume = bool(_cfg_get(cfg, "resume", False))
    finalize_only = bool(_cfg_get(cfg, "finalize_only", False))
    incompatible_policy = str(_cfg_get(cfg, "incompatible_policy", "error")).strip().lower()
    allowed = {"error", "archive_and_restart"}
    if incompatible_policy not in allowed:
        raise ValueError(
            "run_output.checkpoint.incompatible_policy must be one of "
            f"{sorted(allowed)}, got {incompatible_policy!r}"
        )
    if resume and not enabled:
        raise ValueError(
            "run_output.checkpoint.resume=true requires run_output.checkpoint.enabled=true"
        )
    if enabled and run_output_mode == "mge_materialize":
        raise ValueError(
            "run_output.checkpoint is not applicable to run_output.mode=mge_materialize"
        )
    if finalize_only and (not enabled or not resume or run_output_mode != "bundle_only" or incompatible_policy != "error"):
        raise ValueError(
            "run_output.checkpoint.finalize_only=true requires enabled=true, "
            "resume=true, mode=bundle_only, and incompatible_policy=error"
        )
    return enabled, resume, incompatible_policy, finalize_only


def _save_raw_trajectory(root, run, trajectory):
    """Persist one completed run trajectory immediately.

    Raw trajectory files are diagnostic artifacts, not end-of-job summaries.  A
    completed run should therefore be durable before any later plotting or
    evaluation step can fail.  Keep the historical output path and file name so
    notebooks can continue to load ``trajectory/raw/trajectory_runXXXX.pth``.
    """
    if trajectory is None:
        raise RuntimeError(
            "trajectory.save_raw=true requires an available trajectory object. "
            "Set trajectory.record=true so the sampler records trajectory tensors."
        )
    raw_dir = safe_dir(Path(root) / "trajectory" / "raw")
    out_path = raw_dir / f"trajectory_run{run:04d}.pth"
    torch.save(trajectory, str(out_path))
    print(f"saved raw trajectory run {run}: {out_path}", flush=True)
    return out_path


def _as_bhw_for_scalar_metric(x):
    if x is None:
        return None
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    # [R,B,C,H,W] -> [R*B,H,W], summing channels for light-like maps.
    if x.ndim == 5:
        x = x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])
    if x.ndim == 4:
        if x.shape[1] == 1:
            x = x[:, 0]
        else:
            x = x.clamp_min(0).sum(dim=1)
    if x.ndim != 3:
        raise ValueError(f"expected scalar metric tensor convertible to [B,H,W], got {tuple(x.shape)}")
    return x.float()


def _cfg_reference_value(args, key):
    ref = _cfg_get(args, "observation_reference", None)
    if ref is None:
        return None
    value = _cfg_get(ref, key, None)
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    return float(value)


def _plot_observation_scalar_distribution(values, out_path, *, title, xlabel, reference=None):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    if values.size:
        bins = min(40, max(8, int(np.sqrt(values.size))))
        ax.hist(values, bins=bins, alpha=0.85)
        p16, p50, p84 = np.nanpercentile(values, [16, 50, 84])
        ax.axvline(p50, linestyle="--", linewidth=1.5, label=f"median={p50:.4g}")
        ax.axvspan(p16, p84, alpha=0.15, label=f"p16-p84=({p16:.4g},{p84:.4g})")
    else:
        ax.text(0.5, 0.5, "no finite values", ha="center", va="center", transform=ax.transAxes)
    if reference is not None and np.isfinite(reference):
        ax.axvline(reference, linewidth=1.5, label=f"reference={reference:.4g}")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def _plot_observation_joint_hexbin(x, y, out_path, *, title, xlabel, ylabel, reference_x=None, reference_y=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    if x.size:
        hb = ax.hexbin(x, y, gridsize=35, mincnt=1)
        fig.colorbar(hb, ax=ax, label="count")
    else:
        ax.text(0.5, 0.5, "no finite values", ha="center", va="center", transform=ax.transAxes)
    if reference_x is not None and np.isfinite(reference_x):
        ax.axvline(reference_x, linewidth=1.2, label="x reference")
    if reference_y is not None and np.isfinite(reference_y):
        ax.axhline(reference_y, linewidth=1.2, label="y reference")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if (reference_x is not None and np.isfinite(reference_x)) or (reference_y is not None and np.isfinite(reference_y)):
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def _save_observation_er_hlr_distributions(args, root, operator, full_conv_samples, full_src_samples_eval, full_light_samples_eval):
    out_dir = safe_dir(Path(root) / "diagnostics" / "observation_scalar_distributions")
    metrics = {}
    with torch.no_grad():
        kappa_bhw = _as_bhw_for_scalar_metric(full_conv_samples).detach().cpu()
        source_bhw = _as_bhw_for_scalar_metric(full_src_samples_eval).detach().cpu()
        lens_bhw = None if full_light_samples_eval is None else _as_bhw_for_scalar_metric(full_light_samples_eval).detach().cpu()
        er = einstein_radius_hard(kappa_bhw, float(operator.kappa_pixel_scale)).cpu().numpy()
        source_hlr = half_light_radius(source_bhw, float(operator.source_pixel_scale)).cpu().numpy()
        lens_hlr = None if lens_bhw is None else half_light_radius(lens_bhw, float(operator.lens_light_pixel_scale)).cpu().numpy()
    ref_er = _cfg_reference_value(args, "kappa_er_arcsec")
    ref_source_hlr = _cfg_reference_value(args, "source_hlr_arcsec")
    ref_lens_hlr = _cfg_reference_value(args, "lens_light_hlr_arcsec")
    metrics["kappa_er_arcsec"] = er.tolist()
    metrics["source_hlr_arcsec"] = source_hlr.tolist()
    _plot_observation_scalar_distribution(er, out_dir / "kappa_er_distribution.png", title="Observation kappa Einstein-radius distribution", xlabel="Einstein radius [arcsec]", reference=ref_er)
    _plot_observation_scalar_distribution(source_hlr, out_dir / "source_hlr_distribution.png", title="Observation source HLR distribution", xlabel="source HLR [arcsec]", reference=ref_source_hlr)
    if lens_hlr is not None:
        metrics["lens_light_hlr_arcsec"] = lens_hlr.tolist()
        _plot_observation_scalar_distribution(lens_hlr, out_dir / "lens_light_hlr_distribution.png", title="Observation lens-light HLR distribution", xlabel="lens-light HLR [arcsec]", reference=ref_lens_hlr)
        _plot_observation_joint_hexbin(er, lens_hlr, out_dir / "kappa_er_vs_lens_light_hlr_hexbin.png", title="Observation ER vs lens-light HLR", xlabel="Einstein radius [arcsec]", ylabel="lens-light HLR [arcsec]", reference_x=ref_er, reference_y=ref_lens_hlr)
        _plot_observation_joint_hexbin(source_hlr, lens_hlr, out_dir / "source_hlr_vs_lens_light_hlr_hexbin.png", title="Observation source HLR vs lens-light HLR", xlabel="source HLR [arcsec]", ylabel="lens-light HLR [arcsec]", reference_x=ref_source_hlr, reference_y=ref_lens_hlr)
    _plot_observation_joint_hexbin(er, source_hlr, out_dir / "kappa_er_vs_source_hlr_hexbin.png", title="Observation ER vs source HLR", xlabel="Einstein radius [arcsec]", ylabel="source HLR [arcsec]", reference_x=ref_er, reference_y=ref_source_hlr)
    with open(out_dir / "observation_er_hlr_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def _model_lens_prior_mode(model) -> str:
    if isinstance(model, dict):
        return normalize_lens_prior_mode(model.get("_lens_prior_mode", "separate"))
    return "separate"


def _as_config_list(value):
    if value is None:
        return []
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return []
    if isinstance(value, (list, tuple, ListConfig)):
        return list(value)
    return [value]


def _plain_config_value(value):
    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value


def _resolve_amplitude_init_sweeps(args, run_index: int):
    """Resolve top-level experiment amplitude-init sweeps for one run.

    The physical operator only receives typed single-run initializers. Lists in
    ``amplitudes.*.init`` are intentionally invalid; cycling belongs here.
    Config fields are read with mapping-style access so keys such as ``values``
    cannot collide with DictConfig methods.
    """
    sweeps = _cfg_get(args, "amplitude_init_sweeps", None)
    if sweeps is None:
        return {}
    out = {}
    for name in ("source", "lens_light"):
        cfg = _cfg_get(sweeps, name, None)
        if cfg is None or not bool(_cfg_get(cfg, "enabled", False)):
            continue
        mode = str(_cfg_get(cfg, "mode", "")).strip().lower()
        if mode != "cycle":
            raise ValueError(f"amplitude_init_sweeps.{name}.mode must be 'cycle', got {mode!r}")
        values = _plain_config_value(_cfg_get(cfg, "values", None))
        if not isinstance(values, (list, tuple)) or len(values) < 1:
            raise ValueError(f"amplitude_init_sweeps.{name}.values must be a non-empty scalar list")
        value = values[int(run_index) % len(values)]
        value = _plain_config_value(value)
        if isinstance(value, (list, tuple, dict, ListConfig)):
            raise ValueError(
                f"amplitude_init_sweeps.{name}.values must contain scalar values only; got {value!r}"
            )
        out[name] = {"mode": "constant", "value": value}
    return out


def _attach_lens_light_start_if_needed(x_start, model, lens_light_start=None):
    """Add a semantic lens-light start when the resolved mode needs it.

    If ``lens_light_start`` is provided, it is used instead of the historical
    zero fallback.  This makes ``light_init_path`` effective whenever
    ``skip_first_diffusion=True``.
    """
    if not isinstance(model, dict):
        return x_start
    mode = normalize_lens_prior_mode(model.get("_lens_prior_mode", "separate"))
    if not lens_light_present(mode) or "lens_light" in x_start:
        return x_start
    if lens_light_start is None:
        if model.get("_source_plane_count", None) is not None:
            physical_bands = int(model.get("_physical_band_count", 1) or 1)
            spatial = tuple(x_start["source"].shape[-2:])
            coupled = model.get("coupled_lens", None)
            if coupled is not None and hasattr(coupled, "get_in_shape"):
                coupled_shape = tuple(coupled.get_in_shape())
                if len(coupled_shape) >= 3:
                    expected_light = int(coupled_shape[0]) - 1
                    if expected_light != physical_bands:
                        raise ValueError(
                            "Coupled lens prior physical-band count disagrees with source-plane metadata: "
                            f"prior light C={expected_light}, metadata C={physical_bands}"
                        )
                    spatial = tuple(coupled_shape[-2:])
            x_start["lens_light"] = torch.zeros(
                (int(x_start["source"].shape[0]), physical_bands, *spatial),
                device=x_start["source"].device,
                dtype=x_start["source"].dtype,
            )
        else:
            x_start["lens_light"] = torch.zeros_like(x_start["source"])
        return x_start

    light = lens_light_start.to(device=x_start["source"].device, dtype=x_start["source"].dtype)
    target_b = int(x_start["source"].shape[0])
    if light.shape[0] == 1 and target_b != 1:
        light = light.repeat(target_b, *([1] * (light.ndim - 1)))
    elif light.shape[0] != target_b:
        raise ValueError(
            f"light_init_path batch dimension {light.shape[0]} does not match "
            f"run batch size {target_b}; use a single template or a batch-matched tensor."
        )
    x_start["lens_light"] = light
    return x_start


def _slice_initial_amplitude_state(initial_amp_state, start, end, *, device, dtype):
    if initial_amp_state is None:
        return None
    if not isinstance(initial_amp_state, dict):
        raise TypeError("initial_amp_state must be a mapping with 'source' and/or 'lens_light' tensors")
    allowed = {"source", "lens_light"}
    unknown = sorted(set(initial_amp_state.keys()) - allowed)
    if unknown:
        raise ValueError(f"initial_amp_state has unknown keys: {unknown}")
    out = {}
    for key, value in initial_amp_state.items():
        if value is None:
            continue
        if not torch.is_tensor(value):
            raise TypeError(f"initial_amp_state[{key!r}] must be a torch.Tensor")
        out[key] = value[start:end].to(device=device, dtype=dtype).detach()
    return out if out else None


def sample_in_batch(
    sampler,
    sampler_mode,
    model,
    x_start,
    operator,
    y_n,
    evaluator,
    verbose,
    record,
    batch_size,
    gt,
    args,
    root,
    run_id,
    inv_source_transform,
    inv_convergence_transform,
    font,
    skip_first_diffusion,
    return_raw=False,
    observation_mode=False,
    inv_lens_light_transform=None,
    inference_mode="joint",
    model_conditioning=None,
    gt_source_amp=None,
    gt_lens_amp=None,
    lensed_source_mask_bundle=None,
    gt_source_pixel_scale=None,
    gt_kappa_center_yx=None,
    gt_lens_light_center_yx=None,
    reviewed_light_exclusion_mask=None,
    initial_amp_state=None,
    observation_center_yx=None,
    observation_shape_hw=None,
    lens_light_reference=None,
    external_lens_light_reference=None,
    external_source_light_reference=None,
    logical_run_ids=None,
    logical_sample_indices=None,
    runtime_profile_label=None,
    mock_curation_rows=None,
):
    sampler_mode = str(sampler_mode).lower()
    inference_mode = str(inference_mode).lower()
    output_policy = resolve_output_artifact_policy(args)
    if inv_lens_light_transform is None:
        inv_lens_light_transform = inv_source_transform

    flattened_identity = logical_run_ids is not None or logical_sample_indices is not None
    profiler_run_id = -1 if flattened_identity else int(run_id)
    runtime_profiler = RuntimeProfiler.from_config(
        getattr(args, "runtime_profiling", None),
        stage=sampler_mode,
        run_id=profiler_run_id,
        device=y_n.device,
    )
    if hasattr(sampler, "set_runtime_profiler"):
        sampler.set_runtime_profiler(runtime_profiler if runtime_profiler.enabled else None)
    if hasattr(operator, "set_runtime_profiler"):
        operator.set_runtime_profiler(runtime_profiler if runtime_profiler.enabled else None)

    src_samples_list, conv_samples_list, light_samples_list, traj_list = [], [], [], []
    amp_a_list, amp_b_list = [], []
    raw_src_list = [] if return_raw else None
    raw_conv_list = [] if return_raw else None
    raw_light_list = [] if return_raw else None

    has_light_start = ("lens_light" in x_start) and (x_start["lens_light"] is not None)
    has_light_model = isinstance(model, dict) and lens_light_present(_model_lens_prior_mode(model))
    has_light_branch = has_light_start or has_light_model
    num_total = x_start["source"].shape[0]
    runtime_profiler.checkpoint(
        "sample_in_batch.begin",
        total=int(num_total),
        execution_batch=int(batch_size),
        record=bool(record),
    )
    if (logical_run_ids is None) != (logical_sample_indices is None):
        raise ValueError("logical_run_ids and logical_sample_indices must be provided together")
    if logical_run_ids is None:
        logical_run_ids = tuple(int(run_id) for _ in range(int(num_total)))
        logical_sample_indices = tuple(range(int(num_total)))
    else:
        logical_run_ids = tuple(int(value) for value in logical_run_ids)
        logical_sample_indices = tuple(int(value) for value in logical_sample_indices)
        if len(logical_run_ids) != int(num_total) or len(logical_sample_indices) != int(num_total):
            raise ValueError(
                "logical execution identity length must match the execution batch: "
                f"runs={len(logical_run_ids)}, samples={len(logical_sample_indices)}, B={int(num_total)}"
            )
        pairs = tuple(zip(logical_run_ids, logical_sample_indices))
        if any(run < 0 or sample < 0 for run, sample in pairs):
            raise ValueError("logical run/sample identities must be non-negative")
        if len(set(pairs)) != len(pairs):
            raise ValueError("logical run/sample identities must be unique within one execution batch")

    def _logical_identity(execution_index):
        idx = int(execution_index)
        return logical_run_ids[idx], logical_sample_indices[idx]

    execution_curation_rows = expand_mock_curation_for_execution(
        mock_curation_rows,
        logical_sample_indices,
        execution_count=int(num_total),
    )

    kappa_pixel_scale = float(operator.kappa_pixel_scale)
    source_pixel_scale = float(operator.source_pixel_scale)
    lens_light_pixel_scale = float(operator.lens_light_pixel_scale)

    def _postprocess(stage, func, *func_args, default=None, **func_kwargs):
        return run_nonfatal_postprocess(
            func,
            *func_args,
            root=root,
            stage=f"{sampler_mode}.{stage}",
            default=default,
            **func_kwargs,
        )

    def _save_runtime_profile_outputs(runtime_dir):
        runtime_path = runtime_profiler.save_json(runtime_dir / f"{sampler_mode}.json")
        runtime_text_path = runtime_profiler.save_text(runtime_dir / f"{sampler_mode}.txt")
        return runtime_path, runtime_text_path

    for s in range(0, num_total, batch_size):
        cur_x_src_start = x_start["source"][s:s + batch_size]
        cur_x_conv_start = x_start["convergence"][s:s + batch_size]
        cur_x_light_start = x_start["lens_light"][s:s + batch_size] if has_light_start else None
        cur_y_n = y_n[s:s + batch_size]
        cur_initial_amp_state = _slice_initial_amplitude_state(
            initial_amp_state,
            s,
            s + batch_size,
            device=cur_y_n.device,
            dtype=cur_y_n.dtype,
        )
        cur_gt_source = gt[0][s:s + batch_size]
        cur_gt_convergence = gt[1][s:s + batch_size]
        cur_gt_kappa_center_yx = (
            None
            if gt_kappa_center_yx is None
            else torch.as_tensor(
                gt_kappa_center_yx[s:s + batch_size],
                device=cur_gt_convergence.device,
                dtype=cur_gt_convergence.dtype,
            )
        )
        cur_gt_lens_light_center_yx = (
            None
            if gt_lens_light_center_yx is None
            else torch.as_tensor(
                gt_lens_light_center_yx[s:s + batch_size],
                device=cur_gt_convergence.device,
                dtype=cur_gt_convergence.dtype,
            )
        )
        cur_reviewed_light_exclusion_mask = (
            None
            if reviewed_light_exclusion_mask is None
            else torch.as_tensor(
                reviewed_light_exclusion_mask[s:s + batch_size],
                device=cur_gt_convergence.device,
                dtype=torch.bool,
            )
        )
        cur_gt_y = gt[2][s:s + batch_size]
        cur_gt_lens_light = gt[3][s:s + batch_size] if (has_light_branch and len(gt) >= 5 and gt[3] is not None) else None

        gt_dict = {"source": cur_gt_source, "convergence": cur_gt_convergence, "y": cur_gt_y}
        if cur_gt_lens_light is not None:
            gt_dict["lens_light"] = cur_gt_lens_light
            # Cache the mock GT lens-light peak whenever the target provides it.
            # This is a passive reference: it only affects masks/regularizers that
            # explicitly request center_mode=gt_lens_light_peak.  Observation-mode
            # runs still reject GT-lens-light anchored masks below.
            if (not observation_mode) and hasattr(operator, "set_gt_lens_light_reference"):
                operator.set_gt_lens_light_reference(
                    cur_gt_lens_light,
                    center_yx=cur_gt_lens_light_center_yx,
                    reviewed_exclusion_mask=cur_reviewed_light_exclusion_mask,
                )

        # Declarative mock-only GT caches required by masks/regularizers.
        needs_gt_source_cache = bool(operator.required_gt_source_cache()) if hasattr(operator, "required_gt_source_cache") else False
        if needs_gt_source_cache:
            if observation_mode:
                raise ValueError("Observation mode cannot use GT-source protected-area regularizers")
            if not hasattr(operator, "set_gt_source_reference"):
                raise RuntimeError("Operator does not support GT-source reference caching")
            if gt_source_pixel_scale is None:
                raise RuntimeError("GT-source protected-area regularizers require gt_source_pixel_scale")
            operator.set_gt_source_reference(cur_gt_source, pixel_scale=float(gt_source_pixel_scale))

        needs_gt_mask_cache = bool(operator.required_gt_kappa_cache()) if hasattr(operator, "required_gt_kappa_cache") else False
        if needs_gt_mask_cache:
            if observation_mode:
                raise ValueError("Observation mode cannot use GT-kappa anchored masks or GT Einstein-radius masks")
            if not hasattr(operator, "set_gt_kappa_reference"):
                raise RuntimeError("Operator does not support GT-kappa reference caching")
            operator.set_gt_kappa_reference(
                cur_gt_convergence,
                center_yx=cur_gt_kappa_center_yx,
            )

        needs_gt_lens_light_cache = bool(operator.required_gt_lens_light_cache()) if hasattr(operator, "required_gt_lens_light_cache") else False
        if needs_gt_lens_light_cache:
            if observation_mode:
                raise ValueError("Observation mode cannot use GT lens-light anchored masks")
            if cur_gt_lens_light is None:
                raise RuntimeError("GT lens-light anchored masks require GT lens light in mock mode")
            if not hasattr(operator, "set_gt_lens_light_reference"):
                raise RuntimeError("Operator does not support GT lens-light center caching")
            operator.set_gt_lens_light_reference(
                cur_gt_lens_light,
                center_yx=cur_gt_lens_light_center_yx,
                reviewed_exclusion_mask=cur_reviewed_light_exclusion_mask,
            )

        needs_synthetic_masks = bool(
            operator.required_lensed_source_mask_bundle()
        ) if hasattr(operator, "required_lensed_source_mask_bundle") else False
        if needs_synthetic_masks:
            if observation_mode:
                raise ValueError(
                    "Observation inference cannot consume synthetic_lensed_source_* masks; "
                    "use the observation file-mask mode."
                )
            if lensed_source_mask_bundle is None:
                raise RuntimeError(
                    "Synthetic mask consumers require a materialized LensedSourceMaskBundle."
                )
            operator.set_lensed_source_mask_bundle(
                lensed_source_mask_bundle.slice(s, min(s + batch_size, num_total))
            )
        elif hasattr(operator, "clear_lensed_source_mask_bundle"):
            operator.clear_lensed_source_mask_bundle()

        cond_kwargs = {}
        cur_model_conditioning = _slice_model_conditioning(model_conditioning, s, s + batch_size)
        if cur_model_conditioning is not None:
            cond_kwargs["model_conditioning"] = cur_model_conditioning

        cur_external_source_light_reference = None
        if external_source_light_reference is not None:
            if not hasattr(operator, "set_external_source_light_reference"):
                raise RuntimeError("Operator does not support fixed external source-light references")
            cur_external_source_light_reference = external_source_light_reference.slice(
                s, min(s + batch_size, num_total)
            )
            operator.set_external_source_light_reference(cur_external_source_light_reference)
        elif hasattr(operator, "clear_external_source_light_reference"):
            operator.clear_external_source_light_reference()

        cur_lens_light_reference = None
        if lens_light_reference is not None:
            if not hasattr(operator, "set_lens_light_reference"):
                raise RuntimeError("Operator does not support full lens-light fit references")
            cur_lens_light_reference = lens_light_reference.slice(
                s, min(s + batch_size, num_total)
            )
            operator.set_lens_light_reference(cur_lens_light_reference)
        elif hasattr(operator, "clear_lens_light_reference"):
            operator.clear_lens_light_reference()

        cur_external_lens_light_reference = None
        if external_lens_light_reference is not None:
            if not hasattr(operator, "set_external_lens_light_reference"):
                raise RuntimeError("Operator does not support fixed external lens-light references")
            cur_external_lens_light_reference = external_lens_light_reference.slice(
                s, min(s + batch_size, num_total)
            )
            operator.set_external_lens_light_reference(cur_external_lens_light_reference)
        elif hasattr(operator, "clear_external_lens_light_reference"):
            operator.clear_external_lens_light_reference()

        source_likelihood_policy = getattr(
            getattr(sampler, "mcmc_sampler", None),
            "source_light_likelihood_policy",
            None,
        )
        source_requires_external = bool(
            getattr(source_likelihood_policy, "requires_external_reference", False)
        )
        source_always_external = bool(getattr(source_likelihood_policy, "always_external", False))
        if source_requires_external and external_source_light_reference is None:
            raise RuntimeError(
                "This sampler stage configures source_likelihood_freeze_until_fraction > 0 "
                "but no task.external_source_light reference was materialized"
            )

        lens_likelihood_policy = getattr(
            getattr(sampler, "mcmc_sampler", None),
            "lens_light_likelihood_policy",
            None,
        )
        lens_requires_external = bool(
            getattr(lens_likelihood_policy, "requires_external_reference", False)
        )
        lens_always_external = bool(getattr(lens_likelihood_policy, "always_external", False))
        if lens_requires_external and external_lens_light_reference is None:
            raise RuntimeError(
                "This sampler stage configures lens_light_likelihood_freeze_until_fraction > 0 "
                "but no task.external_lens_light reference was materialized"
            )

        current_logical_sample_indices = logical_sample_indices[s : s + int(cur_y_n.shape[0])]
        current_global_sample_ids = tuple(
            int(args.start_idx) + int(value) for value in current_logical_sample_indices
        )
        if hasattr(operator, "set_lens_light_mge_cache_sample_ids"):
            operator.set_lens_light_mge_cache_sample_ids(current_global_sample_ids)
        if hasattr(operator, "set_lens_light_mge_sample_curation"):
            current_curation = (
                []
                if not execution_curation_rows
                else execution_curation_rows[s : s + int(cur_y_n.shape[0])]
            )
            operator.set_lens_light_mge_sample_curation(current_curation)
        if hasattr(operator, "set_amplitude_batch_context"):
            operator.set_amplitude_batch_context(
                batch_start=s,
                batch_size=int(cur_y_n.shape[0]),
            )
        if hasattr(operator, "set_regularizer_diagnostic_batch_context"):
            operator.set_regularizer_diagnostic_batch_context(batch_start=s)

        # Raw lens-light trajectory context depends on the stage-prepared
        # two-anchor MGE profile.  The authoritative preparation lifecycle is
        # owned by sampler.sample(), which binds the DAPS/PnPDM lens-light
        # likelihood policy before preparing the profile.  Capture the static
        # context only after sampling returns; attaching it to the trajectory
        # before compile() is sufficient because these fields are batch-static.
        capture_raw_trajectory_context = (
            bool(record)
            and output_policy.trajectory.save_raw
            and not lens_always_external
        )

        runtime_profiler.checkpoint(
            "batch.sampler.enter",
            batch_start=int(s),
            batch_size=int(cur_y_n.shape[0]),
        )
        # Measurement validity/noise and optional variable-gradient masks are
        # attached to the operator at logical-batch scope.  Slice those
        # execution-context tensors together with the scientific micro-batch,
        # then restore the exact originals before leaving this sampler call.
        with temporary_operator_batch_context(
            operator,
            start=int(s),
            end=int(s + cur_y_n.shape[0]),
            full_batch_size=int(num_total),
        ):
            with runtime_profiler.stage_wall_section():
                cur_samples_dict = sampler.sample(
                    model=model,
                    operator=operator,
                    measurement=cur_y_n,
                    x_source=cur_x_src_start,
                    x_kappa=cur_x_conv_start,
                    x_lens_light=cur_x_light_start,
                    initial_amplitude_state=cur_initial_amp_state,
                    reset_amp_cache=(cur_initial_amp_state is None),
                    mode=inference_mode,
                    evaluator=evaluator,
                    verbose=verbose,
                    record=record,
                    trajectory_gradient_storage_mode=output_policy.trajectory.gradient_storage_mode,
                    trajectory_gradient_outer_sampling=output_policy.trajectory.gradient_outer_sampling,
                    gt=gt_dict,
                    inv_source_transform=inv_source_transform,
                    inv_convergence_transform=inv_convergence_transform,
                    inv_lens_light_transform=inv_lens_light_transform,
                    skip_first_diffusion=skip_first_diffusion,
                    er_thresh=args.er_thresh,
                    er_guard_steps=args.er_guard_steps,
                    extra_step=args.extra_diffusion_steps,
                    extra_sigma=args.extra_diffusion_sigma,
                    extra_add_noise=args.extra_add_noise,
                    lens_prior_mode=_resolve_lens_prior_mode(args),
                    **cond_kwargs,
                )
        runtime_profiler.checkpoint(
            "batch.sampler.exit",
            batch_start=int(s),
            batch_size=int(cur_y_n.shape[0]),
        )

        cur_samples_view = cur_samples_dict
        cur_source_samples = inv_source_transform(cur_samples_view["source"])
        cur_conv_samples = inv_convergence_transform(cur_samples_view["convergence"])
        cur_light_samples = inv_lens_light_transform(cur_samples_view["lens_light"]) if ("lens_light" in cur_samples_view and cur_samples_view["lens_light"] is not None) else None

        # Option-A amplitude convention:
        # keep source/lens-light samples unscaled, and store image-plane
        # amplitudes separately. During external endpoint ownership amp_b is the
        # reference amplitude paired with the semantic external target; the
        # physical external foreground remains already scaled and is never
        # multiplied by amp_b in the forward renderer.
        amp_a_cur, amp_b_cur = _get_current_amp_tensors(
            operator, cur_source_samples, cur_light_samples
        )
        if source_always_external and amp_a_cur is None:
            raise RuntimeError(
                "A fully external source-light stage completed without the required reference amplitude state"
            )
        if lens_always_external and has_light_branch and amp_b_cur is None:
            raise RuntimeError(
                "A fully external lens-light stage completed without the required reference amplitude state"
            )
        amp_a_list.append(_detach_amp_for_storage(amp_a_cur, cur_source_samples))
        amp_b_list.append(_detach_amp_for_storage(amp_b_cur, cur_light_samples) if (cur_light_samples is not None and amp_b_cur is not None) else None)

        if source_always_external and cur_external_source_light_reference is not None:
            cur_source_display = cur_external_source_light_reference.model_physical
        else:
            cur_source_display = _scale_lightlike_for_display(cur_source_samples, amp_a_cur)
        if lens_always_external and cur_external_lens_light_reference is not None:
            # A complete external freeze has no likelihood-reconstructed lens
            # morphology.  Display the actual fixed physical foreground rather
            # than reconstructing it from the semantic lens endpoint.
            cur_light_display = cur_external_lens_light_reference.measurement_pre_psf_physical
        else:
            cur_light_display = (
                _scale_lightlike_for_display(cur_light_samples, amp_b_cur)
                if cur_light_samples is not None
                else None
            )

        if observation_mode:
            from utils.intensity_diagnostics import capture_endpoints

            _postprocess(
                "intensity_endpoint", capture_endpoints,
                root, sampler_mode, operator, cur_samples_view,
                {"source": cur_source_samples, "lens_light": cur_light_samples},
                {"source": cur_source_display, "lens_light": cur_light_display},
                {"source": amp_a_cur, "lens_light": amp_b_cur},
                tuple(_logical_identity(i) for i in range(s, s + int(cur_source_samples.shape[0]))),
                external_components=tuple(
                    name for name in ("source", "lens_light")
                    if getattr(operator, f"_{name}_likelihood_source", "latent") == "external"
                ),
            )

        src_samples_list.append(cur_source_samples)
        conv_samples_list.append(cur_conv_samples)
        if cur_light_samples is not None:
            light_samples_list.append(cur_light_samples)

        if return_raw:
            raw_src_list.append(cur_samples_dict["source"].detach())
            raw_conv_list.append(cur_samples_dict["convergence"].detach())
            if "lens_light" in cur_samples_dict and cur_samples_dict["lens_light"] is not None:
                raw_light_list.append(cur_samples_dict["lens_light"].detach())

        if record:
            catalog_builder = getattr(operator, "build_regularizer_diagnostic_catalog", None)
            if callable(catalog_builder):
                regularizer_catalog = catalog_builder()
                if regularizer_catalog:
                    sampler.trajectory.add_static_value(
                        "regularizer_catalog", regularizer_catalog
                    )
            if capture_raw_trajectory_context:
                context_builder = getattr(
                    operator,
                    "build_lens_light_regularizer_trajectory_context",
                    None,
                )
                if callable(context_builder):
                    raw_trajectory_static_context = _postprocess(
                        "raw_trajectory_static_context",
                        context_builder,
                        cur_y_n,
                        default=None,
                    )
                    if raw_trajectory_static_context is not None:
                        sampler.trajectory.add_static_context(raw_trajectory_static_context)
            traj_list.append(sampler.trajectory.compile())

        if output_policy.artifacts.sample_previews:
            def _save_batch_preview_images():
                image_dir = safe_dir(root / "samples")
                bands = list(getattr(operator, "bands", ["i"]))
                source_plane_mode = bool(getattr(operator, "source_planes_enabled", False))
                C_src = int(cur_source_display.shape[1]) if cur_source_display is not None and cur_source_display.ndim >= 4 else 1
                C_light = int(cur_light_display.shape[1]) if cur_light_display is not None and cur_light_display.ndim >= 4 else 1
                is_multiband_image = max(C_src, C_light) > 1
                source_labels = (
                    [f"source-plane-{idx + 1}" for idx in range(C_src)]
                    if source_plane_mode else bands
                )

                pil_conv_image_list = tensor_to_pils_single(
                    cur_conv_samples, cmap="hot", title="Convergence", colorbar_label="Convergence"
                )
                if is_multiband_image:
                    pil_src_by_band = tensor_to_pils_single_by_band(
                        cur_source_display, cmap="gray", title="Source", colorbar_label="Light Intensity", bands=source_labels
                    )
                    pil_light_by_band = tensor_to_pils_single_by_band(
                        cur_light_display, cmap="gray", title="Lens light", colorbar_label="Light Intensity", bands=bands
                    ) if cur_light_samples is not None else None
                else:
                    pil_src_image_list = tensor_to_pils_single(
                        cur_source_display, cmap="gray", title="Source", colorbar_label="Light Intensity"
                    )
                    pil_light_image_list = tensor_to_pils_single(
                        cur_light_display, cmap="gray", title="Lens light", colorbar_label="Light Intensity"
                    ) if cur_light_samples is not None else None

                for idx in range(len(cur_source_samples)):
                    global_idx = s + idx
                    logical_run_id, logical_sample_index = _logical_identity(global_idx)
                    sample_dir = safe_dir(image_dir / f"{logical_sample_index:05d}")
                    pil_conv_image_list[idx].save(str(sample_dir / f"{sampler_mode}_run{logical_run_id:04d}_conv.png"))
                    if is_multiband_image:
                        for band_name, img in pil_src_by_band[idx].items():
                            source_tag = "source_plane" if source_plane_mode else "source_band"
                            img.save(str(sample_dir / f"{sampler_mode}_run{logical_run_id:04d}_{source_tag}-{band_name}.png"))
                        if pil_light_by_band is not None:
                            for band_name, img in pil_light_by_band[idx].items():
                                img.save(str(sample_dir / f"{sampler_mode}_run{logical_run_id:04d}_lens_light_band-{band_name}.png"))
                    else:
                        pil_src_image_list[idx].save(str(sample_dir / f"{sampler_mode}_run{logical_run_id:04d}_source.png"))
                        if pil_light_image_list is not None:
                            pil_light_image_list[idx].save(str(sample_dir / f"{sampler_mode}_run{logical_run_id:04d}_lens_light.png"))

            preview_identity = _logical_identity(s)
            _postprocess(
                f"sample_previews.run{preview_identity[0]:04d}.sample{preview_identity[1]:05d}.batch{s // batch_size:04d}",
                _save_batch_preview_images,
            )

    # Batch sampling attaches a sliced fixed foreground to the shared operator.
    # Aggregate post-processing below evaluates all reconstructed samples at
    # once, so restore the full materialized reference before those forwards.
    # The likelihood source itself remains whatever the final outer iteration
    # resolved (external for a complete freeze, latent after a partial release).
    if external_source_light_reference is not None:
        operator.set_external_source_light_reference(external_source_light_reference)
    if external_lens_light_reference is not None:
        operator.set_external_lens_light_reference(external_lens_light_reference)

    src_samples_all = torch.cat(src_samples_list, dim=0) if src_samples_list else None
    conv_samples_all = torch.cat(conv_samples_list, dim=0) if conv_samples_list else None
    light_samples_all = torch.cat(light_samples_list, dim=0) if light_samples_list else None
    amp_a_all = torch.cat(amp_a_list, dim=0) if amp_a_list else None
    amp_b_all = torch.cat([x for x in amp_b_list if x is not None], dim=0) if any(x is not None for x in amp_b_list) else None

    # Bundle-only production can explicitly disable the historical per-sample
    # final/ tree.  When trajectories/videos are also disabled there is no
    # downstream consumer in this function, so return the authoritative
    # sampler endpoints immediately instead of re-rendering and writing many
    # PNG/NPY artifacts.  The chunk-level bundle remains the canonical durable
    # evaluation handoff, and optional per-run checkpoints are owned by main().
    if (
        not output_policy.artifacts.per_sample_final
        and not bool(record)
        and not output_policy.trajectory.save_video
    ):
        raw_src_all = torch.cat(raw_src_list, dim=0) if return_raw and raw_src_list else None
        raw_conv_all = torch.cat(raw_conv_list, dim=0) if return_raw and raw_conv_list else None
        raw_light_all = torch.cat(raw_light_list, dim=0) if return_raw and raw_light_list else None
        runtime_profiler.checkpoint(
            "sample_in_batch.complete",
            output_batches=len(src_samples_list),
        )
        if runtime_profiler.enabled:
            if runtime_profile_label is None:
                runtime_dir = root / "diagnostics" / "runtime" / f"run{int(run_id):04d}"
            else:
                runtime_dir = root / "diagnostics" / "runtime" / str(runtime_profile_label)
            runtime_paths = _postprocess(
                "runtime_profiler_report",
                _save_runtime_profile_outputs,
                runtime_dir,
                default=None,
            )
            if runtime_paths is not None:
                runtime_path, runtime_text_path = runtime_paths
                print(
                    f"[runtime-profiler] saved {runtime_path} and {runtime_text_path}",
                    flush=True,
                )
        if return_raw:
            return (
                src_samples_all, conv_samples_all, light_samples_all, None,
                raw_src_all, raw_conv_all, raw_light_all, amp_a_all, amp_b_all,
            )
        return src_samples_all, conv_samples_all, light_samples_all, None, amp_a_all, amp_b_all

    trajs_merged = None
    if record and traj_list:
        trajs_merged = Trajectory.merge(traj_list)
        traj_dir = safe_dir(root / "trajectory")
        td = trajs_merged.tensor_data
        trajectory_view = build_strong_lensing_trajectory_view(
            td,
            trajs_merged.value_data,
            sampler_mode=sampler_mode,
            inference_mode=inference_mode,
            final_source=src_samples_all,
            final_convergence=conv_samples_all,
            final_lens_light=light_samples_all,
            inv_source_transform=inv_source_transform,
            inv_convergence_transform=inv_convergence_transform,
            inv_lens_light_transform=inv_lens_light_transform,
        )
        src_x0hat_traj = trajectory_view.source_x0hat
        conv_x0hat_traj = trajectory_view.convergence_x0hat
        light_x0hat_traj = trajectory_view.lens_light_x0hat
        y_hat_traj = trajectory_view.likelihood.display_total_image
        y_hat_source_only_traj = trajectory_view.likelihood.display_source_image
        if sampler_mode == "daps":
            y_hat_aux_traj = trajectory_view.likelihood.prior_total_image
            y_hat_source_only_aux_traj = trajectory_view.likelihood.prior_source_image
        elif sampler_mode == "pnpdm":
            y_hat_aux_traj = trajectory_view.likelihood.endpoint_total_image
            y_hat_source_only_aux_traj = trajectory_view.likelihood.endpoint_source_image
        else:
            y_hat_aux_traj = None
            y_hat_source_only_aux_traj = None
        src_x0y_traj = trajectory_view.source_x0y
        src_xt_traj = trajectory_view.source_xt
        conv_x0y_traj = trajectory_view.convergence_x0y
        conv_xt_traj = trajectory_view.convergence_xt
        light_x0y_traj = trajectory_view.lens_light_x0y
        light_xt_traj = trajectory_view.lens_light_xt
        src_z_traj = trajectory_view.source_z
        conv_z_traj = trajectory_view.convergence_z
        light_z_traj = trajectory_view.lens_light_z
        src_grad_f_traj = trajectory_view.source_grad_f
        src_grad_l_traj = trajectory_view.source_grad_l
        conv_grad_f_traj = trajectory_view.convergence_grad_f
        conv_grad_l_traj = trajectory_view.convergence_grad_l
        light_grad_f_traj = trajectory_view.lens_light_grad_f
        light_grad_l_traj = trajectory_view.lens_light_grad_l
        src_grad_traj = trajectory_view.source_grad
        conv_grad_traj = trajectory_view.convergence_grad
        light_grad_traj = trajectory_view.lens_light_grad
        video_mode = trajectory_view.video_mode

        amp_a_traj = trajectory_view.amplitude.source
        amp_b_traj = trajectory_view.amplitude.lens
        amp_a_pre_traj = trajectory_view.amplitude.source_pre if trajectory_view.amplitude.source_pre is not None else amp_a_traj
        amp_b_pre_traj = trajectory_view.amplitude.lens_pre if trajectory_view.amplitude.lens_pre is not None else amp_b_traj
        amp_a_post_traj = trajectory_view.amplitude.source_post if trajectory_view.amplitude.source_post is not None else amp_a_traj
        amp_b_post_traj = trajectory_view.amplitude.lens_post if trajectory_view.amplitude.lens_post is not None else amp_b_traj
        if sampler_mode == "daps":
            chi2_aux_traj = td.get("chi2_x0hat", None)
            chi2_final_traj = td.get("chi2_x0y", None)
            nvalid_aux_traj = td.get("nvalid_x0hat", None)
            nvalid_final_traj = td.get("nvalid_x0y", None)
        elif sampler_mode == "pnpdm":
            chi2_aux_traj = td.get("chi2_z", None)
            chi2_final_traj = td.get("chi2_x", None)
            nvalid_aux_traj = td.get("nvalid_z", None)
            nvalid_final_traj = td.get("nvalid_x", None)
        else:
            chi2_aux_traj = chi2_final_traj = None
            nvalid_aux_traj = nvalid_final_traj = None

        def _add_range_series(prefix, tensor):
            if tensor is None or not torch.is_tensor(tensor):
                return
            # tensor is expected as [T, B, C, H, W] or [T, B, H, W]; flatten all
            # non-time/non-batch dimensions and store [T, B] min/max series.
            if tensor.ndim < 3:
                return
            flat = tensor.detach().float().reshape(tensor.shape[0], tensor.shape[1], -1)
            finite = torch.isfinite(flat)
            # Use nan sentinels for fully invalid frames.
            min_vals = torch.where(finite, flat, torch.full_like(flat, float("inf"))).amin(dim=-1)
            max_vals = torch.where(finite, flat, torch.full_like(flat, float("-inf"))).amax(dim=-1)
            min_vals = torch.where(torch.isfinite(min_vals), min_vals, torch.full_like(min_vals, float("nan")))
            max_vals = torch.where(torch.isfinite(max_vals), max_vals, torch.full_like(max_vals, float("nan")))
            trajs_merged.value_data[f"{prefix}_min"] = min_vals.cpu()
            trajs_merged.value_data[f"{prefix}_max"] = max_vals.cpu()

        def _scale_traj_lightlike(tensor, amp):
            if tensor is None or amp is None:
                return tensor
            if not torch.is_tensor(tensor):
                return tensor
            a = amp.detach().to(device=tensor.device, dtype=tensor.dtype) if torch.is_tensor(amp) else torch.as_tensor(amp, device=tensor.device, dtype=tensor.dtype)
            while a.ndim < tensor.ndim:
                a = a.unsqueeze(-1)
            return tensor * a

        amp_x0hat_for_ranges = amp_a_pre_traj if sampler_mode == "daps" else amp_a_post_traj
        amp_light_x0hat_for_ranges = amp_b_pre_traj if sampler_mode == "daps" else amp_b_post_traj
        # Default range diagnostics for denoised variables in both model space
        # and physical space.  Model-space tensors are the raw diffusion outputs;
        # physical-space tensors include the external amplitude when a component
        # is in fit mode.
        _add_range_series("source_x0hat_model", td.get("x0hat_source", None))
        _add_range_series("lens_light_x0hat_model", td.get("x0hat_lens_light", None))
        _add_range_series("source_x0hat_phys", _scale_traj_lightlike(src_x0hat_traj, amp_x0hat_for_ranges))
        _add_range_series("lens_light_x0hat_phys", _scale_traj_lightlike(light_x0hat_traj, amp_light_x0hat_for_ranges))

        _add_range_series("source_x0y_model", td.get("x0y_source", None))
        _add_range_series("source_z_model", td.get("z_source", None))
        _add_range_series("source_xt_model", td.get("xt_source", None))
        _add_range_series("lens_light_x0y_model", td.get("x0y_lens_light", None))
        _add_range_series("lens_light_z_model", td.get("z_lens_light", None))
        _add_range_series("lens_light_xt_model", td.get("xt_lens_light", None))
        _add_range_series("source_x0y_phys", _scale_traj_lightlike(src_x0y_traj, amp_a_post_traj))
        _add_range_series("source_z_phys", _scale_traj_lightlike(src_z_traj, amp_a_pre_traj))
        _add_range_series("source_xt_phys", _scale_traj_lightlike(src_xt_traj, amp_a_post_traj))
        _add_range_series("lens_light_x0y_phys", _scale_traj_lightlike(light_x0y_traj, amp_b_post_traj))
        _add_range_series("lens_light_z_phys", _scale_traj_lightlike(light_z_traj, amp_b_pre_traj))
        _add_range_series("lens_light_xt_phys", _scale_traj_lightlike(light_xt_traj, amp_b_post_traj))

        if len(gt) >= 5:
            gt_source_all, gt_convergence_all, gt_y_all, gt_lens_light_all, sigma = gt
        else:
            gt_source_all, gt_convergence_all, gt_y_all, sigma = gt
            gt_lens_light_all = None
        num_total = src_samples_all.shape[0]

        def _traj_batch_dim(tensor):
            if tensor is None or not torch.is_tensor(tensor):
                return None
            if tensor.ndim < 2:
                return 1
            return int(tensor.shape[1])

        traj_dims = [d for d in (
            _traj_batch_dim(src_x0hat_traj),
            _traj_batch_dim(conv_x0hat_traj),
            _traj_batch_dim(y_hat_traj),
        ) if d is not None]
        traj_available = min([num_total] + traj_dims) if traj_dims else num_total
        if traj_available < num_total:
            shape_debug = {
                "x0hat_source": tuple(src_x0hat_traj.shape) if torch.is_tensor(src_x0hat_traj) else None,
                "x0hat_kappa": tuple(conv_x0hat_traj.shape) if torch.is_tensor(conv_x0hat_traj) else None,
                "y_hat": tuple(y_hat_traj.shape) if torch.is_tensor(y_hat_traj) else None,
                "x0hat_lens_light": tuple(light_x0hat_traj.shape) if torch.is_tensor(light_x0hat_traj) else None,
                "amp_a": tuple(amp_a_traj.shape) if torch.is_tensor(amp_a_traj) else None,
                "amp_b": tuple(amp_b_traj.shape) if torch.is_tensor(amp_b_traj) else None,
            }
            logging.warning(
                "Trajectory batch dimension (%d) is smaller than the number of reconstructed samples (%d). "
                "Static final artifacts will fall back to the final samples for the remaining cases, and trajectory plots/videos will be skipped for them. "
                "Trajectory shapes: %s",
                traj_available,
                num_total,
                shape_debug,
            )

        with torch.no_grad():
            final_src_all = src_samples_all
            final_light_all = light_samples_all if light_samples_all is not None else None
            final_yhat_all = _forward_with_explicit_amplitudes(
                operator,
                src_samples_all,
                conv_samples_all,
                light_samples_all,
                amp_a=amp_a_all,
                amp_b=amp_b_all,
            )
            final_yhat_source_only_all = _forward_with_explicit_amplitudes(
                operator,
                src_samples_all,
                conv_samples_all,
                None,
                amp_a=amp_a_all,
                amp_b=None,
            )

            # Canonical persisted maps are materialized from the sampler-return
            # state, never from the diagnostic trajectory.  They use the same
            # amplitude-scaled physical convention as the evaluation cache.
            if source_always_external and external_source_light_reference is not None:
                final_source_physical_all = external_source_light_reference.model_physical
            else:
                final_source_physical_all = _scale_lightlike_for_display(src_samples_all, amp_a_all)
            if light_samples_all is None:
                final_light_physical_all = None
            elif lens_always_external and external_lens_light_reference is not None:
                final_light_physical_all = external_lens_light_reference.model_physical
            else:
                final_light_physical_all = _scale_lightlike_for_display(light_samples_all, amp_b_all)

            # Final persistence has one owner: the canonical sampler-return
            # state. Re-forward the exact physical maps that will be written and
            # require them to reproduce the canonical measurement components.
            if hasattr(operator, "set_source_likelihood_source"):
                operator.set_source_likelihood_source("external" if source_always_external else "latent")
            if hasattr(operator, "set_lens_light_likelihood_source"):
                operator.set_lens_light_likelihood_source("external" if lens_always_external else "latent")
            final_physical_components = _forward_measurement_components_with_explicit_amplitudes(
                operator,
                final_source_physical_all,
                conv_samples_all,
                final_light_physical_all,
                amp_a=None,
                amp_b=None,
            )
            source_coherence = relative_rms(
                final_yhat_source_only_all, final_physical_components["source"]
            )
            total_coherence = relative_rms(
                final_yhat_all, final_physical_components["total"]
            )
            if (
                not np.isfinite(source_coherence)
                or source_coherence > DEFAULT_FINAL_STATE_REL_RMS_TOL
                or not np.isfinite(total_coherence)
                or total_coherence > DEFAULT_FINAL_STATE_REL_RMS_TOL
            ):
                raise RuntimeError(
                    "Canonical final-state coherence failure before persistence: "
                    f"source_rel_rms={source_coherence:.6g}, "
                    f"total_rel_rms={total_coherence:.6g}, "
                    f"tolerance={DEFAULT_FINAL_STATE_REL_RMS_TOL:.6g}"
                )
            gt_y_source_only_all = None
            y_n_source_only_all = None
            if (gt_lens_light_all is not None) and (gt_source_all is not None) and (gt_convergence_all is not None):
                # gt_source_all is already in the physical/evaluation convention
                # passed from main: source * gt_source_amp for mock data, or a
                # placeholder/evaluation field for observation mode. Do not use
                # gt_source_amp here; it is local to main and not in this scope.
                gt_y_source_only_all = _forward_with_explicit_amplitudes(
                    operator,
                    gt_source_all,
                    gt_convergence_all,
                    None,
                    amp_a=None,
                    amp_b=None,
                )
                gt_light_im_all = gt_y_all - gt_y_source_only_all
                y_n_source_only_all = y_n - gt_light_im_all

        conv_measurement_crop = build_lens_plane_measurement_crop(
            operator.geometry, "convergence"
        )
        lens_light_measurement_crop = build_lens_plane_measurement_crop(
            operator.geometry, "lens_light"
        )

        def _final_amp_np(amp_traj, amp_all, has_traj_sample, traj_idx, global_idx):
            amp = None
            if has_traj_sample and amp_traj is not None:
                amp = amp_traj[-1, traj_idx]
            elif amp_all is not None:
                amp = amp_all[global_idx]
            if amp is None:
                return None
            if torch.is_tensor(amp):
                amp = amp.detach().cpu().numpy()
            return np.asarray(amp, dtype=np.float32).squeeze()

        def _apply_amp_np(arr, amp):
            if arr is None or amp is None:
                return arr
            amp_arr = np.asarray(amp, dtype=np.float32).squeeze()
            if amp_arr.size == 0:
                return arr
            if amp_arr.size == 1:
                return arr * float(amp_arr.reshape(-1)[0])
            arr_np = np.asarray(arr, dtype=np.float32)
            if arr_np.ndim >= 3 and arr_np.shape[0] == amp_arr.size:
                return arr_np * amp_arr.reshape((-1,) + (1,) * (arr_np.ndim - 1))
            return arr_np * float(amp_arr.reshape(-1)[0])

        for global_idx in range(num_total):
            logical_run_id, logical_sample_index = _logical_identity(global_idx)
            sample_tag = f"{logical_sample_index:05d}/run{logical_run_id:04d}"
            gt_dir = safe_dir(root / "gt" / f"{logical_sample_index:05d}")
            if logical_run_id == 0 and not observation_mode:
                _save_gt_per_sample(
                    gt_dir,
                    gt_source_all[global_idx].detach().squeeze().cpu().numpy(),
                    gt_convergence_all[global_idx].detach().squeeze().cpu().numpy(),
                    gt_y_all[global_idx].detach().squeeze().cpu().numpy(),
                    y_n[global_idx].detach().squeeze().cpu().numpy(),
                    None if gt_lens_light_all is None else gt_lens_light_all[global_idx].detach().squeeze().cpu().numpy(),
                    None if gt_y_source_only_all is None else gt_y_source_only_all[global_idx].detach().squeeze().cpu().numpy(),
                    None if y_n_source_only_all is None else y_n_source_only_all[global_idx].detach().squeeze().cpu().numpy(),
                )

            if output_policy.artifacts.sample_previews:
                np.save(root / "samples" / f"{logical_sample_index:05d}/{sampler_mode}_init_src_{logical_run_id:04d}.npy", x_start["source"][global_idx].detach().cpu().numpy())
                np.save(root / "samples" / f"{logical_sample_index:05d}/{sampler_mode}_init_conv_{logical_run_id:04d}.npy", x_start["convergence"][global_idx].detach().cpu().numpy())
                if has_light_start:
                    np.save(root / "samples" / f"{logical_sample_index:05d}/{sampler_mode}_init_lens_light_{logical_run_id:04d}.npy", x_start["lens_light"][global_idx].detach().cpu().numpy())

            has_traj_sample = global_idx < traj_available
            if has_traj_sample:
                traj_idx = global_idx
                src_x0hat_np = src_x0hat_traj[-1, traj_idx].detach().squeeze().cpu().numpy()
                conv_x0hat_np = conv_x0hat_traj[-1, traj_idx].detach().squeeze().cpu().numpy()
                yhat_np = y_hat_traj[-1, traj_idx].detach().squeeze().cpu().numpy()

                src_x0y_np = conv_x0y_np = None
                src_xt_np = conv_xt_np = None
                src_z_np = conv_z_np = None
                if video_mode == "daps":
                    src_x0y_np = src_x0y_traj[-1, traj_idx].detach().squeeze().cpu().numpy() if src_x0y_traj is not None else None
                    src_xt_np = src_xt_traj[-1, traj_idx].detach().squeeze().cpu().numpy() if src_xt_traj is not None else None
                    conv_x0y_np = conv_x0y_traj[-1, traj_idx].detach().squeeze().cpu().numpy() if conv_x0y_traj is not None else None
                    conv_xt_np = conv_xt_traj[-1, traj_idx].detach().squeeze().cpu().numpy() if conv_xt_traj is not None else None
                elif video_mode == "pnpdm":
                    if src_z_traj is not None:
                        src_z_np = src_z_traj[-1, traj_idx].detach().squeeze().cpu().numpy()
                    if conv_z_traj is not None:
                        conv_z_np = conv_z_traj[-1, traj_idx].detach().squeeze().cpu().numpy()
                elif video_mode == "dps":
                    src_xt_np = src_xt_traj[-1, traj_idx].detach().squeeze().cpu().numpy() if src_xt_traj is not None else None
                    conv_xt_np = conv_xt_traj[-1, traj_idx].detach().squeeze().cpu().numpy() if conv_xt_traj is not None else None
            else:
                src_x0hat_np = final_src_all[global_idx].detach().squeeze().cpu().numpy()
                conv_x0hat_np = conv_samples_all[global_idx].detach().squeeze().cpu().numpy()
                yhat_np = final_yhat_all[global_idx].detach().squeeze().cpu().numpy()
                src_x0y_np = conv_x0y_np = None
                src_xt_np = conv_xt_np = None
                src_z_np = conv_z_np = None

            if has_traj_sample:
                trajectory_source_np = (
                    src_x0y_np if video_mode == "daps" and src_x0y_np is not None else src_x0hat_np
                )
                trajectory_conv_np = (
                    conv_x0y_np if video_mode == "daps" and conv_x0y_np is not None else conv_x0hat_np
                )
                returned_source_np = final_src_all[global_idx].detach().squeeze().cpu().numpy()
                returned_conv_np = conv_samples_all[global_idx].detach().squeeze().cpu().numpy()
                trajectory_source_rel_rms = relative_rms(returned_source_np, trajectory_source_np)
                trajectory_conv_rel_rms = relative_rms(returned_conv_np, trajectory_conv_np)
                if (
                    not np.isfinite(trajectory_source_rel_rms)
                    or trajectory_source_rel_rms > DEFAULT_FINAL_STATE_REL_RMS_TOL
                    or not np.isfinite(trajectory_conv_rel_rms)
                    or trajectory_conv_rel_rms > DEFAULT_FINAL_STATE_REL_RMS_TOL
                ):
                    warning_payload = {
                        "sample": str(sample_tag),
                        "sampler_mode": str(video_mode),
                        "source_rel_rms": float(trajectory_source_rel_rms),
                        "convergence_rel_rms": float(trajectory_conv_rel_rms),
                        "tolerance": float(DEFAULT_FINAL_STATE_REL_RMS_TOL),
                        "canonical_owner": "sampler_return",
                        "trajectory_trusted": False,
                    }
                    print(
                        "[trajectory-coherence] non-fatal mismatch: "
                        f"sample={sample_tag} source_rel_rms={trajectory_source_rel_rms:.6g} "
                        f"convergence_rel_rms={trajectory_conv_rel_rms:.6g} "
                        f"tolerance={DEFAULT_FINAL_STATE_REL_RMS_TOL:.6g}; "
                        "canonical sampler return will still be persisted",
                        flush=True,
                    )
                    _postprocess(
                        "trajectory_coherence_warning",
                        append_trajectory_coherence_warning,
                        root,
                        warning_payload,
                    )

            canonical_source_np = final_source_physical_all[global_idx].detach().squeeze().cpu().numpy()
            canonical_conv_np = conv_samples_all[global_idx].detach().squeeze().cpu().numpy()
            yhat_np = final_yhat_all[global_idx].detach().squeeze().cpu().numpy()

            src_np = gt_source_all[global_idx].detach().squeeze().cpu().numpy()
            conv_np = gt_convergence_all[global_idx].detach().squeeze().cpu().numpy()
            y_np = gt_y_all[global_idx].detach().squeeze().cpu().numpy()
            y_n_np = y_n[global_idx].detach().squeeze().cpu().numpy()
            sigma_this = _resolve_sigma_for_sample(sigma, global_idx, num_total)
            sigma_np = sigma_this.numpy() if torch.is_tensor(sigma_this) else float(sigma_this)
            y_source_only_np = None if gt_y_source_only_all is None else gt_y_source_only_all[global_idx].detach().squeeze().cpu().numpy()
            y_n_source_only_np = None if y_n_source_only_all is None else y_n_source_only_all[global_idx].detach().squeeze().cpu().numpy()
            yhat_source_only_np = final_yhat_source_only_all[global_idx].detach().squeeze().cpu().numpy()

            amp_source_pre_final_np = _final_amp_np(
                amp_a_pre_traj if amp_a_pre_traj is not None else amp_a_traj,
                amp_a_all, has_traj_sample, traj_idx if has_traj_sample else None, global_idx,
            )
            amp_source_post_final_np = _final_amp_np(
                amp_a_post_traj if amp_a_post_traj is not None else amp_a_traj,
                amp_a_all, has_traj_sample, traj_idx if has_traj_sample else None, global_idx,
            )
            if video_mode == "daps":
                src_x0hat_np = _apply_amp_np(src_x0hat_np, amp_source_pre_final_np)
                src_x0y_np = _apply_amp_np(src_x0y_np, amp_source_post_final_np)
                src_xt_np = _apply_amp_np(src_xt_np, amp_source_post_final_np)
            elif video_mode == "pnpdm":
                src_x0hat_np = _apply_amp_np(src_x0hat_np, amp_source_post_final_np)
                src_z_np = _apply_amp_np(src_z_np, amp_source_pre_final_np)
            else:
                src_x0hat_np = _apply_amp_np(src_x0hat_np, amp_source_post_final_np)
                src_xt_np = _apply_amp_np(src_xt_np, amp_source_post_final_np)

            # Only trajectory diagnostics above are amplitude-scaled in place.
            # Canonical final files are overwritten *after* that step from the
            # sampler-return physical state so their amplitude is applied once.
            if video_mode == "daps":
                src_x0y_np = canonical_source_np
                conv_x0y_np = canonical_conv_np
            else:
                src_x0hat_np = canonical_source_np
                conv_x0hat_np = canonical_conv_np

            resid_src_np = np.nan_to_num(canonical_source_np - src_np)
            resid_conv_np = np.nan_to_num(canonical_conv_np - conv_np)
            resid_y_np = np.nan_to_num(yhat_np - y_np)
            resid_yn_np = np.nan_to_num((yhat_np - y_n_np) / sigma_np)
            resid_y_source_only_np = None if y_source_only_np is None else np.nan_to_num(yhat_source_only_np - y_source_only_np)

            final_dir = safe_dir(root / "final" / sample_tag / sampler_mode)
            _save_final_artifacts_per_sample_source(
                final_dir,
                x0hat_np=src_x0hat_np,
                x0y_np=src_x0y_np,
                xt_np=src_xt_np,
                z_np=src_z_np,
                yhat_np=yhat_np,
                resid_src_np=resid_src_np,
                resid_y_np=resid_y_np,
                resid_yn_np=resid_yn_np,
            )
            _save_final_artifacts_per_sample_conv(
                final_dir,
                measurement_crop=conv_measurement_crop,
                x0hat_np=conv_x0hat_np,
                x0y_np=conv_x0y_np,
                xt_np=conv_xt_np,
                z_np=conv_z_np,
                yhat_np=yhat_np,
                resid_conv_np=resid_conv_np,
                resid_y_np=resid_y_np,
                resid_yn_np=resid_yn_np,
            )
            _save_final_artifacts_per_sample_measurement(
                final_dir,
                yhat_np=yhat_np,
                resid_y_np=resid_y_np,
                resid_yn_np=resid_yn_np,
                yhat_source_only_np=yhat_source_only_np,
                ygt_source_only_np=y_source_only_np,
                y_n_source_only_np=y_n_source_only_np,
                resid_y_source_only_np=resid_y_source_only_np,
                valid_pixel_mask_np=(
                    None
                    if getattr(operator, "valid_pixel_mask", None) is None
                    else operator.valid_pixel_mask[global_idx].detach().squeeze().cpu().numpy()
                ),
            )
            light_x0hat_np = light_x0y_np = light_xt_np = light_z_np = None
            if light_x0hat_traj is not None or final_light_all is not None:
                if has_traj_sample and light_x0hat_traj is not None:
                    light_x0hat_np = light_x0hat_traj[-1, traj_idx].detach().squeeze().cpu().numpy()
                    light_x0y_np = light_xt_np = light_z_np = None
                    if video_mode == "daps":
                        light_x0y_np = light_x0y_traj[-1, traj_idx].detach().squeeze().cpu().numpy() if light_x0y_traj is not None else None
                        light_xt_np = light_xt_traj[-1, traj_idx].detach().squeeze().cpu().numpy() if light_xt_traj is not None else None
                    elif video_mode == "pnpdm":
                        light_z_np = light_z_traj[-1, traj_idx].detach().squeeze().cpu().numpy() if light_z_traj is not None else None
                    elif video_mode == "dps":
                        light_xt_np = light_xt_traj[-1, traj_idx].detach().squeeze().cpu().numpy() if light_xt_traj is not None else None
                else:
                    light_x0hat_np = final_light_all[global_idx].detach().squeeze().cpu().numpy() if final_light_all is not None else None
                    light_x0y_np = light_xt_np = light_z_np = None
                amp_lens_light_pre_final_np = _final_amp_np(
                    amp_b_pre_traj if amp_b_pre_traj is not None else amp_b_traj,
                    amp_b_all, has_traj_sample, traj_idx if has_traj_sample else None, global_idx,
                )
                amp_lens_light_post_final_np = _final_amp_np(
                    amp_b_post_traj if amp_b_post_traj is not None else amp_b_traj,
                    amp_b_all, has_traj_sample, traj_idx if has_traj_sample else None, global_idx,
                )
                if video_mode == "daps":
                    light_x0hat_np = _apply_amp_np(light_x0hat_np, amp_lens_light_pre_final_np)
                    light_x0y_np = _apply_amp_np(light_x0y_np, amp_lens_light_post_final_np)
                    light_xt_np = _apply_amp_np(light_xt_np, amp_lens_light_post_final_np)
                elif video_mode == "pnpdm":
                    light_x0hat_np = _apply_amp_np(light_x0hat_np, amp_lens_light_post_final_np)
                    light_z_np = _apply_amp_np(light_z_np, amp_lens_light_pre_final_np)
                else:
                    light_x0hat_np = _apply_amp_np(light_x0hat_np, amp_lens_light_post_final_np)
                    light_xt_np = _apply_amp_np(light_xt_np, amp_lens_light_post_final_np)

                canonical_light_np = (
                    None
                    if final_light_physical_all is None
                    else final_light_physical_all[global_idx].detach().squeeze().cpu().numpy()
                )
                if canonical_light_np is not None:
                    if video_mode == "daps":
                        light_x0y_np = canonical_light_np
                    else:
                        light_x0hat_np = canonical_light_np
                if light_x0hat_np is not None or light_x0y_np is not None:
                    resid_light_np = None
                    if gt_lens_light_all is not None:
                        light_np = gt_lens_light_all[global_idx].detach().squeeze().cpu().numpy()
                        resid_light_np = np.nan_to_num(canonical_light_np - light_np)
                    _save_final_artifacts_per_sample_lens_light(
                        final_dir,
                        measurement_crop=lens_light_measurement_crop,
                        x0hat_np=light_x0hat_np,
                        x0y_np=light_x0y_np,
                        xt_np=light_xt_np,
                        z_np=light_z_np,
                        yhat_np=yhat_np,
                        resid_light_np=resid_light_np,
                        resid_y_np=resid_y_np,
                        resid_yn_np=resid_yn_np,
                    )

            if has_traj_sample:
                def _save_sample_trajectory_diagnostics():
                    save_chi2_trend(
                        trajs_merged,
                        sample_idx=traj_idx,
                        sampler_mode=video_mode,
                        out_path=traj_dir / f"{sampler_mode}_{sample_tag}_chi2_trend.png",
                    )
                    save_measurement_likelihood_diagnostics(
                        trajs_merged,
                        sample_idx=traj_idx,
                        out_path=(
                            traj_dir
                            / f"{sampler_mode}_{sample_tag}_measurement_likelihood_diagnostics.png"
                        ),
                    )
                    gt_source_profile = None if observation_mode else src_np
                    gt_conv_profile = None if observation_mode else conv_np
                    gt_light_profile = None if observation_mode else (
                        None if gt_lens_light_all is None else gt_lens_light_all[global_idx].detach().squeeze().cpu().numpy()
                    )
                    if video_mode == "daps":
                        src_canonical = src_x0y_np if src_x0y_np is not None else src_x0hat_np
                        conv_canonical = conv_x0y_np if conv_x0y_np is not None else conv_x0hat_np
                        light_canonical = light_x0y_np if light_x0y_np is not None else light_x0hat_np
                        src_diagnostic, conv_diagnostic, light_diagnostic = src_x0hat_np, conv_x0hat_np, light_x0hat_np
                        canonical_label, diagnostic_label = "x0y / corrected", "x0hat / prior"
                    elif video_mode == "pnpdm":
                        src_canonical, conv_canonical, light_canonical = src_x0hat_np, conv_x0hat_np, light_x0hat_np
                        src_diagnostic, conv_diagnostic, light_diagnostic = src_z_np, conv_z_np, light_z_np
                        canonical_label, diagnostic_label = "x / denoised", "z / data step"
                    else:
                        src_canonical, conv_canonical, light_canonical = src_x0hat_np, conv_x0hat_np, light_x0hat_np
                        src_diagnostic, conv_diagnostic, light_diagnostic = None, None, None
                        canonical_label, diagnostic_label = "final", None

                    source_profile_center = brightest_center(src_canonical)
                    convergence_profile_center = None
                    lens_light_profile_center = None
                    if observation_center_yx is not None and observation_shape_hw is not None:
                        convergence_profile_center = map_center_yx_between_grids(
                            observation_center_yx, observation_shape_hw, np.asarray(conv_canonical).shape[-2:],
                            source_pixel_scale=float(operator.image_pixel_scale),
                            target_pixel_scale=kappa_pixel_scale,
                        )
                        if light_canonical is not None:
                            lens_light_profile_center = map_center_yx_between_grids(
                                observation_center_yx, observation_shape_hw, np.asarray(light_canonical).shape[-2:],
                                source_pixel_scale=float(operator.image_pixel_scale),
                                target_pixel_scale=lens_light_pixel_scale,
                            )
                    save_final_radial_profile(
                        canonical=src_canonical, diagnostic=src_diagnostic, gt=gt_source_profile,
                        pixel_scale=source_pixel_scale,
                        out_path=traj_dir / f"{sampler_mode}_{sample_tag}_source_radial_profile.png",
                        title="Final source radial profile", canonical_label=canonical_label,
                        diagnostic_label=diagnostic_label, center_yx=source_profile_center, log_y=True,
                    )
                    save_final_radial_profile(
                        canonical=conv_canonical, diagnostic=conv_diagnostic, gt=gt_conv_profile,
                        pixel_scale=kappa_pixel_scale,
                        out_path=traj_dir / f"{sampler_mode}_{sample_tag}_convergence_radial_profile.png",
                        title="Final convergence radial profile", canonical_label=canonical_label,
                        diagnostic_label=diagnostic_label, center_yx=convergence_profile_center, log_y=True,
                        show_effective_epl=True,
                    )
                    if light_canonical is not None:
                        save_final_radial_profile(
                            canonical=light_canonical, diagnostic=light_diagnostic, gt=gt_light_profile,
                            pixel_scale=lens_light_pixel_scale,
                            out_path=traj_dir / f"{sampler_mode}_{sample_tag}_lens_light_radial_profile.png",
                            title="Final lens-light radial profile", canonical_label=canonical_label,
                            diagnostic_label=diagnostic_label, center_yx=lens_light_profile_center, log_y=True,
                        )

                    _plot_metrics_for_sample(
                        trajs_merged,
                        sample_idx=traj_idx,
                        out_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_metrics.png"),
                        run_id=logical_run_id,
                        sample_tag=sample_tag,
                    )
                    _plot_hlr_trend_for_sample(
                        trajs_merged,
                        sample_idx=traj_idx,
                        out_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_hlr_source.png"),
                        run_id=logical_run_id,
                        sample_tag=sample_tag,
                        target="source",
                        gt_map=gt_source_all,
                        pixel_scale=source_pixel_scale,
                    )
                    if gt_lens_light_all is not None and light_x0hat_traj is not None and traj_idx < _traj_batch_dim(light_x0hat_traj):
                        _plot_hlr_trend_for_sample(
                            trajs_merged,
                            sample_idx=traj_idx,
                            out_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_hlr_lens_light.png"),
                            run_id=logical_run_id,
                            sample_tag=sample_tag,
                            target="lens_light",
                            gt_map=gt_lens_light_all,
                            pixel_scale=lens_light_pixel_scale,
                        )
                    _plot_er_trend_for_sample(
                        trajs_merged,
                        sample_idx=traj_idx,
                        out_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_einstein_radius.png"),
                        run_id=logical_run_id,
                        sample_tag=sample_tag,
                        gt_map=gt_convergence_all,
                    )
                    _plot_amp_trend_for_sample(
                        trajs_merged,
                        sample_idx=traj_idx,
                        out_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_amplitude.png"),
                        run_id=logical_run_id,
                        sample_tag=sample_tag,
                        gt_amp_a=None if gt_source_amp is None else gt_source_amp[global_idx].detach().reshape(-1).cpu().tolist(),
                        gt_amp_b=None if gt_lens_amp is None else gt_lens_amp[global_idx].detach().reshape(-1).cpu().tolist(),
                    )
                    _plot_physical_range_trend_for_sample(
                        trajs_merged,
                        sample_idx=traj_idx,
                        out_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_physical_range.png"),
                        run_id=logical_run_id,
                        sample_tag=sample_tag,
                    )
                    _plot_per_regularizer_mcmc_diagnostics_for_sample(
                        trajs_merged,
                        sample_idx=traj_idx,
                        out_path=str(
                            traj_dir
                            / f"{sampler_mode}_{sample_tag}_mcmc_diagnostics.png"
                        ),
                        run_id=logical_run_id,
                        sample_tag=sample_tag,
                    )

                    central_regs = [
                        reg
                        for reg in getattr(operator, "regularizers", {}).get("image_plane", [])
                        if str(reg.get("name", "")) == "central_lensed_source_exclusion"
                        and operator._entry_targets_variable(reg, "convergence")
                    ]
                    if central_regs and observation_center_yx is not None and observation_shape_hw is not None:
                        if sampler_mode == "daps":
                            central_prior_source = trajectory_view.likelihood.prior_source_image[:, traj_idx]
                            central_endpoint_source = trajectory_view.likelihood.endpoint_source_image[:, traj_idx]
                            central_prior_kappa = conv_x0hat_traj[:, traj_idx]
                            central_endpoint_kappa = conv_x0y_traj[:, traj_idx]
                            central_prior_label = "x0hat / prior"
                            central_endpoint_label = "x0y / MCMC endpoint"
                        elif sampler_mode == "pnpdm":
                            central_prior_source = trajectory_view.likelihood.prior_source_image[:, traj_idx]
                            central_endpoint_source = trajectory_view.likelihood.endpoint_source_image[:, traj_idx]
                            central_prior_kappa = conv_x0hat_traj[:, traj_idx]
                            central_endpoint_kappa = conv_z_traj[:, traj_idx]
                            central_prior_label = "x / prior"
                            central_endpoint_label = "z / data endpoint"
                        else:
                            central_prior_source = None
                            central_endpoint_source = None
                            central_prior_kappa = None
                            central_endpoint_kappa = None
                            central_prior_label = "prior"
                            central_endpoint_label = "endpoint"
                        if all(
                            torch.is_tensor(value)
                            for value in (
                                central_prior_source, central_endpoint_source,
                                central_prior_kappa, central_endpoint_kappa,
                            )
                        ):
                            for central_reg in central_regs:
                                central_func = central_reg["func"]
                                wrapper = dict(central_reg.get("kwargs", {}))
                                mask_cfg = {
                                    key: wrapper[key]
                                    for key in wrapper
                                    if key in getattr(operator, "REGULARIZER_MASK_CONFIG_KEYS", set())
                                }
                                trajectory_mask, trajectory_mask_normalize, _mask_identity = (
                                    operator._build_regularizer_mask_for_call(
                                        "image_plane",
                                        central_prior_source,
                                        mask_cfg,
                                        {"mask_ref": y_n[global_idx : global_idx + 1]},
                                    )
                                )
                                valid = operator._hard_detector_valid_mask_like(
                                    y_n[global_idx : global_idx + 1]
                                ).amin(dim=1, keepdim=True).to(
                                    dtype=central_prior_source.dtype, device=central_prior_source.device
                                )
                                if valid.shape[0] == 1 and central_prior_source.shape[0] > 1:
                                    valid = valid.expand(central_prior_source.shape[0], -1, -1, -1)
                                trajectory_mask = (
                                    valid
                                    if trajectory_mask is None
                                    else trajectory_mask * valid
                                )
                                central_payload = central_func.trajectory_diagnostic_payload(
                                    prior_source_measurement=central_prior_source,
                                    endpoint_source_measurement=central_endpoint_source,
                                    prior_kappa=central_prior_kappa,
                                    endpoint_kappa=central_endpoint_kappa,
                                    observation_center_yx=observation_center_yx,
                                    observation_center_shape_hw=observation_shape_hw,
                                    regularizer_mask=trajectory_mask,
                                    mask_normalize=trajectory_mask_normalize,
                                )
                                central_diag_id = str(
                                    central_reg.get("diagnostic_id")
                                    or central_reg.get("diag_key")
                                    or "central_kappa_exclusion"
                                )
                                render_central_exclusion_trajectory_diagnostic(
                                    traj_dir / f"{sampler_mode}_{sample_tag}_{central_diag_id}_trajectory.png",
                                    **central_payload,
                                    prior_label=central_prior_label,
                                    endpoint_label=central_endpoint_label,
                                )

                # Sampling uses temporary_operator_batch_context, but its batch
                # context is restored before per-sample postprocessing.  The
                # central-image trajectory probe calls the operator mask owner
                # with a B=1 reference, so its validity/noise/centre context
                # must also be B=1.  Keep the same context owner and restore it
                # even when optional rendering fails.
                def _save_sample_trajectory_diagnostics_with_context():
                    with temporary_operator_batch_context(
                        operator,
                        start=global_idx,
                        end=global_idx + 1,
                        full_batch_size=num_total,
                    ):
                        return _save_sample_trajectory_diagnostics()

                _postprocess(
                    f"trajectory_diagnostics.run{logical_run_id:04d}.{sample_tag}",
                    _save_sample_trajectory_diagnostics_with_context,
                )

            if output_policy.trajectory.save_video and has_traj_sample:
                def _render_sample_trajectory_video():
                    with torch.no_grad():
                        amp_a_traj_this = None if amp_a_traj is None else amp_a_traj[:, traj_idx]
                        if y_hat_source_only_traj is not None:
                            y_hat_source_only_traj_this = y_hat_source_only_traj[:, traj_idx]
                        else:
                            y_hat_source_only_traj_this = _forward_with_explicit_amplitudes(
                                operator,
                                src_x0hat_traj[:, traj_idx],
                                conv_x0hat_traj[:, traj_idx],
                                None,
                                amp_a=amp_a_traj_this,
                                amp_b=None,
                            )
                        likelihood_sigma_ratio_traj_this = (
                            operator.measurement_likelihood_sigma_ratio_map(
                                y_hat_traj[:, traj_idx],
                                context_index=global_idx,
                            )
                        )
                        y_hat_full_traj_this = None
                        y_hat_aux_full_traj_this = None
                        y_hat_source_only_full_traj_this = None
                        y_hat_source_only_aux_full_traj_this = None
                        video_display_y, video_display_valid = select_video_display_context(
                            operator, y_n, global_idx
                        )
                        video_light_reference = (
                            None if gt_lens_light_all is None else gt_lens_light_all[global_idx]
                        )
                        if bool(getattr(operator, "source_planes_enabled", False)):
                            if sampler_mode == "daps":
                                full_src_final = src_x0y_traj[:, traj_idx]
                                full_conv_final = conv_x0y_traj[:, traj_idx]
                                full_src_aux = src_x0hat_traj[:, traj_idx]
                                full_conv_aux = conv_x0hat_traj[:, traj_idx]
                                amp_final = amp_a_post_traj[:, traj_idx] if amp_a_post_traj is not None else amp_a_traj_this
                                amp_aux = amp_a_pre_traj[:, traj_idx] if amp_a_pre_traj is not None else amp_a_traj_this
                            elif sampler_mode == "pnpdm":
                                full_src_final = src_x0hat_traj[:, traj_idx]
                                full_conv_final = conv_x0hat_traj[:, traj_idx]
                                full_src_aux = src_z_traj[:, traj_idx] if src_z_traj is not None else full_src_final
                                full_conv_aux = conv_z_traj[:, traj_idx] if conv_z_traj is not None else full_conv_final
                                amp_final = amp_a_post_traj[:, traj_idx] if amp_a_post_traj is not None else amp_a_traj_this
                                amp_aux = amp_a_pre_traj[:, traj_idx] if amp_a_pre_traj is not None else amp_a_traj_this
                            else:
                                full_src_final = src_x0hat_traj[:, traj_idx]
                                full_conv_final = conv_x0hat_traj[:, traj_idx]
                                full_src_aux = src_xt_traj[:, traj_idx] if src_xt_traj is not None else full_src_final
                                full_conv_aux = conv_xt_traj[:, traj_idx] if conv_xt_traj is not None else full_conv_final
                                amp_final = amp_a_traj_this
                                amp_aux = amp_a_traj_this
                            if amp_final is None or amp_aux is None:
                                raise RuntimeError("source-plane trajectory video requires explicit source-amplitude trajectories")
                            y_hat_source_only_full_traj_this = operator.render_full_source_measurement(
                                full_src_final, full_conv_final, amp_final, gt_input=True
                            )
                            y_hat_source_only_aux_full_traj_this = operator.render_full_source_measurement(
                                full_src_aux, full_conv_aux, amp_aux, gt_input=True
                            )
                            if bool(getattr(operator, "lens_light_likelihood_uses_external", False)):
                                reference = operator.external_lens_light_reference
                                fixed = reference.measurement_post_psf_physical
                                if global_idx >= int(fixed.shape[0]):
                                    raise IndexError(
                                        f"external lens-light reference has B={int(fixed.shape[0])}, cannot select sample {global_idx}"
                                    )
                                fixed_one = fixed[global_idx : global_idx + 1].to(
                                    device=y_hat_source_only_full_traj_this.device,
                                    dtype=y_hat_source_only_full_traj_this.dtype,
                                )
                                fixed_traj = fixed_one.expand(
                                    y_hat_source_only_full_traj_this.shape[0], -1, -1, -1
                                )
                                y_hat_full_traj_this = y_hat_source_only_full_traj_this + fixed_traj
                                y_hat_aux_full_traj_this = y_hat_source_only_aux_full_traj_this + fixed_traj
                                video_light_reference = fixed_one[0]
                            else:
                                # A latent foreground has the same physical-band ownership as the
                                # canonical forward; use the stored full measurement unless an
                                # explicit source-plane foreground renderer is added later.
                                y_hat_full_traj_this = y_hat_traj[:, traj_idx]
                                y_hat_aux_full_traj_this = (
                                    None if y_hat_aux_traj is None else y_hat_aux_traj[:, traj_idx]
                                )
                    render_videos_for_sample(
                        video_mode=video_mode,
                        sampler_mode=sampler_mode,
                        sample_tag=sample_tag,
                        traj_dir=traj_dir,
                        sigma=sigma_this,
                        gt_source=gt_source_all[global_idx].detach().cpu(),
                        gt_conv=gt_convergence_all[global_idx].detach().cpu(),
                        gt_y=gt_y_all[global_idx].detach().cpu(),
                        y_n=y_n[global_idx].detach().cpu(),
                        gt_y_source_only=None if gt_y_source_only_all is None else gt_y_source_only_all[global_idx].detach().cpu(),
                        y_n_source_only=None if y_n_source_only_all is None else y_n_source_only_all[global_idx].detach().cpu(),
                        y_hat_source_only_traj=y_hat_source_only_traj_this.detach().cpu(),
                        y_hat_aux_traj=None if y_hat_aux_traj is None else y_hat_aux_traj[:, traj_idx].detach().cpu(),
                        y_hat_source_only_aux_traj=None if y_hat_source_only_aux_traj is None else y_hat_source_only_aux_traj[:, traj_idx].detach().cpu(),
                        src_x0hat_traj=src_x0hat_traj[:, traj_idx].detach().cpu(),
                        conv_x0hat_traj=conv_x0hat_traj[:, traj_idx].detach().cpu(),
                        y_hat_traj=y_hat_traj[:, traj_idx].detach().cpu(),
                        gt_lens_light=None if video_light_reference is None else video_light_reference.detach().cpu(),
                        light_x0hat_traj=None if light_x0hat_traj is None else light_x0hat_traj[:, traj_idx].detach().cpu(),
                        src_x0y_traj=None if src_x0y_traj is None else src_x0y_traj[:, traj_idx].detach().cpu(),
                        src_xt_traj=None if src_xt_traj is None else src_xt_traj[:, traj_idx].detach().cpu(),
                        conv_x0y_traj=None if conv_x0y_traj is None else conv_x0y_traj[:, traj_idx].detach().cpu(),
                        conv_xt_traj=None if conv_xt_traj is None else conv_xt_traj[:, traj_idx].detach().cpu(),
                        light_x0y_traj=None if light_x0y_traj is None else light_x0y_traj[:, traj_idx].detach().cpu(),
                        light_xt_traj=None if light_xt_traj is None else light_xt_traj[:, traj_idx].detach().cpu(),
                        src_grad_f_traj=None if src_grad_f_traj is None else src_grad_f_traj[:, traj_idx].detach().cpu(),
                        src_grad_l_traj=None if src_grad_l_traj is None else src_grad_l_traj[:, traj_idx].detach().cpu(),
                        conv_grad_f_traj=None if conv_grad_f_traj is None else conv_grad_f_traj[:, traj_idx].detach().cpu(),
                        conv_grad_l_traj=None if conv_grad_l_traj is None else conv_grad_l_traj[:, traj_idx].detach().cpu(),
                        light_grad_f_traj=None if light_grad_f_traj is None else light_grad_f_traj[:, traj_idx].detach().cpu(),
                        light_grad_l_traj=None if light_grad_l_traj is None else light_grad_l_traj[:, traj_idx].detach().cpu(),
                        src_z_traj=None if src_z_traj is None else src_z_traj[:, traj_idx].detach().cpu(),
                        conv_z_traj=None if conv_z_traj is None else conv_z_traj[:, traj_idx].detach().cpu(),
                        light_z_traj=None if light_z_traj is None else light_z_traj[:, traj_idx].detach().cpu(),
                        src_grad_traj=None if src_grad_traj is None else src_grad_traj[:, traj_idx].detach().cpu(),
                        conv_grad_traj=None if conv_grad_traj is None else conv_grad_traj[:, traj_idx].detach().cpu(),
                        light_grad_traj=None if light_grad_traj is None else light_grad_traj[:, traj_idx].detach().cpu(),
                        amp_a_traj=None if amp_a_traj is None else amp_a_traj[:, traj_idx].detach().cpu(),
                        amp_b_traj=None if amp_b_traj is None else amp_b_traj[:, traj_idx].detach().cpu(),
                        amp_a_pre_traj=None if amp_a_pre_traj is None else amp_a_pre_traj[:, traj_idx].detach().cpu(),
                        amp_b_pre_traj=None if amp_b_pre_traj is None else amp_b_pre_traj[:, traj_idx].detach().cpu(),
                        amp_a_post_traj=None if amp_a_post_traj is None else amp_a_post_traj[:, traj_idx].detach().cpu(),
                        amp_b_post_traj=None if amp_b_post_traj is None else amp_b_post_traj[:, traj_idx].detach().cpu(),
                        chi2_aux_traj=None if chi2_aux_traj is None else chi2_aux_traj[:, traj_idx].detach().cpu(),
                        chi2_final_traj=None if chi2_final_traj is None else chi2_final_traj[:, traj_idx].detach().cpu(),
                        nvalid_aux_traj=None if nvalid_aux_traj is None else nvalid_aux_traj[:, traj_idx].detach().cpu(),
                        nvalid_final_traj=None if nvalid_final_traj is None else nvalid_final_traj[:, traj_idx].detach().cpu(),
                        source_fov=float(operator.source_fov),
                        source_grid_center=(
                            float(operator.geometry.source_center_x),
                            float(operator.geometry.source_center_y),
                        ),
                        inference_mode=inference_mode,
                        bands=getattr(args.task.operator, "bands", ["i"]),
                        source_plane_labels=(
                            [f"source plane {idx + 1}" for idx in range(int(getattr(operator, "source_plane_count", 1)))]
                            if bool(getattr(operator, "source_planes_enabled", False)) and int(getattr(operator, "source_plane_count", 1)) > 1
                            else None
                        ),
                        video_bands=getattr(args.task.operator, "video_bands", None),
                        allband_only=output_policy.trajectory.video_allband_only,
                        observation_mode=observation_mode,
                        valid_pixel_mask=(
                            None
                            if getattr(operator, "valid_pixel_mask", None) is None
                            else operator.valid_pixel_mask[global_idx].detach().cpu()
                        ),
                        display_y_n=video_display_y.detach().cpu(),
                        display_valid_pixel_mask=(
                            None
                            if video_display_valid is None
                            else video_display_valid.detach().cpu()
                        ),
                        y_hat_full_traj=None if y_hat_full_traj_this is None else y_hat_full_traj_this.detach().cpu(),
                        y_hat_aux_full_traj=None if y_hat_aux_full_traj_this is None else y_hat_aux_full_traj_this.detach().cpu(),
                        y_hat_source_only_full_traj=None if y_hat_source_only_full_traj_this is None else y_hat_source_only_full_traj_this.detach().cpu(),
                        y_hat_source_only_aux_full_traj=None if y_hat_source_only_aux_full_traj_this is None else y_hat_source_only_aux_full_traj_this.detach().cpu(),
                        likelihood_sigma_ratio_traj=(
                            None
                            if likelihood_sigma_ratio_traj_this is None
                            else likelihood_sigma_ratio_traj_this.detach().cpu()
                        ),
                    )

                _postprocess(
                    f"trajectory_video.run{logical_run_id:04d}.{sample_tag}",
                    _render_sample_trajectory_video,
                )

    raw_src_all = torch.cat(raw_src_list, dim=0) if return_raw and raw_src_list else None
    raw_conv_all = torch.cat(raw_conv_list, dim=0) if return_raw and raw_conv_list else None
    raw_light_all = torch.cat(raw_light_list, dim=0) if return_raw and raw_light_list else None
    runtime_profiler.checkpoint(
        "sample_in_batch.complete",
        output_batches=len(src_samples_list),
    )
    if runtime_profiler.enabled:
        if runtime_profile_label is None:
            runtime_dir = root / "diagnostics" / "runtime" / f"run{int(run_id):04d}"
        else:
            runtime_dir = root / "diagnostics" / "runtime" / str(runtime_profile_label)
        runtime_paths = _postprocess(
            "runtime_profiler_report",
            _save_runtime_profile_outputs,
            runtime_dir,
            default=None,
        )
        if runtime_paths is not None:
            runtime_path, runtime_text_path = runtime_paths
            print(
                f"[runtime-profiler] saved {runtime_path} and {runtime_text_path}",
                flush=True,
            )

    if return_raw:
        return src_samples_all, conv_samples_all, light_samples_all, trajs_merged, raw_src_all, raw_conv_all, raw_light_all, amp_a_all, amp_b_all
    return src_samples_all, conv_samples_all, light_samples_all, trajs_merged, amp_a_all, amp_b_all


def _first_config_path(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple, ListConfig)):
        return None if len(value) == 0 else str(value[0])
    return str(value)


def _default_lens_light_mge_cache_base(args, dataset):
    """Resolve the historical dataset-adjacent regularizer cache base."""
    meta = getattr(dataset, "meta", None)
    if isinstance(meta, dict):
        if bool(getattr(dataset, "is_reconstruction_replay_dataset", False)):
            root = meta.get("reference_root")
            if root:
                return Path(str(root)) / "lens_light_mge_cache"
        image_path = _first_config_path(meta.get("image_paths"))
        if image_path:
            return Path(image_path).expanduser().resolve().parent / "lens_light_mge_cache"
    data_cfg = getattr(args, "data", None)
    for field in ("lens_light_root", "kappa_root", "source_root"):
        value = getattr(data_cfg, field, None) if data_cfg is not None else None
        path = _first_config_path(value)
        if path:
            p = Path(path).expanduser().resolve()
            return (p.parent if p.suffix else p) / "lens_light_mge_cache"
    return None


def _explicit_mge_cache_root(args):
    cfg = getattr(args, "mge_cache", None)
    value = _cfg_get(cfg, "root", None)
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return None
    return Path(str(value)).expanduser().resolve()


def _lens_light_mge_cache_directory(args, dataset):
    """Resolve the schema-namespaced regularizer-MGE sidecar directory."""
    explicit = _explicit_mge_cache_root(args)
    if explicit is not None:
        return explicit / "regularizer" / PROFILE_CACHE_SCHEMA
    base = _default_lens_light_mge_cache_base(args, dataset)
    return None if base is None else Path(base) / PROFILE_CACHE_SCHEMA


def _lens_light_amplitude_mge_cache_directory(args, dataset):
    """Resolve the schema-namespaced amplitude-MGE sidecar directory."""
    explicit = _explicit_mge_cache_root(args)
    if explicit is not None:
        return explicit / "amplitude" / AMPLITUDE_MGE_CACHE_SCHEMA
    base = _default_lens_light_mge_cache_base(args, dataset)
    if base is None:
        return None
    return Path(base).parent / "lens_light_amplitude_mge_cache" / AMPLITUDE_MGE_CACHE_SCHEMA


@hydra.main(version_base="1.3", config_path="configs", config_name="default.yaml")
def main(args):
    source_planes = OmegaConf.select(args, "task.operator.source_planes", default={}) or {}
    multi_source = bool(source_planes.get("enabled", False)) and len(
        source_planes.get("source_redshifts", []) or []
    ) > 1
    if str(args.data.name) == "fits_observation" and not multi_source:
        validate_production_mass_windows(getattr(args, "production", None))
    from utils.mock_powerlaw import bind_candidate
    powerlaw_context = bind_candidate(args, repo_root=Path(__file__).resolve().parent)
    run_output_mode = _resolve_run_output_mode(args)
    checkpoint_enabled, checkpoint_resume, checkpoint_incompatible_policy, checkpoint_finalize_only = _resolve_checkpoint_policy(
        args, run_output_mode=run_output_mode
    )
    output_policy = resolve_output_artifact_policy(args)
    stage_batch_sizes = resolve_stage_batch_sizes(
        getattr(args, "run_execution", None), logical_batch_size=int(args.batch_size)
    )
    parallel_context = resolve_parallel_run_context(
        getattr(args, "run_execution", None),
        num_runs=int(args.num_runs),
    )
    if parallel_context.enabled and torch.cuda.is_available():
        torch.cuda.set_device(int(parallel_context.local_rank))
    initialize_parallel_process_group(parallel_context)

    repro_cfg = configure_runtime_reproducibility(
        cudnn_deterministic=bool(args.reproducibility.cudnn_deterministic),
        cudnn_benchmark=bool(args.reproducibility.cudnn_benchmark),
    )
    inference_randomness_policy = resolve_inference_randomness_policy(args.reproducibility)
    seed_all(args.seed, cuda_all_devices=not parallel_context.enabled)
    print(
        "[reproducibility] "
        f"base_seed={int(args.seed)} "
        f"cudnn_deterministic={repro_cfg['cudnn_deterministic']} "
        f"cudnn_benchmark={repro_cfg['cudnn_benchmark']} "
        f"inference_randomness={inference_randomness_policy} "
        "strict_deterministic_algorithms=False",
        flush=True,
    )
    device = torch.device(
        f"cuda:{parallel_context.local_rank}"
        if torch.cuda.is_available() and parallel_context.enabled
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(
        f"Using device: {device}"
        + (
            f" [parallel rank={parallel_context.rank}/{parallel_context.world_size}, "
            f"global_runs={list(parallel_context.run_ids)}]"
            if parallel_context.enabled
            else ""
        ),
        flush=True,
    )
    setproctitle.setproctitle(args.name)
    print(yaml.dump(OmegaConf.to_container(args, resolve=True), indent=4), flush=True)
    print(
        f"[run-output] mode={run_output_mode} "
        f"checkpoint={checkpoint_enabled} "
        f"resume={checkpoint_resume} "
        f"finalize_only={checkpoint_finalize_only} "
        f"incompatible_policy={checkpoint_incompatible_policy}",
        flush=True,
    )
    print(
        f"[run-execution] configured batch_size={int(args.batch_size)} "
        f"daps_batch_size={int(stage_batch_sizes.daps)} "
        f"pnpdm_batch_size={int(stage_batch_sizes.pnpdm)}",
        flush=True,
    )

    prepared_root_spec = _cfg_get(getattr(args, "mock_precomputed_inputs", None), "root", None)
    geometry_mode = observation_geometry_mode(args)
    if prepared_root_spec is not None and geometry_mode == "match_resolved_measurement":
        raise ValueError("prepared mock input replay cannot use observation-driven geometry")
    if geometry_mode == "match_resolved_measurement":
        dataset = get_dataset(**args.data)
        apply_resolved_observation_geometry(args, dataset)
        print(
            "[observation geometry] "
            f"mode=match_resolved_measurement image_pixels={int(args.task.operator.pixels)} "
            f"image_fov={float(args.task.operator.image_fov):.6f} "
            f"kappa_fov={float(args.task.operator.kappa_fov):.6f} "
            f"lens_light_fov={float(args.task.operator.lens_light_fov):.6f}",
            flush=True,
        )
        operator = get_operator(**args.task.operator)
    else:
        operator = get_operator(**args.task.operator)
        # READY has already certified the physical inputs: inference does not
        # open the source/lens catalogues or construct a second mock dataset.
        dataset = None if prepared_root_spec is not None else get_dataset(**args.data)
    mock_operator, separate_mock_operator = build_mock_operator_from_task_config(args.task, operator)
    is_observation_dataset = bool(getattr(dataset, "is_observation_dataset", False))
    is_reconstruction_replay_dataset = bool(
        getattr(dataset, "is_reconstruction_replay_dataset", False)
    )
    if is_observation_dataset or is_reconstruction_replay_dataset:
        from utils.observation_arc_mask import bind_observation_arc_mask
        bind_observation_arc_mask(operator, dataset)
        operator.set_observation_spatial_context(
            getattr(dataset, "observation_spatial_context", None)
        )
        if hasattr(operator, "set_observation_center_metadata"):
            operator.set_observation_center_metadata(getattr(dataset, "meta", None))
    if is_observation_dataset:
        if bool(getattr(operator, "source_planes_enabled", False)):
            masks = getattr(dataset, "source_plane_forbidden_masks", None)
            if masks is None:
                raise ValueError(
                    "task.operator.source_planes.enabled=true requires data.source_plane_forbidden_mask_paths"
                )
            operator.set_source_plane_forbidden_masks(masks)
    if hasattr(operator, "set_lens_light_regularizer_mge_cache_directory"):
        operator.set_lens_light_regularizer_mge_cache_directory(
            _lens_light_mge_cache_directory(args, dataset)
        )
    if hasattr(operator, "set_lens_light_amplitude_mge_cache_directory"):
        operator.set_lens_light_amplitude_mge_cache_directory(
            _lens_light_amplitude_mge_cache_directory(args, dataset)
        )

    mge_cache_cfg = getattr(args, "mge_cache", None)
    mge_cache_policy = str(_cfg_get(mge_cache_cfg, "policy", "prefer") or "prefer").strip().lower()
    mge_cache_lookup = str(_cfg_get(mge_cache_cfg, "lookup", "content") or "content").strip().lower()
    mge_cache_index = None
    if mge_cache_lookup == "manifest_index":
        explicit_cache_root = _explicit_mge_cache_root(args)
        if explicit_cache_root is None:
            raise ValueError(
                "mge_cache.lookup='manifest_index' requires an explicit mge_cache.root"
            )
        mge_cache_index = load_mge_cache_index(explicit_cache_root)
        print(
            "[mge-cache-index] "
            f"root={explicit_cache_root} samples={len(mge_cache_index.samples)} "
            f"manifests={len(mge_cache_index.manifest_paths)} "
            f"policy={mge_cache_policy} lookup={mge_cache_lookup}",
            flush=True,
        )
    if hasattr(operator, "set_lens_light_mge_cache_lookup"):
        operator.set_lens_light_mge_cache_lookup(
            mge_cache_index, policy=mge_cache_policy, lookup=mge_cache_lookup
        )

    prepared_mock_root = prepared_root_spec
    prepared_mock_root = None if prepared_mock_root is None else Path(str(prepared_mock_root)).expanduser().resolve()
    if prepared_mock_root is not None and (mge_cache_lookup != "manifest_index" or mge_cache_policy != "require"):
        raise ValueError("mock_precomputed_inputs.root requires mge_cache.lookup=manifest_index and policy=require")

    psf_path = getattr(args.data, "psf_path", None)
    if psf_path is not None:
        psf = load_psf_tensor_from_path(psf_path, device=operator.device, dtype=torch.float32)
        operator.psf = psf
        operator._psf_is_custom = True
        if separate_mock_operator:
            mock_psf = psf.to(device=mock_operator.device)
            mock_operator.psf = mock_psf
            mock_operator._psf_is_custom = True
        print(f"Loaded custom PSF from {psf_path} with shape {psf.shape}", flush=True)

    observation_mode = bool(getattr(dataset, "is_observation_dataset", False))
    reconstruction_replay_mode = bool(
        getattr(dataset, "is_reconstruction_replay_dataset", False)
    )
    if (getattr(getattr(operator, "observation_center", None), "mode", None) == "mock_gt_lens_light"
            and (observation_mode or reconstruction_replay_mode)):
        raise ValueError("mock_gt_lens_light observation centre is only supported for ordinary mocks")
    sample_chunk_child = bool(
        _cfg_get(getattr(args, "run_execution", None), "sample_chunk_child", False)
    )
    if sample_chunk_child and parallel_context.enabled:
        raise ValueError(
            "run_execution.sample_chunk_child=true is owned by the independent "
            "ordinary-mock chunk launcher and cannot be combined with torchrun "
            "logical-run sharding."
        )
    if sample_chunk_child and (observation_mode or reconstruction_replay_mode):
        raise ValueError(
            "run_execution.sample_chunk_child=true supports only ordinary independent "
            "mock datasets. Observation and reconstruction-replay workloads must use "
            "logical-run sharding instead."
        )
    if reconstruction_replay_mode and separate_mock_operator:
        raise ValueError(
            "reconstruction_replay currently requires task.mock_operator.enabled=false; "
            "the saved reference fields use the inference geometry."
        )

    validate_synthetic_lensed_source_mask_runtime_contract(
        operator,
        observation_mode=observation_mode,
        reconstruction_replay_mode=reconstruction_replay_mode,
    )

    source_redshift = None
    lens_redshift = None
    eval_mask = None
    gt_substructure_result = None
    substructure_control_measurement = None
    substructure_measurement_injected = None
    substructure_sigma = None
    substructure_eval_mask = None
    substructure_diagnostic_operator = None
    substructure_source_physical = None
    substructure_er_evaluation_metadata = None
    trajectory_gt_source_amp = None
    trajectory_gt_lens_amp = None
    lensed_source_mask_bundle = None
    mass_center_yx = None
    light_center_yx = None
    light_center_metadata = None
    reviewed_light_exclusion_mask = None
    mock_gt_external_source_light = None
    mock_gt_external_source_light_normalized = None
    mock_gt_external_source_light_amplitude = None
    mock_gt_external_source_light_fov = None
    mock_gt_external_source_light_metadata = None
    mock_gt_external_lens_light = None
    mock_gt_external_lens_light_normalized = None
    mock_gt_external_lens_light_amplitude = None
    mock_gt_external_lens_light_fov = None
    mock_gt_external_lens_light_metadata = None
    powerlaw_truth = None
    mock_measurement_selection_records = None
    mock_measurement_selection_config = None
    mock_curation_state = None
    mock_curation_rows = None
    mock_noise_config = None
    mock_noise_parameters = None
    mock_randomness_cfg = getattr(args, "mock_randomness", None)
    mock_randomness_policy = resolve_mock_randomness_policy(mock_randomness_cfg)
    mock_randomness_base_seed = resolve_mock_randomness_base_seed(
        mock_randomness_cfg, fallback_seed=int(args.seed)
    )
    if observation_mode:
        total_number = int(args.batch_size)
        if total_number < 1:
            raise ValueError(f"batch_size must be >= 1 in observation mode, got {args.batch_size}")
        source, convergence, lens_light, y_n, sigma, eval_mask, source_redshift, lens_redshift, obs_meta = _unpack_observation_block(
            dataset.get_observation_block(args.start_idx, total_number)
        )
        source = source.to(operator.device)
        convergence = convergence.to(operator.device)
        y_n = y_n.to(operator.device)
        sigma = sigma.to(operator.device)
        eval_mask = None if eval_mask is None else eval_mask.to(operator.device)
        source_redshift = _ensure_redshift_batch(source_redshift, total_number, operator.device)
        lens_redshift = _ensure_redshift_batch(lens_redshift, total_number, operator.device)
        lens_light = None if lens_light is None else lens_light.to(operator.device)
        operator.validate_tensor_geometry(
            image=y_n,
            source=source,
            convergence=convergence,
            lens_light=lens_light,
            context="observation",
        )
        gt_source_amp = torch.ones((total_number, source.shape[1], 1, 1), device=operator.device)
        lens_amp_channels = int(lens_light.shape[1]) if lens_light is not None else int(operator.num_bands)
        gt_lens_amp = torch.ones((total_number, lens_amp_channels, 1, 1), device=operator.device)
        y = y_n.clone()
        likelihood_summary = configure_observation_likelihood(
            operator=operator,
            config=getattr(args, "observation_likelihood", None),
            dataset=dataset,
            measurement=y_n,
            sigma=sigma,
            valid_pixel_mask=eval_mask,
            observation_meta=obs_meta,
        )
        lensed_source_mask_bundle = None
        print("Observation mode enabled.", flush=True)
        print(f"Observation likelihood: {likelihood_summary}", flush=True)
        print(f"Observation meta: {obs_meta}", flush=True)
    elif reconstruction_replay_mode:
        total_number = int(args.num_images)
        if total_number < 1:
            raise ValueError(f"num_images must be >= 1 in reconstruction replay mode, got {args.num_images}")
        replay = prepare_reconstruction_replay_batch(
            dataset=dataset,
            operator=operator,
            start=int(args.start_idx),
            count=total_number,
            seed=int(args.seed),
            substructure_config=getattr(getattr(args, "task", None), "substructure", None),
        )
        source = replay["source"]
        convergence = replay["convergence"]
        lens_light = replay["lens_light"]
        y = replay["y"]
        y_n = replay["y_n"]
        sigma = replay["sigma"]
        eval_mask = replay["eval_mask"]
        source_redshift = replay["source_redshift"]
        lens_redshift = replay["lens_redshift"]
        lensed_source_mask_bundle = replay["lensed_source_mask_bundle"]
        gt_source_amp = replay["source_amplitude"]
        gt_lens_amp = replay["lens_light_amplitude"]
        trajectory_gt_source_amp = replay.get("reference_source_amplitude")
        trajectory_gt_lens_amp = replay.get("reference_lens_light_amplitude")
        use_lens_light = lens_light is not None
        source_gt_eval_inference = source
        lens_light_gt_eval = lens_light
        obs_meta = replay["meta"]
        gt_substructure_result = replay["substructure_result"]
        substructure_er_evaluation_metadata = (
            None
            if gt_substructure_result is None
            else gt_substructure_result.metadata
        )
        substructure_control_measurement = replay["y_control"]
        substructure_measurement_injected = y
        substructure_sigma = sigma
        substructure_eval_mask = eval_mask
        substructure_diagnostic_operator = operator
        substructure_source_physical = source
        print("Reconstruction replay mode enabled.", flush=True)
        print(f"Reconstruction replay meta: {obs_meta}", flush=True)
    elif prepared_mock_root is not None:
        if observation_mode or reconstruction_replay_mode:
            raise ValueError("prepared mock inputs are only available for ordinary mock inference")
        if run_output_mode == "mge_materialize":
            raise ValueError("materialization must construct its own inputs, not reload them")
        if separate_mock_operator or bool(getattr(getattr(args.task, "substructure", None), "enabled", False)):
            raise ValueError("prepared ordinary mock input replay does not support separate simulation/substructure operators")
        if external_source_light_source(getattr(args.task, "external_source_light", None)) == "mock_gt" or external_lens_light_source(getattr(args.task, "external_lens_light", None)) == "mock_gt":
            raise ValueError("prepared mock mode does not support external mock_gt likelihood ownership")
        total_number = int(args.num_images)
        payload, prepared, lensed_source_mask_bundle, mock_measurement_selection_records, prepared_path = load_prepared_mock_chunk(
            prepared_mock_root, start_idx=int(args.start_idx), count=total_number
        )
        from utils.mock_prepared_inputs import validate_prepared_mock_mge_contract
        validate_prepared_mock_mge_contract(
            payload, cache_root=_explicit_mge_cache_root(args),
            operator=operator, bundle_path=prepared_path,
        )
        def prepared_tensor(field):
            value = prepared[field]
            return None if value is None else torch.as_tensor(value, device=operator.device)
        source = prepared_tensor("source")
        convergence = prepared_tensor("convergence")
        lens_light = prepared_tensor("lens_light")
        source_redshift = prepared_tensor("source_redshift")
        lens_redshift = prepared_tensor("lens_redshift")
        gt_source_amp = prepared_tensor("source_amplitude")
        gt_lens_amp = prepared_tensor("lens_light_amplitude")
        trajectory_gt_source_amp = gt_source_amp
        trajectory_gt_lens_amp = gt_lens_amp
        y = prepared_tensor("clean_measurement")
        y_n = torch.as_tensor(payload["measurement"], device=operator.device)
        sigma = torch.as_tensor(payload["noise_sigma"], device=operator.device)
        source_gt_eval_inference = prepared_tensor("source_gt_evaluation")
        gt_y_source_only_ref_mock = prepared_tensor("source_only_measurement")
        operator.validate_tensor_geometry(
            source=source, convergence=convergence, lens_light=lens_light,
            image=y_n, context="certified_prepared_mock",
        )
        lens_light_gt_eval = None if lens_light is None else lens_light * gt_lens_amp
        use_lens_light = lens_light is not None and _as_lens_light_enabled(getattr(args.data, "load_lens_light", False))
        mass_center_yx = torch.as_tensor(payload["mass_center_yx"], device=operator.device)
        light_center_yx = torch.as_tensor(payload["light_center_yx"], device=operator.device)
        reviewed_light_exclusion_mask = torch.as_tensor(payload["reviewed_light_exclusion_mask"], device=operator.device)
        mock_curation_rows = list(payload.get("mock_curation_rows", []) or [])
        saved_noise_parameters = payload.get("mock_noise_parameters") or {}
        mock_noise_parameters = None if not saved_noise_parameters else {
            key: torch.as_tensor(value, device=operator.device)
            for key, value in saved_noise_parameters.items()
        }
        mock_measurement_selection_config = json.loads(
            (prepared_path.parent / "mock_measurement_selection.json").read_text(encoding="utf-8")
        )["config"]
        lensed_source_mask_bundle = lensed_source_mask_bundle.to(device=operator.device, dtype=source.dtype)
        operator.set_lens_light_mge_sample_curation(mock_curation_rows)
        operator.restore_observation_center_state(payload["observation_center"])
        operator.psf = torch.as_tensor(payload["psf"], device=operator.device)[:, None].contiguous()
        operator._psf_is_custom = True
        mock_noise_config = resolve_mock_noise_config(getattr(args, "mock_noise", None))
        if mock_noise_config.uses_variance_map:
            attach_mock_variance_map(operator, sigma=sigma)
        # Preserve the ordinary mock likelihood boundary: the synthetic source
        # validity mask belongs to its own consumers, not the likelihood.
        operator.valid_pixel_mask = None
        operator.gradient_mask = None
        print(f"[prepared-mock] consumed canonical materialization={prepared_path} global_ids=[{args.start_idx},{int(args.start_idx)+total_number})", flush=True)
    else:
        total_number = int(args.num_images)
        selection_cfg_raw = getattr(args, "mock_measurement_selection", None)
        selection_cfg = resolve_mock_measurement_selection_config(selection_cfg_raw)
        if selection_cfg.enabled:
            selected_mock = select_mock_measurement_block(
                dataset=dataset,
                mock_operator=mock_operator,
                start_idx=int(args.start_idx),
                count=total_number,
                config=selection_cfg_raw,
                population_config=getattr(args, "mock_population", None),
                randomness_base_seed=int(mock_randomness_base_seed),
            )
            source = selected_mock["source"]
            convergence = selected_mock["convergence"]
            lens_light = selected_mock["lens_light"]
            source_redshift = selected_mock["source_redshift"]
            lens_redshift = selected_mock["lens_redshift"]
            mock_measurement_selection_records = selected_mock["records"]
            mock_measurement_selection_config = selected_mock["config"]
            mock_curation_state = load_mock_curation_registry(
                getattr(args, "mock_precompute_curation", None),
                repo_root=Path(__file__).resolve().parent,
            )
            if mock_curation_state["enabled"]:
                mock_curation_rows = resolve_mock_curation_rows(
                    records=mock_measurement_selection_records,
                    state=mock_curation_state,
                )
            replacement_count = sum(
                int(record["lens_replacement_count"]) > 0
                for record in mock_measurement_selection_records
            )
            retried_source_count = sum(
                int(record["source_attempt_count"]) > 1
                for record in mock_measurement_selection_records
            )
            print(
                "Mock measurement selection accepted "
                f"{total_number}/{total_number} systems with "
                f"R_E >= {selection_cfg.minimum_einstein_radius_arcsec:g} arcsec and "
                f">= {selection_cfg.minimum_lensed_source_components} significant lensed-source components; "
                f"source-retried={retried_source_count}, lens-replaced={replacement_count}.",
                flush=True,
            )
        else:
            mock_curation_state = load_mock_curation_registry(
                getattr(args, "mock_precompute_curation", None),
                repo_root=Path(__file__).resolve().parent,
            )
            if mock_curation_state["enabled"]:
                raise ValueError(
                    "mock_precompute_curation requires mock_measurement_selection.enabled=true "
                    "so accepted lens stream identity is explicit"
                )
            source, convergence, lens_light, source_redshift, lens_redshift = _unpack_mock_block(
                dataset.get_block(args.start_idx, total_number)
            )
        source = source.to(operator.device)
        convergence = convergence.to(operator.device)
        lens_light = None if lens_light is None else lens_light.to(operator.device)
        operator.validate_tensor_geometry(
            convergence=convergence,
            lens_light=lens_light,
            context="inference_fixed_lens",
        )
        source_redshift = _ensure_redshift_batch(source_redshift, total_number, operator.device)
        lens_redshift = _ensure_redshift_batch(lens_redshift, total_number, operator.device)
        load_lens_light = getattr(args.data, "load_lens_light", False)
        use_lens_light = (lens_light is not None) and _as_lens_light_enabled(load_lens_light)
        selected_population_source_amp = (
            None if not selection_cfg.enabled else selected_mock.get("source_amplitude")
        )
        selected_population_lens_amp = (
            None if not selection_cfg.enabled else selected_mock.get("lens_light_amplitude")
        )
        if selected_population_source_amp is not None:
            gt_source_amp = selected_population_source_amp.to(operator.device)
            gt_lens_amp = selected_population_lens_amp.to(operator.device)
        else:
            gt_source_amp, gt_lens_amp = _sample_gt_amplitudes(
                total_number,
                operator.device,
                args=args,
                observation_mode=False,
                has_light=use_lens_light,
                channels=source.shape[1],
                global_start_index=int(args.start_idx),
                randomness_policy=mock_randomness_policy,
                randomness_base_seed=mock_randomness_base_seed,
            )
        trajectory_gt_source_amp = gt_source_amp
        trajectory_gt_lens_amp = gt_lens_amp
        source_mock_physical = source * gt_source_amp

        mock_noise_config = resolve_mock_noise_config(getattr(args, "mock_noise", None))
        print(
            f"[mock-randomness] policy={mock_randomness_policy} "
            f"base_seed={mock_randomness_base_seed} "
            f"process_seed={int(args.seed)} "
            f"global_indices=[{int(args.start_idx)},{int(args.start_idx) + int(total_number)})",
            flush=True,
        )
        if mock_noise_config.uses_variance_map:
            mock_noise_param_generator = None
            if mock_randomness_policy == "legacy_device_stream":
                mock_noise_param_generator = torch.Generator(device=mock_operator.device)
                mock_noise_param_generator.manual_seed(
                    derive_auxiliary_seed(int(args.seed), "mock_noise_parameters", int(args.start_idx))
                )
            mock_noise_parameters = sample_mock_noise_parameters(
                total_number,
                config=mock_noise_config,
                device=mock_operator.device,
                dtype=source.dtype,
                generator=mock_noise_param_generator,
                randomness_policy=mock_randomness_policy,
                base_seed=mock_randomness_base_seed,
                global_sample_indices=range(int(args.start_idx), int(args.start_idx) + int(total_number)),
            )
        source_gt_eval_inference = resample_centered_field_to_fov(
            source_mock_physical,
            source_fov_arcsec=float(mock_operator.source_fov),
            target_pixels=int(operator.src_pixels),
            target_fov_arcsec=float(operator.source_fov),
        )
        if (
            int(mock_operator.src_pixels) != int(operator.src_pixels)
            or abs(float(mock_operator.source_fov) - float(operator.source_fov)) > 1.0e-12
        ):
            print(
                "Resampled simulation GT source for inference-domain evaluation: "
                f"mock=({mock_operator.src_pixels} px, {mock_operator.source_fov:g} arcsec) -> "
                f"inference=({operator.src_pixels} px, {operator.source_fov:g} arcsec).",
                flush=True,
            )
        lens_light_gt_eval = (lens_light * gt_lens_amp) if use_lens_light else None

        mock_source = source.to(mock_operator.device)
        mock_convergence = convergence.to(mock_operator.device)
        mock_lens_light = None if lens_light is None else lens_light.to(mock_operator.device)
        mock_operator.validate_tensor_geometry(
            source=mock_source,
            convergence=mock_convergence,
            lens_light=mock_lens_light,
            context="mock_generation" if separate_mock_operator else "mock",
        )
        source_mock_eval = source_mock_physical.to(mock_operator.device)
        convergence_mock_eval = convergence.to(mock_operator.device)
        lens_light_mock_eval = None if lens_light_gt_eval is None else lens_light_gt_eval.to(mock_operator.device)

        mock_substructure = prepare_mock_substructure_fields(
            source_physical=source_mock_eval,
            convergence_mock=convergence_mock_eval,
            lens_light_mock_physical=lens_light_mock_eval,
            lens_light_gt_amplitude=(gt_lens_amp.to(mock_operator.device) if use_lens_light else None),
            mock_operator=mock_operator,
            inference_operator=operator,
            config=getattr(getattr(args, "task", None), "substructure", None),
            mock_noise_config=mock_noise_config,
            mock_noise_parameters=mock_noise_parameters,
            global_sample_indices=range(
                int(args.start_idx), int(args.start_idx) + int(total_number)
            ),
            curation_rows=mock_curation_rows,
        )
        mass_center_yx = mock_substructure.get("mass_center_yx")
        if use_lens_light and mock_substructure.get("lens_light_host_physical") is not None:
            light_center_config = resolve_mock_light_center_config(
                getattr(args, "mock_light_center", None)
            )
            light_resolution = resolve_mock_light_centers(
                clean_lens_light=mock_substructure["lens_light_host_physical"],
                curation_rows=mock_curation_rows,
                search_radius_pixels=light_center_config.search_radius_pixels,
                smoothing_sigma_pixels=light_center_config.smoothing_sigma_pixels,
            )
            light_center_yx = light_resolution.center_yx
            reviewed_light_exclusion_mask = light_resolution.exclusion_mask
            light_center_metadata = light_resolution.metadata
        if mock_curation_rows:
            if mass_center_yx is None or light_center_yx is None:
                raise RuntimeError(
                    "enabled mock curation requires both resolved mass and light centres"
                )
            mock_curation_rows = attach_resolved_centers(
                mock_curation_rows,
                mass_centers_yx=mass_center_yx,
                light_centers_yx=light_center_yx,
                light_center_metadata=light_center_metadata,
            )
            for record, curation in zip(mock_measurement_selection_records, mock_curation_rows):
                record["curation_mass_center_action"] = curation["mass_center"].get("action", "default")
                record["curation_mass_center_scope"] = curation["mass_center"].get("scope")
                record["curation_light_center_action"] = curation["light_center"].get("action", "default")
                record["curation_light_center_scope"] = curation["light_center"].get("scope")
                record["curation_regularizer_action"] = curation["regularizer_mge"].get("action", "default")
                record["curation_amplitude_action"] = curation["amplitude_mge"].get("action", "default")
                record["curation_audit_action"] = curation["audit_acceptance"].get("action", "default")
        if hasattr(operator, "set_lens_light_mge_sample_curation"):
            operator.set_lens_light_mge_sample_curation(mock_curation_rows)
        mass_center_metadata = mock_substructure.get("mass_center_metadata")
        if isinstance(mass_center_metadata, dict):
            peak_exclusion = mass_center_metadata.get("mock_mass_center_peak_exclusion")
            if isinstance(peak_exclusion, dict) and peak_exclusion.get("applied_global_sample_ids"):
                print(
                    "[mock-mass-center-peak-exclusion] "
                    f"sample_ids={peak_exclusion.get('applied_global_sample_ids')} "
                    f"radius_inference_px={peak_exclusion.get('radius_inference_kappa_pixels')} "
                    f"radius_mock_px={peak_exclusion.get('radius_mock_kappa_pixels')} "
                    f"details={peak_exclusion.get('applied')}",
                    flush=True,
                )
        if mock_substructure["enabled"]:
            host_geometry = mock_substructure["result"].metadata
            print(
                "[mock-host-geometry] "
                f"center_policy={mass_center_metadata.get('mock_mass_center_policy', 'explicit')} "
                f"search_radius_arcsec={mass_center_metadata.get('mock_mass_center_search_radius_arcsec')} "
                f"centers_yx={host_geometry.get('lens_center_yx_image_by_sample')} "
                f"offsets_from_image_center_px={host_geometry.get('lens_center_offset_from_image_center_pixels_by_sample')} "
                f"host_er_arcsec={host_geometry.get('host_einstein_radius_fixed_host_center_arcsec')} "
                f"central_radius_er={host_geometry.get('central_radius_er_by_sample')}",
                flush=True,
            )
            convergence_mock_eval = mock_substructure["convergence_mock"]
            lens_light_mock_eval = mock_substructure["lens_light_mock_physical"]
            convergence = mock_substructure["convergence_inference"].to(operator.device)
            lens_light = (
                None
                if mock_substructure["lens_light_inference_normalized"] is None
                else mock_substructure["lens_light_inference_normalized"].to(operator.device)
            )
            use_lens_light = lens_light_mock_eval is not None
            lens_light_gt_eval = None if lens_light is None else lens_light * gt_lens_amp
            gt_substructure_result = mock_substructure["result"]
            substructure_er_evaluation_metadata = mock_substructure[
                "einstein_radius_evaluation_metadata"
            ]
            substructure_control_measurement = mock_substructure["measurement_control_clean"]
            substructure_sigma = mock_substructure["sigma"]
            substructure_eval_mask = mock_substructure["valid_pixel_mask"]
            substructure_diagnostic_operator = mock_operator
            substructure_source_physical = source_mock_eval

        with torch.no_grad():
            gt_y_source_only_ref_mock = mock_operator.forward(
                source_mock_eval,
                convergence_mock_eval,
                gt_input=True,
                mock_gt_already_scaled=True,
            )
        if use_lens_light:
            # source_mock_eval, convergence_mock_eval, and lens_light_mock_eval are physical target maps.
            # Keep gt_input=True so the operator does not decode them as diffusion latents, and mock_gt_already_scaled=True so inference amplitudes are not applied a second time.
            y_mock = mock_operator.forward_with_lens_light(
                source_mock_eval,
                convergence_mock_eval,
                lens_light_mock_eval,
                gt_input=True,
                mock_gt_already_scaled=True,
            )
        else:
            y_mock = gt_y_source_only_ref_mock
        if mock_noise_config is not None and mock_noise_config.uses_variance_map:
            mock_noise_draw_generator = None
            if mock_randomness_policy == "legacy_device_stream":
                mock_noise_draw_generator = torch.Generator(device=mock_operator.device)
                mock_noise_draw_generator.manual_seed(
                    derive_auxiliary_seed(int(args.seed), "mock_noise_realization", int(args.start_idx))
                )
            mock_noise_realization = realize_mock_measurement(
                y_mock,
                config=mock_noise_config,
                parameters=mock_noise_parameters,
                generator=mock_noise_draw_generator,
                randomness_policy=mock_randomness_policy,
                base_seed=mock_randomness_base_seed,
                global_sample_indices=range(int(args.start_idx), int(args.start_idx) + int(total_number)),
            )
            y_mock_n = mock_noise_realization["measurement"]
            sigma_mock = mock_noise_realization["sigma"]
        else:
            y_mock_n, sigma_mock = mock_operator.measure(
                y_mock, operator=False, return_sigma=True
            )
        if powerlaw_context is not None:
            with torch.no_grad():
                gt_components = mock_operator.forward_measurement_components_with_amplitudes(
                    source_mock_eval, convergence_mock_eval, lens_light_mock_eval,
                    source_amplitude=1., lens_light_amplitude=1., gt_input=True)
            powerlaw_truth = dict(
                **powerlaw_context,
                arrays={key: value.detach().cpu().numpy().squeeze()
                        for key, value in dict(source=source_mock_eval, kappa=convergence_mock_eval,
                            lens_light=lens_light_mock_eval, measurement_clean=y_mock,
                            measurement=y_mock_n, sigma=sigma_mock,
                            source_pre_psf=gt_components["source_pre_psf"],
                            source_post_psf=gt_y_source_only_ref_mock).items()})
        y = y_mock.to(operator.device)
        y_n = y_mock_n.to(operator.device)
        sigma = sigma_mock.to(operator.device)
        if mock_noise_config is not None and mock_noise_config.uses_variance_map:
            attach_mock_variance_map(operator, sigma=sigma)
            if mock_operator is not operator:
                attach_mock_variance_map(mock_operator, sigma=sigma_mock)
            parameter_ranges = []
            for parameter_name, values in mock_noise_parameters.items():
                values = values.detach().cpu().reshape(-1)
                parameter_ranges.append(
                    f"{parameter_name}=[{float(values.min()):.6g},{float(values.max()):.6g}]"
                )
            cap_description = (
                f"intensity_clip={mock_noise_config.intensity_clip:g}"
                if mock_noise_config.mode == "fixed_plus_clipped_signal_gaussian" else "uncapped"
            )
            print("Mock signal-dependent noise: " + ", ".join(parameter_ranges)
                  + f", {cap_description}, tau_expected=1.", flush=True)
        if operator.synthetic_lensed_source_mask_config.enabled:
            mock_sample_ids = [
                "mock_%06d" % (int(args.start_idx) + index)
                for index in range(total_number)
            ]
            lensed_source_mask_bundle = build_materialized_lensed_source_mask_bundle(
                operator=mock_operator,
                source_only_image=gt_y_source_only_ref_mock,
                source_physical=source_mock_eval,
                convergence_host=mock_substructure["convergence_host_mock"],
                host_lens_light_physical=mock_substructure["lens_light_host_physical"],
                valid_pixel_mask=torch.ones_like(gt_y_source_only_ref_mock, dtype=torch.bool),
                noise_sigma=sigma_mock,
                sample_ids=mock_sample_ids,
                host_center_yx=mock_substructure["mass_center_yx"],
            ).to(device=operator.device, dtype=torch.float32)
            if mock_measurement_selection_records is not None and any(
                "target_log10_peak_contrast" in record
                for record in mock_measurement_selection_records
            ):
                arc_mask = lensed_source_mask_bundle.arc_pixels.to(
                    device=gt_y_source_only_ref_mock.device, dtype=torch.bool
                )
                lens_only_mock = y_mock - gt_y_source_only_ref_mock
                source_arc_flux = (gt_y_source_only_ref_mock * arc_mask).sum(dim=(1, 2, 3))
                lens_arc_flux = (lens_only_mock * arc_mask).sum(dim=(1, 2, 3))
                ratio = source_arc_flux / lens_arc_flux.clamp_min(1.0e-12)
                for sample_index, record in enumerate(mock_measurement_selection_records):
                    record["source_over_lens_arc_flux_ratio"] = float(
                        ratio[sample_index].detach().cpu()
                    )
        if gt_substructure_result is not None:
            substructure_measurement_injected = y_mock
            substructure_sigma = sigma_mock

        observation_center_spec = getattr(operator, "observation_center", None)
        if observation_center_spec is not None and observation_center_spec.mode == "mock_gt_lens_light":
            observation_curation = load_observation_curation(
                getattr(args, "mock_observation_center_curation", None), repo_root=Path(__file__).resolve().parent)
            if observation_curation["enabled"]:
                raise ValueError("GT-centred mocks cannot apply measurement-specific centre overrides; keep permanent lens curation enabled")
            if mge_cache_lookup == "manifest_index":
                operator.restore_indexed_observation_centres(
                    range(int(args.start_idx), int(args.start_idx) + total_number), y_n.shape[-2:])
                persisted = operator.resolved_observation_center_state()["center_yx"]
                if light_center_yx is None or not torch.equal(persisted, torch.as_tensor(light_center_yx).detach().cpu()):
                    raise ValueError("indexed GT observation centres differ from current reviewed light centres")
            else:
                operator.set_observation_center_from_mock_gt_light(y_n, light_center_yx=light_center_yx,
                    valid_pixel_mask=None if lensed_source_mask_bundle is None else lensed_source_mask_bundle.valid_pixel_mask,
                    reviewed_light_exclusion_mask=reviewed_light_exclusion_mask)
            print("[mock-observation-center] source=reviewed_gt_foreground_host", flush=True)
        if (
            observation_center_spec is not None
            and str(getattr(observation_center_spec, "mode", "")).strip().lower() == "data_center"
        ):
            try:
                if mge_cache_lookup == "manifest_index" and getattr(operator, "foreground_mask_policy", None) is not None:
                    operator.restore_indexed_observation_centres(
                        range(int(args.start_idx), int(args.start_idx) + total_number), y_n.shape[-2:])
                else:
                    operator.set_observation_center_from_measurement(
                        y_n,
                        valid_pixel_mask=None if lensed_source_mask_bundle is None else lensed_source_mask_bundle.valid_pixel_mask,
                        arc_exclusion_mask=None if lensed_source_mask_bundle is None else lensed_source_mask_bundle.arc_pixels,
                        reviewed_light_exclusion_mask=reviewed_light_exclusion_mask,
                        supplied_light_center_yx=light_center_yx,
                    )
                    observation_curation = load_observation_curation(
                        getattr(args, "mock_observation_center_curation", None),
                        repo_root=Path(__file__).resolve().parent,
                    )
                    if observation_curation["enabled"]:
                        if operator.foreground_mask_policy is None:
                            raise ValueError("reviewed campaign centres require an explicit foreground search policy")
                        # Reviewed coordinates explicitly override automated arc
                        # eligibility. Validity, companion exclusions and the
                        # image-centred search aperture remain absolute.
                        if mock_measurement_selection_records is None or lensed_source_mask_bundle is None:
                            raise ValueError("reviewed mock centres require canonical selection records and masks")
                        valid = lensed_source_mask_bundle.valid_pixel_mask.to(y_n.device).bool()
                        reviewed = torch.zeros_like(valid) if reviewed_light_exclusion_mask is None else reviewed_light_exclusion_mask.to(y_n.device).bool()
                        search = measurement_peak_mask(
                            y_n, mode=operator.measurement_peak_mode,
                            center_mode=operator.measurement_peak_center_mode,
                            center_x=operator.measurement_peak_center_x, center_y=operator.measurement_peak_center_y,
                            radius_pixels=operator.measurement_peak_radius_pixels,
                            radius_arcsec=operator.measurement_peak_radius_arcsec, image_fov=float(operator.image_fov),
                        ).expand_as(valid)
                        operator.restore_observation_center_state(apply_reviewed_centres(
                            observation_curation, centre_state=operator.resolved_observation_center_state(),
                            measurement=y_n, noise_sigma=sigma, valid=valid, reviewed=reviewed,
                            search=search, records=mock_measurement_selection_records,
                            sample_count=selection_cfg.global_sample_count or int(args.num_images),
                            base_seed=mock_randomness_base_seed,
                        ))
            except ValueError as exc:
                review = dict(getattr(operator, "_observation_center_metadata", {}) or {})
                review["failed_global_sample_ids"] = [
                    int(args.start_idx) + int(i) for i in review.get("failed_sample_indices", [])
                ]
                if not review["failed_global_sample_ids"]:
                    # A registry/cohort/identity failure invalidates this child
                    # materialization even when raw search itself succeeded.
                    review["failed_global_sample_ids"] = list(range(int(args.start_idx), int(args.start_idx) + total_number))
                review["error"] = str(exc)
                review_root = safe_dir(Path(args.save_dir) / args.name)
                (review_root / "observation_center_review.json").write_text(json.dumps(review, indent=2) + "\n")
                atomic_torch_save({
                    "status": "review_required", "review": review,
                    "measurement": y_n.detach().cpu(), "noise_sigma": sigma.detach().cpu(),
                    "light_center_yx": None if light_center_yx is None else light_center_yx.detach().cpu(),
                    "mask_bundle": None if lensed_source_mask_bundle is None else lensed_source_mask_bundle.to(device="cpu", dtype=torch.float32).state_dict(),
                    "reviewed_light_exclusion_mask": None if reviewed_light_exclusion_mask is None else reviewed_light_exclusion_mask.detach().cpu(),
                }, review_root / "observation_center_review_inputs.pt")
                raise ValueError(
                    f"Observation centre review required for global samples {review['failed_global_sample_ids']}; "
                    f"see {review_root / 'observation_center_review.json'}: {exc}"
                ) from exc
            center_state = operator.resolved_observation_center_state()
            center_batch = center_state["center_yx"]
            print(
                "[mock-observation-center] "
                f"source=bounded_measurement_peak samples={int(center_batch.shape[0])} "
                f"radius_pixels={getattr(operator, 'measurement_peak_radius_pixels', None)} "
                f"radius_arcsec={getattr(operator, 'measurement_peak_radius_arcsec', None)}",
                flush=True,
            )
        if external_source_light_source(getattr(args.task, "external_source_light", None)) == "mock_gt":
            # Use the authoritative inference-grid GT view.  Mock generation may
            # use a smaller source FOV than inference; the external likelihood
            # endpoint must cover the complete inference source footprint.
            mock_gt_external_source_light = source_gt_eval_inference.detach()
            mock_gt_external_source_light_amplitude = gt_source_amp.to(
                device=mock_gt_external_source_light.device,
                dtype=mock_gt_external_source_light.dtype,
            ).detach()
            mock_gt_external_source_light_normalized = (
                mock_gt_external_source_light / mock_gt_external_source_light_amplitude
            ).detach()
            mock_gt_external_source_light_fov = float(operator.source_fov)
            mock_gt_external_source_light_metadata = {
                "mock_gt_stage": "post_amplitude_inference_source_grid_pre_raytrace",
                "mock_gt_source_pixels": int(operator.src_pixels),
                "mock_gt_source_fov_arcsec": float(operator.source_fov),
                "mock_gt_native_source_pixels": int(mock_operator.src_pixels),
                "mock_gt_native_source_fov_arcsec": float(mock_operator.source_fov),
                "mock_gt_substructure_enabled": bool(mock_substructure["enabled"]),
            }

        if external_lens_light_source(getattr(args.task, "external_lens_light", None)) == "mock_gt":
            if lens_light_mock_eval is None:
                raise ValueError(
                    "task.external_lens_light.source=mock_gt requires mock lens light to be loaded "
                    "and present after mock/substructure preparation"
                )
            mock_gt_external_lens_light = lens_light_mock_eval.detach()
            mock_gt_external_lens_light_normalized = mock_substructure[
                "lens_light_mock_normalized"
            ].detach()
            mock_gt_external_lens_light_amplitude = gt_lens_amp.to(
                device=mock_gt_external_lens_light.device,
                dtype=mock_gt_external_lens_light.dtype,
            ).detach()
            mock_gt_external_lens_light_fov = float(mock_operator.lens_light_fov)
            expected_mock_light_shape = (
                int(mock_operator.lens_light_pixels),
                int(mock_operator.lens_light_pixels),
            )
            if tuple(lens_light_mock_eval.shape[-2:]) != expected_mock_light_shape:
                raise ValueError(
                    "Canonical mock GT lens-light tensor shape %s does not match mock operator "
                    "lens-light grid %s"
                    % (tuple(lens_light_mock_eval.shape[-2:]), expected_mock_light_shape)
                )
            mock_gt_external_lens_light_metadata = {
                "mock_gt_stage": "post_amplitude_post_substructure_pre_psf",
                "mock_gt_lens_light_pixels": int(mock_operator.lens_light_pixels),
                "mock_gt_lens_light_fov_arcsec": float(mock_operator.lens_light_fov),
                "mock_gt_substructure_enabled": bool(mock_substructure["enabled"]),
            }

        operator.valid_pixel_mask = None
        operator.gradient_mask = None

    gt_kappa_center_yx = None
    gt_lens_light_center_yx = None
    runtime_reviewed_light_exclusion_mask = None
    if (not observation_mode) and (not reconstruction_replay_mode):
        resolved_mock_center = (
            prepared_tensor("mass_center_inference") if prepared_mock_root is not None
            else mock_substructure.get("mass_center_yx_inference_kappa")
        )
        if resolved_mock_center is not None:
            gt_kappa_center_yx = resolved_mock_center.to(
                device=operator.device, dtype=convergence.dtype
            )
        if light_center_yx is not None:
            gt_lens_light_center_yx = torch.as_tensor(
                light_center_yx, device=operator.device, dtype=convergence.dtype
            )
        if reviewed_light_exclusion_mask is not None:
            runtime_reviewed_light_exclusion_mask = torch.as_tensor(
                reviewed_light_exclusion_mask, device=operator.device, dtype=torch.bool
            )

    observation_center_yx = None
    observation_shape_hw = None
    if observation_mode or reconstruction_replay_mode:
        center_value = obs_meta.get("center_yx_pixel", None) if isinstance(obs_meta, dict) else None
        if center_value is not None:
            observation_center_yx = (float(center_value[0]), float(center_value[1]))
        observation_shape_hw = (int(y_n.shape[-2]), int(y_n.shape[-1]))

    mass_reference_center_state = operator.resolved_observation_center_state()
    if run_output_mode == "mge_materialize":
        if observation_mode or reconstruction_replay_mode:
            raise ValueError(
                "run_output.mode='mge_materialize' supports only canonical ordinary mocks"
            )
        if lensed_source_mask_bundle is None:
            raise RuntimeError(
                "MGE materialization requires the synthetic lensed-source mask bundle"
            )

        save_dir = safe_dir(Path(args.save_dir))
        root = safe_dir(save_dir / args.name)
        if mock_measurement_selection_records is not None:
            save_mock_measurement_selection_manifest(
                root / "mock_measurement_selection.json",
                records=mock_measurement_selection_records,
                config=mock_measurement_selection_config,
            )

        psf_rows = []
        for sample_index in range(int(total_number)):
            psf_rows.append(
                torch.as_tensor(
                    operator._psf_2d_for_sample(
                        getattr(operator, "psf", None),
                        sample_index=sample_index,
                        batch_size=int(total_number),
                    )
                ).detach().cpu()
            )
        psf_batch = torch.stack(psf_rows, dim=0)
        operator_config = OmegaConf.to_container(args.task.operator, resolve=True)
        observation_center_state = operator.resolved_observation_center_state()
        if mock_substructure["enabled"]:
            raise ValueError("certified prepared mock inference currently requires task.substructure.enabled=false")
        payload = {
            "schema": MGE_FIT_INPUTS_SCHEMA,
            "inference_inputs": {
                "source": source.detach().cpu().contiguous(),
                "convergence": convergence.detach().cpu().contiguous(),
                "lens_light": None if lens_light is None else lens_light.detach().cpu().contiguous(),
                "source_redshift": None if source_redshift is None else source_redshift.detach().cpu().contiguous(),
                "lens_redshift": None if lens_redshift is None else lens_redshift.detach().cpu().contiguous(),
                "source_amplitude": gt_source_amp.detach().cpu().contiguous(),
                "lens_light_amplitude": gt_lens_amp.detach().cpu().contiguous(),
                "clean_measurement": y.detach().cpu().contiguous(),
                "source_gt_evaluation": source_gt_eval_inference.detach().cpu().contiguous(),
                "source_only_measurement": gt_y_source_only_ref_mock.detach().cpu().contiguous(),
                "mass_center_inference": mock_substructure["mass_center_yx_inference_kappa"].detach().cpu().contiguous(),
            },
            "start_idx": int(args.start_idx),
            "num_images": int(total_number),
            "seed": int(args.seed),
            "mock_randomness_policy": str(mock_randomness_policy),
            "mock_randomness_base_seed": int(mock_randomness_base_seed),
            "global_sample_indices": torch.arange(
                int(args.start_idx),
                int(args.start_idx) + int(total_number),
                dtype=torch.int64,
            ),
            "sample_ids": list(lensed_source_mask_bundle.sample_ids),
            "measurement": y_n.detach().cpu().contiguous(),
            "noise_sigma": sigma.detach().cpu().contiguous(),
            # Authoritative amplitude-scaled post-PSF diagnostic input; never
            # re-render components to decide a reviewed centre later.
            "foreground_only_image": (y_mock - gt_y_source_only_ref_mock).detach().cpu().contiguous(),
            "mock_noise_parameters": {} if mock_noise_parameters is None else {
                key: value.detach().cpu().contiguous() for key, value in mock_noise_parameters.items()
            },
            "psf": psf_batch.contiguous(),
            "mask_bundle": lensed_source_mask_bundle.state_dict(),
            "mass_center_yx": torch.as_tensor(mass_center_yx).detach().cpu().contiguous(),
            "light_center_yx": torch.as_tensor(light_center_yx).detach().cpu().contiguous(),
            "reviewed_light_exclusion_mask": torch.as_tensor(
                reviewed_light_exclusion_mask, dtype=torch.bool
            ).detach().cpu().contiguous(),
            "mass_reference_kappa": mock_substructure["convergence_host_mock"].detach().cpu().contiguous(),
            "mock_mass_center_metadata": mock_substructure.get("mass_center_metadata"),
            "mock_light_center_metadata": light_center_metadata,
            "mock_curation_rows": [] if mock_curation_rows is None else mock_curation_rows,
            "mock_curation_registry_sha256": (
                None if not mock_curation_state or not mock_curation_state.get("enabled")
                else mock_curation_state.get("registry_sha256")
            ),
            "observation_center": observation_center_state,
            "operator_config": operator_config,
            "cache_root": None if _explicit_mge_cache_root(args) is None else str(_explicit_mge_cache_root(args)),
            "regularizer_cache_schema": PROFILE_CACHE_SCHEMA,
            "amplitude_cache_schema": AMPLITUDE_MGE_CACHE_SCHEMA,
        }
        bundle_path = atomic_torch_save(payload, root / "mge_fit_inputs.pt")
        summary = {
            "schema_version": 1,
            "mode": "mge_materialize",
            "start_idx": int(args.start_idx),
            "num_images": int(total_number),
            "seed": int(args.seed),
            "mock_randomness_policy": str(mock_randomness_policy),
            "mock_randomness_base_seed": int(mock_randomness_base_seed),
            "bundle": str(bundle_path),
            "cache_root": payload["cache_root"],
            "observation_center": (
                None
                if observation_center_state is None
                else {
                    "shape_hw": observation_center_state["shape_hw"],
                    "metadata": observation_center_state["metadata"],
                }
            ),
        }
        (root / "mge_materialize.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"[mge-materialize] complete batch={total_number} bundle={bundle_path}",
            flush=True,
        )
        finalize_parallel_process_group(parallel_context)
        return

    sampler = get_sampler(
        **args.sampler,
        mcmc_sampler_config=(
            args.task[args.task_group].mcmc_sampler_config
            if not isinstance(args.task_group, (list, tuple, ListConfig))
            else tuple(args.task[name].mcmc_sampler_config for name in args.task_group)
        ),
    )

    sl_mode = args.sampler.sampling_mode
    inference_mode = _normalize_inference_mode(args)
    sl_mode = "DAPS" if isinstance(sl_mode, bool) or sl_mode is None else str(sl_mode).upper()
    if isinstance(sampler, (tuple, list)):
        daps_sampler, pnp_sampler = sampler
    else:
        daps_sampler, pnp_sampler = sampler, None

    lens_prior_mode = _resolve_lens_prior_mode(args)
    model = _build_lens_model(args, device, requires_grad=False, has_lens_light_data=use_lens_light if not observation_mode else _as_lens_light_enabled(getattr(args.data, "load_lens_light", False)))

    if source_redshift is None:
        if hasattr(args.data, "source_redshift") and getattr(args.data, "source_redshift") is not None:
            source_redshift = _ensure_redshift_batch(getattr(args.data, "source_redshift"), total_number, operator.device)
        elif hasattr(args.data, "redshift") and getattr(args.data, "redshift") is not None:
            source_redshift = _ensure_redshift_batch(getattr(args.data, "redshift"), total_number, operator.device)

    if lens_redshift is None:
        if hasattr(args.data, "lens_redshift") and getattr(args.data, "lens_redshift") is not None:
            lens_redshift = _ensure_redshift_batch(getattr(args.data, "lens_redshift"), total_number, operator.device)
        elif hasattr(args.data, "redshift") and getattr(args.data, "redshift") is not None:
            lens_redshift = _ensure_redshift_batch(getattr(args.data, "redshift"), total_number, operator.device)

    model_conditioning = _build_model_conditioning(
        args,
        total_number,
        operator.device,
        source_redshift=source_redshift,
        lens_redshift=lens_redshift,
        measurement=y_n,
    )
    if model_conditioning is not None:
        print(
            f"Using prior conditioning for branches: {list(model_conditioning.keys())} "
            f"(source_redshift set={source_redshift is not None}, lens_redshift set={lens_redshift is not None})",
            flush=True,
        )
    else:
        print("Prior conditioning not enabled for any inference branch.", flush=True)

    eval_fn_list = [get_eval_fn(name) for name in args.eval_fn_list]
    evaluator = Evaluator(eval_fn_list, bands=getattr(args.task.operator, "bands", ["i"]))
    sampling_evaluator = None if observation_mode else evaluator

    inv_source_transform, inv_convergence_transform, inv_lens_light_transform, latent_transform_specs = build_inv_latent_transforms_from_operator_config(
        args.task.operator,
        return_specs=True,
    )
    print(f"Latent inverse transforms: {latent_transform_specs}", flush=True)

    save_dir = safe_dir(Path(args.save_dir))
    canonical_root = safe_dir(save_dir / args.name)
    worker_root = parallel_context.worker_root(canonical_root)
    if parallel_context.enabled and worker_root.exists():
        shutil.rmtree(worker_root)
    root = safe_dir(worker_root)
    configure_observation_mge_profiling(
        getattr(args, "runtime_profiling", None), operator=operator, root=root,
        observation_mode=observation_mode,
    )
    recovery_archive_tag = (
        new_recovery_archive_tag()
        if checkpoint_resume and checkpoint_incompatible_policy == "archive_and_restart"
        else None
    )
    runtime_diagnostic_selection = resolve_runtime_diagnostic_selection(
        getattr(args, "diagnostics", None),
        total_samples=int(total_number),
    )
    diagnostic_sample_indices = runtime_diagnostic_selection.sample_indices
    diagnostic_sample_count = (
        int(total_number)
        if diagnostic_sample_indices is None
        else len(diagnostic_sample_indices)
    )
    print(
        "[diagnostics] "
        f"render_policy={runtime_diagnostic_selection.render_policy} "
        f"render_samples={diagnostic_sample_count}/{int(total_number)} "
        f"sample_limit_per_chunk={runtime_diagnostic_selection.sample_limit_per_chunk}",
        flush=True,
    )
    if mock_measurement_selection_records is not None:
        selection_manifest = save_mock_measurement_selection_manifest(
            root / "mock_measurement_selection.json",
            records=mock_measurement_selection_records,
            config=mock_measurement_selection_config,
        )
        print(f"Saved mock measurement-selection manifest: {selection_manifest}", flush=True)
    diagnostic_registry = DiagnosticArtifactRegistry(root / "diagnostics")

    run_execution_plan = resolve_run_execution_plan(
        getattr(args, "run_execution", None),
        num_runs=int(args.num_runs),
        batch_size=int(args.batch_size),
        run_ids=parallel_context.run_ids,
    )
    if checkpoint_enabled:
        if sl_mode != "BOTH":
            raise ValueError(
                "run_output.checkpoint currently supports sampling_mode=Both only"
            )
        if run_execution_plan.flattened or parallel_context.enabled:
            raise ValueError(
                "run_output.checkpoint requires serial, single-process run execution"
            )
        if output_policy.trajectory.record or output_policy.trajectory.save_raw or output_policy.trajectory.save_video:
            raise ValueError(
                "run_output.checkpoint requires trajectory recording/video output to be disabled"
            )
    stage_microbatch_requested = (
        int(stage_batch_sizes.daps) < int(run_execution_plan.logical_batch_size)
        or int(stage_batch_sizes.pnpdm) < int(run_execution_plan.logical_batch_size)
    )
    if stage_microbatch_requested:
        if not sample_chunk_child:
            raise ValueError(
                "run_execution.stage_batch_size sample-axis micro-batching is currently "
                "supported only for run_execution.sample_chunk_child=true ordinary-mock chunks"
            )
        if run_execution_plan.flattened or parallel_context.enabled:
            raise ValueError(
                "run_execution.stage_batch_size cannot be combined with flattened or "
                "parallel logical-run execution"
            )
    run_execution_metadata = run_execution_plan.metadata()
    run_execution_metadata["stage_batch_size"] = stage_batch_sizes.metadata()
    run_execution_metadata["parallel"] = parallel_context.metadata()
    (root / "run_execution.json").write_text(
        json.dumps(run_execution_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        "[run-execution] "
        f"mode={run_execution_plan.mode} "
        f"logical_runs={run_execution_plan.logical_num_runs} "
        f"global_run_ids={list(run_execution_plan.logical_run_ids)} "
        f"logical_batch={run_execution_plan.logical_batch_size} "
        f"execution_batch={run_execution_plan.execution_batch_size}",
        flush=True,
    )

    def _postprocess_main(stage, func, *func_args, default=None, **func_kwargs):
        return run_nonfatal_postprocess(
            func,
            *func_args,
            root=root,
            stage=stage,
            default=default,
            **func_kwargs,
        )

    def _save_stage_final_regularizer_diagnostics(
        stage_name,
        run_index,
        source_state,
        convergence_state,
        lens_light_state,
        source_amplitude=None,
        lens_light_amplitude=None,
    ):
        if not runtime_diagnostic_selection.enabled:
            return []
        if not hasattr(operator, "save_final_regularizer_diagnostics"):
            return []
        render_count = int(diagnostic_sample_count)
        if render_count <= 0:
            return []

        def _head(value):
            if value is None:
                return None
            return value[:render_count]

        output_dir = root / "diagnostics" / "regularizers" / "final_backprojection" / str(stage_name)
        paths = operator.save_final_regularizer_diagnostics(
            source_physical=_head(source_state),
            convergence_physical=_head(convergence_state),
            lens_light_physical=_head(lens_light_state),
            source_amplitude=_head(source_amplitude),
            lens_light_amplitude=_head(lens_light_amplitude),
            observation_image=_head(y_n),
            output_dir=output_dir,
            run_index=run_index,
            sample_offset=0,
            stage_name=stage_name,
        )
        if paths:
            print(
                f"saved {stage_name} final regularizer diagnostics: {len(paths)} files",
                flush=True,
            )
        return paths

    with open(root / "config.yaml", "w") as f:
        yaml.safe_dump(OmegaConf.to_container(args, resolve=True), f)
    if observation_mode:
        geometry_payload = resolved_observation_geometry_payload(args, dataset, operator)
        (root / "resolved_geometry.json").write_text(
            json.dumps(geometry_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            "[observation geometry] wrote " + str(root / "resolved_geometry.json"),
            flush=True,
        )

    external_source_light_config = getattr(args.task, "external_source_light", None)
    external_source_provider = external_source_light_source(external_source_light_config)
    if external_source_provider == "mock_gt":
        if observation_mode or reconstruction_replay_mode:
            raise ValueError(
                "task.external_source_light.source=mock_gt is valid only for canonical mock generation"
            )
        external_source_light_reference = materialize_external_source_light_from_mock_gt(
            external_source_light_config,
            operator=operator,
            physical_source=mock_gt_external_source_light,
            normalized_physical=mock_gt_external_source_light_normalized,
            reference_amplitude=mock_gt_external_source_light_amplitude,
            source_fov_arcsec=mock_gt_external_source_light_fov,
            batch_size=int(total_number),
            channels=int(y_n.shape[1]),
            source_metadata=mock_gt_external_source_light_metadata,
        )
    else:
        external_source_light_reference = materialize_external_source_light(
            external_source_light_config,
            operator=operator,
            batch_size=int(total_number),
            channels=int(y_n.shape[1]),
        )

    lens_light_reference_config = getattr(args.task, "lens_light_reference", None)
    resolved_lens_light_reference_config = resolve_lens_light_reference_config(
        lens_light_reference_config
    )
    fitted_lens_light_reference = None
    if resolved_lens_light_reference_config.enabled:
        persisted_reference_path = resolved_lens_light_reference_config.persisted_reference_path
        if persisted_reference_path is not None:
            fitted_lens_light_reference = materialize_persisted_lens_light_reference(
                persisted_reference_path,
                operator=operator,
                batch_size=int(total_number),
                channels=int(y_n.shape[1]),
                expected_backend=resolved_lens_light_reference_config.backend,
            )
            reference_source_label = "persisted_observation_reference"
        else:
            if prepared_mock_root is not None:
                from utils.mock_full_reference import load_precomputed_mock_reference
                fitted_lens_light_reference = load_precomputed_mock_reference(
                    lens_light_reference_config, cache_root=_explicit_mge_cache_root(args),
                    bundle=prepared_path, operator=operator, payload=payload)
                reference_source_label = "prepared_mock_full_reference"
            elif observation_mode:
                fitted_lens_light_reference = materialize_fitted_lens_light_reference(
                    lens_light_reference_config, dataset=dataset, operator=operator,
                    batch_size=int(total_number), channels=int(y_n.shape[1]))
                reference_source_label = "observation_fit_or_cache"
            elif bool(getattr(args, "mock_inline_full_reference", False)) and not reconstruction_replay_mode:
                from utils.mock_full_reference import materialize_inline_mock_reference
                fitted_lens_light_reference = materialize_inline_mock_reference(
                    lens_light_reference_config, measurement=y_n, noise_sigma=sigma,
                    masks=lensed_source_mask_bundle, operator=operator,
                    cache_root=_explicit_mge_cache_root(args))
                reference_source_label = "inline_mock_fit_or_cache"
            else:
                raise ValueError(
                    "non-observation full references require prepared mock inputs "
                    "or an explicit persisted_reference_path")
        operator.set_lens_light_reference(fitted_lens_light_reference)
        persist_external_lens_light_reference(
            root / "lens_light_reference", fitted_lens_light_reference
        )
        copy_reference_diagnostics_to_run(
            fitted_lens_light_reference,
            root / "diagnostics" / "lens_light_reference",
        )
        print(
            "Materialized full lens-light reference: "
            f"source={reference_source_label} "
            f"backend={resolved_lens_light_reference_config.backend} "
            f"cache_policy={resolved_lens_light_reference_config.cache_policy} "
            f"cache_key={fitted_lens_light_reference.metadata.get('fit_cache_key')} "
            f"cache_hit={fitted_lens_light_reference.metadata.get('fit_cache_hit')} "
            f"batch_resolution={fitted_lens_light_reference.metadata.get('persisted_reference_batch_resolution', 'native')} "
            f"original_batch={fitted_lens_light_reference.metadata.get('persisted_reference_original_batch_size', fitted_lens_light_reference.batch_size)} "
            f"target_batch={fitted_lens_light_reference.batch_size} "
            "resolved_geometry_source=full_lens_light_reference",
            flush=True,
        )

    external_lens_light_config = getattr(args.task, "external_lens_light", None)
    external_source = external_lens_light_source(external_lens_light_config)
    if external_source == "mock_gt":
        if observation_mode or reconstruction_replay_mode:
            raise ValueError(
                "task.external_lens_light.source=mock_gt is valid only for canonical mock generation"
            )
        file_external_lens_light_reference = materialize_external_lens_light_from_mock_gt(
            external_lens_light_config,
            operator=operator,
            pre_psf_physical=mock_gt_external_lens_light,
            normalized_physical=mock_gt_external_lens_light_normalized,
            reference_amplitude=mock_gt_external_lens_light_amplitude,
            source_fov_arcsec=mock_gt_external_lens_light_fov,
            batch_size=int(total_number),
            channels=int(y_n.shape[1]),
            source_metadata=mock_gt_external_lens_light_metadata,
        )
    else:
        file_external_lens_light_reference = materialize_external_lens_light(
            external_lens_light_config,
            operator=operator,
            batch_size=int(total_number),
            channels=int(y_n.shape[1]),
        )
    sampler_sequence = list(sampler) if isinstance(sampler, (tuple, list)) else [sampler]

    source_external_policies = [
        getattr(getattr(item, "mcmc_sampler", None), "source_light_likelihood_policy", None)
        for item in sampler_sequence
    ]
    source_external_policies = [item for item in source_external_policies if item is not None]
    any_source_external_policy = any(
        bool(getattr(item, "requires_external_reference", False))
        for item in source_external_policies
    )
    source_override_mode = str(
        _cfg_get(_cfg_get(getattr(args, "daps_handoff", None), "source_override", None), "mode", "none")
        or "none"
    ).strip().lower()
    source_reference_needed_for_handoff = source_override_mode == "external_reference"
    if source_override_mode not in {"none", "external_reference"}:
        raise ValueError(
            "daps_handoff.source_override.mode must be 'none' or 'external_reference'"
        )
    if source_override_mode != "none" and str(sl_mode).upper() != "BOTH":
        raise ValueError(
            "daps_handoff.source_override is supported only for sampling_mode=Both"
        )
    if (any_source_external_policy or source_reference_needed_for_handoff) and external_source_light_reference is None:
        raise ValueError(
            "External source likelihood ownership or source handoff replacement requires "
            "task.external_source_light.enabled=true with a valid source-plane reference"
        )
    if external_source_light_reference is not None:
        if not (any_source_external_policy or source_reference_needed_for_handoff):
            raise ValueError(
                "task.external_source_light is enabled but no active sampler stage sets "
                "source_likelihood_freeze_until_fraction > 0 and no DAPS handoff source override uses it"
            )
        source_manifest = persist_external_source_light_reference(
            root / "external_source_light_reference", external_source_light_reference
        )
        print(
            "Materialized external source-light endpoint reference: "
            f"model_shape={tuple(external_source_light_reference.model_domain_target.shape)}, "
            f"source_fov={source_manifest['source_fov_arcsec']:.6g} arcsec, "
            f"reference_amplitude_source={source_manifest['reference_amplitude_source']}",
            flush=True,
        )

    lens_external_policies = [
        getattr(getattr(item, "mcmc_sampler", None), "lens_light_likelihood_policy", None)
        for item in sampler_sequence
    ]
    lens_external_policies = [item for item in lens_external_policies if item is not None]
    any_external_policy = any(
        bool(getattr(item, "requires_external_reference", False))
        for item in lens_external_policies
    )
    external_lens_light_reference = None
    if any_external_policy:
        # A configured file/mock external lens light explicitly owns the likelihood.
        # task.lens_light_reference remains available independently for radial-baseline
        # and geometry consumers; historical lens_light_reference-only likelihood
        # ownership is retained when no file/mock external reference is configured.
        external_lens_light_reference = (
            file_external_lens_light_reference
            if file_external_lens_light_reference is not None
            else fitted_lens_light_reference
        )
        if external_lens_light_reference is None:
            raise ValueError(
                "lens_light_likelihood_freeze_until_fraction > 0 requires either "
                "task.lens_light_reference.enabled=true or task.external_lens_light.enabled=true"
            )
        if not lens_light_present(_model_lens_prior_mode(model)):
            raise ValueError(
                "External lens-light likelihood scheduling requires a semantic lens-light prior branch"
            )
        external_manifest = persist_external_lens_light_reference(
            root / "external_lens_light_reference", external_lens_light_reference
        )
        print(
            "Materialized external lens-light endpoint reference: "
            f"measurement_shape={tuple(external_lens_light_reference.measurement_pre_psf_physical.shape)}, "
            f"model_shape={tuple(external_lens_light_reference.model_domain_target.shape)}, "
            f"source_fov={external_manifest['source_fov_arcsec']:.6g} arcsec, "
            f"reference_amplitude_source={external_manifest['reference_amplitude_source']}",
            flush=True,
        )
    elif file_external_lens_light_reference is not None:
        raise ValueError(
            "task.external_lens_light is enabled but no active sampler stage sets "
            "lens_light_likelihood_freeze_until_fraction > 0"
        )
    if lensed_source_mask_bundle is not None:
        mask_manifest = persist_materialized_lensed_source_masks(
            root, lensed_source_mask_bundle
        )
        if runtime_diagnostic_selection.enabled and diagnostic_sample_count > 0:
            diagnostic_mask_bundle = (
                lensed_source_mask_bundle
                if diagnostic_sample_indices is None
                else lensed_source_mask_bundle.slice(0, diagnostic_sample_count)
            )
            _postprocess_main(
                "synthetic_lensed_source_mask_diagnostics",
                save_lensed_source_mask_diagnostics,
                root / "diagnostics" / "synthetic_lensed_source_masks",
                bundle=diagnostic_mask_bundle,
                measurement=y[:diagnostic_sample_count],
                substructure_metadata=(
                    None if gt_substructure_result is None else gt_substructure_result.metadata
                ),
                registry=diagnostic_registry,
            )
        print(
            "Saved materialized synthetic lensed-source masks: "
            f"{root / 'synthetic_lensed_source_masks'} "
            f"(batch={mask_manifest['batch_size']})",
            flush=True,
        )
    if reconstruction_replay_mode:
        replay_manifest = save_reconstruction_replay_realization(
            root / "replay_realization", replay
        )
        print(
            "Saved materialized reconstruction replay batch: "
            f"{root / 'replay_realization'} "
            f"(sha256={replay_manifest['tensor_sha256']})",
            flush=True,
        )
        saved_replay_noise_diagnostics = _postprocess_main(
            "replay_noise_model_diagnostic",
            save_replay_noise_diagnostic,
            output_dir=root / "diagnostics" / "replay_noise_model",
            replay=replay,
            default=[],
        )
        if saved_replay_noise_diagnostics:
            print(
                f"Saved replay-noise diagnostics: {saved_replay_noise_diagnostics}",
                flush=True,
            )
    if gt_substructure_result is not None:
        saved_substructure_diagnostics = _postprocess_main(
            "substructure_injection_diagnostic",
            save_gt_substructure_diagnostic,
            output_dir=root / "diagnostics" / "substructure_injection",
            result=gt_substructure_result,
            source_physical=substructure_source_physical,
            measurement_control_clean=substructure_control_measurement,
            measurement_injected_clean=substructure_measurement_injected,
            sigma=substructure_sigma,
            eval_mask=substructure_eval_mask,
            operator=substructure_diagnostic_operator,
            default=[],
        )
        if saved_substructure_diagnostics:
            print(
                f"Saved GT substructure diagnostics: {saved_substructure_diagnostics}",
                flush=True,
            )
    if output_policy.trajectory.save_raw and not output_policy.trajectory.record:
        raise ValueError(
            "trajectory.save_raw=true requires trajectory.record=true because raw "
            "trajectories are produced by the recorded sampler trajectory."
        )
    daps_handoff_cfg = getattr(args, "daps_handoff", None)
    daps_handoff_save = bool(_cfg_get(daps_handoff_cfg, "save", True))
    daps_stage_checkpoint_save = bool(daps_handoff_save or checkpoint_enabled)
    daps_handoff_include_trajectory = bool(
        _cfg_get(daps_handoff_cfg, "include_trajectory", False)
    )
    daps_load_root_value = _cfg_get(daps_handoff_cfg, "load_root", None)
    daps_load_root = None
    if daps_load_root_value not in (None, "", "null", "None"):
        daps_load_root = Path(to_absolute_path(str(daps_load_root_value))).resolve()
        if sl_mode != "BOTH":
            raise ValueError(
                "daps_handoff.load_root is supported only for sampling_mode=Both"
            )
        if daps_load_root == canonical_root.resolve():
            raise ValueError(
                "daps_handoff.load_root must point to a different completed result root"
            )

    daps_config_payload = build_daps_config_payload(
        args,
        entrypoint="posterior_sample_multi",
    )
    daps_runtime_payload = build_daps_runtime_payload(
        measurement=y_n,
        sigma=sigma,
        eval_mask=eval_mask,
        psf=getattr(operator, "psf", None),
        source_redshift=source_redshift,
        lens_redshift=lens_redshift,
        model_conditioning=model_conditioning,
        observation_mode=observation_mode,
    )
    daps_handoff_manifest = build_daps_handoff_manifest(
        config_payload=daps_config_payload,
        runtime_payload=daps_runtime_payload,
    )
    run_checkpoint_legacy_scientific_hash = None
    run_checkpoint_scientific_hash = None
    run_checkpoint_sample_ids = None
    run_checkpoint_runtime_fingerprint = None
    if checkpoint_enabled:
        checkpoint_config = OmegaConf.to_container(args, resolve=True)
        run_checkpoint_scientific_hash = scientific_config_sha256(checkpoint_config)
        # Historical endpoints retain their exact original config integrity check.
        run_checkpoint_legacy_scientific_hash = scientific_config_sha256(checkpoint_config, version=1)
        run_checkpoint_sample_ids = torch.arange(
            int(args.start_idx),
            int(args.start_idx) + int(total_number),
            dtype=torch.int64,
        )
        run_checkpoint_runtime_fingerprint = str(
            daps_handoff_manifest["runtime_fingerprint"]
        )
        if checkpoint_finalize_only:
            missing = [
                run_id for run_id in run_execution_plan.logical_run_ids
                if not final_run_checkpoint_exists(root, run_id)
            ]
            if missing:
                raise FileNotFoundError(
                    "Finalize-only requires all completed final-run checkpoints; "
                    f"missing run IDs: {missing} under {root}. "
                    "Use the normal checkpoint-resume workflow for incomplete sampling."
                )
            print(
                f"[run-checkpoint] finalize-only: {len(run_execution_plan.logical_run_ids)} "
                "final-run checkpoints present; sampling is disabled", flush=True,
            )
    if daps_load_root is not None:
        print(
            f"DAPS reuse requested: source_root={daps_load_root}",
            flush=True,
        )
    if hasattr(operator, "set_diagnostic_artifact_registry"):
        operator.set_diagnostic_artifact_registry(diagnostic_registry)
    if hasattr(operator, "set_runtime_diagnostic_sample_indices"):
        operator.set_runtime_diagnostic_sample_indices(diagnostic_sample_indices)
    # Establish observation/replay/mock routing before an output directory can
    # trigger fixed/static regularizer diagnostics.
    if hasattr(operator, "set_regularizer_diagnostic_context"):
        operator.set_regularizer_diagnostic_context(data_name=getattr(args.data, "name", None))
    diagnostic_regularizer_dir = (
        root / "diagnostics" / "regularizers"
        if runtime_diagnostic_selection.enabled
        else None
    )
    diagnostic_amplitude_dir = (
        root / "diagnostics" / "amplitudes"
        if runtime_diagnostic_selection.enabled
        else None
    )
    if hasattr(operator, "set_regularizer_diagnostic_output_dir"):
        operator.set_regularizer_diagnostic_output_dir(diagnostic_regularizer_dir)
    if hasattr(operator, "set_amplitude_diagnostic_output_dir"):
        operator.set_amplitude_diagnostic_output_dir(diagnostic_amplitude_dir)
    if hasattr(operator, "set_amplitude_diagnostic_context"):
        operator.set_amplitude_diagnostic_context(data_name=getattr(args.data, "name", None))

    if args.wandb and (not parallel_context.enabled or parallel_context.is_primary):
        wandb.init(project=args.project_name, name=args.name, config=OmegaConf.to_container(args, resolve=True))

    font = _postprocess_main(
        "font_loading",
        load_optional_font,
        "Roboto.ttf",
        24,
        default=None,
    )
    full_src_samples, full_conv_samples, full_light_samples = [], [], []
    full_amp_a_samples, full_amp_b_samples = [], []
    # BOTH-mode retains the physical DAPS x0y endpoint separately so stage
    # metrics are not lost when the final aggregate is replaced by PnP-DM x.
    daps_stage_src_samples, daps_stage_conv_samples, daps_stage_light_samples = [], [], []
    daps_stage_amp_a_samples, daps_stage_amp_b_samples = [], []
    daps_stage_external_source_likelihood = None
    daps_stage_external_lens_light_likelihood = None
    final_run_checkpoint_likelihood = {"source": None, "lens_light": None}

    def _register_final_run_likelihood_ownership(source_value: str, lens_value: str) -> None:
        values = {"source": str(source_value), "lens_light": str(lens_value)}
        for key, value in values.items():
            prior = final_run_checkpoint_likelihood[key]
            if prior is None:
                final_run_checkpoint_likelihood[key] = value
            elif prior != value:
                raise RuntimeError(
                    "Final likelihood ownership changed across inference runs: "
                    f"{key} saved={prior!r}, current={value!r}"
                )

    def _register_daps_stage_likelihood_ownership(source_external: bool, lens_external: bool) -> None:
        nonlocal daps_stage_external_source_likelihood, daps_stage_external_lens_light_likelihood
        source_external = bool(source_external)
        lens_external = bool(lens_external)
        if daps_stage_external_source_likelihood is None:
            daps_stage_external_source_likelihood = source_external
            daps_stage_external_lens_light_likelihood = lens_external
            return
        if (
            bool(daps_stage_external_source_likelihood) != source_external
            or bool(daps_stage_external_lens_light_likelihood) != lens_external
        ):
            raise RuntimeError(
                "DAPS endpoint likelihood ownership changed across inference runs; "
                "stage-separated aggregate metrics require one consistent stage policy."
            )
    has_light_branch = lens_light_present(_model_lens_prior_mode(model))
    if observation_mode:
        gt_source_eval, gt_convergence_eval, gt_lens_light_eval = _make_observation_placeholder_gt(source, convergence, has_light_branch, lens_light=lens_light)
    else:
        gt_source_eval = source_gt_eval_inference
        gt_convergence_eval = convergence
        gt_lens_light_eval = (lens_light * gt_lens_amp) if (has_light_branch and lens_light is not None) else None
    gt = [gt_source_eval, gt_convergence_eval, y, gt_lens_light_eval if has_light_branch else None, sigma] if has_light_branch else [gt_source_eval, gt_convergence_eval, y, sigma]
    gt_source_pixel_scale = None if observation_mode else float(operator.source_pixel_scale)

    flat_run_ids = flat_sample_ids = None
    flat_y_n = flat_gt = flat_model_conditioning = None
    flat_lensed_source_mask_bundle = None
    flat_lens_light_reference = None
    flat_external_lens_light_reference = None
    flat_external_source_light_reference = None
    flat_gt_source_amp = flat_gt_lens_amp = None
    flat_gt_kappa_center_yx = None
    flat_gt_lens_light_center_yx = None
    flat_reviewed_light_exclusion_mask = None

    def _restore_operator_materialized_references():
        if lensed_source_mask_bundle is not None and hasattr(operator, "set_lensed_source_mask_bundle"):
            operator.set_lensed_source_mask_bundle(lensed_source_mask_bundle)
        elif hasattr(operator, "clear_lensed_source_mask_bundle"):
            operator.clear_lensed_source_mask_bundle()
        if fitted_lens_light_reference is not None and hasattr(operator, "set_lens_light_reference"):
            operator.set_lens_light_reference(fitted_lens_light_reference)
        elif hasattr(operator, "clear_lens_light_reference"):
            operator.clear_lens_light_reference()
        if external_lens_light_reference is not None and hasattr(operator, "set_external_lens_light_reference"):
            operator.set_external_lens_light_reference(external_lens_light_reference)
        elif hasattr(operator, "clear_external_lens_light_reference"):
            operator.clear_external_lens_light_reference()
        if external_source_light_reference is not None and hasattr(operator, "set_external_source_light_reference"):
            operator.set_external_source_light_reference(external_source_light_reference)
        elif hasattr(operator, "clear_external_source_light_reference"):
            operator.clear_external_source_light_reference()

    if run_execution_plan.flattened:
        if sl_mode != "BOTH":
            raise ValueError(
                "run_execution.mode='flatten_into_batch' currently supports sampling_mode=Both only; "
                f"got {sl_mode!r}."
            )
        if separate_mock_operator:
            raise ValueError(
                "run_execution.mode='flatten_into_batch' currently requires the production operator "
                "to own both rendering and inference; separate mock-operator execution is not supported."
            )
        validate_flattened_run_execution_contract(
            total_samples=int(total_number),
            logical_batch_size=run_execution_plan.logical_batch_size,
            daps_load_root=daps_load_root,
            daps_handoff_include_trajectory=daps_handoff_include_trajectory,
            trajectory_save_raw=output_policy.trajectory.save_raw,
            amplitude_init_sweeps=getattr(args, "amplitude_init_sweeps", None),
        )
        flat_run_ids, flat_sample_ids = run_execution_plan.identities()
        flat_y_n = repeat_batch_tensor(
            y_n,
            num_runs=run_execution_plan.logical_num_runs,
            logical_batch_size=run_execution_plan.logical_batch_size,
        )
        flat_gt = [
            repeat_batch_tensor(
                item,
                num_runs=run_execution_plan.logical_num_runs,
                logical_batch_size=run_execution_plan.logical_batch_size,
            )
            if torch.is_tensor(item) else item
            for item in gt
        ]
        flat_model_conditioning = repeat_nested_batch(
            model_conditioning,
            num_runs=run_execution_plan.logical_num_runs,
            logical_batch_size=run_execution_plan.logical_batch_size,
        )
        if lensed_source_mask_bundle is not None:
            flat_lensed_source_mask_bundle = lensed_source_mask_bundle.repeat_runs(
                run_execution_plan.logical_num_runs
            )
        if fitted_lens_light_reference is not None:
            flat_lens_light_reference = fitted_lens_light_reference.repeat_runs(
                run_execution_plan.logical_num_runs
            )
        if external_lens_light_reference is not None:
            flat_external_lens_light_reference = external_lens_light_reference.repeat_runs(
                run_execution_plan.logical_num_runs
            )
        if external_source_light_reference is not None:
            flat_external_source_light_reference = external_source_light_reference.repeat_runs(
                run_execution_plan.logical_num_runs
            )
        if torch.is_tensor(trajectory_gt_source_amp):
            flat_gt_source_amp = repeat_batch_tensor(
                trajectory_gt_source_amp,
                num_runs=run_execution_plan.logical_num_runs,
                logical_batch_size=run_execution_plan.logical_batch_size,
            )
        if torch.is_tensor(trajectory_gt_lens_amp):
            flat_gt_lens_amp = repeat_batch_tensor(
                trajectory_gt_lens_amp,
                num_runs=run_execution_plan.logical_num_runs,
                logical_batch_size=run_execution_plan.logical_batch_size,
            )
        if torch.is_tensor(gt_kappa_center_yx):
            flat_gt_kappa_center_yx = repeat_batch_tensor(
                gt_kappa_center_yx,
                num_runs=run_execution_plan.logical_num_runs,
                logical_batch_size=run_execution_plan.logical_batch_size,
            )
        if torch.is_tensor(gt_lens_light_center_yx):
            flat_gt_lens_light_center_yx = repeat_batch_tensor(
                gt_lens_light_center_yx,
                num_runs=run_execution_plan.logical_num_runs,
                logical_batch_size=run_execution_plan.logical_batch_size,
            )
        if torch.is_tensor(runtime_reviewed_light_exclusion_mask):
            flat_reviewed_light_exclusion_mask = repeat_batch_tensor(
                runtime_reviewed_light_exclusion_mask,
                num_runs=run_execution_plan.logical_num_runs,
                logical_batch_size=run_execution_plan.logical_batch_size,
            )

    if sl_mode == "BOTH":
        if pnp_sampler is None:
            raise ValueError("sampling_mode='both' requires get_sampler to return (daps_sampler, pnp_sampler).")
        if args.skip_first_diffusion:
            def load_init(path):
                x = torch.from_numpy(np.load(path)).to(device).float()
                if x.dim() == 2:
                    x = x.unsqueeze(0).unsqueeze(0)
                elif x.dim() == 3:
                    x = x.unsqueeze(0)
                elif x.dim() != 4:
                    raise ValueError(f"Unsupported init shape {tuple(x.shape)} from {path}")
                return x
            src_paths = args.src_init_path if isinstance(args.src_init_path, (list, tuple, ListConfig)) else [args.src_init_path]
            conv_paths = args.conv_init_path if isinstance(args.conv_init_path, (list, tuple, ListConfig)) else [args.conv_init_path]
            src_start_list = [load_init(p) for p in src_paths]
            conv_start_list = [load_init(p) for p in conv_paths]
            light_paths = _as_config_list(getattr(args, "light_init_path", None))
            light_start_list = [load_init(p) for p in light_paths] if light_paths else None

        if run_execution_plan.flattened:
            logical_runs = run_execution_plan.logical_num_runs
            logical_run_ids = tuple(run_execution_plan.logical_run_ids)
            logical_batch = run_execution_plan.logical_batch_size
            execution_batch = run_execution_plan.execution_batch_size
            run_starts = []
            for local_run_index, global_run_id in enumerate(logical_run_ids):
                run_seed = derive_inference_run_seed(args.seed, global_run_id)
                seed_all(run_seed, cuda_all_devices=not parallel_context.enabled)
                print(
                    f"Preparing flattened logical run {global_run_id} DAPS start "
                    f"[local_index={local_run_index}, inference_seed={run_seed}]",
                    flush=True,
                )
                if args.skip_first_diffusion:
                    src_start = src_start_list[global_run_id % len(src_start_list)]
                    conv_start = conv_start_list[global_run_id % len(conv_start_list)]
                    run_start = {
                        "source": src_start.repeat(logical_batch, 1, 1, 1),
                        "convergence": conv_start.repeat(logical_batch, 1, 1, 1),
                    }
                    light_start = light_start_list[global_run_id % len(light_start_list)] if light_start_list else None
                    run_start = _attach_lens_light_start_if_needed(run_start, model, light_start)
                else:
                    run_start = daps_sampler.get_start_two_var(logical_batch, model)
                run_starts.append(run_start)
            x_start_daps = concatenate_run_starts(run_starts)
            execution_seed = derive_auxiliary_seed(
                args.seed,
                "flattened_run_execution",
                int(logical_run_ids[0]),
            )
            seed_all(execution_seed, cuda_all_devices=not parallel_context.enabled)
            print(
                "Flattened DAPS → PnPDM execution: "
                f"logical_runs={logical_runs}, logical_batch={logical_batch}, "
                f"execution_batch={execution_batch}, execution_seed={execution_seed}",
                flush=True,
            )
            if hasattr(operator, "set_amplitude_run_index"):
                operator.set_amplitude_run_index(0)
            if separate_mock_operator and hasattr(mock_operator, "set_amplitude_run_index"):
                mock_operator.set_amplitude_run_index(0)
            if hasattr(operator, "set_amp_init_overrides"):
                operator.set_amp_init_overrides({})
            if separate_mock_operator and hasattr(mock_operator, "set_amp_init_overrides"):
                mock_operator.set_amp_init_overrides({})

            with repeated_operator_batch_context(
                operator,
                num_runs=logical_runs,
                logical_batch_size=logical_batch,
            ):
                (
                    src_daps,
                    conv_daps,
                    light_daps,
                    trajs_daps,
                    raw_src_daps,
                    raw_conv_daps,
                    raw_light_daps,
                    amp_a_daps,
                    amp_b_daps,
                ) = sample_in_batch(
                    sampler=daps_sampler,
                    sampler_mode="daps",
                    model=model,
                    x_start=x_start_daps,
                    operator=operator,
                    y_n=flat_y_n,
                    evaluator=sampling_evaluator,
                    verbose=args.verbose,
                    record=output_policy.trajectory.record,
                    batch_size=execution_batch,
                    gt=flat_gt,
                    args=args,
                    root=root,
                    run_id=0,
                    inv_source_transform=inv_source_transform,
                    inv_convergence_transform=inv_convergence_transform,
                    inv_lens_light_transform=inv_lens_light_transform,
                    font=font,
                    skip_first_diffusion=args.skip_first_diffusion,
                    return_raw=True,
                    observation_mode=observation_mode,
                    inference_mode=inference_mode,
                    model_conditioning=flat_model_conditioning,
                    gt_source_amp=flat_gt_source_amp,
                    gt_lens_amp=flat_gt_lens_amp,
                    lensed_source_mask_bundle=flat_lensed_source_mask_bundle,
                    gt_source_pixel_scale=gt_source_pixel_scale,
                    gt_kappa_center_yx=flat_gt_kappa_center_yx,
                    gt_lens_light_center_yx=flat_gt_lens_light_center_yx,
                    reviewed_light_exclusion_mask=flat_reviewed_light_exclusion_mask,
                    mock_curation_rows=mock_curation_rows,
                    observation_center_yx=observation_center_yx,
                    observation_shape_hw=observation_shape_hw,
                    lens_light_reference=flat_lens_light_reference,
                    external_lens_light_reference=flat_external_lens_light_reference,
                    external_source_light_reference=flat_external_source_light_reference,
                    logical_run_ids=flat_run_ids,
                    logical_sample_indices=flat_sample_ids,
                    runtime_profile_label=(
                        f"flattened_{parallel_context.worker_name}"
                        if parallel_context.enabled
                        else "flattened"
                    ),
                )
            _restore_operator_materialized_references()

            if int(raw_src_daps.shape[0]) != execution_batch or int(raw_conv_daps.shape[0]) != execution_batch:
                raise RuntimeError(
                    "Flattened DAPS batch mismatch: "
                    f"source={tuple(raw_src_daps.shape)}, convergence={tuple(raw_conv_daps.shape)}, "
                    f"expected batch={execution_batch}"
                )
            if has_light_branch and raw_light_daps is None:
                raise RuntimeError("Flattened DAPS result is missing lens_light for a lens-light prior")
            operator.validate_tensor_geometry(
                source=raw_src_daps,
                convergence=raw_conv_daps,
                lens_light=raw_light_daps,
                context="flattened_daps_to_pnpdm_handoff",
            )

            daps_source_final = inv_source_transform(raw_src_daps)
            daps_convergence_final = inv_convergence_transform(raw_conv_daps)
            daps_lens_light_final = (
                None if raw_light_daps is None else inv_lens_light_transform(raw_light_daps)
            )
            daps_src_by_run = split_flat_runs(
                daps_source_final, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            daps_conv_by_run = split_flat_runs(
                daps_convergence_final, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            daps_light_by_run = split_flat_runs(
                daps_lens_light_final, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            raw_src_by_run = split_flat_runs(
                raw_src_daps, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            raw_conv_by_run = split_flat_runs(
                raw_conv_daps, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            raw_light_by_run = split_flat_runs(
                raw_light_daps, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            amp_a_daps_by_run = split_flat_runs(
                amp_a_daps, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            amp_b_daps_by_run = split_flat_runs(
                amp_b_daps, num_runs=logical_runs, logical_batch_size=logical_batch
            )

            for local_run_index, global_run_id in enumerate(logical_run_ids):
                run_batch_start = int(local_run_index) * int(logical_batch)
                run_batch_end = run_batch_start + int(logical_batch)
                # Sampling prepares batch-owned runtime geometry (notably the
                # lens-light two-anchor MGE profile) on the flattened execution
                # batch.  Final diagnostics operate on one restored logical run,
                # so slice the operator-owned execution context by the identical
                # run slice before rendering and restore it afterwards.
                with temporary_operator_batch_context(
                    operator,
                    start=run_batch_start,
                    end=run_batch_end,
                    full_batch_size=execution_batch,
                ):
                    _postprocess_main(
                        f"regularizer_final.daps.run{global_run_id:04d}",
                        _save_stage_final_regularizer_diagnostics,
                        "daps",
                        global_run_id,
                        daps_src_by_run[local_run_index],
                        daps_conv_by_run[local_run_index],
                        daps_light_by_run[local_run_index],
                        amp_a_daps_by_run[local_run_index],
                        amp_b_daps_by_run[local_run_index],
                    )
                daps_stage_src_samples.append(daps_src_by_run[local_run_index].detach())
                daps_stage_conv_samples.append(daps_conv_by_run[local_run_index].detach())
                if daps_light_by_run[local_run_index] is not None:
                    daps_stage_light_samples.append(daps_light_by_run[local_run_index].detach())
                if amp_a_daps_by_run[local_run_index] is not None:
                    daps_stage_amp_a_samples.append(amp_a_daps_by_run[local_run_index].detach())
                if amp_b_daps_by_run[local_run_index] is not None:
                    daps_stage_amp_b_samples.append(amp_b_daps_by_run[local_run_index].detach())
                if daps_stage_checkpoint_save:
                    handoff_path = save_daps_handoff(
                        result_root=root,
                        run_id=global_run_id,
                        manifest=daps_handoff_manifest,
                        source=raw_src_by_run[local_run_index],
                        convergence=raw_conv_by_run[local_run_index],
                        lens_light=raw_light_by_run[local_run_index],
                        source_amplitude=amp_a_daps_by_run[local_run_index],
                        lens_light_amplitude=amp_b_daps_by_run[local_run_index],
                        trajectory=None,
                        producer_execution={
                            "mode": str(run_execution_plan.mode),
                            "logical_batch_size": int(run_execution_plan.logical_batch_size),
                            "stage_execution_batch_size": int(run_execution_plan.execution_batch_size),
                        },
                    )
                    print(
                        f"Saved flattened DAPS handoff for logical run {global_run_id}: {handoff_path}",
                        flush=True,
                    )

            daps_source_external_now = bool(
                flat_external_source_light_reference is not None
                and getattr(operator, "source_likelihood_uses_external", False)
            )
            daps_lens_external_now = bool(
                flat_external_lens_light_reference is not None
                and getattr(operator, "lens_light_likelihood_uses_external", False)
            )
            daps_stage_external_source_likelihood = daps_source_external_now
            daps_stage_external_lens_light_likelihood = daps_lens_external_now

            source_handoff = apply_pnp_source_handoff_override(
                source=raw_src_daps.detach().to(device),
                source_amplitude=None if amp_a_daps is None else amp_a_daps.detach().to(device),
                mode=source_override_mode,
                external_source_reference=flat_external_source_light_reference,
            )
            x_start_pnp = {
                "source": source_handoff["source"],
                "convergence": raw_conv_daps.detach().to(device),
            }
            if raw_light_daps is not None:
                x_start_pnp["lens_light"] = raw_light_daps.detach().to(device)
            if source_handoff["source_override_mode"] != "none":
                print(
                    "[daps-handoff] source_override=external_reference in flattened execution; "
                    "saved DAPS sources remain unchanged",
                    flush=True,
                )

            if inference_randomness_policy == "stage_keyed_v1":
                pnpdm_execution_seed = derive_inference_stage_seed(execution_seed, "pnpdm")
                seed_all(
                    pnpdm_execution_seed,
                    cuda_all_devices=not parallel_context.enabled,
                )
                print(
                    "[reproducibility] flattened PnP-DM stage seed="
                    f"{pnpdm_execution_seed} policy={inference_randomness_policy}",
                    flush=True,
                )

            with repeated_operator_batch_context(
                operator,
                num_runs=logical_runs,
                logical_batch_size=logical_batch,
            ):
                src_pnp, conv_pnp, light_pnp, trajs_pnp, amp_a_pnp, amp_b_pnp = sample_in_batch(
                    sampler=pnp_sampler,
                    sampler_mode="pnpdm",
                    model=model,
                    x_start=x_start_pnp,
                    operator=operator,
                    y_n=flat_y_n,
                    evaluator=sampling_evaluator,
                    verbose=args.verbose,
                    record=output_policy.trajectory.record,
                    batch_size=execution_batch,
                    gt=flat_gt,
                    args=args,
                    root=root,
                    run_id=0,
                    inv_source_transform=inv_source_transform,
                    inv_convergence_transform=inv_convergence_transform,
                    inv_lens_light_transform=inv_lens_light_transform,
                    font=font,
                    skip_first_diffusion=False,
                    observation_mode=observation_mode,
                    inference_mode=inference_mode,
                    model_conditioning=flat_model_conditioning,
                    gt_source_amp=flat_gt_source_amp,
                    gt_lens_amp=flat_gt_lens_amp,
                    lensed_source_mask_bundle=flat_lensed_source_mask_bundle,
                    gt_source_pixel_scale=gt_source_pixel_scale,
                    gt_kappa_center_yx=flat_gt_kappa_center_yx,
                    gt_lens_light_center_yx=flat_gt_lens_light_center_yx,
                    reviewed_light_exclusion_mask=flat_reviewed_light_exclusion_mask,
                    mock_curation_rows=mock_curation_rows,
                    initial_amp_state={
                        "source": source_handoff["source_amplitude"],
                        "lens_light": amp_b_daps,
                    },
                    observation_center_yx=observation_center_yx,
                    observation_shape_hw=observation_shape_hw,
                    lens_light_reference=flat_lens_light_reference,
                    external_lens_light_reference=flat_external_lens_light_reference,
                    external_source_light_reference=flat_external_source_light_reference,
                    logical_run_ids=flat_run_ids,
                    logical_sample_indices=flat_sample_ids,
                    runtime_profile_label=(
                        f"flattened_{parallel_context.worker_name}"
                        if parallel_context.enabled
                        else "flattened"
                    ),
                )
            _restore_operator_materialized_references()

            pnp_src_by_run = split_flat_runs(
                src_pnp, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            pnp_conv_by_run = split_flat_runs(
                conv_pnp, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            pnp_light_by_run = split_flat_runs(
                light_pnp, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            amp_a_pnp_by_run = split_flat_runs(
                amp_a_pnp, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            amp_b_pnp_by_run = split_flat_runs(
                amp_b_pnp, num_runs=logical_runs, logical_batch_size=logical_batch
            )
            for local_run_index, global_run_id in enumerate(logical_run_ids):
                run_batch_start = int(local_run_index) * int(logical_batch)
                run_batch_end = run_batch_start + int(logical_batch)
                with temporary_operator_batch_context(
                    operator,
                    start=run_batch_start,
                    end=run_batch_end,
                    full_batch_size=execution_batch,
                ):
                    _postprocess_main(
                        f"regularizer_final.pnpdm.run{global_run_id:04d}",
                        _save_stage_final_regularizer_diagnostics,
                        "pnpdm",
                        global_run_id,
                        pnp_src_by_run[local_run_index],
                        pnp_conv_by_run[local_run_index],
                        pnp_light_by_run[local_run_index],
                        amp_a_pnp_by_run[local_run_index],
                        amp_b_pnp_by_run[local_run_index],
                    )
                full_src_samples.append(pnp_src_by_run[local_run_index])
                full_conv_samples.append(pnp_conv_by_run[local_run_index])
                if pnp_light_by_run[local_run_index] is not None:
                    full_light_samples.append(pnp_light_by_run[local_run_index])
                if amp_a_pnp_by_run[local_run_index] is not None:
                    full_amp_a_samples.append(amp_a_pnp_by_run[local_run_index])
                if amp_b_pnp_by_run[local_run_index] is not None:
                    full_amp_b_samples.append(amp_b_pnp_by_run[local_run_index])
            del trajs_daps, trajs_pnp
            del raw_src_daps, raw_conv_daps, raw_light_daps, x_start_pnp
        else:
            for r in run_execution_plan.logical_run_ids:
                run_seed = derive_inference_run_seed(args.seed, r)
                seed_all(run_seed, cuda_all_devices=not parallel_context.enabled)
                print(
                    f"Run {r} (DAPS → PnPDM) [inference_seed={run_seed}]",
                    flush=True,
                )
                resumed = None
                if checkpoint_resume and final_run_checkpoint_exists(root, r):
                    try:
                        resumed = load_final_run_checkpoint(
                            result_root=root,
                            run_id=r,
                            expected_sample_ids=run_checkpoint_sample_ids,
                            expected_inference_seed=run_seed,
                            expected_scientific_config_sha256=run_checkpoint_scientific_hash,
                            expected_legacy_scientific_config_sha256=run_checkpoint_legacy_scientific_hash,
                            expected_runtime_fingerprint=run_checkpoint_runtime_fingerprint,
                            expected_sampling_mode=str(sl_mode),
                            expected_inference_mode=str(inference_mode),
                            device=device,
                            dtype=y_n.dtype,
                            require_daps_stage=(run_output_mode == "full"),
                        )
                    except FinalRunCheckpointCompatibilityError as exc:
                        if checkpoint_incompatible_policy != "archive_and_restart":
                            raise
                        if recovery_archive_tag is None:
                            raise RuntimeError(
                                "Internal error: archive_and_restart was requested without an archive tag"
                            ) from exc
                        checkpoint_file = final_run_checkpoint_path(root, r)
                        archived = []
                        for stale_path in (checkpoint_file, checkpoint_file.with_suffix(".json")):
                            if stale_path.exists():
                                archived.append(
                                    archive_incompatible_recovery_path(
                                        result_root=root,
                                        source_path=stale_path,
                                        archive_tag=recovery_archive_tag,
                                        reason=str(exc),
                                    )
                                )
                        print(
                            "[run-checkpoint] incompatible same-root final checkpoint "
                            f"for run {r}; archived and restarting run. archived={archived}",
                            flush=True,
                        )
                if checkpoint_finalize_only and resumed is None:
                    raise RuntimeError(
                        f"Finalize-only cannot sample run {r}: completed compatible checkpoint is missing"
                    )
                if resumed is not None:
                    _register_final_run_likelihood_ownership(
                        resumed["final_source_likelihood_source"],
                        resumed["final_lens_light_likelihood_source"],
                    )
                    full_src_samples.append(resumed["source"])
                    full_conv_samples.append(resumed["convergence"])
                    if resumed["lens_light"] is not None:
                        full_light_samples.append(resumed["lens_light"])
                    if resumed["source_amplitude"] is not None:
                        full_amp_a_samples.append(resumed["source_amplitude"])
                    if resumed["lens_light_amplitude"] is not None:
                        full_amp_b_samples.append(resumed["lens_light_amplitude"])
                    if run_output_mode == "full":
                        daps_stage_src_samples.append(resumed["daps_source"])
                        daps_stage_conv_samples.append(resumed["daps_convergence"])
                        if resumed.get("daps_lens_light") is not None:
                            daps_stage_light_samples.append(resumed["daps_lens_light"])
                        if resumed.get("daps_source_amplitude") is not None:
                            daps_stage_amp_a_samples.append(resumed["daps_source_amplitude"])
                        if resumed.get("daps_lens_light_amplitude") is not None:
                            daps_stage_amp_b_samples.append(resumed["daps_lens_light_amplitude"])
                        _register_daps_stage_likelihood_ownership(
                            resumed.get("daps_source_likelihood_source") == "external",
                            resumed.get("daps_lens_light_likelihood_source") == "external",
                        )
                    print(
                        f"[run-checkpoint] resumed completed run {r}: {resumed['path']}",
                        flush=True,
                    )
                    continue
                if hasattr(operator, "set_amplitude_run_index"):
                    operator.set_amplitude_run_index(r)
                if separate_mock_operator and hasattr(mock_operator, "set_amplitude_run_index"):
                    mock_operator.set_amplitude_run_index(r)
                amp_init_overrides = _resolve_amplitude_init_sweeps(args, r)
                if hasattr(operator, "set_amp_init_overrides"):
                    operator.set_amp_init_overrides(amp_init_overrides)
                if separate_mock_operator and hasattr(mock_operator, "set_amp_init_overrides"):
                    mock_operator.set_amp_init_overrides(amp_init_overrides)
                local_resume_daps_root = (
                    root
                    if (
                        checkpoint_resume
                        and daps_load_root is None
                        and daps_handoff_exists(root, r)
                    )
                    else None
                )
                effective_daps_load_root = daps_load_root or local_resume_daps_root
                loaded_daps = None
                if effective_daps_load_root is not None:
                    try:
                        loaded_daps = load_daps_handoff(
                            source_root=effective_daps_load_root,
                            run_id=r,
                            expected_manifest=daps_handoff_manifest,
                            device=device,
                            dtype=y_n.dtype,
                            require_trajectory=output_policy.trajectory.save_raw,
                        )
                    except DapsHandoffCompatibilityError as exc:
                        is_same_root_resume = (
                            daps_load_root is None
                            and Path(effective_daps_load_root).resolve() == Path(root).resolve()
                        )
                        if (
                            not is_same_root_resume
                            or checkpoint_incompatible_policy != "archive_and_restart"
                        ):
                            raise
                        if recovery_archive_tag is None:
                            raise RuntimeError(
                                "Internal error: archive_and_restart was requested without an archive tag"
                            ) from exc
                        daps_dir = Path(root) / "stage_handoffs" / "daps"
                        archived_path = archive_incompatible_recovery_path(
                            result_root=root,
                            source_path=daps_dir,
                            archive_tag=recovery_archive_tag,
                            reason=str(exc),
                        )
                        print(
                            "[daps-handoff] incompatible same-root handoff; "
                            f"archived {archived_path} and restarting DAPS for run {r}.",
                            flush=True,
                        )
                        effective_daps_load_root = None
                if loaded_daps is not None:
                    raw_src_daps = loaded_daps["source"]
                    raw_conv_daps = loaded_daps["convergence"]
                    raw_light_daps = loaded_daps["lens_light"]
                    amp_a_daps = loaded_daps["source_amplitude"]
                    amp_b_daps = loaded_daps["lens_light_amplitude"]
                    trajs_daps = loaded_daps["trajectory"]
                    daps_rng_state = loaded_daps["rng_state"]
                    if (
                        effective_daps_load_root != root
                        and r == int(run_execution_plan.logical_run_ids[0])
                    ):
                        provenance_path = write_reuse_provenance(
                            result_root=root,
                            source_root=effective_daps_load_root,
                            manifest=loaded_daps["manifest"],
                        )
                        print(f"Recorded DAPS reuse provenance: {provenance_path}", flush=True)
                    print(
                        f"Loaded DAPS handoff for run {r}: {loaded_daps['path']}",
                        flush=True,
                    )
                else:
                    daps_rng_state = None
                    if args.skip_first_diffusion:
                        src_start = src_start_list[r % len(src_start_list)]
                        conv_start = conv_start_list[r % len(conv_start_list)]
                        x_start_daps = {
                            "source": src_start.repeat(source.shape[0], 1, 1, 1),
                            "convergence": conv_start.repeat(convergence.shape[0], 1, 1, 1),
                        }
                        light_start = light_start_list[r % len(light_start_list)] if light_start_list else None
                        x_start_daps = _attach_lens_light_start_if_needed(x_start_daps, model, light_start)
                    else:
                        _pipeline_progress(args, "daps.start_state.begin", batch=int(convergence.shape[0]))
                        x_start_daps = daps_sampler.get_start_two_var(convergence.shape[0], model)
                        _pipeline_progress(args, "daps.start_state.end", batch=int(convergence.shape[0]))

                    _pipeline_progress(args, "daps.sample_in_batch.begin", run=int(r))
                    src_daps, conv_daps, light_daps, trajs_daps, raw_src_daps, raw_conv_daps, raw_light_daps, amp_a_daps, amp_b_daps = sample_in_batch(
                        sampler=daps_sampler,
                        sampler_mode="daps",
                        model=model,
                        x_start=x_start_daps,
                        operator=operator,
                        y_n=y_n,
                        evaluator=sampling_evaluator,
                        verbose=args.verbose,
                        record=output_policy.trajectory.record,
                        batch_size=stage_batch_sizes.daps,
                        gt=gt,
                        args=args,
                        root=root,
                        run_id=r,
                        inv_source_transform=inv_source_transform,
                        inv_convergence_transform=inv_convergence_transform,
                        inv_lens_light_transform=inv_lens_light_transform,
                        font=font,
                        skip_first_diffusion=args.skip_first_diffusion,
                        return_raw=True,
                        observation_mode=observation_mode,
                        inference_mode=inference_mode,
                        model_conditioning=model_conditioning,
                        gt_source_amp=trajectory_gt_source_amp,
                        gt_lens_amp=trajectory_gt_lens_amp,
                        lensed_source_mask_bundle=lensed_source_mask_bundle,
                        gt_source_pixel_scale=gt_source_pixel_scale,
                        gt_kappa_center_yx=gt_kappa_center_yx,
                        gt_lens_light_center_yx=gt_lens_light_center_yx,
                        reviewed_light_exclusion_mask=runtime_reviewed_light_exclusion_mask,
                        mock_curation_rows=mock_curation_rows,
                        observation_center_yx=observation_center_yx,
                        observation_shape_hw=observation_shape_hw,
                        lens_light_reference=fitted_lens_light_reference,
                        external_lens_light_reference=external_lens_light_reference,
                        external_source_light_reference=external_source_light_reference,
                    )
                    _pipeline_progress(args, "daps.sample_in_batch.end", run=int(r))
                    # Capture the scientific DAPS boundary before any optional
                    # diagnostics run.  Legacy continuation restores this exact
                    # boundary; stage_keyed_v1 records it only for backward
                    # compatibility/provenance and derives PnP-DM from identity.
                    daps_rng_state = capture_rng_state()
                    if daps_stage_checkpoint_save:
                        handoff_path = save_daps_handoff(
                            result_root=root,
                            run_id=r,
                            manifest=daps_handoff_manifest,
                            source=raw_src_daps,
                            convergence=raw_conv_daps,
                            lens_light=raw_light_daps,
                            source_amplitude=amp_a_daps,
                            lens_light_amplitude=amp_b_daps,
                            trajectory=(trajs_daps if daps_handoff_include_trajectory else None),
                            rng_state=daps_rng_state,
                            producer_execution={
                                "mode": "serial",
                                "logical_batch_size": int(total_number),
                                "stage_execution_batch_size": int(stage_batch_sizes.daps),
                                "inference_randomness_policy": inference_randomness_policy,
                            },
                        )
                        print(f"Saved DAPS handoff for run {r}: {handoff_path}", flush=True)

                if int(raw_src_daps.shape[0]) != int(total_number) or int(raw_conv_daps.shape[0]) != int(total_number):
                    raise RuntimeError(
                        "DAPS handoff batch mismatch: "
                        f"source={tuple(raw_src_daps.shape)}, convergence={tuple(raw_conv_daps.shape)}, "
                        f"expected batch={total_number}"
                    )
                if has_light_branch and raw_light_daps is None:
                    raise RuntimeError("DAPS handoff is missing lens_light for a lens-light prior")
                operator.validate_tensor_geometry(
                    source=raw_src_daps,
                    convergence=raw_conv_daps,
                    lens_light=raw_light_daps,
                    context="daps_to_pnpdm_handoff",
                )

                daps_source_final = inv_source_transform(raw_src_daps)
                daps_convergence_final = inv_convergence_transform(raw_conv_daps)
                daps_lens_light_final = (
                    None if raw_light_daps is None else inv_lens_light_transform(raw_light_daps)
                )
                _postprocess_main(
                    f"regularizer_final.daps.run{r:04d}",
                    _save_stage_final_regularizer_diagnostics,
                    "daps",
                    r,
                    daps_source_final,
                    daps_convergence_final,
                    daps_lens_light_final,
                    amp_a_daps,
                    amp_b_daps,
                )

                daps_stage_src_samples.append(daps_source_final.detach())
                daps_stage_conv_samples.append(daps_convergence_final.detach())
                if daps_lens_light_final is not None:
                    daps_stage_light_samples.append(daps_lens_light_final.detach())
                if amp_a_daps is not None:
                    daps_stage_amp_a_samples.append(amp_a_daps.detach())
                if amp_b_daps is not None:
                    daps_stage_amp_b_samples.append(amp_b_daps.detach())
                daps_source_external_now = bool(
                    external_source_light_reference is not None
                    and getattr(operator, "source_likelihood_uses_external", False)
                )
                daps_lens_external_now = bool(
                    external_lens_light_reference is not None
                    and getattr(operator, "lens_light_likelihood_uses_external", False)
                )
                _register_daps_stage_likelihood_ownership(
                    daps_source_external_now,
                    daps_lens_external_now,
                )

                source_handoff = apply_pnp_source_handoff_override(
                    source=raw_src_daps.detach().to(device),
                    source_amplitude=None if amp_a_daps is None else amp_a_daps.detach().to(device),
                    mode=source_override_mode,
                    external_source_reference=external_source_light_reference,
                )
                x_start_pnp = {
                    "source": source_handoff["source"],
                    "convergence": raw_conv_daps.detach().to(device),
                }
                if raw_light_daps is not None:
                    x_start_pnp["lens_light"] = raw_light_daps.detach().to(device)
                if source_handoff["source_override_mode"] != "none":
                    print(
                        "[daps-handoff] source_override=external_reference; "
                        "saved DAPS source remains unchanged; PnP initial source/amplitude use the external reference",
                        flush=True,
                    )
                if inference_randomness_policy == "stage_keyed_v1":
                    pnpdm_seed = derive_inference_stage_seed(run_seed, "pnpdm")
                    seed_all(pnpdm_seed, cuda_all_devices=not parallel_context.enabled)
                    print(
                        "[reproducibility] "
                        f"run={r} PnP-DM stage_seed={pnpdm_seed} "
                        f"policy={inference_randomness_policy}",
                        flush=True,
                    )
                elif daps_rng_state is not None:
                    # Historical continuous-stream behavior.  For a fresh DAPS
                    # stage this also restores the pre-diagnostic boundary so
                    # optional plotting cannot perturb PnP-DM randomness.
                    restore_rng_state(daps_rng_state)

                _pipeline_progress(args, "pnpdm.sample_in_batch.begin", run=int(r))
                src_pnp, conv_pnp, light_pnp, trajs_pnp, amp_a_pnp, amp_b_pnp = sample_in_batch(
                    sampler=pnp_sampler,
                    sampler_mode="pnpdm",
                    model=model,
                    x_start=x_start_pnp,
                    operator=operator,
                    y_n=y_n,
                    evaluator=sampling_evaluator,
                    verbose=args.verbose,
                    record=output_policy.trajectory.record,
                    batch_size=stage_batch_sizes.pnpdm,
                    gt=gt,
                    args=args,
                    root=root,
                    run_id=r,
                    inv_source_transform=inv_source_transform,
                    inv_convergence_transform=inv_convergence_transform,
                    inv_lens_light_transform=inv_lens_light_transform,
                    font=font,
                    skip_first_diffusion=False,
                    observation_mode=observation_mode,
                    inference_mode=inference_mode,
                    model_conditioning=model_conditioning,
                    gt_source_amp=trajectory_gt_source_amp,
                    gt_lens_amp=trajectory_gt_lens_amp,
                    lensed_source_mask_bundle=lensed_source_mask_bundle,
                    gt_source_pixel_scale=gt_source_pixel_scale,
                    gt_kappa_center_yx=gt_kappa_center_yx,
                    gt_lens_light_center_yx=gt_lens_light_center_yx,
                    reviewed_light_exclusion_mask=runtime_reviewed_light_exclusion_mask,
                    mock_curation_rows=mock_curation_rows,
                    initial_amp_state={
                        "source": source_handoff["source_amplitude"],
                        "lens_light": amp_b_daps,
                    },
                    observation_center_yx=observation_center_yx,
                    observation_shape_hw=observation_shape_hw,
                    lens_light_reference=fitted_lens_light_reference,
                    external_lens_light_reference=external_lens_light_reference,
                    external_source_light_reference=external_source_light_reference,
                )
                _pipeline_progress(args, "pnpdm.sample_in_batch.end", run=int(r))
                final_source_likelihood_source = (
                    "external"
                    if (
                        external_source_light_reference is not None
                        and getattr(operator, "source_likelihood_uses_external", False)
                    )
                    else "latent"
                )
                final_lens_light_likelihood_source = (
                    "external"
                    if (
                        external_lens_light_reference is not None
                        and getattr(operator, "lens_light_likelihood_uses_external", False)
                    )
                    else "latent"
                )
                if checkpoint_enabled:
                    _register_final_run_likelihood_ownership(
                        final_source_likelihood_source,
                        final_lens_light_likelihood_source,
                    )
                    checkpoint_path = save_final_run_checkpoint(
                        result_root=root,
                        run_id=r,
                        sample_ids=run_checkpoint_sample_ids,
                        inference_seed=run_seed,
                        scientific_config_sha256=run_checkpoint_scientific_hash,
                        runtime_fingerprint=run_checkpoint_runtime_fingerprint,
                        sampling_mode=str(sl_mode),
                        inference_mode=str(inference_mode),
                        source=src_pnp,
                        convergence=conv_pnp,
                        lens_light=light_pnp,
                        source_amplitude=amp_a_pnp,
                        lens_light_amplitude=amp_b_pnp,
                        final_source_likelihood_source=final_source_likelihood_source,
                        final_lens_light_likelihood_source=final_lens_light_likelihood_source,
                        daps_source=daps_source_final,
                        daps_convergence=daps_convergence_final,
                        daps_lens_light=daps_lens_light_final,
                        daps_source_amplitude=amp_a_daps,
                        daps_lens_light_amplitude=amp_b_daps,
                        daps_source_likelihood_source=("external" if daps_source_external_now else "latent"),
                        daps_lens_light_likelihood_source=("external" if daps_lens_external_now else "latent"),
                        producer_execution={
                            "mode": "serial",
                            "logical_batch_size": int(total_number),
                            "stage_batch_size": stage_batch_sizes.metadata(),
                            "inference_randomness_policy": inference_randomness_policy,
                            "pnpdm_stage_seed": (
                                derive_inference_stage_seed(run_seed, "pnpdm")
                                if inference_randomness_policy == "stage_keyed_v1"
                                else None
                            ),
                        },
                    )
                    print(
                        f"[run-checkpoint] saved completed run {r}: {checkpoint_path}",
                        flush=True,
                    )
                _postprocess_main(
                    f"regularizer_final.pnpdm.run{r:04d}",
                    _save_stage_final_regularizer_diagnostics,
                    "pnpdm",
                    r,
                    src_pnp,
                    conv_pnp,
                    light_pnp,
                    amp_a_pnp,
                    amp_b_pnp,
                )
                full_src_samples.append(src_pnp)
                full_conv_samples.append(conv_pnp)
                if light_pnp is not None:
                    full_light_samples.append(light_pnp)
                if amp_a_pnp is not None:
                    full_amp_a_samples.append(amp_a_pnp)
                if amp_b_pnp is not None:
                    full_amp_b_samples.append(amp_b_pnp)
                if output_policy.trajectory.save_raw:
                    raw_traj = concat_daps_pnp_trajectories(trajs_daps, trajs_pnp) if output_policy.trajectory.record else None
                    _save_raw_trajectory(root, r, raw_traj)
                    del raw_traj
                del trajs_daps, trajs_pnp
                del raw_src_daps, raw_conv_daps, raw_light_daps, x_start_pnp
    else:
        if sl_mode == "PNPDM" and isinstance(sampler, (tuple, list)):
            sampler_to_use = sampler[1]
            sampler_mode_for_batch = "pnpdm"
        elif sl_mode == "PNPDM":
            sampler_to_use = sampler
            sampler_mode_for_batch = "pnpdm"
        elif sl_mode == "DPS":
            sampler_to_use = sampler
            sampler_mode_for_batch = "dps"
            lens_prior_mode = _resolve_lens_prior_mode(args)
            model = _build_lens_model(args, device, requires_grad=True, has_lens_light_data=use_lens_light if not observation_mode else _as_lens_light_enabled(getattr(args.data, "load_lens_light", False)))
        else:
            sampler_to_use = sampler
            sampler_mode_for_batch = "daps"

        if args.skip_first_diffusion:
            def load_init(path):
                x = torch.from_numpy(np.load(path)).to(device).float()
                if x.dim() == 2:
                    x = x.unsqueeze(0).unsqueeze(0)
                elif x.dim() == 3:
                    x = x.unsqueeze(0)
                elif x.dim() != 4:
                    raise ValueError(f"Unsupported init shape {tuple(x.shape)} from {path}")
                return x
            src_paths = args.src_init_path if isinstance(args.src_init_path, (list, tuple, ListConfig)) else [args.src_init_path]
            conv_paths = args.conv_init_path if isinstance(args.conv_init_path, (list, tuple, ListConfig)) else [args.conv_init_path]
            src_start_list = [load_init(p) for p in src_paths]
            conv_start_list = [load_init(p) for p in conv_paths]
            light_paths = _as_config_list(getattr(args, "light_init_path", None))
            light_start_list = [load_init(p) for p in light_paths] if light_paths else None

        for r in run_execution_plan.logical_run_ids:
            run_seed = derive_inference_run_seed(args.seed, r)
            seed_all(run_seed, cuda_all_devices=not parallel_context.enabled)
            print(f"Run {r} [inference_seed={run_seed}]", flush=True)
            if hasattr(operator, "set_amplitude_run_index"):
                operator.set_amplitude_run_index(r)
            if separate_mock_operator and hasattr(mock_operator, "set_amplitude_run_index"):
                mock_operator.set_amplitude_run_index(r)
            amp_init_overrides = _resolve_amplitude_init_sweeps(args, r)
            if hasattr(operator, "set_amp_init_overrides"):
                operator.set_amp_init_overrides(amp_init_overrides)
            if separate_mock_operator and hasattr(mock_operator, "set_amp_init_overrides"):
                mock_operator.set_amp_init_overrides(amp_init_overrides)
            if args.skip_first_diffusion:
                src_start = src_start_list[r % len(src_start_list)]
                conv_start = conv_start_list[r % len(conv_start_list)]
                x_start = {
                    "source": src_start.repeat(source.shape[0], 1, 1, 1),
                    "convergence": conv_start.repeat(convergence.shape[0], 1, 1, 1),
                }
                light_start = light_start_list[r % len(light_start_list)] if light_start_list else None
                x_start = _attach_lens_light_start_if_needed(x_start, model, light_start)
            else:
                x_start = sampler_to_use.get_start_two_var(convergence.shape[0], model)

            src_samples, conv_samples, light_samples, trajs, amp_a_samples, amp_b_samples = sample_in_batch(
                sampler=sampler_to_use,
                sampler_mode=sampler_mode_for_batch,
                model=model,
                x_start=x_start,
                operator=operator,
                y_n=y_n,
                evaluator=sampling_evaluator,
                verbose=args.verbose,
                record=output_policy.trajectory.record,
                batch_size=(
                    stage_batch_sizes.pnpdm
                    if sampler_mode_for_batch == "pnpdm"
                    else (
                        stage_batch_sizes.daps
                        if sampler_mode_for_batch == "daps"
                        else int(args.batch_size)
                    )
                ),
                gt=gt,
                args=args,
                root=root,
                run_id=r,
                inv_source_transform=inv_source_transform,
                inv_convergence_transform=inv_convergence_transform,
                inv_lens_light_transform=inv_lens_light_transform,
                font=font,
                skip_first_diffusion=args.skip_first_diffusion,
                observation_mode=observation_mode,
                inference_mode=inference_mode,
                model_conditioning=model_conditioning,
                gt_source_amp=trajectory_gt_source_amp,
                gt_lens_amp=trajectory_gt_lens_amp,
                lensed_source_mask_bundle=lensed_source_mask_bundle,
                gt_source_pixel_scale=gt_source_pixel_scale,
                gt_kappa_center_yx=gt_kappa_center_yx,
                gt_lens_light_center_yx=gt_lens_light_center_yx,
                reviewed_light_exclusion_mask=runtime_reviewed_light_exclusion_mask,
                mock_curation_rows=mock_curation_rows,
                observation_center_yx=observation_center_yx,
                observation_shape_hw=observation_shape_hw,
                lens_light_reference=fitted_lens_light_reference,
                external_lens_light_reference=external_lens_light_reference,
                external_source_light_reference=external_source_light_reference,
            )
            _postprocess_main(
                f"regularizer_final.{sampler_mode_for_batch}.run{r:04d}",
                _save_stage_final_regularizer_diagnostics,
                sampler_mode_for_batch,
                r,
                src_samples,
                conv_samples,
                light_samples,
                amp_a_samples,
                amp_b_samples,
            )
            full_src_samples.append(src_samples)
            full_conv_samples.append(conv_samples)
            if light_samples is not None:
                full_light_samples.append(light_samples)
            if amp_a_samples is not None:
                full_amp_a_samples.append(amp_a_samples)
            if amp_b_samples is not None:
                full_amp_b_samples.append(amp_b_samples)
            if output_policy.trajectory.save_raw:
                _save_raw_trajectory(root, r, trajs)
            del trajs

    full_src_samples = torch.stack(full_src_samples, dim=0)
    full_conv_samples = torch.stack(full_conv_samples, dim=0)
    full_light_samples = torch.stack(full_light_samples, dim=0) if full_light_samples else None
    full_amp_a_samples = torch.stack(full_amp_a_samples, dim=0) if full_amp_a_samples else None
    full_amp_b_samples = torch.stack(full_amp_b_samples, dim=0) if full_amp_b_samples else None
    if sl_mode == "BOTH" and run_output_mode != "bundle_only":
        expected_local_runs = int(run_execution_plan.logical_num_runs)
        if len(daps_stage_src_samples) != expected_local_runs or len(daps_stage_conv_samples) != expected_local_runs:
            raise RuntimeError(
                "BOTH-mode stage metrics require one retained DAPS x0y endpoint per run; "
                f"got source={len(daps_stage_src_samples)}, convergence={len(daps_stage_conv_samples)}, "
                f"expected_local={expected_local_runs}, global_num_runs={int(args.num_runs)}"
            )
        full_daps_src_samples = torch.stack(daps_stage_src_samples, dim=0)
        full_daps_conv_samples = torch.stack(daps_stage_conv_samples, dim=0)
        full_daps_light_samples = (
            torch.stack(daps_stage_light_samples, dim=0) if daps_stage_light_samples else None
        )
        full_daps_amp_a_samples = (
            torch.stack(daps_stage_amp_a_samples, dim=0) if daps_stage_amp_a_samples else None
        )
        full_daps_amp_b_samples = (
            torch.stack(daps_stage_amp_b_samples, dim=0) if daps_stage_amp_b_samples else None
        )
    else:
        full_daps_src_samples = full_daps_conv_samples = full_daps_light_samples = None
        full_daps_amp_a_samples = full_daps_amp_b_samples = None

    if parallel_context.enabled:
        shard_path = save_parallel_run_shard(
            root / "run_shard.pt",
            run_ids=run_execution_plan.logical_run_ids,
            tensors={
                "source": full_src_samples,
                "convergence": full_conv_samples,
                "lens_light": full_light_samples,
                "source_amplitude": full_amp_a_samples,
                "lens_light_amplitude": full_amp_b_samples,
                "daps_source": full_daps_src_samples,
                "daps_convergence": full_daps_conv_samples,
                "daps_lens_light": full_daps_light_samples,
                "daps_source_amplitude": full_daps_amp_a_samples,
                "daps_lens_light_amplitude": full_daps_amp_b_samples,
            },
            metadata={
                "rank": int(parallel_context.rank),
                "world_size": int(parallel_context.world_size),
                "execution_mode": run_execution_plan.mode,
                "logical_batch_size": int(run_execution_plan.logical_batch_size),
            },
        )
        print(
            f"[multi-gpu] saved run shard {shard_path} for global runs "
            f"{list(run_execution_plan.logical_run_ids)}",
            flush=True,
        )
        parallel_barrier(parallel_context)
        finalize_parallel_process_group(parallel_context)

        if not parallel_context.is_primary:
            print(
                f"[multi-gpu] rank {parallel_context.rank} finished assigned runs "
                f"{list(run_execution_plan.logical_run_ids)}; aggregate evaluation is owned by rank 0.",
                flush=True,
            )
            return

        # Rank 0 no longer needs its local GPU-resident shard once the durable
        # CPU shard has been written.  Release it before materializing the full
        # global [run,batch,...] tensors for aggregate evaluation.
        full_src_samples = full_conv_samples = full_light_samples = None
        full_amp_a_samples = full_amp_b_samples = None
        full_daps_src_samples = full_daps_conv_samples = full_daps_light_samples = None
        full_daps_amp_a_samples = full_daps_amp_b_samples = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        shard_paths = [
            canonical_root / "execution_shards" / f"rank{rank:04d}" / "run_shard.pt"
            for rank in range(int(parallel_context.world_size))
        ]
        merged = merge_parallel_run_shards(
            shard_paths,
            global_num_runs=int(args.num_runs),
        )
        merge_parallel_worker_artifacts(
            canonical_root,
            world_size=int(parallel_context.world_size),
            cleanup_shards=bool(parallel_context.cleanup_shards),
        )
        root = canonical_root
        full_src_samples = merged["source"].to(operator.device)
        full_conv_samples = merged["convergence"].to(operator.device)
        full_light_samples = (
            None if merged["lens_light"] is None else merged["lens_light"].to(operator.device)
        )
        full_amp_a_samples = (
            None
            if merged["source_amplitude"] is None
            else merged["source_amplitude"].to(operator.device)
        )
        full_amp_b_samples = (
            None
            if merged["lens_light_amplitude"] is None
            else merged["lens_light_amplitude"].to(operator.device)
        )
        full_daps_src_samples = (
            None if merged["daps_source"] is None else merged["daps_source"].to(operator.device)
        )
        full_daps_conv_samples = (
            None
            if merged["daps_convergence"] is None
            else merged["daps_convergence"].to(operator.device)
        )
        full_daps_light_samples = (
            None
            if merged["daps_lens_light"] is None
            else merged["daps_lens_light"].to(operator.device)
        )
        full_daps_amp_a_samples = (
            None
            if merged["daps_source_amplitude"] is None
            else merged["daps_source_amplitude"].to(operator.device)
        )
        full_daps_amp_b_samples = (
            None
            if merged["daps_lens_light_amplitude"] is None
            else merged["daps_lens_light_amplitude"].to(operator.device)
        )

        global_plan = resolve_run_execution_plan(
            getattr(args, "run_execution", None),
            num_runs=int(args.num_runs),
            batch_size=int(args.batch_size),
        )
        global_metadata = global_plan.metadata()
        global_metadata["stage_batch_size"] = stage_batch_sizes.metadata()
        global_metadata["parallel"] = {
            **parallel_context.metadata(),
            "rank": 0,
            "local_rank": int(parallel_context.local_rank),
            "run_ids": list(range(int(args.num_runs))),
            "aggregate_owner": "rank0",
        }
        with open(root / "config.yaml", "w") as handle:
            yaml.safe_dump(OmegaConf.to_container(args, resolve=True), handle)
        (root / "run_execution.json").write_text(
            json.dumps(global_metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        diagnostic_registry = DiagnosticArtifactRegistry(root / "diagnostics")
        if hasattr(operator, "set_diagnostic_artifact_registry"):
            operator.set_diagnostic_artifact_registry(diagnostic_registry)
        if hasattr(operator, "set_runtime_diagnostic_sample_indices"):
            operator.set_runtime_diagnostic_sample_indices(diagnostic_sample_indices)
        if hasattr(operator, "set_regularizer_diagnostic_output_dir"):
            operator.set_regularizer_diagnostic_output_dir(
                root / "diagnostics" / "regularizers"
                if runtime_diagnostic_selection.enabled
                else None
            )
        if hasattr(operator, "set_amplitude_diagnostic_output_dir"):
            operator.set_amplitude_diagnostic_output_dir(
                root / "diagnostics" / "amplitudes"
                if runtime_diagnostic_selection.enabled
                else None
            )
        print(
            f"[multi-gpu] rank 0 merged {parallel_context.world_size} worker shards into "
            f"global [run,batch] tensors with R={int(args.num_runs)}, B={int(total_number)}.",
            flush=True,
        )

    if final_run_checkpoint_likelihood["source"] is not None:
        final_external_source_light_likelihood = (
            final_run_checkpoint_likelihood["source"] == "external"
        )
        final_external_lens_light_likelihood = (
            final_run_checkpoint_likelihood["lens_light"] == "external"
        )
    else:
        final_external_source_light_likelihood = bool(
            external_source_light_reference is not None
            and getattr(operator, "source_likelihood_uses_external", False)
        )
        final_external_lens_light_likelihood = bool(
            external_lens_light_reference is not None
            and getattr(operator, "lens_light_likelihood_uses_external", False)
        )
    def _materialize_endpoint_views(
        stage_source_samples,
        stage_convergence_samples,
        stage_lens_light_samples,
        stage_amp_a_samples,
        stage_amp_b_samples,
        *,
        source_likelihood_external,
        lens_light_likelihood_external,
    ):
        """Render one canonical endpoint while preserving active ownership semantics."""
        R_stage, B_stage = stage_source_samples.shape[:2]
        previous_source_external = bool(getattr(operator, "source_likelihood_uses_external", False))
        previous_lens_external = bool(getattr(operator, "lens_light_likelihood_uses_external", False))
        try:
            if source_likelihood_external:
                if external_source_light_reference is None:
                    raise RuntimeError(
                        "Endpoint materialization requested external source ownership without a reference"
                    )
                operator.set_external_source_light_reference(
                    external_source_light_reference
                )
            if lens_light_likelihood_external:
                if external_lens_light_reference is None:
                    raise RuntimeError(
                        "Endpoint materialization requested external lens-light ownership without a reference"
                    )
                operator.set_external_lens_light_reference(
                    external_lens_light_reference
                )
            if hasattr(operator, "set_source_likelihood_source"):
                operator.set_source_likelihood_source(
                    "external" if source_likelihood_external else "latent"
                )
            if hasattr(operator, "set_lens_light_likelihood_source"):
                operator.set_lens_light_likelihood_source(
                    "external" if lens_light_likelihood_external else "latent"
                )
            comps = render_endpoint_runs(
                stage_source_samples, stage_convergence_samples,
                stage_lens_light_samples, stage_amp_a_samples, stage_amp_b_samples,
                forward_components=lambda src, kap, light, amp_a, amp_b: (
                    _forward_measurement_components_with_explicit_amplitudes(
                        operator, src, kap, light, amp_a, amp_b
                    )
                ),
            )
        finally:
            if external_source_light_reference is not None:
                operator.set_external_source_light_reference(external_source_light_reference)
            if external_lens_light_reference is not None:
                operator.set_external_lens_light_reference(external_lens_light_reference)
            if hasattr(operator, "set_source_likelihood_source"):
                operator.set_source_likelihood_source(
                    "external" if previous_source_external else "latent"
                )
            if hasattr(operator, "set_lens_light_likelihood_source"):
                operator.set_lens_light_likelihood_source(
                    "external" if previous_lens_external else "latent"
                )

        if source_likelihood_external:
            source_views = external_source_light_reference.evaluation_views(R_stage)
            source_eval = source_views["model_physical"]
        else:
            source_eval = _scale_lightlike_for_display(stage_source_samples, stage_amp_a_samples)

        lens_likelihood_pre_psf = None
        if lens_light_likelihood_external:
            lens_views = external_lens_light_reference.evaluation_views(R_stage)
            lens_eval = lens_views["model_physical"]
            lens_likelihood_pre_psf = lens_views.get("measurement_pre_psf_physical")
        else:
            lens_eval = (
                _scale_lightlike_for_display(stage_lens_light_samples, stage_amp_b_samples)
                if stage_lens_light_samples is not None
                else None
            )

        return {
            "components": comps,
            "y": comps["total"].view(R_stage, B_stage, *comps["total"].shape[1:]),
            "y_source_only": comps["source"].view(
                R_stage, B_stage, *comps["source"].shape[1:]
            ),
            "source_eval": source_eval,
            "lens_eval": lens_eval,
            "lens_likelihood_pre_psf": lens_likelihood_pre_psf,
        }

    def _context_sample(value, sample_index: int, batch_size: int):
        if value is None:
            return None
        if torch.is_tensor(value):
            if value.ndim > 0 and int(value.shape[0]) == int(batch_size):
                return value[int(sample_index)]
            if value.ndim > 0 and int(value.shape[0]) == 1:
                return value[0]
            return value
        arr = np.asarray(value)
        if arr.ndim > 0 and int(arr.shape[0]) == int(batch_size):
            return arr[int(sample_index)]
        if arr.ndim > 0 and int(arr.shape[0]) == 1:
            return arr[0]
        return value

    def _persist_canonical_stage_without_trajectory(
        *,
        stage_name: str,
        canonical_field: str,
        stage_source_samples,
        stage_convergence_samples,
        stage_lens_light_samples,
        stage_amp_a_samples,
        stage_amp_b_samples,
        source_likelihood_external: bool,
        lens_light_likelihood_external: bool,
    ) -> None:
        """Persist canonical per-sample final artifacts without trajectory ownership.

        This is the production path for trajectory-free full runs and resumed
        final-run checkpoints.  Measurement products are freshly rendered from
        the exact canonical maps written below; no historical trajectory y-hat is
        used as an independent owner.
        """
        views = _materialize_endpoint_views(
            stage_source_samples,
            stage_convergence_samples,
            stage_lens_light_samples,
            stage_amp_a_samples,
            stage_amp_b_samples,
            source_likelihood_external=bool(source_likelihood_external),
            lens_light_likelihood_external=bool(lens_light_likelihood_external),
        )
        R_stage, B_stage = stage_convergence_samples.shape[:2]
        conv_crop = build_lens_plane_measurement_crop(operator.geometry, "convergence")
        light_crop = build_lens_plane_measurement_crop(operator.geometry, "lens_light")
        valid_context = getattr(operator, "valid_pixel_mask", None)

        for run_idx in range(int(R_stage)):
            for sample_idx in range(int(B_stage)):
                source_np = views["source_eval"][run_idx, sample_idx].detach().squeeze().cpu().numpy()
                conv_np = stage_convergence_samples[run_idx, sample_idx].detach().squeeze().cpu().numpy()
                light_np = (
                    None
                    if views["lens_eval"] is None
                    else views["lens_eval"][run_idx, sample_idx].detach().squeeze().cpu().numpy()
                )
                yhat_np = views["y"][run_idx, sample_idx].detach().squeeze().cpu().numpy()
                yhat_source_np = views["y_source_only"][run_idx, sample_idx].detach().squeeze().cpu().numpy()
                y_np = y[sample_idx].detach().squeeze().cpu().numpy()
                y_n_np = y_n[sample_idx].detach().squeeze().cpu().numpy()
                sigma_this = _resolve_sigma_for_sample(sigma, sample_idx, int(B_stage))
                sigma_np = sigma_this.detach().cpu().numpy() if torch.is_tensor(sigma_this) else float(sigma_this)
                gt_source_np = gt_source_eval[sample_idx].detach().squeeze().cpu().numpy()
                gt_conv_np = gt_convergence_eval[sample_idx].detach().squeeze().cpu().numpy()
                gt_light_np = (
                    None
                    if gt_lens_light_eval is None
                    else gt_lens_light_eval[sample_idx].detach().squeeze().cpu().numpy()
                )
                resid_source_np = np.nan_to_num(source_np - gt_source_np)
                resid_conv_np = np.nan_to_num(conv_np - gt_conv_np)
                resid_light_np = None if light_np is None or gt_light_np is None else np.nan_to_num(light_np - gt_light_np)
                resid_y_np = np.nan_to_num(yhat_np - y_np)
                resid_yn_np = np.nan_to_num((yhat_np - y_n_np) / sigma_np)
                valid_one = _context_sample(valid_context, sample_idx, int(B_stage))
                valid_np = None if valid_one is None else torch.as_tensor(valid_one).detach().squeeze().cpu().numpy()

                sample_tag = f"{sample_idx:05d}/run{run_idx:04d}"
                final_dir = safe_dir(root / "final" / sample_tag / stage_name)
                source_kwargs = {"x0hat_np": None, "x0y_np": None}
                conv_kwargs = {"x0hat_np": None, "x0y_np": None}
                light_kwargs = {"x0hat_np": None, "x0y_np": None}
                source_kwargs[f"{canonical_field}_np"] = source_np
                conv_kwargs[f"{canonical_field}_np"] = conv_np
                light_kwargs[f"{canonical_field}_np"] = light_np

                _save_final_artifacts_per_sample_source(
                    final_dir,
                    yhat_np=yhat_np,
                    resid_src_np=resid_source_np,
                    resid_y_np=resid_y_np,
                    resid_yn_np=resid_yn_np,
                    **source_kwargs,
                )
                _save_final_artifacts_per_sample_conv(
                    final_dir,
                    measurement_crop=conv_crop,
                    yhat_np=yhat_np,
                    resid_conv_np=resid_conv_np,
                    resid_y_np=resid_y_np,
                    resid_yn_np=resid_yn_np,
                    **conv_kwargs,
                )
                _save_final_artifacts_per_sample_measurement(
                    final_dir,
                    yhat_np=yhat_np,
                    resid_y_np=resid_y_np,
                    resid_yn_np=resid_yn_np,
                    yhat_source_only_np=yhat_source_np,
                    valid_pixel_mask_np=valid_np,
                )
                if light_np is not None:
                    _save_final_artifacts_per_sample_lens_light(
                        final_dir,
                        measurement_crop=light_crop,
                        yhat_np=yhat_np,
                        resid_light_np=resid_light_np,
                        resid_y_np=resid_y_np,
                        resid_yn_np=resid_yn_np,
                        **light_kwargs,
                    )

    def _evaluate_stage_metrics(
        stage_source_samples,
        stage_convergence_samples,
        stage_lens_light_samples,
        stage_amp_a_samples,
        stage_amp_b_samples,
        *,
        source_likelihood_external,
        lens_light_likelihood_external,
    ):
        """Evaluate one canonical stage endpoint without changing its ownership semantics."""
        views = _materialize_endpoint_views(
            stage_source_samples,
            stage_convergence_samples,
            stage_lens_light_samples,
            stage_amp_a_samples,
            stage_amp_b_samples,
            source_likelihood_external=source_likelihood_external,
            lens_light_likelihood_external=lens_light_likelihood_external,
        )
        gt_report = {"source": gt_source_eval, "convergence": gt_convergence_eval}
        x_report = {"source": views["source_eval"], "convergence": stage_convergence_samples}
        if has_light_branch and views["lens_eval"] is not None and gt_lens_light_eval is not None:
            gt_report["lens_light"] = gt_lens_light_eval
            x_report["lens_light"] = views["lens_eval"]
        return evaluator.report(
            gt=gt_report,
            measurement=apply_eval_mask(y, eval_mask),
            x=x_report,
            y_recon=apply_eval_mask(views["y"], eval_mask),
        )

    if run_output_mode == "bundle_only":
        final_views = _materialize_endpoint_views(
            full_src_samples,
            full_conv_samples,
            full_light_samples,
            full_amp_a_samples,
            full_amp_b_samples,
            source_likelihood_external=final_external_source_light_likelihood,
            lens_light_likelihood_external=final_external_lens_light_likelihood,
        )
        block_tag = f"start{int(args.start_idx):06d}_n{int(total_number):06d}"
        extra_gt_bundle = {}
        if mock_measurement_selection_records is not None:
            extra_gt_bundle.update(
                selection_records_to_extra_gt(mock_measurement_selection_records)
            )
        mock_noise_extra_gt = mock_noise_parameters_to_extra_gt(mock_noise_parameters)
        if mock_noise_extra_gt is not None:
            extra_gt_bundle.update(mock_noise_extra_gt)
        if (
            not observation_mode
            and not reconstruction_replay_mode
            and lensed_source_mask_bundle is not None
        ):
            # Persist the authoritative synthetic GT arc support used by the
            # mock regularizers. Standalone post-evaluation must not regenerate
            # this scientific mask from a later rendering.
            extra_gt_bundle["synthetic_arc_mask"] = (
                lensed_source_mask_bundle.arc_pixels.detach().cpu()
            )
        from utils.epl_reference import build_mock_mass_references
        mass_references = None
        if not observation_mode and gt_convergence_eval is not None:
            active_light_reference = (external_lens_light_reference
                if final_external_lens_light_likelihood else fitted_lens_light_reference)
            gt_host = (mass_reference_center_state["center_yx"]
                if mass_reference_center_state is not None and
                mass_reference_center_state["metadata"].get("center_mode") == "mock_gt_lens_light" else None)
            mass_references = build_mock_mass_references(
                gt_lens_light=gt_lens_light_eval,
                reconstructed_lens_light=final_views["lens_eval"],
                num_runs=int(args.num_runs), num_images=int(total_number),
                light_pixel_scale=operator.lens_light_pixel_scale,
                measurement_shape_hw=y_n.shape[-2:],
                measurement_pixel_scale=operator.image_pixel_scale,
                gt_host_center_yx=gt_host,
                fitted_geometry=None if active_light_reference is None else active_light_reference.derived_geometry,
                require_fitted_geometry=bool(OmegaConf.select(args, "task.lens_light_reference.enabled", default=False))
                    and not reconstruction_replay_mode)
        bundle = build_inference_bundle(
            mass_references=mass_references,
            config=OmegaConf.to_container(args, resolve=True),
            block_tag=block_tag,
            start_idx=int(args.start_idx),
            num_images=int(total_number),
            num_runs=int(args.num_runs),
            sampling_mode=str(sl_mode),
            name=str(args.name),
            inference_mode=str(inference_mode),
            lens_prior_mode=_resolve_lens_prior_mode(args),
            gt_source=gt_source_eval,
            gt_convergence=gt_convergence_eval,
            gt_y=y,
            y_n=y_n,
            sigma=sigma,
            eval_mask=eval_mask,
            source_redshift=source_redshift,
            lens_redshift=lens_redshift,
            gt_y_source_only=(
                gt_y_source_only_ref_mock
                if (not observation_mode and not reconstruction_replay_mode)
                else None
            ),
            gt_lens_light=gt_lens_light_eval,
            extra_gt=(extra_gt_bundle if extra_gt_bundle else None),
            full_source_samples=full_src_samples,
            full_source_samples_eval=final_views["source_eval"],
            full_convergence_samples=full_conv_samples,
            full_lens_light_samples=full_light_samples,
            full_lens_light_samples_eval=final_views["lens_eval"],
            full_lens_light_likelihood_pre_psf_eval=final_views["lens_likelihood_pre_psf"],
            full_y_samples=final_views["y"],
            full_y_source_only_samples=final_views["y_source_only"],
            source_amplitudes=full_amp_a_samples,
            lens_light_amplitudes=full_amp_b_samples,
            final_source_likelihood_source=(
                "external" if final_external_source_light_likelihood else "latent"
            ),
            final_lens_light_likelihood_source=(
                "external" if final_external_lens_light_likelihood else "latent"
            ),
        )
        bundle_path, meta_path = save_inference_bundle(root, bundle=bundle)
        print(f"Saved inference bundle: {bundle_path}", flush=True)
        print(f"Saved bundle metadata: {meta_path}", flush=True)
        print(
            "[run-output] bundle_only complete; aggregate evaluation/visualization "
            "is intentionally deferred to post_eval.py.",
            flush=True,
        )
        print(f"finish {args.name}!")
        return

    if output_policy.artifacts.per_sample_final and not output_policy.trajectory.record:
        if sl_mode == "BOTH":
            _persist_canonical_stage_without_trajectory(
                stage_name="daps",
                canonical_field="x0y",
                stage_source_samples=full_daps_src_samples,
                stage_convergence_samples=full_daps_conv_samples,
                stage_lens_light_samples=full_daps_light_samples,
                stage_amp_a_samples=full_daps_amp_a_samples,
                stage_amp_b_samples=full_daps_amp_b_samples,
                source_likelihood_external=bool(daps_stage_external_source_likelihood),
                lens_light_likelihood_external=bool(daps_stage_external_lens_light_likelihood),
            )
            _persist_canonical_stage_without_trajectory(
                stage_name="pnpdm",
                canonical_field="x0hat",
                stage_source_samples=full_src_samples,
                stage_convergence_samples=full_conv_samples,
                stage_lens_light_samples=full_light_samples,
                stage_amp_a_samples=full_amp_a_samples,
                stage_amp_b_samples=full_amp_b_samples,
                source_likelihood_external=final_external_source_light_likelihood,
                lens_light_likelihood_external=final_external_lens_light_likelihood,
            )
        elif sl_mode == "DAPS":
            _persist_canonical_stage_without_trajectory(
                stage_name="daps",
                canonical_field="x0y",
                stage_source_samples=full_src_samples,
                stage_convergence_samples=full_conv_samples,
                stage_lens_light_samples=full_light_samples,
                stage_amp_a_samples=full_amp_a_samples,
                stage_amp_b_samples=full_amp_b_samples,
                source_likelihood_external=final_external_source_light_likelihood,
                lens_light_likelihood_external=final_external_lens_light_likelihood,
            )
        elif sl_mode == "PNPDM recon":
            _persist_canonical_stage_without_trajectory(
                stage_name="pnpdm",
                canonical_field="x0hat",
                stage_source_samples=full_src_samples,
                stage_convergence_samples=full_conv_samples,
                stage_lens_light_samples=full_light_samples,
                stage_amp_a_samples=full_amp_a_samples,
                stage_amp_b_samples=full_amp_b_samples,
                source_likelihood_external=final_external_source_light_likelihood,
                lens_light_likelihood_external=final_external_lens_light_likelihood,
            )
        else:
            raise ValueError(
                "trajectory-free per-sample final persistence is not defined for "
                f"sampling_mode={sl_mode!r}"
            )

    def _save_final_metric_outputs(results):
        with open(root / "metrics.json", "w") as f:
            json.dump(results, f, indent=4)
        metric_kwargs = dict(
            metrics=("psnr", "ssim"),
            runs=args.num_runs,
            batch=total_number,
            precision=6,
            include_stats_rows=True,
            row_mode="per_run",
        )
        if sl_mode == "BOTH":
            with open(root / "metrics_pnpdm.json", "w") as f:
                json.dump(results, f, indent=4)
            save_staged_metric_table(
                [
                    ("DAPS handoff (x0y)", root / "metrics_daps.json"),
                    ("PnP-DM final (x)", root / "metrics_pnpdm.json"),
                ],
                root / "metrics_table.txt",
                **metric_kwargs,
            )
        else:
            save_metric(root / "metrics.json", root / "metrics_table.txt", **metric_kwargs)

    if full_amp_a_samples is not None or full_amp_b_samples is not None:
        torch.save(
            {
                "amp_a": None if full_amp_a_samples is None else full_amp_a_samples.detach().cpu(),
                "amp_b": None if full_amp_b_samples is None else full_amp_b_samples.detach().cpu(),
                "convention": (
                    "raw semantic source/lens_light samples; external source endpoint intervals store "
                    "amp_a as the external reference amplitude and ray-trace the fixed source-plane "
                    "profile through the current convergence; external lens-light intervals store amp_b "
                    "as the external reference amplitude while the already-scaled foreground bypasses "
                    "multiplication by amp_b; latent intervals use amp_a*source + amp_b*lens_light"
                ),
                "final_source_likelihood_source": (
                    "external" if final_external_source_light_likelihood else "latent"
                ),
                "final_lens_light_likelihood_source": (
                    "external" if final_external_lens_light_likelihood else "latent"
                ),
            },
            root / "amplitudes.pt",
        )

    def _run_aggregate_evaluation_and_visualization():
        if sl_mode == "BOTH":
            daps_metric_results = _evaluate_stage_metrics(
                full_daps_src_samples,
                full_daps_conv_samples,
                full_daps_light_samples,
                full_daps_amp_a_samples,
                full_daps_amp_b_samples,
                source_likelihood_external=bool(daps_stage_external_source_likelihood),
                lens_light_likelihood_external=bool(daps_stage_external_lens_light_likelihood),
            )
            with open(root / "metrics_daps.json", "w") as f:
                json.dump(daps_metric_results, f, indent=4)

        R, B = full_src_samples.shape[:2]
        src_flat = full_src_samples.reshape(R * B, *full_src_samples.shape[2:])
        kap_flat = full_conv_samples.reshape(R * B, *full_conv_samples.shape[2:])
        amp_a_flat = None if full_amp_a_samples is None else full_amp_a_samples.reshape(R * B, *full_amp_a_samples.shape[2:])
        amp_b_flat = None if full_amp_b_samples is None else full_amp_b_samples.reshape(R * B, *full_amp_b_samples.shape[2:])
        light_flat = (
            None
            if full_light_samples is None
            else full_light_samples.reshape(R * B, *full_light_samples.shape[2:])
        )
        aggregate_external_source_reference = None
        aggregate_external_reference = None
        if final_external_source_light_likelihood:
            aggregate_external_source_reference = external_source_light_reference.repeat_runs(R)
            operator.set_external_source_light_reference(aggregate_external_source_reference)
        if final_external_lens_light_likelihood:
            aggregate_external_reference = external_lens_light_reference.repeat_runs(R)
            operator.set_external_lens_light_reference(aggregate_external_reference)
        try:
            final_measurement_components = _forward_measurement_components_with_explicit_amplitudes(
                operator,
                src_flat,
                kap_flat,
                light_flat,
                amp_a_flat,
                amp_b_flat,
            )
            y_flat = final_measurement_components["total"]
            y_source_only_flat = final_measurement_components["source"]
            y_source_only_pre_psf_flat = final_measurement_components["source_pre_psf"]
        finally:
            if aggregate_external_source_reference is not None:
                operator.set_external_source_light_reference(external_source_light_reference)
            if aggregate_external_reference is not None:
                operator.set_external_lens_light_reference(external_lens_light_reference)
        full_y_samples = y_flat.view(R, B, *y_flat.shape[1:])
        full_y_source_only_samples = y_source_only_flat.view(R, B, *y_source_only_flat.shape[1:])
        full_y_source_only_pre_psf_samples = y_source_only_pre_psf_flat.view(
            R, B, *y_source_only_pre_psf_flat.shape[1:]
        )
        y_display_flat = final_measurement_components.get("total_full", y_flat)
        full_y_display_samples = y_display_flat.view(R, B, *y_display_flat.shape[1:])

        if final_external_source_light_likelihood:
            source_external_eval_views = external_source_light_reference.evaluation_views(R)
            full_src_samples_eval = source_external_eval_views["model_physical"]
        else:
            full_src_samples_eval = _scale_lightlike_for_display(full_src_samples, full_amp_a_samples)
        if final_external_lens_light_likelihood:
            external_eval_views = external_lens_light_reference.evaluation_views(R)
            # Latent/lens-plane metrics and radial profiles must use the model-grid
            # physical foreground. Measurement panels already use the rendered
            # total/source-only likelihood products on the measurement grid.
            full_light_samples_eval = external_eval_views["model_physical"]
        else:
            full_light_samples_eval = (
                _scale_lightlike_for_display(full_light_samples, full_amp_b_samples)
                if full_light_samples is not None
                else None
            )
        measurement_eval = apply_eval_mask(y, eval_mask)
        y_n_eval = apply_eval_mask(y_n, eval_mask)
        full_y_samples_eval = apply_eval_mask(full_y_samples, eval_mask)

        substructure_er_metadata = substructure_er_evaluation_metadata
        substructure_er_center_yx = (
            None
            if substructure_er_metadata is None
            else substructure_er_metadata.get("host_center_yx_kappa")
        )

        if not observation_mode:
            file_tag = "both" if sl_mode == "BOTH" else sampler_mode_for_batch
            save_radial_profiles_all_runs(
                image_dir=safe_dir(root / "samples"),
                full_source_samples=full_src_samples_eval,
                full_kappa_samples=full_conv_samples,
                full_lens_light_samples=full_light_samples_eval,
                gt_source=gt_source_eval,
                gt_kappa=gt_convergence_eval,
                gt_lens_light=gt_lens_light_eval,
                pixel_scale_source=float(operator.source_pixel_scale),
                pixel_scale_kappa=float(operator.kappa_pixel_scale),
                pixel_scale_lens_light=float(operator.lens_light_pixel_scale),
                kappa_center_yx=substructure_er_center_yx,
                file_tag=file_tag,
                frac_curve_stat="median",
                kappa_logx=True,
                kappa_logy=True,
                source_logx=False,
                source_logy=False,
                lens_light_logx=False,
                lens_light_logy=False,
                eps_frac_kappa=1e-8,
                eps_frac_source=1e-6,
                eps_frac_lens_light=1e-6,
            )

            gt_report = {"source": gt_source_eval, "convergence": gt_convergence_eval}
            x_report = {"source": full_src_samples_eval, "convergence": full_conv_samples}
            if has_light_branch and full_light_samples is not None and gt_lens_light_eval is not None:
                gt_report["lens_light"] = gt_lens_light_eval
                x_report["lens_light"] = full_light_samples_eval
            results = evaluator.report(
                gt=gt_report,
                measurement=measurement_eval,
                x=x_report,
                y_recon=full_y_samples_eval,
            )
            out = evaluate_runs_select_and_summarize(
                results=results,
                full_y_samples=full_y_samples,
                y_n=y_n,
                sigma=sigma,
                eval_mask=eval_mask,
                out_dir=root,
                full_kappa_samples=full_conv_samples,
                gt_kappa=gt_convergence_eval,
                full_source_samples=full_src_samples_eval,
                gt_source=gt_source_eval,
                full_lens_light_samples=full_light_samples_eval,
                gt_lens_light=gt_lens_light_eval,
                pixel_scale_source=operator.source_pixel_scale,
                pixel_scale_kappa=operator.kappa_pixel_scale,
                pixel_scale_lens_light=operator.lens_light_pixel_scale,
                einstein_radius_center_yx=substructure_er_center_yx,
                substructure_einstein_radius_metadata=substructure_er_metadata,
            )
            best_run_per_sample = np.asarray(out["best_run_idx"], dtype=int)
            chi2_per_sample = np.asarray(out["chi2_best"], dtype=float)
            nvalid_per_sample = np.asarray(out["nvalid_best"], dtype=float)
            chi2_per_valid_sample = np.asarray(out["chi2_per_valid_best"], dtype=float)

            # Shared readable mock report. This is deliberately a post-inference
            # product: failures here must not alter the completed reconstruction.
            _mock_lens_scalar_results = {"enabled": False, "reason": "convergence_unavailable"}
            if full_conv_samples is not None and gt_convergence_eval is not None:
                _mock_lens_scalar_results = _postprocess_main(
                    "mock_lens_scalar_evaluation",
                    evaluate_mock_lens_scalars,
                    out_dir=root / "supplementary" / "mass",
                    config=OmegaConf.to_container(args, resolve=True),
                    sample_ids=list(range(int(args.start_idx), int(args.start_idx) + int(B))),
                    best_run_idx=best_run_per_sample,
                    keep_mask=np.asarray(out["keep_mask"], dtype=bool),
                    gt_convergence=gt_convergence_eval,
                    full_convergence_samples=full_conv_samples,
                    convergence_pixel_scale=float(operator.kappa_pixel_scale),
                    gt_lens_light=gt_lens_light_eval,
                    full_lens_light_samples_eval=full_light_samples_eval,
                    lens_light_pixel_scale=float(operator.lens_light_pixel_scale),
                    er_chunk_size=max(1, min(128, int(B))),
                    save_detailed_tables=False,
                    default={"enabled": False, "reason": "postprocess_failed"},
                )

            _mock_arc_mask = (
                None
                if lensed_source_mask_bundle is None
                else lensed_source_mask_bundle.arc_pixels.detach().cpu()
            )
            _mock_metrics = _postprocess_main(
                "mock_readable_metrics",
                compute_mock_evaluation_metrics,
                sample_ids=list(range(int(args.start_idx), int(args.start_idx) + int(B))),
                best_run_idx=best_run_per_sample,
                gt_eligible_mask=np.asarray(out["keep_mask"], dtype=bool),
                full_y_samples=full_y_samples.detach().cpu(),
                y_n=y_n.detach().cpu(),
                sigma=(sigma.detach().cpu() if torch.is_tensor(sigma) else sigma),
                eval_mask=(None if eval_mask is None else eval_mask.detach().cpu()),
                full_y_source_only_samples=(
                    None if full_y_source_only_samples is None else full_y_source_only_samples.detach().cpu()
                ),
                gt_y=y.detach().cpu(),
                gt_y_source_only=(
                    None if gt_y_source_only_ref_mock is None else gt_y_source_only_ref_mock.detach().cpu()
                ),
                arc_mask=_mock_arc_mask,
                full_kappa_samples=(None if full_conv_samples is None else full_conv_samples.detach().cpu()),
                gt_kappa=(None if gt_convergence_eval is None else gt_convergence_eval.detach().cpu()),
                full_source_samples=(None if full_src_samples_eval is None else full_src_samples_eval.detach().cpu()),
                gt_source=(None if gt_source_eval is None else gt_source_eval.detach().cpu()),
                full_lens_light_samples=(
                    None if full_light_samples_eval is None else full_light_samples_eval.detach().cpu()
                ),
                gt_lens_light=(
                    None if gt_lens_light_eval is None else gt_lens_light_eval.detach().cpu()
                ),
                pixel_scale_kappa=float(operator.kappa_pixel_scale),
                pixel_scale_source=float(operator.source_pixel_scale),
                pixel_scale_lens_light=float(operator.lens_light_pixel_scale),
                einstein_radius_center_yx=substructure_er_center_yx,
                chunk_size=max(1, min(128, int(B))),
                lens_scalar_metrics=(
                    _mock_lens_scalar_results.get("metrics")
                    if isinstance(_mock_lens_scalar_results, dict)
                    else None
                ),
                chi2_per_valid_all=np.asarray(out["chi2_per_valid_all"], dtype=float),
                default=None,
            )
            if _mock_metrics is not None:
                _postprocess_main(
                    "mock_readable_report",
                    save_mock_evaluation_report,
                    out_root=root,
                    metrics=_mock_metrics,
                    report_prefix="mock_batch",
                    large_population=False,
                    default=None,
                )

            n_panel = min(10, len(best_run_per_sample))
            mode_label = {"DAPS": "DAPS recon", "PNPDM recon": "PnPDM recon", "DPS": "DPS recon", "BOTH": "Joint recon"}.get(sl_mode, "DAPS")
            _rank_C = int(y_n.shape[1]) if torch.is_tensor(y_n) and y_n.ndim >= 4 else 1
            _base_rank_prefix = (
                f"{mode_label.lower()}_{_panel_mode_from_inference_mode(inference_mode)}_light_chi2_ranked_grid"
                if (has_light_branch and full_light_samples is not None and gt_lens_light_eval is not None)
                else f"{mode_label.lower()}_{_panel_mode_from_inference_mode(inference_mode)}_chi2_ranked_grid"
            )
            for _rank_suffix, _rank_mode in (("top10", "top"), ("percentile", "percentile")):
                for _band_idx, _band_name, _rank_out_name in ranked_grid_band_specs(
                    f"{_base_rank_prefix}_{_rank_suffix}",
                    getattr(operator, "bands", ["i"]),
                    _rank_C,
                ):
                    plot_chi2_ranked_grid(
                        root=root,
                        source=gt_source_eval,
                        convergence=gt_convergence_eval,
                        gt_lens_light=gt_lens_light_eval,
                        y_gt=y,
                        y_n=y_n,
                        full_src_samples=full_src_samples_eval,
                        full_conv_samples=full_conv_samples,
                        full_lens_light_samples=full_light_samples_eval,
                        full_y_samples=full_y_samples,
                        full_y_source_only_samples=full_y_source_only_samples,
                        sigma=sigma,
                        best_run_per_sample=best_run_per_sample,
                        chi2_per_sample=chi2_per_sample,
                        chi2_per_valid_sample=chi2_per_valid_sample,
                        valid_pixel_count_per_sample=nvalid_per_sample,
                        n_samples=n_panel,
                        ascending=True,
                        sampler_label=mode_label,
                        panel_mode=_panel_mode_from_inference_mode(inference_mode),
                        out_name=_rank_out_name,
                        rank_mode=_rank_mode,
                        rank_by="abs_chi2_minus_nu",
                        band_index=_band_idx,
                        band_name=_band_name,
                        fov_source_arcsec=operator.source_fov,
                        fov_conv_arcsec=operator.kappa_fov,
                        fov_light_arcsec=operator.lens_light_fov,
                        fov_meas_arcsec=operator.image_fov,
                    )
            markdown_text = evaluator.display(results)
            (root / "eval.md").write_text(markdown_text)
            print(markdown_text)
            _save_final_metric_outputs(results)
            if powerlaw_truth is not None:
                from utils.mock_powerlaw import save_mock_production_evaluation
                save_mock_production_evaluation(
                    root=root, args=args, operator=operator, truth=powerlaw_truth,
                    arc_mask=_mock_arc_mask,
                    source_init_values=resolve_source_init_values_from_config(args, R),
                    panel_mode=_panel_mode_from_inference_mode(inference_mode), sampler_label=mode_label,
                    canonical_state={"DAPS": "daps_x0y", "BOTH": "both_pnpdm_x",
                                     "PNPDM recon": "pnpdm_x", "DPS": "dps_final"}.get(sl_mode, str(sl_mode)),
                    y_n=y_n, sigma=sigma, eval_mask=eval_mask,
                    full_y_samples=full_y_samples,
                    full_y_source_only_samples=full_y_source_only_samples,
                    full_y_source_only_pre_psf_samples=full_y_source_only_pre_psf_samples,
                    full_source_samples=full_src_samples_eval, full_convergence_samples=full_conv_samples,
                    full_lens_light_samples=full_light_samples_eval,
                    full_source_amplitudes=full_amp_a_samples, full_lens_light_amplitudes=full_amp_b_samples)
        else:
            # Observation mode now uses placeholder GT tensors for source / convergence / lens light
            # while keeping y as the observed measurement, so the evaluation pipeline remains shape-consistent.
            gt_report = {"source": gt_source_eval, "convergence": gt_convergence_eval}
            x_report = {"source": full_src_samples_eval, "convergence": full_conv_samples}
            if has_light_branch and full_light_samples is not None and gt_lens_light_eval is not None:
                gt_report["lens_light"] = gt_lens_light_eval
                x_report["lens_light"] = full_light_samples_eval
            results = evaluator.report(gt=gt_report, measurement=measurement_eval, x=x_report, y_recon=full_y_samples_eval)
            _save_final_metric_outputs(results)
            markdown_text = evaluator.display(results)
            (root / "eval.md").write_text(markdown_text)
            print(markdown_text)

            source_init_values = resolve_source_init_values_from_config(args, R)

            mode_label = {"DAPS": "DAPS recon", "PNPDM recon": "PnPDM recon", "DPS": "DPS recon", "BOTH": "Joint recon"}.get(sl_mode, "DAPS")
            production_lens_reference = (
                external_lens_light_reference
                if final_external_lens_light_likelihood
                else fitted_lens_light_reference
            )
            component_ownership = {
                "source": {
                    "final_owner": "external" if final_external_source_light_likelihood else "latent",
                    "external_reference_configured": bool(external_source_light_reference is not None),
                },
                "convergence": {
                    "final_owner": "latent",
                    "external_reference_configured": False,
                },
                "lens_light": {
                    "final_owner": "external" if final_external_lens_light_likelihood else "latent",
                    "external_reference_configured": bool(external_lens_light_reference is not None),
                },
            }
            save_observation_evaluation(
                observation_arc_mask_correction=getattr(dataset, "observation_arc_mask_correction", None),
                root=root,
                y_n=y_n,
                sigma=sigma,
                eval_mask=eval_mask,
                full_y_samples=full_y_samples,
                full_y_source_only_samples=full_y_source_only_samples,
                full_y_source_only_pre_psf_samples=full_y_source_only_pre_psf_samples,
                full_source_samples=full_src_samples_eval,
                full_convergence_samples=full_conv_samples,
                full_lens_light_samples=full_light_samples_eval,
                full_source_amplitudes=full_amp_a_samples,
                full_lens_light_amplitudes=full_amp_b_samples,
                source_init_values=source_init_values,
                source_pixel_scale=float(operator.source_pixel_scale),
                convergence_pixel_scale=float(operator.kappa_pixel_scale),
                lens_light_pixel_scale=float(operator.lens_light_pixel_scale),
                source_fov=float(operator.source_fov),
                source_grid_center=(float(operator.geometry.source_center_x), float(operator.geometry.source_center_y)),
                convergence_fov=float(operator.kappa_fov),
                lens_light_fov=float(operator.lens_light_fov),
                measurement_fov=float(operator.image_fov),
                panel_mode=_panel_mode_from_inference_mode(inference_mode),
                sampler_label=mode_label,
                top_k=10,
                canonical_state={
                    "DAPS": "daps_x0y",
                    "PNPDM recon": "pnpdm_x",
                    "BOTH": "both_pnpdm_x",
                    "DPS": "dps_final",
                }.get(sl_mode, str(sl_mode)),
                measurement_center_yx=observation_center_yx,
                measurement_shape_hw=observation_shape_hw,
                lens_light_reference=(
                    None
                    if production_lens_reference is None
                    else production_lens_reference.model_physical.detach().cpu()
                ),
                lens_light_reference_label=(
                    "External lens light (active)"
                    if final_external_lens_light_likelihood
                    else "Full lens-light reference"
                ),
                source_plane_labels=(
                    [f"Source {idx + 1}" for idx in range(int(getattr(operator, "source_plane_count", 1)))]
                    if bool(getattr(operator, "source_planes_enabled", False))
                    else None
                ),
                display_y_n=(
                    getattr(operator, "display_observation", None)
                    if torch.is_tensor(getattr(operator, "display_observation", None))
                    else y_n
                ),
                full_y_display_samples=full_y_display_samples,
                display_valid_mask=getattr(operator, "detector_valid_pixel_mask", None),
                production_config=getattr(args, "production", None),
                observation_meta=obs_meta,
                lens_light_reference_geometry=(
                    None
                    if production_lens_reference is None
                    else production_lens_reference.derived_geometry
                ),
                lens_light_reference_measurement=(
                    None
                    if production_lens_reference is None
                    else production_lens_reference.measurement_post_psf_physical.detach().cpu()
                ),
                component_ownership=component_ownership,
                final_state_coherence={
                    "schema_version": 1,
                    "status": "coherent_by_construction",
                    "evaluation_state_coherent": True,
                    "evaluation_forward_source": "canonical_sampler_return_forward",
                    "persistence_coherence_gate": True,
                },
                production_arc_mask=(
                    operator._diagnostic_arc_mask(y_n).detach().cpu()
                    if str(getattr(operator, "lens_light_mask_type", "none") or "none").lower()
                    in {"annulus", "default_arc", "default_baseline_arc"}
                    else None
                ),
            )

            if bool(getattr(operator, "source_planes_enabled", False)):
                if full_amp_a_samples is None:
                    raise RuntimeError(
                        "source-plane final diagnostics require persisted per-source-plane amplitudes"
                    )
                diag_root = root / "diagnostics" / "source_planes"
                flat_count = int(R * B)
                for run_idx in range(R):
                    for sample_idx in range(B):
                        flat_idx = run_idx * B + sample_idx
                        rendered_sample = {}
                        for key, value in final_measurement_components.items():
                            if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == flat_count:
                                rendered_sample[key] = value[flat_idx : flat_idx + 1]
                            else:
                                rendered_sample[key] = value
                        save_source_plane_final_diagnostic(
                            rendered=rendered_sample,
                            measurement=y_n[sample_idx : sample_idx + 1],
                            sigma=sigma[sample_idx : sample_idx + 1],
                            source_amplitude=full_amp_a_samples[run_idx, sample_idx],
                            output_dir=(
                                diag_root
                                / f"run{run_idx:04d}"
                                / f"sample{start_idx + sample_idx:05d}"
                            ),
                        )

    _postprocess_main(
        "aggregate_evaluation_and_visualization",
        _run_aggregate_evaluation_and_visualization,
    )

    if hasattr(operator, "save_regularizer_diagnostics"):
        def _save_regularizer_diagnostics():
            saved_diag = operator.save_regularizer_diagnostics()
            if saved_diag:
                print(f"saved regularizer diagnostics: {saved_diag}", flush=True)
            return saved_diag

        _postprocess_main(
            "regularizer_diagnostics",
            _save_regularizer_diagnostics,
        )

    postprocess_failure_log = root / "postprocess_failures.jsonl"
    if postprocess_failure_log.is_file():
        print(
            "Inference completed with one or more non-fatal postprocess failures; "
            f"see {postprocess_failure_log}",
            flush=True,
        )

    print(f"finish {args.name}!")


if __name__ == "__main__":
    main()
