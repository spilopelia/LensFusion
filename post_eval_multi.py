import json
import logging
from pathlib import Path

import hydra
import numpy as np
import matplotlib.pyplot as plt
import setproctitle
import torch
import wandb
import yaml
from omegaconf import ListConfig, OmegaConf


from data import get_dataset
from eval import Evaluator, get_eval_fn
from forward_operator import get_operator
from forward_operator import build_inv_latent_transforms_from_operator_config
from cores.prior_adapter import lens_light_present, normalize_lens_prior_mode
from sampler import Trajectory, get_sampler
from utils.plot_metrics_traj import (
    _plot_amp_trend_for_sample,
    _plot_er_trend_for_sample,
    _plot_hlr_trend_for_sample,
    _plot_metrics_for_sample,
    _plot_physical_range_trend_for_sample,
    evaluate_runs_select_and_summarize,
)
from utils.print_metrics import save_metric, save_staged_metric_table
from utils.mock_operator import build_mock_operator_from_task_config
from utils.reproducibility import (
    configure_runtime_reproducibility,
    resolve_mock_randomness_base_seed,
    resolve_mock_randomness_policy,
    seed_all,
)
from utils.output_policy import resolve_output_artifact_policy
from utils.observation_likelihood import configure_observation_likelihood
from utils.reconstruction_replay import load_reconstruction_replay_realization
from utils.mock_substructure import prepare_mock_substructure_fields
from forward_operator.lensed_source_masks import load_lensed_source_mask_bundle
from utils.trajectory_contract import build_strong_lensing_trajectory_view
from utils.video_pipeline import load_optional_font, render_videos_for_sample, select_video_display_context
from utils.trajectory_diagnostics import (
    brightest_center,
    save_chi2_trend,
    save_measurement_likelihood_diagnostics,
    save_final_radial_profile,
)
from utils.observation_evaluation import save_observation_evaluation, resolve_source_init_values_from_config
from utils.spatial import (
    map_center_yx_between_grids,
    apply_spatial_crop,
    build_lens_plane_measurement_crop,
    resample_centered_field_to_fov,
)
from utils.helpers import (
    _as_lens_light_enabled,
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
from utils.utils import (
    _save_final_artifacts_per_sample_conv,
    _save_final_artifacts_per_sample_lens_light,
    _save_final_artifacts_per_sample_measurement,
    _save_final_artifacts_per_sample_source,
    _save_gt_per_sample,
    apply_eval_mask,
    concat_daps_pnp_trajectories,
    plot_chi2_ranked_grid,
    plot_observation_chi2_ranked_grid,
    ranked_grid_band_specs,
    save_radial_profiles_all_runs,
    safe_dir,
    tensor_to_pils_single,
    einstein_radius_hard,
    half_light_radius,
)

logging.getLogger("matplotlib").setLevel(logging.ERROR)


def _obs_ref_value(args, name):
    """Resolve optional observation literature/reference scalar(s)."""
    sentinels = {"", "none", "null", "nan"}
    value = None
    ref_cfg = getattr(args, "observation_reference", None)
    if ref_cfg is not None and hasattr(ref_cfg, name):
        value = getattr(ref_cfg, name)
    legacy = f"observation_reference_{name}"
    if value is None and hasattr(args, legacy):
        value = getattr(args, legacy)
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in sentinels:
        return None
    try:
        arr = np.asarray(OmegaConf.to_container(value, resolve=True) if OmegaConf is not None else value, dtype=float).reshape(-1)
    except Exception:
        try:
            arr = np.asarray([float(value)], dtype=float)
        except Exception:
            return None
    arr = arr[np.isfinite(arr)]
    return arr if arr.size else None


def _obs_ref_vector(args, name, B):
    arr = _obs_ref_value(args, name)
    if arr is None:
        return None
    B = int(B)
    if arr.size == 1:
        return np.full((B,), float(arr[0]), dtype=float)
    if arr.size != B:
        raise ValueError(f"observation_reference.{name} must be scalar or length B={B}; got {arr.size}")
    return arr.astype(float)


def _strip_to_bhw_obs(x):
    if x is None:
        return None
    if torch.is_tensor(x):
        t = x.detach()
    else:
        t = torch.as_tensor(x)
    if t.ndim == 5:
        if t.shape[2] != 1:
            t = t.mean(dim=2, keepdim=True)
        return t[:, :, 0]
    if t.ndim == 4:
        if t.shape[1] != 1:
            t = t.mean(dim=1, keepdim=True)
        return t[:, 0]
    if t.ndim == 3:
        return t
    raise ValueError(f"expected [R,B,C,H,W], [B,C,H,W], or [B,H,W], got {tuple(t.shape)}")


def _observation_best_run_idx(full_y_samples, y_obs, sigma, eval_mask):
    y = y_obs.detach().to(dtype=full_y_samples.dtype, device=full_y_samples.device)
    if y.ndim == 4:
        y = y.unsqueeze(0)
    mask = eval_mask.detach().to(dtype=full_y_samples.dtype, device=full_y_samples.device)
    if mask.ndim == 4:
        mask = mask.unsqueeze(0)
    sig = torch.as_tensor(sigma, dtype=full_y_samples.dtype, device=full_y_samples.device)
    if sig.numel() == 1:
        sig = sig.reshape(1, 1, 1, 1, 1).expand_as(full_y_samples)
    elif sig.shape == full_y_samples.shape:
        pass
    elif sig.shape == y.shape:
        sig = sig.expand_as(full_y_samples)
    elif sig.ndim == 4 and tuple(sig.shape) == tuple(full_y_samples.shape[1:]):
        sig = sig.unsqueeze(0).expand_as(full_y_samples)
    else:
        try:
            sig = torch.broadcast_to(sig, full_y_samples.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"sigma shape {tuple(sig.shape)} cannot broadcast to full_y_samples {tuple(full_y_samples.shape)}"
            ) from exc
    resid = ((full_y_samples - y) / sig.clamp_min(1e-12)) ** 2
    chi2 = (resid * mask).flatten(2).sum(dim=2)  # [R,B]
    return chi2.argmin(dim=0), chi2


def _plot_reference_hexbin(ref, rec, out_path, *, xlabel, ylabel, title):
    ref = np.asarray(ref, dtype=float).reshape(-1)
    rec = np.asarray(rec, dtype=float).reshape(-1)
    good = np.isfinite(ref) & np.isfinite(rec)
    ref, rec = ref[good], rec[good]
    if ref.size == 0:
        return None
    lo = float(min(ref.min(), rec.min()))
    hi = float(max(ref.max(), rec.max()))
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    lo -= 0.05 * span
    hi += 0.05 * span
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(7.0, 9.0), dpi=120, gridspec_kw={"height_ratios": [3, 2]})
    hb = ax0.hexbin(ref, rec, gridsize=30, extent=(lo, hi, lo, hi), mincnt=1, cmap="viridis")
    ax0.plot([lo, hi], [lo, hi], "k--", lw=1.5, label="reference")
    ax0.set_xlim(lo, hi); ax0.set_ylim(lo, hi)
    ax0.set_xlabel(xlabel); ax0.set_ylabel(ylabel); ax0.set_title(title)
    ax0.set_aspect("equal", adjustable="box"); ax0.grid(True, linestyle=":", alpha=0.4); ax0.legend()
    fig.colorbar(hb, ax=ax0, label="count", pad=0.02)
    frac = (rec - ref) / np.clip(np.abs(ref), 1e-12, None)
    ax1.axhline(0.0, color="k", linestyle="--", lw=1.2)
    ax1.scatter(ref, frac, s=18, alpha=0.75)
    ax1.set_xlabel(xlabel); ax1.set_ylabel("(rec - ref) / ref")
    ax1.grid(True, linestyle=":", alpha=0.45)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return str(out_path)


def _plot_observation_reference_metrics(
    *, args, root, full_y_samples, y_n, sigma, eval_mask,
    full_kappa_samples, full_source_samples, full_lens_light_samples,
    operator, sample_ids=None,
):
    """Observation-mode ER/HLR summaries against optional literature references.

    The unity placeholder GT maps in observation mode are intentionally ignored.
    Reference values must be supplied through Hydra, e.g.
      ++observation_reference.kappa_er_arcsec=1.15
      ++observation_reference.source_hlr_arcsec=0.20
      ++observation_reference.lens_light_hlr_arcsec=0.85
    Scalars are broadcast to the batch; lists must match B.
    """
    out_dir = safe_dir(Path(root) / "observation_reference_metrics")
    best_idx, chi2 = _observation_best_run_idx(full_y_samples, y_n, sigma, eval_mask)
    B = int(best_idx.numel())
    sample_ids = list(range(B)) if sample_ids is None else list(sample_ids)

    def best_from_runs(x):
        runs = _strip_to_bhw_obs(x)  # [R,B,H,W]
        if runs.ndim != 4:
            raise ValueError(f"expected run tensor [R,B,H,W], got {tuple(runs.shape)}")
        return runs[best_idx.to(runs.device), torch.arange(B, device=runs.device)]

    summary = {"best_run_idx": best_idx.detach().cpu().numpy().astype(int).tolist()}

    rows_all = []
    if full_kappa_samples is not None:
        kappa_best = best_from_runs(full_kappa_samples).to(operator.device).float()
        er_rec = einstein_radius_hard(kappa_best, float(operator.kappa_pixel_scale)).detach().cpu().numpy()
        er_ref = _obs_ref_vector(args, "kappa_er_arcsec", B)
        rows_all.append(("kappa_er_arcsec", er_ref, er_rec, r"$\theta_{E,\mathrm{ref}}$ [arcsec]", r"$\theta_{E,\mathrm{rec}}$ [arcsec]"))
    if full_source_samples is not None:
        src_best = best_from_runs(full_source_samples).to(operator.device).float().clamp_min(0)
        hlr_src_rec = half_light_radius(src_best, float(operator.source_pixel_scale)).detach().cpu().numpy()
        src_ref = _obs_ref_vector(args, "source_hlr_arcsec", B)
        rows_all.append(("source_hlr_arcsec", src_ref, hlr_src_rec, r"$r_{1/2,\mathrm{source,ref}}$ [arcsec]", r"$r_{1/2,\mathrm{source,rec}}$ [arcsec]"))
    if full_lens_light_samples is not None:
        light_best = best_from_runs(full_lens_light_samples).to(operator.device).float().clamp_min(0)
        hlr_light_rec = half_light_radius(light_best, float(operator.lens_light_pixel_scale)).detach().cpu().numpy()
        light_ref = _obs_ref_vector(args, "lens_light_hlr_arcsec", B)
        rows_all.append(("lens_light_hlr_arcsec", light_ref, hlr_light_rec, r"$r_{1/2,\mathrm{lens\ light,ref}}$ [arcsec]", r"$r_{1/2,\mathrm{lens\ light,rec}}$ [arcsec]"))

    for name, ref, rec, xlabel, ylabel in rows_all:
        table_path = out_dir / f"{name}_reference_table.txt"
        with open(table_path, "w") as f:
            f.write("sample best_run reference_arcsec reconstructed_arcsec frac_error\n")
            for b in range(B):
                ref_b = float("nan") if ref is None else float(ref[b])
                rec_b = float(rec[b]) if np.isfinite(rec[b]) else float("nan")
                frac = (rec_b - ref_b) / ref_b if np.isfinite(ref_b) and abs(ref_b) > 1e-12 else float("nan")
                f.write(f"{sample_ids[b]} {int(best_idx[b].item())} {ref_b:.8g} {rec_b:.8g} {frac:.8g}\n")
        plot_path = None
        if ref is not None:
            plot_path = _plot_reference_hexbin(ref, rec, out_dir / f"{name}_ref_vs_rec_hexbin.png", xlabel=xlabel, ylabel=ylabel, title=f"Observation reference vs reconstruction: {name}")
        else:
            fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=120)
            ax.hist(rec[np.isfinite(rec)], bins=min(20, max(5, B)), alpha=0.85)
            ax.set_xlabel(ylabel); ax.set_ylabel("count"); ax.set_title(f"Reconstruction distribution: {name}\n(no literature/reference value supplied)")
            fig.tight_layout(); plot_path = out_dir / f"{name}_rec_distribution.png"; fig.savefig(plot_path); plt.close(fig); plot_path = str(plot_path)
        summary[name] = {"table": str(table_path), "plot": plot_path, "reference_supplied": ref is not None, "rec_mean": float(np.nanmean(rec)) if np.isfinite(rec).any() else float("nan")}
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _model_lens_prior_mode(model) -> str:
    if isinstance(model, dict):
        return normalize_lens_prior_mode(model.get("_lens_prior_mode", "none"))
    return "none"


def _attach_lens_light_start_if_needed(x_start, model):
    """Add a semantic lens-light start when the resolved mode needs it."""
    if not isinstance(model, dict):
        return x_start
    mode = normalize_lens_prior_mode(model.get("_lens_prior_mode", "none"))
    if lens_light_present(mode) and "lens_light" not in x_start:
        x_start["lens_light"] = torch.zeros_like(x_start["source"])
    return x_start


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
    observation_center_yx=None,
    observation_shape_hw=None,
):
    sampler_mode = str(sampler_mode).lower()
    inference_mode = str(inference_mode).lower()
    output_policy = resolve_output_artifact_policy(args)
    if inv_lens_light_transform is None:
        inv_lens_light_transform = inv_source_transform

    src_samples_list, conv_samples_list, light_samples_list, traj_list = [], [], [], []
    amp_a_list, amp_b_list = [], []
    raw_src_list = [] if return_raw else None
    raw_conv_list = [] if return_raw else None
    raw_light_list = [] if return_raw else None

    has_light_start = ("lens_light" in x_start) and (x_start["lens_light"] is not None)
    has_light_model = isinstance(model, dict) and lens_light_present(_model_lens_prior_mode(model))
    has_light_branch = has_light_start or has_light_model
    num_total = x_start["source"].shape[0]
    kappa_pixel_scale = float(operator.kappa_pixel_scale)
    source_pixel_scale = float(operator.source_pixel_scale)
    lens_light_pixel_scale = float(operator.lens_light_pixel_scale)

    for s in range(0, num_total, batch_size):
        cur_x_src_start = x_start["source"][s:s + batch_size]
        cur_x_conv_start = x_start["convergence"][s:s + batch_size]
        cur_x_light_start = x_start["lens_light"][s:s + batch_size] if has_light_start else None
        cur_y_n = y_n[s:s + batch_size]
        cur_gt_source = gt[0][s:s + batch_size]
        cur_gt_convergence = gt[1][s:s + batch_size]
        cur_gt_y = gt[2][s:s + batch_size]
        cur_gt_lens_light = gt[3][s:s + batch_size] if (has_light_branch and len(gt) >= 5 and gt[3] is not None) else None

        gt_dict = {"source": cur_gt_source, "convergence": cur_gt_convergence, "y": cur_gt_y}
        if cur_gt_lens_light is not None:
            gt_dict["lens_light"] = cur_gt_lens_light

        needs_gt_mask_cache = bool(operator.required_gt_kappa_cache()) if hasattr(operator, "required_gt_kappa_cache") else False
        if needs_gt_mask_cache:
            if observation_mode:
                raise ValueError("Observation mode cannot use GT-kappa anchored masks or GT Einstein-radius masks")
            if not hasattr(operator, "set_gt_kappa_reference"):
                raise RuntimeError("Operator does not support GT-kappa reference caching")
            operator.set_gt_kappa_reference(cur_gt_convergence)

        needs_gt_lens_light_cache = bool(operator.required_gt_lens_light_cache()) if hasattr(operator, "required_gt_lens_light_cache") else False
        if needs_gt_lens_light_cache:
            if observation_mode:
                raise ValueError("Observation mode cannot use GT lens-light anchored masks")
            if cur_gt_lens_light is None:
                raise RuntimeError("GT lens-light anchored masks require GT lens light in mock mode")
            if not hasattr(operator, "set_gt_lens_light_reference"):
                raise RuntimeError("Operator does not support GT lens-light center caching")
            operator.set_gt_lens_light_reference(cur_gt_lens_light)

        needs_synthetic_masks = bool(
            operator.required_lensed_source_mask_bundle()
        ) if hasattr(operator, "required_lensed_source_mask_bundle") else False
        if needs_synthetic_masks:
            if observation_mode:
                raise ValueError(
                    "Observation inference cannot consume synthetic_lensed_source_* masks."
                )
            if lensed_source_mask_bundle is None:
                raise RuntimeError(
                    "Post-evaluation requires the saved materialized LensedSourceMaskBundle."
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

        cur_samples_dict = sampler.sample(
            model=model,
            operator=operator,
            measurement=cur_y_n,
            x_source=cur_x_src_start,
            x_kappa=cur_x_conv_start,
            x_lens_light=cur_x_light_start,
            mode=inference_mode,
            evaluator=evaluator,
            verbose=verbose,
            record=record,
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

        cur_samples_view = cur_samples_dict
        cur_source_samples = inv_source_transform(cur_samples_view["source"])
        cur_conv_samples = inv_convergence_transform(cur_samples_view["convergence"])
        cur_light_samples = inv_lens_light_transform(cur_samples_view["lens_light"]) if ("lens_light" in cur_samples_view and cur_samples_view["lens_light"] is not None) else None

        # Option-A amplitude convention:
        # keep source/lens-light samples unscaled, and store fitted image-plane
        # amplitudes separately.  This avoids double-applying amp_a/amp_b during
        # later y_hat reconstruction and post-evaluation.
        amp_a_cur, amp_b_cur = _get_current_amp_tensors(operator, cur_source_samples, cur_light_samples)
        amp_a_list.append(_detach_amp_for_storage(amp_a_cur, cur_source_samples))
        amp_b_list.append(_detach_amp_for_storage(amp_b_cur, cur_light_samples) if cur_light_samples is not None else None)

        cur_source_display = _scale_lightlike_for_display(cur_source_samples, amp_a_cur)
        cur_light_display = _scale_lightlike_for_display(cur_light_samples, amp_b_cur) if cur_light_samples is not None else None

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
            traj_list.append(sampler.trajectory.compile())

        if output_policy.artifacts.sample_previews:
            pil_src_image_list = tensor_to_pils_single(
                cur_source_display, cmap="gray", title="Source", colorbar_label="Light Intensity"
            )
            pil_conv_image_list = tensor_to_pils_single(
                cur_conv_samples, cmap="hot", title="Convergence", colorbar_label="Convergence"
            )
            pil_light_image_list = tensor_to_pils_single(
                cur_light_display, cmap="gray", title="Lens light", colorbar_label="Light Intensity"
            ) if cur_light_samples is not None else None
            image_dir = safe_dir(root / "samples")
            for idx in range(len(cur_source_samples)):
                global_idx = s + idx
                safe_dir(image_dir / f"{global_idx:05d}")
                pil_src_image_list[idx].save(str(image_dir / f"{global_idx:05d}/{sampler_mode}_run{run_id:04d}_source.png"))
                pil_conv_image_list[idx].save(str(image_dir / f"{global_idx:05d}/{sampler_mode}_run{run_id:04d}_conv.png"))
                if pil_light_image_list is not None:
                    pil_light_image_list[idx].save(str(image_dir / f"{global_idx:05d}/{sampler_mode}_run{run_id:04d}_lens_light.png"))

    src_samples_all = torch.cat(src_samples_list, dim=0) if src_samples_list else None
    conv_samples_all = torch.cat(conv_samples_list, dim=0) if conv_samples_list else None
    light_samples_all = torch.cat(light_samples_list, dim=0) if light_samples_list else None
    amp_a_all = torch.cat(amp_a_list, dim=0) if amp_a_list else None
    amp_b_all = torch.cat([x for x in amp_b_list if x is not None], dim=0) if any(x is not None for x in amp_b_list) else None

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

        def _add_physical_range_series(prefix, tensor):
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
        # Default range diagnostics for denoised variables in physical space.
        # Fit-mode source/lens-light components include their external amplitudes.
        _add_physical_range_series("source_x0hat_phys", _scale_traj_lightlike(src_x0hat_traj, amp_x0hat_for_ranges))
        _add_physical_range_series("lens_light_x0hat_phys", _scale_traj_lightlike(light_x0hat_traj, amp_light_x0hat_for_ranges))

        _add_physical_range_series("source_x0y_phys", _scale_traj_lightlike(src_x0y_traj, amp_a_post_traj))
        _add_physical_range_series("source_z_phys", _scale_traj_lightlike(src_z_traj, amp_a_pre_traj))
        _add_physical_range_series("source_xt_phys", _scale_traj_lightlike(src_xt_traj, amp_a_post_traj))
        _add_physical_range_series("lens_light_x0y_phys", _scale_traj_lightlike(light_x0y_traj, amp_b_post_traj))
        _add_physical_range_series("lens_light_z_phys", _scale_traj_lightlike(light_z_traj, amp_b_pre_traj))
        _add_physical_range_series("lens_light_xt_phys", _scale_traj_lightlike(light_xt_traj, amp_b_post_traj))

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
            sample_tag = f"{global_idx:05d}/run{run_id:04d}"
            gt_dir = safe_dir(root / "gt" / f"{global_idx:05d}")
            if run_id == 0 and not observation_mode:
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
                np.save(root / "samples" / f"{global_idx:05d}/{sampler_mode}_init_src_{run_id:04d}.npy", x_start["source"][global_idx].detach().cpu().numpy())
                np.save(root / "samples" / f"{global_idx:05d}/{sampler_mode}_init_conv_{run_id:04d}.npy", x_start["convergence"][global_idx].detach().cpu().numpy())
                if has_light_start:
                    np.save(root / "samples" / f"{global_idx:05d}/{sampler_mode}_init_lens_light_{run_id:04d}.npy", x_start["lens_light"][global_idx].detach().cpu().numpy())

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

            resid_src_np = np.nan_to_num(src_x0hat_np - src_np)
            resid_conv_np = np.nan_to_num(conv_x0hat_np - conv_np)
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
            if gt_lens_light_all is not None and (light_x0hat_traj is not None or final_light_all is not None):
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
                light_np = gt_lens_light_all[global_idx].detach().squeeze().cpu().numpy()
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
                if light_x0hat_np is not None:
                    resid_light_np = np.nan_to_num(light_x0hat_np - light_np)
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
                _plot_metrics_for_sample(
                    trajs_merged,
                    sample_idx=traj_idx,
                    out_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_metrics.png"),
                    run_id=run_id,
                    sample_tag=sample_tag,
                )
                _plot_hlr_trend_for_sample(
                    trajs_merged,
                    sample_idx=traj_idx,
                    out_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_hlr_source.png"),
                    run_id=run_id,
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
                        run_id=run_id,
                        sample_tag=sample_tag,
                        target="lens_light",
                        gt_map=gt_lens_light_all,
                        pixel_scale=lens_light_pixel_scale,
                    )
                _plot_er_trend_for_sample(
                    trajs_merged,
                    sample_idx=traj_idx,
                    out_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_einstein_radius.png"),
                    run_id=run_id,
                    sample_tag=sample_tag,
                    gt_map=gt_convergence_all,
                )
                _plot_amp_trend_for_sample(
                    trajs_merged,
                    sample_idx=traj_idx,
                    out_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_amplitude.png"),
                    run_id=run_id,
                    sample_tag=sample_tag,
                    gt_amp_a=None if gt_source_amp is None else gt_source_amp[global_idx].detach().reshape(-1).cpu().tolist(),
                    gt_amp_b=None if gt_lens_amp is None else gt_lens_amp[global_idx].detach().reshape(-1).cpu().tolist(),
                )
                _plot_physical_range_trend_for_sample(
                    trajs_merged,
                    sample_idx=traj_idx,
                    out_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_physical_range.png"),
                    run_id=run_id,
                    sample_tag=sample_tag,
                )

            if has_traj_sample:
                save_chi2_trend(
                    trajs_merged,
                    sample_idx=traj_idx,
                    sampler_mode=sampler_mode,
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
                if video_mode == "daps":
                    src_canonical = src_x0y_np if src_x0y_np is not None else src_x0hat_np
                    src_diagnostic = src_x0hat_np
                    conv_canonical = conv_x0y_np if conv_x0y_np is not None else conv_x0hat_np
                    conv_diagnostic = conv_x0hat_np
                    light_canonical = light_x0y_np if light_x0y_np is not None else light_x0hat_np
                    light_diagnostic = light_x0hat_np
                    canonical_label, diagnostic_label = "x0y / corrected", "x0hat / prior"
                else:
                    src_canonical = src_x0hat_np
                    src_diagnostic = src_z_np
                    conv_canonical = conv_x0hat_np
                    conv_diagnostic = conv_z_np
                    light_canonical = light_x0hat_np
                    light_diagnostic = light_z_np
                    canonical_label, diagnostic_label = "x / denoised", "z / data step"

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
                    canonical=src_canonical, diagnostic=src_diagnostic,
                    gt=None if observation_mode else gt_source_all[global_idx].detach().cpu().numpy(),
                    pixel_scale=source_pixel_scale,
                    out_path=traj_dir / f"{sampler_mode}_{sample_tag}_source_radial_profile.png",
                    title="Final source radial profile", canonical_label=canonical_label,
                    diagnostic_label=diagnostic_label, center_yx=source_profile_center, log_y=True,
                )
                save_final_radial_profile(
                    canonical=conv_canonical, diagnostic=conv_diagnostic,
                    gt=None if observation_mode else gt_convergence_all[global_idx].detach().cpu().numpy(),
                    pixel_scale=kappa_pixel_scale,
                    out_path=traj_dir / f"{sampler_mode}_{sample_tag}_convergence_radial_profile.png",
                    title="Final convergence radial profile", canonical_label=canonical_label,
                    diagnostic_label=diagnostic_label, center_yx=convergence_profile_center, log_y=True,
                    show_effective_epl=True,
                )
                if light_canonical is not None:
                    save_final_radial_profile(
                        canonical=light_canonical, diagnostic=light_diagnostic,
                        gt=None if observation_mode or gt_lens_light_all is None else gt_lens_light_all[global_idx].detach().cpu().numpy(),
                        pixel_scale=lens_light_pixel_scale,
                        out_path=traj_dir / f"{sampler_mode}_{sample_tag}_lens_light_radial_profile.png",
                        title="Final lens-light radial profile", canonical_label=canonical_label,
                        diagnostic_label=diagnostic_label, center_yx=lens_light_profile_center, log_y=True,
                    )

            if output_policy.trajectory.save_video and has_traj_sample:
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
                    video_light_reference = None if gt_lens_light_all is None else gt_lens_light_all[global_idx]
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
                            raise RuntimeError("source-plane post-eval video requires explicit source-amplitude trajectories")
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
                            y_hat_full_traj_this = y_hat_traj[:, traj_idx]
                            y_hat_aux_full_traj_this = None if y_hat_aux_traj is None else y_hat_aux_traj[:, traj_idx]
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

    raw_src_all = torch.cat(raw_src_list, dim=0) if return_raw and raw_src_list else None
    raw_conv_all = torch.cat(raw_conv_list, dim=0) if return_raw and raw_conv_list else None
    raw_light_all = torch.cat(raw_light_list, dim=0) if return_raw and raw_light_list else None
    if return_raw:
        return src_samples_all, conv_samples_all, light_samples_all, trajs_merged, raw_src_all, raw_conv_all, raw_light_all, amp_a_all, amp_b_all
    return src_samples_all, conv_samples_all, light_samples_all, trajs_merged, amp_a_all, amp_b_all




def _save_posteval_metric_outputs(root, results, *, sl_mode, num_runs, batch):
    """Preserve final metrics compatibility while rebuilding staged BOTH tables."""
    root = Path(root)
    with open(root / "metrics.json", "w") as f:
        json.dump(results, f, indent=4)
    metric_kwargs = dict(
        metrics=("psnr", "ssim"),
        runs=num_runs,
        batch=batch,
        precision=6,
        include_stats_rows=True,
        row_mode="per_run",
    )
    if str(sl_mode).upper() == "BOTH":
        with open(root / "metrics_pnpdm.json", "w") as f:
            json.dump(results, f, indent=4)
        daps_metrics = root / "metrics_daps.json"
        if daps_metrics.exists():
            save_staged_metric_table(
                [
                    ("DAPS handoff (x0y)", daps_metrics),
                    ("PnP-DM final (x)", root / "metrics_pnpdm.json"),
                ],
                root / "metrics_table.txt",
                **metric_kwargs,
            )
        else:
            print(
                "[post-eval metrics] BOTH result has no metrics_daps.json; "
                "writing a final-stage-only metrics_table.txt. Re-run inference with the "
                "stage-metrics implementation to obtain a DAPS section.",
                flush=True,
            )
            save_metric(root / "metrics.json", root / "metrics_table.txt", **metric_kwargs)
    else:
        save_metric(root / "metrics.json", root / "metrics_table.txt", **metric_kwargs)

@hydra.main(version_base="1.3", config_path="configs", config_name="default.yaml")
def main(args):
    output_policy = resolve_output_artifact_policy(args)
    configure_runtime_reproducibility(
        cudnn_deterministic=bool(args.reproducibility.cudnn_deterministic),
        cudnn_benchmark=bool(args.reproducibility.cudnn_benchmark),
    )
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    setproctitle.setproctitle(args.name)
    print(yaml.dump(OmegaConf.to_container(args, resolve=True), indent=4), flush=True)

    operator = get_operator(**args.task.operator)
    mock_operator, separate_mock_operator = build_mock_operator_from_task_config(
        args.task, operator
    )
    dataset = get_dataset(**args.data)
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
    result_root_path = Path(args.save_dir) / args.name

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
    if reconstruction_replay_mode and separate_mock_operator:
        raise ValueError(
            "reconstruction_replay currently requires task.mock_operator.enabled=false; "
            "the saved reference fields use the inference geometry."
        )

    source_redshift = None
    lens_redshift = None
    eval_mask = None
    trajectory_gt_source_amp = None
    trajectory_gt_lens_amp = None
    lensed_source_mask_bundle = None
    substructure_er_metadata = None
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
        print("Observation mode enabled.", flush=True)
        print(f"Observation likelihood: {likelihood_summary}", flush=True)
        print(f"Observation meta: {obs_meta}", flush=True)
    elif reconstruction_replay_mode:
        total_number = int(args.num_images)
        if total_number < 1:
            raise ValueError(f"num_images must be >= 1 in reconstruction replay mode, got {args.num_images}")
        replay_realization_dir = result_root_path / "replay_realization"
        if not (replay_realization_dir / "manifest.json").is_file():
            raise FileNotFoundError(
                "Post-evaluation requires the materialized replay realization; "
                f"missing {replay_realization_dir / 'manifest.json'}."
            )
        replay = load_reconstruction_replay_realization(
            replay_realization_dir, operator=operator
        )
        if int(replay["source"].shape[0]) != total_number:
            raise ValueError(
                "Materialized replay batch size does not match num_images: "
                f"{replay['source'].shape[0]} != {total_number}."
            )
        lensed_source_mask_bundle = replay.get("lensed_source_mask_bundle")
        print(
            f"Loaded materialized replay batch from {replay_realization_dir}",
            flush=True,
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
        gt_source_amp = replay["source_amplitude"]
        gt_lens_amp = replay["lens_light_amplitude"]
        trajectory_gt_source_amp = replay.get("reference_source_amplitude")
        trajectory_gt_lens_amp = replay.get("reference_lens_light_amplitude")
        use_lens_light = lens_light is not None
        source_gt_eval_inference = source
        lens_light_gt_eval = lens_light
        obs_meta = replay["meta"]
        substructure_er_metadata = obs_meta.get("substructure")
        print("Reconstruction replay mode enabled.", flush=True)
        print(f"Reconstruction replay meta: {obs_meta}", flush=True)
    else:
        total_number = int(args.num_images)
        source, convergence, lens_light, source_redshift, lens_redshift = _unpack_mock_block(
            dataset.get_block(args.start_idx, total_number)
        )
        source = source.to(operator.device)
        convergence = convergence.to(operator.device)
        lens_light = None if lens_light is None else lens_light.to(operator.device)
        operator.validate_tensor_geometry(
            convergence=convergence,
            lens_light=lens_light,
            context="post_eval_inference_fixed_lens",
        )
        source_redshift = _ensure_redshift_batch(
            source_redshift, total_number, operator.device
        )
        lens_redshift = _ensure_redshift_batch(
            lens_redshift, total_number, operator.device
        )
        load_lens_light = getattr(args.data, "load_lens_light", False)
        use_lens_light = (lens_light is not None) and _as_lens_light_enabled(
            load_lens_light
        )
        gt_source_amp, gt_lens_amp = _sample_gt_amplitudes(
            total_number,
            operator.device,
            args=args,
            observation_mode=False,
            has_light=use_lens_light,
            channels=source.shape[1],
            global_start_index=int(args.start_idx),
            randomness_policy=resolve_mock_randomness_policy(
                getattr(args, "mock_randomness", None)
            ),
            randomness_base_seed=resolve_mock_randomness_base_seed(
                getattr(args, "mock_randomness", None), fallback_seed=int(args.seed)
            ),
        )
        trajectory_gt_source_amp = gt_source_amp
        trajectory_gt_lens_amp = gt_lens_amp
        source_mock_physical = source * gt_source_amp
        source_gt_eval_inference = resample_centered_field_to_fov(
            source_mock_physical,
            source_fov_arcsec=float(mock_operator.source_fov),
            target_pixels=int(operator.src_pixels),
            target_fov_arcsec=float(operator.source_fov),
        )
        if (
            int(mock_operator.src_pixels) != int(operator.src_pixels)
            or abs(
                float(mock_operator.source_fov) - float(operator.source_fov)
            )
            > 1.0e-12
        ):
            print(
                "Resampled simulation GT source for post-evaluation: "
                f"mock=({mock_operator.src_pixels} px, "
                f"{mock_operator.source_fov:g} arcsec) -> "
                f"inference=({operator.src_pixels} px, "
                f"{operator.source_fov:g} arcsec).",
                flush=True,
            )
        lens_light_gt_eval = (
            lens_light * gt_lens_amp if use_lens_light else None
        )

        mock_source = source.to(mock_operator.device)
        mock_convergence = convergence.to(mock_operator.device)
        mock_lens_light = (
            None if lens_light is None else lens_light.to(mock_operator.device)
        )
        mock_operator.validate_tensor_geometry(
            source=mock_source,
            convergence=mock_convergence,
            lens_light=mock_lens_light,
            context="post_eval_mock_generation" if separate_mock_operator else "post_eval_mock",
        )
        source_mock_eval = source_mock_physical.to(mock_operator.device)
        convergence_mock_eval = convergence.to(mock_operator.device)
        lens_light_mock_eval = (
            None
            if lens_light_gt_eval is None
            else lens_light_gt_eval.to(mock_operator.device)
        )
        mock_substructure = prepare_mock_substructure_fields(
            source_physical=source_mock_eval,
            convergence_mock=convergence_mock_eval,
            lens_light_mock_physical=lens_light_mock_eval,
            lens_light_gt_amplitude=(gt_lens_amp.to(mock_operator.device) if use_lens_light else None),
            mock_operator=mock_operator,
            inference_operator=operator,
            config=getattr(getattr(args, "task", None), "substructure", None),
            global_sample_indices=range(
                int(args.start_idx), int(args.start_idx) + int(total_number)
            ),
        )
        if mock_substructure["enabled"]:
            convergence_mock_eval = mock_substructure["convergence_mock"]
            lens_light_mock_eval = mock_substructure["lens_light_mock_physical"]
            convergence = mock_substructure["convergence_inference"].to(operator.device)
            lens_light = (
                None
                if mock_substructure["lens_light_inference_normalized"] is None
                else mock_substructure["lens_light_inference_normalized"].to(operator.device)
            )
            substructure_er_metadata = mock_substructure[
                "einstein_radius_evaluation_metadata"
            ]
            use_lens_light = lens_light_mock_eval is not None
            lens_light_gt_eval = None if lens_light is None else lens_light * gt_lens_amp
        if use_lens_light:
            y_mock = mock_operator.forward_with_lens_light(
                source_mock_eval,
                convergence_mock_eval,
                lens_light_mock_eval,
                gt_input=True,
                mock_gt_already_scaled=True,
            )
        else:
            y_mock = mock_operator.forward(
                source_mock_eval,
                convergence_mock_eval,
                gt_input=True,
                mock_gt_already_scaled=True,
            )
        y_mock_n, sigma_mock = mock_operator.measure(
            y_mock, operator=False, return_sigma=True
        )
        y = y_mock.to(operator.device)
        y_n = y_mock_n.to(operator.device)
        sigma = sigma_mock.to(operator.device)
        operator.gradient_mask = None

    observation_center_yx = None
    observation_shape_hw = None
    if observation_mode or reconstruction_replay_mode:
        center_value = obs_meta.get("center_yx_pixel", None) if isinstance(obs_meta, dict) else None
        if center_value is not None:
            observation_center_yx = (float(center_value[0]), float(center_value[1]))
        observation_shape_hw = (int(y_n.shape[-2]), int(y_n.shape[-1]))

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
    )
    if model_conditioning is not None:
        print(
            f"Using redshift conditioning for branches: {list(model_conditioning.keys())} "
            f"(source_redshift set={source_redshift is not None}, lens_redshift set={lens_redshift is not None})",
            flush=True,
        )
    else:
        print("Redshift conditioning not enabled for any inference branch.", flush=True)

    eval_fn_list = [get_eval_fn(name) for name in args.eval_fn_list]
    evaluator = Evaluator(eval_fn_list, bands=getattr(args.task.operator, "bands", ["i"]))
    sampling_evaluator = None if observation_mode else evaluator

    inv_source_transform, inv_convergence_transform, inv_lens_light_transform, latent_transform_specs = build_inv_latent_transforms_from_operator_config(
        args.task.operator,
        return_specs=True,
    )
    print(f"Latent inverse transforms: {latent_transform_specs}", flush=True)

    save_dir = safe_dir(Path(args.save_dir))
    if (not observation_mode) and operator.synthetic_lensed_source_mask_config.enabled:
        saved_mask_bundle = load_lensed_source_mask_bundle(
            result_root_path / "synthetic_lensed_source_masks",
            map_location="cpu",
        ).to(device=operator.device, dtype=torch.float32)
        if lensed_source_mask_bundle is not None and (
            tuple(saved_mask_bundle.sample_ids) != tuple(lensed_source_mask_bundle.sample_ids)
        ):
            raise ValueError(
                "Replay realization and saved synthetic mask bundle have different sample identities."
            )
        lensed_source_mask_bundle = saved_mask_bundle

    root = safe_dir(save_dir / args.name)
    with open(root / "config.yaml", "w") as f:
        yaml.safe_dump(OmegaConf.to_container(args, resolve=True), f)

    if args.wandb:
        wandb.init(project=args.project_name, name=args.name, config=OmegaConf.to_container(args, resolve=True))

    font = load_optional_font("Roboto.ttf", 24)
    full_src_samples, full_conv_samples, full_light_samples, full_trajs = [], [], [], []
    full_amp_a_samples, full_amp_b_samples = [], []
    has_light_branch = lens_light_present(_model_lens_prior_mode(model))
    if observation_mode:
        gt_source_eval, gt_convergence_eval, gt_lens_light_eval = _make_observation_placeholder_gt(source, convergence, has_light_branch)
    else:
        gt_source_eval = source_gt_eval_inference
        gt_convergence_eval = convergence
        gt_lens_light_eval = (lens_light * gt_lens_amp) if (has_light_branch and lens_light is not None) else None
    gt = [gt_source_eval, gt_convergence_eval, y, gt_lens_light_eval if has_light_branch else None, sigma] if has_light_branch else [gt_source_eval, gt_convergence_eval, y, sigma]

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

        for r in range(args.num_runs):
            print(f"Run {r} (DAPS → PnPDM)", flush=True)
            if args.skip_first_diffusion:
                src_start = src_start_list[r % len(src_start_list)]
                conv_start = conv_start_list[r % len(conv_start_list)]
                x_start_daps = {
                    "source": src_start.repeat(source.shape[0], 1, 1, 1),
                    "convergence": conv_start.repeat(convergence.shape[0], 1, 1, 1),
                }
                x_start_daps = _attach_lens_light_start_if_needed(x_start_daps, model)
            else:
                x_start_daps = daps_sampler.get_start_two_var(convergence.shape[0], model)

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
                batch_size=args.batch_size,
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
                observation_center_yx=observation_center_yx,
                observation_shape_hw=observation_shape_hw,
            )

            x_start_pnp = {"source": raw_src_daps.detach().to(device), "convergence": raw_conv_daps.detach().to(device)}
            if raw_light_daps is not None:
                x_start_pnp["lens_light"] = raw_light_daps.detach().to(device)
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
                batch_size=args.batch_size,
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
                observation_center_yx=observation_center_yx,
                observation_shape_hw=observation_shape_hw,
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
                full_trajs.append(concat_daps_pnp_trajectories(trajs_daps, trajs_pnp) if output_policy.trajectory.record else None)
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

        for r in range(args.num_runs):
            print(f"Run {r}", flush=True)
            if args.skip_first_diffusion:
                src_start = src_start_list[r % len(src_start_list)]
                conv_start = conv_start_list[r % len(conv_start_list)]
                x_start = {
                    "source": src_start.repeat(source.shape[0], 1, 1, 1),
                    "convergence": conv_start.repeat(convergence.shape[0], 1, 1, 1),
                }
                x_start = _attach_lens_light_start_if_needed(x_start, model)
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
                batch_size=args.batch_size,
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
                observation_center_yx=observation_center_yx,
                observation_shape_hw=observation_shape_hw,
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
                full_trajs.append(trajs)

    full_src_samples = torch.stack(full_src_samples, dim=0)
    full_conv_samples = torch.stack(full_conv_samples, dim=0)
    full_light_samples = torch.stack(full_light_samples, dim=0) if full_light_samples else None
    full_amp_a_samples = torch.stack(full_amp_a_samples, dim=0) if full_amp_a_samples else None
    full_amp_b_samples = torch.stack(full_amp_b_samples, dim=0) if full_amp_b_samples else None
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
    full_y_samples = y_flat.view(R, B, *y_flat.shape[1:])
    full_y_source_only_samples = y_source_only_flat.view(R, B, *y_source_only_flat.shape[1:])
    y_display_flat = final_measurement_components.get("total_full", y_flat)
    full_y_display_samples = y_display_flat.view(R, B, *y_display_flat.shape[1:])

    full_src_samples_eval = _scale_lightlike_for_display(full_src_samples, full_amp_a_samples)
    full_light_samples_eval = _scale_lightlike_for_display(full_light_samples, full_amp_b_samples) if full_light_samples is not None else None
    if full_amp_a_samples is not None or full_amp_b_samples is not None:
        torch.save(
            {
                "amp_a": None if full_amp_a_samples is None else full_amp_a_samples.detach().cpu(),
                "amp_b": None if full_amp_b_samples is None else full_amp_b_samples.detach().cpu(),
                "convention": (
                    "raw semantic source/lens_light samples; latent rendering uses "
                    "amp_a*source + amp_b*lens_light. External-endpoint runs must use "
                    "their persisted external physical reference for the lens likelihood image."
                ),
            },
            root / "amplitudes.pt",
        )
    measurement_eval = apply_eval_mask(y, eval_mask)
    y_n_eval = apply_eval_mask(y_n, eval_mask)
    full_y_samples_eval = apply_eval_mask(full_y_samples, eval_mask)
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
        _save_posteval_metric_outputs(
            root, results, sl_mode=sl_mode, num_runs=args.num_runs, batch=total_number
        )
    else:
        # Observation mode now uses placeholder GT tensors for source / convergence / lens light
        # while keeping y as the observed measurement, so the evaluation pipeline remains shape-consistent.
        gt_report = {"source": gt_source_eval, "convergence": gt_convergence_eval}
        x_report = {"source": full_src_samples_eval, "convergence": full_conv_samples}
        if has_light_branch and full_light_samples is not None and gt_lens_light_eval is not None:
            gt_report["lens_light"] = gt_lens_light_eval
            x_report["lens_light"] = full_light_samples_eval
        results = evaluator.report(gt=gt_report, measurement=measurement_eval, x=x_report, y_recon=full_y_samples_eval)
        _save_posteval_metric_outputs(
            root, results, sl_mode=sl_mode, num_runs=args.num_runs, batch=total_number
        )
        markdown_text = evaluator.display(results)
        (root / "eval.md").write_text(markdown_text)
        print(markdown_text)
        source_init_values = resolve_source_init_values_from_config(args, R)
        mode_label = {
            "DAPS": "DAPS recon",
            "PNPDM recon": "PnPDM recon",
            "DPS": "DPS recon",
            "BOTH": "Joint recon",
        }.get(sl_mode, "DAPS")
        production_cache = {}
        production_cache_path = root / "evaluation" / "evaluation_data.pt"
        if production_cache_path.is_file():
            production_cache = torch.load(production_cache_path, map_location="cpu")
        save_observation_evaluation(
            observation_arc_mask_correction=getattr(dataset, "observation_arc_mask_correction", None),
            root=root,
            y_n=y_n,
            sigma=sigma,
            eval_mask=eval_mask,
            full_y_samples=full_y_samples,
            full_y_source_only_samples=full_y_source_only_samples,
            full_y_source_only_pre_psf_samples=production_cache.get("full_y_source_only_pre_psf_samples"),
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
            lens_light_reference_geometry=production_cache.get("lens_light_reference_geometry"),
            lens_light_reference_measurement=production_cache.get("lens_light_reference_measurement"),
            component_ownership=production_cache.get("component_ownership"),
            production_arc_mask=(
                production_cache.get("production_arc_mask")
                if production_cache.get("production_arc_mask") is not None
                else (
                    operator._diagnostic_arc_mask(y_n).detach().cpu()
                    if str(getattr(operator, "lens_light_mask_type", "none") or "none").lower()
                    in {"annulus", "default_arc", "default_baseline_arc"}
                    else None
                )
            ),
        )

    if output_policy.trajectory.save_raw:
        traj_dir = safe_dir(root / "trajectory")
        for run, sde_traj in enumerate(full_trajs):
            print(f"saving trajectory run {run}...")
            traj_raw_data = safe_dir(traj_dir / "raw")
            torch.save(sde_traj, str(traj_raw_data / f"trajectory_run{run:04d}.pth"))

    print(f"finish {args.name}!")


if __name__ == "__main__":
    main()
