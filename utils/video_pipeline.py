"""Shared trajectory-video orchestration for inference and post-evaluation.

This module owns the common dispatch from recorded trajectory tensors to the
single-band and multiband video renderers.  Keeping the orchestration in one
place prevents inference-time and post-evaluation visualizations from drifting
apart when panels or trajectory-state contracts change.
"""

from pathlib import Path

import torch
from PIL import ImageFont

from utils.pixel_validity import broadcast_valid_pixel_mask

from utils.utils import (
    save_mp4_video_lens,
    save_mp4_video_multi,
    save_mp4_video_source_planes,
    save_mp4_video_multiband_latents_panel,
    save_mp4_video_source,
)


def select_video_display_context(operator, measurement_batch, sample_index):
    """Select one detector image/mask using the canonical batch/channel rules.

    Detector masks may be HW, CHW, BHW or BCHW. Resolve that ownership against
    the complete display batch before selecting a sample; tensor rank alone
    cannot distinguish a channel axis from a batch axis.
    """
    if measurement_batch.ndim != 4:
        raise ValueError("video measurement batch must be BCHW")
    batch_size = int(measurement_batch.shape[0])
    if not 0 <= sample_index < batch_size:
        raise IndexError(f"video sample {sample_index} is outside batch size {batch_size}")
    display = measurement_batch
    if bool(getattr(operator, "source_planes_enabled", False)):
        observation = getattr(operator, "display_observation", None)
        if torch.is_tensor(observation):
            display = observation
    if display.ndim == 3:
        display = display.unsqueeze(0)
    if display.ndim != 4 or int(display.shape[0]) not in {1, batch_size}:
        raise ValueError("video display observation must be CHW, 1CHW or BCHW")
    display = display.expand(batch_size, -1, -1, -1)
    mask = getattr(operator, "detector_valid_pixel_mask", None)
    valid = None if mask is None else broadcast_valid_pixel_mask(
        mask, display, name="detector_valid_pixel_mask"
    )[sample_index]
    return display[sample_index], valid


def load_optional_font(font_path="Roboto.ttf", size=24):
    """Load a requested PIL font, falling back to PIL's built-in font."""

    if font_path is None:
        return None
    try:
        return ImageFont.truetype(font_path, size=size)
    except Exception:
        return ImageFont.load_default()


def render_videos_for_sample(
    *,
    video_mode: str,
    sampler_mode: str,
    sample_tag: str,
    traj_dir: Path,
    sigma,
    gt_source,
    gt_conv,
    gt_y,
    y_n,
    gt_y_source_only=None,
    y_n_source_only=None,
    y_hat_source_only_traj=None,
    y_hat_aux_traj=None,
    y_hat_source_only_aux_traj=None,
    src_x0hat_traj=None,
    conv_x0hat_traj=None,
    y_hat_traj=None,
    gt_lens_light=None,
    light_x0hat_traj=None,
    src_x0y_traj=None,
    src_xt_traj=None,
    conv_x0y_traj=None,
    conv_xt_traj=None,
    light_x0y_traj=None,
    light_xt_traj=None,
    src_grad_f_traj=None,
    src_grad_l_traj=None,
    conv_grad_f_traj=None,
    conv_grad_l_traj=None,
    light_grad_f_traj=None,
    light_grad_l_traj=None,
    src_z_traj=None,
    conv_z_traj=None,
    light_z_traj=None,
    src_grad_traj=None,
    conv_grad_traj=None,
    light_grad_traj=None,
    amp_a_traj=None,
    amp_b_traj=None,
    amp_a_pre_traj=None,
    amp_b_pre_traj=None,
    amp_a_post_traj=None,
    amp_b_post_traj=None,
    chi2_aux_traj=None,
    chi2_final_traj=None,
    nvalid_aux_traj=None,
    nvalid_final_traj=None,
    font_path: str = "Roboto.ttf",
    font_size: int = 24,
    inference_mode: str = "joint",
    bands=None,
    video_bands=None,
    allband_only: bool = False,
    observation_mode: bool = False,
    valid_pixel_mask=None,
    likelihood_sigma_ratio_traj=None,
    source_plane_labels=None,
    display_y_n=None,
    display_valid_pixel_mask=None,
    y_hat_full_traj=None,
    y_hat_aux_full_traj=None,
    y_hat_source_only_full_traj=None,
    y_hat_source_only_aux_full_traj=None,
    source_fov=None,
    source_grid_center=None,
):
    """Render all requested trajectory videos for one sample.

    The same function is used during inference and during post-evaluation so
    state labels, amplitude handling, and measurement-panel ordering remain
    identical in both paths.
    """

    font = load_optional_font(font_path, font_size)

    def _band_count(tensor):
        if torch.is_tensor(tensor) and tensor.ndim >= 3:
            return int(tensor.shape[-3])
        return 1

    if source_plane_labels is not None:
        labels = [str(v) for v in source_plane_labels]
        if len(labels) != _band_count(src_x0hat_traj):
            raise ValueError(
                "source_plane_labels must match source trajectory channels; "
                f"got {len(labels)} labels for C={_band_count(src_x0hat_traj)}"
            )
        save_mp4_video_source_planes(
            video_mode,
            source_plane_labels=labels,
            gt_source=gt_source,
            gt_conv=gt_conv,
            gt_lens_light=gt_lens_light,
            src_x0hat_traj=src_x0hat_traj,
            src_aux_traj=(src_x0y_traj if video_mode == "daps" else (src_z_traj if video_mode == "pnpdm" else src_xt_traj)),
            src_xt_traj=src_xt_traj,
            conv_x0hat_traj=conv_x0hat_traj,
            conv_aux_traj=(conv_x0y_traj if video_mode == "daps" else (conv_z_traj if video_mode == "pnpdm" else conv_xt_traj)),
            conv_xt_traj=conv_xt_traj,
            light_x0hat_traj=light_x0hat_traj,
            light_aux_traj=(light_x0y_traj if video_mode == "daps" else (light_z_traj if video_mode == "pnpdm" else light_xt_traj)),
            light_xt_traj=light_xt_traj,
            src_grad_first_traj=src_grad_f_traj,
            src_grad_last_traj=src_grad_l_traj,
            conv_grad_first_traj=conv_grad_f_traj,
            conv_grad_last_traj=conv_grad_l_traj,
            light_grad_first_traj=light_grad_f_traj,
            light_grad_last_traj=light_grad_l_traj,
            amp_a_traj=amp_a_traj,
            amp_b_traj=amp_b_traj,
            display_y=(y_n if display_y_n is None else display_y_n),
            display_valid_pixel_mask=(valid_pixel_mask if display_valid_pixel_mask is None else display_valid_pixel_mask),
            likelihood_y=y_n,
            likelihood_valid_pixel_mask=valid_pixel_mask,
            y_hat_full_traj=(y_hat_traj if y_hat_full_traj is None else y_hat_full_traj),
            y_hat_aux_full_traj=y_hat_aux_full_traj,
            y_hat_source_only_full_traj=y_hat_source_only_full_traj,
            y_hat_source_only_aux_full_traj=y_hat_source_only_aux_full_traj,
            y_hat_likelihood_traj=y_hat_traj,
            y_hat_aux_likelihood_traj=y_hat_aux_traj,
            sigma=sigma,
            output_path=str(traj_dir / f"{sampler_mode}_{sample_tag}.mp4"),
            fps=10,
            font=font,
            observation_mode=observation_mode,
        )
        return

    channel_count = max(
        _band_count(gt_source),
        _band_count(gt_y),
        _band_count(y_n),
        _band_count(src_x0hat_traj),
    )
    if channel_count > 1:
        band_names = [
            str(band)
            for band in (bands if bands is not None else list(range(channel_count)))
        ]
        wanted = None if video_bands is None else {str(band) for band in video_bands}
        save_mp4_video_multiband_latents_panel(
            gt_source=gt_source,
            gt_conv=gt_conv,
            src_x0hat_traj=(
                src_x0hat_traj if src_x0hat_traj is not None else src_xt_traj
            ),
            conv_x0hat_traj=(
                conv_x0hat_traj if conv_x0hat_traj is not None else conv_xt_traj
            ),
            gt_lens_light=gt_lens_light,
            light_x0hat_traj=(
                light_x0hat_traj if light_x0hat_traj is not None else light_xt_traj
            ),
            y_hat_traj=y_hat_traj,
            y_hat_source_only_traj=y_hat_source_only_traj,
            gt_y=gt_y,
            y_n=y_n,
            output_path=str(
                traj_dir / f"{sampler_mode}_{sample_tag}_all-bands-latents.mp4"
            ),
            bands=band_names,
            fps=10,
            font=font,
            amp_a_traj=amp_a_traj,
            amp_b_traj=amp_b_traj,
            mode=video_mode,
            src_aux_traj=(
                src_x0y_traj
                if video_mode == "daps"
                else (src_z_traj if video_mode == "pnpdm" else src_xt_traj)
            ),
            conv_aux_traj=(
                conv_x0y_traj
                if video_mode == "daps"
                else (conv_z_traj if video_mode == "pnpdm" else conv_xt_traj)
            ),
            light_aux_traj=(
                light_x0y_traj
                if video_mode == "daps"
                else (light_z_traj if video_mode == "pnpdm" else light_xt_traj)
            ),
            observation_mode=observation_mode,
            valid_pixel_mask=valid_pixel_mask,
        )
        if bool(allband_only):
            return

        def _select(tensor, channel):
            if tensor is None or not torch.is_tensor(tensor):
                return tensor
            if tensor.ndim >= 3 and int(tensor.shape[-3]) == channel_count:
                slices = [slice(None)] * tensor.ndim
                slices[-3] = slice(channel, channel + 1)
                return tensor[tuple(slices)]
            return tensor

        for channel in range(channel_count):
            band = band_names[channel] if channel < len(band_names) else str(channel)
            if wanted is not None and band not in wanted:
                continue
            render_videos_for_sample(
                video_mode=video_mode,
                sampler_mode=sampler_mode,
                sample_tag=f"{sample_tag}_band-{band}",
                traj_dir=traj_dir,
                sigma=_select(sigma, channel),
                kappa_pixel_scale=0.0,
                source_pixel_scale=0.0,
                lens_light_pixel_scale=0.0,
                gt_source=_select(gt_source, channel),
                gt_conv=gt_conv,
                gt_y=_select(gt_y, channel),
                y_n=_select(y_n, channel),
                gt_y_source_only=_select(gt_y_source_only, channel),
                y_n_source_only=_select(y_n_source_only, channel),
                y_hat_source_only_traj=_select(
                    y_hat_source_only_traj, channel
                ),
                y_hat_aux_traj=_select(y_hat_aux_traj, channel),
                y_hat_source_only_aux_traj=_select(
                    y_hat_source_only_aux_traj, channel
                ),
                src_x0hat_traj=_select(src_x0hat_traj, channel),
                conv_x0hat_traj=conv_x0hat_traj,
                y_hat_traj=_select(y_hat_traj, channel),
                gt_lens_light=_select(gt_lens_light, channel),
                light_x0hat_traj=_select(light_x0hat_traj, channel),
                src_x0y_traj=_select(src_x0y_traj, channel),
                src_xt_traj=_select(src_xt_traj, channel),
                conv_x0y_traj=conv_x0y_traj,
                conv_xt_traj=conv_xt_traj,
                light_x0y_traj=_select(light_x0y_traj, channel),
                light_xt_traj=_select(light_xt_traj, channel),
                src_grad_f_traj=_select(src_grad_f_traj, channel),
                src_grad_l_traj=_select(src_grad_l_traj, channel),
                conv_grad_f_traj=conv_grad_f_traj,
                conv_grad_l_traj=conv_grad_l_traj,
                light_grad_f_traj=_select(light_grad_f_traj, channel),
                light_grad_l_traj=_select(light_grad_l_traj, channel),
                src_z_traj=_select(src_z_traj, channel),
                conv_z_traj=conv_z_traj,
                light_z_traj=_select(light_z_traj, channel),
                src_grad_traj=_select(src_grad_traj, channel),
                conv_grad_traj=conv_grad_traj,
                light_grad_traj=_select(light_grad_traj, channel),
                amp_a_traj=_select(amp_a_traj, channel),
                amp_b_traj=_select(amp_b_traj, channel),
                amp_a_pre_traj=_select(amp_a_pre_traj, channel),
                amp_b_pre_traj=_select(amp_b_pre_traj, channel),
                amp_a_post_traj=_select(amp_a_post_traj, channel),
                amp_b_post_traj=_select(amp_b_post_traj, channel),
                chi2_aux_traj=chi2_aux_traj,
                chi2_final_traj=chi2_final_traj,
                nvalid_aux_traj=nvalid_aux_traj,
                nvalid_final_traj=nvalid_final_traj,
                font_path=font_path,
                font_size=font_size,
                inference_mode=inference_mode,
                bands=[band],
                video_bands=None,
                allband_only=False,
                observation_mode=observation_mode,
                valid_pixel_mask=_select(valid_pixel_mask, channel),
                likelihood_sigma_ratio_traj=_select(likelihood_sigma_ratio_traj, channel),
                source_fov=source_fov,
                source_grid_center=source_grid_center,
            )
        return

    save_mp4_video_multi(
        mode=video_mode,
        gt_source=gt_source,
        gt_conv=gt_conv,
        y_n=y_n,
        y_gt=gt_y,
        y_gt_source_only=gt_y_source_only,
        y_n_source_only=y_n_source_only,
        y_hat_source_only_traj=y_hat_source_only_traj,
        y_hat_aux_traj=y_hat_aux_traj,
        y_hat_source_only_aux_traj=y_hat_source_only_aux_traj,
        src_x0hat_traj=src_x0hat_traj,
        conv_x0hat_traj=conv_x0hat_traj,
        y_hat_traj=y_hat_traj,
        sigma=sigma,
        output_path=str(traj_dir / f"{sampler_mode}_{sample_tag}.mp4"),
        fps=10,
        font=font,
        gt_lens_light=gt_lens_light,
        light_x0hat_traj=light_x0hat_traj,
        src_x0y_traj=src_x0y_traj,
        src_xt_traj=src_xt_traj,
        conv_x0y_traj=conv_x0y_traj,
        conv_xt_traj=conv_xt_traj,
        light_x0y_traj=light_x0y_traj,
        light_xt_traj=light_xt_traj,
        src_grad_first_traj=src_grad_f_traj,
        src_grad_last_traj=src_grad_l_traj,
        conv_grad_first_traj=conv_grad_f_traj,
        conv_grad_last_traj=conv_grad_l_traj,
        light_grad_first_traj=light_grad_f_traj,
        light_grad_last_traj=light_grad_l_traj,
        src_z_traj=src_z_traj,
        conv_z_traj=conv_z_traj,
        light_z_traj=light_z_traj,
        src_grad_traj=src_grad_traj,
        conv_grad_traj=conv_grad_traj,
        light_grad_traj=light_grad_traj,
        amp_a_traj=amp_a_traj,
        amp_b_traj=amp_b_traj,
        amp_a_pre_traj=amp_a_pre_traj,
        amp_b_pre_traj=amp_b_pre_traj,
        amp_a_post_traj=amp_a_post_traj,
        amp_b_post_traj=amp_b_post_traj,
        chi2_aux_traj=chi2_aux_traj,
        chi2_final_traj=chi2_final_traj,
        nvalid_aux_traj=nvalid_aux_traj,
        nvalid_final_traj=nvalid_final_traj,
        quasar_coords=None,
        qso_beta_traj=None,
        observation_mode=observation_mode,
        valid_pixel_mask=valid_pixel_mask,
        likelihood_sigma_ratio_traj=likelihood_sigma_ratio_traj,
        display_y_n=display_y_n,
        display_valid_pixel_mask=display_valid_pixel_mask,
        y_hat_full_traj=y_hat_full_traj,
        y_hat_aux_full_traj=y_hat_aux_full_traj,
        y_hat_source_only_full_traj=y_hat_source_only_full_traj,
        y_hat_source_only_aux_full_traj=y_hat_source_only_aux_full_traj,
        source_fov=source_fov,
        source_grid_center=source_grid_center,
    )

    mode_norm = str(inference_mode).strip().lower()
    if mode_norm == "source_only":
        save_mp4_video_source(
            mode=video_mode,
            gt_source=gt_source,
            gt_conv=gt_conv,
            y_n=y_n,
            y_gt=gt_y,
            y_gt_source_only=gt_y_source_only,
            y_n_source_only=y_n_source_only,
            y_hat_source_only_traj=y_hat_source_only_traj,
            x0hat_traj=src_x0hat_traj,
            y_hat_traj=y_hat_traj,
            sigma=sigma,
            output_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_source.mp4"),
            fps=10,
            font=font,
            gt_lens_light=gt_lens_light,
            light_x0hat_traj=light_x0hat_traj,
            x0y_traj=src_x0y_traj,
            xt_traj=src_xt_traj,
            grad_first_traj=src_grad_f_traj,
            grad_last_traj=src_grad_l_traj,
            z_traj=src_z_traj,
            grad_traj=src_grad_traj,
            amp_a_traj=amp_a_traj,
            amp_b_traj=amp_b_traj,
            observation_mode=observation_mode,
            valid_pixel_mask=valid_pixel_mask,
        )
    elif mode_norm == "lens_only":
        save_mp4_video_lens(
            mode=video_mode,
            gt_source=gt_source,
            gt_conv=gt_conv,
            y_n=y_n,
            y_gt=gt_y,
            y_gt_source_only=gt_y_source_only,
            y_n_source_only=y_n_source_only,
            y_hat_source_only_traj=y_hat_source_only_traj,
            src_x0hat_traj=src_x0hat_traj,
            conv_x0hat_traj=conv_x0hat_traj,
            y_hat_traj=y_hat_traj,
            sigma=sigma,
            output_path=str(traj_dir / f"{sampler_mode}_{sample_tag}_lens.mp4"),
            fps=10,
            font=font,
            gt_lens_light=gt_lens_light,
            light_x0hat_traj=light_x0hat_traj,
            src_x0y_traj=src_x0y_traj,
            src_xt_traj=src_xt_traj,
            conv_x0y_traj=conv_x0y_traj,
            conv_xt_traj=conv_xt_traj,
            light_x0y_traj=light_x0y_traj,
            light_xt_traj=light_xt_traj,
            src_grad_first_traj=src_grad_f_traj,
            src_grad_last_traj=src_grad_l_traj,
            conv_grad_first_traj=conv_grad_f_traj,
            conv_grad_last_traj=conv_grad_l_traj,
            light_grad_first_traj=light_grad_f_traj,
            light_grad_last_traj=light_grad_l_traj,
            src_z_traj=src_z_traj,
            conv_z_traj=conv_z_traj,
            light_z_traj=light_z_traj,
            src_grad_traj=src_grad_traj,
            conv_grad_traj=conv_grad_traj,
            light_grad_traj=light_grad_traj,
            amp_a_traj=amp_a_traj,
            amp_b_traj=amp_b_traj,
            observation_mode=observation_mode,
            valid_pixel_mask=valid_pixel_mask,
        )
