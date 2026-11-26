"""Runtime diagnostics for materialized reconstruction-replay noise models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
from utils.plot_orientation import imshow_tensor
import torch


def _image(array: torch.Tensor, batch_index: int, band_index: int = 0) -> np.ndarray:
    return array[batch_index, band_index].detach().cpu().numpy()


def save_replay_noise_diagnostic(output_dir, replay: Dict[str, Any]) -> List[str]:
    """Save per-replay-item sigma-control/final diagnostics from runtime tensors."""

    meta = dict(replay.get("meta", {}))
    if str(meta.get("replay_noise_model", "reference_fixed")) != "empirical_signal_gaussian":
        return []
    sigma_control = replay.get("sigma_control")
    sigma_final = replay.get("sigma")
    y_control = replay.get("y_control")
    y_final = replay.get("y")
    eval_mask = replay.get("eval_mask")
    required = {
        "sigma_control": sigma_control,
        "sigma": sigma_final,
        "y_control": y_control,
        "y": y_final,
        "eval_mask": eval_mask,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError(f"Replay-noise diagnostic is missing runtime tensor(s): {missing}.")
    shapes = {name: tuple(value.shape) for name, value in required.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"Replay-noise diagnostic tensors must share NCHW shape, got {shapes}.")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    batch_size = int(sigma_final.shape[0])
    channels = int(sigma_final.shape[1])
    sample_ids = meta.get("replay_sample_ids")
    if sample_ids is None or len(sample_ids) != batch_size:
        sample_ids = [f"replay_{index:04d}" for index in range(batch_size)]
    calibration = meta.get("replay_noise_calibration")
    saved = []
    for batch_index, sample_id in enumerate(sample_ids):
        sample_dir = root / str(sample_id)
        sample_dir.mkdir(parents=True, exist_ok=True)
        for band_index in range(channels):
            valid = _image(eval_mask, batch_index, band_index) > 0
            control = _image(sigma_control, batch_index, band_index)
            final = _image(sigma_final, batch_index, band_index)
            delta_sigma = final - control
            delta_signal = (
                _image(y_final, batch_index, band_index)
                - _image(y_control, batch_index, band_index)
            )
            sigma_values = np.concatenate([control[valid], final[valid]])
            sigma_min, sigma_max = np.percentile(sigma_values, [1.0, 99.5])
            delta_limit = float(np.percentile(np.abs(delta_sigma[valid]), 99.5)) if valid.any() else 0.0
            signal_limit = float(np.percentile(np.abs(delta_signal[valid]), 99.5)) if valid.any() else 0.0
            delta_limit = max(delta_limit, 1.0e-12)
            signal_limit = max(signal_limit, 1.0e-12)

            fig, axes = plt.subplots(2, 2, figsize=(9.0, 8.0))
            panels = (
                (axes[0, 0], control, "Control replay sigma", sigma_min, sigma_max),
                (axes[0, 1], final, "Post-injection replay sigma", sigma_min, sigma_max),
                (axes[1, 0], delta_signal, "Clean measurement change", -signal_limit, signal_limit),
                (axes[1, 1], delta_sigma, "Sigma change", -delta_limit, delta_limit),
            )
            for axis, image, title, vmin, vmax in panels:
                shown = imshow_tensor(axis, image, vmin=vmin, vmax=vmax)
                axis.set_title(title)
                axis.set_xlabel("Pixel x")
                axis.set_ylabel("Pixel y")
                fig.colorbar(shown, ax=axis, fraction=0.046, pad=0.04)
            fig.suptitle(
                f"Replay noise model: empirical_signal_gaussian | {sample_id} | band={band_index}",
                fontsize=11,
            )
            fig.tight_layout()
            png_name = (
                "replay_noise_model.png"
                if channels == 1
                else f"replay_noise_model_band{band_index:02d}.png"
            )
            png_path = sample_dir / png_name
            fig.savefig(png_path, dpi=160)
            plt.close(fig)
            saved.append(str(png_path))

        json_payload = {
            "replay_sample_id": str(sample_id),
            "replay_noise_model": "empirical_signal_gaussian",
            "noise_sigma_scale": meta.get("noise_sigma_scale"),
            "replay_noise_calibration": calibration,
            "sigma_control_summary": meta.get("sigma_control_summary"),
            "sigma_final_summary": meta.get("sigma_final_summary"),
            "substructure_light_snr_noise_reference": meta.get(
                "substructure_light_snr_noise_reference"
            ),
        }
        json_path = sample_dir / "replay_noise_model.json"
        json_path.write_text(json.dumps(json_payload, indent=2, sort_keys=True) + "\n")
        saved.append(str(json_path))
    return saved
