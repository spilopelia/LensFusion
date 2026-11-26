from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from utils.plot_orientation import imshow_tensor
import torch


def _as_sample_sigma(sigma, measurement: torch.Tensor) -> torch.Tensor:
    """Broadcast one sample's fixed Gaussian sigma to [1,1,H,W]."""
    sig = torch.as_tensor(sigma, device=measurement.device, dtype=measurement.dtype)
    if sig.ndim == 0:
        return torch.full_like(measurement, float(sig.item()))
    if sig.ndim == 2:
        sig = sig[None, None]
    elif sig.ndim == 3:
        sig = sig[None]
    if sig.ndim != 4:
        raise ValueError(f"source-plane diagnostic sigma must be scalar/[H,W]/[1,H,W]/[1,1,H,W], got {tuple(sig.shape)}")
    if sig.shape[0] != 1:
        raise ValueError(f"source-plane diagnostic expects one sample, got sigma batch {sig.shape[0]}")
    if sig.shape[1] == 1:
        pass
    elif sig.shape[1] != measurement.shape[1]:
        raise ValueError(
            f"source-plane diagnostic sigma channels {sig.shape[1]} do not match measurement {measurement.shape[1]}"
        )
    return sig.expand_as(measurement)


def _panel_image(ax, image, title: str, *, cmap: str = "gray"):
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    im = imshow_tensor(ax, arr, cmap=cmap)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


@torch.no_grad()
def save_source_plane_final_diagnostic(
    *,
    rendered: Dict[str, Any],
    measurement: torch.Tensor,
    sigma,
    source_amplitude,
    output_dir,
) -> Dict[str, Any]:
    """Save final diagnostics from the operator's canonical source-plane forward.

    Ray tracing, PSF convolution, source-plane gating, amplitudes, and the fixed
    foreground are owned by the production operator. The total measurement
    likelihood is counted once. Per-plane residual summaries use pixels that are
    exclusive to one allowed source plane so overlapping clean foreground support
    is not double-counted.
    """
    if measurement.ndim != 4 or measurement.shape[:2] != (1, 1):
        raise ValueError(
            f"source-plane final diagnostic expects one-band measurement [1,1,H,W], got {tuple(measurement.shape)}"
        )

    plane_models = rendered.get("source_planes", None)
    masks = rendered.get("source_plane_allowed_masks", None)
    forbidden = rendered.get("source_plane_forbidden_masks", None)
    source_fields = rendered.get("source_plane_fields_physical", None)
    kappa_phys = rendered.get("kappa_physical", None)
    if not all(torch.is_tensor(v) for v in (plane_models, masks, forbidden, source_fields, kappa_phys)):
        raise RuntimeError("source-plane diagnostic forward did not return canonical per-plane components")

    P = int(plane_models.shape[1])
    if P != int(source_fields.shape[1]) or P != int(masks.shape[1]) or P != int(forbidden.shape[1]):
        raise RuntimeError("source-plane diagnostic component count mismatch")
    if not torch.equal(masks.bool(), ~forbidden.bool()):
        raise RuntimeError("source-plane allowed/forbidden diagnostic masks are inconsistent")

    sigma_t = _as_sample_sigma(sigma, measurement)
    global_likelihood = masks.any(dim=1, keepdim=True)
    if not bool((torch.isfinite(sigma_t) & (sigma_t > 0))[global_likelihood].all()):
        raise ValueError("Gaussian sigma must be finite and positive on global likelihood pixels")

    foreground = rendered["lens_light"]
    total = rendered["total"]
    allowed_count = masks.bool().sum(dim=1, keepdim=True)
    exclusive_masks = masks.bool() & (allowed_count == 1)
    union = global_likelihood
    plane_chi2 = []
    plane_n = []
    plane_chi2_per_pixel = []
    plane_residuals = []
    for p in range(P):
        mp = exclusive_masks[:, p : p + 1]
        model_p = foreground + plane_models[:, p : p + 1]
        resid_p = (model_p - measurement) / sigma_t
        chi2_p = (resid_p.square() * mp).sum()
        n_p = mp.sum()
        plane_chi2.append(float(chi2_p.item()))
        plane_n.append(int(n_p.item()))
        plane_chi2_per_pixel.append(float((chi2_p / n_p.clamp_min(1)).item()))
        plane_residuals.append(torch.where(mp, resid_p, torch.full_like(resid_p, float("nan"))))

    union_resid = (total - measurement) / sigma_t
    chi2_union = (union_resid.square() * union).sum()
    n_union = union.sum()
    chi2_union_value = float(chi2_union.item())
    n_union_value = int(n_union.item())
    chi2_union_per_pixel = float((chi2_union / n_union.clamp_min(1)).item())

    scales = [float(v) for v in rendered.get("source_plane_deflection_scales", ())]
    amp = torch.as_tensor(source_amplitude).detach().cpu().reshape(-1).tolist()
    metrics = {
        "source_plane_count": P,
        "deflection_scales": scales,
        "source_amplitudes": [float(v) for v in amp],
        "plane_exclusive_pixels": plane_n,
        "plane_chi2": plane_chi2,
        "plane_chi2_per_exclusive_pixel": plane_chi2_per_pixel,
        "global_likelihood_pixels": n_union_value,
        "global_chi2": chi2_union_value,
        "global_chi2_per_pixel": chi2_union_per_pixel,
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "source_plane_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(
        out / "source_plane_final_components.npz",
        source_plane_fields=source_fields[0].detach().cpu().numpy(),
        source_plane_models=plane_models[0].detach().cpu().numpy(),
        source_plane_allowed_masks=masks[0].detach().cpu().numpy().astype(np.uint8),
        source_plane_forbidden_masks=forbidden[0].detach().cpu().numpy().astype(np.uint8),
        source_plane_exclusive_masks=exclusive_masks[0].detach().cpu().numpy().astype(np.uint8),
        lens_light_model=foreground[0].detach().cpu().numpy(),
        total_model=total[0].detach().cpu().numpy(),
        measurement=measurement[0].detach().cpu().numpy(),
        kappa=kappa_phys[0].detach().cpu().numpy(),
        normalized_plane_residuals=torch.cat(plane_residuals, dim=1)[0].detach().cpu().numpy(),
        normalized_global_residual=torch.where(union, union_resid, torch.full_like(union_resid, float("nan")))[0].detach().cpu().numpy(),
        source_amplitudes=np.asarray(metrics["source_amplitudes"], dtype=np.float64),
        deflection_scales=np.asarray(scales, dtype=np.float64),
    )

    # The explicit 3x3 layout is most useful for the Jackpot two-ring variant.
    if P == 2:
        source_amp_t = torch.as_tensor(
            source_amplitude, device=source_fields.device, dtype=source_fields.dtype
        ).reshape(1, P, 1, 1)
        source_display = source_fields * source_amp_t
        fig, axes = plt.subplots(3, 3, figsize=(12, 12), constrained_layout=True)
        _panel_image(axes[0, 0], source_display[0, 0].cpu(), "Source S1 (amplitude scaled)")
        _panel_image(axes[0, 1], source_display[0, 1].cpu(), "Source S2 (amplitude scaled)")
        _panel_image(axes[0, 2], kappa_phys[0, 0].cpu(), "Shared convergence κ")
        _panel_image(axes[1, 0], (foreground + plane_models[:, 0:1])[0, 0].cpu(), "Inner-plane model")
        _panel_image(axes[1, 1], (foreground + plane_models[:, 1:2])[0, 0].cpu(), "Outer-plane model")
        _panel_image(axes[1, 2], total[0, 0].cpu(), "Total F814W model")
        _panel_image(axes[2, 0], plane_residuals[0][0, 0].cpu(), f"Inner residual / σ\nχ²/N={plane_chi2_per_pixel[0]:.3f}", cmap="coolwarm")
        _panel_image(axes[2, 1], plane_residuals[1][0, 0].cpu(), f"Outer residual / σ\nχ²/N={plane_chi2_per_pixel[1]:.3f}", cmap="coolwarm")
        union_plot = torch.where(union, union_resid, torch.full_like(union_resid, float("nan")))
        _panel_image(axes[2, 2], union_plot[0, 0].cpu(), f"Global residual / σ\nχ²/N={chi2_union_per_pixel:.3f}", cmap="coolwarm")
        fig.savefig(out / "source_plane_final_diagnostic.png", dpi=160)
        plt.close(fig)

    return metrics
