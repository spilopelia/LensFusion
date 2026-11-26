"""Lifecycle helpers for materialized synthetic lensed-source masks."""
from __future__ import annotations

import json
from pathlib import Path

from utils.diagnostic_artifacts import DiagnosticArtifactRegistry, fingerprint_payload
from typing import Any, Optional, Sequence, Tuple

import torch

from forward_operator.lensed_source_masks import (
    LensedSourceMaskBuilder,
    LensedSourceMaskBundle,
    LensedSourceMaskReference,
    save_lensed_source_mask_bundle,
)
from utils.pixel_validity import broadcast_valid_pixel_mask
from utils.plot_orientation import imshow_tensor
from utils.utils import einstein_radius_hard


def validate_synthetic_lensed_source_mask_runtime_contract(
    operator, *, observation_mode: bool, reconstruction_replay_mode: bool
) -> None:
    """Validate that source-derived mask consumers have a valid mode lifecycle."""

    required = bool(
        operator.required_lensed_source_mask_bundle()
    ) if hasattr(operator, "required_lensed_source_mask_bundle") else False
    mask_config = getattr(operator, "synthetic_lensed_source_mask_config", None)
    enabled = bool(getattr(mask_config, "enabled", False))

    if observation_mode:
        if required:
            raise ValueError(
                "Observation inference cannot consume synthetic_lensed_source_* masks; "
                "use the observation file-mask mode."
            )
        return

    if required and not enabled:
        data_mode = "reconstruction replay" if reconstruction_replay_mode else "mock"
        raise ValueError(
            f"{data_mode.capitalize()} inference selects synthetic_lensed_source_* "
            "consumers, but task.operator.synthetic_lensed_source_masks.enabled=false. "
            "Enable the canonical materialized mask builder in the launcher/configuration."
        )


def _host_center_from_kappa(
    convergence_host: torch.Tensor,
    *,
    image_height: int,
    image_width: int,
) -> torch.Tensor:
    if convergence_host.ndim != 4:
        raise ValueError("convergence_host must be NCHW")
    batch_size, _, kappa_height, kappa_width = convergence_host.shape
    flat = convergence_host[:, 0].reshape(batch_size, -1)
    peak = flat.argmax(dim=1)
    y = torch.div(peak, kappa_width, rounding_mode="floor").to(convergence_host.dtype)
    x = (peak % kappa_width).to(convergence_host.dtype)
    scale_y = float(max(image_height - 1, 1)) / float(max(kappa_height - 1, 1))
    scale_x = float(max(image_width - 1, 1)) / float(max(kappa_width - 1, 1))
    return torch.stack((y * scale_y, x * scale_x), dim=1)


def _coerce_host_center(
    center_yx: Optional[torch.Tensor],
    *,
    convergence_host: torch.Tensor,
    image_height: int,
    image_width: int,
) -> torch.Tensor:
    batch_size = int(convergence_host.shape[0])
    if center_yx is None:
        return _host_center_from_kappa(
            convergence_host,
            image_height=image_height,
            image_width=image_width,
        )
    center = torch.as_tensor(
        center_yx,
        dtype=convergence_host.dtype,
        device=convergence_host.device,
    )
    if center.ndim == 1 and int(center.numel()) == 2:
        center = center.reshape(1, 2)
    if center.ndim != 2 or int(center.shape[1]) != 2:
        raise ValueError("host_center_yx must have shape [B,2] or [2]")
    if int(center.shape[0]) == 1 and batch_size > 1:
        center = center.expand(batch_size, 2)
    if int(center.shape[0]) != batch_size:
        raise ValueError(
            "host_center_yx batch size %d does not match B=%d"
            % (int(center.shape[0]), batch_size)
        )
    return center.contiguous()


def _host_einstein_radius_pixels(
    operator,
    convergence_host: torch.Tensor,
    host_center_yx_image: torch.Tensor,
    *,
    image_height: int,
    image_width: int,
) -> torch.Tensor:
    kappa_height = int(convergence_host.shape[-2])
    kappa_width = int(convergence_host.shape[-1])
    center_kappa = host_center_yx_image.to(
        device=convergence_host.device,
        dtype=convergence_host.dtype,
    ).clone()
    center_kappa[:, 0] *= float(max(kappa_height - 1, 1)) / float(
        max(image_height - 1, 1)
    )
    center_kappa[:, 1] *= float(max(kappa_width - 1, 1)) / float(
        max(image_width - 1, 1)
    )
    radius_arcsec = einstein_radius_hard(
        convergence_host[:, 0],
        float(operator.kappa_pixel_scale),
        center_yx=center_kappa,
    )
    image_pixel_scale = float(operator.image_fov) / float(max(int(operator.pixels) - 1, 1))
    radius_pixels = radius_arcsec.to(
        dtype=convergence_host.dtype,
        device=convergence_host.device,
    ) / image_pixel_scale
    if torch.any(~torch.isfinite(radius_pixels)) or torch.any(radius_pixels <= 0):
        raise ValueError("Pre-injection host Einstein radius is invalid")
    return radius_pixels.contiguous()


def _render_host_lens_light_image(
    *,
    operator,
    source_physical: torch.Tensor,
    convergence_host: torch.Tensor,
    host_lens_light_physical: Optional[torch.Tensor],
    source_only_image: torch.Tensor,
) -> torch.Tensor:
    if host_lens_light_physical is None:
        return torch.zeros_like(source_only_image)
    ones_source = torch.ones(
        (int(source_physical.shape[0]), int(source_physical.shape[1]), 1, 1),
        dtype=source_physical.dtype,
        device=source_physical.device,
    )
    ones_light = torch.ones_like(ones_source)
    components = operator.forward_measurement_components_with_amplitudes(
        source_physical,
        convergence_host,
        host_lens_light_physical,
        source_amplitude=ones_source,
        lens_light_amplitude=ones_light,
        gt_input=True,
    )
    host_image = components["lens_light"]
    if tuple(host_image.shape) != tuple(source_only_image.shape):
        raise ValueError(
            "Rendered host lens-light image shape %s does not match source-only image %s"
            % (tuple(host_image.shape), tuple(source_only_image.shape))
        )
    return host_image.detach()


def build_materialized_lensed_source_mask_bundle(
    *,
    operator,
    source_only_image: torch.Tensor,
    source_physical: torch.Tensor,
    convergence_host: torch.Tensor,
    host_lens_light_physical: Optional[torch.Tensor],
    valid_pixel_mask: Optional[torch.Tensor],
    noise_sigma: Optional[torch.Tensor],
    sample_ids: Sequence[str],
    host_center_yx: Optional[torch.Tensor] = None,
) -> LensedSourceMaskBundle:
    """Build one full NCHW bundle before sampler batching."""
    config = operator.synthetic_lensed_source_mask_config
    if not config.enabled:
        raise ValueError(
            "Synthetic lensed-source mask construction was requested with enabled=false"
        )
    source_only = torch.as_tensor(source_only_image).detach()
    if source_only.ndim != 4:
        raise ValueError("source_only_image must be NCHW")
    if int(source_only.shape[0]) != len(sample_ids):
        raise ValueError("sample_ids length must match source_only_image batch size")
    valid_full = broadcast_valid_pixel_mask(valid_pixel_mask, source_only)
    valid_single = valid_full.all(dim=1, keepdim=True)
    center = _coerce_host_center(
        host_center_yx,
        convergence_host=convergence_host,
        image_height=int(source_only.shape[-2]),
        image_width=int(source_only.shape[-1]),
    )
    host_er = _host_einstein_radius_pixels(
        operator,
        convergence_host,
        center,
        image_height=int(source_only.shape[-2]),
        image_width=int(source_only.shape[-1]),
    )
    host_light_image = _render_host_lens_light_image(
        operator=operator,
        source_physical=source_physical,
        convergence_host=convergence_host,
        host_lens_light_physical=host_lens_light_physical,
        source_only_image=source_only,
    )
    reference = LensedSourceMaskReference(
        source_only_image=source_only,
        noise_sigma=noise_sigma,
        valid_pixel_mask=valid_single,
        host_center_yx=center,
        host_einstein_radius_pixels=host_er,
        sample_ids=tuple(str(value) for value in sample_ids),
        host_lens_light_image=host_light_image,
    )
    return LensedSourceMaskBuilder().build(
        reference, config, pixel_scale_arcsec=float(operator.image_pixel_scale)
    )


def persist_materialized_lensed_source_masks(
    result_root: Any,
    bundle: LensedSourceMaskBundle,
) -> dict:
    return save_lensed_source_mask_bundle(
        Path(result_root) / "synthetic_lensed_source_masks",
        bundle,
    )


def save_lensed_source_mask_diagnostics(
    output_dir: Any,
    *,
    bundle: LensedSourceMaskBundle,
    measurement: torch.Tensor,
    substructure_metadata: Optional[dict] = None,
    registry: Optional[DiagnosticArtifactRegistry] = None,
) -> list[str]:
    """Persist exact materialized mask diagnostics and human-readable PNGs.

    The persisted tensors remain authoritative.  PNGs are rendered from those
    exact tensors and are content-deduplicated by the diagnostic registry; the
    mask builder is never re-run from plotting code.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tensor_payload = {
        "measurement": measurement.detach().cpu(),
        "source_only_image": bundle.source_only_image.detach().cpu(),
        "arc_pixels": bundle.arc_pixels.detach().cpu(),
        "arc_ring": bundle.arc_ring.detach().cpu(),
        "baseline_support": bundle.baseline_support.detach().cpu(),
        "valid_pixel_mask": bundle.valid_pixel_mask.detach().cpu(),
        "host_center_yx": bundle.center_yx.detach().cpu(),
        "host_einstein_radius_pixels": None
        if bundle.host_einstein_radius_pixels is None
        else bundle.host_einstein_radius_pixels.detach().cpu(),
        "host_lens_light_image": None
        if bundle.host_lens_light_image is None
        else bundle.host_lens_light_image.detach().cpu(),
    }
    torch.save(tensor_payload, output / "mask_diagnostics.pt")
    payload = {
        "mask_metadata": dict(bundle.metadata),
        "substructure_metadata": substructure_metadata,
    }
    (output / "mask_diagnostics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    if registry is None:
        registry = DiagnosticArtifactRegistry(output.parent)

    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np

    batch = int(tensor_payload["arc_pixels"].shape[0])
    sample_ids = list(bundle.metadata.get("sample_ids", []))
    if len(sample_ids) != batch:
        items = bundle.metadata.get("items", [])
        sample_ids = [str(items[i].get("sample_id", f"sample_{i:05d}")) if i < len(items) else f"sample_{i:05d}" for i in range(batch)]
    saved = []

    def _img(tensor, i):
        if tensor is None:
            return None
        arr = tensor[i].detach().float().cpu().numpy()
        if arr.ndim == 3:
            arr = arr.sum(axis=0)
        return np.asarray(arr)

    for i in range(batch):
        sample_id = str(sample_ids[i])
        fingerprint = fingerprint_payload({
            "measurement": tensor_payload["measurement"][i],
            "source_only_image": tensor_payload["source_only_image"][i],
            "arc_pixels": tensor_payload["arc_pixels"][i],
            "arc_ring": tensor_payload["arc_ring"][i],
            "baseline_support": tensor_payload["baseline_support"][i],
            "valid_pixel_mask": tensor_payload["valid_pixel_mask"][i],
            "host_center_yx": tensor_payload["host_center_yx"][i],
            "host_einstein_radius_pixels": None if tensor_payload["host_einstein_radius_pixels"] is None else tensor_payload["host_einstein_radius_pixels"][i],
            "host_lens_light_image": None if tensor_payload["host_lens_light_image"] is None else tensor_payload["host_lens_light_image"][i],
            "mask_config": bundle.metadata.get("config", {}),
        })
        out_path, should_render = registry.reserve(
            kind="synthetic_lensed_source_masks",
            diagnostic_id="mask_geometry",
            fingerprint=fingerprint,
            request={"sample_index": i, "sample_id": sample_id},
            metadata={"source": "materialized_bundle"},
            representative_sample_id=sample_id,
        )
        if not should_render:
            saved.append(str(out_path))
            continue

        meas = _img(tensor_payload["measurement"], i)
        src = _img(tensor_payload["source_only_image"], i)
        arc = _img(tensor_payload["arc_pixels"], i)
        ring = _img(tensor_payload["arc_ring"], i)
        base = _img(tensor_payload["baseline_support"], i)
        valid = _img(tensor_payload["valid_pixel_mask"], i)
        host = _img(tensor_payload["host_lens_light_image"], i)
        overlap = (arc > 0.5) & (base > 0.5)
        center = tensor_payload["host_center_yx"][i].reshape(-1).numpy()
        er = None if tensor_payload["host_einstein_radius_pixels"] is None else float(tensor_payload["host_einstein_radius_pixels"][i].reshape(-1)[0])
        central_exclusion = float(
            bundle.metadata.get("resolved_geometry", {}).get(
                "minimum_radius_pixels",
                bundle.metadata.get("config", {}).get("minimum_radius_pixels", 0.0) or 0.0,
            )
        )

        panels = [
            (meas, "measurement", "gray"),
            (src, "source-only image", "gray"),
            (arc, "arc target", "gray"),
            (ring, "ring target", "gray"),
            (base, "baseline support", "gray"),
            (host if host is not None else np.zeros_like(meas), "host lens light", "gray"),
            (valid, "valid pixels", "gray"),
            (overlap.astype(float), f"arc ∩ baseline = {int(overlap.sum())} px", "magma"),
        ]
        fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.5))
        for ax, (arr, title, cmap) in zip(axes.ravel(), panels):
            imshow_tensor(ax, arr, cmap=cmap)
            ax.set_title(title)
            ax.set_xticks([]); ax.set_yticks([])
            cy, cx = float(center[0]), float(center[1])
            ax.scatter([cx], [cy], marker="+", c="lime", s=45, linewidths=1.1)
            if er is not None and np.isfinite(er) and er > 0:
                ax.add_patch(patches.Circle((cx, cy), er, fill=False, edgecolor="cyan", linewidth=0.9, linestyle="--"))
            if central_exclusion > 0:
                ax.add_patch(patches.Circle((cx, cy), central_exclusion, fill=False, edgecolor="magenta", linewidth=0.9, linestyle=":"))
        fig.suptitle(
            f"Synthetic lensed-source masks | {sample_id} | "
            "green=host center, cyan=host R_E, magenta=target central exclusion"
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        saved.append(str(out_path))
    return saved
