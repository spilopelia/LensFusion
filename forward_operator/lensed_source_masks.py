"""Canonical materialized masks for synthetic strong-lensing measurements.

Mock and reconstruction-replay data build these masks exactly once from the
post-injection, noise-free, source-only image.  Inference consumes immutable
batch slices of the saved bundle; no operator or evaluation path may regenerate
an equivalent mask lazily.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F

from utils.pixel_validity import broadcast_valid_pixel_mask

try:
    from omegaconf import DictConfig, OmegaConf
except Exception:  # pragma: no cover - optional for isolated unit tests
    DictConfig = ()
    OmegaConf = None


_BUNDLE_SCHEMA_VERSION = 1


def _strict_mapping(raw: Any, *, context: str) -> Mapping[str, Any]:
    if raw is None:
        raise ValueError("%s is required" % context)
    if OmegaConf is not None and isinstance(raw, DictConfig):
        raw = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(raw, Mapping):
        raise ValueError("%s must be a mapping" % context)
    return raw


def _mask_sha256(mask: torch.Tensor) -> str:
    packed = mask.detach().to(device="cpu", dtype=torch.uint8).contiguous().numpy().tobytes()
    return hashlib.sha256(packed).hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().to(device="cpu").contiguous().numpy()
    payload = str(array.dtype).encode("ascii") + str(tuple(array.shape)).encode("ascii") + array.tobytes()
    return hashlib.sha256(payload).hexdigest()


def _as_nchw(name: str, value: torch.Tensor) -> torch.Tensor:
    out = torch.as_tensor(value)
    if out.ndim != 4:
        raise ValueError("%s must be NCHW, got shape %s" % (name, tuple(out.shape)))
    if int(out.shape[0]) < 1 or int(out.shape[-2]) < 1 or int(out.shape[-1]) < 1:
        raise ValueError("%s has an empty dimension: %s" % (name, tuple(out.shape)))
    return out


def _as_batch_vector(
    name: str,
    value: Optional[torch.Tensor],
    batch_size: int,
    *,
    width: Optional[int] = None,
    device=None,
    dtype=None,
) -> Optional[torch.Tensor]:
    if value is None:
        return None
    out = torch.as_tensor(value, device=device, dtype=dtype)
    if width is None:
        out = out.reshape(-1)
        if int(out.numel()) == 1 and batch_size > 1:
            out = out.expand(batch_size)
        if int(out.numel()) != batch_size:
            raise ValueError("%s must contain B=%d values, got shape %s" % (name, batch_size, tuple(out.shape)))
        return out.contiguous()
    if out.ndim == 1 and int(out.numel()) == width:
        out = out.reshape(1, width)
    if out.ndim != 2 or int(out.shape[1]) != width:
        raise ValueError("%s must have shape [B,%d], got %s" % (name, width, tuple(out.shape)))
    if int(out.shape[0]) == 1 and batch_size > 1:
        out = out.expand(batch_size, width)
    if int(out.shape[0]) != batch_size:
        raise ValueError("%s batch size %d does not match B=%d" % (name, int(out.shape[0]), batch_size))
    return out.contiguous()


@dataclass(frozen=True)
class LensedSourceMaskConfig:
    enabled: bool
    threshold_mode: str
    relative_threshold: float
    minimum_radius_pixels: Optional[float]
    minimum_radius_arcsec: Optional[float]
    dilation_pixels: int
    ring_inner_percentile: float
    ring_outer_percentile: float
    ring_margin_pixels: float
    ring_minimum_radius_pixels: Optional[float]
    ring_minimum_radius_arcsec: Optional[float]
    baseline_arc_buffer_pixels: int
    minimum_selected_pixels: int
    insufficient_arc_policy: str
    persist_bundle: bool

    @staticmethod
    def parse(raw: Any) -> "LensedSourceMaskConfig":
        context = "task.operator.synthetic_lensed_source_masks"
        cfg = _strict_mapping(raw, context=context)
        allowed = {
            "enabled",
            "threshold_mode",
            "relative_threshold",
            "minimum_radius_pixels",
            "minimum_radius_arcsec",
            "dilation_pixels",
            "ring_inner_percentile",
            "ring_outer_percentile",
            "ring_margin_pixels",
            "ring_minimum_radius_pixels",
            "ring_minimum_radius_arcsec",
            "baseline_arc_buffer_pixels",
            "minimum_selected_pixels",
            "insufficient_arc_policy",
            "persist_bundle",
        }
        unknown = sorted(set(cfg) - allowed)
        if unknown:
            raise ValueError("%s has unknown keys: %s" % (context, unknown))

        enabled = bool(cfg.get("enabled", False))
        threshold_mode = str(cfg.get("threshold_mode", "relative") or "relative").strip().lower()
        if threshold_mode != "relative":
            raise ValueError("%s.threshold_mode must be 'relative', got %r" % (context, threshold_mode))
        relative_threshold = float(cfg.get("relative_threshold", 0.03))
        if not 0.0 < relative_threshold <= 1.0:
            raise ValueError("%s.relative_threshold must be in (0,1]" % context)
        minimum_radius_pixels_raw = cfg.get("minimum_radius_pixels", None)
        minimum_radius_arcsec_raw = cfg.get("minimum_radius_arcsec", None)
        if minimum_radius_pixels_raw is not None and minimum_radius_arcsec_raw is not None:
            raise ValueError(
                "%s.minimum_radius_pixels and minimum_radius_arcsec are mutually exclusive" % context
            )
        if minimum_radius_pixels_raw is None and minimum_radius_arcsec_raw is None:
            minimum_radius_pixels_raw = 8.0
        minimum_radius_pixels = (
            None if minimum_radius_pixels_raw is None else float(minimum_radius_pixels_raw)
        )
        minimum_radius_arcsec = (
            None if minimum_radius_arcsec_raw is None else float(minimum_radius_arcsec_raw)
        )
        if minimum_radius_pixels is not None and minimum_radius_pixels < 0.0:
            raise ValueError("%s.minimum_radius_pixels must be non-negative" % context)
        if minimum_radius_arcsec is not None and minimum_radius_arcsec < 0.0:
            raise ValueError("%s.minimum_radius_arcsec must be non-negative" % context)
        dilation_pixels = int(cfg.get("dilation_pixels", 1))
        if dilation_pixels < 0:
            raise ValueError("%s.dilation_pixels must be non-negative" % context)
        ring_inner_percentile = float(cfg.get("ring_inner_percentile", 5.0))
        ring_outer_percentile = float(cfg.get("ring_outer_percentile", 95.0))
        if not 0.0 <= ring_inner_percentile < ring_outer_percentile <= 100.0:
            raise ValueError(
                "%s ring percentiles must satisfy 0 <= inner < outer <= 100" % context
            )
        ring_margin_pixels = float(cfg.get("ring_margin_pixels", 3.0))
        if ring_margin_pixels < 0.0:
            raise ValueError("%s.ring_margin_pixels must be non-negative" % context)
        ring_minimum_radius_pixels_raw = cfg.get("ring_minimum_radius_pixels", None)
        ring_minimum_radius_arcsec_raw = cfg.get("ring_minimum_radius_arcsec", None)
        if ring_minimum_radius_pixels_raw is not None and ring_minimum_radius_arcsec_raw is not None:
            raise ValueError(
                "%s.ring_minimum_radius_pixels and ring_minimum_radius_arcsec are mutually exclusive" % context
            )
        if ring_minimum_radius_pixels_raw is None and ring_minimum_radius_arcsec_raw is None:
            ring_minimum_radius_pixels_raw = 8.0
        ring_minimum_radius_pixels = (
            None if ring_minimum_radius_pixels_raw is None else float(ring_minimum_radius_pixels_raw)
        )
        ring_minimum_radius_arcsec = (
            None if ring_minimum_radius_arcsec_raw is None else float(ring_minimum_radius_arcsec_raw)
        )
        if ring_minimum_radius_pixels is not None and ring_minimum_radius_pixels < 0.0:
            raise ValueError("%s.ring_minimum_radius_pixels must be non-negative" % context)
        if ring_minimum_radius_arcsec is not None and ring_minimum_radius_arcsec < 0.0:
            raise ValueError("%s.ring_minimum_radius_arcsec must be non-negative" % context)
        baseline_arc_buffer_pixels = int(cfg.get("baseline_arc_buffer_pixels", 2))
        if baseline_arc_buffer_pixels < 0:
            raise ValueError("%s.baseline_arc_buffer_pixels must be non-negative" % context)
        minimum_selected_pixels = int(cfg.get("minimum_selected_pixels", 5))
        if minimum_selected_pixels < 1:
            raise ValueError("%s.minimum_selected_pixels must be >= 1" % context)
        insufficient_arc_policy = str(cfg.get("insufficient_arc_policy", "error") or "error").strip().lower()
        if insufficient_arc_policy != "error":
            raise ValueError("%s.insufficient_arc_policy must be 'error'" % context)
        persist_bundle = bool(cfg.get("persist_bundle", True))
        if enabled and not persist_bundle:
            raise ValueError(
                "%s.persist_bundle must be true for production synthetic masks" % context
            )
        return LensedSourceMaskConfig(
            enabled=enabled,
            threshold_mode=threshold_mode,
            relative_threshold=relative_threshold,
            minimum_radius_pixels=minimum_radius_pixels,
            minimum_radius_arcsec=minimum_radius_arcsec,
            dilation_pixels=dilation_pixels,
            ring_inner_percentile=ring_inner_percentile,
            ring_outer_percentile=ring_outer_percentile,
            ring_margin_pixels=ring_margin_pixels,
            ring_minimum_radius_pixels=ring_minimum_radius_pixels,
            ring_minimum_radius_arcsec=ring_minimum_radius_arcsec,
            baseline_arc_buffer_pixels=baseline_arc_buffer_pixels,
            minimum_selected_pixels=minimum_selected_pixels,
            insufficient_arc_policy=insufficient_arc_policy,
            persist_bundle=persist_bundle,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "threshold_mode": self.threshold_mode,
            "relative_threshold": float(self.relative_threshold),
            "minimum_radius_pixels": (
                None if self.minimum_radius_pixels is None else float(self.minimum_radius_pixels)
            ),
            "minimum_radius_arcsec": (
                None if self.minimum_radius_arcsec is None else float(self.minimum_radius_arcsec)
            ),
            "dilation_pixels": int(self.dilation_pixels),
            "ring_inner_percentile": float(self.ring_inner_percentile),
            "ring_outer_percentile": float(self.ring_outer_percentile),
            "ring_margin_pixels": float(self.ring_margin_pixels),
            "ring_minimum_radius_pixels": (
                None if self.ring_minimum_radius_pixels is None else float(self.ring_minimum_radius_pixels)
            ),
            "ring_minimum_radius_arcsec": (
                None if self.ring_minimum_radius_arcsec is None else float(self.ring_minimum_radius_arcsec)
            ),
            "baseline_arc_buffer_pixels": int(self.baseline_arc_buffer_pixels),
            "minimum_selected_pixels": int(self.minimum_selected_pixels),
            "insufficient_arc_policy": self.insufficient_arc_policy,
            "persist_bundle": bool(self.persist_bundle),
        }


@dataclass(frozen=True)
class LensedSourceMaskReference:
    source_only_image: torch.Tensor
    noise_sigma: Optional[torch.Tensor]
    valid_pixel_mask: torch.Tensor
    host_center_yx: torch.Tensor
    host_einstein_radius_pixels: Optional[torch.Tensor]
    sample_ids: Tuple[str, ...]
    host_lens_light_image: Optional[torch.Tensor] = None

    def validated(self) -> "LensedSourceMaskReference":
        source = _as_nchw("source_only_image", self.source_only_image)
        if torch.any(~torch.isfinite(source)):
            raise ValueError("source_only_image contains non-finite values")
        batch_size = int(source.shape[0])
        if len(self.sample_ids) != batch_size:
            raise ValueError("sample_ids length %d does not match B=%d" % (len(self.sample_ids), batch_size))
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("sample_ids must be unique within a materialized bundle")
        center = _as_batch_vector(
            "host_center_yx", self.host_center_yx, batch_size, width=2, device=source.device, dtype=source.dtype
        )
        if torch.any(~torch.isfinite(center)):
            raise ValueError("host_center_yx contains non-finite values")
        h, w = int(source.shape[-2]), int(source.shape[-1])
        if torch.any(center[:, 0] < 0) or torch.any(center[:, 0] > h - 1):
            raise ValueError("host_center_yx y coordinate is outside the image")
        if torch.any(center[:, 1] < 0) or torch.any(center[:, 1] > w - 1):
            raise ValueError("host_center_yx x coordinate is outside the image")
        er = _as_batch_vector(
            "host_einstein_radius_pixels",
            self.host_einstein_radius_pixels,
            batch_size,
            device=source.device,
            dtype=source.dtype,
        )
        if er is not None and (torch.any(~torch.isfinite(er)) or torch.any(er <= 0)):
            raise ValueError("host_einstein_radius_pixels must be finite and positive")
        valid_full = broadcast_valid_pixel_mask(self.valid_pixel_mask, source)
        valid = valid_full.all(dim=1, keepdim=True)
        if torch.any(valid.flatten(1).sum(dim=1) == 0):
            raise ValueError("valid_pixel_mask removes every pixel for at least one item")
        noise = None
        if self.noise_sigma is not None:
            noise = torch.as_tensor(self.noise_sigma, device=source.device, dtype=source.dtype)
            if noise.ndim == 0:
                noise = noise.reshape(1, 1, 1, 1).expand_as(source)
            else:
                try:
                    noise = torch.broadcast_to(noise, source.shape)
                except RuntimeError as exc:
                    raise ValueError("noise_sigma is not broadcastable to source_only_image") from exc
            valid_noise = noise[valid_full]
            if torch.any(~torch.isfinite(valid_noise)) or torch.any(valid_noise <= 0):
                raise ValueError("noise_sigma must be finite and positive on valid pixels")
        host_light = None
        if self.host_lens_light_image is not None:
            host_light = _as_nchw("host_lens_light_image", self.host_lens_light_image).to(
                device=source.device, dtype=source.dtype
            )
            if tuple(host_light.shape) != tuple(source.shape):
                raise ValueError(
                    "host_lens_light_image shape %s must match source_only_image shape %s"
                    % (tuple(host_light.shape), tuple(source.shape))
                )
            if torch.any(~torch.isfinite(host_light)):
                raise ValueError("host_lens_light_image contains non-finite values")
        return LensedSourceMaskReference(
            source_only_image=source,
            noise_sigma=noise,
            valid_pixel_mask=valid,
            host_center_yx=center,
            host_einstein_radius_pixels=er,
            sample_ids=tuple(str(value) for value in self.sample_ids),
            host_lens_light_image=host_light,
        )


@dataclass(frozen=True)
class LensedSourceMaskBundle:
    arc_pixels: torch.Tensor
    arc_ring: torch.Tensor
    baseline_support: torch.Tensor
    center_yx: torch.Tensor
    ring_inner_pixels: torch.Tensor
    ring_outer_pixels: torch.Tensor
    valid_pixel_mask: torch.Tensor
    source_only_image: torch.Tensor
    host_einstein_radius_pixels: Optional[torch.Tensor]
    sample_ids: Tuple[str, ...]
    metadata: Mapping[str, Any]
    host_lens_light_image: Optional[torch.Tensor] = None

    @property
    def batch_size(self) -> int:
        return int(self.arc_pixels.shape[0])

    def slice(self, start: int, end: int) -> "LensedSourceMaskBundle":
        start_i, end_i = int(start), int(end)
        if start_i < 0 or end_i > self.batch_size or start_i >= end_i:
            raise ValueError("Invalid bundle slice [%d:%d] for B=%d" % (start_i, end_i, self.batch_size))
        item_meta = self.metadata.get("items", []) if isinstance(self.metadata, Mapping) else []
        metadata = dict(self.metadata)
        if isinstance(item_meta, (list, tuple)):
            metadata["items"] = [dict(value) for value in item_meta[start_i:end_i]]
        return LensedSourceMaskBundle(
            arc_pixels=self.arc_pixels[start_i:end_i].clone(),
            arc_ring=self.arc_ring[start_i:end_i].clone(),
            baseline_support=self.baseline_support[start_i:end_i].clone(),
            center_yx=self.center_yx[start_i:end_i].clone(),
            ring_inner_pixels=self.ring_inner_pixels[start_i:end_i].clone(),
            ring_outer_pixels=self.ring_outer_pixels[start_i:end_i].clone(),
            valid_pixel_mask=self.valid_pixel_mask[start_i:end_i].clone(),
            source_only_image=self.source_only_image[start_i:end_i].clone(),
            host_einstein_radius_pixels=None
            if self.host_einstein_radius_pixels is None
            else self.host_einstein_radius_pixels[start_i:end_i].clone(),
            sample_ids=tuple(self.sample_ids[start_i:end_i]),
            metadata=metadata,
            host_lens_light_image=None
            if self.host_lens_light_image is None
            else self.host_lens_light_image[start_i:end_i].clone(),
        )

    def repeat_runs(self, num_runs: int) -> "LensedSourceMaskBundle":
        """Repeat one materialized scientific mask batch in run-major order.

        ``sample_ids`` are execution-batch identities and therefore must remain
        unique even when the same scientific replay sample is reused by several
        logical inference runs.  The original scientific identity is preserved
        explicitly in per-item metadata as ``physical_sample_id``.
        """
        runs = int(num_runs)
        if runs <= 0:
            raise ValueError("num_runs must be positive")

        execution_sample_ids = tuple(
            "%s__logical_run%04d" % (sample_id, run_id)
            for run_id in range(runs)
            for sample_id in self.sample_ids
        )
        metadata = dict(self.metadata)
        item_meta = self.metadata.get("items", []) if isinstance(self.metadata, Mapping) else []
        if isinstance(item_meta, (list, tuple)):
            repeated_items = []
            for run_id in range(runs):
                for sample_index, sample_id in enumerate(self.sample_ids):
                    item = dict(item_meta[sample_index]) if sample_index < len(item_meta) else {}
                    item["physical_sample_id"] = str(sample_id)
                    item["logical_run_id"] = int(run_id)
                    item["logical_sample_index"] = int(sample_index)
                    item["sample_id"] = execution_sample_ids[
                        run_id * self.batch_size + sample_index
                    ]
                    repeated_items.append(item)
            metadata["items"] = repeated_items
        metadata["materialized_run_repetitions"] = runs
        metadata["execution_sample_id_policy"] = "physical_sample_plus_logical_run"
        metadata["physical_sample_ids"] = list(self.sample_ids)

        repeated = LensedSourceMaskBundle(
            arc_pixels=self.arc_pixels.repeat(runs, 1, 1, 1),
            arc_ring=self.arc_ring.repeat(runs, 1, 1, 1),
            baseline_support=self.baseline_support.repeat(runs, 1, 1, 1),
            center_yx=self.center_yx.repeat(runs, 1),
            ring_inner_pixels=self.ring_inner_pixels.repeat(runs),
            ring_outer_pixels=self.ring_outer_pixels.repeat(runs),
            valid_pixel_mask=self.valid_pixel_mask.repeat(runs, 1, 1, 1),
            source_only_image=self.source_only_image.repeat(runs, 1, 1, 1),
            host_einstein_radius_pixels=None
            if self.host_einstein_radius_pixels is None
            else self.host_einstein_radius_pixels.repeat(runs),
            sample_ids=execution_sample_ids,
            metadata=metadata,
            host_lens_light_image=None
            if self.host_lens_light_image is None
            else self.host_lens_light_image.repeat(runs, 1, 1, 1),
        )
        validate_lensed_source_mask_bundle(repeated)
        return repeated

    def to(self, *, device=None, dtype=None) -> "LensedSourceMaskBundle":
        float_dtype = dtype if dtype is not None else self.source_only_image.dtype
        return LensedSourceMaskBundle(
            arc_pixels=self.arc_pixels.to(device=device, dtype=torch.bool),
            arc_ring=self.arc_ring.to(device=device, dtype=torch.bool),
            baseline_support=self.baseline_support.to(device=device, dtype=torch.bool),
            center_yx=self.center_yx.to(device=device, dtype=float_dtype),
            ring_inner_pixels=self.ring_inner_pixels.to(device=device, dtype=float_dtype),
            ring_outer_pixels=self.ring_outer_pixels.to(device=device, dtype=float_dtype),
            valid_pixel_mask=self.valid_pixel_mask.to(device=device, dtype=torch.bool),
            source_only_image=self.source_only_image.to(device=device, dtype=float_dtype),
            host_einstein_radius_pixels=None
            if self.host_einstein_radius_pixels is None
            else self.host_einstein_radius_pixels.to(device=device, dtype=float_dtype),
            sample_ids=self.sample_ids,
            metadata=self.metadata,
            host_lens_light_image=None
            if self.host_lens_light_image is None
            else self.host_lens_light_image.to(device=device, dtype=float_dtype),
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": _BUNDLE_SCHEMA_VERSION,
            "arc_pixels": self.arc_pixels.detach().cpu().bool().contiguous(),
            "arc_ring": self.arc_ring.detach().cpu().bool().contiguous(),
            "baseline_support": self.baseline_support.detach().cpu().bool().contiguous(),
            "center_yx": self.center_yx.detach().cpu().contiguous(),
            "ring_inner_pixels": self.ring_inner_pixels.detach().cpu().contiguous(),
            "ring_outer_pixels": self.ring_outer_pixels.detach().cpu().contiguous(),
            "valid_pixel_mask": self.valid_pixel_mask.detach().cpu().bool().contiguous(),
            "source_only_image": self.source_only_image.detach().cpu().contiguous(),
            "host_einstein_radius_pixels": None
            if self.host_einstein_radius_pixels is None
            else self.host_einstein_radius_pixels.detach().cpu().contiguous(),
            "host_lens_light_image": None
            if self.host_lens_light_image is None
            else self.host_lens_light_image.detach().cpu().contiguous(),
            "sample_ids": list(self.sample_ids),
            "metadata": dict(self.metadata),
        }

    @staticmethod
    def from_state_dict(state: Mapping[str, Any]) -> "LensedSourceMaskBundle":
        if int(state.get("schema_version", -1)) != _BUNDLE_SCHEMA_VERSION:
            raise ValueError(
                "Unsupported lensed-source mask bundle schema version %r"
                % state.get("schema_version", None)
            )
        required = {
            "arc_pixels",
            "arc_ring",
            "baseline_support",
            "center_yx",
            "ring_inner_pixels",
            "ring_outer_pixels",
            "valid_pixel_mask",
            "source_only_image",
            "sample_ids",
            "metadata",
        }
        missing = sorted(required - set(state))
        if missing:
            raise ValueError("Mask bundle state is missing fields: %s" % missing)
        bundle = LensedSourceMaskBundle(
            arc_pixels=torch.as_tensor(state["arc_pixels"]).bool(),
            arc_ring=torch.as_tensor(state["arc_ring"]).bool(),
            baseline_support=torch.as_tensor(state["baseline_support"]).bool(),
            center_yx=torch.as_tensor(state["center_yx"]),
            ring_inner_pixels=torch.as_tensor(state["ring_inner_pixels"]),
            ring_outer_pixels=torch.as_tensor(state["ring_outer_pixels"]),
            valid_pixel_mask=torch.as_tensor(state["valid_pixel_mask"]).bool(),
            source_only_image=torch.as_tensor(state["source_only_image"]),
            host_einstein_radius_pixels=None
            if state.get("host_einstein_radius_pixels") is None
            else torch.as_tensor(state["host_einstein_radius_pixels"]),
            sample_ids=tuple(str(value) for value in state["sample_ids"]),
            metadata=dict(state["metadata"]),
            host_lens_light_image=None
            if state.get("host_lens_light_image") is None
            else torch.as_tensor(state["host_lens_light_image"]),
        )
        validate_lensed_source_mask_bundle(bundle)
        return bundle


class LensedSourceMaskBuilder:
    """Deterministically build all source-derived masks from one reference."""

    @staticmethod
    def _resolve_radius_pixels(*, name, pixels, arcsec, pixel_scale_arcsec):
        if pixels is not None and arcsec is not None:
            raise ValueError(f"{name}_pixels and {name}_arcsec are mutually exclusive")
        if arcsec is not None:
            if pixel_scale_arcsec is None or float(pixel_scale_arcsec) <= 0.0:
                raise ValueError(f"{name}_arcsec requires a positive image pixel scale")
            return float(arcsec) / float(pixel_scale_arcsec)
        if pixels is None:
            raise ValueError(f"{name} requires either pixels or arcsec")
        return float(pixels)

    @staticmethod
    def _dilate(mask: torch.Tensor, pixels: int) -> torch.Tensor:
        pixels = int(pixels)
        if pixels == 0:
            return mask.bool()
        kernel = 2 * pixels + 1
        return F.max_pool2d(mask.float(), kernel_size=kernel, stride=1, padding=pixels) > 0.5

    def build(
        self,
        reference: LensedSourceMaskReference,
        config: LensedSourceMaskConfig,
        *,
        pixel_scale_arcsec: Optional[float] = None,
    ) -> LensedSourceMaskBundle:
        if not isinstance(config, LensedSourceMaskConfig):
            raise TypeError("config must be LensedSourceMaskConfig")
        if not config.enabled:
            raise ValueError("Cannot build a synthetic mask bundle when enabled=false")
        ref = reference.validated()
        source = ref.source_only_image.detach().clamp_min(0.0)
        valid = ref.valid_pixel_mask.bool()
        batch_size, _, height, width = source.shape
        detection = source.amax(dim=1, keepdim=True)
        minimum_radius_pixels = self._resolve_radius_pixels(
            name="synthetic_lensed_source_masks.minimum_radius",
            pixels=config.minimum_radius_pixels,
            arcsec=config.minimum_radius_arcsec,
            pixel_scale_arcsec=pixel_scale_arcsec,
        )
        ring_minimum_radius_pixels = self._resolve_radius_pixels(
            name="synthetic_lensed_source_masks.ring_minimum_radius",
            pixels=config.ring_minimum_radius_pixels,
            arcsec=config.ring_minimum_radius_arcsec,
            pixel_scale_arcsec=pixel_scale_arcsec,
        )

        yy, xx = torch.meshgrid(
            torch.arange(height, dtype=source.dtype, device=source.device),
            torch.arange(width, dtype=source.dtype, device=source.device),
            indexing="ij",
        )
        center = ref.host_center_yx
        radius = torch.sqrt(
            (yy.view(1, 1, height, width) - center[:, 0].view(batch_size, 1, 1, 1)) ** 2
            + (xx.view(1, 1, height, width) - center[:, 1].view(batch_size, 1, 1, 1)) ** 2
        )

        valid_detection = torch.where(valid, detection, torch.full_like(detection, float("-inf")))
        peaks = valid_detection.flatten(1).amax(dim=1)
        if torch.any(~torch.isfinite(peaks)) or torch.any(peaks <= 0):
            bad = [ref.sample_ids[index] for index in torch.nonzero((~torch.isfinite(peaks)) | (peaks <= 0), as_tuple=False).flatten().tolist()]
            raise ValueError("Synthetic source-only image has no positive valid flux for samples %s" % bad)
        thresholds = config.relative_threshold * peaks
        threshold_candidates = (
            (detection >= thresholds.view(batch_size, 1, 1, 1))
            & (radius >= float(minimum_radius_pixels))
        )
        selected_invalid_counts = (threshold_candidates & (~valid)).flatten(1).sum(dim=1)
        selected = threshold_candidates & valid
        # ``minimum_radius_pixels`` is a hard central exclusion, not merely a
        # thresholding seed constraint.  Re-apply it after dilation so the
        # synthetic arc target cannot grow back into the protected host core.
        selected = (
            self._dilate(selected, config.dilation_pixels)
            & valid
            & (radius >= float(minimum_radius_pixels))
        )
        selected_counts = selected.flatten(1).sum(dim=1)
        insufficient = selected_counts < int(config.minimum_selected_pixels)
        if torch.any(insufficient):
            details = [
                "%s:%d" % (ref.sample_ids[index], int(selected_counts[index].item()))
                for index in torch.nonzero(insufficient, as_tuple=False).flatten().tolist()
            ]
            raise ValueError(
                "Insufficient synthetic arc pixels (minimum=%d): %s"
                % (config.minimum_selected_pixels, ", ".join(details))
            )

        ring_inner = torch.empty(batch_size, dtype=source.dtype, device=source.device)
        ring_outer = torch.empty(batch_size, dtype=source.dtype, device=source.device)
        arc_ring = torch.zeros_like(selected)
        baseline_support = torch.zeros_like(selected)
        buffered_arc = self._dilate(selected, config.baseline_arc_buffer_pixels)
        item_metadata = []
        for index in range(batch_size):
            source_radii = radius[index, 0][selected[index, 0]]
            inner = torch.quantile(source_radii, config.ring_inner_percentile / 100.0)
            outer = torch.quantile(source_radii, config.ring_outer_percentile / 100.0)
            inner = torch.maximum(
                inner - float(config.ring_margin_pixels),
                torch.tensor(ring_minimum_radius_pixels, dtype=source.dtype, device=source.device),
            )
            outer = outer + float(config.ring_margin_pixels)
            if not bool(torch.isfinite(inner)) or not bool(torch.isfinite(outer)) or not bool(outer > inner):
                raise ValueError(
                    "Invalid synthetic arc-ring radii for sample %s: inner=%r outer=%r"
                    % (ref.sample_ids[index], float(inner.item()), float(outer.item()))
                )
            ring_inner[index] = inner
            ring_outer[index] = outer
            arc_ring[index, 0] = valid[index, 0] & (radius[index, 0] >= inner) & (radius[index, 0] <= outer)
            # ``minimum_radius_pixels`` protects the regularization target only.
            # Baseline support is an empirical reference region, not a loss
            # target, so clean central pixels are valid radial anchors.  Keeping
            # the same central cut on the baseline can erase the leading radial
            # support whenever a lensed arc fills the first allowed annulus,
            # which in turn makes otherwise valid target bins impossible to
            # interpolate.  The buffered target remains excluded, preserving
            # strict target/baseline disjointness.
            baseline_support[index, 0] = (
                valid[index, 0]
                & (~buffered_arc[index, 0])
            )
            overlap = selected[index] & baseline_support[index]
            if bool(overlap.any()):
                raise RuntimeError("Synthetic arc and baseline support overlap for sample %s" % ref.sample_ids[index])
            item_metadata.append(
                {
                    "sample_id": ref.sample_ids[index],
                    "threshold": float(thresholds[index].item()),
                    "valid_peak": float(peaks[index].item()),
                    "arc_pixel_count": int(selected[index].sum().item()),
                    "ring_pixel_count": int(arc_ring[index].sum().item()),
                    "baseline_pixel_count": int(baseline_support[index].sum().item()),
                    "selected_invalid_pixel_count": int(selected_invalid_counts[index].item()),
                    "host_center_yx": [
                        float(center[index, 0].item()),
                        float(center[index, 1].item()),
                    ],
                    "host_einstein_radius_pixels": (
                        None
                        if ref.host_einstein_radius_pixels is None
                        else float(ref.host_einstein_radius_pixels[index].item())
                    ),
                    "ring_inner_pixels": float(inner.item()),
                    "ring_outer_pixels": float(outer.item()),
                    "target_baseline_overlap_count": int(overlap.sum().item()),
                    "arc_invalid_pixel_count": int((selected[index] & (~valid[index])).sum().item()),
                    "ring_invalid_pixel_count": int((arc_ring[index] & (~valid[index])).sum().item()),
                    "baseline_invalid_pixel_count": int((baseline_support[index] & (~valid[index])).sum().item()),
                    "arc_mask_sha256": _mask_sha256(selected[index : index + 1]),
                    "ring_mask_sha256": _mask_sha256(arc_ring[index : index + 1]),
                    "baseline_mask_sha256": _mask_sha256(baseline_support[index : index + 1]),
                    "mask_bundle_sha256": hashlib.sha256(
                        (
                            _mask_sha256(selected[index : index + 1])
                            + _mask_sha256(arc_ring[index : index + 1])
                            + _mask_sha256(baseline_support[index : index + 1])
                        ).encode("ascii")
                    ).hexdigest(),
                    "source_only_sha256": _tensor_sha256(source[index : index + 1]),
                }
            )

        metadata = {
            "schema_version": _BUNDLE_SCHEMA_VERSION,
            "config": config.to_dict(),
            "resolved_geometry": {
                "pixel_scale_arcsec": (
                    None if pixel_scale_arcsec is None else float(pixel_scale_arcsec)
                ),
                "minimum_radius_pixels": float(minimum_radius_pixels),
                "ring_minimum_radius_pixels": float(ring_minimum_radius_pixels),
            },
            "items": item_metadata,
        }
        bundle = LensedSourceMaskBundle(
            arc_pixels=selected.bool().contiguous(),
            arc_ring=arc_ring.bool().contiguous(),
            baseline_support=baseline_support.bool().contiguous(),
            center_yx=center.clone().contiguous(),
            ring_inner_pixels=ring_inner.contiguous(),
            ring_outer_pixels=ring_outer.contiguous(),
            valid_pixel_mask=valid.clone().contiguous(),
            source_only_image=source.clone().contiguous(),
            host_einstein_radius_pixels=None
            if ref.host_einstein_radius_pixels is None
            else ref.host_einstein_radius_pixels.clone().contiguous(),
            sample_ids=ref.sample_ids,
            metadata=metadata,
            host_lens_light_image=None
            if ref.host_lens_light_image is None
            else ref.host_lens_light_image.clone().contiguous(),
        )
        validate_lensed_source_mask_bundle(bundle)
        return bundle


def validate_lensed_source_mask_bundle(bundle: LensedSourceMaskBundle) -> None:
    mask_tensors = {
        "arc_pixels": bundle.arc_pixels,
        "arc_ring": bundle.arc_ring,
        "baseline_support": bundle.baseline_support,
        "valid_pixel_mask": bundle.valid_pixel_mask,
    }
    reference_shape = tuple(bundle.arc_pixels.shape)
    if len(reference_shape) != 4 or reference_shape[1] != 1:
        raise ValueError("Mask bundle arc_pixels must have shape [B,1,H,W], got %s" % (reference_shape,))
    for name, value in mask_tensors.items():
        if tuple(value.shape) != reference_shape:
            raise ValueError("Mask bundle %s shape %s does not match %s" % (name, tuple(value.shape), reference_shape))
    source_shape = tuple(bundle.source_only_image.shape)
    if len(source_shape) != 4 or source_shape[0] != reference_shape[0] or source_shape[-2:] != reference_shape[-2:]:
        raise ValueError(
            "Mask bundle source_only_image must have shape [B,C,H,W] matching mask B/H/W; "
            "got %s for masks %s" % (source_shape, reference_shape)
        )
    if bundle.arc_pixels.dtype != torch.bool or bundle.arc_ring.dtype != torch.bool:
        raise ValueError("arc_pixels and arc_ring must be boolean")
    if bundle.baseline_support.dtype != torch.bool or bundle.valid_pixel_mask.dtype != torch.bool:
        raise ValueError("baseline_support and valid_pixel_mask must be boolean")
    batch_size = reference_shape[0]
    if tuple(bundle.center_yx.shape) != (batch_size, 2):
        raise ValueError("center_yx must have shape [B,2]")
    if tuple(bundle.ring_inner_pixels.shape) != (batch_size,) or tuple(bundle.ring_outer_pixels.shape) != (batch_size,):
        raise ValueError("ring radii must have shape [B]")
    if len(bundle.sample_ids) != batch_size or len(set(bundle.sample_ids)) != batch_size:
        raise ValueError("sample_ids must be unique and match B")
    if bool((bundle.arc_pixels & (~bundle.valid_pixel_mask)).any()):
        raise ValueError("arc_pixels selects invalid pixels")
    if bool((bundle.arc_ring & (~bundle.valid_pixel_mask)).any()):
        raise ValueError("arc_ring selects invalid pixels")
    if bool((bundle.baseline_support & (~bundle.valid_pixel_mask)).any()):
        raise ValueError("baseline_support selects invalid pixels")
    if bool((bundle.arc_pixels & bundle.baseline_support).any()):
        raise ValueError("arc_pixels and baseline_support must be disjoint")
    if bool(torch.any(bundle.ring_outer_pixels <= bundle.ring_inner_pixels)):
        raise ValueError("ring_outer_pixels must exceed ring_inner_pixels")
    if bundle.host_einstein_radius_pixels is not None and tuple(bundle.host_einstein_radius_pixels.shape) != (batch_size,):
        raise ValueError("host_einstein_radius_pixels must have shape [B]")
    if bundle.host_lens_light_image is not None and tuple(bundle.host_lens_light_image.shape) != source_shape:
        raise ValueError("host_lens_light_image must match source_only_image shape")


def save_lensed_source_mask_bundle(output_dir: Any, bundle: LensedSourceMaskBundle) -> Dict[str, Any]:
    validate_lensed_source_mask_bundle(bundle)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload_path = output / "bundle.pt"
    torch.save(bundle.state_dict(), payload_path)
    digest = hashlib.sha256(payload_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": _BUNDLE_SCHEMA_VERSION,
        "payload": payload_path.name,
        "payload_sha256": digest,
        "batch_size": bundle.batch_size,
        "sample_ids": list(bundle.sample_ids),
        "config": dict(bundle.metadata.get("config", {})),
        "items": list(bundle.metadata.get("items", [])),
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_lensed_source_mask_bundle(output_dir: Any, *, map_location="cpu") -> LensedSourceMaskBundle:
    output = Path(output_dir)
    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Synthetic mask manifest not found: %s" % manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest.get("schema_version", -1)) != _BUNDLE_SCHEMA_VERSION:
        raise ValueError("Unsupported synthetic mask manifest schema version")
    payload_path = output / str(manifest.get("payload", "bundle.pt"))
    if not payload_path.is_file():
        raise FileNotFoundError("Synthetic mask payload not found: %s" % payload_path)
    digest = hashlib.sha256(payload_path.read_bytes()).hexdigest()
    if digest != manifest.get("payload_sha256"):
        raise ValueError("Synthetic mask payload checksum mismatch")
    state = torch.load(payload_path, map_location=map_location)
    bundle = LensedSourceMaskBundle.from_state_dict(state)
    if bundle.batch_size != int(manifest.get("batch_size", -1)):
        raise ValueError("Synthetic mask manifest batch size mismatch")
    if list(bundle.sample_ids) != list(manifest.get("sample_ids", [])):
        raise ValueError("Synthetic mask manifest sample identity mismatch")
    return bundle
