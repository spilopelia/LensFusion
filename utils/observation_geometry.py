"""Observation-derived operator geometry policy.

This module owns the small policy bridge between a resolved native observation
crop and the latent lens-plane geometry.  It deliberately contains no Hydra or
sampler imports so the scientific geometry contract can be unit-tested in
isolation.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def observation_geometry_mode(args: Any) -> str:
    cfg = getattr(args, "observation_geometry", None)
    mode = str(_cfg_get(cfg, "mode", "configured") or "configured").strip().lower()
    if mode not in {"configured", "match_resolved_measurement"}:
        raise ValueError(
            "observation_geometry.mode must be 'configured' or "
            f"'match_resolved_measurement', got {mode!r}"
        )
    return mode


def apply_resolved_observation_geometry(args: Any, dataset: Any) -> None:
    """Make image/kappa/lens-light planes share the resolved native crop FoV.

    The source-plane FoV/pixelization is intentionally untouched.  The policy
    operates only for real observation datasets after their native crop has
    been resolved.
    """

    if observation_geometry_mode(args) != "match_resolved_measurement":
        return
    if not bool(getattr(dataset, "is_observation_dataset", False)):
        raise ValueError(
            "observation_geometry.mode='match_resolved_measurement' is valid only for observation datasets"
        )
    context = getattr(dataset, "observation_spatial_context", None)
    if context is None:
        raise ValueError(
            "match_resolved_measurement requires data.pixel_scale_arcsec and a resolved observation spatial context"
        )
    if int(context.crop_height) != int(context.crop_width):
        raise ValueError(
            "match_resolved_measurement requires a square observation crop, got "
            f"{(context.crop_height, context.crop_width)}"
        )
    if not np.isclose(
        context.crop_fov_y_arcsec,
        context.crop_fov_x_arcsec,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise ValueError("match_resolved_measurement requires equal x/y crop FoV")

    resolved_fov = float(context.crop_fov_x_arcsec)
    resolved_pixels = int(context.crop_width)
    args.task.operator.pixels = resolved_pixels
    args.task.operator.image_fov = resolved_fov
    args.task.operator.kappa_fov = resolved_fov
    args.task.operator.lens_light_fov = resolved_fov


def resolved_observation_geometry_payload(args: Any, dataset: Any, operator: Any) -> dict[str, Any]:
    context = getattr(dataset, "observation_spatial_context", None)
    return {
        "schema": "resolved-observation-geometry-v1",
        "policy_mode": observation_geometry_mode(args),
        "image_pixels": int(operator.pixels),
        "image_fov_arcsec": float(operator.image_fov),
        "kappa_pixels": int(operator.kappa_pixels),
        "kappa_fov_arcsec": float(operator.kappa_fov),
        "lens_light_pixels": int(operator.lens_light_pixels),
        "lens_light_fov_arcsec": float(operator.lens_light_fov),
        "source_pixels": int(operator.src_pixels),
        "source_fov_arcsec": float(operator.source_fov),
        "spatial_crop": None if context is None else context.to_dict(),
    }
