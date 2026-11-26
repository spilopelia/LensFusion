"""Shared foreground-light fitting support for MGE consumers.

The mask composes detector validity with exclusions that are scientific inputs
shared by the regularizer and scalar-amplitude MGE phases. An explicit protected
core may admit marked arcs; detector and reviewed exclusions remain absolute.
Radial aperture limits remain phase-owned and are applied by callers after this common mask.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

ADMISSION_MODES = {"off", "on", "auto_empty", "auto_insufficient", "auto_center_occluded", "auto_core_support"}


def validate_core_admission_mode(mode: str) -> str:
    mode = str(mode).strip().lower()
    if mode not in ADMISSION_MODES:
        raise ValueError(f"core admission mode must be one of {sorted(ADMISSION_MODES)}, got {mode!r}")
    return mode


def select_foreground_light_fit_mask(
    valid_mask: Any, *, aperture_mask: Any, arc_exclusion_mask: Any = None,
    reviewed_light_exclusion_mask: Any = None, protected_core_mask: Any = None,
    admission_mode: str = "off", minimum_support: int = 1,
    protected_core_center_yx: Any = None, core_min_unmasked_fraction: float = 0.5,
):
    """Select support for ONE sample, before optimization, with an explicit policy.

    ``valid_mask`` must already include finite measurement/noise checks. Aperture,
    validity and reviewed exclusions cannot be restored by core admission.
    """
    mode = validate_core_admission_mode(admission_mode)
    minimum = int(minimum_support)
    if minimum < 1:
        raise ValueError("minimum_support must be positive")
    if tuple(aperture_mask.shape) != tuple(valid_mask.shape):
        raise ValueError("foreground fitting aperture and validity must share one shape")
    strict = build_foreground_light_fit_mask(
        valid_mask, arc_exclusion_mask=arc_exclusion_mask,
        reviewed_light_exclusion_mask=reviewed_light_exclusion_mask,
    ) & aperture_mask
    count = int(strict.sum())
    if not np.isfinite(core_min_unmasked_fraction) or not 0 < core_min_unmasked_fraction <= 1:
        raise ValueError("core_min_unmasked_fraction must be finite and in (0,1]")
    core_eligible = None
    core_unmasked_fraction = None
    core_under_supported = False
    if mode == "auto_core_support":
        if protected_core_mask is None:
            raise ValueError("auto_core_support requires a protected core mask")
        core_eligible = np.asarray(valid_mask, bool) & np.asarray(aperture_mask, bool) & np.asarray(protected_core_mask, bool)
        if reviewed_light_exclusion_mask is not None:
            core_eligible &= ~np.asarray(reviewed_light_exclusion_mask, bool)
        eligible_count = int(core_eligible.sum())
        if not eligible_count:
            raise ValueError("no eligible foreground-core pixels for support assessment")
        core_unmasked_fraction = int((strict & core_eligible).sum()) / eligible_count
        core_under_supported = core_unmasked_fraction < float(core_min_unmasked_fraction)
    # Centre visibility and total support answer different questions. Peripheral
    # strict pixels cannot certify that the foreground host core is represented.
    center_occluded = False
    anchor_pixel = None
    if mode == "auto_center_occluded":
        if protected_core_center_yx is None or protected_core_mask is None:
            raise ValueError("auto_center_occluded requires protected core mask and centre")
        center = np.asarray(protected_core_center_yx, dtype=float)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("protected core centre must be finite [y,x]")
        h, w = valid_mask.shape[-2:]
        if not (0 <= center[0] <= h - 1 and 0 <= center[1] <= w - 1):
            raise ValueError("protected core centre is outside the image")
        # Nearest detector pixel, with half-integers rounded upward. MGE uses
        # the persisted seed, not a moving fitted centre, for this decision.
        cy, cx = np.floor(center + 0.5).astype(int).tolist()
        anchor_pixel = [cy, cx]
        if arc_exclusion_mask is not None:
            eligible = valid_mask & aperture_mask & protected_core_mask
            if reviewed_light_exclusion_mask is not None:
                eligible = eligible & ~reviewed_light_exclusion_mask
            center_occluded = bool((eligible & arc_exclusion_mask)[..., cy, cx].any())
    activated = mode == "on" or (mode == "auto_empty" and count == 0) or (
        mode in {"auto_insufficient", "auto_center_occluded"} and count < minimum
    ) or (mode == "auto_center_occluded" and center_occluded) or (mode == "auto_core_support" and core_under_supported)
    support = strict
    if activated:
        support = build_foreground_light_fit_mask(
            valid_mask, arc_exclusion_mask=arc_exclusion_mask,
            reviewed_light_exclusion_mask=reviewed_light_exclusion_mask,
            protected_core_mask=protected_core_mask,
        ) & aperture_mask
    final = int(support.sum())
    info = {
        "admission_mode": mode, "activated": activated,
        "trigger_reason": ("always" if mode == "on" else "core_under_supported" if core_under_supported else "center_occluded" if center_occluded
                           else "empty" if count == 0 else "insufficient")
            if activated else "strict_support_retained",
        "minimum_support": minimum, "strict_fit_pixels": count,
        "fit_pixels": final, "admitted_core_arc_pixels": final - count,
        "sufficient": final >= minimum,
    }
    if mode == "auto_core_support":
        info.update(core_strict_support_fraction=core_unmasked_fraction,
                    core_min_unmasked_fraction=float(core_min_unmasked_fraction),
                    core_eligible_pixels=int(core_eligible.sum()))
    if mode == "auto_center_occluded":
        info.update(core_center_arc_occluded=center_occluded,
                    core_center_pixel_yx=anchor_pixel)
    return support, info


def build_foreground_light_fit_mask(
    valid_mask: Any,
    *,
    arc_exclusion_mask: Any = None,
    reviewed_light_exclusion_mask: Any = None,
    protected_core_mask: Any = None,
):
    """Return ``valid & (~arc | core) & ~reviewed``; validity/review exclusions win."""

    if torch.is_tensor(valid_mask):
        valid = torch.as_tensor(valid_mask, dtype=torch.bool, device=valid_mask.device)
        arc = (
            torch.zeros_like(valid)
            if arc_exclusion_mask is None
            else torch.as_tensor(arc_exclusion_mask, dtype=torch.bool, device=valid.device)
        )
        reviewed = (
            torch.zeros_like(valid)
            if reviewed_light_exclusion_mask is None
            else torch.as_tensor(
                reviewed_light_exclusion_mask, dtype=torch.bool, device=valid.device
            )
        )
        core = torch.zeros_like(valid) if protected_core_mask is None else torch.as_tensor(
            protected_core_mask, dtype=torch.bool, device=valid.device
        )
        if tuple(core.shape) != tuple(valid.shape):
            raise ValueError("foreground-light protected core must share the valid mask shape")
        if tuple(arc.shape) != tuple(valid.shape) or tuple(reviewed.shape) != tuple(valid.shape):
            raise ValueError(
                "foreground-light valid, arc, and reviewed-exclusion masks must share one shape"
            )
        return valid & ((~arc) | core) & (~reviewed)

    valid = np.asarray(valid_mask, dtype=bool)
    arc = np.zeros_like(valid) if arc_exclusion_mask is None else np.asarray(arc_exclusion_mask, dtype=bool)
    reviewed = (
        np.zeros_like(valid)
        if reviewed_light_exclusion_mask is None
        else np.asarray(reviewed_light_exclusion_mask, dtype=bool)
    )
    core = np.zeros_like(valid) if protected_core_mask is None else np.asarray(protected_core_mask, dtype=bool)
    if core.shape != valid.shape:
        raise ValueError("foreground-light protected core must share the valid mask shape")
    if arc.shape != valid.shape or reviewed.shape != valid.shape:
        raise ValueError(
            "foreground-light valid, arc, and reviewed-exclusion masks must share one shape"
        )
    return valid & ((~arc) | core) & (~reviewed)
