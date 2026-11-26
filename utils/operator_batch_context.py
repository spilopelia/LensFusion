"""Temporary slicing of operator-owned batch context.

Scientific operators attach measurement validity/noise and optional gradient masks at
logical-batch scope.  Stage micro-batching and single-sample diagnostics must slice
those tensors together with the measurement batch; otherwise a B=1/B=microbatch
reference can be paired with a B=full-context mask.

This helper changes execution context only.  It does not alter scientific mask
semantics and restores the exact original operator attributes on exit.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Mapping

import numpy as np
import torch


_BATCH_CONTEXT_ATTRS = (
    "sigma",
    "noise_err",
    "valid_pixel_mask",
    "detector_valid_pixel_mask",
    "detector_noise_err",
    "model_variance_exposure_time",
    "model_variance_noise_correlation_factor",
    "model_variance_fixed_variance",
    "gradient_mask",
    "source_gradient_mask",
    "convergence_gradient_mask",
    "lens_light_gradient_mask",
    "_resolved_observation_center_yx",
    "_gt_kappa_center_yx",
    "_gt_lens_light_center_yx",
    "_reviewed_light_exclusion_mask",
    "_lens_light_regularizer_mge_profile",
)


def _shape0(value: Any):
    if value is None:
        return None
    shape = getattr(value, "shape", None)
    if shape is None or len(shape) == 0:
        return None
    try:
        return int(shape[0])
    except (TypeError, ValueError):
        return None


def _slice_if_full_batch(value: Any, *, start: int, end: int, full_batch_size: int):
    """Slice only values whose leading dimension unambiguously owns the full batch."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        changed = False
        sliced_items = {}
        for key, item in value.items():
            sliced = _slice_if_full_batch(
                item,
                start=start,
                end=end,
                full_batch_size=full_batch_size,
            )
            sliced_items[key] = sliced
            changed = changed or sliced is not item
        if not changed:
            return value
        try:
            return type(value)(sliced_items)
        except TypeError:
            return sliced_items
    if isinstance(value, tuple) and len(value) == 2:
        leading = tuple(_shape0(item) for item in value)
        if leading == (int(full_batch_size), int(full_batch_size)):
            return tuple(
                _slice_if_full_batch(
                    item,
                    start=start,
                    end=end,
                    full_batch_size=full_batch_size,
                )
                for item in value
            )
        return value
    leading = _shape0(value)
    if leading != int(full_batch_size):
        return value
    if torch.is_tensor(value) or isinstance(value, np.ndarray):
        return value[int(start):int(end)]
    try:
        return value[int(start):int(end)]
    except Exception:
        return value


def _clear_operator_batch_caches(operator) -> None:
    # Diagnostic sigma caches are keyed partly by reference shape/tensor identity.
    # Clear them whenever batch-owned measurement context changes.
    if hasattr(operator, "_diagnostic_sigma_static_cache_key"):
        operator._diagnostic_sigma_static_cache_key = None
    if hasattr(operator, "_diagnostic_sigma_static_cache"):
        operator._diagnostic_sigma_static_cache = None


@contextmanager
def temporary_operator_batch_context(
    operator,
    *,
    start: int,
    end: int,
    full_batch_size: int,
):
    """Temporarily slice operator-owned batch context to ``[start:end]``.

    Only attributes whose leading dimension equals ``full_batch_size`` are sliced;
    scalar/channel/static masks are left unchanged.  Original objects are restored
    exactly on exit, including after exceptions.
    """
    start = int(start)
    end = int(end)
    full_batch_size = int(full_batch_size)
    if full_batch_size < 1:
        raise ValueError("full_batch_size must be positive")
    if start < 0 or end <= start or end > full_batch_size:
        raise ValueError(
            "invalid operator batch slice: "
            f"start={start}, end={end}, full_batch_size={full_batch_size}"
        )

    originals: Dict[str, Any] = {}
    changed = False
    for name in _BATCH_CONTEXT_ATTRS:
        if not hasattr(operator, name):
            continue
        original = getattr(operator, name)
        sliced = _slice_if_full_batch(
            original,
            start=start,
            end=end,
            full_batch_size=full_batch_size,
        )
        if sliced is original:
            continue
        originals[name] = original
        setattr(operator, name, sliced)
        changed = True

    if changed:
        _clear_operator_batch_caches(operator)
    try:
        yield operator
    finally:
        for name, original in originals.items():
            setattr(operator, name, original)
        if changed:
            _clear_operator_batch_caches(operator)
