"""Arc-mask measurement reference for source-amplitude inference bounds."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import torch


@dataclass(frozen=True)
class SourceAmplitudeReferenceResult:
    reference: float
    lower: float
    upper: float
    arc_intensity: float
    intensity_percentile: float
    assumed_source_fraction: float
    selected_pixel_count: int
    support_min: float
    support_max: float


def resolve_arc_intensity_source_amplitude_reference(
    *,
    measurement_2d,
    arc_mask_2d,
    valid_mask_2d,
    intensity_percentile: float,
    assumed_source_fraction: float,
    lower_factor: float,
    upper_factor: float,
    support_min: float,
    support_max: float,
) -> SourceAmplitudeReferenceResult:
    """Resolve a narrow source-amplitude interval from arc-region brightness.

    Only inference-visible information is consumed: the observed measurement,
    the maintained arc mask, and detector validity.  No lens-light model, GT
    source image, or GT amplitude is used.

    ``reference = assumed_source_fraction * P_q(measurement | arc)``.  The
    requested multiplicative interval ``[lower_factor, upper_factor]`` is then
    shifted as a whole into the global numerical support while preserving its
    width ratio exactly.  This keeps ``init.mode=lower_bound`` conservative and
    prevents independent clipping from making the interval arbitrarily wide or
    narrow near the support edges.
    """
    image = torch.as_tensor(measurement_2d, dtype=torch.float64)
    arc = torch.as_tensor(arc_mask_2d, dtype=torch.bool)
    valid = torch.as_tensor(valid_mask_2d, dtype=torch.bool)
    if image.ndim != 2 or arc.shape != image.shape or valid.shape != image.shape:
        raise ValueError("measurement, arc mask, and valid mask must share one 2D shape")

    q = float(intensity_percentile)
    source_fraction = float(assumed_source_fraction)
    lower_factor = float(lower_factor)
    upper_factor = float(upper_factor)
    support_min = float(support_min)
    support_max = float(support_max)
    if not math.isfinite(q) or not (0.0 < q < 1.0):
        raise ValueError("intensity_percentile must lie in (0,1)")
    if not math.isfinite(source_fraction) or source_fraction <= 0.0:
        raise ValueError("assumed_source_fraction must be finite and > 0")
    if not (
        math.isfinite(lower_factor)
        and math.isfinite(upper_factor)
        and 0.0 < lower_factor < upper_factor
    ):
        raise ValueError("source amplitude factors must satisfy 0 < lower_factor < upper_factor")
    if not (
        math.isfinite(support_min)
        and math.isfinite(support_max)
        and 0.0 < support_min < support_max
    ):
        raise ValueError("source amplitude support must satisfy 0 < support_min < support_max")

    width_ratio = upper_factor / lower_factor
    if support_min * width_ratio > support_max + 1.0e-12:
        raise ValueError(
            "source amplitude support is narrower than the requested bound-width ratio"
        )

    candidate = arc & valid & torch.isfinite(image) & (image > 0.0)
    values = image[candidate]
    if int(values.numel()) < 1:
        raise RuntimeError("arc_intensity_relative source bounds have no positive valid arc pixels")
    arc_intensity = float(torch.quantile(values, q))
    reference = source_fraction * arc_intensity
    if not math.isfinite(reference) or reference <= 0.0:
        raise RuntimeError("arc-intensity source amplitude reference is not finite and positive")

    desired_lower = lower_factor * reference
    lower_cap = support_max / width_ratio
    lower = min(max(desired_lower, support_min), lower_cap)
    upper = width_ratio * lower
    # Guard only roundoff; the interval is analytically support-contained.
    upper = min(upper, support_max)
    if not (support_min - 1.0e-12 <= lower < upper <= support_max + 1.0e-12):
        raise RuntimeError("arc-intensity source-amplitude interval resolved outside support")

    return SourceAmplitudeReferenceResult(
        reference=float(reference),
        lower=float(lower),
        upper=float(upper),
        arc_intensity=float(arc_intensity),
        intensity_percentile=q,
        assumed_source_fraction=source_fraction,
        selected_pixel_count=int(values.numel()),
        support_min=support_min,
        support_max=support_max,
    )
