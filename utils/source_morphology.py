"""Stable GT-free source topology metrics for production quality control."""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.ndimage import gaussian_filter, label


DEFAULT_SOURCE_COMPONENT_SMOOTHING_SIGMA_PIX = 1.0
DEFAULT_SOURCE_COMPONENT_THRESHOLD_FRACTION_OF_PEAK = 0.05


def source_component_metrics(
    source,
    *,
    smoothing_sigma_pix: float = DEFAULT_SOURCE_COMPONENT_SMOOTHING_SIGMA_PIX,
    threshold_fraction_of_peak: float = DEFAULT_SOURCE_COMPONENT_THRESHOLD_FRACTION_OF_PEAK,
) -> Dict[str, float]:
    """Measure significant connected source topology without rejecting it.

    Channels are summed after clipping negative values.  A mildly smoothed map
    defines significant pixels at a fixed fraction of the smoothed peak, while
    flux fractions are measured on the original non-negative map.

    The segmentation convention is a diagnostic convention, not a physical
    fragmentation threshold.  In particular, ``fragmented_significant_flux_fraction``
    is continuous: it is the fraction of *significant* source flux outside the
    largest connected significant component.  The largest component is selected
    by integrated flux rather than by the location of the brightest pixel.

    Existing peak-component/total-flux fields are preserved for callers that
    already consume them.
    """
    smoothing_sigma_pix = float(smoothing_sigma_pix)
    threshold_fraction_of_peak = float(threshold_fraction_of_peak)
    if not np.isfinite(smoothing_sigma_pix) or smoothing_sigma_pix < 0.0:
        raise ValueError("smoothing_sigma_pix must be finite and >= 0")
    if (
        not np.isfinite(threshold_fraction_of_peak)
        or threshold_fraction_of_peak <= 0.0
        or threshold_fraction_of_peak > 1.0
    ):
        raise ValueError("threshold_fraction_of_peak must be finite and in (0, 1]")

    arr = np.asarray(source, dtype=float)
    if arr.ndim == 3:
        arr = np.clip(arr, 0.0, None).sum(axis=0)
    elif arr.ndim == 2:
        arr = np.clip(arr, 0.0, None)
    else:
        raise ValueError(f"source must be [C,H,W] or [H,W], got {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    total_flux = float(arr.sum())
    if total_flux <= 0.0:
        return {
            "significant_connected_component_count": 0,
            "main_peak_component_flux_fraction": float("nan"),
            "detached_significant_flux_fraction": float("nan"),
            "second_largest_component_flux_fraction": float("nan"),
            "significant_flux_fraction_of_total": float("nan"),
            "largest_significant_component_fraction_of_significant_flux": float("nan"),
            "fragmented_significant_flux_fraction": float("nan"),
        }

    smooth = gaussian_filter(arr, sigma=smoothing_sigma_pix)
    peak = float(np.max(smooth))
    if not np.isfinite(peak) or peak <= 0.0:
        return {
            "significant_connected_component_count": 0,
            "main_peak_component_flux_fraction": 0.0,
            "detached_significant_flux_fraction": 0.0,
            "second_largest_component_flux_fraction": 0.0,
            "significant_flux_fraction_of_total": 0.0,
            "largest_significant_component_fraction_of_significant_flux": float("nan"),
            "fragmented_significant_flux_fraction": float("nan"),
        }

    significant = smooth >= threshold_fraction_of_peak * peak
    labels, count = label(significant, structure=np.ones((3, 3), dtype=int))
    peak_yx = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
    main_label = int(labels[peak_yx])

    component_fluxes = []
    for component_id in range(1, int(count) + 1):
        component_fluxes.append(float(arr[labels == component_id].sum()))
    main_flux = 0.0 if main_label <= 0 else float(arr[labels == main_label].sum())
    sorted_fluxes = sorted(component_fluxes, reverse=True)
    largest_flux = 0.0 if not sorted_fluxes else float(sorted_fluxes[0])
    second = 0.0 if len(sorted_fluxes) < 2 else float(sorted_fluxes[1])
    significant_flux = float(arr[significant].sum())
    detached = max(0.0, significant_flux - main_flux)

    if significant_flux > 0.0:
        largest_significant_fraction = float(np.clip(largest_flux / significant_flux, 0.0, 1.0))
        fragmented_significant_fraction = float(
            np.clip((significant_flux - largest_flux) / significant_flux, 0.0, 1.0)
        )
    else:
        largest_significant_fraction = float("nan")
        fragmented_significant_fraction = float("nan")

    return {
        "significant_connected_component_count": int(count),
        "main_peak_component_flux_fraction": main_flux / total_flux,
        "detached_significant_flux_fraction": detached / total_flux,
        "second_largest_component_flux_fraction": second / total_flux,
        "significant_flux_fraction_of_total": significant_flux / total_flux,
        "largest_significant_component_fraction_of_significant_flux": largest_significant_fraction,
        "fragmented_significant_flux_fraction": fragmented_significant_fraction,
    }


def connected_arc_metrics(image, *, center_yx, einstein_radius_pixels,
                          smoothing_sigma_pix=1.0, threshold_fraction_of_peak=0.05,
                          angular_bins=72, radial_min_er=0.5, radial_max_er=1.5):
    """Measure angular occupancy and radial concentration of the dominant component.

    This is an image-morphology selection proxy, not a physical image-multiplicity
    estimator. Angular bins count only when their flux exceeds 5% of the brightest
    bin. Flux and radial moments use original positive pixels, not smoothed flux.
    """
    arr = np.asarray(image, dtype=float)
    if arr.ndim == 3:
        arr = np.clip(arr, 0, None).sum(axis=0)
    if arr.ndim != 2 or not np.all(np.isfinite(arr)):
        raise ValueError("Connected-arc morphology requires a finite 2D/channel image")
    radius = float(einstein_radius_pixels)
    center = np.asarray(center_yx, dtype=float)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("Arc centre must contain two finite coordinates")
    out = {"arc_angular_coverage_deg": 0.0, "arc_annular_flux_fraction": 0.0,
           "arc_radial_scatter_fraction": 0.0, "arc_dominant_flux_fraction": 0.0}
    if not np.isfinite(radius) or radius <= 0:
        return out
    arr = np.clip(arr, 0, None)
    smooth = gaussian_filter(arr, sigma=float(smoothing_sigma_pix))
    if smooth.max() <= 0:
        return out
    labels, count = label(smooth >= float(threshold_fraction_of_peak) * smooth.max(),
                          structure=np.ones((3, 3), dtype=int))
    fluxes = np.bincount(labels.ravel(), weights=arr.ravel(), minlength=count + 1)
    fluxes[0] = 0
    if fluxes.sum() <= 0:
        return out
    dominant = labels == int(np.argmax(fluxes))
    flux = float(arr[dominant].sum())
    yy, xx = np.indices(arr.shape)
    rr = np.hypot(yy - center[0], xx - center[1])
    annulus = dominant & (rr >= float(radial_min_er) * radius) & (rr <= float(radial_max_er) * radius)
    angles = np.mod(np.arctan2(yy - center[0], xx - center[1]), 2 * np.pi)
    bins = np.minimum((angles[annulus] * angular_bins / (2 * np.pi)).astype(int), angular_bins - 1)
    angular_flux = np.bincount(bins, weights=arr[annulus], minlength=angular_bins)
    occupied = 0 if angular_flux.max() <= 0 else np.count_nonzero(angular_flux >= 0.05 * angular_flux.max())
    mean_r = float(np.sum(arr[dominant] * rr[dominant]) / flux)
    scatter = float(np.sqrt(np.sum(arr[dominant] * (rr[dominant] - mean_r)**2) / flux))
    return {"arc_angular_coverage_deg": float(occupied * 360 / angular_bins),
            "arc_annular_flux_fraction": float(np.clip(arr[annulus].sum() / flux, 0, 1)),
            "arc_radial_scatter_fraction": scatter / mean_r if mean_r > 0 else 1.0,
            "arc_dominant_flux_fraction": float(np.clip(flux / float(fluxes.sum()), 0, 1))}
