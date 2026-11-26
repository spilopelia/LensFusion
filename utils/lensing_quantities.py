"""Canonical derived angular lensing quantities for pixelated maps.

This module intentionally preserves the repository's existing Einstein-radius
centre policy: unless a centre is supplied explicitly, each sample is centred
on the single brightest convergence pixel inside the maintained central
window.  Alternative centre/critical-curve definitions belong in validation
notebooks until explicitly adopted.
"""
from __future__ import annotations

import math
from typing import Optional

import torch


SCALAR_MEASUREMENT_VERSION = "flux_centroid_hlr_adjacent_er_v2"


def einstein_radius_auto_center_yx(
    kappa_bhw: torch.Tensor,
    *,
    half_width_pixels: int = 10,
) -> torch.Tensor:
    """Return the current per-sample raw-peak ER centre in ``(y,x)`` pixels."""
    if kappa_bhw.ndim != 3:
        raise ValueError(
            "kappa_bhw must have shape [B,H,W], got %s" % (tuple(kappa_bhw.shape),)
        )
    if not torch.is_floating_point(kappa_bhw):
        raise TypeError("kappa_bhw must be a floating-point tensor")
    half_width = int(half_width_pixels)
    if half_width < 0:
        raise ValueError("half_width_pixels must be non-negative")

    batch_size, height, width = kappa_bhw.shape
    device, dtype = kappa_bhw.device, kappa_bhw.dtype
    kappa = kappa_bhw.clamp_min(0)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    central_y = (height - 1) / 2.0
    central_x = (width - 1) / 2.0
    window = (
        (yy >= central_y - half_width)
        & (yy <= central_y + half_width)
        & (xx >= central_x - half_width)
        & (xx <= central_x + half_width)
    ).unsqueeze(0)
    negative_infinity = torch.finfo(dtype).min
    central_kappa = torch.where(
        window,
        kappa,
        torch.as_tensor(negative_infinity, device=device, dtype=dtype),
    )
    flat_index = central_kappa.reshape(batch_size, -1).argmax(dim=1)
    center_y = torch.div(flat_index, width, rounding_mode="floor").to(dtype)
    center_x = (flat_index % width).to(dtype)
    return torch.stack((center_y, center_x), dim=1)


def _coerce_center_yx(
    center_yx,
    *,
    batch_size: int,
    height: int,
    width: int,
    device,
    dtype,
) -> torch.Tensor:
    center = torch.as_tensor(center_yx, device=device, dtype=dtype)
    if center.ndim == 1 and int(center.numel()) == 2:
        center = center.reshape(1, 2)
    if center.ndim != 2 or int(center.shape[1]) != 2:
        raise ValueError("center_yx must have shape [2] or [B,2]")
    if int(center.shape[0]) == 1 and batch_size > 1:
        center = center.expand(batch_size, 2)
    if int(center.shape[0]) != batch_size:
        raise ValueError(
            "center_yx batch size %d does not match map batch size %d"
            % (int(center.shape[0]), batch_size)
        )
    if torch.any(~torch.isfinite(center)):
        raise ValueError("center_yx must contain only finite values")
    if (
        torch.any(center[:, 0] < 0)
        or torch.any(center[:, 0] > float(height - 1))
        or torch.any(center[:, 1] < 0)
        or torch.any(center[:, 1] > float(width - 1))
    ):
        raise ValueError(
            "center_yx must lie inside the map bounds [0,%d]x[0,%d]"
            % (height - 1, width - 1)
        )
    return center.contiguous()


def _sorted_mean_convergence_profile(
    kappa_bhw: torch.Tensor,
    *,
    pixel_scale: float,
    center_yx=None,
):
    """Return radius-sorted cumulative mean convergence for the canonical ER grid."""
    if kappa_bhw.ndim != 3:
        raise ValueError(
            "kappa_bhw must have shape [B,H,W], got %s" % (tuple(kappa_bhw.shape),)
        )
    if not torch.is_floating_point(kappa_bhw):
        raise TypeError("kappa_bhw must be a floating-point tensor")
    batch_size, height, width = kappa_bhw.shape
    device, dtype = kappa_bhw.device, kappa_bhw.dtype
    pixel_scale = float(pixel_scale)
    if not math.isfinite(pixel_scale) or pixel_scale <= 0.0:
        raise ValueError("pixel_scale must be positive and finite")
    kappa = kappa_bhw.clamp_min(0)

    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    if center_yx is None:
        center = einstein_radius_auto_center_yx(kappa)
    else:
        center = _coerce_center_yx(
            center_yx,
            batch_size=batch_size,
            height=height,
            width=width,
            device=device,
            dtype=dtype,
        )
    dy = yy.view(1, height, width) - center[:, 0].view(batch_size, 1, 1)
    dx = xx.view(1, height, width) - center[:, 1].view(batch_size, 1, 1)
    radius_arcsec = torch.sqrt(dx * dx + dy * dy) * pixel_scale

    pixels = height * width
    order = torch.argsort(radius_arcsec.reshape(batch_size, pixels), dim=1)
    radius_sorted = radius_arcsec.reshape(batch_size, pixels).gather(1, order)
    kappa_sorted = kappa.reshape(batch_size, pixels).gather(1, order)
    cumulative = torch.cumsum(kappa_sorted, dim=1)
    counts = torch.arange(1, pixels + 1, device=device, dtype=dtype).view(1, pixels)
    mean_kappa = cumulative / counts
    # A circular aperture includes all pixels at the same radius together.
    # Do not let arbitrary ordering inside a tied shell create false crossings.
    shell_end = torch.searchsorted(radius_sorted.contiguous(), radius_sorted.contiguous(), right=True) - 1
    mean_kappa = mean_kappa.gather(1, shell_end)
    return radius_sorted, mean_kappa, center


def mean_convergence_at_radius(
    kappa_bhw: torch.Tensor,
    radius_arcsec,
    *,
    pixel_scale: float,
    center_yx=None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Interpolate the canonical cumulative mean convergence at supplied radii.

    This uses the same radius-sorted cumulative profile as
    :func:`einstein_radius_hard`, so population ER normalization cannot drift
    from the repository's maintained ER estimator.
    """
    radius_sorted, mean_kappa, _ = _sorted_mean_convergence_profile(
        kappa_bhw, pixel_scale=pixel_scale, center_yx=center_yx
    )
    batch_size, pixels = radius_sorted.shape
    target = torch.as_tensor(
        radius_arcsec, device=kappa_bhw.device, dtype=kappa_bhw.dtype
    ).reshape(-1)
    if target.numel() == 1 and batch_size > 1:
        target = target.expand(batch_size)
    if target.numel() != batch_size:
        raise ValueError(
            "radius_arcsec must contain one value per convergence map; "
            f"got {target.numel()} for B={batch_size}"
        )
    if torch.any(~torch.isfinite(target)) or torch.any(target < 0.0):
        raise ValueError("radius_arcsec must contain finite non-negative values")
    max_radius = radius_sorted[:, -1]
    if torch.any(target > max_radius):
        bad = torch.nonzero(target > max_radius, as_tuple=False).reshape(-1).tolist()
        raise ValueError(
            "radius_arcsec lies outside the convergence grid for batch indices "
            f"{bad[:12]}"
        )

    hi = torch.sum(radius_sorted < target.view(batch_size, 1), dim=1).clamp(
        max=pixels - 1
    )
    lo = torch.clamp(hi - 1, min=0)

    def gather(values, indices):
        return values.gather(1, indices.view(-1, 1)).squeeze(1)

    r0 = gather(radius_sorted, lo)
    r1 = gather(radius_sorted, hi)
    m0 = gather(mean_kappa, lo)
    m1 = gather(mean_kappa, hi)
    denominator = r1 - r0
    safe_denominator = torch.where(
        denominator.abs() > float(eps), denominator, torch.ones_like(denominator)
    )
    fraction = torch.where(
        denominator.abs() > float(eps),
        (target - r0) / safe_denominator,
        torch.zeros_like(target),
    ).clamp(0.0, 1.0)
    return m0 + fraction * (m1 - m0)


def einstein_radius_hard(
    kappa_bhw: torch.Tensor,
    pixel_scale: float,
    eps: float = 1e-12,
    center_yx=None,
) -> torch.Tensor:
    """Return the mean-convergence Einstein radius in arcseconds.

    The radius is the first downward crossing of ``mean(kappa, <r) = 1``.
    Equal-radius pixels enter the aperture together. Missing,
    nonfinite or incomplete-aperture measurements return NaN. The default
    centre remains the raw central convergence peak.
    """
    radius_sorted, mean_kappa, center = _sorted_mean_convergence_profile(
        kappa_bhw, pixel_scale=pixel_scale, center_yx=center_yx
    )
    crossings = (mean_kappa[:, :-1] >= 1.0) & (mean_kappa[:, 1:] < 1.0)
    count_crossings = crossings.sum(dim=1)
    lo = crossings.to(torch.int64).argmax(dim=1)
    hi = lo + 1

    def gather(values, indices):
        return values.gather(1, indices.view(-1, 1)).squeeze(1)

    r0 = gather(radius_sorted, lo)
    r1 = gather(radius_sorted, hi)
    m0 = gather(mean_kappa, lo)
    m1 = gather(mean_kappa, hi)

    # At an ordinary crossing m0 >= 1 > m1, hence m1-m0 is negative.  Do not
    # clamp that signed denominator to +eps (the historical implementation did
    # so and collapsed the interpolation to r0).  Only protect a truly
    # degenerate zero difference.
    denominator = m1 - m0
    safe_denominator = torch.where(
        denominator.abs() > float(eps),
        denominator,
        torch.ones_like(denominator),
    )
    fraction = torch.where(
        denominator.abs() > float(eps),
        (1.0 - m0) / safe_denominator,
        torch.zeros_like(denominator),
    ).clamp(0.0, 1.0)
    radius = r0 + fraction * (r1 - r0)

    # A radius is measured only when a crossing is resolved inside a complete
    # circular aperture. Undefined/ambiguous values must not become zero or the
    # distance to a grid corner in downstream reports or inference guards.
    height, width = kappa_bhw.shape[-2:]
    edge_distance = torch.stack((
        center[:, 0] + 0.5, height - 0.5 - center[:, 0],
        center[:, 1] + 0.5, width - 0.5 - center[:, 1],
    ), dim=1).amin(dim=1) * float(pixel_scale)
    valid = (count_crossings > 0) & torch.isfinite(kappa_bhw).flatten(1).all(dim=1)
    valid = valid & (radius <= edge_distance)
    return torch.where(valid, radius, torch.full_like(radius, float("nan")))


def flux_centroid_yx(
    image_bhw: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return the positive-flux centroid of each map in ``(y,x)`` pixels."""
    if image_bhw.ndim != 3:
        raise ValueError("image_bhw must have shape [B,H,W]")
    if not torch.is_floating_point(image_bhw):
        raise TypeError("image_bhw must be a floating-point tensor")
    batch_size, height, width = image_bhw.shape
    image = image_bhw.clamp_min(0)
    yy, xx = torch.meshgrid(
        torch.arange(height, device=image.device, dtype=image.dtype),
        torch.arange(width, device=image.device, dtype=image.dtype),
        indexing="ij",
    )
    total = image.sum(dim=(-2, -1))
    safe_total = total.clamp_min(float(eps))
    y = (image * yy).sum(dim=(-2, -1)) / safe_total
    x = (image * xx).sum(dim=(-2, -1)) / safe_total
    y = torch.where(total > float(eps), y, torch.zeros_like(y))
    x = torch.where(total > float(eps), x, torch.zeros_like(x))
    # This centre is derived from non-negative weights whose support lies
    # entirely inside the map, so the exact centroid must lie in the closed
    # pixel domain.  Float32 reductions can overshoot an edge by a few ulps
    # (for example 127.00001 on a 128-pixel axis); clamp only this internally
    # derived quantity rather than weakening explicit-center validation.
    y = y.clamp(0.0, float(height - 1))
    x = x.clamp(0.0, float(width - 1))
    return torch.stack((y, x), dim=1)


def bright_core_centroid_yx(
    image_bhw: torch.Tensor,
    *,
    top_frac: float = 0.02,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return a bright-core centroid for explicit morphology diagnostics."""
    if image_bhw.ndim != 3:
        raise ValueError("image_bhw must have shape [B,H,W]")
    fraction = float(top_frac)
    if not math.isfinite(fraction) or not (0.0 < fraction <= 1.0):
        raise ValueError("top_frac must lie in (0,1]")
    batch_size, height, width = image_bhw.shape
    image = image_bhw.clamp_min(0)
    pixels = height * width
    keep = max(1, int(round(fraction * pixels)))
    flat = image.reshape(batch_size, pixels)
    threshold = torch.topk(flat, keep, dim=1, sorted=True).values[:, -1]
    mask = (flat >= threshold.unsqueeze(1)).reshape(batch_size, height, width)
    weights = image * mask.to(image.dtype)
    return flux_centroid_yx(weights, eps=eps)


def half_light_radius_about_center(
    image_bhw: torch.Tensor,
    pixel_scale: float,
    *,
    center_yx,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return finite-window circular-aperture HLR in arcsec; empty maps are NaN."""
    if image_bhw.ndim != 3:
        raise ValueError("image_bhw must have shape [B,H,W]")
    if not torch.is_floating_point(image_bhw):
        raise TypeError("image_bhw must be a floating-point tensor")
    pixel_scale = float(pixel_scale)
    if not math.isfinite(pixel_scale) or pixel_scale <= 0.0:
        raise ValueError("pixel_scale must be positive and finite")
    batch_size, height, width = image_bhw.shape
    center = _coerce_center_yx(
        center_yx,
        batch_size=batch_size,
        height=height,
        width=width,
        device=image_bhw.device,
        dtype=image_bhw.dtype,
    )
    yy, xx = torch.meshgrid(
        torch.arange(height, device=image_bhw.device, dtype=image_bhw.dtype),
        torch.arange(width, device=image_bhw.device, dtype=image_bhw.dtype),
        indexing="ij",
    )
    radius_arcsec = torch.sqrt(
        (yy.view(1, height, width) - center[:, 0].view(batch_size, 1, 1)) ** 2
        + (xx.view(1, height, width) - center[:, 1].view(batch_size, 1, 1)) ** 2
    ) * pixel_scale

    image = image_bhw.clamp_min(0)
    pixels = height * width
    order = torch.argsort(radius_arcsec.reshape(batch_size, pixels), dim=1)
    r_sorted = radius_arcsec.reshape(batch_size, pixels).gather(1, order)
    i_sorted = image.reshape(batch_size, pixels).gather(1, order)
    flux_cumulative = torch.cumsum(i_sorted * pixel_scale**2, dim=1)
    total = flux_cumulative[:, -1]
    target = 0.5 * total
    hi = torch.clamp(
        torch.sum(flux_cumulative < target.unsqueeze(1), dim=1),
        max=pixels - 1,
    )
    lo = torch.clamp(hi - 1, min=0)

    def gather(values, indices):
        return values.gather(1, indices.view(-1, 1)).squeeze(1)

    r1 = gather(r_sorted, hi)
    f1 = gather(flux_cumulative, hi)
    r0_raw = gather(r_sorted, lo)
    f0_raw = gather(flux_cumulative, lo)
    r0 = torch.where(hi > 0, r0_raw, torch.zeros_like(r0_raw))
    f0 = torch.where(hi > 0, f0_raw, torch.zeros_like(f0_raw))
    denominator = (f1 - f0).clamp_min(float(eps))
    fraction = ((target - f0) / denominator).clamp(0.0, 1.0)
    radius = r0 + fraction * (r1 - r0)
    valid = (total > float(eps)) & torch.isfinite(image_bhw).flatten(1).all(dim=1)
    return torch.where(valid, radius, torch.full_like(radius, float("nan")))


def half_light_radius(
    image_bhw: torch.Tensor,
    pixel_scale: float,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return circular-aperture R50 about the full positive-flux centroid.

    Half of the total positive flux in the finite map is enclosed. No source
    segmentation, background subtraction or Sersic extrapolation is performed.
    This definition is shared by GT, reconstructions and all reporting paths.
    """
    finite = torch.isfinite(image_bhw).flatten(1).all(dim=1)
    safe_image = torch.where(torch.isfinite(image_bhw), image_bhw, torch.zeros_like(image_bhw))
    center = flux_centroid_yx(safe_image, eps=eps)
    radius = half_light_radius_about_center(
        safe_image, pixel_scale, center_yx=center, eps=eps
    )
    return torch.where(finite, radius, torch.full_like(radius, float("nan")))
