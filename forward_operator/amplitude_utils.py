"""Shared amplitude/measurement-scale helpers.

These helpers are intentionally independent of amplitude fitting modes so the
same measurement-peak convention can be reused by amp initialization and prior
label conditioning without coupling those systems together.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch


def _as_float_or_none(value):
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if s in {"", "none", "null"}:
            return None
    return float(value)


def _center_from_mode(y: torch.Tensor, mode: str, center_x=None, center_y=None) -> Tuple[torch.Tensor, torch.Tensor]:
    mode = str(mode or "image_center").strip().lower()
    h, w = int(y.shape[-2]), int(y.shape[-1])
    if mode == "image_center":
        cy = y.new_tensor((h - 1) / 2.0)
        cx = y.new_tensor((w - 1) / 2.0)
        return cy, cx
    if mode == "manual":
        if center_x is None or center_y is None:
            raise ValueError("measurement peak center_mode='manual' requires center_x and center_y.")
        return y.new_tensor(float(center_y)), y.new_tensor(float(center_x))
    raise ValueError(
        f"Unsupported measurement peak center_mode={mode!r}; use 'image_center' or 'manual'."
    )


def _center_circle_mask(
    y: torch.Tensor,
    *,
    radius_pixels: Optional[float],
    radius_arcsec: Optional[float],
    image_fov: Optional[float],
    center_mode: str,
    center_x=None,
    center_y=None,
) -> torch.Tensor:
    radius_pixels = _as_float_or_none(radius_pixels)
    radius_arcsec = _as_float_or_none(radius_arcsec)
    if radius_pixels is not None and radius_arcsec is not None:
        raise ValueError("Specify only one of measurement_peak_radius_pixels or measurement_peak_radius_arcsec.")
    if radius_pixels is None and radius_arcsec is None:
        raise ValueError("center_circle measurement peak mode requires radius_pixels or radius_arcsec.")
    h, w = int(y.shape[-2]), int(y.shape[-1])
    if radius_pixels is None:
        if image_fov is None:
            raise ValueError("measurement_peak_radius_arcsec requires image_fov.")
        pixscale = float(image_fov) / float(max(h - 1, 1))
        radius_pixels = radius_arcsec / pixscale
    cy, cx = _center_from_mode(y, center_mode, center_x=center_x, center_y=center_y)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=y.device, dtype=y.dtype),
        torch.arange(w, device=y.device, dtype=y.dtype),
        indexing="ij",
    )
    rr2 = (xx - cx.to(dtype=y.dtype)) ** 2 + (yy - cy.to(dtype=y.dtype)) ** 2
    mask2d = rr2 <= float(radius_pixels) ** 2
    while mask2d.ndim < y.ndim:
        mask2d = mask2d.unsqueeze(0)
    return mask2d.to(device=y.device, dtype=torch.bool)


def measurement_peak_mask(
    y: torch.Tensor,
    *,
    mode: str = "full_frame",
    center_mode: str = "image_center",
    center_x=None,
    center_y=None,
    radius_pixels=None,
    radius_arcsec=None,
    image_fov=None,
) -> torch.Tensor:
    """Return the boolean spatial selection used by :func:`measurement_peak`."""
    if y.ndim == 2:
        yv = y[None, None]
    elif y.ndim == 3:
        yv = y[:, None]
    elif y.ndim == 4:
        yv = y
    else:
        raise ValueError(f"Unsupported measurement tensor shape {tuple(y.shape)} for peak-mask estimation.")
    mode = str(mode or "full_frame").strip().lower()
    if mode == "full_frame":
        return torch.ones_like(yv, dtype=torch.bool)
    if mode == "center_circle":
        return _center_circle_mask(
            yv,
            radius_pixels=radius_pixels,
            radius_arcsec=radius_arcsec,
            image_fov=image_fov,
            center_mode=center_mode,
            center_x=center_x,
            center_y=center_y,
        )
    raise ValueError(f"Unsupported measurement_peak mode={mode!r}; use 'full_frame' or 'center_circle'.")


def measurement_peak_with_location(
    y: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    mode: str = "full_frame",
    center_mode: str = "image_center",
    center_x=None,
    center_y=None,
    radius_pixels=None,
    radius_arcsec=None,
    image_fov=None,
    positive_only: bool = True,
    floor: float = 0.0,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Return one single-band measurement peak and its native pixel location."""
    if y.ndim == 2:
        yv = y[None, None]
    elif y.ndim == 3:
        yv = y[:, None]
    elif y.ndim == 4:
        yv = y
    else:
        raise ValueError(f"Unsupported measurement tensor shape {tuple(y.shape)} for peak estimation.")
    if tuple(yv.shape[:2]) != (1, 1):
        raise ValueError(
            "measurement_peak_with_location requires one representative single-band image; "
            f"got shape {tuple(yv.shape)}"
        )
    selection = measurement_peak_mask(
        yv,
        mode=mode,
        center_mode=center_mode,
        center_x=center_x,
        center_y=center_y,
        radius_pixels=radius_pixels,
        radius_arcsec=radius_arcsec,
        image_fov=image_fov,
    )
    if valid_mask is not None:
        valid = torch.as_tensor(valid_mask, device=yv.device, dtype=torch.bool)
        while valid.ndim < yv.ndim:
            valid = valid.unsqueeze(0)
        selection = selection & valid.expand_as(yv)
    selection = selection & torch.isfinite(yv)
    if not bool(selection.any()):
        raise ValueError("No valid pixels remain for measurement-peak selection.")
    values = yv.clamp_min(0) if positive_only else yv
    neg_inf = torch.full_like(values, -torch.inf)
    selected = torch.where(selection, values, neg_inf)
    flat_index = int(torch.argmax(selected.reshape(-1)).item())
    _, _, h, w = yv.shape
    pixel_index = flat_index % (h * w)
    center_yx = (pixel_index // w, pixel_index % w)
    peak = selected[0, 0, center_yx[0], center_yx[1]].clamp_min(float(floor))
    return peak.reshape(1, 1, 1, 1), center_yx


def measurement_peak(
    y: torch.Tensor,
    *,
    mode: str = "full_frame",
    center_mode: str = "image_center",
    center_x=None,
    center_y=None,
    radius_pixels=None,
    radius_arcsec=None,
    image_fov=None,
    positive_only: bool = True,
    floor: float = 0.0,
    keepdim: bool = True,
) -> torch.Tensor:
    """Return a per-sample, per-channel measurement peak.

    Parameters
    ----------
    y:
        Measurement tensor with shape [B,C,H,W], [B,H,W], or [H,W].  The output
        uses the same normalized units as ``y``.
    mode:
        ``full_frame`` or ``center_circle``.
    keepdim:
        If true, returns [B,C,1,1] for image-like inputs.  Otherwise returns
        [B,C].
    """
    if y is None:
        raise ValueError("measurement_peak requires a measurement tensor.")
    if y.ndim == 2:
        yv = y[None, None]
    elif y.ndim == 3:
        yv = y[:, None]
    elif y.ndim == 4:
        yv = y
    else:
        raise ValueError(f"Unsupported measurement tensor shape {tuple(y.shape)} for peak estimation.")
    vals = yv.clamp_min(0) if positive_only else yv
    mask = measurement_peak_mask(
        vals,
        mode=mode,
        center_mode=center_mode,
        center_x=center_x,
        center_y=center_y,
        radius_pixels=radius_pixels,
        radius_arcsec=radius_arcsec,
        image_fov=image_fov,
    )
    fill = torch.full_like(vals, float(floor))
    selected = torch.where(mask, vals, fill)
    peak = selected.flatten(2).amax(dim=2)
    if floor is not None:
        peak = peak.clamp_min(float(floor))
    if keepdim:
        peak = peak[..., None, None]
    return peak
