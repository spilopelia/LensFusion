"""Spatial-grid helpers for saved artifacts and ranked visualizations.

The strong-lensing operator uses endpoint-inclusive coordinate grids: a grid with
``pixels`` samples and field width ``fov_arcsec`` has pixel scale
``fov_arcsec / (pixels - 1)``.  The helpers in this module preserve that
convention when extracting the measurement footprint from a larger native
lens-plane latent grid.
"""

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from forward_operator.geometry import StrongLensingGeometry


@dataclass(frozen=True)
class SpatialCrop:
    """Immutable centered crop specification for a square lens-plane field."""

    field_name: str
    native_pixels: int
    native_fov_arcsec: float
    measurement_fov_arcsec: float
    start: int
    stop: int
    crop_pixels: int
    crop_fov_arcsec: float
    pixel_scale_arcsec: float

    @property
    def is_identity(self):
        return self.start == 0 and self.stop == self.native_pixels

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["is_identity"] = self.is_identity
        data["y_slice"] = [self.start, self.stop]
        data["x_slice"] = [self.start, self.stop]
        return data



@dataclass(frozen=True)
class ObservationSpatialContext:
    """Resolved native-pixel observation crop and physical sampling metadata."""

    mode: str
    original_height: int
    original_width: int
    y_start: int
    y_stop: int
    x_start: int
    x_stop: int
    crop_height: int
    crop_width: int
    pixel_scale_arcsec: float
    original_center_y: float
    original_center_x: float
    cropped_center_y: float
    cropped_center_x: float
    requested_fov_arcsec: Optional[float] = None
    min_fov_arcsec: Optional[float] = None
    max_fov_arcsec: Optional[float] = None
    margin_arcsec: Optional[float] = None
    arc_extent_x_arcsec: Optional[float] = None
    arc_extent_y_arcsec: Optional[float] = None
    arc_required_fov_arcsec: Optional[float] = None
    arc_mask_positive_pixels: Optional[int] = None
    arc_mask_path: Optional[str] = None
    floor_applied: bool = False
    cap_applied: bool = False

    @property
    def is_identity(self):
        return (
            self.y_start == 0
            and self.x_start == 0
            and self.y_stop == self.original_height
            and self.x_stop == self.original_width
        )

    @property
    def crop_fov_y_arcsec(self):
        return float(self.crop_height - 1) * self.pixel_scale_arcsec

    @property
    def crop_fov_x_arcsec(self):
        return float(self.crop_width - 1) * self.pixel_scale_arcsec

    @property
    def original_fov_y_arcsec(self):
        return float(self.original_height - 1) * self.pixel_scale_arcsec

    @property
    def original_fov_x_arcsec(self):
        return float(self.original_width - 1) * self.pixel_scale_arcsec

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.update({
            "is_identity": self.is_identity,
            "y_slice": [self.y_start, self.y_stop],
            "x_slice": [self.x_start, self.x_stop],
            "crop_fov_y_arcsec": self.crop_fov_y_arcsec,
            "crop_fov_x_arcsec": self.crop_fov_x_arcsec,
            "original_fov_y_arcsec": self.original_fov_y_arcsec,
            "original_fov_x_arcsec": self.original_fov_x_arcsec,
        })
        return data


def _plain_crop_config(spatial_crop) -> Dict[str, Any]:
    if spatial_crop is None:
        return {"mode": "none"}
    if isinstance(spatial_crop, Mapping):
        return dict(spatial_crop)
    if hasattr(spatial_crop, "items"):
        return {str(k): v for k, v in spatial_crop.items()}
    raise TypeError(
        "spatial_crop must be a mapping with mode=none|centered_fov|arc_mask_extent|pixel_bounds"
    )


def resolve_observation_spatial_context(
    *,
    shape_hw: Tuple[int, int],
    pixel_scale_arcsec: float,
    center_yx: Tuple[float, float],
    spatial_crop=None,
    arc_mask=None,
) -> ObservationSpatialContext:
    """Resolve an explicit native-pixel observation crop without interpolation."""

    h, w = map(int, shape_hw)
    if h < 2 or w < 2:
        raise ValueError(f"observation shape must be at least 2x2, got {(h, w)}")
    pixel_scale = float(pixel_scale_arcsec)
    if not math.isfinite(pixel_scale) or pixel_scale <= 0.0:
        raise ValueError(
            f"pixel_scale_arcsec must be finite and > 0, got {pixel_scale_arcsec!r}"
        )
    cy, cx = map(float, center_yx)
    if not (0.0 <= cy <= h - 1 and 0.0 <= cx <= w - 1):
        raise ValueError(
            f"observation center {(cy, cx)} lies outside image shape {(h, w)}"
        )

    cfg = _plain_crop_config(spatial_crop)
    mode = str(cfg.get("mode", "none")).strip().lower()
    requested_fov_arcsec = None
    min_fov_arcsec = None
    max_fov_arcsec = None
    margin_arcsec = None
    arc_extent_x_arcsec = None
    arc_extent_y_arcsec = None
    arc_required_fov_arcsec = None
    arc_mask_positive_pixels = None
    arc_mask_path = None
    floor_applied = False
    cap_applied = False
    if mode == "none":
        y_start, y_stop, x_start, x_stop = 0, h, 0, w
    elif mode == "centered_fov":
        allowed = {"mode", "max_fov_arcsec"}
        extra = sorted(set(cfg) - allowed)
        if extra:
            raise ValueError(f"Unsupported centered_fov spatial_crop keys: {extra}")
        max_fov = float(cfg.get("max_fov_arcsec"))
        if not math.isfinite(max_fov) or max_fov <= 0.0:
            raise ValueError("spatial_crop.max_fov_arcsec must be finite and > 0")
        cy_i = int(round(cy))
        cx_i = int(round(cx))
        if not math.isclose(cy, cy_i, abs_tol=1e-6) or not math.isclose(cx, cx_i, abs_tol=1e-6):
            raise ValueError(
                "centered_fov requires an integer-pixel observation center so the crop "
                f"is exactly centered; got center_yx={(cy, cx)}"
            )
        max_pixels = int(math.floor(max_fov / pixel_scale + 1.0 + 1e-12))
        if max_pixels % 2 == 0:
            max_pixels -= 1
        max_by_bounds = 2 * min(cy_i, h - 1 - cy_i, cx_i, w - 1 - cx_i) + 1
        crop_pixels = min(max_pixels, max_by_bounds)
        if crop_pixels < 3:
            raise ValueError(
                f"centered_fov resolves to only {crop_pixels} pixels for center {(cy_i, cx_i)}"
            )
        half = crop_pixels // 2
        y_start, y_stop = cy_i - half, cy_i + half + 1
        x_start, x_stop = cx_i - half, cx_i + half + 1
    elif mode == "arc_mask_extent":
        allowed = {
            "mode",
            "arc_mask_path",
            "min_fov_arcsec",
            "max_fov_arcsec",
            "margin_arcsec",
        }
        extra = sorted(set(cfg) - allowed)
        if extra:
            raise ValueError(f"Unsupported arc_mask_extent spatial_crop keys: {extra}")
        if arc_mask is None:
            raise ValueError(
                "spatial_crop.mode='arc_mask_extent' requires the native arc mask array"
            )
        mask = np.asarray(arc_mask)
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask[0]
        if mask.ndim != 2 or tuple(mask.shape) != (h, w):
            raise ValueError(
                "arc_mask_extent requires a native [H,W] arc mask matching the observation; "
                f"got {tuple(mask.shape)}, expected {(h, w)}"
            )
        selected = np.asarray(mask != 0, dtype=bool)
        arc_mask_positive_pixels = int(selected.sum())
        if arc_mask_positive_pixels <= 0:
            raise ValueError("arc_mask_extent requires at least one positive arc-mask pixel")

        min_fov_arcsec = float(cfg.get("min_fov_arcsec", 0.0) or 0.0)
        max_fov_raw = cfg.get("max_fov_arcsec", None)
        max_fov_arcsec = None if max_fov_raw is None else float(max_fov_raw)
        margin_arcsec = float(cfg.get("margin_arcsec", 0.0) or 0.0)
        arc_mask_path = (
            None if cfg.get("arc_mask_path", None) is None else str(cfg.get("arc_mask_path"))
        )
        for name, value, allow_zero in (
            ("min_fov_arcsec", min_fov_arcsec, False),
            ("margin_arcsec", margin_arcsec, True),
        ):
            if not math.isfinite(value) or (value < 0.0 if allow_zero else value <= 0.0):
                relation = ">= 0" if allow_zero else "> 0"
                raise ValueError(f"spatial_crop.{name} must be finite and {relation}")
        if max_fov_arcsec is not None:
            if not math.isfinite(max_fov_arcsec) or max_fov_arcsec <= 0.0:
                raise ValueError(
                    "spatial_crop.max_fov_arcsec must be null or finite and > 0"
                )
            if min_fov_arcsec > max_fov_arcsec:
                raise ValueError(
                    "spatial_crop.min_fov_arcsec must not exceed max_fov_arcsec"
                )

        cy_i = int(round(cy))
        cx_i = int(round(cx))
        if not math.isclose(cy, cy_i, abs_tol=1e-6) or not math.isclose(cx, cx_i, abs_tol=1e-6):
            raise ValueError(
                "arc_mask_extent requires an integer-pixel observation center so the crop "
                f"is exactly centered; got center_yx={(cy, cx)}"
            )
        ys, xs = np.nonzero(selected)
        arc_extent_y_arcsec = float(np.max(np.abs(ys.astype(float) - cy_i))) * pixel_scale
        arc_extent_x_arcsec = float(np.max(np.abs(xs.astype(float) - cx_i))) * pixel_scale
        arc_required_fov_arcsec = 2.0 * (
            max(arc_extent_y_arcsec, arc_extent_x_arcsec) + margin_arcsec
        )
        requested_fov_arcsec = max(min_fov_arcsec, arc_required_fov_arcsec)
        floor_applied = min_fov_arcsec > arc_required_fov_arcsec + 1.0e-12

        intervals_needed = int(math.ceil(requested_fov_arcsec / pixel_scale - 1.0e-12))
        crop_pixels = intervals_needed + 1
        if crop_pixels % 2 == 0:
            crop_pixels += 1

        max_by_bounds = 2 * min(cy_i, h - 1 - cy_i, cx_i, w - 1 - cx_i) + 1
        if max_fov_arcsec is None:
            max_pixels = max_by_bounds
        else:
            max_pixels_cfg = int(
                math.floor(max_fov_arcsec / pixel_scale + 1.0 + 1.0e-12)
            )
            if max_pixels_cfg % 2 == 0:
                max_pixels_cfg -= 1
            max_pixels = min(max_pixels_cfg, max_by_bounds)
        if max_pixels < 3:
            raise ValueError(
                f"arc_mask_extent resolves to only {max_pixels} available centered pixels "
                f"for center {(cy_i, cx_i)}"
            )
        if crop_pixels > max_pixels:
            crop_pixels = max_pixels
            cap_applied = True

        half = crop_pixels // 2
        y_start, y_stop = cy_i - half, cy_i + half + 1
        x_start, x_stop = cx_i - half, cx_i + half + 1
        if not bool(selected[y_start:y_stop, x_start:x_stop].sum() == arc_mask_positive_pixels):
            if max_fov_arcsec is None:
                raise ValueError(
                    "arc_mask_extent native centered bounds would exclude positive arc-mask "
                    "pixels; review the observation centre or native observation extent"
                )
            raise ValueError(
                "arc_mask_extent max_fov/bounds would exclude positive arc-mask pixels; "
                "increase max_fov_arcsec, set it to null, or review the observation centre"
            )
    elif mode == "pixel_bounds":
        allowed = {"mode", "y_start", "y_stop", "x_start", "x_stop"}
        extra = sorted(set(cfg) - allowed)
        if extra:
            raise ValueError(f"Unsupported pixel_bounds spatial_crop keys: {extra}")
        required = ["y_start", "y_stop", "x_start", "x_stop"]
        missing = [key for key in required if cfg.get(key) is None]
        if missing:
            raise ValueError(f"pixel_bounds spatial_crop is missing keys: {missing}")
        y_start, y_stop, x_start, x_stop = (int(cfg[key]) for key in required)
        if not (0 <= y_start < y_stop <= h and 0 <= x_start < x_stop <= w):
            raise ValueError(
                "pixel_bounds spatial_crop must satisfy 0 <= start < stop <= image shape; "
                f"got y=({y_start},{y_stop}) x=({x_start},{x_stop}) shape={(h,w)}"
            )
        if not (y_start <= cy < y_stop and x_start <= cx < x_stop):
            raise ValueError(
                f"pixel_bounds crop does not contain observation center {(cy, cx)}"
            )
    else:
        raise ValueError(
            "spatial_crop.mode must be one of ['none', 'centered_fov', 'arc_mask_extent', 'pixel_bounds'], "
            f"got {mode!r}"
        )

    crop_h = y_stop - y_start
    crop_w = x_stop - x_start
    return ObservationSpatialContext(
        mode=mode,
        original_height=h,
        original_width=w,
        y_start=y_start,
        y_stop=y_stop,
        x_start=x_start,
        x_stop=x_stop,
        crop_height=crop_h,
        crop_width=crop_w,
        pixel_scale_arcsec=pixel_scale,
        original_center_y=cy,
        original_center_x=cx,
        cropped_center_y=cy - y_start,
        cropped_center_x=cx - x_start,
        requested_fov_arcsec=requested_fov_arcsec,
        min_fov_arcsec=min_fov_arcsec,
        max_fov_arcsec=max_fov_arcsec,
        margin_arcsec=margin_arcsec,
        arc_extent_x_arcsec=arc_extent_x_arcsec,
        arc_extent_y_arcsec=arc_extent_y_arcsec,
        arc_required_fov_arcsec=arc_required_fov_arcsec,
        arc_mask_positive_pixels=arc_mask_positive_pixels,
        arc_mask_path=arc_mask_path,
        floor_applied=floor_applied,
        cap_applied=cap_applied,
    )


def apply_observation_spatial_crop(array, context: ObservationSpatialContext):
    """Apply an observation crop to the final two dimensions without resampling."""

    if array is None:
        return None
    shape = tuple(array.shape)
    expected = (context.original_height, context.original_width)
    if len(shape) < 2 or tuple(shape[-2:]) != expected:
        raise ValueError(
            f"observation crop expects trailing shape {expected}, got {shape}"
        )
    return array[..., context.y_start:context.y_stop, context.x_start:context.x_stop]

def build_lens_plane_measurement_crop(
    geometry: StrongLensingGeometry,
    field_name: str,
) -> SpatialCrop:
    """Return the native-grid crop covered by the centered measurement field.

    ``field_name`` must be ``"convergence"`` or ``"lens_light"``.  The crop
    selects native pixel centers that lie inside the measurement footprint.  It
    does not resize, interpolate, pad, or modify the inferred field.
    """

    field_name = str(field_name)
    if field_name == "convergence":
        native_pixels = geometry.kappa_pixels
        native_fov = geometry.kappa_fov
    elif field_name == "lens_light":
        native_pixels = geometry.lens_light_pixels
        native_fov = geometry.lens_light_fov
    else:
        raise ValueError(
            "field_name must be 'convergence' or 'lens_light', "
            f"got {field_name!r}"
        )

    measurement_fov = float(geometry.image_fov)
    native_fov = float(native_fov)
    tol = 1e-10 * max(1.0, native_fov, measurement_fov)
    if native_fov + tol < measurement_fov:
        raise ValueError(
            f"{field_name} native FOV ({native_fov:g} arcsec) is smaller than "
            f"the measurement FOV ({measurement_fov:g} arcsec); a centered "
            "measurement-footprint crop cannot be formed without padding."
        )

    pixel_scale = native_fov / float(native_pixels - 1)
    coords = np.linspace(-0.5 * native_fov, 0.5 * native_fov, native_pixels)
    inside = np.flatnonzero(np.abs(coords) <= 0.5 * measurement_fov + tol)
    if inside.size < 2:
        raise ValueError(
            f"{field_name} measurement footprint selects only {inside.size} "
            "native pixel centers; at least two are required."
        )
    start = int(inside[0])
    stop = int(inside[-1]) + 1
    crop_pixels = stop - start
    if start != native_pixels - stop:
        raise RuntimeError(
            f"{field_name} measurement crop is not centered: "
            f"start={start}, stop={stop}, native_pixels={native_pixels}"
        )
    crop_fov = float(crop_pixels - 1) * pixel_scale

    return SpatialCrop(
        field_name=field_name,
        native_pixels=int(native_pixels),
        native_fov_arcsec=native_fov,
        measurement_fov_arcsec=measurement_fov,
        start=start,
        stop=stop,
        crop_pixels=crop_pixels,
        crop_fov_arcsec=crop_fov,
        pixel_scale_arcsec=pixel_scale,
    )


def apply_spatial_crop(array, crop: SpatialCrop):
    """Apply ``crop`` to the final two dimensions of a NumPy or Torch array."""

    if array is None:
        return None
    shape = tuple(array.shape)
    if len(shape) < 2 or shape[-2:] != (crop.native_pixels, crop.native_pixels):
        raise ValueError(
            f"{crop.field_name} crop expects trailing shape "
            f"({crop.native_pixels}, {crop.native_pixels}), got {shape}"
        )
    return array[..., crop.start:crop.stop, crop.start:crop.stop]


def choose_interior_half_tick(fov_arcsec: float) -> float:
    """Choose a clean symmetric tick strictly inside a displayed field.

    The target is 80% of the half-width.  The value is rounded downward to a
    restrained set of human-readable values, reproducing the intended
    ``3.0 -> 1.2`` and ``1.0 -> 0.4`` behavior without hard-coded per-panel
    constants.
    """

    fov = float(fov_arcsec)
    if not math.isfinite(fov) or fov <= 0.0:
        raise ValueError(f"fov_arcsec must be finite and > 0, got {fov_arcsec!r}")
    half = 0.5 * fov
    target = 0.8 * half
    if target <= 0.0:
        return 0.0

    multipliers = (1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
    exponent = int(math.floor(math.log10(target)))
    candidates = []
    for exp in range(exponent - 2, exponent + 2):
        scale = 10.0 ** exp
        candidates.extend(m * scale for m in multipliers)
    valid = [v for v in candidates if v <= target * (1.0 + 1e-12)]
    tick = max(valid) if valid else target
    if not tick < half:
        tick = math.nextafter(half, 0.0)
    return float(tick)



def dilate_field_about_center(
    field: torch.Tensor,
    *,
    scale_factor,
    center_yx,
) -> torch.Tensor:
    """Dilate/compress a square field about per-sample pixel centres.

    ``scale_factor > 1`` makes structures larger.  Field values are sampled,
    never amplitude-renormalized; callers own any physical peak/flux policy.
    The input and output grids are identical and use ``align_corners=True``.
    """
    if not torch.is_tensor(field) or field.ndim != 4:
        raise ValueError("field must have shape [B,C,H,W]")
    if field.shape[-2] != field.shape[-1]:
        raise ValueError("field must be square")
    if not field.is_floating_point():
        raise TypeError("field must use a floating dtype")
    batch, _, height, width = field.shape
    scale = torch.as_tensor(scale_factor, device=field.device, dtype=field.dtype).reshape(-1)
    if scale.numel() == 1 and batch > 1:
        scale = scale.expand(batch)
    if scale.numel() != batch or torch.any(~torch.isfinite(scale)) or torch.any(scale <= 0):
        raise ValueError("scale_factor must contain B finite positive values")
    center = torch.as_tensor(center_yx, device=field.device, dtype=field.dtype)
    if center.ndim == 1 and center.numel() == 2:
        center = center.reshape(1, 2)
    if center.shape[0] == 1 and batch > 1:
        center = center.expand(batch, 2)
    if tuple(center.shape) != (batch, 2):
        raise ValueError("center_yx must have shape [2] or [B,2]")
    if torch.any(~torch.isfinite(center)):
        raise ValueError("center_yx must be finite")

    yy, xx = torch.meshgrid(
        torch.arange(height, device=field.device, dtype=field.dtype),
        torch.arange(width, device=field.device, dtype=field.dtype),
        indexing="ij",
    )
    in_y = center[:, 0, None, None] + (yy[None] - center[:, 0, None, None]) / scale[:, None, None]
    in_x = center[:, 1, None, None] + (xx[None] - center[:, 1, None, None]) / scale[:, None, None]
    grid_x = 2.0 * in_x / float(width - 1) - 1.0
    grid_y = 2.0 * in_y / float(height - 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1)
    return F.grid_sample(
        field, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )

def resample_centered_field_to_fov(
    field: torch.Tensor,
    *,
    source_fov_arcsec: float,
    target_pixels: int,
    target_fov_arcsec: float,
) -> torch.Tensor:
    """Sample a centered square field on another endpoint-inclusive grid.

    Parameters
    ----------
    field
        Tensor with shape ``[B, C, H, W]`` on a centered square source grid.
    source_fov_arcsec
        Physical width represented by the input grid.
    target_pixels
        Number of endpoint-inclusive samples along each target axis.
    target_fov_arcsec
        Physical width represented by the target grid.

    Notes
    -----
    The strong-lensing source plane uses coordinates from ``-FOV/2`` through
    ``+FOV/2`` inclusive.  With ``align_corners=True``, normalized coordinates
    are therefore exactly ``2 * coordinate / source_fov_arcsec``.  Values
    outside the input field are zero padded deliberately; no hidden clipping or
    extrapolation is performed.
    """

    if not torch.is_tensor(field) or field.ndim != 4:
        raise ValueError(
            "field must be a torch.Tensor with shape [B, C, H, W], "
            f"got {type(field)!r} with shape {getattr(field, 'shape', None)}"
        )
    if field.shape[-2] != field.shape[-1]:
        raise ValueError(f"field must be square, got trailing shape {tuple(field.shape[-2:])}")
    if not field.is_floating_point():
        raise ValueError(
            f"field must use a floating dtype for bilinear sampling, got {field.dtype}"
        )

    source_fov = float(source_fov_arcsec)
    target_fov = float(target_fov_arcsec)
    target_pixels = int(target_pixels)
    if not math.isfinite(source_fov) or source_fov <= 0.0:
        raise ValueError(
            f"source_fov_arcsec must be finite and > 0, got {source_fov_arcsec!r}"
        )
    if not math.isfinite(target_fov) or target_fov <= 0.0:
        raise ValueError(
            f"target_fov_arcsec must be finite and > 0, got {target_fov_arcsec!r}"
        )
    if target_pixels < 2:
        raise ValueError(f"target_pixels must be >= 2, got {target_pixels}")

    source_pixels = int(field.shape[-1])
    if source_pixels == target_pixels and math.isclose(
        source_fov, target_fov, rel_tol=0.0, abs_tol=1.0e-12
    ):
        return field

    target_coordinate = torch.linspace(
        -0.5 * target_fov,
        0.5 * target_fov,
        target_pixels,
        device=field.device,
        dtype=field.dtype,
    )
    y, x = torch.meshgrid(target_coordinate, target_coordinate, indexing="ij")
    grid = torch.stack((2.0 * x / source_fov, 2.0 * y / source_fov), dim=-1)
    grid = grid.unsqueeze(0).expand(field.shape[0], -1, -1, -1)

    return F.grid_sample(
        field,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )

def resample_native_field_to_centered_fov(
    field: torch.Tensor,
    *,
    source_pixel_scale_arcsec: float,
    target_native_center_yx: Tuple[float, float],
    target_pixels: int,
    target_fov_arcsec: float,
) -> torch.Tensor:
    """Sample a native detector field onto a centered target grid.

    ``target_native_center_yx`` is the native-pixel coordinate corresponding to
    the geometric center of the target grid.  This preserves real offsets
    between a fitted foreground center and the dataset-owned crop center instead
    of assuming that the native array midpoint is the physical origin.
    """
    if not torch.is_tensor(field) or field.ndim != 4:
        raise ValueError("field must be a torch.Tensor with shape [B, C, H, W]")
    if not field.is_floating_point():
        raise ValueError("field must use a floating dtype for bilinear sampling")
    if field.shape[-2] < 2 or field.shape[-1] < 2:
        raise ValueError("field spatial dimensions must both be >= 2")
    source_scale = float(source_pixel_scale_arcsec)
    target_fov = float(target_fov_arcsec)
    target_pixels = int(target_pixels)
    if not math.isfinite(source_scale) or source_scale <= 0.0:
        raise ValueError("source_pixel_scale_arcsec must be finite and > 0")
    if not math.isfinite(target_fov) or target_fov <= 0.0:
        raise ValueError("target_fov_arcsec must be finite and > 0")
    if target_pixels < 2:
        raise ValueError("target_pixels must be >= 2")
    center_y, center_x = map(float, target_native_center_yx)
    source_h, source_w = map(int, field.shape[-2:])
    if not (0.0 <= center_y <= source_h - 1 and 0.0 <= center_x <= source_w - 1):
        raise ValueError(
            "target_native_center_yx lies outside the native source field: "
            f"center={(center_y, center_x)} shape={(source_h, source_w)}"
        )

    target_scale = target_fov / float(target_pixels - 1)
    offsets = (
        torch.arange(target_pixels, device=field.device, dtype=field.dtype)
        - (target_pixels - 1) / 2.0
    ) * (target_scale / source_scale)
    source_y = offsets + center_y
    source_x = offsets + center_x
    tolerance = 1.0e-5
    if (
        float(source_y.min().detach().cpu()) < -tolerance
        or float(source_y.max().detach().cpu()) > (source_h - 1) + tolerance
        or float(source_x.min().detach().cpu()) < -tolerance
        or float(source_x.max().detach().cpu()) > (source_w - 1) + tolerance
    ):
        raise ValueError(
            "Centered target FOV extends outside the native lens-light reference; "
            f"target_center_native={(center_y, center_x)} target_fov={target_fov:g} "
            f"source_shape={(source_h, source_w)} source_scale={source_scale:g}"
        )

    # Preserve an exact native slice whenever both grids share native sampling
    # and the centered footprint lands on integer detector pixels.
    if math.isclose(target_scale, source_scale, rel_tol=0.0, abs_tol=1.0e-12):
        y0 = center_y - (target_pixels - 1) / 2.0
        x0 = center_x - (target_pixels - 1) / 2.0
        y0_i = int(round(y0))
        x0_i = int(round(x0))
        if math.isclose(y0, y0_i, abs_tol=1.0e-8) and math.isclose(x0, x0_i, abs_tol=1.0e-8):
            y1_i = y0_i + target_pixels
            x1_i = x0_i + target_pixels
            if 0 <= y0_i and y1_i <= source_h and 0 <= x0_i and x1_i <= source_w:
                return field[..., y0_i:y1_i, x0_i:x1_i]

    yy, xx = torch.meshgrid(source_y, source_x, indexing="ij")
    grid_x = 2.0 * xx / float(source_w - 1) - 1.0
    grid_y = 2.0 * yy / float(source_h - 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1)
    grid = grid.unsqueeze(0).expand(field.shape[0], -1, -1, -1)
    return F.grid_sample(
        field,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


def map_center_yx_between_grids(
    center_yx: Tuple[float, float],
    source_shape_hw: Tuple[int, int],
    target_shape_hw: Tuple[int, int],
    *,
    source_pixel_scale: float,
    target_pixel_scale: float,
) -> Tuple[float, float]:
    """Map a point between co-centred grids using their physical pixel scales.

    Each geometric grid midpoint represents the same angular origin. Native
    observation/crop coordinates must first be translated into that frame by
    ``map_native_center_to_centered_fov``. Equal array shapes do not imply equal
    fields of view.
    """
    source_scale, target_scale = float(source_pixel_scale), float(target_pixel_scale)
    if not all(math.isfinite(v) and v > 0 for v in (source_scale, target_scale)):
        raise ValueError("centre mapping requires finite positive pixel scales")
    if (len(source_shape_hw) != 2 or len(target_shape_hw) != 2
            or any(int(n) != n or n < 2 for n in (*source_shape_hw, *target_shape_hw))):
        raise ValueError("centre mapping requires two grid dimensions >= 2")
    cy, cx = map(float, center_yx)
    if not all(math.isfinite(v) for v in (cy, cx)):
        raise ValueError("mapped centre must be finite")
    return tuple(
        0.5 * (target_n - 1) + (coordinate - 0.5 * (source_n - 1)) * source_scale / target_scale
        for coordinate, source_n, target_n in zip((cy, cx), source_shape_hw, target_shape_hw)
    )


def map_native_center_to_centered_fov(
    center_yx: Tuple[float, float],
    *,
    source_pixel_scale_arcsec: float,
    target_native_center_yx: Tuple[float, float],
    target_pixels: int,
    target_fov_arcsec: float,
) -> Tuple[float, float]:
    """Map one native-pixel center into the centered target-grid coordinates."""
    source_scale = float(source_pixel_scale_arcsec)
    target_pixels = int(target_pixels)
    target_fov = float(target_fov_arcsec)
    if source_scale <= 0.0 or not math.isfinite(source_scale):
        raise ValueError("source_pixel_scale_arcsec must be finite and > 0")
    if target_pixels < 2 or target_fov <= 0.0 or not math.isfinite(target_fov):
        raise ValueError("target centered grid must have pixels >= 2 and finite positive FOV")
    cy, cx = map(float, center_yx)
    anchor_y, anchor_x = map(float, target_native_center_yx)
    target_scale = target_fov / float(target_pixels - 1)
    target_center = (target_pixels - 1) / 2.0
    out_y = target_center + (cy - anchor_y) * source_scale / target_scale
    out_x = target_center + (cx - anchor_x) * source_scale / target_scale
    if not (math.isfinite(out_y) and math.isfinite(out_x)):
        raise ValueError("mapped target center is not finite")
    return float(out_y), float(out_x)
