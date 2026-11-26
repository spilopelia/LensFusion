import math

import torch
import torch.nn.functional as F

CENTER_MODES = {
    "image_center",
    "given_pixel",
    "observation_center",
    "gt_kappa_peak",
    "gt_lens_light_peak",
    "kappa_peak",
    "lens_light_peak",
    "lens_light_centroid",
}

_NULL_STRINGS = {"", "none", "null"}


def normalize_center_mode(mode):
    mode = str(mode or "image_center").strip().lower()
    if mode not in CENTER_MODES:
        raise ValueError(
            "center_mode must be one of " + ", ".join(sorted(CENTER_MODES)) + f", got {mode!r}"
        )
    return mode


def _is_set(value):
    if value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in _NULL_STRINGS:
        return False
    return True


def _float_or_none(value):
    if not _is_set(value):
        return None
    return float(value)


def _resolve_center_search_radius_pixels(
    *,
    pixels_value=None,
    arcsec_value=None,
    pixel_scale=None,
    context="center",
):
    """Resolve an optional central search aperture radius in pixel units.

    The aperture is centered on the current tensor's image center and restricts
    data-derived centers such as kappa_peak, lens_light_peak, and
    lens_light_centroid.  Pixel and arcsec units are intentionally explicit and
    mutually exclusive.
    """
    r_pix = _float_or_none(pixels_value)
    r_arc = _float_or_none(arcsec_value)
    if r_pix is not None and r_arc is not None:
        raise ValueError(f"{context}: center_search_radius_pixels and center_search_radius_arcsec are mutually exclusive")
    if r_arc is not None:
        if pixel_scale is None:
            raise ValueError(f"{context}: center_search_radius_arcsec requires pixel_scale")
        scale = float(pixel_scale)
        if scale <= 0.0:
            raise ValueError(f"{context}: pixel_scale must be positive when using center_search_radius_arcsec")
        r_pix = r_arc / scale
    if r_pix is None:
        return None
    if r_pix < 0.0:
        raise ValueError(f"{context}: center_search_radius must be non-negative")
    return float(r_pix)


def _central_search_mask(
    *,
    batch_size,
    height,
    width,
    dtype,
    device,
    radius_pixels,
    center_yx=None,
):
    if radius_pixels is None:
        return None
    B = int(batch_size)
    H = int(height)
    W = int(width)
    if center_yx is None:
        cy = torch.full((B,), (H - 1) / 2.0, dtype=dtype, device=device)
        cx = torch.full((B,), (W - 1) / 2.0, dtype=dtype, device=device)
    else:
        if len(center_yx) != 2:
            raise ValueError("search center must be a (y, x) pair")
        cy = torch.as_tensor(center_yx[0], dtype=dtype, device=device).reshape(-1)
        cx = torch.as_tensor(center_yx[1], dtype=dtype, device=device).reshape(-1)
        if cy.numel() == 1 and B > 1:
            cy = cy.expand(B)
            cx = cx.expand(B)
        elif cy.numel() != B or cx.numel() != B:
            raise ValueError(
                f"search center batch size must be 1 or B={B}, got y={cy.numel()} x={cx.numel()}"
            )
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=dtype, device=device),
        torch.arange(W, dtype=dtype, device=device),
        indexing="ij",
    )
    rr = torch.sqrt(
        (yy.view(1, 1, H, W) - cy.view(B, 1, 1, 1)) ** 2
        + (xx.view(1, 1, H, W) - cx.view(B, 1, 1, 1)) ** 2
    )
    mask = rr <= float(radius_pixels)
    empty = ~mask.flatten(1).any(dim=1)
    if bool(empty.any()):
        # Sub-pixel anchors and extremely small radii can otherwise produce an
        # empty aperture. Keep the nearest pixel(s) for only those samples.
        nearest = rr == rr.flatten(1).amin(dim=1).view(B, 1, 1, 1)
        mask = torch.where(empty.view(B, 1, 1, 1), nearest, mask)
    return mask


def _gaussian_smooth_for_center(img: torch.Tensor, sigma_pixels: float) -> torch.Tensor:
    sigma = float(sigma_pixels or 0.0)
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError(f"center smoothing sigma must be finite and non-negative, got {sigma_pixels!r}")
    if sigma == 0.0:
        return img
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coord = torch.arange(-radius, radius + 1, dtype=img.dtype, device=img.device)
    kernel_1d = torch.exp(-0.5 * (coord / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(torch.finfo(img.dtype).eps)
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    channels = int(img.shape[1])
    kernel = kernel_2d.view(1, 1, *kernel_2d.shape).expand(channels, 1, -1, -1)
    padded = F.pad(img, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(padded, kernel, groups=channels)


def _peak_center_yx(img: torch.Tensor, *, search_radius_pixels=None, search_center_yx=None):
    if img.ndim != 4:
        raise ValueError(f"center peak image must be [B,C,H,W], got {tuple(img.shape)}")
    # Use the maximum over channels so multiband light maps define one center per sample.
    score = img.detach()
    if score.shape[1] != 1:
        score = score.max(dim=1, keepdim=True).values
    B, _, H, W = score.shape
    search_mask = _central_search_mask(
        batch_size=B,
        height=H,
        width=W,
        dtype=img.dtype,
        device=img.device,
        radius_pixels=search_radius_pixels,
        center_yx=search_center_yx,
    )
    if search_mask is not None:
        neg_inf = torch.as_tensor(float("-inf"), dtype=score.dtype, device=score.device)
        score = torch.where(search_mask, score, neg_inf)
    flat_idx = score.flatten(1).argmax(dim=1)
    cy = (flat_idx // W).to(dtype=img.dtype, device=img.device)
    cx = (flat_idx % W).to(dtype=img.dtype, device=img.device)
    return cy, cx


def resolve_local_peak_yx(
    *,
    image,
    anchor_center_yx,
    anchor_center_shape_hw=None,
    batch_size,
    height,
    width,
    dtype,
    device,
    search_radius_pixels,
    smoothing_sigma_pixels=0.0,
    context="local peak center",
):
    """Resolve a detached smoothed local peak around an explicit anchor.

    The returned coordinates are discrete pixel centers and are detached from
    autograd. Smoothing is used only to choose the center; callers continue to
    evaluate scientific fields at their native unsmoothed values.
    """
    if image is None:
        raise ValueError(f"{context}: image is required")
    radius = _float_or_none(search_radius_pixels)
    if radius is None or not math.isfinite(radius) or radius < 0.0:
        raise ValueError(
            f"{context}: search_radius_pixels must be finite and non-negative"
        )
    B = int(batch_size)
    H = int(height)
    W = int(width)
    if anchor_center_yx is None or len(anchor_center_yx) != 2:
        raise ValueError(f"{context}: anchor_center_yx must be a (y, x) pair")
    cy = torch.as_tensor(anchor_center_yx[0], dtype=dtype, device=device)
    cx = torch.as_tensor(anchor_center_yx[1], dtype=dtype, device=device)
    cy, cx = _broadcast_center(
        cy,
        cx,
        B,
        dtype,
        device,
        source_shape_hw=anchor_center_shape_hw,
        target_shape_hw=(H, W),
    )
    img = _as_image(image, dtype=dtype, device=device, spatial_shape=(H, W)).detach()
    score = _gaussian_smooth_for_center(img, float(smoothing_sigma_pixels or 0.0))
    return _peak_center_yx(
        score,
        search_radius_pixels=radius,
        search_center_yx=(cy.detach(), cx.detach()),
    )


def _centroid_center_yx(img: torch.Tensor, eps=1.0e-12, *, search_radius_pixels=None):
    if img.ndim != 4:
        raise ValueError(f"center centroid image must be [B,C,H,W], got {tuple(img.shape)}")
    score = img.detach()
    if score.shape[1] != 1:
        score = score.mean(dim=1, keepdim=True)
    score = torch.clamp(score, min=0.0)
    B, _, H, W = score.shape
    search_mask = _central_search_mask(
        batch_size=B,
        height=H,
        width=W,
        dtype=img.dtype,
        device=img.device,
        radius_pixels=search_radius_pixels,
    )
    if search_mask is not None:
        score = score * search_mask.to(dtype=score.dtype, device=score.device)
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=img.dtype, device=img.device),
        torch.arange(W, dtype=img.dtype, device=img.device),
        indexing="ij",
    )
    w = score.flatten(1)
    den_raw = w.sum(dim=1)
    den = den_raw.clamp_min(eps)
    cy = (score[:, 0] * yy).flatten(1).sum(dim=1) / den
    cx = (score[:, 0] * xx).flatten(1).sum(dim=1) / den
    # If the map or the search aperture is empty, fall back to the image center.
    empty = den_raw <= eps
    if bool(empty.any()):
        cy = torch.where(empty, torch.full_like(cy, (H - 1) / 2.0), cy)
        cx = torch.where(empty, torch.full_like(cx, (W - 1) / 2.0), cx)
    return cy, cx


def _as_image(x, *, dtype, device, spatial_shape=None):
    if x is None:
        return None
    if not torch.is_tensor(x):
        x = torch.as_tensor(x, dtype=dtype, device=device)
    else:
        x = x.to(dtype=dtype, device=device)
    if x.ndim == 3:
        x = x[:, None]
    if x.ndim != 4:
        raise ValueError(f"center reference must be [B,C,H,W] or [B,H,W], got {tuple(x.shape)}")
    if spatial_shape is not None and x.shape[-2:] != tuple(spatial_shape):
        x = torch.nn.functional.interpolate(x, size=tuple(spatial_shape), mode="bilinear", align_corners=True)
    return x


def _broadcast_center(cy, cx, B, dtype, device, *, source_shape_hw=None, target_shape_hw=None):
    cy = cy.to(dtype=dtype, device=device).reshape(-1)
    cx = cx.to(dtype=dtype, device=device).reshape(-1)
    if cy.numel() == 1 and B > 1:
        cy = cy.expand(B)
        cx = cx.expand(B)
    elif cy.numel() != B:
        raise ValueError(f"center batch size {cy.numel()} does not match current batch size {B}")
    if source_shape_hw is not None and target_shape_hw is not None:
        h0, w0 = source_shape_hw
        h1, w1 = target_shape_hw
        if int(h0) != int(h1):
            cy = cy * float(h1 - 1) / max(float(h0 - 1), 1.0)
        if int(w0) != int(w1):
            cx = cx * float(w1 - 1) / max(float(w0 - 1), 1.0)
    return cy, cx


def _validate_center_within_search_radius(cy, cx, *, height, width, radius_pixels, context):
    if radius_pixels is None:
        return
    cy0 = torch.as_tensor((int(height) - 1) / 2.0, dtype=cy.dtype, device=cy.device)
    cx0 = torch.as_tensor((int(width) - 1) / 2.0, dtype=cx.dtype, device=cx.device)
    dist = torch.sqrt((cy - cy0) ** 2 + (cx - cx0) ** 2)
    bad = dist > (float(radius_pixels) + 1.0e-6)
    if bool(bad.any()):
        max_dist = float(dist.max().detach().cpu())
        raise ValueError(
            f"{context}: resolved center lies outside center_search_radius "
            f"({max_dist:.6g} pixels > {float(radius_pixels):.6g} pixels)"
        )


def resolve_center_yx(
    *,
    center_mode,
    center_x=None,
    center_y=None,
    center_search_radius_pixels=None,
    center_search_radius_arcsec=None,
    pixel_scale=None,
    batch_size,
    height,
    width,
    dtype,
    device,
    gt_kappa_center_yx=None,
    gt_kappa_shape_hw=None,
    gt_lens_light_center_yx=None,
    gt_lens_light_shape_hw=None,
    kappa_image=None,
    lens_light_image=None,
    observation_center_yx=None,
    observation_center_shape_hw=None,
    allow_current_kappa=True,
    allow_lens_light=True,
    context="center",
):
    """Resolve a per-sample center in (y, x) pixel coordinates.

    This is the single center resolver used by masks and regularizers.  It has
    no aliases: callers should pass fields named center_mode, center_x, center_y
    or prefixed versions ending in the same suffix, such as
    lens_light_mask_center_mode.

    ``center_search_radius_pixels``/``center_search_radius_arcsec`` optionally
    restrict data-derived centers to a circular aperture around the image
    center.  Peak modes search only inside that aperture when the reference
    image is available, preventing a bright satellite far from the main lens
    from hijacking mask construction.
    """
    mode = normalize_center_mode(center_mode)
    B = int(batch_size)
    H = int(height)
    W = int(width)
    search_radius = _resolve_center_search_radius_pixels(
        pixels_value=center_search_radius_pixels,
        arcsec_value=center_search_radius_arcsec,
        pixel_scale=pixel_scale,
        context=context,
    )
    if mode == "image_center":
        cy = torch.full((B,), (H - 1) / 2.0, dtype=dtype, device=device)
        cx = torch.full((B,), (W - 1) / 2.0, dtype=dtype, device=device)
        return cy, cx
    if mode == "given_pixel":
        if center_x is None or center_y is None:
            raise ValueError(f"{context}: center_mode='given_pixel' requires center_x and center_y")
        cy = torch.full((B,), float(center_y), dtype=dtype, device=device)
        cx = torch.full((B,), float(center_x), dtype=dtype, device=device)
        _validate_center_within_search_radius(
            cy,
            cx,
            height=H,
            width=W,
            radius_pixels=search_radius,
            context=context,
        )
        return cy, cx
    if mode == "observation_center":
        if observation_center_yx is None:
            raise ValueError(
                f"{context}: center_mode='observation_center' requires the dataset-resolved observation center"
            )
        if len(observation_center_yx) != 2:
            raise ValueError(
                f"{context}: observation_center_yx must be a (y, x) pair"
            )
        cy = torch.as_tensor(observation_center_yx[0], dtype=dtype, device=device)
        cx = torch.as_tensor(observation_center_yx[1], dtype=dtype, device=device)
        cy, cx = _broadcast_center(
            cy,
            cx,
            B,
            dtype,
            device,
            source_shape_hw=observation_center_shape_hw,
            target_shape_hw=(H, W),
        )
        _validate_center_within_search_radius(
            cy,
            cx,
            height=H,
            width=W,
            radius_pixels=search_radius,
            context=context,
        )
        return cy, cx
    if mode == "gt_kappa_peak":
        if search_radius is not None and kappa_image is not None:
            img = _as_image(kappa_image, dtype=dtype, device=device, spatial_shape=(H, W))
            return _peak_center_yx(img, search_radius_pixels=search_radius)
        if gt_kappa_center_yx is None:
            raise ValueError(f"{context}: center_mode='gt_kappa_peak' requires a cached GT-kappa center")
        cy, cx = gt_kappa_center_yx
        cy, cx = _broadcast_center(cy, cx, B, dtype, device, source_shape_hw=gt_kappa_shape_hw, target_shape_hw=(H, W))
        _validate_center_within_search_radius(
            cy,
            cx,
            height=H,
            width=W,
            radius_pixels=search_radius,
            context=context,
        )
        return cy, cx
    if mode == "gt_lens_light_peak":
        if search_radius is not None and lens_light_image is not None:
            img = _as_image(lens_light_image, dtype=dtype, device=device, spatial_shape=(H, W))
            return _peak_center_yx(img, search_radius_pixels=search_radius)
        if gt_lens_light_center_yx is None:
            raise ValueError(f"{context}: center_mode='gt_lens_light_peak' requires a cached GT lens-light center")
        cy, cx = gt_lens_light_center_yx
        cy, cx = _broadcast_center(cy, cx, B, dtype, device, source_shape_hw=gt_lens_light_shape_hw, target_shape_hw=(H, W))
        _validate_center_within_search_radius(
            cy,
            cx,
            height=H,
            width=W,
            radius_pixels=search_radius,
            context=context,
        )
        return cy, cx
    if mode == "kappa_peak":
        if not allow_current_kappa or kappa_image is None:
            raise ValueError(f"{context}: center_mode='kappa_peak' requires kappa_image")
        img = _as_image(kappa_image, dtype=dtype, device=device, spatial_shape=(H, W))
        return _peak_center_yx(img, search_radius_pixels=search_radius)
    if mode == "lens_light_peak":
        if not allow_lens_light or lens_light_image is None:
            raise ValueError(f"{context}: center_mode='lens_light_peak' requires lens_light_image")
        img = _as_image(lens_light_image, dtype=dtype, device=device, spatial_shape=(H, W))
        return _peak_center_yx(img, search_radius_pixels=search_radius)
    if mode == "lens_light_centroid":
        if not allow_lens_light or lens_light_image is None:
            raise ValueError(f"{context}: center_mode='lens_light_centroid' requires lens_light_image")
        img = _as_image(lens_light_image, dtype=dtype, device=device, spatial_shape=(H, W))
        return _centroid_center_yx(img, search_radius_pixels=search_radius)
    raise RuntimeError(f"Unhandled center_mode {mode!r}")
