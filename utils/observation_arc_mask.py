"""Observation-owned native arc classification, corrected before downstream use."""
from pathlib import Path
import hashlib
import math
import numpy as np


def prepare_arc_mask_correction(config, *, shape_hw, observation_center_yx, pixel_scale_arcsec):
    """Resolve one fixed native correction; never rediscover the observation centre."""
    cfg = dict(config)
    allowed = {"path", "center_mode", "center_x", "center_y", "radius_pixels", "radius_arcsec"}
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f"arc_mask_correction has unknown keys: {sorted(unknown)}")
    if not cfg.get("path"):
        raise ValueError("arc_mask_correction.path is required")
    path = str(Path(str(cfg["path"])).expanduser().resolve())
    original = np.asarray(np.load(path, allow_pickle=False))
    if original.ndim == 3 and original.shape[0] == 1:
        original = original[0]
    if original.shape != tuple(shape_hw) or not np.isfinite(original).all():
        raise ValueError("arc_mask_correction mask must be finite and match the native observation")
    original = original != 0
    mode = cfg.get("center_mode", "observation_center")
    x, y = cfg.get("center_x"), cfg.get("center_y")
    if mode == "given_pixel":
        if x is None or y is None:
            raise ValueError("arc_mask_correction given_pixel requires center_x and center_y")
        cy, cx = float(y), float(x)
    else:
        if x is not None or y is not None:
            raise ValueError("arc_mask_correction center_x/y require given_pixel")
        if mode == "observation_center":
            cy, cx = map(float, observation_center_yx)
        elif mode == "image_center":
            cy, cx = ((n - 1) / 2 for n in shape_hw)
        else:
            raise ValueError("arc_mask_correction center_mode must be observation_center, image_center or given_pixel")
    h, w = shape_hw
    if not all(map(math.isfinite, (cy, cx))) or not (0 <= cy < h and 0 <= cx < w):
        raise ValueError("arc_mask_correction centre must be finite and inside the native image")
    radius, angular = cfg.get("radius_pixels"), cfg.get("radius_arcsec")
    if (radius is None) == (angular is None):
        raise ValueError("arc_mask_correction requires exactly one radius unit")
    if angular is not None:
        if pixel_scale_arcsec is None or not math.isfinite(float(pixel_scale_arcsec)) or float(pixel_scale_arcsec) <= 0:
            raise ValueError("arc_mask_correction angular radius requires a positive native pixel scale")
        radius = float(angular) / float(pixel_scale_arcsec)
    radius = float(radius)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("arc_mask_correction radius must be finite and positive")
    yy, xx = np.indices(shape_hw)
    # Unit conversion may put an exact boundary a few ulps below its pixel value.
    radius_squared = radius**2
    tolerance = 8 * np.finfo(float).eps * max(1.0, radius_squared)
    core = (yy - cy)**2 + (xx - cx)**2 <= radius_squared + tolerance
    effective = original & ~core
    if not effective.any():
        raise ValueError("arc_mask_correction removes the entire source arc mask")
    metadata = dict(path=path, center_mode=mode, center_yx=[cy, cx], radius_pixels=radius,
                    radius_arcsec=radius * float(pixel_scale_arcsec) if pixel_scale_arcsec is not None else None,
                    original_pixels=int(original.sum()), removed_pixels=int((original & core).sum()),
                    effective_pixels=int(effective.sum()),
                    original_sha256=hashlib.sha256(original.tobytes()).hexdigest(),
                    effective_sha256=hashlib.sha256(effective.tobytes()).hexdigest(),
                    center_resolution="original_mask_then_fixed_correction")
    return dict(original=original, effective=effective, metadata=metadata)


def corrected_native_arc_mask(dataset, path):
    payload = getattr(dataset, "observation_arc_mask_correction", None)
    if payload is not None and str(Path(str(path)).expanduser().resolve()) == payload["metadata"]["path"]:
        return payload["effective"].copy()
    return None


def bind_observation_arc_mask(operator, dataset):
    """Attach only the designated native source-arc override, before any file reads."""
    operator._observation_arc_mask_correction = getattr(dataset, "observation_arc_mask_correction", None)
    if hasattr(operator, "_static_mask_file_cache"):
        operator._static_mask_file_cache.clear()


def save_arc_mask_diagnostic(payload, output_dir):
    """One dataset-level figure; retain exact arrays only as diagnostic evidence."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from utils.plot_orientation import imshow_tensor
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = payload["metadata"]
    original, effective = np.asarray(payload["original"]), np.asarray(payload["effective"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True, constrained_layout=True)
    try:
        for ax, mask, title in zip(axes, (original, effective), ("Supplied source arcs", "Effective source arcs")):
            imshow_tensor(ax, mask, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
            cy, cx = meta["center_yx"]
            ax.add_patch(Circle((cx, cy), meta["radius_pixels"], fill=False, color="#e68613", linewidth=1.5))
            ax.plot(cx, cy, marker="+", color="#e68613", markersize=8)
            ax.set_title(title)
            ax.set_xlabel("Native column (pixels)")
            ax.set_aspect("equal")
        removed = original & ~effective
        overlay = np.zeros((*removed.shape, 4))
        overlay[removed] = (0.90, 0.30, 0.16, 0.8)
        imshow_tensor(axes[1], overlay, interpolation="nearest")
        axes[0].set_ylabel("Native row (pixels)")
        fig.suptitle(f"Arc-mask correction: {meta['removed_pixels']} pixels cleared; "
                     f"radius {meta['radius_pixels']:.2f} px\nOrange circle: correction; red: removed arc labels")
        fig.savefig(out / "arc_mask_correction.png", dpi=160)
    finally:
        plt.close(fig)
    np.savez_compressed(out / "arc_mask_correction.npz", original=original, effective=effective,
                        removed=removed, center_yx=meta["center_yx"], radius_pixels=meta["radius_pixels"])
