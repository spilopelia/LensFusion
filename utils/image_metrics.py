"""Shared, evaluation-only image metrics on linear physical maps.

PSNR uses a positive reference-image peak, never the prediction's peak or a
display normalization. NumPy owns the calculation; tensor evaluators already
detach to CPU and only adapt the resulting per-image vector.
"""
import numpy as np


PSNR_POLICY = "gt_peak_linear_v1"


def gt_peak_psnr(reference, prediction, *, mask=None, image_ndim=3):
    """Return PSNR per image, reducing the last ``image_ndim`` dimensions.

    Both arrays must share a shape and physical units. A mask fixes the common
    support and must broadcast to that shape; non-positive/non-finite mask
    entries are excluded. Invalid pixels inside that support, empty support,
    or a non-positive GT peak give NaN. Perfect matches give +inf. Finite
    predictions above the GT peak (or below zero) remain unclipped.
    """
    reference = np.asarray(reference, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if reference.shape != prediction.shape:
        raise ValueError("PSNR reference and prediction must have matching shapes")
    if isinstance(image_ndim, bool) or not isinstance(image_ndim, int) or not 1 <= image_ndim <= reference.ndim:
        raise ValueError("PSNR image_ndim must select existing image dimensions")
    axes = tuple(range(reference.ndim-image_ndim, reference.ndim))
    if any(reference.shape[axis] == 0 for axis in axes):
        raise ValueError("PSNR image dimensions must be nonempty")
    support = np.ones(reference.shape, dtype=bool)
    if mask is not None:
        mask = np.asarray(mask)
        support = np.broadcast_to(np.isfinite(mask) & (mask > 0), reference.shape)
    count = support.sum(axis=axes, keepdims=True)
    peak = np.max(np.where(support, reference, -np.inf), axis=axes, keepdims=True)
    valid = (count > 0) & np.isfinite(peak) & (peak > 0)
    valid &= np.all(~support | (np.isfinite(reference) & np.isfinite(prediction)), axis=axes, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        error = np.where(support, (prediction-reference)/np.where(valid, peak, 1.), 0.)
        mse = np.sum(error*error, axis=axes, keepdims=True)/np.maximum(count, 1)
        value = np.where(valid, -10.*np.log10(mse), np.nan)
    return np.squeeze(value, axis=axes)
