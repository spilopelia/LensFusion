#!/usr/bin/env python3
"""
One-shot Slurm/CLI PyAutoLens lens-light MGE decision experiment.

Default run
-----------
A single invocation performs the complete decision workflow:

1. Fit PAL-A/B/C once on the real SLACS1627 observation.
2. Compare all three against the exact run0/sample0/PnPDM/x0hat reconstructed
   lens-light host used by the maintained SLACS1627 substructure replay.
3. Measure amplitude, hidden-arc, radial-profile, q(r), and PA(r) performance.
4. Automatically select one carry-forward PAL candidate using a documented
   rank-based multi-metric score.
5. Run that candidate against a matched SciPy 2x15 fit on SLACS1627.
6. Run one controlled analytic mock with known lens-light truth.
7. Run the selected PAL and matched SciPy model on real SLACS0946.
8. Write explicit replacement recommendations for amplitude, radial reference,
   ellipticity / PA geometry, and PyAutoLens versus matched SciPy.

No PAL fit is repeated within the job. Exact-content caches also make reruns reuse
identical fits unless --force-refit is supplied.

Typical Slurm use:

    sbatch notebooks/run_review_pyautolens_lens_light_fit.sbatch

Optional overrides:

    --selected-pal B     Force B downstream instead of automatic selection.
    --stage1-only        Stop after PAL-A/B/C + automatic selection.
    --force-refit        Ignore exact-content PAL/SciPy caches.

Scientific scope
----------------
* PyAutoLens fits lens light only: no lens mass and no source model.
* PAL-A/B/C differ only in sigma_min: A=0.1, B=0.5, C=1.0 pixel.
* Each PAL model uses two bases with 15 linear Gaussians per basis.
* The already padded source-arc mask is excluded directly; no extra dilation.
* Historical SLACS1627 measurement is 129x129 over 6.45 arcsec.
* The replay lens-light artifact is 128x128 over the same centered FOV and is
  rendered to 129x129 for spatial comparison.
* Effective q(r) and PA(r) are measured from rendered images at the maintained
  regularizer radii instead of comparing raw PAL basis parameters.
* The controlled mock is one deterministic two-component Sersic foreground
  with radial ellipticity / PA variation, real SLACS1627 PSF/noise, and
  source-like contamination under the existing padded arc mask.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from astropy.io import fits
from scipy.optimize import differential_evolution, lsq_linear, minimize
from scipy.signal import fftconvolve


# ---------------------------------------------------------------------------
# Repository / data constants
# ---------------------------------------------------------------------------

SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_REPO_ROOT = SCRIPT_PATH.parent.parent

SLACS1627_DATA_DIR = Path(
    "/home/user/ckwan1/ml_project/strong_lensing_dataset/observation/slacs1627"
)
SLACS1627_IMAGE_PATH = SLACS1627_DATA_DIR / "slacs1627_data.fits"
SLACS1627_NOISE_PATH = SLACS1627_DATA_DIR / "slacs1627_noise.fits"
SLACS1627_PSF_PATH = SLACS1627_DATA_DIR / "psf.fits"
SLACS1627_ARC_MASK_PATH = SLACS1627_DATA_DIR / "slacs1627_arc_mask.npy"

# Exact run0/sample0/PnPDM/x0hat lens-light artifact used by the maintained
# SLACS1627 reconstruction-replay / substructure series.
SUBSTRUCTURE_REPLAY_LENS_LIGHT_GT_PATH = Path(
    "/home/user/ckwan1/ml_project/strong-lensing-sampling/results/"
    "observation_missions/pnpdm_lens_light_freeze/slacs1627/"
    "obs_slacs1627_l11_freeze_start_center4_mcmc_o100/"
    "fmatch-img6.45-src1.5-clens6.45/"
    "sa0.3-llfree-llu2.0/"
    "c64x64-r8-pk16-laf0-4-obs/"
    "bp-w10-in0-a1.0-steph0.50-cw5000.0-cs1.0-0.0-h0.90-"
    "hw5000.0-hs1.0-0.0-h0.40-cnnone-hnnone-bfull-r8-eblli-"
    "cprbm-crll-hprbm-hrll-kbp100.0-steph0.50-"
    "stS1.0p1.0-K1.0p0.0-C1.0p1.0-H1.0p1.0/"
    "lrptrue-p1.0-f1e-4-1.0/"
    "lgmdefault_arc-dw0.005-0.5-d0.3-smcenter_circle-sdw0.0-llcgnone/"
    "daps-m400-o250-tau1-lr1e-5-paS1.0-K1.0-L1.0-"
    "x0hatpfode-f0.0-1.0-latsource+lens_light-bs1.0-bk0.0-bl1.0-"
    "pnpdm-o100-m400-diff40-rho0.3-0.03-"
    "lrS1e-6-K1e-6-L1e-6-llfrstartc4m/"
    "seed42/"
    "obs_slacs1627_l11_freeze_start_center4_mcmc_o100/"
    "final/00000/run0000/pnpdm/recon/"
    "lens_light_x0hat_final.npy"
)
SUBSTRUCTURE_REPLAY_RECON_DIR = SUBSTRUCTURE_REPLAY_LENS_LIGHT_GT_PATH.parent
SUBSTRUCTURE_REPLAY_SOURCE_GT_PATH = (
    SUBSTRUCTURE_REPLAY_RECON_DIR / "source_x0hat_final.npy"
)
SUBSTRUCTURE_REPLAY_KAPPA_GT_PATH = (
    SUBSTRUCTURE_REPLAY_RECON_DIR / "conv_x0hat_final.npy"
)

SLACS1627_PIXEL_SCALE_ARCSEC = 0.05
SLACS1627_FOV_ARCSEC = 6.45
SLACS1627_CENTER_YX = (64.0, 64.0)
SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS = 36.0

SLACS0946_DATA_DIR = Path(
    "/home/user/ckwan1/ml_project/strong_lensing_dataset/observation/slacs0946"
)
SLACS0946_IMAGE_PATH = SLACS0946_DATA_DIR / "cutout_cr_sci.fits"
SLACS0946_NOISE_PATH = SLACS0946_DATA_DIR / "cutout_cr_noise.fits"
SLACS0946_INVALID_MASK_PATH = SLACS0946_DATA_DIR / "cutout_cr_mask.fits"
SLACS0946_PSF_PATH = SLACS0946_DATA_DIR / "cutout_cr_psf.fits"
SLACS0946_ARC_MASK_PATH = SLACS0946_DATA_DIR / "cutout_cr_sci_arc_mask.npy"
SLACS0946_PIXEL_SCALE_ARCSEC = 0.05
SLACS0946_CENTER_YX = (119.0, 121.0)
SLACS0946_REGULARIZER_OUTER_RADIUS_PIXELS = 40.0

PAL_VARIANTS = {
    "A": {"sigma_min_pixels": 0.1},
    "B": {"sigma_min_pixels": 0.5},
    "C": {"sigma_min_pixels": 1.0},
}
PAL_TOTAL_GAUSSIANS_PER_BASIS = 15
PAL_NUMBER_OF_BASES = 2
PAL_N_LIVE = 75
PAL_USE_JAX = False
FIT_RADIUS_EDGE_MARGIN_PIXELS = 2.0

CURRENT_MGE_FIT_RADIUS_PIXELS = 4.0
CURRENT_MGE_NUM_GAUSSIANS = 8
CURRENT_MGE_SIGMA_MIN_PIXELS = 1.0
CURRENT_MGE_CENTER_HALF_WIDTH_PIXELS = 0.5
CURRENT_MGE_AXIS_RATIO_MIN = 0.2

FULL_MGE_CENTER_HALF_WIDTH_ARCSEC = 0.1
FULL_MGE_AXIS_RATIO_MIN = 0.2
SCIPY_DE_SEED = 17
SCIPY_DE_MAXITER = 35
SCIPY_DE_POPSIZE = 8
SCIPY_DE_TOL = 1.0e-5


# Image-based effective-isophote diagnostic radii. These deliberately span the
# maintained inner/outer lens-light regularizer geometry range.
GEOMETRY_RADII_PIXELS = (12.0, 20.0, 28.0, 36.0)
GEOMETRY_ANNULUS_HALF_WIDTH_PIXELS = 2.5

# Conservative recommendation thresholds. These do not silently change any
# production setting; they only classify the evidence written by this script.
DECISION_CLEAR_IMPROVEMENT_RATIO = 0.80
DECISION_CLEAR_WORSE_RATIO = 1.20
DECISION_PAL_PEAK_SPREAD_GOOD = 0.10
DECISION_PAL_PEAK_SPREAD_BAD = 0.20
DECISION_MOCK_ABS_PEAK_ERROR_GOOD = 0.10

# Automatic carry-forward selection uses ranks because these metrics have
# different units. Lower weighted rank is better.
AUTO_SELECTION_RANK_WEIGHTS = {
    "arc_hidden_rel_rmse": 4.0,
    "regularizer_region_rel_rmse": 3.0,
    "radial_profile_rel_rmse": 2.0,
    "q_mae": 1.5,
    "pa_mae_deg": 1.5,
    "peak_abs_rel_error_model_grid": 1.0,
    "chi2_per_fit_pixel": 0.5,
}

# One deterministic mock, not a sweep.
MOCK_RANDOM_SEED = 314159
MOCK_SOURCE_ARC_PEAK = 0.45


# These are assigned after CLI parsing so that the fit helpers can keep the
# exact same cache semantics as the notebook.
REPO_ROOT: Path
CACHE_ROOT: Path
OUTPUT_ROOT: Path
FORCE_REFIT = False

# Repository imports are assigned by configure_repository_imports().
LensLightMGEConfig = None
fit_elliptical_lens_light_mge = None
_elliptical_gaussian_unit_peak = None
fit_two_anchor_profile = None

# PyAuto imports are assigned lazily and validated before PAL fitting.
al = None
af = None
ag = None
aa = None
HAVE_PYAUTOLENS = False
PYAUTOLENS_IMPORT_ERROR = None


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def require_file(path: Path, label: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def to_2d(value) -> np.ndarray:
    arr = np.asarray(value)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {arr.shape}")
    return np.asarray(arr, dtype=np.float64)


def load_fits_2d(path: Path) -> np.ndarray:
    return to_2d(fits.getdata(path))


def load_npy_2d(path: Path) -> np.ndarray:
    return to_2d(np.squeeze(np.asarray(np.load(path))))


def normalize_psf(psf) -> np.ndarray:
    psf = to_2d(psf)
    if not np.all(np.isfinite(psf)):
        raise ValueError("PSF contains non-finite values")
    total = float(psf.sum())
    if total <= 0:
        raise ValueError("PSF must have positive sum")
    return psf / total


def sha256_array(value) -> str:
    arr = np.ascontiguousarray(np.asarray(value))
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(arr.dtype.str.encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def radial_distance(shape, center_yx) -> np.ndarray:
    yy, xx = np.indices(shape, dtype=np.float64)
    return np.hypot(
        yy - float(center_yx[0]),
        xx - float(center_yx[1]),
    )


def fit_radius_pixels_for(shape, center_yx, margin=2.0) -> float:
    cy, cx = center_yx
    h, w = shape
    radius = min(cy, cx, (h - 1) - cy, (w - 1) - cx) - float(margin)
    if radius <= 2:
        raise ValueError(f"Resolved fit radius too small: {radius}")
    return float(radius)


def make_fit_mask(valid, arc, center_yx, fit_radius_pixels) -> np.ndarray:
    valid = np.asarray(valid, dtype=bool)
    arc = np.asarray(arc, dtype=bool)
    if valid.shape != arc.shape:
        raise ValueError(f"valid {valid.shape} != arc {arc.shape}")
    rr = radial_distance(valid.shape, center_yx)
    result = valid & (~arc) & (rr <= float(fit_radius_pixels))
    if result.sum() < 100:
        raise ValueError(f"Only {result.sum()} fit pixels")
    return result


def pixel_center_to_arcsec(center_yx, shape, pixel_scale):
    cy0 = 0.5 * (shape[0] - 1)
    cx0 = 0.5 * (shape[1] - 1)
    return (
        (cy0 - float(center_yx[0])) * float(pixel_scale),
        (float(center_yx[1]) - cx0) * float(pixel_scale),
    )


def cache_key(case, backend, settings):
    payload = {
        "schema": "pal-lens-light-decision-batch-v1",
        "backend": backend,
        "settings": settings,
        "pixel_scale": float(case["pixel_scale"]),
        "center_yx": [float(v) for v in case["center_yx"]],
        "image": sha256_array(case["image"]),
        "noise": sha256_array(case["noise"]),
        "psf": sha256_array(case["psf"]),
        "valid": sha256_array(
            np.asarray(case["valid_mask"], dtype=np.uint8)
        ),
        "arc": sha256_array(np.asarray(case["arc_mask"], dtype=np.uint8)),
        "fit_mask": sha256_array(
            np.asarray(case["fit_mask"], dtype=np.uint8)
        ),
    }
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.blake2b(raw, digest_size=20).hexdigest(), payload


def save_fit_cache(path, result, metadata) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    arrays = {}
    summary = {}
    for key, value in result.items():
        if isinstance(value, np.ndarray):
            arrays[key] = value
        elif isinstance(value, (np.floating, np.integer)):
            summary[key] = value.item()
        else:
            summary[key] = value
    np.savez_compressed(path / "result_arrays.npz", **arrays)
    (path / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )
    (path / "fit_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True)
    )


def load_fit_cache(path):
    path = Path(path)
    arrays_path = path / "result_arrays.npz"
    summary_path = path / "summary.json"
    if not arrays_path.is_file() or not summary_path.is_file():
        return None
    out = dict(json.loads(summary_path.read_text()))
    with np.load(arrays_path) as data:
        for key in data.files:
            out[key] = np.asarray(data[key])
    out["cache_hit"] = True
    return out


def finite_chi2_per_pixel(image, model, noise, mask) -> float:
    mask = np.asarray(mask, dtype=bool)
    z = (
        np.asarray(image)[mask] - np.asarray(model)[mask]
    ) / np.asarray(noise)[mask]
    return float(np.mean(z * z))


def radial_profile(image, center_yx, rmax, mask=None):
    image = np.asarray(image, dtype=float)
    rr = radial_distance(image.shape, center_yx)
    use = (
        np.ones(image.shape, dtype=bool)
        if mask is None
        else np.asarray(mask, dtype=bool)
    )
    radii = []
    values = []
    counts = []
    for radius in range(int(np.floor(rmax))):
        sel = use & (rr >= radius) & (rr < radius + 1)
        radii.append(radius + 0.5)
        counts.append(int(sel.sum()))
        values.append(
            float(np.mean(image[sel])) if sel.any() else np.nan
        )
    return np.asarray(radii), np.asarray(values), np.asarray(counts)


def relative_rmse(pred, truth, mask, scale=None) -> float:
    mask = np.asarray(mask, dtype=bool)
    p = np.asarray(pred)[mask]
    t = np.asarray(truth)[mask]
    if p.size == 0:
        return np.nan
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    if scale is None:
        scale = float(np.max(np.abs(truth)))
    return rmse / max(float(scale), 1.0e-12)


def radial_profile_relative_rmse(pred, truth, case, outer_radius) -> float:
    radius_truth, profile_truth, counts_truth = radial_profile(
        truth,
        case["center_yx"],
        outer_radius,
        case["valid_mask"],
    )
    radius_pred, profile_pred, counts_pred = radial_profile(
        pred,
        case["center_yx"],
        outer_radius,
        case["valid_mask"],
    )
    if not np.allclose(radius_truth, radius_pred):
        raise RuntimeError("Radial-profile grids do not match")
    use = (
        (radius_truth >= 8.0)
        & np.isfinite(profile_truth)
        & np.isfinite(profile_pred)
        & (counts_truth > 0)
        & (counts_pred > 0)
    )
    if not np.any(use):
        return np.nan
    scale = max(float(np.max(np.abs(profile_truth[use]))), 1.0e-12)
    return float(
        np.sqrt(np.mean((profile_pred[use] - profile_truth[use]) ** 2))
        / scale
    )


def truth_metrics(case, result, outer_radius):
    truth = case.get("lens_light_truth")
    if truth is None:
        return {}

    truth = np.asarray(truth)
    fitted = np.asarray(result["intrinsic_model"])
    if truth.shape != fitted.shape:
        raise ValueError(
            f"comparison truth shape {truth.shape} != fitted model shape "
            f"{fitted.shape}"
        )

    truth_model = case.get("lens_light_truth_model")
    peak_measurement = float(np.max(truth))
    peak_model = (
        float(np.max(truth_model))
        if truth_model is not None
        else peak_measurement
    )

    valid = np.asarray(case["valid_mask"], dtype=bool)
    arc = np.asarray(case["arc_mask"], dtype=bool)
    rr = radial_distance(truth.shape, case["center_yx"])
    reg = valid & (rr >= 8.0) & (rr <= float(outer_radius))

    peak_ratio_model = float(
        result["amplitude_peak"] / max(peak_model, 1.0e-12)
    )
    peak_ratio_measurement = float(
        result["amplitude_peak"] / max(peak_measurement, 1.0e-12)
    )

    return {
        "truth_peak_model_grid": peak_model,
        "truth_peak_measurement_grid": peak_measurement,
        "peak_ratio_to_truth_model_grid": peak_ratio_model,
        "peak_abs_rel_error_model_grid": abs(peak_ratio_model - 1.0),
        "peak_ratio_to_truth_measurement_grid": peak_ratio_measurement,
        "arc_hidden_rel_rmse": relative_rmse(
            fitted,
            truth,
            valid & arc,
            scale=peak_measurement,
        ),
        "regularizer_region_rel_rmse": relative_rmse(
            fitted,
            truth,
            reg,
            scale=peak_measurement,
        ),
        "radial_profile_rel_rmse": radial_profile_relative_rmse(
            fitted,
            truth,
            case,
            outer_radius,
        ),
        "global_valid_rel_rmse": relative_rmse(
            fitted,
            truth,
            valid,
            scale=peak_measurement,
        ),
    }



def axial_angle_difference_deg(a, b) -> float:
    """Smallest absolute difference for a 180-degree symmetric PA."""
    return float(abs(((float(a) - float(b) + 90.0) % 180.0) - 90.0))


def effective_annular_geometry(
    image,
    center_yx,
    radii=GEOMETRY_RADII_PIXELS,
    *,
    valid_mask=None,
    half_width=GEOMETRY_ANNULUS_HALF_WIDTH_PIXELS,
):
    """
    Fit an effective local isophotal q(r), PA(r) directly from an image.

    At each target radius we use a fixed circular neighborhood and choose q/PA
    so log surface brightness is as close as possible to a one-dimensional
    quadratic function of elliptical radius. This recovers a single-component
    elliptical Sersic profile accurately and remains well defined for mixtures
    whose effective isophotes twist with radius.

    The exact same image-domain estimator is applied to replay/mock truth, PAL,
    matched SciPy, and the current central MGE. Therefore raw PAL basis
    ellipticities are never treated as the effective galaxy geometry.
    """
    del half_width  # retained in signature for backward compatibility / metadata.

    image = np.asarray(image, dtype=np.float64)
    if valid_mask is None:
        valid = np.isfinite(image)
    else:
        valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(image)

    yy, xx = np.indices(image.shape, dtype=np.float64)
    cy, cx = map(float, center_yx)
    dx = xx - cx
    # Positive y points upward in the displayed sky-plane convention.
    dy = cy - yy
    rr = np.hypot(dx, dy)
    finite_values = image[valid]
    peak = max(float(np.nanmax(finite_values)), 1.0e-12)

    rows = []
    for radius in map(float, radii):
        # Fixed circular support avoids allowing q/PA to game which pixels enter
        # the objective. The interval is wide enough to constrain the local
        # radial trend while remaining centered on the requested isophote.
        sel = (
            valid
            & (rr >= max(2.0, 0.65 * radius))
            & (rr <= 1.35 * radius)
            & (image > peak * 1.0e-8)
        )
        if int(sel.sum()) < 64:
            rows.append(
                {
                    "radius_pixels": radius,
                    "axis_ratio": np.nan,
                    "position_angle_deg": np.nan,
                    "objective": np.nan,
                    "n_pixels": int(sel.sum()),
                }
            )
            continue

        x = dx[sel]
        y = dy[sel]
        log_intensity = np.log(
            np.clip(image[sel], peak * 1.0e-8, None)
        )

        def objective(parameters):
            q = float(np.clip(parameters[0], FULL_MGE_AXIS_RATIO_MIN, 1.0))
            pa = float(parameters[1] % 180.0)
            angle = np.deg2rad(pa)
            c = np.cos(angle)
            s = np.sin(angle)
            major = c * x + s * y
            minor = -s * x + c * y
            rho = np.sqrt(major * major + (minor / q) ** 2)
            scaled_rho = rho / max(radius, 1.0)
            design = np.stack(
                [
                    np.ones_like(scaled_rho),
                    scaled_rho,
                    scaled_rho * scaled_rho,
                ],
                axis=1,
            )
            coefficients, *_ = np.linalg.lstsq(
                design,
                log_intensity,
                rcond=None,
            )
            residual = log_intensity - design @ coefficients
            return float(np.mean(residual * residual))

        # Deterministic coarse initialization prevents PA-local-minimum issues,
        # followed by a cheap 2D Powell refinement.
        best = None
        for q0 in np.linspace(FULL_MGE_AXIS_RATIO_MIN, 1.0, 8):
            for pa0 in np.linspace(0.0, 170.0, 18):
                value = objective((q0, pa0))
                if best is None or value < best[0]:
                    best = (value, q0, pa0)

        optimum = minimize(
            objective,
            x0=np.asarray([best[1], best[2]], dtype=np.float64),
            method="Powell",
            bounds=[(FULL_MGE_AXIS_RATIO_MIN, 1.0), (0.0, 180.0)],
            options={
                "maxiter": 120,
                "xtol": 1.0e-4,
                "ftol": 1.0e-8,
            },
        )
        rows.append(
            {
                "radius_pixels": radius,
                "axis_ratio": float(optimum.x[0]),
                "position_angle_deg": float(optimum.x[1] % 180.0),
                "objective": float(optimum.fun),
                "n_pixels": int(sel.sum()),
            }
        )
    return rows


def interpolate_axial_angle(p0, p1, t):
    p0 = np.deg2rad(2.0 * float(p0))
    p1 = np.deg2rad(2.0 * float(p1))
    t = np.asarray(t, dtype=np.float64)
    z = (1.0 - t) * np.exp(1j * p0) + t * np.exp(1j * p1)
    return (0.5 * np.degrees(np.angle(z))) % 180.0


def best_pa_mapping(raw_pa, target_pa):
    candidates = []
    for sign in (1.0, -1.0):
        for offset in (0.0, 90.0):
            mapped = (sign * float(raw_pa) + offset) % 180.0
            candidates.append(
                (
                    axial_angle_difference_deg(mapped, target_pa),
                    sign,
                    offset,
                )
            )
    _, sign, offset = min(candidates, key=lambda item: item[0])
    return sign, offset


def current_two_anchor_profile(
    two_anchor,
    current_central_image,
    case,
    radii=GEOMETRY_RADII_PIXELS,
):
    radii = np.asarray(radii, dtype=np.float64)
    r0, r1 = map(float, two_anchor["radii_pixels"])
    q0, q1 = map(float, two_anchor["axis_ratios"])
    p0, p1 = map(float, two_anchor["position_angles_deg"])
    t = np.clip((radii - r0) / max(r1 - r0, 1.0e-12), 0.0, 1.0)

    # Calibrate only the PA convention. q is convention independent. The inner
    # current MGE image gives a direct image-based PA in this script's frame.
    central_geometry = effective_annular_geometry(
        current_central_image,
        case["center_yx"],
        [r0],
        valid_mask=case["valid_mask"],
    )[0]
    target_pa = central_geometry["position_angle_deg"]
    if np.isfinite(target_pa):
        sign, offset = best_pa_mapping(p0, target_pa)
    else:
        warnings.warn(
            "Could not calibrate current two-anchor PA convention from the "
            "central MGE image; leaving the stored PA convention unchanged."
        )
        sign, offset = 1.0, 0.0
    p0_img = (sign * p0 + offset) % 180.0
    p1_img = (sign * p1 + offset) % 180.0

    q = q0 + t * (q1 - q0)
    pa = interpolate_axial_angle(p0_img, p1_img, t)
    return [
        {
            "radius_pixels": float(radius),
            "axis_ratio": float(qi),
            "position_angle_deg": float(pai),
            "pa_mapping_sign": float(sign),
            "pa_mapping_offset_deg": float(offset),
        }
        for radius, qi, pai in zip(radii, q, pa)
    ]


def geometry_profile_error(profile, truth_profile):
    if len(profile) != len(truth_profile):
        raise ValueError("Geometry profile lengths do not match")
    q_errors = []
    pa_errors = []
    for pred, truth in zip(profile, truth_profile):
        q_pred = float(pred["axis_ratio"])
        q_true = float(truth["axis_ratio"])
        pa_pred = float(pred["position_angle_deg"])
        pa_true = float(truth["position_angle_deg"])
        if np.isfinite(q_pred) and np.isfinite(q_true):
            q_errors.append(abs(q_pred - q_true))
        if np.isfinite(pa_pred) and np.isfinite(pa_true):
            pa_errors.append(axial_angle_difference_deg(pa_pred, pa_true))
    return {
        "q_mae": float(np.mean(q_errors)) if q_errors else np.nan,
        "pa_mae_deg": float(np.mean(pa_errors)) if pa_errors else np.nan,
    }


def geometry_evaluation(
    case,
    current_central,
    current_two_anchor,
    named_images,
    *,
    prefix,
):
    truth = case.get("lens_light_truth")
    if truth is None:
        return None, None

    radii = GEOMETRY_RADII_PIXELS
    truth_profile = effective_annular_geometry(
        truth,
        case["center_yx"],
        radii,
        valid_mask=case["valid_mask"],
    )
    current_profile = current_two_anchor_profile(
        current_two_anchor,
        current_central["intrinsic_model"],
        case,
        radii,
    )

    profiles = {
        "truth": truth_profile,
        "current_two_anchor": current_profile,
    }
    for name, image in named_images.items():
        profiles[name] = effective_annular_geometry(
            image,
            case["center_yx"],
            radii,
            valid_mask=case["valid_mask"],
        )

    score_rows = []
    for name, profile in profiles.items():
        if name == "truth":
            continue
        score_rows.append(
            {
                "model": name,
                **geometry_profile_error(profile, truth_profile),
            }
        )
    scores = pd.DataFrame(score_rows)
    scores.to_csv(OUTPUT_ROOT / f"{prefix}_geometry_scores.csv", index=False)

    profile_rows = []
    for name, profile in profiles.items():
        for item in profile:
            profile_rows.append(
                {
                    "model": name,
                    "radius_pixels": item["radius_pixels"],
                    "axis_ratio": item["axis_ratio"],
                    "position_angle_deg": item["position_angle_deg"],
                }
            )
    profile_table = pd.DataFrame(profile_rows)
    profile_table.to_csv(
        OUTPUT_ROOT / f"{prefix}_geometry_profiles.csv",
        index=False,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, profile in profiles.items():
        r = [item["radius_pixels"] for item in profile]
        q = [item["axis_ratio"] for item in profile]
        pa = [item["position_angle_deg"] for item in profile]
        width = 3 if name == "truth" else 1.5
        axes[0].plot(r, q, marker="o", linewidth=width, label=name)
        axes[1].plot(r, pa, marker="o", linewidth=width, label=name)
    axes[0].set(xlabel="radius [pixels]", ylabel="q", title="effective q(r)")
    axes[1].set(
        xlabel="radius [pixels]",
        ylabel="PA [deg]",
        title="effective PA(r)",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, OUTPUT_ROOT / f"{prefix}_geometry_profiles.png")

    print(f"\n{prefix} geometry scores:")
    print(scores.to_string(index=False))
    return scores, profile_table


def render_centered_fov_bilinear(
    image_model,
    *,
    output_shape,
    model_fov_arcsec,
    measurement_fov_arcsec,
):
    """
    Render centered pre-PSF model-grid data onto a centered measurement grid.

    SLACS1627 maintained contract:
        model       = 128x128 over 6.45 arcsec
        measurement = 129x129 over 6.45 arcsec
    """
    arr = to_2d(image_model).astype(np.float64, copy=False)
    out_h, out_w = map(int, output_shape)

    model_fov_arcsec = float(model_fov_arcsec)
    measurement_fov_arcsec = float(measurement_fov_arcsec)
    if model_fov_arcsec <= 0 or measurement_fov_arcsec <= 0:
        raise ValueError("FOV values must be positive")

    tensor = torch.as_tensor(arr, dtype=torch.float64)[None, None]

    if np.isclose(
        model_fov_arcsec,
        measurement_fov_arcsec,
        rtol=0.0,
        atol=1.0e-12,
    ):
        rendered = F.interpolate(
            tensor,
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
        )
        return rendered[0, 0].cpu().numpy()

    y_target = (
        (np.arange(out_h, dtype=np.float64) + 0.5) / out_h - 0.5
    ) * measurement_fov_arcsec
    x_target = (
        (np.arange(out_w, dtype=np.float64) + 0.5) / out_w - 0.5
    ) * measurement_fov_arcsec

    grid_y = 2.0 * y_target / model_fov_arcsec
    grid_x = 2.0 * x_target / model_fov_arcsec
    gy, gx = np.meshgrid(grid_y, grid_x, indexing="ij")
    grid = np.stack([gx, gy], axis=-1)
    grid_tensor = torch.as_tensor(grid, dtype=torch.float64)[None]

    rendered = F.grid_sample(
        tensor,
        grid_tensor,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return rendered[0, 0].cpu().numpy()


# ---------------------------------------------------------------------------
# Environment / repository configuration
# ---------------------------------------------------------------------------


def configure_repository_imports(repo_root: Path) -> None:
    global LensLightMGEConfig
    global fit_elliptical_lens_light_mge
    global _elliptical_gaussian_unit_peak
    global fit_two_anchor_profile

    repo_root = Path(repo_root).resolve()
    if not (repo_root / "forward_operator").is_dir():
        raise FileNotFoundError(
            f"Repository root has no forward_operator/: {repo_root}"
        )
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from forward_operator.amplitude_config import (  # noqa: PLC0415
        LensLightMGEConfig as _LensLightMGEConfig,
    )
    from forward_operator.lens_light_mge import (  # noqa: PLC0415
        _elliptical_gaussian_unit_peak as _unit_peak,
    )
    from forward_operator.lens_light_mge import (  # noqa: PLC0415
        fit_elliptical_lens_light_mge as _fit_mge,
    )
    from forward_operator.lens_light_regularizer_mge import (  # noqa: PLC0415
        fit_two_anchor_profile as _fit_two_anchor,
    )

    LensLightMGEConfig = _LensLightMGEConfig
    fit_elliptical_lens_light_mge = _fit_mge
    _elliptical_gaussian_unit_peak = _unit_peak
    fit_two_anchor_profile = _fit_two_anchor


def configure_pyautolens() -> None:
    global al, af, ag, aa
    global HAVE_PYAUTOLENS, PYAUTOLENS_IMPORT_ERROR

    try:
        import autolens as _al  # noqa: PLC0415
        import autofit as _af  # noqa: PLC0415
        import autogalaxy as _ag  # noqa: PLC0415
        import autoarray as _aa  # noqa: PLC0415

        al = _al
        af = _af
        ag = _ag
        aa = _aa
        HAVE_PYAUTOLENS = True
        PYAUTOLENS_IMPORT_ERROR = None
    except Exception as exc:
        HAVE_PYAUTOLENS = False
        PYAUTOLENS_IMPORT_ERROR = exc


def print_environment() -> None:
    print("Python:", sys.version.split()[0])
    print("NumPy:", np.__version__)
    print("Torch:", torch.__version__)
    print("PyAutoLens available:", HAVE_PYAUTOLENS)
    if HAVE_PYAUTOLENS:
        for name, module in [
            ("autolens", al),
            ("autofit", af),
            ("autogalaxy", ag),
            ("autoarray", aa),
        ]:
            print(name + ":", getattr(module, "__version__", "unknown"))
    else:
        print("PyAutoLens import error:", repr(PYAUTOLENS_IMPORT_ERROR))


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------


def validate_stage1_files() -> None:
    for label, path in [
        ("SLACS1627 science", SLACS1627_IMAGE_PATH),
        ("SLACS1627 noise", SLACS1627_NOISE_PATH),
        ("SLACS1627 PSF", SLACS1627_PSF_PATH),
        ("SLACS1627 padded arc mask", SLACS1627_ARC_MASK_PATH),
        (
            "substructure-replay lens-light GT",
            SUBSTRUCTURE_REPLAY_LENS_LIGHT_GT_PATH,
        ),
        (
            "substructure-replay source GT",
            SUBSTRUCTURE_REPLAY_SOURCE_GT_PATH,
        ),
        (
            "substructure-replay convergence GT",
            SUBSTRUCTURE_REPLAY_KAPPA_GT_PATH,
        ),
    ]:
        require_file(path, label)


def load_slacs1627_case():
    validate_stage1_files()

    image = load_fits_2d(SLACS1627_IMAGE_PATH)
    noise = load_fits_2d(SLACS1627_NOISE_PATH)
    psf = normalize_psf(load_fits_2d(SLACS1627_PSF_PATH))
    arc = np.squeeze(
        np.asarray(np.load(SLACS1627_ARC_MASK_PATH), dtype=bool)
    )

    lens_light_gt_model = load_npy_2d(
        SUBSTRUCTURE_REPLAY_LENS_LIGHT_GT_PATH
    )
    source_gt_model = load_npy_2d(SUBSTRUCTURE_REPLAY_SOURCE_GT_PATH)
    kappa_gt_model = load_npy_2d(SUBSTRUCTURE_REPLAY_KAPPA_GT_PATH)

    measurement_shapes = {
        "image": image.shape,
        "noise": noise.shape,
        "arc": arc.shape,
    }
    if len(set(measurement_shapes.values())) != 1:
        raise ValueError(
            "SLACS1627 measurement-grid shapes do not match: "
            + json.dumps(
                {
                    key: list(value)
                    for key, value in measurement_shapes.items()
                }
            )
        )

    if lens_light_gt_model.shape != (128, 128):
        raise ValueError(
            "Expected maintained SLACS1627 replay lens-light GT to be "
            f"128x128, got {lens_light_gt_model.shape}"
        )

    lens_light_gt_measurement = render_centered_fov_bilinear(
        lens_light_gt_model,
        output_shape=image.shape,
        model_fov_arcsec=SLACS1627_FOV_ARCSEC,
        measurement_fov_arcsec=SLACS1627_FOV_ARCSEC,
    )

    valid = (
        np.isfinite(image)
        & np.isfinite(noise)
        & (noise > 0)
    )
    fit_radius = fit_radius_pixels_for(
        image.shape,
        SLACS1627_CENTER_YX,
        FIT_RADIUS_EDGE_MARGIN_PIXELS,
    )
    fit_mask = make_fit_mask(
        valid,
        arc,
        SLACS1627_CENTER_YX,
        fit_radius,
    )

    return {
        "name": "slacs1627_real_observation_vs_substructure_replay_gt",
        "image": image,
        "noise": noise,
        "valid_mask": valid,
        "arc_mask": arc,
        "psf": psf,
        "pixel_scale": SLACS1627_PIXEL_SCALE_ARCSEC,
        "center_yx": SLACS1627_CENTER_YX,
        "fit_radius_pixels": fit_radius,
        "fit_mask": fit_mask,
        "lens_light_truth": lens_light_gt_measurement,
        "lens_light_truth_model": lens_light_gt_model,
        "replay_source_gt": source_gt_model,
        "replay_kappa_gt": kappa_gt_model,
        "arc_mask_source": str(SLACS1627_ARC_MASK_PATH),
        "authoritative_lens_light_path": str(
            SUBSTRUCTURE_REPLAY_LENS_LIGHT_GT_PATH
        ),
    }


def load_slacs0946_case():
    for label, path in [
        ("SLACS0946 science", SLACS0946_IMAGE_PATH),
        ("SLACS0946 noise", SLACS0946_NOISE_PATH),
        ("SLACS0946 invalid mask", SLACS0946_INVALID_MASK_PATH),
        ("SLACS0946 PSF", SLACS0946_PSF_PATH),
        ("SLACS0946 arc mask", SLACS0946_ARC_MASK_PATH),
    ]:
        require_file(path, label)

    image = load_fits_2d(SLACS0946_IMAGE_PATH)
    noise = load_fits_2d(SLACS0946_NOISE_PATH)
    invalid = load_fits_2d(SLACS0946_INVALID_MASK_PATH) != 0
    valid = ~invalid
    psf = normalize_psf(load_fits_2d(SLACS0946_PSF_PATH))
    arc = np.squeeze(
        np.asarray(np.load(SLACS0946_ARC_MASK_PATH), dtype=bool)
    )

    shapes = {
        "image": image.shape,
        "noise": noise.shape,
        "invalid": invalid.shape,
        "arc": arc.shape,
    }
    if len(set(shapes.values())) != 1:
        raise ValueError(
            "SLACS0946 measurement-grid shapes do not match: "
            + json.dumps(
                {key: list(value) for key, value in shapes.items()}
            )
        )

    fit_radius = fit_radius_pixels_for(
        image.shape,
        SLACS0946_CENTER_YX,
        FIT_RADIUS_EDGE_MARGIN_PIXELS,
    )
    fit_mask = make_fit_mask(
        valid,
        arc,
        SLACS0946_CENTER_YX,
        fit_radius,
    )
    return {
        "name": "slacs0946_real_cutout_cr_full",
        "image": image,
        "noise": noise,
        "valid_mask": valid,
        "arc_mask": arc,
        "psf": psf,
        "pixel_scale": SLACS0946_PIXEL_SCALE_ARCSEC,
        "center_yx": SLACS0946_CENTER_YX,
        "fit_radius_pixels": fit_radius,
        "fit_mask": fit_mask,
        "lens_light_truth": None,
        "arc_mask_source": str(SLACS0946_ARC_MASK_PATH),
    }


# ---------------------------------------------------------------------------
# One controlled analytic mock (optional second-stage truth check)
# ---------------------------------------------------------------------------


def elliptical_sersic_like(
    shape,
    center_yx,
    *,
    effective_radius_pixels,
    sersic_index,
    axis_ratio,
    position_angle_deg,
    central_amplitude,
):
    yy, xx = np.indices(shape, dtype=np.float64)
    cy, cx = map(float, center_yx)
    dx = xx - cx
    dy = cy - yy
    angle = np.deg2rad(float(position_angle_deg))
    c = np.cos(angle)
    s = np.sin(angle)
    major = c * dx + s * dy
    minor = -s * dx + c * dy
    q = float(axis_ratio)
    radius = np.sqrt(major * major + (minor / q) ** 2)
    re = float(effective_radius_pixels)
    n = float(sersic_index)
    return float(central_amplitude) * np.exp(
        -np.power(np.maximum(radius / re, 0.0), 1.0 / n)
    )


def load_controlled_mock_case():
    # Reuse the real SLACS1627 instrumental sampling, PSF, noise map, and padded
    # source-arc mask, while replacing the unknown foreground by an analytic GT.
    noise = load_fits_2d(SLACS1627_NOISE_PATH)
    psf = normalize_psf(load_fits_2d(SLACS1627_PSF_PATH))
    arc = np.squeeze(
        np.asarray(np.load(SLACS1627_ARC_MASK_PATH), dtype=bool)
    )
    shape = noise.shape
    if arc.shape != shape:
        raise ValueError(f"mock arc mask {arc.shape} != noise {shape}")

    # Two non-Gaussian Sersic-like components with deliberately different q/PA.
    # The effective isophote therefore twists / changes flattening with radius.
    inner = elliptical_sersic_like(
        shape,
        SLACS1627_CENTER_YX,
        effective_radius_pixels=8.0,
        sersic_index=3.5,
        axis_ratio=0.82,
        position_angle_deg=18.0,
        central_amplitude=1.00,
    )
    outer = elliptical_sersic_like(
        shape,
        SLACS1627_CENTER_YX,
        effective_radius_pixels=28.0,
        sersic_index=1.25,
        axis_ratio=0.58,
        position_angle_deg=48.0,
        central_amplitude=0.42,
    )
    lens_truth = inner + outer

    # Source-like emission deliberately lives in the already padded real arc mask.
    # Convolving it before masking leaves realistic PSF wings around the exclusion.
    rr = radial_distance(shape, SLACS1627_CENTER_YX)
    source_pre = (
        MOCK_SOURCE_ARC_PEAK
        * arc.astype(np.float64)
        * (0.65 + 0.35 * np.cos(0.45 * rr))
    )
    source_pre = np.clip(source_pre, 0.0, None)

    lens_post = fftconvolve(lens_truth, psf, mode="same")
    source_post = fftconvolve(source_pre, psf, mode="same")
    rng = np.random.default_rng(MOCK_RANDOM_SEED)
    finite_noise = np.where(
        np.isfinite(noise) & (noise > 0),
        noise,
        np.nanmedian(noise[np.isfinite(noise) & (noise > 0)]),
    )
    measurement = (
        lens_post
        + source_post
        + finite_noise * rng.standard_normal(shape)
    )
    valid = np.isfinite(measurement) & np.isfinite(finite_noise) & (finite_noise > 0)
    fit_radius = fit_radius_pixels_for(
        shape,
        SLACS1627_CENTER_YX,
        FIT_RADIUS_EDGE_MARGIN_PIXELS,
    )
    fit_mask = make_fit_mask(
        valid,
        arc,
        SLACS1627_CENTER_YX,
        fit_radius,
    )
    return {
        "name": "controlled_mock_two_sersic_twist",
        "image": measurement,
        "noise": finite_noise,
        "valid_mask": valid,
        "arc_mask": arc,
        "psf": psf,
        "pixel_scale": SLACS1627_PIXEL_SCALE_ARCSEC,
        "center_yx": SLACS1627_CENTER_YX,
        "fit_radius_pixels": fit_radius,
        "fit_mask": fit_mask,
        "lens_light_truth": lens_truth,
        "lens_light_truth_model": lens_truth,
        "mock_source_pre_psf": source_pre,
        "mock_source_post_psf": source_post,
        "mock_components": {
            "inner": {
                "re_pixels": 8.0,
                "n": 3.5,
                "q": 0.82,
                "pa_deg": 18.0,
            },
            "outer": {
                "re_pixels": 28.0,
                "n": 1.25,
                "q": 0.58,
                "pa_deg": 48.0,
            },
        },
    }


def plot_mock_inputs(case) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    panels = [
        (case["lens_light_truth"], "mock pre-PSF lens-light truth"),
        (case["mock_source_pre_psf"], "mock source pre-PSF"),
        (case["image"], "mock observed image"),
        (case["arc_mask"].astype(float), "padded arc exclusion"),
        (case["fit_mask"].astype(float), "lens-light fit pixels"),
        (case["noise"], "noise sigma"),
    ]
    for ax, (array, title) in zip(axes.flat, panels):
        im = ax.imshow(array, origin="lower")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(fig, OUTPUT_ROOT / "mock_inputs.png")


# ---------------------------------------------------------------------------
# Current production SciPy MGE baselines
# ---------------------------------------------------------------------------


def current_mge_config():
    return LensLightMGEConfig(
        fit_radius_pixels=CURRENT_MGE_FIT_RADIUS_PIXELS,
        num_gaussians=CURRENT_MGE_NUM_GAUSSIANS,
        sigma_min_pixels=CURRENT_MGE_SIGMA_MIN_PIXELS,
        sigma_max_pixels=None,
        center_half_width_pixels=CURRENT_MGE_CENTER_HALF_WIDTH_PIXELS,
        axis_ratio_min=CURRENT_MGE_AXIS_RATIO_MIN,
    )


def current_baselines(case, outer_radius):
    cfg = current_mge_config()
    central = fit_elliptical_lens_light_mge(
        case["image"],
        case["noise"],
        case["psf"],
        case["center_yx"],
        case["valid_mask"],
        mge_config=cfg,
    )
    two_anchor = fit_two_anchor_profile(
        source_image=case["image"],
        noise_sigma=case["noise"],
        psf_kernel=case["psf"],
        center_yx=case["center_yx"],
        valid_mask=case["valid_mask"],
        arc_exclusion_mask=case["arc_mask"],
        outer_radius_pixels=float(outer_radius),
        inner_config=cfg,
    )
    return central, two_anchor


# ---------------------------------------------------------------------------
# PyAutoLens fitter
# ---------------------------------------------------------------------------


def native_array(value):
    return np.asarray(
        value.native if hasattr(value, "native") else value,
        dtype=np.float64,
    )


def pyauto_q_pa(ell_comps):
    try:
        q, angle = al.convert.axis_ratio_and_angle_from(
            ell_comps=ell_comps
        )
        return float(q), float(angle)
    except Exception:
        e1, e2 = map(float, ell_comps)
        e = min(float(np.hypot(e1, e2)), 0.999999)
        return (
            float((1.0 - e) / (1.0 + e)),
            float((0.5 * np.degrees(np.arctan2(e2, e1))) % 180.0),
        )


def extract_pal_geometry(tracer):
    galaxies = list(tracer.galaxies)
    if len(galaxies) != 1:
        raise RuntimeError(
            f"Expected one lens galaxy, found {len(galaxies)}"
        )

    profiles = list(getattr(galaxies[0].bulge, "profile_list", []))
    expected = (
        PAL_NUMBER_OF_BASES * PAL_TOTAL_GAUSSIANS_PER_BASIS
    )
    if len(profiles) != expected:
        warnings.warn(
            f"Expected {expected} Gaussian profiles, got {len(profiles)}"
        )

    geometry = []
    for basis_index in range(PAL_NUMBER_OF_BASES):
        profile_index = min(
            basis_index * PAL_TOTAL_GAUSSIANS_PER_BASIS,
            len(profiles) - 1,
        )
        profile = profiles[profile_index]
        q, pa = pyauto_q_pa(tuple(map(float, profile.ell_comps)))
        geometry.append(
            {
                "basis": basis_index,
                "centre_arcsec_yx": list(map(float, profile.centre)),
                "axis_ratio": q,
                "position_angle_deg": pa,
            }
        )
    return geometry


def fit_pal(case, variant_name):
    if not HAVE_PYAUTOLENS:
        raise RuntimeError(
            "PyAutoLens is unavailable: "
            + repr(PYAUTOLENS_IMPORT_ERROR)
        )

    sigma_min_pixels = float(
        PAL_VARIANTS[variant_name]["sigma_min_pixels"]
    )
    settings = {
        "variant": variant_name,
        "sigma_min_pixels": sigma_min_pixels,
        "sigma_min_arcsec": (
            sigma_min_pixels * float(case["pixel_scale"])
        ),
        "mask_radius_arcsec": (
            float(case["fit_radius_pixels"])
            * float(case["pixel_scale"])
        ),
        "total_gaussians_per_basis": PAL_TOTAL_GAUSSIANS_PER_BASIS,
        "number_of_bases": PAL_NUMBER_OF_BASES,
        "n_live": PAL_N_LIVE,
        "use_jax": PAL_USE_JAX,
        "centre_arcsec_yx": list(
            pixel_center_to_arcsec(
                case["center_yx"],
                case["image"].shape,
                case["pixel_scale"],
            )
        ),
        "autolens_version": getattr(al, "__version__", "unknown"),
        "autofit_version": getattr(af, "__version__", "unknown"),
        "autogalaxy_version": getattr(ag, "__version__", "unknown"),
        "autoarray_version": getattr(aa, "__version__", "unknown"),
    }

    key, metadata = cache_key(
        case,
        "pyautolens_mge",
        settings,
    )
    cache_dir = (
        CACHE_ROOT
        / case["name"]
        / "pyautolens"
        / f"PAL_{variant_name}_{key}"
    )

    if not FORCE_REFIT:
        cached = load_fit_cache(cache_dir)
        if cached is not None:
            cached.update(
                cache_key=key,
                cache_dir=str(cache_dir),
            )
            return cached

    input_dir = cache_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    fits.writeto(
        input_dir / "data.fits",
        case["image"].astype(float),
        overwrite=True,
    )
    fits.writeto(
        input_dir / "noise_map.fits",
        case["noise"].astype(float),
        overwrite=True,
    )
    fits.writeto(
        input_dir / "psf.fits",
        normalize_psf(case["psf"]).astype(float),
        overwrite=True,
    )

    dataset = al.Imaging.from_fits(
        data_path=input_dir / "data.fits",
        psf_path=input_dir / "psf.fits",
        noise_map_path=input_dir / "noise_map.fits",
        pixel_scales=float(case["pixel_scale"]),
    )

    # PyAuto mask semantics: True = excluded.
    mask = al.Mask2D(
        mask=~np.asarray(case["fit_mask"], dtype=bool),
        pixel_scales=float(case["pixel_scale"]),
    )
    dataset = dataset.apply_mask(mask=mask)

    bulge = al.model_util.mge_model_from(
        mask_radius=float(settings["mask_radius_arcsec"]),
        total_gaussians=PAL_TOTAL_GAUSSIANS_PER_BASIS,
        gaussian_per_basis=PAL_NUMBER_OF_BASES,
        centre_prior_is_uniform=True,
        centre=tuple(settings["centre_arcsec_yx"]),
        centre_per_basis=False,
        use_spherical=False,
        sigma_min=float(settings["sigma_min_arcsec"]),
    )
    model = af.Collection(
        galaxies=af.Collection(
            lens=af.Model(
                al.Galaxy,
                redshift=0.5,
                bulge=bulge,
            )
        )
    )

    search = af.Nautilus(
        path_prefix=cache_dir / "autofit",
        name=f"PAL_{variant_name}",
        unique_tag=key,
        n_live=PAL_N_LIVE,
    )
    analysis = al.AnalysisImaging(
        dataset=dataset,
        use_jax=PAL_USE_JAX,
    )

    start = time.perf_counter()
    result = search.fit(
        model=model,
        analysis=analysis,
    )
    runtime = time.perf_counter() - start

    tracer = result.max_log_likelihood_tracer
    full_grid = al.Grid2D.uniform(
        shape_native=case["image"].shape,
        pixel_scales=float(case["pixel_scale"]),
    )
    intrinsic = native_array(
        tracer.image_2d_from(grid=full_grid)
    )
    convolved = fftconvolve(
        intrinsic,
        normalize_psf(case["psf"]),
        mode="same",
    )

    fit_mask = case["fit_mask"]
    residual = np.full_like(
        case["image"],
        np.nan,
        dtype=float,
    )
    residual[fit_mask] = (
        case["image"][fit_mask] - convolved[fit_mask]
    ) / case["noise"][fit_mask]

    out = {
        "backend": "pyautolens_mge",
        "variant": variant_name,
        "runtime_seconds": float(runtime),
        "intrinsic_model": intrinsic,
        "convolved_model": convolved,
        "normalized_residual": residual,
        "fit_mask": np.asarray(fit_mask, dtype=bool),
        "amplitude_peak": float(intrinsic.max()),
        "chi2_per_pixel": finite_chi2_per_pixel(
            case["image"],
            convolved,
            case["noise"],
            fit_mask,
        ),
        "geometry_bases": extract_pal_geometry(tracer),
        "sigma_min_pixels": sigma_min_pixels,
        "sigma_max_pixels": float(case["fit_radius_pixels"]),
        "cache_hit": False,
        "cache_key": key,
        "cache_dir": str(cache_dir),
    }
    save_fit_cache(cache_dir, out, metadata)
    return out


# ---------------------------------------------------------------------------
# Matched full-map SciPy 2x15 comparison
# ---------------------------------------------------------------------------


def build_two_basis(
    shape,
    center_yx,
    psf,
    q1,
    pa1,
    q2,
    pa2,
    sigmas,
):
    intrinsic = []
    for q, pa in [(q1, pa1), (q2, pa2)]:
        for sigma in sigmas:
            intrinsic.append(
                _elliptical_gaussian_unit_peak(
                    shape=shape,
                    center_yx=center_yx,
                    sigma_pixels=float(sigma),
                    axis_ratio=float(q),
                    angle_degrees=float(pa),
                )
            )
    intrinsic = np.stack(intrinsic)
    convolved = np.stack(
        [
            fftconvolve(component, psf, mode="same")
            for component in intrinsic
        ]
    )
    return intrinsic, convolved


def solve_positive(image, noise, mask, basis):
    design = basis[:, mask].T / noise[mask, None]
    target = image[mask] / noise[mask]
    n_components = basis.shape[0]
    solution = lsq_linear(
        design,
        target,
        bounds=(
            np.zeros(n_components),
            np.full(n_components, np.inf),
        ),
        method="trf",
        lsmr_tol="auto",
        max_iter=1000,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    coefficients = np.asarray(solution.x)
    model = np.tensordot(
        coefficients,
        basis,
        axes=(0, 0),
    )
    z = (image[mask] - model[mask]) / noise[mask]
    return coefficients, model, float(np.sum(z * z))


def fit_matched_scipy(case, variant):
    sigma_min = float(
        PAL_VARIANTS[variant]["sigma_min_pixels"]
    )
    sigma_max = float(case["fit_radius_pixels"])
    sigmas = np.geomspace(
        sigma_min,
        sigma_max,
        PAL_TOTAL_GAUSSIANS_PER_BASIS,
    )

    settings = {
        "variant": variant,
        "sigma_min_pixels": sigma_min,
        "sigma_max_pixels": sigma_max,
        "total_gaussians_per_basis": PAL_TOTAL_GAUSSIANS_PER_BASIS,
        "number_of_bases": PAL_NUMBER_OF_BASES,
        "centre_half_width_arcsec": FULL_MGE_CENTER_HALF_WIDTH_ARCSEC,
        "axis_ratio_min": FULL_MGE_AXIS_RATIO_MIN,
        "de_seed": SCIPY_DE_SEED,
        "de_maxiter": SCIPY_DE_MAXITER,
        "de_popsize": SCIPY_DE_POPSIZE,
        "de_tol": SCIPY_DE_TOL,
    }
    key, metadata = cache_key(
        case,
        "scipy_mge_2basis_matched",
        settings,
    )
    cache_dir = (
        CACHE_ROOT
        / case["name"]
        / "scipy_matched"
        / f"{variant}_{key}"
    )

    if not FORCE_REFIT:
        cached = load_fit_cache(cache_dir)
        if cached is not None:
            cached.update(
                cache_key=key,
                cache_dir=str(cache_dir),
            )
            return cached

    image = case["image"]
    noise = case["noise"]
    mask = case["fit_mask"]
    psf = normalize_psf(case["psf"])
    center_reference = np.asarray(case["center_yx"], float)
    half_width_pixels = (
        FULL_MGE_CENTER_HALF_WIDTH_ARCSEC / case["pixel_scale"]
    )
    memo = {}

    def evaluate(parameters, return_all=False):
        dy, dx, q1, pa1, q2, pa2 = map(float, parameters)
        center = (
            center_reference[0] + dy,
            center_reference[1] + dx,
        )
        memo_key = tuple(np.round(parameters, 7))
        if not return_all and memo_key in memo:
            return memo[memo_key]

        intrinsic_basis, convolved_basis = build_two_basis(
            image.shape,
            center,
            psf,
            q1,
            pa1,
            q2,
            pa2,
            sigmas,
        )
        coefficients, convolved, chi2 = solve_positive(
            image,
            noise,
            mask,
            convolved_basis,
        )

        if not return_all:
            memo[memo_key] = chi2
            return chi2

        intrinsic = np.tensordot(
            coefficients,
            intrinsic_basis,
            axes=(0, 0),
        )
        residual = np.full_like(
            image,
            np.nan,
            dtype=float,
        )
        residual[mask] = (
            image[mask] - convolved[mask]
        ) / noise[mask]
        return {
            "coefficients": coefficients,
            "intrinsic_model": intrinsic,
            "convolved_model": convolved,
            "normalized_residual": residual,
            "chi2": chi2,
            "center_yx": list(map(float, center)),
            "q1": q1,
            "pa1_deg": pa1 % 180.0,
            "q2": q2,
            "pa2_deg": pa2 % 180.0,
        }

    bounds = [
        (-half_width_pixels, half_width_pixels),
        (-half_width_pixels, half_width_pixels),
        (FULL_MGE_AXIS_RATIO_MIN, 1.0),
        (0.0, 180.0),
        (FULL_MGE_AXIS_RATIO_MIN, 1.0),
        (0.0, 180.0),
    ]

    start = time.perf_counter()
    optimum = differential_evolution(
        lambda parameters: evaluate(parameters),
        bounds=bounds,
        seed=SCIPY_DE_SEED,
        maxiter=SCIPY_DE_MAXITER,
        popsize=SCIPY_DE_POPSIZE,
        tol=SCIPY_DE_TOL,
        polish=True,
        workers=1,
        updating="immediate",
    )
    runtime = time.perf_counter() - start

    fit = evaluate(optimum.x, True)
    fit.update(
        {
            "backend": "scipy_mge_2basis_matched",
            "variant": variant,
            "runtime_seconds": float(runtime),
            "fit_mask": np.asarray(mask, dtype=bool),
            "amplitude_peak": float(
                fit["intrinsic_model"].max()
            ),
            "chi2_per_pixel": float(
                fit["chi2"] / mask.sum()
            ),
            "sigma_min_pixels": sigma_min,
            "sigma_max_pixels": sigma_max,
            "sigmas_pixels": sigmas,
            "optimizer_success": bool(optimum.success),
            "optimizer_message": str(optimum.message),
            "optimizer_nfev": int(optimum.nfev),
            "cache_hit": False,
            "cache_key": key,
            "cache_dir": str(cache_dir),
        }
    )
    save_fit_cache(cache_dir, fit, metadata)
    return fit


# ---------------------------------------------------------------------------
# Plotting / reporting
# ---------------------------------------------------------------------------


def save_figure(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", path)


def plot_stage1_inputs(case) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    panels = [
        (case["image"], "measurement"),
        (case["noise"], "noise sigma"),
        (case["valid_mask"].astype(float), "valid mask"),
        (case["arc_mask"].astype(float), "padded arc exclusion"),
        (case["fit_mask"].astype(float), "lens-light fit pixels"),
        (
            case["lens_light_truth"],
            "replay GT rendered to measurement grid",
        ),
    ]
    for ax, (array, title) in zip(axes.flat, panels):
        im = ax.imshow(array, origin="lower")
        ax.scatter(
            [case["center_yx"][1]],
            [case["center_yx"][0]],
            marker="+",
        )
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        "SLACS1627 real observation + exact substructure-replay host"
    )
    fig.tight_layout()
    save_figure(fig, OUTPUT_ROOT / "stage1_inputs.png")


def plot_grid_contract(case) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    panels = [
        (
            case["lens_light_truth_model"],
            "Replay GT: exact 128x128 model grid",
        ),
        (
            case["lens_light_truth"],
            "Replay GT: rendered 129x129 pre-PSF",
        ),
        (
            case["image"],
            "SLACS1627 observation 129x129",
        ),
    ]
    for ax, (array, title) in zip(axes, panels):
        im = ax.imshow(array, origin="lower")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(fig, OUTPUT_ROOT / "stage1_grid_contract.png")


def plot_pal_stage1(case, pal_results) -> None:
    fig, axes = plt.subplots(
        len(pal_results),
        4,
        figsize=(16, 4 * len(pal_results)),
        squeeze=False,
    )
    for row, (name, result) in enumerate(pal_results.items()):
        panels = [
            (
                result["intrinsic_model"],
                f"PAL-{name} pre-PSF",
            ),
            (
                result["convolved_model"],
                f"PAL-{name} post-PSF",
            ),
            (
                result["normalized_residual"],
                f"PAL-{name} residual / sigma",
            ),
            (
                result["intrinsic_model"]
                - case["lens_light_truth"],
                f"PAL-{name} pre-PSF - replay GT",
            ),
        ]
        for col, (array, title) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(array, origin="lower")
            ax.contour(
                case["arc_mask"],
                levels=[0.5],
                linewidths=1,
            )
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(fig, OUTPUT_ROOT / "stage1_pal_abc_models.png")


def plot_stage1_radial(
    case,
    current_central,
    pal_results,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    radius, profile, _ = radial_profile(
        case["lens_light_truth"],
        case["center_yx"],
        SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
        case["valid_mask"],
    )
    ax.plot(
        radius,
        profile,
        linewidth=3,
        label="substructure-replay lens-light GT",
    )

    radius, profile, _ = radial_profile(
        current_central["intrinsic_model"],
        case["center_yx"],
        SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
        case["valid_mask"],
    )
    ax.plot(
        radius,
        profile,
        label="current central SciPy MGE",
    )

    for name, result in pal_results.items():
        radius, profile, _ = radial_profile(
            result["intrinsic_model"],
            case["center_yx"],
            SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
            case["valid_mask"],
        )
        ax.plot(radius, profile, label=f"PAL-{name}")

    ax.axvspan(
        8,
        SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
        alpha=0.08,
        label="regularizer radial range",
    )
    ax.set_xlabel("radius [pixels]")
    ax.set_ylabel("mean intrinsic lens light")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(fig, OUTPUT_ROOT / "stage1_radial_profiles.png")


def interpolate_two_anchor(two_anchor, radius):
    r0, r1 = map(float, two_anchor["radii_pixels"])
    q0, q1 = map(float, two_anchor["axis_ratios"])
    p0, p1 = map(float, two_anchor["position_angles_deg"])
    t = np.clip(
        (np.asarray(radius) - r0) / max(r1 - r0, 1.0e-12),
        0.0,
        1.0,
    )
    return q0 + t * (q1 - q0), p0 + t * (p1 - p0)


def plot_two_anchor_geometry(two_anchor) -> None:
    radius = np.linspace(
        CURRENT_MGE_FIT_RADIUS_PIXELS,
        SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
        100,
    )
    q, pa = interpolate_two_anchor(two_anchor, radius)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(radius, q)
    axes[0].scatter(
        two_anchor["radii_pixels"],
        two_anchor["axis_ratios"],
    )
    axes[0].set(
        xlabel="radius [pixels]",
        ylabel="q",
        title="current two-anchor q(r)",
    )

    axes[1].plot(radius, pa)
    axes[1].scatter(
        two_anchor["radii_pixels"],
        two_anchor["position_angles_deg"],
    )
    axes[1].set(
        xlabel="radius [pixels]",
        ylabel="PA [deg]",
        title="current two-anchor PA(r)",
    )
    fig.tight_layout()
    save_figure(
        fig,
        OUTPUT_ROOT / "stage1_current_two_anchor_geometry.png",
    )


def stage1_score_table(case, current_central, pal_results):
    rows = [
        {
            "model": "current_central_scipy_8",
            "chi2_per_fit_pixel": current_central["chi2_per_pixel"],
            "runtime_s": np.nan,
            **truth_metrics(
                case,
                {
                    "intrinsic_model": current_central["intrinsic_model"],
                    "amplitude_peak": current_central["amplitude_peak"],
                },
                SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
            ),
        }
    ]
    for name, result in pal_results.items():
        rows.append(
            {
                "model": f"PAL-{name}",
                "chi2_per_fit_pixel": result["chi2_per_pixel"],
                "runtime_s": result.get(
                    "runtime_seconds",
                    np.nan,
                ),
                **truth_metrics(
                    case,
                    result,
                    SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
                ),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(
        OUTPUT_ROOT / "stage1_scores.csv",
        index=False,
    )
    print("\nStage-1 scores:")
    print(table.to_string(index=False))
    return table


def plot_matched_scipy_comparison(
    case,
    selected_variant,
    pal_result,
    scipy_result,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    items = [
        (
            pal_result["intrinsic_model"],
            f"PAL-{selected_variant}",
        ),
        (
            scipy_result["intrinsic_model"],
            "matched SciPy 2x15",
        ),
        (
            pal_result["intrinsic_model"]
            - scipy_result["intrinsic_model"],
            "PAL - SciPy",
        ),
        (
            pal_result["intrinsic_model"]
            - case["lens_light_truth"],
            "PAL - replay GT",
        ),
        (
            scipy_result["intrinsic_model"]
            - case["lens_light_truth"],
            "SciPy - replay GT",
        ),
        (
            case["arc_mask"].astype(float),
            "excluded arc",
        ),
    ]
    for ax, (array, title) in zip(axes.flat, items):
        im = ax.imshow(array, origin="lower")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(
        fig,
        OUTPUT_ROOT / "stage1_matched_scipy_comparison.png",
    )


def save_matched_scipy_scores(
    case,
    selected_variant,
    pal_result,
    scipy_result,
) -> None:
    table = pd.DataFrame(
        [
            {
                "model": f"PAL-{selected_variant}",
                "chi2_per_fit_pixel": pal_result["chi2_per_pixel"],
                "runtime_s": pal_result.get(
                    "runtime_seconds",
                    np.nan,
                ),
                **truth_metrics(
                    case,
                    pal_result,
                    SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
                ),
            },
            {
                "model": f"SciPy-2x15-{selected_variant}",
                "chi2_per_fit_pixel": scipy_result["chi2_per_pixel"],
                "runtime_s": scipy_result.get(
                    "runtime_seconds",
                    np.nan,
                ),
                **truth_metrics(
                    case,
                    scipy_result,
                    SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
                ),
            },
        ]
    )
    table.to_csv(
        OUTPUT_ROOT / "stage1_matched_scipy_scores.csv",
        index=False,
    )
    print("\nMatched PAL/SciPy scores:")
    print(table.to_string(index=False))
    return table


def plot_real_transfer(
    case,
    selected_variant,
    current_central,
    pal_result,
    matched_scipy,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    panels = [
        (case["image"], "measurement"),
        (
            pal_result["intrinsic_model"],
            f"PAL-{selected_variant} pre-PSF",
        ),
        (
            pal_result["convolved_model"],
            f"PAL-{selected_variant} post-PSF",
        ),
        (
            pal_result["normalized_residual"],
            "PAL residual / sigma",
        ),
        (
            case["arc_mask"].astype(float),
            "padded arc exclusion",
        ),
        (
            case["fit_mask"].astype(float),
            "fit pixels",
        ),
    ]
    for ax, (array, title) in zip(axes.flat, panels):
        im = ax.imshow(array, origin="lower")
        ax.contour(
            case["arc_mask"],
            levels=[0.5],
            linewidths=1,
        )
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    save_figure(
        fig,
        OUTPUT_ROOT / "slacs0946_transfer_diagnostics.png",
    )

    models = {
        "current central MGE": current_central["intrinsic_model"],
        f"PAL-{selected_variant}": pal_result["intrinsic_model"],
    }
    if matched_scipy is not None:
        models[f"SciPy-2x15-{selected_variant}"] = (
            matched_scipy["intrinsic_model"]
        )

    fig, ax = plt.subplots(figsize=(10, 6))
    for label, image in models.items():
        radius, profile, _ = radial_profile(
            image,
            case["center_yx"],
            SLACS0946_REGULARIZER_OUTER_RADIUS_PIXELS,
            case["valid_mask"],
        )
        ax.plot(radius, profile, label=label)
    ax.axvspan(
        8,
        SLACS0946_REGULARIZER_OUTER_RADIUS_PIXELS,
        alpha=0.08,
    )
    ax.set_xlabel("radius [pixels]")
    ax.set_ylabel("mean intrinsic lens light")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(
        fig,
        OUTPUT_ROOT / "slacs0946_transfer_radial_profiles.png",
    )


def save_real_transfer_scores(
    selected_variant,
    current_central,
    two_anchor,
    pal_result,
    matched_scipy,
) -> pd.DataFrame:
    rows = [
        {
            "model": "current_central_scipy_8",
            "chi2_per_fit_pixel": current_central["chi2_per_pixel"],
            "intrinsic_peak": current_central["amplitude_peak"],
            "peak_vs_current_central": 1.0,
            "runtime_s": np.nan,
        },
        {
            "model": f"PAL-{selected_variant}",
            "chi2_per_fit_pixel": pal_result["chi2_per_pixel"],
            "intrinsic_peak": pal_result["amplitude_peak"],
            "peak_vs_current_central": (
                pal_result["amplitude_peak"]
                / current_central["amplitude_peak"]
            ),
            "runtime_s": pal_result.get(
                "runtime_seconds",
                np.nan,
            ),
        },
    ]
    if matched_scipy is not None:
        rows.append(
            {
                "model": f"SciPy-2x15-{selected_variant}",
                "chi2_per_fit_pixel": (
                    matched_scipy["chi2_per_pixel"]
                ),
                "intrinsic_peak": matched_scipy["amplitude_peak"],
                "peak_vs_current_central": (
                    matched_scipy["amplitude_peak"]
                    / current_central["amplitude_peak"]
                ),
                "runtime_s": matched_scipy.get(
                    "runtime_seconds",
                    np.nan,
                ),
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv(
        OUTPUT_ROOT / "slacs0946_transfer_scores.csv",
        index=False,
    )

    geometry = {
        "current_two_anchor": two_anchor,
        "pal_geometry_bases": pal_result.get(
            "geometry_bases",
            [],
        ),
    }
    (
        OUTPUT_ROOT / "slacs0946_geometry.json"
    ).write_text(
        json.dumps(geometry, indent=2, default=str)
    )

    print("\nSLACS0946 transfer scores:")
    print(table.to_string(index=False))
    return table



def auto_select_pal_variant(
    stage1_scores: pd.DataFrame,
    geometry_scores: pd.DataFrame,
):
    """
    Pick one A/B/C candidate for downstream tests.

    Each PAL is ranked separately for every metric and the ranks are combined
    with fixed scientific-priority weights. Raw values with different units
    are never summed directly.

    This chooses only the candidate carried into the mock / matched-SciPy /
    SLACS0946 stages. Final production replacement decisions are made later
    using all evidence.
    """
    phot = stage1_scores[
        stage1_scores["model"].astype(str).str.startswith("PAL-")
    ].copy()
    geom = geometry_scores[
        geometry_scores["model"].astype(str).str.startswith("PAL-")
    ].copy()

    merged = phot.merge(
        geom[["model", "q_mae", "pa_mae_deg"]],
        on="model",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(PAL_VARIANTS):
        raise RuntimeError(
            f"Expected {len(PAL_VARIANTS)} PAL candidates, got {len(merged)}"
        )

    merged["variant"] = merged["model"].str.replace("PAL-", "", regex=False)
    merged["auto_selection_score"] = 0.0
    total_weight = float(sum(AUTO_SELECTION_RANK_WEIGHTS.values()))

    for metric, weight in AUTO_SELECTION_RANK_WEIGHTS.items():
        if metric not in merged.columns:
            raise KeyError(f"Missing auto-selection metric: {metric}")

        values = pd.to_numeric(merged[metric], errors="coerce")
        numeric = values.to_numpy(dtype=float)
        finite = np.isfinite(numeric)
        if not finite.any():
            raise RuntimeError(
                f"Auto-selection metric has no finite PAL values: {metric}"
            )

        worst = float(np.max(numeric[finite]))
        penalty = max(abs(worst), 1.0)
        safe = values.where(np.isfinite(values), worst + penalty)
        ranks = safe.rank(method="average", ascending=True)

        merged[f"rank_{metric}"] = ranks
        merged["auto_selection_score"] += float(weight) * ranks

    merged["auto_selection_score"] /= total_weight
    merged = merged.sort_values(
        [
            "auto_selection_score",
            "arc_hidden_rel_rmse",
            "regularizer_region_rel_rmse",
            "radial_profile_rel_rmse",
            "q_mae",
            "pa_mae_deg",
            "peak_abs_rel_error_model_grid",
            "chi2_per_fit_pixel",
            "variant",
        ],
        kind="stable",
    ).reset_index(drop=True)

    selected = str(merged.iloc[0]["variant"])
    if selected not in PAL_VARIANTS:
        raise RuntimeError(f"Invalid automatic PAL selection: {selected}")

    csv_path = OUTPUT_ROOT / "pal_auto_selection.csv"
    json_path = OUTPUT_ROOT / "pal_auto_selection.json"
    merged.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(
            {
                "selected_variant": selected,
                "selection_method": "weighted_rank_lower_is_better",
                "rank_weights": AUTO_SELECTION_RANK_WEIGHTS,
                "ranking": merged.to_dict(orient="records"),
                "note": (
                    "This is the carry-forward selection only. Final production "
                    "replacement decisions use the mock and transfer evidence too."
                ),
            },
            indent=2,
            default=str,
        )
    )

    print("\nAutomatic PAL carry-forward ranking:")
    print(
        merged[
            [
                "variant",
                "auto_selection_score",
                "arc_hidden_rel_rmse",
                "regularizer_region_rel_rmse",
                "radial_profile_rel_rmse",
                "q_mae",
                "pa_mae_deg",
                "peak_abs_rel_error_model_grid",
                "chi2_per_fit_pixel",
            ]
        ].to_string(index=False)
    )
    print("Automatic carry-forward PAL:", selected)
    print("Saved:", csv_path)
    print("Saved:", json_path)
    return selected, merged


# ---------------------------------------------------------------------------
# Explicit replacement recommendations
# ---------------------------------------------------------------------------


def dataframe_row(table, model):
    rows = table.loc[table["model"] == model]
    if len(rows) != 1:
        raise KeyError(f"Expected one row for {model!r}, got {len(rows)}")
    return rows.iloc[0]


def improvement_ratio(candidate, baseline):
    candidate = float(candidate)
    baseline = float(baseline)
    if not np.isfinite(candidate) or not np.isfinite(baseline):
        return np.nan
    eps = 1.0e-12
    if abs(baseline) <= eps:
        return 1.0 if abs(candidate) <= eps else np.inf
    return candidate / baseline


def classify_pairwise(replay_ratio, mock_ratio=None, *, extra_good=True, extra_bad=False):
    if extra_bad:
        return "KEEP_CURRENT"
    ratios = [replay_ratio]
    if mock_ratio is not None and np.isfinite(mock_ratio):
        ratios.append(mock_ratio)
    if any(np.isfinite(r) and r >= DECISION_CLEAR_WORSE_RATIO for r in ratios):
        return "KEEP_CURRENT"
    if all(np.isfinite(r) and r <= DECISION_CLEAR_IMPROVEMENT_RATIO for r in ratios) and extra_good:
        has_valid_mock = mock_ratio is not None and np.isfinite(mock_ratio)
        return "REPLACE_CURRENT" if has_valid_mock else "PROMISING_REQUIRES_MOCK"
    return "INCONCLUSIVE"


def build_replacement_recommendations(
    selected_variant,
    stage1_scores,
    stage1_geometry_scores,
    pal_results,
    *,
    mock_scores=None,
    mock_geometry_scores=None,
    matched_stage1_scores=None,
    real_transfer_scores=None,
):
    current = dataframe_row(stage1_scores, "current_central_scipy_8")
    pal = dataframe_row(stage1_scores, f"PAL-{selected_variant}")

    pal_peaks = np.asarray(
        [pal_results[name]["amplitude_peak"] for name in sorted(PAL_VARIANTS)],
        dtype=np.float64,
    )
    peak_spread = float(
        (np.max(pal_peaks) - np.min(pal_peaks))
        / max(float(np.median(pal_peaks)), 1.0e-12)
    )

    amp_replay_ratio = improvement_ratio(
        pal["peak_abs_rel_error_model_grid"],
        current["peak_abs_rel_error_model_grid"],
    )
    amp_mock_ratio = None
    mock_pal_peak_error = None
    if mock_scores is not None:
        mock_current = dataframe_row(mock_scores, "current_central_scipy_8")
        mock_pal = dataframe_row(mock_scores, f"PAL-{selected_variant}")
        amp_mock_ratio = improvement_ratio(
            mock_pal["peak_abs_rel_error_model_grid"],
            mock_current["peak_abs_rel_error_model_grid"],
        )
        mock_pal_peak_error = float(
            mock_pal["peak_abs_rel_error_model_grid"]
        )

    amplitude_decision = classify_pairwise(
        amp_replay_ratio,
        amp_mock_ratio,
        extra_good=(
            peak_spread <= DECISION_PAL_PEAK_SPREAD_GOOD
            and (
                mock_pal_peak_error is None
                or mock_pal_peak_error <= DECISION_MOCK_ABS_PEAK_ERROR_GOOD
            )
        ),
        extra_bad=(peak_spread >= DECISION_PAL_PEAK_SPREAD_BAD),
    )

    radial_replay_ratio = improvement_ratio(
        pal["radial_profile_rel_rmse"],
        current["radial_profile_rel_rmse"],
    )
    radial_mock_ratio = None
    if mock_scores is not None:
        mock_current = dataframe_row(mock_scores, "current_central_scipy_8")
        mock_pal = dataframe_row(mock_scores, f"PAL-{selected_variant}")
        radial_mock_ratio = improvement_ratio(
            mock_pal["radial_profile_rel_rmse"],
            mock_current["radial_profile_rel_rmse"],
        )
    radial_classification = classify_pairwise(
        radial_replay_ratio,
        radial_mock_ratio,
    )
    radial_decision = {
        "REPLACE_CURRENT": "PROMOTE_PAL_EXTERNAL_REFERENCE",
        "PROMISING_REQUIRES_MOCK": (
            "PROMISING_EXTERNAL_REFERENCE_REQUIRES_MOCK"
        ),
        "KEEP_CURRENT": "DO_NOT_PROMOTE_PAL_EXTERNAL_REFERENCE",
        "INCONCLUSIVE": "INCONCLUSIVE",
    }[radial_classification]

    geom_current = dataframe_row(stage1_geometry_scores, "current_two_anchor")
    geom_pal = dataframe_row(stage1_geometry_scores, f"PAL-{selected_variant}")
    q_replay_ratio = improvement_ratio(geom_pal["q_mae"], geom_current["q_mae"])
    pa_replay_ratio = improvement_ratio(
        geom_pal["pa_mae_deg"], geom_current["pa_mae_deg"]
    )
    q_mock_ratio = None
    pa_mock_ratio = None
    if mock_geometry_scores is not None:
        mock_geom_current = dataframe_row(
            mock_geometry_scores, "current_two_anchor"
        )
        mock_geom_pal = dataframe_row(
            mock_geometry_scores, f"PAL-{selected_variant}"
        )
        q_mock_ratio = improvement_ratio(
            mock_geom_pal["q_mae"], mock_geom_current["q_mae"]
        )
        pa_mock_ratio = improvement_ratio(
            mock_geom_pal["pa_mae_deg"], mock_geom_current["pa_mae_deg"]
        )

    geometry_bad = any(
        np.isfinite(value) and value >= DECISION_CLEAR_WORSE_RATIO
        for value in [q_replay_ratio, pa_replay_ratio, q_mock_ratio, pa_mock_ratio]
        if value is not None
    )
    geometry_good_values = [q_replay_ratio, pa_replay_ratio]
    if q_mock_ratio is not None:
        geometry_good_values += [q_mock_ratio, pa_mock_ratio]
    geometry_good = all(
        np.isfinite(value) and value <= DECISION_CLEAR_IMPROVEMENT_RATIO
        for value in geometry_good_values
    )
    if geometry_bad:
        geometry_decision = "KEEP_CURRENT"
    elif geometry_good:
        geometry_decision = (
            "REPLACE_CURRENT"
            if mock_geometry_scores is not None
            else "PROMISING_REQUIRES_MOCK"
        )
    else:
        geometry_decision = "INCONCLUSIVE"

    backend_decision = "NOT_EVALUATED"
    backend_detail = {}
    if matched_stage1_scores is not None:
        pal_match = dataframe_row(
            matched_stage1_scores, f"PAL-{selected_variant}"
        )
        scipy_match = dataframe_row(
            matched_stage1_scores, f"SciPy-2x15-{selected_variant}"
        )
        metric_names = [
            "arc_hidden_rel_rmse",
            "regularizer_region_rel_rmse",
            "radial_profile_rel_rmse",
        ]
        pal_better = 0
        scipy_better = 0
        for metric in metric_names:
            p = float(pal_match[metric])
            s = float(scipy_match[metric])
            if p <= 0.95 * s:
                pal_better += 1
            elif s <= 0.95 * p:
                scipy_better += 1
        if pal_better >= 2:
            backend_decision = "PYAUTOLENS_ADDS_MEASURABLE_VALUE"
        elif scipy_better >= 2:
            backend_decision = "MATCHED_SCIPY_IS_AS_GOOD_OR_BETTER"
        else:
            backend_decision = "MODEL_BASIS_DOMINATES_BACKEND_DIFFERENCE_SMALL"
        backend_detail = {
            "pal_better_metric_count": pal_better,
            "scipy_better_metric_count": scipy_better,
        }

    transfer = {}
    if real_transfer_scores is not None:
        real_pal = dataframe_row(real_transfer_scores, f"PAL-{selected_variant}")
        transfer = {
            "slacs0946_peak_vs_current_central": float(
                real_pal["peak_vs_current_central"]
            ),
            "slacs0946_chi2_per_fit_pixel": float(
                real_pal["chi2_per_fit_pixel"]
            ),
        }

    return {
        "selected_pal_variant": selected_variant,
        "amplitude_amp_b": {
            "decision": amplitude_decision,
            "replay_candidate_over_current_error_ratio": amp_replay_ratio,
            "mock_candidate_over_current_error_ratio": amp_mock_ratio,
            "pal_abc_peak_fractional_spread": peak_spread,
            "note": (
                "Replace the compact amplitude MGE only if the full-map peak is "
                "both more accurate and stable; the replay host is pseudo-GT, so "
                "the mock is required for a final REPLACE_CURRENT classification."
            ),
        },
        "radial_reference": {
            "decision": radial_decision,
            "replay_candidate_over_current_central_radial_error_ratio": (
                radial_replay_ratio
            ),
            "mock_candidate_over_current_central_radial_error_ratio": (
                radial_mock_ratio
            ),
            "note": (
                "This judges PAL as an external radial-reference candidate against "
                "the compact-MGE image. It does not claim that the current dynamic "
                "self-derived regularizer baseline has been directly benchmarked."
            ),
        },
        "ellipticity_pa_geometry": {
            "decision": geometry_decision,
            "replay_q_error_ratio": q_replay_ratio,
            "replay_pa_error_ratio": pa_replay_ratio,
            "mock_q_error_ratio": q_mock_ratio,
            "mock_pa_error_ratio": pa_mock_ratio,
            "note": (
                "q(r)/PA(r) are compared from local rendered-image isophote fits "
                "at 12,20,28,36 pixels, not from raw PAL basis parameters."
            ),
        },
        "backend": {
            "decision": backend_decision,
            **backend_detail,
        },
        "real_transfer_sanity": transfer,
    }


def save_replacement_recommendations(recommendations) -> None:
    json_path = OUTPUT_ROOT / "replacement_recommendations.json"
    json_path.write_text(json.dumps(recommendations, indent=2, default=str))

    lines = [
        "PyAutoLens lens-light replacement evaluation",
        "===========================================",
        f"Selected PAL: {recommendations['selected_pal_variant']}",
        "",
        "Amplitude / amp_b:",
        f"  {recommendations['amplitude_amp_b']['decision']}",
        "",
        "External radial reference:",
        f"  {recommendations['radial_reference']['decision']}",
        "",
        "Ellipticity / PA geometry:",
        f"  {recommendations['ellipticity_pa_geometry']['decision']}",
        "",
        "PyAutoLens vs matched SciPy backend:",
        f"  {recommendations['backend']['decision']}",
        "",
        "See replacement_recommendations.json for metric ratios and caveats.",
    ]
    text_path = OUTPUT_ROOT / "replacement_recommendations.txt"
    text_path.write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print("Saved:", json_path)
    print("Saved:", text_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "One-shot PyAutoLens lens-light decision experiment. "
            "The complete evaluation is the default."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help=(
            "strong-lensing-sampling repository root. "
            "Defaults to the parent of notebooks/."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for figures/CSVs/JSON. Default: "
            "<repo>/results/notebook_outputs/"
            "pyautolens_lens_light_fit_review"
        ),
    )
    parser.add_argument(
        "--selected-pal",
        choices=sorted(PAL_VARIANTS),
        default=None,
        help=(
            "Optional carry-forward override. If omitted, A/B/C are ranked "
            "automatically after Stage 1."
        ),
    )
    parser.add_argument(
        "--stage1-only",
        action="store_true",
        help=(
            "Stop after PAL-A/B/C evaluation and automatic selection. "
            "Without this flag all downstream tests run in the same job."
        ),
    )

    # Advanced partial-stage flags are retained for debugging. In normal
    # one-shot mode these are all enabled automatically after PAL selection.
    parser.add_argument("--run-matched-scipy", action="store_true")
    parser.add_argument("--run-mock", action="store_true")
    parser.add_argument("--run-matched-scipy-mock", action="store_true")
    parser.add_argument(
        "--full-evaluation",
        action="store_true",
        help=(
            "Compatibility flag; full evaluation is already the default "
            "unless --stage1-only is supplied."
        ),
    )
    parser.add_argument("--run-real-transfer", action="store_true")
    parser.add_argument("--run-matched-scipy-real", action="store_true")
    parser.add_argument(
        "--force-refit",
        action="store_true",
        help="Ignore exact-content PAL/SciPy caches.",
    )
    return parser.parse_args()


def main() -> int:
    global REPO_ROOT, CACHE_ROOT, OUTPUT_ROOT, FORCE_REFIT

    args = parse_args()
    REPO_ROOT = args.repo_root.expanduser().resolve()
    CACHE_ROOT = (
        REPO_ROOT
        / "results"
        / "notebook_cache"
        / "pyautolens_lens_light_fit_review"
    )
    OUTPUT_ROOT = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (
            REPO_ROOT
            / "results"
            / "notebook_outputs"
            / "pyautolens_lens_light_fit_review"
        )
    )
    FORCE_REFIT = bool(args.force_refit)

    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    configure_repository_imports(REPO_ROOT)
    configure_pyautolens()
    print_environment()

    if not HAVE_PYAUTOLENS:
        raise RuntimeError(
            "PyAutoLens environment is required for this script: "
            + repr(PYAUTOLENS_IMPORT_ERROR)
        )

    run_metadata = {
        "repo_root": str(REPO_ROOT),
        "cache_root": str(CACHE_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "selected_pal_requested": args.selected_pal,
        "run_matched_scipy": args.run_matched_scipy,
        "run_real_transfer": args.run_real_transfer,
        "run_matched_scipy_real": args.run_matched_scipy_real,
        "run_mock": args.run_mock,
        "run_matched_scipy_mock": args.run_matched_scipy_mock,
        "full_evaluation_requested": args.full_evaluation,
        "force_refit": FORCE_REFIT,
        "pal_variants": PAL_VARIANTS,
        "pal_gaussians_per_basis": PAL_TOTAL_GAUSSIANS_PER_BASIS,
        "pal_number_of_bases": PAL_NUMBER_OF_BASES,
        "pal_n_live": PAL_N_LIVE,
        "slacs1627_replay_lens_light_gt": str(
            SUBSTRUCTURE_REPLAY_LENS_LIGHT_GT_PATH
        ),
    }
    (OUTPUT_ROOT / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True)
    )

    # ------------------------------------------------------------------
    # Stage 1
    # ------------------------------------------------------------------
    replay_case = load_slacs1627_case()
    print("\nSLACS1627 measurement shape:", replay_case["image"].shape)
    print(
        "Replay lens-light model-grid shape:",
        replay_case["lens_light_truth_model"].shape,
    )
    print(
        "Replay lens-light measurement-grid shape:",
        replay_case["lens_light_truth"].shape,
    )
    print(
        "Replay GT original model-grid peak:",
        float(replay_case["lens_light_truth_model"].max()),
    )

    plot_grid_contract(replay_case)
    plot_stage1_inputs(replay_case)

    replay_current_central, replay_current_two_anchor = (
        current_baselines(
            replay_case,
            SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
        )
    )
    print(
        "Current central MGE peak:",
        replay_current_central["amplitude_peak"],
    )
    print(
        "Current central MGE chi2/N:",
        replay_current_central["chi2_per_pixel"],
    )
    print(
        "Current two-anchor geometry:",
        json.dumps(
            replay_current_two_anchor,
            indent=2,
            default=str,
        ),
    )
    plot_two_anchor_geometry(replay_current_two_anchor)

    pal_replay_results = {}
    for variant_name in PAL_VARIANTS:
        print(f"\n=== PAL-{variant_name} ===")
        result = fit_pal(
            replay_case,
            variant_name,
        )
        pal_replay_results[variant_name] = result
        print(
            "cache_hit=",
            result.get("cache_hit"),
            " runtime_s=",
            result.get("runtime_seconds"),
            " chi2/N=",
            result["chi2_per_pixel"],
            " peak=",
            result["amplitude_peak"],
        )
        print(
            "geometry=",
            json.dumps(
                result.get("geometry_bases", []),
                default=str,
            ),
        )

    plot_pal_stage1(
        replay_case,
        pal_replay_results,
    )
    replay_score_table = stage1_score_table(
        replay_case,
        replay_current_central,
        pal_replay_results,
    )
    plot_stage1_radial(
        replay_case,
        replay_current_central,
        pal_replay_results,
    )

    stage1_geometry_scores, stage1_geometry_profiles = geometry_evaluation(
        replay_case,
        replay_current_central,
        replay_current_two_anchor,
        {
            f"PAL-{name}": result["intrinsic_model"]
            for name, result in pal_replay_results.items()
        },
        prefix="stage1",
    )

    auto_selected_pal, auto_selection_table = auto_select_pal_variant(
        replay_score_table,
        stage1_geometry_scores,
    )

    if args.selected_pal is None:
        args.selected_pal = auto_selected_pal
        selection_source = "automatic_weighted_rank"
    else:
        selection_source = "user_override"
        print(
            "\nUser carry-forward override:",
            args.selected_pal,
            "(automatic ranking selected",
            auto_selected_pal + ")",
        )

    # The default is a complete evaluation in this same process.
    if not args.stage1_only:
        args.run_matched_scipy = True
        args.run_mock = True
        args.run_matched_scipy_mock = True
        args.run_real_transfer = True
        args.run_matched_scipy_real = True

    if args.run_matched_scipy_mock:
        args.run_mock = True
    if args.run_matched_scipy_real:
        args.run_real_transfer = True

    run_metadata.update(
        {
            "selected_pal": args.selected_pal,
            "automatic_selected_pal": auto_selected_pal,
            "selection_source": selection_source,
            "stage1_only": args.stage1_only,
            "run_matched_scipy": args.run_matched_scipy,
            "run_mock": args.run_mock,
            "run_matched_scipy_mock": args.run_matched_scipy_mock,
            "run_real_transfer": args.run_real_transfer,
            "run_matched_scipy_real": args.run_matched_scipy_real,
            "full_evaluation_effective": not args.stage1_only,
        }
    )
    (OUTPUT_ROOT / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True)
    )

    replay_matched_scipy = None
    matched_stage1_score_table = None
    if args.run_matched_scipy:
        replay_matched_scipy = fit_matched_scipy(
            replay_case,
            args.selected_pal,
        )
        matched_stage1_score_table = save_matched_scipy_scores(
            replay_case,
            args.selected_pal,
            pal_replay_results[args.selected_pal],
            replay_matched_scipy,
        )
        plot_matched_scipy_comparison(
            replay_case,
            args.selected_pal,
            pal_replay_results[args.selected_pal],
            replay_matched_scipy,
        )

    # ------------------------------------------------------------------
    # Controlled mock: selected PAL only, never another A/B/C sweep.
    # ------------------------------------------------------------------
    mock_score_table = None
    mock_geometry_scores = None
    mock_matched_scipy = None
    mock_pal = None
    if args.run_mock:
        mock_case = load_controlled_mock_case()
        plot_mock_inputs(mock_case)
        mock_current_central, mock_current_two_anchor = current_baselines(
            mock_case,
            SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
        )
        mock_pal = fit_pal(mock_case, args.selected_pal)
        if args.run_matched_scipy_mock:
            mock_matched_scipy = fit_matched_scipy(
                mock_case,
                args.selected_pal,
            )

        mock_rows = [
            {
                "model": "current_central_scipy_8",
                "chi2_per_fit_pixel": mock_current_central["chi2_per_pixel"],
                "runtime_s": np.nan,
                **truth_metrics(
                    mock_case,
                    {
                        "intrinsic_model": mock_current_central["intrinsic_model"],
                        "amplitude_peak": mock_current_central["amplitude_peak"],
                    },
                    SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
                ),
            },
            {
                "model": f"PAL-{args.selected_pal}",
                "chi2_per_fit_pixel": mock_pal["chi2_per_pixel"],
                "runtime_s": mock_pal.get("runtime_seconds", np.nan),
                **truth_metrics(
                    mock_case,
                    mock_pal,
                    SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
                ),
            },
        ]
        if mock_matched_scipy is not None:
            mock_rows.append(
                {
                    "model": f"SciPy-2x15-{args.selected_pal}",
                    "chi2_per_fit_pixel": mock_matched_scipy["chi2_per_pixel"],
                    "runtime_s": mock_matched_scipy.get(
                        "runtime_seconds", np.nan
                    ),
                    **truth_metrics(
                        mock_case,
                        mock_matched_scipy,
                        SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
                    ),
                }
            )
        mock_score_table = pd.DataFrame(mock_rows)
        mock_score_table.to_csv(OUTPUT_ROOT / "mock_scores.csv", index=False)
        print("\nControlled mock scores:")
        print(mock_score_table.to_string(index=False))

        mock_named_images = {
            f"PAL-{args.selected_pal}": mock_pal["intrinsic_model"],
        }
        if mock_matched_scipy is not None:
            mock_named_images[f"SciPy-2x15-{args.selected_pal}"] = (
                mock_matched_scipy["intrinsic_model"]
            )
        mock_geometry_scores, _ = geometry_evaluation(
            mock_case,
            mock_current_central,
            mock_current_two_anchor,
            mock_named_images,
            prefix="mock",
        )

        fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
        mock_panels = [
            (mock_case["lens_light_truth"], "mock truth"),
            (mock_pal["intrinsic_model"], f"PAL-{args.selected_pal}"),
            (
                mock_pal["intrinsic_model"] - mock_case["lens_light_truth"],
                "PAL - truth",
            ),
            (mock_pal["normalized_residual"], "PAL residual / sigma"),
        ]
        for ax, (array, title) in zip(axes, mock_panels):
            im = ax.imshow(array, origin="lower")
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        save_figure(fig, OUTPUT_ROOT / "mock_selected_pal_diagnostics.png")

    # ------------------------------------------------------------------
    # Stage 2
    # ------------------------------------------------------------------
    real_current_central = None
    real_current_two_anchor = None
    real_pal = None
    real_matched_scipy = None
    real_score_table = None

    if args.run_real_transfer:
        real_case = load_slacs0946_case()
        (
            real_current_central,
            real_current_two_anchor,
        ) = current_baselines(
            real_case,
            SLACS0946_REGULARIZER_OUTER_RADIUS_PIXELS,
        )
        real_pal = fit_pal(
            real_case,
            args.selected_pal,
        )

        if args.run_matched_scipy_real:
            real_matched_scipy = fit_matched_scipy(
                real_case,
                args.selected_pal,
            )

        real_score_table = save_real_transfer_scores(
            args.selected_pal,
            real_current_central,
            real_current_two_anchor,
            real_pal,
            real_matched_scipy,
        )
        plot_real_transfer(
            real_case,
            args.selected_pal,
            real_current_central,
            real_pal,
            real_matched_scipy,
        )

    # ------------------------------------------------------------------
    # Machine-readable summary
    # ------------------------------------------------------------------
    report = {
        "selected_pal_variant": args.selected_pal,
        "automatic_selected_pal_variant": auto_selected_pal,
        "selection_source": selection_source,
        "auto_selection_ranking": auto_selection_table.to_dict(
            orient="records"
        ),
        "stage1_scores": replay_score_table.to_dict(
            orient="records"
        ),
        "current_replay_two_anchor_geometry": (
            replay_current_two_anchor
        ),
        "stage1_geometry_scores": (
            stage1_geometry_scores.to_dict(orient="records")
            if stage1_geometry_scores is not None
            else []
        ),
    }
    if args.selected_pal is not None:
        selected = pal_replay_results[args.selected_pal]
        report["selected_pal_stage1_metrics"] = truth_metrics(
            replay_case,
            selected,
            SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
        )
        report["selected_pal_stage1_fit"] = {
            "chi2_per_pixel": selected["chi2_per_pixel"],
            "amplitude_peak": selected["amplitude_peak"],
            "geometry_bases": selected.get(
                "geometry_bases",
                [],
            ),
            "cache_key": selected.get("cache_key"),
        }

    if replay_matched_scipy is not None:
        report["matched_scipy_stage1_metrics"] = truth_metrics(
            replay_case,
            replay_matched_scipy,
            SLACS1627_REGULARIZER_OUTER_RADIUS_PIXELS,
        )

    if real_pal is not None:
        report["slacs0946_transfer"] = {
            "pal_chi2_per_pixel": real_pal["chi2_per_pixel"],
            "pal_peak": real_pal["amplitude_peak"],
            "current_central_peak": (
                real_current_central["amplitude_peak"]
            ),
            "pal_peak_over_current_central": (
                real_pal["amplitude_peak"]
                / real_current_central["amplitude_peak"]
            ),
            "pal_geometry_bases": real_pal.get(
                "geometry_bases",
                [],
            ),
            "current_two_anchor_geometry": (
                real_current_two_anchor
            ),
            "scores": (
                real_score_table.to_dict(orient="records")
                if real_score_table is not None
                else []
            ),
        }

    recommendations = None
    if args.selected_pal is not None:
        recommendations = build_replacement_recommendations(
            args.selected_pal,
            replay_score_table,
            stage1_geometry_scores,
            pal_replay_results,
            mock_scores=mock_score_table,
            mock_geometry_scores=mock_geometry_scores,
            matched_stage1_scores=matched_stage1_score_table,
            real_transfer_scores=real_score_table,
        )
        report["replacement_recommendations"] = recommendations
        save_replacement_recommendations(recommendations)

    if mock_score_table is not None:
        report["controlled_mock"] = {
            "scores": mock_score_table.to_dict(orient="records"),
            "geometry_scores": (
                mock_geometry_scores.to_dict(orient="records")
                if mock_geometry_scores is not None
                else []
            ),
            "mock_seed": MOCK_RANDOM_SEED,
            "mock_source_arc_peak": MOCK_SOURCE_ARC_PEAK,
        }

    summary_path = OUTPUT_ROOT / "decision_summary.json"
    summary_path.write_text(
        json.dumps(
            report,
            indent=2,
            default=str,
        )
    )
    print("\nSaved:", summary_path)

    print("\nDecision order for PAL-A/B/C:")
    print("  1. arc_hidden_rel_rmse")
    print("  2. regularizer_region_rel_rmse")
    print("  3. effective q(r) / PA(r) errors at 12,20,28,36 pixels")
    print("  4. intrinsic smoothness / morphology diagnostics")
    print("  5. peak_abs_rel_error_model_grid if considering amp_b")
    print("  6. chi2_per_fit_pixel as a sanity check")
    print(
        "\nOne-shot evaluation complete. "
        f"Carry-forward PAL={args.selected_pal} "
        f"(selection source: {selection_source}). "
        "See pal_auto_selection.csv/json for the A/B/C ranking and "
        "replacement_recommendations.txt/json for the final decisions."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
