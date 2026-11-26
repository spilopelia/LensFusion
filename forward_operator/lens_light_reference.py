"""Cached full-map lens-light reference fitting and exact persisted-reference reuse.

The expensive full-map fit is an observation-dataset property, not an inference-run property.
A configured backend is therefore fit once (or loaded from an exact-content
cache beside the observation data) and materialized into the existing coherent
external-lens-light reference representation.  PyAutoLens is the default
backend; the matched full-map SciPy MGE is an explicit alternative, never a
runtime fallback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import tempfile
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from utils.plot_orientation import imshow_tensor
from utils.runtime_profiler import profile_mge_operation, profile_mge_preparation
import torch
from scipy.optimize import differential_evolution, lsq_linear, minimize
from scipy.signal import fftconvolve

from .lens_light_fit_mask import select_foreground_light_fit_mask, validate_core_admission_mode

from .lens_light_geometry import (
    CANONICAL_LENS_LIGHT_PA_CONVENTION,
    MGE_PA_CONVENTION,
    mge_pa_to_image_row_pa,
)
from .lens_light_mge import _elliptical_gaussian_unit_peak


FIT_MODEL_SCHEMA_VERSION = 1
REFERENCE_DERIVED_SCHEMA_VERSION = 7
REFERENCE_DIAGNOSTIC_SCHEMA_VERSION = 3
REFERENCE_DIAGNOSTIC_PLOTS = (
    "fit_overview.png",
    "radial_profile.png",
    "geometry_profile.png",
    "geometry_overlay.png",
)
CACHE_ROOT_NAME = "lens_light_fit_cache"

DEFAULT_BACKEND = "pyautolens_mge"
DEFAULT_CACHE_POLICY = "reuse_or_fit"
DEFAULT_SIGMA_MIN_PIXELS = 1.0
DEFAULT_GAUSSIANS_PER_BASIS = 15
DEFAULT_NUM_BASES = 2
DEFAULT_N_LIVE = 75
DEFAULT_CENTER_HALF_WIDTH_ARCSEC = 0.1
DEFAULT_AXIS_RATIO_MIN = 0.2
DEFAULT_FIT_EDGE_MARGIN_PIXELS = 2.0
DEFAULT_GEOMETRY_RADII_ARCSEC = (0.6, 1.0, 1.4, 1.8)
DEFAULT_SCIPY_SEED = 17
DEFAULT_SCIPY_MAXITER = 35
DEFAULT_SCIPY_POPSIZE = 8
DEFAULT_SCIPY_TOL = 1.0e-5


@dataclass(frozen=True)
class LensLightReferenceFitConfig:
    enabled: bool = False
    backend: str = DEFAULT_BACKEND
    cache_policy: str = DEFAULT_CACHE_POLICY
    arc_mask_path: Optional[str] = None
    persisted_reference_path: Optional[str] = None
    sigma_min_pixels: float = DEFAULT_SIGMA_MIN_PIXELS
    gaussians_per_basis: int = DEFAULT_GAUSSIANS_PER_BASIS
    num_bases: int = DEFAULT_NUM_BASES
    n_live: int = DEFAULT_N_LIVE
    scipy_center_half_width_arcsec: float = DEFAULT_CENTER_HALF_WIDTH_ARCSEC
    scipy_axis_ratio_min: float = DEFAULT_AXIS_RATIO_MIN
    scipy_maxiter: Optional[int] = None
    scipy_tol: Optional[float] = None
    fit_edge_margin_pixels: float = DEFAULT_FIT_EDGE_MARGIN_PIXELS
    protected_core_radius_arcsec: float = 0.0
    core_admission: str = "off"
    core_min_unmasked_fraction: float = 0.5
    geometry_radii_arcsec: Tuple[float, ...] = DEFAULT_GEOMETRY_RADII_ARCSEC
    geometry_nesting_policy: str = "optimize"

    def __post_init__(self):
        backend = str(self.backend).strip().lower()
        if backend not in {"pyautolens_mge", "scipy_full_mge"}:
            raise ValueError(
                "task.lens_light_reference.backend must be pyautolens_mge or scipy_full_mge"
            )
        policy = str(self.cache_policy).strip().lower()
        if policy not in {"reuse_or_fit", "require_exact", "refresh"}:
            raise ValueError(
                "task.lens_light_reference.cache_policy must be reuse_or_fit, require_exact, or refresh"
            )
        object.__setattr__(self, "core_admission", validate_core_admission_mode(self.core_admission))
        fraction = float(self.core_min_unmasked_fraction)
        if not np.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("core_min_unmasked_fraction must be in (0,1]")
        object.__setattr__(self, "core_min_unmasked_fraction", fraction)
        core_radius = float(self.protected_core_radius_arcsec)
        if not math.isfinite(core_radius) or core_radius < 0:
            raise ValueError("task.lens_light_reference.protected_core_radius_arcsec must be finite and non-negative")
        if self.core_admission != "off" and core_radius <= 0:
            raise ValueError("lens-light reference core admission requires a positive protected core radius")
        object.__setattr__(self, "protected_core_radius_arcsec", core_radius)
        sigma_min = float(self.sigma_min_pixels)
        if not math.isfinite(sigma_min) or sigma_min <= 0.0:
            raise ValueError("lens-light reference sigma_min_pixels must be finite and positive")
        if int(self.gaussians_per_basis) < 2:
            raise ValueError("lens-light reference gaussians_per_basis must be at least 2")
        if int(self.num_bases) not in {1, 2}:
            raise ValueError(
                "The full lens-light reference supports one or two MGE bases"
            )
        if int(self.n_live) <= 0:
            raise ValueError("lens-light reference n_live must be positive")
        if float(self.scipy_center_half_width_arcsec) < 0.0:
            raise ValueError("lens-light reference scipy_center_half_width_arcsec must be non-negative")
        if not 0.0 < float(self.scipy_axis_ratio_min) <= 1.0:
            raise ValueError("lens-light reference scipy_axis_ratio_min must lie in (0, 1]")
        if float(self.fit_edge_margin_pixels) < 0.0:
            raise ValueError("lens-light reference fit_edge_margin_pixels must be non-negative")
        radii = tuple(float(value) for value in self.geometry_radii_arcsec)
        if len(radii) < 2 or any((not math.isfinite(value) or value <= 0.0) for value in radii):
            raise ValueError("lens-light reference geometry_radii_arcsec must contain >=2 positive finite radii")
        if any(b <= a for a, b in zip(radii[:-1], radii[1:])):
            raise ValueError("lens-light reference geometry_radii_arcsec must be strictly increasing")
        if self.scipy_maxiter is not None and int(self.scipy_maxiter) < 1:
            raise ValueError("lens-light reference scipy_maxiter must be positive")
        if self.scipy_tol is not None and (not math.isfinite(float(self.scipy_tol)) or float(self.scipy_tol) <= 0):
            raise ValueError("lens-light reference scipy_tol must be finite and positive")
        if self.geometry_nesting_policy not in {"optimize", "error"}:
            raise ValueError("lens-light reference geometry_nesting_policy must be optimize or error")
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "cache_policy", policy)
        object.__setattr__(self, "sigma_min_pixels", sigma_min)
        object.__setattr__(self, "gaussians_per_basis", int(self.gaussians_per_basis))
        object.__setattr__(self, "num_bases", int(self.num_bases))
        object.__setattr__(self, "n_live", int(self.n_live))
        object.__setattr__(self, "geometry_radii_arcsec", radii)


    @property
    def resolved_scipy_maxiter(self):
        return int(DEFAULT_SCIPY_MAXITER if self.scipy_maxiter is None else self.scipy_maxiter)

    @property
    def resolved_scipy_tol(self):
        return float(DEFAULT_SCIPY_TOL if self.scipy_tol is None else self.scipy_tol)


def _plain_mapping(value):
    if value is None:
        return {}
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("task.lens_light_reference must be a mapping or null")


def resolve_lens_light_reference_config(value) -> LensLightReferenceFitConfig:
    cfg = _plain_mapping(value)
    if not cfg:
        return LensLightReferenceFitConfig(enabled=False)
    allowed = {
        "enabled",
        "backend",
        "cache_policy",
        "arc_mask_path",
        "persisted_reference_path",
        "sigma_min_pixels",
        "gaussians_per_basis",
        "num_bases",
        "n_live",
        "scipy_center_half_width_arcsec",
        "scipy_axis_ratio_min",
        "scipy_maxiter",
        "scipy_tol",
        "fit_edge_margin_pixels",
        "protected_core_radius_arcsec",
        "core_admission",
        "core_min_unmasked_fraction",
        "geometry_radii_arcsec",
        "geometry_nesting_policy",
    }
    extra = sorted(set(cfg) - allowed)
    if extra:
        raise ValueError("Unknown task.lens_light_reference keys: %s" % extra)
    return LensLightReferenceFitConfig(**cfg)


def _array_sha256(value) -> str:
    arr = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(arr.shape).encode("ascii"))
    digest.update(arr.dtype.str.encode("ascii"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_normalized(value):
    return json.loads(json.dumps(value, sort_keys=True, separators=(",", ":")))


def _cache_key(metadata) -> str:
    payload = json.dumps(_json_normalized(metadata), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=20).hexdigest()


def _package_versions(backend):
    versions = {"numpy": np.__version__}
    if backend == "scipy_full_mge":
        import scipy

        versions["scipy"] = scipy.__version__
        return versions
    try:
        import autolens as al
        import autofit as af
        import autoarray as aa
        import autogalaxy as ag
    except Exception as exc:
        raise ImportError(
            "backend=pyautolens_mge requires autolens/autofit/autoarray/autogalaxy"
        ) from exc
    versions.update(
        {
            "autolens": getattr(al, "__version__", "unknown"),
            "autofit": getattr(af, "__version__", "unknown"),
            "autoarray": getattr(aa, "__version__", "unknown"),
            "autogalaxy": getattr(ag, "__version__", "unknown"),
        }
    )
    return versions


def _first_path(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("Full lens-light reference currently requires exactly one observation band")
        return Path(str(value[0])).expanduser().resolve()
    return Path(str(value)).expanduser().resolve()


def _load_arc_mask(path, expected_shape):
    if path is None:
        raise ValueError(
            "task.lens_light_reference.arc_mask_path is required; no arc mask is inferred or dilated"
        )
    path = Path(str(path)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError("lens-light reference arc mask not found: %s" % path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(str(path), allow_pickle=False)
    elif suffix in {".fits", ".fit", ".fts"}:
        from astropy.io import fits

        arr = fits.getdata(str(path))
    else:
        raise ValueError("lens-light reference arc mask must be NPY or FITS: %s" % path)
    arr = np.squeeze(np.asarray(arr))
    if arr.shape != tuple(expected_shape):
        raise ValueError(
            "lens-light reference arc mask shape %s does not match native observation shape %s"
            % (arr.shape, tuple(expected_shape))
        )
    return np.asarray(arr != 0, dtype=bool), path


def _fit_radius_pixels(shape, center_yx, edge_margin):
    cy, cx = map(float, center_yx)
    h, w = map(int, shape)
    radius = min(cy, cx, (h - 1) - cy, (w - 1) - cx) - float(edge_margin)
    if radius <= 2.0:
        raise ValueError("lens-light reference resolved fit radius is too small: %.6g" % radius)
    return float(radius)


def _fit_mask(valid_mask, arc_mask, center_yx, radius, *, protected_core_radius_pixels=0.0, core_admission="off", core_min_unmasked_fraction=0.5):
    yy, xx = np.indices(valid_mask.shape, dtype=np.float64)
    rr = np.hypot(yy - float(center_yx[0]), xx - float(center_yx[1]))
    core = rr <= float(protected_core_radius_pixels) if protected_core_radius_pixels > 0 else np.zeros_like(valid_mask, dtype=bool)
    mask, support = select_foreground_light_fit_mask(
        valid_mask, aperture_mask=rr <= float(radius), arc_exclusion_mask=arc_mask,
        protected_core_mask=core, admission_mode=core_admission, minimum_support=129,
        protected_core_center_yx=center_yx, core_min_unmasked_fraction=core_min_unmasked_fraction
    )
    if int(mask.sum()) <= 128:
        raise ValueError("lens-light reference fit has too few valid non-arc pixels: %d" % int(mask.sum()))
    return mask, support


def _normalize_psf(value):
    psf = np.asarray(value, dtype=np.float64)
    psf = np.squeeze(psf)
    if psf.ndim != 2 or not np.all(np.isfinite(psf)):
        raise ValueError("lens-light reference PSF must be one finite 2D image")
    total = float(psf.sum())
    if total <= 0.0:
        raise ValueError("lens-light reference PSF sum must be positive")
    return psf / total


def _native_observation_inputs(dataset, operator, config):
    if not bool(getattr(dataset, "is_observation_dataset", False)):
        raise ValueError("task.lens_light_reference currently supports FITS observations only")
    if not hasattr(dataset, "native_y_obs_raw"):
        raise RuntimeError(
            "Observation dataset does not expose native observation inputs required by lens-light reference fitting"
        )
    image = np.asarray(dataset.native_y_obs_raw.detach().cpu(), dtype=np.float64)
    sigma = np.asarray(dataset.native_sigma_obs.detach().cpu(), dtype=np.float64)
    valid = np.asarray(dataset.native_valid_pixel_mask.detach().cpu(), dtype=bool)
    if image.ndim != 3 or image.shape[0] != 1:
        raise ValueError("Full lens-light reference currently requires one observation band")
    image = image[0]
    sigma = sigma[0]
    valid = valid[0]
    center = tuple(float(v) for v in dataset.native_center_yx_pixel)
    pixel_scale = float(dataset.meta.get("pixel_scale_arcsec"))
    if not math.isfinite(pixel_scale) or pixel_scale <= 0.0:
        raise ValueError("Full lens-light reference requires data.pixel_scale_arcsec")
    from utils.observation_arc_mask import corrected_native_arc_mask
    arc = corrected_native_arc_mask(dataset, config.arc_mask_path)
    if arc is None:
        arc, arc_path = _load_arc_mask(config.arc_mask_path, image.shape)
    else:
        arc_path = Path(str(config.arc_mask_path)).expanduser().resolve()
    psf = _normalize_psf(torch.as_tensor(operator.psf).detach().cpu().numpy())
    fit_radius = _fit_radius_pixels(image.shape, center, config.fit_edge_margin_pixels)
    fit_mask, support = _fit_mask(valid & np.isfinite(image) & np.isfinite(sigma) & (sigma > 0), arc, center, fit_radius,
        core_admission=config.core_admission, core_min_unmasked_fraction=config.core_min_unmasked_fraction,
        protected_core_radius_pixels=config.protected_core_radius_arcsec / pixel_scale)
    image_path = _first_path(dataset.meta.get("image_paths"))
    if image_path is None:
        raise ValueError("Observation metadata does not expose image_paths")
    cache_root = image_path.parent / CACHE_ROOT_NAME / config.backend
    source_fov = float(image.shape[-1] - 1) * pixel_scale
    return {
        "image": image,
        "noise": sigma,
        "valid_mask": valid,
        "arc_mask": arc,
        "arc_mask_path": arc_path,
        "psf": psf,
        "center_yx": center,
        "pixel_scale_arcsec": pixel_scale,
        "fit_radius_pixels": fit_radius,
        "fit_mask": fit_mask,
        "foreground_support": support,
        "source_fov_arcsec": source_fov,
        "cache_root": cache_root,
        "image_path": image_path,
    }


def _fit_metadata(inputs, config):
    # Only settings that can change the expensive fitted foreground belong in
    # the fit identity.  Cache policy, source paths, derived geometry radii,
    # diagnostics, and the repository Git commit are deliberately excluded so
    # unrelated patches do not trigger a multi-hour refit.
    common_settings = {
        "sigma_min_pixels": float(config.sigma_min_pixels),
        "gaussians_per_basis": int(config.gaussians_per_basis),
        "num_bases": int(config.num_bases),
        "fit_edge_margin_pixels": float(config.fit_edge_margin_pixels),
        **({"core_min_unmasked_fraction": config.core_min_unmasked_fraction}
           if config.core_admission == "auto_core_support" else {}),
        **({"core_admission": config.core_admission}
           if config.protected_core_radius_arcsec > 0 or config.core_admission != "off" else {}),
        **({"protected_core_radius_arcsec": config.protected_core_radius_arcsec}
           if config.protected_core_radius_arcsec > 0 else {}),
    }
    if config.backend == "pyautolens_mge":
        backend_settings = {
            "n_live": int(config.n_live),
            "use_jax": False,
        }
    elif config.backend == "scipy_full_mge":
        backend_settings = {
            "center_half_width_arcsec": float(config.scipy_center_half_width_arcsec),
            "axis_ratio_min": float(config.scipy_axis_ratio_min),
            "seed": int(DEFAULT_SCIPY_SEED),
            "maxiter": config.resolved_scipy_maxiter,
            "popsize": int(DEFAULT_SCIPY_POPSIZE),
            "tol": config.resolved_scipy_tol,
        }
    else:  # pragma: no cover - strict config validation owns this.
        raise AssertionError(config.backend)
    return _json_normalized(
        {
            "fit_model_schema_version": FIT_MODEL_SCHEMA_VERSION,
            "backend": config.backend,
            "backend_versions": _package_versions(config.backend),
            "settings": {**common_settings, **backend_settings},
            "image_sha256": _array_sha256(inputs["image"]),
            "noise_sha256": _array_sha256(inputs["noise"]),
            "psf_sha256": _array_sha256(inputs["psf"]),
            "valid_mask_sha256": _array_sha256(np.asarray(inputs["valid_mask"], dtype=np.uint8)),
            "arc_mask_sha256": _array_sha256(np.asarray(inputs["arc_mask"], dtype=np.uint8)),
            "fit_mask_sha256": _array_sha256(np.asarray(inputs["fit_mask"], dtype=np.uint8)),
            "native_shape": list(map(int, inputs["image"].shape)),
            "pixel_scale_arcsec": float(inputs["pixel_scale_arcsec"]),
            "source_fov_arcsec": float(inputs["source_fov_arcsec"]),
            "center_yx": list(map(float, inputs["center_yx"])),
            "fit_radius_pixels": float(inputs["fit_radius_pixels"]),
        }
    )


@profile_mge_operation("cache_lookup", "full_reference")
def _load_cache(cache_dir, metadata):
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    arrays_path = cache_dir / "fit_result.npz"
    if not cache_dir.exists():
        return None
    if not manifest_path.is_file() or not arrays_path.is_file():
        raise RuntimeError("Incomplete lens-light reference cache: %s" % cache_dir)
    manifest = json.loads(manifest_path.read_text())
    expected_key = _cache_key(metadata)
    if manifest.get("fit_model_schema_version") != FIT_MODEL_SCHEMA_VERSION:
        raise RuntimeError("Unsupported lens-light reference fit cache schema: %s" % cache_dir)
    if manifest.get("cache_key") != expected_key:
        raise RuntimeError("Lens-light reference cache key mismatch: %s" % cache_dir)
    if _json_normalized(manifest.get("fit_metadata")) != _json_normalized(metadata):
        raise RuntimeError("Lens-light reference cache metadata mismatch: %s" % cache_dir)
    if manifest.get("fit_result_sha256") != _file_sha256(arrays_path):
        raise RuntimeError("Lens-light reference cached fit_result.npz checksum mismatch: %s" % cache_dir)
    with np.load(str(arrays_path), allow_pickle=False) as payload:
        required = {"intrinsic_model", "convolved_model", "normalized_residual", "fit_mask", "amplitude_peak"}
        missing = required - set(payload.files)
        if missing:
            raise RuntimeError("Lens-light reference cache is missing arrays %s: %s" % (sorted(missing), cache_dir))
        result = {name: np.asarray(payload[name]) for name in payload.files}
    result["amplitude_peak"] = float(np.asarray(result["amplitude_peak"]).reshape(-1)[0])
    result["cache_hit"] = True
    result["cache_key"] = expected_key
    result["cache_dir"] = str(cache_dir)
    result["fit_summary"] = dict(manifest.get("fit_summary", {}))
    return result, manifest


def _write_cache_atomic(cache_dir, metadata, result, fit_summary, staging_dir):
    cache_dir = Path(cache_dir)
    if cache_dir.exists():
        raise RuntimeError("Refusing to overwrite an existing exact lens-light reference cache: %s" % cache_dir)
    staging_dir = Path(staging_dir)
    arrays_path = staging_dir / "fit_result.npz"
    np.savez_compressed(
        str(arrays_path),
        intrinsic_model=np.asarray(result["intrinsic_model"], dtype=np.float64),
        convolved_model=np.asarray(result["convolved_model"], dtype=np.float64),
        normalized_residual=np.asarray(result["normalized_residual"], dtype=np.float64),
        fit_mask=np.asarray(result["fit_mask"], dtype=np.uint8),
        amplitude_peak=np.asarray([float(result["amplitude_peak"])], dtype=np.float64),
        coefficients=np.asarray(result.get("coefficients", []), dtype=np.float64),
    )
    manifest = {
        "fit_model_schema_version": FIT_MODEL_SCHEMA_VERSION,
        "cache_key": _cache_key(metadata),
        "fit_metadata": _json_normalized(metadata),
        "fit_summary": _json_normalized(fit_summary),
        "fit_result_sha256": _file_sha256(arrays_path),
        "created_unix": time.time(),
        "created_host": socket.gethostname(),
        "git_commit": _git_commit(Path(__file__).resolve().parents[1]),
    }
    (staging_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(str(staging_dir), str(cache_dir))
    return manifest


def _git_commit(repo_root):
    head = Path(repo_root) / ".git" / "HEAD"
    try:
        if not head.is_file():
            return None
        text = head.read_text().strip()
        if text.startswith("ref: "):
            ref = Path(repo_root) / ".git" / text[5:]
            return ref.read_text().strip() if ref.is_file() else None
        return text
    except Exception:
        return None


def _pixel_center_to_arcsec(center_yx, shape, pixel_scale):
    cy0 = 0.5 * (shape[0] - 1)
    cx0 = 0.5 * (shape[1] - 1)
    return (
        (cy0 - float(center_yx[0])) * float(pixel_scale),
        (float(center_yx[1]) - cx0) * float(pixel_scale),
    )


@profile_mge_operation("fit", "full_image_pyautolens")
def _fit_pyautolens(inputs, config, staging_dir):
    try:
        import autolens as al
        import autofit as af
    except Exception as exc:
        raise ImportError("PyAutoLens full lens-light fitting requested but PyAutoLens is unavailable") from exc
    from astropy.io import fits

    staging_dir = Path(staging_dir)
    input_dir = staging_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    fits.writeto(input_dir / "data.fits", inputs["image"].astype(float), overwrite=True)
    fits.writeto(input_dir / "noise_map.fits", inputs["noise"].astype(float), overwrite=True)
    fits.writeto(input_dir / "psf.fits", inputs["psf"].astype(float), overwrite=True)

    dataset = al.Imaging.from_fits(
        data_path=input_dir / "data.fits",
        psf_path=input_dir / "psf.fits",
        noise_map_path=input_dir / "noise_map.fits",
        pixel_scales=float(inputs["pixel_scale_arcsec"]),
    )
    mask = al.Mask2D(
        mask=~np.asarray(inputs["fit_mask"], dtype=bool),
        pixel_scales=float(inputs["pixel_scale_arcsec"]),
    )
    dataset = dataset.apply_mask(mask=mask)

    center_arcsec = _pixel_center_to_arcsec(
        inputs["center_yx"], inputs["image"].shape, inputs["pixel_scale_arcsec"]
    )
    mask_radius_arcsec = float(inputs["fit_radius_pixels"]) * float(inputs["pixel_scale_arcsec"])
    bulge = al.model_util.mge_model_from(
        mask_radius=mask_radius_arcsec,
        total_gaussians=int(config.gaussians_per_basis),
        gaussian_per_basis=int(config.num_bases),
        centre_prior_is_uniform=True,
        centre=tuple(center_arcsec),
        centre_per_basis=False,
        use_spherical=False,
        sigma_min=float(config.sigma_min_pixels) * float(inputs["pixel_scale_arcsec"]),
    )
    model = af.Collection(
        galaxies=af.Collection(lens=af.Model(al.Galaxy, redshift=0.5, bulge=bulge))
    )
    search = af.Nautilus(
        path_prefix=staging_dir / "autofit",
        name="full_lens_light_mge",
        unique_tag="fit",
        n_live=int(config.n_live),
    )
    analysis = al.AnalysisImaging(dataset=dataset, use_jax=False)
    start = time.perf_counter()
    fitted = search.fit(model=model, analysis=analysis)
    runtime = time.perf_counter() - start
    tracer = fitted.max_log_likelihood_tracer
    grid = al.Grid2D.uniform(
        shape_native=inputs["image"].shape,
        pixel_scales=float(inputs["pixel_scale_arcsec"]),
    )
    image_obj = tracer.image_2d_from(grid=grid)
    intrinsic = np.asarray(image_obj.native if hasattr(image_obj, "native") else image_obj, dtype=np.float64)
    convolved = fftconvolve(intrinsic, inputs["psf"], mode="same")
    residual = np.full_like(inputs["image"], np.nan, dtype=np.float64)
    residual[inputs["fit_mask"]] = (
        inputs["image"][inputs["fit_mask"]] - convolved[inputs["fit_mask"]]
    ) / inputs["noise"][inputs["fit_mask"]]
    chi2 = float(np.mean(residual[inputs["fit_mask"]] ** 2))
    return {
        "intrinsic_model": intrinsic,
        "convolved_model": convolved,
        "normalized_residual": residual,
        "fit_mask": inputs["fit_mask"],
        "amplitude_peak": float(np.max(intrinsic)),
        "coefficients": np.asarray([], dtype=np.float64),
        "summary": {
            "backend": "pyautolens_mge",
            "raw_shape_prior_owner": "autolens.model_util.mge_model_from",
            "scipy_axis_ratio_min_applies_to_raw_fit": False,
            "derived_geometry_axis_ratio_min": float(config.scipy_axis_ratio_min),
            "runtime_seconds": float(runtime),
            "chi2_per_fit_pixel": chi2,
            "sigma_min_pixels": float(config.sigma_min_pixels),
            "gaussians_per_basis": int(config.gaussians_per_basis),
            "num_bases": int(config.num_bases),
        },
    }


def _build_mge_basis(shape, center_yx, psf, basis_geometry, sigmas):
    intrinsic = []
    for q, pa in basis_geometry:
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
    convolved = np.stack([fftconvolve(component, psf, mode="same") for component in intrinsic])
    return intrinsic, convolved


@profile_mge_operation("fit", "full_image_scipy")
def _fit_scipy_full(inputs, config, staging_dir):
    del staging_dir
    sigmas = np.geomspace(
        float(config.sigma_min_pixels),
        float(inputs["fit_radius_pixels"]),
        int(config.gaussians_per_basis),
    )
    image = inputs["image"]
    noise = inputs["noise"]
    fit_mask = inputs["fit_mask"]
    center_ref = np.asarray(inputs["center_yx"], dtype=np.float64)
    half_width = float(config.scipy_center_half_width_arcsec) / float(inputs["pixel_scale_arcsec"])
    memo = {}

    def evaluate(params, return_all=False):
        dy, dx = map(float, params[:2])
        basis_geometry = np.asarray(params[2:], dtype=float).reshape(config.num_bases, 2)
        center = (center_ref[0] + dy, center_ref[1] + dx)
        key = tuple(np.round(params, 7))
        if not return_all and key in memo:
            return memo[key]
        ib, cb = _build_mge_basis(image.shape, center, inputs["psf"], basis_geometry, sigmas)
        design = cb[:, fit_mask].T / noise[fit_mask, None]
        target = image[fit_mask] / noise[fit_mask]
        solution = lsq_linear(
            design,
            target,
            bounds=(np.zeros(cb.shape[0]), np.full(cb.shape[0], np.inf)),
            method="trf",
            lsmr_tol="auto",
            max_iter=1000,
        )
        if not solution.success:
            return 1.0e100 if not return_all else None
        coefficients = np.asarray(solution.x, dtype=np.float64)
        convolved = np.tensordot(coefficients, cb, axes=(0, 0))
        z = (image[fit_mask] - convolved[fit_mask]) / noise[fit_mask]
        chi2 = float(np.sum(z * z))
        if not return_all:
            memo[key] = chi2
            return chi2
        intrinsic = np.tensordot(coefficients, ib, axes=(0, 0))
        residual = np.full_like(image, np.nan)
        residual[fit_mask] = z
        return intrinsic, convolved, residual, coefficients, center

    bounds = [
        (-half_width, half_width),
        (-half_width, half_width),
    ] + [(float(config.scipy_axis_ratio_min), 1.0), (0.0, 180.0)] * int(config.num_bases)
    start = time.perf_counter()
    optimum = differential_evolution(
        evaluate,
        bounds=bounds,
        seed=DEFAULT_SCIPY_SEED,
        maxiter=config.resolved_scipy_maxiter,
        popsize=DEFAULT_SCIPY_POPSIZE,
        tol=config.resolved_scipy_tol,
        polish=True,
        workers=1,
        updating="immediate",
    )
    runtime = time.perf_counter() - start
    if not np.isfinite(optimum.fun):
        raise RuntimeError("Full SciPy lens-light MGE fit has no finite optimum")
    final = evaluate(optimum.x, return_all=True)
    if final is None:
        raise RuntimeError("Full SciPy lens-light MGE linear fit failed at final geometry")
    intrinsic, convolved, residual, coefficients, center = final
    return {
        "intrinsic_model": intrinsic,
        "convolved_model": convolved,
        "normalized_residual": residual,
        "fit_mask": fit_mask,
        "amplitude_peak": float(np.max(intrinsic)),
        "coefficients": coefficients,
        "summary": {
            "backend": "scipy_full_mge",
            "runtime_seconds": float(runtime),
            "chi2_per_fit_pixel": float(optimum.fun / float(fit_mask.sum())),
            "optimizer_success": bool(optimum.success),
            "optimizer_message": str(optimum.message),
            "center_yx": list(map(float, center)),
            **{key: value for i in range(int(config.num_bases))
               for key, value in ((f"q{i + 1}", float(optimum.x[2 + 2 * i])),
                                  (f"pa{i + 1}_deg", float(optimum.x[3 + 2 * i] % 180.0)))},
            "sigma_min_pixels": float(config.sigma_min_pixels),
            "gaussians_per_basis": int(config.gaussians_per_basis),
            "num_bases": int(config.num_bases),
        },
    }


def _wrapped_pa_distance(a, b):
    return abs(((float(a) - float(b) + 90.0) % 180.0) - 90.0)


def _annular_geometry_objective(image, center_yx, radius_pixels, axis_ratio_min=DEFAULT_AXIS_RATIO_MIN):
    """Return the production annular log-brightness objective for one radius.

    Both independent extraction and the joint nested recovery use this exact
    objective; the radius/support/weights and PA convention are identical.
    """
    image = np.asarray(image, dtype=np.float64)
    yy, xx = np.indices(image.shape, dtype=np.float64)
    dy = float(center_yx[0]) - yy
    dx = xx - float(center_yx[1])
    circular_r = np.hypot(dy, dx)
    support = (
        np.isfinite(image)
        & (image > 0.0)
        & (circular_r >= 0.65 * float(radius_pixels))
        & (circular_r <= 1.35 * float(radius_pixels))
    )
    if int(support.sum()) < 40:
        raise RuntimeError("Insufficient pixels for effective lens-light isophote at radius %.6g" % radius_pixels)
    intensity = image[support]
    log_i = np.log(np.clip(intensity, max(float(np.max(intensity)) * 1.0e-10, 1.0e-14), None))
    dx_s = dx[support]
    dy_s = dy[support]

    def objective(params):
        q = float(params[0])
        pa = float(params[1]) % 180.0
        if q < axis_ratio_min or q > 1.0:
            return 1.0e100
        phi = np.deg2rad(pa)
        x_major = np.cos(phi) * dx_s + np.sin(phi) * dy_s
        y_minor = -np.sin(phi) * dx_s + np.cos(phi) * dy_s
        ell_r = np.sqrt(q * x_major ** 2 + y_minor ** 2 / q)
        x = ell_r - float(radius_pixels)
        design = np.stack([np.ones_like(x), x, x * x], axis=1)
        coeff, _, _, _ = np.linalg.lstsq(design, log_i, rcond=None)
        resid = log_i - design @ coeff
        weights = np.clip(intensity / max(float(np.max(intensity)), 1.0e-12), 0.05, 1.0)
        return float(np.average(resid * resid, weights=weights))

    return objective


def _effective_annular_geometry(image, center_yx, radius_pixels, axis_ratio_min=DEFAULT_AXIS_RATIO_MIN):
    """Independent MGE/y-up annular geometry (converted at the producer boundary)."""
    objective = _annular_geometry_objective(image, center_yx, radius_pixels, axis_ratio_min)
    coarse = None
    for q in np.linspace(axis_ratio_min, 1.0, 7):
        for pa in np.arange(0.0, 180.0, 10.0):
            score = objective((q, pa))
            if coarse is None or score < coarse[0]:
                coarse = (score, q, pa)
    # PA is axial: 0 and 180 degrees describe the same ellipse.  Optimize a
    # local unwrapped angle around the best coarse candidate rather than using
    # a discontinuous, global [0, 180] Powell interval.  Powell need not
    # improve its seed; retain the coarse candidate when it does not.
    seed_score, seed_q, seed_pa = coarse
    result = minimize(
        lambda params: objective((params[0], params[1] % 180.0)),
        x0=np.asarray([seed_q, seed_pa], dtype=np.float64),
        method="Powell",
        bounds=[(axis_ratio_min, 1.0), (float(seed_pa) - 45.0, float(seed_pa) + 45.0)],
        options={"xtol": 1.0e-5, "ftol": 1.0e-8, "maxiter": 300},
    )
    if (np.all(np.isfinite(result.x)) and axis_ratio_min <= result.x[0] <= 1.0
            and np.isfinite(result.fun) and result.fun < seed_score):
        return float(result.x[0]), float(result.x[1] % 180.0)
    if not np.isfinite(seed_score):
        raise RuntimeError("Effective lens-light isophote fit failed at radius %.6g" % radius_pixels)
    return float(seed_q), float(seed_pa)


def _fit_center_yx(fit_result, inputs):
    """Return the fitted foreground center and explicit provenance.

    SciPy fits always own an optimized shared center.  Older/backends that do
    not expose a fitted center retain the fit seed explicitly rather than
    pretending that a backend center was recovered.
    """
    summary = dict(fit_result.get("fit_summary", {}) or {})
    backend = str(summary.get("backend", "") or "").strip().lower()
    center = summary.get("center_yx")
    if center is None:
        if backend == "scipy_full_mge":
            raise RuntimeError("SciPy full lens-light fit cache is missing fit_summary.center_yx")
        center = inputs["center_yx"]
        source = "fit_seed"
    else:
        if len(center) != 2:
            raise RuntimeError("lens-light fit_summary.center_yx must contain exactly [y, x]")
        source = "backend_fitted_center"
    center = tuple(map(float, center))
    if not all(math.isfinite(value) for value in center):
        raise RuntimeError("lens-light fitted center contains non-finite values")
    h, w = inputs["image"].shape
    if not (0.0 <= center[0] <= h - 1 and 0.0 <= center[1] <= w - 1):
        raise RuntimeError(
            "lens-light fitted center lies outside the native observation: %s" % (center,)
        )
    return center, source


def reference_profile_nesting(radii, axis_ratios, position_angles_deg):
    """Minimum scaled covariance increment in canonical image-row PA."""
    previous = np.zeros((2, 2), dtype=np.float64)
    minimum = float("inf")
    for radius, q, pa in zip(radii, axis_ratios, position_angles_deg):
        covariance = _ellipse_covariance(radius, q, pa)
        delta = covariance - previous
        scale = max(float(np.linalg.eigvalsh(covariance).max()), 1.0)
        minimum = min(minimum, float(np.linalg.eigvalsh(delta).min()) / scale)
        previous = covariance

    return minimum



def _ellipse_covariance(radius, q, pa):
    theta = math.radians(float(pa))
    rotation = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
    return rotation.T @ np.diag([float(radius)**2, (float(radius)*float(q))**2]) @ rotation


def _constant_nested_geometry(objectives, initial_q, initial_pa, radii, axis_ratio_min):
    """Last-resort radial coordinates: one q/PA over all control radii.

    The original full-MGE brightness image remains untouched. A constant shape
    is nested for strictly increasing radii; optimize its *brightness* objective
    rather than using an arbitrary anchor or silently relaxing the recovery gate.
    """
    def score(vector):
        q = float(vector[0])
        pa = float(vector[1]) % 180.0  # canonical image-row angle
        return float(sum(obj((q, (180.0 - pa) % 180.0)) for obj in objectives))

    # Deterministic seeds cover all original anchors and coarse directions.
    seeds = [(float(q), float(pa)) for q, pa in zip(initial_q, initial_pa)]
    seeds += [(float(q), float(pa)) for q in np.linspace(axis_ratio_min, 1.0, 7)
              for pa in np.arange(0.0, 180.0, 15.0)]
    best = min(((score(seed), seed) for seed in seeds), key=lambda item: item[0])
    if not np.isfinite(best[0]):
        raise ValueError("No finite constant-geometry reference candidate")
    seed_score, (seed_q, seed_pa) = best
    result = minimize(
        lambda params: score(params),
        x0=np.asarray([seed_q, seed_pa], dtype=np.float64),
        method="Powell",
        bounds=[(axis_ratio_min, 1.0), (seed_pa - 45.0, seed_pa + 45.0)],
        options={"xtol": 1.0e-5, "ftol": 1.0e-8, "maxiter": 300},
    )
    if (np.all(np.isfinite(result.x)) and np.isfinite(result.fun)
            and axis_ratio_min <= result.x[0] <= 1.0 and result.fun < seed_score):
        chosen_q, chosen_pa = float(result.x[0]), float(result.x[1] % 180.0)
    else:
        chosen_q, chosen_pa = seed_q, seed_pa
    q = np.full(len(radii), chosen_q, dtype=np.float64)
    pa = np.full(len(radii), chosen_pa, dtype=np.float64)
    nesting = reference_profile_nesting(radii, q, pa)
    if not np.isfinite(nesting) or nesting < -1e-10:
        raise ValueError("Constant geometry failed the PSD nesting constraint")
    scores = np.asarray([obj((chosen_q, (180.0-chosen_pa) % 180.0))
                         for obj in objectives], dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError("Constant geometry yielded nonfinite brightness scores")
    return q, pa, float(nesting), scores


def _nested_effective_profile(image, center_yx, radii_pixels, *, policy="optimize",
                              axis_ratio_min=DEFAULT_AXIS_RATIO_MIN):
    """Independent effective isophotes, with a jointly optimized nested recovery.

    The brightness map is never changed.  In particular, the optimizer runs
    only on the K derived control ellipses, not the expensive MGE fit.
    """
    radii = np.asarray(radii_pixels, dtype=float)
    initial_mge = np.asarray([_effective_annular_geometry(image, center_yx, float(r), axis_ratio_min)
                              for r in radii], dtype=float)
    initial_q = initial_mge[:, 0].copy()
    initial_pa = np.asarray([mge_pa_to_image_row_pa(v) for v in initial_mge[:, 1]])
    before = reference_profile_nesting(radii, initial_q, initial_pa)
    result = dict(axis_ratios=initial_q, position_angles_deg=initial_pa,
                  original_axis_ratios=initial_q.copy(),
                  original_position_angles_deg=initial_pa.copy(),
                  original_nesting_min_eigenvalue_relative=float(before),
                  nesting_min_eigenvalue_relative=float(before),
                  nesting_recovery_used=False,
                  nesting_recovery_max_q_change=0.0,
                  nesting_recovery_max_pa_change_deg=0.0,
                  nesting_recovery_optimizer_success=True,
                  nesting_recovery_optimizer_message="not_required",
                  geometry_fallback_used=False,
                  geometry_fallback_method="none",
                  geometry_fallback_reason="",
                  geometry_fallback_max_score_ratio=1.0)
    if before >= -1e-10:
        return result
    if policy != "optimize":
        raise ValueError("Full lens-light reference effective control ellipses cross; geometry_nesting_policy=error")

    # The same annulus objective as the independent profile, with free local
    # quadratic log-brightness coefficients eliminated analytically.
    objectives = [_annular_geometry_objective(image, center_yx, float(r), axis_ratio_min) for r in radii]
    initial_scores = np.asarray([objective((q, pa)) for objective, q, pa in
                                 zip(objectives, initial_q, initial_mge[:, 1])])
    n = len(radii)
    # Keep axial PA continuous across the 0/180 seam during optimization.
    initial_unwrapped = np.rad2deg(np.unwrap(np.deg2rad(2 * initial_pa))) / 2
    def loss(vector):
        q, pa = vector[:n], vector[n:]
        scores = [obj((float(qi), (180.0-float(pi))%180.0))
                  for obj, qi, pi in zip(objectives, q, pa)]
        # Modest continuity prior is dimensionless in q and axial-PA units.
        displacement = np.sum(((q-initial_q)/0.2)**2 + ((pa-initial_unwrapped)/30.0)**2)
        return float(sum(scores) + 1e-5*displacement)
    def nesting_constraints(vector):
        q, pa = vector[:n], vector[n:]
        matrices = [_ellipse_covariance(r, qi, pi) for r, qi, pi in zip(radii,q,pa)]
        increments = [b-a for a,b in zip(matrices[:-1],matrices[1:])]
        return np.asarray([np.linalg.eigvalsh(v)[0]/max(np.linalg.eigvalsh(b)[-1],1.0) - 1e-8
                           for v,b in zip(increments,matrices[1:])])
    bounds = [(axis_ratio_min, 1.0)]*n + [(float(pa)-90.0,float(pa)+90.0) for pa in initial_unwrapped]
    # Constant geometry is always a feasible seed for increasing radii.
    mid = n//2
    constant_seed = np.r_[np.full(n,initial_q[mid]), np.full(n,initial_unwrapped[mid])]
    seeds = [np.r_[initial_q,initial_unwrapped],constant_seed]
    choices=[]
    for seed in seeds:
        outcome=minimize(loss, seed, method="SLSQP", bounds=bounds,
                         constraints=[dict(type="ineq",fun=nesting_constraints)],
                         options=dict(maxiter=350,ftol=1e-9))
        q=np.asarray(outcome.x[:n]); pa=np.asarray(outcome.x[n:])%180.0
        nesting=reference_profile_nesting(radii,q,pa)
        if np.isfinite(outcome.fun) and nesting >= -1e-10 and np.all(np.isfinite(outcome.x)):
            choices.append((float(outcome.fun),q,pa,nesting,bool(outcome.success),str(outcome.message)))
    if choices:
        _,q,pa,nesting,optimizer_success,optimizer_message=min(choices,key=lambda value:value[0])
        dq=np.abs(q-initial_q)
        dpa=np.asarray([_wrapped_pa_distance(a,b) for a,b in zip(pa,initial_pa)])
        new_scores=np.asarray([obj((float(qi), (180.0-float(pi))%180.0))
                               for obj,qi,pi in zip(objectives,q,pa)])
        meaningful_pa=(initial_q < 0.95)&(q < 0.95)
        excessive=(np.max(dq)>0.25 or (np.any(meaningful_pa) and np.max(dpa[meaningful_pa])>35.0)
                   or np.any(new_scores > np.maximum(initial_scores*2.0,initial_scores+2e-3)))
        if not excessive:
            result.update(axis_ratios=q,position_angles_deg=pa,
                          nesting_min_eigenvalue_relative=float(nesting),
                          nesting_recovery_used=True,
                          nesting_recovery_max_q_change=float(np.max(dq)),
                          nesting_recovery_max_pa_change_deg=float(np.max(dpa)),
                          nesting_recovery_optimizer_success=bool(optimizer_success),
                          nesting_recovery_optimizer_message=optimizer_message)
            return result
        fallback_reason="constrained_recovery_excessive_distortion"
    else:
        fallback_reason="constrained_recovery_no_feasible_solution"

    # Explicit final policy for otherwise valid full-MGE brightness fits.
    # A fixed q/PA yields nested coordinates without modifying the brightness
    # reference. Do not misrepresent this as a successful varying-isophote fit.
    q,pa,nesting,fallback_scores=_constant_nested_geometry(
        objectives, initial_q, initial_pa, radii, axis_ratio_min)
    score_ratio=float(np.max(fallback_scores / np.maximum(initial_scores, 1e-12)))
    result.update(axis_ratios=q,position_angles_deg=pa,
                  nesting_min_eigenvalue_relative=nesting,
                  nesting_recovery_used=True,
                  nesting_recovery_max_q_change=float(np.max(np.abs(q-initial_q))),
                  nesting_recovery_max_pa_change_deg=float(max(
                      _wrapped_pa_distance(a,b) for a,b in zip(pa,initial_pa))),
                  nesting_recovery_optimizer_success=False,
                  nesting_recovery_optimizer_message=fallback_reason,
                  geometry_fallback_used=True,
                  geometry_fallback_method="constant_effective_ellipse",
                  geometry_fallback_reason=fallback_reason,
                  geometry_fallback_max_score_ratio=score_ratio)
    return result


@profile_mge_operation("geometry", "full_reference")
def _derived_geometry(cache_dir, fit_result, inputs, config):
    """Load or derive effective q(r)/PA(r) without invalidating the fit cache.

    Derived geometry has its own exact identity.  Changing only the requested
    geometry radii or this derived-schema version creates a new derived cache
    under the same expensive fit directory; it never causes a PAL/SciPy refit.
    """
    cache_dir = Path(cache_dir)
    expected = {
        "derived_schema_version": REFERENCE_DERIVED_SCHEMA_VERSION,
        "fit_cache_key": fit_result["cache_key"],
        "geometry_radii_arcsec": list(config.geometry_radii_arcsec),
        "geometry_nesting_policy": config.geometry_nesting_policy,
        "effective_axis_ratio_min": float(config.scipy_axis_ratio_min),
        "source_position_angle_convention": MGE_PA_CONVENTION,
        "position_angle_convention": CANONICAL_LENS_LIGHT_PA_CONVENTION,
    }
    derived_key = _cache_key(expected)
    derived_dir = (
        cache_dir
        / "derived"
        / ("v%d" % REFERENCE_DERIVED_SCHEMA_VERSION)
        / derived_key
    )
    derived_path = derived_dir / "result.npz"
    manifest_path = derived_dir / "manifest.json"

    if derived_dir.exists():
        if not (derived_path.is_file() and manifest_path.is_file()):
            raise RuntimeError(
                "Incomplete derived lens-light reference cache: %s" % derived_dir
            )
        manifest = json.loads(manifest_path.read_text())
        if _json_normalized(manifest.get("identity")) != _json_normalized(expected):
            raise RuntimeError(
                "Derived lens-light reference cache identity mismatch: %s" % derived_dir
            )
        if manifest.get("sha256") != _file_sha256(derived_path):
            raise RuntimeError(
                "Derived lens-light reference cache checksum mismatch: %s" % derived_dir
            )
        with np.load(str(derived_path), allow_pickle=False) as payload:
            source_convention = str(np.asarray(payload["source_position_angle_convention"]).item())
            convention = str(np.asarray(payload["position_angle_convention"]).item())
            if source_convention != MGE_PA_CONVENTION:
                raise RuntimeError(
                    "Derived lens-light reference source PA convention mismatch: %s"
                    % source_convention
                )
            if convention != CANONICAL_LENS_LIGHT_PA_CONVENTION:
                raise RuntimeError(
                    "Derived lens-light reference PA convention mismatch: %s" % convention
                )
            return {
                "radii_arcsec": np.asarray(payload["radii_arcsec"], dtype=np.float64),
                "axis_ratios": np.asarray(payload["axis_ratios"], dtype=np.float64),
                "position_angles_deg": np.asarray(payload["position_angles_deg"], dtype=np.float64),
                "source_position_angle_convention": source_convention,
                "position_angle_convention": convention,
                "center_yx_native": np.asarray(payload["center_yx_native"], dtype=np.float64),
                "center_source": str(np.asarray(payload["center_source"]).item()),
                "original_axis_ratios": np.asarray(payload["original_axis_ratios"], dtype=np.float64),
                "original_position_angles_deg": np.asarray(payload["original_position_angles_deg"], dtype=np.float64),
                "nesting_recovery_used": bool(np.asarray(payload["nesting_recovery_used"]).item()),
                "original_nesting_min_eigenvalue_relative": float(np.asarray(payload["original_nesting_min_eigenvalue_relative"]).item()),
                "nesting_min_eigenvalue_relative": float(np.asarray(payload["nesting_min_eigenvalue_relative"]).item()),
                "nesting_recovery_max_q_change": float(np.asarray(payload["nesting_recovery_max_q_change"]).item()),
                "nesting_recovery_max_pa_change_deg": float(np.asarray(payload["nesting_recovery_max_pa_change_deg"]).item()),
                "nesting_recovery_optimizer_success": bool(np.asarray(payload["nesting_recovery_optimizer_success"]).item()),
                "nesting_recovery_optimizer_message": str(np.asarray(payload["nesting_recovery_optimizer_message"]).item()),
                "geometry_fallback_used": bool(np.asarray(payload["geometry_fallback_used"]).item()),
                "geometry_fallback_method": str(np.asarray(payload["geometry_fallback_method"]).item()),
                "geometry_fallback_reason": str(np.asarray(payload["geometry_fallback_reason"]).item()),
                "geometry_fallback_max_score_ratio": float(np.asarray(payload["geometry_fallback_max_score_ratio"]).item()),
                "cache_key": derived_key,
                "cache_dir": str(derived_dir),
            }

    fitted_center_yx, center_source = _fit_center_yx(fit_result, inputs)
    radii_arcsec = np.asarray(config.geometry_radii_arcsec, dtype=np.float64)
    radii_pixels = radii_arcsec / float(inputs["pixel_scale_arcsec"])
    geometry = _nested_effective_profile(
        fit_result["intrinsic_model"], fitted_center_yx, radii_pixels,
        policy=config.geometry_nesting_policy,
        axis_ratio_min=float(config.scipy_axis_ratio_min),
    )
    q_values = geometry["axis_ratios"]
    pa_values = geometry["position_angles_deg"]

    derived_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=".%s." % derived_key, dir=str(derived_dir.parent))
    )
    try:
        staging_path = staging / "result.npz"
        np.savez_compressed(
            str(staging_path),
            radii_arcsec=radii_arcsec,
            axis_ratios=np.asarray(q_values, dtype=np.float64),
            position_angles_deg=np.asarray(pa_values, dtype=np.float64),
            original_axis_ratios=geometry["original_axis_ratios"],
            original_position_angles_deg=geometry["original_position_angles_deg"],
            original_nesting_min_eigenvalue_relative=geometry["original_nesting_min_eigenvalue_relative"],
            nesting_min_eigenvalue_relative=geometry["nesting_min_eigenvalue_relative"],
            nesting_recovery_used=geometry["nesting_recovery_used"],
            nesting_recovery_max_q_change=geometry["nesting_recovery_max_q_change"],
            nesting_recovery_max_pa_change_deg=geometry["nesting_recovery_max_pa_change_deg"],
            nesting_recovery_optimizer_success=geometry["nesting_recovery_optimizer_success"],
            nesting_recovery_optimizer_message=np.asarray(geometry["nesting_recovery_optimizer_message"]),
            geometry_fallback_used=geometry["geometry_fallback_used"],
            geometry_fallback_method=np.asarray(geometry["geometry_fallback_method"]),
            geometry_fallback_reason=np.asarray(geometry["geometry_fallback_reason"]),
            geometry_fallback_max_score_ratio=geometry["geometry_fallback_max_score_ratio"],
            source_position_angle_convention=np.asarray(MGE_PA_CONVENTION),
            position_angle_convention=np.asarray(CANONICAL_LENS_LIGHT_PA_CONVENTION),
            center_yx_native=np.asarray(fitted_center_yx, dtype=np.float64),
            center_source=np.asarray(center_source),
        )
        (staging / "manifest.json").write_text(
            json.dumps(
                {"identity": expected, "sha256": _file_sha256(staging_path)},
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        try:
            os.replace(str(staging), str(derived_dir))
            staging = None
        except OSError:
            # Another process may have derived the same exact product while the
            # expensive fit lock was not held. Reuse only when the exact target
            # directory now exists; otherwise propagate the filesystem failure.
            if not derived_dir.exists():
                raise
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    if not (derived_path.is_file() and manifest_path.is_file()):
        raise RuntimeError(
            "Fresh derived lens-light reference cache could not be materialized: %s"
            % derived_dir
        )
    manifest = json.loads(manifest_path.read_text())
    if _json_normalized(manifest.get("identity")) != _json_normalized(expected):
        raise RuntimeError(
            "Derived lens-light reference cache identity mismatch after write: %s"
            % derived_dir
        )
    if manifest.get("sha256") != _file_sha256(derived_path):
        raise RuntimeError(
            "Derived lens-light reference cache checksum mismatch after write: %s"
            % derived_dir
        )
    return {
        "radii_arcsec": radii_arcsec,
        "axis_ratios": np.asarray(q_values, dtype=np.float64),
        "position_angles_deg": np.asarray(pa_values, dtype=np.float64),
        "source_position_angle_convention": MGE_PA_CONVENTION,
        "position_angle_convention": CANONICAL_LENS_LIGHT_PA_CONVENTION,
        "center_yx_native": np.asarray(fitted_center_yx, dtype=np.float64),
        "center_source": center_source,
        **geometry,
        "cache_key": derived_key,
        "cache_dir": str(derived_dir),
    }


@profile_mge_operation("diagnostics", "full_reference")
def _save_diagnostics(cache_dir, inputs, fit_result, derived):
    """Save presentation artifacts keyed independently from the expensive fit."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    expected = {
        "diagnostic_schema_version": REFERENCE_DIAGNOSTIC_SCHEMA_VERSION,
        "fit_cache_key": fit_result["cache_key"],
        "derived_schema_version": REFERENCE_DERIVED_SCHEMA_VERSION,
        "derived_cache_key": derived["cache_key"],
        "position_angle_convention": derived["position_angle_convention"],
    }
    diagnostic_key = _cache_key(expected)
    output = (
        Path(cache_dir)
        / "diagnostics"
        / ("v%d" % REFERENCE_DIAGNOSTIC_SCHEMA_VERSION)
        / diagnostic_key
    )
    identity_path = output / "manifest.json"
    if output.exists():
        if not identity_path.is_file():
            raise RuntimeError(
                "Incomplete lens-light reference diagnostic cache: %s" % output
            )
        payload = json.loads(identity_path.read_text())
        if _json_normalized(payload.get("identity")) != _json_normalized(expected):
            raise RuntimeError(
                "Lens-light reference diagnostic cache identity mismatch: %s" % output
            )
        expected_hashes = payload.get("plot_sha256")
        if not isinstance(expected_hashes, dict):
            raise RuntimeError(
                "Lens-light reference diagnostic cache lacks plot checksums: %s" % output
            )
        for name in REFERENCE_DIAGNOSTIC_PLOTS:
            path = output / name
            if not path.is_file() or expected_hashes.get(name) != _file_sha256(path):
                raise RuntimeError(
                    "Lens-light reference diagnostic cache checksum mismatch: %s" % path
                )
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=".%s." % diagnostic_key, dir=str(output.parent))
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    panels = [
        (inputs["image"], "observation"),
        (inputs["fit_mask"].astype(float), "fit mask"),
        (fit_result["intrinsic_model"], "full MGE pre-PSF"),
        (fit_result["convolved_model"], "full MGE post-PSF"),
        (fit_result["normalized_residual"], "residual / sigma"),
        (fit_result["convolved_model"] - inputs["image"], "post-PSF fit - observation"),
    ]
    fitted_center_yx, center_source = _fit_center_yx(fit_result, inputs)
    seed_center_yx = tuple(map(float, inputs["center_yx"]))
    for ax, (arr, title) in zip(axes.flat, panels):
        im = imshow_tensor(ax, arr)
        ax.plot(seed_center_yx[1], seed_center_yx[0], marker="+", color="white", markersize=8, label="seed")
        ax.plot(fitted_center_yx[1], fitted_center_yx[0], marker="x", color="cyan", markersize=7, label="fit")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    axes.flat[0].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(staging / "fit_overview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fitted_center_yx, center_source = _fit_center_yx(fit_result, inputs)
    seed_center_yx = tuple(map(float, inputs["center_yx"]))
    yy, xx = np.indices(inputs["image"].shape, dtype=np.float64)
    rr = np.hypot(yy - fitted_center_yx[0], xx - fitted_center_yx[1])
    max_r = float(inputs["fit_radius_pixels"])
    radii, profile = [], []
    for r in range(int(math.floor(max_r))):
        sel = (rr >= r) & (rr < r + 1) & inputs["valid_mask"]
        radii.append((r + 0.5) * inputs["pixel_scale_arcsec"])
        profile.append(
            float(np.mean(fit_result["intrinsic_model"][sel])) if sel.any() else np.nan
        )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(radii, profile, label="full MGE reference")
    shift_pixels = math.hypot(
        fitted_center_yx[0] - seed_center_yx[0],
        fitted_center_yx[1] - seed_center_yx[1],
    )
    ax.set_title(
        "native full-map profile | seed=(%.2f, %.2f), fitted=(%.2f, %.2f), shift=%.2f px"
        % (
            seed_center_yx[0],
            seed_center_yx[1],
            fitted_center_yx[0],
            fitted_center_yx[1],
            shift_pixels,
        )
    )
    ax.set_xlabel("radius [arcsec]")
    ax.set_ylabel("mean intrinsic lens light")
    ax.legend()
    fig.tight_layout()
    fig.savefig(staging / "radial_profile.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(derived["radii_arcsec"], derived["axis_ratios"], marker="o")
    axes[0].set(xlabel="radius [arcsec]", ylabel="q", title="effective q(r)")
    axes[1].plot(
        derived["radii_arcsec"], derived["position_angles_deg"], marker="o"
    )
    axes[1].set(
        xlabel="radius [arcsec]",
        ylabel="PA [deg]",
        title="effective PA(r) [image-row convention]",
    )
    fig.tight_layout()
    fig.savefig(staging / "geometry_profile.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Orientation regression diagnostic: overlay the canonical production
    # control ellipses directly on the intrinsic fitted MGE.  A sign/convention
    # error is visually obvious here even when q(r)/PA(r) curves look smooth.
    import matplotlib.patches as patches

    fig, ax = plt.subplots(figsize=(7.0, 6.5))
    im = imshow_tensor(ax, fit_result["intrinsic_model"])
    for radius_arcsec, q, pa in zip(
        derived["radii_arcsec"],
        derived["axis_ratios"],
        derived["position_angles_deg"],
    ):
        radius_pixels = float(radius_arcsec) / float(inputs["pixel_scale_arcsec"])
        ax.add_patch(
            patches.Ellipse(
                (float(fitted_center_yx[1]), float(fitted_center_yx[0])),
                width=2.0 * radius_pixels,
                height=2.0 * radius_pixels * float(q),
                angle=float(pa),
                fill=False,
                linewidth=1.2,
                edgecolor="cyan",
            )
        )
    ax.plot(
        fitted_center_yx[1], fitted_center_yx[0], marker="+", color="lime", markersize=8
    )
    ax.set_title(
        "production control isophotes on intrinsic MGE | PA=%s"
        % derived["position_angle_convention"]
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(staging / "geometry_overlay.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    plot_hashes = {
        name: _file_sha256(staging / name)
        for name in REFERENCE_DIAGNOSTIC_PLOTS
    }
    (staging / "manifest.json").write_text(
        json.dumps(
            {"identity": expected, "plot_sha256": plot_hashes},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    try:
        os.replace(str(staging), str(output))
        staging = None
    except OSError:
        if not output.exists():
            raise
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    # Validate either our output or a concurrent writer's identical output.
    if not identity_path.is_file():
        raise RuntimeError(
            "Fresh lens-light reference diagnostic cache could not be materialized: %s"
            % output
        )
    payload = json.loads(identity_path.read_text())
    if _json_normalized(payload.get("identity")) != _json_normalized(expected):
        raise RuntimeError(
            "Lens-light reference diagnostic cache identity mismatch after write: %s" % output
        )
    for name, expected_hash in payload.get("plot_sha256", {}).items():
        if _file_sha256(output / name) != expected_hash:
            raise RuntimeError(
                "Lens-light reference diagnostic cache checksum mismatch after write: %s"
                % (output / name)
            )
    return output

def fit_or_load_lens_light_reference_image(inputs, config, *, progress=None):
    """Fit/load only the image; geometry validation is a separate consumer."""
    def report(stage):
        if progress is not None:
            progress(stage)

    metadata = _fit_metadata(inputs, config)
    key = _cache_key(metadata)
    cache_dir = Path(inputs["cache_root"]) / key
    if config.cache_policy != "refresh":
        cached = _load_cache(cache_dir, metadata)
        if cached is not None:
            result, manifest = cached
            report("cache_hit")
            return result, manifest
    if config.cache_policy == "require_exact":
        raise FileNotFoundError("No exact lens-light reference cache exists: %s" % cache_dir)

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir.parent / (key + ".lock")
    with lock_path.open("a+") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        if config.cache_policy != "refresh":
            cached = _load_cache(cache_dir,metadata)
            if cached is not None:
                result,manifest = cached
                report("cache_hit")
                return result, manifest
        if config.cache_policy == "refresh" and cache_dir.exists():
            shutil.rmtree(cache_dir)
        staging = Path(tempfile.mkdtemp(prefix=".%s." % key, dir=str(cache_dir.parent)))
        try:
            report("fit")
            if config.backend == "pyautolens_mge":
                fitted = _fit_pyautolens(inputs, config, staging)
            elif config.backend == "scipy_full_mge":
                fitted = _fit_scipy_full(inputs, config, staging)
            else:
                raise AssertionError(config.backend)
            fit_summary = dict(fitted.pop("summary"))
            result = dict(fitted)
            result["cache_key"] = key
            result["cache_dir"] = str(cache_dir)
            result["cache_hit"] = False
            manifest = _write_cache_atomic(cache_dir, metadata, result, fit_summary, staging)
            staging = None
        finally:
            if staging is not None and staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
        loaded = _load_cache(cache_dir, metadata)
        if loaded is None:
            raise RuntimeError("Fresh lens-light reference cache could not be reloaded: %s" % cache_dir)
        result, manifest = loaded
        result["cache_hit"] = False
        return result, manifest



def _fit_or_load(inputs, config, *, progress=None):
    result, manifest = fit_or_load_lens_light_reference_image(inputs, config, progress=progress)
    if progress is not None:
        progress("geometry")
    derived = _derived_geometry(result["cache_dir"], result, inputs, config)
    if progress is not None:
        progress("diagnostics")
    diagnostic_dir = _save_diagnostics(result["cache_dir"], inputs, result, derived)
    return result, manifest, derived, diagnostic_dir


def _assert_persisted_broadcast_reference_is_batch_invariant(reference, tensor_path):
    """Validate the persisted rows that were originally materialized by broadcast.

    Observation full-fit lens-light references are one dataset-level physical
    model repeated to the inference batch at materialization time.  A replay
    may legitimately use a different logical batch size, but only references
    explicitly recorded with ``batch_policy=broadcast`` may be retargeted.
    Validate every persisted tensor/geometry row before collapsing back to the
    singleton source so a corrupted or mislabeled per-sample artifact cannot be
    silently broadcast.
    """
    tensors = {
        "original_physical": reference.original_physical,
        "model_normalized_physical": reference.model_normalized_physical,
        "model_domain_target": reference.model_domain_target,
        "measurement_pre_psf_physical": reference.measurement_pre_psf_physical,
        "measurement_post_psf_physical": reference.measurement_post_psf_physical,
        "reference_amplitude": reference.reference_amplitude,
    }
    if reference.derived_geometry is not None:
        tensors.update(
            {"derived_geometry.%s" % name: value for name, value in reference.derived_geometry.items()}
        )
    for name, value in tensors.items():
        if int(value.shape[0]) <= 1:
            continue
        first = value[:1].expand_as(value)
        if not torch.equal(value, first):
            raise ValueError(
                "Persisted lens-light reference records batch_policy=broadcast but %s "
                "contains non-identical batch rows: %s" % (name, tensor_path)
            )


def read_persisted_lens_light_reference(path):
    """Read checksum-validated physical reference state for runtime/audit consumers."""
    if path is None:
        raise ValueError("persisted lens-light reference path is required")

    input_path = Path(str(path)).expanduser().resolve()
    if input_path.is_dir():
        tensor_path = input_path / "reference.pt"
        manifest_path = input_path / "manifest.json"
    else:
        tensor_path = input_path
        manifest_path = input_path.parent / "manifest.json"
    if not tensor_path.is_file():
        raise FileNotFoundError(
            "Persisted lens-light reference tensor not found: %s" % tensor_path
        )

    manifest = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        expected_hash = manifest.get("reference_tensor_sha256")
        if expected_hash and _file_sha256(tensor_path) != str(expected_hash):
            raise RuntimeError(
                "Persisted lens-light reference checksum mismatch: %s" % tensor_path
            )

    try:
        state = torch.load(str(tensor_path), map_location="cpu", weights_only=False)
    except TypeError:  # older supported Torch releases do not expose weights_only
        state = torch.load(str(tensor_path), map_location="cpu")
    if not isinstance(state, Mapping):
        raise TypeError(
            "Persisted lens-light reference must contain a mapping state_dict: %s"
            % tensor_path
        )
    required = {
        "original_physical",
        "model_normalized_physical",
        "model_domain_target",
        "measurement_pre_psf_physical",
        "measurement_post_psf_physical",
        "reference_amplitude",
        "reference_amplitude_source",
        "metadata",
        "derived_geometry",
    }
    missing = sorted(required - set(state))
    if missing:
        raise ValueError(
            "Persisted lens-light reference is missing fields %s: %s"
            % (missing, tensor_path)
        )

    return state, tensor_path, manifest_path


@profile_mge_preparation("full_reference", owner_keyword="operator")
def materialize_persisted_lens_light_reference(
    path, *, operator, batch_size, channels, expected_backend=None
):
    """Load one previously persisted full lens-light reference exactly.

    This is intended for reconstruction replay that should reuse the same
    observation-derived SciPy/PyAutoLens reference without refitting it to the
    replay measurement.  Persisted references whose metadata records
    ``batch_policy=broadcast`` are dataset-level references: their identical
    materialized rows may be collapsed to the singleton source and broadcast
    to a different replay batch size.  Per-sample references remain strict.
    The persisted object is a regularizer/geometry reference only; likelihood
    ownership remains configured independently.
    """
    from .external_lens_light import ExternalLensLightReference
    state, tensor_path, manifest_path = read_persisted_lens_light_reference(path)

    metadata = dict(state["metadata"] or {})
    if expected_backend is not None:
        actual_backend = metadata.get("fit_backend")
        if actual_backend is None:
            raise ValueError(
                "Persisted lens-light reference does not record fit_backend: %s"
                % tensor_path
            )
        if str(actual_backend).strip().lower() != str(expected_backend).strip().lower():
            raise ValueError(
                "Persisted lens-light reference backend mismatch: expected %s, got %s"
                % (expected_backend, actual_backend)
            )

    device = operator.device
    def _tensor(name):
        return torch.as_tensor(state[name], dtype=torch.float32, device=device)

    derived = state.get("derived_geometry")
    if derived is None:
        raise ValueError(
            "Persisted full lens-light reference requires derived_geometry: %s"
            % tensor_path
        )
    derived = {
        name: torch.as_tensor(value, dtype=torch.float32, device=device)
        for name, value in dict(derived).items()
    }

    reference = ExternalLensLightReference(
        original_physical=_tensor("original_physical"),
        model_normalized_physical=_tensor("model_normalized_physical"),
        model_domain_target=_tensor("model_domain_target"),
        measurement_pre_psf_physical=_tensor("measurement_pre_psf_physical"),
        measurement_post_psf_physical=_tensor("measurement_post_psf_physical"),
        reference_amplitude=_tensor("reference_amplitude"),
        reference_amplitude_source=str(state["reference_amplitude_source"]),
        metadata=metadata,
        derived_geometry=derived,
    )

    target_batch = int(batch_size)
    persisted_batch = int(reference.batch_size)
    persisted_batch_policy = str(reference.metadata.get("batch_policy", "") or "").strip().lower()
    batch_resolution = "exact"
    if reference.batch_size == 1 and target_batch > 1:
        reference = reference.repeat_runs(target_batch)
        batch_resolution = "singleton_broadcast"
    elif reference.batch_size != target_batch:
        if persisted_batch_policy == "broadcast":
            _assert_persisted_broadcast_reference_is_batch_invariant(reference, tensor_path)
            reference = reference.slice(0, 1)
            if target_batch > 1:
                reference = reference.repeat_runs(target_batch)
            batch_resolution = "persisted_broadcast_retarget"
        else:
            raise ValueError(
                "Persisted lens-light reference batch B=%d does not match target B=%d "
                "and is not a broadcast reference (batch_policy=%r): %s"
                % (reference.batch_size, target_batch, persisted_batch_policy or None, tensor_path)
            )

    if int(reference.model_domain_target.shape[1]) != int(channels):
        raise ValueError(
            "Persisted lens-light reference channels C=%d do not match target C=%d"
            % (int(reference.model_domain_target.shape[1]), int(channels))
        )
    expected_model_tail = (int(channels), int(operator.lens_light_pixels), int(operator.lens_light_pixels))
    expected_measurement_tail = (int(channels), int(operator.pixels), int(operator.pixels))
    if tuple(reference.model_domain_target.shape[1:]) != expected_model_tail:
        raise ValueError(
            "Persisted lens-light reference model shape %s does not match operator %s"
            % (tuple(reference.model_domain_target.shape[1:]), expected_model_tail)
        )
    if tuple(reference.measurement_pre_psf_physical.shape[1:]) != expected_measurement_tail:
        raise ValueError(
            "Persisted lens-light reference measurement shape %s does not match operator %s"
            % (
                tuple(reference.measurement_pre_psf_physical.shape[1:]),
                expected_measurement_tail,
            )
        )

    metadata = dict(reference.metadata)
    metadata.update(
        {
            "persisted_reference_path": str(tensor_path),
            "persisted_reference_manifest_path": (
                str(manifest_path) if manifest_path.is_file() else None
            ),
            "persisted_reference_loaded": True,
            "persisted_reference_original_batch_size": persisted_batch,
            "persisted_reference_target_batch_size": target_batch,
            "persisted_reference_batch_resolution": batch_resolution,
        }
    )
    return ExternalLensLightReference(
        original_physical=reference.original_physical,
        model_normalized_physical=reference.model_normalized_physical,
        model_domain_target=reference.model_domain_target,
        measurement_pre_psf_physical=reference.measurement_pre_psf_physical,
        measurement_post_psf_physical=reference.measurement_post_psf_physical,
        reference_amplitude=reference.reference_amplitude,
        reference_amplitude_source=reference.reference_amplitude_source,
        metadata=metadata,
        derived_geometry=reference.derived_geometry,
    )

@profile_mge_preparation("full_reference", owner_keyword="operator")
def materialize_fitted_lens_light_reference(config_value, *, dataset, operator, batch_size, channels):
    """Fit/load the configured full-map observation reference and materialize it.

    A configured backend must succeed.  There is deliberately no PyAutoLens ->
    SciPy fallback.  The SciPy full-map model is selected only by
    ``backend=scipy_full_mge``.
    """
    config = resolve_lens_light_reference_config(config_value)
    if not config.enabled:
        return None
    inputs = _native_observation_inputs(dataset, operator, config)
    result, manifest, derived, diagnostic_dir = _fit_or_load(inputs, config)

    from .external_lens_light import materialize_external_lens_light_from_physical
    from utils.spatial import map_native_center_to_centered_fov

    spatial_context = getattr(dataset, "observation_spatial_context", None)
    if spatial_context is None:
        native_h, native_w = map(int, result["intrinsic_model"].shape)
        target_native_center_yx = ((native_h - 1) / 2.0, (native_w - 1) / 2.0)
    else:
        target_native_center_yx = (
            float(spatial_context.y_start) + (float(spatial_context.crop_height) - 1.0) / 2.0,
            float(spatial_context.x_start) + (float(spatial_context.crop_width) - 1.0) / 2.0,
        )
    fitted_center_native_yx = tuple(map(float, derived["center_yx_native"]))
    fitted_center_measurement_yx = map_native_center_to_centered_fov(
        fitted_center_native_yx,
        source_pixel_scale_arcsec=float(inputs["pixel_scale_arcsec"]),
        target_native_center_yx=target_native_center_yx,
        target_pixels=int(operator.pixels),
        target_fov_arcsec=float(operator.image_fov),
    )
    fitted_center_model_yx = map_native_center_to_centered_fov(
        fitted_center_native_yx,
        source_pixel_scale_arcsec=float(inputs["pixel_scale_arcsec"]),
        target_native_center_yx=target_native_center_yx,
        target_pixels=int(operator.lens_light_pixels),
        target_fov_arcsec=float(operator.lens_light_fov),
    )
    seed_center_native_yx = tuple(map(float, inputs["center_yx"]))
    shift_pixels = math.hypot(
        fitted_center_native_yx[0] - seed_center_native_yx[0],
        fitted_center_native_yx[1] - seed_center_native_yx[1],
    )
    allowed_shift_pixels = float(config.scipy_center_half_width_arcsec) / float(inputs["pixel_scale_arcsec"])
    if config.backend == "scipy_full_mge" and allowed_shift_pixels > 0.0:
        max_axis_fraction = max(
            abs(fitted_center_native_yx[0] - seed_center_native_yx[0]),
            abs(fitted_center_native_yx[1] - seed_center_native_yx[1]),
        ) / allowed_shift_pixels
        if max_axis_fraction >= 0.8:
            print(
                "[lens-light-reference-center] WARNING fitted SciPy center is near the allowed "
                "center-search boundary; fraction=%.3f" % max_axis_fraction,
                flush=True,
            )
    print(
        "[lens-light-reference-center] seed_native=(%.3f,%.3f) fitted_native=(%.3f,%.3f) "
        "shift=%.3fpx measurement=(%.3f,%.3f) model=(%.3f,%.3f)"
        % (
            seed_center_native_yx[0], seed_center_native_yx[1],
            fitted_center_native_yx[0], fitted_center_native_yx[1],
            shift_pixels,
            fitted_center_measurement_yx[0], fitted_center_measurement_yx[1],
            fitted_center_model_yx[0], fitted_center_model_yx[1],
        ),
        flush=True,
    )

    geometry = {
        "radii_arcsec": torch.as_tensor(derived["radii_arcsec"], dtype=torch.float32).view(1, -1).repeat(int(batch_size), 1),
        "axis_ratios": torch.as_tensor(derived["axis_ratios"], dtype=torch.float32).view(1, -1).repeat(int(batch_size), 1),
        "position_angles_deg": torch.as_tensor(derived["position_angles_deg"], dtype=torch.float32).view(1, -1).repeat(int(batch_size), 1),
        "center_yx": torch.as_tensor(fitted_center_measurement_yx, dtype=torch.float32).view(1, 2).repeat(int(batch_size), 1),
    }
    reference = materialize_external_lens_light_from_physical(
        operator=operator,
        pre_psf_physical=torch.as_tensor(result["intrinsic_model"], dtype=torch.float32).view(1, 1, *result["intrinsic_model"].shape),
        source_fov_arcsec=float(inputs["source_fov_arcsec"]),
        batch_size=int(batch_size),
        channels=int(channels),
        derived_geometry=geometry,
        source_pixel_scale_arcsec=float(inputs["pixel_scale_arcsec"]),
        target_native_center_yx=target_native_center_yx,
        source_metadata={
            "source_kind": "full_lens_light_fit",
            "fit_backend": config.backend,
            "fit_cache_key": result["cache_key"],
            "fit_cache_dir": str(result["cache_dir"]),
            "fit_cache_hit": bool(result["cache_hit"]),
            "fit_diagnostic_dir": str(diagnostic_dir),
            "fit_model_schema_version": FIT_MODEL_SCHEMA_VERSION,
            "derived_schema_version": REFERENCE_DERIVED_SCHEMA_VERSION,
            "derived_cache_key": derived["cache_key"],
            "derived_cache_dir": derived["cache_dir"],
            "derived_source_position_angle_convention": derived["source_position_angle_convention"],
            "derived_position_angle_convention": derived["position_angle_convention"],
            "diagnostic_schema_version": REFERENCE_DIAGNOSTIC_SCHEMA_VERSION,
            "native_observation_path": str(inputs["image_path"]),
            "arc_mask_path": str(inputs["arc_mask_path"]),
            "reference_amplitude_convention": "original_intrinsic_pre_resampling_max_pixel",
            "observation_center_seed_native_yx": list(seed_center_native_yx),
            "foreground_support": dict(inputs["foreground_support"]),
            "fitted_center_native_yx": list(fitted_center_native_yx),
            "fitted_center_measurement_yx": list(fitted_center_measurement_yx),
            "fitted_center_model_yx": list(fitted_center_model_yx),
            "fitted_center_shift_pixels": float(shift_pixels),
            "fitted_center_shift_arcsec": float(shift_pixels) * float(inputs["pixel_scale_arcsec"]),
            "fitted_center_source": str(derived["center_source"]),
            "effective_ellipse_nesting_recovery_used": bool(derived["nesting_recovery_used"]),
            "effective_ellipse_geometry_fallback_used": bool(derived["geometry_fallback_used"]),
            "effective_ellipse_geometry_fallback_method": str(derived["geometry_fallback_method"]),
            "effective_ellipse_geometry_fallback_max_score_ratio": float(derived["geometry_fallback_max_score_ratio"]),
            "effective_ellipse_original_nesting_min": float(derived["original_nesting_min_eigenvalue_relative"]),
            "effective_ellipse_final_nesting_min": float(derived["nesting_min_eigenvalue_relative"]),
            "effective_ellipse_recovery_max_q_change": float(derived["nesting_recovery_max_q_change"]),
            "effective_ellipse_recovery_max_pa_change_deg": float(derived["nesting_recovery_max_pa_change_deg"]),
            "target_native_center_yx": list(target_native_center_yx),
        },
    )
    return reference


def copy_reference_diagnostics_to_run(reference, output_dir):
    if reference is None:
        return None
    metadata = dict(reference.metadata)
    source = metadata.get("fit_diagnostic_dir")
    if not source:
        return None
    source = Path(source)
    if not source.is_dir():
        raise RuntimeError("Cached lens-light reference diagnostic directory is missing: %s" % source)
    output = Path(output_dir)
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(source, output)
    manifest = {
        "fit_backend": metadata.get("fit_backend"),
        "fit_cache_key": metadata.get("fit_cache_key"),
        "fit_cache_dir": metadata.get("fit_cache_dir"),
        "fit_cache_hit": metadata.get("fit_cache_hit"),
        "derived_schema_version": metadata.get("derived_schema_version"),
        "derived_cache_key": metadata.get("derived_cache_key"),
        "derived_position_angle_convention": metadata.get("derived_position_angle_convention"),
        "resolved_geometry_source": "full_lens_light_reference",
    }
    (output / "reference_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return output


FULL_REFERENCE_PROGRESS_INTERVAL_SECONDS = 30.0


def _fit_prepared_full_reference_sample(inputs, config, sample_id):
    print(f"[mock-full-mge] sample={sample_id} stage=fit/cache start",flush=True)
    def progress(stage):
        print(f"[mock-full-mge] sample={sample_id} stage={stage}",flush=True)
    return _fit_or_load(inputs,config,progress=progress)


def prepared_mock_reference_fit_inputs(config, *, payload, masks, operator, cache_root):
    """Adapt saved noisy inputs and canonical masks; no new mock realization."""
    if not config.enabled or config.backend != "scipy_full_mge":
        raise ValueError("prepared mock full references require enabled scipy_full_mge")
    if config.arc_mask_path is not None or config.persisted_reference_path is not None:
        raise ValueError("prepared mock fitting takes masks and inputs from its saved bundle")
    images = torch.as_tensor(payload["measurement"]).detach().cpu().numpy()
    noise = torch.as_tensor(payload["noise_sigma"]).detach().cpu().numpy()
    if images.ndim != 4 or images.shape[1] != 1 or images.shape != noise.shape:
        raise ValueError("prepared full-MGE fitting requires single-band BCHW images/noise")
    count, _, height, width = images.shape
    if height != width or height != int(operator.pixels) or masks.batch_size != count:
        raise ValueError("prepared full-MGE batch/grid differs from operator or masks")
    centres = torch.as_tensor(payload["observation_center"]["center_yx"]).cpu().numpy()
    if centres.shape != (count, 2):
        raise ValueError("prepared full-MGE foreground centres must have shape [B,2]")
    pixel_scale = float(operator.image_fov) / int(operator.pixels)
    psfs = torch.as_tensor(payload["psf"]).cpu().numpy()
    if psfs.ndim != 3 or psfs.shape[0] != count:
        raise ValueError("prepared full-MGE PSFs must have shape [B,H,W]")
    fit_inputs = []
    for index, sample_id in enumerate(masks.sample_ids):
        image, sigma = images[index, 0], noise[index, 0]
        arc = masks.arc_pixels[index, 0].cpu().numpy().astype(bool)
        valid = masks.valid_pixel_mask[index, 0].cpu().numpy().astype(bool)
        valid &= np.isfinite(image) & np.isfinite(sigma) & (sigma > 0)
        centre = tuple(map(float, centres[index]))
        radius = _fit_radius_pixels(image.shape, centre, config.fit_edge_margin_pixels)
        fit_mask, support = _fit_mask(
            valid, arc, centre, radius,
            protected_core_radius_pixels=config.protected_core_radius_arcsec / pixel_scale,
            core_admission=config.core_admission, core_min_unmasked_fraction=config.core_min_unmasked_fraction,
        )
        inputs = dict(
            image=image.astype(np.float64), noise=sigma.astype(np.float64),
            valid_mask=valid, arc_mask=arc, psf=_normalize_psf(psfs[index]),
            center_yx=centre, pixel_scale_arcsec=pixel_scale,
            fit_radius_pixels=radius, fit_mask=fit_mask,
            foreground_support=support, source_fov_arcsec=float(operator.image_fov),
            cache_root=Path(cache_root) / config.backend,
        )
        fit_inputs.append(inputs)
    return fit_inputs


def materialize_prepared_mock_lens_light_reference(
    config_value, *, payload, masks, operator, cache_root, workers=1
):
    """Fit each prepared noisy mock with the observation SciPy full-map owner.

    This explicit CPU preparation path never constructs a mock or fits GT light.
    Geometry and physical images retain the saved sample ordering. Existing
    source/target masks and protected-core policy are not modified.
    """
    config = resolve_lens_light_reference_config(config_value)
    if int(workers) < 1:
        raise ValueError("full-MGE fit workers must be positive")
    fit_inputs = prepared_mock_reference_fit_inputs(config, payload=payload, masks=masks,
        operator=operator, cache_root=cache_root)
    count = len(fit_inputs)
    models, geometries, records = [], [], []
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
    import multiprocessing
    started = time.monotonic()
    workers = min(int(workers),count)
    fitted = [None] * count
    completed = 0
    print(f"[mock-full-mge] stage=start samples={count} workers={workers} backend={config.backend}",flush=True)

    def record(index, result):
        nonlocal completed
        fitted[index] = result
        completed += 1
        print(f"[mock-full-mge] completed={completed}/{count} sample={masks.sample_ids[index]} "
              f"cache_hit={result[0]['cache_hit']} elapsed_s={time.monotonic()-started:.1f}",flush=True)

    if workers == 1:
        for index, inputs in enumerate(fit_inputs):
            try:
                record(index,_fit_prepared_full_reference_sample(inputs,config,masks.sample_ids[index]))
            except Exception as exc:
                print(f"[mock-full-mge] FAILED sample={masks.sample_ids[index]} error={exc!r}",flush=True)
                raise
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as executor:
            pending = {executor.submit(_fit_prepared_full_reference_sample,inputs,config,masks.sample_ids[index]): index
                       for index,inputs in enumerate(fit_inputs)}
            while pending:
                done, _not_done = wait(pending,timeout=FULL_REFERENCE_PROGRESS_INTERVAL_SECONDS,
                                       return_when=FIRST_COMPLETED)
                if not done:
                    print(f"[mock-full-mge] heartbeat completed={completed}/{count} pending={len(pending)} "
                          f"elapsed_s={time.monotonic()-started:.1f}",flush=True)
                for future in done:
                    index = pending.pop(future)
                    try:
                        record(index,future.result())
                    except Exception as exc:
                        for queued in pending:
                            queued.cancel()
                        print(f"[mock-full-mge] FAILED sample={masks.sample_ids[index]} error={exc!r}; "
                              "queued fits cancelled; waiting for active workers to exit",flush=True)
                        raise RuntimeError(f"full-MGE fit failed for {masks.sample_ids[index]}: {exc}") from exc
    # Results are stored by physical index, independent of completion order.
    for sample_id,(result,manifest,derived,diagnostic_dir) in zip(masks.sample_ids,fitted):
        models.append(torch.as_tensor(result["intrinsic_model"],dtype=torch.float32))
        geometries.append(derived)
        records.append(dict(sample_id=sample_id,fit_cache_key=result["cache_key"],
            fit_cache_dir=result["cache_dir"],fit_cache_hit=result["cache_hit"],
            fit_diagnostic_dir=str(diagnostic_dir),
            chi2_per_fit_pixel=manifest["fit_summary"]["chi2_per_fit_pixel"],
            effective_ellipse_nesting_recovery_used=bool(derived["nesting_recovery_used"]),
            effective_ellipse_original_nesting_min=float(derived["original_nesting_min_eigenvalue_relative"]),
            effective_ellipse_final_nesting_min=float(derived["nesting_min_eigenvalue_relative"]),
            effective_ellipse_recovery_max_q_change=float(derived["nesting_recovery_max_q_change"]),
            effective_ellipse_recovery_max_pa_change_deg=float(derived["nesting_recovery_max_pa_change_deg"])))
    print(f"[mock-full-mge] stage=assemble samples={count}",flush=True)
    geometry = {
        "radii_arcsec": torch.tensor(np.stack([g["radii_arcsec"] for g in geometries])),
        "axis_ratios": torch.tensor(np.stack([g["axis_ratios"] for g in geometries])),
        "position_angles_deg": torch.tensor(np.stack([g["position_angles_deg"] for g in geometries])),
        "center_yx": torch.tensor(np.stack([g["center_yx_native"] for g in geometries])),
    }
    from .external_lens_light import materialize_external_lens_light_from_physical
    reference = materialize_external_lens_light_from_physical(
        operator=operator, pre_psf_physical=torch.stack(models)[:, None],
        source_fov_arcsec=float(operator.image_fov), batch_size=count, channels=1,
        derived_geometry=geometry,
        source_metadata=dict(
            source_kind="prepared_mock_full_lens_light_fit", fit_backend=config.backend,
            sample_ids=list(masks.sample_ids), per_sample_fits=records,
            derived_position_angle_convention=CANONICAL_LENS_LIGHT_PA_CONVENTION,
        ),
    )
    # Even identical fitted images retain physical sample identity, never broadcast.
    reference.metadata["batch_policy"] = "per_sample"
    print(f"[mock-full-mge] stage=complete samples={count} elapsed_s={time.monotonic()-started:.1f}",flush=True)
    return reference
