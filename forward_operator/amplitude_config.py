from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np

try:
    from omegaconf import DictConfig, ListConfig, OmegaConf
except Exception:  # pragma: no cover
    DictConfig = dict
    ListConfig = list
    OmegaConf = None


_VALID_COMPONENT_MODES = {"absorbed", "fit"}
_VALID_UPDATE_MODES = {"least_squares", "damped_least_squares", "gradient", "region_balanced_joint_least_squares"}
_VALID_MASK_MODES = {
    "full",
    "source_gradient",
    "convergence_gradient",
    "lens_light_gradient",
    "arc",
    "outside_arc",
}
_VALID_BOUNDS_MODES = {"absolute", "init_relative", "mge_relative", "arc_intensity_relative"}
_VALID_PARAMETERIZATIONS = {"shared_scalar", "per_band_scalar", "per_source_plane_scalar"}
_VALID_INIT_MODES = {
    "constant",
    "auto",
    "mge",
    "per_band",
    "auto_per_band",
    "per_source_plane",
    "lower_bound",
}
_VALID_BAND_WEIGHT_SCHEMES = {"constant", "linear", "cosine"}
_VALID_STAGE_NAMES = {"daps", "pnpdm", "dps"}
_VALID_STAGE_INITIAL_VALUES = {"config", "previous_stage"}
_VALID_STAGE_FIT_POLICIES = {"frozen", "fit", "scheduled"}
_VALID_LENS_LIGHT_FIT_TARGET_MODES = {"observation_minus_source", "observation"}
DEFAULT_LENS_LIGHT_MGE_AMPLITUDE_REFERENCE_MAX_SCALE = 1.5


_MATERIALIZED_SYNTHETIC_ARC_MASK_TYPES = {
    "synthetic_lensed_source_arc",
    "synthetic_lensed_source_ring",
    "synthetic_lensed_source_baseline",
}


@dataclass(frozen=True)
class AmplitudeInitConfig:
    mode: str
    value: Any = None
    values: Any = None


@dataclass(frozen=True)
class AmplitudeBoundsConfig:
    mode: str
    minimum: Any = None
    maximum: Any = None
    lower_factor: Optional[float] = None
    upper_factor: Optional[float] = None
    measurement_upper_floor_factor: Optional[float] = None
    intensity_percentile: Optional[float] = None
    assumed_source_fraction: Optional[float] = None
    support_min: Optional[float] = None
    support_max: Optional[float] = None


@dataclass(frozen=True)
class LensLightMGEConfig:
    fit_radius_pixels: float
    num_gaussians: int
    sigma_min_pixels: float
    sigma_max_pixels: Optional[float]
    center_half_width_pixels: float
    axis_ratio_min: float
    failure_policy: str = "error"
    extended_retry_maxiter: int = 180
    fallback_mode: str = "measurement_peak"
    peak_qc_sigma: float = 3.0
    amplitude_reference_max_scale: float = DEFAULT_LENS_LIGHT_MGE_AMPLITUDE_REFERENCE_MAX_SCALE

    recovery_radius_pixels: Optional[float] = None

    @property
    def resolved_sigma_max_pixels(self) -> float:
        if self.sigma_max_pixels is None:
            return float(self.fit_radius_pixels)
        return float(self.sigma_max_pixels)


@dataclass(frozen=True)
class AmplitudeStagePolicy:
    initial_value: str
    fit_policy: str
    release_fraction: Optional[float] = None


@dataclass(frozen=True)
class AmplitudeComponentConfig:
    name: str
    mode: str
    parameterization: str
    init: AmplitudeInitConfig
    fixed: bool
    unfreeze_after: Optional[int]
    bounds: Optional[AmplitudeBoundsConfig]
    damping: float
    lr: float
    fit_mask: Dict[str, Any]
    fit_target_mode: Optional[str]
    fit_band_weights: Optional[Dict[str, Any]]
    stage_policy: Dict[str, AmplitudeStagePolicy]
    mge: Optional[LensLightMGEConfig]

    @property
    def is_fit(self) -> bool:
        return self.mode == "fit"

    @property
    def is_absorbed(self) -> bool:
        return self.mode == "absorbed"


@dataclass(frozen=True)
class AmplitudeFittingConfig:
    update_mode: str
    eps: float
    ridge: float
    joint_fit_mask: Dict[str, Any]
    region_normalization: str
    source_region_weight: float
    lens_light_region_weight: float


@dataclass(frozen=True)
class AmplitudeConfig:
    source: AmplitudeComponentConfig
    lens_light: AmplitudeComponentConfig
    fitting: AmplitudeFittingConfig


def _plain(obj: Any) -> Any:
    if OmegaConf is not None and isinstance(obj, (DictConfig, ListConfig)):
        return OmegaConf.to_container(obj, resolve=True)
    return obj


def _require_mapping(cfg: Any, *, context: str) -> Dict[str, Any]:
    cfg = _plain(cfg)
    if not isinstance(cfg, Mapping):
        raise ValueError(f"{context} must be a mapping")
    return dict(cfg)


def _require_key(cfg: Mapping[str, Any], key: str, *, context: str) -> Any:
    if key not in cfg:
        raise ValueError(f"{context}.{key} is required")
    return cfg[key]


def _normalize_token(value: Any, *, context: str) -> str:
    if value is None:
        raise ValueError(f"{context} is required")
    token = str(value).strip().lower()
    if token in {"", "none", "null"}:
        raise ValueError(f"{context} must not be null")
    return token


def _optional_int(value: Any, *, context: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    try:
        return int(value)
    except Exception as exc:
        raise ValueError(f"{context} must be null or an integer") from exc


def _optional_float(value: Any, *, context: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    try:
        out = float(value)
    except Exception as exc:
        raise ValueError(f"{context} must be null or numeric") from exc
    return out


def _require_bool(value: Any, *, context: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{context} must be a boolean")


def _require_float(value: Any, *, context: str) -> float:
    try:
        return float(value)
    except Exception as exc:
        raise ValueError(f"{context} must be numeric") from exc


def _validate_bound(value: Any, *, context: str) -> Any:
    if value is None:
        raise ValueError(f"{context} is required; use a numeric value")
    return value


def _reject_unknown_keys(cfg: Mapping[str, Any], allowed: set, *, context: str) -> None:
    unknown = sorted(set(cfg.keys()) - set(allowed))
    if unknown:
        raise ValueError(f"{context} has unknown keys: {unknown}")


def _parse_bounds(raw: Any, *, context: str) -> AmplitudeBoundsConfig:
    cfg = _require_mapping(raw, context=context)
    mode = _normalize_token(_require_key(cfg, "mode", context=context), context=f"{context}.mode")
    if mode not in _VALID_BOUNDS_MODES:
        raise ValueError(f"{context}.mode must be one of {sorted(_VALID_BOUNDS_MODES)}, got {mode!r}")
    if mode == "absolute":
        _reject_unknown_keys(cfg, {"mode", "min", "max"}, context=context)
        return AmplitudeBoundsConfig(
            mode=mode,
            minimum=_validate_bound(_require_key(cfg, "min", context=context), context=f"{context}.min"),
            maximum=_validate_bound(_require_key(cfg, "max", context=context), context=f"{context}.max"),
        )
    if mode == "init_relative":
        _reject_unknown_keys(cfg, {"mode", "lower_factor", "upper_factor"}, context=context)
        lower = _require_float(_require_key(cfg, "lower_factor", context=context), context=f"{context}.lower_factor")
        upper = _require_float(_require_key(cfg, "upper_factor", context=context), context=f"{context}.upper_factor")
        if lower < 0.0 or upper < 0.0:
            raise ValueError(f"{context}.lower_factor and {context}.upper_factor must be non-negative")
        if lower > upper:
            raise ValueError(f"{context}.lower_factor must be <= {context}.upper_factor")
        return AmplitudeBoundsConfig(mode=mode, lower_factor=lower, upper_factor=upper)

    if mode == "arc_intensity_relative":
        _reject_unknown_keys(
            cfg,
            {
                "mode", "min", "max", "lower_factor", "upper_factor",
                "intensity_percentile", "assumed_source_fraction",
                "support_min", "support_max",
            },
            context=context,
        )
        for tombstone_key in ("min", "max"):
            if tombstone_key in cfg and cfg[tombstone_key] is not None:
                raise ValueError(
                    f"{context}.{tombstone_key} must be null when switching a recursively merged "
                    "absolute bound to mode='arc_intensity_relative'"
                )
        lower = _require_float(_require_key(cfg, "lower_factor", context=context), context=f"{context}.lower_factor")
        upper = _require_float(_require_key(cfg, "upper_factor", context=context), context=f"{context}.upper_factor")
        percentile = _require_float(
            _require_key(cfg, "intensity_percentile", context=context),
            context=f"{context}.intensity_percentile",
        )
        source_fraction = _require_float(
            _require_key(cfg, "assumed_source_fraction", context=context),
            context=f"{context}.assumed_source_fraction",
        )
        support_min = _require_float(
            _require_key(cfg, "support_min", context=context),
            context=f"{context}.support_min",
        )
        support_max = _require_float(
            _require_key(cfg, "support_max", context=context),
            context=f"{context}.support_max",
        )
        if not (0.0 < lower < upper):
            raise ValueError(f"{context} requires 0 < lower_factor < upper_factor")
        if not (0.0 < percentile < 1.0):
            raise ValueError(f"{context}.intensity_percentile must lie in (0,1)")
        if source_fraction <= 0.0:
            raise ValueError(f"{context}.assumed_source_fraction must be > 0")
        if not (0.0 < support_min < support_max):
            raise ValueError(f"{context} requires 0 < support_min < support_max")
        width_ratio = upper / lower
        if support_min * width_ratio > support_max:
            raise ValueError(
                f"{context} support [{support_min},{support_max}] is narrower than "
                f"the requested width ratio {width_ratio}"
            )
        return AmplitudeBoundsConfig(
            mode=mode,
            lower_factor=lower,
            upper_factor=upper,
            intensity_percentile=percentile,
            assumed_source_fraction=source_fraction,
            support_min=support_min,
            support_max=support_max,
        )

    _reject_unknown_keys(
        cfg,
        {"mode", "upper_factor", "measurement_upper_floor_factor"},
        context=context,
    )
    upper = _require_float(
        _require_key(cfg, "upper_factor", context=context),
        context=f"{context}.upper_factor",
    )
    measurement_floor = _optional_float(
        _require_key(cfg, "measurement_upper_floor_factor", context=context),
        context=f"{context}.measurement_upper_floor_factor",
    )
    if upper <= 1.0:
        raise ValueError(f"{context}.upper_factor must be greater than 1 for mode='mge_relative'")
    if measurement_floor is not None and measurement_floor <= 1.0:
        raise ValueError(
            f"{context}.measurement_upper_floor_factor must be null or greater than 1 "
            "for mode='mge_relative'"
        )
    return AmplitudeBoundsConfig(
        mode=mode,
        upper_factor=upper,
        measurement_upper_floor_factor=measurement_floor,
    )


def _parse_lens_light_mge(raw: Any, *, context: str) -> LensLightMGEConfig:
    cfg = _require_mapping(raw, context=context)
    required = {
        "fit_radius_pixels",
        "num_gaussians",
        "sigma_min_pixels",
        "sigma_max_pixels",
        "center_half_width_pixels",
        "axis_ratio_min",
    }
    optional = {
        "failure_policy",
        "extended_retry_maxiter",
        "recovery_radius_pixels",
        "fallback_mode",
        "peak_qc_sigma",
        "amplitude_reference_max_scale",
    }
    _reject_unknown_keys(cfg, required | optional, context=context)
    for key in sorted(required):
        _require_key(cfg, key, context=context)

    fit_radius = _require_float(
        cfg["fit_radius_pixels"],
        context=f"{context}.fit_radius_pixels",
    )
    try:
        num_gaussians = int(cfg["num_gaussians"])
    except Exception as exc:
        raise ValueError(f"{context}.num_gaussians must be an integer") from exc
    sigma_min = _require_float(
        cfg["sigma_min_pixels"],
        context=f"{context}.sigma_min_pixels",
    )
    sigma_max = _optional_float(
        cfg["sigma_max_pixels"],
        context=f"{context}.sigma_max_pixels",
    )
    center_half_width = _require_float(
        cfg["center_half_width_pixels"],
        context=f"{context}.center_half_width_pixels",
    )
    axis_ratio_min = _require_float(
        cfg["axis_ratio_min"],
        context=f"{context}.axis_ratio_min",
    )
    failure_policy = _normalize_token(
        cfg.get("failure_policy", "error"),
        context=f"{context}.failure_policy",
    )
    if failure_policy not in {"error", "robust"}:
        raise ValueError(
            f"{context}.failure_policy must be 'error' or 'robust', got {failure_policy!r}"
        )
    try:
        extended_retry_maxiter = int(cfg.get("extended_retry_maxiter", 180))
    except Exception as exc:
        raise ValueError(f"{context}.extended_retry_maxiter must be an integer") from exc
    if extended_retry_maxiter < 1:
        raise ValueError(f"{context}.extended_retry_maxiter must be >= 1")
    fallback_mode = _normalize_token(
        cfg.get("fallback_mode", "measurement_peak"),
        context=f"{context}.fallback_mode",
    )
    if fallback_mode != "measurement_peak":
        raise ValueError(
            f"{context}.fallback_mode currently supports only 'measurement_peak', got {fallback_mode!r}"
        )
    peak_qc_sigma = _require_float(
        cfg.get("peak_qc_sigma", 3.0),
        context=f"{context}.peak_qc_sigma",
    )
    if not np.isfinite(peak_qc_sigma) or peak_qc_sigma <= 0.0:
        raise ValueError(f"{context}.peak_qc_sigma must be finite and positive")
    amplitude_reference_max_scale = _require_float(
        cfg.get(
            "amplitude_reference_max_scale",
            DEFAULT_LENS_LIGHT_MGE_AMPLITUDE_REFERENCE_MAX_SCALE,
        ),
        context=f"{context}.amplitude_reference_max_scale",
    )
    if (
        not np.isfinite(amplitude_reference_max_scale)
        or amplitude_reference_max_scale < 1.0
    ):
        raise ValueError(
            f"{context}.amplitude_reference_max_scale must be finite and >= 1"
        )

    if not np.isfinite(fit_radius) or fit_radius <= 0.0:
        raise ValueError(f"{context}.fit_radius_pixels must be finite and positive")
    if num_gaussians < 2:
        raise ValueError(f"{context}.num_gaussians must be at least 2")
    if not np.isfinite(sigma_min) or sigma_min <= 0.0:
        raise ValueError(f"{context}.sigma_min_pixels must be finite and positive")
    resolved_sigma_max = fit_radius if sigma_max is None else sigma_max
    if not np.isfinite(resolved_sigma_max) or resolved_sigma_max <= sigma_min:
        raise ValueError(
            f"{context}.sigma_max_pixels must resolve above sigma_min_pixels; "
            f"got sigma_min_pixels={sigma_min}, resolved_sigma_max_pixels={resolved_sigma_max}"
        )
    if not np.isfinite(center_half_width) or center_half_width < 0.0:
        raise ValueError(f"{context}.center_half_width_pixels must be finite and non-negative")
    if not np.isfinite(axis_ratio_min) or not 0.0 < axis_ratio_min <= 1.0:
        raise ValueError(f"{context}.axis_ratio_min must lie in (0, 1]")

    recovery = cfg.get("recovery_radius_pixels")
    if recovery is not None:
        recovery = float(recovery)
        if not np.isfinite(recovery) or recovery <= fit_radius:
            raise ValueError(f"{context}.recovery_radius_pixels must exceed the primary aperture")
        if failure_policy != "robust":
            raise ValueError(f"{context}.recovery_radius_pixels requires failure_policy=robust")
    return LensLightMGEConfig(
        recovery_radius_pixels=recovery,
        fit_radius_pixels=float(fit_radius),
        num_gaussians=int(num_gaussians),
        sigma_min_pixels=float(sigma_min),
        sigma_max_pixels=None if sigma_max is None else float(sigma_max),
        center_half_width_pixels=float(center_half_width),
        axis_ratio_min=float(axis_ratio_min),
        failure_policy=str(failure_policy),
        extended_retry_maxiter=int(extended_retry_maxiter),
        fallback_mode=str(fallback_mode),
        peak_qc_sigma=float(peak_qc_sigma),
        amplitude_reference_max_scale=float(amplitude_reference_max_scale),
    )


def _parse_arc_mask(raw: Any, *, context: str) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    cfg = _require_mapping(raw, context=context)
    mask_type = _normalize_token(
        _require_key(cfg, "type", context=context),
        context=f"{context}.type",
    )

    # Materialized synthetic masks are immutable bundle selectors. Their
    # geometry is owned by task.operator.synthetic_lensed_source_masks and the
    # precomputed LensedSourceMaskBundle, so amplitude consumers must not carry
    # a second centre/radius/path schema.
    if mask_type in _MATERIALIZED_SYNTHETIC_ARC_MASK_TYPES:
        tombstone_keys = {
            "center_mode", "center_x", "center_y",
            "center_search_radius_pixels", "center_search_radius_arcsec", "path",
            "inner_radius_pixels", "outer_radius_pixels",
            "inner_radius_arcsec", "outer_radius_arcsec",
            "inner_er_ratio", "outer_er_ratio", "er_source",
            "ring_min_radius_pixels", "ring_min_radius_arcsec",
            "pixels_min_radius_pixels", "pixels_min_radius_arcsec",
            "pixels_min_radius_er_ratio",
        }
        _reject_unknown_keys(cfg, {"type"} | tombstone_keys, context=context)
        stale = sorted(key for key in tombstone_keys if cfg.get(key, None) is not None)
        if stale:
            raise ValueError(
                f"{context} materialized synthetic mask requires null tombstones for inherited "
                f"geometry keys; non-null keys={stale}"
            )
        return {"arc_mask_type": mask_type}

    required = (
        "type",
        "center_mode",
        "center_x",
        "center_y",
        "center_search_radius_pixels",
        "center_search_radius_arcsec",
        "path",
        "inner_radius_pixels",
        "outer_radius_pixels",
        "inner_radius_arcsec",
        "outer_radius_arcsec",
        "inner_er_ratio",
        "outer_er_ratio",
        "er_source",
        "ring_min_radius_pixels",
        "ring_min_radius_arcsec",
        "pixels_min_radius_pixels",
        "pixels_min_radius_arcsec",
        "pixels_min_radius_er_ratio",
    )
    for key in required:
        _require_key(cfg, key, context=context)
    return {
        "arc_mask_type": mask_type,
        "center_mode": cfg["center_mode"],
        "center_x": cfg["center_x"],
        "center_y": cfg["center_y"],
        "center_search_radius_pixels": cfg["center_search_radius_pixels"],
        "center_search_radius_arcsec": cfg["center_search_radius_arcsec"],
        "arc_mask_path": cfg["path"],
        "arc_mask_inner_radius_pixels": cfg["inner_radius_pixels"],
        "arc_mask_outer_radius_pixels": cfg["outer_radius_pixels"],
        "arc_mask_inner_radius_arcsec": cfg["inner_radius_arcsec"],
        "arc_mask_outer_radius_arcsec": cfg["outer_radius_arcsec"],
        "arc_mask_inner_er_ratio": cfg["inner_er_ratio"],
        "arc_mask_outer_er_ratio": cfg["outer_er_ratio"],
        "arc_mask_er_source": cfg["er_source"],
        "arc_mask_ring_min_radius_pixels": cfg["ring_min_radius_pixels"],
        "arc_mask_ring_min_radius_arcsec": cfg["ring_min_radius_arcsec"],
        "arc_mask_pixels_min_radius_pixels": cfg["pixels_min_radius_pixels"],
        "arc_mask_pixels_min_radius_arcsec": cfg["pixels_min_radius_arcsec"],
        "arc_mask_pixels_min_radius_er_ratio": cfg["pixels_min_radius_er_ratio"],
    }


def _parse_fit_band_weights(raw: Any, *, context: str) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    cfg = _require_mapping(raw, context=context)
    _reject_unknown_keys(cfg, {"start", "final", "scheme", "transition_start", "transition_end"}, context=context)
    start = _plain(_require_key(cfg, "start", context=context))
    final = _plain(_require_key(cfg, "final", context=context))
    if not isinstance(start, (list, tuple)) or not isinstance(final, (list, tuple)):
        raise ValueError(f"{context}.start and {context}.final must be band-weight lists")
    if len(start) != len(final) or len(start) < 1:
        raise ValueError(f"{context}.start and {context}.final must have the same non-zero length")
    try:
        start_vals = [float(v) for v in start]
        final_vals = [float(v) for v in final]
    except Exception as exc:
        raise ValueError(f"{context}.start/final entries must be numeric") from exc
    if any(v < 0.0 for v in start_vals + final_vals):
        raise ValueError(f"{context}.start/final entries must be non-negative")
    scheme = _normalize_token(_require_key(cfg, "scheme", context=context), context=f"{context}.scheme")
    if scheme not in _VALID_BAND_WEIGHT_SCHEMES:
        raise ValueError(f"{context}.scheme must be one of {sorted(_VALID_BAND_WEIGHT_SCHEMES)}, got {scheme!r}")
    transition_start = _optional_int(
        _require_key(cfg, "transition_start", context=context),
        context=f"{context}.transition_start",
    )
    transition_end = _optional_int(
        _require_key(cfg, "transition_end", context=context),
        context=f"{context}.transition_end",
    )
    if transition_start is None or transition_end is None:
        raise ValueError(f"{context}.transition_start and transition_end must be explicit integers")
    if transition_start < 0 or transition_end < 0:
        raise ValueError(f"{context}.transition_start and transition_end must be non-negative")
    if transition_end < transition_start:
        raise ValueError(f"{context}.transition_end must be >= transition_start")
    return {
        "start": start_vals,
        "final": final_vals,
        "scheme": scheme,
        "transition_start": transition_start,
        "transition_end": transition_end,
    }



def _parse_init(raw: Any, *, context: str, name: str, component_mode: str, parameterization: str) -> AmplitudeInitConfig:
    cfg = _require_mapping(raw, context=context)
    mode = _normalize_token(_require_key(cfg, "mode", context=context), context=f"{context}.mode")
    if mode not in _VALID_INIT_MODES:
        raise ValueError(f"{context}.mode must be one of {sorted(_VALID_INIT_MODES)}, got {mode!r}")

    if parameterization == "shared_scalar":
        if mode == "constant":
            _reject_unknown_keys(cfg, {"mode", "value"}, context=context)
            value = _require_key(cfg, "value", context=context)
            if isinstance(value, (list, tuple, ListConfig)):
                raise ValueError(
                    f"{context}.value must be a scalar for parameterization='shared_scalar'. "
                    "Use top-level amplitude_init_sweeps for run-cycled scalar initializers."
                )
            _require_float(value, context=f"{context}.value")
            init = AmplitudeInitConfig(mode=mode, value=value)
        elif mode in {"auto", "mge"}:
            _reject_unknown_keys(cfg, {"mode"}, context=context)
            if name != "lens_light":
                raise ValueError(f"{context}.mode={mode!r} is only supported for lens_light")
            init = AmplitudeInitConfig(mode=mode)
        elif mode == "lower_bound":
            # Hydra/OmegaConf recursively merges mapping-valued config nodes.
            # Experiment profiles that switch a base ``constant`` initializer to
            # ``lower_bound`` therefore need an explicit null tombstone for the
            # inherited ``value`` field.  Accept only null here: a numerical
            # value would be ambiguous and remains an error.
            _reject_unknown_keys(cfg, {"mode", "value"}, context=context)
            if cfg.get("value", None) is not None:
                raise ValueError(
                    f"{context}.value must be null/omitted when mode='lower_bound'"
                )
            init = AmplitudeInitConfig(mode=mode)
        else:
            raise ValueError(
                f"{context}.mode={mode!r} is incompatible with parameterization='shared_scalar'. "
                "Use mode='constant', mode='lower_bound', mode='auto', or mode='mge'."
            )
    elif parameterization == "per_band_scalar":
        if mode == "per_band":
            _reject_unknown_keys(cfg, {"mode", "values"}, context=context)
            values = _plain(_require_key(cfg, "values", context=context))
            if not isinstance(values, (Mapping, list, tuple)):
                raise ValueError(f"{context}.values must be a band-name mapping or a list")
            init = AmplitudeInitConfig(mode=mode, values=values)
        elif mode == "auto_per_band":
            _reject_unknown_keys(cfg, {"mode"}, context=context)
            if name != "lens_light":
                raise ValueError(f"{context}.mode='auto_per_band' is only supported for lens_light")
            init = AmplitudeInitConfig(mode=mode)
        else:
            raise ValueError(
                f"{context}.mode={mode!r} is incompatible with parameterization='per_band_scalar'. "
                "Use mode='per_band' or mode='auto_per_band'."
            )
    elif parameterization == "per_source_plane_scalar":
        if name != "source":
            raise ValueError(
                f"{context}.parameterization='per_source_plane_scalar' is only supported for source"
            )
        if mode == "per_source_plane":
            _reject_unknown_keys(cfg, {"mode", "values"}, context=context)
            values = _plain(_require_key(cfg, "values", context=context))
            if not isinstance(values, (list, tuple)) or len(values) < 1:
                raise ValueError(f"{context}.values must be a non-empty source-plane list")
            try:
                [float(v) for v in values]
            except Exception as exc:
                raise ValueError(f"{context}.values entries must be numeric") from exc
            init = AmplitudeInitConfig(mode=mode, values=values)
        elif mode == "lower_bound":
            _reject_unknown_keys(cfg, {"mode", "value"}, context=context)
            if cfg.get("value", None) is not None:
                raise ValueError(
                    f"{context}.value must be null/omitted when mode='lower_bound'"
                )
            init = AmplitudeInitConfig(mode=mode)
        else:
            raise ValueError(
                f"{context}.mode={mode!r} is incompatible with "
                "parameterization='per_source_plane_scalar'. "
                "Use mode='per_source_plane' or mode='lower_bound'."
            )
    else:  # pragma: no cover - parameterization is already validated.
        raise ValueError(f"Unsupported amplitude parameterization {parameterization!r}")

    if component_mode == "absorbed":
        if init.mode != "constant":
            raise ValueError(f"{context}.mode must be 'constant' when task.operator.amplitudes.{name}.mode='absorbed'")
        try:
            if float(init.value) != 1.0:
                raise ValueError
        except Exception as exc:
            raise ValueError(f"{context}.value must be 1.0 when task.operator.amplitudes.{name}.mode='absorbed'") from exc
    return init

def _parse_fit_mask(raw: Any, *, context: str) -> Dict[str, Any]:
    cfg = _require_mapping(raw, context=context)
    _reject_unknown_keys(cfg, {"mode", "arc_mask"}, context=context)
    mode = _normalize_token(_require_key(cfg, "mode", context=context), context=f"{context}.mode")
    if mode not in _VALID_MASK_MODES:
        raise ValueError(f"{context}.mode must be one of {sorted(_VALID_MASK_MODES)}, got {mode!r}")
    arc_raw = _require_key(cfg, "arc_mask", context=context)

    if mode in {"arc", "outside_arc"}:
        arc_cfg = _parse_arc_mask(arc_raw, context=f"{context}.arc_mask")
        if arc_cfg is None:
            raise ValueError(f"{context}.arc_mask is required when mode is {mode!r}")
        return {"mode": mode, "arc_mask": arc_cfg}

    if arc_raw is not None:
        raise ValueError(
            f"{context}.arc_mask must be null when mode is {mode!r}; "
            "arc geometry is only valid for mode='arc' or mode='outside_arc'"
        )
    return {"mode": mode, "arc_mask": None}


def _parse_stage_policy(raw: Any, *, context: str, component_mode: str) -> Dict[str, AmplitudeStagePolicy]:
    if raw is None:
        return {}
    cfg = _require_mapping(raw, context=context)
    if not cfg:
        raise ValueError(f"{context} must define at least one sampler stage")
    out: Dict[str, AmplitudeStagePolicy] = {}
    for stage_key, raw_policy in cfg.items():
        stage = _normalize_token(stage_key, context=f"{context} stage name")
        if stage not in _VALID_STAGE_NAMES:
            raise ValueError(f"{context} has unknown stage {stage!r}; expected one of {sorted(_VALID_STAGE_NAMES)}")
        policy_ctx = f"{context}.{stage}"
        policy = _require_mapping(raw_policy, context=policy_ctx)
        _reject_unknown_keys(policy, {"initial_value", "fit_policy", "release_fraction"}, context=policy_ctx)
        initial_value = _normalize_token(
            _require_key(policy, "initial_value", context=policy_ctx),
            context=f"{policy_ctx}.initial_value",
        )
        if initial_value not in _VALID_STAGE_INITIAL_VALUES:
            raise ValueError(
                f"{policy_ctx}.initial_value must be one of {sorted(_VALID_STAGE_INITIAL_VALUES)}, got {initial_value!r}"
            )
        fit_policy = _normalize_token(
            _require_key(policy, "fit_policy", context=policy_ctx),
            context=f"{policy_ctx}.fit_policy",
        )
        if fit_policy not in _VALID_STAGE_FIT_POLICIES:
            raise ValueError(
                f"{policy_ctx}.fit_policy must be one of {sorted(_VALID_STAGE_FIT_POLICIES)}, got {fit_policy!r}"
            )
        release_fraction = _optional_float(policy.get("release_fraction", None), context=f"{policy_ctx}.release_fraction")
        if fit_policy == "scheduled":
            if release_fraction is None:
                raise ValueError(f"{policy_ctx}.release_fraction is required when fit_policy='scheduled'")
            if not (0.0 <= release_fraction <= 1.0):
                raise ValueError(f"{policy_ctx}.release_fraction must be in [0, 1]")
        elif release_fraction is not None:
            raise ValueError(f"{policy_ctx}.release_fraction is only valid when fit_policy='scheduled'")
        if component_mode == "absorbed" and (initial_value != "config" or fit_policy != "frozen"):
            raise ValueError(
                f"{policy_ctx} for absorbed amplitudes must use initial_value='config' and fit_policy='frozen'"
            )
        out[stage] = AmplitudeStagePolicy(
            initial_value=initial_value,
            fit_policy=fit_policy,
            release_fraction=release_fraction,
        )
    return out


def _parse_component(raw: Any, *, name: str) -> AmplitudeComponentConfig:
    context = f"task.operator.amplitudes.{name}"
    cfg = _require_mapping(raw, context=context)
    _reject_unknown_keys(
        cfg,
        {"mode", "parameterization", "init", "fixed", "unfreeze_after", "bounds", "damping", "lr", "fit_mask", "fit_target_mode", "fit_band_weights", "stage_policy", "mge"},
        context=context,
    )
    mode = _normalize_token(_require_key(cfg, "mode", context=context), context=f"{context}.mode")
    if mode not in _VALID_COMPONENT_MODES:
        raise ValueError(f"{context}.mode must be one of {sorted(_VALID_COMPONENT_MODES)}, got {mode!r}")
    parameterization = _normalize_token(
        _require_key(cfg, "parameterization", context=context),
        context=f"{context}.parameterization",
    )
    if parameterization not in _VALID_PARAMETERIZATIONS:
        raise ValueError(
            f"{context}.parameterization must be one of {sorted(_VALID_PARAMETERIZATIONS)}, "
            f"got {parameterization!r}"
        )
    init = _parse_init(
        _require_key(cfg, "init", context=context),
        context=f"{context}.init",
        name=name,
        component_mode=mode,
        parameterization=parameterization,
    )
    fixed = _require_bool(_require_key(cfg, "fixed", context=context), context=f"{context}.fixed")
    unfreeze_after = _optional_int(_require_key(cfg, "unfreeze_after", context=context), context=f"{context}.unfreeze_after")
    if "min" in cfg or "max" in cfg:
        raise ValueError(f"{context}.min/max are not valid. Use {context}.bounds with mode='absolute', mode='init_relative', mode='mge_relative', or mode='arc_intensity_relative'.")
    bounds = None
    if mode == "fit":
        bounds = _parse_bounds(_require_key(cfg, "bounds", context=context), context=f"{context}.bounds")
        if init.mode == "mge" and bounds.mode != "mge_relative":
            raise ValueError(
                f"{context}.init.mode='mge' requires {context}.bounds.mode='mge_relative'"
            )
        if bounds.mode == "mge_relative" and init.mode != "mge":
            raise ValueError(
                f"{context}.bounds.mode='mge_relative' requires {context}.init.mode='mge'"
            )
        if init.mode == "lower_bound" and bounds.mode not in {"absolute", "arc_intensity_relative"}:
            raise ValueError(
                f"{context}.init.mode='lower_bound' requires {context}.bounds.mode='absolute' "
                "or 'arc_intensity_relative'"
            )
        if bounds.mode == "arc_intensity_relative" and name != "source":
            raise ValueError(
                f"{context}.bounds.mode='arc_intensity_relative' is only supported for source"
            )
    elif "bounds" in cfg:
        raise ValueError(f"{context}.bounds is only valid when mode='fit'")
    damping = _require_float(_require_key(cfg, "damping", context=context), context=f"{context}.damping")
    lr = _require_float(_require_key(cfg, "lr", context=context), context=f"{context}.lr")
    if not (0.0 <= damping <= 1.0):
        raise ValueError(f"{context}.damping must be in [0, 1]")
    if lr < 0.0:
        raise ValueError(f"{context}.lr must be non-negative")
    fit_mask = _parse_fit_mask(_require_key(cfg, "fit_mask", context=context), context=f"{context}.fit_mask")
    fit_target_mode = None
    if name == "lens_light":
        fit_target_mode = _normalize_token(
            _require_key(cfg, "fit_target_mode", context=context),
            context=f"{context}.fit_target_mode",
        )
        if fit_target_mode not in _VALID_LENS_LIGHT_FIT_TARGET_MODES:
            raise ValueError(
                f"{context}.fit_target_mode must be one of "
                f"{sorted(_VALID_LENS_LIGHT_FIT_TARGET_MODES)}, got {fit_target_mode!r}"
            )
    elif "fit_target_mode" in cfg:
        raise ValueError(f"{context}.fit_target_mode is only valid for lens_light")
    fit_band_weights = _parse_fit_band_weights(cfg.get("fit_band_weights", None), context=f"{context}.fit_band_weights")
    stage_policy = _parse_stage_policy(cfg.get("stage_policy", None), context=f"{context}.stage_policy", component_mode=mode)
    if name == "lens_light":
        mge = (
            _parse_lens_light_mge(cfg["mge"], context=f"{context}.mge")
            if "mge" in cfg
            else None
        )
        if init.mode == "mge" and mge is None:
            raise ValueError(
                f"{context}.init.mode='mge' requires an explicit {context}.mge mapping"
            )
        if (
            init.mode == "mge"
            and mge is not None
            and mge.failure_policy == "robust"
            and mge.fallback_mode == "measurement_peak"
            and (bounds is None or bounds.measurement_upper_floor_factor is None)
        ):
            raise ValueError(
                f"{context}.mge.failure_policy='robust' with fallback_mode='measurement_peak' "
                "requires bounds.measurement_upper_floor_factor so fallback samples retain a finite upper bound"
            )
    else:
        if "mge" in cfg:
            raise ValueError(f"{context}.mge is only valid for lens_light")
        mge = None

    if mode == "absorbed":
        if not fixed:
            raise ValueError(f"{context}.fixed must be true when mode='absorbed'")
        if unfreeze_after is not None:
            raise ValueError(f"{context}.unfreeze_after must be null when mode='absorbed'")

    return AmplitudeComponentConfig(
        name=name,
        mode=mode,
        parameterization=parameterization,
        init=init,
        fixed=fixed,
        unfreeze_after=unfreeze_after,
        bounds=bounds,
        damping=damping,
        lr=lr,
        fit_mask=fit_mask,
        fit_target_mode=fit_target_mode,
        fit_band_weights=fit_band_weights,
        stage_policy=stage_policy,
        mge=mge,
    )


def parse_amplitudes(raw: Any) -> AmplitudeConfig:
    context = "task.operator.amplitudes"
    cfg = _require_mapping(raw, context=context)
    fitting_raw = _require_mapping(_require_key(cfg, "fitting", context=context), context=f"{context}.fitting")
    update_mode = _normalize_token(
        _require_key(fitting_raw, "update_mode", context=f"{context}.fitting"),
        context=f"{context}.fitting.update_mode",
    )
    if update_mode not in _VALID_UPDATE_MODES:
        raise ValueError(f"{context}.fitting.update_mode must be one of {sorted(_VALID_UPDATE_MODES)}, got {update_mode!r}")
    eps = _require_float(_require_key(fitting_raw, "eps", context=f"{context}.fitting"), context=f"{context}.fitting.eps")
    ridge = _require_float(_require_key(fitting_raw, "ridge", context=f"{context}.fitting"), context=f"{context}.fitting.ridge")
    if eps <= 0.0:
        raise ValueError(f"{context}.fitting.eps must be positive")
    if ridge < 0.0:
        raise ValueError(f"{context}.fitting.ridge must be non-negative")
    joint_fit_mask = _parse_fit_mask(
        _require_key(fitting_raw, "joint_fit_mask", context=f"{context}.fitting"),
        context=f"{context}.fitting.joint_fit_mask",
    )
    region_normalization = str(fitting_raw.get("region_normalization", "inverse_variance_weight_sum")).strip().lower()
    if region_normalization not in {"inverse_variance_weight_sum", "none"}:
        raise ValueError(
            f"{context}.fitting.region_normalization must be 'inverse_variance_weight_sum' or 'none', "
            f"got {region_normalization!r}"
        )
    source_region_weight = _require_float(
        fitting_raw.get("source_region_weight", 1.0),
        context=f"{context}.fitting.source_region_weight",
    )
    lens_light_region_weight = _require_float(
        fitting_raw.get("lens_light_region_weight", 1.0),
        context=f"{context}.fitting.lens_light_region_weight",
    )
    if source_region_weight <= 0.0:
        raise ValueError(f"{context}.fitting.source_region_weight must be positive")
    if lens_light_region_weight <= 0.0:
        raise ValueError(f"{context}.fitting.lens_light_region_weight must be positive")
    source = _parse_component(_require_key(cfg, "source", context=context), name="source")
    lens_light = _parse_component(_require_key(cfg, "lens_light", context=context), name="lens_light")
    if (
        update_mode == "region_balanced_joint_least_squares"
        and lens_light.fit_target_mode != "observation_minus_source"
    ):
        raise ValueError(
            f"{context}.lens_light.fit_target_mode='observation' is incompatible with "
            "fitting.update_mode='region_balanced_joint_least_squares' because that mode "
            "requires one symmetric joint least-squares objective"
        )
    return AmplitudeConfig(
        source=source,
        lens_light=lens_light,
        fitting=AmplitudeFittingConfig(
            update_mode=update_mode,
            eps=eps,
            ridge=ridge,
            joint_fit_mask=joint_fit_mask,
            region_normalization=region_normalization,
            source_region_weight=source_region_weight,
            lens_light_region_weight=lens_light_region_weight,
        ),
    )
