"""Centralized mask/center cache requirements for strong-lensing operators.

This module is intentionally small and dependency-free: it does not build masks
or inspect tensors.  It only parses the explicit mask/center configuration used
by the operator and returns the ground-truth caches that must be prepared before
sampling/evaluation.  Keeping this logic here prevents individual masks and
regularizers from silently adding new GT dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

try:
    from omegaconf import DictConfig, OmegaConf
except Exception:  # pragma: no cover - OmegaConf is optional for isolated helpers
    DictConfig = ()
    OmegaConf = None


_NULL_STRINGS = {"", "none", "null"}


def is_set(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in _NULL_STRINGS:
        return False
    return True


def norm_token(value: Any, default: Optional[str] = None) -> Optional[str]:
    if not is_set(value):
        return default
    return str(value).strip().lower()


def strict_enum_token(value: Any) -> Optional[str]:
    """Normalize an explicit enum token without treating ``none`` as null.

    ``norm_token`` is intentionally nullable for legacy mask fields, where the
    strings ``none`` and ``null`` mean an unset value.  Enum fields that expose
    ``none`` as a real mode must not use that nullable normalization.
    """

    if value is None:
        return None
    token = str(value).strip().lower()
    return token or None


_OBSERVATION_CENTER_MODES = {"image_center", "given_pixel", "data_center", "mock_gt_lens_light"}
_LENS_LIGHT_CENTER_GRADIENT_MODES = {"none", "center_circle"}


def _strict_mapping(raw: Any, *, context: str) -> Mapping[str, Any]:
    if raw is None:
        raise ValueError(f"{context} is required")
    if OmegaConf is not None and isinstance(raw, DictConfig):
        raw = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"{context} must be a mapping")
    return raw


def _reject_unknown_keys(cfg: Mapping[str, Any], allowed, *, context: str) -> None:
    unknown = sorted(set(cfg) - set(allowed))
    if unknown:
        raise ValueError(f"{context} has unknown keys: {unknown}")


@dataclass(frozen=True)
class ObservationCenterSpec:
    mode: str
    x: Any = None
    y: Any = None

    @staticmethod
    def parse(raw: Any) -> Optional["ObservationCenterSpec"]:
        if raw is None:
            return None
        cfg = _strict_mapping(raw, context="task.operator.observation_center")
        _reject_unknown_keys(cfg, {"mode", "x", "y"}, context="task.operator.observation_center")
        mode = norm_token(cfg.get("mode", None), None)
        if mode not in _OBSERVATION_CENTER_MODES:
            raise ValueError(
                "task.operator.observation_center.mode must be one of "
                f"{sorted(_OBSERVATION_CENTER_MODES)}, got {mode!r}"
            )
        x = cfg.get("x", None)
        y = cfg.get("y", None)
        if mode == "given_pixel":
            if not is_set(x) or not is_set(y):
                raise ValueError(
                    "task.operator.observation_center with mode='given_pixel' requires x and y"
                )
            x = float(x)
            y = float(y)
        elif is_set(x) or is_set(y):
            raise ValueError(
                "task.operator.observation_center.x/y are only valid when mode='given_pixel'"
            )
        return ObservationCenterSpec(mode=mode, x=x, y=y)


@dataclass(frozen=True)
class LensLightCenterGradientMaskSpec:
    mode: str
    radius_pixels: Any = None
    radius_arcsec: Any = None
    weight: float = 1.0
    exclude_default_arc: bool = False

    @staticmethod
    def parse(
        raw: Any,
        *,
        context: str = "task.operator.lens_light_center_gradient_mask",
    ) -> Optional["LensLightCenterGradientMaskSpec"]:
        if raw is None:
            return None
        cfg = _strict_mapping(raw, context=context)
        _reject_unknown_keys(
            cfg,
            {"mode", "radius_pixels", "radius_arcsec", "weight", "exclude_default_arc"},
            context=context,
        )
        mode = strict_enum_token(cfg.get("mode", None))
        if mode not in _LENS_LIGHT_CENTER_GRADIENT_MODES:
            raise ValueError(
                f"{context}.mode must be one of {sorted(_LENS_LIGHT_CENTER_GRADIENT_MODES)}, got {mode!r}"
            )
        radius_pixels = cfg.get("radius_pixels", None)
        radius_arcsec = cfg.get("radius_arcsec", None)
        weight = float(cfg.get("weight", 1.0))
        exclude_default_arc = bool(cfg.get("exclude_default_arc", False))
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"{context}.weight must be in [0, 1]")
        if mode == "none":
            if is_set(radius_pixels) or is_set(radius_arcsec):
                raise ValueError(f"{context} radius fields must be null when mode='none'")
            if weight != 1.0:
                raise ValueError(f"{context}.weight must be 1.0 when mode='none'")
            if exclude_default_arc:
                raise ValueError(
                    f"{context}.exclude_default_arc must be false when mode='none'"
                )
            return LensLightCenterGradientMaskSpec(mode=mode, weight=weight)
        if is_set(radius_pixels) == is_set(radius_arcsec):
            raise ValueError(
                f"{context} with mode='center_circle' requires exactly one of radius_pixels or radius_arcsec"
            )
        if is_set(radius_pixels):
            radius_pixels = float(radius_pixels)
            if radius_pixels < 0.0:
                raise ValueError(f"{context}.radius_pixels must be non-negative")
        if is_set(radius_arcsec):
            radius_arcsec = float(radius_arcsec)
            if radius_arcsec < 0.0:
                raise ValueError(f"{context}.radius_arcsec must be non-negative")
        return LensLightCenterGradientMaskSpec(
            mode=mode,
            radius_pixels=radius_pixels,
            radius_arcsec=radius_arcsec,
            weight=weight,
            exclude_default_arc=exclude_default_arc,
        )


def arc_mask_exclude_cfg(cfg: Mapping[str, Any]) -> Optional[dict]:
    exclude_type = norm_token(cfg.get("arc_mask_exclude_type", None), None)
    if exclude_type is None:
        return None
    mapping = {
        "arc_mask_exclude_type": "arc_mask_type",
        "arc_mask_exclude_path": "arc_mask_path",
        "arc_mask_exclude_center_mode": "center_mode",
        "arc_mask_exclude_center_x": "center_x",
        "arc_mask_exclude_center_y": "center_y",
        "arc_mask_exclude_center_search_radius_pixels": "center_search_radius_pixels",
        "arc_mask_exclude_center_search_radius_arcsec": "center_search_radius_arcsec",
        "arc_mask_exclude_inner_radius_pixels": "arc_mask_inner_radius_pixels",
        "arc_mask_exclude_outer_radius_pixels": "arc_mask_outer_radius_pixels",
        "arc_mask_exclude_inner_radius_arcsec": "arc_mask_inner_radius_arcsec",
        "arc_mask_exclude_outer_radius_arcsec": "arc_mask_outer_radius_arcsec",
        "arc_mask_exclude_inner_er_ratio": "arc_mask_inner_er_ratio",
        "arc_mask_exclude_outer_er_ratio": "arc_mask_outer_er_ratio",
        "arc_mask_exclude_er_source": "arc_mask_er_source",
        "arc_mask_exclude_ring_min_radius_pixels": "arc_mask_ring_min_radius_pixels",
        "arc_mask_exclude_ring_min_radius_arcsec": "arc_mask_ring_min_radius_arcsec",
        "arc_mask_exclude_pixels_min_radius_pixels": "arc_mask_pixels_min_radius_pixels",
        "arc_mask_exclude_pixels_min_radius_arcsec": "arc_mask_pixels_min_radius_arcsec",
        "arc_mask_exclude_pixels_min_radius_er_ratio": "arc_mask_pixels_min_radius_er_ratio",
    }
    out = {"arc_mask_type": exclude_type}
    for src_key, dst_key in mapping.items():
        if src_key == "arc_mask_exclude_type":
            continue
        value = cfg.get(src_key, None)
        if is_set(value):
            out[dst_key] = value
    return out


@dataclass(frozen=True)
class CenterSpec:
    mode: str = "image_center"
    x: Any = None
    y: Any = None
    search_radius_pixels: Any = None
    search_radius_arcsec: Any = None

    @staticmethod
    def from_mapping(cfg: Mapping[str, Any], prefix: str = "center") -> "CenterSpec":
        return CenterSpec(
            mode=norm_token(cfg.get(f"{prefix}_mode", None), "image_center") or "image_center",
            x=cfg.get(f"{prefix}_x", None),
            y=cfg.get(f"{prefix}_y", None),
            search_radius_pixels=cfg.get(f"{prefix}_search_radius_pixels", None),
            search_radius_arcsec=cfg.get(f"{prefix}_search_radius_arcsec", None),
        )

    @property
    def needs_gt_kappa(self) -> bool:
        return self.mode == "gt_kappa_peak"

    @property
    def needs_gt_lens_light(self) -> bool:
        return self.mode == "gt_lens_light_peak"


@dataclass(frozen=True)
class CacheRequirements:
    gt_kappa: bool = False
    gt_lens_light: bool = False
    synthetic_lensed_source_bundle: bool = False
    gt_source: bool = False

    def __or__(self, other: "CacheRequirements") -> "CacheRequirements":
        return CacheRequirements(
            gt_kappa=self.gt_kappa or other.gt_kappa,
            gt_lens_light=self.gt_lens_light or other.gt_lens_light,
            synthetic_lensed_source_bundle=(
                self.synthetic_lensed_source_bundle or other.synthetic_lensed_source_bundle
            ),
            gt_source=self.gt_source or other.gt_source,
        )

    def with_gt_kappa(self, value: bool = True) -> "CacheRequirements":
        return CacheRequirements(
            gt_kappa=value or self.gt_kappa,
            gt_lens_light=self.gt_lens_light,
            synthetic_lensed_source_bundle=self.synthetic_lensed_source_bundle,
            gt_source=self.gt_source,
        )

    def with_gt_lens_light(self, value: bool = True) -> "CacheRequirements":
        return CacheRequirements(
            gt_kappa=self.gt_kappa,
            gt_lens_light=value or self.gt_lens_light,
            synthetic_lensed_source_bundle=self.synthetic_lensed_source_bundle,
            gt_source=self.gt_source,
        )

    def with_gt_source(self, value: bool = True) -> "CacheRequirements":
        return CacheRequirements(
            gt_kappa=self.gt_kappa,
            gt_lens_light=self.gt_lens_light,
            synthetic_lensed_source_bundle=self.synthetic_lensed_source_bundle,
            gt_source=value or self.gt_source,
        )

    def with_synthetic_lensed_source_bundle(self, value: bool = True) -> "CacheRequirements":
        return CacheRequirements(
            gt_kappa=self.gt_kappa,
            gt_lens_light=self.gt_lens_light,
            synthetic_lensed_source_bundle=value or self.synthetic_lensed_source_bundle,
            gt_source=self.gt_source,
        )


@dataclass(frozen=True)
class ArcMaskSpec:
    mask_type: Optional[str] = None
    center: CenterSpec = CenterSpec()
    er_source: Optional[str] = None
    pixels_min_radius_er_ratio: Any = None
    exclude: Optional["ArcMaskSpec"] = None

    @staticmethod
    def from_mapping(cfg: Mapping[str, Any]) -> "ArcMaskSpec":
        exclude_cfg = arc_mask_exclude_cfg(cfg)
        return ArcMaskSpec(
            mask_type=norm_token(cfg.get("arc_mask_type", None), None),
            center=CenterSpec.from_mapping(cfg, prefix="center"),
            er_source=norm_token(cfg.get("arc_mask_er_source", None), None),
            pixels_min_radius_er_ratio=cfg.get("arc_mask_pixels_min_radius_er_ratio", None),
            exclude=ArcMaskSpec.from_mapping(exclude_cfg) if exclude_cfg else None,
        )

    def requirements(self, expand_named_arc_mask=None) -> CacheRequirements:
        if self.mask_type in {"default_arc", "default_baseline_arc"}:
            if expand_named_arc_mask is None:
                raise ValueError(f"arc mask {self.mask_type!r} requires an expander")
            req = ArcMaskSpec.from_mapping(expand_named_arc_mask(self.mask_type)).requirements(expand_named_arc_mask)
            if self.exclude is not None:
                req = req | self.exclude.requirements(expand_named_arc_mask)
            return req

        req = CacheRequirements()
        if self.center.needs_gt_kappa:
            req = req.with_gt_kappa(True)
        if self.center.needs_gt_lens_light:
            req = req.with_gt_lens_light(True)

        if self.mask_type in {
            "synthetic_lensed_source_arc",
            "synthetic_lensed_source_ring",
            "synthetic_lensed_source_baseline",
        }:
            req = req.with_synthetic_lensed_source_bundle(True)

        # Einstein-radius source is only used by annulus_er_ratio masks.
        # File/manual pixel annuli must not acquire a mock-only GT dependency
        # just because a stale or irrelevant er_source key is present.
        if self.mask_type == "annulus_er_ratio" and self.er_source == "gt_einstein_radius":
            req = req.with_gt_kappa(True)
        if is_set(self.pixels_min_radius_er_ratio):
            req = req.with_gt_kappa(True)
        if self.exclude is not None:
            req = req | self.exclude.requirements(expand_named_arc_mask)
        return req


def baseline_to_arc_cfg(cfg: Mapping[str, Any]) -> dict:
    return {str(k)[len("baseline_"):]: v for k, v in cfg.items() if str(k).startswith("baseline_")}


def regularizer_center_requirements(reg: Mapping[str, Any]) -> CacheRequirements:
    cfg = reg.get("kwargs", {}) if isinstance(reg, Mapping) else {}
    func = reg.get("func", None) if isinstance(reg, Mapping) else None
    mode = cfg.get("center_mode", getattr(func, "center_mode", None))
    center = CenterSpec(mode=norm_token(mode, "image_center") or "image_center")
    req = CacheRequirements()
    if center.needs_gt_kappa:
        req = req.with_gt_kappa(True)
    if center.needs_gt_lens_light:
        req = req.with_gt_lens_light(True)

    name = str(reg.get("name", cfg.get("name", "")) or "").lower() if isinstance(reg, Mapping) else ""
    if name in {"central_lensed_source_exclusion", "central_source_suppression"}:
        core_er = cfg.get("core_radius_er_ratio", getattr(func, "core_radius_er_ratio", None))
        if is_set(core_er):
            req = req.with_gt_kappa(True)
    if name == "einstein_radius_support":
        target_radius_mode = norm_token(cfg.get("target_radius_mode", getattr(func, "target_radius_mode", "manual")), "manual")
        if target_radius_mode == "gt_einstein_radius":
            req = req.with_gt_kappa(True)
    if name == "spatial":
        low_flux_mode = norm_token(cfg.get("low_flux_threshold_mode", getattr(func, "low_flux_threshold_mode", "percentile")), "percentile")
        if low_flux_mode == "protected_area_auto":
            req = req.with_gt_source(True)
    if name == "source_arc_support_from_backprojection":
        inside_area_mode = norm_token(
            cfg.get("inside_compact_area_mode", getattr(func, "inside_compact_area_mode", "none")),
            "none",
        )
        if inside_area_mode == "gt_source_area_scaled":
            req = req.with_gt_source(True)
    return req


def mask_config_requirements(cfg: Mapping[str, Any], expand_named_arc_mask=None) -> CacheRequirements:
    if not isinstance(cfg, Mapping) or not cfg:
        return CacheRequirements()
    mode = norm_token(cfg.get("mask_mode", "full"), "full")
    if mode not in {"arc", "outside_arc"}:
        return CacheRequirements()
    return ArcMaskSpec.from_mapping(cfg).requirements(expand_named_arc_mask)


def collect_operator_mask_requirements(operator: Any) -> CacheRequirements:
    req = CacheRequirements()

    # Lens-light likelihood-gradient mask.
    lens_mask_type = norm_token(getattr(operator, "lens_light_mask_type", None), None)
    if lens_mask_type in {
        "default_arc",
        "default_baseline_arc",
        "synthetic_lensed_source_arc",
        "synthetic_lensed_source_ring",
        "synthetic_lensed_source_baseline",
    }:
        req = req | ArcMaskSpec(mask_type=lens_mask_type).requirements(operator._canonical_arc_mask_cfg)
    lens_center = CenterSpec(
        mode=norm_token(getattr(operator, "lens_light_mask_center_mode", None), "kappa_peak") or "kappa_peak"
    )
    if lens_center.needs_gt_kappa:
        req = req.with_gt_kappa(True)
    if lens_center.needs_gt_lens_light:
        req = req.with_gt_lens_light(True)
    if norm_token(getattr(operator, "lens_light_mask_er_source", None), "current") in {"gt", "ground_truth", "truth", "gt_einstein_radius"}:
        req = req.with_gt_kappa(True)

    source_center = CenterSpec(
        mode=norm_token(getattr(operator, "source_mask_center_mode", None), "image_center") or "image_center"
    )
    if source_center.needs_gt_kappa:
        req = req.with_gt_kappa(True)
    if source_center.needs_gt_lens_light:
        req = req.with_gt_lens_light(True)

    # Amplitude-fit masks.
    for variable in ("source", "lens_light", "joint"):
        mask_cfg = operator._amp_fit_mask_cfg(variable)
        mode = norm_token(mask_cfg.get("mode"), "full")
        if mode in {"arc", "outside_arc"}:
            req = req | ArcMaskSpec.from_mapping(operator._amp_fit_arc_mask_cfg(variable)).requirements(operator._canonical_arc_mask_cfg)

    # Per-regularizer primary and baseline masks plus core/target centers.
    for regs in getattr(operator, "regularizers", {}).values():
        for reg in regs:
            if not isinstance(reg, Mapping):
                continue
            cfg = reg.get("kwargs", {})
            req = req | regularizer_center_requirements(reg)
            req = req | mask_config_requirements(cfg, operator._canonical_arc_mask_cfg)
            baseline_cfg = baseline_to_arc_cfg(cfg)
            if baseline_cfg:
                # If a baseline mask omits its own center, inherit the primary one.
                for key in ("center_mode", "center_x", "center_y", "center_search_radius_pixels", "center_search_radius_arcsec"):
                    if key not in baseline_cfg and key in cfg:
                        baseline_cfg[key] = cfg[key]
                req = req | mask_config_requirements(baseline_cfg, operator._canonical_arc_mask_cfg)

    return req
