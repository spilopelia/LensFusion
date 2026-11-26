"""Explicit source-plane geometry for one-band multi-source strong lensing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

from utils.lensing_geometry import (
    DEFAULT_H0_KM_S_MPC,
    DEFAULT_OMEGA_M,
    relative_deflection_scales,
)

try:
    from omegaconf import DictConfig, ListConfig, OmegaConf
except Exception:  # pragma: no cover
    DictConfig = dict
    ListConfig = list
    OmegaConf = None


def _plain(value):
    if OmegaConf is not None and isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


@dataclass(frozen=True)
class SourcePlaneGeometry:
    enabled: bool = False
    lens_redshift: Optional[float] = None
    source_redshifts: Tuple[float, ...] = ()
    reference_plane: int = 0
    reference_source_redshift: Optional[float] = None
    h0: float = DEFAULT_H0_KM_S_MPC
    omega_m: float = DEFAULT_OMEGA_M
    deflection_scales: Tuple[float, ...] = ()

    @property
    def plane_count(self) -> int:
        return len(self.source_redshifts) if self.enabled else 1

    @classmethod
    def parse(cls, raw: Any) -> "SourcePlaneGeometry":
        if raw is None:
            return cls()
        raw = _plain(raw)
        if not isinstance(raw, Mapping):
            raise ValueError("task.operator.source_planes must be a mapping")
        cfg = dict(raw)
        allowed = {
            "enabled",
            "lens_redshift",
            "source_redshifts",
            "reference_plane",
            "reference_source_redshift",
            "cosmology",
        }
        unknown = sorted(set(cfg) - allowed)
        if unknown:
            raise ValueError(f"task.operator.source_planes has unknown keys: {unknown}")
        enabled = bool(cfg.get("enabled", False))
        if not enabled:
            return cls(enabled=False)
        if cfg.get("lens_redshift") is None:
            raise ValueError("task.operator.source_planes.lens_redshift is required")
        source_redshifts = _plain(cfg.get("source_redshifts"))
        if not isinstance(source_redshifts, (list, tuple)) or len(source_redshifts) < 1:
            raise ValueError(
                "task.operator.source_planes.source_redshifts must be a non-empty list"
            )
        source_redshifts = tuple(float(v) for v in source_redshifts)
        lens_redshift = float(cfg["lens_redshift"])
        reference_plane = int(cfg.get("reference_plane", 0))
        reference_source_redshift_raw = cfg.get("reference_source_redshift", None)
        reference_source_redshift = (
            None
            if reference_source_redshift_raw is None
            else float(reference_source_redshift_raw)
        )
        cosmology = _plain(cfg.get("cosmology", {})) or {}
        if not isinstance(cosmology, Mapping):
            raise ValueError("task.operator.source_planes.cosmology must be a mapping")
        unknown_cosmo = sorted(set(cosmology) - {"h0", "omega_m"})
        if unknown_cosmo:
            raise ValueError(
                f"task.operator.source_planes.cosmology has unknown keys: {unknown_cosmo}"
            )
        h0 = float(cosmology.get("h0", DEFAULT_H0_KM_S_MPC))
        omega_m = float(cosmology.get("omega_m", DEFAULT_OMEGA_M))
        scales = relative_deflection_scales(
            lens_redshift,
            source_redshifts,
            reference_plane=reference_plane,
            reference_source_redshift=reference_source_redshift,
            h0=h0,
            omega_m=omega_m,
        )
        return cls(
            enabled=True,
            lens_redshift=lens_redshift,
            source_redshifts=source_redshifts,
            reference_plane=reference_plane,
            reference_source_redshift=reference_source_redshift,
            h0=h0,
            omega_m=omega_m,
            deflection_scales=scales,
        )
