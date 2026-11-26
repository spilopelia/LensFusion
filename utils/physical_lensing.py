"""Canonical physical-unit conversions for strong-lensing products.

The inferred convergence field is dimensionless and angular reconstruction
quantities (for example an Einstein radius in arcsec) do not require a
redshift.  Redshifts enter when converting those angular quantities to
physical length/mass or when constructing a physical halo whose projected
surface density must be converted to convergence.

This module is the single owner of cosmological constants and the physical
conversions shared by production reporting and substructure injection.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict

import numpy as np

from utils.lensing_geometry import (
    DEFAULT_H0_KM_S_MPC,
    DEFAULT_OMEGA_M,
    angular_diameter_distance_mpc,
    angular_diameter_distance_z1z2_mpc,
)

_C_M_S = 299_792_458.0
_G_M3_KG_S2 = 6.67430e-11
_MPC_M = 3.085677581491367e22
_KPC_M = _MPC_M / 1000.0
_MSUN_KG = 1.98847e30
_ARCSEC_RAD = math.pi / (180.0 * 3600.0)


@dataclass(frozen=True)
class PhysicalLensingGeometry:
    """Validated lens/source geometry for physical lensing conversions."""

    z_lens: float
    z_source: float
    h0: float = DEFAULT_H0_KM_S_MPC
    omega_m: float = DEFAULT_OMEGA_M

    def __post_init__(self):
        z_lens = float(self.z_lens)
        z_source = float(self.z_source)
        h0 = float(self.h0)
        omega_m = float(self.omega_m)
        if not (0.0 < z_lens < z_source):
            raise ValueError(
                f"Require 0 < z_lens < z_source, got {z_lens}, {z_source}."
            )
        if not np.isfinite(h0) or h0 <= 0.0:
            raise ValueError(f"h0 must be finite and positive, got {h0}.")
        if not np.isfinite(omega_m) or not (0.0 < omega_m < 1.0):
            raise ValueError(f"omega_m must lie in (0, 1), got {omega_m}.")
        object.__setattr__(self, "z_lens", z_lens)
        object.__setattr__(self, "z_source", z_source)
        object.__setattr__(self, "h0", h0)
        object.__setattr__(self, "omega_m", omega_m)

    @property
    def d_l_mpc(self) -> float:
        return angular_diameter_distance_mpc(
            self.z_lens, h0=self.h0, omega_m=self.omega_m
        )

    @property
    def d_s_mpc(self) -> float:
        return angular_diameter_distance_mpc(
            self.z_source, h0=self.h0, omega_m=self.omega_m
        )

    @property
    def d_ls_mpc(self) -> float:
        return angular_diameter_distance_z1z2_mpc(
            self.z_lens, self.z_source, h0=self.h0, omega_m=self.omega_m
        )

    @property
    def sigma_crit_msun_kpc2(self) -> float:
        return critical_surface_density_msun_kpc2(
            self.z_lens, self.z_source, h0=self.h0, omega_m=self.omega_m
        )

    @property
    def lens_kpc_per_arcsec(self) -> float:
        return kpc_per_arcsec(self.z_lens, h0=self.h0, omega_m=self.omega_m)

    @property
    def source_kpc_per_arcsec(self) -> float:
        return kpc_per_arcsec(self.z_source, h0=self.h0, omega_m=self.omega_m)

    @property
    def rho_crit_lens_msun_kpc3(self) -> float:
        return critical_density_msun_kpc3(
            self.z_lens, h0=self.h0, omega_m=self.omega_m
        )

    def as_metadata(self) -> Dict[str, float]:
        return {
            "z_lens": self.z_lens,
            "z_source": self.z_source,
            "h0_km_s_mpc": self.h0,
            "omega_m": self.omega_m,
            "d_l_mpc": self.d_l_mpc,
            "d_s_mpc": self.d_s_mpc,
            "d_ls_mpc": self.d_ls_mpc,
            "sigma_crit_msun_kpc2": self.sigma_crit_msun_kpc2,
            "lens_kpc_per_arcsec": self.lens_kpc_per_arcsec,
            "source_kpc_per_arcsec": self.source_kpc_per_arcsec,
            "rho_crit_lens_msun_kpc3": self.rho_crit_lens_msun_kpc3,
        }


def hubble_parameter_km_s_mpc(
    z: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> float:
    """Return H(z) for the maintained flat Lambda-CDM geometry."""
    z = float(z)
    h0 = float(h0)
    omega_m = float(omega_m)
    if z < 0.0:
        raise ValueError(f"Redshift must be non-negative, got {z}.")
    if not np.isfinite(h0) or h0 <= 0.0:
        raise ValueError(f"h0 must be finite and positive, got {h0}.")
    if not np.isfinite(omega_m) or not (0.0 < omega_m < 1.0):
        raise ValueError(f"omega_m must lie in (0, 1), got {omega_m}.")
    return float(h0 * math.sqrt(omega_m * (1.0 + z) ** 3 + (1.0 - omega_m)))


def critical_surface_density_msun_kpc2(
    z_lens: float,
    z_source: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> float:
    """Return the physical critical surface density in Msun/kpc^2."""
    geometry = (float(z_lens), float(z_source))
    if not (0.0 < geometry[0] < geometry[1]):
        raise ValueError(
            f"Require 0 < z_lens < z_source, got {geometry[0]}, {geometry[1]}."
        )
    d_l_m = angular_diameter_distance_mpc(
        geometry[0], h0=h0, omega_m=omega_m
    ) * _MPC_M
    d_s_m = angular_diameter_distance_mpc(
        geometry[1], h0=h0, omega_m=omega_m
    ) * _MPC_M
    d_ls_m = angular_diameter_distance_z1z2_mpc(
        geometry[0], geometry[1], h0=h0, omega_m=omega_m
    ) * _MPC_M
    sigma_si = (_C_M_S**2 / (4.0 * math.pi * _G_M3_KG_S2)) * d_s_m / (d_l_m * d_ls_m)
    return float(sigma_si * (_KPC_M**2) / _MSUN_KG)


def critical_density_msun_kpc3(
    z: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> float:
    """Return cosmological critical density rho_crit(z) in Msun/kpc^3."""
    h_km_s_mpc = hubble_parameter_km_s_mpc(z, h0=h0, omega_m=omega_m)
    h_s = h_km_s_mpc * 1000.0 / _MPC_M
    rho_si = 3.0 * h_s**2 / (8.0 * math.pi * _G_M3_KG_S2)
    return float(rho_si * (_KPC_M**3) / _MSUN_KG)


def arcsec_to_kpc(
    angle_arcsec,
    z: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
):
    """Convert angular separation in arcsec to transverse physical kpc."""
    d_a_kpc = angular_diameter_distance_mpc(float(z), h0=h0, omega_m=omega_m) * 1000.0
    return np.asarray(angle_arcsec) * _ARCSEC_RAD * d_a_kpc


def kpc_per_arcsec(
    z: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> float:
    """Return the transverse proper kpc subtended by one arcsecond."""
    return float(arcsec_to_kpc(1.0, z, h0=h0, omega_m=omega_m))


def kappa_to_surface_density_msun_kpc2(
    kappa,
    z_lens: float,
    z_source: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
):
    """Translate dimensionless convergence to projected surface density."""
    sigma_crit = critical_surface_density_msun_kpc2(
        z_lens, z_source, h0=h0, omega_m=omega_m
    )
    return np.asarray(kappa) * sigma_crit


def nfw_reference_m200c_parameters(
    *,
    m200c_msun: float,
    c200: float,
    z_lens: float,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> Dict[str, float]:
    """Return reference NFW parameters for the ``200c`` mass definition.

    ``m200c_msun`` is the mass inside the radius whose mean density is
    ``200 * rho_crit(z_lens)``.  For a subsequently truncated NFW profile it is
    a reference normalization and is not the total truncated halo mass.
    """
    m200c = float(m200c_msun)
    concentration = float(c200)
    if not np.isfinite(m200c) or m200c <= 0.0:
        raise ValueError(f"m200c_msun must be finite and positive, got {m200c_msun!r}.")
    if not np.isfinite(concentration) or concentration <= 0.0:
        raise ValueError(f"c200 must be finite and positive, got {c200!r}.")
    rho_crit = critical_density_msun_kpc3(
        z_lens, h0=h0, omega_m=omega_m
    )
    r200 = (3.0 * m200c / (4.0 * math.pi * 200.0 * rho_crit)) ** (1.0 / 3.0)
    rs = r200 / concentration
    f_c = math.log1p(concentration) - concentration / (1.0 + concentration)
    rho_s = m200c / (4.0 * math.pi * rs**3 * f_c)
    return {
        "mass_definition": "200c",
        "reference_m200c_msun": float(m200c),
        # Retained because experiment configs currently use this historical key.
        "reference_m200_msun": float(m200c),
        "c200": float(concentration),
        "rho_crit_msun_kpc3": float(rho_crit),
        "r200_kpc": float(r200),
        "scale_radius_kpc": float(rs),
        "rho_s_msun_kpc3": float(rho_s),
    }


def circularized_einstein_mass_msun(
    theta_e_arcsec: float,
    z_lens: float,
    z_source: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> float:
    """Return mass inside the circularized Einstein aperture.

    This is ``M_E = pi R_E^2 Sigma_crit`` and must not be confused with mass
    integrated inside a non-circular critical curve.
    """
    radius_kpc = float(arcsec_to_kpc(theta_e_arcsec, z_lens, h0=h0, omega_m=omega_m))
    sigma_crit = critical_surface_density_msun_kpc2(
        z_lens, z_source, h0=h0, omega_m=omega_m
    )
    return float(math.pi * radius_kpc**2 * sigma_crit)

def projected_mass_from_kappa_area_msun(
    kappa_area_arcsec2: float,
    z_lens: float,
    z_source: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> float:
    """Convert an angular ``integral kappa dA`` into projected mass.

    ``kappa_area_arcsec2`` is dimensionless convergence integrated over angular
    area in arcsec^2, e.g. inside a non-circular tangential critical curve.
    """
    value = float(kappa_area_arcsec2)
    if not np.isfinite(value):
        return float("nan")
    scale = kpc_per_arcsec(z_lens, h0=h0, omega_m=omega_m)
    sigma_crit = critical_surface_density_msun_kpc2(
        z_lens, z_source, h0=h0, omega_m=omega_m
    )
    return float(value * scale**2 * sigma_crit)
