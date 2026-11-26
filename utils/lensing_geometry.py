"""Small canonical lensing-distance helpers used by physical geometry code."""
from __future__ import annotations

from functools import lru_cache
from typing import Iterable, Tuple

import numpy as np
from scipy.integrate import quad


DEFAULT_H0_KM_S_MPC = 67.74
DEFAULT_OMEGA_M = 0.3089


@lru_cache(maxsize=128)
def comoving_distance_mpc(
    z: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> float:
    z = float(z)
    h0 = float(h0)
    omega_m = float(omega_m)
    if z < 0.0:
        raise ValueError(f"Redshift must be non-negative, got {z}.")
    if not np.isfinite(h0) or h0 <= 0.0:
        raise ValueError(f"h0 must be finite and positive, got {h0}.")
    if not np.isfinite(omega_m) or not (0.0 < omega_m < 1.0):
        raise ValueError(f"omega_m must lie in (0, 1), got {omega_m}.")
    omega_l = 1.0 - omega_m
    integral = quad(
        lambda zp: 1.0 / np.sqrt(omega_m * (1.0 + zp) ** 3 + omega_l),
        0.0,
        z,
        epsabs=1.0e-10,
        epsrel=1.0e-10,
    )[0]
    return 299792.458 / h0 * integral


def angular_diameter_distance_mpc(
    z: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> float:
    return comoving_distance_mpc(z, h0=h0, omega_m=omega_m) / (1.0 + float(z))


def angular_diameter_distance_z1z2_mpc(
    z1: float,
    z2: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> float:
    if not (0.0 <= float(z1) < float(z2)):
        raise ValueError(f"Require 0 <= z1 < z2, got {z1}, {z2}.")
    return (
        comoving_distance_mpc(z2, h0=h0, omega_m=omega_m)
        - comoving_distance_mpc(z1, h0=h0, omega_m=omega_m)
    ) / (1.0 + float(z2))


def reduced_deflection_distance_factor(
    z_lens: float,
    z_source: float,
    *,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> float:
    """Return D_ls / D_s for one lens/source pair."""
    if not (0.0 < float(z_lens) < float(z_source)):
        raise ValueError(
            f"Require 0 < z_lens < z_source, got {z_lens}, {z_source}."
        )
    d_s = angular_diameter_distance_mpc(z_source, h0=h0, omega_m=omega_m)
    d_ls = angular_diameter_distance_z1z2_mpc(
        z_lens, z_source, h0=h0, omega_m=omega_m
    )
    return float(d_ls / d_s)


def relative_deflection_scales(
    z_lens: float,
    source_redshifts: Iterable[float],
    *,
    reference_plane: int = 0,
    reference_source_redshift: float = None,
    h0: float = DEFAULT_H0_KM_S_MPC,
    omega_m: float = DEFAULT_OMEGA_M,
) -> Tuple[float, ...]:
    """Return reduced-deflection scales relative to one source plane.

    The convergence field remains normalized to the configured reference plane.
    Only the reduced deflection used to ray trace other source planes is scaled.
    """
    source_redshifts = tuple(float(z) for z in source_redshifts)
    if not source_redshifts:
        raise ValueError("source_redshifts must contain at least one source plane")
    reference_plane = int(reference_plane)
    if not (0 <= reference_plane < len(source_redshifts)):
        raise ValueError(
            f"reference_plane={reference_plane} is outside [0, {len(source_redshifts) - 1}]"
        )
    factors = tuple(
        reduced_deflection_distance_factor(
            z_lens, z_source, h0=h0, omega_m=omega_m
        )
        for z_source in source_redshifts
    )
    if reference_source_redshift is None:
        ref = factors[reference_plane]
    else:
        ref = reduced_deflection_distance_factor(
            z_lens,
            float(reference_source_redshift),
            h0=h0,
            omega_m=omega_m,
        )
    if not np.isfinite(ref) or ref <= 0.0:
        raise ValueError("Reference source redshift has a non-positive distance factor")
    return tuple(float(value / ref) for value in factors)
