"""Shared semantic plotting styles for maintained scientific figures.

The trajectory/video renderer and literature-facing production plots must use the
same visual transfer function for the same physical quantity.  This module owns
that contract so colormap choice and normalization cannot drift independently.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from matplotlib.colors import LogNorm, Normalize
import numpy as np

SEMANTIC_CMAPS = {
    "measurement": "gray",
    "source": "gray",
    "lens_light": "gray",
    "convergence": "hot",
    "residual": "bwr",
    "mask": "gray",
    "uncertainty": "magma",
    "fractional_uncertainty": "magma",
}


@dataclass(frozen=True)
class SemanticPanelStyle:
    cmap: str
    norm: object
    ticks: Tuple[float, ...]
    ticklabels: Tuple[str, ...]


def cmap_for_quantity(quantity: str) -> str:
    key = str(quantity).strip().lower()
    if key not in SEMANTIC_CMAPS:
        raise ValueError(f"Unknown semantic plotting quantity: {quantity!r}")
    return SEMANTIC_CMAPS[key]


def _log_ticks_from_bounds(vmin: float, vmax: float) -> tuple[tuple[float, ...], tuple[str, ...]]:
    """Return compact decade ticks plus the exact maximum."""
    vmin = float(vmin)
    vmax = float(vmax)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= 0.0:
        return (0.0, 1.0), ("0", "1")
    vmin = max(vmin, np.nextafter(0.0, 1.0))
    if vmin >= vmax:
        vmin = max(vmax / 10.0, np.nextafter(0.0, 1.0))
    lo_exp = int(np.floor(np.log10(vmin)))
    hi_exp = int(np.ceil(np.log10(vmax)))
    ticks = [10.0 ** exponent for exponent in range(lo_exp, hi_exp + 1)]
    ticks = [tick for tick in ticks if vmin <= tick <= vmax]
    if not ticks or not np.isclose(ticks[0], vmin):
        ticks.insert(0, vmin)
    if not any(np.isclose(tick, vmax) for tick in ticks):
        ticks.append(vmax)
    if len(ticks) > 6:
        interior = ticks[1:-1]
        step = int(np.ceil(len(interior) / 4.0))
        ticks = [ticks[0]] + interior[::step] + [ticks[-1]]
    labels = [f"{tick:.2g}" for tick in ticks]
    labels[-1] = f"{vmax:.3g}"
    return tuple(float(tick) for tick in ticks), tuple(labels)


def positive_log_norm_from_max(
    data,
    *,
    decades: float = 3.0,
    floor: float = 1.0e-6,
) -> tuple[object, tuple[float, ...], tuple[str, ...]]:
    """Return the maintained light/convergence max-based log display contract.

    The upper limit is the exact finite positive maximum of the plotted array;
    the lower limit is a fixed number of decades below it.  No percentile
    clipping is used, matching trajectory/video panels and saved reconstruction
    images so unusually bright structure remains visible in the colorbar.
    """
    arr = np.asarray(data, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return Normalize(vmin=0.0, vmax=1.0), (0.0, 1.0), ("0", "1")
    positive = finite[finite > 0.0]
    if positive.size == 0:
        vmax = max(float(np.nanmax(finite)), 1.0)
        return Normalize(vmin=0.0, vmax=vmax), (0.0, vmax), ("0", f"{vmax:.3g}")
    vmax = max(float(np.nanmax(positive)), float(floor) * 10.0)
    vmin = max(vmax * (10.0 ** (-float(decades))), float(floor))
    if not np.isfinite(vmin) or vmin <= 0.0 or vmin >= vmax:
        vmin = max(vmax / 10.0, float(floor))
    ticks, labels = _log_ticks_from_bounds(vmin, vmax)
    return LogNorm(vmin=vmin, vmax=vmax, clip=True), ticks, labels


def semantic_panel_style(data, quantity: str) -> SemanticPanelStyle:
    """Return the maintained colormap + normalization for a plotted quantity.

    Light-like quantities and convergence use the same three-decade, exact-max
    log stretch as trajectory/video panels.  Positive QC uncertainty maps use a
    distinct shared colormap with the same exact-max/no-percentile-clipping rule.
    Normalized measurement residuals use the maintained fixed [-5, 5] range.
    Masks remain linearly normalized.
    """
    key = str(quantity).strip().lower()
    cmap = cmap_for_quantity(key)
    if key in {"measurement", "source", "lens_light", "convergence"}:
        norm, ticks, labels = positive_log_norm_from_max(data)
    elif key == "residual":
        norm = Normalize(vmin=-5.0, vmax=5.0, clip=True)
        ticks = (-5.0, 0.0, 5.0)
        labels = ("≤-5", "0", "≥5")
    elif key == "mask":
        norm = Normalize(vmin=0.0, vmax=1.0, clip=True)
        ticks = (0.0, 1.0)
        labels = ("0", "1")
    elif key in {"uncertainty", "fractional_uncertainty"}:
        # QC uncertainty maps are positive quantities but are not light or kappa
        # themselves.  Give them a distinct centrally owned visual semantic while
        # preserving the maintained exact-max/no-percentile-clipping contract.
        norm, ticks, labels = positive_log_norm_from_max(data, floor=1.0e-12)
    else:  # cmap_for_quantity above owns the public-key validation.
        raise ValueError(f"Unknown semantic plotting quantity: {quantity!r}")
    return SemanticPanelStyle(cmap=cmap, norm=norm, ticks=tuple(ticks), ticklabels=tuple(labels))
