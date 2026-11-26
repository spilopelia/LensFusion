"""Canonical display orientation for scientific image tensors.

The production tensor convention is ``array[row, column]`` with +x along
increasing column and +y along increasing tensor row.  Scientific arrays are
never flipped or transposed for visualization.  Maintained image diagnostics
use an upper-origin display so increasing tensor row appears downward on
screen, matching trajectory and ranked reconstruction figures.
"""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np


IMAGE_ORIGIN = "upper"


def tensor_display_extent(physical_extent: Iterable[float]) -> Tuple[float, float, float, float]:
    """Convert canonical ``(xmin, xmax, ymin, ymax)`` bounds for upper-origin display.

    The returned Matplotlib extent maps tensor row 0 to ``ymin`` and the last
    row to ``ymax`` while keeping ``+y`` aligned with increasing tensor row.
    """
    values = tuple(float(v) for v in physical_extent)
    if len(values) != 4:
        raise ValueError(
            "physical_extent must contain exactly (xmin, xmax, ymin, ymax); "
            f"got {values!r}."
        )
    xmin, xmax, ymin, ymax = values
    if not np.all(np.isfinite(values)):
        raise ValueError(f"physical_extent must be finite, got {values!r}.")
    if not xmax > xmin:
        raise ValueError(f"physical_extent requires xmax > xmin, got {values!r}.")
    if not ymax > ymin:
        raise ValueError(f"physical_extent requires ymax > ymin, got {values!r}.")
    return (xmin, xmax, ymax, ymin)


def imshow_tensor(ax, image, *, physical_extent: Optional[Iterable[float]] = None, **kwargs):
    """Display a tensor image without modifying its array orientation.

    ``origin`` and raw Matplotlib ``extent`` are intentionally owned here so
    callers cannot silently choose a competing convention.  When physical
    bounds are needed, pass canonical ``(xmin, xmax, ymin, ymax)`` through
    ``physical_extent``.
    """
    if "origin" in kwargs:
        raise TypeError("imshow_tensor owns the image origin; do not pass origin=.")
    if "extent" in kwargs:
        raise TypeError(
            "imshow_tensor owns extent conversion; pass physical_extent=(xmin, xmax, ymin, ymax)."
        )
    if physical_extent is not None:
        kwargs["extent"] = tensor_display_extent(physical_extent)
    return ax.imshow(image, origin=IMAGE_ORIGIN, **kwargs)
