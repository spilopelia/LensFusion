"""Lens-light ellipse coordinate conventions.

Runtime regularizer geometry uses the repository image-row convention:
``+x`` is increasing image column and ``+y`` is increasing tensor row.  The
SciPy/PyAutoLens-compatible MGE fit helpers use a sky-like vertical coordinate
with the opposite sign.  Position angles must therefore be reflected exactly
once when MGE/image-fit geometry crosses into runtime image-row geometry.
"""

from __future__ import annotations

import math


MGE_PA_CONVENTION = "mge_y_up"
IMAGE_ROW_PA_CONVENTION = "image_row_y_increasing"
CANONICAL_LENS_LIGHT_PA_CONVENTION = IMAGE_ROW_PA_CONVENTION


def _normalize_pa_degrees(angle_degrees: float) -> float:
    value = float(angle_degrees)
    if not math.isfinite(value):
        raise ValueError("lens-light position angle must be finite")
    return value % 180.0


def mge_pa_to_image_row_pa(angle_degrees: float) -> float:
    """Convert an MGE/PyAutoLens-style PA to canonical image-row PA.

    The MGE helpers use ``dy = center_y - row`` while runtime regularizer
    geometry uses ``dy = row - center_y``.  Reflecting the vertical coordinate
    maps ``PA -> -PA`` modulo 180 degrees.
    """

    return (-_normalize_pa_degrees(angle_degrees)) % 180.0


def image_row_pa_to_mge_pa(angle_degrees: float) -> float:
    """Convert canonical image-row PA to the MGE/PyAutoLens-style convention.

    The reflection is its own inverse modulo 180 degrees.
    """

    return (-_normalize_pa_degrees(angle_degrees)) % 180.0
