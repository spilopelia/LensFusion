"""Content integrity and structural checks shared by MGE sidecar owners."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import numpy as np


def result_sha256(result: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _finite(value: Any, field: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"MGE result {field} must contain finite values")
    return array


def _anchor(result: Mapping[str, Any], *, amplitude: bool) -> None:
    if not isinstance(result, Mapping):
        raise ValueError("MGE anchor must be a mapping")
    if (amplitude and result.get("success") is not True) or result.get("success") is False:
        raise ValueError("MGE result is not an accepted fit")
    status = result.get("optimizer_status")
    if status not in {"converged", "stable_nonconverged", "failed_fallback"}:
        raise ValueError(f"MGE result has unsupported optimizer status {status!r}")
    center = _finite(result.get("center_yx" if amplitude else "fitted_center_yx"), "fitted_center_yx")
    if center.shape != (2,):
        raise ValueError("MGE fitted centre must have two coordinates")
    q = float(_finite(result.get("axis_ratio"), "axis_ratio"))
    if not 0 < q <= 1:
        raise ValueError("MGE axis ratio must lie in (0,1]")
    _finite(result.get("angle_degrees"), "angle_degrees")
    if amplitude or result.get("fit_method") != "intensity_moments_fallback":
        widths = _finite(result.get("sigmas_pixels"), "sigmas_pixels")
        coefficients = _finite(result.get("coefficients"), "coefficients")
        if widths.ndim != 1 or coefficients.shape != widths.shape or np.any(widths <= 0) or np.any(coefficients < 0):
            raise ValueError("MGE coefficients and widths have invalid shapes or values")


def validate_result(result: Mapping[str, Any], *, kind: str) -> None:
    if not isinstance(result, Mapping):
        raise ValueError("MGE result must be a mapping")
    if kind == "amplitude":
        if result.get("is_mge_result", True):
            _anchor(result, amplitude=True)
            for field in ("amplitude_peak", "psf_convolved_model_peak"):
                if float(_finite(result.get(field), field)) <= 0:
                    raise ValueError(f"MGE {field} must be positive")
        else:
            if result.get("success") is not True or result.get("optimizer_status") != "failed_fallback":
                raise ValueError("Amplitude fallback must explicitly record its accepted status")
            if float(_finite(result.get("amplitude_peak"), "amplitude_peak")) <= 0:
                raise ValueError("Amplitude fallback peak must be positive")
    elif kind == "regularizer":
        for name in ("inner", "outer"):
            _anchor(result.get(name, {}), amplitude=False)
        for field in ("radii_pixels", "axis_ratios", "position_angles_deg"):
            if _finite(result.get(field), field).shape != (2,):
                raise ValueError(f"Regularizer {field} must contain two anchors")
        radii = np.asarray(result["radii_pixels"])
        if not 0 < radii[0] < radii[1]:
            raise ValueError("Regularizer anchor radii must be positive and ordered")
    else:
        raise ValueError(f"Unknown MGE result kind {kind!r}")


def verify_result(payload: Mapping[str, Any], *, kind: str) -> None:
    result = payload.get("result")
    validate_result(result, kind=kind)
    if payload.get("result_sha256") != result_sha256(result):
        raise ValueError(f"{kind} MGE result checksum mismatch")
