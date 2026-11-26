"""Deterministic Einstein-radius mode analysis for production ensembles.

Production mode discovery deliberately uses one physically dominant grouping
variable: Einstein radius.  Source half-light radius remains a review/gallery
observable, but it does not create additional mode labels.  The automatic ER
partition is retained for provenance.  A reviewed primary ER window may,
however, be locked as one reviewed group and the remaining candidates may then
be reclustered with the same automatic ER algorithm.  This lets review isolate
a physically trusted branch without destroying the unaided automatic grouping.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage


@dataclass(frozen=True)
class ModeClusteringConfig:
    max_er_modes: int = 4
    minimum_mode_size: int = 3
    minimum_silhouette: float = 0.45
    # Require an actual gap between adjacent ER branches in addition to a good
    # silhouette.  This prevents Ward clustering from slicing a narrow continuous
    # ER cloud into artificial modes.  The notebook may override this review
    # threshold for an individual difficult system without changing code.
    minimum_er_gap_iqr: float = 0.75
    minimum_auto_quality_fraction: float = 0.70
    minimum_auto_primary_er_fraction: float = 0.70
    minimum_primary_mode_samples: int = 5
    gallery_size: int = 5
    gallery_er_weight: float = 4.0


def parse_mode_clustering_config(config: Optional[Mapping[str, Any]]) -> ModeClusteringConfig:
    cfg = dict(config or {})
    result = ModeClusteringConfig(
        max_er_modes=int(cfg.get("max_er_modes", 4)),
        minimum_mode_size=int(cfg.get("minimum_mode_size", 3)),
        minimum_silhouette=float(cfg.get("minimum_silhouette", 0.45)),
        minimum_er_gap_iqr=float(cfg.get("minimum_er_gap_iqr", 0.75)),
        minimum_auto_quality_fraction=float(cfg.get("minimum_auto_quality_fraction", 0.70)),
        minimum_auto_primary_er_fraction=float(cfg.get("minimum_auto_primary_er_fraction", 0.70)),
        minimum_primary_mode_samples=int(cfg.get("minimum_primary_mode_samples", 5)),
        gallery_size=int(cfg.get("gallery_size", 5)),
        gallery_er_weight=float(cfg.get("gallery_er_weight", 4.0)),
    )
    if result.max_er_modes < 1:
        raise ValueError("production.mode_review.max_er_modes must be >= 1")
    if result.minimum_mode_size < 2:
        raise ValueError("production.mode_review.minimum_mode_size must be >= 2")
    if not 0.0 <= result.minimum_silhouette <= 1.0:
        raise ValueError("production.mode_review.minimum_silhouette must be in [0,1]")
    if result.minimum_er_gap_iqr < 0.0:
        raise ValueError("production.mode_review.minimum_er_gap_iqr must be >= 0")
    if result.gallery_size < 1:
        raise ValueError("production.mode_review.gallery_size must be >= 1")
    if result.gallery_er_weight <= 0:
        raise ValueError("production.mode_review.gallery_er_weight must be > 0")
    return result


def _robust_scale_1d(values: np.ndarray) -> Dict[str, float | str]:
    """Return the scalar location/scale used by ER clustering and review diagnostics."""
    values = np.asarray(values, dtype=float)
    med = float(np.median(values))
    q25, q75 = (float(v) for v in np.percentile(values, [25.0, 75.0]))
    raw_iqr = float(q75 - q25)
    scale = raw_iqr
    source = "iqr"
    if not np.isfinite(scale) or scale <= 0.0:
        mad = float(np.median(np.abs(values - med)))
        scale = 1.4826 * mad
        source = "mad"
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(np.finfo(float).eps)
        source = "machine_epsilon"
    return {
        "q25": q25,
        "median": med,
        "q75": q75,
        "iqr": raw_iqr,
        "scale": float(scale),
        "scale_source": source,
    }


def _robust_scaled_1d(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    stats = _robust_scale_1d(values)
    scale = float(stats["scale"])
    if str(stats["scale_source"]) == "machine_epsilon":
        return np.zeros_like(values, dtype=float)
    return (values - float(stats["median"])) / scale


def _silhouette_1d(values: np.ndarray, labels: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=int)
    unique = np.unique(labels)
    if unique.size < 2:
        return float("nan")
    scores: List[float] = []
    for i, value in enumerate(values):
        same = labels == labels[i]
        same[i] = False
        if not np.any(same):
            return float("nan")
        a = float(np.mean(np.abs(values[same] - value)))
        b = min(float(np.mean(np.abs(values[labels == other] - value))) for other in unique if other != labels[i])
        denom = max(a, b)
        scores.append(0.0 if denom <= 0.0 else (b - a) / denom)
    return float(np.mean(scores))


def _canonicalize_labels(raw_labels: np.ndarray, values: np.ndarray) -> np.ndarray:
    raw_labels = np.asarray(raw_labels, dtype=int)
    values = np.asarray(values, dtype=float)
    order = sorted(np.unique(raw_labels), key=lambda label: (float(np.median(values[raw_labels == label])), int(label)))
    mapping = {int(label): idx for idx, label in enumerate(order)}
    return np.asarray([mapping[int(label)] for label in raw_labels], dtype=int)


def cluster_scalar_modes(
    values: Sequence[float],
    *,
    max_modes: int,
    minimum_mode_size: int,
    minimum_silhouette: float,
    minimum_gap_iqr: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Deterministically cluster one scalar, preferring one mode unless separation is clear."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("cluster_scalar_modes requires a non-empty finite 1-D array")
    n = int(arr.size)
    one = np.zeros(n, dtype=int)
    scale_stats = _robust_scale_1d(arr)
    metadata: Dict[str, Any] = {
        "selected_mode_count": 1,
        "silhouette": float("nan"),
        "candidate_silhouettes": {},
        "candidate_min_gap_iqr": {},
        "candidate_min_gap_value": {},
        "candidate_mode_sizes": {},
        "minimum_gap_iqr": float(minimum_gap_iqr),
        "minimum_mode_size": int(minimum_mode_size),
        "minimum_silhouette": float(minimum_silhouette),
        "q25": float(scale_stats["q25"]),
        "median": float(scale_stats["median"]),
        "q75": float(scale_stats["q75"]),
        "iqr": float(scale_stats["iqr"]),
        "gap_scale": float(scale_stats["scale"]),
        "gap_scale_source": str(scale_stats["scale_source"]),
    }
    if n < 2 * int(minimum_mode_size):
        return one, metadata
    scaled = _robust_scaled_1d(arr)
    if float(np.max(scaled) - np.min(scaled)) <= 1.0e-12:
        return one, metadata
    z = linkage(scaled[:, None], method="ward", optimal_ordering=True)
    best_labels = one
    best_score = float("-inf")
    best_k = 1
    upper = min(int(max_modes), n // int(minimum_mode_size))
    for k in range(2, upper + 1):
        labels = fcluster(z, t=k, criterion="maxclust")
        if np.unique(labels).size != k:
            continue
        canonical = _canonicalize_labels(labels, arr)
        counts = [int(np.sum(canonical == label)) for label in range(k)]
        metadata["candidate_mode_sizes"][str(k)] = counts
        if min(counts) < int(minimum_mode_size):
            continue
        score = _silhouette_1d(scaled, canonical)
        metadata["candidate_silhouettes"][str(k)] = score
        gap_scale = float(scale_stats["scale"])
        boundary_gaps: List[float] = []
        boundary_gap_values: List[float] = []
        for lower in range(k - 1):
            left = arr[canonical == lower]
            right = arr[canonical == lower + 1]
            if left.size == 0 or right.size == 0:
                continue
            gap = float(np.min(right) - np.max(left))
            boundary_gap_values.append(gap)
            boundary_gaps.append(gap / gap_scale)
        min_gap_iqr = min(boundary_gaps) if boundary_gaps else float("-inf")
        min_gap_value = min(boundary_gap_values) if boundary_gap_values else float("-inf")
        metadata["candidate_min_gap_iqr"][str(k)] = float(min_gap_iqr)
        metadata["candidate_min_gap_value"][str(k)] = float(min_gap_value)
        if float(minimum_gap_iqr) > 0.0 and min_gap_iqr + 1.0e-12 < float(minimum_gap_iqr):
            continue
        if np.isfinite(score) and score > best_score + 1.0e-12:
            best_score = score
            best_labels = canonical
            best_k = k
    if best_k > 1 and best_score >= float(minimum_silhouette):
        metadata["selected_mode_count"] = int(best_k)
        metadata["silhouette"] = float(best_score)
        return best_labels, metadata
    return one, metadata


def build_er_modes(
    rows: Sequence[Mapping[str, Any]],
    *,
    candidate_mask: Sequence[bool],
    config: ModeClusteringConfig,
) -> Dict[str, Any]:
    """Build deterministic Einstein-radius mode labels over hard-valid candidates."""
    n = len(rows)
    candidate = np.asarray(candidate_mask, dtype=bool)
    if candidate.shape != (n,):
        raise ValueError("candidate_mask shape does not match production rows")
    er = np.asarray([row.get("einstein_radius_arcsec", np.nan) for row in rows], dtype=float)
    hlr = np.asarray([row.get("source_hlr_arcsec", np.nan) for row in rows], dtype=float)
    candidate &= np.isfinite(er)
    er_labels = np.full(n, -1, dtype=int)
    mode_labels = np.asarray([""] * n, dtype=object)
    idx = np.flatnonzero(candidate)
    if idx.size == 0:
        return {
            "candidate_mask": candidate,
            "er_labels": er_labels,
            "mode_labels": mode_labels,
            "er_metadata": {"selected_mode_count": 0, "silhouette": float("nan"), "minimum_gap_iqr": config.minimum_er_gap_iqr},
            "summaries": [],
        }
    er_local, er_meta = cluster_scalar_modes(
        er[idx],
        max_modes=config.max_er_modes,
        minimum_mode_size=config.minimum_mode_size,
        minimum_silhouette=config.minimum_silhouette,
        minimum_gap_iqr=config.minimum_er_gap_iqr,
    )
    er_labels[idx] = er_local
    summaries: List[Dict[str, Any]] = []
    for er_label in sorted(np.unique(er_local)):
        group = idx[er_local == er_label]
        mode = f"er{int(er_label):02d}"
        mode_labels[group] = mode
        summaries.append({
            "mode_id": mode,
            "count": int(group.size),
            "er_median_arcsec": float(np.nanmedian(er[group])),
            "source_hlr_median_arcsec": float(np.nanmedian(hlr[group])) if np.any(np.isfinite(hlr[group])) else float("nan"),
        })
    return {
        "candidate_mask": candidate,
        "er_labels": er_labels,
        "mode_labels": mode_labels,
        "er_metadata": er_meta,
        "summaries": summaries,
    }


def build_reviewed_er_modes(
    rows: Sequence[Mapping[str, Any]],
    *,
    candidate_mask: Sequence[bool],
    automatic_mode_info: Mapping[str, Any],
    reviewed_primary_mask: Sequence[bool],
    reviewed_primary_selection_source: str,
    config: ModeClusteringConfig,
) -> Dict[str, Any]:
    """Build the final reviewed ER partition used by production QC products.

    ``automatic_mode`` is exactly backward compatible when there are no
    per-sample primary-membership edits: the returned partition is the automatic
    partition supplied by ``automatic_mode_info``.

    For ``auto_window`` / ``explicit_window`` or a manual primary-membership
    override, the reviewed-primary set is locked as one group.  Those samples
    are removed, the remaining hard-valid / non-force-excluded candidates are
    reclustered with the same ER-only algorithm, and the resulting groups plus
    the locked primary group are relabelled in increasing median Einstein
    radius.  The original automatic labels remain available separately to
    callers for provenance.
    """
    source = str(reviewed_primary_selection_source or "automatic_mode")
    candidate = np.asarray(candidate_mask, dtype=bool)
    primary = np.asarray(reviewed_primary_mask, dtype=bool)
    n = len(rows)
    if candidate.shape != (n,) or primary.shape != (n,):
        raise ValueError("candidate/reviewed-primary mask shape does not match production rows")
    if np.any(primary & ~candidate):
        raise ValueError("reviewed-primary mask must be a subset of mode candidates")

    if source == "automatic_mode":
        result = {
            "candidate_mask": np.asarray(automatic_mode_info["candidate_mask"], dtype=bool).copy(),
            "er_labels": np.asarray(automatic_mode_info["er_labels"], dtype=int).copy(),
            "mode_labels": np.asarray(automatic_mode_info["mode_labels"], dtype=object).copy(),
            "er_metadata": dict(automatic_mode_info.get("er_metadata", {}) or {}),
            "summaries": [dict(item) for item in automatic_mode_info.get("summaries", [])],
            "reviewed_override_applied": False,
            "reviewed_primary_mode": "",
            "remainder_er_metadata": None,
        }
        return result

    if source not in {
        "auto_window",
        "auto_local_mad_window",
        "explicit_window",
        "manual_membership_override",
    }:
        raise ValueError(f"Unsupported reviewed primary selection source {source!r}")
    if not np.any(primary):
        raise ValueError("reviewed-primary window must contain at least one mode candidate")

    remainder = candidate & ~primary
    remainder_info = build_er_modes(rows, candidate_mask=remainder, config=config)
    remainder_labels = np.asarray(remainder_info["mode_labels"], dtype=object)
    er = np.asarray([row.get("einstein_radius_arcsec", np.nan) for row in rows], dtype=float)
    hlr = np.asarray([row.get("source_hlr_arcsec", np.nan) for row in rows], dtype=float)

    groups: List[Tuple[str, np.ndarray]] = [("reviewed_primary", np.flatnonzero(primary))]
    for mode_summary in remainder_info.get("summaries", []):
        mode = str(mode_summary.get("mode_id", ""))
        indices = np.flatnonzero(remainder & (remainder_labels == mode))
        if indices.size:
            groups.append((mode, indices))

    # Keep the familiar er00/er01/... convention physically ordered by ER even
    # when the reviewed primary group is not the lowest-ER branch.
    groups.sort(key=lambda item: (float(np.nanmedian(er[item[1]])), item[0]))
    er_labels = np.full(n, -1, dtype=int)
    mode_labels = np.asarray([""] * n, dtype=object)
    summaries: List[Dict[str, Any]] = []
    reviewed_primary_mode = ""
    for label, (kind, indices) in enumerate(groups):
        mode = f"er{int(label):02d}"
        er_labels[indices] = int(label)
        mode_labels[indices] = mode
        if kind == "reviewed_primary":
            reviewed_primary_mode = mode
        summaries.append({
            "mode_id": mode,
            "count": int(indices.size),
            "er_median_arcsec": float(np.nanmedian(er[indices])),
            "source_hlr_median_arcsec": (
                float(np.nanmedian(hlr[indices])) if np.any(np.isfinite(hlr[indices])) else float("nan")
            ),
            "reviewed_primary_group": bool(kind == "reviewed_primary"),
            "origin": (
                "reviewed_primary_membership_override"
                if kind == "reviewed_primary" and source == "manual_membership_override"
                else "reviewed_primary_window"
                if kind == "reviewed_primary"
                else "reclustered_remainder"
            ),
        })

    return {
        "candidate_mask": candidate.copy(),
        "er_labels": er_labels,
        "mode_labels": mode_labels,
        "er_metadata": {
            "selected_mode_count": int(len(groups)),
            "reviewed_override_applied": True,
            "reviewed_primary_selection_source": source,
            "remainder_selected_mode_count": int(
                remainder_info.get("er_metadata", {}).get("selected_mode_count", 0)
            ),
        },
        "summaries": summaries,
        "reviewed_override_applied": True,
        "reviewed_primary_mode": reviewed_primary_mode,
        "remainder_er_metadata": dict(remainder_info.get("er_metadata", {}) or {}),
    }


def primary_mode_mask(mode_labels: Sequence[str], representative_index: int, candidate_mask: Sequence[bool]) -> np.ndarray:
    labels = np.asarray(mode_labels, dtype=object)
    candidate = np.asarray(candidate_mask, dtype=bool)
    if representative_index < 0 or representative_index >= labels.size:
        raise IndexError("representative index is outside the production ensemble")
    mode = str(labels[representative_index])
    if not mode:
        raise ValueError("representative sample has no resolved production mode")
    return candidate & (labels == mode)


def order_mode_collection_indices(
    rows: Sequence[Mapping[str, Any]],
    *,
    mode_mask: Sequence[bool],
) -> List[int]:
    """Return every mode member in deterministic best-fit-first order.

    Complete QC collections are deliberately exhaustive rather than representative-
    neighbour selections.  The lowest raw image-space chi-square is shown first so
    ``collection_000.png`` starts with the best-fitting reconstructions in that
    reviewed ER mode.  Non-finite / unavailable chi-square values are placed last,
    and ``sample_id`` provides a stable tie-break.
    """
    mask = np.asarray(mode_mask, dtype=bool)
    if mask.shape != (len(rows),):
        raise ValueError("mode_mask shape does not match production rows")
    ranked: List[Tuple[int, float, str, int]] = []
    for index in np.flatnonzero(mask):
        value = float(rows[index].get("chi2", np.nan))
        finite_rank = 0 if np.isfinite(value) else 1
        sortable_value = value if np.isfinite(value) else float("inf")
        ranked.append((finite_rank, sortable_value, str(rows[index].get("sample_id", index)), int(index)))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in ranked]


def select_gallery_indices(
    rows: Sequence[Mapping[str, Any]],
    *,
    primary_mask: Sequence[bool],
    representative_index: int,
    gallery_size: int,
    er_weight: float,
) -> List[int]:
    """Return representative plus nearby samples within one ER mode.

    Einstein-radius proximity is deliberately weighted more strongly than source
    half-light-radius proximity.  Source size therefore helps choose illustrative
    neighbours without defining the physical branch itself.
    """
    primary = np.asarray(primary_mask, dtype=bool)
    indices = np.flatnonzero(primary)
    if representative_index not in set(map(int, indices)):
        raise ValueError("representative must belong to the primary production mode")
    er = np.asarray([row.get("einstein_radius_arcsec", np.nan) for row in rows], dtype=float)
    hlr = np.asarray([row.get("source_hlr_arcsec", np.nan) for row in rows], dtype=float)
    rep_er = er[representative_index]
    rep_hlr = hlr[representative_index]
    er_scale = float(np.nanmedian(np.abs(er[indices] - np.nanmedian(er[indices]))))
    hlr_scale = float(np.nanmedian(np.abs(hlr[indices] - np.nanmedian(hlr[indices]))))
    if not np.isfinite(er_scale) or er_scale <= 0.0:
        er_scale = max(float(np.nanstd(er[indices])), 1.0e-12)
    if not np.isfinite(hlr_scale) or hlr_scale <= 0.0:
        hlr_scale = max(float(np.nanstd(hlr[indices])), 1.0e-12)
    ranked: List[Tuple[float, str, int]] = []
    for index in indices:
        if int(index) == int(representative_index):
            continue
        der = 0.0 if not np.isfinite(rep_er) or not np.isfinite(er[index]) else abs(er[index] - rep_er) / er_scale
        dhlr = 0.0 if not np.isfinite(rep_hlr) or not np.isfinite(hlr[index]) else abs(hlr[index] - rep_hlr) / hlr_scale
        distance = math.sqrt(float(er_weight) * der * der + dhlr * dhlr)
        ranked.append((distance, str(rows[index].get("sample_id", index)), int(index)))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [int(representative_index)] + [item[2] for item in ranked[: max(0, int(gallery_size) - 1)]]
