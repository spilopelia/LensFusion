"""Final-state coherence metrics and provenance for persisted observation results.

This module owns the *comparison contract* between canonical persisted maps and
measurement-space products.  It intentionally does not own strong-lensing
physics: callers must render through the production operator and pass the fresh
components here.

Historical ``final/.../measurement/y_hat*.npy`` files are provenance only.  A
coherent recovered evaluation must be materialized from the canonical persisted
maps through the production forward model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


FINAL_STATE_COHERENCE_SCHEMA_VERSION = 1
DEFAULT_FINAL_STATE_REL_RMS_TOL = 1.0e-4


def relative_rms(reference, test) -> float:
    """Return RMS(test-reference) normalized by RMS(reference).

    Shapes must match exactly.  Non-finite elements are excluded pairwise.  A
    zero-RMS reference falls back to the absolute RMS so the metric remains
    meaningful for zero-valued synthetic fixtures.
    """
    ref = torch.as_tensor(reference).detach().double().cpu()
    value = torch.as_tensor(test).detach().double().cpu()
    if tuple(ref.shape) != tuple(value.shape):
        raise ValueError(
            "final-state coherence comparison requires identical shapes, got "
            f"{tuple(ref.shape)} and {tuple(value.shape)}"
        )
    valid = torch.isfinite(ref) & torch.isfinite(value)
    if not bool(valid.any()):
        return float("nan")
    delta = value[valid] - ref[valid]
    rms = torch.sqrt(torch.mean(delta * delta))
    scale = torch.sqrt(torch.mean(ref[valid] * ref[valid]))
    if float(scale) <= 0.0:
        return float(rms)
    return float(rms / scale)


def deterministic_smoke_indices(runs: int, batch: int, *, maximum: int = 5) -> Tuple[Tuple[int, int], ...]:
    """Return deterministic flattened run/sample identities for a cheap smoke audit."""
    runs = int(runs)
    batch = int(batch)
    maximum = int(maximum)
    if runs < 1 or batch < 1:
        raise ValueError(f"runs and batch must be positive, got runs={runs}, batch={batch}")
    if maximum < 1:
        raise ValueError(f"maximum must be positive, got {maximum}")
    total = runs * batch
    count = min(maximum, total)
    if count == 1:
        flat = [0]
    else:
        flat = sorted({int(round(x)) for x in np.linspace(0, total - 1, count)})
    return tuple((index // batch, index % batch) for index in flat)


@dataclass(frozen=True)
class FinalStateCoherenceSample:
    run_id: int
    sample_index: int
    sample_id: str
    historical_source_present: bool
    historical_total_present: bool
    source_rel_rms: Optional[float]
    total_rel_rms: Optional[float]
    source_coherent: Optional[bool]
    total_coherent: Optional[bool]


@dataclass(frozen=True)
class FinalStateCoherenceReport:
    schema_version: int
    audit_mode: str
    status: str
    canonical_state: str
    tolerance_rel_rms: float
    runs: int
    batch: int
    audited_count: int
    total_count: int
    max_source_rel_rms: Optional[float]
    max_total_rel_rms: Optional[float]
    samples: Tuple[FinalStateCoherenceSample, ...]

    def summary_payload(self) -> dict:
        payload = asdict(self)
        payload.pop("samples", None)
        return payload


def _optional_metric(reference, fresh) -> Optional[float]:
    if reference is None:
        return None
    return relative_rms(reference, fresh)


def build_coherence_report(
    *,
    audit_mode: str,
    canonical_state: str,
    runs: int,
    batch: int,
    audited_indices: Sequence[Tuple[int, int]],
    fresh_source_only: Mapping[Tuple[int, int], torch.Tensor],
    fresh_total: Mapping[Tuple[int, int], torch.Tensor],
    historical_source_only: Mapping[Tuple[int, int], Optional[torch.Tensor]],
    historical_total: Mapping[Tuple[int, int], Optional[torch.Tensor]],
    tolerance_rel_rms: float = DEFAULT_FINAL_STATE_REL_RMS_TOL,
) -> FinalStateCoherenceReport:
    mode = str(audit_mode).strip().lower()
    if mode not in {"smoke", "full"}:
        raise ValueError(f"audit_mode must be 'smoke' or 'full', got {audit_mode!r}")
    tol = float(tolerance_rel_rms)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tolerance_rel_rms must be positive and finite, got {tolerance_rel_rms}")

    rows = []
    source_values = []
    total_values = []
    any_missing = False
    any_incoherent = False
    for run_id, sample_index in audited_indices:
        key = (int(run_id), int(sample_index))
        if key not in fresh_source_only or key not in fresh_total:
            raise KeyError(f"fresh forward products missing audited sample {key}")
        hist_source = historical_source_only.get(key)
        hist_total = historical_total.get(key)
        source_metric = _optional_metric(hist_source, fresh_source_only[key])
        total_metric = _optional_metric(hist_total, fresh_total[key])
        source_ok = None if source_metric is None else bool(np.isfinite(source_metric) and source_metric <= tol)
        total_ok = None if total_metric is None else bool(np.isfinite(total_metric) and total_metric <= tol)
        any_missing = any_missing or source_metric is None or total_metric is None
        any_incoherent = any_incoherent or source_ok is False or total_ok is False
        if source_metric is not None and np.isfinite(source_metric):
            source_values.append(float(source_metric))
        if total_metric is not None and np.isfinite(total_metric):
            total_values.append(float(total_metric))
        rows.append(
            FinalStateCoherenceSample(
                run_id=key[0],
                sample_index=key[1],
                sample_id=f"run{key[0]:04d}_sample{key[1]:04d}",
                historical_source_present=hist_source is not None,
                historical_total_present=hist_total is not None,
                source_rel_rms=source_metric,
                total_rel_rms=total_metric,
                source_coherent=source_ok,
                total_coherent=total_ok,
            )
        )

    if mode == "smoke":
        if any_incoherent:
            status = "smoke_detected_incoherence"
        elif any_missing:
            status = "smoke_unverifiable"
        else:
            status = "smoke_no_failure"
    else:
        if any_incoherent:
            status = "verified_incoherent"
        elif any_missing:
            status = "unverifiable_historical"
        else:
            status = "verified_coherent"

    return FinalStateCoherenceReport(
        schema_version=FINAL_STATE_COHERENCE_SCHEMA_VERSION,
        audit_mode=mode,
        status=status,
        canonical_state=str(canonical_state),
        tolerance_rel_rms=tol,
        runs=int(runs),
        batch=int(batch),
        audited_count=len(rows),
        total_count=int(runs) * int(batch),
        max_source_rel_rms=(max(source_values) if source_values else None),
        max_total_rel_rms=(max(total_values) if total_values else None),
        samples=tuple(rows),
    )


def write_coherence_report(result_root: Path, report: FinalStateCoherenceReport) -> Path:
    """Persist audit provenance under diagnostics/final_state_coherence/."""
    out_dir = Path(result_root) / "diagnostics" / "final_state_coherence"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report.summary_payload(), indent=2, sort_keys=True) + "\n")

    samples_path = out_dir / "samples.tsv"
    columns = (
        "run_id",
        "sample_index",
        "sample_id",
        "historical_source_present",
        "historical_total_present",
        "source_rel_rms",
        "total_rel_rms",
        "source_coherent",
        "total_coherent",
    )
    with samples_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row in report.samples:
            payload = asdict(row)
            writer.writerow({key: payload.get(key) for key in columns})
    return out_dir



def append_trajectory_coherence_warning(result_root: Path, payload: Mapping[str, object]) -> Path:
    """Append a non-fatal trajectory-vs-canonical mismatch record.

    Trajectory tensors are diagnostic products.  A mismatch with the canonical
    sampler return must remain visible for QC, but it must not prevent the
    canonical endpoint from being persisted.
    """
    out_dir = Path(result_root) / "diagnostics" / "final_state_coherence"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "trajectory_warnings.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(payload), sort_keys=True, default=str) + "\n")
    return path

def write_migration_manifest(result_root: Path, payload: Mapping[str, object]) -> Path:
    """Merge migration provenance into the durable coherence manifest.

    Evaluation recovery and production rebuilding happen in separate ownership
    layers.  Merging rather than replacing lets each layer append its completed
    step without discarding the audit/recovery provenance written earlier.
    """
    out_dir = Path(result_root) / "diagnostics" / "final_state_coherence"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "migration_manifest.json"
    existing = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text())
            if isinstance(loaded, dict):
                existing = loaded
        except Exception as exc:
            raise RuntimeError(
                f"Existing final-state migration manifest is unreadable: {path}: {exc}"
            ) from exc
    body = {
        **existing,
        "schema_version": FINAL_STATE_COHERENCE_SCHEMA_VERSION,
        **dict(payload),
    }
    path.write_text(json.dumps(body, indent=2, sort_keys=True, default=str) + "\n")
    return path
