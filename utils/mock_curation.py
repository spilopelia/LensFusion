"""Reviewed mock lens-centre/MGE curation for reusable precompute campaigns.

Human review is attached to stable lens realizations rather than experiment
sample IDs.  Exact stream-row rules are always supported.  When the lens HDF5
provides ``subhalo_id`` and ``camera`` metadata, policy-only rules may also be
attached to that physical family.  Literal pixel coordinates are intentionally
forbidden at family scope because the repository does not assume a known
rotation/flip/translation transform between augmented rows.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import os
import uuid
from typing import Any, Mapping, Sequence

from omegaconf import OmegaConf
import torch

MOCK_CURATION_SCHEMA_VERSION = 2
_VALID_SCOPES = {"kappa_stream", "lens_light_stream", "family"}
_VALID_MASS_CENTER_ACTIONS = {"exclude_first_peak", "no_repair"}
_VALID_LIGHT_CENTER_ACTIONS = {"exclude_ranked_peaks", "explicit_center", "no_repair"}
_VALID_MGE_ACTIONS = {"use_settings", "no_repair"}
_VALID_AUDIT_ACTIONS = {"accept"}
_VALID_AUDIT_COMPONENTS = {
    "mass_center",
    "light_center",
    "mass_light_offset",
    "regularizer_mge",
    "amplitude_mge",
    "complex_but_usable",
}
_MGE_SETTING_FIELDS = {
    "fit_radius_pixels",
    "num_gaussians",
    "sigma_min_pixels",
    "sigma_max_pixels",
    "center_half_width_pixels",
    "axis_ratio_min",
    "failure_policy",
    "extended_retry_maxiter",
    "fallback_mode",
    "peak_qc_sigma",
    "amplitude_reference_max_scale",
}


def _plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _sha(value: Any) -> str:
    raw = json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _resolve_path(raw: str, repo_root: Path) -> Path:
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = Path(repo_root) / path
    return path.resolve()


def _section_entries(registry: Mapping[str, Any], section: str) -> list[dict[str, Any]]:
    raw = registry.get(section, {}) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"mock curation section {section!r} must be a mapping")
    entries = raw.get("entries", []) or []
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise ValueError(f"mock curation {section}.entries must be a list")
    return [dict(_plain(item)) for item in entries]


def _validate_scope(entry: Mapping[str, Any], *, section: str) -> None:
    scope = str(entry.get("scope", "")).strip().lower()
    if scope not in _VALID_SCOPES:
        raise ValueError(f"mock curation {section} entry has invalid scope {scope!r}")
    if scope == "kappa_stream":
        if entry.get("kappa_stream_index") is None:
            raise ValueError(f"mock curation {section} kappa_stream entry requires kappa_stream_index")
        int(entry["kappa_stream_index"])
    elif scope == "lens_light_stream":
        if entry.get("lens_light_stream_index") is None:
            raise ValueError(
                f"mock curation {section} lens_light_stream entry requires lens_light_stream_index"
            )
        int(entry["lens_light_stream_index"])
    else:
        if entry.get("subhalo_id") is None or entry.get("camera") in (None, ""):
            raise ValueError(
                f"mock curation {section} family entry requires subhalo_id and camera"
            )
        int(entry["subhalo_id"])
        for coordinate_key in ("center_yx", "reference_center_yx"):
            if entry.get(coordinate_key) is not None:
                raise ValueError(
                    f"mock curation {section} family entries cannot carry literal {coordinate_key}; "
                    "family policy may transfer rules/settings only"
                )


def _validate_registry(registry: Mapping[str, Any]) -> dict[str, Any]:
    registry = dict(_plain(registry))
    if int(registry.get("schema_version", -1)) != MOCK_CURATION_SCHEMA_VERSION:
        raise ValueError(
            f"mock curation registry schema must be {MOCK_CURATION_SCHEMA_VERSION}, "
            f"got {registry.get('schema_version')!r}"
        )
    dataset = registry.get("dataset", {}) or {}
    if not isinstance(dataset, Mapping):
        raise ValueError("mock curation dataset metadata must be a mapping")
    expected_rows = dataset.get("expected_kappa_rows")
    if expected_rows is not None and int(expected_rows) < 1:
        raise ValueError("mock curation dataset.expected_kappa_rows must be positive")
    for section in ("mass_center", "light_center", "regularizer_mge", "amplitude_mge", "audit_acceptance"):
        entries = _section_entries(registry, section)
        seen = set()
        for entry in entries:
            _validate_scope(entry, section=section)
            if expected_rows is not None:
                if entry.get("kappa_stream_index") is not None and not (0 <= int(entry["kappa_stream_index"]) < int(expected_rows)):
                    raise ValueError(
                        f"mock curation kappa_stream_index={entry['kappa_stream_index']} is outside "
                        f"dataset.expected_kappa_rows={expected_rows}"
                    )
                if entry.get("lens_light_stream_index") is not None and not (0 <= int(entry["lens_light_stream_index"]) < int(expected_rows)):
                    raise ValueError(
                        f"mock curation lens_light_stream_index={entry['lens_light_stream_index']} is outside "
                        f"dataset.expected_kappa_rows={expected_rows}"
                    )
            status = str(entry.get("status", "approved")).strip().lower()
            if status != "approved":
                raise ValueError(
                    f"production mock curation accepts only status=approved; {section} entry has {status!r}"
                )
            scope = str(entry["scope"]).strip().lower()
            if section == "mass_center":
                action = str(entry.get("action", "")).strip().lower()
                if action not in _VALID_MASS_CENTER_ACTIONS:
                    raise ValueError(f"invalid mass_center action {action!r}")
                if action == "exclude_first_peak":
                    radius = float(entry.get("radius_pixels", 0.0))
                    if not torch.isfinite(torch.as_tensor(radius)) or radius <= 0.0:
                        raise ValueError("mass_center exclude_first_peak requires positive radius_pixels")
                if scope == "lens_light_stream":
                    raise ValueError("mass_center entries must use kappa_stream or family scope")
            elif section == "light_center":
                action = str(entry.get("action", "")).strip().lower()
                if action not in _VALID_LIGHT_CENTER_ACTIONS:
                    raise ValueError(f"invalid light_center action {action!r}")
                if scope == "kappa_stream":
                    raise ValueError("light_center entries must use lens_light_stream or family scope")
                regions = entry.get("excluded_regions", []) or []
                if regions and scope != "lens_light_stream":
                    raise ValueError("literal companion excluded_regions require exact lens_light_stream scope")
                if regions:
                    shape = entry.get("image_shape_hw", [])
                    if len(shape) != 2 or any(int(v) != v or int(v) < 1 for v in shape):
                        raise ValueError("companion excluded_regions require image_shape_hw")
                if not isinstance(regions, Sequence) or isinstance(regions, (str, bytes)):
                    raise ValueError("light_center excluded_regions must be a list")
                for region in regions:
                    centre = region.get("center_yx", [])
                    radius = float(region.get("radius_pixels", 0))
                    if len(centre) != 2 or not torch.isfinite(torch.tensor(centre, dtype=torch.float64)).all() or not torch.isfinite(torch.tensor(radius)) or radius <= 0:
                        raise ValueError("companion excluded region requires finite center_yx and positive radius_pixels")
                if action == "exclude_ranked_peaks":
                    ranks = entry.get("peak_ranks", []) or []
                    if not isinstance(ranks, Sequence) or isinstance(ranks, (str, bytes)) or not ranks:
                        raise ValueError("light_center exclude_ranked_peaks requires peak_ranks")
                    parsed = [int(value) for value in ranks]
                    if min(parsed) < 0 or len(set(parsed)) != len(parsed):
                        raise ValueError("light_center peak_ranks must be unique non-negative integers")
                    radius = float(entry.get("exclusion_radius_pixels", 0.0))
                    if not torch.isfinite(torch.as_tensor(radius)) or radius <= 0.0:
                        raise ValueError(
                            "light_center exclude_ranked_peaks requires positive exclusion_radius_pixels"
                        )
                if action == "explicit_center":
                    if scope != "lens_light_stream":
                        raise ValueError("light_center explicit_center is exact lens_light_stream only")
                    center = entry.get("center_yx")
                    if not isinstance(center, Sequence) or isinstance(center, (str, bytes)) or len(center) != 2:
                        raise ValueError("light_center explicit_center requires center_yx=[y,x]")
                    [float(value) for value in center]
            elif section in {"regularizer_mge", "amplitude_mge"}:
                action = str(entry.get("action", "")).strip().lower()
                if action not in _VALID_MGE_ACTIONS:
                    raise ValueError(f"invalid {section} action {action!r}")
                if scope == "kappa_stream":
                    raise ValueError(f"{section} entries must use lens_light_stream or family scope")
                if action == "use_settings":
                    settings = entry.get("settings", {}) or {}
                    if not isinstance(settings, Mapping):
                        raise ValueError(f"{section}.settings must be a mapping")
                    unknown = sorted(set(settings) - _MGE_SETTING_FIELDS)
                    if unknown:
                        raise ValueError(f"{section}.settings has unsupported fields {unknown}")
            else:
                action = str(entry.get("action", "")).strip().lower()
                if action not in _VALID_AUDIT_ACTIONS:
                    raise ValueError(f"invalid audit_acceptance action {action!r}")
                components = entry.get("components", []) or []
                if not isinstance(components, Sequence) or isinstance(components, (str, bytes)) or not components:
                    raise ValueError(
                        "audit_acceptance entries must name one or more component-specific components"
                    )
                unknown_components = sorted(set(str(value) for value in components) - _VALID_AUDIT_COMPONENTS)
                if unknown_components:
                    raise ValueError(
                        f"audit_acceptance.components has unsupported values {unknown_components}"
                    )
            key = (
                section,
                scope,
                entry.get("kappa_stream_index"),
                entry.get("lens_light_stream_index"),
                entry.get("subhalo_id"),
                str(entry.get("camera")) if entry.get("camera") is not None else None,
            )
            if key in seen:
                raise ValueError(f"duplicate mock curation entry for {key}")
            seen.add(key)
    return registry


def load_mock_curation_registry(config: Any, *, repo_root: Path) -> dict[str, Any]:
    """Load and validate the configured reviewed curation registry.

    Submission snapshots may embed the registry content directly so queued jobs
    consume the exact reviewed science that was submitted even if the editable
    repository YAML changes later. Ordinary Hydra configs keep only
    ``registry_path``; ``workflow_common.sh`` freezes that path into the resolved
    snapshot before any job is submitted.
    """

    cfg = _plain(config) if config is not None else None
    disabled = {
        "enabled": False,
        "registry": None,
        "registry_path": None,
        "registry_sha256": None,
        "source": "disabled",
    }
    if cfg in (None, False):
        return disabled
    if not isinstance(cfg, Mapping):
        raise ValueError("mock_precompute_curation must be a mapping")
    enabled = bool(cfg.get("enabled", False))
    if not enabled:
        return disabled

    raw_path = cfg.get("registry_path")
    embedded = cfg.get("registry")
    if embedded is not None:
        if not isinstance(embedded, Mapping):
            raise ValueError("mock_precompute_curation.registry must be a mapping when embedded")
        registry = _validate_registry(dict(_plain(embedded)))
        digest = _sha(registry)
        expected = cfg.get("registry_sha256")
        if expected not in (None, "") and str(expected) != digest:
            raise ValueError(
                "embedded mock curation registry hash mismatch: "
                f"expected={expected} actual={digest}"
            )
        return {
            "enabled": True,
            "registry": registry,
            "registry_path": None if raw_path in (None, "") else str(raw_path),
            "registry_sha256": digest,
            "source": "embedded",
        }

    if raw_path in (None, ""):
        raise ValueError("mock_precompute_curation.enabled=true requires registry_path")
    path = _resolve_path(str(raw_path), repo_root)
    if not path.is_file():
        raise FileNotFoundError(f"mock curation registry does not exist: {path}")
    registry = _validate_registry(OmegaConf.to_container(OmegaConf.load(path), resolve=True))
    digest = _sha(registry)
    expected = cfg.get("registry_sha256")
    if expected not in (None, "") and str(expected) != digest:
        raise ValueError(
            "mock curation registry hash mismatch: "
            f"expected={expected} actual={digest} path={path}"
        )
    return {
        "enabled": True,
        "registry": registry,
        "registry_path": str(path),
        "registry_sha256": digest,
        "source": "path",
    }


def mock_curation_contract_payload(config: Mapping[str, Any], *, repo_root: Path) -> dict[str, Any]:
    cfg = _plain(config.get("mock_precompute_curation")) or {}
    state = load_mock_curation_registry(cfg, repo_root=repo_root)
    if not state["enabled"]:
        return {"enabled": False}
    return {
        "enabled": True,
        # Registry content is scientific identity; its filesystem path is not.
        # This permits immutable submission snapshots to relocate the same
        # reviewed registry without changing the materialization contract.
        "registry_sha256": state["registry_sha256"],
        "registry": state["registry"],
    }


def freeze_mock_curation_config(config: Mapping[str, Any], *, repo_root: Path) -> dict[str, Any]:
    """Return a plain config with enabled curation embedded and hash-pinned."""

    out = deepcopy(dict(_plain(config)))
    cfg = out.get("mock_precompute_curation")
    state = load_mock_curation_registry(cfg, repo_root=repo_root)
    if not state["enabled"]:
        return out
    frozen = dict(_plain(cfg))
    frozen["registry"] = deepcopy(state["registry"])
    frozen["registry_sha256"] = str(state["registry_sha256"])
    out["mock_precompute_curation"] = frozen
    return out


def persist_frozen_registry_for_child(
    config: Mapping[str, Any],
    *,
    repo_root: Path,
    target_path: Path,
) -> Path | None:
    """Materialize an embedded registry for child Hydra processes.

    Generic workers still invoke the canonical Hydra entrypoint.  This helper
    writes the frozen submission registry to an immutable campaign-local YAML so
    those child processes do not reread a mutable repository curation file.
    """

    state = load_mock_curation_registry(
        _plain(config).get("mock_precompute_curation"), repo_root=repo_root
    )
    if not state["enabled"]:
        return None
    path = Path(target_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = state["registry"]
    rendered = OmegaConf.to_yaml(OmegaConf.create(payload), resolve=True, sort_keys=False)
    if path.is_file():
        existing = _validate_registry(
            OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        )
        if _sha(existing) != state["registry_sha256"]:
            raise RuntimeError(f"frozen mock curation registry collision at {path}")
        return path
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(rendered, encoding="utf-8")
        # Multiple array workers may publish the same immutable registry. A
        # last-writer atomic replace is safe because the content hash was
        # validated above and every worker carries the same frozen snapshot.
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def _record_family_available(record: Mapping[str, Any]) -> bool:
    return record.get("lens_subhalo_id") is not None and record.get("lens_camera") not in (None, "")


def _entry_matches(entry: Mapping[str, Any], record: Mapping[str, Any]) -> tuple[bool, int]:
    scope = str(entry["scope"]).strip().lower()
    if scope == "kappa_stream":
        value = record.get("kappa_stream_index")
        return (value is not None and int(value) == int(entry["kappa_stream_index"]), 2)
    if scope == "lens_light_stream":
        value = record.get("lens_light_stream_index")
        return (value is not None and int(value) == int(entry["lens_light_stream_index"]), 2)
    if not _record_family_available(record):
        return False, 1
    return (
        int(record["lens_subhalo_id"]) == int(entry["subhalo_id"])
        and str(record["lens_camera"]) == str(entry["camera"]),
        1,
    )


def _resolve_section(
    registry: Mapping[str, Any],
    section: str,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    matches: list[tuple[int, dict[str, Any]]] = []
    for raw in _section_entries(registry, section):
        match, priority = _entry_matches(raw, record)
        if match:
            matches.append((priority, raw))
    if not matches:
        return {"reviewed": False, "action": "default", "scope": None}
    best_priority = max(priority for priority, _ in matches)
    best = [entry for priority, entry in matches if priority == best_priority]
    if len(best) != 1:
        raise ValueError(
            f"multiple equally specific mock curation {section} entries match lens record "
            f"kappa={record.get('kappa_stream_index')} light={record.get('lens_light_stream_index')} "
            f"subhalo={record.get('lens_subhalo_id')} camera={record.get('lens_camera')}"
        )
    out = deepcopy(best[0])
    out["reviewed"] = True
    return out


def resolve_mock_curation_rows(
    *,
    records: Sequence[Mapping[str, Any]],
    state: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Resolve approved curation policies for accepted lens selection records."""

    if not bool(state.get("enabled", False)):
        return []
    registry = state.get("registry")
    if not isinstance(registry, Mapping):
        raise ValueError("enabled mock curation state has no registry")
    rows = []
    for record in records:
        rows.append(
            {
                "registry_sha256": str(state["registry_sha256"]),
                "experiment_sample_id": int(record["experiment_sample_id"]),
                "kappa_stream_index": record.get("kappa_stream_index"),
                "lens_light_stream_index": record.get("lens_light_stream_index"),
                "lens_subhalo_id": record.get("lens_subhalo_id"),
                "lens_camera": record.get("lens_camera"),
                "mass_center": _resolve_section(registry, "mass_center", record),
                "light_center": _resolve_section(registry, "light_center", record),
                "regularizer_mge": _resolve_section(registry, "regularizer_mge", record),
                "amplitude_mge": _resolve_section(registry, "amplitude_mge", record),
                "audit_acceptance": _resolve_section(registry, "audit_acceptance", record),
            }
        )
    return rows


def attach_resolved_centers(
    rows: Sequence[Mapping[str, Any]],
    *,
    mass_centers_yx: Any,
    light_centers_yx: Any,
    light_center_metadata: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Attach resolved semantic centres to immutable per-sample curation rows."""

    if not rows:
        return []
    mass = torch.as_tensor(mass_centers_yx).detach().cpu()
    light = torch.as_tensor(light_centers_yx).detach().cpu()
    expected = (len(rows), 2)
    if mass.ndim != 2 or tuple(mass.shape) != expected:
        raise ValueError(f"mass centres must have shape {expected}, got {tuple(mass.shape)}")
    if light.ndim != 2 or tuple(light.shape) != expected:
        raise ValueError(f"light centres must have shape {expected}, got {tuple(light.shape)}")
    metadata = list(light_center_metadata or [{} for _ in rows])
    if len(metadata) != len(rows):
        raise ValueError("light-center metadata length must match curation rows")
    out = []
    for row, mass_center, light_center, light_meta in zip(
        rows, mass.tolist(), light.tolist(), metadata
    ):
        item = deepcopy(dict(row))
        item["mass_center_yx"] = [float(mass_center[0]), float(mass_center[1])]
        item["light_center_yx"] = [float(light_center[0]), float(light_center[1])]
        item["light_center_resolution"] = deepcopy(dict(light_meta))
        out.append(item)
    return out



def expand_mock_curation_for_execution(
    rows: Sequence[Mapping[str, Any]] | None,
    logical_sample_indices: Sequence[int],
    *,
    execution_count: int,
) -> list[dict[str, Any]]:
    """Map scientific-sample curation rows onto an execution batch.

    Repeated-run/flattened inference may reorder or repeat scientific samples.
    Curation is owned by the scientific sample identity, so execution topology
    must only index the immutable base rows; it must never become curation
    identity itself.
    """

    if not rows:
        return []
    base = [dict(row) for row in rows]
    indices = tuple(int(value) for value in logical_sample_indices)
    if len(indices) != int(execution_count):
        raise ValueError(
            "logical sample identity length does not match execution batch for mock curation: "
            f"indices={len(indices)} batch={int(execution_count)}"
        )
    if any(value < 0 for value in indices):
        raise ValueError("mock curation logical sample indices must be non-negative")
    max_sample = max(indices, default=-1)
    if max_sample >= len(base):
        raise ValueError(
            "mock curation rows do not cover logical sample indices: "
            f"rows={len(base)} max_sample={max_sample}"
        )
    out = [deepcopy(base[value]) for value in indices]
    if len(out) != int(execution_count):
        raise ValueError(
            "mock curation row count does not match execution batch: "
            f"rows={len(out)} batch={int(execution_count)}"
        )
    return out

def curation_rows_sha256(rows: Sequence[Mapping[str, Any]] | None) -> str:
    return _sha([] if rows is None else list(rows))
