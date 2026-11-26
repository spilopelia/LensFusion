"""Content-addressed diagnostic artifact registration.

Diagnostics are deliberately outside the inference hot path.  Static scientific
objects (materialized masks, prepared MGE geometry, amplitude setup payloads)
can be requested repeatedly across batches/runs, while final-reconstruction
plots are genuinely dynamic.  This registry deduplicates only when the exact
payload fingerprint and diagnostic identity match, while retaining every
run/sample/stage request in a JSON manifest.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - utilities can be imported without torch
    torch = None


_SCHEMA_VERSION = 1


def _json_scalar(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _update_hash(hasher: "hashlib._Hash", value: Any) -> None:
    if value is None:
        hasher.update(b"N")
        return
    if torch is not None and torch.is_tensor(value):
        arr = value.detach().contiguous().cpu().numpy()
        hasher.update(b"T")
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(json.dumps(list(arr.shape)).encode("utf-8"))
        hasher.update(arr.tobytes(order="C"))
        return
    if isinstance(value, np.ndarray):
        arr = np.ascontiguousarray(value)
        hasher.update(b"A")
        hasher.update(str(arr.dtype).encode("utf-8"))
        hasher.update(json.dumps(list(arr.shape)).encode("utf-8"))
        hasher.update(arr.tobytes(order="C"))
        return
    if isinstance(value, Mapping):
        hasher.update(b"M")
        for key in sorted(value.keys(), key=lambda x: str(x)):
            _update_hash(hasher, str(key))
            _update_hash(hasher, value[key])
        return
    if isinstance(value, (list, tuple)):
        hasher.update(b"L")
        for item in value:
            _update_hash(hasher, item)
        return
    if isinstance(value, (str, bytes)):
        hasher.update(b"S")
        hasher.update(value if isinstance(value, bytes) else value.encode("utf-8"))
        return
    if isinstance(value, (bool, int, float, np.integer, np.floating, np.bool_)):
        hasher.update(b"V")
        hasher.update(repr(_json_scalar(value)).encode("utf-8"))
        return
    # Diagnostics should not depend on opaque object identity.  Rejecting here
    # catches accidental inclusion of live sampler/operator objects.
    raise TypeError(f"Unsupported diagnostic fingerprint value: {type(value)!r}")


def fingerprint_payload(payload: Any) -> str:
    """Return a stable SHA-256 fingerprint for a diagnostic-defining payload."""
    hasher = hashlib.sha256()
    _update_hash(hasher, payload)
    return hasher.hexdigest()


def _slug(text: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text).strip())
    out = out.strip("-._")
    return out or "diagnostic"


class DiagnosticArtifactRegistry:
    """Persist content-addressed diagnostic artifacts and request aliases."""

    def __init__(self, root: Any):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        self._manifest = {
            "schema_version": _SCHEMA_VERSION,
            "artifacts": [],
            "regularizers": [],
        }
        self._entries = {}
        if self.manifest_path.exists():
            try:
                loaded = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                if int(loaded.get("schema_version", -1)) == _SCHEMA_VERSION:
                    self._manifest = loaded
                    for entry in self._manifest.get("artifacts", []):
                        key = (entry["kind"], entry["diagnostic_id"], entry["fingerprint"])
                        self._entries[key] = entry
            except Exception:
                # A malformed previous manifest must not prevent inference; the
                # new run will reconstruct it from actual diagnostic requests.
                pass

    @staticmethod
    def _normalize_request(request: Optional[Mapping[str, Any]]) -> dict:
        if request is None:
            return {}
        return {str(k): _json_scalar(v) for k, v in request.items() if v is not None}


    @staticmethod
    def _request_int(request: Mapping[str, Any], *keys: str) -> Optional[int]:
        for key in keys:
            value = request.get(key)
            if value is None:
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
        return None

    def _regularizer_alias_path(
        self,
        *,
        raw_kind: str,
        diagnostic_id: str,
        extension: str,
        request: Mapping[str, Any],
    ) -> Optional[Path]:
        """Return the human-facing regularizer path for one request.

        Fingerprints remain the registry identity and deduplication key, but
        users browse regularizer diagnostics by scientific diagnostic ID first,
        then global sample ID, run and stage.  Non-regularizer diagnostics keep
        the legacy content-addressed filename layout.
        """
        raw_kind = str(raw_kind).strip().strip("/")
        if not raw_kind.startswith("regularizers/"):
            return None

        artifact_type = _slug(raw_kind.split("/")[-1])
        scope = str(request.get("scope", "sample") or "sample").strip().lower()
        if scope == "shared":
            # Observation-wide static diagnostics have no scientific sample
            # owner.  Keep the per-sample requests in the manifest for
            # provenance, but publish one human-facing shared artifact.
            base = self.root / "regularizers" / _slug(diagnostic_id) / "shared"
        else:
            sample = self._request_int(request, "sample", "sample_index", "sample_id")
            if sample is None:
                return None
            base = self.root / "regularizers" / _slug(diagnostic_id) / f"sample{sample:05d}"
            run = self._request_int(request, "run", "run_index")
            if run is not None:
                base = base / f"run{run:04d}"
            stage = request.get("stage")
            if stage is not None and str(stage).strip():
                base = base / _slug(str(stage))

        filename = {
            "mge_geometry": "mge_geometry",
            "mask_geometry": "mask_geometry",
            "ellipse_geometry": "ellipse_geometry",
            "lens_light_radial_geometry": "radial_geometry",
            "source_backprojection_final": "final_backprojection",
            "source_backprojection_final_data": "final_backprojection",
            "arc_backprojection_compactness": "final_backprojection",
            "source_forbidden_pixels_final": "source_forbidden_pixels_final",
            "source_spatial_final": "spatial_regularizer_final",
            "source_spatial_final_data": "spatial_regularizer_final",
            "source_centroid_position": "final_position",
        }.get(artifact_type, artifact_type)
        return base / f"{filename}{extension}"

    def _unique_alias_path(self, path: Path, fingerprint: str) -> Path:
        """Avoid overwriting a different payload that resolves to one alias.

        The normal path is hash-free.  A short content suffix is used only for
        the exceptional case where the same diagnostic/sample/run/stage requests
        genuinely different payloads.
        """
        rel = str(path.relative_to(self.root))
        for entry in self._manifest.get("artifacts", []):
            claimed = {str(entry.get("artifact", "")), *map(str, entry.get("aliases", []))}
            if rel not in claimed:
                continue
            if str(entry.get("fingerprint")) == str(fingerprint):
                return path
            return path.with_name(f"{path.stem}__{str(fingerprint)[:8]}{path.suffix}")
        return path

    @staticmethod
    def _materialize_alias(source: Path, alias: Path) -> None:
        if source == alias or alias.exists() or not source.exists():
            return
        alias.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, alias)
        except OSError:
            shutil.copy2(source, alias)

    def _archive_conflicting_alias_scope(
        self,
        alias_path: Path,
        *,
        replacement_fingerprint: str,
    ) -> Optional[Path]:
        """Archive stale derived diagnostics that occupy one human alias scope.

        Diagnostics are replaceable views, not inference state.  When the same
        human-facing scope is requested for a different payload, move the old
        directory under ``_legacy_content`` and retire only the manifest claims
        that lived in that scope.  Scientific checkpoints/state are not managed
        by this registry and are therefore unaffected.
        """
        scope = alias_path.parent
        scope_rel = scope.relative_to(self.root)
        prefix = str(scope_rel).rstrip("/") + "/"

        def _inside_scope(value: str) -> bool:
            text = str(value)
            return text == str(scope_rel) or text.startswith(prefix)

        affected = []
        for entry in list(self._manifest.get("artifacts", [])):
            claims = [str(entry.get("artifact", "")), *map(str, entry.get("aliases", []))]
            if any(_inside_scope(claim) for claim in claims):
                affected.append(entry)
        if not affected and not scope.exists():
            return None

        old_fingerprint = str(affected[0].get("fingerprint", "unknown")) if affected else "unknown"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        archive_tag = f"{stamp}_p{os.getpid()}_{old_fingerprint[:8]}"
        archive_scope_rel = Path("_legacy_content") / archive_tag / scope_rel
        archive_scope = self.root / archive_scope_rel
        archive_scope.parent.mkdir(parents=True, exist_ok=True)
        if scope.exists():
            shutil.move(str(scope), str(archive_scope))

        active_entries = self._manifest.setdefault("artifacts", [])
        legacy_entries = self._manifest.setdefault("legacy_artifacts", [])
        for entry in affected:
            artifact = str(entry.get("artifact", ""))
            aliases = [str(value) for value in entry.get("aliases", [])]
            all_claims = [artifact, *aliases]
            affected_claims = [claim for claim in all_claims if _inside_scope(claim)]
            outside_claims = [claim for claim in all_claims if claim and not _inside_scope(claim)]

            legacy_entry = dict(entry)
            legacy_entry["artifact"] = str(
                Path("_legacy_content") / archive_tag / Path(affected_claims[0])
            ) if affected_claims else str(archive_scope_rel)
            legacy_entry["aliases"] = [
                str(Path("_legacy_content") / archive_tag / Path(claim))
                for claim in affected_claims[1:]
            ]
            legacy_entry["archive"] = {
                "reason": "diagnostic_alias_payload_changed",
                "archived_at": stamp,
                "original_scope": str(scope_rel),
                "replacement_fingerprint": str(replacement_fingerprint),
            }
            legacy_entries.append(legacy_entry)

            key = (entry["kind"], entry["diagnostic_id"], entry["fingerprint"])
            if outside_claims:
                entry["artifact"] = outside_claims[0]
                entry["aliases"] = outside_claims[1:]
                self._entries[key] = entry
            else:
                active_entries.remove(entry)
                self._entries.pop(key, None)

        print(
            "[diagnostics] archived stale derived diagnostic scope "
            f"{scope_rel} -> {archive_scope_rel}; regenerating current payload",
            flush=True,
        )
        self._flush()
        return archive_scope

    def _flush(self) -> None:
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self._manifest, indent=2, sort_keys=True, default=_json_scalar) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, self.manifest_path)

    def reserve(
        self,
        *,
        kind: str,
        diagnostic_id: str,
        fingerprint: str,
        extension: str = ".png",
        request: Optional[Mapping[str, Any]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        representative_sample_id: Optional[str] = None,
    ) -> tuple[Path, bool]:
        """Return output path and whether the caller should render it.

        Regularizer diagnostics use deterministic scientific aliases such as
        ``regularizers/<diagnostic>/sample00000/...`` for reconstruction-specific
        artifacts and ``regularizers/<diagnostic>/shared/...`` for explicitly
        shared observation-wide static artifacts.  ``representative_sample_id``
        gives non-regularizer content-deduplicated diagnostics one hash-free
        representative path; later identical requests are recorded in the
        manifest without creating duplicate aliases.  The fingerprint remains
        the content identity, so identical payloads are still rendered once.
        """
        raw_kind = str(kind)
        kind = _slug(kind)
        diagnostic_id = _slug(diagnostic_id)
        fingerprint = str(fingerprint)
        if not fingerprint:
            raise ValueError("diagnostic fingerprint must be non-empty")
        extension = extension if str(extension).startswith(".") else f".{extension}"
        key = (kind, diagnostic_id, fingerprint)
        req = self._normalize_request(request)
        alias_path = self._regularizer_alias_path(
            raw_kind=raw_kind,
            diagnostic_id=diagnostic_id,
            extension=extension,
            request=req,
        )
        if alias_path is not None:
            requested_alias = alias_path
            alias_path = self._unique_alias_path(alias_path, fingerprint)
            if alias_path != requested_alias:
                try:
                    self._archive_conflicting_alias_scope(
                        requested_alias,
                        replacement_fingerprint=fingerprint,
                    )
                    alias_path = requested_alias
                except Exception as exc:
                    # Diagnostics must not own inference completion.  Preserve
                    # the current artifact and fall back to a content-suffixed
                    # path if archival itself is unavailable.
                    print(
                        "[diagnostics] warning: failed to archive stale diagnostic "
                        f"scope for {requested_alias}: {type(exc).__name__}: {exc}; "
                        f"publishing replacement as {alias_path.name}",
                        flush=True,
                    )
        representative_path = None
        if representative_sample_id is not None:
            if alias_path is not None:
                raise ValueError(
                    "representative_sample_id is only valid for non-regularizer diagnostics"
                )
            representative_path = (
                self.root
                / kind
                / _slug(str(representative_sample_id))
                / f"{diagnostic_id}{extension}"
            )
            representative_path = self._unique_alias_path(representative_path, fingerprint)

        if key in self._entries:
            entry = self._entries[key]
            changed = False
            if req and req not in entry.setdefault("requests", []):
                entry["requests"].append(req)
                changed = True
            artifact_path = self.root / entry["artifact"]
            if alias_path is not None:
                if artifact_path.exists():
                    self._materialize_alias(artifact_path, alias_path)
                    rel_alias = str(alias_path.relative_to(self.root))
                    if rel_alias != entry["artifact"] and rel_alias not in entry.setdefault("aliases", []):
                        entry["aliases"].append(rel_alias)
                        changed = True
                    if changed:
                        self._flush()
                    return alias_path, False
                # A prior renderer failed after reserving the entry.  Let this
                # request become the authoritative render path instead of
                # carrying forward a dead artifact location.
                entry["artifact"] = str(alias_path.relative_to(self.root))
                changed = True
                if changed:
                    self._flush()
                return alias_path, True
            if changed:
                self._flush()
            return artifact_path, not artifact_path.exists()

        if alias_path is not None:
            path = alias_path
            path.parent.mkdir(parents=True, exist_ok=True)
        elif representative_path is not None:
            path = representative_path
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_dir = self.root / kind
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{diagnostic_id}_{fingerprint[:16]}{extension}"
            path = out_dir / filename
        entry = {
            "kind": kind,
            "diagnostic_id": diagnostic_id,
            "fingerprint": fingerprint,
            "artifact": str(path.relative_to(self.root)),
            "requests": [req] if req else [],
            "metadata": dict(metadata or {}),
        }
        self._manifest.setdefault("artifacts", []).append(entry)
        self._entries[key] = entry
        self._flush()
        return path, not path.exists()

    def record_regularizer_status(
        self,
        *,
        diagnostic_id: str,
        diagnostic_key: str,
        stage: str,
        status: str,
        reason: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        status_token = str(status).strip().lower()
        if status_token not in {"active", "inactive"}:
            raise ValueError("regularizer diagnostic status must be 'active' or 'inactive'")
        diagnostic_key = str(diagnostic_key).strip()
        if not diagnostic_key:
            raise ValueError("regularizer diagnostic_key must be non-empty")
        entry = {
            "diagnostic_id": str(diagnostic_id),
            "diag_key": diagnostic_key,
            "stage": str(stage),
            "status": status_token,
        }
        if reason is not None:
            entry["reason"] = str(reason)
        if metadata:
            entry["metadata"] = dict(metadata)
        entries = self._manifest.setdefault("regularizers", [])
        identity = (entry["diag_key"], entry["stage"])
        for idx, current in enumerate(entries):
            if (current.get("diag_key"), current.get("stage")) == identity:
                if current != entry:
                    entries[idx] = entry
                    self._flush()
                return
        entries.append(entry)
        self._flush()

    def register_existing(
        self,
        *,
        kind: str,
        diagnostic_id: str,
        fingerprint: str,
        artifact: Any,
        request: Optional[Mapping[str, Any]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        """Register an already-written artifact under a stable fingerprint."""
        artifact = Path(artifact)
        path, should_render = self.reserve(
            kind=kind,
            diagnostic_id=diagnostic_id,
            fingerprint=fingerprint,
            extension=artifact.suffix or ".dat",
            request=request,
            metadata=metadata,
        )
        if should_render:
            path.parent.mkdir(parents=True, exist_ok=True)
            if artifact.resolve() != path.resolve():
                path.write_bytes(artifact.read_bytes())
        return path
