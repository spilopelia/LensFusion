"""Ownership manifest for aggregate post-evaluation artifacts.

The manifest records only files/directories owned by a *successful* aggregate
``post_eval.py`` generation.  A later generation may retire only paths recorded
by the preceding manifest (or by the one-time pre-manifest bootstrap adapter).
Unknown files are never swept.  A lightweight in-progress journal records
explicitly registered files during generation so a later run can retire new
orphans left by an interrupted post-eval without inferring ownership from
directory contents.

This is intentionally separate from the inference/runtime diagnostic artifact
registry: post-eval only needs path ownership and lifecycle, not payload hashes or
scientific cache identity.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional


POST_EVAL_ARTIFACT_SCHEMA_VERSION = 1
POST_EVAL_ARTIFACT_MANIFEST_RELATIVE = Path("provenance/post_eval_artifacts.json")
POST_EVAL_IN_PROGRESS_RELATIVE = Path("provenance/post_eval_artifacts.in_progress.json")
_POST_EVAL_OUTPUT_ROOTS = {"report", "supplementary", "diagnostics", "provenance"}
_FORBIDDEN_MANAGED_PREFIX = Path("diagnostics/legacy")


@dataclass(frozen=True)
class PostEvalArtifactSnapshot:
    """One immutable ownership snapshot.

    ``artifacts`` maps relative paths to a light-weight kind label.  ``scopes``
    are narrow generated directories used for lifecycle/provenance grouping.
    They do not imply blanket ownership: stale retirement always acts on the
    explicitly recorded files, and a scope directory is pruned only when it
    becomes empty after those files move.
    """

    artifacts: Mapping[str, str] = field(default_factory=dict)
    scopes: frozenset[str] = field(default_factory=frozenset)
    source: str = "manifest"
    generation_id: Optional[str] = None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _generation_id(now: Optional[datetime] = None) -> str:
    stamp = _utc_now() if now is None else now.astimezone(timezone.utc)
    return stamp.strftime("%Y%m%dT%H%M%S.%fZ")


def _kind_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".png", ".pdf", ".svg"}:
        return "figure"
    if suffix in {".tsv", ".csv", ".txt", ".md"}:
        return "table_or_text"
    if suffix in {".json", ".jsonl"}:
        return "metadata"
    if suffix in {".npz", ".npy"}:
        return "array"
    return "artifact"


def _validate_relative_path(relative: Path, *, allow_manifest: bool = False) -> Path:
    """Validate one manifest-owned path without touching the filesystem."""
    relative = Path(relative)
    if relative.is_absolute():
        raise ValueError(f"post-eval artifact path must be relative: {relative}")
    if not relative.parts or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError(f"invalid post-eval artifact path: {relative}")
    if relative.parts[0] not in _POST_EVAL_OUTPUT_ROOTS:
        raise ValueError(
            "post-eval artifact ownership is restricted to report/, supplementary/, "
            f"diagnostics/, or provenance/: {relative}"
        )
    if relative == _FORBIDDEN_MANAGED_PREFIX or _FORBIDDEN_MANAGED_PREFIX in relative.parents:
        raise ValueError(f"diagnostics/legacy is never post-eval-managed: {relative}")
    if not allow_manifest and relative == POST_EVAL_ARTIFACT_MANIFEST_RELATIVE:
        raise ValueError("post_eval_artifacts.json cannot own itself")
    return relative


def _resolve_candidate_path(root: Path, path: Path) -> Path:
    """Resolve an artifact path without double-prefixing a relative result root.

    Relative artifact paths are normally interpreted relative to ``root``.  A
    caller may also pass a path already expressed relative to the current working
    directory (for example ``results/campaign/provenance/file.json``) when that
    path resolves inside ``root``.  Accept that unambiguous in-root form directly;
    otherwise fall back to the documented root-relative interpretation.
    """
    root = Path(root).expanduser().resolve()
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()

    cwd_relative = candidate.resolve()
    if cwd_relative == root or root in cwd_relative.parents:
        return cwd_relative
    return (root / candidate).resolve()


def _relative_to_root(root: Path, path: Path) -> Path:
    root = Path(root).expanduser().resolve()
    resolved = _resolve_candidate_path(root, Path(path))
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"post-eval artifact is outside result root: {path}") from exc
    return _validate_relative_path(relative)


def _is_under(relative: str | Path, prefix: str | Path) -> bool:
    rel = Path(relative)
    pre = Path(prefix)
    return rel == pre or pre in rel.parents


def _infer_scope(relative: Path) -> Optional[Path]:
    """Infer a narrow lifecycle scope from a generated artifact path.

    Scope inference is structural rather than filename-specific, so future
    post-eval products inherit cleanup behavior without adding another historical
    cleanup list.  Broad roots such as report/ and diagnostics/ are deliberately
    not scopes.
    """
    parts = relative.parts
    if len(parts) >= 4 and parts[:3] == ("supplementary", "qc", "primary"):
        return Path(*parts[:4])
    if len(parts) >= 4 and parts[:3] == ("supplementary", "qc", "secondary"):
        return Path(*parts[:4])
    if len(parts) >= 3 and parts[:3] == ("supplementary", "qc", "ranked"):
        return Path(*parts[:3])
    if len(parts) >= 3 and parts[:2] == ("report", "panels"):
        return Path(*parts[:3])
    if len(parts) >= 2 and parts[0] == "supplementary" and parts[1] != "qc":
        return Path(*parts[:2])
    if len(parts) >= 2 and parts[0] == "diagnostics" and parts[1] in {
        "evaluator", "mass", "radial"
    }:
        return Path(*parts[:2])
    return None


def _load_manifest(path: Path) -> PostEvalArtifactSnapshot:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", -1)) != POST_EVAL_ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported post-eval artifact manifest schema in {path}: "
            f"{payload.get('schema_version')!r}"
        )
    raw_artifacts = payload.get("artifacts", [])
    if not isinstance(raw_artifacts, list):
        raise ValueError(f"manifest artifacts must be a list: {path}")
    artifacts: dict[str, str] = {}
    for item in raw_artifacts:
        if not isinstance(item, dict) or "path" not in item:
            raise ValueError(f"invalid artifact entry in {path}: {item!r}")
        relative = _validate_relative_path(Path(str(item["path"])))
        artifacts[relative.as_posix()] = str(item.get("kind", _kind_for_path(relative)))
    raw_scopes = payload.get("managed_scopes", [])
    if not isinstance(raw_scopes, list):
        raise ValueError(f"manifest managed_scopes must be a list: {path}")
    scopes = frozenset(
        _validate_relative_path(Path(str(scope))).as_posix() for scope in raw_scopes
    )
    return PostEvalArtifactSnapshot(
        artifacts=artifacts,
        scopes=scopes,
        source="manifest",
        generation_id=(None if payload.get("generation_id") is None else str(payload["generation_id"])),
    )


def _load_in_progress_journal(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", -1)) != POST_EVAL_ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported post-eval in-progress journal schema in {path}: "
            f"{payload.get('schema_version')!r}"
        )
    raw_artifacts = payload.get("artifacts", [])
    if not isinstance(raw_artifacts, list):
        raise ValueError(f"in-progress journal artifacts must be a list: {path}")
    normalized = []
    for item in raw_artifacts:
        if not isinstance(item, dict) or "path" not in item:
            raise ValueError(f"invalid in-progress artifact entry in {path}: {item!r}")
        relative = _validate_relative_path(Path(str(item["path"])))
        normalized.append({
            "path": relative.as_posix(),
            "kind": str(item.get("kind", _kind_for_path(relative))),
        })
    payload = dict(payload)
    payload["artifacts"] = normalized
    return payload


def _collision_safe_file_destination(destination: Path, source: Path) -> Path:
    if not destination.exists():
        return destination
    try:
        if source.is_file() and destination.is_file() and source.read_bytes() == destination.read_bytes():
            return destination
    except OSError:
        pass
    stem, suffix = destination.stem, destination.suffix
    for index in range(1, 10000):
        candidate = destination.with_name(f"{stem}.retired{index:03d}{suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"unable to find collision-safe archive name for {destination}")


def _collision_safe_directory_destination(destination: Path) -> Path:
    if not destination.exists():
        return destination
    for index in range(1, 10000):
        candidate = destination.with_name(f"{destination.name}.retired{index:03d}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"unable to find collision-safe archive directory for {destination}")


def _prune_empty_parents(path: Path, *, stop: Path) -> None:
    current = Path(path)
    stop = Path(stop).resolve()
    while True:
        try:
            resolved = current.resolve()
        except OSError:
            break
        if resolved == stop or stop not in resolved.parents:
            break
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def _recover_incomplete_generation(
    root: Path,
    previous: PostEvalArtifactSnapshot,
    journal_path: Path,
) -> dict[str, Any]:
    """Retire explicitly recorded orphan files from an interrupted generation.

    Only files written into the in-progress journal and *not* owned by the last
    successful manifest are moved.  Paths already owned by the last successful
    generation are left in place because an interrupted run may have overwritten
    them and there is no safe byte-for-byte rollback source.  The next successful
    generation is responsible for regenerating or retiring those paths.

    Unknown/manual files are never inferred from directory contents and are
    therefore never touched by this recovery path.
    """
    if not journal_path.is_file():
        return {
            "detected": False,
            "generation_id": None,
            "retired_orphans": [],
            "previous_owned_touched": [],
            "archive_root": None,
        }
    payload = _load_in_progress_journal(journal_path)
    generation_id = str(payload.get("generation_id") or "unknown")
    recorded = [str(item["path"]) for item in payload.get("artifacts", [])]
    previous_owned = set(previous.artifacts)
    orphan_paths = [path for path in recorded if path not in previous_owned]
    touched_previous = sorted(path for path in recorded if path in previous_owned)
    existing_orphans = [path for path in orphan_paths if (root / path).is_file()]

    retired = []
    archive_root = None
    if existing_orphans:
        base = root / "diagnostics" / "legacy" / "post_eval_incomplete" / generation_id
        archive_root = _collision_safe_directory_destination(base)
        archive_root.mkdir(parents=True, exist_ok=False)
        for path in existing_orphans:
            source = root / path
            destination = archive_root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            resolved = _collision_safe_file_destination(destination, source)
            if resolved == destination and destination.exists():
                source.unlink()
            else:
                os.replace(source, resolved)
            retired.append({
                "path": path,
                "archived_as": str(resolved.relative_to(root)),
            })
            _prune_empty_parents(source.parent, stop=root)

        recovery_payload = {
            "schema_version": POST_EVAL_ARTIFACT_SCHEMA_VERSION,
            "interrupted_generation_id": generation_id,
            "last_successful_generation_id": previous.generation_id,
            "retired_orphans": retired,
            "previous_owned_touched": touched_previous,
            "note": (
                "Only explicitly journaled paths absent from the last successful manifest were retired; "
                "unknown/manual files were not inspected or moved."
            ),
        }
        (archive_root / "recovery.json").write_text(
            json.dumps(recovery_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    journal_path.unlink()
    return {
        "detected": True,
        "generation_id": generation_id,
        "retired_orphans": retired,
        "previous_owned_touched": touched_previous,
        "archive_root": None if archive_root is None else str(archive_root.relative_to(root)),
    }


def _merge_previous_ownership(
    previous: PostEvalArtifactSnapshot,
    overlay: PostEvalArtifactSnapshot,
) -> PostEvalArtifactSnapshot:
    """Merge a narrowly discovered historical ownership gap into a manifest.

    This does not infer ownership from directories.  The overlay must itself
    enumerate exact generated files; unknown files remain outside ownership.
    """
    artifacts = dict(previous.artifacts)
    artifacts.update(dict(overlay.artifacts))
    return PostEvalArtifactSnapshot(
        artifacts=artifacts,
        scopes=frozenset(set(previous.scopes) | set(overlay.scopes)),
        source=previous.source,
        generation_id=previous.generation_id,
    )


class PostEvalArtifactTracker:
    """Collect and reconcile artifacts for one aggregate post-eval generation."""

    def __init__(
        self,
        root: Path,
        previous: PostEvalArtifactSnapshot,
        *,
        previous_source: str,
        generation_id: Optional[str] = None,
        incomplete_recovery: Optional[Mapping[str, Any]] = None,
    ):
        self.root = Path(root).expanduser().resolve()
        self.manifest_path = self.root / POST_EVAL_ARTIFACT_MANIFEST_RELATIVE
        self.in_progress_path = self.root / POST_EVAL_IN_PROGRESS_RELATIVE
        self.previous = previous
        self.previous_source = str(previous_source)
        self.generation_id = str(generation_id or _generation_id())
        self.incomplete_recovery = dict(incomplete_recovery or {})
        self._artifacts: dict[str, str] = {}
        self._scopes: set[str] = set()
        self._preserved_prefixes: set[str] = set()
        self._write_journal_atomic()

    @classmethod
    def start(
        cls,
        root: Path,
        *,
        legacy_discoverer: Optional[Callable[[Path], PostEvalArtifactSnapshot]] = None,
        ownership_overlay_discoverer: Optional[Callable[[Path], PostEvalArtifactSnapshot]] = None,
        generation_id: Optional[str] = None,
    ) -> "PostEvalArtifactTracker":
        root = Path(root).expanduser().resolve()
        manifest = root / POST_EVAL_ARTIFACT_MANIFEST_RELATIVE
        if manifest.is_file():
            previous = _load_manifest(manifest)
            source = "manifest"
            if ownership_overlay_discoverer is not None:
                overlay = ownership_overlay_discoverer(root)
                if overlay.artifacts:
                    previous = _merge_previous_ownership(previous, overlay)
                    source = f"manifest+{overlay.source}"
        else:
            previous = (
                legacy_discoverer(root)
                if legacy_discoverer is not None
                else PostEvalArtifactSnapshot(source="empty")
            )
            source = previous.source
        incomplete_recovery = _recover_incomplete_generation(
            root,
            previous,
            root / POST_EVAL_IN_PROGRESS_RELATIVE,
        )
        return cls(
            root,
            previous,
            previous_source=source,
            generation_id=generation_id,
            incomplete_recovery=incomplete_recovery,
        )

    def _write_journal_atomic(self) -> None:
        self.in_progress_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": POST_EVAL_ARTIFACT_SCHEMA_VERSION,
            "status": "in_progress",
            "generation_id": self.generation_id,
            "created_or_updated_utc": _utc_now().isoformat(),
            "previous_source": self.previous_source,
            "previous_generation_id": self.previous.generation_id,
            "artifacts": [
                {"path": path, "kind": self._artifacts[path]}
                for path in sorted(self._artifacts)
            ],
            "managed_scopes": sorted(self._scopes),
            "preserved_previous_prefixes": sorted(self._preserved_prefixes),
        }
        tmp = self.in_progress_path.with_name(
            f".{self.in_progress_path.name}.tmp-{os.getpid()}"
        )
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.in_progress_path)

    def _record_scope_for(self, relative: Path) -> None:
        scope = _infer_scope(relative)
        if scope is not None:
            self._scopes.add(scope.as_posix())

    def record_scope(self, path: str | Path) -> None:
        relative = _relative_to_root(self.root, Path(path))
        self._scopes.add(relative.as_posix())
        self._write_journal_atomic()

    def record_file(
        self,
        path: str | Path,
        *,
        kind: Optional[str] = None,
        include_paired_format: bool = True,
    ) -> Optional[str]:
        candidate = Path(path)
        relative = _relative_to_root(self.root, candidate)
        absolute = self.root / relative
        if not absolute.is_file():
            return None
        key = relative.as_posix()
        self._artifacts[key] = str(kind or _kind_for_path(relative))
        self._record_scope_for(relative)

        # Aggregate figure helpers return the PNG path for compatibility, while
        # the sibling PDF is equally owned.  Record it if it exists.
        if include_paired_format and relative.suffix.lower() == ".png" and "png" in relative.parts:
            parts = list(relative.parts)
            png_index = len(parts) - 1 - parts[::-1].index("png")
            parts[png_index] = "pdf"
            paired = Path(*parts).with_suffix(".pdf")
            paired_abs = self.root / paired
            if paired_abs.is_file():
                self._artifacts[paired.as_posix()] = "figure"
                self._record_scope_for(paired)
        self._write_journal_atomic()
        return key

    def record_result(self, value: Any) -> None:
        """Recursively register existing paths from a producer return payload."""
        if value is None:
            return
        if isinstance(value, Mapping):
            for child in value.values():
                self.record_result(child)
            return
        if isinstance(value, (list, tuple, set, frozenset)):
            # Producer payloads may also contain large scientific numeric arrays
            # converted to Python lists.  Only recurse into path/container-like
            # members; artifact discovery must not walk every scalar metric.
            for child in value:
                if isinstance(child, (str, Path, Mapping, list, tuple, set, frozenset)):
                    self.record_result(child)
            return
        if isinstance(value, (str, Path)):
            candidate = Path(value)
            try:
                absolute = _resolve_candidate_path(self.root, candidate)
                if absolute.is_file():
                    self.record_file(absolute)
            except (OSError, ValueError):
                return

    def preserve_previous_prefix(self, path: str | Path) -> None:
        """Carry previous ownership through a non-fatal producer failure."""
        relative = _relative_to_root(self.root, Path(path))
        self._preserved_prefixes.add(relative.as_posix())
        self._write_journal_atomic()

    def _current_snapshot(self) -> PostEvalArtifactSnapshot:
        artifacts = dict(self._artifacts)
        scopes = set(self._scopes)
        for prefix in self._preserved_prefixes:
            for path, kind in self.previous.artifacts.items():
                if _is_under(path, prefix) and (self.root / path).is_file():
                    artifacts.setdefault(path, kind)
            for scope in self.previous.scopes:
                if (
                    (_is_under(scope, prefix) or _is_under(prefix, scope))
                    and (self.root / scope).exists()
                ):
                    scopes.add(scope)
        return PostEvalArtifactSnapshot(
            artifacts=artifacts,
            scopes=frozenset(scopes),
            source="manifest",
            generation_id=self.generation_id,
        )

    def _retirement_root(self) -> Path:
        base = self.root / "diagnostics" / "legacy" / "post_eval_retired" / self.generation_id
        return _collision_safe_directory_destination(base)

    def _archive_stale(self, current: PostEvalArtifactSnapshot) -> dict[str, Any]:
        """Archive only stale files that were explicitly owned previously.

        Directory scopes are lifecycle metadata, not blanket ownership.  When a
        scope disappears, its previously owned files are retired individually;
        unknown/manual files remain in place.  Empty generated directories are
        pruned opportunistically after their owned files move.
        """
        previous = self.previous
        current_artifacts = set(current.artifacts)
        current_scopes = set(current.scopes)
        stale_files = sorted(set(previous.artifacts) - current_artifacts)
        existing_files = [path for path in stale_files if (self.root / path).is_file()]
        retired_scope_names = sorted(set(previous.scopes) - current_scopes)

        archive_root = None
        retired_artifacts = []
        if existing_files:
            archive_root = self._retirement_root()
            archive_root.mkdir(parents=True, exist_ok=False)
            for path in existing_files:
                source = self.root / path
                if not source.is_file():
                    continue
                destination = archive_root / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                resolved = _collision_safe_file_destination(destination, source)
                if resolved == destination and destination.exists():
                    source.unlink()
                else:
                    os.replace(source, resolved)
                retired_artifacts.append({
                    "path": path,
                    "archived_as": str(resolved.relative_to(self.root)),
                })
                _prune_empty_parents(source.parent, stop=self.root)

        retired_scopes = []
        for scope in retired_scope_names:
            scope_path = self.root / scope
            if scope_path.exists():
                # This surviving content was not owned by the previous manifest.
                status = "preserved_non_owned_content"
            else:
                status = "removed_empty_after_owned_retirement"
            retired_scopes.append({"path": scope, "status": status})

        if archive_root is not None:
            retirement_payload = {
                "schema_version": POST_EVAL_ARTIFACT_SCHEMA_VERSION,
                "generation_id": self.generation_id,
                "previous_source": self.previous_source,
                "previous_generation_id": previous.generation_id,
                "retired_scopes": retired_scopes,
                "retired_artifacts": retired_artifacts,
                "note": "Only previously manifest-owned files are archived; unknown/manual files remain in place.",
            }
            (archive_root / "retirement.json").write_text(
                json.dumps(retirement_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return {
            "retired_scopes": retired_scopes,
            "retired_artifacts": retired_artifacts,
            "archive_root": None if archive_root is None else str(archive_root.relative_to(self.root)),
        }

    def _write_manifest_atomic(self, current: PostEvalArtifactSnapshot, retirement: Mapping[str, Any]) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": POST_EVAL_ARTIFACT_SCHEMA_VERSION,
            "generation_id": self.generation_id,
            "created_utc": _utc_now().isoformat(),
            "previous_source": self.previous_source,
            "previous_generation_id": self.previous.generation_id,
            "preserved_previous_prefixes": sorted(self._preserved_prefixes),
            "incomplete_generation_recovery": dict(self.incomplete_recovery),
            "artifacts": [
                {"path": path, "kind": current.artifacts[path]}
                for path in sorted(current.artifacts)
            ],
            "managed_scopes": sorted(current.scopes),
            "retirement": dict(retirement),
        }
        tmp = self.manifest_path.with_name(f".{self.manifest_path.name}.tmp-{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    def commit(self) -> dict[str, Any]:
        """Retire stale prior-owned paths, then atomically publish this generation."""
        current = self._current_snapshot()
        retirement = self._archive_stale(current)
        self._write_manifest_atomic(current, retirement)
        try:
            self.in_progress_path.unlink()
        except FileNotFoundError:
            pass
        return {
            "manifest": str(self.manifest_path),
            "generation_id": self.generation_id,
            "previous_source": self.previous_source,
            "preserved_previous_prefixes": sorted(self._preserved_prefixes),
            "incomplete_generation_recovery": dict(self.incomplete_recovery),
            **retirement,
        }
