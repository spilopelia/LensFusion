#!/usr/bin/env python3
"""Discover completed historical result roots and rebuild production diagnostics.

The traversal treats a directory containing ``config.yaml`` as a terminal run
root.  It never descends further into that run, which avoids traversing heavy
``final/``, trajectory, evaluation, diagnostics, or production outputs.

A run is rebuildable when its evaluation cache satisfies the capabilities
required by the enabled production features. By default, a completed observation
run can recover missing or insufficient evaluation caches from saved stage
artifacts plus the original observation/config. ``--no-recover-evaluation``
disables recovery for *both* endpoints. Historical ``final/.../measurement/y_hat*.npy`` files are
audit provenance only: recovery always rerenders measurement products from the
canonical maps. No sampler is rerun.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
import traceback
import shutil
import tempfile
from datetime import datetime, timezone
from typing import Iterable, Iterator, Optional, Sequence

DEFAULT_SEARCH_ROOT = Path(
    "/home/user/ckwan1/ml_project/strong-lensing-sampling/results/cutout_cr_slacs"
)

# These names are only used before a config.yaml run root is found.  Once a
# run-defining config exists, traversal stops at that directory unconditionally.
DEFAULT_PRUNE_NAMES = frozenset(
    {
        ".git",
        "__pycache__",
        "production",
        "evaluation",
        "diagnostics",
        "trajectory",
        "trajectories",
        "final",
        "result",
        "samples",
        "checkpoints",
        "videos",
    }
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.production_report import PRODUCTION_ANALYSIS_VERSION


@dataclass(frozen=True)
class DiscoveredRun:
    root: Path
    config_path: Path
    evaluation_path: Path

    @property
    def completed(self) -> bool:
        return self.evaluation_path.is_file()


def _resolved(path: Path) -> Path:
    return Path(path).expanduser().resolve()


def discover_run_roots(
    search_root: Path,
    *,
    prune_names: Iterable[str] = DEFAULT_PRUNE_NAMES,
) -> Iterator[DiscoveredRun]:
    """Yield terminal result roots identified by a root-level ``config.yaml``.

    Directory traversal is deterministic.  A directory containing ``config.yaml``
    is yielded and *never* descended into, even if it is incomplete.  This is
    intentional: nested files below a saved run are outputs, not independent
    inference roots.
    """

    root = _resolved(search_root)
    if not root.exists():
        raise FileNotFoundError(f"Search root does not exist: {root}")
    if root.is_file():
        if root.name != "config.yaml":
            raise ValueError(f"Expected a directory or config.yaml, got: {root}")
        root = root.parent

    prune = set(prune_names)
    stack = [root]
    while stack:
        current = stack.pop()
        config_path = current / "config.yaml"
        if config_path.is_file():
            yield DiscoveredRun(
                root=current,
                config_path=config_path,
                evaluation_path=current / "evaluation" / "evaluation_data.pt",
            )
            continue

        children = []
        try:
            for child in current.iterdir():
                if child.is_symlink() or not child.is_dir():
                    continue
                if child.name in prune:
                    continue
                children.append(child)
        except PermissionError as exc:
            print(f"[WARN] cannot read {current}: {exc}", file=sys.stderr, flush=True)
            continue
        # LIFO stack, reverse alphabetical insertion -> alphabetical visitation.
        stack.extend(sorted(children, key=lambda path: path.name, reverse=True))


def _matches(
    path: Path,
    *,
    include: Optional[re.Pattern[str]],
    exclude: Optional[re.Pattern[str]],
    require_keywords: Sequence[str] = (),
    exclude_keywords: Sequence[str] = (),
) -> bool:
    """Return whether a result-root path satisfies every configured path filter.

    ``require_keywords`` are literal substrings and are ANDed together: every
    supplied keyword must occur somewhere in the full result-root path.
    ``exclude_keywords`` are literal substrings and are ORed: any match skips
    the root. Regex filters remain available for more complex selections.
    """
    text = str(path)
    if include is not None and include.search(text) is None:
        return False
    if exclude is not None and exclude.search(text) is not None:
        return False
    if any(keyword not in text for keyword in require_keywords):
        return False
    if any(keyword in text for keyword in exclude_keywords):
        return False
    return True


def _stage_targets(saved_mode: str, requested: str) -> tuple[bool, bool]:
    """Return (canonical, additional DAPS) without duplicating DAPS-only outputs."""
    if requested not in {"final", "daps", "both"}:
        raise ValueError(f"Unknown requested stage: {requested}")
    if saved_mode not in {"both", "daps", "pnpdm", "dps"}:
        raise ValueError(f"Unknown saved sampling mode: {saved_mode}")
    canonical = requested in {"final", "both"} or (saved_mode == "daps" and requested == "daps")
    return canonical, saved_mode == "both" and requested in {"daps", "both"}


def _daps_handoffs_newer_than_cache(result_root: Path) -> bool:
    """Invalidate a retrospective cache if its persisted source has changed.

    This is deliberately a filesystem freshness check, not a new inference
    fingerprint algorithm. Files without saved handoffs may still use a
    sufficient historical DAPS evaluation cache.
    """
    root = Path(result_root)
    cache = root / "evaluation" / "daps" / "evaluation_data.pt"
    manifest = root / "stage_handoffs" / "daps" / "manifest.json"
    if not cache.is_file() or not manifest.is_file():
        return False
    cache_time = cache.stat().st_mtime_ns
    return any(p.stat().st_mtime_ns > cache_time for p in (
        manifest, *sorted(manifest.parent.glob("run[0-9][0-9][0-9][0-9].pth"))
    ))


def _existing_production_is_current(result_root: Path, *, stage: str = "final") -> bool:
    """Require a completed current-version report newer than its evaluation input."""
    if stage not in {"final", "daps"}:
        raise ValueError(f"Unknown production stage: {stage}")
    root = Path(result_root)
    path = root / "production" / ("daps" if stage == "daps" else "") / "capabilities.json"
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text())
        current = bool(payload.get("build_complete", False)) and int(
            payload.get("production_analysis_version", -1)
        ) == int(PRODUCTION_ANALYSIS_VERSION)
        if not current:
            return False
        cache = root / "evaluation" / ("daps" if stage == "daps" else "") / "evaluation_data.pt"
        return (cache.is_file() and cache.stat().st_mtime_ns <= path.stat().st_mtime_ns
                and (stage != "daps" or not _daps_handoffs_newer_than_cache(root)))
    except Exception:
        return False


def _summary_row(
    run: DiscoveredRun,
    *,
    status: str,
    message: str = "",
    production_dir: Optional[Path] = None,
    selected_count: Optional[int] = None,
    primary_count: Optional[int] = None,
) -> dict[str, str]:
    return {
        "result_root": str(run.root),
        "status": status,
        "production_dir": "" if production_dir is None else str(production_dir),
        "selected_count": "" if selected_count is None else str(int(selected_count)),
        "primary_count": "" if primary_count is None else str(int(primary_count)),
        "message": message.replace("\n", " ").strip(),
    }


def _write_summary(path: Path, rows: Sequence[dict[str, str]]) -> None:
    path = _resolved(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "result_root",
        "status",
        "production_dir",
        "selected_count",
        "primary_count",
        "message",
    )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _evaluation_uses_coherent_rerender(result_root: Path) -> bool:
    path = Path(result_root) / "evaluation" / "evaluation_data.pt"
    if not path.is_file():
        return False
    try:
        import torch
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        meta = payload.get("final_state_coherence") if isinstance(payload, dict) else None
        return (
            isinstance(meta, dict)
            and str(meta.get("evaluation_forward_source", ""))
            == "rerendered_from_canonical_final_maps"
            and bool(meta.get("evaluation_state_coherent", False))
        )
    except Exception:
        return False


def _coherence_migration_manifest(result_root: Path) -> dict:
    path = Path(result_root) / "diagnostics" / "final_state_coherence" / "migration_manifest.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text())
    except Exception as exc:
        raise RuntimeError(f"Unreadable final-state migration manifest: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"Final-state migration manifest must contain a mapping: {path}")
    return payload


def _completed_coherence_migration(result_root: Path) -> bool:
    payload = _coherence_migration_manifest(result_root)
    return bool(payload.get("evaluation_rebuilt", False)) and bool(
        payload.get("production_rebuilt", False)
    )


def _archive_production_for_coherence_migration(result_root: Path) -> tuple[Optional[Path], dict[str, bytes]]:
    root = Path(result_root)
    production = root / "production"
    controls: dict[str, bytes] = {}
    if not production.is_dir():
        return None, controls
    for name in ("selection.yaml", "review.yaml", "mass_window_config.yaml",
                 "review.ipynb", "subhalo_screen.ipynb"):
        path = production / name
        if path.is_file():
            controls[name] = path.read_bytes()
    legacy_root = root / "legacy_production"
    legacy_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = legacy_root / f"pre_final_state_coherence_v1_{stamp}"
    counter = 1
    while target.exists():
        target = legacy_root / f"pre_final_state_coherence_v1_{stamp}_{counter:02d}"
        counter += 1
    shutil.move(str(production), str(target))
    return target, controls


def _restore_production_review_controls(result_root: Path, controls: dict[str, bytes]) -> None:
    if not controls:
        return
    production = Path(result_root) / "production"
    production.mkdir(parents=True, exist_ok=True)
    for name, payload in controls.items():
        (production / name).write_bytes(payload)


def _snapshot_evaluation_cache(cache_path: Path) -> Optional[Path]:
    """Create a temporary same-filesystem backup before replacing a stale cache."""
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        return None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    handle, raw_path = tempfile.mkstemp(
        prefix=f".{cache_path.name}.pre_recovery.",
        suffix=".bak",
        dir=str(cache_path.parent),
    )
    os.close(handle)
    Path(raw_path).unlink(missing_ok=True)
    shutil.copy2(cache_path, raw_path)
    return Path(raw_path)


def _restore_evaluation_cache(cache_path: Path, backup_path: Optional[Path]) -> None:
    cache_path = Path(cache_path)
    if backup_path is None:
        cache_path.unlink(missing_ok=True)
        return
    backup_path = Path(backup_path)
    if backup_path.is_file():
        shutil.copy2(backup_path, cache_path)
        backup_path.unlink()


def _discard_evaluation_cache_backup(backup_path: Optional[Path]) -> None:
    if backup_path is not None:
        Path(backup_path).unlink(missing_ok=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Discover historical inference roots below a search directory and rebuild "
            "production diagnostics from evaluation/evaluation_data.pt without rerunning inference."
        )
    )
    parser.add_argument(
        "search_root",
        nargs="?",
        type=Path,
        default=DEFAULT_SEARCH_ROOT,
        help=f"Root to scan (default: {DEFAULT_SEARCH_ROOT})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover and report eligible runs without rebuilding anything.",
    )
    parser.add_argument(
        "--include-regex",
        default=None,
        help="Only process result-root paths matching this regular expression.",
    )
    parser.add_argument(
        "--exclude-regex",
        default=None,
        help="Skip result-root paths matching this regular expression.",
    )
    parser.add_argument(
        "--require-keyword",
        action="append",
        default=[],
        metavar="TEXT",
        help=(
            "Only process result-root paths containing this literal keyword. "
            "Repeat the option to require multiple keywords (all must match)."
        ),
    )
    parser.add_argument(
        "--exclude-keyword",
        action="append",
        default=[],
        metavar="TEXT",
        help=(
            "Skip result-root paths containing this literal keyword. "
            "Repeat the option to exclude multiple keywords."
        ),
    )
    parser.add_argument("--isodensity-radii-re", nargs="+", type=float, default=None,
                        help="Explicit replacement contour radii, saved for subsequent rebuilds; does not alter review selections.")
    parser.add_argument(
        "--mass-window-config",
        type=Path,
        default=None,
        metavar="YAML",
        help=(
            "Explicit replacement for the complete mass-window comparison mapping, "
            "e.g. configs/post_eval/mass_windows.yaml. Overrides saved cache/review "
            "settings and persists after a successful rebuild; never reruns inference."
        ),
    )
    parser.add_argument(
        "--refresh-review-notebook",
        action="store_true",
        help="Explicitly replace both result-local production notebooks with current templates; default preserves edits.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip completed current-version reports whose evaluation input has not changed.",
    )
    parser.add_argument(
        "--recover-evaluation-from-final",
        dest="recover_evaluation",
        action="store_true",
        default=True,
        help=(
            "Allow recovery of missing or insufficient caches from saved inference "
            "artifacts for both stages (default; retained as a compatibility flag)."
        ),
    )
    parser.add_argument(
        "--no-recover-evaluation",
        dest="recover_evaluation",
        action="store_false",
        help="Never reconstruct an evaluation cache for either stage; skip incomplete stages instead.",
    )
    parser.add_argument(
        "--stage", choices=("final", "daps", "both"), default="both",
        help="Production stages to rebuild (default: both; existing final outputs remain in production/).",
    )
    parser.add_argument(
        "--coherence-action",
        choices=("none", "audit-smoke", "audit-full", "repair"),
        default="none",
        help=(
            "Final-state coherence workflow. audit-smoke/audit-full only audit historical "
            "final measurements against fresh canonical-map forwards; repair performs a full "
            "audit and, when needed, rerenders evaluation from canonical maps before rebuilding production."
        ),
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Process at most this many matching completed runs (useful for a trial batch).",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on the first rebuild failure instead of continuing to later runs.",
    )
    parser.add_argument(
        "--traceback",
        action="store_true",
        help="Print full tracebacks for failed rebuilds.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help=(
            "TSV summary path. Default: <search_root>/production_rebuild_summary.tsv. "
            "Use '-' to disable file output."
        ),
    )
    return parser.parse_args()


def _configured_stage_mode(result_root: Path) -> str:
    """Classify a saved run without requiring either stage to be complete."""
    import yaml
    payload = yaml.safe_load((Path(result_root) / "config.yaml").read_text()) or {}
    raw = str((payload.get("sampler") or {}).get("sampling_mode", "DAPS"))
    token = raw.strip().upper().replace("_", "").replace("-", "").replace(" ", "")
    if token == "BOTH":
        return "both"
    if token == "DAPS":
        return "daps"
    if "PNP" in token:
        return "pnpdm"
    if token == "DPS":
        return "dps"
    raise ValueError(f"Unsupported saved sampler.sampling_mode: {raw!r}")


def _resolve_shared_mass_window_policy(result_root: Path, explicit=None):
    """One analysis-window policy for both endpoints; never migrate inference inputs.

    Precedence: explicit CLI replacement, established canonical review control,
    a valid current-format saved inference definition, then the maintained
    reference/adaptive default.  Retired definitions are *not* interpreted or
    mixed with the new schema; the explicit fallback is logged and persisted
    in each newly rebuilt production directory.
    """
    import yaml
    from collections.abc import Mapping
    from utils.lens_mass_scalars import mass_window_config

    def checked(value, source):
        if not isinstance(value, Mapping):
            raise ValueError(f"Mass-window analysis policy at {source} must be a mapping")
        mapping = dict(value)
        mass_window_config({"window_comparison": mapping})
        return mapping, source

    if explicit is not None:
        return checked(explicit, "--mass-window-config")

    root = Path(result_root)
    canonical_review = root / "production" / "mass_window_config.yaml"
    if canonical_review.is_file():
        return checked(yaml.safe_load(canonical_review.read_text()), str(canonical_review))

    original = yaml.safe_load((root / "config.yaml").read_text()) or {}
    production = original.get("production", {}) or {}
    if not isinstance(production, Mapping):
        production = {}
    epl = production.get("epl", {}) or {}
    if not isinstance(epl, Mapping):
        epl = {}
    saved = epl.get("window_comparison")
    if saved is not None:
        try:
            return checked(saved, "saved inference production.epl.window_comparison")
        except (ValueError, TypeError) as exc:
            # This is a documented analysis-policy replacement, not a repair
            # of historical inference data. The exact source is reported.
            print(f"[mass-window policy] {root}: retired saved definition ({exc}); "
                  "using current reference/adaptive analysis policy", flush=True)

    default_path = REPO_ROOT / "configs" / "post_eval" / "mass_windows.yaml"
    return checked(yaml.safe_load(default_path.read_text()), str(default_path))


def main() -> int:
    args = _parse_args()
    mass_window_comparison = None
    if args.mass_window_config is not None:
        import yaml
        from collections.abc import Mapping
        mass_window_comparison = yaml.safe_load(_resolved(args.mass_window_config).read_text())
        if not isinstance(mass_window_comparison, Mapping):
            raise ValueError("--mass-window-config must contain a YAML mapping")
    search_root = _resolved(args.search_root)
    if search_root.is_file() and search_root.name == "config.yaml":
        search_root = search_root.parent
    include = re.compile(args.include_regex) if args.include_regex else None
    exclude = re.compile(args.exclude_regex) if args.exclude_regex else None
    if args.max_runs is not None and args.max_runs <= 0:
        raise ValueError("--max-runs must be positive")

    discovered = list(discover_run_roots(search_root))
    matched = [
        run
        for run in discovered
        if _matches(
            run.root,
            include=include,
            exclude=exclude,
            require_keywords=args.require_keyword,
            exclude_keywords=args.exclude_keyword,
        )
    ]

    print(f"Search root: {search_root}", flush=True)
    print(f"Run roots found: {len(discovered)}", flush=True)
    print(f"Path-filter matches: {len(matched)}", flush=True)

    rows: list[dict[str, str]] = []
    processed = 0
    failures = 0

    for run in matched:
        coherence_action = str(args.coherence_action)

        if args.max_runs is not None and processed >= args.max_runs:
            rows.append(_summary_row(run, status="not_run", message="max-runs limit reached"))
            continue

        if args.dry_run:
            processed += 1
            action_note = "" if coherence_action == "none" else f"; coherence_action={coherence_action}"
            print(f"[DRY RUN]         {run.root}{action_note}", flush=True)
            rows.append(_summary_row(run, status="dry_run", message=action_note.lstrip("; ")))
            continue

        if coherence_action in {"audit-smoke", "audit-full"}:
            processed += 1
            audit_mode = "smoke" if coherence_action == "audit-smoke" else "full"
            print(f"[{processed:04d}] auditing    {run.root} ({audit_mode})", flush=True)
            try:
                from utils.observation_recovery import audit_observation_final_state_coherence

                report = audit_observation_final_state_coherence(
                    run.root,
                    audit_mode=audit_mode,
                    write_diagnostics=True,
                )
                print(
                    f"       -> {report.status}; "
                    f"source_max={report.max_source_rel_rms}, total_max={report.max_total_rel_rms}",
                    flush=True,
                )
                rows.append(
                    _summary_row(
                        run,
                        status=report.status,
                        message=(
                            f"audit_mode={report.audit_mode}; audited={report.audited_count}/{report.total_count}; "
                            f"max_source_rel_rms={report.max_source_rel_rms}; "
                            f"max_total_rel_rms={report.max_total_rel_rms}"
                        ),
                    )
                )
            except Exception as exc:
                failures += 1
                print(f"[AUDIT ERROR] {run.root}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                if args.traceback:
                    traceback.print_exc()
                rows.append(_summary_row(run, status="audit_error", message=f"{type(exc).__name__}: {exc}"))
                if args.fail_fast:
                    break
            continue

        processed += 1
        try:
            saved_mode = _configured_stage_mode(run.root)
        except Exception as exc:
            failures += 1
            rows.append(_summary_row(run, status="config_error", message=str(exc)))
            if args.fail_fast:
                break
            continue
        # Resolve one scientific analysis policy before either stage recovery or
        # production, independently of the stage-specific output directory.
        try:
            effective_mass_windows, mass_window_source = _resolve_shared_mass_window_policy(
                run.root, mass_window_comparison,
            )
        except Exception as exc:
            failures += 1
            print(f"[MASS WINDOW ERROR] {run.root}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            rows.append(_summary_row(run, status="mass_window_config_error", message=str(exc)))
            if args.fail_fast:
                break
            continue
        # DAPS-only already owns the canonical evaluation/production directories.
        run_canonical, run_handoff_daps = _stage_targets(saved_mode, args.stage)
        if run_handoff_daps:
            daps_cache = run.root / "evaluation" / "daps" / "evaluation_data.pt"
            handoff_root = run.root / "stage_handoffs" / "daps"
            if not daps_cache.is_file() and not (handoff_root / "manifest.json").is_file():
                if args.stage == "daps":
                    failures += 1
                    rows.append(_summary_row(run, status="daps_missing", message="Missing DAPS stage handoffs"))
                    print(f"[DAPS missing] {run.root}: no saved DAPS handoff manifest", file=sys.stderr, flush=True)
                else:
                    print(f"[DAPS skip] {run.root}: no saved DAPS handoffs", flush=True)
                    rows.append(_summary_row(run, status="daps_unavailable", message="No DAPS stage cache or handoff manifest"))
            else:
                try:
                    from utils.production_report import (
                        load_and_assess_production_evaluation_cache,
                        rebuild_production_report_from_cache,
                    )
                    context = None
                    recovered_daps = False
                    if daps_cache.is_file():
                        try:
                            context, assessment = load_and_assess_production_evaluation_cache(run.root, stage="daps")
                            if not assessment.sufficient or _daps_handoffs_newer_than_cache(run.root):
                                context = None
                        except Exception as exc:
                            print(f"[DAPS cache unreadable] {run.root}: {exc}", flush=True)
                            context = None
                    if context is None:
                        if not args.recover_evaluation:
                            status = "daps_cache_insufficient" if daps_cache.is_file() else "daps_cache_missing"
                            print(f"[DAPS skip] {run.root}: recovery disabled ({status})", flush=True)
                            rows.append(_summary_row(run, status=status, message="Recovery disabled by --no-recover-evaluation; cache missing, insufficient or stale"))
                        elif not (handoff_root / "manifest.json").is_file():
                            failures += 1
                            rows.append(_summary_row(run, status="daps_missing", message="Cannot recover: DAPS handoff manifest missing"))
                        else:
                            backup = _snapshot_evaluation_cache(daps_cache)
                            try:
                                from utils.observation_recovery import recover_observation_evaluation_from_daps_handoffs
                                recovered = recover_observation_evaluation_from_daps_handoffs(run.root)
                                context, assessment = load_and_assess_production_evaluation_cache(run.root, stage="daps")
                                if not assessment.sufficient:
                                    raise RuntimeError("Recovered DAPS cache does not satisfy production requirements")
                            except Exception:
                                _restore_evaluation_cache(daps_cache, backup)
                                raise
                            else:
                                _discard_evaluation_cache_backup(backup)
                                recovered_daps = True
                                print(f"[DAPS recovered] {recovered['recovery_cache_path']}", flush=True)
                    if context is not None:
                        extra = {"mass_window_comparison": effective_mass_windows}
                        if args.isodensity_radii_re is not None:
                            extra["isodensity_radii_re"] = args.isodensity_radii_re
                        daps_dir = run.root / "production" / "daps"
                        if (args.skip_existing and not recovered_daps
                                and _existing_production_is_current(run.root, stage="daps")
                                and mass_window_comparison is None
                                and args.isodensity_radii_re is None
                                and not args.refresh_review_notebook):
                            print(f"[DAPS existing] {daps_dir}", flush=True)
                            rows.append(_summary_row(run, status="daps_existing", production_dir=daps_dir))
                        else:
                            print(f"[DAPS analysis windows] {mass_window_source}", flush=True)
                            result_daps = rebuild_production_report_from_cache(
                                run.root, stage="daps", cache_context=context,
                                refresh_review_notebook=args.refresh_review_notebook, **extra,
                            )
                            print(f"[DAPS rebuilt] {result_daps.get('production_dir', daps_dir)}", flush=True)
                            rows.append(_summary_row(run, status="daps_recovered_rebuilt" if recovered_daps else "daps_rebuilt", production_dir=daps_dir))
                except Exception as exc:
                    failures += 1
                    print(f"[DAPS ERROR] {run.root}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                    if args.traceback:
                        traceback.print_exc()
                    rows.append(_summary_row(run, status="daps_error", message=f"{type(exc).__name__}: {exc}"))
                    if args.fail_fast:
                        break
            if not run_canonical:
                continue
        if not run_canonical:
            print(f"[stage skip] {run.root}: no requested stage for sampling_mode={saved_mode}", flush=True)
            rows.append(_summary_row(run, status="stage_not_applicable", message=f"sampling_mode={saved_mode}"))
            continue
        recovered_evaluation = False
        migrated_now = False
        legacy_production_dir = None
        saved_review_controls: dict[str, bytes] = {}

        if coherence_action == "repair":
            print(f"[{processed:04d}] full audit    {run.root}", flush=True)
            try:
                from utils.observation_recovery import (
                    audit_observation_final_state_coherence,
                    recover_observation_evaluation_from_final_artifacts,
                )

                report = audit_observation_final_state_coherence(
                    run.root,
                    audit_mode="full",
                    write_diagnostics=True,
                )
                evaluation_migrated = _evaluation_uses_coherent_rerender(run.root)
                migration_complete = _completed_coherence_migration(run.root)
                if report.status == "unverifiable_historical":
                    raise RuntimeError(
                        "Historical final measurements are incomplete, so this root cannot be certified as an "
                        "affected legacy run by --coherence-action repair. Use explicit evaluation recovery if "
                        "the cache is missing, or inspect the audit report."
                    )
                if report.status == "verified_incoherent":
                    if not evaluation_migrated:
                        print(
                            f"       -> historical final products incoherent; rerendering evaluation from "
                            f"canonical maps (source_max={report.max_source_rel_rms}, total_max={report.max_total_rel_rms})",
                            flush=True,
                        )
                        recover_observation_evaluation_from_final_artifacts(
                            run.root,
                            copy_notebook=False,
                            write_migration=True,
                        )
                        recovered_evaluation = True
                    else:
                        print(
                            "       -> evaluation already uses coherent canonical-map rerender; "
                            "historical final products remain provenance only",
                            flush=True,
                        )

                    if not migration_complete:
                        legacy_production_dir, saved_review_controls = _archive_production_for_coherence_migration(run.root)
                        _restore_production_review_controls(run.root, saved_review_controls)
                        migrated_now = True
                        from utils.final_state_coherence import write_migration_manifest
                        write_migration_manifest(
                            run.root,
                            {
                                "production_rebuilt": False,
                                "legacy_production_archive": (
                                    None if legacy_production_dir is None else str(legacy_production_dir)
                                ),
                            },
                        )
                        if legacy_production_dir is not None:
                            print(f"       -> archived production: {legacy_production_dir}", flush=True)
                    else:
                        print("       -> coherence migration already completed; no second archive", flush=True)
                else:
                    print("       -> historical final products verify coherent; no migration required", flush=True)
            except Exception as exc:
                failures += 1
                print(f"[REPAIR ERROR] {run.root}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                if args.traceback:
                    traceback.print_exc()
                rows.append(_summary_row(run, status="repair_error", message=f"{type(exc).__name__}: {exc}"))
                if args.fail_fast:
                    break
                continue

        evaluation_problem = ""
        evaluation_assessment = None
        evaluation_context = None
        if run.evaluation_path.is_file():
            try:
                from utils.production_report import load_and_assess_production_evaluation_cache
                from utils.evaluation_cache_contract import format_evaluation_cache_assessment

                evaluation_context, evaluation_assessment = load_and_assess_production_evaluation_cache(run.root)
                if not evaluation_assessment.sufficient:
                    evaluation_problem = format_evaluation_cache_assessment(evaluation_assessment)
                    print(
                        f"[CACHE insufficient] {run.root} -> {evaluation_problem}",
                        flush=True,
                    )
            except Exception as exc:
                evaluation_problem = f"cache assessment failed: {type(exc).__name__}: {exc}"
                print(
                    f"[CACHE unreadable]   {run.root} -> {evaluation_problem}",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            evaluation_problem = f"missing {run.evaluation_path.relative_to(run.root)}"

        if evaluation_problem:
            if not args.recover_evaluation:
                status = (
                    "incomplete"
                    if not run.evaluation_path.is_file()
                    else "evaluation_cache_insufficient"
                )
                print(f"[SKIP {status}] {run.root}", flush=True)
                rows.append(
                    _summary_row(run, status=status, message=evaluation_problem)
                )
                continue

            from utils.observation_recovery import inspect_observation_final_recovery
            recovery = inspect_observation_final_recovery(run.root)
            if not recovery.recoverable:
                status = (
                    "incomplete"
                    if not run.evaluation_path.is_file()
                    else "evaluation_cache_unrecoverable"
                )
                print(f"[SKIP {status}] {run.root}", flush=True)
                rows.append(
                    _summary_row(
                        run,
                        status=status,
                        message=(
                            f"{evaluation_problem}; final-artifact recovery unavailable: "
                            f"{recovery.reason}"
                        ),
                    )
                )
                continue

            cache_backup = _snapshot_evaluation_cache(run.evaluation_path)
            try:
                from utils.observation_recovery import recover_observation_evaluation_from_final_artifacts
                from utils.production_report import load_and_assess_production_evaluation_cache
                from utils.evaluation_cache_contract import format_evaluation_cache_assessment

                recovery_result = recover_observation_evaluation_from_final_artifacts(
                    run.root,
                    copy_notebook=False,
                )
                evaluation_context, recovered_assessment = load_and_assess_production_evaluation_cache(run.root)
                if not recovered_assessment.sufficient:
                    raise RuntimeError(
                        "Recovered evaluation cache still does not satisfy current production: "
                        + format_evaluation_cache_assessment(recovered_assessment)
                    )
                _discard_evaluation_cache_backup(cache_backup)
                recovered_evaluation = True
                evaluation_assessment = recovered_assessment
                print(
                    f"[RECOVER eval]    {run.root} -> {recovery_result['recovery_cache_path']}",
                    flush=True,
                )
                print(
                    "       -> current production requirements satisfied: "
                    + format_evaluation_cache_assessment(recovered_assessment),
                    flush=True,
                )
                historical_status = str(
                    (recovery_result.get("final_state_coherence") or {}).get("status", "")
                )
                if historical_status == "verified_incoherent" and not _completed_coherence_migration(run.root):
                    legacy_production_dir, saved_review_controls = _archive_production_for_coherence_migration(run.root)
                    _restore_production_review_controls(run.root, saved_review_controls)
                    migrated_now = True
                    from utils.final_state_coherence import write_migration_manifest
                    write_migration_manifest(
                        run.root,
                        {
                            "production_rebuilt": False,
                            "legacy_production_archive": (
                                None if legacy_production_dir is None else str(legacy_production_dir)
                            ),
                        },
                    )
                    if legacy_production_dir is not None:
                        print(f"       -> archived production: {legacy_production_dir}", flush=True)
            except Exception as exc:
                _restore_evaluation_cache(run.evaluation_path, cache_backup)
                failures += 1
                print(f"[RECOVERY ERROR] {run.root}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                if args.traceback:
                    traceback.print_exc()
                rows.append(_summary_row(run, status="recovery_error", message=f"{type(exc).__name__}: {exc}"))
                if args.fail_fast:
                    break
                continue
        elif evaluation_assessment is not None:
            from utils.evaluation_cache_contract import format_evaluation_cache_assessment
            print(
                "[CACHE current]      "
                f"{run.root} -> {format_evaluation_cache_assessment(evaluation_assessment)}",
                flush=True,
            )

        if args.skip_existing and not args.refresh_review_notebook and mass_window_comparison is None and args.isodensity_radii_re is None and not migrated_now and not recovered_evaluation and _existing_production_is_current(run.root):
            print(f"[SKIP existing]   {run.root}", flush=True)
            rows.append(_summary_row(run, status="existing"))
            continue

        print(f"[{processed:04d}] rebuilding  {run.root}", flush=True)
        try:
            from utils.production_report import rebuild_production_report_from_cache

            kwargs = {"mass_window_comparison": effective_mass_windows}
            if args.isodensity_radii_re is not None:
                kwargs["isodensity_radii_re"] = args.isodensity_radii_re
            print(f"[Final analysis windows] {mass_window_source}", flush=True)
            result = rebuild_production_report_from_cache(
                run.root, refresh_review_notebook=args.refresh_review_notebook, cache_context=evaluation_context, **kwargs
            )
            selected = result.get("selected")
            primary = result.get("primary_selected")
            selected_count = None if selected is None else int(sum(bool(v) for v in selected))
            primary_count = None if primary is None else int(sum(bool(v) for v in primary))
            production_dir = Path(result.get("production_dir", run.root / "production"))
            print(f"       -> {production_dir}", flush=True)
            review_notebook = Path(result.get("review_notebook", production_dir / "review.ipynb"))
            subhalo_notebook = Path(result.get("subhalo_screen_notebook", production_dir / "subhalo_screen.ipynb"))
            print(f"          review notebook: {review_notebook}", flush=True)
            print(f"          subhalo screen:  {subhalo_notebook}", flush=True)
            manifest_before_update = _coherence_migration_manifest(run.root)
            if bool(manifest_before_update.get("evaluation_rebuilt", False)) and not bool(
                manifest_before_update.get("production_rebuilt", False)
            ):
                from utils.final_state_coherence import write_migration_manifest
                write_migration_manifest(
                    run.root,
                    {
                        "production_rebuilt": True,
                        "production_dir": str(production_dir),
                        "legacy_production_archive": (
                            manifest_before_update.get("legacy_production_archive")
                            if legacy_production_dir is None
                            else str(legacy_production_dir)
                        ),
                    },
                )
            if migrated_now:
                status = "migrated_rebuilt"
            elif recovered_evaluation:
                status = "recovered_rebuilt"
            else:
                status = "rebuilt"
            message = ""
            if legacy_production_dir is not None:
                message = f"legacy_production={legacy_production_dir}"
            rows.append(
                _summary_row(
                    run,
                    status=status,
                    production_dir=production_dir,
                    selected_count=selected_count,
                    primary_count=primary_count,
                    message=message,
                )
            )
        except Exception as exc:
            failures += 1
            print(f"[ERROR] {run.root}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            if args.traceback:
                traceback.print_exc()
            rows.append(_summary_row(run, status="error", message=f"{type(exc).__name__}: {exc}"))
            if args.fail_fast:
                break

    summary_disabled = args.summary is not None and str(args.summary) == "-"
    if not summary_disabled:
        summary_path = args.summary or (search_root / "production_rebuild_summary.tsv")
        _write_summary(summary_path, rows)
        print(f"Summary: {Path(summary_path).expanduser().resolve()}", flush=True)

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print("Status counts: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
