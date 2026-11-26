#!/usr/bin/env python3
"""
post_eval_parent.py

Discover all "run roots" under a parent directory and run post_eval_global.py
for each run root.

A "run root" is detected if either:
  (A) it contains bundle_*.pth directly, OR
  (B) it contains a subdir named bundle/ or bundles/ that contains bundle_*.pth

Extra pruning:
  Only descend into subtrees that match either of these layouts (relative to --parent):
    1) <sampler_mode>/sweep/...
    2) <sampler_mode>/<mode>/sweep/...
  i.e., if a branch cannot possibly be under ".../sweep/...", we stop walking it early.

Also supports skipping heavy subfolders via --skip_dirname (repeatable).

By default, outputs are written into each run root (same behavior as post_eval_global.py).
A per-run log is written to <run_root>/post_eval_multi.log
A summary CSV is written to <parent>/post_eval_multi_summary.csv
"""

import argparse
import csv
import json
import os
import sys
import time
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Optional


def _has_bundle_files(d: Path):
    return any(d.glob("bundle_*.pth"))


DEFAULT_SKIP_DIR_NAMES = {"final", "gt", "samples"}


def discover_run_roots(
    parent: Path,
    *,
    bundle_dirnames=("bundle", "bundles"),
    max_depth=None,
    skip_dirnames=(),
    coverage="complete",
):
    parent = parent.resolve()
    run_roots: set[Path] = set()

    parent_parts = parent.parts
    parent_in_sweep_subtree = ("sweep" in parent_parts)  # <-- ADD THIS

    skip_dirnames = set(skip_dirnames)
    bundle_dirnames = tuple(bundle_dirnames)

    for dirpath, dirnames, filenames in os.walk(parent, topdown=True):
        cur = Path(dirpath)

        # prune heavy dirs (unchanged)
        if skip_dirnames:
            dirnames[:] = [
                d for d in dirnames
                if (d not in skip_dirnames) or (d in bundle_dirnames) or (d == "sweep")
            ]

        if coverage == "available":
            # Physical campaign plans own partial aggregation. Never treat their
            # child chunks as independent roots or select materialization plans.
            if "chunk_plan.json" in filenames:
                plan = json.loads((cur / "chunk_plan.json").read_text())
                if (plan.get("execution_kind") == "ordinary_mock_sample_chunks"
                        and plan.get("run_output_mode") == "bundle_only"):
                    run_roots.add(cur)
                dirnames[:] = []
            if max_depth is not None and len(cur.parts)-len(parent_parts) >= max_depth:
                dirnames[:] = []
            continue

        # depth prune (unchanged)
        if max_depth is not None:
            rel_parts = cur.parts[len(parent_parts):]
            if len(rel_parts) > max_depth:
                dirnames[:] = []
                continue

        rel_parts = cur.parts[len(parent_parts):]

        # ----------------------------
        # Layout-based pruning (FIXED):
        # Only apply if we have NOT already entered a ".../sweep/..." subtree.
        # ----------------------------
        in_sweep_subtree = parent_in_sweep_subtree or ("sweep" in rel_parts)
        if not in_sweep_subtree:
            # At <sampler_mode> (depth=1): if it has "sweep", ONLY go into it.
            if len(rel_parts) == 1:
                if "sweep" in dirnames:
                    dirnames[:] = ["sweep"]

            # At <sampler_mode>/<mode> (depth=2): prune to child "sweep".
            # NOTE: only valid if we are not already in layout (A) where rel_parts[1] can be anything under sweep.
            if len(rel_parts) == 2 and rel_parts[1] != "sweep":
                if "sweep" in dirnames:
                    dirnames[:] = ["sweep"]
                else:
                    dirnames[:] = []

            # Deeper: for (B) layout, the 3rd component must be "sweep"
            if len(rel_parts) >= 3 and rel_parts[1] != "sweep" and rel_parts[2] != "sweep":
                dirnames[:] = []
                continue

        # bundle dir detection (unchanged)
        if cur.name in bundle_dirnames:
            if _has_bundle_files(cur):
                run_roots.add(cur.parent)
            dirnames[:] = []
            continue

        # config boundary detection (unchanged)
        if ("config.yaml" in filenames) or ("config.yml" in filenames):
            has_direct = any(fn.startswith("bundle_") and fn.endswith(".pth") for fn in filenames)

            has_child_bundle = False
            for bd in bundle_dirnames:
                bd_path = cur / bd
                if bd_path.is_dir() and _has_bundle_files(bd_path):
                    has_child_bundle = True
                    break

            if has_direct or has_child_bundle:
                run_roots.add(cur)

            dirnames[:] = []
            continue

        # Case A: bundle_*.pth directly (unchanged)
        if any(fn.startswith("bundle_") and fn.endswith(".pth") for fn in filenames):
            run_roots.add(cur)

    return sorted(run_roots, key=lambda p: str(p))


def should_skip_run(run_root: Path, *, resume: bool, coverage: str = "complete"):
    if coverage == "available":
        return False  # A later invocation must inventory newly completed chunks.
    if not resume:
        return False
    markers = [
        run_root / "metrics.json",
        run_root / "eval.md",
        run_root / "metrics_table.txt",
    ]
    return any(m.exists() for m in markers)


def build_cmd(
    *,
    python_exe: str,
    eval_script: Path,
    run_root: Path,
    device: str,
    n_panel: int,
    rank_jitter: int,
    measurement: str,
    chunk: int,
    pattern: Optional[str],
    sample_indices_txt: Optional[str],
    # NEW: forwarded to child
    global_filter_mode: str,
    hlr_filter_mode: str,
    discard_gt_hlr_below_arcsec: float,
    coverage: str = "complete",
):
    cmd = [
        python_exe,
        str(eval_script),
        "--root",
        str(run_root),
        "--device",
        device,
        "--n_panel",
        str(n_panel),
        "--rank_jitter",
        str(rank_jitter),
        "--measurement",
        measurement,
        "--chunk",
        str(chunk),
        "--global_filter_mode",
        str(global_filter_mode),
        "--hlr_filter_mode",
        str(hlr_filter_mode),
        "--discard_gt_hlr_below_arcsec",
        str(float(discard_gt_hlr_below_arcsec)),
    ]

    if pattern:
        cmd += ["--pattern", pattern]
    if coverage != "complete":
        cmd += ["--coverage", coverage]

    if sample_indices_txt:
        p = Path(sample_indices_txt)
        if not p.is_absolute():
            p = run_root / p
        cmd += ["--sample_indices_txt", str(p)]

    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", type=str, required=True, help="Parent directory to search under")
    ap.add_argument(
        "--eval_script",
        type=str,
        default="post_eval.py",
        help="Path to post_eval.py (default: ./post_eval.py)",
    )
    ap.add_argument("--python_exe", type=str, default=sys.executable, help="Python executable to use")

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--n_panel", type=int, default=10)
    ap.add_argument("--rank_jitter", type=int, default=0)
    ap.add_argument("--measurement", type=str, default="gt", choices=["gt", "noisy"])
    ap.add_argument("--chunk", type=int, default=125)
    ap.add_argument("--pattern", type=str, default=None, help="Optional bundle glob/pattern forwarded to eval script")
    ap.add_argument("--coverage", choices=("complete", "available"), default="complete")

    ap.add_argument("--resume", action="store_true", help="Skip runs that already have outputs")
    ap.add_argument("--fail_fast", action="store_true", help="Stop at first failure")
    ap.add_argument("--dry_run", action="store_true", help="Only print discovered runs + commands")
    ap.add_argument("--max_depth", type=int, default=None, help="Limit search depth under parent")

    ap.add_argument(
        "--skip_dirname",
        action="append",
        default=list(DEFAULT_SKIP_DIR_NAMES),
        help="Repeatable. Skip/prune these subfolders during discovery (heavy dirs).",
    )

    ap.add_argument(
        "--must_contain",
        action="append",
        default=[],
        help="Only keep run roots whose path contains this substring (repeatable)",
    )
    ap.add_argument(
        "--exclude_contain",
        action="append",
        default=[],
        help="Drop run roots whose path contains this substring (repeatable)",
    )

    ap.add_argument(
        "--sample_indices_txt",
        type=str,
        default=None,
        help="Forwarded to post_eval_global.py; if relative, treated as <run_root>/<file>",
    )

    # ----------------------------
    # NEW: forwarded to child (mirror child's defaults/choices)
    # ----------------------------
    ap.add_argument(
        "--global_filter_mode",
        type=str,
        default="er",
        choices=["none", "er", "hlr", "er+hlr"],
        help="Forwarded to post_eval.py",
    )
    ap.add_argument(
        "--hlr_filter_mode",
        type=str,
        default="all",
        choices=["all", "er_only", "multigal", "hlr+multigal", "none", "er+hlr"],
        help="Forwarded to post_eval.py",
    )
    ap.add_argument("--discard_gt_hlr_below_arcsec", type=float, default=0.15)

    args = ap.parse_args()

    parent = Path(args.parent).resolve()
    eval_script = Path(args.eval_script).resolve()

    if not parent.exists():
        raise FileNotFoundError(f"--parent does not exist: {parent}")
    if not eval_script.exists():
        raise FileNotFoundError(f"--eval_script does not exist: {eval_script}")

    run_roots = discover_run_roots(
        parent,
        coverage=args.coverage,
        max_depth=args.max_depth,
        skip_dirnames=args.skip_dirname,
    )

    if args.must_contain:
        run_roots = [r for r in run_roots if all(s in str(r) for s in args.must_contain)]
    if args.exclude_contain:
        run_roots = [r for r in run_roots if all(s not in str(r) for s in args.exclude_contain)]

    summary_path = parent / "post_eval_multi_summary.csv"

    print(f"[discover] parent={parent}", flush=True)
    print(f"[discover] found {len(run_roots)} run roots", flush=True)

    rows = []
    for i, rr in enumerate(run_roots):
        if should_skip_run(rr, resume=args.resume, coverage=args.coverage):
            rows.append(
                {
                    "run_root": str(rr),
                    "status": "SKIP",
                    "returncode": "",
                    "seconds": "",
                    "started_at": "",
                    "ended_at": "",
                    "log_path": str(rr / "post_eval_multi.log"),
                    "cmd": "",
                }
            )
            continue

        cmd = build_cmd(
            coverage=args.coverage,
            python_exe=args.python_exe,
            eval_script=eval_script,
            run_root=rr,
            device=args.device,
            n_panel=args.n_panel,
            rank_jitter=args.rank_jitter,
            measurement=args.measurement,
            chunk=args.chunk,
            pattern=args.pattern,
            sample_indices_txt=args.sample_indices_txt,
            # Forwarded analysis semantics.
            global_filter_mode=args.global_filter_mode,
            hlr_filter_mode=args.hlr_filter_mode,
            discard_gt_hlr_below_arcsec=args.discard_gt_hlr_below_arcsec,
        )

        print(f"\n[run {i+1}/{len(run_roots)}] {rr}", flush=True)
        print("  cmd:", " ".join(cmd), flush=True)

        if args.dry_run:
            rows.append(
                {
                    "run_root": str(rr),
                    "status": "DRY_RUN",
                    "returncode": "",
                    "seconds": "",
                    "started_at": "",
                    "ended_at": "",
                    "log_path": str(rr / "post_eval_multi.log"),
                    "cmd": " ".join(cmd),
                }
            )
            continue

        log_path = rr / "post_eval_multi.log"
        started_at = datetime.now().isoformat(timespec="seconds")
        t0 = time.time()

        try:
            rr.mkdir(parents=True, exist_ok=True)
            with open(log_path, "w") as lf:
                proc = subprocess.run(
                    cmd,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    cwd=str(rr),
                    env=os.environ.copy(),
                )
            rc = proc.returncode
            ok = (rc == 0)
        except Exception as e:
            rc = -1
            ok = False
            with open(log_path, "a") as lf:
                lf.write("\n\n[wrapper exception]\n")
                lf.write(repr(e) + "\n")

        t1 = time.time()
        ended_at = datetime.now().isoformat(timespec="seconds")

        rows.append(
            {
                "run_root": str(rr),
                "status": "OK" if ok else "FAIL",
                "returncode": str(rc),
                "seconds": f"{(t1 - t0):.2f}",
                "started_at": started_at,
                "ended_at": ended_at,
                "log_path": str(log_path),
                "cmd": " ".join(cmd),
            }
        )

        if not ok:
            print(f"  [FAIL] returncode={rc} (see {log_path})", flush=True)
            if args.fail_fast:
                break
        else:
            print(f"  [OK] (log: {log_path})", flush=True)

        with open(summary_path, "w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["run_root", "status", "returncode", "seconds", "started_at", "ended_at", "log_path", "cmd"],
            )
            w.writeheader()
            w.writerows(rows)

    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["run_root", "status", "returncode", "seconds", "started_at", "ended_at", "log_path", "cmd"],
        )
        w.writeheader()
        w.writerows(rows)

    print(f"\n[done] summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
