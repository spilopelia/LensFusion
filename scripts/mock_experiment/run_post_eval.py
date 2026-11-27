#!/usr/bin/env python3
"""Resolve the current generic mock inference root and run aggregate post-eval."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _saved_sampling_mode(inference_root: Path) -> str | None:
    """Read sampling mode from published bundle metadata, without loading tensors."""
    from utils.inference_bundle import planned_inference_bundles
    import json
    modes = set()
    for bundle_path, _unit in planned_inference_bundles(inference_root):
        sidecar = bundle_path.with_name(bundle_path.stem + "_meta.json")
        if not (bundle_path.is_file() and sidecar.is_file()):
            continue
        meta = json.loads(sidecar.read_text()).get("meta", {})
        mode = str(meta.get("sampling_mode", "")).strip().upper()
        if mode:
            modes.add(mode)
    if len(modes) > 1:
        raise ValueError(f"Mixed sampling modes in published inference bundles: {sorted(modes)}")
    return next(iter(modes)) if modes else None


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--resolved-config", type=Path)
    source.add_argument("--inference-root", type=Path,
                        help="Evaluate an exact saved campaign without composing current inference identity")
    parser.add_argument("--chunk", type=int, default=100)
    parser.add_argument("--coverage", choices=("complete", "available"), default="complete")
    parser.add_argument("--stage", choices=("final", "daps", "both"), default=None)
    parser.add_argument("--output-root", type=Path)
    refresh = parser.add_mutually_exclusive_group()
    refresh.add_argument("--plots-only", action="store_true",
                         help="Render saved analytical scalars and radial profiles into a separate output root")
    refresh.add_argument("--publication-qc-only", action="store_true")
    parser.add_argument("--publication-qc-config", type=Path)
    parser.add_argument("--report-prefix", help="Saved report prefix; inferred when unambiguous")
    args, extra = parser.parse_known_args()
    # Full post-evaluation runs both endpoints; scoped refreshes and explicit
    # output directories retain their original final-stage behavior.
    if args.stage is None:
        args.stage = "final" if (args.plots_only or args.publication_qc_only or args.output_root is not None) else "both"
    if args.stage == "both" and not args.plots_only and (args.publication_qc_only or args.output_root is not None):
        parser.error("--stage both cannot be combined with publication QC refresh or a full-evaluation --output-root")
    if args.plots_only and args.coverage != "complete":
        parser.error("For a provisional saved report, use replot_saved_mock_metrics.py --input-root with its snapshot directory")
    if args.plots_only and (extra or args.publication_qc_config):
        parser.error("--plots-only reads saved policy; measurement/QC overrides are not accepted")
    if not args.plots_only and args.report_prefix:
        parser.error("--report-prefix is only used with --plots-only")
    if args.inference_root is not None:
        inference_root = args.inference_root.expanduser().resolve()
    else:
        from omegaconf import OmegaConf
        from utils.mock_campaign import resolve_mock_campaign, validate_ready
        cfg = OmegaConf.to_container(OmegaConf.load(args.resolved_config), resolve=True)
        campaign = resolve_mock_campaign(cfg, repo_root=REPO_ROOT)
        validate_ready(campaign)
        inference_root = campaign.inference_root
    plan = inference_root / "chunk_plan.json"
    if not plan.is_file():
        raise FileNotFoundError(
            f"inference campaign is missing {plan}; for a completed run, pass "
            "--inference-root with its existing directory (not the JSON file)"
        )
    if args.plots_only:
        if args.output_root is None:
            parser.error("--plots-only requires a separate --output-root")
        destination = args.output_root.expanduser().resolve()
        if (destination == inference_root or inference_root in destination.parents
                or destination in inference_root.parents):
            parser.error("--plots-only requires an output outside the inference tree")
        mode = _saved_sampling_mode(inference_root) if args.stage != "final" else None
        stages = ("final", "daps") if args.stage == "both" else (args.stage,)
        if mode == "DAPS":
            # DAPS-only canonical reports live at the final report location.
            stages = ("final",)
        elif mode in {"PNPDM", "DPS"} and args.stage == "both":
            stages = ("final",)
        elif mode in {"PNPDM", "DPS"} and args.stage == "daps":
            parser.error("This campaign has no DAPS-stage report")
        commands = []
        for stage in stages:
            saved = inference_root if stage == "final" else inference_root/"post_eval"/"daps"
            prefix = args.report_prefix
            if prefix is None:
                candidates = [p for p in ('mock5000', 'mock_population', 'mock_batch')
                              if (saved/'report'/f'{p}_summary.json').is_file()]
                if len(candidates) != 1:
                    parser.error(f"Cannot infer one saved {stage} report; supply --report-prefix")
                prefix = candidates[0]
            if args.stage != "final" and not (saved/'report'/f'{prefix}_summary.json').is_file():
                parser.error(f"Missing saved {stage} report: {saved}")
            target = destination/stage if args.stage == "both" else destination
            # Resolve existing symlinks before forwarding to the renderer.
            target = target.resolve()
            if (target == inference_root or inference_root in target.parents
                    or target in inference_root.parents):
                parser.error("Saved report output must not alias the inference tree")
            commands.append([sys.executable, "scripts/post_eval/replot_saved_mock_metrics.py",
                             "--input-root", str(saved), "--output-root", str(target),
                             "--report-prefix", prefix])
        targets = [Path(command[command.index("--output-root")+1]) for command in commands]
        if len(targets) == 2 and (targets[0] == targets[1] or targets[0] in targets[1].parents
                                  or targets[1] in targets[0].parents):
            parser.error("Final and DAPS replot outputs must be disjoint")
        for command in commands:
            print("[mock-post-eval] PLOTS " + " ".join(command), flush=True)
            subprocess.run(command, cwd=REPO_ROOT, check=True)
        return 0
    if args.publication_qc_only:
        extra.append("--publication-qc-only")
    if args.publication_qc_config:
        extra.extend(["--publication-qc-config", str(args.publication_qc_config)])
    mode = _saved_sampling_mode(inference_root)
    stages = ("final", "daps") if args.stage == "both" else (args.stage,)
    if mode == "DAPS":
        # A DAPS-only run's canonical bundle already IS the DAPS endpoint.
        stages = ("final",)  # Existing canonical report path; no duplicate DAPS pass.
        print("[mock-post-eval] DAPS-only canonical endpoint: evaluating once", flush=True)
    elif mode in {"PNPDM", "DPS"} and args.stage == "both":
        stages = ("final",)
    for stage in stages:
        command = [
            sys.executable,
            "post_eval.py",
            "--root",
            str(inference_root),
            "--device",
            "cpu",
            "--chunk",
            str(args.chunk),
            "--coverage",
            args.coverage,
            "--stage",
            stage,
            *([] if args.output_root is None else ["--output-root", str(args.output_root)]),
            *extra,
        ]
        print("[mock-post-eval] RUN " + " ".join(command), flush=True)
        subprocess.run(command, cwd=REPO_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
