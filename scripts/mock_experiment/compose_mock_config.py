#!/usr/bin/env python3
"""Compose the ordinary repository Hydra config without running inference."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.overrides and args.overrides[0] == "--":
        args.overrides = args.overrides[1:]
    return args


def main() -> int:
    args = _parse_args()
    with initialize_config_dir(config_dir=str((REPO_ROOT / "configs").resolve()), version_base="1.3"):
        cfg = compose(config_name="default", overrides=[str(v) for v in args.overrides])
    OmegaConf.resolve(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, args.output, resolve=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
