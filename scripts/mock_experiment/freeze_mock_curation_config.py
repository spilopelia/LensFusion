#!/usr/bin/env python3
"""Freeze reviewed mock curation into one resolved workflow config snapshot."""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys
import uuid

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.mock_curation import freeze_mock_curation_config  # noqa: E402
from utils.mock_observation_curation import freeze_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolved-config", type=Path, required=True)
    args = parser.parse_args()
    path = args.resolved_config.expanduser().resolve()
    cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    frozen = freeze_config(freeze_mock_curation_config(cfg, repo_root=REPO_ROOT), repo_root=REPO_ROOT)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.curation.tmp"
    try:
        OmegaConf.save(OmegaConf.create(frozen), tmp, resolve=True)
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
