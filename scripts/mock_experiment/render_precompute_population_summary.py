#!/usr/bin/env python3
"""Rebuild population plots from existing materialization, including partial runs."""
from pathlib import Path
import argparse
import sys
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from utils.mock_campaign import resolve_mock_campaign
from utils.mock_population_summary import render_population_summary
from utils.mock_amplitude_review import review_precompute_amplitudes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolved-config", required=True, type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--with-fitted-support", action="store_true", help="Add overlays from complete indexed MGE sidecars")
    parser.add_argument("--with-amplitude-review", action="store_true", help="Add saved GT/MGE amplitude errors for a complete cohort")
    args = parser.parse_args()
    if args.with_amplitude_review and args.allow_incomplete:
        parser.error("amplitude review requires complete coverage; omit --allow-incomplete")
    cfg = OmegaConf.to_container(OmegaConf.load(args.resolved_config), resolve=True)
    campaign = resolve_mock_campaign(cfg, repo_root=REPO_ROOT)
    result = render_population_summary(campaign.materialized_root,
        campaign.generation_root / "population_summary",
        expected_samples=campaign.total_images, allow_incomplete=args.allow_incomplete,
        mge_cache_root=campaign.mge_cache_root if args.with_fitted_support else None)
    print(f"Population summary: {result['systems']}/{result['expected_systems']} ({result['coverage']})")
    if args.with_amplitude_review:
        review_precompute_amplitudes(campaign.generation_root,
            campaign.generation_root / "population_summary/amplitude_review",
            expected_samples=campaign.total_images, require_ready=False)


if __name__ == "__main__":
    main()
