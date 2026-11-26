"""Narrow one-time ownership repairs for manifest-era post-eval transitions.

Unlike ``post_eval_legacy_migration``, which is frozen to the final pre-manifest
layout, this module owns explicitly bounded repairs for artifacts that escaped
early manifest ownership.  Every repair must enumerate exact generated filename
patterns and must never infer ownership from a directory alone.
"""

from __future__ import annotations

from pathlib import Path

from utils.post_eval_artifacts import PostEvalArtifactSnapshot, _infer_scope
from utils.post_eval_legacy_migration import _kind

# One-time repair for a manifest-transition ownership gap.  Some campaigns
# acquired a post-eval manifest after these already-retired radial-kappa/HLR
# products existed, so the first manifest never claimed them and later runs
# correctly preserved them as unknown.  Keep this allow-list deliberately
# narrow: only historical generated names containing the maintained
# kappa-curve-distance + HLR/R50 tokens are eligible.  Arbitrary files in
# supplementary/radial remain untouched.
_MANIFEST_TRANSITION_RADIAL_GLOBS = (
    "supplementary/radial/png/*kappa_curve_distance*hlr*.png",
    "supplementary/radial/pdf/*kappa_curve_distance*hlr*.pdf",
    "supplementary/radial/png/*kappa_curve_distance*r50*.png",
    "supplementary/radial/pdf/*kappa_curve_distance*r50*.pdf",
    "supplementary/radial/*kappa_curve_distance*hlr*.png",
    "supplementary/radial/*kappa_curve_distance*r50*.png",
)


def discover_manifest_transition_radial_gap(root: Path) -> PostEvalArtifactSnapshot:
    """Discover only the known retired radial products missed by early manifests."""
    root = Path(root).resolve()
    artifacts: dict[str, str] = {}
    scopes: set[str] = set()
    for pattern in _MANIFEST_TRANSITION_RADIAL_GLOBS:
        for path in root.glob(pattern):
            if not path.is_file():
                continue
            relative = path.resolve().relative_to(root)
            key = relative.as_posix()
            artifacts[key] = _kind(relative)
            scope = _infer_scope(relative)
            if scope is not None:
                scopes.add(scope.as_posix())
    return PostEvalArtifactSnapshot(
        artifacts=artifacts,
        scopes=frozenset(scopes),
        source="manifest_transition_radial_gap",
        generation_id=None,
    )
