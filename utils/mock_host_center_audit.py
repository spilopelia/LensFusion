"""Identity contract for the ordinary-mock multi-domain precompute audit.

The maintained script name still mentions host centres because it remains a
supported diagnostic utility, but the certificate covers independent mass,
light, regularizer-MGE, amplitude-MGE, and cross-domain review state.
"""
from __future__ import annotations

from typing import Any, Mapping

from utils.mge_precompute import stable_json_sha256

AUDIT_SCHEMA_VERSION = 7
AUDIT_ALGORITHM = "post-mge-independent-observation-centre-audit-v7"
DEFAULT_ALIGNMENT_THRESHOLD_PIXELS = 4.0
OBSERVATION_LIGHT_REVIEW_THRESHOLD_PIXELS = 8.0


def audit_identity_sha256(
    *,
    materialization_sha256: str,
    mge_sha256: str,
    threshold: float,
) -> str:
    """Hash the complete maintained automatic-audit contract."""
    return stable_json_sha256(
        {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "algorithm": AUDIT_ALGORITHM,
            "materialization_contract_sha256": str(materialization_sha256),
            "mge_index_sha256": str(mge_sha256),
            "alignment_threshold_pixels": float(threshold),
            "observation_light_review_threshold_pixels": OBSERVATION_LIGHT_REVIEW_THRESHOLD_PIXELS,
            "mass_light_offset_policy": "review_candidate_not_automatic_failure",
            "review_resolution_policy": "component_specific_curation_v2",
        }
    )


def expected_audit_identity_sha256(
    payload: Mapping[str, Any],
    *,
    materialization_sha256: str,
    mge_sha256: str,
    threshold: float = DEFAULT_ALIGNMENT_THRESHOLD_PIXELS,
) -> str:
    # Requiring the current payload here prevents callers from validating a
    # certificate without first resolving the current materialized campaign.
    if not isinstance(payload, Mapping):
        raise TypeError("materialized payload must be a mapping")
    return audit_identity_sha256(
        materialization_sha256=materialization_sha256,
        mge_sha256=mge_sha256,
        threshold=float(threshold),
    )
