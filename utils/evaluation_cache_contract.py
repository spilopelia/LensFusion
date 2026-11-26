"""Capability contract for observation evaluation caches consumed by production.

The contract separates *what an evaluation cache can provide* from the production
features that consume those products.  Rebuild orchestration can therefore decide
whether a historical cache is sufficient without knowing feature-specific tensor
names, and can regenerate the whole current cache from canonical final states when
required capabilities are missing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, FrozenSet, Mapping, Optional

import math


EVALUATION_CACHE_CONTRACT_SCHEMA_VERSION = 1

CAP_OBSERVATION_ENSEMBLE_CORE = "observation_ensemble_core"
CAP_SOURCE_ONLY_POST_PSF = "source_only_post_psf"
CAP_SOURCE_ONLY_PRE_PSF = "source_only_pre_psf"
CAP_MEASUREMENT_GEOMETRY = "measurement_geometry"
CAP_PRODUCTION_ARC_MASK = "production_arc_mask"
CAP_PRODUCTION_ROWS = "production_rows"
CAP_PRODUCTION_CONFIG = "production_config"
CAP_OBSERVATION_META = "observation_meta"
CAP_COMPONENT_OWNERSHIP = "component_ownership"
CAP_FINAL_STATE_COHERENCE = "final_state_coherence"


@dataclass(frozen=True)
class EvaluationCacheAssessment:
    """Functional sufficiency of one evaluation cache for one production config."""

    sufficient: bool
    required_capabilities: FrozenSet[str]
    available_capabilities: FrozenSet[str]
    missing_capabilities: FrozenSet[str]
    declared_capabilities: FrozenSet[str]
    contract_present: bool
    contract_schema_version: Optional[int]
    contract_consistent: bool

    @property
    def status(self) -> str:
        return "current" if self.sufficient else "insufficient"


def _plain(value: Any) -> Any:
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    return value


def _mapping(value: Any) -> Mapping[str, Any]:
    value = _plain(value)
    return value if isinstance(value, Mapping) else {}


def _has_value(cache: Mapping[str, Any], key: str) -> bool:
    return key in cache and cache.get(key) is not None


def _positive_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value)) and float(value) > 0.0
    except (TypeError, ValueError):
        return False


def _finite_pair(value: Any) -> bool:
    try:
        if len(value) != 2:
            return False
        return all(math.isfinite(float(item)) for item in value)
    except (TypeError, ValueError):
        return False


def _positive_shape_pair(value: Any) -> bool:
    try:
        if len(value) != 2:
            return False
        return all(int(item) > 0 for item in value)
    except (TypeError, ValueError):
        return False


def infer_evaluation_capabilities(cache: Mapping[str, Any]) -> FrozenSet[str]:
    """Infer cache capabilities from canonical persisted fields.

    This is the compatibility bridge for historical caches that predate explicit
    capability metadata.  New caches write the same inferred set into their
    contract, but functional checks continue to verify the actual payload so a
    stale/corrupt declaration cannot make a missing product appear available.
    """
    if not isinstance(cache, Mapping):
        return frozenset()

    capabilities: set[str] = set()
    pixel_scales = _mapping(cache.get("pixel_scales"))
    if (
        all(_has_value(cache, key) for key in (
            "y_n",
            "full_y_samples",
            "full_source_samples",
            "full_convergence_samples",
        ))
        and all(_positive_finite(pixel_scales.get(key)) for key in ("source", "convergence", "lens_light"))
    ):
        capabilities.add(CAP_OBSERVATION_ENSEMBLE_CORE)

    if _has_value(cache, "full_y_source_only_samples"):
        capabilities.add(CAP_SOURCE_ONLY_POST_PSF)
    if _has_value(cache, "full_y_source_only_pre_psf_samples"):
        capabilities.add(CAP_SOURCE_ONLY_PRE_PSF)

    fovs = _mapping(cache.get("fovs"))
    center = cache.get("measurement_center_yx")
    shape = cache.get("measurement_shape_hw")
    center_ok = _finite_pair(center)
    shape_ok = _positive_shape_pair(shape)
    if center_ok and shape_ok and _positive_finite(fovs.get("measurement")):
        capabilities.add(CAP_MEASUREMENT_GEOMETRY)

    if _has_value(cache, "production_arc_mask"):
        capabilities.add(CAP_PRODUCTION_ARC_MASK)
    if _has_value(cache, "production_candidate_rows") and _has_value(cache, "production_source_geometry_rows"):
        capabilities.add(CAP_PRODUCTION_ROWS)
    if _has_value(cache, "production_config"):
        capabilities.add(CAP_PRODUCTION_CONFIG)
    if _has_value(cache, "observation_meta"):
        capabilities.add(CAP_OBSERVATION_META)
    if _has_value(cache, "component_ownership"):
        capabilities.add(CAP_COMPONENT_OWNERSHIP)

    coherence = _mapping(cache.get("final_state_coherence"))
    if bool(coherence.get("evaluation_state_coherent", False)):
        capabilities.add(CAP_FINAL_STATE_COHERENCE)

    return frozenset(capabilities)


def build_evaluation_cache_contract(cache: Mapping[str, Any]) -> dict[str, Any]:
    """Return explicit metadata describing the capabilities actually persisted."""
    return {
        "schema_version": int(EVALUATION_CACHE_CONTRACT_SCHEMA_VERSION),
        "capabilities": sorted(infer_evaluation_capabilities(cache)),
        "semantics": "field_verified_capabilities_v1",
    }


def declared_evaluation_capabilities(cache: Mapping[str, Any]) -> tuple[FrozenSet[str], bool, Optional[int]]:
    contract = _mapping(cache.get("evaluation_cache_contract"))
    if not contract:
        return frozenset(), False, None
    raw = contract.get("capabilities", [])
    if isinstance(raw, (list, tuple, set, frozenset)):
        declared = frozenset(str(value) for value in raw)
    else:
        declared = frozenset()
    try:
        schema = int(contract.get("schema_version"))
    except (TypeError, ValueError):
        schema = None
    return declared, True, schema


def assess_evaluation_cache(
    cache: Mapping[str, Any],
    required_capabilities: Any,
) -> EvaluationCacheAssessment:
    """Assess functional cache sufficiency for a caller-owned requirement set."""
    available = infer_evaluation_capabilities(cache)
    required = frozenset(str(value) for value in required_capabilities)
    missing = frozenset(required.difference(available))
    declared, contract_present, schema = declared_evaluation_capabilities(cache)
    contract_consistent = (
        (not contract_present)
        or (
            declared == available
            and schema == int(EVALUATION_CACHE_CONTRACT_SCHEMA_VERSION)
        )
    )
    return EvaluationCacheAssessment(
        sufficient=(not missing and contract_consistent),
        required_capabilities=required,
        available_capabilities=available,
        missing_capabilities=missing,
        declared_capabilities=declared,
        contract_present=contract_present,
        contract_schema_version=schema,
        contract_consistent=contract_consistent,
    )

def format_evaluation_cache_assessment(assessment: EvaluationCacheAssessment) -> str:
    required = ", ".join(sorted(assessment.required_capabilities)) or "none"
    available = ", ".join(sorted(assessment.available_capabilities)) or "none"
    missing = ", ".join(sorted(assessment.missing_capabilities)) or "none"
    contract = (
        f"schema={assessment.contract_schema_version}, consistent={assessment.contract_consistent}"
        if assessment.contract_present
        else "legacy/inferred"
    )
    return (
        f"status={assessment.status}; required=[{required}]; available=[{available}]; "
        f"missing=[{missing}]; contract={contract}"
    )
