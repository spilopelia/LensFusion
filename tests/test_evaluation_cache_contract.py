from __future__ import annotations

import torch

from utils.evaluation_cache_contract import (
    CAP_MEASUREMENT_GEOMETRY,
    CAP_OBSERVATION_ENSEMBLE_CORE,
    CAP_PRODUCTION_ARC_MASK,
    CAP_SOURCE_ONLY_POST_PSF,
    CAP_SOURCE_ONLY_PRE_PSF,
    EVALUATION_CACHE_CONTRACT_SCHEMA_VERSION,
    assess_evaluation_cache,
    build_evaluation_cache_contract,
    infer_evaluation_capabilities,
)
from utils.production_report import required_production_evaluation_capabilities


def _cache(*, include_pre_psf: bool = False, include_arc_mask: bool = False):
    tensor = torch.ones((2, 1, 1, 4, 4), dtype=torch.float32)
    cache = {
        "y_n": torch.ones((1, 1, 4, 4), dtype=torch.float32),
        "full_y_samples": tensor.clone(),
        "full_y_source_only_samples": tensor.clone(),
        "full_source_samples": tensor.clone(),
        "full_convergence_samples": tensor.clone(),
        "pixel_scales": {"source": 0.1, "convergence": 0.2, "lens_light": 0.2},
        "fovs": {"source": 1.0, "convergence": 4.0, "lens_light": 4.0, "measurement": 4.0},
        "measurement_center_yx": (1.5, 1.5),
        "measurement_shape_hw": (4, 4),
    }
    if include_pre_psf:
        cache["full_y_source_only_pre_psf_samples"] = tensor.clone()
    if include_arc_mask:
        cache["production_arc_mask"] = torch.ones((1, 1, 4, 4), dtype=torch.bool)
    return cache


def test_historical_cache_capabilities_are_inferred_without_contract_metadata():
    cache = _cache()
    available = infer_evaluation_capabilities(cache)
    assert CAP_OBSERVATION_ENSEMBLE_CORE in available
    assert CAP_SOURCE_ONLY_POST_PSF in available
    assert CAP_MEASUREMENT_GEOMETRY in available
    assert CAP_SOURCE_ONLY_PRE_PSF not in available
    assert CAP_PRODUCTION_ARC_MASK not in available


def test_enabled_central_image_declares_semantic_requirements_without_rebuild_special_case():
    required = required_production_evaluation_capabilities(
        {
            "central_image": {
                "enabled": True,
                "exclude_arc_mask": True,
                "post_psf_diagnostic": True,
            }
        }
    )
    assert required == {
        CAP_OBSERVATION_ENSEMBLE_CORE,
        CAP_SOURCE_ONLY_PRE_PSF,
        CAP_SOURCE_ONLY_POST_PSF,
        CAP_MEASUREMENT_GEOMETRY,
        CAP_PRODUCTION_ARC_MASK,
    }


def test_disabled_central_image_does_not_require_pre_psf_or_arc_products():
    cache = _cache()
    assessment = assess_evaluation_cache(
        cache,
        required_production_evaluation_capabilities({"central_image": {"enabled": False}}),
    )
    assert assessment.sufficient is True
    assert CAP_SOURCE_ONLY_PRE_PSF not in assessment.required_capabilities
    assert CAP_PRODUCTION_ARC_MASK not in assessment.required_capabilities


def test_missing_enabled_feature_capabilities_make_cache_insufficient():
    cache = _cache()
    assessment = assess_evaluation_cache(
        cache,
        required_production_evaluation_capabilities(
            {
                "central_image": {
                    "enabled": True,
                    "exclude_arc_mask": True,
                    "post_psf_diagnostic": True,
                }
            }
        ),
    )
    assert assessment.sufficient is False
    assert assessment.missing_capabilities == {
        CAP_SOURCE_ONLY_PRE_PSF,
        CAP_PRODUCTION_ARC_MASK,
    }


def test_complete_current_cache_satisfies_enabled_central_image():
    cache = _cache(include_pre_psf=True, include_arc_mask=True)
    cache["evaluation_cache_contract"] = build_evaluation_cache_contract(cache)
    assessment = assess_evaluation_cache(
        cache,
        required_production_evaluation_capabilities(
            {
                "central_image": {
                    "enabled": True,
                    "exclude_arc_mask": True,
                    "post_psf_diagnostic": True,
                }
            }
        ),
    )
    assert assessment.sufficient is True
    assert assessment.contract_present is True
    assert assessment.contract_schema_version == EVALUATION_CACHE_CONTRACT_SCHEMA_VERSION
    assert assessment.contract_consistent is True
    assert not assessment.missing_capabilities


def test_declared_contract_cannot_mask_a_missing_payload_field():
    cache = _cache(include_pre_psf=True, include_arc_mask=True)
    cache["evaluation_cache_contract"] = build_evaluation_cache_contract(cache)
    del cache["full_y_source_only_pre_psf_samples"]
    assessment = assess_evaluation_cache(
        cache,
        required_production_evaluation_capabilities({"central_image": {"enabled": True}}),
    )
    assert assessment.sufficient is False
    assert assessment.contract_consistent is False
    assert CAP_SOURCE_ONLY_PRE_PSF in assessment.missing_capabilities


def test_contract_schema_mismatch_is_not_silently_treated_as_current():
    cache = _cache(include_pre_psf=True, include_arc_mask=True)
    contract = build_evaluation_cache_contract(cache)
    contract["schema_version"] = EVALUATION_CACHE_CONTRACT_SCHEMA_VERSION + 1
    cache["evaluation_cache_contract"] = contract
    assessment = assess_evaluation_cache(
        cache,
        required_production_evaluation_capabilities({"central_image": {"enabled": True}}),
    )
    assert assessment.missing_capabilities == frozenset()
    assert assessment.contract_consistent is False
    assert assessment.sufficient is False
