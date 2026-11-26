"""Strong-lensing operator package entry point.

This package intentionally uses the name ``forward_operator`` to prevent collision
with Python's standard-library ``operator`` module.
"""
from .operators import (
    get_operator,
    register_operator,
    LatentWrapper,
    StrongLensingOperator_Multi,
)
from .latent_mappings import (
    LatentMappingSpec,
    apply_inverse_latent_mapping,
    build_inv_latent_transforms_from_operator_config,
    latent_mapping_specs_to_dict,
    parse_operator_latent_mappings,
)

__all__ = [
    "get_operator",
    "register_operator",
    "LatentWrapper",
    "StrongLensingOperator_Multi",
    "LatentMappingSpec",
    "apply_inverse_latent_mapping",
    "build_inv_latent_transforms_from_operator_config",
    "latent_mapping_specs_to_dict",
    "parse_operator_latent_mappings",
]
