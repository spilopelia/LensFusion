"""Shared saved-mock MGE operator preparation for CPU precompute and validation."""
from pathlib import Path
from typing import Dict
import torch
from forward_operator import get_operator
from forward_operator.lens_light_mge import AMPLITUDE_MGE_CACHE_SCHEMA
from forward_operator.lens_light_regularizer_mge import PROFILE_CACHE_SCHEMA
from forward_operator.lensed_source_masks import LensedSourceMaskBundle
from utils.mock_noise import attach_mock_variance_map

class MockMGEWorker:
    def __init__(self, operator_config: Dict, cache_root: str) -> None:
        cfg = dict(operator_config)
        cfg["device"] = "cpu"
        self.operator = get_operator(**cfg)
        cache_root = Path(cache_root)
        self.operator.set_lens_light_regularizer_mge_cache_directory(
            cache_root / "regularizer" / PROFILE_CACHE_SCHEMA
        )
        self.operator.set_lens_light_amplitude_mge_cache_directory(
            cache_root / "amplitude" / AMPLITUDE_MGE_CACHE_SCHEMA
        )
        self.operator.set_lens_light_mge_cache_strict(True)


    def prepare_sample(self, task: Dict, *, needs_bundle: bool) -> torch.Tensor:
        op = self.operator
        measurement = torch.as_tensor(task["measurement"], dtype=torch.float32).unsqueeze(0)
        sigma = torch.as_tensor(task["noise_sigma"], dtype=torch.float32).unsqueeze(0)
        op.restore_observation_center_state(task.get("observation_center"))
        op.psf = torch.as_tensor(task["psf"], dtype=torch.float32)
        op._psf_is_custom = True
        attach_mock_variance_map(op, sigma=sigma)
        if needs_bundle:
            bundle = LensedSourceMaskBundle.from_state_dict(task["mask_bundle"])
            op.set_lensed_source_mask_bundle(bundle)
            if bundle.host_lens_light_image is None:
                raise RuntimeError("MGE precompute requires clean host lens light in the materialized mask bundle")
            op.set_gt_lens_light_reference(
                bundle.host_lens_light_image,
                center_yx=torch.as_tensor(task["light_center_yx"], dtype=torch.float32).unsqueeze(0),
                reviewed_exclusion_mask=torch.as_tensor(
                    task["reviewed_light_exclusion_mask"], dtype=torch.bool
                ).unsqueeze(0),
            )
        else:
            op.clear_lensed_source_mask_bundle()
            if hasattr(op, "clear_gt_lens_light_reference"):
                op.clear_gt_lens_light_reference()
        if hasattr(op, "set_lens_light_mge_sample_curation"):
            curation = task.get("mock_curation")
            op.set_lens_light_mge_sample_curation([] if curation is None else [curation])
        return measurement
