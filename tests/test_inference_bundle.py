from __future__ import annotations

import json
from pathlib import Path

import torch

from utils.inference_bundle import (
    BUNDLE_SCHEMA_VERSION,
    build_inference_bundle,
    discover_inference_bundles,
    load_inference_bundle,
    save_inference_bundle,
    scientific_config_sha256,
    validate_bundle_collection,
)


def _t(shape, value):
    return torch.full(shape, float(value))


def _bundle(*, start_idx=100, B=4, R=3, config=None, block_tag=None, extra_gt=None):
    H = W = 8
    source = _t((R, B, 1, H, W), 1)
    conv = _t((R, B, 1, H, W), 2)
    light = _t((R, B, 1, H, W), 3)
    y = _t((R, B, 1, H, W), 4)
    y_src = _t((R, B, 1, H, W), 5)
    gt_source = _t((B, 1, H, W), 6)
    gt_conv = _t((B, 1, H, W), 7)
    gt_light = _t((B, 1, H, W), 8)
    gt_y = _t((B, 1, H, W), 9)
    y_n = _t((B, 1, H, W), 10)
    sigma = _t((B, 1, H, W), 0.03)
    amp = _t((R, B, 1, 1, 1), 1.2)
    if config is None:
        config = {"task": {"operator": {"name": "dummy"}}, "num_runs": R}
    if block_tag is None:
        block_tag = f"start{start_idx:06d}_n{B:06d}"
    return build_inference_bundle(
        config=config,
        block_tag=block_tag,
        start_idx=start_idx,
        num_images=B,
        num_runs=R,
        sampling_mode="BOTH",
        name="chunk",
        inference_mode="joint",
        lens_prior_mode="separate",
        gt_source=gt_source,
        gt_convergence=gt_conv,
        gt_lens_light=gt_light,
        gt_y=gt_y,
        y_n=y_n,
        gt_y_source_only=_t((B, 1, H, W), 2.5),
        extra_gt=extra_gt,
        sigma=sigma,
        eval_mask=torch.ones_like(gt_y, dtype=torch.bool),
        source_redshift=torch.arange(B, dtype=torch.float32),
        lens_redshift=torch.arange(B, dtype=torch.float32) + 1,
        full_source_samples=source,
        full_source_samples_eval=source * 2,
        full_convergence_samples=conv,
        full_lens_light_samples=light,
        full_lens_light_samples_eval=light * 2,
        full_y_samples=y,
        full_y_source_only_samples=y_src,
        source_amplitudes=amp,
        lens_light_amplitudes=amp,
        final_source_likelihood_source="latent",
        final_lens_light_likelihood_source="external",
    )


def test_bundle_schema_roundtrip_and_sidecar(tmp_path: Path):
    R, B = 3, 4
    bundle = _bundle(start_idx=100, B=B, R=R)
    bundle_path, meta_path = save_inference_bundle(tmp_path, bundle=bundle)

    assert bundle_path == tmp_path / "bundle" / "bundle_start000100_n000004.pth"
    loaded = load_inference_bundle(bundle_path)
    assert loaded["meta"]["schema_version"] == BUNDLE_SCHEMA_VERSION == 3
    assert loaded["meta"]["producer"] == "posterior_sample_multi.py"
    assert loaded["meta"]["run_output_mode"] == "bundle_only"
    assert loaded["meta"]["final_lens_light_likelihood_source"] == "external"
    assert loaded["identity"]["sample_ids"].tolist() == [100, 101, 102, 103]
    assert loaded["identity"]["run_ids"].tolist() == [0, 1, 2]
    assert tuple(loaded["samples"]["source"].shape[:2]) == (R, B)
    assert tuple(loaded["gt"]["y"].shape[:1]) == (B,)
    assert loaded["amplitudes"]["amp_a"] is not None

    sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
    assert sidecar["sidecar_schema_version"] == 1
    assert sidecar["identity"]["sample_ids"] == [100, 101, 102, 103]
    assert sidecar["tensor_manifest"]["samples.y"]["shape"][:2] == [R, B]
    assert sidecar["meta"]["scientific_config_sha256"]


def test_schema_v2_load_normalizes_identity_and_allows_missing_rendered_views(tmp_path: Path):
    bundle = _bundle(start_idx=20, B=2, R=2)
    legacy = dict(bundle)
    legacy["meta"] = dict(bundle["meta"])
    legacy["meta"]["schema_version"] = 2
    legacy["meta"].pop("scientific_config_sha256", None)
    legacy.pop("identity", None)
    legacy["samples"] = dict(bundle["samples"])
    legacy["samples"].pop("source_amp_scaled", None)
    legacy["samples"].pop("lens_light_amp_scaled", None)
    legacy["samples"].pop("y", None)
    legacy["samples"].pop("y_source_only", None)
    path = tmp_path / "legacy.pth"
    torch.save(legacy, path)

    loaded = load_inference_bundle(path)
    assert loaded["identity"]["sample_ids"].tolist() == [20, 21]
    assert loaded["identity"]["run_ids"].tolist() == [0, 1]


def test_bundle_collection_recursive_discovery_and_chunk_plan_coverage(tmp_path: Path):
    common_config = {
        "task": {"operator": {"name": "dummy"}},
        "num_runs": 2,
        # These execution-only fields differ between chunks but must not make
        # the scientific fingerprints incompatible.
        "batch_size": 2,
        "num_images": 2,
    }
    for chunk_id, start in enumerate((0, 2)):
        root = tmp_path / f"chunk{chunk_id:04d}_start{start:06d}_n000002"
        config = dict(common_config)
        config["start_idx"] = start
        config["seed"] = 1000 + chunk_id
        save_inference_bundle(root, bundle=_bundle(start_idx=start, B=2, R=2, config=config))

    (tmp_path / "chunk_plan.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "execution_kind": "ordinary_mock_sample_chunks",
                "global_start_idx": 0,
                "total_images": 4,
                "samples_per_gpu": 2,
                "num_runs": 2,
                "base_seed": 1,
                "chunk_count": 2,
                "chunks": [],
            }
        ),
        encoding="utf-8",
    )

    paths = discover_inference_bundles(tmp_path)
    assert len(paths) == 2
    loaded = [(path, load_inference_bundle(path)) for path in paths]
    info = validate_bundle_collection(loaded, root=tmp_path)
    assert info["chunk_plan_validated"] is True
    assert info["sample_count"] == 4
    assert info["sample_min"] == 0
    assert info["sample_max"] == 3
    assert info["num_runs"] == 2


def test_bundle_collection_rejects_missing_chunk_coverage(tmp_path: Path):
    root = tmp_path / "chunk0000"
    save_inference_bundle(root, bundle=_bundle(start_idx=0, B=2, R=2))
    (tmp_path / "chunk_plan.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "execution_kind": "ordinary_mock_sample_chunks",
                "global_start_idx": 0,
                "total_images": 4,
                "samples_per_gpu": 2,
                "num_runs": 2,
                "base_seed": 1,
                "chunk_count": 2,
                "chunks": [],
            }
        ),
        encoding="utf-8",
    )
    path = next((root / "bundle").glob("bundle_*.pth"))
    try:
        validate_bundle_collection([(path, load_inference_bundle(path))], root=tmp_path)
    except ValueError as exc:
        assert "chunk_plan sample coverage" in str(exc)
    else:
        raise AssertionError("expected incomplete chunk coverage to fail")


def test_bundle_rejects_shape_identity_mismatch():
    R, B, H, W = 2, 3, 4, 4
    source = torch.zeros((R, B, 1, H, W))
    try:
        build_inference_bundle(
            config={},
            block_tag="x",
            start_idx=0,
            num_images=B + 1,
            num_runs=R,
            sampling_mode="DAPS",
            name="x",
            inference_mode="joint",
            lens_prior_mode="none",
            gt_source=torch.zeros((B, 1, H, W)),
            gt_convergence=torch.zeros((B, 1, H, W)),
            gt_y=torch.zeros((B, 1, H, W)),
            y_n=torch.zeros((B, 1, H, W)),
            sigma=0.03,
            full_source_samples=source,
            full_source_samples_eval=source,
            full_convergence_samples=source,
            full_y_samples=source,
            full_y_source_only_samples=source,
        )
    except ValueError as exc:
        assert "sample dimension" in str(exc)
    else:
        raise AssertionError("expected shape mismatch to fail")


def test_bundle_roundtrip_preserves_authoritative_synthetic_arc_mask(tmp_path: Path):
    arc = torch.zeros(2, 1, 8, 8, dtype=torch.bool)
    arc[:, :, 2:6, 3:5] = True
    bundle = _bundle(start_idx=7, B=2, R=1, extra_gt={"synthetic_arc_mask": arc})
    bundle_path, _ = save_inference_bundle(tmp_path, bundle=bundle)
    loaded = load_inference_bundle(bundle_path)
    assert torch.equal(loaded["gt"]["synthetic_arc_mask"], arc)
    assert "y_source_only" in loaded["gt"]
    assert "y_source_only" in loaded["samples"]


def test_resume_output_and_pnpdm_execution_policy_do_not_change_scientific_hash():
    base = {
        "task": {
            "pixel": {
                "mcmc_sampler_config": {
                    "num_steps": 400,
                    "gradient_balance_diagnostics": {"mode": "full"},
                    "individual_regularizer_gradient_diagnostics": {"enabled": True},
                }
            }
        },
        "run_execution": {"mode": "serial", "stage_batch_size": {"daps": 250, "pnpdm": 250}},
        "run_output": {"mode": "bundle_only"},
        "artifacts": {"sample_previews": True, "per_sample_final": True},
        "reproducibility": {"inference_randomness": {"policy": "legacy_continuous_stream"}},
    }
    resumed = {
        "task": {
            "pixel": {
                "mcmc_sampler_config": {
                    "num_steps": 400,
                    "gradient_balance_diagnostics": {"mode": "off"},
                    "individual_regularizer_gradient_diagnostics": {"enabled": False},
                }
            }
        },
        "run_execution": {"mode": "serial", "stage_batch_size": {"daps": 100, "pnpdm": 100}},
        "run_output": {
            "mode": "bundle_only",
            "checkpoint": {"enabled": True, "resume": True},
        },
        "artifacts": {"sample_previews": False, "per_sample_final": False},
        "reproducibility": {"inference_randomness": {"policy": "stage_keyed_v1"}},
    }
    assert scientific_config_sha256(base) == scientific_config_sha256(resumed)


def test_mass_references_preserve_physical_identity_and_reject_malformed(tmp_path):
    import copy
    import numpy as np
    import pytest
    from utils.epl_reference import build_mock_mass_references, concatenate_mass_references
    from utils.inference_bundle import validate_inference_bundle
    def reference(x):
        return build_mock_mass_references(gt_lens_light=None, reconstructed_lens_light=None,
            num_runs=3, num_images=1, light_pixel_scale=.1,
            measurement_shape_hw=(9, 9), measurement_pixel_scale=.1,
            gt_host_center_yx=torch.tensor([[4., 4.+x]]),
            fitted_geometry=dict(center_yx=torch.tensor([[5., 4.+x]])), require_fitted_geometry=True)
    bundle = _bundle(B=1)
    bundle['mass_references'] = reference(2)
    path, _ = save_inference_bundle(tmp_path, bundle=bundle)
    loaded = load_inference_bundle(path)
    np.testing.assert_allclose(loaded['mass_references']['gt_xy_arcsec'], [[.2, 0]])
    joined = concatenate_mass_references([reference(2), reference(1)], np.array([1, 0]))
    np.testing.assert_allclose(joined['gt_xy_arcsec'][:, 0], [.1, .2])
    np.testing.assert_allclose(joined['reconstruction_xy_arcsec'][:, :, 1], .1)
    assert joined['gt_source'] == ['reviewed_gt_foreground_host'] * 2
    bad = copy.deepcopy(bundle)
    bad['mass_references']['reconstruction_xy_arcsec'][0, 0, 0] = float('nan')
    with pytest.raises(ValueError, match='coordinates'):
        validate_inference_bundle(bad)
    with pytest.raises(ValueError, match='mix bundles'):
        concatenate_mass_references([reference(2), None], np.array([0, 1]))


def test_reporting_hash_versions_roundtrip_without_rewriting_historical_bytes(tmp_path):
    import copy
    import pytest
    base = {'task': {'operator': {'name': 'strong_lensing'}}, 'production': {'radii': [.4, 1., 1.5]}}
    legacy = _bundle(start_idx=0, B=1, R=2, config=base)
    legacy['meta'].pop('scientific_config_hash_version')
    legacy['meta']['scientific_config_sha256'] = scientific_config_sha256(base, version=1)
    old_path, _ = save_inference_bundle(tmp_path/'old', bundle=legacy)
    old_bytes = old_path.read_bytes()
    loaded = load_inference_bundle(old_path)
    current_cfg = copy.deepcopy(base); current_cfg['production']['radii'] = [.3, 1., 2.]
    current = _bundle(start_idx=1, B=1, R=2, config=current_cfg)
    new_path, _ = save_inference_bundle(tmp_path/'new', bundle=current)
    info = validate_bundle_collection([(old_path, loaded), (new_path, load_inference_bundle(new_path))])
    assert info['sample_count'] == 2
    assert old_path.read_bytes() == old_bytes
    tampered = copy.deepcopy(legacy); tampered['config'] = current_cfg
    with pytest.raises(ValueError, match='scientific_config_sha256 mismatch'):
        save_inference_bundle(tmp_path/'tampered', bundle=tampered)
    incompatible = copy.deepcopy(current_cfg); incompatible['task']['operator']['name'] = 'other'
    other = _bundle(start_idx=2, B=1, R=2, config=incompatible)
    with pytest.raises(ValueError, match='one scientific configuration'):
        validate_bundle_collection([(old_path, loaded), (tmp_path/'other', other)])
