"""Optional full-image reference products in the existing mock precompute lifecycle."""
from dataclasses import asdict
from pathlib import Path

import torch

from forward_operator.lens_light_reference import (
    resolve_lens_light_reference_config, materialize_prepared_mock_lens_light_reference,
    materialize_persisted_lens_light_reference,
)


def resolve_precompute_reference_config(config):
    cfg = resolve_lens_light_reference_config(config.get("task", {}).get("lens_light_reference"))
    if not cfg.enabled:
        return None
    if cfg.backend != "scipy_full_mge" or cfg.persisted_reference_path is not None or cfg.arc_mask_path is not None:
        raise ValueError("mock precompute full reference requires scipy_full_mge and saved canonical masks, without a supplied reference path")
    if cfg.cache_policy != "reuse_or_fit":
        raise ValueError("immutable mock precompute uses full-reference cache_policy=reuse_or_fit")
    result = asdict(cfg)
    # Execution policy does not identify the scientific fitted product.
    result.pop("cache_policy")
    if result.get("scipy_maxiter") is None:
        result.pop("scipy_maxiter", None)
    return result


def reference_directory(campaign, bundle):
    return campaign.generation_root / "full_reference" / Path(bundle).parent.name


def load_precomputed_mock_reference(config, *, cache_root, bundle, operator, payload):
    """Load one exact prepared chunk; inference never fits a missing reference."""
    root = Path(cache_root).parent / "full_reference" / Path(bundle).parent.name
    measurement = payload["measurement"]
    reference = materialize_persisted_lens_light_reference(root, operator=operator,
        batch_size=int(measurement.shape[0]), channels=int(measurement.shape[1]),
        expected_backend="scipy_full_mge")
    expected = resolve_precompute_reference_config({"task": {"lens_light_reference": config}})
    if reference.metadata.get("prepared_fit_config") != expected:
        raise RuntimeError("prepared full-reference settings differ from inference; run precompute with matching settings")
    payload_ids = torch.as_tensor(payload["global_sample_indices"]).tolist()
    expected_ids = [f"mock_{int(i):06d}" for i in payload_ids]
    if reference.metadata.get("sample_ids") != expected_ids:
        raise RuntimeError("prepared full-reference sample ordering differs from physical inputs")
    return reference


def prepare_full_reference(campaign, bundle, *, workers):
    if not campaign.full_reference_config:
        return
    from forward_operator import get_operator
    from forward_operator.external_lens_light import persist_external_lens_light_reference
    from utils.mock_campaign import validate_materialized_bundle
    from utils.mock_prepared_inputs import load_prepared_mock_chunk
    payload, ids = validate_materialized_bundle(bundle)
    operator = get_operator(**dict(campaign.operator_config, device="cpu"))
    directory = reference_directory(campaign, bundle)
    if (directory / "reference.pt").exists():
        load_precomputed_mock_reference(campaign.full_reference_config,
            cache_root=campaign.mge_cache_root, bundle=bundle, operator=operator,
            payload=payload)
        print(f"[mock-precompute] full reference current: {directory}", flush=True)
        return
    payload, _gt, masks, _records, _path = load_prepared_mock_chunk(
        campaign.materialized_root, start_idx=ids[0], count=len(ids))
    operator.psf = torch.as_tensor(payload["psf"])[:, None].contiguous()
    reference = materialize_prepared_mock_lens_light_reference(campaign.full_reference_config,
        payload=payload, masks=masks, operator=operator,
        cache_root=campaign.generation_root / "full_reference" / "fit_cache", workers=workers)
    reference.metadata["prepared_fit_config"] = campaign.full_reference_config
    print(f"[mock-precompute] full reference stage=persist samples={len(ids)} path={directory}",flush=True)
    persist_external_lens_light_reference(directory,reference)
    print(f"[mock-precompute] full reference stage=published path={directory}",flush=True)


def validate_full_references(campaign):
    """Validate required chunk products before the existing READY publication."""
    if not campaign.full_reference_config:
        return
    from forward_operator import get_operator
    from utils.mock_campaign import materialized_bundle_paths, validate_materialized_bundle
    operator = get_operator(**dict(campaign.operator_config, device="cpu"))
    for bundle in materialized_bundle_paths(campaign.materialized_root):
        payload, ids = validate_materialized_bundle(bundle)
        load_precomputed_mock_reference(campaign.full_reference_config,
            cache_root=campaign.mge_cache_root, bundle=bundle, operator=operator,
            payload=payload)


def reference_inventory_paths(campaign):
    if not campaign.full_reference_config:
        return set()
    from utils.mock_campaign import materialized_bundle_paths
    import json
    paths = {full_reference_config_path(campaign.mge_cache_root)}
    for bundle in materialized_bundle_paths(campaign.materialized_root):
        root = reference_directory(campaign, bundle)
        paths.update((root / "reference.pt", root / "manifest.json"))
        metadata = json.loads((root / "manifest.json").read_text())
        for fit in metadata["per_sample_fits"]:
            cache = Path(fit["fit_cache_dir"])
            paths.update((cache / "fit_result.npz", cache / "manifest.json"))
    return paths


def full_reference_config_path(cache_root):
    return Path(cache_root).parent / "full_reference" / "config.json"


def required_mge_phases(cache_root):
    """Resolve the numerical work requested by this immutable generation recipe."""
    import json
    path = full_reference_config_path(cache_root)
    if not path.exists():
        return ("regularizer", "amplitude")
    cfg = resolve_precompute_reference_config({"task": {"lens_light_reference": json.loads(path.read_text())}})
    if cfg is None:
        raise ValueError("full-reference generation recipe must be enabled")
    return ("amplitude",)


def load_full_reference_samples(cache_root, bundle):
    """Read actual full-fit centres/support for audits, without two-anchor proxies."""
    import json
    import numpy as np
    from forward_operator.lens_light_reference import read_persisted_lens_light_reference, _load_cache
    root = Path(cache_root).parent / "full_reference" / Path(bundle).parent.name
    state, _tensor_path, _manifest_path = read_persisted_lens_light_reference(root)
    metadata = state["metadata"]
    samples = {}
    for row, sample_id in enumerate(metadata["sample_ids"]):
        fit = metadata["per_sample_fits"][row]
        if fit["sample_id"] != sample_id:
            raise ValueError("full-reference audit fit order differs from sample order")
        cache = Path(fit["fit_cache_dir"])
        manifest = json.loads((cache / "manifest.json").read_text())
        loaded = _load_cache(cache,manifest["fit_metadata"])
        if loaded is None:
            raise RuntimeError(f"Full-reference raw fit is missing: {cache}")
        result,manifest = loaded
        summary = manifest["fit_summary"]
        fit_mask = np.asarray(result["fit_mask"],dtype=bool)
        convolved_model = np.asarray(result["convolved_model"])
        normalized_residual = np.asarray(result["normalized_residual"])
        samples[int(sample_id.removeprefix("mock_"))] = dict(
            center_yx=torch.as_tensor(state["derived_geometry"]["center_yx"])[row].numpy(),
            fit_mask=fit_mask,summary=summary,convolved_model=convolved_model,
            normalized_residual=normalized_residual)
    return samples


def seed_full_reference_fits(campaign):
    """Reuse published raw full fits; derive fresh products in the new generation."""
    import json
    import shutil
    import tempfile
    import warnings
    from forward_operator.lens_light_reference import _load_cache
    from utils.mge_cache_generation import file_sha256
    target_root = campaign.generation_root / "full_reference" / "fit_cache" / "scipy_full_mge"
    copied = 0
    for source_root in sorted((campaign.precompute_version_root / "generations").glob("*/full_reference/fit_cache/scipy_full_mge")):
        if source_root == target_root:
            continue
        for manifest in sorted(source_root.glob("*/manifest.json")):
            source = manifest.parent
            if source.name.startswith("."):
                continue
            try:
                metadata = json.loads(manifest.read_text())["fit_metadata"]
                _load_cache(source,metadata)
                target = target_root / source.name
                if target.exists():
                    continue
                target_root.mkdir(parents=True,exist_ok=True)
                staging = Path(tempfile.mkdtemp(prefix=".seed-",dir=target_root))
                try:
                    for name in ("fit_result.npz","manifest.json"):
                        shutil.copy2(source / name,staging / name)
                        if file_sha256(source / name) != file_sha256(staging / name):
                            raise RuntimeError("full-fit seed changed during transfer")
                    _load_cache(staging,metadata)
                    staging.replace(target)
                    copied += 1
                finally:
                    if staging.exists():
                        shutil.rmtree(staging)
            except (ValueError,RuntimeError,OSError,KeyError) as exc:
                warnings.warn(f"Skipping invalid parent full fit {source}: {exc}",RuntimeWarning)
    print(f"[mock-precompute] seeded raw full-image fits={copied}",flush=True)


def materialize_inline_mock_reference(config, *, measurement, noise_sigma, masks,
                                      operator, cache_root):
    """Use the prepared-reference fitter on this invocation's physical inputs.

    No regeneration, GT foreground fitting, or alternate mask/centre definition.
    This opt-in path is for small direct mocks, not certified campaigns.
    """
    if cache_root is None:
        raise ValueError("inline mock full reference requires explicit mge_cache.root")
    if masks is None:
        raise ValueError("inline mock full reference requires canonical synthetic masks")
    count = int(measurement.shape[0])
    psfs = torch.stack([
        torch.as_tensor(operator._psf_2d_for_sample(
            getattr(operator, "psf", None), sample_index=i, batch_size=count
        )).detach().cpu() for i in range(count)
    ])
    payload = {
        "measurement": measurement.detach().cpu(),
        "noise_sigma": noise_sigma.detach().cpu(),
        "psf": psfs,
        "observation_center": operator.resolved_observation_center_state(),
    }
    return materialize_prepared_mock_lens_light_reference(
        config, payload=payload, masks=masks, operator=operator,
        cache_root=Path(cache_root) / "inline_full_reference", workers=1)
