"""CPU preparation of the same full-image references consumed by SLACS inference."""
from __future__ import annotations

import copy
from pathlib import Path
import time
import json


def metadata_differences(old, new, prefix=""):
    """Compare manifest identities without treating absent fields as defaults."""
    differences = []
    for key in sorted(old.keys() | new.keys()):
        field = f"{prefix}.{key}" if prefix else key
        if key in old and key in new and isinstance(old[key], dict) and isinstance(new[key], dict):
            differences.extend(metadata_differences(old[key], new[key], field))
        elif key not in old or key not in new or old[key] != new[key]:
            differences.append(dict(field=field, old=old.get(key), new=new.get(key),
                old_present=key in old, new_present=key in new))
    return differences


def cache_lookup_report(inputs, recipe):
    from forward_operator.lens_light_reference import _cache_key, _fit_metadata, _load_cache
    metadata = _fit_metadata(inputs, recipe)
    key = _cache_key(metadata)
    root = Path(inputs["cache_root"])
    exact = _load_cache(root / key, metadata) is not None
    candidates = []
    if not exact:
        for path in sorted(root.glob("*/manifest.json")):
            try:
                manifest = json.loads(path.read_text())
                old = manifest["fit_metadata"]
                # Compare the same family/count first; count differences are
                # expected for a basis sweep and obscure historical misses.
                settings = old.get("settings", {})
                if any(k in settings and settings[k] != metadata["settings"][k] for k in ("num_bases", "gaussians_per_basis")):
                    continue
                candidates.append(dict(cache_dir=str(path.parent), cache_key=manifest.get("cache_key"),
                    differences=metadata_differences(old, metadata)))
            except (OSError, ValueError, KeyError) as exc:
                candidates.append(dict(cache_dir=str(path.parent), error=str(exc)))
    return dict(expected_cache_key=key, expected_cache_dir=str(root / key),
        exact_fit_cache_available=exact, expected_fit_metadata=metadata, same_size_candidates=candidates)


def precompute_config(config, *, check_only=False):
    """Preserve the launcher's fit recipe and native-input/cache ownership.

    Prepare one physical observation, never the flattened logical-run batch.
    Amplitude fitting and sampler initialization remain inference-owned.
    """
    import torch
    from omegaconf import OmegaConf
    from data import get_dataset
    from forward_operator import get_operator
    from forward_operator.lens_light_reference import (
        materialize_fitted_lens_light_reference,
        resolve_lens_light_reference_config,
    )
    from utils.observation_geometry import apply_resolved_observation_geometry
    from utils.observation_arc_mask import bind_observation_arc_mask
    from utils.helpers import load_psf_tensor_from_path

    started = time.monotonic()
    cfg = OmegaConf.create(copy.deepcopy(config))
    recipe = resolve_lens_light_reference_config(cfg.task.lens_light_reference)
    if not recipe.enabled or recipe.persisted_reference_path is not None:
        raise ValueError("Precompute requires an enabled fitted full-image reference")
    if recipe.cache_policy == "refresh":
        raise ValueError("Precompute refuses destructive cache_policy=refresh")
    if recipe.backend != "scipy_full_mge":
        raise ValueError("This CPU precompute script requires backend=scipy_full_mge")
    # These are execution controls only; the scientific fit recipe is unchanged.
    OmegaConf.update(cfg, "task.operator.device", "cpu", force_add=True)
    dataset = get_dataset(**cfg.data)
    if not getattr(dataset, "is_observation_dataset", False):
        raise ValueError("SLACS precompute requires an observation dataset")
    apply_resolved_observation_geometry(cfg, dataset)
    operator = get_operator(**OmegaConf.to_container(cfg.task.operator, resolve=True))
    bind_observation_arc_mask(operator, dataset)
    operator.set_observation_spatial_context(getattr(dataset, "observation_spatial_context", None))
    operator.set_observation_center_metadata(dataset.meta)
    if getattr(operator, "source_planes_enabled", False):
        operator.set_source_plane_forbidden_masks(dataset.source_plane_forbidden_masks)
    if cfg.data.get("psf_path"):
        operator.psf = load_psf_tensor_from_path(cfg.data.psf_path, device="cpu")
        operator._psf_is_custom = True
    from forward_operator.lens_light_reference import _native_observation_inputs
    lookup = cache_lookup_report(_native_observation_inputs(dataset, operator, recipe), recipe)
    if check_only:
        return dict(status="succeeded", check_only=True, cache_lookup=lookup,
            elapsed_seconds=time.monotonic()-started)
    with torch.no_grad():
        reference = materialize_fitted_lens_light_reference(
            cfg.task.lens_light_reference, dataset=dataset, operator=operator,
            batch_size=1, channels=int(dataset.native_y_obs_raw.shape[0]),
        )
    meta = reference.metadata
    return dict(
        status="succeeded", backend=recipe.backend,
        num_bases=recipe.num_bases, gaussians_per_basis=recipe.gaussians_per_basis,
        scipy_maxiter=recipe.resolved_scipy_maxiter, scipy_tol=recipe.resolved_scipy_tol,
        fit_cache_key=meta["fit_cache_key"], fit_cache_dir=meta["fit_cache_dir"],
        fit_cache_hit=meta["fit_cache_hit"], derived_cache_key=meta["derived_cache_key"],
        derived_cache_dir=meta["derived_cache_dir"], elapsed_seconds=time.monotonic()-started,
        cache_lookup=lookup,
    )


def precompute_launchers(launchers, repo_root, check_only=False):
    """Process one system sequentially so paired policies safely reuse its fits."""
    import torch
    from utils.mge_family_validation import capture_literature_config

    torch.set_num_threads(1)
    results = []
    for launcher in launchers:
        path = Path(launcher)
        print(f"[slacs-mge] preparing {path.name}", flush=True)
        try:
            config = capture_literature_config(path, repo_root)
            result = precompute_config(config, check_only=check_only)
        except Exception as exc:
            result = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
        result["launcher"] = str(path)
        results.append(result)
        summary = {key: value for key, value in result.items() if key != "cache_lookup"}
        if "cache_lookup" in result:
            lookup = result["cache_lookup"]
            summary["exact_fit_cache_available_before"] = lookup["exact_fit_cache_available"]
            summary["expected_cache_key"] = lookup["expected_cache_key"]
            for candidate in lookup["same_size_candidates"]:
                fields = [item["field"] for item in candidate.get("differences", [])]
                print(f"[slacs-mge] candidate {candidate['cache_dir']}: differing_fields={fields} error={candidate.get('error')}", flush=True)
        print(f"[slacs-mge] {path.name}: {summary}", flush=True)
    return results
