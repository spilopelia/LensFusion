"""Canonical lightweight inference-bundle persistence and validation.

The bundle is the durable handoff between inference-only sweep/chunk execution
and later aggregate evaluation in :mod:`post_eval`. Scientific inference stays
owned by ``posterior_sample_multi.py``; this module only serializes and validates
already-materialized endpoint/measurement tensors.

Schema v3 adds explicit run/sample identity, a compact tensor manifest, and a
scientific-config fingerprint. The reader keeps schema-v2 compatibility so
previously produced sweep bundles remain evaluable.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


BUNDLE_SCHEMA_VERSION = 3
SUPPORTED_BUNDLE_SCHEMA_VERSIONS = (2, 3)
SIDECAR_SCHEMA_VERSION = 1
SCIENTIFIC_CONFIG_HASH_VERSION = 2

# Chunk/execution-only fields are deliberately excluded from the scientific
# config fingerprint. The remaining payload should be identical for bundles
# that are safe to aggregate into one experiment.
_NON_SCIENTIFIC_CONFIG_KEYS = {
    "gpu",
    "artifacts",
    "batch_size",
    "num_images",
    "start_idx",
    "seed",
    "save_dir",
    "name",
    "wandb",
    "save_samples",
    "save_final_artifacts",
    "save_traj",
    "save_traj_video",
    "save_traj_video_allband_only",
    "save_traj_raw_data",
    "verbose",
    "show_eval",
    "run_execution",
    "mock_precomputed_inputs",
    "run_output",
    "trajectory",
    "diagnostics",
}

# These fields live inside scientific sampler configuration for ownership and
# constructor plumbing, but they only control diagnostic computation. Changing
# them must not split otherwise identical inference bundles into different
# scientific identities.
_NON_SCIENTIFIC_NESTED_CONFIG_KEYS = {
    "gradient_balance_diagnostics",
    "individual_regularizer_gradient_diagnostics",
    # RNG stream ownership changes the stochastic realization but not the
    # posterior target or a completed endpoint's scientific compatibility.
    "inference_randomness",
}


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    return value


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(payload), indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(dict(payload), tmp_name)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if torch.is_tensor(value):
        if value.numel() == 1:
            return value.detach().cpu().reshape(-1)[0].item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _strip_nested_non_scientific_config(value):
    if isinstance(value, Mapping):
        return {
            str(key): _strip_nested_non_scientific_config(item)
            for key, item in value.items()
            if str(key) not in _NON_SCIENTIFIC_NESTED_CONFIG_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_strip_nested_non_scientific_config(item) for item in value]
    return value


def _scientific_config_payload(
    config: Mapping[str, Any], *, version: int = SCIENTIFIC_CONFIG_HASH_VERSION
) -> Dict[str, Any]:
    if type(version) is not int or version not in (1, SCIENTIFIC_CONFIG_HASH_VERSION):
        raise ValueError(f"unsupported scientific config hash version: {version!r}")
    excluded = _NON_SCIENTIFIC_CONFIG_KEYS | ({"production"} if version >= 2 else set())
    payload = {
        str(key): _strip_nested_non_scientific_config(value)
        for key, value in dict(config).items()
        if str(key) not in excluded
    }
    return _jsonable(payload)


def scientific_config_sha256(
    config: Mapping[str, Any], *, version: int = SCIENTIFIC_CONFIG_HASH_VERSION
) -> str:
    """Inference identity; v1 remains available only to verify saved provenance.

    Production config controls derived reports, never sampling or mock inputs.
    Full resolved-config snapshots continue to include it.
    """
    payload = _scientific_config_payload(config, version=version)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_scientific_config_hash(config, meta, *, where=""):
    # An unversioned saved digest is the original v1 policy. Verify that exact
    # payload before returning the current identity for collection comparison.
    version = meta.get("scientific_config_hash_version", 1)
    saved = str(meta.get("scientific_config_sha256", "") or "")
    expected = scientific_config_sha256(config, version=version)
    if saved and saved != expected:
        raise ValueError(
            f"bundle scientific_config_sha256 mismatch{where}: saved={saved} computed={expected}"
        )
    return scientific_config_sha256(config)


def _tensor_spec(value) -> Optional[Dict[str, Any]]:
    if not torch.is_tensor(value):
        return None
    tensor = value.detach()
    return {
        "shape": [int(v) for v in tensor.shape],
        "dtype": str(tensor.dtype).replace("torch.", ""),
    }


def _tensor_manifest(bundle: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    manifest: Dict[str, Dict[str, Any]] = {}
    for section in ("identity", "gt", "samples", "amplitudes"):
        payload = bundle.get(section, {}) or {}
        if not isinstance(payload, Mapping):
            continue
        for key, value in payload.items():
            spec = _tensor_spec(value)
            if spec is not None:
                manifest[f"{section}.{key}"] = spec
    return manifest


def _coerce_identity(bundle: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
    meta = dict(bundle.get("meta", {}) or {})
    num_images = int(meta.get("num_images", 0))
    num_runs = int(meta.get("num_runs", 0))
    start_idx = int(meta.get("start_idx", 0))
    identity = dict(bundle.get("identity", {}) or {})

    sample_ids = identity.get("sample_ids")
    if sample_ids is None:
        sample_ids = torch.arange(start_idx, start_idx + num_images, dtype=torch.int64)
    else:
        sample_ids = torch.as_tensor(sample_ids, dtype=torch.int64).detach().cpu().reshape(-1)

    run_ids = identity.get("run_ids")
    if run_ids is None:
        run_ids = torch.arange(num_runs, dtype=torch.int64)
    else:
        run_ids = torch.as_tensor(run_ids, dtype=torch.int64).detach().cpu().reshape(-1)

    return {"sample_ids": sample_ids, "run_ids": run_ids}


def _validate_tensor_leading_shape(
    value,
    *,
    expected: Tuple[int, ...],
    label: str,
    optional: bool = False,
) -> None:
    if value is None:
        if optional:
            return
        raise ValueError(f"bundle is missing required tensor {label}")
    if not torch.is_tensor(value):
        raise TypeError(f"bundle field {label} must be a torch tensor, got {type(value).__name__}")
    if value.ndim < len(expected):
        raise ValueError(
            f"bundle field {label} has rank {value.ndim}, expected at least {len(expected)}"
        )
    got = tuple(int(v) for v in value.shape[: len(expected)])
    if got != tuple(int(v) for v in expected):
        raise ValueError(f"bundle field {label} leading shape {got} != expected {expected}")


def validate_inference_bundle(bundle: Mapping[str, Any], *, path: Optional[Path] = None) -> Dict[str, Any]:
    """Validate one bundle and return normalized identity/config metadata.

    Validation is intentionally strict for schema-v3 output. Schema-v2 bundles
    are accepted and normalized by deriving the explicit run/sample identity
    from historical ``start_idx`` / ``num_images`` / ``num_runs`` metadata.
    """

    where = f" {path}" if path is not None else ""
    if not isinstance(bundle, Mapping):
        raise TypeError(f"inference bundle{where} must be a mapping")
    meta = dict(bundle.get("meta", {}) or {})
    schema = int(meta.get("schema_version", 0))
    if schema not in SUPPORTED_BUNDLE_SCHEMA_VERSIONS:
        raise ValueError(
            f"unsupported inference-bundle schema_version={schema}{where}; "
            f"supported={SUPPORTED_BUNDLE_SCHEMA_VERSIONS}"
        )
    for key in ("start_idx", "num_images", "num_runs", "sampling_mode"):
        if key not in meta:
            raise ValueError(f"bundle meta.{key} is required{where}")
    num_images = int(meta["num_images"])
    num_runs = int(meta["num_runs"])
    if num_images < 1 or num_runs < 1:
        raise ValueError(f"bundle num_images/num_runs must be positive{where}")

    identity = _coerce_identity(bundle)
    if int(identity["sample_ids"].numel()) != num_images:
        raise ValueError(
            f"bundle identity.sample_ids length {identity['sample_ids'].numel()} != num_images={num_images}{where}"
        )
    if int(identity["run_ids"].numel()) != num_runs:
        raise ValueError(
            f"bundle identity.run_ids length {identity['run_ids'].numel()} != num_runs={num_runs}{where}"
        )
    if torch.unique(identity["sample_ids"]).numel() != num_images:
        raise ValueError(f"bundle identity.sample_ids contains duplicates{where}")
    if torch.unique(identity["run_ids"]).numel() != num_runs:
        raise ValueError(f"bundle identity.run_ids contains duplicates{where}")

    gt = bundle.get("gt", {}) or {}
    samples = bundle.get("samples", {}) or {}
    if not isinstance(gt, Mapping) or not isinstance(samples, Mapping):
        raise TypeError(f"bundle gt/samples sections must be mappings{where}")
    for key in ("y", "y_n"):
        _validate_tensor_leading_shape(gt.get(key), expected=(num_images,), label=f"gt.{key}")

    # Schema-v3 is the canonical current handoff and therefore has a strict
    # endpoint contract. Historical schema-v2 sweep bundles are intentionally
    # read more permissively: source-only/lens-only bundles did not always save
    # both latent fields or the rendered endpoint views, and post_eval has
    # compatibility fallbacks for those cases.
    if schema >= 3:
        for key in ("source", "convergence", "y", "y_source_only"):
            _validate_tensor_leading_shape(
                samples.get(key),
                expected=(num_runs, num_images),
                label=f"samples.{key}",
            )
        _validate_tensor_leading_shape(
            samples.get("source_amp_scaled"),
            expected=(num_runs, num_images),
            label="samples.source_amp_scaled",
        )
        if samples.get("lens_light") is not None:
            _validate_tensor_leading_shape(
                samples.get("lens_light_amp_scaled"),
                expected=(num_runs, num_images),
                label="samples.lens_light_amp_scaled",
            )
    else:
        raw_mode = str(meta.get("inference_mode", meta.get("mode", "joint"))).strip().lower()
        if raw_mode in ("source_only", "source"):
            required = ("source",)
        elif raw_mode in ("lens_only", "lens", "convergence"):
            required = ("convergence",)
        else:
            required = ("source", "convergence")
        for key in required:
            _validate_tensor_leading_shape(
                samples.get(key),
                expected=(num_runs, num_images),
                label=f"samples.{key}",
            )
        for key in (
            "source", "source_amp_scaled", "convergence", "lens_light",
            "lens_light_amp_scaled", "y", "y_source_only",
        ):
            if samples.get(key) is not None:
                _validate_tensor_leading_shape(
                    samples.get(key),
                    expected=(num_runs, num_images),
                    label=f"samples.{key}",
                )

    config = bundle.get("config", {}) or {}
    if not isinstance(config, Mapping):
        raise TypeError(f"bundle config must be a mapping{where}")
    config_hash = (_validate_scientific_config_hash(config, meta, where=where)
                   if schema >= 3 else scientific_config_sha256(config))

    if bundle.get("mass_references") is not None:
        from utils.epl_reference import validate_mass_references
        validate_mass_references(bundle["mass_references"], num_runs=num_runs, num_images=num_images)

    return {
        "schema_version": schema,
        "num_images": num_images,
        "num_runs": num_runs,
        "sample_ids": identity["sample_ids"],
        "run_ids": identity["run_ids"],
        "scientific_config_sha256": config_hash,
    }


def build_inference_bundle(
    *,
    config: Mapping[str, Any],
    block_tag: str,
    start_idx: int,
    num_images: int,
    num_runs: int,
    sampling_mode: str,
    name: str,
    inference_mode: str,
    lens_prior_mode: str,
    gt_source,
    gt_convergence,
    gt_y,
    y_n,
    sigma,
    full_source_samples,
    full_source_samples_eval,
    full_convergence_samples,
    full_y_samples,
    full_y_source_only_samples,
    gt_lens_light=None,
    full_lens_light_samples=None,
    full_lens_light_samples_eval=None,
    full_lens_light_likelihood_pre_psf_eval=None,
    source_amplitudes=None,
    lens_light_amplitudes=None,
    eval_mask=None,
    source_redshift=None,
    lens_redshift=None,
    gt_y_source_only=None,
    y_n_source_only=None,
    final_source_likelihood_source: str = "latent",
    final_lens_light_likelihood_source: str = "latent",
    extra_gt: Optional[Mapping[str, Any]] = None,
    mass_references: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Build one canonical inference/evaluation handoff bundle."""

    if int(num_images) < 1:
        raise ValueError(f"num_images must be positive, got {num_images}")
    if int(num_runs) < 1:
        raise ValueError(f"num_runs must be positive, got {num_runs}")
    if int(full_source_samples.shape[0]) != int(num_runs):
        raise ValueError(
            "full_source_samples run dimension does not match num_runs: "
            f"{full_source_samples.shape[0]} vs {num_runs}"
        )
    if int(full_source_samples.shape[1]) != int(num_images):
        raise ValueError(
            "full_source_samples sample dimension does not match num_images: "
            f"{full_source_samples.shape[1]} vs {num_images}"
        )

    config_dict = dict(config)
    config_hash = scientific_config_sha256(config_dict)
    from utils.lensing_quantities import SCALAR_MEASUREMENT_VERSION
    meta = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "scalar_measurement_version": SCALAR_MEASUREMENT_VERSION,
        "block_tag": str(block_tag),
        "start_idx": int(start_idx),
        "num_images": int(num_images),
        "num_runs": int(num_runs),
        "sampling_mode": str(sampling_mode),
        "name": str(name),
        "mode": str(inference_mode),
        "inference_mode": str(inference_mode),
        "lens_prior_mode": str(lens_prior_mode),
        "producer": "posterior_sample_multi.py",
        "run_output_mode": "bundle_only",
        "scientific_config_sha256": config_hash,
        "scientific_config_hash_version": SCIENTIFIC_CONFIG_HASH_VERSION,
        "final_source_likelihood_source": str(final_source_likelihood_source),
        "final_lens_light_likelihood_source": str(final_lens_light_likelihood_source),
    }

    identity = {
        "sample_ids": torch.arange(int(start_idx), int(start_idx) + int(num_images), dtype=torch.int64),
        "run_ids": torch.arange(int(num_runs), dtype=torch.int64),
    }
    gt = {
        "source": _cpu(gt_source),
        "convergence": _cpu(gt_convergence),
        "y": _cpu(gt_y),
        "y_n": _cpu(y_n),
        "sigma": _cpu(sigma),
    }
    if gt_lens_light is not None:
        gt["lens_light"] = _cpu(gt_lens_light)
    if gt_y_source_only is not None:
        gt["y_source_only"] = _cpu(gt_y_source_only)
    if y_n_source_only is not None:
        gt["y_n_source_only"] = _cpu(y_n_source_only)
    if eval_mask is not None:
        gt["eval_mask"] = _cpu(eval_mask)
    if source_redshift is not None:
        gt["source_redshift"] = _cpu(source_redshift)
    if lens_redshift is not None:
        gt["lens_redshift"] = _cpu(lens_redshift)
    if extra_gt:
        for key, value in extra_gt.items():
            if key in gt:
                raise ValueError(f"extra_gt duplicates canonical key {key!r}")
            gt[str(key)] = _cpu(value)

    samples = {
        "source": _cpu(full_source_samples),
        "source_amp_scaled": _cpu(full_source_samples_eval),
        "convergence": _cpu(full_convergence_samples),
        "y": _cpu(full_y_samples),
        "y_source_only": _cpu(full_y_source_only_samples),
    }
    if full_lens_light_samples is not None:
        samples["lens_light"] = _cpu(full_lens_light_samples)
    if full_lens_light_samples_eval is not None:
        samples["lens_light_amp_scaled"] = _cpu(full_lens_light_samples_eval)
    if full_lens_light_likelihood_pre_psf_eval is not None:
        samples["lens_light_likelihood_pre_psf"] = _cpu(full_lens_light_likelihood_pre_psf_eval)

    bundle = {
        "meta": meta,
        "identity": identity,
        "config": config_dict,
        "gt": gt,
        "samples": samples,
    }
    if source_amplitudes is not None or lens_light_amplitudes is not None:
        bundle["amplitudes"] = {
            "amp_a": _cpu(source_amplitudes),
            "amp_b": _cpu(lens_light_amplitudes),
            "convention": (
                "samples/source and samples/lens_light are raw semantic states; "
                "samples/source_amp_scaled and samples/lens_light_amp_scaled are "
                "the canonical physical endpoint views used for evaluation; samples/y "
                "is the canonical rendered final measurement."
            ),
        }
    if mass_references is not None:
        bundle["mass_references"] = dict(mass_references)
        for key in ("gt_xy_arcsec", "reconstruction_xy_arcsec"):
            bundle["mass_references"][key] = _cpu(mass_references[key])
    validate_inference_bundle(bundle)
    return bundle


def bundle_sidecar_payload(bundle_path: Path, bundle: Mapping[str, Any]) -> Dict[str, Any]:
    info = validate_inference_bundle(bundle, path=bundle_path)
    meta = dict(bundle.get("meta", {}) or {})
    return {
        "sidecar_schema_version": SIDECAR_SCHEMA_VERSION,
        "bundle_file": Path(bundle_path).name,
        "meta": _jsonable(meta),
        "identity": {
            "sample_ids": [int(v) for v in info["sample_ids"].tolist()],
            "run_ids": [int(v) for v in info["run_ids"].tolist()],
        },
        "tensor_manifest": _tensor_manifest(bundle),
    }


def save_inference_bundle(root: Path, *, bundle: Mapping[str, Any]) -> tuple[Path, Path]:
    """Atomically persist one validated bundle and a human-readable sidecar."""

    root = Path(root)
    meta = dict(bundle.get("meta", {}) or {})
    block_tag = str(meta.get("block_tag", "")).strip()
    if not block_tag:
        raise ValueError("bundle meta.block_tag is required")
    validate_inference_bundle(bundle)
    bundle_dir = root / "bundle"
    bundle_path = bundle_dir / f"bundle_{block_tag}.pth"
    meta_path = bundle_dir / f"bundle_{block_tag}_meta.json"
    _atomic_torch_save(bundle_path, bundle)
    _atomic_write_json(meta_path, bundle_sidecar_payload(bundle_path, bundle))
    return bundle_path, meta_path


def load_inference_bundle(path: Path, *, validate: bool = True) -> dict:
    """Load one bundle on CPU and normalize historical identity fields."""

    path = Path(path)
    bundle = torch.load(str(path), map_location="cpu", weights_only=False)
    return _normalize_loaded_bundle(bundle, path, validate=validate)


def _normalize_loaded_bundle(bundle, path, *, validate=True):
    if validate:
        info = validate_inference_bundle(bundle, path=path)
    else:
        info = {"sample_ids": _coerce_identity(bundle)["sample_ids"], "run_ids": _coerce_identity(bundle)["run_ids"]}
    if "identity" not in bundle:
        bundle = dict(bundle)
        bundle["identity"] = {
            "sample_ids": info["sample_ids"],
            "run_ids": info["run_ids"],
        }
    return bundle


def load_inference_bundle_snapshot(path: Path) -> tuple[dict, dict]:
    """Hash and load the same open file, even if its path is atomically replaced."""
    path = Path(path)
    with path.open("rb") as handle:
        before = os.fstat(handle.fileno())
        hasher = hashlib.sha256()
        for block in iter(lambda: handle.read(8*1024*1024), b""):
            hasher.update(block)
        digest = hasher.hexdigest()
        handle.seek(0)
        bundle = torch.load(handle, map_location="cpu", weights_only=False)
        after = os.fstat(handle.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"bundle changed in place while being read: {path}")
    return _normalize_loaded_bundle(bundle, path), dict(path=str(path.resolve()), sha256=digest,
                                                       size_bytes=before.st_size)


def discover_inference_bundles(root: Path, pattern: Optional[str] = None) -> Tuple[Path, ...]:
    """Discover bundles, including nested large-mock chunk result directories."""

    root = Path(root)
    if pattern:
        p = Path(pattern)
        if p.is_absolute():
            if p.is_file():
                return (p,)
            return tuple(c for c in sorted(p.parent.glob(p.name)) if c.is_file())
        resolved = root / p
        if resolved.is_file():
            return (resolved,)
        if resolved.is_dir():
            return tuple(c for c in sorted(resolved.glob("bundle_*.pth")) if c.is_file())
        return tuple(c for c in sorted(root.glob(pattern)) if c.is_file())

    direct: list[Path] = []
    for sub in ("bundle", "bundles", ""):
        base = (root / sub) if sub else root
        direct = [c for c in sorted(base.glob("bundle_*.pth")) if c.is_file()]
        if direct:
            return tuple(direct)

    # Massive-mock chunks place each canonical posterior result under a child
    # directory. Recursive discovery is used only after the direct layouts fail.
    return tuple(c for c in sorted(root.glob("**/bundle/bundle_*.pth")) if c.is_file())


def _load_chunk_plan(root: Path) -> Optional[Dict[str, Any]]:
    path = Path(root) / "chunk_plan.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if str(payload.get("execution_kind", "")) != "ordinary_mock_sample_chunks":
        raise ValueError(f"unsupported chunk_plan execution_kind in {path}")
    return payload


def validate_bundle_collection(
    bundles: Sequence[Tuple[Path, Mapping[str, Any]]],
    *,
    root: Optional[Path] = None,
    coverage: str = "complete",
) -> Dict[str, Any]:
    """Validate collection compatibility, uniqueness, and optional chunk coverage."""

    if coverage not in {"complete", "available"}:
        raise ValueError("coverage must be complete or available")
    if coverage == "available" and (root is None or _load_chunk_plan(root) is None):
        raise ValueError("available coverage requires the original chunk_plan.json")
    if not bundles:
        raise ValueError("bundle collection is empty")
    infos = [validate_inference_bundle(bundle, path=path) for path, bundle in bundles]
    num_runs = {int(info["num_runs"]) for info in infos}
    if len(num_runs) != 1:
        raise ValueError(f"inconsistent num_runs across bundles: {sorted(num_runs)}")
    if any(not torch.equal(info["run_ids"], infos[0]["run_ids"]) for info in infos[1:]):
        raise ValueError("inconsistent ordered run IDs across bundles")
    config_hashes = {str(info["scientific_config_sha256"]) for info in infos}
    if len(config_hashes) != 1:
        raise ValueError(
            "bundles do not share one scientific configuration fingerprint: "
            f"{sorted(config_hashes)}"
        )

    sampling_modes = {str((bundle.get("meta", {}) or {}).get("sampling_mode", "")) for _, bundle in bundles}
    inference_modes = {
        str((bundle.get("meta", {}) or {}).get("inference_mode", (bundle.get("meta", {}) or {}).get("mode", "")))
        for _, bundle in bundles
    }
    if len(sampling_modes) != 1 or len(inference_modes) != 1:
        raise ValueError(
            f"mixed bundle modes: sampling={sorted(sampling_modes)}, inference={sorted(inference_modes)}"
        )

    all_sample_ids = torch.cat([info["sample_ids"] for info in infos], dim=0)
    unique, counts = torch.unique(all_sample_ids, return_counts=True)
    if torch.any(counts > 1):
        dup = unique[counts > 1][:10].tolist()
        raise ValueError(f"duplicate global sample IDs across bundles: {dup}")

    result = {
        "sample_count": int(all_sample_ids.numel()),
        "sample_min": int(all_sample_ids.min().item()),
        "sample_max": int(all_sample_ids.max().item()),
        "chunk_plan_validated": False,
    }
    if root is not None:
        plan = _load_chunk_plan(Path(root))
        if plan is not None:
            expected = torch.arange(
                int(plan["global_start_idx"]),
                int(plan["global_start_idx"]) + int(plan["total_images"]),
                dtype=torch.int64,
            )
            observed = torch.sort(all_sample_ids).values
            if coverage == "complete" and not torch.equal(observed, expected):
                observed_set = set(int(v) for v in observed.tolist())
                expected_set = set(int(v) for v in expected.tolist())
                missing = sorted(expected_set - observed_set)[:20]
                extra = sorted(observed_set - expected_set)[:20]
                raise ValueError(
                    "bundle collection does not match chunk_plan sample coverage: "
                    f"missing={missing}, extra={extra}"
                )
            expected_runs = int(plan["num_runs"])
            if int(next(iter(num_runs))) != expected_runs:
                raise ValueError(
                    f"bundle num_runs={next(iter(num_runs))} != chunk_plan num_runs={expected_runs}"
                )
            expected_chunks = int(plan["chunk_count"])
            if not torch.equal(infos[0]["run_ids"], torch.arange(expected_runs)):
                raise ValueError("bundle run IDs do not match the complete planned run set")
            if coverage == "complete" and len(bundles) != expected_chunks:
                raise ValueError(
                    f"bundle count={len(bundles)} != chunk_plan chunk_count={expected_chunks}"
                )
            expected_set = set(expected.tolist())
            observed_set = set(observed.tolist())
            if not observed_set <= expected_set:
                raise ValueError(f"unexpected sample IDs outside chunk_plan: {sorted(observed_set-expected_set)[:20]}")
            if coverage == "available":
                units = planned_inference_bundles(Path(root))
                by_path = {path.resolve(): unit for path, unit in units}
                for (path, _bundle), info in zip(bundles, infos):
                    unit = by_path.get(Path(path).resolve())
                    if unit is None:
                        raise ValueError(f"bundle is not a canonical planned chunk: {path}")
                    ids = torch.arange(unit["start_idx"], unit["stop_idx"])
                    if not torch.equal(info["sample_ids"], ids):
                        raise ValueError(f"bundle does not contain its complete planned chunk: {path}")
            result.update(chunk_plan_validated=True, chunk_count=len(bundles),
                expected_chunk_count=expected_chunks, expected_sample_count=len(expected),
                coverage_complete=observed_set == expected_set and len(bundles) == expected_chunks,
                missing_sample_ids=sorted(expected_set-observed_set))

    return {
        **result,
        "coverage_policy": coverage,
        "num_runs": int(next(iter(num_runs))),
        "scientific_config_sha256": next(iter(config_hashes)),
        "sampling_mode": next(iter(sampling_modes)),
        "inference_mode": next(iter(inference_modes)),
    }


def planned_inference_bundles(root: Path) -> tuple[tuple[Path, dict], ...]:
    """Resolve exact canonical paths from an internally consistent physical-chunk plan."""
    from utils.sample_chunk_execution import SampleChunkWorkUnit
    root = Path(root)
    plan = _load_chunk_plan(root)
    if plan is None:
        raise ValueError("available coverage requires chunk_plan.json")
    chunks = plan.get("chunks", [])
    if not chunks or len(chunks) != int(plan["chunk_count"]):
        raise ValueError("chunk_plan must enumerate every planned chunk")
    expected_start = int(plan["global_start_idx"])
    units, ids = [], set()
    for item in sorted(chunks, key=lambda v: int(v["start_idx"])):
        unit = SampleChunkWorkUnit(**{k: int(item[k]) for k in ("chunk_id", "start_idx", "count", "num_runs", "seed")})
        if (unit.chunk_id in ids or unit.count < 1 or unit.start_idx != expected_start
                or unit.stop_idx != int(item["stop_idx"]) or unit.num_runs != int(plan["num_runs"])):
            raise ValueError("chunk_plan has overlapping, missing or inconsistent chunk identities")
        ids.add(unit.chunk_id)
        expected_start = unit.stop_idx
        block = f"start{unit.start_idx:06d}_n{unit.count:06d}"
        units.append((root/unit.name/"bundle"/f"bundle_{block}.pth", unit.metadata()))
    if expected_start != int(plan["global_start_idx"])+int(plan["total_images"]):
        raise ValueError("chunk_plan chunks do not cover the planned population")
    return tuple(units)
