"""Reusable ordinary-mock campaign orchestration identities and paths.

Scientific mock construction remains owned by the ordinary Hydra configuration
and ``posterior_sample_multi.py``.  This module only derives workflow identities
from an already-composed config so precompute, inference and post-evaluation can
share one cache/readiness contract without duplicating scientific equations in
launchers.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import h5py
except Exception:  # pragma: no cover - production dependency, optional for docs/tools
    h5py = None

from omegaconf import OmegaConf

from utils.inference_bundle import scientific_config_sha256
from utils.mge_precompute import (
    current_phase_contract_identity_sha256,
    load_mge_fit_inputs,
    stable_json_sha256,
)
from utils.mock_host_center_audit import expected_audit_identity_sha256
from utils.mock_curation import mock_curation_contract_payload
from utils.mock_observation_curation import contract as observation_curation_contract

MOCK_CAMPAIGN_CONTRACT_VERSION = 5
MOCK_PRECOMPUTE_READY_SCHEMA_VERSION = 4

# The chunk launcher owns these at child execution time.  Public workflow
# submitters may still accept them as ordinary Hydra overrides; after composition
# they are converted into the canonical chunk arguments and removed from the
# forwarded override list.
_WORKFLOW_OWNED_OVERRIDE_PREFIXES = (
    "num_images=",
    "batch_size=",
    "num_runs=",
    "start_idx=",
    "seed=",
    "save_dir=",
    "name=",
    "run_execution.mode=",
    "run_execution.sample_chunk_child=",
    "run_execution.parallel.",
    "run_output.mode=",
    "run_output.checkpoint.",
    "trajectory.record=",
    "trajectory.save_video=",
    "trajectory.save_raw=",
    "show_eval=",
    "mock_measurement_selection.global_sample_count=",
    "mock_randomness.base_seed=",
    "mge_cache.root=",
    "mge_cache.lookup=",
    "mge_cache.policy=",
    "mock_precomputed_inputs.root=",
)


def _plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    value = _plain(value)
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _resolve_path(value: str, *, repo_root: Path) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _dataset_keys_for_path(data: Mapping[str, Any], key: str) -> list[str]:
    values: list[str] = []
    if key == "source_root":
        source_keys = data.get("source_keys")
        if isinstance(source_keys, str):
            values.append(source_keys)
        elif isinstance(source_keys, Sequence):
            values.extend(str(v) for v in source_keys)
        if bool(data.get("load_source_redshift", False)) and data.get("source_redshift_key"):
            values.append(str(data["source_redshift_key"]))
    elif key == "kappa_root":
        if data.get("kappa_key"):
            values.append(str(data["kappa_key"]))
        lens_keys = data.get("lens_light_keys")
        if isinstance(lens_keys, str):
            values.append(lens_keys)
        elif isinstance(lens_keys, Sequence):
            values.extend(str(v) for v in lens_keys)
        if bool(data.get("load_lens_redshift", False)) and data.get("lens_redshift_key"):
            values.append(str(data["lens_redshift_key"]))
    return sorted(set(values))


def dataset_identity_payload(config: Mapping[str, Any], *, repo_root: Path) -> Mapping[str, Any]:
    """Return a cheap dataset/order identity for cache/audit reuse.

    The identity is intentionally stronger than a pathname but cheaper than a
    full multi-GB content hash: absolute path, size, nanosecond mtime and the
    configured HDF5 dataset shapes/dtypes are recorded.  Rewriting/reordering a
    maintained HDF5 therefore invalidates the precompute/audit certificate under
    normal filesystem semantics.  Copying the same data to a different path is
    treated conservatively as a new dataset identity.
    """

    data = _mapping(config.get("data", {}), name="data")
    files: dict[str, Any] = {}
    for key, raw in sorted(data.items()):
        if raw in (None, "") or not isinstance(raw, str):
            continue
        if not (str(key).endswith("_root") or str(key).endswith("_path")):
            continue
        path = _resolve_path(raw, repo_root=repo_root)
        entry: dict[str, Any] = {"path": str(path), "exists": path.is_file()}
        if path.is_file():
            stat = path.stat()
            entry.update({"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
            configured_keys = _dataset_keys_for_path(data, str(key))
            if configured_keys and path.suffix.lower() in {".h5", ".hdf5"} and h5py is not None:
                h5_meta: dict[str, Any] = {}
                with h5py.File(path, "r") as handle:
                    for dataset_key in configured_keys:
                        if dataset_key not in handle:
                            h5_meta[dataset_key] = {"missing": True}
                            continue
                        obj = handle[dataset_key]
                        h5_meta[dataset_key] = {
                            "shape": [int(v) for v in obj.shape],
                            "dtype": str(obj.dtype),
                        }
                entry["hdf5"] = h5_meta
        files[str(key)] = entry
    return {"data_config": _plain(data), "files": files}


def resolve_mock_randomness_base_seed(config: Mapping[str, Any]) -> int:
    randomness = _mapping(config.get("mock_randomness", {}), name="mock_randomness")
    value = randomness.get("base_seed")
    if value is None:
        value = config.get("seed", 0)
    return int(value)


def resolved_config_sha256(config: Mapping[str, Any]) -> str:
    """Hash a fully composed workflow config for submission/job drift checks."""

    return stable_json_sha256(_plain(_mapping(config, name="config")))


def materialization_contract_payload(
    config: Mapping[str, Any], *, repo_root: Path
) -> Mapping[str, Any]:
    config = _mapping(config, name="config")
    total_images = int(config.get("num_images", 0))
    if total_images < 1:
        raise ValueError(f"num_images must be positive, got {total_images}")
    randomness = dict(_mapping(config.get("mock_randomness", {}), name="mock_randomness"))
    if str(randomness.get("policy", "")) != "cpu_per_sample_v1":
        raise ValueError(
            "generic mock precompute requires mock_randomness.policy=cpu_per_sample_v1 "
            "so physical sample identity is independent of execution chunking"
        )
    randomness["base_seed"] = resolve_mock_randomness_base_seed(config)
    selection = dict(
        _mapping(config.get("mock_measurement_selection", {}), name="mock_measurement_selection")
    )
    if not bool(selection.get("enabled", False)):
        raise ValueError("generic mock precompute requires mock_measurement_selection.enabled=true")
    selection["global_sample_count"] = total_images
    task = _mapping(config.get("task", {}), name="task")
    operator = dict(_mapping(task.get("operator", {}), name="task.operator"))
    # Execution device is scheduler/runtime policy. CPU materialization pins it at
    # child launch time, while the same physical mock/MGE inputs remain reusable
    # by CUDA inference. It therefore must not alter scientific precompute identity.
    operator.pop("device", None)
    # Physical GT amplitudes have separate source_gt_amp*/lens_light_gt_amp* keys.
    # Latent scalar initialization, fitting and MGE recipes do not construct data.
    operator.pop("amplitudes", None)
    for key in ("lens_light_regularizer_mge_source_mode", "lens_light_regularizer_mge_arc_exclusion_scope"):
        operator.pop(key, None)
    regs = operator.get("regularizers")
    if isinstance(regs, Mapping):
        operator["regularizers"] = {group: [{key: value for key, value in reg.items()
            if not key.startswith("ellipse_mge_profile_") and key not in {
                "weight", "stage_weight", "schedule", "ellipse_moments_cache", "ellipse_print_moments",
                "ellipse_save_diagnostic", "mask_save_diagnostic"}}
            for reg in entries] for group, entries in regs.items()}
    return {
        "contract_version": MOCK_CAMPAIGN_CONTRACT_VERSION,
        "total_images": total_images,
        "mock_randomness": _plain(randomness),
        "mock_measurement_selection": _plain(selection),
        "mock_population": _plain(config.get("mock_population")),
        "mock_noise": _plain(config.get("mock_noise")),
        # Human-reviewed lens-row/family decisions are scientific state.  Hash
        # the registry contents rather than only its path so a review change
        # creates a new immutable precompute version.
        "mock_precompute_curation": mock_curation_contract_payload(
            config, repo_root=repo_root
        ),
        # Light-centre peak-search policy is scientific materialization state,
        # independent of the reviewed registry content.
        "mock_light_center": _plain(config.get("mock_light_center")),
        "mock_observation_center_curation": observation_curation_contract(config, repo_root=repo_root),
        # Keep unknown physical operator settings conservatively. Declared raw
        # MGE, scalar-reference and inference-only fields are excluded above.
        "operator": _plain(operator),
        "dataset_identity": dataset_identity_payload(config, repo_root=repo_root),
    }


def materialization_contract_sha256(config: Mapping[str, Any], *, repo_root: Path) -> str:
    return stable_json_sha256(materialization_contract_payload(config, repo_root=repo_root))


def inference_contract_sha256(
    config: Mapping[str, Any], *, materialization_sha256: str
) -> str:
    config = _mapping(config, name="config")
    repro = _plain(_mapping(config.get("reproducibility", {}), name="reproducibility"))
    payload = {
        "contract_version": MOCK_CAMPAIGN_CONTRACT_VERSION,
        "scientific_config_sha256": scientific_config_sha256(config),
        "materialization_contract_sha256": str(materialization_sha256),
        "num_images": int(config.get("num_images", 0)),
        "batch_size": int(config.get("batch_size", 0)),
        "num_runs": int(config.get("num_runs", 0)),
        "seed": int(config.get("seed", 0)),
        # The bundle scientific hash intentionally treats RNG-stream ownership as
        # execution provenance; inference result namespaces should still separate
        # different stochastic execution policies.
        "inference_randomness": repro.get("inference_randomness"),
    }
    return stable_json_sha256(payload)


def forwarded_hydra_overrides(overrides: Iterable[str]) -> list[str]:
    out: list[str] = []
    for value in overrides:
        text = str(value)
        normalized = text.lstrip("+")
        if any(normalized.startswith(prefix) for prefix in _WORKFLOW_OWNED_OVERRIDE_PREFIXES):
            continue
        out.append(text)
    return out


@dataclass(frozen=True)
class MockCampaign:
    total_images: int
    inference_batch_size: int
    num_runs: int
    base_seed: int
    campaign_root: Path
    materialization_sha256: str
    inference_sha256: str
    precompute_root: Path
    precompute_version_root: Path
    materialized_root: Path
    mge_cache_root: Path
    audit_root: Path
    generation_root: Path
    generation_sha256: str
    operator_config: Mapping[str, Any]
    ready_path: Path
    review_required_path: Path
    inference_root: Path
    full_reference_config: Mapping[str, Any] | None = None

    @property
    def materialization_tag(self) -> str:
        return self.materialization_sha256[:12]

    @property
    def inference_tag(self) -> str:
        return self.inference_sha256[:12]


def resolve_mock_campaign(config: Mapping[str, Any], *, repo_root: Path) -> MockCampaign:
    config = _mapping(config, name="config")
    total_images = int(config.get("num_images", 0))
    batch_size = int(config.get("batch_size", 0))
    num_runs = int(config.get("num_runs", 0))
    if total_images < 1 or batch_size < 1 or batch_size > total_images or num_runs < 1:
        raise ValueError(
            "mock workflow requires 1 <= batch_size <= num_images and num_runs >= 1; "
            f"got num_images={total_images}, batch_size={batch_size}, num_runs={num_runs}"
        )
    save_dir = _resolve_path(str(config.get("save_dir", "./results")), repo_root=repo_root)
    name = str(config.get("name", "")).strip()
    if not name or name == "demo":
        raise ValueError(
            "generic mock workflow requires a config-owned non-default name so campaign outputs "
            "do not collide"
        )
    campaign_root = (save_dir / name).resolve()
    materialization_sha = materialization_contract_sha256(config, repo_root=repo_root)
    inference_sha = inference_contract_sha256(
        config, materialization_sha256=materialization_sha
    )
    precompute_root = campaign_root / "precompute"
    version_root = precompute_root / "versions" / materialization_sha[:12]
    from forward_operator import get_operator
    from forward_operator.mge_cache_contracts import build_operator_mge_phase_contracts
    from utils.mock_host_center_audit import audit_identity_sha256, DEFAULT_ALIGNMENT_THRESHOLD_PIXELS
    operator_config = dict(_mapping(config["task"]["operator"], name="task.operator"))
    operator_config["device"] = "cpu"
    contracts, source_mode = build_operator_mge_phase_contracts(get_operator(**operator_config))
    revision = config.get("mge_cache", {}).get("generation_revision", 0)
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise ValueError("mge_cache.generation_revision must be a nonnegative integer")
    from utils.mock_full_reference import resolve_precompute_reference_config
    full_reference_config = resolve_precompute_reference_config(config)
    if not full_reference_config and any(
        reg.get("mode") == "pointwise_mge"
        for reg in operator_config.get("regularizers", {}).get("image_plane", [])
    ):
        raise ValueError("pointwise_mge mock campaigns require an enabled full lens-light reference")
    generation_sha = stable_json_sha256({"schema": "mock-mge-generation-v1", "revision": revision,
        "materialization_sha256": materialization_sha, "phase_contracts": contracts,
        **({"full_reference": full_reference_config, "regularizer_geometry_source": "full_reference"} if full_reference_config else {}),
        "source_mode": source_mode, "audit_contract": audit_identity_sha256(
            materialization_sha256=materialization_sha, mge_sha256="generation-contract",
            threshold=DEFAULT_ALIGNMENT_THRESHOLD_PIXELS)})
    generation_root = version_root / "generations" / generation_sha[:16]
    inference_sha = stable_json_sha256({"inference": inference_sha, "generation": generation_sha})
    return MockCampaign(
        total_images=total_images,
        inference_batch_size=batch_size,
        num_runs=num_runs,
        base_seed=resolve_mock_randomness_base_seed(config),
        campaign_root=campaign_root,
        materialization_sha256=materialization_sha,
        inference_sha256=inference_sha,
        precompute_root=precompute_root,
        precompute_version_root=version_root,
        materialized_root=version_root / "materialized",
        mge_cache_root=generation_root / "mge_cache",
        audit_root=generation_root / "precompute_audit",
        generation_root=generation_root,
        generation_sha256=generation_sha,
        operator_config=operator_config,
        full_reference_config=full_reference_config,
        ready_path=generation_root / "READY.json",
        review_required_path=generation_root / "REVIEW_REQUIRED.json",
        inference_root=campaign_root / "inference" / inference_sha[:12],
    )



def materialized_bundle_paths(root: Path) -> tuple[Path, ...]:
    paths = tuple(sorted(Path(root).expanduser().resolve().rglob("mge_fit_inputs.pt")))
    if not paths:
        raise FileNotFoundError(f"no mge_fit_inputs.pt bundles found under {root}")
    return paths


def materialized_selection_index(
    root: Path,
    *,
    sample_ids: set[int] | None = None,
) -> dict[int, tuple[Path, dict[str, Any]]]:
    """Index global samples from materialized selection manifests.

    The index is intentionally independent of materialization chunk size or
    scheduler topology.  It is therefore suitable for cross-generation review
    tools that compare historical 250-wide mock5000 bundles with current
    generic 100-wide (or otherwise configured) bundles.  The sibling
    ``mge_fit_inputs.pt`` is required, and duplicate global IDs are rejected.
    """

    materialized_root = Path(root).expanduser().resolve()
    wanted = None if sample_ids is None else {int(value) for value in sample_ids}
    manifests = sorted(materialized_root.rglob("mock_measurement_selection.json"))
    if not manifests:
        raise FileNotFoundError(
            f"no mock_measurement_selection.json manifests found under {materialized_root}"
        )

    result: dict[int, tuple[Path, dict[str, Any]]] = {}
    for manifest_path in manifests:
        bundle_path = manifest_path.parent / "mge_fit_inputs.pt"
        if not bundle_path.is_file():
            continue
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = payload.get("records", []) if isinstance(payload, Mapping) else []
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, Mapping):
                continue
            sample_id = None
            for key in ("experiment_sample_id", "global_sample_index", "global_sample_id"):
                if record.get(key) is not None:
                    sample_id = int(record[key])
                    break
            if sample_id is None or (wanted is not None and sample_id not in wanted):
                continue
            if sample_id in result:
                raise RuntimeError(
                    f"sample {sample_id} appears in multiple materialized selection manifests: "
                    f"{result[sample_id][0]} and {bundle_path}"
                )
            result[sample_id] = (bundle_path, dict(record))

    if wanted is not None:
        missing = sorted(wanted - set(result))
        if missing:
            raise FileNotFoundError(
                "selected samples could not be resolved from materialization selection manifests: "
                f"{missing}"
            )
    return result


def resolve_materialized_sample_bundle(root: Path, sample_id: int) -> Path:
    """Resolve one global sample to its materialized bundle without chunk-size assumptions."""

    index = materialized_selection_index(root, sample_ids={int(sample_id)})
    return index[int(sample_id)][0]


def validate_materialized_bundle(
    path: Path,
    *,
    expected_start: int | None = None,
    expected_count: int | None = None,
) -> tuple[Mapping[str, Any], tuple[int, ...]]:
    """Validate one canonical materialized MGE-input bundle.

    This is the per-chunk counterpart of :func:`validate_materialized_coverage`
    and is intentionally independent of launcher/Slurm completion markers.  A
    worker may therefore reuse a scientifically complete bundle produced by an
    earlier serial precompute topology while still rejecting a partial/corrupt
    bundle left by cancellation.
    """

    bundle_path = Path(path).expanduser().resolve()
    payload = load_mge_fit_inputs(bundle_path)
    values = payload.get("global_sample_indices")
    if values is None:
        raise ValueError(f"materialized bundle lacks global_sample_indices: {bundle_path}")
    if hasattr(values, "tolist"):
        values = values.tolist()
    chunk_ids = tuple(int(v) for v in list(values))
    declared_count = int(payload.get("num_images", len(chunk_ids)))
    declared_start = int(payload.get("start_idx", chunk_ids[0] if chunk_ids else -1))
    if declared_count != len(chunk_ids):
        raise RuntimeError(
            f"materialized bundle count mismatch in {bundle_path}: "
            f"declared={declared_count} actual={len(chunk_ids)}"
        )
    if chunk_ids and list(chunk_ids) != list(range(declared_start, declared_start + declared_count)):
        raise RuntimeError(
            f"materialized bundle global IDs are not its declared contiguous range: {bundle_path}"
        )
    if expected_start is not None and declared_start != int(expected_start):
        raise RuntimeError(
            f"materialized bundle start mismatch in {bundle_path}: "
            f"expected={int(expected_start)} actual={declared_start}"
        )
    if expected_count is not None and declared_count != int(expected_count):
        raise RuntimeError(
            f"materialized bundle size mismatch in {bundle_path}: "
            f"expected={int(expected_count)} actual={declared_count}"
        )
    return payload, chunk_ids


def validate_materialized_coverage(
    root: Path,
    *,
    expected_samples: int,
    start_index: int = 0,
) -> tuple[Path, ...]:
    """Validate exact global-ID coverage for canonical materialized MGE inputs."""

    if expected_samples <= 0:
        raise ValueError("expected_samples must be positive")
    if start_index < 0:
        raise ValueError("start_index must be non-negative")
    paths = materialized_bundle_paths(root)
    ids: list[int] = []
    for path in paths:
        _payload, chunk_ids = validate_materialized_bundle(path)
        ids.extend(chunk_ids)

    expected = list(range(start_index, start_index + expected_samples))
    if len(ids) != expected_samples or sorted(ids) != expected:
        counts = Counter(ids)
        missing = sorted(set(expected) - set(ids))[:20]
        duplicates = sorted(value for value, count in counts.items() if count > 1)[:20]
        unexpected = sorted(set(ids) - set(expected))[:20]
        raise RuntimeError(
            "materialized mock coverage is incomplete/duplicated: "
            f"rows={len(ids)} expected={expected_samples} missing_head={missing} "
            f"duplicate_head={duplicates} unexpected_head={unexpected}"
        )
    return paths


def current_mge_phase_contract_identity_sha256(materialized_root: Path, *, cache_root: Path | None = None) -> str:
    first = load_mge_fit_inputs(materialized_bundle_paths(materialized_root)[0])
    if cache_root is not None:
        from utils.mge_cache_generation import effective_fit_payload
        first = effective_fit_payload(first, cache_root)
    return current_phase_contract_identity_sha256(first)


def load_ready(path: Path) -> Mapping[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"mock precompute READY file is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", -1)) != MOCK_PRECOMPUTE_READY_SCHEMA_VERSION:
        raise RuntimeError(
            f"unsupported mock precompute READY schema {payload.get('schema_version')!r}: {path}"
        )
    if payload.get("status") != "ready":
        raise RuntimeError(f"mock precompute is not ready: status={payload.get('status')!r}")
    return payload


def validate_ready(campaign: MockCampaign, *, ready_path: Path | None = None) -> Mapping[str, Any]:
    payload = load_ready(campaign.ready_path if ready_path is None else ready_path)
    expected = {
        "generation_sha256": campaign.generation_sha256,
        "materialization_contract_sha256": campaign.materialization_sha256,
        "sample_count": campaign.total_images,
        "mock_randomness_base_seed": campaign.base_seed,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(
                f"mock precompute READY mismatch for {key}: expected {value!r}, "
                f"got {payload.get(key)!r}. Re-run precompute for the current config."
            )
    if Path(str(payload.get("mge_cache_root", ""))).resolve() != campaign.mge_cache_root.resolve():
        raise RuntimeError("mock precompute READY points to a different MGE cache root")
    if Path(str(payload.get("materialized_root", ""))).resolve() != campaign.materialized_root.resolve():
        raise RuntimeError("mock precompute READY points to a different materialized root")

    current_phase_contract_identity = current_mge_phase_contract_identity_sha256(
        campaign.materialized_root, cache_root=campaign.mge_cache_root
    )
    if payload.get("mge_phase_contract_identity_sha256") != current_phase_contract_identity:
        raise RuntimeError(
            "mock precompute READY was produced by a different current MGE fit/reference "
            "contract; re-run precompute so stale phases can be refreshed"
        )

    current_mge_sha = mge_index_sha256(campaign.mge_cache_root)
    if payload.get("mge_index_sha256") != current_mge_sha:
        raise RuntimeError(
            "mock precompute READY MGE index no longer matches the current cache; "
            "re-run precompute so cache validation/audit can be refreshed"
        )
    audit = payload.get("precompute_audit")
    if not isinstance(audit, Mapping) or audit.get("status") != "pass":
        raise RuntimeError("mock precompute READY has no passing multi-domain audit certificate")
    certificate_raw = audit.get("certificate")
    if not certificate_raw:
        raise RuntimeError("mock precompute READY does not name its multi-domain audit certificate")
    certificate_path = Path(str(certificate_raw)).expanduser().resolve()
    if not certificate_path.is_file():
        raise RuntimeError(f"mock precompute audit certificate is missing: {certificate_path}")
    certificate = json.loads(certificate_path.read_text(encoding="utf-8"))
    if certificate.get("status") != "pass":
        raise RuntimeError(f"mock precompute audit certificate is not passing: {certificate_path}")
    if certificate.get("materialization_contract_sha256") != campaign.materialization_sha256:
        raise RuntimeError("mock precompute audit certificate belongs to another materialization")
    if certificate.get("mge_index_sha256") != current_mge_sha:
        raise RuntimeError("mock precompute audit certificate belongs to another MGE index")

    first_payload = load_mge_fit_inputs(materialized_bundle_paths(campaign.materialized_root)[0])
    expected_audit_identity = expected_audit_identity_sha256(
        first_payload,
        materialization_sha256=campaign.materialization_sha256,
        mge_sha256=current_mge_sha,
    )
    if audit.get("audit_identity_sha256") != expected_audit_identity:
        raise RuntimeError(
            "mock precompute READY precompute audit identity is stale for the current "
            "audit algorithm/repair contract; re-run precompute"
        )
    if certificate.get("audit_identity_sha256") != expected_audit_identity:
        raise RuntimeError(
            "mock precompute audit certificate is stale for the current audit "
            "algorithm/repair contract"
        )
    from utils.mge_cache_generation import validate_inventory
    inventory = payload.get("content_inventory")
    if not isinstance(inventory, Mapping) or not inventory:
        raise RuntimeError("READY lacks certified input/result contents")
    validate_inventory(campaign, inventory)
    return payload


def mge_index_sha256(cache_root: Path) -> str:
    from utils.mge_cache_index import load_mge_cache_index

    index = load_mge_cache_index(cache_root)
    samples = [
        {
            "global_sample_index": int(sample_id),
            "regularizer_cache_key": row.get("regularizer_cache_key"),
            "amplitude_cache_key": row.get("amplitude_cache_key"),
            **({"observation_center": row["observation_center"]} if "observation_center" in row else {}),
        }
        for sample_id, row in sorted(index.samples.items())
    ]
    manifests: list[dict[str, Any]] = []
    for path in index.manifest_paths:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        phase_identity: dict[str, Any] = {}
        for phase in ("regularizer", "amplitude"):
            record = dict((manifest.get("phases", {}) or {}).get(phase, {}) or {})
            current = {
                "cache_schema": record.get("cache_schema"),
                "fit_contract_sha256": record.get("fit_contract_sha256"),
                "input_fingerprint": record.get("input_fingerprint"),
            }
            if phase == "amplitude":
                current.update(
                    {
                        "reference_policy": record.get("reference_policy"),
                        "reference_contract_sha256": record.get("reference_contract_sha256"),
                    }
                )
            phase_identity[phase] = current
        manifests.append(
            {
                "start_idx": int(manifest.get("start_idx", -1)),
                "num_images": int(manifest.get("num_images", -1)),
                "phases": phase_identity,
            }
        )
    return stable_json_sha256(
        {
            "fit_contract_sha256": dict(index.fit_contract_sha256),
            "manifests": manifests,
            "samples": samples,
        }
    )


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(payload), indent=2, sort_keys=True) + "\n"
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
