"""Runtime reproducibility helpers.

These helpers make pseudo-random inference streams explicit without claiming
bitwise deterministic CUDA execution.  Strong-lensing gradients use CUDA
operations such as grid_sample whose backward kernels may remain
nondeterministic even when cuDNN convolution selection is deterministic.
"""
from __future__ import annotations

import hashlib
import random

import numpy as np
import torch

_MAX_NUMPY_SEED = 2**32 - 1


def _validate_seed(seed: int) -> int:
    value = int(seed)
    if value < 0 or value > _MAX_NUMPY_SEED:
        raise ValueError(
            f"seed must be in [0, {_MAX_NUMPY_SEED}] so Python/NumPy/Torch "
            f"can share one explicit seed; got {seed!r}"
        )
    return value


def seed_all(seed: int, *, cuda_all_devices: bool = True) -> int:
    """Reset Python, NumPy, CPU Torch and CUDA Torch RNGs to ``seed``.

    ``cuda_all_devices=True`` preserves the historical single-process behavior.
    One-process-per-GPU execution sets it to ``False`` so a worker seeds only
    its already-selected current CUDA device instead of touching generators on
    GPUs owned by other workers.
    """
    value = _validate_seed(seed)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        if bool(cuda_all_devices):
            torch.cuda.manual_seed_all(value)
        else:
            torch.cuda.manual_seed(value)
    return value


def derive_inference_run_seed(base_seed: int, run_id: int) -> int:
    """Derive a stable, independently reproducible inference seed per run."""
    base = _validate_seed(base_seed)
    run = int(run_id)
    if run < 0:
        raise ValueError(f"run_id must be non-negative, got {run_id!r}")
    payload = f"strong-lensing-sampling|inference|{base}|{run}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**32)


INFERENCE_RANDOMNESS_POLICIES = {
    "legacy_continuous_stream",
    "stage_keyed_v1",
}


def resolve_inference_randomness_policy(config) -> str:
    """Resolve the DAPS→PnP-DM stochastic-stage ownership policy.

    ``legacy_continuous_stream`` preserves historical behavior: PnP-DM
    continues whatever global RNG state remains after DAPS.

    ``stage_keyed_v1`` keeps the historical per-run DAPS seed but derives the
    PnP-DM seed deterministically from that run seed and the stage name.  A
    completed DAPS endpoint can therefore resume PnP-DM without depending on
    saved CUDA-generator topology or on diagnostic RNG consumption between
    stages.
    """
    if config is None:
        policy = "stage_keyed_v1"
    elif isinstance(config, dict):
        nested = config.get("inference_randomness", config)
        if isinstance(nested, dict):
            policy = nested.get("policy", "stage_keyed_v1")
        else:
            policy = getattr(nested, "policy", "stage_keyed_v1")
    else:
        nested = getattr(config, "inference_randomness", config)
        policy = getattr(nested, "policy", "stage_keyed_v1")
    policy = str(policy or "stage_keyed_v1").strip().lower()
    if policy not in INFERENCE_RANDOMNESS_POLICIES:
        raise ValueError(
            "reproducibility.inference_randomness.policy must be one of "
            f"{sorted(INFERENCE_RANDOMNESS_POLICIES)}, got {policy!r}"
        )
    return policy


def derive_inference_stage_seed(run_seed: int, stage: str) -> int:
    """Derive one stable stochastic stream identity for an inference stage.

    DAPS intentionally keeps using ``run_seed`` directly for backward
    compatibility.  The derived stage seed is currently used at the PnP-DM
    boundary, where deterministic identity is more robust than serializing the
    incidental post-DAPS CUDA generator state.
    """
    base = _validate_seed(run_seed)
    stage_name = str(stage).strip().lower()
    if not stage_name:
        raise ValueError("stage must be a non-empty string")
    payload = (
        f"strong-lensing-sampling|inference-stage|{base}|{stage_name}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**32)


def derive_auxiliary_seed(base_seed: int, purpose: str, index: int = 0) -> int:
    """Derive a deterministic RNG seed for an auxiliary inference operation.

    Auxiliary stochastic diagnostics/reference constructions must not consume
    the production DAPS -> PnPDM RNG stream.  This helper derives an independent
    seed from the already-resolved per-run inference seed plus a semantic
    purpose string and non-negative index.
    """
    base = _validate_seed(base_seed)
    purpose_text = str(purpose).strip()
    if not purpose_text:
        raise ValueError("purpose must be a non-empty string")
    idx = int(index)
    if idx < 0:
        raise ValueError(f"index must be non-negative, got {index!r}")
    payload = (
        f"strong-lensing-sampling|auxiliary|{base}|{purpose_text}|{idx}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**32)




MOCK_RANDOMNESS_POLICIES = {"legacy_device_stream", "cpu_per_sample_v1"}


def resolve_mock_randomness_policy(config) -> str:
    """Resolve the synthetic-mock construction RNG policy.

    ``legacy_device_stream`` preserves historical device-local Torch streams.
    ``cpu_per_sample_v1`` derives one CPU Torch stream per global physical
    sample and semantic purpose. For a fixed scientific base seed this makes
    mock construction independent of CUDA RNG implementation and chunk
    partition. Maintained large campaigns pin that seed explicitly through
    ``mock_randomness.base_seed``; inference-stage RNG is deliberately outside
    this policy.
    """
    if config is None:
        policy = "legacy_device_stream"
    elif isinstance(config, dict):
        policy = config.get("policy", "legacy_device_stream")
    else:
        policy = getattr(config, "policy", "legacy_device_stream")
    policy = str(policy or "legacy_device_stream").strip().lower()
    if policy not in MOCK_RANDOMNESS_POLICIES:
        raise ValueError(
            "mock_randomness.policy must be one of "
            f"{sorted(MOCK_RANDOMNESS_POLICIES)}, got {policy!r}"
        )
    return policy


def resolve_mock_randomness_base_seed(config, *, fallback_seed: int) -> int:
    """Resolve the immutable scientific seed for per-sample mock construction.

    ``mock_randomness.base_seed`` decouples the physical mock realization from
    the process/chunk seed used to schedule inference.  When it is omitted we
    preserve historical behavior by falling back to ``args.seed``.  Maintained
    large campaigns should set the field explicitly so changing logical chunk
    size does not change source/lens amplitudes or observation-like noise for a
    fixed global sample ID.
    """

    if config is None:
        value = fallback_seed
    elif isinstance(config, dict):
        value = config.get("base_seed", None)
        if value is None:
            value = fallback_seed
    else:
        value = getattr(config, "base_seed", None)
        if value is None:
            value = fallback_seed
    return _validate_seed(int(value))


def cpu_per_sample_uniform(
    *,
    base_seed: int,
    purpose: str,
    global_sample_indices,
    sample_shape=(),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw deterministic CPU uniforms keyed by global physical sample ID."""
    indices = [int(v) for v in global_sample_indices]
    shape = tuple(int(v) for v in sample_shape)
    rows = []
    for index in indices:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(derive_auxiliary_seed(base_seed, purpose, index))
        rows.append(torch.rand(shape, generator=generator, device="cpu", dtype=dtype))
    if not rows:
        return torch.empty((0, *shape), device="cpu", dtype=dtype)
    return torch.stack(rows, dim=0)


def cpu_per_sample_standard_normal(
    *,
    base_seed: int,
    purpose: str,
    global_sample_indices,
    sample_shape,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw deterministic CPU standard normals keyed by global sample ID."""
    indices = [int(v) for v in global_sample_indices]
    shape = tuple(int(v) for v in sample_shape)
    rows = []
    for index in indices:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(derive_auxiliary_seed(base_seed, purpose, index))
        rows.append(torch.randn(shape, generator=generator, device="cpu", dtype=dtype))
    if not rows:
        return torch.empty((0, *shape), device="cpu", dtype=dtype)
    return torch.stack(rows, dim=0)

def configure_runtime_reproducibility(
    *,
    cudnn_deterministic: bool,
    cudnn_benchmark: bool,
) -> dict:
    """Configure the explicit cuDNN reproducibility/performance controls.

    Both cuDNN switches are explicit inputs so controlled runtime experiments can
    isolate deterministic-kernel selection from cuDNN autotuning.  Production
    defaults remain ``deterministic=True`` and ``benchmark=False`` in the Hydra
    config.  We intentionally do not call
    ``torch.use_deterministic_algorithms(True)`` because the production CUDA
    lensing path contains operations without deterministic backward kernels.
    """
    torch.backends.cudnn.deterministic = bool(cudnn_deterministic)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    return {
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "strict_deterministic_algorithms": False,
    }
