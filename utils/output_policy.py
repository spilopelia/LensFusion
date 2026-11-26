"""Resolved non-scientific output/artifact policy.

Canonical inference persistence (stage checkpoints, final-run checkpoints and
inference bundles) is owned by ``run_output``.  This module owns only optional
human-facing per-sample artifacts and trajectory recording/persistence so those
policies cannot be confused with durable scientific/recovery state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any



_LEGACY_OUTPUT_KEYS = {
    "save_samples": "artifacts.sample_previews",
    "save_final_artifacts": "artifacts.per_sample_final",
    "save_traj": "trajectory.record",
    "save_traj_raw_data": "trajectory.save_raw",
    "save_traj_video": "trajectory.save_video",
    "save_traj_video_allband_only": "trajectory.video_allband_only",
}


def _has_config_key(config: Any, name: str) -> bool:
    if config is None:
        return False
    try:
        return name in config
    except TypeError:
        return hasattr(config, name)


def _reject_legacy_output_keys(args: Any) -> None:
    present = [name for name in _LEGACY_OUTPUT_KEYS if _has_config_key(args, name)]
    if not present:
        return
    replacements = ", ".join(
        f"{name}->{_LEGACY_OUTPUT_KEYS[name]}" for name in present
    )
    raise ValueError(
        "Legacy output-policy keys are no longer supported because they can become "
        f"silent Hydra no-ops. Use the grouped policy keys instead: {replacements}"
    )


@dataclass(frozen=True)
class ArtifactSavingPolicy:
    sample_previews: bool
    per_sample_final: bool


@dataclass(frozen=True)
class TrajectorySavingPolicy:
    record: bool
    save_raw: bool
    save_video: bool
    video_allband_only: bool
    gradient_storage_mode: str
    gradient_outer_sampling: str


@dataclass(frozen=True)
class OutputArtifactPolicy:
    artifacts: ArtifactSavingPolicy
    trajectory: TrajectorySavingPolicy


def _cfg_get(config: Any, name: str, default=None):
    if config is None:
        return default
    try:
        return config.get(name, default)
    except AttributeError:
        return getattr(config, name, default)


def _resolve_gradient_policy(trajectory_cfg: Any) -> tuple[str, str]:
    gradients_cfg = _cfg_get(trajectory_cfg, "gradients", None)
    mode = str(_cfg_get(gradients_cfg, "mode", "full")).strip().lower()
    if mode not in {"off", "summary", "full"}:
        raise ValueError(
            "trajectory.gradients.mode must be one of off, summary, full; "
            f"got {mode!r}"
        )
    outer_sampling = str(_cfg_get(gradients_cfg, "outer_sampling", "all")).strip().lower()
    if outer_sampling != "all":
        raise ValueError(
            "trajectory.gradients.outer_sampling currently supports only 'all'; "
            f"got {outer_sampling!r}"
        )
    return mode, outer_sampling


def resolve_output_artifact_policy(args: Any) -> OutputArtifactPolicy:
    _reject_legacy_output_keys(args)

    artifacts_cfg = getattr(args, "artifacts", None)
    trajectory_cfg = getattr(args, "trajectory", None)

    artifacts = ArtifactSavingPolicy(
        sample_previews=bool(_cfg_get(artifacts_cfg, "sample_previews", True)),
        per_sample_final=bool(_cfg_get(artifacts_cfg, "per_sample_final", True)),
    )
    gradient_mode, gradient_outer_sampling = _resolve_gradient_policy(trajectory_cfg)
    trajectory = TrajectorySavingPolicy(
        record=bool(_cfg_get(trajectory_cfg, "record", True)),
        save_raw=bool(_cfg_get(trajectory_cfg, "save_raw", False)),
        save_video=bool(_cfg_get(trajectory_cfg, "save_video", True)),
        video_allband_only=bool(_cfg_get(trajectory_cfg, "video_allband_only", True)),
        gradient_storage_mode=gradient_mode,
        gradient_outer_sampling=gradient_outer_sampling,
    )
    if trajectory.save_raw and not trajectory.record:
        raise ValueError("trajectory.save_raw=true requires trajectory.record=true")
    if trajectory.save_video and not trajectory.record:
        raise ValueError("trajectory.save_video=true requires trajectory.record=true")
    return OutputArtifactPolicy(artifacts=artifacts, trajectory=trajectory)
