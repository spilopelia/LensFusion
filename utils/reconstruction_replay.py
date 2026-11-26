"""Preparation helpers for reconstruction-reference replay inference."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import torch

from utils.pixel_validity import attach_measurement_context
from utils.gt_substructure import apply_gt_substructure, substructure_enabled
from forward_operator.lensed_source_masks import LensedSourceMaskBundle
from utils.synthetic_lensed_source_masks import build_materialized_lensed_source_mask_bundle
from utils.replay_noise import (
    EMPIRICAL_SIGNAL_GAUSSIAN,
    REFERENCE_FIXED,
    build_empirical_replay_sigma,
    sigma_summary_by_band,
)


def _stable_replay_identity_seed(base_seed: int, replay_identity, *, purpose: str) -> int:
    payload = json.dumps(
        {
            "base_seed": int(base_seed),
            "replay_identity": str(replay_identity),
            "purpose": str(purpose),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)




_REPLAY_REALIZATION_SCHEMA_VERSION = 2
_REPLAY_REALIZATION_TENSOR_FIELDS = (
    "source",
    "convergence",
    "lens_light",
    "y",
    "y_n",
    "sigma",
    "eval_mask",
    "source_redshift",
    "lens_redshift",
    "y_source_only",
    "y_control",
    "y_control_source_only",
    "source_amplitude",
    "lens_light_amplitude",
    "reference_source_amplitude",
    "reference_lens_light_amplitude",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cpu_tensor_or_none(value):
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError(f"Replay realization fields must be tensors or None, got {type(value)!r}.")
    return value.detach().cpu().contiguous()


def save_reconstruction_replay_realization(output_dir, replay: Dict[str, Any]) -> Dict[str, Any]:
    """Persist one prepared replay batch for post-evaluation and reproducibility."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": _REPLAY_REALIZATION_SCHEMA_VERSION,
        "meta": dict(replay.get("meta", {})),
        "tensors": {
            name: _cpu_tensor_or_none(replay.get(name))
            for name in _REPLAY_REALIZATION_TENSOR_FIELDS
        },
        "lensed_source_mask_bundle": (
            None
            if replay.get("lensed_source_mask_bundle") is None
            else replay["lensed_source_mask_bundle"].state_dict()
        ),
    }
    tensor_path = output / "tensors.pt"
    temporary_tensor_path = output / ".tensors.pt.tmp"
    torch.save(payload, temporary_tensor_path)
    temporary_tensor_path.replace(tensor_path)

    substructure_metadata = payload["meta"].get("substructure")
    einstein_radius_summary = None
    if isinstance(substructure_metadata, dict) and bool(
        substructure_metadata.get("enabled", False)
    ):
        required_er_keys = (
            "einstein_radius_primary_center_policy",
            "host_center_yx_kappa",
            "host_einstein_radius_fixed_host_center_arcsec",
            "injected_einstein_radius_fixed_host_center_arcsec",
            "delta_einstein_radius_fixed_host_center_arcsec",
            "fractional_delta_einstein_radius_fixed_host_center",
            "host_einstein_radius_auto_center_arcsec",
            "injected_einstein_radius_auto_center_arcsec",
        )
        missing_er_keys = [
            key for key in required_er_keys if key not in substructure_metadata
        ]
        if missing_er_keys:
            raise ValueError(
                "Enabled replay substructure metadata is missing Einstein-radius fields: %s"
                % missing_er_keys
            )
        einstein_radius_summary = {
            key: substructure_metadata[key] for key in required_er_keys
        }

    manifest = {
        "schema_version": _REPLAY_REALIZATION_SCHEMA_VERSION,
        "tensor_file": tensor_path.name,
        "tensor_sha256": _sha256_file(tensor_path),
        "reference_root": payload["meta"].get("reference_root"),
        "reference_origin": payload["meta"].get("reference_origin"),
        "replay_arc_mask_policy": payload["meta"].get("replay_arc_mask_policy"),
        "reference_experiment_name": payload["meta"].get("reference_experiment_name"),
        "reference_run_id": payload["meta"].get("reference_run_id"),
        "reference_sample_ids": payload["meta"].get("reference_sample_ids_by_instance"),
        "replay_sample_ids": payload["meta"].get("replay_sample_ids"),
        "reference_batch_policy": payload["meta"].get("reference_batch_policy"),
        "noise_realization_policy": payload["meta"].get("noise_realization_policy"),
        "replay_noise_model": payload["meta"].get("replay_noise_model", "reference_fixed"),
        "replay_noise_calibration": payload["meta"].get("replay_noise_calibration"),
        "noise_sigma_scale": payload["meta"].get("noise_sigma_scale", 1.0),
        "substructure_enabled": bool(payload["meta"].get("substructure_enabled", False)),
        "substructure_einstein_radius": einstein_radius_summary,
        "synthetic_mask_bundle_present": payload["lensed_source_mask_bundle"] is not None,
        "tensor_shapes": {
            name: None if value is None else [int(v) for v in value.shape]
            for name, value in payload["tensors"].items()
        },
    }
    manifest_path = output / "manifest.json"
    temporary_manifest_path = output / ".manifest.json.tmp"
    temporary_manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary_manifest_path.replace(manifest_path)
    return manifest


def load_reconstruction_replay_realization(input_dir, *, operator) -> Dict[str, Any]:
    """Load and validate a previously materialized replay batch."""

    input_path = Path(input_dir)
    manifest_path = input_path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Replay realization manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if int(manifest.get("schema_version", -1)) != _REPLAY_REALIZATION_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported replay realization schema_version="
            f"{manifest.get('schema_version')!r}; expected {_REPLAY_REALIZATION_SCHEMA_VERSION}."
        )
    tensor_path = input_path / str(manifest.get("tensor_file", "tensors.pt"))
    if not tensor_path.is_file():
        raise FileNotFoundError(f"Replay realization tensor payload not found: {tensor_path}")
    expected_hash = str(manifest.get("tensor_sha256", ""))
    actual_hash = _sha256_file(tensor_path)
    if not expected_hash or actual_hash != expected_hash:
        raise ValueError(
            f"Replay realization tensor hash mismatch for {tensor_path}: "
            f"expected={expected_hash!r}, actual={actual_hash!r}."
        )
    payload = torch.load(tensor_path, map_location="cpu", weights_only=False)
    if int(payload.get("schema_version", -1)) != _REPLAY_REALIZATION_SCHEMA_VERSION:
        raise ValueError("Replay realization tensor payload has an incompatible schema version.")
    tensor_payload = payload.get("tensors")
    if not isinstance(tensor_payload, dict):
        raise ValueError("Replay realization tensor payload is missing the tensors mapping.")

    result = {}
    for name in _REPLAY_REALIZATION_TENSOR_FIELDS:
        if name not in tensor_payload:
            raise ValueError(f"Replay realization is missing tensor field {name!r}.")
        value = tensor_payload[name]
        result[name] = None if value is None else value.to(operator.device)
    bundle_state = payload.get("lensed_source_mask_bundle")
    result["lensed_source_mask_bundle"] = (
        None
        if bundle_state is None
        else LensedSourceMaskBundle.from_state_dict(bundle_state).to(
            device=operator.device, dtype=torch.float32
        )
    )
    if operator.synthetic_lensed_source_mask_config.enabled and result["lensed_source_mask_bundle"] is None:
        raise ValueError(
            "Materialized replay is missing the required synthetic lensed-source mask bundle."
        )
    result["meta"] = dict(payload.get("meta", {}))
    result["meta"]["materialized_replay_loaded"] = True
    result["meta"]["materialized_replay_path"] = str(input_path)
    result["substructure_result"] = None

    required = ("source", "convergence", "y", "y_n", "sigma", "eval_mask")
    missing = [name for name in required if result[name] is None]
    if missing:
        raise ValueError(f"Replay realization has null required fields: {missing}.")
    batch_size = int(result["source"].shape[0])
    for name in ("convergence", "y", "y_n", "sigma", "eval_mask"):
        if int(result[name].shape[0]) != batch_size:
            raise ValueError(
                f"Replay realization field {name!r} has batch {result[name].shape[0]}, "
                f"expected {batch_size}."
            )
    operator.validate_tensor_geometry(
        source=result["source"],
        convergence=result["convergence"],
        lens_light=result["lens_light"],
        image=result["y_n"],
        context="reconstruction_replay_materialized",
    )
    operator.noise_type = "gaussian_varmap"
    attach_measurement_context(
        operator,
        noise_err=result["sigma"],
        noise_err_is_variance=False,
        valid_pixel_mask=result["eval_mask"],
    )
    return result


def prepare_reconstruction_replay_batch(
    *,
    dataset,
    operator,
    start: int,
    count: int,
    seed: int,
    substructure_config=None,
) -> Dict[str, Any]:
    """Load reference fields and create one fixed synthetic noisy measurement batch.

    Current final reconstruction ``*.npy`` artifacts are amplitude-scaled physical
    maps.  They are therefore forwarded with unit source and lens-light amplitudes.
    The generated noisy measurement is created once before sampler restarts, which
    isolates sampler sensitivity from noise-realization sensitivity.
    """

    if not bool(getattr(dataset, "is_reconstruction_replay_dataset", False)):
        raise TypeError("prepare_reconstruction_replay_batch requires a reconstruction replay dataset")

    (
        source,
        convergence,
        lens_light,
        reference_sigma,
        eval_mask,
        source_redshift,
        lens_redshift,
        meta,
    ) = dataset.get_replay_block(start, count)

    source = source.to(operator.device)
    convergence = convergence.to(operator.device)
    lens_light = None if lens_light is None else lens_light.to(operator.device)
    reference_sigma = reference_sigma.to(operator.device)
    eval_mask = eval_mask.to(operator.device)
    source_redshift = None if source_redshift is None else source_redshift.to(operator.device)
    lens_redshift = None if lens_redshift is None else lens_redshift.to(operator.device)
    convergence_host = convergence.detach().clone()
    lens_light_host = None if lens_light is None else lens_light.detach().clone()

    operator.validate_tensor_geometry(
        source=source,
        convergence=convergence,
        lens_light=lens_light,
        context="reconstruction_replay_reference",
    )

    with torch.no_grad():
        y_control_source_only = operator.forward(
            source,
            convergence,
            gt_input=True,
            mock_gt_already_scaled=True,
        )
        if lens_light is None:
            y_control = y_control_source_only
        else:
            y_control = operator.forward_with_lens_light(
                source,
                convergence,
                lens_light,
                gt_input=True,
                mock_gt_already_scaled=True,
            )

    replay_noise_model = str(
        getattr(dataset, "replay_noise_model", REFERENCE_FIXED)
    ).strip().lower()
    noise_sigma_scale = float(getattr(dataset, "noise_sigma_scale", 1.0))
    if replay_noise_model == REFERENCE_FIXED:
        sigma_control = reference_sigma * noise_sigma_scale
    elif replay_noise_model == EMPIRICAL_SIGNAL_GAUSSIAN:
        calibration = getattr(dataset, "replay_noise_calibration", None)
        if calibration is None:
            raise ValueError(
                "Empirical replay noise was requested but the dataset has no calibration."
            )
        sigma_control = build_empirical_replay_sigma(
            y_control,
            calibration,
            noise_sigma_scale=noise_sigma_scale,
        )
    else:
        raise ValueError(f"Unsupported replay_noise_model={replay_noise_model!r}")

    substructure_result = None
    if substructure_enabled(substructure_config):
        center_value = meta.get("center_yx_pixel", None) if isinstance(meta, dict) else None
        center_yx_image = None if center_value is None else (float(center_value[0]), float(center_value[1]))
        position_sample_ids = None
        if bool(meta.get("repeated_reference", False)):
            replay_sample_ids = meta.get("replay_sample_ids")
            if replay_sample_ids is None:
                raise ValueError("Repeated replay metadata is missing replay_sample_ids.")
            position_sample_ids = [
                _stable_replay_identity_seed(0, replay_sample_id, purpose="substructure_position")
                for replay_sample_id in replay_sample_ids
            ]
        substructure_result = apply_gt_substructure(
            source_physical=source,
            convergence_gt=convergence,
            lens_light_physical=lens_light,
            operator=operator,
            config=substructure_config,
            sigma=sigma_control,
            eval_mask=eval_mask,
            center_yx_image=center_yx_image,
            position_sample_ids=position_sample_ids,
        )
        convergence = substructure_result.convergence
        lens_light = substructure_result.lens_light_physical
        operator.validate_tensor_geometry(
            source=source,
            convergence=convergence,
            lens_light=lens_light,
            context="reconstruction_replay_substructure_reference",
        )

    with torch.no_grad():
        y_source_only = operator.forward(
            source,
            convergence,
            gt_input=True,
            mock_gt_already_scaled=True,
        )
        if lens_light is None:
            y = y_source_only
        else:
            y = operator.forward_with_lens_light(
                source,
                convergence,
                lens_light,
                gt_input=True,
                mock_gt_already_scaled=True,
            )

    operator.validate_tensor_geometry(image=y, context="reconstruction_replay_measurement")
    if replay_noise_model == REFERENCE_FIXED:
        sigma = sigma_control
    elif replay_noise_model == EMPIRICAL_SIGNAL_GAUSSIAN:
        sigma = build_empirical_replay_sigma(
            y,
            dataset.replay_noise_calibration,
            noise_sigma_scale=noise_sigma_scale,
        )
    else:
        raise AssertionError(f"Unhandled replay noise model {replay_noise_model!r}")
    if sigma_control.shape != y_control.shape:
        raise ValueError(
            f"Replay control sigma shape {tuple(sigma_control.shape)} does not match control measurement "
            f"{tuple(y_control.shape)}."
        )
    if sigma.shape != y.shape:
        raise ValueError(
            f"Replay sigma shape {tuple(sigma.shape)} does not match generated measurement {tuple(y.shape)}."
        )
    if eval_mask.shape != y.shape:
        raise ValueError(
            f"Replay eval_mask shape {tuple(eval_mask.shape)} does not match generated measurement {tuple(y.shape)}."
        )

    valid = eval_mask > 0
    if str(getattr(dataset, "replay_validity_mode", "reference")).strip().lower() == "rendered_full":
        rendered_valid = torch.isfinite(y) & torch.isfinite(sigma) & (sigma > 0)
        if not bool(rendered_valid.all()):
            raise ValueError(
                "replay_validity_mode='rendered_full' requires every newly rendered "
                "measurement pixel and empirical sigma value to be finite, with sigma > 0."
            )
        valid = torch.ones_like(y, dtype=torch.bool)
        eval_mask = valid.to(dtype=eval_mask.dtype)
    elif not bool((torch.isfinite(y[valid]) & torch.isfinite(sigma[valid]) & (sigma[valid] > 0)).all()):
        raise ValueError("Replay measurement or sigma is invalid on an enabled likelihood pixel.")
    y = torch.where(valid, y, torch.zeros_like(y))
    y_source_only = torch.where(valid, y_source_only, torch.zeros_like(y_source_only))
    y_control = torch.where(valid, y_control, torch.zeros_like(y_control))
    y_control_source_only = torch.where(
        valid, y_control_source_only, torch.zeros_like(y_control_source_only)
    )

    lensed_source_mask_bundle = None
    reference_origin = str(meta.get("reference_origin", "")).strip().lower()
    needs_synthetic_bundle = bool(
        operator.required_lensed_source_mask_bundle()
    ) if hasattr(operator, "required_lensed_source_mask_bundle") else False
    if reference_origin == "observation":
        if substructure_result is None:
            replay_arc_mask_policy = "original_observation"
            if operator.synthetic_lensed_source_mask_config.enabled or needs_synthetic_bundle:
                raise ValueError(
                    "Observation-origin reconstruction replay without substructure must reuse "
                    "the original observation arc mask; disable synthetic_lensed_source_masks "
                    "and do not select synthetic_lensed_source_* consumers."
                )
        else:
            replay_arc_mask_policy = "post_injection_synthetic_dilation0"
            if not operator.synthetic_lensed_source_mask_config.enabled or not needs_synthetic_bundle:
                raise ValueError(
                    "Observation-origin reconstruction replay with substructure must rebuild the "
                    "materialized synthetic lensed-source mask bundle and route arc consumers to it."
                )
            dilation = int(operator.synthetic_lensed_source_mask_config.dilation_pixels)
            if dilation != 0:
                raise ValueError(
                    "Observation-origin replay substructure masks require "
                    "task.operator.synthetic_lensed_source_masks.dilation_pixels=0; "
                    f"got {dilation}. Mock and mock-origin replay policies are independent."
                )
    elif reference_origin == "mock":
        replay_arc_mask_policy = (
            "mock_origin_synthetic"
            if operator.synthetic_lensed_source_mask_config.enabled
            else "mock_origin_configured_non_synthetic"
        )
    else:
        raise ValueError(
            "Reconstruction replay metadata must contain reference_origin='observation' or 'mock'."
        )

    if operator.synthetic_lensed_source_mask_config.enabled:
        replay_sample_ids = meta.get("replay_sample_ids") if isinstance(meta, dict) else None
        if replay_sample_ids is None or len(replay_sample_ids) != int(source.shape[0]):
            replay_sample_ids = [
                "replay_%04d" % (int(start) + index) for index in range(int(source.shape[0]))
            ]
        center_value = meta.get("center_yx_pixel", None) if isinstance(meta, dict) else None
        host_center_yx = None
        if center_value is not None:
            host_center_yx = torch.as_tensor(
                center_value, dtype=source.dtype, device=source.device
            ).reshape(1, 2).expand(int(source.shape[0]), 2)
        lensed_source_mask_bundle = build_materialized_lensed_source_mask_bundle(
            operator=operator,
            source_only_image=y_source_only,
            source_physical=source,
            convergence_host=convergence_host,
            host_lens_light_physical=lens_light_host,
            valid_pixel_mask=eval_mask,
            noise_sigma=sigma,
            sample_ids=[str(value) for value in replay_sample_ids],
            host_center_yx=host_center_yx,
        )

    noise_mode = str(getattr(dataset, "noise_mode", "resample")).lower()
    if noise_mode == "none":
        y_n = y.clone()
        effective_noise_seed = None
        effective_noise_seeds_by_instance = None
    elif noise_mode == "resample":
        effective_noise_seed = getattr(dataset, "noise_seed", None)
        if effective_noise_seed is None:
            effective_noise_seed = int(seed)
        noise_policy = str(meta.get("noise_realization_policy", "legacy_batch")).strip().lower()
        if noise_policy == "per_replica":
            replay_sample_ids = meta.get("replay_sample_ids")
            if replay_sample_ids is None or len(replay_sample_ids) != int(y.shape[0]):
                raise ValueError(
                    "noise_realization_policy='per_replica' requires one replay_sample_id per batch item."
                )
            effective_noise_seeds_by_instance = [
                _stable_replay_identity_seed(
                    int(effective_noise_seed), replay_sample_id, purpose="measurement_noise"
                )
                for replay_sample_id in replay_sample_ids
            ]
            noise_rows = []
            for batch_index, row_seed in enumerate(effective_noise_seeds_by_instance):
                generator = torch.Generator(device=operator.device)
                generator.manual_seed(int(row_seed))
                standard_normal = torch.randn(
                    y[batch_index:batch_index + 1].shape,
                    generator=generator,
                    device=y.device,
                    dtype=y.dtype,
                )
                noise_rows.append(standard_normal * sigma[batch_index:batch_index + 1])
            noise = torch.cat(noise_rows, dim=0)
        elif noise_policy == "shared":
            effective_noise_seeds_by_instance = [int(effective_noise_seed)] * int(y.shape[0])
            generator = torch.Generator(device=operator.device)
            generator.manual_seed(int(effective_noise_seed))
            standard_normal = torch.randn(
                y[0:1].shape,
                generator=generator,
                device=y.device,
                dtype=y.dtype,
            )
            noise = standard_normal.expand_as(y) * sigma
        elif noise_policy == "legacy_batch":
            effective_noise_seeds_by_instance = None
            generator = torch.Generator(device=operator.device)
            generator.manual_seed(int(effective_noise_seed))
            noise = torch.randn(
                y.shape,
                generator=generator,
                device=y.device,
                dtype=y.dtype,
            ) * sigma
        else:
            raise ValueError(f"Unsupported replay noise_realization_policy={noise_policy!r}")
        y_n = torch.where(valid, y + noise, torch.zeros_like(y))
    else:
        raise ValueError(f"Unsupported replay noise_mode={noise_mode!r}")

    operator.noise_type = "gaussian_varmap"
    attach_measurement_context(
        operator,
        noise_err=sigma,
        noise_err_is_variance=False,
        valid_pixel_mask=eval_mask,
    )

    meta = dict(meta)
    meta["replay_noise_model"] = replay_noise_model
    meta["noise_sigma_scale"] = noise_sigma_scale
    meta["sigma_control_summary"] = sigma_summary_by_band(sigma_control, eval_mask)
    meta["sigma_final_summary"] = sigma_summary_by_band(sigma, eval_mask)
    meta["substructure_light_snr_noise_reference"] = (
        "control_replay_sigma" if substructure_result is not None else None
    )
    meta["effective_noise_seed"] = effective_noise_seed
    meta["noise_realization_policy"] = str(meta.get("noise_realization_policy", "legacy_batch"))
    meta["effective_noise_seeds_by_instance"] = effective_noise_seeds_by_instance
    meta["generated_measurement_shape"] = tuple(int(v) for v in y.shape)
    meta["valid_pixel_count"] = int(valid.sum().item())
    meta["invalid_pixel_count"] = int((~valid).sum().item())
    meta["valid_pixel_fraction"] = float(valid.float().mean().item())
    meta["substructure_enabled"] = substructure_result is not None
    meta["replay_arc_mask_policy"] = replay_arc_mask_policy
    meta["synthetic_lensed_source_masks_materialized"] = lensed_source_mask_bundle is not None
    if substructure_result is not None:
        meta["substructure"] = substructure_result.metadata

    channels = int(source.shape[1])
    source_amp = torch.ones((count, channels, 1, 1), device=operator.device, dtype=source.dtype)
    lens_amp = torch.ones_like(source_amp) if lens_light is not None else torch.zeros_like(source_amp)

    reference_source_amp, reference_lens_amp = dataset.get_reference_amplitude_block(
        start, count
    )
    if reference_source_amp is not None:
        reference_source_amp = reference_source_amp.to(device=operator.device, dtype=source.dtype)
    if reference_lens_amp is not None:
        reference_lens_amp = reference_lens_amp.to(device=operator.device, dtype=source.dtype)
    meta["reference_amplitudes_available"] = {
        "source": reference_source_amp is not None,
        "lens_light": reference_lens_amp is not None,
    }

    return {
        "source": source,
        "convergence": convergence,
        "lens_light": lens_light,
        "y": y,
        "y_n": y_n,
        "sigma": sigma,
        "sigma_control": sigma_control,
        "eval_mask": eval_mask,
        "source_redshift": source_redshift,
        "lens_redshift": lens_redshift,
        "y_source_only": y_source_only,
        "y_control": y_control,
        "y_control_source_only": y_control_source_only,
        "substructure_result": substructure_result,
        "lensed_source_mask_bundle": lensed_source_mask_bundle,
        "source_amplitude": source_amp,
        "lens_light_amplitude": lens_amp,
        "reference_source_amplitude": reference_source_amp,
        "reference_lens_light_amplitude": reference_lens_amp,
        "meta": meta,
    }
