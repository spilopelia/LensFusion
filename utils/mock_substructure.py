"""Mock-data GT substructure preparation shared by inference and post-evaluation."""

from typing import Any, Dict, Mapping, Optional, Sequence

import torch

from forward_operator.center_utils import resolve_center_yx
from utils.gt_substructure import (
    apply_gt_substructure,
    build_einstein_radius_comparison_metadata,
    substructure_enabled,
    pixel_yx_to_xy_arcsec,
    xy_arcsec_to_pixel_yx,
)
from utils.spatial import resample_centered_field_to_fov
from utils.mock_noise import build_mock_sigma_map, resolve_mock_noise_config


def _render_total(operator, source_physical, convergence, lens_light_physical):
    if lens_light_physical is None:
        return operator.forward(
            source_physical,
            convergence,
            gt_input=True,
            mock_gt_already_scaled=True,
        )
    return operator.forward_with_lens_light(
        source_physical,
        convergence,
        lens_light_physical,
        gt_input=True,
        mock_gt_already_scaled=True,
    )


def _sigma_map_for_mock(
    operator,
    measurement: torch.Tensor,
    *,
    mock_noise_config=None,
    mock_noise_parameters=None,
) -> torch.Tensor:
    """Return the mock likelihood sigma used for substructure SNR calibration."""

    cfg = resolve_mock_noise_config(mock_noise_config)
    if cfg.uses_variance_map:
        if mock_noise_parameters is None:
            raise ValueError(
                "signal-dependent mock substructure noise requires pre-sampled mock-noise parameters"
            )
        return build_mock_sigma_map(
            measurement,
            config=cfg,
            parameters=mock_noise_parameters,
        )
    if not hasattr(operator, "_sigma_like"):
        raise TypeError("Mock operator must provide _sigma_like() for substructure SNR calibration.")
    sigma = operator._sigma_like(measurement, getattr(operator, "sigma", 0.0))
    sigma = sigma.expand_as(measurement)
    if torch.any(~torch.isfinite(sigma)):
        raise ValueError("Mock measurement sigma contains non-finite values.")
    return sigma


def _resample_lens_plane_field(
    field: torch.Tensor,
    *,
    source_pixels: int,
    source_fov: float,
    target_pixels: int,
    target_fov: float,
) -> torch.Tensor:
    if int(field.shape[-1]) != int(source_pixels):
        raise ValueError(
            f"Lens-plane field shape {tuple(field.shape)} does not match configured source pixels "
            f"{source_pixels}."
        )
    return resample_centered_field_to_fov(
        field,
        source_fov_arcsec=float(source_fov),
        target_pixels=int(target_pixels),
        target_fov_arcsec=float(target_fov),
    )



def _config_value(config, key: str, default=None):
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _resolve_mock_mass_center_peak_exclusion(
    *,
    convergence_mock: torch.Tensor,
    initial_center_yx_kappa: torch.Tensor,
    radius_arcsec: float,
    mock_operator,
    inference_operator,
    global_sample_indices: Optional[Sequence[int]],
    curation_rows: Optional[Sequence[Mapping[str, Any]]] = None,
):
    """Apply reviewed first-peak exclusions without changing the kappa field.

    New maintained mock campaigns resolve curation from stable lens-stream or
    physical-family identity and pass one curation row per accepted sample.
    The older explicit ``sample_ids`` operator config remains supported for
    historical workflows that do not opt into curation.  Both routes use the
    same bounded second-peak algorithm; execution/sample topology never owns a
    scientific centre decision.
    """

    batch_size = int(convergence_mock.shape[0])
    legacy_config = getattr(inference_operator, "mock_host_center_peak_exclusion", None)
    legacy_enabled = bool(_config_value(legacy_config, "enabled", False))
    needs_identity = bool(curation_rows) or legacy_enabled
    if not needs_identity:
        return initial_center_yx_kappa, None
    if global_sample_indices is None:
        raise ValueError(
            "mock host-centre peak exclusion requires global_sample_indices so "
            "provenance cannot silently depend on transient batch position"
        )
    global_ids = tuple(int(value) for value in global_sample_indices)
    if len(global_ids) != batch_size:
        raise ValueError("global_sample_indices length must match convergence_mock batch size")

    selected_specs: list[dict[str, Any]] = []
    reviewed_no_repair: list[int] = []
    source = None
    configured_ids: tuple[int, ...] = ()

    if curation_rows:
        if len(curation_rows) != batch_size:
            raise ValueError(
                "mock curation row count must match convergence_mock batch size: "
                f"{len(curation_rows)} vs {batch_size}"
            )
        source = "curation_registry"
        for index, raw in enumerate(curation_rows):
            row = dict(raw)
            host = row.get("mass_center", {}) or {}
            action = str(host.get("action", "default")).strip().lower()
            if action == "exclude_first_peak":
                selected_specs.append(
                    {
                        "batch_index": index,
                        "global_sample_index": global_ids[index],
                        "kappa_stream_index": row.get("kappa_stream_index"),
                        "radius_inference_pixels": float(host.get("radius_pixels", 0.0)),
                        "scope": host.get("scope"),
                    }
                )
            elif action == "no_repair" and bool(host.get("reviewed", False)):
                reviewed_no_repair.append(global_ids[index])
            elif action not in {"default", "no_repair"}:
                raise ValueError(f"unsupported reviewed mass-centre action {action!r}")
    else:
        config = legacy_config
        source = "legacy_global_sample_ids"
        configured_ids = tuple(
            int(value) for value in (_config_value(config, "sample_ids", ()) or ())
        )
        if not configured_ids:
            raise ValueError(
                "mock_host_center_peak_exclusion.enabled=true requires non-empty sample_ids"
            )
        if len(set(configured_ids)) != len(configured_ids):
            raise ValueError("mock_host_center_peak_exclusion.sample_ids must not contain duplicates")
        radius_pixels = float(_config_value(config, "radius_pixels", 0.0))
        selected = set(configured_ids)
        for index, gid in enumerate(global_ids):
            if gid in selected:
                selected_specs.append(
                    {
                        "batch_index": index,
                        "global_sample_index": gid,
                        "kappa_stream_index": None,
                        "radius_inference_pixels": radius_pixels,
                        "scope": "global_sample_id",
                    }
                )

    for spec in selected_specs:
        radius = float(spec["radius_inference_pixels"])
        if not torch.isfinite(torch.as_tensor(radius)) or radius <= 0.0:
            raise ValueError("reviewed mass-centre exclusion radius_pixels must be positive and finite")

    if not selected_specs:
        return initial_center_yx_kappa, {
            "enabled": bool(curation_rows),
            "source": source,
            "configured_global_sample_ids": list(configured_ids),
            "configured_kappa_stream_indices": [],
            "reviewed_no_repair_global_sample_ids": reviewed_no_repair,
            "applied_global_sample_ids": [],
            "applied_kappa_stream_indices": [],
            "applied": [],
        }

    masked_kappa = convergence_mock.detach().clone()
    height, width = map(int, convergence_mock.shape[-2:])
    yy, xx = torch.meshgrid(
        torch.arange(height, device=convergence_mock.device, dtype=convergence_mock.dtype),
        torch.arange(width, device=convergence_mock.device, dtype=convergence_mock.dtype),
        indexing="ij",
    )
    for spec in selected_specs:
        index = int(spec["batch_index"])
        exclusion_radius_arcsec = (
            float(spec["radius_inference_pixels"]) * float(inference_operator.kappa_pixel_scale)
        )
        exclusion_radius_mock_pixels = (
            exclusion_radius_arcsec / float(mock_operator.kappa_pixel_scale)
        )
        if exclusion_radius_mock_pixels <= 0.0:
            raise ValueError("reviewed mass-centre exclusion resolved a non-positive mock-grid radius")
        spec["radius_arcsec"] = float(exclusion_radius_arcsec)
        spec["radius_mock_pixels"] = float(exclusion_radius_mock_pixels)
        cy = initial_center_yx_kappa[index, 0]
        cx = initial_center_yx_kappa[index, 1]
        exclusion = (
            (yy - cy).square() + (xx - cx).square()
            <= float(exclusion_radius_mock_pixels) ** 2
        )
        masked_kappa[index, 0][exclusion] = -torch.inf

    recentered_cy, recentered_cx = resolve_center_yx(
        center_mode="kappa_peak",
        center_search_radius_pixels=None,
        center_search_radius_arcsec=float(radius_arcsec),
        pixel_scale=float(mock_operator.kappa_pixel_scale),
        batch_size=batch_size,
        height=height,
        width=width,
        dtype=convergence_mock.dtype,
        device=convergence_mock.device,
        kappa_image=masked_kappa,
        lens_light_image=None,
        allow_lens_light=False,
        context="mock pre-injection host center after reviewed peak exclusion",
    )
    recentered = torch.stack([recentered_cy, recentered_cx], dim=1)
    resolved = initial_center_yx_kappa.detach().clone()
    applied = []
    for spec in selected_specs:
        index = int(spec["batch_index"])
        replacement = recentered[index]
        if torch.any(~torch.isfinite(replacement)):
            raise ValueError(
                "reviewed mass-centre exclusion produced a non-finite replacement centre "
                f"for global sample {global_ids[index]}"
            )
        shift = torch.linalg.vector_norm(replacement - initial_center_yx_kappa[index]).item()
        if shift <= float(spec["radius_mock_pixels"]):
            raise ValueError(
                "reviewed host-centre replacement remained inside the excluded peak region "
                f"for global sample {global_ids[index]}: shift={shift:.6g}px "
                f"radius={float(spec['radius_mock_pixels']):.6g}px"
            )
        resolved[index] = replacement
        applied.append(
            {
                "global_sample_index": int(global_ids[index]),
                "kappa_stream_index": (
                    None if spec.get("kappa_stream_index") is None else int(spec["kappa_stream_index"])
                ),
                "scope": spec.get("scope"),
                "excluded_peak_yx_kappa": [
                    float(value) for value in initial_center_yx_kappa[index].detach().cpu().tolist()
                ],
                "replacement_peak_yx_kappa": [
                    float(value) for value in replacement.detach().cpu().tolist()
                ],
                "peak_separation_mock_kappa_pixels": float(shift),
                "radius_inference_kappa_pixels": float(spec["radius_inference_pixels"]),
                "radius_arcsec": float(spec["radius_arcsec"]),
                "radius_mock_kappa_pixels": float(spec["radius_mock_pixels"]),
            }
        )

    return resolved, {
        "enabled": True,
        "source": source,
        "configured_global_sample_ids": list(configured_ids),
        "configured_kappa_stream_indices": sorted(
            {
                int(spec["kappa_stream_index"])
                for spec in selected_specs
                if spec.get("kappa_stream_index") is not None
            }
        ),
        "reviewed_no_repair_global_sample_ids": reviewed_no_repair,
        "applied_global_sample_ids": [row["global_sample_index"] for row in applied],
        "applied_kappa_stream_indices": sorted(
            {
                int(row["kappa_stream_index"])
                for row in applied
                if row.get("kappa_stream_index") is not None
            }
        ),
        "applied": applied,
    }

def _resolve_mock_mass_center_yx_image(
    *,
    convergence_mock: torch.Tensor,
    mock_operator,
    inference_operator,
    global_sample_indices: Optional[Sequence[int]] = None,
    curation_rows: Optional[Sequence[Mapping[str, Any]]] = None,
):
    """Resolve the pre-injection host centre for each mock sample.

    Mock HDF5 lenses are not guaranteed to be centred exactly on the geometric
    image origin.  The maintained inference configuration defines their mass
    centre with ``mock_mass_center_mode=gt_kappa_peak`` inside a bounded
    central search aperture.  Substructure placement must use that same
    physical definition rather than expanding one geometric image centre across
    the batch.

    The peak is found on the *mock kappa grid* before injection.  The configured
    inference search radius is converted to arcseconds first so the policy
    remains well-defined if mock and inference kappa resolutions differ.
    Returned coordinates are on the mock measurement/image grid as ``[B,2]``
    rows in ``(y,x)`` order.
    """

    if convergence_mock.ndim != 4 or int(convergence_mock.shape[1]) != 1:
        raise ValueError(
            "Mock host-center resolution requires convergence_mock with shape [B,1,H,W]."
        )

    mode = str(getattr(inference_operator, "mock_mass_center_mode", "") or "").strip().lower()
    if mode != "gt_kappa_peak":
        raise ValueError(
            "Mock substructure placement requires the maintained mass-center policy "
            "task.operator.mock_mass_center_mode=gt_kappa_peak; "
            f"got {mode!r}."
        )

    radius_arcsec = getattr(
        inference_operator, "mock_mass_center_search_radius_arcsec", None
    )
    radius_pixels = getattr(
        inference_operator, "mock_mass_center_search_radius_pixels", None
    )
    if radius_arcsec is not None and radius_pixels is not None:
        raise ValueError(
            "Mock host-center search radius must be specified in either pixels or arcseconds, not both."
        )
    if radius_arcsec is None:
        if radius_pixels is None:
            raise ValueError(
                "Mock substructure placement requires an explicit bounded GT-kappa peak search radius."
            )
        radius_arcsec = float(radius_pixels) * float(inference_operator.kappa_pixel_scale)
    else:
        radius_arcsec = float(radius_arcsec)
    if not torch.isfinite(torch.as_tensor(radius_arcsec)) or radius_arcsec <= 0.0:
        raise ValueError("Mock host-center search radius must be positive and finite.")

    batch_size = int(convergence_mock.shape[0])
    height, width = map(int, convergence_mock.shape[-2:])
    cy, cx = resolve_center_yx(
        center_mode="kappa_peak",
        center_search_radius_pixels=None,
        center_search_radius_arcsec=radius_arcsec,
        pixel_scale=float(mock_operator.kappa_pixel_scale),
        batch_size=batch_size,
        height=height,
        width=width,
        dtype=convergence_mock.dtype,
        device=convergence_mock.device,
        kappa_image=convergence_mock,
        lens_light_image=None,
        allow_lens_light=False,
        context="mock pre-injection host center",
    )
    center_yx_kappa = torch.stack([cy, cx], dim=1)
    center_yx_kappa, peak_exclusion_metadata = _resolve_mock_mass_center_peak_exclusion(
        convergence_mock=convergence_mock,
        initial_center_yx_kappa=center_yx_kappa,
        radius_arcsec=float(radius_arcsec),
        mock_operator=mock_operator,
        inference_operator=inference_operator,
        global_sample_indices=global_sample_indices,
        curation_rows=curation_rows,
    )

    center_yx_image_rows = []
    for row in center_yx_kappa.detach().cpu().tolist():
        center_xy_arcsec = pixel_yx_to_xy_arcsec(
            row,
            convergence_mock.shape[-2:],
            float(mock_operator.kappa_fov),
        )
        center_yx_image_rows.append(
            xy_arcsec_to_pixel_yx(
                center_xy_arcsec,
                (int(mock_operator.pixels), int(mock_operator.pixels)),
                float(mock_operator.image_fov),
            )
        )
    center_yx_image = torch.as_tensor(
        center_yx_image_rows,
        device=convergence_mock.device,
        dtype=convergence_mock.dtype,
    )
    policy = "pre_injection_gt_kappa_peak"
    if peak_exclusion_metadata and peak_exclusion_metadata.get("applied_global_sample_ids"):
        policy = "pre_injection_gt_kappa_peak_with_selected_peak_exclusion"
    return center_yx_image, {
        "mock_mass_center_policy": policy,
        "mock_mass_center_search_radius_arcsec": float(radius_arcsec),
        "mock_mass_center_search_radius_inference_pixels": (
            None if radius_pixels is None else float(radius_pixels)
        ),
        "mock_mass_center_peak_exclusion": peak_exclusion_metadata,
    }

def _mock_image_centers_to_inference_kappa(
    *,
    mass_center_yx_image: torch.Tensor,
    mock_operator,
    inference_operator,
    dtype,
    device,
) -> torch.Tensor:
    """Convert mock-image host centres to the inference kappa grid."""

    rows = []
    for row in torch.as_tensor(mass_center_yx_image).detach().cpu().tolist():
        center_xy_arcsec = pixel_yx_to_xy_arcsec(
            row,
            (int(mock_operator.pixels), int(mock_operator.pixels)),
            float(mock_operator.image_fov),
        )
        rows.append(
            xy_arcsec_to_pixel_yx(
                center_xy_arcsec,
                (int(inference_operator.kappa_pixels), int(inference_operator.kappa_pixels)),
                float(inference_operator.kappa_fov),
            )
        )
    return torch.as_tensor(rows, dtype=dtype, device=device).contiguous()


def prepare_mock_substructure_fields(
    *,
    source_physical: torch.Tensor,
    convergence_mock: torch.Tensor,
    lens_light_mock_physical: Optional[torch.Tensor],
    lens_light_gt_amplitude: Optional[torch.Tensor],
    mock_operator,
    inference_operator,
    config,
    mock_noise_config=None,
    mock_noise_parameters=None,
    global_sample_indices: Optional[Sequence[int]] = None,
    curation_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Inject deterministic substructure into mock GT fields before measurement.

    The injected maps are built once per dataset batch, before the ``num_runs``
    sampler loop.  A physical combined lens-light map is converted back to the
    repository's normalized-morphology-plus-scalar-amplitude convention so the
    configured mock lens-light GT amplitude remains meaningful.
    """

    if source_physical.ndim != 4 or convergence_mock.ndim != 4:
        raise ValueError("Mock source and convergence fields must be NCHW tensors.")
    if source_physical.shape[0] != convergence_mock.shape[0]:
        raise ValueError("Mock source and convergence batch sizes do not match.")

    enabled = substructure_enabled(config)
    synthetic_cfg = getattr(inference_operator, "synthetic_lensed_source_mask_config", None)
    needs_materialized_host_geometry = enabled or bool(
        getattr(synthetic_cfg, "enabled", False)
    )

    mass_center_yx_image = None
    mass_center_yx_inference = None
    mass_center_metadata = None
    if needs_materialized_host_geometry:
        # Resolve the host centre before the optional substructure branch.  The
        # maintained synthetic lensed-source masks and GT-kappa cache must use
        # the same bounded pre-injection peak policy even when no substructure
        # is injected.  Historically that branch returned host_center_yx=None,
        # causing the materialized mask builder to fall back to a global kappa
        # argmax; a bright off-centre peak could then hijack the two-anchor MGE
        # geometry.  Do not impose this maintained-mask policy on unrelated
        # legacy mocks that neither inject substructure nor materialize these
        # synthetic masks.
        mass_center_yx_image, mass_center_metadata = _resolve_mock_mass_center_yx_image(
            convergence_mock=convergence_mock,
            mock_operator=mock_operator,
            inference_operator=inference_operator,
            global_sample_indices=global_sample_indices,
            curation_rows=curation_rows,
        )
        mass_center_yx_inference = _mock_image_centers_to_inference_kappa(
            mass_center_yx_image=mass_center_yx_image,
            mock_operator=mock_operator,
            inference_operator=inference_operator,
            dtype=convergence_mock.dtype,
            device=convergence_mock.device,
        )

    if not enabled:
        return {
            "enabled": False,
            "result": None,
            "convergence_host_mock": convergence_mock.detach().clone(),
            "lens_light_host_physical": (
                None if lens_light_mock_physical is None else lens_light_mock_physical.detach().clone()
            ),
            "mass_center_yx": mass_center_yx_image,
            "mass_center_yx_inference_kappa": mass_center_yx_inference,
            "mass_center_metadata": mass_center_metadata,
            "einstein_radius_evaluation_metadata": None,
            "convergence_mock": convergence_mock,
            "lens_light_mock_physical": lens_light_mock_physical,
            "convergence_inference": _resample_lens_plane_field(
                convergence_mock,
                source_pixels=int(mock_operator.kappa_pixels),
                source_fov=float(mock_operator.kappa_fov),
                target_pixels=int(inference_operator.kappa_pixels),
                target_fov=float(inference_operator.kappa_fov),
            ),
            "lens_light_mock_normalized": (
                None
                if lens_light_mock_physical is None or lens_light_gt_amplitude is None
                else lens_light_mock_physical / lens_light_gt_amplitude.to(
                    device=lens_light_mock_physical.device, dtype=lens_light_mock_physical.dtype
                )
            ),
            "lens_light_inference_normalized": None,
            "measurement_control_clean": None,
            "sigma": None,
            "valid_pixel_mask": None,
        }

    measurement_control = _render_total(
        mock_operator,
        source_physical,
        convergence_mock,
        lens_light_mock_physical,
    )
    sigma = _sigma_map_for_mock(
        mock_operator,
        measurement_control,
        mock_noise_config=mock_noise_config,
        mock_noise_parameters=mock_noise_parameters,
    )
    valid_pixel_mask = torch.ones_like(measurement_control, dtype=torch.bool)

    result = apply_gt_substructure(
        source_physical=source_physical,
        convergence_gt=convergence_mock,
        lens_light_physical=lens_light_mock_physical,
        operator=mock_operator,
        config=config,
        sigma=sigma,
        eval_mask=valid_pixel_mask,
        center_yx_image=mass_center_yx_image,
    )
    result.metadata.update(mass_center_metadata)

    convergence_inference = _resample_lens_plane_field(
        result.convergence,
        source_pixels=int(mock_operator.kappa_pixels),
        source_fov=float(mock_operator.kappa_fov),
        target_pixels=int(inference_operator.kappa_pixels),
        target_fov=float(inference_operator.kappa_fov),
    )
    convergence_host_inference = _resample_lens_plane_field(
        result.convergence_host,
        source_pixels=int(mock_operator.kappa_pixels),
        source_fov=float(mock_operator.kappa_fov),
        target_pixels=int(inference_operator.kappa_pixels),
        target_fov=float(inference_operator.kappa_fov),
    )
    # apply_gt_substructure preserves the supplied pre-injection host centre;
    # use the already resolved inference-grid version so injected and ordinary
    # mocks share an identical GT-kappa centre contract.
    er_evaluation_metadata = build_einstein_radius_comparison_metadata(
        convergence_host=convergence_host_inference,
        convergence_injected=convergence_inference,
        pixel_scale_arcsec=float(inference_operator.kappa_pixel_scale),
        host_center_yx_kappa=mass_center_yx_inference,
    )
    er_evaluation_metadata.update({
        "einstein_radius_grid": "inference_kappa",
        "kappa_pixels": int(inference_operator.kappa_pixels),
        "kappa_fov_arcsec": float(inference_operator.kappa_fov),
    })

    lens_light_mock_normalized = None
    lens_light_inference_normalized = None
    if result.lens_light_physical is not None:
        if lens_light_gt_amplitude is None:
            raise ValueError(
                "Mock light-substructure injection requires lens_light_gt_amplitude so the "
                "combined physical light can be represented in the inference amplitude convention."
            )
        amplitude = lens_light_gt_amplitude.to(
            device=result.lens_light_physical.device,
            dtype=result.lens_light_physical.dtype,
        )
        if torch.any(~torch.isfinite(amplitude)) or torch.any(amplitude <= 0):
            raise ValueError(
                "Mock light-substructure injection requires finite positive lens-light GT amplitudes."
            )
        lens_light_mock_normalized = result.lens_light_physical / amplitude
        lens_light_inference_normalized = _resample_lens_plane_field(
            lens_light_mock_normalized,
            source_pixels=int(mock_operator.lens_light_pixels),
            source_fov=float(mock_operator.lens_light_fov),
            target_pixels=int(inference_operator.lens_light_pixels),
            target_fov=float(inference_operator.lens_light_fov),
        )

    return {
        "enabled": True,
        "result": result,
        "convergence_host_mock": result.convergence_host,
        "lens_light_host_physical": result.lens_light_host_physical,
        "mass_center_yx": torch.as_tensor(
            result.metadata["lens_center_yx_image_by_sample"],
            dtype=result.convergence.dtype,
            device=result.convergence.device,
        ),
        "mass_center_yx_inference_kappa": mass_center_yx_inference,
        "mass_center_metadata": mass_center_metadata,
        "einstein_radius_evaluation_metadata": er_evaluation_metadata,
        "convergence_mock": result.convergence,
        "lens_light_mock_physical": result.lens_light_physical,
        "lens_light_mock_normalized": lens_light_mock_normalized,
        "convergence_inference": convergence_inference,
        "lens_light_inference_normalized": lens_light_inference_normalized,
        "measurement_control_clean": measurement_control,
        "sigma": sigma,
        "valid_pixel_mask": valid_pixel_mask,
    }
