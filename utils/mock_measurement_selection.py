"""Default ordinary-mock measurement selection before noise/inference.

The maintained mock benchmark should contain genuine strong-lensing measurements,
not arbitrary source/lens pairings that are discarded only after inference.  This
module therefore owns two cheap GT-only acceptance criteria:

1. the host convergence map must have a mean-enclosed-kappa Einstein radius above
   the configured lower bound; and
2. the clean lensed source must contain multiple significant components or a
   dominant extended annular arc/ring. Connectivity remains diagnostic; the
   additional route is a declared morphology proxy, not physical multiplicity.

A failed source pairing retries source candidates while keeping the same lens.
If all source attempts fail, a bounded deterministic replacement-lens lane is
used.  Experiment sample IDs are never changed or dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from utils.lensing_quantities import einstein_radius_hard, einstein_radius_auto_center_yx
from utils.mock_population import (
    draw_mock_population_targets,
    realize_einstein_radius,
    realize_source_hlr,
    realize_source_hlr_native,
    resolve_mock_population_config,
    solve_peak_contrast_amplitudes,
)
from utils.source_morphology import source_component_metrics, connected_arc_metrics
from utils.source_boundary_filter import (parse_source_boundary_policy, source_boundary_metrics, source_boundary_rejected)


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


@dataclass(frozen=True)
class MockMeasurementSelectionConfig:
    enabled: bool = False
    minimum_einstein_radius_arcsec: float = 0.5
    minimum_lensed_source_components: int = 2
    accept_connected_arcs: bool = True
    minimum_arc_coverage_deg: float = 180.0
    minimum_arc_annular_flux_fraction: float = 0.8
    minimum_arc_dominant_flux_fraction: float = 0.8
    maximum_arc_radial_scatter_fraction: float = 0.35
    arc_radial_min_er: float = 0.5
    arc_radial_max_er: float = 1.5
    component_smoothing_sigma_pix: float = 1.0
    component_threshold_fraction_of_peak: float = 0.05
    max_source_attempts_per_lens: int = 16
    max_lens_replacements: int = 4
    global_sample_count: Optional[int] = None
    source_boundary_filter: Any = None


def resolve_mock_measurement_selection_config(config: Any) -> MockMeasurementSelectionConfig:
    resolved = MockMeasurementSelectionConfig(
        enabled=bool(_cfg_get(config, "enabled", False)),
        minimum_einstein_radius_arcsec=float(
            _cfg_get(config, "minimum_einstein_radius_arcsec", 0.5)
        ),
        minimum_lensed_source_components=int(
            _cfg_get(config, "minimum_lensed_source_components", 2)
        ),
        accept_connected_arcs=bool(_cfg_get(config, "accept_connected_arcs", True)),
        **{key: float(_cfg_get(config, key, default)) for key, default in (
            ("minimum_arc_coverage_deg", 180.0), ("minimum_arc_annular_flux_fraction", 0.8),
            ("minimum_arc_dominant_flux_fraction", 0.8), ("maximum_arc_radial_scatter_fraction", 0.35),
            ("arc_radial_min_er", 0.5), ("arc_radial_max_er", 1.5))},
        component_smoothing_sigma_pix=float(
            _cfg_get(config, "component_smoothing_sigma_pix", 1.0)
        ),
        component_threshold_fraction_of_peak=float(
            _cfg_get(config, "component_threshold_fraction_of_peak", 0.05)
        ),
        max_source_attempts_per_lens=int(
            _cfg_get(config, "max_source_attempts_per_lens", 16)
        ),
        max_lens_replacements=int(_cfg_get(config, "max_lens_replacements", 4)),
        source_boundary_filter=parse_source_boundary_policy(_cfg_get(config, "source_boundary_filter", None)),
        global_sample_count=(
            None
            if _cfg_get(config, "global_sample_count", None) is None
            else int(_cfg_get(config, "global_sample_count", None))
        ),
    )
    if not np.isfinite(resolved.minimum_einstein_radius_arcsec) or resolved.minimum_einstein_radius_arcsec < 0.0:
        raise ValueError("minimum_einstein_radius_arcsec must be finite and >= 0")
    if resolved.minimum_lensed_source_components < 1:
        raise ValueError("minimum_lensed_source_components must be >= 1")
    if not np.isfinite(resolved.component_smoothing_sigma_pix) or resolved.component_smoothing_sigma_pix < 0.0:
        raise ValueError("component_smoothing_sigma_pix must be finite and >= 0")
    if (
        not np.isfinite(resolved.component_threshold_fraction_of_peak)
        or resolved.component_threshold_fraction_of_peak <= 0.0
        or resolved.component_threshold_fraction_of_peak >= 1.0
    ):
        raise ValueError("component_threshold_fraction_of_peak must lie in (0,1)")
    if not np.isfinite(resolved.minimum_arc_coverage_deg) or not 0 < resolved.minimum_arc_coverage_deg <= 360:
        raise ValueError("minimum_arc_coverage_deg must lie in (0,360]")
    for key in ("minimum_arc_annular_flux_fraction", "minimum_arc_dominant_flux_fraction",
                "maximum_arc_radial_scatter_fraction"):
        if not np.isfinite(getattr(resolved, key)) or not 0 < getattr(resolved, key) <= 1:
            raise ValueError(f"{key} must lie in (0,1]")
    if not (np.isfinite(resolved.arc_radial_min_er) and np.isfinite(resolved.arc_radial_max_er)
            and 0 < resolved.arc_radial_min_er < resolved.arc_radial_max_er):
        raise ValueError("Connected-arc radial bounds must be positive and ordered")
    if resolved.max_source_attempts_per_lens < 1:
        raise ValueError("max_source_attempts_per_lens must be >= 1")
    if resolved.max_lens_replacements < 0:
        raise ValueError("max_lens_replacements must be >= 0")
    if resolved.global_sample_count is not None and resolved.global_sample_count < 1:
        raise ValueError("global_sample_count must be positive when provided")
    return resolved


def arc_morphology_passes(metrics, cfg):
    return (cfg.accept_connected_arcs
            and metrics["arc_angular_coverage_deg"] >= cfg.minimum_arc_coverage_deg
            and metrics["arc_annular_flux_fraction"] >= cfg.minimum_arc_annular_flux_fraction
            and metrics["arc_dominant_flux_fraction"] >= cfg.minimum_arc_dominant_flux_fraction
            and metrics["arc_radial_scatter_fraction"] <= cfg.maximum_arc_radial_scatter_fraction)


def _candidate_stride(
    cfg: MockMeasurementSelectionConfig,
    *,
    start_idx: int,
    count: int,
) -> int:
    if cfg.global_sample_count is not None:
        if int(start_idx) < 0 or int(start_idx) + int(count) > int(cfg.global_sample_count):
            raise ValueError(
                "mock measurement selection global_sample_count must cover the requested "
                f"experiment IDs: start={start_idx} count={count} global={cfg.global_sample_count}"
            )
        return int(cfg.global_sample_count)
    # Ordinary one-process runs may not know a wider experiment size.  Keeping
    # the stride above the highest requested experiment ID prevents collisions
    # with the primary lane for this invocation.  The chunk launcher supplies
    # the true global count for distributed large-mock runs.
    return max(1, int(start_idx) + int(count))


def _source_candidate_index(
    experiment_id: int,
    *,
    source_stride: int,
    lens_replacement: int,
    source_attempt: int,
    max_source_attempts_per_lens: int,
) -> int:
    lane = int(lens_replacement) * int(max_source_attempts_per_lens) + int(source_attempt)
    return int(experiment_id) + lane * int(source_stride)


def _lens_candidate_index(
    experiment_id: int,
    *,
    stride: int,
    lens_replacement: int,
) -> int:
    return int(experiment_id) + int(lens_replacement) * int(stride)


def _stack_optional(values: Sequence[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
    if not values:
        return None
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError("mock measurement selection produced mixed optional tensor presence")
    return torch.stack([value for value in values if value is not None], dim=0)


def _component_metrics_batch(
    rendered_source_only: torch.Tensor,
    *,
    smoothing_sigma_pix: float,
    threshold_fraction_of_peak: float,
) -> List[Dict[str, float]]:
    rendered_cpu = rendered_source_only.detach().cpu()
    return [
        source_component_metrics(
            rendered_cpu[index].numpy(),
            smoothing_sigma_pix=float(smoothing_sigma_pix),
            threshold_fraction_of_peak=float(threshold_fraction_of_peak),
        )
        for index in range(int(rendered_cpu.shape[0]))
    ]


def select_mock_measurement_block(
    *,
    dataset,
    mock_operator,
    start_idx: int,
    count: int,
    config: Any,
    population_config: Any = None,
    randomness_base_seed: int = 0,
    defer_population_amplitudes: bool = False,
    allow_incomplete: bool = False,
) -> Dict[str, Any]:
    """Return accepted ordinary-mock physical pairs.

    Production callers keep ``allow_incomplete=False`` and therefore receive
    exactly ``count`` accepted systems or a hard failure after the bounded
    deterministic retry budget is exhausted.  Validation callers may set
    ``allow_incomplete=True`` to receive accepted systems plus structured
    failure records instead of terminating the audit.

    The returned tensors remain on CPU, matching ``HDF5LensDataset.get_block``.
    Selection rendering is performed on ``mock_operator.device`` and uses the
    same public forward path as subsequent clean mock measurement construction.
    """

    cfg = resolve_mock_measurement_selection_config(config)
    if not cfg.enabled:
        raise ValueError("select_mock_measurement_block requires enabled=true")
    if int(count) < 1:
        raise ValueError(f"count must be positive, got {count}")
    if not hasattr(dataset, "get_by_stream_indices"):
        raise TypeError(
            "mock measurement selection requires a dataset implementing "
            "get_by_stream_indices(source_indices, lens_indices)"
        )

    start_idx = int(start_idx)
    count = int(count)
    stride = _candidate_stride(cfg, start_idx=start_idx, count=count)
    # Source candidates do not need the strict disjoint lens-lane spacing.  An odd
    # 2*N+1 offset avoids short modulo cycles when a source-dataset length happens
    # to be an integer multiple of the global experiment size (e.g. 5000).
    source_stride = 2 * int(stride) + 1
    experiment_ids = [start_idx + local_index for local_index in range(count)]

    population_cfg = resolve_mock_population_config(population_config)
    population_targets = None
    if population_cfg.enabled:
        population_targets = draw_mock_population_targets(
            config=population_config,
            global_sample_indices=experiment_ids,
            base_seed=int(randomness_base_seed),
            population_size=int(stride),
        )

    accepted_source: List[Optional[torch.Tensor]] = [None] * count
    accepted_kappa: List[Optional[torch.Tensor]] = [None] * count
    accepted_lens_light: List[Optional[torch.Tensor]] = [None] * count
    accepted_source_redshift: List[Optional[torch.Tensor]] = [None] * count
    accepted_lens_redshift: List[Optional[torch.Tensor]] = [None] * count
    records: List[Optional[Dict[str, Any]]] = [None] * count

    unresolved = list(range(count))
    last_failure: Dict[int, Dict[str, Any]] = {}
    boundary_attempts = []
    boundary_policy = cfg.source_boundary_filter

    for lens_replacement in range(int(cfg.max_lens_replacements) + 1):
        if not unresolved:
            break
        lens_good_slots: List[int] = []
        er_by_slot: Dict[int, float] = {}

        # ER depends only on the lens.  Load one source candidate together with
        # each lens to keep the dataset API simple, but do no source rendering
        # until the ER lower bound has passed.
        lens_indices = [
            _lens_candidate_index(
                experiment_ids[slot],
                stride=stride,
                lens_replacement=lens_replacement,
            )
            for slot in unresolved
        ]
        initial_source_indices = [
            _source_candidate_index(
                experiment_ids[slot],
                source_stride=source_stride,
                lens_replacement=lens_replacement,
                source_attempt=0,
                max_source_attempts_per_lens=cfg.max_source_attempts_per_lens,
            )
            for slot in unresolved
        ]
        block = dataset.get_by_stream_indices(initial_source_indices, lens_indices)
        source_block, kappa_block, lens_light_block, source_z_block, lens_z_block = block
        lens_population_by_slot = {}
        lens_realization_ok = None
        if population_targets is not None:
            target_er = population_targets["target_einstein_radius_arcsec"][unresolved].to(
                device=mock_operator.device, dtype=kappa_block.dtype
            )
            kappa_scaled, lens_meta = realize_einstein_radius(
                kappa_block.to(mock_operator.device),
                target_er_arcsec=target_er,
                kappa_fov_arcsec=float(mock_operator.kappa_fov),
            )
            lens_realization_ok = (
                lens_meta["einstein_radius_relative_error"]
                <= float(population_cfg.einstein_radius_tolerance_fraction)
            ).detach().cpu()
            kappa_block = kappa_scaled.detach().cpu()
            # ER realization is a global kappa normalization only.  The paired
            # lens-light morphology remains exactly on its native fixed grid.
            for batch_pos, slot in enumerate(unresolved):
                lens_population_by_slot[slot] = {
                    key: float(value[batch_pos].detach().cpu())
                    for key, value in lens_meta.items()
                }
        with torch.no_grad():
            er_values = einstein_radius_hard(
                kappa_block[:, 0].to(mock_operator.device),
                pixel_scale=float(mock_operator.kappa_pixel_scale),
            ).detach().cpu()

        next_lens_unresolved: List[int] = []
        for batch_pos, slot in enumerate(unresolved):
            er_arcsec = float(er_values[batch_pos].item())
            er_by_slot[slot] = er_arcsec
            if lens_realization_ok is not None and not bool(lens_realization_ok[batch_pos]):
                failure = {
                    "reason": "population_einstein_radius_realization_tolerance",
                    "einstein_radius_arcsec": er_arcsec,
                    "lens_replacement": int(lens_replacement),
                    "lens_logical_index": int(lens_indices[batch_pos]),
                }
                failure.update(lens_population_by_slot.get(slot, {}))
                last_failure[slot] = failure
                next_lens_unresolved.append(slot)
                continue
            if er_arcsec + 1.0e-12 >= float(cfg.minimum_einstein_radius_arcsec):
                lens_good_slots.append(slot)
            else:
                last_failure[slot] = {
                    "reason": "einstein_radius_below_minimum",
                    "einstein_radius_arcsec": er_arcsec,
                    "lens_replacement": int(lens_replacement),
                    "lens_logical_index": int(lens_indices[batch_pos]),
                }
                next_lens_unresolved.append(slot)

        source_unresolved = list(lens_good_slots)
        initial_position_by_slot = {slot: pos for pos, slot in enumerate(unresolved)}
        for source_attempt in range(int(cfg.max_source_attempts_per_lens)):
            if not source_unresolved:
                break
            source_indices = [
                _source_candidate_index(
                    experiment_ids[slot],
                    source_stride=source_stride,
                    lens_replacement=lens_replacement,
                    source_attempt=source_attempt,
                    max_source_attempts_per_lens=cfg.max_source_attempts_per_lens,
                )
                for slot in source_unresolved
            ]
            lens_indices_try = [
                _lens_candidate_index(
                    experiment_ids[slot],
                    stride=stride,
                    lens_replacement=lens_replacement,
                )
                for slot in source_unresolved
            ]
            if source_attempt == 0:
                positions = [initial_position_by_slot[slot] for slot in source_unresolved]
                source_try = source_block[positions]
                kappa_try = kappa_block[positions]
                lens_light_try = None if lens_light_block is None else lens_light_block[positions]
                source_z_try = None if source_z_block is None else source_z_block[positions]
                lens_z_try = None if lens_z_block is None else lens_z_block[positions]
            else:
                (
                    source_try,
                    _kappa_raw_unused,
                    _lens_light_raw_unused,
                    source_z_try,
                    _lens_z_raw_unused,
                ) = dataset.get_by_stream_indices(source_indices, lens_indices_try)
                # The lens is fixed throughout source retries. Reuse the already
                # population-scaled lens instead of reloading/retransforming it.
                positions = [initial_position_by_slot[slot] for slot in source_unresolved]
                kappa_try = kappa_block[positions]
                lens_light_try = None if lens_light_block is None else lens_light_block[positions]
                lens_z_try = None if lens_z_block is None else lens_z_block[positions]

            source_population_by_slot = {}
            source_realization_ok = None
            if population_targets is not None:
                if population_cfg.source_hlr_distribution == "native_cosmos":
                    source_scaled, source_meta = realize_source_hlr_native(
                        source_try.to(mock_operator.device),
                        source_fov_arcsec=float(mock_operator.source_fov),
                    )
                else:
                    target_hlr = population_targets["target_source_hlr_arcsec"][source_unresolved].to(
                        device=mock_operator.device, dtype=source_try.dtype
                    )
                    source_scaled, source_meta = realize_source_hlr(
                        source_try.to(mock_operator.device),
                        target_hlr_arcsec=target_hlr,
                        source_fov_arcsec=float(mock_operator.source_fov),
                        correction_iterations=int(population_cfg.source_hlr_correction_iterations),
                    )
                source_realization_ok = (
                    source_meta["source_hlr_relative_error"]
                    <= float(population_cfg.source_hlr_tolerance_fraction)
                ).detach().cpu()
                source_try = source_scaled.detach().cpu()
                for batch_pos, slot in enumerate(source_unresolved):
                    source_population_by_slot[slot] = {
                        key: float(value[batch_pos].detach().cpu())
                        for key, value in source_meta.items()
                    }
            # Filter the FINAL source grid, before expensive lensing/rendering. Do
            # not advance any stochastic stream or renumber scientific sample IDs.
            if boundary_policy.enabled:
                boundary_values = source_boundary_metrics(source_try, boundary_policy.border_width_pixels,
                    peak_thresholds=[boundary_policy.max_border_peak_fraction])
                rejected = source_boundary_rejected(boundary_values, boundary_policy).detach().cpu().tolist()
                for pos, slot in enumerate(source_unresolved):
                    flux = float(boundary_values['border_flux_fraction'][pos])
                    peak = float(boundary_values['border_peak_fraction'][pos])
                    contact_length = int(boundary_values[f'border_contact_length_above_{boundary_policy.max_border_peak_fraction:.12g}'][pos])
                    boundary_attempts.append(dict(experiment_sample_id=int(experiment_ids[slot]),
                        source_logical_index=int(source_indices[pos]), lens_replacement=int(lens_replacement),
                        source_attempt=int(source_attempt), border_flux_fraction=flux,
                        border_peak_fraction=peak, border_contact_length_above_threshold=contact_length, rejected=bool(rejected[pos])))
                    if rejected[pos]:
                        last_failure[slot] = dict(reason='source_boundary_flux', source_logical_index=int(source_indices[pos]),
                            source_attempt=int(source_attempt), lens_replacement=int(lens_replacement),
                            border_flux_fraction=flux, border_peak_fraction=peak, border_contact_length_above_threshold=contact_length)
                keep = [pos for pos, bad in enumerate(rejected) if not bad]
                boundary_retry = [slot for slot, bad in zip(source_unresolved, rejected) if bad]
                if not keep:
                    source_unresolved = boundary_retry
                    continue
                # Continue with the retained systems only; preserve the corresponding
                # population metadata, lens tensors and source candidate indices.
                source_unresolved = [source_unresolved[pos] for pos in keep]
                source_indices = [source_indices[pos] for pos in keep]
                lens_indices_try = [lens_indices_try[pos] for pos in keep]
                source_try = source_try[keep]
                kappa_try = kappa_try[keep]
                lens_light_try = None if lens_light_try is None else lens_light_try[keep]
                source_z_try = None if source_z_try is None else source_z_try[keep]
                lens_z_try = None if lens_z_try is None else lens_z_try[keep]
                if source_realization_ok is not None:
                    source_realization_ok = source_realization_ok[keep]
                # Keep boundary rejects as unresolved for the next deterministic retry.
            else:
                boundary_retry = []
            with torch.no_grad():
                rendered = mock_operator.forward(
                    source_try.to(mock_operator.device),
                    kappa_try.to(mock_operator.device),
                    gt_input=True,
                    mock_gt_already_scaled=True,
                )
            metrics = _component_metrics_batch(
                rendered,
                smoothing_sigma_pix=cfg.component_smoothing_sigma_pix,
                threshold_fraction_of_peak=cfg.component_threshold_fraction_of_peak,
            )

            # Use the same canonical raw-kappa peak that owns selection ER.
            centers = einstein_radius_auto_center_yx(kappa_try[:, 0]).detach().cpu().numpy()
            kh, kw = kappa_try.shape[-2:]
            ih, iw = rendered.shape[-2:]
            kscale = float(mock_operator.kappa_pixel_scale)
            iscale = float(getattr(mock_operator, "image_pixel_scale", kscale))
            for pos, slot in enumerate(source_unresolved):
                center = ((centers[pos] - np.array([(kh-1)/2, (kw-1)/2]))
                          * kscale / iscale
                          + np.array([(ih-1)/2, (iw-1)/2]))
                metrics[pos].update(connected_arc_metrics(rendered[pos].detach().cpu().numpy(),
                    center_yx=center, einstein_radius_pixels=er_by_slot[slot] / iscale,
                    smoothing_sigma_pix=cfg.component_smoothing_sigma_pix,
                    threshold_fraction_of_peak=cfg.component_threshold_fraction_of_peak,
                    radial_min_er=cfg.arc_radial_min_er, radial_max_er=cfg.arc_radial_max_er))

            retry_slots: List[int] = list(boundary_retry)
            for batch_pos, slot in enumerate(source_unresolved):
                if source_realization_ok is not None and not bool(source_realization_ok[batch_pos]):
                    failure = {
                        "reason": "population_source_hlr_realization_tolerance",
                        "einstein_radius_arcsec": float(er_by_slot[slot]),
                        "source_attempt": int(source_attempt),
                        "lens_replacement": int(lens_replacement),
                        "source_logical_index": int(source_indices[batch_pos]),
                        "lens_logical_index": int(lens_indices_try[batch_pos]),
                    }
                    failure.update(source_population_by_slot.get(slot, {}))
                    last_failure[slot] = failure
                    retry_slots.append(slot)
                    continue
                metric = metrics[batch_pos]
                component_count = int(metric["significant_connected_component_count"])
                multiple = component_count >= int(cfg.minimum_lensed_source_components)
                arc_accepted = bool(arc_morphology_passes(metric, cfg))
                if multiple or arc_accepted:
                    accepted_source[slot] = source_try[batch_pos].detach().cpu()
                    accepted_kappa[slot] = kappa_try[batch_pos].detach().cpu()
                    accepted_lens_light[slot] = (
                        None
                        if lens_light_try is None
                        else lens_light_try[batch_pos].detach().cpu()
                    )
                    accepted_source_redshift[slot] = (
                        None if source_z_try is None else source_z_try[batch_pos].detach().cpu()
                    )
                    accepted_lens_redshift[slot] = (
                        None if lens_z_try is None else lens_z_try[batch_pos].detach().cpu()
                    )
                    stream_indices = (
                        dataset.resolve_stream_indices(
                            [int(source_indices[batch_pos])],
                            [int(lens_indices_try[batch_pos])],
                        )
                        if hasattr(dataset, "resolve_stream_indices")
                        else None
                    )
                    lens_metadata = (
                        dataset.resolve_lens_metadata([int(lens_indices_try[batch_pos])])
                        if hasattr(dataset, "resolve_lens_metadata")
                        else None
                    )
                    records[slot] = {
                        "experiment_sample_id": int(experiment_ids[slot]),
                        "source_logical_index": int(source_indices[batch_pos]),
                        "lens_logical_index": int(lens_indices_try[batch_pos]),
                        "source_stream_index": (
                            None if stream_indices is None else int(stream_indices["source"][0])
                        ),
                        "kappa_stream_index": (
                            None if stream_indices is None else int(stream_indices["kappa"][0])
                        ),
                        "lens_light_stream_index": (
                            None
                            if stream_indices is None or stream_indices["lens_light"] is None
                            else int(stream_indices["lens_light"][0])
                        ),
                        "lens_subhalo_id": (
                            None
                            if lens_metadata is None or lens_metadata["subhalo_id"][0] is None
                            else int(lens_metadata["subhalo_id"][0])
                        ),
                        "lens_camera": (
                            None
                            if lens_metadata is None or lens_metadata["camera"][0] is None
                            else str(lens_metadata["camera"][0])
                        ),
                        "einstein_radius_arcsec": float(er_by_slot[slot]),
                        "significant_connected_component_count": component_count,
                        "acceptance_reason": "multiple_components" if multiple else "connected_arc_or_ring",
                        **{key: float(value) for key, value in metric.items() if key.startswith("arc_")},
                        "main_peak_component_flux_fraction": float(
                            metric["main_peak_component_flux_fraction"]
                        ),
                        "detached_significant_flux_fraction": float(
                            metric["detached_significant_flux_fraction"]
                        ),
                        "second_largest_component_flux_fraction": float(
                            metric["second_largest_component_flux_fraction"]
                        ),
                        "source_attempt": int(source_attempt),
                        "source_attempt_count": int(source_attempt) + 1,
                        "lens_replacement_count": int(lens_replacement),
                    }
                    if boundary_policy.enabled:
                        records[slot].update({
                            "source_boundary_border_flux_fraction": float(boundary_values["border_flux_fraction"][keep[batch_pos]]),
                            "source_boundary_border_peak_fraction": float(boundary_values["border_peak_fraction"][keep[batch_pos]]),
                        })
                    if population_targets is not None:
                        records[slot].update(lens_population_by_slot[slot])
                        records[slot].update(source_population_by_slot[slot])
                        records[slot].update(
                            {
                                "target_log10_peak_contrast": float(
                                    population_targets["target_log10_peak_contrast"][slot]
                                ),
                                "amplitude_percentile": float(
                                    population_targets["amplitude_percentile"][slot]
                                ),
                            }
                        )
                else:
                    last_failure[slot] = {
                        "reason": "insufficient_multiple_components_or_connected_arc",
                        "einstein_radius_arcsec": float(er_by_slot[slot]),
                        "component_count": component_count,
                        "source_attempt": int(source_attempt),
                        "lens_replacement": int(lens_replacement),
                        "source_logical_index": int(source_indices[batch_pos]),
                        "lens_logical_index": int(lens_indices_try[batch_pos]),
                    }
                    retry_slots.append(slot)
            source_unresolved = retry_slots

        # Any lens that passed ER but exhausted all source attempts is treated as
        # unsuitable for this measurement-selection contract and moves to the
        # next deterministic replacement-lens lane.
        next_lens_unresolved.extend(source_unresolved)
        unresolved = sorted(set(next_lens_unresolved))

    failure_records = []
    if unresolved:
        for slot in unresolved:
            failure = {
                "experiment_sample_id": int(experiment_ids[slot]),
                **last_failure.get(slot, {"reason": "unknown"}),
            }
            if population_targets is not None:
                failure.update({
                    "target_source_hlr_arcsec": float(population_targets["target_source_hlr_arcsec"][slot]),
                    "target_einstein_radius_arcsec": float(population_targets["target_einstein_radius_arcsec"][slot]),
                    "target_log10_peak_contrast": float(population_targets["target_log10_peak_contrast"][slot]),
                    "amplitude_percentile": float(population_targets["amplitude_percentile"][slot]),
                })
            failure_records.append(failure)
        if not bool(allow_incomplete):
            details = failure_records[:10]
            raise RuntimeError(
                "Mock measurement selection could not fill the requested batch after "
                f"{cfg.max_lens_replacements + 1} lens candidates and "
                f"{cfg.max_source_attempts_per_lens} source attempts per lens. "
                f"Unresolved={len(unresolved)}/{count}; first failures={details}. "
                "Increase the bounded fallback limits or inspect the affected lens maps; "
                "the batch is intentionally not silently shrunk."
            )

    if not bool(allow_incomplete):
        if any(value is None for value in accepted_source) or any(value is None for value in accepted_kappa):
            raise RuntimeError("internal mock measurement selection error: incomplete accepted tensors")
        if any(record is None for record in records):
            raise RuntimeError("internal mock measurement selection error: incomplete provenance")

    accepted_slots = [slot for slot, value in enumerate(accepted_source) if value is not None]
    if accepted_slots:
        source = torch.stack([accepted_source[slot] for slot in accepted_slots], dim=0)
        kappa = torch.stack([accepted_kappa[slot] for slot in accepted_slots], dim=0)
        lens_values = [accepted_lens_light[slot] for slot in accepted_slots]
        source_z_values = [accepted_source_redshift[slot] for slot in accepted_slots]
        lens_z_values = [accepted_lens_redshift[slot] for slot in accepted_slots]
        lens_light = _stack_optional(lens_values)
        source_redshift = _stack_optional(source_z_values)
        lens_redshift = _stack_optional(lens_z_values)
    else:
        source = source_block[:0].detach().cpu()
        kappa = kappa_block[:0].detach().cpu()
        lens_light = None if lens_light_block is None else lens_light_block[:0].detach().cpu()
        source_redshift = None if source_z_block is None else source_z_block[:0].detach().cpu()
        lens_redshift = None if lens_z_block is None else lens_z_block[:0].detach().cpu()
    accepted_records = [records[slot] for slot in accepted_slots if records[slot] is not None]

    source_amplitude = lens_light_amplitude = None
    if population_targets is not None and not bool(defer_population_amplitudes) and accepted_records:
        if lens_light is None:
            raise RuntimeError("mock_population peak-contrast realization requires lens light")
        with torch.no_grad():
            unit_components = mock_operator.forward_measurement_components_with_amplitudes(
                source.to(mock_operator.device),
                kappa.to(mock_operator.device),
                lens_light.to(mock_operator.device),
                source_amplitude=1.0,
                lens_light_amplitude=1.0,
                gt_input=True,
            )
        solved = solve_peak_contrast_amplitudes(
            unit_source_peak=unit_components["source"].amax(dim=(1, 2, 3)).detach().cpu(),
            unit_lens_light_peak=unit_components["lens_light"].amax(dim=(1, 2, 3)).detach().cpu(),
            target_log10_contrast=population_targets["target_log10_peak_contrast"],
            amplitude_percentile=population_targets["amplitude_percentile"],
            config=population_config,
        )
        source_amplitude = solved["source_amplitude"]
        lens_light_amplitude = solved["lens_light_amplitude"]
        for sample_index, record in enumerate(accepted_records):
            record.update({
                "unit_source_peak": float(solved["unit_source_peak"][sample_index]),
                "unit_lens_light_peak": float(solved["unit_lens_light_peak"][sample_index]),
                "unit_peak_ratio": float(solved["unit_peak_ratio"][sample_index]),
                "source_amplitude_support_min": float(solved["source_amplitude_support_min"][sample_index]),
                "source_amplitude_support_max": float(solved["source_amplitude_support_max"][sample_index]),
                "source_amplitude": float(source_amplitude[sample_index, 0, 0, 0]),
                "lens_light_amplitude": float(lens_light_amplitude[sample_index, 0, 0, 0]),
                "realized_log10_peak_contrast": float(solved["realized_log10_peak_contrast"][sample_index]),
            })

    return {
        "source": source,
        "convergence": kappa,
        "lens_light": lens_light,
        "source_redshift": source_redshift,
        "lens_redshift": lens_redshift,
        "source_amplitude": source_amplitude,
        "lens_light_amplitude": lens_light_amplitude,
        "records": accepted_records,
        "failures": failure_records,
        "config": {
            "minimum_einstein_radius_arcsec": float(cfg.minimum_einstein_radius_arcsec),
            "minimum_lensed_source_components": int(cfg.minimum_lensed_source_components),
            **{key: getattr(cfg, key) for key in ("accept_connected_arcs", "minimum_arc_coverage_deg",
                "minimum_arc_annular_flux_fraction", "minimum_arc_dominant_flux_fraction",
                "maximum_arc_radial_scatter_fraction", "arc_radial_min_er", "arc_radial_max_er")},
            "component_smoothing_sigma_pix": float(cfg.component_smoothing_sigma_pix),
            "component_threshold_fraction_of_peak": float(
                cfg.component_threshold_fraction_of_peak
            ),
            "max_source_attempts_per_lens": int(cfg.max_source_attempts_per_lens),
            "max_lens_replacements": int(cfg.max_lens_replacements),
            "global_sample_count": (
                None if cfg.global_sample_count is None else int(cfg.global_sample_count)
            ),
            "candidate_stride": int(stride),
            "source_candidate_stride": int(source_stride),
            "mock_population_enabled": bool(population_cfg.enabled),
            "population_amplitudes_deferred": bool(defer_population_amplitudes),
            "allow_incomplete": bool(allow_incomplete),
            "source_boundary_filter": vars(boundary_policy),
            "source_boundary_diagnostics": {
                "candidate_attempts": len(boundary_attempts),
                "rejected_attempts": sum(bool(row["rejected"]) for row in boundary_attempts),
                "rejected_unique_source_indices": len({row["source_logical_index"] for row in boundary_attempts if row["rejected"]}),
                "affected_sample_ids": len({row["experiment_sample_id"] for row in boundary_attempts if row["rejected"]}),
                "attempts": boundary_attempts,
            },
            "requested_count": int(count),
            "accepted_count": int(len(accepted_records)),
            "failure_count": int(len(failure_records)),
        },
    }


def selection_records_to_extra_gt(records: Sequence[Mapping[str, Any]]) -> Dict[str, torch.Tensor]:
    """Convert accepted-record provenance to compact per-sample bundle tensors."""

    if not records:
        return {}

    def _long(key: str, default: int = -1) -> torch.Tensor:
        values = []
        for record in records:
            value = record.get(key, default)
            values.append(int(default if value is None else value))
        return torch.tensor(values, dtype=torch.int64)

    def _float(key: str, default: float = float("nan")) -> torch.Tensor:
        return torch.tensor([float(record.get(key, default)) for record in records], dtype=torch.float32)

    out = {
        "measurement_selection_source_logical_index": _long("source_logical_index"),
        "measurement_selection_lens_logical_index": _long("lens_logical_index"),
        "measurement_selection_source_stream_index": _long("source_stream_index"),
        "measurement_selection_kappa_stream_index": _long("kappa_stream_index"),
        "measurement_selection_lens_light_stream_index": _long("lens_light_stream_index"),
        "measurement_selection_lens_subhalo_id": _long("lens_subhalo_id"),
        "measurement_selection_gt_er_arcsec": _float("einstein_radius_arcsec"),
        "measurement_selection_component_count": _long("significant_connected_component_count"),
        "measurement_selection_main_component_flux_fraction": _float("main_peak_component_flux_fraction"),
        "measurement_selection_detached_flux_fraction": _float("detached_significant_flux_fraction"),
        "measurement_selection_second_component_flux_fraction": _float("second_largest_component_flux_fraction"),
        "measurement_selection_source_attempt_count": _long("source_attempt_count"),
        "measurement_selection_lens_replacement_count": _long("lens_replacement_count"),
    }
    for key in ("arc_angular_coverage_deg", "arc_annular_flux_fraction",
                "arc_dominant_flux_fraction", "arc_radial_scatter_fraction"):
        out["measurement_selection_" + key] = _float(key)
    if any("target_source_hlr_arcsec" in record for record in records):
        out.update(
            {
                "mock_population_target_source_hlr_arcsec": _float("target_source_hlr_arcsec"),
                "mock_population_native_source_hlr_arcsec": _float("native_source_hlr_arcsec"),
                "mock_population_native_source_hlr_flux_centroid_arcsec": _float("native_source_hlr_flux_centroid_arcsec"),
                "mock_population_native_source_hlr_brightest_pixel_arcsec": _float("native_source_hlr_brightest_pixel_arcsec"),
                "mock_population_native_source_hlr_image_center_arcsec": _float("native_source_hlr_image_center_arcsec"),
                "mock_population_native_source_peak": _float("native_source_peak"),
                "mock_population_native_core_flux_center_offset_pixels": _float("native_core_flux_center_offset_pixels"),
                "mock_population_native_core_image_center_offset_pixels": _float("native_core_image_center_offset_pixels"),
                "mock_population_native_bright_core_threshold_nonpositive": _float("native_bright_core_threshold_nonpositive"),
                "mock_population_realized_source_hlr_arcsec": _float("realized_source_hlr_arcsec"),
                "mock_population_source_scale_factor": _float("source_scale_factor"),
                "mock_population_source_border_flux_fraction": _float("source_border_flux_fraction"),
                "mock_population_source_hlr_rescaled": _float("source_hlr_rescaled"),
                "mock_population_target_er_arcsec": _float("target_einstein_radius_arcsec"),
                "mock_population_native_er_arcsec": _float("native_einstein_radius_arcsec"),
                "mock_population_realized_er_arcsec": _float("realized_einstein_radius_arcsec"),
                "mock_population_kappa_amplitude_scale": _float("kappa_amplitude_scale"),
                "mock_population_target_log10_peak_contrast": _float("target_log10_peak_contrast"),
                "mock_population_realized_log10_peak_contrast": _float("realized_log10_peak_contrast"),
                "mock_population_amplitude_percentile": _float("amplitude_percentile"),
                "mock_population_unit_source_peak": _float("unit_source_peak"),
                "mock_population_unit_lens_light_peak": _float("unit_lens_light_peak"),
                "mock_population_source_amplitude_support_min": _float("source_amplitude_support_min"),
                "mock_population_source_amplitude_support_max": _float("source_amplitude_support_max"),
                "mock_population_source_amplitude": _float("source_amplitude"),
                "mock_population_lens_light_amplitude": _float("lens_light_amplitude"),
                "mock_population_source_over_lens_arc_flux_ratio": _float("source_over_lens_arc_flux_ratio"),
            }
        )
    return out


def save_mock_measurement_selection_manifest(
    path,
    *,
    records: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> Path:
    """Atomically persist one human-readable accepted-cohort manifest."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "sample_count": int(len(records)),
        "config": dict(config),
        "records": [dict(record) for record in records],
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return path


def summarize_mock_measurement_selection(
    selection_gt: Mapping[str, Any],
    *,
    config: Any,
    sample_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Validate persisted selection provenance and return aggregate QC."""

    cfg = resolve_mock_measurement_selection_config(config)
    if not cfg.enabled:
        return {"enabled": False}
    required = (
        "measurement_selection_gt_er_arcsec",
        "measurement_selection_component_count",
        "measurement_selection_source_attempt_count",
        "measurement_selection_lens_replacement_count",
    )
    missing = [key for key in required if key not in selection_gt]
    if missing:
        raise ValueError(f"missing mock measurement-selection provenance keys {missing}")

    er = torch.as_tensor(selection_gt[required[0]]).detach().cpu().numpy().reshape(-1)
    components = torch.as_tensor(selection_gt[required[1]]).detach().cpu().numpy().reshape(-1)
    source_attempts = torch.as_tensor(selection_gt[required[2]]).detach().cpu().numpy().reshape(-1)
    lens_replacements = torch.as_tensor(selection_gt[required[3]]).detach().cpu().numpy().reshape(-1)
    n = int(er.size)
    if not (components.size == source_attempts.size == lens_replacements.size == n):
        raise ValueError("mock measurement-selection provenance arrays have inconsistent lengths")
    if n < 1:
        raise ValueError("mock measurement-selection provenance is empty")

    er_bad = er + 1.0e-12 < float(cfg.minimum_einstein_radius_arcsec)
    component_bad = components < int(cfg.minimum_lensed_source_components)
    if cfg.accept_connected_arcs and np.any(component_bad):
        arc_fields = ("arc_angular_coverage_deg", "arc_annular_flux_fraction",
                      "arc_dominant_flux_fraction", "arc_radial_scatter_fraction")
        missing = [key for key in arc_fields if "measurement_selection_" + key not in selection_gt]
        if missing:
            raise ValueError(f"Persisted connected-arc selection contract failed: bad_systems={int(np.count_nonzero(component_bad))}; lacks morphology provenance: {missing}")
        arc = {key: torch.as_tensor(selection_gt["measurement_selection_" + key]).cpu().numpy().reshape(-1)
               for key in arc_fields}
        if any(value.size != n for value in arc.values()):
            raise ValueError("Connected-arc provenance has inconsistent sample lengths")
        arc_ok = np.array([arc_morphology_passes({key: value[i] for key, value in arc.items()}, cfg)
                           for i in range(n)])
        component_bad &= ~arc_ok
    component_bad |= components < 1
    bad = np.asarray(er_bad | component_bad | ~np.isfinite(er) | ~np.isfinite(components), dtype=bool)
    if np.any(bad):
        if sample_ids is None:
            examples = np.flatnonzero(bad)[:10].astype(int).tolist()
        else:
            ids = np.asarray(list(sample_ids), dtype=np.int64).reshape(-1)
            if ids.size != n:
                raise ValueError(
                    f"sample_ids length {ids.size} does not match selection provenance length {n}"
                )
            examples = ids[bad][:10].astype(int).tolist()
        raise ValueError(
            "Persisted mock measurement-selection contract failed: "
            f"bad_systems={int(np.count_nonzero(bad))}, examples={examples}."
        )

    unique_components, component_counts = np.unique(components.astype(np.int64), return_counts=True)
    return {
        "enabled": True,
        "sample_count": n,
        "minimum_einstein_radius_arcsec": float(cfg.minimum_einstein_radius_arcsec),
        "minimum_lensed_source_components": int(cfg.minimum_lensed_source_components),
        "gt_er_arcsec": {
            "min": float(np.min(er)),
            "median": float(np.median(er)),
            "max": float(np.max(er)),
        },
        "component_count_histogram": {
            str(int(value)): int(count)
            for value, count in zip(unique_components, component_counts)
        },
        "source_retried_systems": int(np.count_nonzero(source_attempts > 1)),
        "lens_replaced_systems": int(np.count_nonzero(lens_replacements > 0)),
        "max_source_attempt_count": int(np.max(source_attempts)),
        "max_lens_replacement_count": int(np.max(lens_replacements)),
        "contract_violations": 0,
    }
