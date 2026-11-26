"""Native source-grid edge-emission diagnostics and optional acceptance policy."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class SourceBoundaryPolicy:
    enabled: bool = False
    border_width_pixels: int = 3
    max_border_flux_fraction: float = 0.005
    max_border_peak_fraction: float = 0.01
    min_border_contact_pixels: int = 1


def parse_source_boundary_policy(config):
    config = {} if config is None else config
    def get(key, default):
        return config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)
    policy = SourceBoundaryPolicy(**{key: get(key, getattr(SourceBoundaryPolicy, key)) for key in
        ('enabled', 'border_width_pixels', 'max_border_flux_fraction', 'max_border_peak_fraction', 'min_border_contact_pixels')})
    if type(policy.enabled) is not bool:
        raise ValueError('source_boundary_filter.enabled must be boolean')
    if type(policy.border_width_pixels) is not int or policy.border_width_pixels < 1:
        raise ValueError('source_boundary_filter.border_width_pixels must be a positive integer')
    if type(policy.min_border_contact_pixels) is not int or policy.min_border_contact_pixels < 1:
        raise ValueError('source_boundary_filter.min_border_contact_pixels must be a positive integer')
    for name in ('max_border_flux_fraction', 'max_border_peak_fraction'):
        v = getattr(policy, name)
        if not math.isfinite(float(v)) or not 0 <= v <= 1:
            raise ValueError(f'source_boundary_filter.{name} must be finite and in [0,1]')
    return policy


def source_boundary_metrics(source, width, peak_thresholds=()):
    """Positive native/final-resized source light; source [B,1,H,W]."""
    if source.ndim != 4 or source.shape[1] != 1 or min(source.shape[-2:]) < 3:
        raise ValueError('source must have shape [B,1,H,W], spatial dimensions >= 3')
    h, w = source.shape[-2:]
    if not 1 <= width < (min(h, w) + 1) // 2:
        raise ValueError(f'border width {width} is too large for source grid {h}x{w}')
    positive = source[:, 0].clamp_min(0)
    if not bool(torch.isfinite(source).all()):
        raise ValueError('source boundary metrics require finite pixels')
    edge = positive.clone()
    edge[:, width:-width, width:-width] = 0
    total = positive.sum(dim=(-2,-1))
    peak = positive.amax(dim=(-2,-1))
    edge_flux = edge.sum(dim=(-2,-1))
    edge_peak = edge.amax(dim=(-2,-1))
    result = {
        'border_flux_fraction': torch.where(total > 0, edge_flux / total.clamp_min(1e-30), torch.ones_like(total)),
        'border_peak_fraction': torch.where(peak > 0, edge_peak / peak.clamp_min(1e-30), torch.ones_like(peak)),
    }
    for threshold in peak_thresholds:
        threshold = float(threshold)
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('peak thresholds must be finite and in [0,1]')
        count = ((edge > threshold * peak[:, None, None]) & (edge > 0)).sum(dim=(-2, -1))
        result[f'border_peak_pixels_above_{threshold:.12g}'] = count  # diagnostic only
        # Longest contiguous above-threshold run on one of the FOUR outermost
        # edges. No wrapping across corners or pooling disconnected pixels.
        mask = (positive > threshold * peak[:, None, None]) & (positive > 0)
        sides = (mask[:, 0, :], mask[:, -1, :], mask[:, :, 0], mask[:, :, -1])
        longest = torch.zeros_like(count)
        for side in sides:
            streak = torch.zeros_like(count)
            for k in range(side.shape[1]):
                streak = torch.where(side[:, k], streak + 1, torch.zeros_like(streak))
                longest = torch.maximum(longest, streak)
        result[f'border_contact_length_above_{threshold:.12g}'] = longest
    return result


def source_boundary_rejected(metrics, policy):
    key = f'border_contact_length_above_{policy.max_border_peak_fraction:.12g}'
    if key not in metrics:
        raise ValueError('contact-length rule requires source_boundary_metrics(..., peak_thresholds=[policy.max_border_peak_fraction])')
    contact_fail = metrics[key] >= policy.min_border_contact_pixels
    return (metrics['border_flux_fraction'] > policy.max_border_flux_fraction) | contact_fail
