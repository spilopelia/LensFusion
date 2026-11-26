#!/usr/bin/env python3
"""Read-only native-ER survey of every mock campaign candidate; no normalization or MGE."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from utils.lensing_quantities import (
    _sorted_mean_convergence_profile, einstein_radius_auto_center_yx,
    einstein_radius_hard,
)


def crossing_report(kappa, pixel_scale, center):
    """Diagnostic interpolation of ALL brackets from the canonical profile.

    First/outermost are comparison conventions only, never production choices.
    Keep crossings outside complete apertures visible to diagnose the domain bug.
    """
    r, m, _ = _sorted_mean_convergence_profile(
        kappa, pixel_scale=pixel_scale, center_yx=center)
    ix = torch.nonzero((m[0, :-1] >= 1) & (m[0, 1:] < 1)).flatten()
    h, w = kappa.shape[-2:]
    cy, cx = (float(v) for v in center[0])
    limit = min(cy + .5, h - .5 - cy, cx + .5, w - .5 - cx) * pixel_scale
    radii = []
    for i in ix.tolist():
        # Same signed interpolation and epsilon policy as einstein_radius_hard.
        d = m[0, i+1] - m[0, i]
        f = ((1-m[0, i])/d).clamp(0, 1) if abs(float(d)) > 1e-12 else d.new_zeros(())
        radii.append(float(r[0, i] + f*(r[0, i+1]-r[0, i])))
    complete = [v for v in radii if math.isfinite(v) and v <= limit]
    canonical = float(einstein_radius_hard(kappa, pixel_scale, center_yx=center)[0])
    finite = bool(torch.isfinite(kappa).all())
    first = radii[0] if radii else None
    # Drop ONLY uniqueness: preserve current first-downward selection and boundary.
    relaxed = first if finite and first is not None and 0 < first <= limit else None
    return dict(canonical_er=canonical if math.isfinite(canonical) else None,
                all_downward_radii=radii, complete_downward_radii=complete,
                complete_aperture_limit=limit, finite_map=finite,
                drop_uniqueness_er=relaxed,
                old_unique_er=canonical if len(radii) == 1 else None,
                multiplicity_only_failure=(finite and len(radii) > 1 and relaxed is not None),
                outermost_complete_er=complete[-1] if finite and complete else None), r, m


def resolve_snapshot(version, explicit=None):
    """Match saved snapshots against the actual physical version, never newest mtime."""
    from omegaconf import OmegaConf
    from utils.mock_campaign import materialization_contract_sha256
    repo = Path(__file__).resolve().parents[2]
    version = version.resolve()
    if version.parent.name != 'versions' or version.parent.parent.name != 'precompute':
        raise ValueError('--precompute-version must point to precompute/versions/<physical-hash>')
    if not version.is_dir():
        raise FileNotFoundError(version)
    campaign = version.parents[2]
    paths = [explicit] if explicit is not None else sorted((campaign/'workflow/configs').glob('*.yaml'))
    matches, rejected = [], []
    for path in paths:
        cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        digest = materialization_contract_sha256(cfg, repo_root=repo)
        root = (Path(cfg['save_dir'])/cfg['name'])
        if not root.is_absolute():
            root = repo/root
        if digest[:12] == version.name and root.resolve() == campaign:
            matches.append((path, cfg))
        else:
            rejected.append(dict(path=str(path), computed_version=digest[:12]))
    if not matches:
        raise RuntimeError('No saved snapshot matches the requested physical version and campaign. '
            'Check original source/config, dataset size/mtime/order and frozen curation; '
            f'no fresh composition or identity bypass is used. Rejected: {rejected}')
    # Multiple inference/MGE snapshots may share the same physical input version.
    # All native-audit inputs must agree; retain all equivalent snapshot identities.
    def native_key(cfg):
        return json.dumps(dict(data=cfg['data'], num_images=cfg['num_images'],
            selection=cfg['mock_measurement_selection'], kappa_fov=cfg['task']['operator']['kappa_fov']), sort_keys=True)
    if len({native_key(cfg) for _, cfg in matches}) != 1:
        raise RuntimeError('Matched snapshots disagree on native audit inputs; choose --resolved-config explicitly')
    return matches


def config_summary(path, cfg):
    return dict(snapshot=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        name=cfg['name'], num_images=cfg['num_images'], seed=cfg.get('seed'),
        mock_randomness=cfg.get('mock_randomness'), data=cfg['data'],
        kappa_fov=cfg['task']['operator']['kappa_fov'],
        mock_population=cfg.get('mock_population'),
        selection=cfg['mock_measurement_selection'],
        full_reference=cfg['task'].get('lens_light_reference'),
        scalar_amplitudes=cfg['task']['operator'].get('amplitudes'),
        image_plane_regularizers=cfg['task']['operator'].get('regularizers', {}).get('image_plane'))


def main(argv=None):
    from data import get_dataset
    from utils.mock_measurement_selection import (
        resolve_mock_measurement_selection_config, _candidate_stride,
        _lens_candidate_index, _source_candidate_index,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precompute-version', required=True, type=Path)
    parser.add_argument('--resolved-config', type=Path,
                        help='Optional exact snapshot; otherwise discover by physical-contract hash')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error('threads must be positive')
    torch.set_num_threads(args.threads)
    matches = resolve_snapshot(args.precompute_version, args.resolved_config)
    summaries = [config_summary(p, cfg) for p, cfg in matches]
    cfg = matches[0][1]
    total = int(cfg['num_images'])
    selection_raw = dict(cfg['mock_measurement_selection'], global_sample_count=total)
    selection = resolve_mock_measurement_selection_config(selection_raw)
    if not selection.enabled:
        raise ValueError('This audit requires enabled mock measurement selection')
    stride = _candidate_stride(selection, start_idx=0, count=total)
    data_cfg = dict(cfg['data'], in_memory=False)
    dataset = get_dataset(**data_cfg)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    from omegaconf import OmegaConf
    OmegaConf.save(OmegaConf.create(cfg), args.output_dir/'matched_config.yaml')
    (args.output_dir/'config_summary.json').write_text(json.dumps(summaries, indent=2)+'\n')
    print(f'Physical version: {args.precompute_version.resolve()}', flush=True)
    print(f'Matched snapshots: {len(matches)}; campaign={cfg["name"]}; samples={total}', flush=True)
    print('Native ER only: no population normalization, source/arc selection, MGE or READY writes.', flush=True)
    cache, counts, initial_bad, rows_written = {}, {}, [], 0
    jsonl = args.output_dir/'candidates.jsonl'
    with jsonl.open('w') as stream, torch.no_grad():
        for lane in range(selection.max_lens_replacements + 1):
            counts[str(lane)] = Counter()
            for gid in range(total):
                li = _lens_candidate_index(gid, stride=stride, lens_replacement=lane)
                si = _source_candidate_index(gid, source_stride=2*stride+1,
                    lens_replacement=lane, source_attempt=0,
                    max_source_attempts_per_lens=selection.max_source_attempts_per_lens)
                metadata = dataset.resolve_lens_metadata([li])
                physical = int(metadata['kappa_stream_index'][0])
                if physical not in cache:
                    _, kappa, _, _, _ = dataset.get_by_stream_indices([si], [li])
                    kappa = kappa[:, 0]
                    positive = kappa.clamp_min(0)
                    center = einstein_radius_auto_center_yx(positive)
                    scale = float(cfg['task']['operator']['kappa_fov'])/(kappa.shape[-1]-1)
                    report, r, m = crossing_report(positive, scale, center)
                    report['original_map_finite'] = bool(torch.isfinite(kappa).all())
                    if not report['original_map_finite']:
                        reason = 'nonfinite_map'
                    elif not report['all_downward_radii']:
                        reason = 'no_downward_crossing'
                    elif len(report['all_downward_radii']) > 1:
                        reason = ('multiplicity_only' if report['multiplicity_only_failure']
                                  else 'multiple_crossings_and_other_failure')
                    elif report['drop_uniqueness_er'] is None:
                        reason = 'incomplete_aperture_or_nonpositive_radius'
                    else:
                        reason = 'pass'
                    report['failure_reason'] = reason
                    report['center_yx'] = center[0].tolist()
                    cache[physical] = report
                    if reason != 'pass':
                        torch.save(dict(radius=r.cpu(), mean_kappa=m.cpu(), center_yx=center.cpu()),
                            args.output_dir/f'profile_kappa{physical:06d}.pt')
                report = cache[physical]
                counts[str(lane)][report['failure_reason']] += 1
                if lane == 0 and report['failure_reason'] != 'pass':
                    initial_bad.append(gid)
                row = dict(global_sample_id=gid, replacement_lane=lane,
                    candidate_reachability='initial' if lane == 0 else 'potential_only',
                    logical_lens_index=li, lens_metadata=metadata, native=report)
                stream.write(json.dumps(row, allow_nan=False)+'\n')
                rows_written += 1
                if (gid+1) % 500 == 0 or gid+1 == total:
                    stream.flush()
                    print(f'lane={lane} samples={gid+1}/{total} unique_kappa_rows={len(cache)}', flush=True)
    unique_counts = Counter(v['failure_reason'] for v in cache.values())
    report = dict(schema='mock5000-native-er-audit-v1', physical_version=str(args.precompute_version.resolve()),
        snapshots=summaries, total_samples=total, candidate_occurrences=rows_written,
        unique_kappa_rows=len(cache), unique_row_failure_counts=dict(unique_counts),
        per_lane_failure_counts={lane: dict(value) for lane, value in counts.items()},
        initial_failed_sample_ids=initial_bad,
        initial_failed_chunk_ids=sorted({gid//int(json.loads(
            (args.precompute_version/'materialized/chunk_plan.json').read_text())['samples_per_gpu'])
            for gid in initial_bad}) if (args.precompute_version/'materialized/chunk_plan.json').is_file() else None,
        source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__).resolve(), Path('utils/lensing_quantities.py'),
             Path('utils/mock_measurement_selection.py'), Path('data.py')]},
        interpretation='Failure categories describe the OLD uniqueness rule; canonical_er follows current production. All campaign initial mass candidates plus all allowed replacement lanes; later lanes are a superset, not actual source/arc selection. Unique physical rows evaluated once. Native ER only: no normalized-target recovery claim. Audit completion is not precompute success.')
    (args.output_dir/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(per_lane_failure_counts=report['per_lane_failure_counts'],
                         unique_row_failure_counts=dict(unique_counts)), indent=2))
    print(f'Report: {args.output_dir/"report.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
