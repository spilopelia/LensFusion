#!/usr/bin/env python3
"""Preflight for explicitly authorized same-version ER recovery for the reported partial 2x15 campaign only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
VERSION = '881008f8f85f'
GENERATION = '1dcb1d2a08d71b24'


def check_retained(payload, records, dataset, fov):
    from scripts.validation.validate_mock5000_native_er import crossing_report
    from utils.lensing_quantities import einstein_radius_auto_center_yx
    kappa = torch.as_tensor(payload['inference_inputs']['convergence'])[:, 0]
    if len(records) != kappa.shape[0]:
        raise RuntimeError('Selection record/bundle count mismatch')
    for pos, row in enumerate(records):
        _, native, _, _, _ = dataset.get_by_stream_indices(
            [int(row['source_logical_index'])], [int(row['lens_logical_index'])])
        for label, field in [('native', native[:, 0]), ('normalized', kappa[pos:pos+1])]:
            center = einstein_radius_auto_center_yx(field)
            measured, _, _ = crossing_report(field, float(fov)/(field.shape[-1]-1), center)
            if measured['old_unique_er'] is None:
                raise RuntimeError(f'Retained sample {row["experiment_sample_id"]} has non-unique/invalid {label} ER; cannot preserve blindly')
            if label == 'normalized' and not torch.isclose(torch.tensor(measured['canonical_er']),
                    torch.tensor(row['einstein_radius_arcsec']), rtol=1e-5, atol=1e-7):
                raise RuntimeError('Retained normalized ER changed; recovery refused')


def validate_new_candidates(cfg, dataset):
    """Check every newly admissible lane on its exact global target, before writing."""
    from scripts.validation.validate_mock5000_native_er import crossing_report
    from utils.lensing_quantities import einstein_radius_auto_center_yx
    from utils.mock_measurement_selection import _lens_candidate_index, _source_candidate_index
    from utils.mock_population import draw_mock_population_targets, realize_einstein_radius
    total = int(cfg['num_images'])
    targets = draw_mock_population_targets(config=cfg['mock_population'],
        global_sample_indices=list(range(total)), base_seed=42, population_size=total)
    selection = cfg['mock_measurement_selection']
    affected = []
    for lane in range(int(selection['max_lens_replacements'])+1):
        for gid in range(total):
            li = _lens_candidate_index(gid, stride=total, lens_replacement=lane)
            si = _source_candidate_index(gid, source_stride=2*total+1,
                lens_replacement=lane, source_attempt=0,
                max_source_attempts_per_lens=selection['max_source_attempts_per_lens'])
            _, field, _, _, _ = dataset.get_by_stream_indices([si], [li])
            center = einstein_radius_auto_center_yx(field[:, 0])
            native, _, _ = crossing_report(field[:, 0], cfg['task']['operator']['kappa_fov']/(field.shape[-1]-1), center)
            if native['canonical_er'] is None:
                raise RuntimeError(f'Candidate {gid}, lane {lane}: native failure remains')
            if native['old_unique_er'] is None:
                _, meta = realize_einstein_radius(field,
                    target_er_arcsec=targets['target_einstein_radius_arcsec'][gid:gid+1],
                    kappa_fov_arcsec=cfg['task']['operator']['kappa_fov'])
                error = float(meta['einstein_radius_relative_error'][0])
                limit = float(cfg['mock_population']['einstein_radius_tolerance_fraction'])
                if not torch.isfinite(torch.tensor(error)) or error > limit:
                    raise RuntimeError(f'Candidate {gid}, lane {lane}: normalized ER error {error} exceeds {limit}; no repair started')
                affected.append(dict(sample_id=gid, lane=lane, relative_error=error))
        print(f'ER recovery preflight: lane {lane} complete', flush=True)
    return affected


def verify_inventory(version):
    from utils.mge_cache_generation import file_sha256
    marker = version/'ER_FIRST_CROSSING_RECOVERY.json'
    record = json.loads(marker.read_text())
    if record['physical_version'] != VERSION or record['generation'] != GENERATION:
        raise RuntimeError('ER recovery record identity mismatch')
    for name, digest in record['retained_inventory'].items():
        if file_sha256(version/name) != digest:
            raise RuntimeError('Retained product changed: '+name)


def main(argv=None):
    from utils.mock_campaign import resolve_mock_campaign, validate_materialized_bundle, atomic_write_json
    from utils.mge_cache_generation import cache_lock, file_sha256
    from data import get_dataset
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resolved-config', required=True, type=Path)
    args = p.parse_args(argv)
    torch.set_num_threads(1)
    snapshot = args.resolved_config.resolve()
    cfg = OmegaConf.to_container(OmegaConf.load(snapshot), resolve=True)
    campaign = resolve_mock_campaign(cfg, repo_root=REPO)
    version = campaign.precompute_version_root
    if version.name != VERSION or campaign.generation_root.name != GENERATION:
        raise RuntimeError('ER recovery requires physical version '+VERSION+' and generation '+GENERATION+
            '; restore original configuration/amplitude contract rather than relabeling caches')
    if not version.is_dir():
        raise FileNotFoundError('Recovery requires the existing partial precompute version')
    if cfg['num_images'] != 5000 or campaign.base_seed != 42:
        raise RuntimeError('Unexpected campaign size/seed')
    if any(version.glob('generations/*/READY.json')):
        raise RuntimeError('Recovery is for this partial, uncertified version only')
    plan = json.loads((campaign.materialized_root/'chunk_plan.json').read_text())
    if plan['total_images'] != 5000 or plan['base_seed'] != 42 or plan['run_output_mode'] != 'mge_materialize':
        raise RuntimeError('Unexpected immutable materialization plan')
    dataset = get_dataset(**dict(cfg['data'], in_memory=False))
    marker = version/'ER_FIRST_CROSSING_RECOVERY.json'
    # Exclusive lifecycle preflight excludes all normal workers/finalizer. Retained
    # bundle/reference bytes are hashed for audit, never rewritten or deleted here.
    with cache_lock(campaign.mge_cache_root/'.lifecycle.lock', exclusive=True):
        with torch.no_grad():
            affected = validate_new_candidates(cfg, dataset)
            old = json.loads(marker.read_text()) if marker.exists() else None
            inventory = dict(old['retained_inventory']) if old else {}
            for bundle in sorted(campaign.materialized_root.glob('*/mge_fit_inputs.pt')):
                if old and str(bundle.relative_to(version)) not in inventory:
                    continue  # New-rule chunks created during an earlier repair attempt
                payload, ids = validate_materialized_bundle(bundle)
                records = json.loads(bundle.with_name('mock_measurement_selection.json').read_text())['records']
                if [r['experiment_sample_id'] for r in records] != list(ids):
                    raise RuntimeError('Retained selection identities disagree with bundle')
                check_retained(payload, records, dataset, cfg['task']['operator']['kappa_fov'])
                for f in (bundle, bundle.with_name('mock_measurement_selection.json')):
                    inventory[str(f.relative_to(version))] = file_sha256(f)
            for root in ([] if old else [campaign.mge_cache_root/'amplitude', campaign.mge_cache_root/'regularizer',
                                         campaign.generation_root/'full_reference/fit_cache']):
                for f in sorted(root.rglob('*')):
                    if f.is_file() and f.suffix in {'.json', '.npz', '.pt'}:
                        inventory[str(f.relative_to(version))] = file_sha256(f)
            if marker.exists():
                # Reruns may include newly repaired, now multiple-crossing chunks;
                # never silently recertify changed retained bytes.
                for name, digest in old['retained_inventory'].items():
                    if file_sha256(version/name) != digest:
                        raise RuntimeError('Previously retained product changed: '+name)
            else:
                atomic_write_json(marker, dict(schema='explicit-er-recovery-v1',
                    physical_version=VERSION, generation=GENERATION,
                    snapshot=str(snapshot), snapshot_file_sha256=file_sha256(snapshot),
                    policy='first_downward_complete_circle; uniqueness removed; centre unchanged',
                    exception='User-authorized partial-campaign same-identity recovery; completed unique-crossing products validated unchanged',
                    affected_candidate_targets=affected, retained_inventory=inventory))
    print('ER recovery preflight passed; the existing worker array may now resume.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
