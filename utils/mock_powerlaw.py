"""Selected notebook systems and per-system production ensembles for EPL mocks."""
from __future__ import annotations
import csv
from dataclasses import asdict
import json
from pathlib import Path
import h5py
import numpy as np
import torch


def bind_candidate(config, *, repo_root):
    """Resolve a saved candidate and bind the aligned physical dataset streams."""
    if not getattr(getattr(config, 'mock_powerlaw', None), 'enabled', False):
        return None
    path = Path(config.data.root).expanduser()
    if not path.is_absolute():
        path = Path(repo_root) / path
    with h5py.File(path, 'r') as h5:
        ids = h5['candidate_id'].asstr()[:].tolist()
        candidate_id = config.mock_powerlaw.candidate_id
        if ids.count(candidate_id) != 1:
            raise ValueError('EPL candidate is missing or duplicated')
        row = ids.index(candidate_id)
        metadata = json.loads(h5['metadata_json'].asstr()[row])
        generation = json.loads(h5.attrs['generation_config_json'])
    for key in ('source_start', 'kappa_start', 'lens_light_start'):
        config.data[key] = row
    provenance = dict(input_path=str(path.resolve()), candidate_index=row,
                      candidate_id=candidate_id, category=metadata['class'],
                      source_row=int(metadata['source_row']))
    print(f"[mock-powerlaw] candidate={candidate_id} pool_row={row} original_source_row={provenance['source_row']}", flush=True)
    return dict(contract=provenance, generation=dict(profile=generation['profile']))


def save_mock_production_evaluation(*, root, args, operator, truth, arc_mask,
                                    source_init_values, panel_mode, sampler_label, canonical_state, **samples):
    from utils.observation_evaluation import save_observation_evaluation
    if samples['full_y_samples'].shape[1] != 1:
        raise ValueError('Production ensembles must contain exactly one physical system')
    center = tuple(map(float, torch.as_tensor(operator.resolved_observation_center_state()['center_yx']).reshape(-1, 2)[0]))
    metadata = dict(dataset_kind='selected_epl_mock', **truth['contract'], center_policy='mock_gt_lens_light', truth_assisted_arc_mask=True)
    root = Path(root)
    truth_path = root / 'evaluation/mock_truth.pt'
    truth_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(schema='mock_powerlaw_truth_v1', **truth), truth_path)
    result = save_observation_evaluation(
        root=root, source_init_values=source_init_values, source_pixel_scale=float(operator.source_pixel_scale),
        convergence_pixel_scale=float(operator.kappa_pixel_scale), lens_light_pixel_scale=float(operator.lens_light_pixel_scale),
        source_fov=float(operator.source_fov), convergence_fov=float(operator.kappa_fov), lens_light_fov=float(operator.lens_light_fov),
        measurement_fov=float(operator.image_fov),
        source_grid_center=(float(operator.geometry.source_center_x), float(operator.geometry.source_center_y)),
        panel_mode=panel_mode, sampler_label=sampler_label, canonical_state=canonical_state,
        measurement_center_yx=center, measurement_shape_hw=tuple(samples['y_n'].shape[-2:]),
        production_config=args.production, observation_meta=metadata, production_arc_mask=arc_mask,
        per_run_figures=bool(args.mock_powerlaw.per_run_figures),
        component_ownership={name: dict(final_owner='latent', external_reference_configured=False) for name in ('source', 'convergence', 'lens_light')},
        final_state_coherence=dict(schema_version=1, status='coherent_by_construction', evaluation_state_coherent=True,
                                  evaluation_forward_source='canonical_sampler_return_forward', persistence_coherence_gate=True), **samples)
    write_truth_comparison(root)
    return result


def write_truth_comparison(root):
    from utils.central_image_analysis import measure_central_image_signal
    root = Path(root)
    cache = torch.load(root / 'evaluation/evaluation_data.pt', map_location='cpu', weights_only=False)
    truth = torch.load(root / 'evaluation/mock_truth.pt', map_location='cpu', weights_only=False)
    cfg = cache['production_config']['central_image']
    threshold = float(cfg['peak_ratio_threshold'])
    center = tuple(cache['measurement_center_yx'])
    arc = cache['production_arc_mask'].numpy().squeeze().astype(bool)
    scale = float(cache['fovs']['measurement']) / (cache['y_n'].shape[-1] - 1)
    common = dict(center_yx=center, einstein_radius_arcsec=float(truth['generation']['profile']['theta_e']),
                  measurement_pixel_scale=scale, aperture_radius_arcsec=float(cfg['aperture_radius_arcsec']),
                  peak_ratio_threshold=threshold, arc_mask=arc, exclude_arc_mask=bool(cfg['exclude_arc_mask']))
    gt = {domain: measure_central_image_signal(truth['arrays'][key], **common)
          for domain, key in (('pre_psf', 'source_pre_psf'), ('post_psf', 'source_post_psf'))}
    gt_arc_peak = float(np.max(truth['arrays']['source_pre_psf'][arc]))
    rows = []
    for run in range(cache['full_y_samples'].shape[0]):
        row = dict(run_id=run, **truth['contract'])
        for domain, key in (('pre_psf', 'full_y_source_only_pre_psf_samples'), ('post_psf', 'full_y_source_only_samples')):
            signal = measure_central_image_signal(cache[key][run, 0].numpy(), **common)
            row.update({domain + '_' + key: value for key, value in asdict(signal).items()})
            row[domain + '_gt_peak_ratio'] = gt[domain].peak_ratio
            row[domain + '_gt_valid'] = gt[domain].valid
            row[domain + '_gt_failure_reason'] = gt[domain].failure_reason
            row[domain + '_excess_peak_over_gt_arc_peak'] = ((signal.peak - gt[domain].peak) / gt_arc_peak
                if signal.valid and gt[domain].valid and gt_arc_peak > 0 else float('nan'))
        rows.append(row)
    destination = root / 'evaluation/mock_central_image_all_runs.tsv'
    with destination.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)
    context = dict(contract=truth['contract'], threshold=threshold, center_yx=center,
                   aperture_radius_arcsec=common['aperture_radius_arcsec'], exclude_arc_mask=common['exclude_arc_mask'],
                   measurement_pixel_scale=scale, gt={key: asdict(value) for key, value in gt.items()},
                   scope='all-run supplementary truth diagnostics; production reviewed-primary membership is independent')
    (root / 'evaluation/mock_central_image_truth.json').write_text(json.dumps(context, indent=2) + '\n')
    return destination
