"""Cached absolute radial measurements for selected mock reconstructions.

The numerical owners are the same effective_epl and radial_morphology helpers
used by observation production. Global scalar fits are supplied, never refitted.
"""
from pathlib import Path
import hashlib
import json
import os
import tempfile
import numpy as np
from utils.effective_epl import radial_mass_structure_profile, isodensity_structure_profile, MASS_SCALAR_VERSION
from utils.radial_morphology import reporting_shape, radial_pa_twist, PUBLICATION_SHAPE_RADII_RE, extended_contour_targets

RADIAL_PROFILE_VERSION = 'free_contour_circular_window_v6_full_annulus_slope_window'


def profile_settings(config):
    """Current report grid; saved inference settings retain other contour controls."""
    production = dict(config.get('production', {}) or {})
    radial = dict(production.get('radial_mass_structure', {}) or {})
    contour = dict(production.get('isodensity_structure', {}) or {})
    return dict(
        radial=dict(radius_range_re=[float(v) for v in radial.get('radius_range_re',[.2,2.2])],
            annulus_width_re=float(radial.get('annulus_width_re',.2)),
            slope_window_re=float(radial.get('slope_window_re',.4)),
            min_slope_bins=int(radial.get('min_slope_bins',4))),
        contour=dict(target_radii_re=[float(v) for v in extended_contour_targets(contour.get('target_radii_re'))],
            max_center_offset_re=float(contour.get('max_center_offset_re',.25)),
            minimum_contour_points=int(contour.get('minimum_contour_points',12))))


def load_or_measure_profiles(path, *, maps, fits, einstein_radii, sample_ids,
                             selected_runs, keep, pixel_scale, settings):
    """Return numeric NPZ arrays and cache-hit state, keyed by exact inputs/policy."""
    path = Path(path)
    maps = np.asarray(maps)
    ids = np.asarray(sample_ids, dtype=np.int64)
    runs = np.asarray(selected_runs, dtype=np.int64)
    er = np.asarray(einstein_radii, dtype=float)
    keep = np.asarray(keep, dtype=bool)
    if ids.ndim != 1:
        raise ValueError('Selected mock sample IDs must be one-dimensional')
    n = len(ids)
    if len(np.unique(ids)) != n:
        raise ValueError('Selected mock sample IDs must be unique')
    if maps.shape[0] != n or len(fits) != n or any(v.shape != (n,) for v in (runs,er,keep)):
        raise ValueError('Selected mock radial identities must match the map/sample axis')
    if not np.isfinite(pixel_scale) or pixel_scale <= 0:
        raise ValueError('Convergence pixel scale must be positive and finite')
    signature = hashlib.sha256()
    for value in (maps,ids,runs,er,keep):
        value = np.ascontiguousarray(value)
        signature.update(str((value.shape,value.dtype.str)).encode())
        signature.update(value.tobytes())
    geometry = [None if fit is None else [bool(fit.success),float(fit.center_y_pix),float(fit.center_x_pix),float(fit.q),float(fit.pa_image_deg)] for fit in fits]
    signature.update(json.dumps(dict(version=RADIAL_PROFILE_VERSION,mass_scalar_version=MASS_SCALAR_VERSION,
        pixel_scale=float(pixel_scale),settings=settings,geometry=geometry),sort_keys=True).encode())
    digest = signature.hexdigest()
    if path.is_file():
        with np.load(path,allow_pickle=False) as saved:
            if int(saved['schema_version']) == 1 and str(saved['input_sha256']) == digest:
                return {key:saved[key].copy() for key in saved.files}, True
    profiles = []
    for i, fit in enumerate(fits):
        if not keep[i] or fit is None or not fit.success or not np.isfinite(er[i]) or er[i] <= 0:
            profiles.append(None)
            continue
        center = (fit.center_y_pix,fit.center_x_pix)
        slope = radial_mass_structure_profile(maps[i],pixel_scale=pixel_scale,
            einstein_radius_arcsec=er[i],center_yx=center,compute_annular_shape=False,
            initial_q=fit.q,initial_pa_image_deg=fit.pa_image_deg,**settings['radial'])
        contour = isodensity_structure_profile(maps[i],pixel_scale=pixel_scale,
            einstein_radius_arcsec=er[i],center_yx=center,initial_q=fit.q,
            initial_pa_image_deg=fit.pa_image_deg,**settings['contour'])
        profiles.append((slope,contour))
    valid = next((value for value in profiles if value is not None),None)
    # Empty support stays empty; never synthesize measurements or a fitted centre.
    slope_radius = np.asarray(valid[0].radius_re if valid else [],dtype=float)
    shape_radius = np.asarray(PUBLICATION_SHAPE_RADII_RE,dtype=float)
    gamma = np.full((n,len(slope_radius)),np.nan)
    q = np.full((n,len(shape_radius)),np.nan)
    pa = np.full_like(q,np.nan)
    status = np.full((n,len(settings['contour']['target_radii_re'])),'profile_unavailable',dtype='U40')
    for i, value in enumerate(profiles):
        if value is None:
            continue
        slope,contour=value
        if not np.array_equal(slope.radius_re,slope_radius):
            raise ValueError('Selected radial slope grids disagree')
        gamma[i]=slope.gamma_prime
        q[i],pa[i]=reporting_shape(contour,shape_radius)
        status[i]=contour.contour_profile_status
    arrays=dict(schema_version=np.array(1),input_sha256=np.array(digest),
        radial_profile_version=np.array(RADIAL_PROFILE_VERSION),mass_scalar_version=np.array(MASS_SCALAR_VERSION),
        settings_json=np.array(json.dumps(settings,sort_keys=True)),sample_id=ids,selected_run=runs,keep=keep,
        native_einstein_radius_arcsec=er,shape_radius_re=shape_radius,slope_radius_re=slope_radius,
        contour_target_radius_re=np.asarray(settings['contour']['target_radii_re']),
        q=q,pa_image_deg=pa,gamma_prime=gamma,q_valid=np.isfinite(q),pa_valid=np.isfinite(pa),
        slope_valid=np.isfinite(gamma),contour_profile_status=status)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as stream:
        temporary=Path(stream.name)
    try:
        np.savez_compressed(temporary,**arrays)
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
    return arrays,False


def prepare_population(arrays, *, plot_keep_mask=None, pa_gt_q=None):
    """One selected profile per system; no fabricated within-system uncertainty."""
    keep = np.asarray(arrays['keep'] if plot_keep_mask is None else plot_keep_mask, dtype=bool)
    if keep.shape != np.asarray(arrays['sample_id']).shape or np.any(keep & ~np.asarray(arrays['keep'], dtype=bool)):
        raise ValueError('Radial plot cohort must be a subset of the measured cohort')
    pa = np.asarray(arrays['pa_image_deg'], dtype=float)
    if pa_gt_q is not None:
        gt_q = np.asarray(pa_gt_q, dtype=float)
        if gt_q.shape != pa.shape:
            raise ValueError('GT radial axis ratios must match the PA sampling grid')
        pa = np.where(np.isfinite(gt_q) & (gt_q < 0.85), pa, np.nan)
    twist = radial_pa_twist(pa, arrays['shape_radius_re'])
    prepared = {}
    for i,sid in enumerate(arrays['sample_id']):
        if not keep[i]:
            continue
        item = {}
        for field,key,radius_key in [('q','q','shape_radius_re'),('pa_twist','pa_image_deg','shape_radius_re'),
                                      ('slope','gamma_prime','slope_radius_re')]:
            values=twist[i] if field == 'pa_twist' else arrays[key][i]
            bounds=np.stack([values]*3)
            item[field]=dict(radius=arrays[radius_key],bounds=bounds,counts=np.isfinite(values).astype(int))
        prepared[str(sid)] = item
    return prepared


def load_saved_profiles(data, *, sample_ids, selected_runs, keep, einstein_radii):
    """Validate a persisted profile for plotting; never measure or fit a map."""
    import io
    with np.load(io.BytesIO(data), allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    if (int(arrays['schema_version']) != 1
            or str(arrays['radial_profile_version']) != RADIAL_PROFILE_VERSION
            or str(arrays['mass_scalar_version']) != MASS_SCALAR_VERSION):
        raise ValueError('Saved radial profile version is incompatible; rerun numerical post-eval')
    for key, expected in [('sample_id', sample_ids), ('selected_run', selected_runs), ('keep', keep)]:
        if not np.array_equal(arrays[key], expected):
            raise ValueError('Saved radial profile identity mismatch: '+key)
    er = np.asarray(einstein_radii)
    if arrays['native_einstein_radius_arcsec'].shape != er.shape or not np.array_equal(
            arrays['native_einstein_radius_arcsec'], er, equal_nan=True):
        raise ValueError('Saved radial profile Einstein radii differ from saved scalars')
    n = len(sample_ids)
    for key, grid_key in [('q','shape_radius_re'), ('pa_image_deg','shape_radius_re'), ('gamma_prime','slope_radius_re')]:
        grid = arrays[grid_key]
        if grid.ndim != 1 or np.any(~np.isfinite(grid)) or np.any(grid <= 0) or np.any(np.diff(grid) <= 0):
            raise ValueError('Invalid saved radial grid: '+grid_key)
        if arrays[key].shape != (n,len(grid)):
            raise ValueError('Invalid saved radial quantity shape: '+key)
    return arrays


def render_mock_radial_figures(out_dir, reconstruction, ground_truth, *, plot_keep_mask, artifact_recorder=None):
    """Shared normal/replot rendering from measured arrays, with no fit path."""
    import matplotlib.pyplot as plt
    from utils.radial_mass_reporting import render_radial_structure
    from utils.post_eval_figure_io import save_analytic_figure
    from utils.mock_reporting_plotting import finish_paper_figure
    out_dir = Path(out_dir)
    if not np.array_equal(reconstruction['sample_id'], ground_truth['sample_id']):
        raise ValueError('Radial GT/reconstruction sample identities differ')
    population = prepare_population(reconstruction, plot_keep_mask=plot_keep_mask)
    reference = prepare_population(ground_truth, plot_keep_mask=plot_keep_mask)
    # The GT-defined PA eligibility applies to recovery comparisons only.
    gt_q = np.asarray(ground_truth['q'], dtype=float)
    comparison_population = prepare_population(reconstruction, plot_keep_mask=plot_keep_mask, pa_gt_q=gt_q)
    comparison_reference = prepare_population(ground_truth, plot_keep_mask=plot_keep_mask, pa_gt_q=gt_q)
    paths = dict(reconstruction=None, ground_truth=None, comparison=None)
    views = [
        ('reconstruction', 'radial_mass_structure.png', population, {}),
        ('ground_truth', 'radial_mass_structure_ground_truth.png', reference, {}),
        ('comparison', 'radial_mass_structure_comparison.png', comparison_population, dict(reference=comparison_reference)),
    ]
    for role, filename, data, kwargs in views:
        if not data or (role == 'comparison' and not comparison_population.keys() & comparison_reference.keys()):
            continue
        fig = render_radial_structure(data, show_individual=False, **kwargs)
        if role == 'comparison':
            legend = fig.legends[0]
            finish_paper_figure(fig, axes=fig.axes, legend=legend)
            # Shared finalizer leaves 4 pt; this comparison needs another 4 pt.
            anchor = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
            legend.set_bbox_to_anchor((anchor.x0, anchor.y0-4/72/fig.get_figheight()), transform=fig.transFigure)
        try:
            paths[role], _ = save_analytic_figure(fig, out_dir/filename, bbox_inches='tight')
        finally:
            plt.close(fig)
        if artifact_recorder is not None:
            artifact_recorder(paths[role])
    return paths
