"""Physical foreground-host references shared by inference and mass reporting.

An anchor, a fitted MGE centre and a total-light flux centroid are distinct
estimators. Persist the chosen reference so post-evaluation never refits light.
"""
from __future__ import annotations

import numpy as np
import torch

from utils.lens_mass_scalars import flux_centroid_model_xy


def _array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def resolve_light_reference(*, center_yx=None, shape_hw=None, pixel_scale=None,
                            light_image=None, light_pixel_scale=None):
    """Return model-frame (x,y) arcsec and provenance; never invent an origin."""
    if center_yx is not None:
        center = _array(center_yx).astype(float)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("Foreground reference centre must be a finite (y,x) pair")
        if shape_hw is None or len(shape_hw) != 2 or min(shape_hw) <= 0:
            raise ValueError("Foreground reference requires its materialized grid shape")
        if pixel_scale is None or not np.isfinite(pixel_scale) or pixel_scale <= 0:
            raise ValueError("Foreground reference requires a positive physical pixel scale")
        y, x = (center - (np.asarray(shape_hw) - 1) / 2) * pixel_scale
        return (float(x), float(y)), "active_lens_light_reference_geometry"
    xy = None
    if light_image is not None:
        if light_pixel_scale is None or not np.isfinite(light_pixel_scale) or light_pixel_scale <= 0:
            raise ValueError("Foreground centroid requires a positive physical pixel scale")
        image = _array(light_image)
        if np.isfinite(image).all():
            xy = flux_centroid_model_xy(image, light_pixel_scale)
    return xy, "final_lens_light_flux_centroid" if xy is not None else "unavailable"


def build_mock_mass_references(*, gt_lens_light, reconstructed_lens_light,
                              num_runs, num_images, light_pixel_scale,
                              measurement_shape_hw, measurement_pixel_scale,
                              gt_host_center_yx=None, fitted_geometry=None,
                              require_fitted_geometry=False):
    """Select GT host anchors and the shared fitted foreground centre by sample.

    Map-centroid fallback is explicit for modes without a fitted reference.
    An enabled full-reference campaign must supply its persisted fit geometry.
    """
    R, B = int(num_runs), int(num_images)
    anchor = None if gt_host_center_yx is None else _array(gt_host_center_yx)
    fitted = None if fitted_geometry is None else fitted_geometry.get("center_yx")
    fitted = None if fitted is None else _array(fitted)
    for name, value in (("GT host", anchor), ("fitted foreground", fitted)):
        if value is not None and value.shape != (B, 2):
            raise ValueError(f"{name} reference must have shape {(B, 2)}, got {value.shape}")
    if require_fitted_geometry and (anchor is None or fitted is None):
        raise ValueError("Reviewed mock full-reference reporting requires GT host anchors and fitted foreground geometry")
    gt_xy, rec_xy = np.full((B, 2), np.nan), np.full((R, B, 2), np.nan)
    gt_sources, rec_sources = [], [[] for _ in range(R)]
    for b in range(B):
        kw = dict(shape_hw=measurement_shape_hw, pixel_scale=measurement_pixel_scale,
                  light_pixel_scale=light_pixel_scale)
        xy, source = resolve_light_reference(center_yx=None if anchor is None else anchor[b],
            light_image=None if gt_lens_light is None else gt_lens_light[b], **kw)
        if anchor is not None:
            source = "reviewed_gt_foreground_host"
        if xy is not None:
            gt_xy[b] = xy
        gt_sources.append(source)
        for r in range(R):
            xy, source = resolve_light_reference(center_yx=None if fitted is None else fitted[b],
                light_image=None if reconstructed_lens_light is None else reconstructed_lens_light[r, b], **kw)
            if xy is not None:
                rec_xy[r, b] = xy
            rec_sources[r].append(source)
    result = dict(schema_version=1, frame="model_xy_arcsec",
        gt_xy_arcsec=torch.as_tensor(gt_xy), reconstruction_xy_arcsec=torch.as_tensor(rec_xy),
        gt_source=gt_sources, reconstruction_source=rec_sources)
    validate_mass_references(result, num_runs=R, num_images=B)
    return result


def validate_mass_references(value, *, num_runs, num_images):
    if value.get("schema_version") != 1 or value.get("frame") != "model_xy_arcsec":
        raise ValueError("Unsupported mass-reference schema/frame")
    allowed = {"reviewed_gt_foreground_host", "active_lens_light_reference_geometry",
               "final_lens_light_flux_centroid", "unavailable"}
    for prefix, shape in (("gt", (num_images,)), ("reconstruction", (num_runs, num_images))):
        xy = _array(value[prefix + "_xy_arcsec"])
        sources = np.asarray(value[prefix + "_source"])
        if xy.shape != (*shape, 2) or sources.shape != shape:
            raise ValueError(f"Invalid {prefix} mass-reference dimensions")
        for coord, source in zip(xy.reshape(-1, 2), sources.ravel()):
            if source not in allowed:
                raise ValueError(f"Unknown mass-reference source {source!r}")
            valid = np.isnan(coord).all() if source == "unavailable" else np.isfinite(coord).all()
            if not valid:
                raise ValueError(f"Invalid coordinates for mass-reference source {source!r}")


def concatenate_mass_references(values, order):
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError("Cannot mix bundles with and without persisted mass references; regenerate the missing references")
    return dict(schema_version=1, frame="model_xy_arcsec",
        gt_xy_arcsec=torch.cat([torch.as_tensor(v["gt_xy_arcsec"]) for v in values])[order],
        reconstruction_xy_arcsec=torch.cat([torch.as_tensor(v["reconstruction_xy_arcsec"]) for v in values], dim=1)[:, order],
        gt_source=np.concatenate([v["gt_source"] for v in values])[order].tolist(),
        reconstruction_source=np.concatenate([v["reconstruction_source"] for v in values], axis=1)[:, order].tolist())


def resolve_saved_mock_mass_references(bundle):
    """Derive absent reporting references from original prepared/fitted products.

    Called while post-eval freezes its inputs. Never fit light, reconstruct mock
    data, change posterior tensors, or write the canonical bundle back to disk.
    Returns (references, provenance) with byte identities of all external inputs.
    """
    cfg = bundle['config']
    existing = bundle.get('mass_references')
    runs, count = int(bundle['meta']['num_runs']), int(bundle['meta']['num_images'])
    if existing is not None:
        validate_mass_references(existing, num_runs=runs, num_images=count)
        return existing, dict(source='canonical_bundle')
    full = cfg.get('task', {}).get('lens_light_reference') or {}
    if not full.get('enabled', False):
        return None, dict(source='unfitted_mode')
    if (cfg.get('task', {}).get('external_lens_light') or {}).get('enabled', False):
        raise ValueError('Missing mass references with external lens-light ownership require its exact active reference; ordinary mock recovery cannot infer ownership')
    from pathlib import Path
    from utils.mock_campaign import materialized_selection_index, validate_materialized_bundle
    from utils.mock_full_reference import resolve_precompute_reference_config
    from forward_operator.lens_light_reference import read_persisted_lens_light_reference
    from utils.mge_cache_generation import file_sha256
    repo = Path(__file__).resolve().parents[1]
    def configured_root(section):
        raw = (cfg.get(section) or {}).get('root')
        if not raw:
            raise ValueError(f'Missing mass_references and original config.{section}.root; cannot locate original prepared/reference products from this bundle; current campaign defaults must not substitute for missing provenance')
        p = Path(str(raw)).expanduser()
        return (p if p.is_absolute() else repo/p).resolve()
    prepared_root = configured_root('mock_precomputed_inputs')
    cache_root = configured_root('mge_cache')
    ids = [int(v) for v in torch.as_tensor(bundle['identity']['sample_ids']).tolist()]
    index = materialized_selection_index(prepared_root, sample_ids=set(ids))
    groups = {}
    for pos, gid in enumerate(ids):
        groups.setdefault(index[gid][0], []).append((pos, gid))
    anchors = torch.empty((count, 2), dtype=torch.float64)
    fitted = torch.empty_like(anchors)
    external = []
    expected_fit = resolve_precompute_reference_config(cfg)
    shape = tuple(bundle['gt']['y_n'].shape[-2:])
    op = cfg['task']['operator']
    # Use the original operator's geometry owner, including endpoint convention.
    from forward_operator.geometry import StrongLensingGeometry
    def original_geometry(config):
        return StrongLensingGeometry(
            image_pixels=config['pixels'], source_pixels=config['src_pixels'],
            kappa_pixels=config['kappa_pixels'], lens_light_pixels=config['lens_light_pixels'],
            image_fov=config['image_fov'], source_fov=config['source_fov'],
            kappa_fov=config['kappa_fov'], lens_light_fov=config['lens_light_fov'],
            source_grid_center=config.get('source_grid_center'),
            grid_spacing_mode=config.get('grid_spacing_mode', 'legacy_center_span'),
            **{name: config.get(name) for name in ('image_pixel_scale_arcsec',
                'source_pixel_scale_arcsec', 'kappa_pixel_scale_arcsec', 'lens_light_pixel_scale_arcsec')})
    geometry = original_geometry(op)
    if (geometry.image_pixels, geometry.image_pixels) != shape:
        raise ValueError('Saved bundle measurement grid disagrees with original operator geometry')
    for prepared_path, slots in groups.items():
        reference_dir = cache_root.parent/'full_reference'/prepared_path.parent.name
        selection = prepared_path.with_name('mock_measurement_selection.json')
        inputs = [prepared_path, selection, reference_dir/'reference.pt', reference_dir/'manifest.json']
        # Hash before consuming; ensure publication/stat identity is stable afterwards.
        stamps = {}
        for path in inputs:
            stat = path.stat()  # missing inputs are strict errors
            stamps[path] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
            external.append(dict(path=str(path), size=stat.st_size, sha256=file_sha256(path)))
        payload, prepared_ids = validate_materialized_bundle(prepared_path)
        if original_geometry(payload['operator_config']) != geometry:
            raise ValueError('Prepared physical geometry differs from the original bundle geometry')
        state, _, _ = read_persisted_lens_light_reference(reference_dir)
        expected_ids = [f'mock_{i:06d}' for i in prepared_ids]
        metadata = state['metadata']
        if metadata.get('sample_ids') != expected_ids:
            raise ValueError('Saved fitted-reference sample ordering disagrees with prepared inputs')
        if metadata.get('fit_backend') != 'scipy_full_mge' or metadata.get('prepared_fit_config') != expected_fit:
            raise ValueError('Saved fitted-reference recipe disagrees with the ORIGINAL bundle configuration')
        center_state = payload.get('observation_center') or {}
        if (center_state.get('metadata') or {}).get('center_mode') != 'mock_gt_lens_light':
            raise ValueError('Original prepared inputs do not contain the reviewed GT foreground-host anchor')
        host = torch.as_tensor(center_state['center_yx'])
        derived = state.get('derived_geometry') or {}
        centers = torch.as_tensor(derived['center_yx'])
        if host.shape != (len(prepared_ids), 2) or centers.shape != host.shape:
            raise ValueError('Original saved anchor/fitted geometry batch shape mismatch')
        measurement = torch.as_tensor(payload['measurement'])
        noise = torch.as_tensor(payload['noise_sigma'])
        if tuple(measurement.shape[-2:]) != shape or tuple(state['measurement_pre_psf_physical'].shape) != tuple(measurement.shape):
            raise ValueError('Saved fitted/prepared measurement grids disagree')
        # The bundle must describe these exact physical measurements, not merely
        # reuse the same sample numbers from a different precompute generation.
        for pos, gid in slots:
            source_pos = prepared_ids.index(gid)
            if not torch.equal(measurement[source_pos], bundle['gt']['y_n'][pos]) or not torch.equal(noise[source_pos], bundle['gt']['sigma'][pos]):
                raise ValueError(f'Original prepared measurement/noise mismatch for sample {gid}')
            anchors[pos] = host[source_pos]
            fitted[pos] = centers[source_pos]
        for path in inputs:
            stat = path.stat()
            if stamps[path] != (stat.st_size, stat.st_mtime_ns, stat.st_ino):
                raise RuntimeError(f'External reference input changed while freezing evaluation: {path}')
    references = build_mock_mass_references(gt_lens_light=None, reconstructed_lens_light=None,
        num_runs=runs, num_images=count, light_pixel_scale=geometry.lens_light_pixel_scale,
        measurement_shape_hw=shape, measurement_pixel_scale=geometry.image_pixel_scale,
        gt_host_center_yx=anchors, fitted_geometry=dict(center_yx=fitted), require_fitted_geometry=True)
    return references, dict(source='original_prepared_and_fitted_products', files=external)
