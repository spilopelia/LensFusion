"""Read-only inputs and reporting for one/two-family versus two-anchor MGE review.

Scientific fitting, masks, PSFs and two-anchor preparation remain production-owned.
This module does not construct mock data or run posterior inference.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import copy
import csv
import itertools
from itertools import combinations
from scipy.optimize import nnls
from scipy.signal import fftconvolve
from forward_operator.lens_light_mge import _build_basis
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

from forward_operator import get_operator
from forward_operator import lens_light_reference as full
from forward_operator.lens_light_geometry import mge_pa_to_image_row_pa
from forward_operator.lens_light_regularizer_mge import PROFILE_CACHE_SCHEMA
from utils.plot_orientation import imshow_tensor


def capture_literature_config(launcher, repo_root):
    """Compose the actual standalone launcher, intercepting its final srun only."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    launcher, repo_root = Path(launcher).resolve(), Path(repo_root).resolve()
    with tempfile.TemporaryDirectory(prefix="mge-launch-config-") as tmp:
        binary = Path(tmp)
        capture = binary / "argv.json"
        (binary / "conda").write_text("#!/bin/sh\nexit 0\n")
        (binary / "srun").write_text(
            f"#!{sys.executable}\nimport json,os,sys\n"
            "with open(os.environ['MGE_CAPTURE_PATH'],'w') as f: json.dump(sys.argv[1:],f)\n")
        (binary / "python").write_text(
            f"#!{sys.executable}\nimport os,sys\nos.execv(sys.executable,[sys.executable]+sys.argv[1:])\n")
        for name in ("conda", "srun", "python"):
            (binary / name).chmod(0o755)
        env = dict(os.environ, PATH=f"{binary}:{os.environ['PATH']}",
                   SLURM_SUBMIT_DIR=str(repo_root), MGE_CAPTURE_PATH=str(capture))
        subprocess.run(["bash", str(launcher)], cwd=repo_root, env=env,
                       check=True, capture_output=True, text=True, timeout=60)
        argv = json.loads(capture.read_text())
    if argv[:2] != ["python", "posterior_sample_multi.py"]:
        raise ValueError(f"Unexpected launcher entry point: {argv[:2]}")
    with initialize_config_dir(config_dir=str(repo_root / "configs"), version_base="1.3"):
        cfg = compose(config_name="default", overrides=argv[2:])
    OmegaConf.update(cfg, "task.operator.device", "cpu", force_add=True)
    OmegaConf.resolve(cfg)
    return OmegaConf.to_container(cfg, resolve=True)


def _two_anchor_operator_config(config):
    result = copy.deepcopy(config)
    result["device"] = "cpu"
    for reg in result.get("regularizers", {}).get("image_plane", []):
        if reg.get("name") in {"lens_light_arc_clump_suppression", "lens_light_arc_hole_suppression"}:
            reg["baseline_reference"] = "lens_light"
    return result


def prepare_observation_case(config, output_dir):
    """Use native inputs for full fits; resolved measurement geometry for two anchors."""
    from data import get_dataset
    from omegaconf import OmegaConf
    from utils.observation_geometry import apply_resolved_observation_geometry
    from utils.observation_arc_mask import bind_observation_arc_mask
    from utils.observation_likelihood import configure_observation_likelihood
    from utils.helpers import load_psf_tensor_from_path, _unpack_observation_block
    cfg = OmegaConf.create(copy.deepcopy(config))
    dataset = get_dataset(**cfg.data)
    if not getattr(dataset, "is_observation_dataset", False):
        raise ValueError("MGE validation requires an observation dataset")
    apply_resolved_observation_geometry(cfg, dataset)
    operator = get_operator(**_two_anchor_operator_config(OmegaConf.to_container(cfg.task.operator, resolve=True)))
    bind_observation_arc_mask(operator, dataset)
    operator.set_observation_spatial_context(getattr(dataset, "observation_spatial_context", None))
    operator.set_observation_center_metadata(dataset.meta)
    if getattr(operator, "source_planes_enabled", False):
        operator.set_source_plane_forbidden_masks(dataset.source_plane_forbidden_masks)
    if cfg.data.get("psf_path"):
        operator.psf = load_psf_tensor_from_path(cfg.data.psf_path, device="cpu")
        operator._psf_is_custom = True
    block = _unpack_observation_block(dataset.get_observation_block(0, 1))
    measurement, sigma, valid, meta = block[3], block[4], block[5], block[8]
    configure_observation_likelihood(operator=operator, config=cfg.get("observation_likelihood"),
        dataset=dataset, measurement=measurement, sigma=sigma, valid_pixel_mask=valid, observation_meta=meta)
    operator.set_regularizer_diagnostic_context(data_name=cfg.data.name)
    recipe = full.resolve_lens_light_reference_config(OmegaConf.to_container(cfg.task.lens_light_reference, resolve=True))
    recipe = replace(recipe, enabled=True, backend="scipy_full_mge", cache_policy="reuse_or_fit", gaussians_per_basis=30)
    inputs = full._native_observation_inputs(dataset, operator, recipe)
    return operator, measurement, inputs, recipe, None


def prepare_mock_case(case, output_dir):
    # Reuse exactly the CPU precompute's state/mask/centre/PSF restoration owner.
    from utils.mock_mge_worker import MockMGEWorker
    from forward_operator.lensed_source_masks import LensedSourceMaskBundle
    config = _two_anchor_operator_config(case["operator_config"])
    worker = MockMGEWorker(config, str(Path(output_dir) / "two_anchor_cache"))
    measurement = worker.prepare_sample(case["task"], needs_bundle=True)
    operator = worker.operator
    task = case["task"]
    payload = dict(measurement=measurement, noise_sigma=torch.as_tensor(task["noise_sigma"])[None],
                   observation_center={"center_yx": task["observation_center"]["center_yx"]},
                   psf=torch.as_tensor(task["psf"])[None])
    masks = LensedSourceMaskBundle.from_state_dict(task["mask_bundle"])
    recipe = full.LensLightReferenceFitConfig(enabled=True, backend="scipy_full_mge", gaussians_per_basis=30)
    inputs = full.prepared_mock_reference_fit_inputs(recipe, payload=payload, masks=masks,
        operator=operator, cache_root=Path(output_dir) / "full_fit_cache")[0]
    if case.get("parent_full_fit_cache"):
        inputs["cache_root"] = Path(case["parent_full_fit_cache"])
    return operator, measurement, inputs, recipe, case.get("foreground_gt")


def heldout_mask(mask, fraction, seed, case_id):
    mask = np.asarray(mask, dtype=bool)
    if not 0 <= fraction < .5:
        raise ValueError("holdout fraction must be in [0, 0.5)")
    test = np.zeros_like(mask)
    if fraction:
        salt = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:8], "little")
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), salt]))
        flat = np.flatnonzero(mask)
        count = max(1, int(round(len(flat) * fraction)))
        test.flat[rng.choice(flat, count, replace=False)] = True
        if int((mask & ~test).sum()) <= 128:
            raise ValueError("heldout split leaves too few fit pixels")
    return test


def _profile_arrays(profile, pixel_scale):
    return dict(radii_arcsec=torch.as_tensor(profile["radii_pixels"])[0].cpu().numpy() * pixel_scale,
                q=torch.as_tensor(profile["axis_ratios"])[0].cpu().numpy(),
                pa=torch.as_tensor(profile["position_angles_deg"])[0].cpu().numpy(),
                center_yx=torch.as_tensor(profile["center_yx"])[0].cpu().numpy())


def _nesting(profile):
    return full.reference_profile_nesting(profile["radii_arcsec"], profile["q"], profile["pa"])


def _full_profile(result, inputs, radii):
    center = result["fit_summary"]["center_yx"]
    values = [full._effective_annular_geometry(result["intrinsic_model"], center,
              float(r) / inputs["pixel_scale_arcsec"]) for r in radii]
    return dict(radii_arcsec=np.asarray(radii), q=np.array([x[0] for x in values]),
                pa=np.array([mge_pa_to_image_row_pa(x[1]) for x in values]), center_yx=np.array(center))


def _jsonable(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    if isinstance(value, dict): return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    return value


def _write_result(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _fit_variant(inputs, recipe, num_bases, mask, output_dir, gaussians=30):
    cfg = replace(recipe, num_bases=num_bases, gaussians_per_basis=gaussians)
    local = dict(inputs, fit_mask=mask)
    metadata = full._fit_metadata(local, cfg)
    key = full._cache_key(metadata)
    # Parent products are read-only. A miss is fitted in validation's own cache.
    start = time.perf_counter()
    print(f"[mge-family-validation] case={Path(output_dir).name} bases={num_bases} gaussians={gaussians} stage=lookup", flush=True)
    cached = full._load_cache(Path(inputs["cache_root"]) / key, metadata)
    if cached is None:
        local["cache_root"] = Path(output_dir) / "full_fit_cache"
        result, manifest = full.fit_or_load_lens_light_reference_image(local, cfg, progress=lambda stage: print(
            f"[mge-family-validation] case={Path(output_dir).name} bases={num_bases} gaussians={gaussians} stage={stage}", flush=True))
    else:
        result, manifest = cached
    return result, manifest, time.perf_counter() - start


def _anchor_basis_from_sidecar(output_dir, inputs):
    """Reconstruct the two saved eight-Gaussian bases in the full-image frame."""
    sidecars = sorted((Path(output_dir) / "two_anchor_cache" / "regularizer" / PROFILE_CACHE_SCHEMA).rglob("*.json"))
    if not sidecars:
        raise FileNotFoundError("No persisted two-anchor MGE sidecar in validation cache")
    if len(sidecars) != 1:
        raise RuntimeError(f"Expected exactly one two-anchor sidecar, found {len(sidecars)}")
    entry = json.loads(sidecars[0].read_text())
    if entry.get("schema") != PROFILE_CACHE_SCHEMA:
        raise ValueError("Two-anchor sidecar schema mismatch")
    anchors = entry["result"]
    original_shape = tuple(int(x) for x in anchors["fit_support"]["shape_hw"])
    target_shape = tuple(np.asarray(inputs["image"]).shape)
    native_center = np.asarray(inputs["center_yx"], dtype=float)
    fitted_center = np.asarray(anchors["inner"]["reference_center_yx"], dtype=float)
    if original_shape != target_shape and (original_shape[0] > target_shape[0] or original_shape[1] > target_shape[1]):
        raise ValueError("Two-anchor fit was made on larger image than full-fit image")
    # Observation two-anchor fitting can use an auto-FoV crop. Both inputs
    # share the same physical centre; shift crop pixel coordinates to native.
    center_offset = native_center - fitted_center
    intrinsic, convolved = [], []
    for name in ("inner", "outer"):
        anchor = anchors[name]
        ib, cb = _build_basis(target_shape, np.asarray(anchor["fitted_center_yx"], dtype=float) + center_offset, inputs["psf"],
                              float(anchor["q"]), float(anchor["angle_degrees"]),
                              np.asarray(anchor["sigmas_pixels"], dtype=float))
        if len(anchor["coefficients"]) != len(ib):
            raise ValueError(f"Invalid saved {name} coefficient count")
        intrinsic.extend(ib)
        convolved.extend(cb)
    return (np.stack(intrinsic), np.stack(convolved),
            np.asarray(anchors["inner"]["coefficients"], dtype=float),
            np.asarray(anchors["outer"]["coefficients"], dtype=float),
            dict(inner_radius_pixels=float(anchors["inner"].get("fit_radius_pixels", 0)),
                 outer_radius_pixels=float(anchors["outer"].get("fit_radius_pixels", 0))))


def _anchor_baseline_from_sidecar(output_dir, inputs, train_mask, heldout):
    """Independent fits and joint NNLS; all model images reuse persisted anchor geometry."""
    ib, cb, ai, ao, provenance = _anchor_basis_from_sidecar(output_dir, inputs)
    if ib.shape[0] != len(ai) + len(ao):
        raise ValueError("Incompatible anchor coefficient count")
    if not np.isfinite(np.r_[ai, ao]).all():
        raise ValueError("Nonfinite fitted anchor coefficients")
    inner = dict(intrinsic_model=np.tensordot(ai, ib[:len(ai)], axes=(0, 0)),
                 convolved_model=np.tensordot(ai, cb[:len(ai)], axes=(0, 0)))
    outer = dict(intrinsic_model=np.tensordot(ao, ib[len(ai):], axes=(0, 0)),
                 convolved_model=np.tensordot(ao, cb[len(ai):], axes=(0, 0)))
    if provenance["inner_radius_pixels"] <= 0 or provenance["outer_radius_pixels"] <= provenance["inner_radius_pixels"]:
        # The sidecar need not persist fitting-aperture radii. Report a
        # declared, geometry-based transition from the actual anchor radii instead.
        provenance["transition_source"] = "geometry_anchor_radii_required"
    else:
        provenance["transition_source"] = "fit_aperture_radii"
    image_shape = ib.shape[1:]
    center = np.asarray(inputs["center_yx"], dtype=float)
    y, x = np.indices(image_shape)
    radius = np.hypot(y-center[0], x-center[1])
    low = provenance["inner_radius_pixels"]
    high = provenance["outer_radius_pixels"]
    if low <= 0 or high <= low:
        # Fall back to a declared deterministic transition; no physical claim
        # about the exact production ellipse interpolation is made.
        low, high = .2*float(inputs["fit_radius_pixels"]), .8*float(inputs["fit_radius_pixels"])
    t = np.clip((radius-low)/max(high-low, 1e-12), 0, 1)
    w = 1 - t*t*(3-2*t)
    blend_intrinsic = w*inner["intrinsic_model"]+(1-w)*outer["intrinsic_model"]
    psf = np.asarray(inputs["psf"], dtype=float)
    psf = psf / psf.sum()
    blend = dict(intrinsic_model=blend_intrinsic,
                 convolved_model=fftconvolve(blend_intrinsic, psf, mode="same"))
    image = np.asarray(inputs["image"], dtype=float)
    noise = np.asarray(inputs["noise"], dtype=float)
    support = np.asarray(train_mask, dtype=bool)
    if not np.any(support) or np.any(noise[support] <= 0):
        raise ValueError("Invalid two-anchor NNLS fitting support/noise")
    def solve(mask):
        design = (cb[:, mask] / noise[mask]).T
        target = image[mask] / noise[mask]
        # Normalize columns to avoid poorly conditioned compact Gaussian amplitudes.
        norms = np.linalg.norm(design, axis=0)
        if np.any(norms <= 0):
            raise ValueError("Degenerate two-anchor Gaussian column")
        weights, _ = nnls(design / norms, target)
        coefficients = weights / norms
        return (np.tensordot(coefficients, ib, axes=(0, 0)),
                np.tensordot(coefficients, cb, axes=(0, 0)), coefficients)
    start = time.perf_counter()
    intrinsic_all, model_all, coefficients = solve(support)
    result = dict(intrinsic_model=intrinsic_all, convolved_model=model_all)
    residual = (image - model_all) / noise
    stats = dict(fit_chi2_per_pixel=float(np.mean(residual[support]**2)),
                 n_fit_pixels=int(support.sum()), amplitude_fit_seconds=time.perf_counter()-start,
                 total_gaussians=int(len(cb)), anchor_blend_transition=provenance)
    if heldout.any():
        training = support & ~heldout
        _, pred, _ = solve(training)
        stats.update(heldout_chi2_per_pixel=float(np.mean(((image[heldout]-pred[heldout])/noise[heldout])**2)),
                     train_chi2_per_pixel=float(np.mean(((image[training]-pred[training])/noise[training])**2)),
                     heldout_pixels=int(heldout.sum()))
    np.savez_compressed(Path(output_dir) / "two_anchor_joint_nnls.npz", intrinsic_model=intrinsic_all,
                        convolved_model=model_all, coefficients=coefficients)
    np.savez_compressed(Path(output_dir) / "two_anchor_fitted_light.npz",
                        inner_intrinsic=inner["intrinsic_model"], outer_intrinsic=outer["intrinsic_model"],
                        blend_intrinsic=blend_intrinsic, blend_convolved=blend["convolved_model"],
                        transition_inner_px=low, transition_outer_px=high)
    return {"two_anchor_inner_8": inner, "two_anchor_outer_8": outer,
            "two_anchor_blend_16": blend, "two_anchor_joint_16": result}, stats


def _radial_flux_metrics(inputs, models, output_dir, gt=None):
    """Common, read-only radial summary; model PSF predictions use identical masks."""
    image, noise = np.asarray(inputs["image"]), np.asarray(inputs["noise"])
    support = np.asarray(inputs["fit_mask"], dtype=bool)
    center = np.asarray(inputs["center_yx"], dtype=float)
    yy, xx = np.indices(image.shape)
    radius = np.hypot(yy-center[0], xx-center[1])
    max_radius = min(float(inputs["fit_radius_pixels"]), float(np.max(radius[support])))
    edges = np.linspace(0, max_radius, 25)
    rows, scores = [], {}
    for model_name, model in models.items():
        pred = np.asarray(model["convolved_model"], dtype=float)
        if pred.shape != image.shape: raise ValueError("model image shape mismatch")
        rms = []
        for i in range(len(edges)-1):
            mask = support & (radius >= edges[i]) & (radius < edges[i+1])
            if not mask.any(): continue
            observed = float(np.mean(image[mask]))
            predicted = float(np.mean(pred[mask]))
            rows.append(dict(model=model_name, bin=i, radius_arcsec=float((edges[i]+edges[i+1])*0.5*inputs["pixel_scale_arcsec"]),
                             n_pixels=int(mask.sum()), observed=observed, predicted=predicted,
                             residual=predicted-observed))
            rms.append((predicted-observed)**2)
        scores[model_name] = dict(radial_profile_rmse=float(np.sqrt(np.mean(rms))) if rms else None)
        for region_name, region in (("eligible_foreground", support),
                                    ("excluded_arc", np.asarray(inputs["valid_mask"], bool) & np.asarray(inputs["arc_mask"], bool))):
            if region.any():
                delta = pred[region] - image[region]
                scores[model_name][f"{region_name}_mean_signed_residual"] = float(np.mean(delta))
                scores[model_name][f"{region_name}_mean_absolute_residual"] = float(np.mean(np.abs(delta)))
        if gt is not None and np.asarray(gt).shape == image.shape:
            for scope, mask in (("foreground_fit", support), ("arc", np.asarray(inputs["valid_mask"]) & np.asarray(inputs["arc_mask"]))):
                if np.any(mask) and np.linalg.norm(np.asarray(gt)[mask]) > 0:
                    scores[model_name][f"mock_gt_relative_l2_{scope}"] = float(np.linalg.norm((pred-np.asarray(gt))[mask])/np.linalg.norm(np.asarray(gt)[mask]))
    with (Path(output_dir)/"radial_flux_profiles.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("model","bin","radius_arcsec","n_pixels","observed","predicted","residual"))
        writer.writeheader(); writer.writerows(rows)
    _write_result(Path(output_dir)/"radial_flux_summary.json", scores)
    return scores




def _pairwise_radial_differences(inputs, models, output_dir):
    """Pairwise radial brightness differences on identical, saved foreground pixels.

    This intentionally measures circular, convolved-map profiles rather than the
    elliptical intrinsic-light reference consumed by the production regularizer.
    """
    image = np.asarray(inputs["image"])
    support = np.asarray(inputs["fit_mask"], dtype=bool)
    if not np.any(support):
        raise ValueError("No supported foreground pixels for radial comparison")
    cy, cx = map(float, inputs["center_yx"])
    y, x = np.indices(image.shape)
    radius = np.hypot(y - cy, x - cx)
    max_radius = min(float(inputs["fit_radius_pixels"]), float(radius[support].max()))
    edges = np.linspace(0.0, max_radius, 25)
    profiles = {}
    for name, model in models.items():
        prediction = np.asarray(model["convolved_model"], dtype=float)
        if prediction.shape != image.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid convolved prediction for {name}")
        profiles[name] = []
        for i in range(len(edges)-1):
            region = support & (radius >= edges[i]) & (radius < edges[i+1])
            profiles[name].append(float(prediction[region].mean()) if region.any() else None)
    rows, metrics = [], {}
    for a, b in combinations(sorted(models), 2):
        differences, values_a, values_b = [], [], []
        for i, (va, vb) in enumerate(zip(profiles[a], profiles[b])):
            if va is None or vb is None:
                continue
            difference = va-vb
            differences.append(difference)
            values_a.append(va); values_b.append(vb)
            rows.append(dict(model_a=a, model_b=b, bin=i,
                radius_arcsec=float((edges[i]+edges[i+1])*.5*inputs["pixel_scale_arcsec"]),
                brightness_a=va, brightness_b=vb, difference_a_minus_b=difference,
                symmetric_fractional_difference=(2*abs(difference)/(abs(va)+abs(vb)))
                if abs(va)+abs(vb) > 0 else 0.0))
        if differences:
            delta = np.asarray(differences)
            aa, bb = np.asarray(values_a), np.asarray(values_b)
            # Normalize by the reference (model_b) profile amplitude, rather
            # than unstable per-bin division in the faint wings.
            norm = max(float(np.linalg.norm(bb)), 1e-12)
            metrics[f"{a}__vs__{b}"] = dict(
                n_supported_bins=len(differences),
                radial_difference_rmse=float(np.sqrt(np.mean(delta**2))),
                radial_relative_l2_to_b=float(np.linalg.norm(delta)/norm),
                radial_max_absolute_difference=float(np.max(np.abs(delta))))
    with (Path(output_dir)/"radial_profile_pairwise.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("model_a", "model_b", "bin", "radius_arcsec",
            "brightness_a", "brightness_b", "difference_a_minus_b", "symmetric_fractional_difference"))
        writer.writeheader(); writer.writerows(rows)
    _write_result(Path(output_dir)/"radial_profile_pairwise_summary.json", dict(
        domain="post_psf", geometry="circular", support="original_foreground_fit_mask",
        bins=24, pairs=metrics))
    return metrics

def _write_regularizer_radial_comparison_plots(sampled, output_dir):
    """Plot matched 2x8/2x30 controls and *operator-produced* radial baselines.

    Only fitted-light reference models sharing the same optimizer budget are
    paired.  Axial PA differences are wrapped at 180 degrees; baseline
    differences are normalized to the supported reference peak, not to
    arbitrarily faint individual bins.  Geometry and baseline masks stay owned
    by the callers; this routine never recomputes their science.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def suffix(label, prefix):
        return label[len(prefix):] if label == prefix or label.startswith(prefix+"_") else None

    models_8 = {suffix(label, "full_2x8"): label for label in sampled
                if suffix(label, "full_2x8") is not None}
    models_30 = {suffix(label, "full_2x30"): label for label in sampled
                 if suffix(label, "full_2x30") is not None}
    figures = []
    for budget in sorted(set(models_8) & set(models_30)):
        a, b = models_8[budget], models_30[budget]
        one, two = sampled[a], sampled[b]
        reg_names = sorted(set(one["profiles"]) & set(two["profiles"]))
        if not reg_names:
            continue
        fig, axes = plt.subplots(1 + len(reg_names), 2,
                                 figsize=(12.5, 3.2 * (1 + len(reg_names))),
                                 squeeze=False, constrained_layout=True)
        radii_a = np.asarray(one["derived"]["radii_arcsec"], dtype=float)
        radii_b = np.asarray(two["derived"]["radii_arcsec"], dtype=float)
        for model, radii in ((a, radii_a), (b, radii_b)):
            geom = sampled[model]["derived"]
            label = model + (" (nested recovery)" if geom["nesting_recovery_used"] else "")
            axes[0, 0].plot(radii, geom["axis_ratios"], "o-", label=label)
            # PA is an axial angle: draw a locally unwrapped curve, avoiding
            # apparent 180-degree jumps at the representation seam.
            angles = np.asarray(geom["position_angles_deg"], dtype=float)
            unwrapped = np.rad2deg(np.unwrap(np.deg2rad(2.0 * angles))) / 2.0
            axes[0, 1].plot(radii, unwrapped, "o-", label=label)
        axes[0, 0].set(ylabel="Effective axis ratio q", xlabel="Control radius (arcsec)", title="Nested effective ellipse controls")
        axes[0, 1].set(ylabel="Axial PA, locally unwrapped (deg)", xlabel="Control radius (arcsec)", title="Effective PA (180-degree periodic)")
        axes[0, 0].legend(fontsize=8)
        axes[0, 1].legend(fontsize=8)
        for row, reg_name in enumerate(reg_names, 1):
            aa, bb = one["profiles"][reg_name], two["profiles"][reg_name]
            for label, item in ((a, aa), (b, bb)):
                valid = np.asarray(item["supported"], dtype=bool)
                radii = np.asarray(item["radius_pixels"], dtype=float)
                intensity = np.asarray(item["brightness"], dtype=float)
                axes[row, 0].plot(radii[valid], intensity[valid], label=label)
                interpolated = valid & ~np.asarray(item["direct"], dtype=bool)
                if interpolated.any():
                    axes[row, 0].scatter(radii[interpolated], intensity[interpolated],
                                         marker="o", facecolors="none", edgecolors="0.25", s=23)
            axes[row, 0].set(title=reg_name + ": actual radial-bin mean", xlabel="Elliptical radial coordinate (pixels)", ylabel="Intrinsic brightness")
            if (np.asarray(aa["brightness"])[np.asarray(aa["supported"], dtype=bool)] > 0).all() and (np.asarray(bb["brightness"])[np.asarray(bb["supported"], dtype=bool)] > 0).all():
                axes[row, 0].set_yscale("log")
            axes[row, 0].legend(fontsize=8)
            valid = (np.asarray(aa["supported"], dtype=bool) & np.asarray(bb["supported"], dtype=bool)
                     & (np.asarray(aa["touched"], dtype=bool) | np.asarray(bb["touched"], dtype=bool)))
            radius = (np.asarray(aa["radius_pixels"]) + np.asarray(bb["radius_pixels"])) * 0.5
            reference = np.asarray(bb["brightness"], dtype=float)
            candidate = np.asarray(aa["brightness"], dtype=float)
            if valid.any():
                peak = max(float(np.max(np.abs(reference[valid]))), 1e-12)
                axes[row, 1].plot(radius[valid], (candidate[valid] - reference[valid]) / peak * 100.0,
                                  "o-", label="(2x8 - 2x30) / 2x30 supported peak")
            axes[row, 1].axhline(0, color="0.5", linestyle="--", linewidth=1)
            axes[row, 1].set(title=reg_name + ": shared target-supported bins",
                             xlabel="Mean bin radial coordinate (pixels)", ylabel="Difference (% of reference peak)")
            axes[row, 1].legend(fontsize=8)
        safe_budget = (budget or "_default").replace(".", "p").replace("+", "p").replace("-", "m")
        filename = "regularizer_radial_compare" + safe_budget + ".png"
        fig.suptitle("2x8 versus 2x30: effective geometry and exact regularizer baseline", fontsize=12)
        fig.savefig(Path(output_dir) / filename, dpi=170)
        plt.close(fig)
        figures.append(filename)
    return figures


def _full_reference_regularizer_profiles(operator, measurement, inputs, recipe, models, output_dir,
        *, reference_model=None, isolate_model_errors=False, baseline_sampling="literature", return_profiles=False, geometry_cache_root=None):
    """Replay the actual clump/hole radial-bin owner on fitted intrinsic images.

    A full fit supplies a *fixed physical pre-PSF* brightness reference and the
    derived runtime ellipses. Masks, detector validity, 64-bin geometry, sparse
    means and empty-bin interpolation are taken from the production operator
    and regularizer, not approximated with circular detector annuli.
    """
    from utils.spatial import resample_native_field_to_centered_fov, map_native_center_to_centered_fov
    reference = torch.as_tensor(measurement, dtype=torch.float32).detach()
    if reference.ndim != 4 or reference.shape[0] != 1:
        raise ValueError("Full-reference regularizer replay expects one physical measurement")
    context = getattr(operator, "_observation_spatial_context", None)
    if context is None:
        native_center = tuple((int(side)-1)/2.0 for side in inputs["image"].shape)
    else:
        native_center = (float(context.y_start)+(float(context.crop_height)-1)/2.0,
                         float(context.x_start)+(float(context.crop_width)-1)/2.0)
    regs = [(entry, entry["func"]) for entry in operator.regularizers.get("image_plane", [])
            if entry.get("name") in {"lens_light_arc_clump_suppression", "lens_light_arc_hole_suppression"}]
    if not regs:
        raise ValueError("No configured clump/hole regularizer for exact radial-profile comparison")
    if baseline_sampling not in {"literature", "fitted_model"}:
        raise ValueError("Unknown baseline sampling mode")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    records=[]; sampled={}; model_errors={}
    geometry_cache_root=Path(geometry_cache_root) if geometry_cache_root is not None else Path(output_dir)/"derived_geometry"
    identical_native_grid = (context is None and tuple(inputs["image"].shape) == tuple(reference.shape[-2:]))
    def as_native(tensor):
        if identical_native_grid:
            # Ordinary mocks already use the fitted detector grid. Production
            # external-reference materialization also preserves it directly.
            return torch.as_tensor(tensor,dtype=torch.float32).view(1,1,*inputs["image"].shape)
        return resample_native_field_to_centered_fov(
            torch.as_tensor(tensor, dtype=torch.float32).view(1,1,*inputs["image"].shape),
            source_pixel_scale_arcsec=float(inputs["pixel_scale_arcsec"]),
            target_native_center_yx=native_center,
            target_pixels=int(reference.shape[-1]),
            target_fov_arcsec=float(operator.image_fov),
        )
    hard_valid = operator._hard_detector_valid_mask_like(reference).to(reference.dtype).amin(dim=1,keepdim=True)
    for label, fitted in models.items():
        model_match = re.fullmatch(r"full_([12])x([0-9]+)(?:_.*)?", label)
        if model_match is None or (reference_model is None and model_match[1] != "2"):
            continue
        try:
            # Use the owning full-reference derived cache, not a validation-local
            # independent q/PA implementation. Never write into parent fit caches.
            cfg=replace(recipe, num_bases=int(model_match[1]), gaussians_per_basis=int(model_match[2]))
            derived=full._derived_geometry(geometry_cache_root/label,
                                          fitted, inputs, cfg)
            light=as_native(fitted["intrinsic_model"])
            fitted_center=tuple(map(float,derived["center_yx_native"]))
            effective_center=(fitted_center if identical_native_grid else map_native_center_to_centered_fov(
                fitted_center,
                source_pixel_scale_arcsec=float(inputs["pixel_scale_arcsec"]),
                target_native_center_yx=native_center,
                target_pixels=int(reference.shape[-1]),
                target_fov_arcsec=float(operator.image_fov),
            ))
            profile=dict(radii_pixels=torch.tensor(derived["radii_arcsec"],dtype=torch.float32).view(1,-1)/float(operator.image_pixel_scale),
                         axis_ratios=torch.as_tensor(derived["axis_ratios"],dtype=torch.float32).view(1,-1),
                         position_angles_deg=torch.as_tensor(derived["position_angles_deg"],dtype=torch.float32).view(1,-1),
                         center_yx=torch.tensor([effective_center],dtype=torch.float32))
            sampled[label]=dict(derived=derived,profiles={})
            for entry, original in regs:
                if (original.radial_geometry!="elliptical_mge_profile" or original.baseline_profile_mode!="radial_bin_mean"
                        or original.radial_reference_mode!="instantaneous"):
                    raise ValueError("Full-reference replay requires instantaneous elliptical radial_bin_mean clump/hole")
                reg=copy.copy(original)
                reg.baseline_reference="lens_light_reference"
                # This only resets ephemeral caches in the validation copy.
                reg._radial_geometry_cache=None
                reg._radial_packed_mask_cache={}
                name=str(entry["name"])
                kwargs=dict(entry.get("kwargs",{}))
                mask_cfg={key:value for key,value in kwargs.items()
                          if key in getattr(operator,"REGULARIZER_MASK_CONFIG_KEYS",set())}
                baseline_cfg={key:value for key,value in kwargs.items()
                              if key in getattr(operator,"REGULARIZER_BASELINE_MASK_CONFIG_KEYS",set())}
                call_context={"mask_ref":reference, "mask_comps":{"lens_light_image":light}}
                target,_norm,_key=operator._build_regularizer_mask_for_call("image_plane",reference,mask_cfg,call_context)
                baseline,_norm,_key=operator._build_baseline_regularizer_mask_for_call(
                    "image_plane",reference,baseline_cfg,mask_cfg,call_context)
                if target is None or baseline is None:
                    raise RuntimeError("Full-reference regularizer target and baseline masks must both resolve")
                target=operator._combine_masks(reference,target,hard_valid)
                baseline=operator._combine_masks(reference,baseline,hard_valid)
                if baseline_sampling == "fitted_model":
                    # Fit support stays arc-excluded. Sampling a fixed fitted model
                    # can use all detector-valid shell pixels, including arc labels.
                    baseline=hard_valid
                    reg.baseline_empty_bin_policy="error"
                payload=reg.final_radial_baseline_diagnostic_payload(
                    light,lens_light_image=light,regularizer_mask=target,
                    baseline_regularizer_mask=baseline,lens_light_reference_image=light,
                    ellipse_profile_runtime=profile,observation_image=reference)
                if payload is None:
                    raise RuntimeError("Full-reference regularizer profile is not instantaneous")
                key=str(entry.get("diagnostic_id") or entry.get("diag_key") or name)
                if key in sampled[label]["profiles"]:
                    raise ValueError(f"Duplicate regularizer diagnostic identity: {key}")
                supported=payload["supported_bins"][0,0].numpy().astype(bool)
                touched=payload["target_bin_coverage"][0,0].numpy()>0
                if not np.all(supported[touched]):
                    raise RuntimeError(f"Unsupported production target bins for {label}/{key}")
                brightness=payload["effective_baseline_profile"][0,0].numpy()
                sampled[label]["profiles"][key]=dict(brightness=brightness,
                    radius_pixels=payload["radius_pixels"][0,0].numpy(),
                    direct=payload["direct_valid_bins"][0,0].numpy().astype(bool),
                    supported=supported,touched=touched,
                    coverage=payload["target_bin_coverage"][0,0].numpy(),
                    lower=payload["lower_threshold"][0,0].numpy(),
                    upper=payload["upper_threshold"][0,0].numpy(),
                    margin=reg.margin_value+reg.margin_fraction*np.maximum(brightness,0),
                    bin_index=payload["radial_bin_index"][0,0].numpy(),
                    baseline_mask=payload["baseline_mask"][0,0].numpy(),
                    target_mask=payload["target_mask"][0,0].numpy())
                for index, value in enumerate(brightness):
                    records.append(dict(model=label,regularizer=key,bin=index,
                        radius_arcsec=float(sampled[label]["profiles"][key]["radius_pixels"][index])*float(operator.image_pixel_scale),
                        brightness=float(value) if supported[index] else "",
                        direct_support=bool(sampled[label]["profiles"][key]["direct"][index]),
                        effective_support=bool(supported[index]),
                        target_coverage=float(sampled[label]["profiles"][key]["coverage"][index]),
                        center_y=float(effective_center[0]),center_x=float(effective_center[1]),
                        geometry_repaired=bool(derived["nesting_recovery_used"])))
        except Exception as exc:
            if not isolate_model_errors:
                raise
            sampled.pop(label, None)
            records[:] = [row for row in records if row["model"] != label]
            model_errors[label] = f"{type(exc).__name__}: {exc}"
    if not sampled:
        raise ValueError("No usable full-image MGE model to compare")
    with (Path(output_dir)/"regularizer_radial_profiles.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    if reference_model is not None and reference_model not in sampled:
        raise ValueError(f"Required consumed-baseline reference {reference_model} unavailable: {model_errors}")
    pairrows=[];stats={};consumed_pairs=[]
    from utils.mge_consumed_validation import consumed_baseline_metrics
    pairs=(itertools.combinations(sampled,2) if reference_model is None
           else ((label,reference_model) for label in sampled))
    for a,b in pairs:
        for reg_name in sampled[a]["profiles"]:
            aa=sampled[a]["profiles"][reg_name]; bb=sampled[b]["profiles"].get(reg_name)
            if bb is None: continue
            # The *same* target and baseline pixels must be selected. Geometry
            # changes which bins they fall in; report those differences rather
            # than pretending the bin membership is fixed.
            if not (np.array_equal(aa["target_mask"],bb["target_mask"])
                    and np.array_equal(aa["baseline_mask"],bb["baseline_mask"])):
                raise RuntimeError("Model comparison masks differ for "+reg_name)
            consumed_pairs.append(dict(model=a, reference_model=b, regularizer=reg_name,
                **consumed_baseline_metrics(aa,bb)))
            valid=aa["supported"] & bb["supported"] & (aa["touched"]|bb["touched"])
            if not valid.any():
                raise RuntimeError("No shared target-supported radial bins for "+reg_name)
            dif=aa["brightness"][valid]-bb["brightness"][valid]
            norm=max(float(np.linalg.norm(bb["brightness"][valid])),1e-12)
            name=f"{a}__vs__{b}__{reg_name}"
            derived_a=sampled[a]["derived"]
            derived_b=sampled[b]["derived"]
            q_delta=np.abs(np.asarray(derived_a["axis_ratios"])-np.asarray(derived_b["axis_ratios"]))
            pa_a=np.asarray(derived_a["position_angles_deg"])
            pa_b=np.asarray(derived_b["position_angles_deg"])
            axial=np.abs((pa_a-pa_b+90.0)%180.0-90.0)
            pa_defined=(np.asarray(derived_a["axis_ratios"])<.95)&(np.asarray(derived_b["axis_ratios"])<.95)
            stats[name]=dict(n_target_union_supported_bins=int(valid.sum()),
                q_max_absolute=float(np.max(q_delta)), q_median_absolute=float(np.median(q_delta)),
                pa_max_axial_deg=(float(np.max(axial[pa_defined])) if pa_defined.any() else None),
                pa_median_axial_deg=(float(np.median(axial[pa_defined])) if pa_defined.any() else None),
                relative_l2_to_b=float(np.linalg.norm(dif)/norm),
                rmse=float(np.sqrt(np.mean(dif*dif))) if len(dif) else None,
                max_absolute=float(np.max(np.abs(dif))) if len(dif) else None,
                target_bin_disagreement_fraction=float(np.mean(aa["bin_index"]!=bb["bin_index"])),
                model_a_geometry_repaired=bool(sampled[a]["derived"]["nesting_recovery_used"]),
                model_b_geometry_repaired=bool(sampled[b]["derived"]["nesting_recovery_used"]))
            for ibin in np.flatnonzero(valid):
                pairrows.append(dict(model_a=a,model_b=b,regularizer=reg_name,bin=int(ibin),
                    brightness_a=float(aa["brightness"][ibin]),brightness_b=float(bb["brightness"][ibin]),
                    difference=float(aa["brightness"][ibin]-bb["brightness"][ibin]),
                    coverage_a=float(aa["coverage"][ibin]),coverage_b=float(bb["coverage"][ibin])))
    with (Path(output_dir)/"regularizer_radial_pairwise.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=["model_a","model_b","regularizer","bin","brightness_a","brightness_b","difference","coverage_a","coverage_b"])
        writer.writeheader();writer.writerows(pairrows)
    plot_paths = _write_regularizer_radial_comparison_plots(sampled, output_dir)
    # Persist the actual consumer payload for reproducible per-pixel comparisons.
    np.savez_compressed(Path(output_dir)/"regularizer_consumed_profiles.npz", **{
        f"{label}__{reg_id}__{field}":value for label,item in sampled.items()
        for reg_id,profile in item["profiles"].items() for field,value in profile.items()})
    output=dict(profile_domain="intrinsic_pre_psf", radial_geometry="production_elliptical_mge_profile",
                baseline_sampling=baseline_sampling, model_errors=model_errors,
                regularizer_ids=sorted({key for item in sampled.values() for key in item["profiles"]}),
                consumed_pairs=consumed_pairs,
                comparison_plots=plot_paths,
                radial_profile_mode="radial_bin_mean", support="operator_mask_builder_and_hard_detector_validity",
                reference="fixed_full_image_mge_physical_light", profile_pairs=stats,
                geometry={label:dict(nesting_recovery_used=bool(item["derived"]["nesting_recovery_used"]),
                                     original_nesting_min_eigenvalue_relative=float(item["derived"]["original_nesting_min_eigenvalue_relative"]),
                                     nesting_min_eigenvalue_relative=float(item["derived"]["nesting_min_eigenvalue_relative"]),
                                     q=np.asarray(item["derived"]["axis_ratios"]).tolist(),
                                     pa=np.asarray(item["derived"]["position_angles_deg"]).tolist())
                          for label,item in sampled.items()})
    _write_result(Path(output_dir)/"regularizer_radial_summary.json",output)
    return (output,sampled) if return_profiles else output


def evaluate_case(case, output_dir, holdout_fraction=.2, seed=42):
    """Evaluate all arms; retain partial results and report per-arm failures."""
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(case_id=case["case_id"], cohort=case["cohort"], fits={}, geometry={}, errors={})
    if case.get("basis_sweep_models"):
        report["basis_sweep"]=dict(requested_models=[f"full_{f}x{n}" for f,n in case["basis_sweep_models"]],
            sampling_modes=case.get("basis_sweep_sampling", ["literature"]),
            fits={}, comparisons=[], screening={})
    compact = case.get("compact_mge_models", [])
    baseline_analysis = bool(case.get("radial_flux_baseline", False))
    try:
        operator, measurement, inputs, recipe, gt = (prepare_observation_case(case["config"], output_dir)
            if case["cohort"] == "observation" else prepare_mock_case(case, output_dir))
    except Exception as exc:
        report["errors"]["inputs"] = f"{type(exc).__name__}: {exc}"
        _write_result(output_dir / "result.json", report)
        return report
    if case.get("fit_maxiter") is not None:
        recipe = replace(recipe, scipy_maxiter=int(case["fit_maxiter"]))
    if case.get("fit_tol") is not None:
        recipe = replace(recipe, scipy_tol=float(case["fit_tol"]))
    original = np.array(inputs["fit_mask"], dtype=bool)
    heldout = heldout_mask(original, holdout_fraction, seed, case["case_id"])
    np.savez_compressed(output_dir / "evaluation_inputs.npz", image=inputs["image"], noise=inputs["noise"],
        psf=inputs["psf"], original_fit_mask=original, heldout_mask=heldout, arc_mask=inputs["arc_mask"])
    if case.get("basis_sweep_models"):
        from utils.mge_consumed_validation import run_basis_sweep
        state = run_basis_sweep(case, operator, measurement, inputs, recipe,
                               original, heldout, output_dir)
        report["basis_sweep"] = state
        report["errors"].update(state["errors"])
        _write_result(output_dir / "result.json", report)
        return report
    # Standalone optimizer budget sweep. Do not prepare two-anchor fits, unrelated
    # full-image models or write their normal comparison artifacts.
    if case.get("budget_only", False):
        budgets = case.get("full_budget_variants", [])
        budget_report = dict(case_id=case["case_id"], cohort=case["cohort"], fits={}, errors={})
        budget_models = {}
        radii = list(recipe.geometry_radii_arcsec)
        for gaussians in (8, 30):
            for maxiter, tol in budgets:
                arm = f"full_2x{gaussians}_i{maxiter}_tol{tol:.8g}"
                variant = replace(recipe, scipy_maxiter=int(maxiter), scipy_tol=float(tol))
                try:
                    fitted, manifest, elapsed = _fit_variant(inputs, variant, 2, original, output_dir, gaussians=gaussians)
                    z = (inputs["image"] - fitted["convolved_model"]) / inputs["noise"]
                    item = dict(cache_key=fitted["cache_key"], cache_hit=bool(fitted["cache_hit"]),
                        operation_seconds=elapsed, original_optimizer_seconds=manifest["fit_summary"].get("runtime_seconds"),
                        optimizer_success=manifest["fit_summary"].get("optimizer_success"),
                        optimizer_message=manifest["fit_summary"].get("optimizer_message"),
                        maxiter=int(maxiter), tol=float(tol), gaussians_per_basis=gaussians,
                        fit_chi2_per_pixel=float(np.mean(z[original]**2)), n_fit_pixels=int(original.sum()))
                    if gt is not None:
                        for label, region in (("fit", original), ("arc", inputs["valid_mask"] & inputs["arc_mask"])):
                            if np.any(region) and np.sum(np.asarray(gt)[region]**2) > 0:
                                item[f"gt_foreground_relative_l2_{label}"] = float(np.linalg.norm(
                                    (fitted["convolved_model"] - gt)[region]) / np.linalg.norm(gt[region]))
                    item["geometry"] = _full_profile(fitted, inputs, radii)
                    if np.any(heldout):
                        heldfit, heldmanifest, heldtime = _fit_variant(inputs, variant, 2, original & ~heldout,
                            output_dir, gaussians=gaussians)
                        hz = (inputs["image"] - heldfit["convolved_model"]) / inputs["noise"]
                        item.update(heldout_chi2_per_pixel=float(np.mean(hz[heldout]**2)),
                            train_chi2_per_pixel=float(np.mean(hz[original & ~heldout]**2)),
                            heldout_fit_optimizer_success=heldmanifest["fit_summary"].get("optimizer_success"),
                            heldout_fit_operation_seconds=heldtime, heldout_cache_key=heldfit["cache_key"])
                    budget_report["fits"][arm] = item
                    budget_models[arm] = fitted
                except Exception as exc:
                    budget_report["errors"][arm] = f"{type(exc).__name__}: {exc}"
                _write_result(output_dir / "optimizer_budget.json", budget_report)
        if budget_models:
            try:
                budget_report["regularizer_radial"] = _full_reference_regularizer_profiles(
                    operator, measurement, inputs, recipe, budget_models, output_dir)
            except Exception as exc:
                budget_report["errors"]["regularizer_radial"] = f"{type(exc).__name__}: {exc}"
        if len(budget_models) >= 2:
            try:
                budget_report["radial_profile_pairwise"] = _pairwise_radial_differences(
                    inputs, budget_models, output_dir)
            except Exception as exc:
                budget_report["errors"]["radial_profile_pairwise"] = f"{type(exc).__name__}: {exc}"
        _write_result(output_dir / "optimizer_budget.json", budget_report)
        report["budget_fits"] = budget_report["fits"]
        report["errors"].update(budget_report["errors"])
        _write_result(output_dir / "result.json", report)
        return report
    operator.set_lens_light_regularizer_mge_cache_directory(output_dir / "two_anchor_cache" / "regularizer" / PROFILE_CACHE_SCHEMA)
    start = time.perf_counter()
    try:
        profile = operator.prepare_lens_light_regularizer_mge_profile(measurement)
        if profile is None: raise ValueError("operator has no requested two-anchor regularizer")
        two = _profile_arrays(profile, float(operator.image_pixel_scale))
        two["nesting_min_eigenvalue_relative"] = _nesting(two)
        two["crossing"] = two["nesting_min_eigenvalue_relative"] < -1e-10
        report["two_anchor_model"] = "one Gaussian family per anchor (8 shared-width components)"
        report["two_anchor_pixel_scale"] = float(operator.image_pixel_scale)
        report["geometry"]["two_anchor"] = two
        report["two_anchor_seconds"] = time.perf_counter() - start
        report["two_anchor_cache"] = operator._lens_light_regularizer_mge_cache_summary
        try:
            regularizer = operator._lens_light_mge_profile_regularizers()[0]["func"]
            regularizer._radial_bin_geometry(measurement, torch.ones_like(measurement[:, :1]), ellipse_profile_runtime=profile)
            diagnostics = regularizer._ellipse_profile_geometry_diagnostics
            fallback = bool(diagnostics["ellipse_profile_non_nested_fallback_used"][0])
            report["two_anchor_runtime_fallback_used"] = fallback
            if fallback:
                adopted = copy.deepcopy(two)
                adopted["q"] = np.full_like(two["q"], float(diagnostics["ellipse_profile_effective_axis_ratio"][0]))
                adopted["pa"] = np.full_like(two["pa"], float(diagnostics["ellipse_profile_effective_position_angle_deg"][0]))
                adopted["nesting_min_eigenvalue_relative"] = _nesting(adopted)
                adopted["crossing"] = False
                report["geometry"]["two_anchor_runtime"] = adopted
        except Exception as exc:
            report["errors"]["two_anchor_runtime"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        report["errors"]["two_anchor"] = f"{type(exc).__name__}: {exc}"
    radii = sorted(set(recipe.geometry_radii_arcsec) | set(report["geometry"].get("two_anchor", {}).get("radii_arcsec", [])))
    models = {}
    full_variants = [(1, 30), (2, 30)] + [(int(a), int(b)) for a, b in compact]
    for num, n_gauss in full_variants:
        arm = f"full_{num}x{n_gauss}"
        try:
            result, manifest, elapsed = _fit_variant(inputs, recipe, num, original, output_dir, gaussians=n_gauss)
            models[arm] = result
            residual = (inputs["image"] - result["convolved_model"]) / inputs["noise"]
            item = dict(cache_key=result["cache_key"], cache_dir=result["cache_dir"], cache_hit=bool(result["cache_hit"]),
                operation_seconds=elapsed, original_optimizer_seconds=manifest["fit_summary"].get("runtime_seconds"),
                optimizer_success=manifest["fit_summary"].get("optimizer_success"),
                fit_maxiter=manifest["fit_metadata"]["settings"]["maxiter"],
                optimizer_message=manifest["fit_summary"].get("optimizer_message"),
                fit_chi2_per_pixel=float(np.mean(residual[original]**2)), n_fit_pixels=int(original.sum()))
            if gt is not None:
                gt = np.asarray(gt, dtype=float)
                if gt.shape != result["convolved_model"].shape: raise ValueError("GT foreground grid mismatch")
                for label, mask in (("fit", original), ("arc", inputs["valid_mask"] & inputs["arc_mask"])):
                    if np.any(mask) and float(np.sum(gt[mask]**2)) > 0:
                        item[f"gt_foreground_relative_l2_{label}"] = float(np.linalg.norm((result["convolved_model"] - gt)[mask]) / np.linalg.norm(gt[mask]))
            report["fits"][arm] = item
            _write_result(output_dir / "result.json", report)
            if heldout.any():
                try:
                    check, check_manifest, check_elapsed = _fit_variant(inputs, recipe, num, original & ~heldout, output_dir, gaussians=n_gauss)
                    z = (inputs["image"] - check["convolved_model"]) / inputs["noise"]
                    item.update(heldout_chi2_per_pixel=float(np.mean(z[heldout]**2)), heldout_pixels=int(heldout.sum()),
                        train_chi2_per_pixel=float(np.mean(z[original & ~heldout]**2)),
                        heldout_fit_optimizer_success=check_manifest["fit_summary"].get("optimizer_success"),
                        heldout_fit_cache_key=check["cache_key"], heldout_fit_operation_seconds=check_elapsed)
                except Exception as exc:
                    report["errors"][arm + "_heldout"] = f"{type(exc).__name__}: {exc}"
            report["fits"][arm] = item
            try:
                g = _full_profile(result, inputs, radii)
                g["nesting_min_eigenvalue_relative"] = _nesting(g)
                g["crossing"] = g["nesting_min_eigenvalue_relative"] < -1e-10
                g["pa_weakly_defined"] = g["q"] >= .95
                report["geometry"][arm] = g
            except Exception as exc:
                report["errors"][arm + "_geometry"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            report["errors"][arm] = f"{type(exc).__name__}: {exc}"
        _write_result(output_dir / "result.json", report)
    if any(key.startswith("full_2x") for key in models):
        try:
            report["regularizer_radial"] = _full_reference_regularizer_profiles(
                operator, measurement, inputs, recipe, models, output_dir)
        except Exception as exc:
            report["errors"]["regularizer_radial"] = f"{type(exc).__name__}: {exc}"
    if baseline_analysis:
        try:
            anchor_models, item = _anchor_baseline_from_sidecar(output_dir, inputs, original, heldout)
            models.update(anchor_models)
            report["fits"]["two_anchor_joint_16"] = item
        except Exception as exc:
            report["errors"]["two_anchor_joint_16"] = f"{type(exc).__name__}: {exc}"
        try:
            report["radial_flux"] = _radial_flux_metrics(inputs, models, output_dir, gt=gt)
            if len(models) >= 2:
                report["radial_profile_pairwise"] = _pairwise_radial_differences(
                    inputs, models, output_dir)
        except Exception as exc:
            report["errors"]["radial_flux"] = f"{type(exc).__name__}: {exc}"
        _write_result(output_dir / "result.json", report)
    try:
        render_case(report, inputs, measurement, models, output_dir / "comparison.png")
    except Exception as exc:
        report["errors"]["plot"] = f"{type(exc).__name__}: {exc}"
    _write_result(output_dir / "result.json", report)
    return report


def render_case(report, inputs, measurement, models, path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    fig, axs = plt.subplots(3, 3, figsize=(14, 12), layout="constrained")
    scale = max(float(np.max(inputs["image"])), 1e-12)
    def show(ax, image, title):
        imshow_tensor(ax, np.log10(np.maximum(np.asarray(image) / scale, 1e-5)), cmap="Greys_r", vmin=-4, vmax=0)
        ax.set_title(title)
    show(axs[0, 0], torch.as_tensor(measurement)[0, 0].cpu().numpy(), "Measurement + two-anchor controls")
    g = report["geometry"].get("two_anchor")
    if g is not None:
        cy, cx = g["center_yx"]
        # Measurement pixel scale is supplied by the owning two-anchor profile.
        two_scale = float(report["two_anchor_pixel_scale"])
        for r, q, pa in zip(g["radii_arcsec"], g["q"], g["pa"]):
            axs[0, 0].add_patch(Ellipse((cx, cy), 2*r/two_scale, 2*r*q/two_scale, angle=pa, fill=False, color="C2"))
    imshow_tensor(axs[1, 0], np.asarray(inputs["fit_mask"], int), cmap="Greys", vmin=0, vmax=1)
    axs[1, 0].set_title("Full-image canonical fit support (arcs excluded)")
    for j, arm in enumerate(("full_1x30", "full_2x30"), 1):
        if arm not in models:
            axs[0, j].text(.5, .5, "Fit unavailable", ha="center"); continue
        show(axs[0, j], models[arm]["intrinsic_model"], arm + " intrinsic light")
        z = (inputs["image"] - models[arm]["convolved_model"]) / inputs["noise"]
        z = np.where(inputs["fit_mask"], z, np.nan)
        im = imshow_tensor(axs[1, j], z, cmap="RdBu_r", vmin=-5, vmax=5)
        fig.colorbar(im, ax=axs[1, j], label="Residual / sigma; clipped ±5")
        axs[1, j].set_title(f"In-fit residual; chi²/pixel={report['fits'][arm]['fit_chi2_per_pixel']:.2f}")
    reference_pa = None
    for label, g in report["geometry"].items():
        rr, qq, pp = np.asarray(g["radii_arcsec"]), np.asarray(g["q"]), np.asarray(g["pa"])
        if reference_pa is None: reference_pa = pp[0]
        unwrapped = np.rad2deg(np.unwrap(2*np.deg2rad(pp))) / 2
        unwrapped += 180 * round((reference_pa - unwrapped[0]) / 180)
        axs[2, 0].plot(rr, qq, "o-", label=label)
        axs[2, 1].plot(rr, unwrapped, "o-", label=label)
    axs[2, 0].set(xlabel="Semi-major control radius [arcsec]", ylabel="q", ylim=(0, 1.05))
    axs[2, 0].legend(fontsize=8)
    axs[2, 1].set(xlabel="Semi-major control radius [arcsec]", ylabel="Axial PA [deg, unwrapped for display]")
    axs[2, 1].text(.02, .02, "PA weakly defined for q ≥ 0.95", transform=axs[2, 1].transAxes, fontsize=8)
    labels = list(report["fits"])
    axs[2, 2].bar(labels, [(report["fits"][label].get("original_optimizer_seconds") or 0)/60 for label in labels])
    axs[2, 2].set(ylabel="Recorded original optimizer minutes", title="Cached timings may come from another execution")
    fig.suptitle(report["case_id"] + " — fit/geometry validation; no posterior recovery claim", fontsize=13)
    fig.savefig(path, dpi=130); plt.close(fig)


def write_summary(reports, output_dir):
    output_dir = Path(output_dir)
    fit_rows, geometry_rows, paired_geometry = [], [], []
    for r in reports:
        for arm, f in r.get("fits", {}).items():
            fit_rows.append(dict(cohort=r["cohort"], case_id=r["case_id"], arm=arm, **f))
        for arm, g in r.get("geometry", {}).items():
            for radius, q, pa in zip(g["radii_arcsec"], g["q"], g["pa"]):
                geometry_rows.append(dict(cohort=r["cohort"], case_id=r["case_id"], arm=arm,
                    radius_arcsec=float(radius), q=float(q), pa_image_row_deg=float(pa), pa_weakly_defined=bool(q>=.95), crossing=bool(g["crossing"])))
        for left, right in combinations(r.get("geometry", {}), 2):
            a, b = r["geometry"][left], r["geometry"][right]
            for i, radius in enumerate(a["radii_arcsec"]):
                matches = np.flatnonzero(np.isclose(b["radii_arcsec"], radius, rtol=0, atol=1e-9))
                if not len(matches): continue
                j = int(matches[0])
                paired_geometry.append(dict(cohort=r["cohort"], case_id=r["case_id"], left=left, right=right,
                    radius_arcsec=float(radius), delta_q_right_minus_left=float(b["q"][j] - a["q"][i]),
                    abs_axial_pa_difference_deg=float(abs((b["pa"][j] - a["pa"][i] + 90) % 180 - 90)),
                    pa_weakly_defined=bool(max(a["q"][i], b["q"][j]) >= .95)))
    for name, rows in (("fits.csv", fit_rows), ("geometry.csv", geometry_rows), ("paired_geometry.csv", paired_geometry)):
        keys = sorted({key for row in rows for key in row})
        with (output_dir / name).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    summary = dict(cases=len(reports), cases_with_errors=sum(bool(r.get("errors")) for r in reports), cohorts={})
    for cohort in sorted({r["cohort"] for r in reports}):
        paired = [r for r in reports if r["cohort"] == cohort and all(a in r.get("fits", {}) for a in ("full_1x30", "full_2x30"))]
        delta = [r["fits"]["full_2x30"]["heldout_chi2_per_pixel"] - r["fits"]["full_1x30"]["heldout_chi2_per_pixel"] for r in paired if all("heldout_chi2_per_pixel" in r["fits"][a] for a in ("full_1x30", "full_2x30"))]
        summary["cohorts"][cohort] = dict(paired_cases=len(paired), heldout_pairs=len(delta),
            median_heldout_delta_2minus1=float(np.median(delta)) if delta else None,
            two_family_lower_heldout_chi2=sum(x < 0 for x in delta))
    if any("basis_sweep" in r for r in reports):
        from utils.mge_consumed_validation import write_basis_sweep_summary
        summary["basis_sweep"] = write_basis_sweep_summary(reports, output_dir)
    _write_result(output_dir / "summary.json", summary)
    import html
    sweep_mode=any("basis_sweep" in r for r in reports)
    heading=("Consumed-MGE basis sweep" if sweep_mode else "MGE family and two-anchor comparison")
    introduction=("Compare each candidate with 2x30 at identical penalty target pixels. "
        "Sampling modes and cohorts remain separate; failed cases remain in coverage. "
        "Screening agreement is not posterior equivalence; review optimizer convergence."
        if sweep_mode else "Compare cohorts separately. Heldout Δχ² = two families − one family; negative favours two. "
        "Numerical convergence and structured residuals must be reviewed. This does not establish posterior recovery. "
        "Two-anchor geometry has no comparable full-image likelihood.")
    blocks = ["<!doctype html><meta charset='utf-8'><title>MGE family validation</title>",
        "<style>body{font:16px system-ui;max-width:1200px;margin:32px auto}img{width:100%}pre{white-space:pre-wrap}</style>",
        "<h1>"+heading+"</h1><p>"+introduction+"</p>",
        "<p>Full-image q/PA use the current production annular extractor; known extraction instability/crossings remain visible. PA is axial; q ≥ 0.95 is flagged. Geometry outside fit support should be interpreted cautiously.</p>",
        "<pre>" + html.escape(json.dumps(summary, indent=2)) + "</pre>"]
    for r in reports:
        blocks.append("<h2>" + html.escape(r["case_id"]) + "</h2>")
        if r.get("errors"): blocks.append("<pre>" + html.escape(json.dumps(r["errors"], indent=2)) + "</pre>")
        if (output_dir / r["case_id"] / "basis_sweep.png").exists():
            blocks.append(f'<img src="{r["case_id"]}/basis_sweep.png">')
        if (output_dir / r["case_id"] / "comparison.png").exists(): blocks.append(f'<img src="{r["case_id"]}/comparison.png">')
    (output_dir / "index.html").write_text("\n".join(blocks))
    return summary
