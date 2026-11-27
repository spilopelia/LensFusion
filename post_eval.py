#!/usr/bin/env python3
"""Aggregate post-evaluation for saved inference bundles.

Current responsibilities:
- discover direct or nested chunk bundles under ``--root``;
- validate bundle schema, scientific-config compatibility, unique global sample
  identity, and ``chunk_plan.json`` coverage when present;
- prefer the persisted canonical endpoint views/rendered ``samples.y`` saved by
  ``posterior_sample_multi.py`` instead of reconstructing final ownership;
- retain schema-v2 compatibility with bounded-memory forward fallbacks;
- run the historical mock GT/source validity, chi2, ER/HLR and curve diagnostics;
- add GT-vs-reconstruction angular/dimensionless lens-mass diagnostics matching
  the maintained observation-production EPL/radial definitions, without
  observation ER-mode grouping or cosmological/physical-unit reporting.

Complete coverage is the default. Opt-in available coverage evaluates a frozen
snapshot of fully published chunks while other chunks continue inference.
"""

import argparse
import yaml
import csv
import json
import logging
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from forward_operator import get_operator
from eval import get_eval_fn, Evaluator
from utils.plot_metrics_traj import evaluate_runs_select_and_summarize
from utils.utils import _ensure_5d_runs, apply_eval_mask, plot_chi2_ranked_grid
from utils.helpers import _forward_with_explicit_amplitudes, _scale_lightlike_for_display
from utils.inference_bundle import (
    discover_inference_bundles,
)
from utils.mock_lens_scalar_evaluation import evaluate_mock_lens_scalars
from utils.mock_evaluation_report import (
    attach_selected_evaluator_psnr,
    build_recovery_structure_metrics,
    compute_mock_evaluation_metrics,
    save_mock_evaluation_report,
)
from utils.mock_post_eval_qc import generate_mock_qc_galleries, generate_publication_mock_qc, publication_qc_config
from utils.postprocess_guard import run_nonfatal_postprocess
from utils.post_eval_figure_io import save_analytic_figure, evaluation_figure_context
from utils.post_eval_snapshot import (
    load_post_eval_snapshot, resolve_evaluation_output, evaluation_output_lock, coverage_label,
)
from utils.post_eval_artifacts import PostEvalArtifactTracker
from utils.post_eval_memory import log_post_eval_memory
from utils.post_eval_batched_metrics import report_in_sample_chunks
from utils.post_eval_array_store import PostEvalArrayStore
from utils.post_eval_legacy_migration import discover_pre_manifest_generation
from utils.post_eval_transition_migrations import discover_manifest_transition_radial_gap
from utils.mock_measurement_selection import (
    resolve_mock_measurement_selection_config,
    summarize_mock_measurement_selection,
)

logging.getLogger("matplotlib").setLevel(logging.ERROR)

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


# ----------------------------
# Bundle discovery / labels
# ----------------------------
def _discover_bundles(root, pattern):
    """Compatibility wrapper around the canonical bundle discovery helper."""
    return list(discover_inference_bundles(Path(root), pattern))


def _infer_mode_from_bundle(bundle: dict) -> str:
    """Infer source-only / lens-only / joint mode from saved bundle.

    Prefer explicit metadata when present. Canonical names are joint,
    source_only, and lens_only.
    """
    meta = bundle.get("meta", {}) or {}
    raw = meta.get("inference_mode", meta.get("mode", ""))
    m = str(raw).strip().lower()
    if m in ("source_only", "lens_only"):
        return m
    if m in ("joint", "multi", "both"):
        return "joint"

    samples = bundle.get("samples", {}) or {}
    has_src = samples.get("source", None) is not None
    has_conv = samples.get("convergence", None) is not None
    if has_src and has_conv:
        return "joint"
    if has_src and (not has_conv):
        return "source_only"
    if (not has_src) and has_conv:
        return "lens_only"
    raise ValueError("Bundle has neither source nor convergence samples (cannot infer mode).")

def _infer_algo_label_from_bundles(bundles):
    """
    bundles: list of (start_idx, path, bundle_dict)
    Returns one of: "DPS" / "PnPDM" / "DAPS" / "Joint"
    """
    raw = []
    for _, bp, b in bundles:
        meta = b.get("meta", {}) or {}
        sl = meta.get("sampling_mode", None)
        if sl is None:
            raise ValueError(f"Bundle {bp} missing meta['sampling_mode'].")
        raw.append(str(sl).strip())

    def _map_one(s):
        u = s.strip().upper()
        if u == "DPS":
            return "DPS"
        if u == "PNPDM":
            return "PnPDM"
        if u == "DAPS":
            return "DAPS"
        if u in ("BOTH", "JOINT", "MULTI", "BOTH_MODE"):
            return "Joint"
        raise ValueError(f"Unknown sampling_mode value: {s}")

    mapped = [_map_one(s) for s in raw]
    uniq = sorted(set(mapped))
    if len(uniq) != 1:
        raise ValueError(f"Mixed sampling_mode across bundles: {uniq}")
    return uniq[0]


# ----------------------------
# Forward y_recon
# ----------------------------
def _compute_full_y_samples(
    operator,
    src_runs,
    conv_runs,
    device,
    chunk=256,
    light_runs=None,
    amp_a_runs=None,
    amp_b_runs=None,
    quasar_theta_ij=None,
    quasar_peak_values=None,
    pbar_desc="forward y_recon",
):
    """
    src_runs:  [R,B,C,H,W]
    conv_runs: [R,B,C,H,W]
    returns:   [R,B,C,H,W]
    """
    R = int(src_runs.shape[0])
    B = int(src_runs.shape[1])
    chunk = int(chunk)
    total_pairs = int(R * B)

    def _mk_pbar():
        if tqdm is None:
            return None
        return tqdm(total=total_pairs, desc=pbar_desc, unit="pair", dynamic_ncols=True)

    pbar = _mk_pbar()
    done_pairs = 0

    if quasar_theta_ij is None or quasar_peak_values is None:
        # Historical fallback path only. Keep the flattened endpoint arrays on
        # CPU and transfer one forward chunk at a time so --chunk is a genuine
        # GPU-memory bound even for large bundle collections.
        src_flat = src_runs.reshape(R * B, *src_runs.shape[2:]).to("cpu")
        conv_flat = conv_runs.reshape(R * B, *conv_runs.shape[2:]).to("cpu")
        light_flat = None if light_runs is None else light_runs.reshape(R * B, *light_runs.shape[2:]).to("cpu")
        amp_a_flat = None if amp_a_runs is None else amp_a_runs.reshape(R * B, *amp_a_runs.shape[2:]).to("cpu")
        amp_b_flat = None if amp_b_runs is None else amp_b_runs.reshape(R * B, *amp_b_runs.shape[2:]).to("cpu")

        y_out = []
        for s in range(0, R * B, chunk):
            e = min(s + chunk, R * B)
            with torch.no_grad():
                y_b = _forward_with_explicit_amplitudes(
                    operator,
                    src_flat[s:e].to(device),
                    conv_flat[s:e].to(device),
                    None if light_flat is None else light_flat[s:e].to(device),
                    None if amp_a_flat is None else amp_a_flat[s:e].to(device),
                    None if amp_b_flat is None else amp_b_flat[s:e].to(device),
                )
            y_out.append(y_b.detach().cpu())

            step = int(min(chunk, (R * B - s)))
            done_pairs += step
            if pbar is not None:
                pbar.update(step)
            elif done_pairs % max(1, total_pairs // 20) == 0:
                print(f"[{pbar_desc}] {done_pairs}/{total_pairs} pairs", flush=True)

        if pbar is not None:
            pbar.close()

        y_flat = torch.cat(y_out, dim=0)
        return y_flat.view(R, B, *y_flat.shape[1:])

    # per-sample operator state
    quasar_theta_ij = torch.as_tensor(quasar_theta_ij)
    quasar_peak_values = torch.as_tensor(quasar_peak_values)

    y_runs_per_b = []
    for b in range(B):
        operator.quasar_theta_ij = quasar_theta_ij[b : b + 1].to(device)
        operator.quasar_peak_values = quasar_peak_values[b : b + 1].to(device)

        src_rb = src_runs[:, b].to("cpu")  # [R,C,H,W]
        conv_rb = conv_runs[:, b].to("cpu")  # [R,C,H,W]
        light_rb = None if light_runs is None else light_runs[:, b].to("cpu")
        amp_a_rb = None if amp_a_runs is None else amp_a_runs[:, b].to("cpu")
        amp_b_rb = None if amp_b_runs is None else amp_b_runs[:, b].to("cpu")

        y_out = []
        for s in range(0, R, chunk):
            e = min(s + chunk, R)
            with torch.no_grad():
                y_b = _forward_with_explicit_amplitudes(
                    operator,
                    src_rb[s:e].to(device),
                    conv_rb[s:e].to(device),
                    None if light_rb is None else light_rb[s:e].to(device),
                    None if amp_a_rb is None else amp_a_rb[s:e].to(device),
                    None if amp_b_rb is None else amp_b_rb[s:e].to(device),
                )
            y_out.append(y_b.detach().cpu())

            step = int(min(chunk, (R - s)))
            done_pairs += step
            if pbar is not None:
                pbar.update(step)
            elif done_pairs % max(1, total_pairs // 20) == 0:
                print(f"[{pbar_desc}] {done_pairs}/{total_pairs} pairs", flush=True)

        y_runs_per_b.append(torch.cat(y_out, dim=0))  # [R,C,H,W]

    operator.quasar_theta_ij = None
    operator.quasar_peak_values = None

    if pbar is not None:
        pbar.close()

    return torch.stack(y_runs_per_b, dim=1)  # [R,B,C,H,W]


def _stack_sigma(sigmas):
    """
    sigmas: list of sigma from bundles (float or torch tensor)
    Returns (sigma_merged, sigma_per_sample_bool)
    """
    if not sigmas:
        return None, False

    s0 = sigmas[0]
    if s0 is None:
        return None, False

    if torch.is_tensor(s0):
        # If sigma looks per-sample (leading dim B), concatenate along B
        if s0.numel() > 1 and s0.dim() >= 3:
            try:
                return torch.cat(sigmas, dim=0), True
            except Exception:
                return s0, False
        return s0, False

    return float(s0), False


def _maybe_add_sample_ids(kwargs, abs_sample_ids):
    try:
        import inspect

        sig = inspect.signature(evaluate_runs_select_and_summarize)
        if "sample_ids" in sig.parameters:
            kwargs["sample_ids"] = list(abs_sample_ids)
    except Exception:
        pass
    return kwargs


def _post_eval_output_dirs(out_root):
    """Create and return the maintained aggregate post-evaluation layout."""
    out_root = Path(out_root)
    paths = {
        "report": out_root / "report",
        "supplementary": out_root / "supplementary",
        "structure": out_root / "supplementary" / "structure",
        "mass_calibration": out_root / "supplementary" / "structure" / "mass_calibration",
        "source_quality": out_root / "supplementary" / "source_quality",
        "fidelity": out_root / "supplementary" / "fidelity",
        "difficulty": out_root / "supplementary" / "difficulty",
        "source_degeneracy": out_root / "supplementary" / "source_degeneracy",
        "qc": out_root / "supplementary" / "qc",
        "ranked": out_root / "supplementary" / "qc" / "ranked",
        "diagnostics": out_root / "diagnostics",
        "evaluator": out_root / "diagnostics" / "evaluator",
        "diagnostics_mass": out_root / "diagnostics" / "mass",
        "legacy": out_root / "diagnostics" / "legacy",
        "provenance": out_root / "provenance",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _write_index_map(out_root, abs_ids_sorted, prov_bundle_paths, prov_bundle_tags, prov_start_idx, prov_num_images):
    out_root = Path(out_root)
    map_path = out_root / "index_map.csv"
    with open(map_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["local_idx", "abs_idx", "bundle_tag", "bundle_path", "bundle_start_idx", "bundle_num_images"])
        for i in range(len(abs_ids_sorted)):
            w.writerow(
                [
                    int(i),
                    int(abs_ids_sorted[i]),
                    str(prov_bundle_tags[i]),
                    str(prov_bundle_paths[i]),
                    int(prov_start_idx[i]),
                    int(prov_num_images[i]),
                ]
            )
    return map_path


def _strip_to_bhw_torch(x):
    """
    Accepts torch tensors shaped:
      - [R,B,1,H,W] -> [R,B,H,W]
      - [R,B,H,W]   -> [R,B,H,W]
      - [B,1,H,W]   -> [B,H,W]
      - [B,H,W]     -> [B,H,W]
    """
    if x is None:
        return None
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)

    if x.dim() == 5:
        if x.shape[2] != 1:
            raise ValueError(f"Expected channel=1 at dim=2 for 5D tensor, got {tuple(x.shape)}")
        return x[:, :, 0]
    if x.dim() == 4:
        if x.shape[1] != 1:
            raise ValueError(f"Expected channel=1 at dim=1 for 4D tensor, got {tuple(x.shape)}")
        return x[:, 0]
    if x.dim() == 3:
        return x
    raise ValueError(f"Unsupported tensor dim={x.dim()} shape={tuple(x.shape)}")


def _resolve_post_eval_root(root) -> Path:
    """Return one canonical absolute result root for aggregate post-evaluation."""
    return Path(root).expanduser().resolve()


# ----------------------------
# Main evaluation
# ----------------------------
def _load_daps_endpoint_views(bundle_path, bundle, operator, device, *, endpoint_cache=None):
    """Read existing per-run stage handoffs without touching canonical bundles."""
    from forward_operator.latent_mappings import build_inv_latent_transforms_from_operator_config
    from utils.helpers import _forward_measurement_components_with_explicit_amplitudes
    from utils.inference_endpoint import render_endpoint_runs
    from utils.daps_handoff import SCHEMA_VERSION

    result_root = bundle_path.parent.parent if bundle_path.parent.name == "bundle" else bundle_path.parent
    handoff_root = result_root / "stage_handoffs" / "daps"
    manifest_path = handoff_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("stage") != "daps":
        raise ValueError(f"Incompatible DAPS handoff manifest: {manifest_path}")
    run_ids = [int(r) for r in torch.as_tensor(bundle["identity"]["run_ids"]).tolist()]
    config = bundle["config"]
    task = config.get("task", {})
    if (task.get("external_source_light") or {}).get("enabled", False) or (task.get("external_lens_light") or {}).get("enabled", False):
        raise ValueError("DAPS endpoint forward modelling with external likelihood ownership is not supported")
    prepared_root = (config.get("mock_precomputed_inputs") or {}).get("root")
    prepared_identity = None
    if prepared_root:
        # The prepared campaign assigns a distinct PSF and foreground centre to
        # each physical sample. Reuse those saved inputs, not a fresh operator PSF.
        from utils.mock_prepared_inputs import load_prepared_mock_chunk
        prepared, _, _, curation_rows, prepared_path = load_prepared_mock_chunk(
            Path(prepared_root).expanduser(),
            start_idx=int(torch.as_tensor(bundle["identity"]["sample_ids"])[0]),
            count=int(bundle["meta"]["num_images"]),
        )
        operator.psf = torch.as_tensor(prepared["psf"], device=device)[:, None].contiguous()
        operator._psf_is_custom = True
        operator.set_lens_light_mge_sample_curation(curation_rows)
        operator.restore_observation_center_state(prepared["observation_center"])
        prepared_identity = dict(psf=operator.psf, observation_center=prepared["observation_center"],
                                 curation=curation_rows)
    elif config["task"]["operator"].get("psf_cutout_size") is not None:
        raise ValueError(
            "Retrospective DAPS image evaluation requires the original prepared mock "
            "PSF inputs; no mock_precomputed_inputs.root was saved"
        )
    to_src, to_conv, to_light = build_inv_latent_transforms_from_operator_config(
        bundle["config"]["task"]["operator"]
    )
    source, convergence, lens_light, amp_a, amp_b = [], [], [], [], []
    fingerprints = []
    import hashlib
    fingerprints.append(dict(path=str(manifest_path.resolve()),
                             sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()))
    for run in run_ids:
        path = handoff_root / f"run{run:04d}.pth"
        with path.open("rb") as handle:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
            handle.seek(0)
            payload = torch.load(handle, map_location="cpu", weights_only=False)
        if (payload.get("schema_version") != SCHEMA_VERSION
                or int(payload.get("state_contract_version", 1)) != 1
                or int(payload.get("run_id", -1)) != run):
            raise ValueError(f"Incompatible DAPS handoff: {path}")
        state, amplitudes = payload["state"], payload["amplitudes"]
        source.append(to_src(state["source"]))
        convergence.append(to_conv(state["convergence"]))
        lens_light.append(to_light(state.get("lens_light")))
        amp_a.append(amplitudes.get("source"))
        amp_b.append(amplitudes.get("lens_light"))
        fingerprints.append(dict(path=str(path.resolve()), sha256=digest.hexdigest()))

    src = torch.stack(source)
    conv = torch.stack(convergence)
    light = None if all(v is None for v in lens_light) else torch.stack(lens_light)
    a = None if all(v is None for v in amp_a) else torch.stack(amp_a)
    b = None if all(v is None for v in amp_b) else torch.stack(amp_b)
    if tuple(src.shape[:2]) != (len(run_ids), int(bundle["meta"]["num_images"])):
        raise ValueError(f"DAPS handoff batch size differs from {bundle_path}")

    # The forward operator and amplitude conventions are shared with inference.
    # Process one run at a time to preserve sample-owned PSF and reference axes.
    def render():
        with torch.no_grad():
            return render_endpoint_runs(
                src, conv, light, a, b,
                forward_components=lambda source, mass, foreground, aa, bb:
                    _forward_measurement_components_with_explicit_amplitudes(
                        operator, source.to(device), mass.to(device),
                        None if foreground is None else foreground.to(device),
                        None if aa is None else aa.to(device),
                        None if bb is None else bb.to(device),
                    ),
            )
    # Cache only the maintained prepared, ordinary CPU forward path. Historical
    # unprepared, source-plane and non-CPU modes retain the original rendering.
    from forward_operator import StrongLensingOperator_Multi
    if prepared_identity is not None:
        from utils.post_eval_numeric_reuse import _arrays
        from utils.numerical_cache import _identity
        from utils.mass_fit_cache import _bytes
        prepared_digest = hashlib.sha256(_bytes(_identity(_arrays(prepared_identity)))).hexdigest()
        fingerprints.append(dict(path=str(prepared_path) if prepared_path is not None else None,
                                 sha256=prepared_digest, kind="restored_prepared_forward_state"))
    if (endpoint_cache is not None and prepared_identity is not None
            and torch.device(device).type == "cpu"
            and type(operator) is StrongLensingOperator_Multi
            and not operator.source_planes_enabled
            and not operator.source_likelihood_uses_external
            and not operator.lens_light_likelihood_uses_external
            and bundle["samples"].get("y") is not None):
        # Validate the same per-run physical shape contract even on a hit.
        for run in range(len(run_ids)):
            foreground = None if light is None else light[run]
            operator._validate_semantic_shapes(src[run], conv[run], foreground)
            operator.validate_tensor_geometry(source=src[run], convergence=conv[run], lens_light=foreground)
        expected = tuple(bundle["samples"]["y"].shape)
        if expected[:2] != tuple(src.shape[:2]):
            raise ValueError("DAPS and final measurement run/sample axes disagree")
        from utils.numerical_cache import numerical_function_policy
        components = endpoint_cache.get_or_compute(
            inputs=dict(render_policy=numerical_function_policy(_load_daps_endpoint_views),
                        operator_config=config["task"]["operator"],
                        prepared=prepared_identity, handoffs=[v["sha256"] for v in fingerprints],
                        sample_ids=bundle["identity"]["sample_ids"], run_ids=run_ids,
                        source=src, convergence=conv, lens_light=light, amp_a=a, amp_b=b,
                        window=operator.window, physical_buffers=dict(operator.phys.state_dict())),
            expected_shape=(expected[0]*expected[1], *expected[2:]), compute=render)
    else:
        components = render()
    shape = src.shape[:2]
    # Only retain the DAPS endpoint views consumed by the shared evaluator.
    # Copying the final samples dict keeps original endpoint tensors alive and
    # can double peak RAM for a complete 5,000-system campaign.
    samples = dict(
        source=src, convergence=conv,
        source_amp_scaled=_scale_lightlike_for_display(src, a),
        y=components["total"].view(*shape, *components["total"].shape[1:]).cpu(),
        y_source_only=components["source"].view(*shape, *components["source"].shape[1:]).cpu(),
    )
    if light is not None:
        samples["lens_light"] = light
        samples["lens_light_amp_scaled"] = _scale_lightlike_for_display(light, b)
    modified = dict(bundle, samples=samples, amplitudes={
        "amp_a": a, "amp_b": b,
    })
    return modified, fingerprints


def _remove_post_eval_array_workspace(directory):
    """Best-effort disposal of scratch data, never of scientific artifacts."""
    try:
        shutil.rmtree(directory)
    except OSError as exc:
        print(f"[post_eval scratch warning] cannot remove {directory}: {exc}",
              file=sys.stderr, flush=True)


@contextmanager
def _post_eval_array_workspace(out_root):
    """One disposable work directory per evaluation under its existing output lock.

    The evaluator must finish using all file-backed tensors before leaving this
    scope. Neither the workspace nor its mapped tensors may be returned.
    """
    parent = out_root.parent
    prefix = f".{out_root.name}.post_eval_array_work"
    # The lock excludes concurrent writers for this output. Old scratch from
    # interrupted runs is never reused as a numerical cache.
    for stale in (parent / prefix, *parent.glob(prefix + ".*")):
        if stale.is_dir() and not stale.is_symlink():
            _remove_post_eval_array_workspace(stale)

    directory = Path(tempfile.mkdtemp(prefix=prefix + ".", dir=parent))
    try:
        yield directory
    finally:
        _remove_post_eval_array_workspace(directory)


def post_eval_global(
    root,
    pattern,
    device,
    n_panel,
    measurement_mode,
    chunk,
    sample_indices_txt,
    rank_jitter,
    global_filter_mode,
    hlr_filter_mode,
    discard_gt_hlr_below_arcsec,
    pa_max_gt_axis_ratio: float = 0.85,
    coverage="complete",
    output_root=None,
    mass_window_comparison=None,
    publication_qc=None,
    publication_qc_only=False,
    stage="final",
):
    if stage not in ("final", "daps"):
        raise ValueError(f"Unsupported post-evaluation stage: {stage}")
    publication_qc = publication_qc_config(publication_qc)
    root = _resolve_post_eval_root(root)
    options = dict(n_panel=n_panel, measurement_mode=measurement_mode, chunk=chunk,
        sample_indices_txt=None if sample_indices_txt is None else str(Path(sample_indices_txt).resolve()),
        rank_jitter=rank_jitter, global_filter_mode=global_filter_mode, hlr_filter_mode=hlr_filter_mode,
        discard_gt_hlr_below_arcsec=discard_gt_hlr_below_arcsec, pa_max_gt_axis_ratio=pa_max_gt_axis_ratio)
    if stage == "daps":
        options["stage"] = "daps"
    from utils.effective_epl import MASS_SCALAR_VERSION
    options["recovery_policy_version"] = "er10_hlr_fractional10_fragmentation10_v1"
    from utils.mock_radial_mass import RADIAL_PROFILE_VERSION
    options["radial_profile_version"] = RADIAL_PROFILE_VERSION
    from utils.radial_mass_reporting import RADIAL_REPORT_VERSION
    options["radial_report_version"] = RADIAL_REPORT_VERSION
    from utils.mass_fit_cache import MASS_FIT_CACHE_VERSION, EPL_NUMERICAL_VERSION
    options["mass_fit_cache_version"] = MASS_FIT_CACHE_VERSION
    options["epl_numerical_version"] = EPL_NUMERICAL_VERSION
    options["mass_scalar_version"] = MASS_SCALAR_VERSION
    options["mass_window_comparison"] = mass_window_comparison
    options["publication_qc"] = publication_qc
    selection_bytes = None
    if sample_indices_txt is not None:
        import hashlib
        selection_bytes = Path(sample_indices_txt).read_bytes()
        options["sample_indices_sha256"] = hashlib.sha256(selection_bytes).hexdigest()
    from time import perf_counter
    snapshot_started = perf_counter()
    if stage == "daps":
        from utils.post_eval_numeric_reuse import DapsEndpointCache
        endpoint_cache = DapsEndpointCache(root/"evaluation"/"post_eval_cache"/"daps_endpoint")
        # Build the operator lazily from the first original bundle.  Loading and
        # replacing each bundle in one pass avoids simultaneously holding full
        # canonical and DAPS endpoint collections in RAM.
        operator = None
        def materialize_daps(path, bundle):
            nonlocal operator
            if operator is None:
                operator_cfg = dict(bundle["config"]["task"]["operator"], device=str(device))
                operator = get_operator(**operator_cfg)
            return _load_daps_endpoint_views(path, bundle, operator, device, endpoint_cache=endpoint_cache)
    else:
        materialize_daps = None
    loaded, collection_info, snapshot = load_post_eval_snapshot(
        root, coverage=coverage, pattern=pattern, options=options,
        bundle_transform=materialize_daps,
    )
    log_post_eval_memory("bundle snapshot loaded")
    phase = "bundle snapshot load/DAPS materialization" if stage == "daps" else "bundle snapshot load/validation"
    print(f"[post_eval timing] {phase}: {perf_counter()-snapshot_started:.3f}s", flush=True)
    if stage == "daps":
        print("[post_eval DAPS endpoint cache] " + json.dumps(endpoint_cache.summary()), flush=True)
    out_root = resolve_evaluation_output(root, output_root, snapshot)
    if stage == "daps":
        if output_root is None:
            out_root = (root / "post_eval" / "daps" /
                        ("" if coverage == "complete" else f"partial/{snapshot['snapshot_id'][:20]}"))
        elif out_root == root:
            raise ValueError("DAPS post-evaluation cannot write into the final evaluation root")
    # Explicit destinations must never alias the other endpoint's owned tree.
    daps_owned = root / "post_eval" / "daps"
    if stage == "final" and (out_root == daps_owned or daps_owned in out_root.parents):
        raise ValueError("Final post-evaluation cannot overwrite a DAPS-stage report")
    if stage == "daps" and root in out_root.parents and daps_owned != out_root and daps_owned not in out_root.parents:
        raise ValueError("DAPS post-evaluation within the inference root must live under post_eval/daps/")
    if publication_qc_only:
        if output_root is None:
            raise ValueError("--publication-qc-only requires --output-root pointing at an existing report")
        previous = json.loads((out_root/'provenance/evaluation_snapshot.json').read_text())
        for key in ('bundles', 'coverage_policy', 'chunk_plan_sha256'):
            if previous.get(key) != snapshot.get(key):
                raise ValueError(f"Saved QC input provenance differs: {key}")
        for key in ('global_filter_mode', 'hlr_filter_mode', 'discard_gt_hlr_below_arcsec', 'recovery_policy_version'):
            if previous['evaluation_options'].get(key) != options.get(key):
                raise ValueError(f"Saved QC scientific policy differs: {key}")
        snapshot = previous  # Keep the existing scalar report identity during a scoped refresh.
    label = coverage_label(snapshot)
    if label:
        print(label, flush=True)
    with evaluation_output_lock(out_root, snapshot), evaluation_figure_context(label):
        with _post_eval_array_workspace(out_root) as staging_dir:
            if selection_bytes is not None:
                sample_indices_txt = out_root / "provenance" / "ranked_selection.txt"
                sample_indices_txt.write_bytes(selection_bytes)
            return _evaluate_loaded_snapshot(root=root, out_root=out_root, loaded=loaded,
                collection_info=collection_info, snapshot=snapshot, device=device, n_panel=n_panel,
                measurement_mode=measurement_mode, chunk=chunk, sample_indices_txt=sample_indices_txt,
                rank_jitter=rank_jitter, global_filter_mode=global_filter_mode, hlr_filter_mode=hlr_filter_mode,
                discard_gt_hlr_below_arcsec=discard_gt_hlr_below_arcsec, pa_max_gt_axis_ratio=pa_max_gt_axis_ratio,
                mass_window_comparison=mass_window_comparison, publication_qc=publication_qc,
                publication_qc_only=publication_qc_only, temporary_array_dir=staging_dir)


def _evaluate_loaded_snapshot(*, root, out_root, loaded, collection_info, snapshot, device,
        n_panel, measurement_mode, chunk, sample_indices_txt, rank_jitter, global_filter_mode,
        hlr_filter_mode, discard_gt_hlr_below_arcsec, pa_max_gt_axis_ratio, mass_window_comparison,
        publication_qc, publication_qc_only, temporary_array_dir):

    from time import perf_counter
    phase_started = perf_counter()
    phase_times = {}

    def finish_phase(name):
        nonlocal phase_started
        now = perf_counter()
        phase_times[name] = now - phase_started
        phase_started = now
        print(f"[post_eval timing] {name}: {phase_times[name]:.3f}s", flush=True)

    # Keep the historical tuple layout used below, but sort using explicit
    # global sample identity instead of assuming start_idx is the only identity.
    bundles = []
    for bp, bundle in loaded:
        sample_ids = torch.as_tensor(bundle["identity"]["sample_ids"], dtype=torch.int64)
        sort_key = int(sample_ids.min().item())
        bundles.append((sort_key, bp, bundle))
    bundles.sort(key=lambda t: int(t[0]))

    cfg0 = bundles[0][2]["config"]
    if (cfg0.get("task", {}).get("lens_light_reference") or {}).get("enabled", False):
        missing = [str(path) for _, path, value in bundles if value.get("mass_references") is None]
        if missing:
            raise ValueError("Persisted mass references are required for this fitted full-reference campaign; "
                "original saved prepared/fitted products could not supply the references: " + ", ".join(missing))
    import copy
    mass_config = copy.deepcopy(cfg0)
    if mass_window_comparison is not None:
        mass_config.setdefault("production", {}).setdefault("epl", {})["window_comparison"] = mass_window_comparison
    from utils.lens_mass_scalars import mass_window_config as parse_mass_windows
    parse_mass_windows(mass_config.get("production", {}).get("epl", {}))
    selection_cfg = resolve_mock_measurement_selection_config(
        cfg0.get("mock_measurement_selection", None)
    )
    selection_keys = (
        "measurement_selection_gt_er_arcsec",
        "measurement_selection_component_count",
        "measurement_selection_source_attempt_count",
        "measurement_selection_lens_replacement_count",
    )
    first_gt = bundles[0][2].get("gt", {}) or {}
    # Connected-arc acceptance requires the persisted morphology values, not
    # just the disconnected-component count. Carry every available field into
    # the aggregate validator; never synthesize missing provenance.
    arc_selection_keys = tuple(
        "measurement_selection_" + name
        for name in (
            "arc_angular_coverage_deg",
            "arc_annular_flux_fraction",
            "arc_dominant_flux_fraction",
            "arc_radial_scatter_fraction",
        )
    )
    selection_keys_with_morphology = selection_keys + tuple(
        key for key in arc_selection_keys if key in first_gt
    )
    first_selection_presence = [key in first_gt for key in selection_keys]
    if any(first_selection_presence) and not all(first_selection_presence):
        raise ValueError(
            "First bundle has an incomplete mock measurement-selection provenance contract."
        )
    selection_applied = all(first_selection_presence)
    if selection_applied and not selection_cfg.enabled:
        raise ValueError(
            "Bundle contains mock measurement-selection provenance but its persisted config has enabled=false."
        )
    selection_gt_lists = {key: [] for key in selection_keys_with_morphology}
    operator_config = dict(cfg0["task"]["operator"], device=str(device))
    operator = get_operator(**operator_config)
    if hasattr(operator, "device"):
        operator.device = device

    eval_fn_list = [get_eval_fn(name) for name in cfg0.get("eval_fn_list", [])]
    bands = ((cfg0.get("task", {}) or {}).get("operator", {}) or {}).get("bands", ["i"])
    evaluator = Evaluator(eval_fn_list, bands=bands)

    mode = _infer_mode_from_bundle(bundles[0][2])
    algo_label = _infer_algo_label_from_bundles(bundles)
    if mode == "multi":
        mode = "joint"
    if mode not in ("joint", "source_only", "lens_only"):
        raise ValueError(f"Unsupported mode inferred: {mode}")

    # Accumulate canonical raw states and persisted physical evaluation views.
    gt_source_list, gt_conv_list, gt_lens_light_list = [], [], []
    gt_y_list, y_n_list, sigma_list = [], [], []
    gt_y_source_only_list, synthetic_arc_mask_list = [], []
    src_samples_list, conv_samples_list, light_samples_list = [], [], []
    src_eval_list, light_eval_list, saved_y_list, saved_y_source_only_list = [], [], [], []
    amp_a_list, amp_b_list = [], []
    eval_mask_list = []
    has_eval_mask = False
    all_src_eval_present = True
    all_light_eval_present = True
    all_saved_y_present = True
    all_saved_y_source_only_present = True
    all_gt_y_source_only_present = True
    all_synthetic_arc_mask_present = True

    from utils.epl_reference import concatenate_mass_references
    mass_reference_parts = []
    abs_ids = []
    prov_paths, prov_tags, prov_start, prov_num = [], [], [], []

    qso_present = False
    qso_theta_list, qso_peak_list = [], []

    R_global = None

    for start_idx, bp, b in bundles:
        mode_b = _infer_mode_from_bundle(b)
        if mode_b == "multi":
            mode_b = "joint"
        if mode_b != mode:
            raise ValueError(f"Mixed modes across bundles: first={mode} but {bp} has mode={mode_b}")

        meta = b.get("meta", {})
        block_tag = meta.get("block_tag", bp.stem.replace("bundle_", ""))
        num_images = int(meta.get("num_images", 0))

        gt = b["gt"]
        samples = b["samples"]
        if selection_applied:
            missing_selection = [key for key in selection_keys_with_morphology if key not in gt]
            if missing_selection:
                raise ValueError(
                    f"Bundle {bp} was produced with mock_measurement_selection.enabled=true "
                    f"but is missing persisted selection provenance keys {missing_selection}."
                )
            if "y_source_only" not in gt:
                raise ValueError(
                    f"Bundle {bp} was produced with mock measurement selection but lacks gt.y_source_only."
                )
            for key in selection_keys_with_morphology:
                selection_gt_lists[key].append(torch.as_tensor(gt[key]).detach().cpu())

        src_samp = samples.get("source", None)
        conv_samp = samples.get("convergence", None)
        light_samp = samples.get("lens_light", None)
        src_eval_samp = samples.get("source_amp_scaled", None)
        light_eval_samp = samples.get("lens_light_amp_scaled", None)
        saved_y_samp = samples.get("y", None)
        saved_y_source_only_samp = samples.get("y_source_only", None)
        amps = b.get("amplitudes", {}) or {}
        amp_a_samp = amps.get("amp_a", None)
        amp_b_samp = amps.get("amp_b", None)

        if mode == "source_only":
            ref = src_samp
        elif mode == "lens_only":
            ref = conv_samp
        else:
            ref = src_samp if src_samp is not None else conv_samp

        if ref is None:
            raise ValueError(f"Bundle {bp} missing required samples for mode={mode}")

        R = int(ref.shape[0])
        if R_global is None:
            R_global = R
        if int(R) != int(R_global):
            raise ValueError(f"Inconsistent num_runs across bundles: {R} vs {R_global}")

        gt_y = gt["y"]
        y_n = gt["y_n"]
        sigma = gt.get("sigma", None)
        eval_mask = gt.get("eval_mask", None)

        B = int(gt_y.shape[0])
        if num_images <= 0:
            num_images = B

        cur_abs = torch.as_tensor(b["identity"]["sample_ids"], dtype=torch.int64).tolist()
        if len(cur_abs) != B:
            raise ValueError(f"Bundle {bp} identity/sample count mismatch: {len(cur_abs)} vs {B}")
        mass_reference_parts.append(b.get("mass_references"))
        abs_ids.extend(int(v) for v in cur_abs)
        prov_paths.extend([str(bp)] * B)
        prov_tags.extend([str(block_tag)] * B)
        prov_start.extend([int(meta.get("start_idx", start_idx))] * B)
        prov_num.extend([int(num_images)] * B)

        gt_y_list.append(gt_y)
        y_n_list.append(y_n)
        sigma_list.append(sigma)
        if gt.get("y_source_only", None) is not None:
            gt_y_source_only_list.append(gt["y_source_only"])
        else:
            all_gt_y_source_only_present = False
        if gt.get("synthetic_arc_mask", None) is not None:
            synthetic_arc_mask_list.append(gt["synthetic_arc_mask"])
        else:
            all_synthetic_arc_mask_present = False
        if eval_mask is not None:
            has_eval_mask = True
            eval_mask_list.append(eval_mask)
        else:
            eval_mask_list.append(torch.ones_like(gt_y[:, :1]))

        if "source" in gt:
            gt_source_list.append(gt["source"])
        if "convergence" in gt:
            gt_conv_list.append(gt["convergence"])
        if "lens_light" in gt:
            gt_lens_light_list.append(gt["lens_light"])

        if mode in ("joint", "source_only") and src_samp is not None:
            src_samples_list.append(src_samp)
        if mode in ("joint", "lens_only") and conv_samp is not None:
            conv_samples_list.append(conv_samp)
        if mode in ("joint", "lens_only") and light_samp is not None:
            light_samples_list.append(light_samp)
        if src_eval_samp is not None:
            src_eval_list.append(src_eval_samp)
        else:
            all_src_eval_present = False
            if str(meta.get("final_source_likelihood_source", "latent")) == "external":
                raise ValueError(
                    f"Bundle {bp} uses external final source ownership but lacks samples.source_amp_scaled"
                )
        if light_samp is not None:
            if light_eval_samp is not None:
                light_eval_list.append(light_eval_samp)
            else:
                all_light_eval_present = False
                if str(meta.get("final_lens_light_likelihood_source", "latent")) == "external":
                    raise ValueError(
                        f"Bundle {bp} uses external final lens-light ownership but lacks samples.lens_light_amp_scaled"
                    )
        if saved_y_samp is not None:
            saved_y_list.append(saved_y_samp)
        else:
            all_saved_y_present = False
        if saved_y_source_only_samp is not None:
            saved_y_source_only_list.append(saved_y_source_only_samp)
        else:
            all_saved_y_source_only_present = False
        if amp_a_samp is not None:
            amp_a_list.append(amp_a_samp)
        if amp_b_samp is not None:
            amp_b_list.append(amp_b_samp)

        if "quasar_theta_ij" in gt and "quasar_peak_values" in gt:
            qso_present = True
            qso_theta_list.append(gt["quasar_theta_ij"])
            qso_peak_list.append(gt["quasar_peak_values"])

    # Duplicate global sample identity is already validated by the bundle
    # collection helper; retain the local check as a direct sanity assertion.
    abs_ids_arr = np.asarray(abs_ids, dtype=np.int64)
    uniq, counts = np.unique(abs_ids_arr, return_counts=True)
    if np.any(counts > 1):
        dup = uniq[counts > 1][:10]
        raise ValueError(f"Duplicate abs indices detected (overlapping bundles). Examples: {list(map(int, dup))}")

    # Large mock campaigns use file-backed CPU tensors. The same downstream
    # scientific routines still receive torch.Tensor inputs, while memory no
    # longer needs to hold two full copies of every reconstructed map.
    store = PostEvalArrayStore(temporary_array_dir, enabled=len(abs_ids_arr) > 1000)
    log_post_eval_memory("before population tensor assembly")
    gt_y_all = store.concatenate("gt_y", gt_y_list, 0)
    y_n_all = store.concatenate("y_n", y_n_list, 0)
    gt_source_all = store.concatenate("gt_source", gt_source_list, 0) if gt_source_list else None
    gt_conv_all = store.concatenate("gt_conv", gt_conv_list, 0) if gt_conv_list else None
    gt_lens_light_all = store.concatenate("gt_light", gt_lens_light_list, 0) if gt_lens_light_list else None
    gt_y_source_only_all = (
        store.concatenate("gt_source_y", gt_y_source_only_list, 0)
        if all_gt_y_source_only_present and gt_y_source_only_list
        else None
    )
    synthetic_arc_mask_all = (
        store.concatenate("gt_arc_mask", synthetic_arc_mask_list, 0)
        if all_synthetic_arc_mask_present and synthetic_arc_mask_list
        else None
    )
    sigma_all, sigma_per_sample = _stack_sigma(sigma_list)

    src_samples_all = store.concatenate("source", src_samples_list, 1) if src_samples_list else None
    conv_samples_all = store.concatenate("convergence", conv_samples_list, 1) if conv_samples_list else None
    light_samples_all = store.concatenate("lens_light", light_samples_list, 1) if light_samples_list else None
    src_samples_eval = store.concatenate("source_physical", src_eval_list, 1) if all_src_eval_present and src_eval_list else None
    light_samples_eval = store.concatenate("lens_light_physical", light_eval_list, 1) if all_light_eval_present and light_eval_list else None
    full_y_samples_saved = store.concatenate("predicted_y", saved_y_list, 1) if all_saved_y_present and saved_y_list else None
    full_y_source_only_saved = (
        store.concatenate("predicted_source_only_y", saved_y_source_only_list, 1)
        if all_saved_y_source_only_present and saved_y_source_only_list
        else None
    )
    amp_a_all = store.concatenate("amp_a", amp_a_list, 1) if amp_a_list else None
    amp_b_all = store.concatenate("amp_b", amp_b_list, 1) if amp_b_list else None

    # Sort globally by explicit sample ID and apply consistently to every view.
    order = np.argsort(abs_ids_arr)
    order_t = torch.from_numpy(order.astype(np.int64))
    already_sorted = bool(np.array_equal(order, np.arange(len(order))))

    selection_gt_all = {}
    if selection_applied:
        for key in selection_keys_with_morphology:
            selection_gt_all[key] = torch.cat(selection_gt_lists[key], dim=0)
            if not already_sorted:
                selection_gt_all[key] = selection_gt_all[key].index_select(0, order_t)

    mass_references = concatenate_mass_references(mass_reference_parts, order)
    abs_ids_sorted = abs_ids_arr[order]
    prov_paths_sorted = np.asarray(prov_paths, dtype=object)[order]
    prov_tags_sorted = np.asarray(prov_tags, dtype=object)[order]
    prov_start_sorted = np.asarray(prov_start, dtype=np.int64)[order]
    prov_num_sorted = np.asarray(prov_num, dtype=np.int64)[order]

    if not already_sorted:
        gt_y_all = store.reordered("gt_y_all", gt_y_all, order, 0)
        y_n_all = store.reordered("y_n_all", y_n_all, order, 0)
        if gt_source_all is not None:
            gt_source_all = store.reordered("gt_source_all", gt_source_all, order, 0)
        if gt_conv_all is not None:
            gt_conv_all = store.reordered("gt_conv_all", gt_conv_all, order, 0)
        if gt_lens_light_all is not None:
            gt_lens_light_all = store.reordered("gt_lens_light_all", gt_lens_light_all, order, 0)
        if gt_y_source_only_all is not None:
            gt_y_source_only_all = store.reordered("gt_y_source_only_all", gt_y_source_only_all, order, 0)
        if synthetic_arc_mask_all is not None:
            synthetic_arc_mask_all = store.reordered("synthetic_arc_mask_all", synthetic_arc_mask_all, order, 0)
        if torch.is_tensor(sigma_all) and sigma_per_sample:
            sigma_all = store.reordered("sigma_all", sigma_all, order, 0)

        if src_samples_all is not None: src_samples_all = store.reordered("src_samples_all", src_samples_all, order, 1)
        if conv_samples_all is not None: conv_samples_all = store.reordered("conv_samples_all", conv_samples_all, order, 1)
        if light_samples_all is not None: light_samples_all = store.reordered("light_samples_all", light_samples_all, order, 1)
        if src_samples_eval is not None: src_samples_eval = store.reordered("src_samples_eval", src_samples_eval, order, 1)
        if light_samples_eval is not None: light_samples_eval = store.reordered("light_samples_eval", light_samples_eval, order, 1)
        if full_y_samples_saved is not None: full_y_samples_saved = store.reordered("full_y_samples_saved", full_y_samples_saved, order, 1)
        if full_y_source_only_saved is not None: full_y_source_only_saved = store.reordered("full_y_source_only_saved", full_y_source_only_saved, order, 1)
        if amp_a_all is not None: amp_a_all = store.reordered("amp_a_all", amp_a_all, order, 1)
        if amp_b_all is not None: amp_b_all = store.reordered("amp_b_all", amp_b_all, order, 1)

    quasar_theta_all = None
    quasar_peak_all = None
    if qso_present:
        quasar_theta_all = torch.cat(qso_theta_list, dim=0)
        quasar_peak_all = torch.cat(qso_peak_list, dim=0)
        if not already_sorted:
            quasar_theta_all = quasar_theta_all.index_select(0, order_t)
            quasar_peak_all = quasar_peak_all.index_select(0, order_t)

    eval_mask_all = None
    if has_eval_mask:
        eval_mask_all = torch.cat(eval_mask_list, dim=0)
        if not already_sorted:
            eval_mask_all = eval_mask_all.index_select(0, order_t)

    # Original bundle payloads and per-bundle tensor views are no longer needed.
    # Dropping these references before numerical work avoids retaining both
    # complete canonical/DAPS bundles and their aggregate tensor copies.
    bundles = [(key, path, None) for key, path, _ in bundles]
    loaded.clear()
    for old in (gt_y_list, y_n_list, gt_source_list, gt_conv_list, gt_lens_light_list,
                gt_y_source_only_list, synthetic_arc_mask_list, src_samples_list,
                conv_samples_list, light_samples_list, src_eval_list, light_eval_list,
                saved_y_list, saved_y_source_only_list, amp_a_list, amp_b_list,
                eval_mask_list, qso_theta_list, qso_peak_list):
        old.clear()
    del b, bundle, gt, samples, ref, src_samp, conv_samp, light_samp, first_gt
    del gt_y, y_n, sigma, eval_mask, src_eval_samp, light_eval_samp
    del saved_y_samp, saved_y_source_only_samp, amp_a_samp, amp_b_samp
    log_post_eval_memory("population arrays assembled; original bundles released")

    # Historical schema-v2 bundles may lack persisted amplitude-scaled endpoint
    # views. Fall back only for latent ownership; current schema-v3 always saves
    # the authoritative physical views.
    if src_samples_eval is None and src_samples_all is not None:
        src_samples_eval = _scale_lightlike_for_display(src_samples_all, amp_a_all)
    if light_samples_eval is None and light_samples_all is not None:
        light_samples_eval = _scale_lightlike_for_display(light_samples_all, amp_b_all)

    def render_publication_qc(metrics, raw, nvalid, tracker):
        return generate_publication_mock_qc(
            out_dir=out_root/'report/qc', metrics=metrics,
            selected_chi2_raw=raw, selected_nvalid=nvalid, config=publication_qc,
            provenance=dict(snapshot_id=snapshot['snapshot_id'], bundles=snapshot['bundles']),
            artifact_recorder=tracker.record_file,
            render_kwargs=dict(source=gt_source_all, convergence=gt_conv_all,
                gt_lens_light=gt_lens_light_all, y_gt=gt_y_all, y_n=y_n_all,
                gt_y_source_only=gt_y_source_only_all, full_src_samples=src_samples_eval,
                full_conv_samples=conv_samples_all, full_lens_light_samples=light_samples_eval,
                full_y_samples=(full_y_samples_saved if full_y_samples_saved is not None else full_y_samples), full_y_source_only_samples=full_y_source_only_saved,
                sigma=sigma_all, eval_mask=eval_mask_all, sampler_label="LensFusion",
                panel_mode="joint", fov_source_arcsec=float(operator.source_fov),
                fov_conv_arcsec=float(operator.kappa_fov), fov_light_arcsec=float(operator.lens_light_fov),
                fov_meas_arcsec=float(operator.image_fov)))

    if publication_qc_only:
        if mode != 'joint' or full_y_samples_saved is None:
            raise ValueError("Publication-only refresh requires joint canonical bundles with saved modelled images")
        with np.load(out_root/'diagnostics/mock_metrics.npz', allow_pickle=False) as stored:
            saved_metrics = {key: stored[key] for key in stored.files}
        if not np.array_equal(saved_metrics['sample_ids'], abs_ids_sorted):
            raise ValueError("Saved QC metrics and bundle sample identities differ")
        selected = np.asarray(saved_metrics['selected_run_idx'], dtype=int)
        if selected.shape != (len(abs_ids_sorted),) or np.any((selected < 0) | (selected >= full_y_samples_saved.shape[0])):
            raise ValueError("Invalid canonical selected runs in saved metrics")
        from utils.measurement_metrics import measurement_chi2_torch
        chosen = full_y_samples_saved[selected, np.arange(len(selected))]
        raw, nvalid, normalized = measurement_chi2_torch(chosen, y_n_all, sigma_all, eval_mask_all)
        if not np.allclose(normalized.cpu().numpy(), saved_metrics['chi2_norm_selected'], rtol=1e-5, equal_nan=True):
            raise ValueError("Saved selected image-fit statistic disagrees with canonical bundles")
        tracker = PostEvalArtifactTracker.start(out_root)
        # Preserve every other owned file, while allowing old publication pages to retire.
        for path in tracker.previous.artifacts:
            if not path.startswith('report/qc/'):
                tracker.preserve_previous_prefix(path)
        # Retain only the canonical image run per system for notebook jitter
        # refreshes. The full bundle arrays are already loaded here, so the
        # cache is produced once without another inference-bundle traversal.
        from utils.publication_qc_cache import save_canonical_cache
        cache_kwargs = dict(source=gt_source_all, convergence=gt_conv_all,
            gt_lens_light=gt_lens_light_all, y_gt=gt_y_all, y_n=y_n_all,
            gt_y_source_only=gt_y_source_only_all, full_src_samples=src_samples_eval,
            full_conv_samples=conv_samples_all, full_lens_light_samples=light_samples_eval,
            full_y_samples=full_y_samples_saved,
            full_y_source_only_samples=full_y_source_only_saved,
            sigma=sigma_all, eval_mask=eval_mask_all, sampler_label="LensFusion",
            panel_mode="joint", fov_source_arcsec=float(operator.source_fov),
            fov_conv_arcsec=float(operator.kappa_fov), fov_light_arcsec=float(operator.lens_light_fov),
            fov_meas_arcsec=float(operator.image_fov))
        save_canonical_cache(out_root, snapshot, saved_metrics,
            raw.cpu().numpy(), nvalid.cpu().numpy(), cache_kwargs)
        result = render_publication_qc(saved_metrics, raw.cpu().numpy(), nvalid.cpu().numpy(), tracker)
        tracker.commit()
        return dict(output_root=str(out_root), publication_qc=result)

    artifact_tracker = PostEvalArtifactTracker.start(
        out_root,
        legacy_discoverer=discover_pre_manifest_generation,
        ownership_overlay_discoverer=discover_manifest_transition_radial_gap,
    )
    # Interrupted-generation recovery can prune empty output directories.
    # Create the active layout only after recovery has finished.
    output_dirs = _post_eval_output_dirs(out_root)
    provenance_dir = output_dirs["provenance"]

    snapshot_path = provenance_dir / "evaluation_snapshot.json"
    artifact_tracker.record_file(snapshot_path)
    if sample_indices_txt is not None:
        artifact_tracker.record_file(Path(sample_indices_txt))
    label = coverage_label(snapshot)
    coverage_path = output_dirs["report"] / "evaluation_coverage.md"
    coverage_path.write_text(
        "# Evaluation coverage\n\n" + (label or "Complete evaluation of the selected bundle collection")
        + f"\n\nInput: {root}\n\nSnapshot: {snapshot['snapshot_id']}\n\n"
        + ("Rates use evaluated, eligible systems. Unpublished systems are not reconstruction failures. "
           "Completion order may bias this provisional subset.\n" if label else ""), encoding="utf-8")
    artifact_tracker.record_file(coverage_path)

    bundles_used_path = provenance_dir / "bundles_used.json"
    bundles_used_path.write_text(
        json.dumps([str(t[1]) for t in bundles], indent=2) + "\n",
        encoding="utf-8",
    )
    artifact_tracker.record_file(bundles_used_path)

    bundle_collection_summary_path = provenance_dir / "bundle_collection_summary.json"
    bundle_collection_summary_path.write_text(
        json.dumps(collection_info, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    artifact_tracker.record_file(bundle_collection_summary_path)

    if selection_applied:
        selection_summary = summarize_mock_measurement_selection(
            selection_gt_all,
            config=cfg0.get("mock_measurement_selection", None),
            sample_ids=abs_ids_sorted,
        )
        selection_summary_path = provenance_dir / "mock_measurement_selection_summary.json"
        selection_summary_path.write_text(
            json.dumps(selection_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        artifact_tracker.record_file(selection_summary_path)

    index_map_path = _write_index_map(
        provenance_dir,
        abs_ids_sorted,
        prov_paths_sorted,
        prov_tags_sorted,
        prov_start_sorted,
        prov_num_sorted,
    )
    artifact_tracker.record_file(index_map_path)

    # Build runs like single-run script
    light_runs = None
    if mode == "source_only":
        if src_samples_all is None:
            raise ValueError("source_only mode but no source samples were accumulated.")
        if gt_conv_all is None:
            raise ValueError("source_only mode requires gt['convergence'] to exist to forward-model y_recon.")
        src_runs = src_samples_all
        conv_runs = _ensure_5d_runs(gt_conv_all, runs=int(src_runs.shape[0]))
        if gt_lens_light_all is not None:
            light_runs = _ensure_5d_runs(gt_lens_light_all, runs=int(src_runs.shape[0]))
        gt_for_eval = {"source": gt_source_all}
        x_for_eval = {"source": src_samples_eval}
        panel_mode = "source"
    elif mode == "lens_only":
        if conv_samples_all is None:
            raise ValueError("lens_only mode but no convergence samples were accumulated.")
        if gt_source_all is None:
            raise ValueError("lens_only mode requires gt['source'] to exist to forward-model y_recon.")
        conv_runs = conv_samples_all
        src_runs = _ensure_5d_runs(gt_source_all, runs=int(conv_runs.shape[0]))
        light_runs = light_samples_all
        gt_for_eval = {"convergence": gt_conv_all}
        x_for_eval = {"convergence": conv_runs}
        if light_runs is not None and gt_lens_light_all is not None:
            gt_for_eval["lens_light"] = gt_lens_light_all
            x_for_eval["lens_light"] = light_samples_eval
        panel_mode = "lens" if light_runs is not None else "convergence"
    else:
        if src_samples_all is None or conv_samples_all is None:
            raise ValueError("joint mode requires both source and convergence samples.")
        src_runs = src_samples_all
        conv_runs = conv_samples_all
        light_runs = light_samples_all
        gt_for_eval = {"source": gt_source_all, "convergence": gt_conv_all}
        x_for_eval = {"source": src_samples_eval, "convergence": conv_runs}
        if light_runs is not None and gt_lens_light_all is not None:
            gt_for_eval["lens_light"] = gt_lens_light_all
            x_for_eval["lens_light"] = light_samples_eval
        panel_mode = "joint"

    if full_y_samples_saved is not None:
        # Schema-v3 bundle endpoint is authoritative: it already reflects final
        # source/lens-light ownership, amplitudes, PSF, and any other rendering
        # semantics resolved by posterior_sample_multi.py.
        full_y_samples = full_y_samples_saved
        print("[post_eval] using persisted samples.y; no endpoint forward rerender required", flush=True)
    else:
        # Backward-compatible fallback for historical schema-v2 bundles.
        full_y_samples = _compute_full_y_samples(
            operator=operator,
            src_runs=src_runs,
            conv_runs=conv_runs,
            light_runs=light_runs,
            amp_a_runs=amp_a_all,
            amp_b_runs=amp_b_all,
            device=device,
            chunk=int(chunk),
            quasar_theta_ij=quasar_theta_all,
            quasar_peak_values=quasar_peak_all,
            pbar_desc="forward y_recon (historical bundle fallback)",
        )

    measurement = gt_y_all if measurement_mode == "gt" else y_n_all

    from utils.numerical_cache import NumericalCache, cached_numeric_call
    from importlib.metadata import version, PackageNotFoundError
    from time import perf_counter
    finish_phase("population assembly and setup")
    evaluation_started = perf_counter()
    numerical_cache = NumericalCache(root/"evaluation"/"post_eval_cache"/"metrics",
        owners=("eval.py", "utils/image_metrics.py", "utils/lensing_quantities.py",
                "utils/measurement_metrics.py", "utils/source_morphology.py"))
    library_versions = {"torch": torch.__version__}
    for package in ("torchmetrics", "piq"):
        try:
            library_versions[package] = version(package)
        except PackageNotFoundError:
            library_versions[package] = None
    log_post_eval_memory("before bounded image metrics")
    results = report_in_sample_chunks(
        numerical_cache, evaluator,
        settings=dict(metrics=list(evaluator.eval_fn), bands=bands,
                      libraries=library_versions, execution_device=str(device)),
        gt=gt_for_eval, measurement=measurement, x=x_for_eval,
        y_recon=full_y_samples, eval_mask=eval_mask_all,
        chunk_size=max(1, int(chunk)), sample_ids=abs_ids_sorted,
    )
    log_post_eval_memory("after bounded image metrics")
    finish_phase("image metrics")

    kwargs = dict(
        results=results,
        full_y_samples=full_y_samples,
        y_n=y_n_all,
        sigma=sigma_all,
        eval_mask=eval_mask_all,
        out_dir=output_dirs["legacy"],
    )

    pix_src = None
    pix_kap = None
    if hasattr(operator, "source_fov") and hasattr(operator, "kappa_fov") and hasattr(operator, "pixels"):
        pix_src = float(operator.source_pixel_scale)
        pix_kap = float(operator.kappa_pixel_scale)
        kwargs["pixel_scale_source"] = pix_src
        kwargs["pixel_scale_kappa"] = pix_kap

    if mode in ("joint", "source_only"):
        kwargs["full_source_samples"] = src_samples_eval
        kwargs["gt_source"] = gt_source_all
    if mode in ("joint", "lens_only"):
        kwargs["full_kappa_samples"] = conv_samples_all
        kwargs["gt_kappa"] = gt_conv_all
    if mode in ("joint", "lens_only") and light_samples_all is not None and gt_lens_light_all is not None:
        kwargs["full_lens_light_samples"] = light_samples_eval
        kwargs["gt_lens_light"] = gt_lens_light_all
        if pix_src is not None:
            kwargs["pixel_scale_lens_light"] = float(operator.lens_light_pixel_scale)

    kwargs["chunk_size"] = max(1, int(chunk))
    kwargs["global_filter_mode"] = str(global_filter_mode)
    kwargs["hlr_filter_mode"] = str(hlr_filter_mode)
    kwargs["discard_gt_hlr_below_arcsec"] = float(discard_gt_hlr_below_arcsec)
    kwargs = _maybe_add_sample_ids(kwargs, abs_ids_sorted)

    from utils.post_eval_numeric_reuse import legacy_numerical_cache
    legacy_cache = legacy_numerical_cache(root/"evaluation"/"post_eval_cache"/"legacy_metrics")
    out = evaluate_runs_select_and_summarize(**kwargs, numerical_cache=legacy_cache)
    finish_phase("legacy evaluation and rendering")
    log_post_eval_memory("after legacy scalar selection")

    chi2_best_run_per_sample = np.asarray(out["best_run_idx"], dtype=int)

    # Canonical mock benchmark semantics are owned by mock_evaluation_report.
    # The legacy evaluator supplies only the GT-blind chi2-best index and its
    # historical keep mask.  Mock-only oracle best-of-N selection, recovery criteria,
    # and all canonical selected-run products are resolved below.
    from utils.utils import half_light_radius, hlr_if_single_galaxy
    from utils.numerical_cache import numerical_function_policy
    log_post_eval_memory("before mock recovery metrics")
    mock_report_metrics = cached_numeric_call(numerical_cache, compute_mock_evaluation_metrics,
        settings=dict(libraries=library_versions, execution_device=str(device),
            half_light_radius=numerical_function_policy(half_light_radius),
            hlr_if_single_galaxy=numerical_function_policy(hlr_if_single_galaxy)),
        sample_ids=abs_ids_sorted,
        chi2_best_run_idx=chi2_best_run_per_sample,
        gt_eligible_mask=np.asarray(out["keep_mask"], dtype=bool),
        full_y_samples=full_y_samples,
        y_n=y_n_all,
        sigma=sigma_all,
        eval_mask=eval_mask_all,
        full_y_source_only_samples=full_y_source_only_saved,
        gt_y=gt_y_all,
        gt_y_source_only=gt_y_source_only_all,
        arc_mask=synthetic_arc_mask_all,
        full_kappa_samples=conv_samples_all,
        gt_kappa=gt_conv_all,
        full_source_samples=src_samples_eval,
        gt_source=gt_source_all,
        full_lens_light_samples=light_samples_eval,
        gt_lens_light=gt_lens_light_all,
        pixel_scale_image=float(operator.image_pixel_scale),
        pixel_scale_kappa=pix_kap,
        pixel_scale_source=pix_src,
        pixel_scale_lens_light=(
            float(operator.lens_light_pixel_scale)
            if gt_lens_light_all is not None and hasattr(operator, "lens_light_pixel_scale")
            else None
        ),
        einstein_radius_center_yx=None,
        chunk_size=max(1, int(chunk)),
        chi2_per_valid_all=out.get("chi2_per_valid_all"),
    )
    log_post_eval_memory("after mock recovery metrics")
    finish_phase("canonical recovery metrics")
    metric_timing = dict(elapsed_seconds=perf_counter()-evaluation_started, **numerical_cache.summary(),
                         legacy=legacy_cache.summary())
    metric_timing_path = output_dirs["provenance"]/"numerical_cache_timing.json"
    metric_timing_path.write_text(json.dumps(metric_timing, indent=2)+"\n")
    artifact_tracker.record_file(metric_timing_path)
    print("[post_eval numerical cache] " + json.dumps(metric_timing), flush=True)
    best_run_per_sample = np.asarray(mock_report_metrics["selected_run_idx"], dtype=int)

    # Selected image-fit arrays must follow the same canonical run index used by
    # the report/QC.  Raw chi2 is reconstructed from chi2/N_valid because the
    # historical evaluator persists the all-run normalized and N_valid arrays.
    chi2_all = np.asarray(out["chi2_per_valid_all"], dtype=float)
    nvalid_all = np.asarray(out["nvalid_all"], dtype=float)
    if chi2_all.shape != nvalid_all.shape or chi2_all.shape[1] != best_run_per_sample.size:
        raise ValueError("legacy evaluator chi2/N_valid arrays are incompatible with selected-run indexing")
    sample_col = np.arange(best_run_per_sample.size, dtype=int)
    chi2_per_valid_sample = chi2_all[best_run_per_sample, sample_col]
    nvalid_per_sample = nvalid_all[best_run_per_sample, sample_col]
    chi2_per_sample = chi2_per_valid_sample * nvalid_per_sample

    if mode == "joint":
        publication_result = run_nonfatal_postprocess(
            lambda: render_publication_qc(mock_report_metrics, chi2_per_sample, nvalid_per_sample, artifact_tracker),
            root=output_dirs['diagnostics'], stage='mock_publication_qc', default=None)
        if publication_result is None:
            artifact_tracker.preserve_previous_prefix('report/qc')

    finish_phase("publication QC")

    # Mirror the maintained observation-production mass compressions on the
    # same canonical selected run.  These are supplementary and never influence
    # run selection or strict mock success.
    lens_scalar_results = {"enabled": False, "reason": "convergence_unavailable"}
    if conv_samples_all is not None and gt_conv_all is not None and pix_kap is not None:
        lens_scalar_results = evaluate_mock_lens_scalars(
            out_dir=output_dirs["mass_calibration"],
            mass_fit_cache_dir=root / "evaluation" / "post_eval_cache" / "mass_fits",
            config=mass_config,
            sample_ids=abs_ids_sorted,
            best_run_idx=best_run_per_sample,
            keep_mask=np.asarray(mock_report_metrics["recovery_gt_eligible"], dtype=bool),
            selected_run_success=mock_report_metrics["selected_run_success"],
            gt_convergence=gt_conv_all,
            full_convergence_samples=conv_samples_all,
            convergence_pixel_scale=float(pix_kap),
            gt_lens_light=gt_lens_light_all,
            full_lens_light_samples_eval=light_samples_eval,
            mass_references=mass_references,
            lens_light_pixel_scale=(
                float(operator.lens_light_pixel_scale)
                if gt_lens_light_all is not None and hasattr(operator, "lens_light_pixel_scale")
                else None
            ),
            er_chunk_size=max(1, int(chunk)),
            save_detailed_tables=False,
            evaluation_scope="selected",
            compute_radial_structure=True,
            pa_max_gt_axis_ratio=pa_max_gt_axis_ratio,
            er_gt_arcsec=mock_report_metrics.get("er_gt"),
            er_selected_arcsec=mock_report_metrics.get("er_selected"),
            artifact_recorder=artifact_tracker.record_result,
        )
    finish_phase("mass scalars, radial profiles and rendering")
    lens_scalar_diagnostics_path = output_dirs["diagnostics_mass"] / "lens_scalar_diagnostics.json"
    lens_scalar_diagnostics_path.write_text(
        json.dumps(lens_scalar_results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    artifact_tracker.record_file(lens_scalar_diagnostics_path)
    artifact_tracker.record_result(lens_scalar_results)
    if lens_scalar_results.get("enabled"):
        mock_report_metrics["mass_scalar_version"] = lens_scalar_results["mass_scalar_version"]
        for key, value in (lens_scalar_results.get("metrics", {}) or {}).items():
            mock_report_metrics[f"lens_scalar_{key}"] = None if value is None else np.asarray(value)
    mock_report_metrics = attach_selected_evaluator_psnr(
        mock_report_metrics, results, num_runs=int(R_global))
    # Derive the selected-run source/mass interpretation once, after the
    # authoritative mass-scalar payload is available.  The report, tables, and
    # QC routing all consume these same fields; none of them can alter the
    # canonical selector or ER/R50/fragmentation recovery state.
    mock_report_metrics = build_recovery_structure_metrics(mock_report_metrics)

    _mock_population_large = int(len(abs_ids_sorted)) >= 50
    _mock_report_prefix = (
        "mock5000"
        if int(len(abs_ids_sorted)) == 5000
        else ("mock_population" if _mock_population_large else "mock_batch")
    )
    mock_report_result = save_mock_evaluation_report(
        out_root=out_root,
        metrics=mock_report_metrics,
        report_prefix=_mock_report_prefix,
        large_population=_mock_population_large,
        artifact_recorder=artifact_tracker.record_result,
        evaluation_coverage=dict(collection_info, provisional=bool(label), label=label,
                                 snapshot_id=snapshot["snapshot_id"]),
    )
    artifact_tracker.record_result(mock_report_result)
    finish_phase("analytical report rendering")
    mock_qc_result = None
    if mode == "joint":
        mock_qc_result = run_nonfatal_postprocess(
            generate_mock_qc_galleries,
            out_dir=output_dirs["qc"],
            metrics=mock_report_metrics,
            source=gt_source_all,
            convergence=gt_conv_all,
            gt_lens_light=gt_lens_light_all,
            y_gt=gt_y_all,
            y_n=y_n_all,
            gt_y_source_only=gt_y_source_only_all,
            full_src_samples=src_samples_eval,
            full_conv_samples=conv_samples_all,
            full_lens_light_samples=light_samples_eval,
            full_y_samples=full_y_samples,
            full_y_source_only_samples=full_y_source_only_saved,
            sigma=sigma_all,
            eval_mask=eval_mask_all,
            selected_chi2_raw=chi2_per_sample,
            selected_chi2_per_valid=chi2_per_valid_sample,
            selected_nvalid=nvalid_per_sample,
            chi2_raw_all=(
                np.asarray(out["chi2_per_valid_all"], dtype=float)
                * np.asarray(out["nvalid_all"], dtype=float)
            ),
            chi2_per_valid_all=np.asarray(out["chi2_per_valid_all"], dtype=float),
            nvalid_all=np.asarray(out["nvalid_all"], dtype=float),
            panel_mode=panel_mode,
            sampler_label="LensFusion",
            fov_source_arcsec=float(operator.source_fov),
            fov_conv_arcsec=float(operator.kappa_fov),
            fov_light_arcsec=float(operator.lens_light_fov),
            fov_meas_arcsec=float(operator.image_fov),
            rows_per_page=10,
            max_samples_per_mode=50,
            manifest_path=output_dirs["diagnostics"] / "qc_manifest.tsv",
            artifact_recorder=artifact_tracker.record_result,
            root=output_dirs["diagnostics"],
            stage="mock_post_eval_qc",
            default=None,
        )
        if mock_qc_result is None:
            # QC rendering is non-fatal. Preserve the prior complete QC
            # generation rather than treating a failed renderer as intentional
            # artifact retirement.
            artifact_tracker.preserve_previous_prefix("supplementary/qc/primary")
            artifact_tracker.preserve_previous_prefix("supplementary/qc/secondary")
            artifact_tracker.preserve_previous_prefix("diagnostics/qc_manifest.tsv")
        else:
            artifact_tracker.record_result(mock_qc_result)

    finish_phase("supplementary QC")

    # Global selected-run chi2-ranked QC uses the same canonical run index as
    # the report/QC; exact historical chi2-selected products remain under
    # diagnostics/legacy. Paginate instead of shrinking or emitting an
    # 11-row monolith.  Each page keeps the existing per-panel geometry.
    n_panel_eff = min(int(n_panel), int(best_run_per_sample.shape[0]))
    ranked_pages = []
    ranked_render_failed = False

    def _render_ranked_qc_nonfatal(*, stage_name, **plot_kwargs):
        return run_nonfatal_postprocess(
            lambda: plot_chi2_ranked_grid(**plot_kwargs),
            root=output_dirs["diagnostics"],
            stage=stage_name,
            default=None,
        )

    if sample_indices_txt is not None:
        out_name = "global_{}_{}_chi2_ranked_grid_selected_{}_jitter_{}.png".format(
            algo_label.lower().replace(" ", "_"), panel_mode, n_panel_eff, rank_jitter
        )
        rendered_ranked_png = _render_ranked_qc_nonfatal(
            stage_name="mock_post_eval_ranked_qc_selected",
            root=output_dirs["ranked"],
            source=gt_source_all,
            convergence=gt_conv_all,
            y_gt=gt_y_all,
            y_n=y_n_all,
            gt_y_source_only=gt_y_source_only_all,
            full_src_samples=(src_samples_eval if mode != "lens_only" else None),
            full_conv_samples=(conv_samples_all if mode != "source_only" else None),
            gt_lens_light=gt_lens_light_all,
            full_lens_light_samples=(light_samples_eval if mode in ("joint", "lens_only") else None),
            full_y_samples=full_y_samples,
            full_y_source_only_samples=full_y_source_only_saved,
            sigma=sigma_all,
            eval_mask=eval_mask_all,
            best_run_per_sample=best_run_per_sample,
            chi2_per_sample=chi2_per_sample,
            chi2_per_valid_sample=chi2_per_valid_sample,
            valid_pixel_count_per_sample=nvalid_per_sample,
            n_samples=n_panel_eff,
            ascending=True,
            sampler_label="LensFusion",
            panel_mode=panel_mode,
            out_name=out_name,
            sample_indices_txt=sample_indices_txt,
            rank_jitter=rank_jitter,
            separate_format_dirs=True,
            show_psnr=False,
            light_display_mode="shared_pair_peak",
            invalid_pixel_color=None,
            rank_column_width_ratio=1.0,
            rank_text_fontsize=20.0,
            rank_text_ha="center",
            rank_text_x=0.5,
            fov_source_arcsec=operator.source_fov,
            fov_conv_arcsec=operator.kappa_fov,
            fov_light_arcsec=operator.lens_light_fov,
            fov_meas_arcsec=operator.image_fov,
        )
        if rendered_ranked_png is not None and Path(rendered_ranked_png).is_file():
            ranked_pages.append(str(rendered_ranked_png))
            artifact_tracker.record_file(rendered_ranked_png)
        else:
            ranked_render_failed = True
    elif n_panel_eff > 0:
        rank_metric = np.abs(chi2_per_sample - nvalid_per_sample)
        order = np.argsort(rank_metric, kind="stable")
        n_total = int(order.size)
        start_rank = int(np.clip(np.floor(0.02 * n_total), 0, max(n_total - 1, 0)))
        end_rank = int(np.clip(np.ceil(0.95 * n_total) - 1, 0, max(n_total - 1, 0)))
        if n_panel_eff == 1:
            ranks = np.asarray([(start_rank + end_rank) // 2], dtype=int)
        else:
            ranks = np.round(np.linspace(start_rank, end_rank, n_panel_eff)).astype(int)
        selected = order[ranks]
        rows_per_page = 10
        for page, page_start in enumerate(range(0, selected.size, rows_per_page)):
            page_indices = selected[page_start : page_start + rows_per_page]
            out_name = "global_{}_{}_chi2_ranked_grid_page_{:03d}_jitter_{}.png".format(
                algo_label.lower().replace(" ", "_"), panel_mode, page, rank_jitter
            )
            rendered_ranked_png = _render_ranked_qc_nonfatal(
                stage_name=f"mock_post_eval_ranked_qc_page_{page:03d}",
                root=output_dirs["ranked"],
                source=gt_source_all,
                convergence=gt_conv_all,
                y_gt=gt_y_all,
                y_n=y_n_all,
                gt_y_source_only=gt_y_source_only_all,
                full_src_samples=(src_samples_eval if mode != "lens_only" else None),
                full_conv_samples=(conv_samples_all if mode != "source_only" else None),
                gt_lens_light=gt_lens_light_all,
                full_lens_light_samples=(light_samples_eval if mode in ("joint", "lens_only") else None),
                full_y_samples=full_y_samples,
                full_y_source_only_samples=full_y_source_only_saved,
                sigma=sigma_all,
                eval_mask=eval_mask_all,
                best_run_per_sample=best_run_per_sample,
                chi2_per_sample=chi2_per_sample,
                chi2_per_valid_sample=chi2_per_valid_sample,
                valid_pixel_count_per_sample=nvalid_per_sample,
                sample_indices=page_indices,
                sort_selected_by_rank=True,
                n_samples=int(page_indices.size),
                ascending=True,
                sampler_label="LensFusion",
                panel_mode=panel_mode,
                out_name=out_name,
                rank_jitter=rank_jitter,
                separate_format_dirs=True,
                show_psnr=False,
                light_display_mode="shared_pair_peak",
                invalid_pixel_color=None,
                rank_column_width_ratio=1.0,
                rank_text_fontsize=20.0,
                rank_text_ha="center",
                rank_text_x=0.5,
                fov_source_arcsec=operator.source_fov,
                fov_conv_arcsec=operator.kappa_fov,
                fov_light_arcsec=operator.lens_light_fov,
                fov_meas_arcsec=operator.image_fov,
            )
            if rendered_ranked_png is not None and Path(rendered_ranked_png).is_file():
                ranked_pages.append(str(rendered_ranked_png))
                artifact_tracker.record_file(rendered_ranked_png)
            else:
                ranked_render_failed = True

    if ranked_render_failed:
        artifact_tracker.preserve_previous_prefix("supplementary/qc/ranked")

    # Write evaluator outputs
    evaluator_md_path = output_dirs["evaluator"] / "eval.md"
    evaluator_json_path = output_dirs["evaluator"] / "metrics.json"
    evaluator_table_path = output_dirs["evaluator"] / "metrics_table.txt"
    evaluator_md_path.write_text(((label + "\n\n") if label else "") + evaluator.display(results))
    with open(evaluator_json_path, "w") as f:
        json.dump(results, f, indent=2)

    from utils.print_metrics import save_metric

    save_metric(
        evaluator_json_path,
        evaluator_table_path,
        metrics=("psnr", "ssim"),
        runs=int(R_global),
        batch=int(len(abs_ids_sorted)),
        precision=6,
        include_stats_rows=True,
        row_mode="per_run",
    )
    if label:
        evaluator_table_path.write_text(label + "\n\n" + evaluator_table_path.read_text())
    artifact_tracker.record_file(evaluator_md_path)
    artifact_tracker.record_file(evaluator_json_path)
    artifact_tracker.record_file(evaluator_table_path)

    finish_phase("ranked QC and report serialization")
    phase_path = output_dirs["provenance"] / "post_eval_phase_timing.json"
    phase_path.write_text(json.dumps(phase_times, indent=2)+"\n")
    artifact_tracker.record_file(phase_path)
    commit_started = perf_counter()
    artifact_commit = artifact_tracker.commit()
    print(f"[post_eval timing] artifact commit: {perf_counter()-commit_started:.3f}s", flush=True)

    # -------------------------
    # Print summary
    # -------------------------
    print(f"[OK] global eval -> {out_root}")
    print(f"     mode:        {mode}")
    print(f"     #samples:    {len(abs_ids_sorted)}")
    print(f"     index_map:   {index_map_path}")
    print(f"     artifacts:   {artifact_commit['manifest']}")
    if lens_scalar_results.get("enabled", False):
        print(f"     mass calibration: {lens_scalar_results.get('effective_epl_calibration')}")
    return dict(output_root=str(out_root), snapshot_id=snapshot["snapshot_id"], collection=collection_info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True, help="Experiment root containing bundle/ or bundles/")
    ap.add_argument("--pattern", type=str, default=None, help="Optional pattern/glob to select bundles")
    ap.add_argument("--stage", choices=("final", "daps"), default="final")
    ap.add_argument("--coverage", choices=("complete", "available"), default="complete",
        help="available requires a chunk plan and evaluates only fully published whole chunks")
    ap.add_argument("--output-root", type=Path, help="Output root; available defaults to an isolated snapshot directory")
    ap.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    ap.add_argument("--n_panel", type=int, default=10, help="How many systems to show in chi2 panel")
    ap.add_argument("--rank_jitter", type=int, default=0, help="Jitter the sample index in chi2 panel")
    ap.add_argument("--sample_indices_txt", type=str, default=None, help="Indice from rank chi2 to plot individually")
    ap.add_argument(
        "--measurement",
        type=str,
        default="gt",
        choices=["gt", "noisy"],
        help="measurement passed to evaluator.report",
    )
    ap.add_argument(
        "--global_filter_mode",
        type=str,
        default="er",
        choices=["none", "er", "hlr", "er+hlr"],
        help="Global GT-based filter applied before kept-only summaries and curves.",
    )
    ap.add_argument(
        "--hlr_filter_mode",
        type=str,
        default="all",
        choices=["all", "er_only", "multigal", "hlr+multigal", "none", "er+hlr"],
    )
    ap.add_argument("--chunk", type=int, default=125, help="Forward chunk size for computing y_recon")
    ap.add_argument("--discard_gt_hlr_below_arcsec", type=float, default=0.15, help="GT HLR threshold used when global_filter_mode includes hlr.")

    ap.add_argument("--pa_max_gt_axis_ratio", type=float, default=0.85,
        help="Reporting-only maximum GT EPL q for PA diagnostics (exclusive); other statistics retain all lenses.")
    ap.add_argument("--publication-qc-config", type=Path, help="YAML publication QC quantiles and page size")
    ap.add_argument("--publication-qc-only", action="store_true", help="Refresh report/qc from saved metrics and canonical bundles; requires existing --output-root")
    ap.add_argument("--mass_window_config", help="YAML mapping for production.epl.window_comparison; diagnostic-only override")
    args = ap.parse_args()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    post_eval_global(
        publication_qc=(yaml.safe_load(args.publication_qc_config.read_text()) if args.publication_qc_config else None),
        publication_qc_only=args.publication_qc_only,
        stage=args.stage,
        mass_window_comparison=(yaml.safe_load(Path(args.mass_window_config).read_text()) if args.mass_window_config else None),
        root=Path(args.root),
        pattern=args.pattern,
        device=device,
        n_panel=args.n_panel,
        measurement_mode=args.measurement,
        chunk=args.chunk,
        sample_indices_txt=args.sample_indices_txt,
        rank_jitter=args.rank_jitter,
        global_filter_mode=args.global_filter_mode,
        hlr_filter_mode=args.hlr_filter_mode,
        discard_gt_hlr_below_arcsec=args.discard_gt_hlr_below_arcsec,
        pa_max_gt_axis_ratio=args.pa_max_gt_axis_ratio,
        coverage=args.coverage,
        output_root=args.output_root,
    )


if __name__ == "__main__":
    main()
