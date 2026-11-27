"""On-disk canonical-run image cache for repeated publication-QC selections.

Built once from the loaded post-eval arrays. Subsequent gallery refreshes open
memory-mapped arrays without visiting the inference bundles. The cache is
bound to the original evaluation snapshot and selected-run identities.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SCHEMA = 1
GT_FIELDS = ("source", "convergence", "gt_lens_light", "y_gt", "y_n",
             "gt_y_source_only", "sigma", "eval_mask")
RUN_FIELDS = ("full_src_samples", "full_conv_samples", "full_lens_light_samples",
              "full_y_samples", "full_y_source_only_samples")
SCALAR_FIELDS = ("sampler_label", "panel_mode", "fov_source_arcsec",
                 "fov_conv_arcsec", "fov_light_arcsec", "fov_meas_arcsec")


def cache_dir(report_root, snapshot_id):
    return Path(report_root) / "diagnostics" / "publication_qc_cache" / str(snapshot_id)[:24]


def _array(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def save_canonical_cache(report_root, snapshot, metrics, raw, nvalid, render_kwargs):
    """Materialize only selected inference runs, never every reconstruction run.

    Must be invoked under evaluation_output_lock. A final manifest is written
    last, so interrupted caches are not considered usable.
    """
    target = cache_dir(report_root, snapshot["snapshot_id"])
    target.mkdir(parents=True, exist_ok=True)
    n = len(np.asarray(metrics["sample_ids"]))
    selected = np.asarray(metrics["selected_run_idx"], dtype=np.int64)
    if selected.shape != (n,):
        raise ValueError("Canonical selected-run indices do not match the saved metrics")
    manifest_path = target / "manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text())
        if (old.get("snapshot_id") == snapshot["snapshot_id"] and
                old.get("sample_ids") == np.asarray(metrics["sample_ids"]).tolist() and
                old.get("selected_run_idx") == selected.tolist()):
            return target
    manifest_path.unlink(missing_ok=True)
    arrays = {}
    for name in (*GT_FIELDS, *RUN_FIELDS):
        value = render_kwargs.get(name)
        if value is None:
            arrays[name] = None
            continue
        arr = _array(value)
        if name in RUN_FIELDS:
            if arr.ndim < 3 or arr.shape[1] != n or np.any(selected >= arr.shape[0]) or np.any(selected < 0):
                raise ValueError(f"Invalid canonical image cache shape for {name}: {arr.shape}")
            shape = (1, n, *arr.shape[2:])
            dest = np.lib.format.open_memmap(target / f"{name}.npy", mode="w+", dtype=arr.dtype, shape=shape)
            for lo in range(0, n, 32):
                hi = min(lo + 32, n)
                idx = np.arange(lo, hi)
                dest[0, lo:hi] = arr[selected[lo:hi], idx]
        else:
            if arr.ndim > 0 and arr.shape[0] != n and name not in ("sigma", "eval_mask"):
                raise ValueError(f"Invalid image cache shape for {name}: {arr.shape}")
            dest = np.lib.format.open_memmap(target / f"{name}.npy", mode="w+", dtype=arr.dtype, shape=arr.shape)
            dest[...] = arr
        dest.flush()
        arrays[name] = dict(shape=list(dest.shape), dtype=str(dest.dtype))
        del dest
    np.savez(target / "ranks.npz", raw=np.asarray(raw, dtype=float),
             nvalid=np.asarray(nvalid, dtype=float))
    manifest = dict(schema=SCHEMA, snapshot_id=snapshot["snapshot_id"],
                    sample_ids=np.asarray(metrics["sample_ids"]).tolist(),
                    selected_run_idx=selected.tolist(), arrays=arrays,
                    scalars={k: render_kwargs.get(k) for k in SCALAR_FIELDS})
    # Publish the completion marker atomically. A notebook refresh must not
    # interpret a partially written manifest as a complete image cache.
    pending_manifest = target / "manifest.json.tmp"
    pending_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    pending_manifest.replace(manifest_path)
    return target


def load_canonical_cache(report_root, snapshot, metrics):
    target = cache_dir(report_root, snapshot["snapshot_id"])
    meta_path = target / "manifest.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"No canonical image cache at {target}. Run the notebook's first refresh to initialize it.")
    meta = json.loads(meta_path.read_text())
    ids = np.asarray(metrics["sample_ids"])
    selected = np.asarray(metrics["selected_run_idx"])
    if (meta["schema"] != SCHEMA or meta["snapshot_id"] != snapshot["snapshot_id"] or
            meta["sample_ids"] != ids.tolist() or meta["selected_run_idx"] != selected.tolist()):
        raise ValueError("Publication cache identity differs from saved post-evaluation metrics")
    kwargs = dict(meta["scalars"])
    for name, spec in meta["arrays"].items():
        if spec is None:
            kwargs[name] = None
        else:
            arr = np.load(target / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            if list(arr.shape) != spec["shape"] or str(arr.dtype) != spec["dtype"]:
                raise ValueError(f"Publication cache array mismatch: {name}")
            kwargs[name] = arr
    with np.load(target / "ranks.npz", allow_pickle=False) as values:
        raw, nvalid = values["raw"].copy(), values["nvalid"].copy()
    if raw.shape != ids.shape or nvalid.shape != ids.shape:
        raise ValueError("Publication cache rankings do not match saved system identities")
    return kwargs, raw, nvalid
