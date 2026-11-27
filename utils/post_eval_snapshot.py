"""Frozen canonical-bundle inputs and isolated aggregate-evaluation generations."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path

from utils.inference_bundle import (
    BUNDLE_SCHEMA_VERSION, bundle_sidecar_payload, discover_inference_bundles, load_inference_bundle_snapshot,
    planned_inference_bundles, validate_bundle_collection,
)


def load_post_eval_snapshot(root, *, coverage="complete", pattern=None, options=None,
                            bundle_transform=None):
    """Freeze original inputs, optionally materializing one replacement stage at a time.

    A stage transform receives a validated canonical bundle and returns
    ``(stage_bundle, provenance)``.  It runs *during* canonical loading, so a
    complete second in-memory collection of final-state tensors is never held.
    The original canonical bundle hashes and sidecars remain authoritative.
    """
    root = Path(root).resolve()
    plan_path = root/"chunk_plan.json"
    plan_bytes = plan_path.read_bytes() if plan_path.is_file() else None
    pending, sidecars = [], {}
    if coverage == "available":
        if pattern is not None:
            raise ValueError("available coverage uses planned chunk paths; --pattern is not supported")
        paths = []
        for path, unit in planned_inference_bundles(root):
            meta = path.with_name(path.stem+"_meta.json")
            has_bundle, has_meta = path.is_file(), meta.is_file()
            if has_bundle and has_meta:
                paths.append(path)
                # Freeze this publication's sidecar along with its candidate path.
                sidecars[path] = meta.read_bytes()
            else:
                pending.append(dict(**unit, bundle_path=str(path),
                    reason="unpublished" if not has_bundle and not has_meta else "publication_incomplete"))
    elif coverage == "complete":
        paths = list(discover_inference_bundles(root, pattern))
    else:
        raise ValueError("coverage must be complete or available")
    if not paths:
        raise FileNotFoundError("No completed canonical inference bundles are available; no evaluation was written")
    loaded, records = [], []
    for index, path in enumerate(paths, 1):
        print(f"[post_eval] freezing bundle {index}/{len(paths)}: {path}", flush=True)
        bundle, record = load_inference_bundle_snapshot(path)
        if coverage == "available":
            if int(bundle["meta"]["schema_version"]) != BUNDLE_SCHEMA_VERSION:
                raise ValueError(f"available coverage requires canonical schema-v{BUNDLE_SCHEMA_VERSION} bundles: {path}")
            sidecar = json.loads(sidecars[path])
            if sidecar != bundle_sidecar_payload(path, bundle):
                raise ValueError(f"published bundle/sidecar disagree; retry after publication finishes: {path}")
            record["sidecar_sha256"] = hashlib.sha256(sidecars[path]).hexdigest()
        record.update(sample_ids=bundle["identity"]["sample_ids"].tolist(),
                      run_ids=bundle["identity"]["run_ids"].tolist())
        if bundle_transform is not None:
            # Resolve references while the original GT and saved bundle are
            # available, before dropping its heavy final endpoint tensors.
            from utils.epl_reference import resolve_saved_mock_mass_references
            try:
                references, provenance = resolve_saved_mock_mass_references(bundle)
            except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
                raise RuntimeError(f"Cannot resolve original mass references for {path}: {exc}") from exc
            if references is not None:
                bundle["mass_references"] = references
            record["mass_reference_resolution"] = provenance
            if provenance['source'] == 'original_prepared_and_fitted_products':
                print(f"[post_eval] derived mass references from original saved products: {path}", flush=True)
            bundle, stage_inputs = bundle_transform(path, bundle)
            record["daps_handoffs"] = stage_inputs
        loaded.append((path, bundle))
        records.append(record)
        if len(paths) >= 10 and (index % 10 == 0 or index == len(paths)):
            from utils.post_eval_memory import log_post_eval_memory
            log_post_eval_memory(f"bundle load {index}/{len(paths)}")
    current_plan = plan_path.read_bytes() if plan_path.is_file() else None
    if current_plan != plan_bytes:
        raise RuntimeError("chunk_plan changed while freezing evaluation inputs")
    collection = validate_bundle_collection(loaded, root=root, coverage=coverage)
    # Resolve reporting-only payloads before freezing the snapshot identity. The
    # canonical bundle bytes/sidecars stay untouched; external products become
    # explicit hashed evaluation inputs, never fresh fits or current defaults.
    if bundle_transform is None:
        from utils.epl_reference import resolve_saved_mock_mass_references
        for (path, bundle), record in zip(loaded, records):
            try:
                references, provenance = resolve_saved_mock_mass_references(bundle)
            except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
                raise RuntimeError(f"Cannot resolve original mass references for {path}: {exc}") from exc
            if references is not None:
                bundle['mass_references'] = references
            record['mass_reference_resolution'] = provenance
            if provenance['source'] == 'original_prepared_and_fitted_products':
                print(f"[post_eval] derived mass references from original saved products: {path}", flush=True)
    # Owner hashes distinguish changed scientific/report code from identical input bytes.
    repo = Path(__file__).resolve().parents[1]
    owners = ("post_eval.py", "eval.py", "utils/image_metrics.py", "utils/utils.py",
              "utils/inference_bundle.py", "utils/post_eval_snapshot.py", "utils/numerical_cache.py",
              "utils/post_eval_batched_metrics.py", "utils/post_eval_array_store.py",
              "utils/post_eval_memory.py", "utils/measurement_metrics.py",
              "utils/mock_evaluation_report.py", "utils/mock_lens_scalar_evaluation.py",
              "utils/mock_figure_cohort.py", "utils/mock_radial_mass.py", "utils/mass_window_reporting.py",
              "utils/lensing_quantities.py", "utils/plot_metrics_traj.py",
              "utils/mock_reporting_plotting.py", "utils/mock_post_eval_qc.py", "utils/mock_qc_paper_export.py",
              "utils/post_eval_figure_io.py", "utils/epl_reference.py",
              "utils/mock_full_reference.py", "forward_operator/geometry.py",
              "forward_operator/lens_light_reference.py",
              "forward_operator/latent_mappings.py", "utils/inference_endpoint.py",
              "utils/helpers.py", "utils/daps_handoff.py",
              "utils/mock_prepared_inputs.py", "utils/post_eval_numeric_reuse.py")
    identity = dict(schema_version=1, input_root=str(root), coverage_policy=coverage,
        chunk_plan_sha256=None if plan_bytes is None else hashlib.sha256(plan_bytes).hexdigest(),
        bundles=records, pending_chunks=pending, evaluation_options=dict(options or {}),
        evaluator_sha256={name: hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in owners})
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    snapshot = dict(**identity, snapshot_id=digest, created_utc=datetime.now(timezone.utc).isoformat(),
                    collection=collection)
    return loaded, collection, snapshot


def coverage_label(snapshot):
    info = snapshot["collection"]
    if snapshot["coverage_policy"] != "available":
        return None
    return (f"PROVISIONAL — {info['sample_count']}/{info['expected_sample_count']} systems; "
            f"{info['chunk_count']}/{info['expected_chunk_count']} chunks; "
            f"all {info['num_runs']} runs/system")


def resolve_evaluation_output(root, output_root, snapshot):
    root = Path(root).resolve()
    if output_root is None:
        if snapshot["coverage_policy"] == "complete":
            return root
        return root/"post_eval"/"partial"/snapshot["snapshot_id"][:20]
    out = Path(output_root).expanduser().resolve()
    if snapshot["coverage_policy"] == "available":
        if out == root or out in root.parents:
            raise ValueError("partial output must be isolated from the inference root")
        if root in out.parents and out.relative_to(root).parts[0] != "post_eval":
            raise ValueError("in-campaign partial outputs must be under post_eval/, outside inference chunks and final reports")
    return out


@contextmanager
def evaluation_output_lock(output, snapshot):
    """Serialize the existing artifact journal/cleanup lifecycle for one output root."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/".post_eval.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another post-evaluation owns output root: {output}") from exc
        try:
            manifest = output/"provenance"/"evaluation_snapshot.json"
            previous = json.loads(manifest.read_text()) if manifest.is_file() else None
            if previous is not None and previous["coverage_policy"] != snapshot["coverage_policy"]:
                raise ValueError("complete and available evaluations must use separate output roots")
            if previous is not None and previous.get("evaluation_options", {}).get("stage", "final") != snapshot.get("evaluation_options", {}).get("stage", "final"):
                raise ValueError("DAPS and final evaluations must use separate output roots")
            if snapshot["coverage_policy"] == "available":
                if previous is not None:
                    if previous["snapshot_id"] != snapshot["snapshot_id"]:
                        raise ValueError("partial output belongs to a different input/settings snapshot; use a new output root")
                elif any(p.name != ".post_eval.lock" for p in output.iterdir()):
                    raise ValueError("partial output must be empty or contain the matching evaluation snapshot")
            # Persist identity before any report directories/journal are created,
            # so interruption at any later stage can resume this same snapshot.
            from utils.mock_campaign import atomic_write_json
            atomic_write_json(manifest, snapshot)
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
