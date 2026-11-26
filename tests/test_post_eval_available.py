"""Whole-chunk availability, immutable inputs, output isolation and real CLI reports."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from tests.test_inference_bundle import _bundle
from utils.inference_bundle import save_inference_bundle, load_inference_bundle, validate_bundle_collection
from utils.sample_chunk_execution import build_sample_chunk_work_units
from utils.post_eval_snapshot import (
    load_post_eval_snapshot, resolve_evaluation_output, evaluation_output_lock,
)


def _campaign(root):
    units = build_sample_chunk_work_units(start_idx=10, total_images=3, samples_per_gpu=1, num_runs=2, base_seed=42)
    root.mkdir(parents=True, exist_ok=True)
    (root/"chunk_plan.json").write_text(json.dumps(dict(schema_version=1,
        execution_kind="ordinary_mock_sample_chunks", global_start_idx=10, total_images=3,
        num_runs=2, chunk_count=3, chunks=[u.metadata() for u in units])))
    return units


def _publish(root, unit):
    return save_inference_bundle(root/unit.name, bundle=_bundle(start_idx=unit.start_idx, B=unit.count, R=unit.num_runs))[0]


def test_available_is_strict_whole_chunks_and_complete_still_requires_all(tmp_path):
    units = _campaign(tmp_path)
    _publish(tmp_path, units[0]); _publish(tmp_path, units[2])
    with pytest.raises(ValueError, match="chunk_plan sample coverage"):
        load_post_eval_snapshot(tmp_path)
    loaded, info, snap = load_post_eval_snapshot(tmp_path, coverage="available")
    assert info["sample_count"] == 2 and info["expected_sample_count"] == 3
    assert info["missing_sample_ids"] == [11] and not info["coverage_complete"]
    assert [r["sample_ids"] for r in snap["bundles"]] == [[10], [12]]
    assert snap["pending_chunks"][0]["chunk_id"] == units[1].chunk_id
    assert all(r["sha256"] and r["sidecar_sha256"] for r in snap["bundles"])
    assert resolve_evaluation_output(tmp_path, None, snap) != tmp_path
    with evaluation_output_lock(tmp_path/"post_eval/custom", snap):
        with pytest.raises(RuntimeError, match="another post-evaluation"):
            with evaluation_output_lock(tmp_path/"post_eval/custom", snap):
                pass
    for target in (tmp_path, tmp_path/units[0].name, tmp_path/"report"):
        with pytest.raises(ValueError, match="partial"):
            resolve_evaluation_output(tmp_path, target, snap)
    _publish(tmp_path, units[1])
    _, complete, later = load_post_eval_snapshot(tmp_path, coverage="available")
    assert complete["coverage_complete"] and later["snapshot_id"] != snap["snapshot_id"]
    assert len(loaded) == 2 and info["missing_sample_ids"] == [11]  # Prior snapshot is frozen.
    _, final, _ = load_post_eval_snapshot(tmp_path)
    assert final["sample_count"] == 3


def test_partial_publication_pending_but_corrupt_publication_fails(tmp_path):
    units = _campaign(tmp_path)
    _publish(tmp_path, units[0])
    path = _publish(tmp_path, units[1])
    meta = path.with_name(path.stem+"_meta.json")
    meta.unlink()
    loaded, _, snap = load_post_eval_snapshot(tmp_path, coverage="available")
    assert len(loaded) == 1
    assert snap["pending_chunks"][0]["reason"] == "publication_incomplete"
    _publish(tmp_path, units[1])
    path.write_bytes(b"deliberately corrupt published file")
    with pytest.raises(Exception):
        load_post_eval_snapshot(tmp_path, coverage="available")


@pytest.mark.parametrize("change", ["run_ids", "partial_chunk", "configuration", "sidecar"])
def test_published_incompatibilities_never_become_missing_chunks(tmp_path, change):
    units = _campaign(tmp_path)
    _publish(tmp_path, units[0])
    path = _publish(tmp_path, units[1])
    bundle = load_inference_bundle(path)
    if change == "run_ids":
        bundle["identity"]["run_ids"] = torch.tensor([3, 4])
    elif change == "partial_chunk":
        bundle["identity"]["sample_ids"] = torch.tensor([12])
    elif change == "configuration":
        bundle = _bundle(start_idx=11, B=1, R=2, config={"task": {"operator": {"name": "other"}}})
    if change == "sidecar":
        meta = path.with_name(path.stem+"_meta.json")
        state = json.loads(meta.read_text()); state["identity"]["sample_ids"] = [999]
        meta.write_text(json.dumps(state))
    else:
        save_inference_bundle(path.parent.parent, bundle=bundle)
    with pytest.raises(ValueError):
        load_post_eval_snapshot(tmp_path, coverage="available")


def test_no_published_results_and_no_plan_are_clear_errors(tmp_path):
    _campaign(tmp_path)
    with pytest.raises(FileNotFoundError, match="No completed canonical"):
        load_post_eval_snapshot(tmp_path, coverage="available")
    (tmp_path/"chunk_plan.json").unlink()
    with pytest.raises(ValueError, match="requires chunk_plan"):
        load_post_eval_snapshot(tmp_path, coverage="available")


def test_late_publication_waits_for_next_snapshot(tmp_path, monkeypatch):
    from utils import post_eval_snapshot as owner
    units = _campaign(tmp_path)
    _publish(tmp_path, units[0])
    original = owner.load_inference_bundle_snapshot
    def load_then_publish(path):
        loaded = original(path)
        _publish(tmp_path, units[1])
        return loaded
    monkeypatch.setattr(owner, "load_inference_bundle_snapshot", load_then_publish)
    loaded, _, snap = load_post_eval_snapshot(tmp_path, coverage="available")
    assert len(loaded) == 1 and snap["collection"]["missing_sample_ids"] == [11, 12]
    monkeypatch.setattr(owner, "load_inference_bundle_snapshot", original)
    later, _, _ = load_post_eval_snapshot(tmp_path, coverage="available")
    assert len(later) == 2


def test_same_count_different_run_vectors_are_rejected_without_a_plan(tmp_path):
    a, b = _bundle(start_idx=0), _bundle(start_idx=4)
    b["identity"]["run_ids"] = torch.tensor([3, 4, 5])
    with pytest.raises(ValueError, match="ordered run IDs"):
        validate_bundle_collection([(tmp_path/"a", a), (tmp_path/"b", b)])


def test_output_snapshot_guard_and_coverage_caption_lifecycle(tmp_path):
    from utils.post_eval_figure_io import evaluation_figure_context, _coverage_caption
    import matplotlib.pyplot as plt
    output = tmp_path/"out"
    snapshot = dict(coverage_policy="available", snapshot_id="one")
    (output/"provenance").mkdir(parents=True)
    (output/"provenance/evaluation_snapshot.json").write_text(json.dumps(snapshot))
    with pytest.raises(ValueError, match="different input/settings"):
        with evaluation_output_lock(output, dict(snapshot, snapshot_id="two")):
            pass
    with pytest.raises(ValueError, match="separate output roots"):
        with evaluation_output_lock(output, dict(snapshot, coverage_policy="complete")):
            pass
    fig = plt.figure()
    with evaluation_figure_context("PROVISIONAL 2/3"):
        with _coverage_caption(fig):
            assert fig.texts[0].get_text() == "PROVISIONAL 2/3"
        assert not fig.texts
    with _coverage_caption(fig) as active:
        assert not active and not fig.texts
    plt.close(fig)


@pytest.mark.e2e
@pytest.mark.parametrize("scope", ["coverage", "replot", "empty"])
def test_actual_post_eval_cli_from_sampler_written_bundles(tmp_path, scope):
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    env["PYTHONPATH"] = os.pathsep.join((str(repo/"tests/stubs"), str(repo), str(repo/"tests/helpers")))
    completed = subprocess.run([sys.executable, str(repo/"tests/helpers/partial_post_eval_runner.py"), str(tmp_path), scope],
        cwd=repo, env=env, capture_output=True, text=True, timeout=150)
    assert completed.returncode == 0, completed.stdout+completed.stderr
    assert (tmp_path/"complete.json").is_file()


def test_output_lock_rejects_cross_stage_reuse(tmp_path):
    root = tmp_path / 'saved-report'
    final = dict(snapshot_id='a', coverage_policy='complete', evaluation_options={})
    daps = dict(snapshot_id='b', coverage_policy='complete', evaluation_options={'stage': 'daps'})
    with evaluation_output_lock(root, final):
        pass
    with pytest.raises(ValueError, match='DAPS and final evaluations'):
        with evaluation_output_lock(root, daps):
            pass


def test_daps_snapshot_transforms_one_bundle_before_loading_next(tmp_path):
    """Prevent complete DAPS materialization from holding both entire populations."""
    import gc
    import weakref
    units = _campaign(tmp_path)
    _publish(tmp_path, units[0])
    _publish(tmp_path, units[1])
    _publish(tmp_path, units[2])
    original_y_refs = []

    def replace_with_stage(path, bundle):
        if original_y_refs:
            gc.collect()
            assert original_y_refs[-1]() is None, "previous canonical endpoint still retained"
        original_y_refs.append(weakref.ref(bundle["samples"]["y"]))
        samples = {key: value.clone() if torch.is_tensor(value) else value
                   for key, value in bundle["samples"].items()}
        samples["y"].add_(1)
        return dict(bundle, samples=samples), [{"path": str(path), "sha256": "handoff"}]

    loaded, collection, snapshot = load_post_eval_snapshot(
        tmp_path, bundle_transform=replace_with_stage,
        options={"stage": "daps"},
    )
    assert collection["sample_count"] == 3
    assert len(original_y_refs) == 3
    assert all(ref() is None for ref in original_y_refs)
    assert all(row["daps_handoffs"][0]["sha256"] == "handoff"
               for row in snapshot["bundles"])
    for path, bundle in loaded:
        on_disk = load_inference_bundle(path)
        assert torch.equal(bundle["samples"]["y"], on_disk["samples"]["y"] + 1)
