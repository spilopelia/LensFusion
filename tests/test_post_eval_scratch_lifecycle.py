"""Contract tests for post-evaluation's one disposable array workspace."""

import errno
import inspect
import json

import numpy as np

import pytest
import torch

import post_eval
from utils.post_eval_array_store import PostEvalArrayStore


def _run_stub_evaluation(tmp_path, monkeypatch, *, stage, coverage="complete"):
    root = tmp_path / "inference"
    root.mkdir(exist_ok=True)
    output = tmp_path / f"report_{stage}"
    snapshot = {
        "coverage_policy": coverage,
        "snapshot_id": f"test-{stage}-{coverage}",
        "evaluation_options": {"stage": stage},
        "collection": {"sample_count": 2, "expected_sample_count": 4,
                       "chunk_count": 1, "expected_chunk_count": 2, "num_runs": 2},
    }
    monkeypatch.setattr(post_eval, "load_post_eval_snapshot",
                        lambda *args, **kwargs: ([], {"sample_count": 2}, snapshot))
    workspaces = []

    def evaluate(**kwargs):
        directory = kwargs["temporary_array_dir"]
        assert directory.is_dir()
        workspaces.append(directory)
        store = PostEvalArrayStore(directory, enabled=True)
        maps = store.concatenate("samples", [torch.ones(2, 1, 4, 4)], axis=0)
        assert maps.shape == (2, 1, 4, 4)
        # The real evaluator commits a report before returning compact metadata.
        report = kwargs["out_root"] / "report" / "complete.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({"stage": stage}))
        return {"output_root": str(kwargs["out_root"]), "stage": stage}

    monkeypatch.setattr(post_eval, "_evaluate_loaded_snapshot", evaluate)

    def run():
        return post_eval.post_eval_global(
            root=root, pattern=None, device=torch.device("cpu"), n_panel=1,
            measurement_mode="gt", chunk=2, sample_indices_txt=None,
            rank_jitter=0, global_filter_mode="er", hlr_filter_mode="all",
            discard_gt_hlr_below_arcsec=0.15, coverage=coverage,
            output_root=output, stage=stage,
        )

    return run, output, workspaces


@pytest.mark.parametrize("stage,coverage", [
    ("final", "complete"), ("daps", "complete"),
    ("final", "available"), ("daps", "available"),
])
def test_workspace_removed_after_successful_stage_evaluation(tmp_path, monkeypatch, stage, coverage):
    run, output, workspaces = _run_stub_evaluation(
        tmp_path, monkeypatch, stage=stage, coverage=coverage)
    result = run()
    assert result["stage"] == stage
    assert json.loads((output / "report" / "complete.json").read_text()) == {"stage": stage}
    assert len(workspaces) == 1
    assert not workspaces[0].exists()
    assert (output / "provenance" / "evaluation_snapshot.json").is_file()


@pytest.mark.parametrize("stage", ["final", "daps"])
def test_cleanup_failure_keeps_committed_report_and_success(tmp_path, monkeypatch, capsys, stage):
    run, output, workspaces = _run_stub_evaluation(tmp_path, monkeypatch, stage=stage)
    original_remove = post_eval.shutil.rmtree

    def blocked_cleanup(directory, *args, **kwargs):
        if ".post_eval_array_work." in str(directory):
            raise OSError(errno.ENOTEMPTY, "Directory not empty", str(directory))
        return original_remove(directory, *args, **kwargs)

    monkeypatch.setattr(post_eval.shutil, "rmtree", blocked_cleanup)
    result = run()
    assert result["stage"] == stage
    assert (output / "report" / "complete.json").exists()
    assert workspaces[0].exists()  # reported, not misclassified as numerical failure
    assert "[post_eval scratch warning]" in capsys.readouterr().err


def test_restart_cleans_abandoned_workspace_with_one_rule(tmp_path):
    output = tmp_path / "post_eval"
    output.mkdir()
    prefix = f".{output.name}.post_eval_array_work"
    legacy = tmp_path / prefix
    legacy.mkdir()
    (legacy / "orphan.npy").write_bytes(b"orphan")
    abandoned = tmp_path / (prefix + ".interrupted")
    abandoned.mkdir()
    (abandoned / "orphan.npy").write_bytes(b"orphan")
    unrelated = tmp_path / ".other_output.post_eval_array_work.interrupted"
    unrelated.mkdir()

    with post_eval._post_eval_array_workspace(output) as current:
        assert current.is_dir()
        assert current != abandoned and current != legacy
        assert not abandoned.exists() and not legacy.exists()
        assert unrelated.is_dir()
        (current / "partial.npy").write_bytes(b"working")
    assert not current.exists()

    with post_eval._post_eval_array_workspace(output) as restarted:
        assert restarted != current
        assert restarted.is_dir()
    assert not restarted.exists()


def test_stale_cleanup_failure_does_not_block_a_new_workspace(tmp_path, monkeypatch, capsys):
    output = tmp_path / "post_eval"
    output.mkdir()
    stale = tmp_path / f".{output.name}.post_eval_array_work.abandoned"
    stale.mkdir()
    original_remove = post_eval.shutil.rmtree

    def blocked_stale(directory, *args, **kwargs):
        if directory == stale:
            raise OSError(errno.ENOTEMPTY, "Directory not empty", str(directory))
        return original_remove(directory, *args, **kwargs)

    monkeypatch.setattr(post_eval.shutil, "rmtree", blocked_stale)
    with post_eval._post_eval_array_workspace(output) as fresh:
        assert fresh.is_dir() and fresh != stale
    assert stale.is_dir()  # residual scratch is reported but never reused
    assert not fresh.exists()
    assert str(stale) in capsys.readouterr().err


def test_cleanup_failure_does_not_override_scientific_exception(tmp_path, monkeypatch, capsys):
    output = tmp_path / "post_eval"
    output.mkdir()

    def blocked_cleanup(directory, *args, **kwargs):
        raise OSError(errno.ENOTEMPTY, "Directory not empty", str(directory))

    monkeypatch.setattr(post_eval.shutil, "rmtree", blocked_cleanup)
    with pytest.raises(ValueError, match="scientific failure"):
        with post_eval._post_eval_array_workspace(output) as directory:
            assert directory.is_dir()
            raise ValueError("scientific failure")
    assert "[post_eval scratch warning]" in capsys.readouterr().err


def test_population_evaluator_requires_managed_workspace():
    # A direct call must not silently construct a scratch directory outside
    # the evaluation lock, including for small sample collections.
    parameter = inspect.signature(post_eval._evaluate_loaded_snapshot).parameters[
        "temporary_array_dir"
    ]
    assert parameter.default is inspect.Parameter.empty


def test_file_backed_population_uses_one_writable_mapping(tmp_path, monkeypatch):
    original_open_memmap = np.lib.format.open_memmap
    calls = []

    def observed_open_memmap(path, *args, **kwargs):
        calls.append((str(path), kwargs.get("mode")))
        return original_open_memmap(path, *args, **kwargs)

    monkeypatch.setattr(np.lib.format, "open_memmap", observed_open_memmap)
    store = PostEvalArrayStore(tmp_path, enabled=True)
    pieces = [torch.arange(6, dtype=torch.float32).reshape(2, 3),
              torch.arange(6, 12, dtype=torch.float32).reshape(2, 3)]
    combined = store.concatenate("samples", pieces, axis=0)
    assert calls == [(str(tmp_path / "samples.npy"), "w+")]
    torch.testing.assert_close(combined, torch.cat(pieces, dim=0), rtol=0, atol=0)

    # Returned tensors remain writable and their changes reach the file.
    combined[0, 1] = 37.0
    assert np.load(tmp_path / "samples.npy", mmap_mode="r")[0, 1] == 37.0
    sorted_rows = store.reordered("samples", combined, [3, 2, 1, 0], axis=0)
    writable_calls = [call for call in calls if call[1] == "w+"]
    assert writable_calls == [
        (str(tmp_path / "samples.npy"), "w+"),
        (str(tmp_path / "samples_sorted.npy"), "w+"),
    ]
    torch.testing.assert_close(sorted_rows, combined[[3, 2, 1, 0]], rtol=0, atol=0)
