import json
from pathlib import Path

import pytest

from utils.post_eval_artifacts import (
    POST_EVAL_ARTIFACT_MANIFEST_RELATIVE,
    POST_EVAL_IN_PROGRESS_RELATIVE,
    PostEvalArtifactSnapshot,
    PostEvalArtifactTracker,
)
from utils.post_eval_legacy_migration import discover_pre_manifest_generation
from utils.post_eval_transition_migrations import discover_manifest_transition_radial_gap


def _write(path: Path, payload: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _manifest_payload(root: Path):
    return json.loads((root / POST_EVAL_ARTIFACT_MANIFEST_RELATIVE).read_text())


def test_legacy_bootstrap_recognizes_newest_pre_manifest_layout_without_claiming_manual_files(tmp_path):
    current = _write(tmp_path / "report" / "png" / "mock5000_robustness_overview.png", b"current")
    current_pdf = _write(tmp_path / "report" / "pdf" / "mock5000_robustness_overview.pdf", b"pdf")
    qc = _write(
        tmp_path / "supplementary" / "qc" / "primary" / "joint_recovery" / "png" / "collection_000.png",
        b"qc",
    )
    radial = _write(
        tmp_path / "supplementary" / "radial" / "png" / "kappa_curve_distance_by_r50.png",
        b"radial",
    )
    manual = _write(
        tmp_path / "supplementary" / "qc" / "primary" / "joint_recovery" / "manual_note.png",
        b"manual",
    )
    legacy = _write(tmp_path / "diagnostics" / "legacy" / "historical.png", b"legacy")

    snapshot = discover_pre_manifest_generation(tmp_path)
    assert current.relative_to(tmp_path).as_posix() in snapshot.artifacts
    assert current_pdf.relative_to(tmp_path).as_posix() in snapshot.artifacts
    assert qc.relative_to(tmp_path).as_posix() in snapshot.artifacts
    assert radial.relative_to(tmp_path).as_posix() in snapshot.artifacts
    assert manual.relative_to(tmp_path).as_posix() not in snapshot.artifacts
    assert legacy.relative_to(tmp_path).as_posix() not in snapshot.artifacts
    assert "supplementary/qc/primary/joint_recovery" in snapshot.scopes
    assert "supplementary/radial" in snapshot.scopes
    assert snapshot.source == "legacy_bootstrap_20260927_latent_structure_layout"


def test_relative_campaign_root_does_not_double_prefix_artifact_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    relative_root = Path("results/mock_campaign")
    artifact = _write(relative_root / "provenance" / "bundles_used.json", b"{}")

    tracker = PostEvalArtifactTracker.start(relative_root, generation_id="g-relative-root")
    assert tracker.record_file(artifact) == "provenance/bundles_used.json"
    # Recursive producer payload registration must use the same path semantics.
    tracker.record_result({"same_artifact": artifact})
    tracker.record_scope(relative_root / "supplementary" / "qc" / "secondary" / "example")
    tracker.commit()

    payload = _manifest_payload(tmp_path / relative_root)
    assert [item["path"] for item in payload["artifacts"]] == ["provenance/bundles_used.json"]
    assert "supplementary/qc/secondary/example" in payload["managed_scopes"]


def test_manifest_transition_overlay_retires_only_known_radial_products(tmp_path):
    manifest = tmp_path / POST_EVAL_ARTIFACT_MANIFEST_RELATIVE
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "generation_id": "previous",
        "artifacts": [],
        "managed_scopes": [],
    }))
    generated = _write(
        tmp_path / "supplementary" / "radial" / "png" / "mock5000_kappa_curve_distance_vs_hlr.png",
        b"generated",
    )
    manual_png = _write(
        tmp_path / "supplementary" / "radial" / "png" / "manual_plot.png",
        b"manual-png",
    )
    manual_txt = _write(
        tmp_path / "supplementary" / "radial" / "notes.txt",
        b"manual-txt",
    )

    tracker = PostEvalArtifactTracker.start(
        tmp_path,
        ownership_overlay_discoverer=discover_manifest_transition_radial_gap,
        generation_id="repair",
    )
    result = tracker.commit()

    assert not generated.exists()
    assert manual_png.read_bytes() == b"manual-png"
    assert manual_txt.read_bytes() == b"manual-txt"
    archived = tmp_path / result["archive_root"] / "supplementary" / "radial" / "png" / generated.name
    assert archived.read_bytes() == b"generated"
    assert result["previous_source"] == "manifest+manifest_transition_radial_gap"


def test_same_generation_rerun_does_not_accumulate_archive_copies(tmp_path):
    path = _write(tmp_path / "report" / "png" / "mock5000_recovery_overview.png", b"v1")
    first = PostEvalArtifactTracker.start(tmp_path, legacy_discoverer=discover_pre_manifest_generation, generation_id="g1")
    first.record_file(path)
    first.commit()

    path.write_bytes(b"v2")
    second = PostEvalArtifactTracker.start(tmp_path, legacy_discoverer=discover_pre_manifest_generation, generation_id="g2")
    second.record_file(path)
    result = second.commit()

    assert result["archive_root"] is None
    assert not (tmp_path / "diagnostics" / "legacy" / "post_eval_retired").exists()
    payload = _manifest_payload(tmp_path)
    assert payload["generation_id"] == "g2"
    assert [item["path"] for item in payload["artifacts"]] == ["report/png/mock5000_recovery_overview.png"]


def test_removed_artifact_is_archived_only_after_commit(tmp_path):
    kept = _write(tmp_path / "report" / "png" / "kept.png", b"keep")
    stale = _write(tmp_path / "report" / "png" / "stale.png", b"stale")
    previous = PostEvalArtifactSnapshot(
        artifacts={
            "report/png/kept.png": "figure",
            "report/png/stale.png": "figure",
        },
        source="test",
    )
    tracker = PostEvalArtifactTracker(tmp_path, previous, previous_source="test", generation_id="g-retire")
    tracker.record_file(kept)

    # Merely constructing/rendering a generation performs no cleanup.
    assert stale.is_file()
    result = tracker.commit()
    assert not stale.exists()
    archived = tmp_path / result["archive_root"] / "report" / "png" / "stale.png"
    assert archived.read_bytes() == b"stale"


def test_renamed_artifact_archives_old_and_keeps_new(tmp_path):
    old = _write(tmp_path / "supplementary" / "fit" / "png" / "old_name.png", b"old")
    new = _write(tmp_path / "supplementary" / "fit" / "png" / "new_name.png", b"new")
    previous = PostEvalArtifactSnapshot(
        artifacts={"supplementary/fit/png/old_name.png": "figure"},
        scopes=frozenset({"supplementary/fit"}),
        source="test",
    )
    tracker = PostEvalArtifactTracker(tmp_path, previous, previous_source="test", generation_id="g-rename")
    tracker.record_file(new)
    result = tracker.commit()

    assert new.read_bytes() == b"new"
    assert not old.exists()
    assert (tmp_path / result["archive_root"] / "supplementary" / "fit" / "png" / "old_name.png").read_bytes() == b"old"


def test_qc_page_count_can_shrink_without_glob_cleanup(tmp_path):
    scope = Path("supplementary/qc/primary/joint_recovery")
    old_pages = []
    for page in range(5):
        old_pages.append(_write(tmp_path / scope / "png" / f"collection_{page:03d}.png", str(page).encode()))
    previous = PostEvalArtifactSnapshot(
        artifacts={p.relative_to(tmp_path).as_posix(): "figure" for p in old_pages},
        scopes=frozenset({scope.as_posix()}),
        source="test",
    )
    tracker = PostEvalArtifactTracker(tmp_path, previous, previous_source="test", generation_id="g-pages")
    for page in range(3):
        old_pages[page].write_bytes(b"new")
        tracker.record_file(old_pages[page])
    result = tracker.commit()

    assert all(old_pages[i].is_file() for i in range(3))
    assert not old_pages[3].exists() and not old_pages[4].exists()
    retired_root = tmp_path / result["archive_root"] / scope / "png"
    assert (retired_root / "collection_003.png").is_file()
    assert (retired_root / "collection_004.png").is_file()


def test_disappearing_scope_retires_only_owned_files_and_preserves_manual_content_in_place(tmp_path):
    scope = Path("supplementary/qc/secondary/old_category")
    generated = _write(tmp_path / scope / "png" / "collection_000.png", b"generated")
    manual = _write(tmp_path / scope / "manual_note.txt", b"manual")
    previous = PostEvalArtifactSnapshot(
        artifacts={generated.relative_to(tmp_path).as_posix(): "figure"},
        scopes=frozenset({scope.as_posix()}),
        source="test",
    )
    tracker = PostEvalArtifactTracker(tmp_path, previous, previous_source="test", generation_id="g-scope")
    result = tracker.commit()

    assert (tmp_path / scope).exists()
    assert manual.read_bytes() == b"manual"
    assert not generated.exists()
    archived_file = tmp_path / result["archive_root"] / scope / "png" / "collection_000.png"
    assert archived_file.read_bytes() == b"generated"
    scope_record = next(item for item in result["retired_scopes"] if item["path"] == scope.as_posix())
    assert scope_record["status"] == "preserved_non_owned_content"


def test_unknown_file_inside_active_scope_is_never_swept(tmp_path):
    scope = Path("supplementary/qc/primary/joint_recovery")
    generated = _write(tmp_path / scope / "png" / "collection_000.png", b"generated")
    manual = _write(tmp_path / scope / "manual_note.txt", b"manual")
    previous = PostEvalArtifactSnapshot(
        artifacts={generated.relative_to(tmp_path).as_posix(): "figure"},
        scopes=frozenset({scope.as_posix()}),
        source="test",
    )
    generated.write_bytes(b"new")
    tracker = PostEvalArtifactTracker(tmp_path, previous, previous_source="test", generation_id="g-active")
    tracker.record_file(generated)
    tracker.commit()
    assert manual.read_bytes() == b"manual"


def test_no_commit_leaves_previous_artifacts_and_manifest_untouched(tmp_path):
    old = _write(tmp_path / "report" / "png" / "old.png", b"old")
    manifest = tmp_path / POST_EVAL_ARTIFACT_MANIFEST_RELATIVE
    manifest.parent.mkdir(parents=True, exist_ok=True)
    original = {
        "schema_version": 1,
        "generation_id": "previous",
        "artifacts": [{"path": "report/png/old.png", "kind": "figure"}],
        "managed_scopes": [],
    }
    manifest.write_text(json.dumps(original))

    tracker = PostEvalArtifactTracker.start(tmp_path, legacy_discoverer=discover_pre_manifest_generation, generation_id="new")
    # Simulate a failed post-eval by never calling commit().
    assert old.is_file()
    assert json.loads(manifest.read_text())["generation_id"] == "previous"
    assert tracker.previous_source == "manifest"
    assert (tmp_path / POST_EVAL_IN_PROGRESS_RELATIVE).is_file()


def test_next_start_recovers_only_explicitly_journaled_orphans_from_failed_generation(tmp_path):
    previous_file = _write(tmp_path / "report" / "png" / "previous.png", b"previous")
    manifest = tmp_path / POST_EVAL_ARTIFACT_MANIFEST_RELATIVE
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "generation_id": "previous",
        "artifacts": [{"path": "report/png/previous.png", "kind": "figure"}],
        "managed_scopes": [],
    }))

    failed = PostEvalArtifactTracker.start(tmp_path, generation_id="failed")
    orphan = _write(tmp_path / "supplementary" / "fit" / "png" / "new_failed.png", b"orphan")
    failed.record_file(orphan)
    # A manual file created in the same directory is not journaled and must not
    # be inferred as owned by the failed generation.
    manual = _write(tmp_path / "supplementary" / "fit" / "manual_note.txt", b"manual")
    # Simulate an interrupted run: no commit().

    next_tracker = PostEvalArtifactTracker.start(tmp_path, generation_id="next")
    recovery = next_tracker.incomplete_recovery
    assert recovery["detected"] is True
    assert recovery["generation_id"] == "failed"
    assert not orphan.exists()
    assert manual.read_bytes() == b"manual"
    assert previous_file.read_bytes() == b"previous"
    archived = tmp_path / recovery["archive_root"] / "supplementary" / "fit" / "png" / "new_failed.png"
    assert archived.read_bytes() == b"orphan"


def test_successful_commit_removes_in_progress_journal(tmp_path):
    tracker = PostEvalArtifactTracker.start(tmp_path, generation_id="g-clean")
    assert (tmp_path / POST_EVAL_IN_PROGRESS_RELATIVE).is_file()
    tracker.commit()
    assert not (tmp_path / POST_EVAL_IN_PROGRESS_RELATIVE).exists()


def test_manifest_presence_bypasses_legacy_discovery(tmp_path):
    manifest = tmp_path / POST_EVAL_ARTIFACT_MANIFEST_RELATIVE
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "generation_id": "previous",
        "artifacts": [],
        "managed_scopes": [],
    }))

    def should_not_run(_root):
        raise AssertionError("legacy discovery must be bypassed after manifest creation")

    tracker = PostEvalArtifactTracker.start(tmp_path, legacy_discoverer=should_not_run, generation_id="new")
    assert tracker.previous_source == "manifest"


def test_manifest_rejects_out_of_root_and_legacy_owned_paths(tmp_path):
    manifest = tmp_path / POST_EVAL_ARTIFACT_MANIFEST_RELATIVE
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "generation_id": "bad",
        "artifacts": [{"path": "../outside.txt", "kind": "artifact"}],
        "managed_scopes": [],
    }))
    with pytest.raises(ValueError, match="invalid post-eval artifact path"):
        PostEvalArtifactTracker.start(tmp_path, generation_id="new")

    manifest.write_text(json.dumps({
        "schema_version": 1,
        "generation_id": "bad",
        "artifacts": [{"path": "diagnostics/legacy/do_not_manage.png", "kind": "figure"}],
        "managed_scopes": [],
    }))
    with pytest.raises(ValueError, match="never post-eval-managed"):
        PostEvalArtifactTracker.start(tmp_path, generation_id="new")


def test_nonfatal_scope_preservation_carries_previous_files_forward(tmp_path):
    scope = Path("supplementary/qc/ranked")
    old = _write(tmp_path / scope / "png" / "global_joint_joint_chi2_ranked_grid_page_000_jitter_0.png", b"old")
    previous = PostEvalArtifactSnapshot(
        artifacts={old.relative_to(tmp_path).as_posix(): "figure"},
        scopes=frozenset({scope.as_posix()}),
        source="test",
    )
    tracker = PostEvalArtifactTracker(tmp_path, previous, previous_source="test", generation_id="g-preserve")
    tracker.preserve_previous_prefix(scope)
    result = tracker.commit()

    assert result["archive_root"] is None
    assert old.is_file()
    payload = _manifest_payload(tmp_path)
    assert any(item["path"] == old.relative_to(tmp_path).as_posix() for item in payload["artifacts"])


def test_nonfatal_scope_preservation_does_not_republish_missing_previous_files(tmp_path):
    scope = Path("supplementary/qc/ranked")
    relative = scope / "png" / "missing.png"
    previous = PostEvalArtifactSnapshot(
        artifacts={relative.as_posix(): "figure"},
        scopes=frozenset({scope.as_posix()}),
        source="test",
    )
    tracker = PostEvalArtifactTracker(
        tmp_path,
        previous,
        previous_source="test",
        generation_id="g-preserve-missing",
    )
    tracker.preserve_previous_prefix(scope)
    tracker.commit()

    payload = _manifest_payload(tmp_path)
    assert all(item["path"] != relative.as_posix() for item in payload["artifacts"])
    assert scope.as_posix() not in payload["managed_scopes"]


def test_paired_png_registration_also_owns_existing_pdf(tmp_path):
    png = _write(tmp_path / "supplementary" / "fit" / "png" / "figure.png", b"png")
    pdf = _write(tmp_path / "supplementary" / "fit" / "pdf" / "figure.pdf", b"pdf")
    tracker = PostEvalArtifactTracker(tmp_path, PostEvalArtifactSnapshot(source="empty"), previous_source="empty", generation_id="g-pair")
    tracker.record_file(png)
    tracker.commit()
    paths = {item["path"] for item in _manifest_payload(tmp_path)["artifacts"]}
    assert png.relative_to(tmp_path).as_posix() in paths
    assert pdf.relative_to(tmp_path).as_posix() in paths
