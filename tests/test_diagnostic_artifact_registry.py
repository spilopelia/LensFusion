from pathlib import Path
import json

import torch
import pytest

from utils.diagnostic_artifacts import DiagnosticArtifactRegistry, fingerprint_payload


def test_registry_deduplicates_identical_payload_but_keeps_requests(tmp_path):
    registry = DiagnosticArtifactRegistry(tmp_path / "diagnostics")
    payload = {"image": torch.arange(16).reshape(1, 1, 4, 4), "radius": 8.0}
    fp = fingerprint_payload(payload)

    first, render_first = registry.reserve(
        kind="regularizers/mask_geometry",
        diagnostic_id="arc_clump",
        fingerprint=fp,
        request={"run": 0, "sample_index": 0},
    )
    first.parent.mkdir(parents=True, exist_ok=True)
    first.write_bytes(b"png")
    second, render_second = registry.reserve(
        kind="regularizers/mask_geometry",
        diagnostic_id="arc_clump",
        fingerprint=fp,
        request={"run": 1, "sample_index": 0},
    )

    assert first != second
    assert first == tmp_path / "diagnostics" / "regularizers" / "arc_clump" / "sample00000" / "run0000" / "mask_geometry.png"
    assert second == tmp_path / "diagnostics" / "regularizers" / "arc_clump" / "sample00000" / "run0001" / "mask_geometry.png"
    assert render_first is True
    assert render_second is False
    assert first.read_bytes() == second.read_bytes() == b"png"
    manifest = json.loads(registry.manifest_path.read_text())
    assert len(manifest["artifacts"]) == 1
    assert manifest["artifacts"][0]["requests"] == [
        {"run": 0, "sample_index": 0},
        {"run": 1, "sample_index": 0},
    ]



def test_registry_shared_regularizer_scope_uses_one_human_alias(tmp_path):
    registry = DiagnosticArtifactRegistry(tmp_path / "diagnostics")
    payload = {"image": torch.arange(16).reshape(1, 1, 4, 4), "radius": 8.0}
    fp = fingerprint_payload(payload)

    first, render_first = registry.reserve(
        kind="regularizers/mask_geometry",
        diagnostic_id="clump_arc",
        fingerprint=fp,
        request={"scope": "shared", "sample_index": 0, "data_name": "fits_observation"},
    )
    first.write_bytes(b"png")
    second, render_second = registry.reserve(
        kind="regularizers/mask_geometry",
        diagnostic_id="clump_arc",
        fingerprint=fp,
        request={"scope": "shared", "sample_index": 1, "data_name": "fits_observation"},
    )

    expected = (
        tmp_path / "diagnostics" / "regularizers" / "clump_arc" / "shared" / "mask_geometry.png"
    )
    assert first == second == expected
    assert render_first is True
    assert render_second is False
    assert expected.read_bytes() == b"png"
    assert not (tmp_path / "diagnostics" / "regularizers" / "clump_arc" / "sample00000").exists()
    manifest = json.loads(registry.manifest_path.read_text())
    assert len(manifest["artifacts"]) == 1
    assert [r["sample_index"] for r in manifest["artifacts"][0]["requests"]] == [0, 1]
    assert all(r["scope"] == "shared" for r in manifest["artifacts"][0]["requests"])

def test_registry_keeps_distinct_diagnostic_ids_and_changed_payloads(tmp_path):
    registry = DiagnosticArtifactRegistry(tmp_path / "diagnostics")
    fp_a = fingerprint_payload(torch.zeros(1, 1, 4, 4))
    fp_b = fingerprint_payload(torch.ones(1, 1, 4, 4))
    p1, _ = registry.reserve(kind="regularizers", diagnostic_id="clump", fingerprint=fp_a)
    p2, _ = registry.reserve(kind="regularizers", diagnostic_id="hole", fingerprint=fp_a)
    p3, _ = registry.reserve(kind="regularizers", diagnostic_id="clump", fingerprint=fp_b)
    assert len({p1, p2, p3}) == 3


def test_registry_records_full_stage_inactive_reason(tmp_path):
    registry = DiagnosticArtifactRegistry(tmp_path / "diagnostics")
    registry.record_regularizer_status(
        diagnostic_id="source_swap",
        diagnostic_key="source_3_source_lens_light_swap",
        status="inactive",
        reason="full-stage external source likelihood ownership",
        stage="daps",
    )
    manifest = json.loads(registry.manifest_path.read_text())
    assert manifest["regularizers"] == [{
        "diagnostic_id": "source_swap",
        "diag_key": "source_3_source_lens_light_swap",
        "status": "inactive",
        "reason": "full-stage external source likelihood ownership",
        "stage": "daps",
    }]


def test_registry_representative_sample_path_deduplicates_without_aliases(tmp_path):
    registry = DiagnosticArtifactRegistry(tmp_path / "diagnostics")
    fp = fingerprint_payload({"image": torch.arange(9).reshape(1, 1, 3, 3)})
    first, render_first = registry.reserve(
        kind="synthetic_lensed_source_masks",
        diagnostic_id="mask_geometry",
        fingerprint=fp,
        request={"sample_id": "replay_0000"},
        representative_sample_id="replay_0000",
    )
    first.write_bytes(b"png")
    second, render_second = registry.reserve(
        kind="synthetic_lensed_source_masks",
        diagnostic_id="mask_geometry",
        fingerprint=fp,
        request={"sample_id": "replay_0001"},
        representative_sample_id="replay_0001",
    )
    assert render_first is True
    assert render_second is False
    assert second == first
    assert first.relative_to(registry.root) == Path(
        "synthetic_lensed_source_masks/replay_0000/mask_geometry.png"
    )
    assert not (registry.root / "synthetic_lensed_source_masks/replay_0001").exists()
    manifest = json.loads(registry.manifest_path.read_text())
    entry = manifest["artifacts"][0]
    assert entry["requests"] == [
        {"sample_id": "replay_0000"},
        {"sample_id": "replay_0001"},
    ]
    assert entry.get("aliases", []) == []


def test_registry_regularizer_status_identity_uses_machine_diag_key(tmp_path):
    registry = DiagnosticArtifactRegistry(tmp_path / "diagnostics")
    registry.record_regularizer_status(
        diagnostic_id="hole_arc",
        diagnostic_key="image_plane_1_lens_light_arc_clump_suppression",
        stage="daps",
        status="active",
    )
    registry.record_regularizer_status(
        diagnostic_id="hole_arc",
        diagnostic_key="image_plane_2_lens_light_arc_clump_suppression",
        stage="daps",
        status="inactive",
        reason="stage_weight is zero",
    )
    manifest = json.loads(registry.manifest_path.read_text())
    assert len(manifest["regularizers"]) == 2
    assert {entry["diag_key"] for entry in manifest["regularizers"]} == {
        "image_plane_1_lens_light_arc_clump_suppression",
        "image_plane_2_lens_light_arc_clump_suppression",
    }
    assert {entry["diagnostic_id"] for entry in manifest["regularizers"]} == {"hole_arc"}


def test_shared_regularizer_artifact_deduplicates_across_distinct_machine_entries(tmp_path):
    registry = DiagnosticArtifactRegistry(tmp_path / "diagnostics")
    fingerprint = fingerprint_payload(torch.ones(1, 1, 4, 4))
    first, render_first = registry.reserve(
        kind="regularizers/mask_geometry",
        diagnostic_id="hole_arc",
        fingerprint=fingerprint,
        request={
            "scope": "shared",
            "sample_index": 0,
            "diag_key": "image_plane_1_lens_light_arc_clump_suppression",
        },
    )
    assert render_first
    first.write_bytes(b"png")
    second, render_second = registry.reserve(
        kind="regularizers/mask_geometry",
        diagnostic_id="hole_arc",
        fingerprint=fingerprint,
        request={
            "scope": "shared",
            "sample_index": 0,
            "diag_key": "image_plane_2_lens_light_arc_clump_suppression",
        },
    )
    assert second == first
    assert not render_second
    assert first == (
        tmp_path / "diagnostics" / "regularizers" / "hole_arc" / "shared" / "mask_geometry.png"
    )
    manifest = json.loads(registry.manifest_path.read_text())
    assert len(manifest["artifacts"]) == 1
    assert {request["diag_key"] for request in manifest["artifacts"][0]["requests"]} == {
        "image_plane_1_lens_light_arc_clump_suppression",
        "image_plane_2_lens_light_arc_clump_suppression",
    }


def test_regularizer_alias_collision_archives_stale_scope_and_reuses_human_alias(tmp_path):
    registry = DiagnosticArtifactRegistry(tmp_path / "diagnostics")
    first_fp = fingerprint_payload(torch.zeros(1, 1, 4, 4))
    second_fp = fingerprint_payload(torch.ones(1, 1, 4, 4))
    first, render = registry.reserve(
        kind="regularizers/source_backprojection_final",
        diagnostic_id="source_support",
        fingerprint=first_fp,
        request={"run": 0, "sample": 0, "stage": "daps"},
    )
    assert render
    first.write_bytes(b"old-png")

    second, render_second = registry.reserve(
        kind="regularizers/source_backprojection_final",
        diagnostic_id="source_support",
        fingerprint=second_fp,
        request={"run": 0, "sample": 0, "stage": "daps"},
    )
    assert second == first
    assert render_second is True
    assert not second.exists()
    second.write_bytes(b"new-png")

    archived = list((registry.root / "_legacy_content").glob("*/regularizers/source_support/sample00000/run0000/daps/final_backprojection.png"))
    assert len(archived) == 1
    assert archived[0].read_bytes() == b"old-png"
    assert second.read_bytes() == b"new-png"
    manifest = json.loads(registry.manifest_path.read_text())
    assert len(manifest["artifacts"]) == 1
    assert manifest["artifacts"][0]["fingerprint"] == second_fp
    assert len(manifest["legacy_artifacts"]) == 1
    assert manifest["legacy_artifacts"][0]["fingerprint"] == first_fp
    assert manifest["legacy_artifacts"][0]["archive"]["reason"] == "diagnostic_alias_payload_changed"


def test_registry_uses_distinct_radial_geometry_and_profile_aliases(tmp_path):
    registry = DiagnosticArtifactRegistry(tmp_path / "diagnostics")
    request = {"run": 0, "sample": 3, "stage": "daps"}
    geometry_fp = fingerprint_payload({"kind": "geometry", "x": torch.arange(4)})
    profile_fp = fingerprint_payload({"kind": "profile", "x": torch.arange(4)})

    geometry, render_geometry = registry.reserve(
        kind="regularizers/lens_light_radial_geometry",
        diagnostic_id="clump_arc",
        fingerprint=geometry_fp,
        request=request,
    )
    profile, render_profile = registry.reserve(
        kind="regularizers/lens_light_radial_baseline",
        diagnostic_id="clump_arc",
        fingerprint=profile_fp,
        request=request,
    )

    assert render_geometry is True
    assert render_profile is True
    assert geometry.name == "radial_geometry.png"
    assert profile.name == "lens_light_radial_baseline.png"
    assert geometry.parent == profile.parent
    assert geometry != profile
