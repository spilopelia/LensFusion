from pathlib import Path

import numpy as np
import pytest
import torch

from utils.post_eval_figure_io import QC_PNG_MAX_EDGE_PIXELS, save_analytic_figure, save_qc_figure

from post_eval import _post_eval_output_dirs, _resolve_post_eval_root


def test_post_eval_output_dirs_separate_report_science_diagnostics_and_provenance(tmp_path):
    paths = _post_eval_output_dirs(tmp_path)

    assert paths["report"] == tmp_path / "report"
    assert paths["mass_calibration"] == tmp_path / "supplementary" / "structure" / "mass_calibration"
    assert paths["source_quality"] == tmp_path / "supplementary" / "source_quality"
    assert paths["fidelity"] == tmp_path / "supplementary" / "fidelity"
    assert paths["difficulty"] == tmp_path / "supplementary" / "difficulty"
    assert paths["source_degeneracy"] == tmp_path / "supplementary" / "source_degeneracy"
    assert paths["qc"] == tmp_path / "supplementary" / "qc"
    assert paths["ranked"] == tmp_path / "supplementary" / "qc" / "ranked"
    assert paths["evaluator"] == tmp_path / "diagnostics" / "evaluator"
    assert paths["diagnostics_mass"] == tmp_path / "diagnostics" / "mass"
    assert paths["legacy"] == tmp_path / "diagnostics" / "legacy"
    assert paths["provenance"] == tmp_path / "provenance"
    assert all(Path(path).is_dir() for path in paths.values())
    assert not (tmp_path / "diagnostics" / "legacy" / "pre_structure_format_cleanup").exists()


def test_post_eval_root_is_normalized_once_from_relative_launcher_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    relative = Path("results/mock_campaign")

    resolved = _resolve_post_eval_root(relative)

    assert resolved.is_absolute()
    assert resolved == (tmp_path / relative).resolve()


def test_post_eval_uses_manifest_lifecycle_instead_of_eager_cleanup():
    source = (Path(__file__).resolve().parents[1] / "post_eval.py").read_text(encoding="utf-8")

    assert "PostEvalArtifactTracker.start(" in source
    assert "legacy_discoverer=discover_pre_manifest_generation" in source
    assert "ownership_overlay_discoverer=discover_manifest_transition_radial_gap" in source
    assert "artifact_tracker.commit()" in source
    assert "_archive_pre_cleanup_root_outputs" not in source
    assert "_archive_pre_structure_format_cleanup_outputs" not in source
    assert "_clear_owned_ranked_qc_outputs" not in source


def test_post_eval_routes_aggregate_artifacts_to_owned_subdirectories():
    source = (Path(__file__).resolve().parents[1] / "post_eval.py").read_text(encoding="utf-8")

    assert 'out_dir=output_dirs["legacy"]' in source
    assert 'out_dir=output_dirs["mass_calibration"]' in source
    assert 'root=output_dirs["ranked"]' in source
    assert 'provenance_dir / "bundles_used.json"' in source
    assert 'output_dirs["evaluator"] / "eval.md"' in source
    assert 'evaluation_scope="selected"' in source
    assert 'compute_radial_structure=True' in source
    assert 'er_gt_arcsec=mock_report_metrics.get("er_gt")' in source
    assert 'er_selected_arcsec=mock_report_metrics.get("er_selected")' in source
    assert "kappa_radial_profile_error_selected" not in source
    assert 'manifest_path=output_dirs["diagnostics"] / "qc_manifest.tsv"' in source
    assert "mock_report_metrics = build_recovery_structure_metrics(mock_report_metrics)" in source
    assert "artifact_recorder=artifact_tracker.record_result" in source
    assert "artifact_tracker.record_result(mock_report_result)" in source
    assert "artifact_tracker.record_result(mock_qc_result)" in source


def test_qc_png_is_edge_capped_while_pdf_remains_primary(tmp_path):
    calls = []

    class FakeFigure:
        def get_size_inches(self):
            return (42.8, 40.0)

        def savefig(self, path, **kwargs):
            calls.append((Path(path), kwargs))

    path = tmp_path / "qc.png"
    png, pdf = save_qc_figure(FakeFigure(), path)
    assert Path(png) == path
    assert Path(pdf) == path.with_suffix(".pdf")
    png_kwargs = calls[0][1]
    assert png_kwargs["dpi"] <= 300
    assert png_kwargs["dpi"] * 42.8 <= QC_PNG_MAX_EDGE_PIXELS
    assert "dpi" not in calls[1][1]


def test_qc_figure_can_opt_into_local_png_pdf_subdirectories(tmp_path):
    calls = []

    class FakeFigure:
        def get_size_inches(self):
            return (10.0, 8.0)

        def savefig(self, path, **kwargs):
            calls.append(Path(path))

    png, pdf = save_qc_figure(
        FakeFigure(),
        tmp_path / "qc" / "collection_000.png",
        separate_format_dirs=True,
    )
    assert Path(png) == tmp_path / "qc" / "png" / "collection_000.png"
    assert Path(pdf) == tmp_path / "qc" / "pdf" / "collection_000.pdf"
    assert calls == [Path(png), Path(pdf)]


def test_analytic_figure_always_uses_local_png_pdf_subdirectories(tmp_path):
    calls = []

    class FakeFigure:
        def savefig(self, path, **kwargs):
            calls.append(Path(path))

    png, pdf = save_analytic_figure(FakeFigure(), tmp_path / "report" / "figure.png")
    assert Path(png) == tmp_path / "report" / "png" / "figure.png"
    assert Path(pdf) == tmp_path / "report" / "pdf" / "figure.pdf"
    assert calls == [Path(png), Path(pdf)]
