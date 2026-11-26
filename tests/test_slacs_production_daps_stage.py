"""Focused regression checks for retrospective SLACS DAPS report routing."""
from pathlib import Path
import json
import subprocess
import sys

import torch

from utils.production_report import _load_production_rebuild_cache_context


ROOT = Path(__file__).resolve().parents[1]


def test_stage_cache_paths_do_not_overlap(tmp_path):
    (tmp_path / "config.yaml").write_text("production:\n  enabled: true\n")
    final = tmp_path / "evaluation" / "evaluation_data.pt"
    daps = tmp_path / "evaluation" / "daps" / "evaluation_data.pt"
    daps.parent.mkdir(parents=True)
    torch.save({"marker": "final", "production_config": {"enabled": True}}, final)
    torch.save({"marker": "daps", "production_config": {"enabled": True}}, daps)
    assert _load_production_rebuild_cache_context(tmp_path, stage="final")[0]["marker"] == "final"
    assert _load_production_rebuild_cache_context(tmp_path, stage="daps")[0]["marker"] == "daps"


def test_cli_accepts_daps_and_both_without_running_inference(tmp_path):
    script = ROOT / "scripts" / "production" / "rebuild_existing_production.py"
    (tmp_path / "config.yaml").write_text("sampler:\n  sampling_mode: Both\n")
    for stage in ("final", "daps", "both"):
        result = subprocess.run(
            [sys.executable, str(script), str(tmp_path), "--dry-run", "--stage", stage, "--summary", "-"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "[DRY RUN]" in result.stdout


def test_notebooks_provide_stage_specific_inputs():
    review = json.loads((ROOT / "notebooks" / "production_review.ipynb").read_text())
    review_text = "\n".join("".join(c.get("source", [])) for c in review["cells"])
    assert "stage=STAGE" in review_text
    assert "PRODUCTION_DIR = RESULT_DIR / 'production'" in review_text
    assert "STAGE = NOTEBOOK_STAGE or" in review_text

    subhalo = json.loads((ROOT / "notebooks" / "production_subhalo_screen.ipynb").read_text())
    subhalo_text = "\n".join("".join(c.get("source", [])) for c in subhalo["cells"])
    assert 'STAGE = NOTEBOOK_STAGE or' in subhalo_text
    assert 'PRODUCTION_DIR = RESULT_ROOT / "production" / ("daps" if STAGE == "daps" else "")' in subhalo_text

    scalar = json.loads((ROOT / "notebooks" / "observation_paper_scalar_literature_comparisons_trim_top_20261119.ipynb").read_text())
    scalar_text = "\n".join("".join(c.get("source", [])) for c in scalar["cells"])
    assert "ANALYSIS_STAGE = 'final'" in scalar_text
    assert "root / PRODUCTION_REL / 'samples.tsv'" in scalar_text
    assert "stage_scalar_comparison.tsv" in scalar_text
    for i, cell in enumerate(scalar["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"scalar-cell-{i}", "exec")
