"""Production-path E2E gates for lens-light regularizer candidates."""

from pathlib import Path
import os
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "tests" / "helpers" / "lens_light_candidate_production_e2e_runner.py"
TEST_STUBS = REPO_ROOT / "tests" / "stubs"


def _run_scenario(tmp_path, scenario, timeout):
    output_dir = tmp_path / f"lens_light_candidate_production_e2e_{scenario}"
    log_path = tmp_path / f"lens_light_candidate_production_e2e_{scenario}.log"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        value
        for value in (
            str(TEST_STUBS),
            str(REPO_ROOT),
            env.get("PYTHONPATH", ""),
        )
        if value
    )
    env.setdefault("TERM", "dumb")
    command = [sys.executable, str(RUNNER), str(output_dir)]
    if scenario != "observation":
        command.append(scenario)
    with log_path.open("w", encoding="utf-8") as log_handle:
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=env,
            text=True,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    if completed.returncode != 0:
        pytest.fail(
            f"Lens-light candidate production-path E2E failed for {scenario}\n"
            + log_path.read_text(encoding="utf-8", errors="replace")
        )
    return output_dir


@pytest.mark.e2e
def test_temporal_handoff_candidate_runs_real_operator_daps_pnpdm_and_raw_trajectory(tmp_path):
    output_dir = _run_scenario(tmp_path, "observation", 120)
    assert (
        output_dir / "lens_light_candidate_production_e2e_complete.txt"
    ).read_text() == "ok\n"


@pytest.mark.e2e
def test_asymmetric_temporal_candidate_runs_real_operator_and_updates_outer_state(tmp_path):
    output_dir = _run_scenario(tmp_path, "asymmetric", 150)
    assert (
        output_dir / "lens_light_candidate_production_e2e_complete.txt"
    ).read_text() == "ok\n"


@pytest.mark.e2e
def test_mock_baseline_candidate_runs_real_synthetic_mask_builder_and_daps(tmp_path):
    output_dir = _run_scenario(tmp_path, "mock", 90)
    assert (
        output_dir / "mock_lens_light_candidate_production_e2e_complete.txt"
    ).read_text() == "ok\n"
