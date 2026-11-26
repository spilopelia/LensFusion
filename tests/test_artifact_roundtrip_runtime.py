"""Short production sampler / persisted-bundle / evaluator/trajectory linkage."""
from pathlib import Path
import os
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "tests/helpers/artifact_roundtrip_runner.py"


@pytest.mark.e2e
@pytest.mark.parametrize("kind,record", [
    ("mock", False), ("mock", True),
    pytest.param("observation", False, marks=(
        pytest.mark.slow_e2e,
        pytest.mark.skipif(os.environ.get("RUN_SLOW_OBSERVATION_E2E") != "1",
                           reason="set RUN_SLOW_OBSERVATION_E2E=1 for full observation rendering"),
    )),
    pytest.param("observation", True, marks=(
        pytest.mark.slow_e2e,
        pytest.mark.skipif(os.environ.get("RUN_SLOW_OBSERVATION_E2E") != "1",
                           reason="set RUN_SLOW_OBSERVATION_E2E=1 for full observation rendering"),
    )),
])
def test_cpu_sampler_saved_artifact_reaches_consumers(tmp_path, kind, record):
    destination = tmp_path / f"{kind}_{int(record)}"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((
        str(ROOT / "tests/stubs"), str(ROOT), env.get("PYTHONPATH", "")))
    process = subprocess.run(
        [sys.executable, str(RUNNER), str(destination), kind, str(record).lower()],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=(180 if kind == "observation" else 90),
    )
    assert process.returncode == 0, f"stdout:\n{process.stdout}\nstderr:\n{process.stderr}"
    assert (destination / "complete.json").is_file()
