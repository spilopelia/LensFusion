"""Connected CPU observation workflow, including saved-config recovery."""
from pathlib import Path
import os
import subprocess
import sys

import pytest

REPO=Path(__file__).resolve().parents[1]


@pytest.mark.e2e
def test_pointwise_literature_precompute_both_evaluation_and_rebuild(tmp_path):
    env=dict(os.environ, MPLBACKEND='Agg', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMBA_DISABLE_JIT='1')
    env['PYTHONPATH']=os.pathsep.join([str(REPO/'tests/stubs'),str(REPO),env.get('PYTHONPATH','')])
    result=subprocess.run([sys.executable,str(REPO/'tests/helpers/observation_literature_pipeline_runner.py'),str(tmp_path)],
        cwd=REPO,env=env,capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert (tmp_path/'complete.txt').read_text()=='ok\n'
