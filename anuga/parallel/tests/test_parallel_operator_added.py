"""Unified mode sees an operator added part way through a parallel run (#631).

On a GPU it ran on old values. On a CPU build the results agree in any case, so
there it is the checks of 'host' and 'batched' that matter.

See run_parallel_operator_added.py for the set-up.
"""
import os
import platform
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip('mpi4py')

run_filename = os.path.join(os.path.dirname(__file__), 'run_parallel_operator_added.py')


def _mpi_prefix(np):
    cmd = ['mpiexec', '-np', str(np)]
    if platform.system() == 'Windows':
        return cmd
    probe = subprocess.run(cmd + ['--oversubscribe', 'echo'], capture_output=True)
    if probe.returncode == 0:
        cmd.append('--oversubscribe')
    return cmd


def _run(mode, late, folder):
    outfile = folder / mode
    done = subprocess.run(_mpi_prefix(2) + [sys.executable, run_filename, mode, late, str(outfile)],
                          env=dict(os.environ, OMP_NUM_THREADS='1'), cwd=folder,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return [np.load(f'{outfile}.{rank}.npz') for rank in range(2)]


@pytest.mark.slow
@pytest.mark.parametrize('late', ['source', 'culvert'])
def test_operator_added_during_a_run_across_ranks(late, tmp_path):
    legacy = _run('legacy', late, tmp_path)
    unified = _run('unified', late, tmp_path)
    for rank in range(2):
        np.testing.assert_allclose(unified[rank]['state'], legacy[rank]['state'], atol=1e-9)
        # The source is on rank 0 only, but both ranks must take the host path.
        assert bool(unified[rank]['host']) == (late == 'source')
        assert unified[rank]['batched'] == unified[rank]['held']
    if late == 'culvert':
        flows = sum(r['flows'] for r in legacy)
        assert flows.min() > 1.0
        assert sum(r['flows'] for r in unified) == pytest.approx(flows, rel=1e-9)
        assert all(r['held'] == 2 for r in unified)      # both ranks hold both
