"""Flow through an Internal_boundary_operator split across two ranks (#603).

It must settle, and agree with one process.
See run_parallel_internal_boundary.py for the set-up.
"""
import os
import platform
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip('mpi4py')

run_filename = os.path.join(os.path.dirname(__file__), 'run_parallel_internal_boundary.py')


def _mpi_prefix(np):
    cmd = ['mpiexec', '-np', str(np)]
    if platform.system() == 'Windows':
        return cmd
    probe = subprocess.run(cmd + ['--oversubscribe', 'echo'], capture_output=True)
    if probe.returncode == 0:
        cmd.append('--oversubscribe')
    return cmd


def _run(prefix, folder, name):
    outfile = folder / name
    done = subprocess.run(prefix + [sys.executable, run_filename, str(outfile)],
                          env=dict(os.environ, OMP_NUM_THREADS='1'), cwd=folder,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    result = np.loadtxt(outfile)
    return result[0], result[1:]


@pytest.mark.slow
def test_split_structure_settles_and_matches_one_process(tmp_path):
    _, serial = _run([], tmp_path, 'serial.txt')
    split, parallel = _run(_mpi_prefix(2), tmp_path, 'parallel.txt')
    assert split
    assert parallel[-25:] == pytest.approx(60.0, rel=0.05)
    assert parallel == pytest.approx(serial, abs=0.6)      # 1% of the inflow
