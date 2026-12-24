"""Culverts at a rank boundary conserve water in both compute modes.

Three faults are covered. The ranks beside a culvert kept using the water levels
from before it acted (unified). An inlet whose triangles were on two ranks was
written back from the averages of one of them (both modes). And ranks could
disagree on whether the operators run on the host.

See run_parallel_culvert_rank_boundary.py for the set-up.
"""
import os
import subprocess
import sys

import pytest

pytest.importorskip('mpi4py')

path = os.path.dirname(__file__)
run_filename = os.path.join(path, 'run_parallel_culvert_rank_boundary.py')


def _mpi_prefix(np):
    import platform
    cmd = ['mpiexec', '-np', str(np)]
    if platform.system() == 'Windows':
        return cmd
    probe = subprocess.run(cmd + ['--oversubscribe', 'echo'], capture_output=True)
    if probe.returncode == 0:
        cmd.append('--oversubscribe')
    return cmd


def _run(prefix, mode, case, cut, outfile):
    env = dict(os.environ, OMP_NUM_THREADS='2')
    result = subprocess.run(prefix + [sys.executable, run_filename, mode, case, cut, str(outfile)],
                            capture_output=True, text=True, timeout=300, env=env)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    n, cut, holds, v0, v1, flow = outfile.read_text().split()
    return int(n), cut, int(holds), float(v0), float(v1), float(flow)


@pytest.mark.slow
@pytest.mark.parametrize('mode', ['legacy', 'unified'])
@pytest.mark.parametrize('case', ['beside', 'split', 'host_op'])
def test_culvert_at_rank_boundary(mode, case, tmp_path):
    n, cut, holds, v0, v1, flow = _run(_mpi_prefix(2), mode, case, 'find', tmp_path / 'par.txt')
    seq = _run([], 'legacy', case, cut, tmp_path / 'seq.txt')

    assert n == 2 and seq[0] == 1
    assert holds == (2 if case == 'split' else 1)
    assert flow > 1.0
    assert v0 == pytest.approx(seq[3], rel=1e-12)
    assert v1 == pytest.approx(v0, rel=1e-12)
    assert flow == pytest.approx(seq[5], rel=1e-6)
