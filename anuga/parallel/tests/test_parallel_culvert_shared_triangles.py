"""Culverts split across ranks that share triangles must conserve water (#581).

Two ranks with two threads each: the fault needs more than one thread, and
together they stay within the four cores of a CI runner.

See run_parallel_culvert_shared_triangles.py for the set-up, and
anuga/structures/tests/test_culvert_shared_triangles.py for one process.
"""
import os
import subprocess
import sys

import pytest

pytest.importorskip('mpi4py')

path = os.path.dirname(__file__)
run_filename = os.path.join(path, 'run_parallel_culvert_shared_triangles.py')

RANKS, THREADS = 2, 2
SPLIT = {'two_split': 2, 'three_split': 3, 'split_and_local': 1}


def _mpi_prefix(np):
    import platform
    cmd = ['mpiexec', '-np', str(np)]
    if platform.system() == 'Windows':
        return cmd
    probe = subprocess.run(cmd + ['--oversubscribe', 'echo'], capture_output=True)
    if probe.returncode == 0:
        cmd.append('--oversubscribe')
    return cmd


@pytest.fixture(scope='module')
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp('shared_culverts')
    env = dict(os.environ, OMP_NUM_THREADS=str(THREADS))
    out = {}
    for mode in ('legacy', 'unified'):
        outfile = folder / (mode + '.txt')
        done = subprocess.run(_mpi_prefix(RANKS) + [sys.executable, run_filename, mode, str(outfile)],
                              env=env, cwd=folder, capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        rows = [line.split() for line in outfile.read_text().splitlines()]
        out[mode] = {r[0]: [float(v) for v in r[1:]] for r in rows}
    return out


@pytest.mark.slow
@pytest.mark.parametrize('case', list(SPLIT))
def test_split_culverts_sharing_triangles(results, case):
    split, shared, v0, v1, moved = results['unified'][case]
    legacy_moved = results['legacy'][case][4]
    assert split == SPLIT[case]
    assert shared > 0
    assert moved > 1.0
    assert v1 == pytest.approx(v0, rel=1e-12)
    # Split culverts all start from the same water in unified mode, but one
    # after another in legacy, so the flows are close rather than equal.
    assert moved == pytest.approx(legacy_moved, rel=0.01)
