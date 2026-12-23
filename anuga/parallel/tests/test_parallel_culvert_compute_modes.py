"""A culvert spanning ranks runs in unified mode and agrees with legacy.

Unified mode used to stop at start-up: only the culvert's master rank has a
first discharge, and the others passed None on to the C kernels.

See run_parallel_culvert_compute_modes.py for the set-up.
"""
import os
import subprocess
import sys

import pytest

pytest.importorskip('mpi4py')

path = os.path.dirname(__file__)
run_filename = os.path.join(path, 'run_parallel_culvert_compute_modes.py')


def _mpi_prefix(np):
    import platform
    cmd = ['mpiexec', '-np', str(np)]
    if platform.system() == 'Windows':
        return cmd
    probe = subprocess.run(cmd + ['--oversubscribe', 'echo'], capture_output=True)
    if probe.returncode == 0:
        cmd.append('--oversubscribe')
    return cmd


def _run(prefix, mode, kind, outfile):
    result = subprocess.run(prefix + [sys.executable, run_filename, mode, kind, str(outfile)],
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    n, partial, v0, v1, flow = outfile.read_text().split()
    return int(n), int(partial), float(v0), float(v1), float(flow)


@pytest.mark.slow
@pytest.mark.parametrize('kind', ['box', 'pipe'])
def test_unified_matches_legacy_across_ranks(kind, tmp_path):
    seq = _run([], 'legacy', kind, tmp_path / 'seq.txt')
    legacy = _run(_mpi_prefix(3), 'legacy', kind, tmp_path / 'legacy.txt')
    unified = _run(_mpi_prefix(3), 'unified', kind, tmp_path / 'unified.txt')

    assert seq[0] == 1
    for n, partial, v0, v1, flow in (legacy, unified):
        assert n == 3
        assert partial >= 2          # no rank holds the whole culvert
        assert flow > 1.0
        assert v1 == pytest.approx(v0, rel=1e-12)
        assert flow == pytest.approx(seq[4], rel=1e-8)
