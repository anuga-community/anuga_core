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


def _run(prefix, mode, kind, outfile, *blockage, threads=None):
    env = dict(os.environ)
    if threads:
        env['OMP_NUM_THREADS'] = str(threads)
    result = subprocess.run(prefix + [sys.executable, run_filename, mode, kind, str(outfile), *blockage],
                            capture_output=True, text=True, timeout=300, env=env)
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


@pytest.mark.slow
def test_culvert_shut_during_a_run_across_ranks(tmp_path):
    """Shutting a culvert that spans ranks stops the flow in both modes (#616)."""
    open_ = _run([], 'legacy', 'box', tmp_path / 'open.txt')
    seq = _run([], 'legacy', 'box', tmp_path / 'seq.txt', '1.0')
    assert 0.0 < seq[4] < 0.8*open_[4]
    for mode in ('legacy', 'unified'):
        n, partial, v0, v1, flow = _run(_mpi_prefix(2), mode, 'box', tmp_path / f'{mode}.txt',
                                        '1.0', threads=2)
        assert n == 2
        assert partial >= 2
        assert v1 == pytest.approx(v0, rel=1e-12)
        assert flow == pytest.approx(seq[4], rel=1e-8)
