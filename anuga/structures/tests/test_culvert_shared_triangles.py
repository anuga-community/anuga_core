"""Culverts that share a triangle must not create or lose water (issue #581).

In 'unified' mode all culverts are applied in one batch, several inlets at a
time. Two inlets that held the same triangle overwrote each other's change.
Reported, with the closed-box cases used here, by Petar Milevski
(@Dr-Shoznum).
"""

import os
import subprocess
import sys

import numpy as np
import pytest

import anuga

# (inlet y, outlet y, inlet x, outlet x) of each culvert through the wall
CASES = {
    'apart': [(2.5, 2.5, 8.5, 11.5), (7.5, 7.5, 8.5, 11.5)],
    'inlets': [(5.0, 5.0, 8.5, 11.5), (5.5, 5.5, 8.5, 11.5)],
    'outlets': [(3.0, 5.0, 8.5, 11.5), (7.0, 5.4, 8.5, 11.5)],
    'outlet_is_next_inlet': [(5.0, 5.0, 8.5, 11.5), (5.3, 2.0, 11.5, 15.0)],
    'both_ends': [(5.3, 5.3, 3.45, 3.55)],
    'row_of_six': [(y, y, 8.5, 11.5) for y in np.arange(3.0, 6.0, 0.5)],
}


def closed_box(case, mode):
    d = anuga.rectangular_cross_domain(20, 10, len1=20.0, len2=10.0)
    d.set_store(False)
    d.set_flow_algorithm('DE1')
    x = d.centroid_coordinates[:, 0]
    full = x < (3.5 if case == 'both_ends' else 10.0)
    d.set_quantity('elevation', np.where((x > 9) & (x < 11), 5.0, 0.0), location='centroids')
    d.set_quantity('stage', np.where((x > 9) & (x < 11), 5.0, np.where(full, 2.0, 0.3)),
                   location='centroids')
    wall = anuga.Reflective_boundary(d)
    d.set_boundary({t: wall for t in d.get_boundary_tags()})
    d.add_tracer('dye')
    d.set_tracer('dye', np.where(full, 0.02, 0.0))
    d.set_compute_mode(mode)
    ops = [anuga.Boyd_pipe_operator(
        d, exchange_lines=[[[x0, y0 - .4], [x0, y0 + .4]], [[x1, y1 - .4], [x1, y1 + .4]]],
        diameter=0.8, losses=1.5, apron=0.5, enquiry_gap=1.0, manning=0.013,
        verbose=False) for y0, y1, x0, x1 in CASES[case]]
    return d, ops


def run_all():
    """Print, per case: water lost, dye lost, water moved, legacy water moved."""
    if anuga.gpu_offload_supported():
        anuga.set_gpu_offload(True)
    for case in CASES:
        moved = {}
        for mode in ('legacy', 'unified'):
            d, ops = closed_box(case, mode)
            v0, m0 = d.get_water_volume(), d.get_tracer_mass('dye')
            # The flow has to reverse for the order of a culvert's own ends to matter
            for _ in d.evolve(yieldstep=10.0, finaltime=20.0):
                pass
            moved[mode] = sum(o.accumulated_flow for o in ops)
        print('RESULT', case, d.get_water_volume() - v0, d.get_tracer_mass('dye') - m0,
              moved['unified'], moved['legacy'], flush=True)


@pytest.fixture(scope='module')
def results(tmp_path_factory):
    # Own process: the fault needs several threads, and the suite runs with one.
    env = dict(os.environ, OMP_NUM_THREADS='4')
    done = subprocess.run([sys.executable, __file__], env=env, capture_output=True,
                          cwd=tmp_path_factory.mktemp('culverts'), text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    rows = [s.split()[1:] for s in done.stdout.splitlines() if s.startswith('RESULT')]
    return {r[0]: [float(v) for v in r[1:]] for r in rows}


@pytest.mark.parametrize('case', list(CASES))
def test_water_and_dye_are_conserved(results, case):
    water, dye, moved, _ = results[case]
    assert moved > 1.0
    assert abs(water) < 1.0e-8
    assert abs(dye) < 1.0e-10


@pytest.mark.parametrize('case', list(CASES))
def test_flow_matches_legacy(results, case):
    _, _, moved, legacy = results[case]
    assert abs(moved - legacy) < 1.0e-6 * legacy


if __name__ == '__main__':
    run_all()
