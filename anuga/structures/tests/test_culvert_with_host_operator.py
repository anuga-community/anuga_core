"""Unified mode: culverts still move water when another operator needs the host.

Such an operator makes the host copy of the water the live one, and it is pushed
to the device after the operators have run. The culvert batch changed only the
device copy, so on a GPU its work was overwritten: the culvert reported a flow
and no water moved. On a CPU build the two copies are the same memory, so there
only the choice of path can be checked.
"""
import numpy as np
import pytest

import anuga


class Idle(anuga.Operator):
    """Does nothing, but is not known to the C kernels."""

    def __call__(self):
        pass

    def parallel_safe(self):
        return True


def _run(mode, host_operator):
    def bed(x, y):
        return np.where(np.abs(x - 15.0) < 3.0, 5.0, 0.0)

    d = anuga.rectangular_cross_domain(30, 3, len1=30.0, len2=3.0)
    d.store = False
    d.set_quantity('elevation', bed)
    d.set_quantity('stage', lambda x, y: np.maximum(np.where(x < 15.0, 2.0, 0.5), bed(x, y)))
    reflective = anuga.Reflective_boundary(d)
    d.set_boundary({t: reflective for t in d.get_boundary_tags()})
    d.set_compute_mode(mode)
    op = anuga.Boyd_box_operator(d, end_points=[[9.0, 1.5], [21.0, 1.5]], losses=1.5,
                                 width=0.5, height=0.5, manning=0.013)
    if host_operator:
        Idle(d)

    right = d.centroid_coordinates[:, 0] > 15.0

    def water():
        depth = (d.quantities['stage'].centroid_values
                 - d.quantities['elevation'].centroid_values)
        return float((depth*d.areas)[right].sum())

    before = water()
    for _ in d.evolve(yieldstep=1.0, finaltime=5.0):
        pass
    return d, op.accumulated_flow, water() - before


@pytest.mark.parametrize('host_operator', [False, True])
def test_water_arrives(host_operator):
    _, legacy_flow, _ = _run('legacy', host_operator)
    d, flow, arrived = _run('unified', host_operator)

    assert flow > 0.5
    assert arrived == pytest.approx(flow, rel=1e-9)
    assert flow == pytest.approx(legacy_flow, rel=1e-6)
    # The batch runs on the device copy, so only when that is the live one.
    assert (d.gpu_culvert_manager is None) == host_operator
