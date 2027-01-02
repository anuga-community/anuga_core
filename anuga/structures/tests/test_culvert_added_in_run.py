"""Culverts keep to the batch in unified mode when a run is changed (#631).

A culvert added between two evolve() calls was not registered with the batch if
there was one already, and ran on old values on a GPU. And when the device
interface was rebuilt, as by add_tracer(), the culverts stopped carrying water.
On a CPU build the host and the device share memory, so there only the checks of
the batch itself can show the first of these.
"""
import numpy as np
import pytest

import anuga


def _domain(mode):
    d = anuga.rectangular_cross_domain(40, 10, len1=200.0, len2=50.0)
    d.set_store(False)
    d.set_flow_algorithm('DE1')
    d.set_quantity('elevation', lambda x, y: -x/200.0)
    d.set_quantity('friction', 0.03)
    d.set_quantity('stage', lambda x, y: np.where(x < 100.0, 1.0, -0.5))
    wall = anuga.Reflective_boundary(d)
    d.set_boundary({t: wall for t in d.get_boundary_tags()})
    d.set_compute_mode(mode)
    return d


def _culvert(d, y):
    # The smoothing makes the run depend on state that the batch holds.
    return anuga.Boyd_box_operator(
        d, losses=1.5, width=5.0, height=1.0, end_points=[[90.0, y], [110.0, y]],
        apron=0.1, manning=0.013, smoothing_timescale=5.0, verbose=False)


class _Source(anuga.Operator):
    """An operator that runs on the host."""

    def __call__(self):
        stage = self.domain.quantities['stage'].centroid_values
        stage[:40] += 0.01*self.domain.get_timestep()


def _run(mode, change, at_yield=False):
    d = _domain(mode)
    culverts = [_culvert(d, 15.0)]

    def make_change():
        if change == 'culvert':
            culverts.append(_culvert(d, 35.0))
        elif change == 'host operator':
            _Source(d)
        elif change == 'tracer':
            d.add_tracer('dye', 1.0)

    if at_yield:
        for t in d.evolve(yieldstep=2.0, finaltime=10.0):
            if t == 4.0:
                make_change()
    else:
        for _ in d.evolve(yieldstep=2.0, finaltime=4.0):
            pass
        make_change()
        for _ in d.evolve(yieldstep=2.0, finaltime=10.0):
            pass

    if mode == 'unified' and change != 'host operator':
        assert d.gpu_culvert_manager.operators == culverts
        assert d.gpu_culvert_manager.num_culverts == len(culverts)
    state = [d.quantities[q].centroid_values.copy()
             for q in ('stage', 'xmomentum', 'ymomentum')]
    return np.array(state), [c.accumulated_flow for c in culverts]


@pytest.mark.parametrize('change, at_yield', [
    ('culvert', False), ('culvert', True), ('host operator', False),
    ('tracer', False)])
def test_change_during_a_run_agrees_with_legacy(change, at_yield):
    legacy, legacy_flows = _run('legacy', change, at_yield)
    unified, unified_flows = _run('unified', change, at_yield)
    assert min(legacy_flows) > 10.0
    assert unified_flows == pytest.approx(legacy_flows, rel=1e-9)
    np.testing.assert_allclose(unified, legacy, atol=1e-9)
