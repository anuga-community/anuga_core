"""A culvert can be changed during a run, to act as a floodgate say (#616).

The setters of the operator that anuga.Boyd_box_operator returns set the wrong
attributes, and unified mode kept using the values the culvert started with.
"""
import numpy as np
import pytest

import anuga
from anuga.parallel.parallel_structure_operator import Parallel_Structure_operator

NAMES = ['width', 'height', 'z1', 'z2', 'blockage', 'barrels']


@pytest.mark.parametrize('cls', [anuga.Structure_operator, Parallel_Structure_operator])
@pytest.mark.parametrize('name', NAMES)
def test_setter_and_getter(cls, name):
    op = cls.__new__(cls)
    for i, other in enumerate(NAMES):
        setattr(op, other, float(i))
        setattr(op, 'culvert_' + other, float(i))
    getattr(op, 'set_culvert_' + name)(9.0)
    for i, other in enumerate(NAMES):
        expected = 9.0 if other == name else float(i)
        assert getattr(op, 'culvert_' + other) == expected
        assert getattr(op, f'get_culvert_{other}')() == expected


def _flow_after(mode, kind, change):
    """Water moved in 5 s, after `change` is made at 5 s."""
    def bed(x, y):
        return np.where(np.abs(x - 15.0) < 3.0, 5.0, 0.0)

    d = anuga.rectangular_cross_domain(30, 3, len1=30.0, len2=3.0)
    d.set_flow_algorithm('DE1')
    d.store = False
    d.set_quantity('elevation', bed)
    d.set_quantity('stage', lambda x, y: np.maximum(np.where(x < 15.0, 2.0, 0.5), bed(x, y)))
    reflective = anuga.Reflective_boundary(d)
    d.set_boundary({t: reflective for t in d.get_boundary_tags()})
    d.set_compute_mode(mode)
    ends = dict(end_points=[[9.0, 1.5], [21.0, 1.5]], losses=1.5, manning=0.013)
    if kind == 'box':
        op = anuga.Boyd_box_operator(d, width=0.5, height=0.5, **ends)
    elif kind == 'pipe':
        op = anuga.Boyd_pipe_operator(d, diameter=0.5, **ends)
    else:
        op = anuga.Weir_orifice_trapezoid_operator(d, width=0.5, height=0.5,
                                                   z1=0.0, z2=0.0, **ends)
    right = d.centroid_coordinates[:, 0] > 15.0

    def water():
        depth = (d.quantities['stage'].centroid_values
                 - d.quantities['elevation'].centroid_values)
        return float((depth*d.areas)[right].sum())

    for t in d.evolve(yieldstep=5.0, finaltime=10.0):
        if t == 5.0:
            before = water()
            change(op)
    return water() - before


CHANGES = {
    'shut': lambda op: op.set_culvert_blockage(1.0),
    'no width': lambda op: op.set_culvert_width(0.0),
    'no height': lambda op: op.set_culvert_height(0.0),
    'no barrels': lambda op: op.set_culvert_barrels(0.0),
    'part shut': lambda op: op.set_culvert_blockage(0.5),
    'narrower': lambda op: op.set_culvert_width(0.25),
    'lower': lambda op: op.set_culvert_height(0.25),
    'two barrels': lambda op: op.set_culvert_barrels(2.0),
    'steeper sides': lambda op: op.set_culvert_z1(1.0),
    'more loss': lambda op: setattr(op, 'sum_loss', 10.0),
}


@pytest.mark.parametrize('kind, change', [
    ('box', 'shut'), ('box', 'part shut'), ('box', 'narrower'), ('box', 'lower'),
    ('box', 'two barrels'), ('box', 'more loss'),
    ('box', 'no width'), ('box', 'no height'), ('box', 'no barrels'),
    ('pipe', 'shut'), ('pipe', 'two barrels'), ('pipe', 'no barrels'),
    ('weir', 'shut'), ('weir', 'no barrels'), ('weir', 'steeper sides'),
])
def test_change_takes_effect_in_both_modes(kind, change):
    unchanged = _flow_after('legacy', kind, lambda op: None)
    legacy = _flow_after('legacy', kind, CHANGES[change])
    unified = _flow_after('unified', kind, CHANGES[change])

    assert unified == pytest.approx(legacy, rel=1e-8, abs=1e-10)
    if change in ('shut', 'no width', 'no height', 'no barrels'):
        assert abs(legacy) < 1e-10
    elif change in ('two barrels', 'steeper sides'):
        assert legacy > 1.05*unchanged
    else:
        assert 0.0 < legacy < 0.95*unchanged
