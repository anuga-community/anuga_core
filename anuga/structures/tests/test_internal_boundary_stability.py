"""Flow through an Internal_boundary_operator must settle, not oscillate (#603).

With the enquiry points away from the exchange lines, the operator kept
correcting for water it had already moved, whose effect had not yet arrived.
"""
import numpy as np
import pytest

import anuga
from anuga.structures.internal_boundary_functions import pumping_station_function
from anuga.structures.internal_boundary_operator import (Internal_boundary_operator,
                                                         distance_to_line,
                                                         solve_discharge)

INFLOW = 60.0


def orifice(hw, tw):
    """A wide opening: a large flow for a small difference in level."""
    if hw < tw:
        return -orifice(tw, hw)
    return 120.0*min(max(hw - 0.5, 0.0), 3.0)*np.sqrt(2*9.8*(hw - tw)/1.5)


def one_way(hw, tw):
    """Like hecras_internal_boundary_function without allow_sign_reversal."""
    if hw < tw:
        raise ValueError('headwater below tailwater')
    return orifice(hw, tw)


def channel(gap, inflow=INFLOW, function=orifice, stage=(2.0, 2.0)):
    """A 300 m x 40 m channel with a deck across it, joined by the operator."""
    d = anuga.rectangular_cross_domain(60, 8, len1=300.0, len2=40.0)
    d.set_store(False)
    x = d.centroid_coordinates[:, 0]
    deck = abs(x - 150.0) < 10.0
    d.set_quantity('elevation', np.where(deck, 6.0, 0.0), location='centroids')
    d.set_quantity('friction', 0.04)
    d.set_quantity('stage', np.where(deck, 6.0, np.where(x < 150.0, *stage)),
                   location='centroids')
    r = anuga.Reflective_boundary(d)
    out = r if inflow == 0.0 else anuga.Dirichlet_boundary([2.0, 0.0, 0.0])
    d.set_boundary({'left': r, 'right': out, 'top': r, 'bottom': r})
    op = Internal_boundary_operator(
        d, function, width=40.0, height=3.0, enquiry_gap=gap,
        exchange_lines=[[[138.0, 1.0], [138.0, 39.0]], [[162.0, 1.0], [162.0, 39.0]]],
        force_constant_inlet_elevations=False, verbose=False)
    if inflow:
        anuga.Inlet_operator(d, [[4.0, 1.0], [4.0, 39.0]], Q=inflow)
    return d, op


@pytest.mark.parametrize('gap', [1.0, 10.0, 20.0])
def test_flow_settles(gap):
    d, op = channel(gap)
    moved = [op.accumulated_flow for t in d.evolve(yieldstep=2.0, finaltime=400.0)]
    flow = np.diff(moved)[-50:]/2.0
    assert flow == pytest.approx(INFLOW, rel=0.05)


def test_reversing_flow():
    """Two closed basins at different levels: the water sloshes, and the flow
    swings back and forth with it, smoothly and with nothing lost."""
    d, op = channel(10.0, inflow=0.0, stage=(2.5, 2.0))
    v0 = d.get_water_volume()
    flow = []
    for t in d.evolve(yieldstep=1.0, finaltime=600.0):
        flow.append(op.discharge if op.inflow is op.inlets[0] else -op.discharge)
    assert d.get_water_volume() == pytest.approx(v0, rel=1e-10)
    assert min(flow) < 0.0 < max(flow)
    assert np.abs(np.diff(flow[-300:])).max() < 0.1*max(flow)


def test_pump_gives_its_rate():
    d, op = channel(10.0, inflow=0.0)
    op.internal_boundary_function = pumping_station_function(
        d, pump_capacity=3.0, hw_to_start_pumping=1.0, hw_to_stop_pumping=0.5,
        verbose=False)
    for t in d.evolve(yieldstep=10.0, finaltime=20.0):
        pass
    assert op.discharge == pytest.approx(3.0)


def solve(function, E0, E1, felt_Q, dt=0.1, depths=(2.0, 2.0)):
    return solve_discharge(function, E0, E1, *depths, [30.0, 30.0], [100.0, 100.0],
                           [10.0, 10.0], felt_Q, dt, 9.8)


def test_solve_returns_the_function_in_steady_flow():
    Q = orifice(2.01, 2.0)
    assert solve(orifice, 2.01, 2.0, Q) == pytest.approx((Q, Q))


@pytest.mark.parametrize('felt_Q', [-200.0, -50.0, 0.0, 50.0, 200.0, 1000.0])
@pytest.mark.parametrize('E0', [1.8, 1.999, 2.001, 2.2])
def test_solve_satisfies_its_equation(E0, felt_Q):
    """Also when the flow has just been the other way."""
    Q, felt = solve(orifice, E0, 2.0, felt_Q)
    k = 2.0/(30.0*np.sqrt(9.8*2.0))
    dQ = Q - felt_Q
    assert orifice(E0 - k*dQ, 2.0 + k*dQ) == pytest.approx(Q, abs=1e-3)
    assert min(Q, felt_Q) <= felt <= max(Q, felt_Q)


@pytest.mark.parametrize('E0', [2.0 + 1e-9, 2.001, 2.2, 3.0])
def test_solve_does_not_reverse_the_levels(E0):
    """one_way raises if it is asked for a headwater below the tailwater."""
    Q, _ = solve(one_way, E0, 2.0, 0.0)
    assert 0.0 < Q <= orifice(E0, 2.0)


@pytest.mark.parametrize('felt_Q', [-2.584906333342818e-10, 1.0e-10, 0.0])
@pytest.mark.parametrize('difference', [-4.1112313847869886e-14, 1.0e-13, 0.0])
def test_solve_with_levels_equal_but_for_round_off(difference, felt_Q):
    """The root finder must not be given a bracket without a change of sign."""
    Q, felt = solve(orifice, 2.0 + difference, 2.0, felt_Q)
    assert abs(Q) < 1.0e-3 and abs(felt) < 1.0e-3


def test_solve_with_dry_ends():
    Q, felt = solve(orifice, 2.0, 0.0, 0.0, depths=(2.0, 0.0))
    assert 0.0 < Q < orifice(2.0, 0.0)
    assert solve(orifice, 0.0, 0.0, 0.0, depths=(0.0, 0.0)) == (0.0, 0.0)


def test_no_time_step_leaves_the_function_alone():
    assert solve(orifice, 2.2, 2.0, 5.0, dt=0.0) == (orifice(2.2, 2.0), 5.0)


def test_distance_to_line():
    line = [[0.0, 0.0], [0.0, 10.0]]
    assert distance_to_line([3.0, 5.0], line) == pytest.approx(3.0)
    assert distance_to_line([3.0, 14.0], line) == pytest.approx(5.0)
