"""DE_ader2 carries the tracers with the same order as the water.

The ADER-2 predictor moves the reconstructed edge values to the half step. It
used to leave the tracers out, so they took a forward Euler step with a second
order reconstruction: unstable at beta_tracer = 1 until the limiter caught it,
which turned smooth profiles into staircases (the 3% cross-channel spread of
the sediment settling basin).

The predictor exists twice, as a separate kernel (mode 1) and fused into the
edge pass (mode 2); the mode comparison is in test_tracers_gpu.py.
"""
import numpy as np
import pytest

import anuga
from anuga import Dirichlet_boundary, Reflective_boundary, rectangular_cross_domain
from anuga.shallow_water.sw_domain_openmp_ext import (
    ader_ck_predictor_edge, extrapolate_second_order_sw)

U0 = 0.5


def _channel(alg, length=150.0, dx=2.5):
    """Uniform flow along a flat frictionless channel, an exact steady state."""
    d = rectangular_cross_domain(int(length / dx), 4, len1=length, len2=10.0)
    d.set_flow_algorithm(alg)
    d.set_compute_mode('legacy')
    d.store = False
    d.set_quantity('elevation', 0.0)
    d.set_quantity('friction', 0.0)
    d.set_quantity('stage', 1.0)
    d.set_quantity('xmomentum', U0)
    Bd = Dirichlet_boundary([1.0, U0, 0.0])
    Br = Reflective_boundary(d)
    d.set_boundary({'left': Bd, 'right': Bd, 'top': Br, 'bottom': Br})
    return d


def _pulse_error(alg):
    d = _channel(alg)
    x = d.centroid_coordinates[:, 0]

    def pulse(s):
        return np.exp(-((s - 45.0) / 12.0) ** 2)

    d.add_tracer('c', beta=1.0, initial_value=pulse(x))
    d.evolve_to_end(finaltime=120.0)
    exact = pulse(x - U0 * 120.0)
    return np.abs(d.tracer_centroid_values[0] - exact).sum() / exact.sum()


def test_a_pulse_is_carried_as_accurately_as_with_de1():
    e_ader2, e_de1 = _pulse_error('DE_ader2'), _pulse_error('DE1')
    assert e_ader2 < 1.2 * e_de1, (e_ader2, e_de1)


def _edges_before_and_after(field, dt, speed_factor=None):
    """Tracer edge values either side of the predictor, and the domain."""
    d = _channel('DE_ader2')
    x, y = d.centroid_coordinates.T
    d.add_tracer('other', initial_value=0.25)          # slots must not alias
    d.add_tracer('c', initial_value=field(x, y))
    if speed_factor is not None:
        d.tracer_speed_factor = np.ones((2, len(d)))
        d.tracer_speed_factor[1] = speed_factor
    extrapolate_second_order_sw(d, update_domain_c_struct=True)
    before = d.tracer_edge_values.copy()
    ader_ck_predictor_edge(d, dt, update_domain_c_struct=True)
    return before, d.tracer_edge_values.copy(), d


@pytest.mark.parametrize('factor', [None, 0.5])
def test_the_predictor_shifts_a_linear_field_by_u_grad_c(factor):
    dt, slope = 0.1, 1.0e-3
    before, after, d = _edges_before_and_after(
        lambda x, y: 0.2 + slope * x, dt, factor)
    inside = np.abs(d.centroid_coordinates[:, 0] - 75.0) < 50.0
    inside &= d.number_of_boundaries == 0
    # Only cells the limiter left alone carry the whole slope.
    e = before[1].reshape(-1, 3)
    ex = d.edge_coordinates.reshape(-1, 3, 2)[:, :, 0]
    full = inside & np.isclose(np.ptp(e, axis=1), slope * np.ptp(ex, axis=1),
                               rtol=1e-6)
    assert full.sum() > 50
    shift = (after[1] - before[1]).reshape(-1, 3)[full]
    np.testing.assert_allclose(
        shift, -dt * U0 * slope * (factor or 1.0), rtol=1e-6)
    np.testing.assert_allclose(after[0], 0.25, rtol=1e-14)


def test_the_predictor_adds_no_new_extrema():
    # A front a few cells wide, and a dt far beyond the stable one.
    before, after, d = _edges_before_and_after(
        lambda x, y: np.clip((80.0 - x) / 10.0, 0.0, 1.0), 50.0)
    assert not np.array_equal(before, after)
    assert after[1].min() >= 0.0
    assert after[1].max() <= 1.0
