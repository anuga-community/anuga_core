"""Still water must stay still with low_froude 2 and DE_ader2 (#548).

low_froude 2 left a tenth of the momentum dissipation in still water. That is
too little for DE_ader2 at its CFL number of 1: round-off grew into waves of
centimetres. Below a Froude number of 0.001 the full dissipation is kept.
"""

import numpy as np
import pytest

import anuga


def slot_domain(rows, length=40.0, dx=5.0):
    """A slot 0.8 m wide, `rows` cells across, bed 0.5 m below dry banks."""
    xs = np.linspace(0.0, length, int(round(length / dx)) + 1)
    ys = np.unique(np.round([0.0, 2.3, 3.4, 4.2, 5.8, 6.6, 7.7, 10.0]
                            + list(np.linspace(4.6, 5.4, rows + 1)), 9))
    X, Y = np.meshgrid(xs, ys)
    idx = np.arange(X.size).reshape(X.shape)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    even = (np.add.outer(np.arange(len(ys) - 1), np.arange(len(xs) - 1)) % 2 == 0)[..., None]
    tri = np.concatenate([
        np.where(even, np.stack([a, b, c], -1), np.stack([a, b, d], -1)).reshape(-1, 3),
        np.where(even, np.stack([a, c, d], -1), np.stack([b, c, d], -1)).reshape(-1, 3)])

    domain = anuga.Domain(np.c_[X.ravel(), Y.ravel()], tri)
    domain.set_store(False)
    domain.set_flow_algorithm('DE_ader2')
    domain.set_low_froude(2)
    slot = np.abs(domain.centroid_coordinates[:, 1] - 5.0) < 0.4
    domain.set_quantity('elevation', np.where(slot, -0.5, 0.0), location='centroids')
    noise = 1.0e-8 * np.random.default_rng(0).uniform(-1, 1, len(domain))
    domain.set_quantity('stage', np.where(slot, -0.08 + noise, 0.0), location='centroids')
    domain.set_boundary({tag: anuga.Reflective_boundary(domain)
                         for tag in domain.get_boundary_tags()})
    return domain, slot


def rough_domain():
    """Water 0.5 to 1.5 m deep over a random bed, all of it wet."""
    domain = anuga.rectangular_cross_domain(30, 30, len1=30.0, len2=30.0)
    domain.set_store(False)
    domain.set_flow_algorithm('DE_ader2')
    domain.set_low_froude(2)
    bed = np.random.default_rng(1).uniform(0.0, 1.0, len(domain))
    noise = 1.0e-8 * np.random.default_rng(0).uniform(-1, 1, len(domain))
    domain.set_quantity('friction', 0.03)
    domain.set_quantity('elevation', bed, location='centroids')
    domain.set_quantity('stage', 1.5 + noise, location='centroids')
    domain.set_boundary({tag: anuga.Reflective_boundary(domain)
                         for tag in domain.get_boundary_tags()})
    return domain


def largest_disturbance(domain, cells, level, finaltime):
    stage = domain.quantities['stage'].centroid_values
    for _ in domain.evolve(yieldstep=finaltime, finaltime=finaltime):
        pass
    return np.abs(stage[cells] - level).max()


@pytest.mark.parametrize('mode', ['legacy', 'unified'])
@pytest.mark.parametrize('rows', [2, 3])
def test_narrow_slot(rows, mode):
    domain, slot = slot_domain(rows)
    domain.set_compute_mode(mode)
    assert largest_disturbance(domain, slot, -0.08, 100.0) < 1.0e-7


@pytest.mark.slow
def test_rough_bed():
    domain = rough_domain()
    assert largest_disturbance(domain, slice(None), 1.5, 800.0) < 1.0e-7


def test_the_scaling_still_applies_to_slow_flow():
    """Only still water gets the full dissipation: a shear layer at a Froude
    number of 0.02 spreads as slowly as low_froude 2 meant it to."""

    def shear_left(low_froude):
        domain = anuga.rectangular_cross_domain(40, 20, len1=40.0, len2=20.0)
        domain.set_store(False)
        domain.set_flow_algorithm('DE_ader2')
        domain.set_low_froude(low_froude)
        domain.set_quantity('friction', 0.0)
        domain.set_quantity('stage', 1.0)
        speed = 0.02 * np.sqrt(9.8)
        y = domain.centroid_coordinates[:, 1]
        domain.set_quantity('xmomentum', np.where(y > 10.0, speed, -speed),
                            location='centroids')
        flow = anuga.Transmissive_boundary(domain)
        wall = anuga.Reflective_boundary(domain)
        domain.set_boundary({'left': flow, 'right': flow, 'top': wall, 'bottom': wall})
        for _ in domain.evolve(yieldstep=10.0, finaltime=10.0):
            pass
        near = abs(y - 10.0) < 1.0
        return np.abs(domain.quantities['xmomentum'].centroid_values[near]).mean() / speed

    assert shear_left(2) > shear_left(0) + 0.05
