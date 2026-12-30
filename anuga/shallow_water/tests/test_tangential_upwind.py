"""Tests for LOW_FROUDE_TANGENTIAL_UPWIND: the edge-tangential momentum is
upwinded with the mass flux instead of being diffused at the gravity-wave
speed."""

import warnings
import numpy as num
import pytest

import anuga
from anuga.config import g, epsilon
from anuga.config import (LOW_FROUDE_OFF, LOW_FROUDE_1, LOW_FROUDE_2,
                          LOW_FROUDE_TANGENTIAL_UPWIND as TU)
from anuga.shallow_water.sw_domain_openmp_ext import flux_function_central as flux_function


def _flux(normal, ql, qr, low_froude):
    """Edge flux between two flat-bed states of depth ql[0], qr[0] (bed at 0)."""
    ql = num.array(ql, float)
    qr = num.array(qr, float)
    hl, hr = ql[0], qr[0]
    edgeflux = num.zeros(3)
    max_speed, pressure_flux = flux_function(num.array(normal, float), ql, qr, hl, hr, hl, hr,
                                             edgeflux, epsilon, 0.0, g, 0.0, hl, hr, low_froude)
    return edgeflux, max_speed, pressure_flux


def test_shear_without_normal_flow_exchanges_no_momentum():
    # Edge normal along x; the two sides differ only in the tangential (y)
    # velocity and nothing flows through the edge.
    ql, qr = [1.0, 0.0, 1.0], [1.0, 0.0, 0.0]
    for mode in (LOW_FROUDE_OFF, LOW_FROUDE_1, LOW_FROUDE_2):
        f0, s0, p0 = _flux([1.0, 0.0], ql, qr, mode)
        f1, s1, p1 = _flux([1.0, 0.0], ql, qr, mode | TU)
        assert abs(f0[2]) > 1.0e-3            # central upwind diffuses the shear
        assert num.allclose(f1, [0.0, 0.0, 0.0], atol=1e-14)
        assert num.allclose(f0[:2], f1[:2])
        assert s0 == s1 and p0 == p1


@pytest.mark.parametrize('mode', [LOW_FROUDE_OFF, LOW_FROUDE_1, LOW_FROUDE_2])
@pytest.mark.parametrize('normal', [(1.0, 0.0), (0.6, 0.8), (-0.8, 0.6)])
@pytest.mark.parametrize('sign', [1.0, -1.0])
def test_tangential_flux_is_mass_flux_times_upwind_velocity(mode, normal, sign):
    n = num.array(normal)
    t = num.array([-n[1], n[0]])
    hl, hr = 1.2, 0.9
    unl, unr = sign * 0.8, sign * 0.5       # normal velocities, flow in direction sign
    vtl, vtr = 0.7, -0.4                    # tangential velocities
    ql = [hl, *(hl * (unl * n + vtl * t))]
    qr = [hr, *(hr * (unr * n + vtr * t))]
    f0, _, _ = _flux(normal, ql, qr, mode)
    f1, _, _ = _flux(normal, ql, qr, mode | TU)

    # Mass and normal momentum fluxes are unchanged by the flag
    assert num.allclose(f1[0], f0[0])
    assert num.allclose(f1[1:] @ n, f0[1:] @ n)
    # Tangential momentum flux = mass flux * upwind tangential velocity
    assert f1[0] * sign > 0
    upwind = vtl if f1[0] > 0 else vtr
    assert num.allclose(f1[1:] @ t, f1[0] * upwind)


def test_domain_api():
    domain = anuga.rectangular_cross_domain(2, 2)
    assert not domain.get_tangential_upwind()
    domain.set_low_froude(LOW_FROUDE_2)
    domain.set_tangential_upwind()
    assert domain.get_tangential_upwind()
    assert domain.low_froude == LOW_FROUDE_2 | TU
    domain.set_tangential_upwind(False)
    assert domain.low_froude == LOW_FROUDE_2
    domain.set_low_froude(LOW_FROUDE_1 | TU)
    assert domain.get_tangential_upwind()
    with pytest.raises(AssertionError):
        domain.set_low_froude(3)


def test_set_flow_algorithm_warns_if_it_discards_low_froude():
    domain = anuga.rectangular_cross_domain(2, 2)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        domain.set_flow_algorithm('DE1')      # nothing to lose, no warning
    domain.set_low_froude(LOW_FROUDE_1)
    domain.set_tangential_upwind()
    with pytest.warns(UserWarning, match='reset low_froude'):
        domain.set_flow_algorithm('DE0')
    assert domain.low_froude == 0


def test_quantity_function_gets_relative_coordinates():
    domain = anuga.create_domain_from_regions(
        [[1000., 2000.], [1010., 2000.], [1010., 2010.], [1000., 2010.]],
        boundary_tags={'wall': [0, 1, 2, 3]}, maximum_triangle_area=20.)
    assert domain.geo_reference.get_xllcorner() == 1000.
    for location in ('centroids', 'vertices'):
        domain.set_quantity('elevation', lambda x, y: x, location=location)
        x = domain.quantities['elevation'].centroid_values
        assert num.allclose(x, domain.get_centroid_coordinates()[:, 0])
        assert num.allclose(
            x + 1000., domain.get_centroid_coordinates(absolute=True)[:, 0])


@pytest.mark.parametrize('mode', [LOW_FROUDE_OFF, LOW_FROUDE_2])
def test_still_water_keeps_the_full_diffusion(mode):
    # Froude number 1e-6: the same flux as without the flag, nearly
    ql, qr = [1.0, 0.0, 3.0e-6], [1.0, 0.0, 0.0]
    without, _, _ = _flux([1.0, 0.0], ql, qr, mode)
    with_flag, _, _ = _flux([1.0, 0.0], ql, qr, mode | TU)
    assert abs(without[2]) > 1.0e-6
    assert with_flag[2] == pytest.approx(without[2], rel=2.0e-3)
    # From a Froude number of 0.001 up there is only the upwind flux
    ql = [1.0, 0.0, 0.01]
    assert _flux([1.0, 0.0], ql, qr, mode | TU)[0][2] == 0.0


@pytest.mark.parametrize('compute_mode', ['legacy', 'unified'])
@pytest.mark.parametrize('mode', [LOW_FROUDE_OFF, LOW_FROUDE_2])
def test_round_off_does_not_grow_in_a_still_pond(mode, compute_mode):
    """With DE0 a disturbance of 1e-8 m used to grow to 0.1 m in 15 minutes (#548)."""
    domain = anuga.rectangular_cross_domain(20, 10, 600.0, 300.0)
    domain.set_flow_algorithm('DE0')
    domain.set_low_froude(mode | TU)
    domain.set_compute_mode(compute_mode)
    domain.set_store(False)
    noise = num.random.default_rng(0).uniform(-1.0e-8, 1.0e-8, domain.number_of_elements)
    domain.set_quantity('elevation', 0.0)
    domain.set_quantity('friction', 0.03)
    domain.set_quantity('stage', 2.5 + noise, location='centroids')
    br = anuga.Reflective_boundary(domain)
    domain.set_boundary({tag: br for tag in domain.get_boundary_tags()})
    for _ in domain.evolve(yieldstep=900.0, finaltime=900.0):
        pass
    assert num.ptp(domain.quantities['stage'].centroid_values) < 2.0e-8


def _shear_layer(tangential_upwind, compute_mode):
    """Frictionless flat-bed shear layer: u = 1 m/s for y > 10, still water
    below. The exact solution keeps the step; return the velocity difference
    across it after 10 s, away from the ends."""
    domain = anuga.rectangular_cross_domain(60, 20, 60.0, 20.0)
    domain.set_compute_mode(compute_mode)
    domain.set_store(False)
    domain.set_quantity('elevation', 0.0)
    domain.set_quantity('friction', 0.0)
    domain.set_quantity('stage', 1.0)
    domain.set_quantity('xmomentum', lambda x, y: num.where(y > 10.0, 1.0, 0.0))
    domain.set_tangential_upwind(tangential_upwind)
    br = anuga.Reflective_boundary(domain)
    bt = anuga.Transmissive_boundary(domain)
    domain.set_boundary({'left': bt, 'right': bt, 'top': br, 'bottom': br})
    for _ in domain.evolve(yieldstep=10.0, finaltime=10.0):
        pass
    x, y = domain.centroid_coordinates.T
    h = domain.quantities['stage'].centroid_values - domain.quantities['elevation'].centroid_values
    u = domain.quantities['xmomentum'].centroid_values / h
    mid = (x > 20.0) & (x < 40.0)
    return u[mid & (y > 10.0) & (y < 12.0)].mean() - u[mid & (y > 8.0) & (y < 10.0)].mean()


@pytest.mark.parametrize('compute_mode', ['legacy', 'unified'])
def test_shear_layer_is_kept(compute_mode):
    jump_central = _shear_layer(False, compute_mode)
    jump_upwind = _shear_layer(True, compute_mode)
    # Central upwind smears the step across several cells; the contact-wave
    # upwinding keeps most of it.
    assert jump_central < 0.6
    assert jump_upwind > 0.75


def _shear_momentum(compute_mode, when):
    """Run the shear layer for 2 s with the boundaries set before the compute
    mode, so set_compute_mode('unified') builds the device interface at once.
    when: 'before' sets tangential upwinding before set_compute_mode, 'after'
    after it, 'between' between two evolve calls (after 1 s), 'never' not at all.
    Return the x momentum."""
    domain = anuga.rectangular_cross_domain(20, 10, 20.0, 10.0)
    domain.set_store(False)
    domain.set_quantity('elevation', 0.0)
    domain.set_quantity('friction', 0.0)
    domain.set_quantity('stage', 1.0)
    domain.set_quantity('xmomentum', lambda x, y: num.where(y > 5.0, 1.0, 0.0))
    br = anuga.Reflective_boundary(domain)
    bt = anuga.Transmissive_boundary(domain)
    domain.set_boundary({'left': bt, 'right': bt, 'top': br, 'bottom': br})
    if when == 'before':
        domain.set_tangential_upwind(True)
    domain.set_compute_mode(compute_mode)
    if when == 'after':
        domain.set_tangential_upwind(True)
    for _ in domain.evolve(yieldstep=1.0, finaltime=1.0):
        pass
    if when == 'between':
        domain.set_tangential_upwind(True)
    for _ in domain.evolve(yieldstep=1.0, finaltime=2.0):
        pass
    return domain.quantities['xmomentum'].centroid_values.copy()


@pytest.mark.parametrize('compute_mode', ['legacy', 'unified'])
def test_setting_changed_after_the_c_structure_is_built_takes_effect(compute_mode):
    # A flux setter used to change only the Python attribute once the C
    # structure existed: in unified mode from set_compute_mode on (when the
    # boundaries were already set), in legacy mode from the first flux call.
    before = _shear_momentum(compute_mode, 'before')
    after = _shear_momentum(compute_mode, 'after')
    assert num.allclose(after, before, rtol=0.0, atol=1.0e-12)
    never = _shear_momentum(compute_mode, 'never')
    between = _shear_momentum(compute_mode, 'between')
    assert num.abs(before - never).max() > 1.0e-3
    assert num.abs(between - never).max() > 1.0e-3
