"""Voellmy friction: S_f = mu cos(theta) + |u|^2 / (xi h).

The momentum source is -g h S_f u/|u|. ANUGA's depth is vertical and its
gravity term is g h grad(w), so a layer of uniform depth h on a plane bed of
slope S0 = tan(theta) feels, per unit area,

    d(uh)/dt = g h (S0 - mu cos(theta)) - g u^2 / xi

which gives the analytic checks below:

  * normal flow:   u = sqrt(xi h (S0 - mu cos(theta))), held exactly;
  * Coulomb only:  u(t) = u0 + g (S0 - mu cos(theta)) t, until it stops,
                   to roundoff (the Coulomb term is an exact step, not a rate);
  * below the friction angle (S0 < mu cos(theta)) a layer at rest stays
    exactly at rest.

The uniform-layer checks read cells far from the ends of the channel, which
the end walls cannot reach in the time simulated.
"""
import numpy as np
import pytest

from anuga import Dirichlet_boundary, Reflective_boundary, rectangular_cross_domain

G = 9.8
ALGS = ['DE1', 'DE_ader2']
MODES = ['legacy', 'unified']


def plane(slope, depth, u0, mu, xi, L=400.0, nx=80, alg='DE1', mode='legacy',
          walls=True):
    d = rectangular_cross_domain(nx, 2, len1=L, len2=10.0)
    d.set_flow_algorithm(alg)
    d.set_compute_mode(mode)
    d.store = False
    d.set_quantity('elevation', lambda x, y: slope * (L - x))
    d.set_quantity('friction', 0.0)
    d.set_quantity('stage', lambda x, y: slope * (L - x) + depth)
    d.set_quantity('xmomentum', u0 * depth)
    Br = Reflective_boundary(d)
    if walls:
        d.set_boundary({'left': Br, 'right': Br, 'top': Br, 'bottom': Br})
    else:
        d.set_boundary({'left': Dirichlet_boundary([slope * L + depth, u0 * depth, 0.0]),
                        'right': Dirichlet_boundary([depth, u0 * depth, 0.0]),
                        'top': Br, 'bottom': Br})
    d.set_voellmy_friction(mu=mu, xi=xi)
    return d


def interior_velocity(d, lo, hi):
    x = d.centroid_coordinates[:, 0]
    m = (x > lo) & (x < hi)
    h = (d.quantities['stage'].centroid_values
         - d.quantities['elevation'].centroid_values)[m]
    return d.quantities['xmomentum'].centroid_values[m] / h


def cos_theta(slope):
    return 1.0 / np.sqrt(1.0 + slope * slope)


@pytest.mark.parametrize('alg', ALGS)
@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('slope,mu,xi', [(0.05, 0.02, 200.0),    # subcritical
                                         (0.3, 0.1, 500.0)])     # steep, Fr ~ 3
def test_normal_flow_is_held(slope, mu, xi, mode, alg):
    """Started at the Voellmy normal state, the flow must stay there."""
    u = np.sqrt(xi * 1.0 * (slope - mu * cos_theta(slope)))
    d = plane(slope, 1.0, u, mu, xi, alg=alg, mode=mode, walls=False)
    d.evolve_to_end(finaltime=60.0)
    v = interior_velocity(d, 100.0, 300.0)
    assert np.abs(v - u).max() / u < 2.0e-3


@pytest.mark.parametrize('alg', ALGS)
@pytest.mark.parametrize('mode', MODES)
def test_coulomb_decelerates_and_stops_on_a_flat_bed(mode, alg):
    """Flat bed, Coulomb only: du/dt = -mu g until u = 0, then rest."""
    mu, u0 = 0.2, 2.0
    d = plane(0.0, 1.0, u0, mu, 0.0, alg=alg, mode=mode)
    t_stop = u0 / (mu * G)                       # 1.02 s
    for t in d.evolve(yieldstep=0.25, finaltime=3.0):
        v = interior_velocity(d, 150.0, 250.0)
        if t <= 0.75:
            # the Coulomb step is exact: no O(dt) shortfall as u falls
            assert np.abs(v - (u0 - mu * G * t)).max() < 1.0e-9, t
        elif t >= 1.5:
            assert np.abs(v).max() < 1.0e-12, (t, np.abs(v).max())
    assert t_stop < 1.5


@pytest.mark.parametrize('alg', ALGS)
@pytest.mark.parametrize('mode', MODES)
def test_coulomb_on_a_slope_steeper_than_the_friction_angle(mode, alg):
    """S0 > mu cos(theta): the layer accelerates at g (S0 - mu cos(theta))."""
    slope, mu = 0.3, 0.1
    d = plane(slope, 1.0, 0.0, mu, 0.0, alg=alg, mode=mode)
    d.evolve_to_end(finaltime=2.0)
    v = interior_velocity(d, 150.0, 250.0)
    expect = G * (slope - mu * cos_theta(slope)) * 2.0
    assert np.abs(v - expect).max() / expect < 0.01


@pytest.mark.parametrize('alg', ALGS)
@pytest.mark.parametrize('mode', MODES)
def test_a_layer_below_the_friction_angle_stays_at_rest(mode, alg):
    """S0 < mu cos(theta): without friction it would reach g S0 t = 4.9 m/s
    in 5 s; with it, it must stay exactly at rest (no creep)."""
    slope, mu = 0.1, 0.3
    d = plane(slope, 1.0, 0.0, mu, 0.0, alg=alg, mode=mode)
    d.evolve_to_end(finaltime=5.0)
    v = interior_velocity(d, 150.0, 250.0)
    assert np.abs(v).max() < 1.0e-12


@pytest.mark.parametrize('mode', MODES)
def test_lake_at_rest_is_unchanged(mode):
    d = rectangular_cross_domain(20, 20, len1=100.0, len2=100.0)
    d.set_flow_algorithm('DE_ader2')
    d.set_compute_mode(mode)
    d.store = False
    d.set_quantity('elevation', lambda x, y: 2.0 * np.exp(-((x - 50) ** 2 + (y - 50) ** 2) / 200.0))
    d.set_quantity('friction', 0.0)
    d.set_quantity('stage', 3.0)
    Br = Reflective_boundary(d)
    d.set_boundary({'left': Br, 'right': Br, 'top': Br, 'bottom': Br})
    d.set_voellmy_friction(mu=0.2, xi=500.0)
    d.evolve_to_end(finaltime=20.0)
    assert np.abs(d.quantities['stage'].centroid_values - 3.0).max() < 1.0e-12
    assert np.abs(d.quantities['xmomentum'].centroid_values).max() < 1.0e-12


def test_zero_coefficients_change_nothing():
    """mu = xi = 0 switches both terms off: a run must match one without
    Voellmy friction to roundoff."""
    runs = []
    for on in (False, True):
        d = plane(0.05, 1.0, 1.0, 0.0, 0.0, walls=False)
        if not on:
            d.set_voellmy_friction(formulation='off')
        d.evolve_to_end(finaltime=20.0)
        runs.append(d.quantities['xmomentum'].centroid_values.copy())
    assert np.abs(runs[0] - runs[1]).max() < 1.0e-12


def test_bad_arguments_are_rejected():
    d = plane(0.05, 1.0, 1.0, 0.1, 100.0)
    with pytest.raises(ValueError):
        d.set_voellmy_friction(mu=0.1, xi=100.0, formulation='rammsx')
    with pytest.raises(ValueError):
        d.set_voellmy_friction(mu=0.1)
    with pytest.raises(ValueError):
        d.set_voellmy_friction(mu=-0.1, xi=100.0)


def test_cos_theta_follows_the_bed():
    d = plane(0.3, 1.0, 0.0, 0.1, 100.0)
    c = d.quantities['voellmy_cos'].centroid_values
    assert np.abs(c - cos_theta(0.3)).max() < 1.0e-12


@pytest.mark.parametrize('alg', ALGS)
def test_the_two_compute_modes_agree(alg):
    """A dam break onto a Voellmy slope, mode 1 against mode 2."""
    runs = []
    for mode in MODES:
        d = rectangular_cross_domain(40, 10, len1=200.0, len2=50.0)
        d.set_flow_algorithm(alg)
        d.set_compute_mode(mode)
        d.store = False
        d.set_quantity('elevation', lambda x, y: 0.2 * (200.0 - x))
        d.set_quantity('friction', 0.0)
        d.set_quantity('stage', lambda x, y: 0.2 * (200.0 - x)
                       + np.where((x < 40.0) & (np.abs(y - 25.0) < 10.0), 3.0, 0.0))
        Br = Reflective_boundary(d)
        d.set_boundary({'left': Br, 'right': Br, 'top': Br, 'bottom': Br})
        d.set_voellmy_friction(mu=0.15, xi=400.0)
        d.evolve_to_end(finaltime=10.0)
        runs.append(np.c_[d.quantities['stage'].centroid_values,
                          d.quantities['xmomentum'].centroid_values])
    assert np.abs(runs[0] - runs[1]).max() < 1.0e-8
