"""Water in a narrow slot between banks must not go unstable (issue #548).

The slot is two or three cells across, on right triangles 5 m long and 0.4 m
wide, with its bed 0.5 m below the banks. The edges between the slot and the
banks are walls: before the step-face damping (gpu_step_face_wall) they pushed
back through the hydrostatic terms alone, with no damping, and a 1e-8 m
disturbance grew until the run blew up within about 40 s at DE_ader2's default
CFL of 1, in still water and in water flowing along the slot.
"""

import unittest

import numpy as np

import anuga

BED = -0.5


def _slot_domain(alg, rows=2, length=40.0, dx=5.0, level=-0.08, froude=0.0,
                 noise=1.0e-8, mode='legacy'):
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

    domain = anuga.Domain(np.c_[X.ravel(), Y.ravel()], tri, use_inscribed_circle=True)
    domain.set_store(False)
    domain.set_flow_algorithm(alg)
    domain.set_quantity('friction', 0.0)
    slot = np.abs(domain.centroid_coordinates[:, 1] - 5.0) < 0.4
    bed = np.where(slot, BED, 0.0)
    domain.set_quantity('elevation', bed, location='centroids')
    e = noise * np.random.default_rng(0).uniform(-1, 1, len(domain))
    domain.set_quantity('stage', np.maximum(bed, level) + e * slot, location='centroids')
    h = level - BED
    domain.set_quantity('xmomentum', np.where(slot, froude * h * np.sqrt(domain.g * h), 0.0),
                        location='centroids')
    domain.set_boundary({tag: anuga.Reflective_boundary(domain)
                         for tag in domain.get_boundary_tags()})
    domain.set_compute_mode(mode)
    return domain, slot


def _disturbance(alg, finaltime=60.0, yieldstep=None, cfl=None, level=-0.08, **kw):
    """Largest stage error in the slot at the end."""
    domain, slot = _slot_domain(alg, level=level, **kw)
    if cfl is not None:
        domain.set_cfl(cfl)
    for _ in domain.evolve(yieldstep=yieldstep or finaltime, finaltime=finaltime):
        pass
    w = domain.get_quantity('stage').get_values(location='centroids')
    # Away from the closed ends, which send waves into a flowing slot
    x = domain.centroid_coordinates[:, 0]
    middle = slot & (np.abs(x - 0.5 * x.max()) < 40.0)
    return float(np.abs(w[middle] - level).max())


class Test_lake_at_rest_step_wall(unittest.TestCase):

    def test_DE_ader2_still_slot_between_dry_banks(self):
        # Without the damping this is ~1e-1 or NaN by 60 s.
        for mode in ('legacy', 'unified'):
            with self.subTest(mode=mode):
                self.assertLess(_disturbance('DE_ader2', mode=mode), 1.0e-7)

    def test_DE1_still_slot_between_dry_banks(self):
        self.assertLess(_disturbance('DE1'), 1.0e-7)

    def test_DE_ader2_still_slot_between_thinly_wet_banks(self):
        # A film on the banks thinner than a tenth of the slot depth still
        # counts as a bank (0.2 m error by 120 s without the damping).
        self.assertLess(_disturbance('DE_ader2', level=0.01, finaltime=120.0), 1.0e-7)

    def test_DE_ader2_flow_along_the_slot(self):
        # A damping gated on the speed switches off here, and the stage error
        # is then ~1e-1. The ends reflect, so the slot is long and only its
        # middle is looked at, before their waves arrive.
        for mode in ('legacy', 'unified'):
            for froude in (0.02, 0.1):
                with self.subTest(mode=mode, froude=froude):
                    self.assertLess(_disturbance('DE_ader2', length=400.0, froude=froude,
                                                 noise=1.0e-3, finaltime=40.0, mode=mode),
                                    1.0e-3)

    def test_DE_ader2_large_disturbance_decays(self):
        self.assertLess(_disturbance('DE_ader2', noise=2.0e-2), 5.0e-3)

    def test_DE_ader2_slot_below_the_limiting_courant_number(self):
        # Slot cells need not be the ones that limit the time step. Undamped,
        # a three-row slot still blows up at a Courant number of 0.6.
        self.assertLess(_disturbance('DE_ader2', rows=3, cfl=0.6, noise=1.0e-6,
                                     finaltime=120.0), 1.0e-6)

    def test_result_does_not_depend_on_yields(self):
        self.assertLess(_disturbance('DE_ader2', yieldstep=0.5), 1.0e-7)

    def test_zero_at_rest(self):
        # Well balanced: a lake at rest with no disturbance does not move.
        domain, slot = _slot_domain('DE_ader2', noise=0.0)
        for _ in domain.evolve(yieldstep=10.0, finaltime=10.0):
            pass
        w = domain.quantities['stage'].centroid_values
        uh = domain.quantities['xmomentum'].centroid_values
        vh = domain.quantities['ymomentum'].centroid_values
        self.assertLess(np.abs(w[slot] + 0.08).max(), 1.0e-12)
        self.assertLess(np.abs(uh).max() + np.abs(vh).max(), 1.0e-12)

    def test_riverwall_with_water_on_both_sides(self):
        # A riverwall above the water on both sides is a wall even though the
        # far side is wet: a flat-bed slot between two riverwalls is stable.
        domain, slot = _slot_domain('DE_ader2')
        domain.set_quantity('elevation', BED)
        e = 1.0e-8 * np.random.default_rng(0).uniform(-1, 1, len(domain))
        domain.set_quantity('stage', -0.08 + e * slot, location='centroids')
        domain.create_riverwalls({'south': [[0.0, 4.6, 0.0], [40.0, 4.6, 0.0]],
                                  'north': [[0.0, 5.4, 0.0], [40.0, 5.4, 0.0]]},
                                 verbose=False, output_dir=None)
        self.assertEqual(int((domain.edge_flux_type == 1).sum()), 4 * 8)
        for _ in domain.evolve(yieldstep=60.0, finaltime=60.0):
            pass
        w = domain.quantities['stage'].centroid_values
        self.assertLess(np.abs(w + 0.08).max(), 1.0e-7)

    def test_fast_flow_into_a_bank_matches_a_wall(self):
        # A stream running straight into a high dry bank must behave as it does
        # at a Reflective boundary. A factor (1 - |u_n|/c) used to fade the
        # damping out near critical flow: at Froude 1 the mean stage error was
        # then 9.7e-3 m with DE1, and is 4e-4 m without it.
        def stage(alg, froude, bank):
            length = 60.0 if bank else 50.0
            domain = anuga.rectangular_cross_domain(int(length), 10, len1=length, len2=10.0)
            domain.set_store(False)
            domain.set_flow_algorithm(alg)
            x, y = domain.centroid_coordinates.T
            stream = x < 50.0
            h = 0.5
            uh = froude * h * np.sqrt(domain.g * h)
            domain.set_quantity('friction', 0.0)
            domain.set_quantity('elevation', np.where(stream, 0.0, 3.0), location='centroids')
            domain.set_quantity('stage', np.where(stream, h, 3.0), location='centroids')
            domain.set_quantity('xmomentum', np.where(stream, uh, 0.0), location='centroids')
            wall = anuga.Reflective_boundary(domain)
            domain.set_boundary({'left': anuga.Dirichlet_boundary([h, uh, 0.0]),
                                 'right': wall, 'top': wall, 'bottom': wall})
            for _ in domain.evolve(yieldstep=5.0, finaltime=5.0):
                pass
            near = np.flatnonzero((x > 40.0) & stream)
            order = near[np.lexsort((y[near].round(6), x[near].round(6)))]
            return domain.quantities['stage'].centroid_values[order]

        for alg in ('DE1', 'DE_ader2'):
            for froude in (0.3, 1.0):
                with self.subTest(alg=alg, froude=froude):
                    error = np.abs(stage(alg, froude, True) - stage(alg, froude, False)).mean()
                    self.assertLess(error, 1.0e-3)


if __name__ == '__main__':
    unittest.main()
