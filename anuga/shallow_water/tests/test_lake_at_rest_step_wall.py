"""Still water in a narrow slot between dry banks must stay still (issue #548).

The slot is two cells across, on right triangles 5 m long and 0.4 m wide, with
its bed 0.5 m below banks that stand above the water. The edges between the
slot and the banks are walls: before the step-face wall flux
(gpu_step_face_wall) they pushed back through the hydrostatic terms alone,
with no damping, and a 1e-8 m disturbance grew until the run blew up within
about 40 s at DE_ader2's default CFL of 1. The damping acts only at a bank
(far side dry) and only near rest, so wetting fronts and weirs are untouched.
"""

import unittest

import numpy as np

import anuga


def _slot_domain(alg, rows=2, length=40.0, dx=5.0, level=-0.08):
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
    slot = np.abs(domain.centroid_coordinates[:, 1] - 5.0) < 0.4
    domain.set_quantity('elevation', np.where(slot, -0.5, 0.0), location='centroids')
    noise = 1.0e-8 * np.random.default_rng(0).uniform(-1, 1, len(domain))
    domain.set_quantity('stage', np.maximum(np.where(slot, -0.5, 0.0), level) + noise * slot, location='centroids')
    domain.set_boundary({tag: anuga.Reflective_boundary(domain)
                         for tag in domain.get_boundary_tags()})
    return domain, slot


class Test_lake_at_rest_step_wall(unittest.TestCase):

    def _disturbance(self, alg, finaltime=60.0, level=-0.08):
        domain, slot = _slot_domain(alg, level=level)
        w = domain.quantities['stage'].centroid_values
        for _ in domain.evolve(yieldstep=finaltime, finaltime=finaltime):
            pass
        return float(np.abs(w[slot] - level).max())

    def test_DE_ader2_slot_between_dry_banks_stays_at_rest(self):
        # Before the fix this was ~1e-1 or NaN by 60 s.
        self.assertLess(self._disturbance('DE_ader2'), 1.0e-7)

    def test_DE_ader2_slot_between_thinly_wet_banks_stays_at_rest(self):
        # A film on the banks thinner than a tenth of the slot depth still
        # counts as a bank: the damping fades with the bank's depth, it does
        # not switch off as soon as the bank is wet.
        self.assertLess(self._disturbance('DE_ader2', level=0.01), 1.0e-7)

    def test_DE1_slot_between_dry_banks_stays_at_rest(self):
        self.assertLess(self._disturbance('DE1'), 1.0e-7)

    def test_step_face_wall_is_zero_at_rest(self):
        # Well balanced: the wall flux vanishes for still water, so a lake at
        # rest with no disturbance does not move at all.
        domain, slot = _slot_domain('DE_ader2')
        domain.set_quantity('stage', np.where(slot, -0.08, 0.0), location='centroids')
        w = domain.quantities['stage'].centroid_values
        uh = domain.quantities['xmomentum'].centroid_values
        vh = domain.quantities['ymomentum'].centroid_values
        for _ in domain.evolve(yieldstep=10.0, finaltime=10.0):
            pass
        self.assertLess(np.abs(w[slot] + 0.08).max(), 1.0e-12)
        self.assertLess(np.abs(uh).max() + np.abs(vh).max(), 1.0e-12)


if __name__ == '__main__':
    unittest.main()
