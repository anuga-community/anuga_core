"""Still water must stay still with low_froude on.

low_froude 1 and 2 scale the normal-momentum dissipation of the central-upwind
flux by the local Froude number. At rest that removed almost all of it, and
DE_ader2 at its default CFL of 1 blew up in a narrow slot (#548) and drifted
over a random, partly dry bed. Below Fr = 0.1 the flux now blends back to the
full dissipation (LOW_FROUDE_REST_FR in gpu_device_helpers.h).
"""

import unittest

import numpy as np

import anuga


def _slot_domain(alg, low_froude, rows=2, length=40.0, dx=5.0):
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
    domain.set_flow_algorithm(alg)
    domain.set_low_froude(low_froude)
    slot = np.abs(domain.centroid_coordinates[:, 1] - 5.0) < 0.4
    domain.set_quantity('elevation', np.where(slot, -0.5, 0.0), location='centroids')
    noise = 1.0e-8 * np.random.default_rng(0).uniform(-1, 1, len(domain))
    domain.set_quantity('stage', np.where(slot, -0.08 + noise, 0.0), location='centroids')
    domain.set_boundary({tag: anuga.Reflective_boundary(domain)
                         for tag in domain.get_boundary_tags()})
    return domain, slot


def _random_bed_domain(alg, low_froude):
    """Still water at 1.5 m over a random bed between 0 and 2 m."""
    domain = anuga.rectangular_cross_domain(30, 30, len1=30.0, len2=30.0)
    domain.set_store(False)
    domain.set_flow_algorithm(alg)
    domain.set_low_froude(low_froude)
    bed = np.random.default_rng(1).uniform(0.0, 2.0, len(domain))
    stage = np.maximum(bed, 1.5)
    noise = np.where(bed < 1.5, 1e-8 * np.random.default_rng(0).uniform(-1, 1, len(bed)), 0.0)
    domain.set_quantity('friction', 0.03)
    domain.set_quantity('elevation', bed, location='centroids')
    domain.set_quantity('stage', stage + noise, location='centroids')
    domain.set_boundary({tag: anuga.Reflective_boundary(domain)
                         for tag in domain.get_boundary_tags()})
    return domain, stage


class Test_low_froude_rest(unittest.TestCase):

    def _check_slot(self, alg, low_froude, rows):
        domain, slot = _slot_domain(alg, low_froude, rows=rows)
        w = domain.quantities['stage'].centroid_values
        for t in domain.evolve(yieldstep=10.0, finaltime=60.0):
            err = np.abs(w[slot] + 0.08).max()
            self.assertTrue(np.isfinite(err) and err < 1.0e-6,
                            f'{alg} low_froude {low_froude} rows {rows}: '
                            f'disturbance {err:.1e} m at t = {t:g} s')

    def _check_random_bed(self, alg, low_froude):
        domain, stage = _random_bed_domain(alg, low_froude)
        w = domain.quantities['stage'].centroid_values
        for t in domain.evolve(yieldstep=40.0, finaltime=200.0):
            err = np.abs(w - stage).max()
            self.assertTrue(np.isfinite(err) and err < 1.0e-6,
                            f'{alg} low_froude {low_froude}: '
                            f'disturbance {err:.1e} m at t = {t:g} s')

    def test_slot_DE_ader2_low_froude_1(self):
        for rows in (2, 3):
            self._check_slot('DE_ader2', 1, rows)

    def test_slot_DE_ader2_low_froude_2(self):
        for rows in (2, 3):
            self._check_slot('DE_ader2', 2, rows)

    def test_slot_DE1_low_froude_1(self):
        self._check_slot('DE1', 1, 2)

    def test_random_bed_DE_ader2_low_froude_1(self):
        self._check_random_bed('DE_ader2', 1)


if __name__ == '__main__':
    unittest.main()
