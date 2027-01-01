"""Cells whose three neighbouring centroids lie on a line.

The second-order reconstruction fits a plane through those centroids and
divided by twice the area of their triangle without a check, so a line gave
NaN edge values. The middle one of three cells along a straight wall that
share one interior vertex is such a cell: it stands in for its missing
neighbour, and the three centroids are at the same distance from the wall.
"""
import unittest

import numpy as np

import anuga

POINTS = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [1.5, 1.2],
                   [0, 2.4], [3, 2.4], [1.5, 2.4]], float)
TRIANGLES = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 6, 4],
             [6, 7, 4], [7, 5, 4], [5, 0, 4]]
MIDDLE = 1      # the cell on the wall between two others


def fan_domain(alg, mode, bend=0.0, u=0.0):
    points = POINTS.copy()
    points[1, 1] += bend
    domain = anuga.Domain(points, TRIANGLES)
    domain.set_store(False)
    domain.set_flow_algorithm(alg)
    domain.set_compute_mode(mode)
    x = domain.centroid_coordinates[:, 0]
    domain.set_quantity('elevation', -1.0 - 0.05 * np.sin(x),
                        location='centroids')
    domain.set_quantity('stage', 0.0)
    if u:
        domain.set_quantity('xmomentum', u)
    domain.add_tracer('dye', initial_value=2.5)
    domain.set_boundary({tag: anuga.Reflective_boundary(domain)
                         for tag in domain.get_boundary_tags()})
    return domain


class Test_collinear_centroids(unittest.TestCase):

    def cases(self):
        for alg in ('DE0', 'DE1', 'DE_ader2'):
            for mode in ('legacy', 'unified'):
                yield alg, mode

    def test_mesh_has_collinear_centroids(self):
        """Guard the test itself: the middle wall cell must be degenerate."""
        domain = fan_domain('DE1', 'legacy')
        c = domain.centroid_coordinates[domain.surrogate_neighbours[MIDDLE]]
        a, b = c[1] - c[0], c[2] - c[0]
        self.assertEqual(domain.number_of_boundaries[MIDDLE], 1)
        self.assertLess(abs(a[0] * b[1] - a[1] * b[0]), 1.0e-14)

    def test_still_water_stays_still(self):
        for alg, mode in self.cases():
            # a wall bent by round-off only must behave like a straight one
            for bend in (0.0, 1.0e-13, 1.0e-9):
                with self.subTest(alg=alg, mode=mode, bend=bend):
                    domain = fan_domain(alg, mode, bend)
                    for _ in domain.evolve(yieldstep=1.0, finaltime=3.0):
                        pass
                    q = domain.quantities
                    np.testing.assert_allclose(
                        q['stage'].centroid_values, 0.0, atol=1.0e-12)
                    np.testing.assert_allclose(
                        q['xmomentum'].centroid_values, 0.0, atol=1.0e-12)
                    np.testing.assert_allclose(
                        domain.get_tracer('dye'), 2.5, atol=1.0e-12)

    def test_moving_water_conserves_volume(self):
        for alg, mode in self.cases():
            with self.subTest(alg=alg, mode=mode):
                domain = fan_domain(alg, mode, u=0.3)
                volume = domain.get_water_volume()
                for _ in domain.evolve(yieldstep=1.0, finaltime=3.0):
                    pass
                stage = domain.quantities['stage'].centroid_values
                self.assertTrue(np.isfinite(stage).all())
                self.assertLess(np.abs(stage).max(), 0.3)
                self.assertAlmostEqual(domain.get_water_volume(), volume,
                                       places=10)

    def test_edge_values_are_the_centroid_value(self):
        domain = fan_domain('DE1', 'legacy')
        x = domain.centroid_coordinates[:, 0]
        domain.set_quantity('stage', 0.01 * x, location='centroids')
        domain.distribute_to_vertices_and_edges()
        stage = domain.quantities['stage']
        np.testing.assert_allclose(stage.edge_values[MIDDLE],
                                   stage.centroid_values[MIDDLE], atol=1e-14)


if __name__ == '__main__':
    unittest.main()
