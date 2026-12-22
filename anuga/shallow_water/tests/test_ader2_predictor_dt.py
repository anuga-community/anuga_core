"""DE_ader2 must not depend on how often evolve yields (#574).

The ADER-2 predictor advances the edge values half a step before the flux
call. It used the previous step actually taken, and the last step before each
yield time is cut short, often to almost nothing. The step after it then had
almost no predictor: a forward-Euler step, which is unstable at DE_ader2's CFL
of 1. A small seiche in a closed basin grew with every yield, 60 % over ten
periods with ten yields a period.
"""

import unittest

import numpy as np

import anuga


def _seiche(yields_per_period, periods=4):
    """First-mode seiche, basin 100 m x 10 m, 2 m deep, 10 m triangles, no friction.
    Returns the west-wall stage after `periods` periods relative to the start."""
    L, h, a = 100.0, 2.0, 0.01
    domain = anuga.rectangular_cross_domain(10, 1, len1=L, len2=10.0)
    domain.set_store(False)
    domain.set_flow_algorithm('DE_ader2')
    domain.set_quantity('elevation', -h)
    domain.set_quantity('friction', 0.0)
    domain.set_quantity('stage', lambda x, y: a * np.cos(np.pi * x / L))
    domain.set_boundary({tag: anuga.Reflective_boundary(domain)
                         for tag in domain.get_boundary_tags()})
    T = 2 * L / np.sqrt(9.8 * h)
    west = domain.centroid_coordinates[:, 0] < 10.0
    w = domain.quantities['stage'].centroid_values
    w0 = w[west].mean()
    for _ in domain.evolve(yieldstep=T / yields_per_period, finaltime=periods * T):
        pass
    return w[west].mean() / w0


class Test_ader2_predictor_dt(unittest.TestCase):

    def test_seiche_does_not_depend_on_yieldstep(self):
        once = _seiche(1.0 / 4)      # a single yield, at the end
        often = _seiche(40)          # 160 yields, each with a short last step
        self.assertLess(once, 1.0)
        self.assertLess(often, 1.0, 'the seiche grows with frequent yields')
        self.assertAlmostEqual(once, often, delta=0.005)

    def test_predictor_step_is_cut_to_the_next_yield(self):
        domain = anuga.rectangular_cross_domain(2, 2)
        domain.set_flow_algorithm('DE_ader2')
        domain.set_store(False)
        self.assertEqual(domain._ader2_predictor_dt(1.0, 10.0), 0.0)   # bootstrap
        domain._ader2_cfl_dt = 0.5
        domain.relative_yieldtime = domain.relative_time + 0.01
        self.assertAlmostEqual(domain._ader2_predictor_dt(1.0, 10.0), 0.01)
        domain.relative_yieldtime = domain.relative_time + 2.0
        self.assertAlmostEqual(domain._ader2_predictor_dt(1.0, 10.0), 0.5)


if __name__ == '__main__':
    unittest.main()
