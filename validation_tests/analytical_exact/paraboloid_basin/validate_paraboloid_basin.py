"""Validate paraboloid basin oscillation (Thacker) against analytical solution."""

import sys
import unittest
import os
import numpy
import anuga

args = anuga.get_args()
indent = anuga.indent
verbose = args.verbose


class Test_results(unittest.TestCase):
    def setUp(self):
        for f in os.listdir('.'):
            if f.endswith(('.sww', '.msh', '.stdout', '.png')):
                os.remove(f)

    def test_paraboloid_basin(self):
        if verbose:
            print()
            print(indent + 'Running simulation script')

        res = anuga.run_anuga_script('numerical_paraboloid_basin.py', args=args)
        assert res == 0, 'numerical_paraboloid_basin.py failed with return code %d' % res

        if verbose:
            print(indent + 'Testing accuracy against analytical solution')

        import anuga.utilities.plot_utils as util
        from analytical_paraboloid_basin import analytic_sol

        p_st = util.get_output('paraboloid.sww')
        p2_st = util.get_centroids(p_st)

        # The stage error over wet cells, relative to the depth there and
        # weighted by area, at every output time in the first period of the
        # oscillation (2*pi/omega is about 56 s); the largest must be under
        # the tolerance. The run goes on to 200 s for the report, which shows
        # the slow damping over several periods; a first-order scheme (DE0)
        # loses amplitude steadily, so later times would test damping, not
        # correctness. Dividing by depth rather than stage matters: stage
        # passes through zero as the water sloshes, which made the old
        # stage-relative error spike to several hundred percent and the pass
        # or fail depend on the phase at the final time.
        areas = util.triangle_areas(p_st)
        errs = []
        for k, t in enumerate(p2_st.time):
            if t > 60.0:
                break
            w, u, h = analytic_sol(p2_st.x, p2_st.y, t)
            wet = h > 1e-6
            if numpy.any(wet):
                diff = numpy.abs(p2_st.stage[k, wet] - w[wet])
                errs.append(numpy.sum(areas[wet] * diff) / numpy.sum(areas[wet] * h[wet]))
        err = max(errs)

        print()
        print(indent + 'Largest stage L1 error relative to depth: %.2e' % err)

        # Over one period the worst is ~4% for DE0, ~2% for DE1, DE2, DE_ader2.
        assert err < 0.05, 'Stage L1 error relative to depth %.2e exceeds 0.05' % err


if __name__ == '__main__':
    suite = unittest.TestLoader().loadTestsFromTestCase(Test_results)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
