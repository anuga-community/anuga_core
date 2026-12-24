"""Taking water out of an inlet must not speed up the water left in it.

As a structure empties its inlet, the depth goes to zero. If the momentum does
not go with it, the film left behind moves at tens of m/s and sets the time step
of the whole model.
"""

import unittest
import warnings

import numpy as num

import anuga
from anuga import rectangular_cross_domain
from anuga.structures.boyd_box_operator import Boyd_box_operator
from anuga.structures.internal_boundary_operator import Internal_boundary_operator


def moving_film(mode, depth, speed=0.5):
    """A sloping basin 20 m x 10 m, ``depth`` of water moving at ``speed``."""
    d = rectangular_cross_domain(20, 10, len1=20.0, len2=10.0)
    d.set_name('inflow_momentum_dry')
    d.set_store(False)
    d.set_flow_algorithm('DE1')
    d.set_compute_mode(mode)
    d.set_quantity('elevation', lambda x, y: num.where(x < 10.0, 1.0, 0.0), location='centroids')
    d.set_quantity('stage', lambda x, y: num.where(x < 10.0, 1.0, 0.0) + depth, location='centroids')
    d.set_quantity('xmomentum', depth * speed, location='centroids')
    d.set_quantity('friction', 0.03)
    d.set_boundary({k: anuga.Reflective_boundary(d) for k in ('left', 'right', 'top', 'bottom')})
    return d


def top_speed(d, cells):
    h = d.quantities['stage'].centroid_values[cells] - d.quantities['elevation'].centroid_values[cells]
    q = num.hypot(d.quantities['xmomentum'].centroid_values[cells],
                  d.quantities['ymomentum'].centroid_values[cells])
    return float(num.max(q[h > 0.0] / h[h > 0.0])) if (h > 0.0).any() else 0.0


class Test_inflow_momentum_dry(unittest.TestCase):

    def one_step(self, op, d, timestep):
        d.timestep = timestep
        d.yieldstep = 1.0
        cells = op.inlets[0].triangle_indices
        before = top_speed(d, cells)
        held = op.inlets[0].get_total_water_volume()
        op()
        self.assertLess(op.inlets[0].get_total_water_volume(), 0.2 * held)    # nearly emptied
        return before, top_speed(d, cells)

    def test_internal_boundary(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            d = moving_film('legacy', 0.002)
            op = Internal_boundary_operator(d, lambda hw, tw: 20.0 if hw > tw else 0.0,
                                            end_points=[[7., 5.], [13., 5.]], width=4.0, enquiry_gap=1.0,
                                            force_constant_inlet_elevations=False, verbose=False)
            before, after = self.one_step(op, d, 0.1)
        self.assertLessEqual(after, before * (1 + 1e-9))

    def test_culvert(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            d = moving_film('legacy', 0.05)
            op = Boyd_box_operator(d, losses=1.5, width=4.0, height=1.0, end_points=[[7., 5.], [13., 5.]],
                                   enquiry_gap=1.0, smoothing_timescale=0.0, verbose=False)
            op.use_old_momentum_method = False
            before, after = self.one_step(op, d, 20.0)
        self.assertLessEqual(after, before * (1 + 1e-9))

    def test_compiled_culvert(self):
        """One long step of evolve(), where 'unified' mode uses the compiled kernel."""
        for mode in ('legacy', 'unified'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                d = moving_film(mode, 0.05, speed=0.01)
                op = Boyd_box_operator(d, losses=1.5, width=4.0, height=1.0, end_points=[[7., 5.], [13., 5.]],
                                       enquiry_gap=1.0, smoothing_timescale=0.0, verbose=False)
                op.use_old_momentum_method = False
                d.set_fixed_flux_timestep(20.0)
                d.set_CFL(1.0)
                for _ in d.evolve(yieldstep=20.0, finaltime=20.0):
                    pass
            cells = op.inlets[0].triangle_indices
            self.assertGreater(op.accumulated_flow, 0.1)                       # it took most of the water
            self.assertLessEqual(top_speed(d, cells), 0.01 * (1 + 1e-9))


if __name__ == '__main__':
    unittest.main()
