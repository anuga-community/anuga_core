"""In the unified mode an Internal_boundary_operator copies only its own cells.

The results must be exactly those of copying the whole domain, which the
environment variable ANUGA_GPU_LOCAL_SYNC=0 selects.
"""

import os
import unittest

import numpy as num

import anuga


def bridge_law(hw, tw):
    if hw < tw:
        return -bridge_law(tw, hw)
    return 3.0*(hw - tw)


class Idle_operator(anuga.Operator):
    """A host operator the device path knows nothing about."""

    def __call__(self):
        pass


class Source_operator(anuga.Operator):
    """A host operator which adds water to the first 40 cells."""

    def __call__(self):
        stage = self.domain.quantities['stage'].centroid_values
        stage[:40] += 0.01*self.domain.get_timestep()


def add_bridge(domain, x0, y):
    return anuga.Internal_boundary_operator(
        domain, bridge_law, width=8.0,
        end_points=[[x0, y], [x0 + 20.0, y]],
        use_velocity_head=False, smoothing_timescale=5.0,
        logging=False, verbose=False)


def run(local, rain=False, other_host_operator=False, rebuild=False,
        later=None):
    previous = os.environ.get('ANUGA_GPU_LOCAL_SYNC')
    os.environ['ANUGA_GPU_LOCAL_SYNC'] = '1' if local else '0'
    try:
        domain = anuga.rectangular_cross_domain(40, 10, 200.0, 50.0)
        domain.set_store(False)
        domain.set_quantity('elevation', lambda x, y: -x/200.0)
        domain.set_quantity('friction', 0.03)
        domain.set_quantity('stage', lambda x, y: num.where(x < 100.0, 1.0, -0.5))
        wall = anuga.Reflective_boundary(domain)
        domain.set_boundary({tag: wall for tag in
                             ['left', 'right', 'top', 'bottom']})
        domain.set_compute_mode('unified')

        structures = []
        # Two that share cells, so the order between them matters, and one
        # apart from them.
        for y, x0 in ((20.0, 90.0), (22.0, 90.0), (40.0, 95.0)):
            structures.append(add_bridge(domain, x0, y))
            if rain:
                anuga.Rate_operator(domain, rate=1.0e-4)
        if other_host_operator:
            Idle_operator(domain)

        # Two calls: a run may be continued.
        for finaltime in (6.0, 10.0):
            for _ in domain.evolve(yieldstep=2.0, finaltime=finaltime):
                pass
            if later is not None and finaltime == 6.0:
                if later == 'bridge':
                    structures.append(add_bridge(domain, 90.0, 10.0))
                else:
                    Source_operator(domain)
            if rebuild:
                # As many setters do: the next evolve() makes a new one.
                domain.gpu_interface = None

        state = {name: domain.quantities[name].centroid_values.copy()
                 for name in ('stage', 'xmomentum', 'ymomentum')}
        return state, domain, structures
    finally:
        if previous is None:
            del os.environ['ANUGA_GPU_LOCAL_SYNC']
        else:
            os.environ['ANUGA_GPU_LOCAL_SYNC'] = previous


class Test_gpu_local_structure_sync(unittest.TestCase):

    def check_same(self, **kwargs):
        full, _, full_structures = run(local=False, **kwargs)
        part, domain, part_structures = run(local=True, **kwargs)
        self.assertEqual(len(domain._gpu_local_operators), 3)
        for name in full:
            num.testing.assert_array_equal(part[name], full[name], err_msg=name)
        for a, b in zip(full_structures, part_structures):
            self.assertGreater(abs(b.accumulated_flow), 1.0)
            self.assertEqual(a.accumulated_flow, b.accumulated_flow)
        return domain, part_structures

    def test_bridges_alone(self):
        self.check_same()

    def test_bridges_between_rain_operators(self):
        self.check_same(rain=True)

    def test_interface_rebuilt_between_evolve_calls(self):
        # On a GPU build a reference kept to the old interface crashes the
        # next kernel (#623).
        self.check_same(rebuild=True)

    def test_another_host_operator_keeps_the_full_copy(self):
        _, domain, _ = run(local=True, other_host_operator=True)
        self.assertEqual(len(domain._gpu_local_operators), 0)

    def test_bridge_added_between_evolve_calls(self):
        full, _, full_structures = run(local=False, later='bridge')
        part, domain, part_structures = run(local=True, later='bridge')
        self.assertIn(part_structures[-1], domain._gpu_local_operators)
        self.assertEqual(len(domain._gpu_local_operators), 4)
        for name in full:
            num.testing.assert_array_equal(part[name], full[name], err_msg=name)
        self.assertEqual(part_structures[-1].accumulated_flow,
                         full_structures[-1].accumulated_flow)

    def test_host_operator_added_between_evolve_calls(self):
        full, _, _ = run(local=False, later='source')
        part, domain, _ = run(local=True, later='source')
        # It needs the whole domain, so the full copy comes back.
        self.assertEqual(len(domain._gpu_local_operators), 0)
        for name in full:
            num.testing.assert_array_equal(part[name], full[name], err_msg=name)


if __name__ == '__main__':
    unittest.main()
