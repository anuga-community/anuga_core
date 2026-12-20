#!/usr/bin/env python
"""Tests for shallow water physics: gravity, friction, bed slope, flat/sloped beds."""
import os
import unittest
from math import pi, sqrt
import numpy as num

from anuga.config import g, epsilon
from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular_cross, rectangular
from anuga.shallow_water.shallow_water_domain import Domain
from anuga.shallow_water.boundaries import Reflective_boundary
from anuga.abstract_2d_finite_volumes.generic_boundary_conditions import Dirichlet_boundary

class Test_Shallow_Water(unittest.TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass


    def test_gravity(self):
        #Assuming no friction

        from anuga.config import g

        a = [0.0, 0.0]
        b = [0.0, 2.0]
        c = [2.0, 0.0]
        d = [0.0, 4.0]
        e = [2.0, 2.0]
        f = [4.0, 0.0]

        points = [a, b, c, d, e, f]
        #             bac,     bce,     ecf,     dbe
        vertices = [[1,0,2], [1,2,4], [4,2,5], [3,1,4]]

        domain = Domain(points, vertices)

        #Set up for a gradient of (3,0) at mid triangle (bce)
        def slope(x, y):
            return 3*x

        h = 0.1
        def stage(x, y):
            return slope(x,y) + h

        domain.set_quantity('elevation', slope)
        domain.set_quantity('stage', stage)

        for name in domain.conserved_quantities:
            assert num.allclose(domain.quantities[name].explicit_update, 0)
            assert num.allclose(domain.quantities[name].semi_implicit_update, 0)

        #domain.compute_forcing_terms()
        from anuga.shallow_water.sw_domain_openmp_ext import gravity
        gravity(domain)



        assert num.allclose(domain.quantities['stage'].explicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].explicit_update,
                            -g*h*3)
        assert num.allclose(domain.quantities['ymomentum'].explicit_update, 0)


    def test_gravity_2(self):
        #Assuming no friction

        from anuga.config import g

        a = [0.0, 0.0]
        b = [0.0, 2.0]
        c = [2.0, 0.0]
        d = [0.0, 4.0]
        e = [2.0, 2.0]
        f = [4.0, 0.0]

        points = [a, b, c, d, e, f]
        #             bac,     bce,     ecf,     dbe
        vertices = [[1,0,2], [1,2,4], [4,2,5], [3,1,4]]

        domain = Domain(points, vertices)

        #Set up for a gradient of (3,0) at mid triangle (bce)
        def slope(x, y):
            return 3*x

        h = 15
        def stage(x, y):
            return h

        domain.set_quantity('elevation', slope)
        domain.set_quantity('stage', stage)

        for name in domain.conserved_quantities:
            assert num.allclose(domain.quantities[name].explicit_update, 0)
            assert num.allclose(domain.quantities[name].semi_implicit_update, 0)

        #domain.compute_forcing_terms()
        from anuga.shallow_water.sw_domain_openmp_ext import gravity
        gravity(domain)



        assert num.allclose(domain.quantities['stage'].explicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].explicit_update,
                            [-382.2, -323.4, -205.8, -382.2])
        assert num.allclose(domain.quantities['ymomentum'].explicit_update, 0)


    def test_gravity_wb(self):
        #Assuming no friction

        from anuga.config import g

        a = [0.0, 0.0]
        b = [0.0, 2.0]
        c = [2.0, 0.0]
        d = [0.0, 4.0]
        e = [2.0, 2.0]
        f = [4.0, 0.0]

        points = [a, b, c, d, e, f]
        #             bac,     bce,     ecf,     dbe
        vertices = [[1,0,2], [1,2,4], [4,2,5], [3,1,4]]

        domain = Domain(points, vertices)

        #Set up for a gradient of (3,0) at mid triangle (bce)
        def slope(x, y):
            return 3*x

        h = 0.1
        def stage(x, y):
            return slope(x,y)+h

        domain.set_quantity('elevation', slope)
        domain.set_quantity('stage', stage)

        for name in domain.conserved_quantities:
            assert num.allclose(domain.quantities[name].explicit_update, 0)
            assert num.allclose(domain.quantities[name].semi_implicit_update, 0)

        from anuga.shallow_water.sw_domain_openmp_ext import gravity_wb
        gravity_wb(domain)




        assert num.allclose(domain.quantities['stage'].explicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].explicit_update,
                            -g*h*3)
        assert num.allclose(domain.quantities['ymomentum'].explicit_update, 0)


    def test_gravity_wb_2(self):
        #Assuming no friction

        from anuga.config import g

        a = [0.0, 0.0]
        b = [0.0, 2.0]
        c = [2.0, 0.0]
        d = [0.0, 4.0]
        e = [2.0, 2.0]
        f = [4.0, 0.0]

        points = [a, b, c, d, e, f]
        #             bac,     bce,     ecf,     dbe
        vertices = [[1,0,2], [1,2,4], [4,2,5], [3,1,4]]

        domain = Domain(points, vertices)

        #Set up for a gradient of (3,0) at mid triangle (bce)
        def slope(x, y):
            return 3*x

        h = 15.0
        def stage(x, y):
            return h

        domain.set_quantity('elevation', slope)
        domain.set_quantity('stage', stage)

        for name in domain.conserved_quantities:
            assert num.allclose(domain.quantities[name].explicit_update, 0)
            assert num.allclose(domain.quantities[name].semi_implicit_update, 0)

        from anuga.shallow_water.sw_domain_openmp_ext import gravity_wb
        gravity_wb(domain)



        assert num.allclose(domain.quantities['stage'].explicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].explicit_update,
                            [-396.9, -308.7, -220.5, -396.9])
        assert num.allclose(domain.quantities['ymomentum'].explicit_update, 0)


    def test_manning_friction(self):
        """ Assuming flat manning frinction is default
        """
        from anuga.config import g

        a = [0.0, 0.0]
        b = [0.0, 2.0]
        c = [2.0, 0.0]
        d = [0.0, 4.0]
        e = [2.0, 2.0]
        f = [4.0, 0.0]

        points = [a, b, c, d, e, f]
        #             bac,     bce,     ecf,     dbe
        vertices = [[1,0,2], [1,2,4], [4,2,5], [3,1,4]]

        domain = Domain(points, vertices)
        # Mode-2 ('unified') computes friction on-device and never syncs the host
        # semi_implicit_update array this white-box test reads. Pin legacy to
        # exercise the in-Python forcing machinery it is written for.
        domain.set_compute_mode('legacy')

        domain.set_sloped_mannings_function(False)

        B = Reflective_boundary(domain)
        domain.set_boundary( {'exterior': B})

        #Set up for a gradient of (3,0) at mid triangle (bce)
        def slope(x, y):
            return 3*x

        h = 0.1
        def stage(x, y):
            return slope(x, y) + h

        eta = 0.07
        domain.set_quantity('elevation', slope)
        domain.set_quantity('stage', stage)
        domain.set_quantity('friction', eta)

        for name in domain.conserved_quantities:
            assert num.allclose(domain.quantities[name].explicit_update, 0)
            assert num.allclose(domain.quantities[name].semi_implicit_update, 0)

        domain.compute_forcing_terms()

        assert num.allclose(domain.quantities['stage'].explicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].explicit_update,
                            0)
        assert num.allclose(domain.quantities['ymomentum'].explicit_update, 0)

        assert num.allclose(domain.quantities['stage'].semi_implicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].semi_implicit_update,
                            0)
        assert num.allclose(domain.quantities['ymomentum'].semi_implicit_update,
                            0)

        #Create some momentum for friction to work with
        domain.set_quantity('xmomentum', 1)
        S = -g*eta**2 /  h**(7.0/3)

        domain.compute_forcing_terms()
        assert num.allclose(domain.quantities['stage'].semi_implicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].semi_implicit_update,
                            S)
        assert num.allclose(domain.quantities['ymomentum'].semi_implicit_update,
                            0)

        #A more complex example
        domain.quantities['stage'].semi_implicit_update[:] = 0.0
        domain.quantities['xmomentum'].semi_implicit_update[:] = 0.0
        domain.quantities['ymomentum'].semi_implicit_update[:] = 0.0

        domain.set_quantity('xmomentum', 3)
        domain.set_quantity('ymomentum', 4)

        S = -g*eta**2*5 /  h**(7.0/3)

        domain.compute_forcing_terms()

        assert num.allclose(domain.quantities['stage'].semi_implicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].semi_implicit_update,
                            3*S)
        assert num.allclose(domain.quantities['ymomentum'].semi_implicit_update,
                            4*S)


    def test_flat_manning_friction(self):
        from anuga.config import g

        a = [0.0, 0.0]
        b = [0.0, 2.0]
        c = [2.0, 0.0]
        d = [0.0, 4.0]
        e = [2.0, 2.0]
        f = [4.0, 0.0]

        points = [a, b, c, d, e, f]
        #             bac,     bce,     ecf,     dbe
        vertices = [[1,0,2], [1,2,4], [4,2,5], [3,1,4]]

        domain = Domain(points, vertices)
        # Mode-2 ('unified') computes friction on-device and never syncs the host
        # semi_implicit_update array this white-box test reads. Pin legacy to
        # exercise the in-Python forcing machinery it is written for.
        domain.set_compute_mode('legacy')
        B = Reflective_boundary(domain)
        domain.set_boundary( {'exterior': B})

        # Use the flat function which doesn't takes into account the extra
        # wetted area due to slope of bed
        domain.set_sloped_mannings_function(False)

        #Set up for a gradient of (3,0) at mid triangle (bce)
        def slope(x, y):
            return 3*x

        h = 0.1
        def stage(x, y):
            return slope(x, y) + h

        eta = 0.07
        domain.set_quantity('elevation', slope)
        domain.set_quantity('stage', stage)
        domain.set_quantity('friction', eta)

        for name in domain.conserved_quantities:
            assert num.allclose(domain.quantities[name].explicit_update, 0)
            assert num.allclose(domain.quantities[name].semi_implicit_update, 0)

        domain.compute_forcing_terms()

        assert num.allclose(domain.quantities['stage'].explicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].explicit_update,
                            0)
        assert num.allclose(domain.quantities['ymomentum'].explicit_update, 0)

        assert num.allclose(domain.quantities['stage'].semi_implicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].semi_implicit_update,
                            0)
        assert num.allclose(domain.quantities['ymomentum'].semi_implicit_update,
                            0)

        #Create some momentum for friction to work with
        domain.set_quantity('xmomentum', 1)
        S = -g*eta**2 /  h**(7.0/3)

        domain.compute_forcing_terms()
        assert num.allclose(domain.quantities['stage'].semi_implicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].semi_implicit_update,
                            S)
        assert num.allclose(domain.quantities['ymomentum'].semi_implicit_update,
                            0)

        #A more complex example
        domain.quantities['stage'].semi_implicit_update[:] = 0.0
        domain.quantities['xmomentum'].semi_implicit_update[:] = 0.0
        domain.quantities['ymomentum'].semi_implicit_update[:] = 0.0

        domain.set_quantity('xmomentum', 3)
        domain.set_quantity('ymomentum', 4)

        S = -g*eta**2*5 /  h**(7.0/3)

        domain.compute_forcing_terms()

        assert num.allclose(domain.quantities['stage'].semi_implicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].semi_implicit_update,
                            3*S)
        assert num.allclose(domain.quantities['ymomentum'].semi_implicit_update,
                            4*S)


    def test_sloped_manning_friction(self):
        from anuga.config import g

        a = [0.0, 0.0]
        b = [0.0, 2.0]
        c = [2.0, 0.0]
        d = [0.0, 4.0]
        e = [2.0, 2.0]
        f = [4.0, 0.0]

        points = [a, b, c, d, e, f]
        #             bac,     bce,     ecf,     dbe
        vertices = [[1,0,2], [1,2,4], [4,2,5], [3,1,4]]

        domain = Domain(points, vertices)
        # Mode-2 ('unified') computes friction on-device and never syncs the host
        # semi_implicit_update array this white-box test reads. Pin legacy to
        # exercise the in-Python forcing machinery it is written for.
        domain.set_compute_mode('legacy')
        B = Reflective_boundary(domain)
        domain.set_boundary( {'exterior': B})

        # Use the sloped function which takes into account the extra
        # wetted area due to slope of bed
        domain.set_sloped_mannings_function(True)

        #Set up for a gradient of (3,0) at mid triangle (bce)
        def slope(x, y):
            return 3*x

        h = 0.1
        def stage(x, y):
            return slope(x, y) + h

        eta = 0.07
        domain.set_quantity('elevation', slope)
        domain.set_quantity('stage', stage)
        domain.set_quantity('friction', eta)

        for name in domain.conserved_quantities:
            assert num.allclose(domain.quantities[name].explicit_update, 0)
            assert num.allclose(domain.quantities[name].semi_implicit_update, 0)

        domain.compute_forcing_terms()

        assert num.allclose(domain.quantities['stage'].explicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].explicit_update,
                            0)
        assert num.allclose(domain.quantities['ymomentum'].explicit_update, 0)

        assert num.allclose(domain.quantities['stage'].semi_implicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].semi_implicit_update,
                            0)
        assert num.allclose(domain.quantities['ymomentum'].semi_implicit_update,
                            0)

        #Create some momentum for friction to work with
        domain.set_quantity('xmomentum', 1)
        S = -g*eta**2 /  h**(7.0/3) * sqrt(10)

        domain.compute_forcing_terms()
        assert num.allclose(domain.quantities['stage'].semi_implicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].semi_implicit_update,
                            S)
        assert num.allclose(domain.quantities['ymomentum'].semi_implicit_update,
                            0)

        #A more complex example
        domain.quantities['stage'].semi_implicit_update[:] = 0.0
        domain.quantities['xmomentum'].semi_implicit_update[:] = 0.0
        domain.quantities['ymomentum'].semi_implicit_update[:] = 0.0

        domain.set_quantity('xmomentum', 3)
        domain.set_quantity('ymomentum', 4)

        S = -g*eta**2*5 /  h**(7.0/3) * sqrt(10.0)

        domain.compute_forcing_terms()

        assert num.allclose(domain.quantities['stage'].semi_implicit_update, 0)
        assert num.allclose(domain.quantities['xmomentum'].semi_implicit_update,
                            3*S)
        assert num.allclose(domain.quantities['ymomentum'].semi_implicit_update,
                            4*S)


    def test_second_order_flat_bed_onestep(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        #Create basic mesh
        points, vertices, boundary = rectangular(6, 6)

        #Create shallow water domain
        domain = Domain(points, vertices, boundary)
        domain.set_flow_algorithm('DE0')
        domain.smooth = False
        domain.default_order = 2
        domain.beta_w = 0.9
        domain.beta_w_dry = 0.9
        domain.beta_uh = 0.9
        domain.beta_uh_dry = 0.9
        domain.beta_vh = 0.9
        domain.beta_vh_dry = 0.9
        domain.H0 = 1.0e-3

        # Boundary conditions
        Br = Reflective_boundary(domain)
        Bd = Dirichlet_boundary([0.1, 0., 0.])
        domain.set_boundary({'left': Bd, 'right': Br, 'top': Br, 'bottom': Br})

        domain.check_integrity()

        # Evolution
        for t in domain.evolve(yieldstep=0.05, finaltime=0.05):
            pass

        # Data from earlier version of abstract_2d_finite_volumes
        assert num.allclose(domain.recorded_min_timestep, 0.03571428571428564)
        assert num.allclose(domain.recorded_max_timestep, 0.03571428571428564)

        msg = ("domain.quantities['stage'].centroid_values[:12]=%s"
               % str(domain.quantities['stage'].centroid_values[:12]))
        assert num.allclose(domain.quantities['stage'].centroid_values[:12],
                            [0.00117244, 0.025897, 0.00200148, 0.025897,
                             0.00200148, 0.025897, 0.00200148, 0.025897,
                             0.00200148, 0.025897, 0.00200148, 0.02672604
                            ]), msg

        domain.distribute_to_vertices_and_edges()

        assert num.allclose(domain.quantities['stage'].vertex_values[:12,0],
                            [-0.00104301, 0.025897, 0.00020015, 0.025897,
                              0.00020015, 0.025897, 0.00020015, 0.025897,
                              0.00020015, 0.025897, 0.00011501, 0.02672604])

        assert num.allclose(domain.quantities['stage'].vertex_values[:12,1],
                            [0.00328283, 0.025897, 0.00020015, 0.025897,
                             0.00020015, 0.025897, 0.00020015, 0.025897,
                             0.00020015, 0.025897, 0.00028528, 0.02672604])

        assert num.allclose(domain.quantities['stage'].vertex_values[:12,2],
                            [0.0012775, 0.025897, 0.00560414, 0.025897,
                             0.00560414, 0.025897, 0.00560414, 0.025897,
                             0.00560414, 0.025897, 0.00560414, 0.02672604])


        assert num.allclose(domain.quantities['xmomentum'].centroid_values[:12],
                            [0.000189, 0.0042, 0.000189, 0.0042,
                             0.000189, 0.0042, 0.000189, 0.0042,
                             0.000189, 0.0042, 0.000189, 0.0042])


        assert num.allclose(domain.quantities['ymomentum'].centroid_values[:12],
                            [-1.89000000e-04, 0.00000000e+00, 0.00000000e+00,
                              0.00000000e+00, -5.57589689e-20, -2.78794844e-20,
                              8.36384533e-20,  0.00000000e+00, -3.06674329e-19,
                              0.00000000e+00,  2.23035875e-19, -1.89000000e-04])


        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_second_order_flat_bed_moresteps(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        points, vertices, boundary = rectangular(6, 6)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)
        domain.smooth = False
        domain.default_order = 2

        # Boundary conditions
        Br = Reflective_boundary(domain)
        Bd = Dirichlet_boundary([0.1, 0., 0.])
        domain.set_boundary({'left': Bd, 'right': Br, 'top': Br, 'bottom': Br})

        domain.check_integrity()

        # Evolution
        for t in domain.evolve(yieldstep=0.05, finaltime=0.1):
            pass

        # Data from earlier version of abstract_2d_finite_volumes
        #assert allclose(domain.recorded_min_timestep, 0.0396825396825)
        #assert allclose(domain.recorded_max_timestep, 0.0396825396825)

        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_flatbed_first_order(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        N = 8
        points, vertices, boundary = rectangular(N, N)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)
        domain.set_flow_algorithm('DE0')
        domain.smooth = False
        domain.default_order = 1
        domain.H0 = 1.0e-3 # As suggested in the manual

        # Boundary conditions
        Br = Reflective_boundary(domain)
        Bd = Dirichlet_boundary([0.2, 0., 0.])

        domain.set_boundary({'left': Bd, 'right': Br, 'top': Br, 'bottom': Br})
        domain.check_integrity()

        # Evolution
        for t in domain.evolve(yieldstep=0.02, finaltime=0.5):
            pass


        assert num.allclose(domain.quantities['xmomentum'].\
                            edge_values[:4, 0],
                            [0.07787221174, 0.07787221174, 0.07611748396, 0.07679717225])

        assert num.allclose(domain.quantities['xmomentum'].\
                            edge_values[:4, 1],
                            [0.08274701406, 0.07500174616, 0.07467122034, 0.07709624966])

        assert num.allclose(domain.quantities['xmomentum'].\
                            edge_values[:4, 2],
                            [0.08213019522, 0.05624683585, 0.07919415261, 0.06622246461])
        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_flatbed_second_order(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        N = 8
        points, vertices, boundary = rectangular(N, N)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)
        domain.set_flow_algorithm('DE0')
        domain.smooth = False
        domain.default_order = 2
        domain.beta_w = 0.9
        domain.beta_w_dry = 0.9
        domain.beta_uh = 0.9
        domain.beta_uh_dry = 0.9
        domain.beta_vh = 0.9
        domain.beta_vh_dry = 0.9

        domain.H0 = 1.0e-3 # As suggested in the manual
        domain.use_centroid_velocities = False # Backwards compatibility (8/5/8)
        domain.set_maximum_allowed_speed(1.0)

        # Boundary conditions
        Br = Reflective_boundary(domain)
        Bd = Dirichlet_boundary([0.2, 0., 0.])

        domain.set_boundary({'left': Bd, 'right': Br, 'top': Br, 'bottom': Br})
        domain.check_integrity()

        # Evolution
        for t in domain.evolve(yieldstep=0.01, finaltime=0.03):
            pass

        msg = 'Min timestep was %f instead of %f' % (domain.recorded_min_timestep,
                                                     0.018940360)
        assert num.allclose(domain.recorded_min_timestep, 0.018940360), msg

        msg = 'Max timestep was %f instead of %f' % (domain.recorded_max_timestep,
                                                     0.018940360)
        assert num.allclose(domain.recorded_max_timestep, 0.018940360), msg

        W_0 = [-0.00524972, 0.05350326, 0.00077479, 0.05356756]
        UH_0 = [-0.00271431, 0.02744767, 0.00023944, 0.02746294]
        VH_0 = [1.10413075e-03, 2.62134850e-04, -2.72890315e-05, 2.77104392e-04]


        assert num.allclose(domain.quantities['stage'].vertex_values[:4, 0], W_0)
        assert num.allclose(domain.quantities['xmomentum'].vertex_values[:4, 0], UH_0)
        assert num.allclose(domain.quantities['ymomentum'].vertex_values[:4, 0], VH_0)


        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_flatbed_second_order_vmax_0(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        N = 8
        points, vertices, boundary = rectangular(N, N)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)
        domain.set_flow_algorithm('DE0')
        domain.smooth = False
        domain.default_order = 2
        domain.beta_w = 0.9
        domain.beta_w_dry = 0.9
        domain.beta_uh = 0.9
        domain.beta_uh_dry = 0.9
        domain.beta_vh = 0.9
        domain.beta_vh_dry = 0.9
        domain.maximum_allowed_speed = 0.0    # Makes it like the 'oldstyle'
        domain.H0 = 1.0e-3 # As suggested in the manual
        domain.use_centroid_velocities = False # Backwards compatibility (8/5/8)

        # Boundary conditions
        Br = Reflective_boundary(domain)
        Bd = Dirichlet_boundary([0.2, 0., 0.])

        domain.set_boundary({'left': Bd, 'right': Br, 'top': Br, 'bottom': Br})
        domain.check_integrity()

        # Evolution
        for t in domain.evolve(yieldstep=0.01, finaltime=0.03):
            pass

        assert num.allclose(domain.recorded_min_timestep, 0.018940360210353942)
        assert num.allclose(domain.recorded_max_timestep, 0.018940360210353942)

        UH_EX = [-0.00271431, 0.02744767,  0.00023944, 0.02746294]
        VH_EX = [1.10413075e-03, 2.62134850e-04, -2.72890315e-05, 2.77104392e-04]

        assert num.allclose(domain.quantities['xmomentum'].vertex_values[:4, 0], UH_EX)
        assert num.allclose(domain.quantities['ymomentum'].vertex_values[:4, 0], VH_EX)

        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_flatbed_second_order_distribute(self):
        #Use real data from anuga.abstract_2d_finite_volumes 2
        #painfully setup and extracted.

        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        N = 8
        points, vertices, boundary = rectangular(N, N)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)
        domain.set_flow_algorithm('DE0')
        domain.smooth = False
        domain.default_order=domain._order_ = 2
        domain.beta_w = 0.9
        domain.beta_w_dry = 0.9
        domain.beta_uh = 0.9
        domain.beta_uh_dry = 0.9
        domain.beta_vh = 0.9
        domain.beta_vh_dry = 0.9

        domain.H0 = 1.0e-3 # ANUGA manual 28/5/9

        # Boundary conditions
        Br = Reflective_boundary(domain)
        Bd = Dirichlet_boundary([0.2, 0., 0.])

        domain.set_boundary({'left': Bd, 'right': Br, 'top': Br, 'bottom': Br})
        domain.check_integrity()

        for V in [False, True]:
            if V:
                # Set centroids as if system had been evolved
                L = num.zeros(2*N*N, float)
                L[:32] = [7.21205592e-003, 5.35214298e-002, 1.00910824e-002,
                          5.35439433e-002, 1.00910824e-002, 5.35439433e-002,
                          1.00910824e-002, 5.35439433e-002, 1.00910824e-002,
                          5.35439433e-002, 1.00910824e-002, 5.35439433e-002,
                          1.00910824e-002, 5.35393928e-002, 1.02344264e-002,
                          5.59605058e-002, 0.00000000e+000, 3.31027800e-004,
                          0.00000000e+000, 4.37962142e-005, 0.00000000e+000,
                          4.37962142e-005, 0.00000000e+000, 4.37962142e-005,
                          0.00000000e+000, 4.37962142e-005, 0.00000000e+000,
                          4.37962142e-005, 0.00000000e+000, 4.37962142e-005,
                          0.00000000e+000, 5.57305948e-005]

                X = num.zeros(2*N*N, float)
                X[:32] = [6.48351607e-003, 3.68571894e-002, 8.50733285e-003,
                          3.68731327e-002, 8.50733285e-003, 3.68731327e-002,
                          8.50733285e-003, 3.68731327e-002, 8.50733285e-003,
                          3.68731327e-002, 8.50733285e-003, 3.68731327e-002,
                          8.50733285e-003, 3.68693861e-002, 8.65220973e-003,
                          3.85055387e-002, 0.00000000e+000, 2.86060840e-004,
                          0.00000000e+000, 3.58905503e-005, 0.00000000e+000,
                          3.58905503e-005, 0.00000000e+000, 3.58905503e-005,
                          0.00000000e+000, 3.58905503e-005, 0.00000000e+000,
                          3.58905503e-005, 0.00000000e+000, 3.58905503e-005,
                          0.00000000e+000, 4.57662812e-005]

                Y = num.zeros(2*N*N, float)
                Y[:32] = [-1.39463104e-003, 6.15600298e-004, -6.03637382e-004,
                          6.18272251e-004, -6.03637382e-004, 6.18272251e-004,
                          -6.03637382e-004, 6.18272251e-004, -6.03637382e-004,
                          6.18272251e-004, -6.03637382e-004, 6.18272251e-004,
                          -6.03637382e-004, 6.18599320e-004, -6.74622797e-004,
                          -1.48934756e-004, 0.00000000e+000, -5.35079969e-005,
                          0.00000000e+000, -2.57264987e-005, 0.00000000e+000,
                          -2.57264987e-005, 0.00000000e+000, -2.57264987e-005,
                          0.00000000e+000, -2.57264987e-005, 0.00000000e+000,
                          -2.57264987e-005, 0.00000000e+000, -2.57264987e-005,
                          0.00000000e+000, -2.57635178e-005]

                domain.set_quantity('stage', L, location='centroids')
                domain.set_quantity('xmomentum', X, location='centroids')
                domain.set_quantity('ymomentum', Y, location='centroids')

                domain.check_integrity()
            else:
                # Evolution
                for t in domain.evolve(yieldstep=0.01, finaltime=0.03):
                    pass

                assert num.allclose(domain.recorded_min_timestep, 0.018940360)
                assert num.allclose(domain.recorded_max_timestep, 0.018940360)


            #Centroids were correct but not vertices.
            #Hence the check of distribute below.

            if not V:

                W_EX = [0.00519999, 0.05350326, 0.00786757, 0.05356756]
                UH_EX = [0.0026886, 0.02746638, 0.00346158, 0.02746294]
                VH_EX = [-0.00109367, 0.00026213, -0.0002771, 0.0002771]

                assert num.allclose(domain.quantities['stage'].centroid_values[:4], W_EX)
                assert num.allclose(domain.quantities['xmomentum'].centroid_values[:4], UH_EX)
                assert num.allclose(domain.quantities['ymomentum'].centroid_values[:4], VH_EX)

                assert num.allclose(domain.quantities['xmomentum'].centroid_values[17], 0.0, atol=1.0e-3)
            else:
                assert num.allclose(domain.quantities['xmomentum'].\
                                        centroid_values[17],
                                    0.00028606084)
                return #FIXME - Bailout for V True

            import copy

            XX = copy.copy(domain.quantities['xmomentum'].centroid_values)
            assert num.allclose(domain.quantities['xmomentum'].centroid_values,
                                XX)

            domain.distribute_to_vertices_and_edges()

            assert num.allclose(domain.quantities['xmomentum'].centroid_values[17], 0.0, atol=1.0e-3)


            UH_EX = [-0.00271431,  0.02744767,  0.00023944,  0.02746294]
            VH_EX = [1.10413075e-03,  2.62134850e-04, -2.72890315e-05,  2.77104392e-04]



            assert num.allclose(domain.quantities['xmomentum'].vertex_values[:4,0],
                    UH_EX)

            assert num.allclose(domain.quantities['ymomentum'].vertex_values[:4,0],
                    VH_EX)


        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_bedslope_problem_first_order(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        points, vertices, boundary = rectangular(6, 6)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)
        domain.smooth = False
        domain.default_order = 1

        # Bed-slope and friction
        def x_slope(x, y):
            return -x / 3

        domain.set_quantity('elevation', x_slope)

        # Boundary conditions
        Br = Reflective_boundary(domain)
        domain.set_boundary({'left': Br, 'right': Br, 'top': Br, 'bottom': Br})

        # Initial condition
        domain.set_quantity('stage', expression='elevation+0.05')
        domain.check_integrity()

        # Evolution
        for t in domain.evolve(yieldstep=0.05, finaltime=0.05):
            pass

        # FIXME (Ole): Need some other assertion here!
        #assert allclose(domain.recorded_min_timestep, 0.050010003001)
        #assert allclose(domain.recorded_max_timestep, 0.050010003001)

        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_bedslope_problem_first_order_moresteps_low_froude_0(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        points, vertices, boundary = rectangular(6, 6)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)
        domain.smooth = False
        domain.default_order = 1

        domain.set_low_froude(0)

        # FIXME (Ole): Need tests where these two are commented out
        domain.H0 = 0                         # Backwards compatibility (6/2/7)
        domain.tight_slope_limiters = 0       # Backwards compatibility (14/4/7)
        domain.use_centroid_velocities = 0    # Backwards compatibility (7/5/8)

        # Bed-slope and friction
        def x_slope(x, y):
            return -x / 3

        domain.set_quantity('elevation', x_slope)

        # Boundary conditions
        Br = Reflective_boundary(domain)
        domain.set_boundary({'left': Br, 'right': Br, 'top': Br, 'bottom': Br})

        # Initial condition
        domain.set_quantity('stage', expression='elevation+0.05')
        domain.check_integrity()

        # Evolution
        for t in domain.evolve(yieldstep=0.05, finaltime=0.5):
            pass


        W_EX = num.array([-0.02933253668, -0.01091747371, -0.0278256394, -0.01057725902,
                          -0.02746697547, -0.01033124386, -0.0272481337, -0.01019733354,
                          -0.02684617383, -0.009650066394, -0.02495054007, -0.007060890905,
                          -0.06890598998, -0.0630370709, -0.07568446497, -0.06161589103,
                          -0.07566124068, -0.06125338411, -0.07537551163, -0.06094291291,
                          -0.07488435813, -0.06058908004, -0.07465554333, -0.06045193813,
                          -0.122059559, -0.1070179373, -0.1231842185, -0.1079567226,
                          -0.1230267129, -0.1076374374, -0.1227970249, -0.1073137616,
                          -0.1221477211, -0.1071946048, -0.1228381425, -0.1085894477,
                          -0.1638997091, -0.1530436898, -0.1642824807, -0.1529872522,
                          -0.1643059645, -0.1525404316, -0.1640710153, -0.152360207,
                          -0.163907018, -0.1518768932, -0.1646011083, -0.155497419,
                          -0.2083898029, -0.1991270168, -0.2084563686, -0.1970953493,
                          -0.2064898498, -0.1966399938, -0.2052569517, -0.1963145257,
                          -0.2044629849, -0.1957845243, -0.2073569262, -0.1956528217,
                          -0.1402286759, -0.1426265908, -0.1377413147, -0.141323953,
                          -0.1370752618, -0.1404163901, -0.1359476453, -0.1391070865,
                          -0.1353359388, -0.1393996018, -0.1328637951, -0.136308499])


        #Data from earlier version of abstract_2d_finite_volumes
        assert num.allclose(domain.quantities['stage'].centroid_values, W_EX)


        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_bedslope_problem_first_order_moresteps_low_froude_1(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        points, vertices, boundary = rectangular(6, 6)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)
        domain.smooth = False
        domain.default_order = 1

        domain.set_low_froude(0)

        # FIXME (Ole): Need tests where these two are commented out
        domain.H0 = 0                         # Backwards compatibility (6/2/7)
        domain.tight_slope_limiters = 0       # Backwards compatibility (14/4/7)
        domain.use_centroid_velocities = 0    # Backwards compatibility (7/5/8)

        # Bed-slope and friction
        def x_slope(x, y):
            return -x / 3

        domain.set_quantity('elevation', x_slope)

        # Boundary conditions
        Br = Reflective_boundary(domain)
        domain.set_boundary({'left': Br, 'right': Br, 'top': Br, 'bottom': Br})

        # Initial condition
        domain.set_quantity('stage', expression='elevation+0.05')
        domain.check_integrity()

        # Evolution
        for t in domain.evolve(yieldstep=0.05, finaltime=0.5):
            pass


        W_EX = num.array([-0.02933253668, -0.01091747371, -0.0278256394, -0.01057725902,
                          -0.02746697547, -0.01033124386, -0.0272481337, -0.01019733354,
                          -0.02684617383, -0.009650066394, -0.02495054007, -0.007060890905,
                          -0.06890598998, -0.0630370709, -0.07568446497, -0.06161589103,
                          -0.07566124068, -0.06125338411, -0.07537551163, -0.06094291291,
                          -0.07488435813, -0.06058908004, -0.07465554333, -0.06045193813,
                          -0.122059559, -0.1070179373, -0.1231842185, -0.1079567226,
                          -0.1230267129, -0.1076374374, -0.1227970249, -0.1073137616,
                          -0.1221477211, -0.1071946048, -0.1228381425, -0.1085894477,
                          -0.1638997091, -0.1530436898, -0.1642824807, -0.1529872522,
                          -0.1643059645, -0.1525404316, -0.1640710153, -0.152360207,
                          -0.163907018, -0.1518768932, -0.1646011083, -0.155497419,
                          -0.2083898029, -0.1991270168, -0.2084563686, -0.1970953493,
                          -0.2064898498, -0.1966399938, -0.2052569517, -0.1963145257,
                          -0.2044629849, -0.1957845243, -0.2073569262, -0.1956528217,
                          -0.1402286759, -0.1426265908, -0.1377413147, -0.141323953,
                          -0.1370752618, -0.1404163901, -0.1359476453, -0.1391070865,
                          -0.1353359388, -0.1393996018, -0.1328637951, -0.136308499])


        #Data from earlier version of abstract_2d_finite_volumes
        assert num.allclose(domain.quantities['stage'].centroid_values, W_EX)


        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_bedslope_problem_second_order_one_step(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        points, vertices, boundary = rectangular(6, 6)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)
        domain.smooth = False
        domain.default_order = 2
        domain.beta_w = 0.9
        domain.beta_w_dry = 0.9
        domain.beta_uh = 0.9
        domain.beta_uh_dry = 0.9
        domain.beta_vh = 0.9
        domain.beta_vh_dry = 0.9


        # FIXME (Ole): Need tests where this is commented out
        domain.tight_slope_limiters = 0       # Backwards compatibility (14/4/7)
        domain.use_centroid_velocities = 0    # Backwards compatibility (7/5/8)

        # Bed-slope and friction at vertices (and interpolated elsewhere)
        def x_slope(x, y):
            return -x / 3

        domain.set_quantity('elevation', x_slope)

        # Boundary conditions
        Br = Reflective_boundary(domain)
        domain.set_boundary({'left': Br, 'right': Br, 'top': Br, 'bottom': Br})

        #Initial condition
        domain.set_quantity('stage', expression='elevation+0.05')
        domain.check_integrity()

        assert num.allclose(domain.quantities['stage'].centroid_values,
                            [ 0.01296296,  0.03148148,  0.01296296,
                              0.03148148,  0.01296296,  0.03148148,
                              0.01296296,  0.03148148,  0.01296296,
                              0.03148148,  0.01296296,  0.03148148,
                             -0.04259259, -0.02407407, -0.04259259,
                             -0.02407407, -0.04259259, -0.02407407,
                             -0.04259259, -0.02407407, -0.04259259,
                             -0.02407407, -0.04259259, -0.02407407,
                             -0.09814815, -0.07962963, -0.09814815,
                             -0.07962963, -0.09814815, -0.07962963,
                             -0.09814815, -0.07962963, -0.09814815,
                             -0.07962963, -0.09814815, -0.07962963,
                             -0.1537037,  -0.13518519, -0.1537037,
                             -0.13518519, -0.1537037,  -0.13518519,
                             -0.1537037 , -0.13518519, -0.1537037,
                             -0.13518519, -0.1537037,  -0.13518519,
                             -0.20925926, -0.19074074, -0.20925926,
                             -0.19074074, -0.20925926, -0.19074074,
                             -0.20925926, -0.19074074, -0.20925926,
                             -0.19074074, -0.20925926, -0.19074074,
                             -0.26481481, -0.2462963,  -0.26481481,
                             -0.2462963,  -0.26481481, -0.2462963,
                             -0.26481481, -0.2462963,  -0.26481481,
                             -0.2462963,  -0.26481481, -0.2462963])


        # Evolution
        for t in domain.evolve(yieldstep=0.05, finaltime=0.05):
            pass



        W_EX = [ 0.01571282,  0.02678718,  0.01765727,  0.02678718,  0.01765727,
        0.02678718,  0.01765727,  0.02678718,  0.01765727,  0.02678718,
        0.01765727,  0.02873162, -0.04259259, -0.02407407, -0.04259259,
       -0.02407407, -0.04259259, -0.02407407, -0.04259259, -0.02407407,
       -0.04259259, -0.02407407, -0.04259259, -0.02407407, -0.09814815,
       -0.07962963, -0.09814815, -0.07962963, -0.09814815, -0.07962963,
       -0.09814815, -0.07962963, -0.09814815, -0.07962963, -0.09814815,
       -0.07962963, -0.1537037 , -0.13518519, -0.1537037 , -0.13518519,
       -0.1537037 , -0.13518519, -0.1537037 , -0.13518519, -0.1537037 ,
       -0.13518519, -0.1537037 , -0.13518519, -0.20925926, -0.19074074,
       -0.20925926, -0.19074074, -0.20925926, -0.19074074, -0.20925926,
       -0.19074074, -0.20925926, -0.19074074, -0.20925926, -0.19074074,
       -0.26206496, -0.2509906 , -0.26012051, -0.2509906 , -0.26012051,
       -0.2509906 , -0.26012051, -0.2509906 , -0.26012051, -0.2509906 ,
       -0.26012051, -0.24904616]


        assert num.allclose(domain.quantities['stage'].centroid_values, W_EX)


        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_bedslope_problem_second_order_two_steps(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        points, vertices, boundary = rectangular(6, 6)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)

        domain.set_low_froude(0)

        domain.smooth = False
        domain.default_order = 2
        domain.beta_w = 0.9
        domain.beta_w_dry = 0.9
        domain.beta_uh = 0.9
        domain.beta_uh_dry = 0.9
        domain.beta_vh = 0.9
        domain.beta_vh_dry = 0.9

        # FIXME (Ole): Need tests where this is commented out
        domain.tight_slope_limiters = 0    # Backwards compatibility (14/4/7)
        domain.H0 = 0    # Backwards compatibility (6/2/7)
        domain.use_centroid_velocities = 0    # Backwards compatibility (7/5/8)

        # Bed-slope and friction at vertices (and interpolated elsewhere)
        def x_slope(x, y):
            return -x / 3

        domain.set_quantity('elevation', x_slope)

        # Boundary conditions
        Br = Reflective_boundary(domain)
        domain.set_boundary({'left': Br, 'right': Br, 'top': Br, 'bottom': Br})

        # Initial condition
        domain.set_quantity('stage', expression='elevation+0.05')
        domain.check_integrity()

        assert num.allclose(domain.quantities['stage'].centroid_values,
                            [ 0.01296296,  0.03148148,  0.01296296,
                              0.03148148,  0.01296296,  0.03148148,
                              0.01296296,  0.03148148,  0.01296296,
                              0.03148148,  0.01296296,  0.03148148,
                             -0.04259259, -0.02407407, -0.04259259,
                             -0.02407407, -0.04259259, -0.02407407,
                             -0.04259259, -0.02407407, -0.04259259,
                             -0.02407407, -0.04259259, -0.02407407,
                             -0.09814815, -0.07962963, -0.09814815,
                             -0.07962963, -0.09814815, -0.07962963,
                             -0.09814815, -0.07962963, -0.09814815,
                             -0.07962963, -0.09814815, -0.07962963,
                             -0.1537037 , -0.13518519, -0.1537037,
                             -0.13518519, -0.1537037,  -0.13518519,
                             -0.1537037 , -0.13518519, -0.1537037,
                             -0.13518519, -0.1537037,  -0.13518519,
                             -0.20925926, -0.19074074, -0.20925926,
                             -0.19074074, -0.20925926, -0.19074074,
                             -0.20925926, -0.19074074, -0.20925926,
                             -0.19074074, -0.20925926, -0.19074074,
                             -0.26481481, -0.2462963,  -0.26481481,
                             -0.2462963,  -0.26481481, -0.2462963,
                             -0.26481481, -0.2462963,  -0.26481481,
                             -0.2462963,  -0.26481481, -0.2462963])

        # Evolution
        for t in domain.evolve(yieldstep=0.05, finaltime=0.1):
            pass

        # Data from earlier version of abstract_2d_finite_volumes ft=0.1
        assert num.allclose(domain.recorded_min_timestep, 0.0344607459654)
        assert num.allclose(domain.recorded_max_timestep, 0.0391090502542)



        W_EX = [ 0.01308246,  0.02201217,  0.01358687,  0.023575  ,  0.01370201,
        0.0235574 ,  0.01370201,  0.02355753,  0.0136998 ,  0.02361447,
        0.01454146,  0.02507853, -0.04254524, -0.022535  , -0.04260359,
       -0.0225144 , -0.04263851, -0.02252512, -0.04263809, -0.02252512,
       -0.04264303, -0.02249883, -0.04257228, -0.02296247, -0.0981472 ,
       -0.07964098, -0.09814502, -0.07968513, -0.09814337, -0.07968807,
       -0.09814296, -0.07968807, -0.09814296, -0.07968807, -0.09814555,
       -0.07965964, -0.15368138, -0.13518778, -0.15366285, -0.13519037,
       -0.15366285, -0.13519037, -0.15366285, -0.13518996, -0.15366479,
       -0.13518832, -0.15369898, -0.13518613, -0.21012122, -0.19071462,
       -0.21066837, -0.19057453, -0.21064807, -0.19057613, -0.21064807,
       -0.19057519, -0.21067682, -0.19061141, -0.21080033, -0.19066023,
       -0.25755282, -0.24897294, -0.25604086, -0.24820174, -0.25598276,
       -0.24820504, -0.25598272, -0.24820504, -0.2559903 , -0.2480719 ,
       -0.25395141, -0.24799187]


        assert num.allclose(domain.quantities['stage'].centroid_values, W_EX)



        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_bedslope_problem_second_order_two_yieldsteps(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        #Create basic mesh
        points, vertices, boundary = rectangular(6, 6)

        #Create shallow water domain
        domain = Domain(points, vertices, boundary)

        #domain.set_compute_fluxes_method('original')

        domain.set_low_froude(0)

        domain.smooth = False
        domain.default_order = 2
        domain.beta_w = 0.9
        domain.beta_w_dry = 0.9
        domain.beta_uh = 0.9
        domain.beta_uh_dry = 0.9
        domain.beta_vh = 0.9
        domain.beta_vh_dry = 0.9

        # FIXME (Ole): Need tests where this is commented out
        domain.tight_slope_limiters = 0    # Backwards compatibility (14/4/7)
        domain.H0 = 0    # Backwards compatibility (6/2/7)
        domain.use_centroid_velocities = 0    # Backwards compatibility (7/5/8)


        # Bed-slope and friction at vertices (and interpolated elsewhere)
        def x_slope(x, y):
            return -x / 3

        domain.set_quantity('elevation', x_slope)

        # Boundary conditions
        Br = Reflective_boundary(domain)
        domain.set_boundary({'left': Br, 'right': Br, 'top': Br, 'bottom': Br})

        # Initial condition
        domain.set_quantity('stage', expression='elevation+0.05')
        domain.check_integrity()

        assert num.allclose(domain.quantities['stage'].centroid_values,
                            [ 0.01296296,  0.03148148,  0.01296296,
                              0.03148148,  0.01296296,  0.03148148,
                              0.01296296,  0.03148148,  0.01296296,
                              0.03148148,  0.01296296,  0.03148148,
                             -0.04259259, -0.02407407, -0.04259259,
                             -0.02407407, -0.04259259, -0.02407407,
                             -0.04259259, -0.02407407, -0.04259259,
                             -0.02407407, -0.04259259, -0.02407407,
                             -0.09814815, -0.07962963, -0.09814815,
                             -0.07962963, -0.09814815, -0.07962963,
                             -0.09814815, -0.07962963, -0.09814815,
                             -0.07962963, -0.09814815, -0.07962963,
                             -0.1537037 , -0.13518519, -0.1537037,
                             -0.13518519, -0.1537037,  -0.13518519,
                             -0.1537037 , -0.13518519, -0.1537037,
                             -0.13518519, -0.1537037,  -0.13518519,
                             -0.20925926, -0.19074074, -0.20925926,
                             -0.19074074, -0.20925926, -0.19074074,
                             -0.20925926, -0.19074074, -0.20925926,
                             -0.19074074, -0.20925926, -0.19074074,
                             -0.26481481, -0.2462963,  -0.26481481,
                             -0.2462963,  -0.26481481, -0.2462963,
                             -0.26481481, -0.2462963,  -0.26481481,
                             -0.2462963,  -0.26481481, -0.2462963])


        # Evolution
        for t in domain.evolve(yieldstep=0.05, finaltime=0.1):   #0.05??
            pass




        W_EX = [ 0.01308246,  0.02201217,  0.01358687,  0.023575  ,  0.01370201,
        0.0235574 ,  0.01370201,  0.02355753,  0.0136998 ,  0.02361447,
        0.01454146,  0.02507853, -0.04254524, -0.022535  , -0.04260359,
       -0.0225144 , -0.04263851, -0.02252512, -0.04263809, -0.02252512,
       -0.04264303, -0.02249883, -0.04257228, -0.02296247, -0.0981472 ,
       -0.07964098, -0.09814502, -0.07968513, -0.09814337, -0.07968807,
       -0.09814296, -0.07968807, -0.09814296, -0.07968807, -0.09814555,
       -0.07965964, -0.15368138, -0.13518778, -0.15366285, -0.13519037,
       -0.15366285, -0.13519037, -0.15366285, -0.13518996, -0.15366479,
       -0.13518832, -0.15369898, -0.13518613, -0.21012122, -0.19071462,
       -0.21066837, -0.19057453, -0.21064807, -0.19057613, -0.21064807,
       -0.19057519, -0.21067682, -0.19061141, -0.21080033, -0.19066023,
       -0.25755282, -0.24897294, -0.25604086, -0.24820174, -0.25598276,
       -0.24820504, -0.25598272, -0.24820504, -0.2559903 , -0.2480719 ,
       -0.25395141, -0.24799187]


        assert num.allclose(domain.quantities['stage'].centroid_values, W_EX)


        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_bedslope_problem_second_order_more_steps(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        points, vertices, boundary = rectangular(6, 6)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)

        #domain.set_compute_fluxes_method('original')

        domain.smooth = False
        domain.default_order = 2
        domain.beta_w = 0.9
        domain.beta_w_dry = 0.9
        domain.beta_uh = 0.9
        domain.beta_uh_dry = 0.9
        domain.beta_vh = 0.9
        domain.beta_vh_dry = 0.9

        domain.set_low_froude(0)

        # FIXME (Ole): Need tests where these two are commented out
        domain.H0 = 0                      # Backwards compatibility (6/2/7)
        domain.tight_slope_limiters = 0    # Backwards compatibility (14/4/7)
        domain.use_centroid_velocities = 0    # Backwards compatibility (7/5/8)

        # Bed-slope and friction at vertices (and interpolated elsewhere)
        def x_slope(x, y):
            return -x / 3

        domain.set_quantity('elevation', x_slope)

        # Boundary conditions
        Br = Reflective_boundary(domain)
        domain.set_boundary({'left': Br, 'right': Br, 'top': Br, 'bottom': Br})

        # Initial condition
        domain.set_quantity('stage', expression='elevation+0.05')
        domain.check_integrity()



        W_EX = [ 0.01296296,  0.03148148,  0.01296296,  0.03148148,  0.01296296,
        0.03148148,  0.01296296,  0.03148148,  0.01296296,  0.03148148,
        0.01296296,  0.03148148, -0.04259259, -0.02407407, -0.04259259,
       -0.02407407, -0.04259259, -0.02407407, -0.04259259, -0.02407407,
       -0.04259259, -0.02407407, -0.04259259, -0.02407407, -0.09814815,
       -0.07962963, -0.09814815, -0.07962963, -0.09814815, -0.07962963,
       -0.09814815, -0.07962963, -0.09814815, -0.07962963, -0.09814815,
       -0.07962963, -0.1537037 , -0.13518519, -0.1537037 , -0.13518519,
       -0.1537037 , -0.13518519, -0.1537037 , -0.13518519, -0.1537037 ,
       -0.13518519, -0.1537037 , -0.13518519, -0.20925926, -0.19074074,
       -0.20925926, -0.19074074, -0.20925926, -0.19074074, -0.20925926,
       -0.19074074, -0.20925926, -0.19074074, -0.20925926, -0.19074074,
       -0.26481481, -0.2462963 , -0.26481481, -0.2462963 , -0.26481481,
       -0.2462963 , -0.26481481, -0.2462963 , -0.26481481, -0.2462963 ,
       -0.26481481, -0.2462963 ]

        assert num.allclose(domain.quantities['stage'].centroid_values, W_EX)

        # Evolution
        for t in domain.evolve(yieldstep=0.05, finaltime=0.5):
            # Check that diagnostics works
            msg = domain.timestepping_statistics(track_speeds=True)
            #FIXME(Ole): One might check the contents of msg here.







        W_EX = [-0.03018822205, -0.01127592971, -0.02834169239, -0.01089679607,
                -0.0280603951, -0.0107447452, -0.0278843986, -0.01065176047,
                -0.02753580111, -0.01013456619, -0.02602057384, -0.006979825383,
                -0.07333742991, -0.06511463118, -0.08001637201, -0.06236902385,
                -0.07883799041, -0.06215647485, -0.07867622807, -0.06200226725,
                -0.07848499678, -0.06160518824, -0.07782380136, -0.0621437812,
                -0.123793633, -0.107822153, -0.1240280507, -0.1097039979,
                -0.1240723235, -0.1091176382, -0.1237596837, -0.1087069458,
                -0.1233677029, -0.1089792216, -0.1246597963, -0.1091355605,
                -0.1603063753, -0.1505985221, -0.1619465997, -0.1515038354,
                -0.1622282057, -0.1512624153, -0.1620449094, -0.1511790895,
                -0.1617072284, -0.1504725581, -0.1615956376, -0.1530689455,
                -0.2065072064, -0.1941246606, -0.2066128645, -0.193610999,
                -0.2061184266, -0.1932462961, -0.2047609607, -0.1933680057,
                -0.2067315668, -0.1928249019, -0.2066655102, -0.1898287138,
                -0.1417762818, -0.1386742727, -0.1389839982, -0.1397098853,
                -0.138377382, -0.1378594448, -0.1377273426, -0.1361972609,
                -0.1370821139, -0.1386500642, -0.1341367574, -0.1400811634]




        assert num.allclose(domain.quantities['stage'].centroid_values, W_EX)



        UH_EX = [0.00439399609, 0.0008099823146, 0.003549165008, 0.0008679935661,
                 0.003651367871, 0.0008945856485, 0.00372140304, 0.0009161159263,
                 0.003918444287, 0.001003310454, 0.004236417576, 0.001026805708,
                 0.01866599844, 0.008411379332, 0.01266382201, 0.00987276502,
                 0.01359346712, 0.01007027501, 0.01375540467, 0.01018127576,
                 0.01388876849, 0.01057391973, 0.01516141628, 0.01155301832,
                 0.03130999404, 0.02572368753, 0.03012710159, 0.0234893797,
                 0.02999707312, 0.02419619919, 0.03046753919, 0.02471580199,
                 0.03088795239, 0.02415597238, 0.02886438579, 0.02425477083,
                 0.06609541443, 0.04946306231, 0.06236933294, 0.04715455411,
                 0.0617659579, 0.04743352385, 0.06204202661, 0.04760272062,
                 0.06262964278, 0.04858866804, 0.06290163319, 0.0447265955,
                 0.08245285404, 0.07715851065, 0.08533205777, 0.07817768584,
                 0.08610623734, 0.07901376765, 0.08797180104, 0.07879576278,
                 0.08550203379, 0.07963650563, 0.08581205329, 0.08376399052,
                 0.01997027006, 0.07948530927, 0.027033055, 0.0844364697,
                 0.02694373839, 0.08404407023, 0.02627307403, 0.08400948698,
                 0.02649757087, 0.08397134574, 0.03080025566, 0.09688469191]




        assert num.allclose(domain.quantities['xmomentum'].centroid_values, UH_EX)





        VH_EX = [-0.0004553278493, 5.604349974e-05, -3.98988133e-05, 0.000109474703,
                 8.015677237e-05, 0.0001482176223, 0.0001210149186, 0.0001417784952,
                 -6.467354358e-05, -1.509891017e-05, -0.001131136618,
                 -0.0006560270685, 0.0004084558124, -0.0005377612804,
                 -0.0006182176539, -0.0001672689796, -0.0002263682439,
                 -8.963469289e-05, -0.0001928740439, -7.085826784e-05,
                 -0.0002619174033, -0.0002181404064, -0.0003975605031,
                 -0.0004387933839, 0.0004024352703, 0.0001719637116, -0.0004712695434,
                 -0.0007080131203, -0.0002925875136, -0.0002897613798,
                 -0.0002145443779, -0.0003476003367, -0.0004514119701,
                 -0.000285328785, 0.0002605870563, 0.0001859962253, 0.001760702893,
                 0.0004271329546, -0.0001364880845, -0.0007484819373,
                 -0.0002255421755, -0.0004389193805, -1.230107346e-05,
                 -0.0003493404728, -0.0002360989357, -0.0007633952973,
                 6.660993845e-05, 0.0006229835439, 0.0004528333927, 0.002248089472,
                 0.0004859727386, 0.0007501930077, 0.0004532079696, 0.001050781316,
                 0.0006321147038, 0.001248693209, 0.0004065771059, 0.001015533351,
                 -0.0005262509011, 0.0001780623449, -0.002049798361, -0.002706443081,
                 -0.003340678971, -0.001947165405, -0.002280755047, -0.001614947272,
                 -0.002154573729, -0.001489326253, -0.003248044373, -0.001097197149,
                 0.003387066505, -0.0008981512095]



        assert num.allclose(domain.quantities['ymomentum'].centroid_values, VH_EX)

        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))


    def test_temp_play(self):
        from anuga.abstract_2d_finite_volumes.mesh_factory import rectangular

        # Create basic mesh
        points, vertices, boundary = rectangular(5, 5)

        # Create shallow water domain
        domain = Domain(points, vertices, boundary)
        domain.smooth = False
        domain.default_order = 2
        domain.beta_w = 0.9
        domain.beta_w_dry = 0.9
        domain.beta_uh = 0.9
        domain.beta_uh_dry = 0.9
        domain.beta_vh = 0.9
        domain.beta_vh_dry = 0.9

        # FIXME (Ole): Need tests where these two are commented out
        domain.H0 = 0                         # Backwards compatibility (6/2/7)
        domain.tight_slope_limiters = False   # Backwards compatibility (14/4/7)
        domain.use_centroid_velocities = False # Backwards compatibility (7/5/8)
        domain.low_froude = 0                 # Backwards compatibility (25/6/19)

        # Bed-slope and friction at vertices (and interpolated elsewhere)
        def x_slope(x, y):
            return -x / 3

        domain.set_quantity('elevation', x_slope)

        # Boundary conditions
        Br = Reflective_boundary(domain)
        domain.set_boundary({'left': Br, 'right': Br, 'top': Br, 'bottom': Br})

        # Initial condition
        domain.set_quantity('stage', expression='elevation+0.05')
        domain.check_integrity()

        # Evolution
        for t in domain.evolve(yieldstep=0.05, finaltime=0.1):
            pass


        W = domain.quantities['stage'].centroid_values[:4]
        UH = domain.quantities['xmomentum'].centroid_values[:4]
        VH = domain.quantities['ymomentum'].centroid_values[:4]

        W_0  = [ 0.001362,    0.01344294,  0.00308829, 0.01470289]
        UH_0 = [ 0.01300239,  0.00537933,  0.01214676,  0.00515825]
        VH_0 = [ -1.13165691e-03,  -6.55330189e-04, -6.62804076e-05,   5.26313051e-05]

        W_1 = [ 0.00707892,  0.01849914,  0.00783274,  0.01997863]
        UH_1 = [ 0.01512518,  0.00354391,  0.01503765,  0.00326075]
        VH_1 = [  5.36531332e-04,  -6.77297008e-04,  -4.58560426e-05, 2.47714988e-05]


        assert num.allclose(W,W_0) or num.allclose(W,W_1)
        assert num.allclose(UH, UH_0) or num.allclose(UH, UH_1)
        assert num.allclose(VH, VH_0) or num.allclose(VH, VH_1)




        # old values pre revision 8402
#        assert num.allclose(domain.quantities['stage'].centroid_values[:4],
#                            [0.00206836, 0.01296714, 0.00363415, 0.01438924])
#        assert num.allclose(domain.quantities['xmomentum'].centroid_values[:4],
#                            [0.01360154, 0.00671133, 0.01264578, 0.00648503])
#        assert num.allclose(domain.quantities['ymomentum'].centroid_values[:4],
#                            [-1.19201077e-003, -7.23647546e-004,
#                             -6.39083123e-005, 6.29815168e-005])

        os.remove(os.path.join(domain.get_datadir(), domain.get_name() + '.sww'))



if __name__ == "__main__":
    unittest.main()
