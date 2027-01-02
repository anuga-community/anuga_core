
import anuga
import math
import numpy
import scipy.optimize as sco

from anuga.geometry.polygon import line_length


def distance_to_line(point, line):
    """Distance from a point to the segment line[0]-line[1]."""

    a, b, p = (numpy.asarray(x, dtype=float) for x in (line[0], line[1], point))
    ab = b - a
    s = numpy.dot(p - a, ab)/max(numpy.dot(ab, ab), 1.0e-30)
    return numpy.linalg.norm(p - a - min(max(s, 0.0), 1.0)*ab)


def solve_discharge(discharge_function, E0, E1, depth0, depth1,
                    lengths, areas, distances, felt_Q, dt, g):
    """Discharge that agrees with the levels it is about to cause.

    Taking a discharge out of a channel of width L and depth h sends out a wave
    that lowers the level by ``Q/(L*sqrt(g*h))``, or twice that where the wave
    is reflected. It reaches an enquiry point a distance away after
    ``distance/sqrt(g*h)``. The levels E0 and E1 therefore already show the
    discharge ``felt_Q`` of a moment ago, but not the change since then, and
    the discharge solves ::

        Q = f(E0 - k0*(Q - felt_Q), E1 + k1*(Q - felt_Q)),  k = 2/(L*sqrt(g*h))

    With 1 in place of 2 the flow can still oscillate when the enquiry points
    are 20 m away.

    Without this the operator keeps correcting for water that it has already
    moved, and the flow oscillates (issue #603). In a steady flow
    ``Q = felt_Q``, which gives back ``f(E0, E1)``.

    lengths, areas, distances: of the exchange line, of its triangles, and from
    the line to the enquiry point, each for both ends.

    Returns Q and the new felt_Q.
    """

    Q0 = float(discharge_function(E0, E1))
    if dt <= 0.0:
        return Q0, felt_Q

    # A dry end is about to get the flow: use its critical depth, but no more
    # than the depth at the other end.
    k = [0.0, 0.0]
    travel_time = 0.0
    depths = (depth0, depth1)
    for i in (0, 1):
        critical = (Q0**2/(g*lengths[i]**2))**(1.0/3.0)
        depth = max(depths[i], min(critical, max(depths)), 1.0e-3)
        c = math.sqrt(g*depth)
        k[i] = 2.0/(lengths[i]*c)
        travel_time = max(travel_time, (distances[i] + areas[i]/lengths[i])/c)

    def residual(Q):
        dQ = Q - felt_Q
        level0, level1 = E0 - k[0]*dQ, E1 + k[1]*dQ
        if abs(level0 - level1) < 1.0e-12*max(1.0, abs(level0)):
            level1 = level0      # equal, but for round-off
        return Q - float(discharge_function(level0, level1))

    # For a function that rises with E0 and falls with E1 the answer lies
    # between felt_Q and Q0. Some functions reject a headwater below the
    # tailwater, so look first on the near side of where the levels cross.
    Q = Q0
    if Q0 != felt_Q:
        # From residual(), not felt_Q - Q0: it takes nearly equal levels as equal,
        # and brentq needs the signs it will find itself.
        near, r_near = felt_Q, residual(felt_Q)
        crossing = felt_Q + (E0 - E1)/(k[0] + k[1])
        ends = [Q0]
        if (crossing - felt_Q)*(Q0 - crossing) > 0.0:
            ends.insert(0, crossing)
        for far in ends:
            r_far = residual(far)
            if r_near*r_far <= 0.0:
                Q = sco.brentq(residual, near, far, xtol=1.0e-10)
                break
            near, r_near = far, r_far

    felt_Q += (1.0 - math.exp(-dt/travel_time))*(Q - felt_Q)

    return Q, felt_Q


#=====================================================================
# The class
#=====================================================================


class Internal_boundary_operator(anuga.Structure_operator):
    """Internal boundary operator driven by a user-supplied discharge function.

    The ``internal_boundary_function`` must accept 2 input arguments ``(hw, tw)``
    and return ``Q``:

    - ``hw`` is the stage (or energy) at ``enquiry_point[0]``
    - ``tw`` is the stage (or energy) at ``enquiry_point[1]``
    - if flow is from ``hw`` to ``tw``, ``Q`` should be positive, otherwise
      negative

    ::

        def internal_boundary_function(hw, tw):
            # Compute Q here from headwater hw and tailwater tw
            return Q

    ``smoothing_timescale > 0`` can be used to make ``Q`` vary more slowly.

    In the unified compute mode on a GPU only the cells of the structure are
    brought back to the host each step. A function that looks up water levels
    elsewhere in the domain sees those of the last yield step, unless the
    environment variable ``ANUGA_GPU_LOCAL_SYNC=0`` is set.
    """


    def __init__(self,
                 domain,
                 internal_boundary_function,
                 width=1.,
                 height=1.,
                 end_points=None,
                 exchange_lines=None,
                 enquiry_points=None,
                 invert_elevation=None,
                 apron=0.0,
                 enquiry_gap=0.0,
                 use_velocity_head=False,
                 zero_outflow_momentum=False,
                 force_constant_inlet_elevations=True,
                 smoothing_timescale=0.0,
                 compute_discharge_implicitly=True,
                 description=None,
                 label=None,
                 structure_type='internal_boundary',
                 logging=False,
                 verbose=True):

        if verbose:
            print('########################################')
            print('INTERNAL BOUNDARY OPERATOR')
            print('THIS IS EXPERIMENTAL')
            print('SUBJECT TO CHANGE WITHOUT NOTICE')
            print('########################################')

        # Since no barrel_velocity is computed we cannot use_momentum_jet
        use_momentum_jet = False

        anuga.Structure_operator.__init__(self,
                                          domain,
                                          end_points=end_points,
                                          exchange_lines=exchange_lines,
                                          enquiry_points=enquiry_points,
                                          invert_elevations=[invert_elevation, invert_elevation],
                                          width=width,
                                          height=height,
                                          diameter=None,
                                          apron=apron,
                                          manning=None,
                                          enquiry_gap=enquiry_gap,
                                          use_momentum_jet=use_momentum_jet,
                                          zero_outflow_momentum=zero_outflow_momentum,
                                          use_old_momentum_method=False,
                                          always_use_Q_wetdry_adjustment=False,
                                          force_constant_inlet_elevations=force_constant_inlet_elevations,
                                          description=description,
                                          label=label,
                                          structure_type=structure_type,
                                          logging=logging,
                                          verbose=verbose)

        self.internal_boundary_function = internal_boundary_function
        self.use_momentum_jet = use_momentum_jet
        self.use_velocity_head = use_velocity_head
        self.zero_outflow_momentum = zero_outflow_momentum

        self.compute_discharge_implicitly = compute_discharge_implicitly

        #FIXME SR: Why is this hard coded!
        self.max_velocity = 99999999999.0

        self.inlets = self.get_inlets()

        # Stats
        self.discharge = 0.0
        self.velocity = 0.0
        self.case = 'N/A'
        self.driving_energy = 0.0
        self.delta_total_energy = 0.0

        # Discharge whose effect has reached the enquiry points
        self.felt_Q = 0.
        # (an exchange line may have two more points, giving its direction)
        lines = [line[:2] for line in self.exchange_lines]
        self.line_lengths = [line_length(line) for line in lines]
        self.enquiry_distances = [distance_to_line(p, line) for p, line
                                  in zip(self.enquiry_points, lines)]

        # Allow 'smoothing ' of  discharge
        self.smoothing_timescale = 0.
        self.smooth_Q = 0.
        self.smooth_delta_total_energy = 0.

        # Set them based on a call to the discharge routine with smoothing_timescale=0.
        # [values of self.smooth_* are required in discharge_routine, hence dummy values above]
        Qvd = self.discharge_routine()
        self.smooth_Q = Qvd[0]
        # Finally, set the smoothing timescale we actually want
        self.smoothing_timescale = smoothing_timescale



    def discharge_routine(self):
        """Both implicit and explicit methods available
        The former seems more stable and more accurate (in at least some
        cases). The latter will have less communication in parallel, and
        for some simple internal_boundary_functions there is no benefit to
        the implicit approach

        """
        if self.compute_discharge_implicitly:
            Q, barrel_velocity, outlet_culvert_depth = self.discharge_routine_implicit()
        else:
            Q, barrel_velocity, outlet_culvert_depth = self.discharge_routine_explicit()

        return Q, barrel_velocity, outlet_culvert_depth


    def discharge_routine_explicit(self):
        """Procedure to determine the inflow and outflow inlets.
        Then use self.internal_boundary_function to do the actual calculation
        """

        local_debug = False

        # If the structure has been closed, then no water gets through
        if self.height <= 0.0:
            Q = 0.0
            barrel_velocity = 0.0
            outlet_culvert_depth = 0.0
            self.case = "Structure is blocked"
            self.inflow = self.inlets[0]
            self.outflow = self.inlets[1]
            return Q, barrel_velocity, outlet_culvert_depth

        # Compute energy head or stage at inlets 0 and 1
        if self.use_velocity_head:
            self.inlet0_energy = self.inlets[0].get_enquiry_total_energy()
            self.inlet1_energy = self.inlets[1].get_enquiry_total_energy()
        else:
            self.inlet0_energy = self.inlets[0].get_enquiry_stage()
            self.inlet1_energy = self.inlets[1].get_enquiry_stage()

        # Store these variables for anuga's structure output
        self.driving_energy = max(self.inlet0_energy, self.inlet1_energy)
        self.delta_total_energy = self.inlet0_energy - self.inlet1_energy

        # Other variables required by anuga's structure operator are not used
        barrel_velocity = numpy.nan
        outlet_culvert_depth = numpy.nan
        flow_area = numpy.nan
        case = ''

        # ts is used for smoothing discharge and delta_total_energy
        if self.domain.timestep > 0.0:
            ts = self.domain.timestep/max(self.domain.timestep, self.smoothing_timescale, 1.0e-30)
        else:
            ts = 1.0

        # Compute 'smoothed' versions of key variables
        self.smooth_delta_total_energy += ts*(self.delta_total_energy - self.smooth_delta_total_energy)

        if numpy.sign(self.smooth_delta_total_energy) != numpy.sign(self.delta_total_energy):
            self.smooth_delta_total_energy = 0.

        # Compute the 'tailwater' energy from the 'headwater' energy and
        # the smooth_delta_total_energy. This will ensure the hw = tw when
        # sign(smooth_delta_total_energy) != sign(delta_total_energy)
        if self.inlet0_energy >= self.inlet1_energy:
            inlet0_energy = 1.0*self.inlet0_energy
            inlet1_energy = inlet0_energy - self.smooth_delta_total_energy
            Q = self.internal_boundary_function(inlet0_energy, inlet1_energy)
        else:
            inlet1_energy = 1.0*self.inlet1_energy
            inlet0_energy = inlet1_energy + self.smooth_delta_total_energy
            Q = self.internal_boundary_function(inlet0_energy, inlet1_energy)

        # Use time-smoothed discharge
        self.smooth_Q = self.smooth_Q + ts*(Q - self.smooth_Q)

        # Define 'inflow' and 'outflow' for anuga's structure operator
        if self.smooth_Q >= 0.:
            self.inflow  = self.inlets[0]
            self.outflow = self.inlets[1]
        else:
            self.inflow  = self.inlets[1]
            self.outflow = self.inlets[0]

        if numpy.sign(self.smooth_Q) != numpy.sign(Q):
            # The flow direction of the 'instantaneous Q' based on the
            # 'smoothed delta_total_energy' is not the same as the
            # direction of smooth_Q. To prevent 'jumping around', let's
            # set Q to zero
            Q = 0.
        else:
            # Make Q positive (for anuga's structure operator)
            Q = min( abs(self.smooth_Q), abs(Q) )
            #Q = abs(self.smooth_Q)

        return Q, barrel_velocity, outlet_culvert_depth


    def discharge_routine_implicit(self):
        """Estimate discharge implicitly.

        Allows for the change in level that the discharge causes at the enquiry
        points, and for the time it takes to get there: see solve_discharge.

        The change in level is applied to the energy when use_velocity_head is
        set, so the change in velocity head is left out.
        """

        # Compute energy head or stage at inlets 0 and 1
        if self.use_velocity_head:
            self.inlet0_energy = self.inlets[0].get_enquiry_total_energy()
            self.inlet1_energy = self.inlets[1].get_enquiry_total_energy()
        else:
            self.inlet0_energy = self.inlets[0].get_enquiry_stage()
            self.inlet1_energy = self.inlets[1].get_enquiry_stage()

        # Store these variables for anuga's structure output
        self.driving_energy = max(self.inlet0_energy, self.inlet1_energy)
        self.delta_total_energy = self.inlet0_energy - self.inlet1_energy

        dt = self.domain.get_timestep()

        Q, self.felt_Q = solve_discharge(
            self.internal_boundary_function,
            self.inlet0_energy, self.inlet1_energy,
            self.inlets[0].get_enquiry_water_depth(),
            self.inlets[1].get_enquiry_water_depth(),
            self.line_lengths, [self.inlets[0].area, self.inlets[1].area],
            self.enquiry_distances, self.felt_Q, dt, self.domain.g)

        # Use time-smoothed discharge if smoothing_timescale > 0.
        if dt > 0.0:
            ts = dt/max(dt, self.smoothing_timescale, 1.0e-30)
        else:
            # No smoothing
            ts = 1.0

        self.smooth_Q = self.smooth_Q + ts*(Q - self.smooth_Q)

        # Define 'inflow' and 'outflow' for anuga's structure operator
        if Q >= 0.:
            self.inflow  = self.inlets[0]
            self.outflow = self.inlets[1]
        else:
            self.inflow  = self.inlets[1]
            self.outflow = self.inlets[0]

        # Zero discharge if the sign's of Q and smooth_Q are not the same
        if numpy.sign(self.smooth_Q) != numpy.sign(Q):
            Q = 0.
            self.smooth_Q = 0.
        else:
            # Make Q positive (for anuga's structure operator)
            Q = min( abs(self.smooth_Q), abs(Q) )
            #Q = abs(self.smooth_Q)
            # FIXME: Debugging
            #Q = abs(self.smooth_Q)

        barrel_velocity = numpy.nan
        outlet_culvert_depth = numpy.nan

        return Q, barrel_velocity, outlet_culvert_depth
