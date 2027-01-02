
.. currentmodule:: anuga

Choosing a Flow Algorithm
=========================

ANUGA's flow algorithm controls how the shallow water equations are advanced in
time.  All available algorithms use the same 2nd-order discontinuous-elevation
spatial reconstruction (the "DE" family), but differ in their time-stepping
scheme and the aggressiveness of their slope limiters.

.. code-block:: python

    domain.set_flow_algorithm('DE1')   # set before evolve


Quick comparison
----------------

.. list-table::
   :header-rows: 1
   :widths: 14 12 12 12 14 36

   * - Algorithm
     - Time order
     - Flux calls / step
     - CFL
     - Slope limiter β
     - When to use
   * - ``DE0``
     - 1st
     - 1
     - 0.9
     - 0.5 (conservative)
     - Fast exploratory runs; very large or very dry domains.  **Not for wave
       propagation** — see the warning below
   * - ``DE1``
     - 2nd
     - 2
     - 1.0
     - 1.0 (full)
     - **General-purpose choice — robust and accurate**
   * - ``DE_ader2``
     - 2nd
     - 1
     - 0.95
     - 1.0 (full)
     - DE1 accuracy at about DE0's cost (ADER predictor); **planned default for ANUGA 5.0**
   * - ``DE2``
     - 3rd
     - 3
     - 1.0
     - 1.0 (full)
     - Rarely needed; reserved for highly transient flows

Recommendation
--------------

* **Start with DE1.** It is 2nd-order in both space and time, uses the full
  slope limiter, and is the most widely validated algorithm in ANUGA.  It is
  roughly half the speed of DE0 (two flux evaluations per step), but produces
  materially better results in flows with steep gradients, bores, or rapidly
  varying inundation fronts.

* **Use DE0 when speed matters more than temporal accuracy.** It is
  approximately twice as fast as DE1 per simulated second, but uses a more
  conservative slope limiter (β = 0.5) and first-order time stepping.  Results
  are still 2nd-order in space, so spatial gradients are well resolved; the
  1st-order time stepping introduces a mild diffusivity that is often acceptable
  for long-duration flood studies on large, mildly varying domains.

  .. warning::

     **DE0 damps propagating waves.**  On the ``deep_wave`` validation case,
     where a sinusoid is forced at one edge of the domain, DE0 retains 66 % of
     the forced amplitude by the far edge, against 97 % for DE1 and 101 % for
     ``DE_ader2``.

     Do not use DE0 for tsunami propagation, seiching, tidal resonance or any
     other problem where a wave has to travel a long way without losing
     amplitude.  Use DE1, or ``DE_ader2`` at DE0's cost per step.

     β = 0.5 also costs DE0 accuracy on steady flow down a slope: on
     ``rundown_mild_slope_coarse`` it carries 88 % of the prescribed discharge
     where DE1 carries 100 %.  β < 1 cannot reconstruct a linear stage exactly
     — the limiter scales the gradient by β on genuinely linear data — so the
     bed the solver reconstructs (``z = w - h``) comes out flatter than the
     real one and gravity drives the flow less hard.

  .. warning::

     **DE0 can go unstable in still water.**  ANUGA uses DE0 if a script does
     not choose an algorithm.  On some meshes a very small disturbance
     (1 × 10\ :sup:`−8` m) of a lake at rest then grows until the run blows
     up.  It happens in narrow channels two or three cells wide, and also over
     a flat bed on the mesh made by ``rectangular``.  Lowering the CFL factor
     helps, but the hardest cases needed 0.2, which loses DE0's speed.  DE1 and
     ``DE_ader2`` stay still on all of these meshes at their default CFL.

  .. note::

     **Do not "fix" the wave damping by raising DE0's β.**  The reduced β is not a
     conservative preference, it is what keeps forward Euler stable.  Run with
     β = 1.0, DE0:

     * goes unstable on ``deep_wave`` — the stage reaches 25–29 against a
       forced amplitude of 1.0, and the momentum 900 against 32;
     * loses monotonicity at the dry dam break — total variation 112 against
       the exact 10.0, with a 0.43 m overshoot where β = 0.5 has none, and
       twelve times the RMS error;
     * gets worse on the dry avalanche, RMS 0.29 against 0.051.

     If you need both stability and wave fidelity, that is what DE1 and
     ``DE_ader2`` are for: they pair β = 1.0 with a second-order time
     integrator that can carry it.

* **DE_ader2 is the future default.** It achieves the same 2nd-order temporal
  accuracy as DE1 but requires only one flux call per timestep (the same as
  DE0) by using an ADER Cauchy–Kovalewski predictor.  The first timestep
  bootstraps with a plain Euler step to establish the initial CFL dt; from the
  second step onwards it runs at full 2nd-order accuracy.  It is still
  being validated across the full range of ANUGA's test cases, so DE1 remains
  the safer choice for critical production work at present.

* **Avoid DE2 in routine use.** The SSP-RK3 scheme adds a third flux call per
  step (50% more expensive than DE1) for only marginal accuracy gains in the
  smooth-solution regime typical of shallow water problems.  Reserve it for
  specialised studies where 3rd-order temporal accuracy is demonstrably needed.

If a script does not choose an algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

ANUGA then uses ``flow_algorithm`` in ``anuga/config.py``, which is DE0.  This is
planned to change to DE_ader2 in ANUGA 5.0, and the results of such a script will
then change.  To keep a script on DE0, name it, before any other solver setting:

.. code-block:: python

    domain.set_flow_algorithm('DE0')

Keep the CFL factor at or below 1
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``set_cfl`` changes the CFL factor.  Do not raise it above 1.0
for DE1 or DE_ader2.  There is almost no margin above that on the most difficult
meshes: in still water in a narrow channel, a disturbance of 1 × 10\ :sup:`−8` m dies
away at 1.0 but grows to several millimetres at 1.02 with DE_ader2 and at 1.05
with DE1.


Algorithm details
-----------------

DE0 — Euler, CFL 0.9
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    domain.set_flow_algorithm('DE0')

* **Time stepping:** forward Euler — one extrapolation and one flux call per
  step.
* **CFL factor:** 0.9 (10% safety margin; slightly more conservative than the
  other algorithms).
* **Slope limiter:** β = 0.5, applied to both wet and transitional cells.  The
  reduced β damps spurious oscillations near wet/dry fronts and makes DE0 more
  robust on very heterogeneous terrain.  It also damps genuine waves: see the
  warning above before using DE0 for wave propagation.
* **Minimum allowed height:** 1 × 10\ :sup:`−12` m (effectively zero); water
  can persist in very thin layers.
* **Cost:** ~1× (baseline).


DE1 — Runge–Kutta 2, CFL 1.0
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    domain.set_flow_algorithm('DE1')

* **Time stepping:** 2nd-order Runge–Kutta (Heun's predictor–corrector) —
  two flux calls per step.
* **CFL factor:** 1.0.
* **Slope limiter:** β = 1.0 (full reconstruction, no artificial limiting in
  smooth regions).
* **Minimum allowed height:** 1 × 10\ :sup:`−5` m.
* **Cost:** ~2× relative to DE0.


DE_ader2 — ADER-2 Cauchy–Kovalewski, CFL 0.95
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    domain.set_flow_algorithm('DE_ader2')

* **Time stepping:** 2nd-order ADER scheme using a Cauchy–Kovalewski (C-K)
  predictor.  After an initial Euler bootstrap step, each subsequent step
  requires only a single flux call: edge values are advanced to the midpoint
  time level Q\ :sup:`n+1/2` in-place using local SWE derivatives, and the
  flux is computed from those predicted edges.
* **CFL factor:** 0.95.  In narrow channels small disturbances of still water
  begin to grow just above 1.0, so this leaves a margin.
* **Slope limiter:** β = 1.0 (same as DE1).
* **Minimum allowed height:** 1 × 10\ :sup:`−5` m (same as DE1).
* **Cost:** ~1× (same as DE0 after the bootstrap step).
* **Note:** The predictor reuses the timestep from the previous step
  (``_ader2_prev_dt``), which is the global-minimum CFL dt across all MPI
  ranks.  This ensures consistency in parallel runs.


DE2 — SSP-RK3, CFL 1.0
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    domain.set_flow_algorithm('DE2')

* **Time stepping:** strong-stability-preserving 3rd-order Runge–Kutta — three
  flux calls per step.
* **CFL factor:** 1.0.
* **Slope limiter:** β = 1.0.
* **Minimum allowed height:** 1 × 10\ :sup:`−5` m.
* **Cost:** ~3× relative to DE0.

Euler start-up of DE1 and DE2
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

DE1 and DE2 take their first 10 steps with forward Euler and then change to
their Runge–Kutta scheme. A Runge–Kutta step sets its timestep in its first
stage and reuses it in the later ones. When water starts from rest on a
slope, as when rain falls on a dry catchment, that timestep is far too long
by the later stages: cells are driven to negative depth, and setting them
back to zero creates water. A forward Euler step from rest moves no water, so
the step after it sets its timestep from water that is already moving.

.. code-block:: python

    domain.set_euler_startup_steps(0)     # turn the start-up off
    domain.set_euler_startup_steps(20)    # or make it longer

The steps are counted over the life of the domain, so only the first call of
``evolve`` is affected. The start-up covers the start of a run only: a slope
that dries and is wetted again later in a DE1 or DE2 run is not protected.
DE0 and DE_ader2 do not need it and are not affected.


Algorithm and GPU compatibility
--------------------------------

All four algorithms run on both CPU and GPU (OpenMP target offloading).  See
:doc:`../parallel/use_gpu_offloading` for a full compatibility table and
instructions on enabling GPU acceleration.


Low-Froude correction
---------------------

The standard Kurganov–Noelle–Petrova (KNP) central-upwind flux scheme applies
a numerical diffusion term proportional to the local wave speed.  In
subcritical or nearly-still-water flows — estuaries, tidal flats, ponded
floodplains — the velocity is much smaller than the wave speed
(:math:`\mathrm{Fr} = |\mathbf{u}| / \sqrt{gh} \ll 1`) and this diffusion can damp slow-moving features
more than the physical solution warrants.

The ``low_froude`` setting reduces the momentum diffusion term by a factor
``local_fr`` computed from the local Froude number at each edge:

.. code-block:: python

    domain.set_low_froude(0)   # default — no correction
    domain.set_low_froude(1)   # strongest reduction
    domain.set_low_froude(2)   # smoother, weaker reduction

.. list-table::
   :header-rows: 1
   :widths: 10 20 70

   * - Value
     - Name
     - Effect on momentum diffusion scaling factor ``local_fr``
   * - ``0``
     - ``LOW_FROUDE_OFF``
     - ``local_fr = 1.0`` — no correction; standard KNP diffusion
   * - ``1``
     - ``LOW_FROUDE_1``
     - ``local_fr = sqrt(clamp(Fr², 0.001, 1.0))`` — clamps between ~0.032
       and 1.0; aggressive reduction for strongly subcritical flows
   * - ``2``
     - ``LOW_FROUDE_2``
     - ``local_fr = sqrt(clamp(Fr², 0.01, 1.0))`` with smooth floor —
       stays at 0.1 for Fr < 0.01 then ramps smoothly to 1.0;
       gentler than 1. Below
       Fr = 0.001 it blends back to 1.0, so that still water stays still

Only the **momentum** diffusion terms are scaled; the **mass** flux is never
modified, so conservation is preserved exactly.

Call ``set_flow_algorithm`` first.  It resets ``low_froude`` and the HLLC-type
flux to their defaults, and warns if that discards a setting.

**When to use it**

Use **0** (the default) unless numerical diffusion is clearly spoiling a slow
flow that is controlled by bed friction, for example when the modelled water
levels along a flat tidal river are too high.  In that case try the
HLLC-type flux first (see below), with ``low_froude`` 0: it does more for the levels
and leaves this diffusion in place.  1 or 2 can also bring the levels much closer
to the observed ones, where friction damps the waves that the reduced diffusion
leaves behind.

Do not use 1 or 2 for tsunami, tides or other waves in deep water, or wherever
friction is small.  The diffusion that they remove is also what damps spurious
short waves, and in the validation tests those waves then grow:

.. list-table::
   :header-rows: 1
   :widths: 40 12 12 12 12 12

   * - Test
     - DE1, 0
     - DE1, 1
     - DE1, 2
     - DE_ader2, 1
     - DE_ader2, 2
   * - Periodic waves on a sloping beach, largest level error (limit 1%)
     - 0.2%
     - 18%
     - 4.5%
     - 77%
     - 4.5%
   * - Moving sand hump, bed error (limit 10%)
     - 5.5%
     - 48%
     - 6.1%
     - fails
     - 6.1%

With 2 the sand hump test still fails its checks that the bed volume is
conserved and that the flat bed stays flat.

Bed friction damps these waves only in shallow water.  The next table sends a
regular wave down a flat channel 100 km long (the ``deep_wave`` validation test
at a depth of 100 m, and the same wave scaled to 5 m).  It gives the largest
water level divided by the height of the incoming wave, which should be 1.  The
last three columns are ``low_froude`` 0, 1 and 2 with the HLLC-type flux described
below; the number in brackets is the value of ``low_froude`` that selects it:

.. list-table::
   :header-rows: 1
   :widths: 14 14 16 9 9 9 9 9 9

   * - Depth
     - Manning's n
     - Algorithm
     - 0
     - 1
     - 2
     - HLLC-type, 0 (4)
     - HLLC-type, 1 (5)
     - HLLC-type, 2 (6)
   * - 100 m
     - 0.03
     - DE1
     - 1.05
     - 2.34
     - 1.87
     - 1.17
     - 2.36
     - 1.88
   * - 100 m
     - 0.03
     - ``DE_ader2``
     - 1.03
     - 13.3
     - 1.70
     - 1.01
     - 14.0
     - 2.34
   * - 100 m
     - 0.1
     - DE1
     - 0.99
     - 1.94
     - 1.62
     - 1.07
     - 1.95
     - 1.63
   * - 100 m
     - 0.1
     - ``DE_ader2``
     - 1.00
     - 13.4
     - 1.59
     - 1.00
     - 13.1
     - 8.44
   * - 5 m
     - 0.03
     - DE1
     - 0.99
     - 1.36
     - 1.27
     - 1.00
     - 1.36
     - 1.28
   * - 5 m
     - 0.03
     - ``DE_ader2``
     - 1.00
     - 3.13
     - 1.35
     - 1.00
     - 9.69
     - 2.24
   * - 5 m
     - 0.1
     - DE1
     - 0.99
     - 1.01
     - 1.00
     - 0.99
     - 1.00
     - 1.00
   * - 5 m
     - 0.1
     - ``DE_ader2``
     - 1.00
     - 1.57
     - 1.02
     - 1.00
     - 3.38
     - 1.08

In deep water ordinary friction makes almost no difference.  The largest values
come from growing waves, so they can differ between similar runs.

If you do use 1 or 2:

* Always compare the results with a ``low_froude`` 0 run of the same model.

* Use DE1 if you can.  With DE_ader2 never use 1: so little diffusion is left that
  waves of several centimetres can grow in still water over a rough bed or in a narrow
  slot, and a smaller CFL number does not cure this.

* Avoid DE0 for still or slow water in channels only a few cells wide: waves of
  several centimetres can grow there even with ``low_froude`` 0, and 1 or 2 can
  make them larger.

For example:

.. code-block:: python

    domain.set_flow_algorithm('DE1')
    domain.set_low_froude(2)


HLLC-type flux
~~~~~~~~~~~~~~

This option is also called tangential upwinding, and is switched on with
``set_tangential_upwind``.

The default central-upwind flux has the form of the HLL flux.  It also applies the gravity-wave diffusion to the
momentum component *along* each edge. In the exact Riemann problem that
component only moves with the contact wave, at the normal velocity, so a
velocity shear (a channel next to slower banks or floodplain) loses momentum
sideways at a rate of about :math:`\tfrac12\sqrt{gh}\,\Delta x`. The
effect is first order in the cell size and makes narrow channels too
resistive. For example, in steady uniform flow through a straight 10 m wide
trapezoidal channel meshed with 1 m² triangles, the channel carries only
83 % of its exact Manning conveyance, and the water is 9 cm too deep.

The HLLC-type flux restores the contact wave, as the HLLC solver does: the
tangential momentum flux is the mass flux times the upwind tangential
velocity, so no momentum crosses an edge that no water crosses. The mass and
normal-momentum fluxes are unchanged, and it combines with any ``low_froude``
mode:

.. code-block:: python

    domain.set_tangential_upwind()      # HLLC-type flux, low_froude 0 (4)

    # with another mode, call it after set_low_froude
    domain.set_low_froude(2)
    domain.set_tangential_upwind()
    # equivalently (6)
    domain.set_low_froude(anuga.LOW_FROUDE_2 | anuga.LOW_FROUDE_TANGENTIAL_UPWIND)

It is off by default.  Unlike standard HLLC, in still water, at Froude numbers
below 0.001, the flux blends back to the default diffusion, which stops round-off from growing into
waves.

For rivers and channels controlled by bed friction it can remove much of this
extra resistance.  On a model of the Wax Lake Delta with a steady river flow, the
fall in water level along 33 km of channel was:

.. list-table::
   :header-rows: 1
   :widths: 50 20 20

   * - Setting
     - DE1
     - ``DE_ader2``
   * - Default
     - 1.08 m
     - 1.08 m
   * - HLLC-type flux alone (4)
     - 0.18 m
     - 0.18 m
   * - HLLC-type flux with ``low_froude`` 2 (6)
     - not run
     - 0.16 m
   * - Loss to bed friction, from the modelled speed and depth
     - 0.13-0.14 m
     - 0.13-0.14 m

Try the settings in this order, and stop when the levels are right:

1. The HLLC-type flux alone, with ``low_froude`` 0.  This leaves the diffusion
   that damps short waves in place, and stayed close to the default in the wave
   test above.

2. With DE1, add ``low_froude`` 2, and only then 1.  The advice above on where not
   to use them still applies.

With DE_ader2, do not combine the HLLC-type flux with ``low_froude`` 1 or 2 as
a general setting.  It worked at Wax Lake, but it wrecked the bed in the moving
sand hump test, and waves can grow, or persist in a deep, slow pool after a large
disturbance.

Some cautions with the HLLC-type flux alone:

* Do not use it with DE0.  Errors can then grow as the mesh is refined, even in a
  smooth wave.

* Avoid it where there are strong hydraulic jumps, with a Froude number of about 3
  or more upstream, such as below a spillway or a dam breach.  The jump can
  buckle and move.  In tests without friction on an irregular mesh it moved by
  about one cell at Froude numbers of 3 to 5, and by up to 13 cells at 10.  The
  default flux held it in place.

* Be careful with still water over a very rough, partly dry bed, such as
  random deep pits one cell wide.  The protection in still water covers
  round-off, but not larger disturbances: over pits 40 cm deep, a disturbance of
  1 mm grew to waves of 12 to 17 cm in 3 of 20 tests, with or without friction.
  This did not happen with the default flux, or over gentler beds.

* Without friction, weak cross currents can carry on downstream of a jump.  They
  changed the level by 3 to 6 mm in a channel three cells wide, but only by about
  0.4 mm in one 20 cells wide.  In the narrow channel a Manning's n of 0.01
  reduced this to about 0.1 mm.

* In a short channel with a fixed water level at both ends, waves kept running
  back and forth with DE1.  With a steady inflow at one end the flow settled.

* In the moving sand hump test the flat bed moved by 0.04 mm, which fails that
  test's limit of 0.001 mm.  The hump itself was within its limits.

* Flood fronts can arrive a little earlier.

Compare the results with a run on the default settings, and check the roughness
again: values calibrated on the default settings may have been making up for the
numerical drag, and may be too low.


.. seealso::

   :ref:`api_domain` — full API of ``set_flow_algorithm``,
   ``get_flow_algorithm``, ``set_low_froude`` and ``set_tangential_upwind``.
