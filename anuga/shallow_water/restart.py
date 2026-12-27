"""Continue a run that stopped, from a small state file.

`load_checkpoint_file` restores a pickled Domain. The functions here take the
other route: the script builds the domain exactly as it did the first time,
and the state of the run is then put back on it. The file holds arrays and
numbers only, so nothing attached to the domain has to be picklable.

See `Domain.save_restart` and `Domain.load_restart`.
"""

import json
import os

import numpy as num

FORMAT_VERSION = 1

CONSERVED = ('stage', 'xmomentum', 'ymomentum')

# What the solver carries from one step into the next, besides the conserved
# quantities. An attribute the domain does not have is left out.
DOMAIN_STATE = ('fractional_step_volume_integral', '_steps_since_start',
                '_step_wall_dt', '_ader2_cfl_dt')

STRUCTURE_STATE = ('smooth_Q', 'smooth_delta_total_energy', 'accumulated_flow',
                   'discharge_abs_timemean')

MAXIMA = ('max_stage', 'max_depth', 'max_speed', 'max_uh')


def _operator_state(domain):
    """Return a list of (operator, names of its scalars, names of its arrays).

    Raises NotImplementedError for an operator whose memory is not known here:
    continuing it would give a wrong answer without any sign of it.
    """

    from anuga.operators.boundary_flux_integral_operator import \
        boundary_flux_integral_operator
    from anuga.operators.collect_max_quantities_operator import \
        Collect_max_quantities_operator
    from anuga.operators.kinematic_viscosity_operator import \
        Kinematic_viscosity_operator
    from anuga.operators.rate_operators import (Rate_operator,
                                                Circular_rate_operator,
                                                Polygonal_rate_operator)
    from anuga.parallel.parallel_boyd_box_operator import \
        Parallel_Boyd_box_operator
    from anuga.parallel.parallel_boyd_pipe_operator import \
        Parallel_Boyd_pipe_operator
    from anuga.parallel.parallel_inlet_operator import Parallel_Inlet_operator
    from anuga.parallel.parallel_internal_boundary_operator import \
        Parallel_Internal_boundary_operator
    from anuga.parallel.parallel_weir_orifice_trapezoid_operator import \
        Parallel_Weir_orifice_trapezoid_operator
    from anuga.structures.boyd_box_operator import Boyd_box_operator
    from anuga.structures.boyd_pipe_operator import Boyd_pipe_operator
    from anuga.structures.inlet_operator import Inlet_operator
    from anuga.structures.internal_boundary_functions import \
        pumping_station_function
    from anuga.structures.internal_boundary_operator import \
        Internal_boundary_operator
    from anuga.structures.weir_orifice_trapezoid_operator import \
        Weir_orifice_trapezoid_operator

    # Exact types: a subclass may remember something more. The Parallel_ ones
    # are what anuga.Boyd_box_operator etc. return, also in a serial run.
    inlet = (('total_applied_volume', 'total_requested_volume'), ())
    structure = (STRUCTURE_STATE, ())
    internal_boundary = (STRUCTURE_STATE + ('felt_Q',), ())
    known = {
        Rate_operator: (('cumulative_influx',), ()),
        Circular_rate_operator: (('cumulative_influx',), ()),
        Polygonal_rate_operator: (('cumulative_influx',), ()),
        Inlet_operator: inlet,
        Parallel_Inlet_operator: inlet,
        Boyd_box_operator: structure,
        Boyd_pipe_operator: structure,
        Weir_orifice_trapezoid_operator: structure,
        Internal_boundary_operator: internal_boundary,
        Parallel_Boyd_box_operator: structure,
        Parallel_Boyd_pipe_operator: structure,
        Parallel_Weir_orifice_trapezoid_operator: structure,
        Parallel_Internal_boundary_operator: internal_boundary,
        boundary_flux_integral_operator: (('boundary_flux_integral',), ()),
        Collect_max_quantities_operator: (('counter', '_collected'), MAXIMA),
        Kinematic_viscosity_operator: ((), ()),
    }

    result = []
    for op in domain.fractional_step_operators:
        name = type(op).__name__
        ok = type(op) in known
        if type(op) is Kinematic_viscosity_operator:
            ok = getattr(op, 'scheme', 'implicit') == 'explicit'
            name += " with the implicit scheme"
        elif type(op) in (Internal_boundary_operator,
                          Parallel_Internal_boundary_operator):
            ok = not isinstance(op.internal_boundary_function,
                                pumping_station_function)
            name += " with a pumping_station_function"
        elif type(op) is Collect_max_quantities_operator:
            ok = not op._tracer_names
            name += " with tracers"
        if not ok:
            raise NotImplementedError(
                'A run with a %s cannot be saved for a restart' % name)
        scalars, arrays = known[type(op)]
        result.append((op, scalars, arrays))
    return result


def _check_supported(domain):
    from anuga import numprocs

    if numprocs > 1:
        raise NotImplementedError(
            'save_restart and load_restart are for serial runs. '
            'Use set_checkpointing for a parallel run')
    if domain.number_of_tracers > 0:
        raise NotImplementedError(
            'A run with tracers or sediment cannot be saved for a restart')


def save_restart(domain, filename):
    """Write what is needed to continue `domain` from its present time.

    See `Domain.save_restart`.
    """

    _check_supported(domain)
    operators = _operator_state(domain)
    domain._sync_max_quantities_to_host()

    q = domain.quantities
    arrays = {name: q[name].centroid_values for name in CONSERVED}
    arrays['elevation'] = q['elevation'].centroid_values
    arrays['centroids'] = domain.centroid_coordinates

    state = {'version': FORMAT_VERSION,
             'relative_time': float(domain.get_relative_time()),
             'starttime': float(domain.get_starttime()),
             'initial_volume': [float(v) for v in domain.volume_history[:1]],
             'domain': {name: float(getattr(domain, name))
                        for name in DOMAIN_STATE if hasattr(domain, name)},
             'operators': []}

    for i, (op, scalars, op_arrays) in enumerate(operators):
        state['operators'].append(
            {'type': type(op).__name__,
             'state': {name: float(num.asarray(getattr(op, name)).item())
                       for name in scalars}})
        for name in op_arrays:
            arrays['operator_%d_%s' % (i, name)] = getattr(op, name)

    # A run may be killed at any moment, also while this is written: the file
    # of the previous call stays in place until the new one is complete.
    partial = filename + '.partial'
    with open(partial, 'wb') as fid:
        num.savez(fid, state=json.dumps(state), **arrays)
        fid.flush()
        os.fsync(fid.fileno())
    os.replace(partial, filename)


def load_restart(domain, filename):
    """Put the state written by `save_restart` back on `domain`.

    See `Domain.load_restart`.
    """

    _check_supported(domain)
    if domain.evolved_called:
        raise RuntimeError('load_restart must be called before evolve')

    with num.load(filename, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files if name != 'state'}
        state = json.loads(data['state'].item())

    if state['version'] != FORMAT_VERSION:
        raise ValueError('%s has restart format %s, this ANUGA reads %d'
                         % (filename, state['version'], FORMAT_VERSION))

    # Check everything before changing anything.
    def refuse(what):
        raise ValueError('%s does not belong to this domain: %s'
                         % (filename, what))

    centroids = domain.centroid_coordinates
    if arrays['centroids'].shape != centroids.shape:
        refuse('it has %d triangles, not %d'
               % (len(arrays['centroids']), len(centroids)))
    if not num.allclose(arrays['centroids'], centroids, rtol=0.0, atol=1.0e-6):
        refuse('the triangles are not the same')
    bed = domain.quantities['elevation'].centroid_values
    if not num.allclose(arrays['elevation'], bed, rtol=0.0, atol=1.0e-6):
        refuse('the elevation is not the same')
    if abs(state['starttime'] - domain.get_starttime()) > 1.0e-6:
        refuse('the start time is %s, not %s'
               % (state['starttime'], domain.get_starttime()))

    operators = _operator_state(domain)
    saved = [op['type'] for op in state['operators']]
    built = [type(op).__name__ for op, _, _ in operators]
    if saved != built:
        refuse('its operators are %s, not %s' % (saved, built))

    sww = os.path.join(domain.get_datadir(), domain.get_name() + '.sww')
    if domain.store and os.path.exists(sww):
        raise FileExistsError(
            'evolve would overwrite %s, the results before the restart. '
            'Give the domain another name with set_name first' % sww)

    for name in CONSERVED:
        domain.set_quantity(name, arrays[name], location='centroids')
    domain.set_evolve_starttime(state['relative_time'])

    for name, value in state['domain'].items():
        if name == '_steps_since_start':
            value = int(value)
        setattr(domain, name, value)
    if '_step_wall_dt' in state['domain']:
        domain._set_step_wall_dt(state['domain']['_step_wall_dt'])
    domain.volume_history = list(state['initial_volume'])

    for i, (op, scalars, op_arrays) in enumerate(operators):
        values = state['operators'][i]['state']
        for name in scalars:
            old = getattr(op, name)
            if isinstance(old, num.ndarray):          # of one value
                setattr(op, name, num.full_like(old, values[name]))
            else:
                kind = type(old) if isinstance(old, (bool, int)) else float
                setattr(op, name, kind(values[name]))
        for name in op_arrays:
            getattr(op, name)[:] = arrays['operator_%d_%s' % (i, name)]

    return domain.get_time()
