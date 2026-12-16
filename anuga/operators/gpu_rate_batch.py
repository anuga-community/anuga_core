"""Apply runs of GPU rate operators (rain) in one kernel each.

A model with many rainfall polygons registers one ``Rate_operator`` per
polygon. On the GPU path each of them launches its own kernel and copies its
influx back to the host every step: a launch, a reduction and a device-to-host
copy per polygon. Towradgi's 49 polygons cost about half a millisecond a step
that way.

``GPURateBatcher`` replaces each run of consecutive, batchable operators in
``domain.fractional_step_operators`` by one kernel that adds every operator's
``factor * timestep * rate`` to the stage of its triangles. The stage update is
the same addition the per-operator kernel makes, and because the triangle sets
in a run are disjoint (checked) the order cannot matter: results are bitwise
identical. Each operator's influx is its local rate times its owned area,
worked out on the host, so nothing is copied back. Only the influx can differ,
in the last bits, from the per-operator device reduction; it is bookkeeping and
does not feed back into the flow.

An operator is batchable when it is a plain ``Rate_operator`` (or a subclass
that does not override ``__call__``), its rate is a scalar or a function of time
(rate types 'scalar' and 't'), it has triangles and its GPU set-up succeeded.
Per call, an operator whose rate is negative (extraction, which must be limited
by the depth) or that carries tracers is applied on its own, by its own
``__call__``, after the batched kernel; again the disjoint sets make the order
immaterial. Operators that are not batchable are called as before, in order.
"""

import numpy as num

from anuga.operators.rate_operators import Rate_operator


def _batchable(op):
    if not isinstance(op, Rate_operator):
        return False
    if type(op).__call__ is not Rate_operator.__call__:
        return False
    if op.rate_spatial or op.rate_xarray or op.rate_type not in ('scalar', 't'):
        return False
    if op.indices is not None and len(op.indices) == 0:
        return False
    if not op._gpu_initialized:
        op._init_gpu()
    return bool(op._gpu_initialized and op._gpu_op_id is not None and op._gpu_op_id >= 0)


class GPURateBatcher:
    """Plans and applies the batched rate-operator runs of one GPU domain."""

    def __init__(self, domain):
        self.domain = domain
        self._key = None
        self.plan = None       # list of ('op', operator) or ('batch', run)
        self.ops = []          # batched operators, in slot order
        self.mass_area = None  # per slot: the owned area the influx is counted on

    # -------------------------------------------------------------- planning
    def _build(self, operators):
        domain = self.domain
        n = domain.number_of_elements
        plan, ops, idx_parts, slot_parts, mass = [], [], [], [], []
        nent = 0

        def flush(run):
            nonlocal nent
            if len(run) < 2:
                plan.extend(('op', o) for o in run)
                return
            e0, s0 = nent, len(ops)
            for o in run:
                ind = (num.arange(n, dtype=num.intc) if o.indices is None
                       else num.asarray(o.indices, dtype=num.intc))
                areas = domain.areas[ind]
                fi = o.full_indices
                owned = float(areas[num.asarray(fi)].sum()) if fi is not None and len(fi) > 0 else 0.0
                idx_parts.append(ind)
                slot_parts.append(num.full(len(ind), len(ops), dtype=num.intc))
                mass.append(owned)
                ops.append(o)
                nent += len(ind)
            plan.append(('batch', (e0, nent, s0, len(ops))))

        run, mark = [], num.zeros(n, dtype=bool)
        for op in operators:
            ind = None
            if _batchable(op):
                ind = num.arange(n) if op.indices is None else num.asarray(op.indices)
                if len(num.unique(ind)) != len(ind):
                    ind = None          # repeated triangles: leave it to its own kernel
            if ind is None:
                flush(run)
                run = []
                mark[:] = False
                plan.append(('op', op))
                continue
            if mark[ind].any():
                # Shares triangles with the run so far: start a new run with it.
                flush(run)
                run = []
                mark[:] = False
            mark[ind] = True
            run.append(op)
        flush(run)

        from anuga.shallow_water.sw_domain_gpu_ext import rate_batch_set_gpu
        gpu_dom = domain.gpu_interface.gpu_dom
        if ops:
            rate_batch_set_gpu(gpu_dom, num.ascontiguousarray(num.concatenate(idx_parts), dtype=num.intc),
                               num.ascontiguousarray(num.concatenate(slot_parts), dtype=num.intc))
        else:
            rate_batch_set_gpu(gpu_dom, num.zeros(0, dtype=num.intc), num.zeros(0, dtype=num.intc))
        self.plan, self.ops, self.mass_area = plan, ops, num.array(mass)

    def has_batches(self, operators):
        key = (id(self.domain.gpu_interface.gpu_dom),
               tuple((id(o), getattr(o, '_gpu_op_id', None)) for o in operators))
        if key != self._key:
            self._build(operators)
            self._key = key
        return any(kind == 'batch' for kind, _ in self.plan)

    # -------------------------------------------------------------- applying
    def apply_batch(self, run):
        e0, e1, s0, s1 = run
        domain = self.domain
        t = domain.get_time()
        timestep = domain.get_timestep()
        lr = num.empty(len(self.ops))
        lr[:] = num.nan
        alone = []
        for s in range(s0, s1):
            op = self.ops[s]
            if op.tracers.needed():
                alone.append(op)
                continue
            factor = op.get_factor(t)
            rate = op.get_non_spatial_rate(t)
            try:
                rate_scalar = float(rate)
            except (TypeError, ValueError):
                rate_scalar = float(rate[0])
            if rate_scalar < 0.0:
                alone.append(op)
                continue
            # The same product, in the same order, as gpu_rate_operator_apply.
            local_rate = float(factor) * float(timestep) * rate_scalar
            lr[s] = local_rate
            op.local_influx = local_rate * self.mass_area[s]
            op.local_max = rate_scalar * factor
            op.local_min = 0.0
            op.cumulative_influx += op.local_influx
            domain.fractional_step_volume_integral += op.local_influx

        if not num.all(num.isnan(lr[s0:s1])):
            from anuga.shallow_water.sw_domain_gpu_ext import rate_batch_apply_gpu
            rate_batch_apply_gpu(domain.gpu_interface.gpu_dom, e0, e1, lr)
        for op in alone:
            op()
