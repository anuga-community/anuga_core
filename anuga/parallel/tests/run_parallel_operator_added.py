"""An operator added part way through a run on two ranks (#631).

Run under mpiexec by test_parallel_operator_added.py:

    run_parallel_operator_added.py MODE LATE OUTFILE

MODE is legacy or unified. LATE is what is added at 4 s: 'source', an operator
that runs on the host and is added on rank 0 only, or 'culvert', a second
culvert. Each rank saves the state of its own cells to OUTFILE.RANK.npz.
"""
import sys
import numpy as np

import anuga
from anuga import rectangular_cross_domain, Reflective_boundary
from anuga.parallel import distribute, myid, finalize
from anuga.utilities import parallel_abstraction as pypar
from anuga.utilities.parallel_abstraction import global_except_hook
sys.excepthook = global_except_hook

mode, late, outfile = sys.argv[1:4]
L, W = 60.0, 6.0      # a strip: the partitioner cuts it across its length


def ridge(x, y):
    return np.where(np.abs(x - L/2) < 6.0, 5.0, 0.0)


class Source(anuga.Operator):
    def parallel_safe(self):
        return True

    def __call__(self):
        d = self.domain
        own = d.tri_full_flag == 1
        d.quantities['stage'].centroid_values[own] += 0.02*d.get_timestep()


d = None
if myid == 0:
    d = rectangular_cross_domain(60, 6, len1=L, len2=W)
    d.set_flow_algorithm('DE1')
    d.set_quantity('elevation', ridge)
    d.set_quantity('stage', lambda x, y: np.maximum(np.where(x < L/2, 2.0, 0.5), ridge(x, y)))
    d.set_quantity('friction', 0.01)
d = distribute(d)
d.set_store(False)
d.set_boundary({t: Reflective_boundary(d) for t in d.get_boundary_tags()})
d.set_compute_mode(mode)


def culvert(y, label):
    return anuga.Boyd_box_operator(
        d, width=1.0, height=1.0, end_points=[[12.0, y], [L - 12.0, y]], losses=1.5,
        manning=0.013, smoothing_timescale=5.0, label=label)


# For 'source' there is no operator at first, so no rank copies to the host.
ops = [culvert(1.5, 'first')] if late == 'culvert' else []
for _ in d.evolve(yieldstep=2.0, finaltime=4.0):
    pass
if late == 'culvert':
    ops.append(culvert(4.5, 'second'))
elif myid == 0:
    Source(d)
for _ in d.evolve(yieldstep=2.0, finaltime=10.0):
    pass

batched = d.gpu_culvert_manager.num_culverts if d.gpu_culvert_manager else 0
own = d.tri_full_flag == 1
np.savez(f'{outfile}.{myid}.npz',
         state=np.array([d.quantities[q].centroid_values[own]
                         for q in ('stage', 'xmomentum', 'ymomentum')]),
         flows=np.array([op.accumulated_flow
                         if op is not None and myid == op.master_proc else 0.0
                         for op in ops]),
         batched=batched, held=sum(op is not None for op in ops),
         host=bool(getattr(d, '_cached_has_cpu_only_ops', False)))
pypar.barrier()
finalize()
