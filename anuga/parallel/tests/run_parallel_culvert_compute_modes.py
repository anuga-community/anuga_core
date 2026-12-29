"""A culvert whose two ends are on different ranks, in either compute mode.

Run under mpiexec by test_parallel_culvert_compute_modes.py:

    run_parallel_culvert_compute_modes.py MODE KIND OUTFILE [BLOCKAGE]

MODE is legacy or unified, KIND is box or pipe. With BLOCKAGE the culvert is
blocked by that much half way through the run. Two basins separated by a ridge
are joined by one culvert. Distributed over three ranks, its ends land on
different sub-domains. Writes the number of ranks, the number of ranks holding
only part of the culvert, the water volume before and after, and the water the
culvert moved.
"""
import sys
import numpy as num

import anuga
from anuga import rectangular_cross_domain, Reflective_boundary
from anuga.parallel import distribute, myid, numprocs, finalize
from anuga.utilities import parallel_abstraction as pypar
from anuga.utilities.parallel_abstraction import global_except_hook
sys.excepthook = global_except_hook

mode, kind, outfile = sys.argv[1:4]
blockage = float(sys.argv[4]) if len(sys.argv) > 4 else None

L, W = 60.0, 6.0      # a strip: the partitioner cuts it across its length


def ridge(x, y):
    return num.where(num.abs(x - L / 2) < 6.0, 5.0, 0.0)


if myid == 0:
    d = rectangular_cross_domain(60, 6, len1=L, len2=W)
    d.set_flow_algorithm('DE1')
    d.set_quantity('elevation', ridge)
    d.set_quantity('stage', lambda x, y: num.maximum(num.where(x < L / 2, 2.0, 0.5), ridge(x, y)))
    d.set_quantity('friction', 0.01)
else:
    d = None
d = distribute(d)
d.store = False
d.set_boundary({t: Reflective_boundary(d) for t in d.get_boundary_tags()})
d.set_compute_mode(mode)

# A non-zero smoothing_timescale makes the run depend on the smoothed discharge
# and energy that the operator was created with.
ends = dict(end_points=[[12.0, W / 2], [L - 12.0, W / 2]], losses=1.5,
            manning=0.013, smoothing_timescale=5.0)
if kind == 'box':
    op = anuga.Boyd_box_operator(d, width=1.0, height=1.0, **ends)
else:
    op = anuga.Boyd_pipe_operator(d, diameter=1.0, **ends)

v0 = d.get_water_volume()
for t in d.evolve(yieldstep=5.0, finaltime=20.0):
    if t == 10.0 and blockage is not None and op is not None:
        op.set_culvert_blockage(blockage)
v1 = d.get_water_volume()

on_master = op is not None and getattr(op, 'myid', 0) == getattr(op, 'master_proc', 0)
flow = op.accumulated_flow if on_master else 0.0
partial = 0
if op is not None and hasattr(op, 'myid'):
    partial = int(op.inlets[0] is None or op.inlets[1] is None)

if numprocs > 1:
    from mpi4py import MPI
    flow = MPI.COMM_WORLD.allreduce(flow, op=MPI.SUM)
    partial = MPI.COMM_WORLD.allreduce(partial, op=MPI.SUM)

if myid == 0:
    with open(outfile, 'w') as f:
        f.write('%d %d %.17g %.17g %.17g\n' % (numprocs, partial, v0, v1, flow))
pypar.barrier()
finalize()
