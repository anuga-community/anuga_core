"""A culvert at a rank boundary, in either compute mode.

Run under mpiexec by test_parallel_culvert_rank_boundary.py:

    run_parallel_culvert_rank_boundary.py MODE CASE CUT OUTFILE

MODE is legacy or unified. The strip is cut between two ranks somewhere along
its length; the culverts are placed from CUT, the x of that cut, or from the cut
found here if CUT is "find". CASE is

    beside   both ends on one rank, one of them right beside the cut
    split    the triangles of one end are on both ranks
    host_op  beside, with an operator on one rank that runs on the CPU only

Writes the number of ranks, the cut, the number of ranks holding triangles of
the first inlet, the water volume before and after, and the water moved.
"""
import sys
import numpy as num

import anuga
from anuga import rectangular_cross_domain, Reflective_boundary
from anuga.parallel import distribute, myid, numprocs, finalize
from anuga.utilities import parallel_abstraction as pypar
from anuga.utilities.parallel_abstraction import global_except_hook
sys.excepthook = global_except_hook

mode, case, cut, outfile = sys.argv[1:5]

L, W = 60.0, 6.0      # a strip: the partitioner cuts it across its length


def total(x):
    if numprocs == 1:
        return x
    from mpi4py import MPI
    return MPI.COMM_WORLD.allreduce(x, op=MPI.SUM)


class Idle(anuga.Operator):
    """Does nothing, but is not known to the C kernels."""

    def __call__(self):
        pass

    def parallel_safe(self):
        return True


d = None
if myid == 0:
    d = rectangular_cross_domain(60, 6, len1=L, len2=W)
    d.set_flow_algorithm('DE1')
if numprocs > 1:
    d = distribute(d)
d.store = False

x = d.centroid_coordinates[:, 0]
if cut == 'find':
    # The middle row of cells decides, so that a ragged cut does not matter.
    row = (d.tri_full_flag == 1) & (num.abs(d.centroid_coordinates[:, 1] - W/2) < 0.5)
    from mpi4py import MPI
    lo, hi = zip(*MPI.COMM_WORLD.allgather((x[row].min(), x[row].max())))
    cut = 0.5*(max(lo) + min(hi))
cut = float(cut)

# The inlet region runs from here away from the outlet, by the apron. The
# enquiry points are between the two ends.
inlet = cut - (1.0 if case == 'split' else 1.2)
outlet = inlet - 8.0
d.set_quantity('elevation', 0.0)
d.set_quantity('stage', num.where(x < 0.5*(inlet + outlet), 0.5, 2.0), location='centroids')
d.set_boundary({t: Reflective_boundary(d) for t in d.get_boundary_tags()})
d.set_compute_mode(mode)

op = anuga.Boyd_pipe_operator(
    d, exchange_lines=[[[inlet, 2.6], [inlet, 3.4]], [[outlet, 2.6], [outlet, 3.4]]],
    enquiry_points=[[inlet - 1.5, 3.1], [outlet + 1.5, 3.1]],
    diameter=0.8, losses=1.5, apron=2.0 if case == 'split' else 0.5, manning=0.013)
if case == 'host_op' and myid == numprocs - 1:
    Idle(d)

holds = int(op is not None and op.inlets[0] is not None and op.inlets[0].area > 0.0)
v0 = d.get_water_volume()
for t in d.evolve(yieldstep=5.0, finaltime=20.0):
    pass
v1 = d.get_water_volume()

on_master = op is not None and getattr(op, 'myid', 0) == getattr(op, 'master_proc', 0)
flow = total(op.accumulated_flow if on_master else 0.0)
holds = total(holds)

if myid == 0:
    with open(outfile, 'w') as f:
        f.write('%d %.17g %d %.17g %.17g %.17g\n' % (numprocs, cut, holds, v0, v1, flow))
pypar.barrier()
finalize()
