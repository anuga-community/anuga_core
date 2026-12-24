"""Culverts split across ranks that share triangles, in either compute mode.

Run under mpiexec by test_parallel_culvert_shared_triangles.py:

    run_parallel_culvert_shared_triangles.py MODE OUTFILE

MODE is legacy or unified. Two basins separated by a ridge are joined by
culverts lying side by side, so their inlets hold the same triangles.
Distributed over two ranks, each long culvert has one end on each. Writes, per
case: name, culverts split across ranks, triangles held by more than one inlet,
water volume before and after, and the water the culverts moved.
"""
import sys
import numpy as num
from mpi4py import MPI

import anuga
from anuga import rectangular_cross_domain, Reflective_boundary
from anuga.parallel import distribute, myid, finalize
from anuga.utilities.parallel_abstraction import global_except_hook
sys.excepthook = global_except_hook

mode, outfile = sys.argv[1:3]
comm = MPI.COMM_WORLD

L, W = 60.0, 6.0      # a strip: the partitioner cuts it across its length

# (x of one end, x of the other, y) of each culvert
CASES = {
    'two_split': [(12.0, 48.0, 3.0), (12.0, 48.0, 3.4)],
    'three_split': [(12.0, 48.0, 2.6), (12.0, 48.0, 3.0), (12.0, 48.0, 3.4)],
    'split_and_local': [(12.0, 48.0, 3.0), (12.0, 14.5, 3.4)],
}


def run(culverts):
    d = None
    if myid == 0:
        d = rectangular_cross_domain(60, 6, len1=L, len2=W)
        d.set_flow_algorithm('DE1')
        x = d.centroid_coordinates[:, 0]
        ridge = abs(x - L / 2) < 6.0
        d.set_quantity('elevation', num.where(ridge, 5.0, 0.0), location='centroids')
        d.set_quantity('stage', num.where(ridge, 5.0, num.where(x < L / 2, 2.0, 0.5)),
                       location='centroids')
    d = distribute(d)
    d.store = False
    d.set_boundary({t: Reflective_boundary(d) for t in d.get_boundary_tags()})
    d.set_compute_mode(mode)
    ops = [anuga.Boyd_pipe_operator(
        d, exchange_lines=[[[x0, y - .4], [x0, y + .4]], [[x1, y - .4], [x1, y + .4]]],
        diameter=0.8, losses=1.5, apron=0.5, enquiry_gap=1.0, manning=0.013,
        verbose=False) for x0, x1, y in culverts]
    ops = [op for op in ops if op is not None]

    held = [i for op in ops for inlet in op.inlets if inlet is not None
            for i in inlet.triangle_indices]
    shared = comm.allreduce(len(held) - len(set(held)))
    masters = [op for op in ops if op.myid == op.master_proc]
    split = comm.allreduce(sum(op.enquiry_proc[0] != op.enquiry_proc[1] for op in masters))

    v0 = d.get_water_volume()
    for _ in d.evolve(yieldstep=10.0, finaltime=20.0):
        pass
    v1 = d.get_water_volume()
    return split, shared, v0, v1, comm.allreduce(sum(op.accumulated_flow for op in masters))


rows = [(case, *run(culverts)) for case, culverts in CASES.items()]
if myid == 0:
    with open(outfile, 'w') as f:
        for row in rows:
            f.write('%s %d %d %.17g %.17g %.17g\n' % row)
finalize()
