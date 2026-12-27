"""An Internal_boundary_operator with its two ends on different ranks (#603).

Run by test_parallel_internal_boundary.py, under mpiexec or as one process:

    run_parallel_internal_boundary.py OUTFILE

Writes whether the structure is split across ranks, and then the flow through
it over each 2 s.
"""
import sys
import numpy as np

import anuga
from anuga import rectangular_cross_domain, Reflective_boundary, Dirichlet_boundary
from anuga.parallel import distribute, myid, finalize
from anuga.utilities.parallel_abstraction import global_except_hook
sys.excepthook = global_except_hook


def orifice(hw, tw):
    if hw < tw:
        return -orifice(tw, hw)
    return 120.0*min(max(hw - 0.5, 0.0), 3.0)*np.sqrt(2*9.8*(hw - tw)/1.5)


d = None
if myid == 0:
    d = rectangular_cross_domain(60, 8, len1=300.0, len2=40.0)
    x = d.centroid_coordinates[:, 0]
    deck = abs(x - 150.0) < 10.0
    d.set_quantity('elevation', np.where(deck, 6.0, 0.0), location='centroids')
    d.set_quantity('friction', 0.04)
    d.set_quantity('stage', np.where(deck, 6.0, 2.0), location='centroids')
d = distribute(d)
d.set_store(False)
r = Reflective_boundary(d)
bc = {'left': r, 'right': Dirichlet_boundary([2.0, 0.0, 0.0]), 'top': r, 'bottom': r}
d.set_boundary({t: bc.get(t, r) for t in d.get_boundary_tags()})
op = anuga.Internal_boundary_operator(
    d, orifice, width=40.0, height=3.0, enquiry_gap=10.0,
    exchange_lines=[[[138.0, 1.0], [138.0, 39.0]], [[162.0, 1.0], [162.0, 39.0]]],
    force_constant_inlet_elevations=False, verbose=False)
anuga.Inlet_operator(d, [[4.0, 1.0], [4.0, 39.0]], Q=60.0)

moved = []
for _ in d.evolve(yieldstep=2.0, finaltime=300.0):
    if op is not None:
        moved.append(op.accumulated_flow)

if op is not None and myid == getattr(op, 'master_proc', 0):
    ends = getattr(op, 'enquiry_proc', [0, 0])         # one process has neither
    split = ends[0] != ends[1]
    np.savetxt(sys.argv[1], np.r_[float(split), np.diff(moved)/2.0])
finalize()
