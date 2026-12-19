"""Culverts in 'unified' mode on a CPU build must not grow the process.

The culvert kernels once kept their ``omp target teams`` loops in CPU builds.
With gcc the host version of such a region starts a new thread team every time
and the process grows with every step.
"""

import os
import subprocess
import sys

import pytest

import anuga

# Run in its own process: gcc takes the size of those teams from
# OMP_NUM_THREADS at start-up, and with one thread there is no growth.
SCRIPT = """
import os
import anuga

def rss():
    with open('/proc/self/statm') as f:
        return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')

domain = anuga.rectangular_cross_domain(20, 10, len1=20., len2=10.)
domain.set_store(False)
domain.set_compute_mode('unified')
domain.set_quantity('elevation', 0.0)
domain.set_quantity('stage', lambda x, y: 1.0 + 0.2 * (x < 10.0))
wall = anuga.Reflective_boundary(domain)
domain.set_boundary({t: wall for t in ('left', 'right', 'top', 'bottom')})
anuga.Boyd_box_operator(domain, losses=1.0, width=1.0, height=1.0,
                        end_points=[[5., 5.], [15., 5.]],
                        apron=0.5, manning=0.013, verbose=False)

steps, mem = [], []
for _ in domain.evolve(yieldstep=20.0, finaltime=100.0):
    steps.append(domain.number_of_steps)   # steps since the last yield
    mem.append(rss())

# Measure after the first interval, when one-off allocations are done.
print('RESULT', sum(steps[2:]), mem[-1] - mem[1])
"""


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='reads /proc')
@pytest.mark.skipif(anuga.gpu_offload_supported(), reason='CPU builds only')
def test_unified_culvert_memory_is_steady(tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS='4')
    done = subprocess.run([sys.executable, '-c', SCRIPT], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    result = [s for s in done.stdout.splitlines() if s.startswith('RESULT')]
    steps, growth = map(int, result[0].split()[1:])
    assert steps > 1000
    # About 800 bytes per step with the fault, none without it.
    assert growth / steps < 250, f'{growth} bytes over {steps} steps'
