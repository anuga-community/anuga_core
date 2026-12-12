"""Batched GPU rate operators (anuga/operators/gpu_rate_batch.py).

Runs of consecutive rain operators are applied in one kernel in mode 2. The
stage must be bitwise what the per-operator path gives, whatever mix of
constant, time-varying, negative and overlapping operators is registered.
"""

import numpy as np
import pytest

import anuga
from anuga.operators.rate_operators import Rate_operator


def _run(monkeypatch, batch):
    monkeypatch.setenv('ANUGA_GPU_RATE_BATCH', '1' if batch else '0')
    dom = anuga.rectangular_cross_domain(12, 8, len1=120.0, len2=80.0)
    dom.set_quantity('elevation', lambda x, y: -0.01 * x + 0.002 * y)
    dom.set_quantity('friction', 0.03)
    dom.set_quantity('stage', expression='elevation + 0.05')
    Br = anuga.Reflective_boundary(dom)
    dom.set_boundary({'left': Br, 'right': anuga.Transmissive_boundary(dom),
                      'top': Br, 'bottom': Br})
    dom.set_compute_mode('unified')

    def time_rate(k):
        return lambda t: 1e-4 * (1 + k) * (1 + np.sin(t / 20.0))

    for k in range(4):
        x0 = 30.0 * k
        poly = [[x0, 0], [x0 + 30, 0], [x0 + 30, 80], [x0, 80]]
        Rate_operator(dom, rate=time_rate(k) if k % 2 else 2e-5 * (k + 1), polygon=poly)
    # Overlaps the first polygon (starts a new run) and extracts (applied alone).
    Rate_operator(dom, rate=-3e-5, polygon=[[0, 0], [40, 0], [40, 20], [0, 20]])
    Rate_operator(dom, rate=-1e-5, factor=2.0, polygon=[[40, 30], [60, 30], [60, 50], [40, 50]])

    for _ in dom.evolve(yieldstep=20, finaltime=120):
        pass
    stage = dom.get_quantity('stage').centroid_values.copy()
    plan = getattr(dom, '_gpu_rate_batcher', None)
    kinds = None if plan is None or plan.plan is None else [k for k, _ in plan.plan]
    return stage, dom.fractional_step_volume_integral, kinds


def test_batched_rate_operators_bitwise(monkeypatch):
    s1, v1, kinds = _run(monkeypatch, True)
    s0, v0, _ = _run(monkeypatch, False)
    assert kinds is not None and kinds.count('batch') == 2
    assert np.array_equal(s1, s0)
    assert v1 == pytest.approx(v0, rel=1e-12)
