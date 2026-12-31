"""What must survive when the mode-2 device interface is dropped and rebuilt.

Many setters drop the interface (domain.gpu_interface = None) and it is rebuilt
at the next evolve(). On a GPU build the old one must be finalized before the
new one maps the same host arrays, or it unmaps them again and the next kernel
crashes (#623). On a CPU build nothing is mapped, so there these tests check
only that the old interface goes away and that no results are lost.
"""
import weakref

import numpy as num

import anuga


def basin(mode, collect=True):
    domain = anuga.rectangular_cross_domain(20, 10, 100.0, 50.0)
    domain.set_store(False)
    domain.set_quantity('elevation', lambda x, y: x/100.0)
    domain.set_quantity('friction', 0.03)
    domain.set_quantity('stage', lambda x, y: num.where(x < 30.0, 2.0, 1.2))
    wall = anuga.Reflective_boundary(domain)
    domain.set_boundary({tag: wall for tag in domain.get_boundary_tags()})
    domain.add_sediment_fraction(name='sand', diameter=0.0005,
                                 initial_concentration=1.0e-3)
    domain.set_compute_mode(mode)
    op = domain.set_collect_max_quantities() if collect else None
    return domain, op


def evolve(domain, finaltime):
    for _ in domain.evolve(yieldstep=1.0, finaltime=finaltime):
        pass


def test_run_continues_after_set_erodible_base():
    results = []
    for mode in ('legacy', 'unified'):
        domain, op = basin(mode)
        evolve(domain, 2.0)
        domain.set_erodible_base(depth=0.5)
        evolve(domain, 6.0)
        op.sync_to_host()
        results.append((domain.quantities['stage'].centroid_values.copy(),
                        op.max_stage.copy(), op.max_depth.copy(),
                        op.max_speed.copy(), op.max_uh.copy(),
                        op.max_tracer.copy()))
    names = ('stage', 'max_stage', 'max_depth', 'max_speed', 'max_uh',
             'max_tracer')
    for name, legacy, unified in zip(names, *results):
        num.testing.assert_allclose(unified, legacy, atol=1.0e-8, err_msg=name)


def test_maxima_since_the_last_stored_frame_are_kept():
    """With nothing stored, only the drop itself can bring them to the host."""
    domain, op = basin('unified')
    evolve(domain, 2.0)
    domain.gpu_interface = None
    assert op.max_speed.max() > 0.1
    assert op.max_stage.max() < 10.0      # not the -max_float sentinel
    assert op.max_stage.min() > 0.0
    assert op.max_tracer.max() > 0.0


def test_maxima_with_sediment_can_be_stored():
    """evolve() adds a tracer of its own for sediment; that is no error."""
    for mode in ('legacy', 'unified'):
        domain, op = basin(mode)
        evolve(domain, 1.0)
        assert len(domain.get_tracer_names()) == 2
        op.sync_to_host()
        assert op.max_tracer.shape == (1, len(domain))
        assert op.max_tracer.max() > 0.0


def test_nothing_keeps_the_old_interface_alive():
    domain, _ = basin('unified')
    evolve(domain, 1.0)
    old = weakref.ref(domain.gpu_interface)
    domain.gpu_interface = None
    assert old() is None


def test_structure_made_after_the_bed_was_mapped():
    """A structure that levels its inlets' bed must tell the device."""
    stages = []
    for mode in ('legacy', 'unified'):
        domain = anuga.rectangular_cross_domain(40, 10, 200.0, 50.0)
        domain.set_store(False)
        domain.set_quantity('elevation', lambda x, y: -x/200.0)
        domain.set_quantity('friction', 0.03)
        domain.set_quantity('stage',
                            lambda x, y: num.where(x < 100.0, 1.0, -0.5))
        wall = anuga.Reflective_boundary(domain)
        domain.set_boundary({tag: wall for tag in domain.get_boundary_tags()})
        domain.set_compute_mode(mode)

        pushes = []
        if mode == 'unified':
            interface = domain.gpu_interface
            push = interface.sync_bed_to_device
            interface.sync_bed_to_device = lambda: (pushes.append(1), push())

        bed = domain.quantities['elevation'].centroid_values
        before = bed.copy()
        anuga.Internal_boundary_operator(
            domain, lambda hw, tw: 3.0*(hw - tw), width=8.0,
            end_points=[[90.0, 20.0], [110.0, 20.0]],
            use_velocity_head=False, smoothing_timescale=5.0,
            logging=False, verbose=False)
        assert num.abs(bed - before).max() > 1.0e-3
        if mode == 'unified':
            assert pushes, 'the levelled bed was not sent to the device'

        evolve(domain, 4.0)
        stages.append(domain.quantities['stage'].centroid_values.copy())
    num.testing.assert_allclose(stages[1], stages[0], atol=1.0e-10)
