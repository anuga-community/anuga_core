"""A run continued after a stop must give what the unbroken run gives."""

import glob
import os
import subprocess
import sys

import numpy as num
import pytest

import anuga

YIELDSTEP = 5.0
STOP = 20.0
END = 40.0
NAMES = ('stage', 'xmomentum', 'ymomentum')


@pytest.fixture(autouse=True)
def in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def rain(t):
    return 1.0e-5 * (1.0 + t / 50.0)


def inflow(t):
    return 0.5 + 0.01 * t


def tide(t):
    return [0.3 + 0.1 * num.sin(t / 10.0), 0.0, 0.0]


def bed(x, y):
    # A ridge across the box, on a slope: water only passes through a culvert.
    return num.where((x > 45) & (x < 55), 3.0, -0.01 * x)


def make_domain(name, mode, algorithm='DE1', store=False, nx=30,
                viscosity=False, rising=False):
    domain = anuga.rectangular_cross_domain(nx, 15, len1=100.0, len2=50.0)
    domain.set_name(name)
    domain.set_store(store)
    domain.set_flow_algorithm(algorithm)
    domain.set_compute_mode(mode)
    domain.set_quantity('elevation', bed)
    domain.set_quantity('friction', 0.03)
    domain.set_quantity('stage', lambda x, y: num.where(x < 45, 2.0,
                                                        num.maximum(bed(x, y), -0.5)))
    if rising:           # nothing in the culvert at first, then more and more
        domain.set_quantity('stage', lambda x, y: num.maximum(bed(x, y), -0.1))
    wall = anuga.Reflective_boundary(domain)
    sea = anuga.Time_boundary(domain, function=tide)
    domain.set_boundary({'left': wall, 'top': wall, 'bottom': wall,
                         'right': sea})
    anuga.Boyd_box_operator(domain, end_points=[[42.0, 25.0], [58.0, 25.0]],
                            losses=1.5, width=2.0, height=1.0, apron=0.5,
                            enquiry_gap=1.0, manning=0.013,
                            smoothing_timescale=30.0, verbose=False)
    anuga.Rate_operator(domain, rate=rain)
    anuga.Inlet_operator(domain, [[10.0, 10.0], [10.0, 40.0]],
                         Q=60.0 if rising else inflow)
    if viscosity:
        anuga.Kinematic_viscosity_operator(domain, diffusivity=0.1,
                                           form='momentum', scheme='explicit')
    domain.set_collect_max_quantities()
    return domain


def evolve(domain, finaltime, after=None):
    for _ in domain.evolve(yieldstep=YIELDSTEP, finaltime=finaltime):
        if after is not None:
            after(domain)


def results(domain):
    domain._sync_max_quantities_to_host()
    out = {n: domain.quantities[n].centroid_values.copy() for n in NAMES}
    for op in domain.fractional_step_operators:
        if hasattr(op, 'max_stage'):
            for name in ('max_stage', 'max_depth', 'max_speed', 'max_uh'):
                out[name] = num.array(getattr(op, name))
        if hasattr(op, 'accumulated_flow'):
            out['culvert volume'] = num.array(op.accumulated_flow)
    out['boundary flux'] = num.array(domain.get_boundary_flux_integral())
    out['inflow'] = num.array(domain.get_fractional_step_volume_integral())
    return out


def assert_same(got, expected, atol=1.0e-9):
    assert got.keys() == expected.keys()
    for name in expected:
        num.testing.assert_allclose(got[name], expected[name], rtol=0.0,
                                    atol=atol, err_msg=name)


CASES = [(mode, algorithm, viscosity) for mode in ('legacy', 'unified')
         for algorithm, viscosity in (('DE1', False), ('DE_ader2', False),
                                      ('DE1', True))]


@pytest.mark.slow
@pytest.mark.parametrize('mode, algorithm, viscosity', CASES)
def test_load_restart_continues_the_run(mode, algorithm, viscosity):
    whole = make_domain('whole', mode, algorithm, viscosity=viscosity)
    evolve(whole, END)

    evolve(make_domain('first', mode, algorithm, viscosity=viscosity), STOP,
           after=lambda d: d.save_restart('run.restart'))

    second = make_domain('second', mode, algorithm, viscosity=viscosity)
    assert second.load_restart('run.restart') == STOP
    evolve(second, END)

    expected = results(whole)
    assert expected['culvert volume'] > 1.0      # the model does something
    assert_same(results(second), expected)


def continue_from_checkpoint(filename='second.npz'):
    # As in practice, the checkpoint is read by another process.
    script = ('import sys, numpy, anuga; sys.path.insert(0, %r); '
              'import test_restart as T; '
              'd = anuga.load_checkpoint_file("first", "CHECKPOINTS"); '
              'assert d.get_time() == T.STOP; d.set_checkpointing(False); '
              'T.evolve(d, T.END); numpy.savez(%r, **T.results(d))'
              % (os.path.dirname(os.path.abspath(__file__)), filename))
    subprocess.run([sys.executable, '-c', script], check=True, timeout=300)
    with num.load(filename) as data:
        return dict(data)


@pytest.mark.slow
@pytest.mark.parametrize('mode', ('legacy', 'unified'))
def test_a_rising_culvert_flow_keeps_its_smoothing(mode):
    """The kernels take the smaller of the raw and the smoothed discharge.

    Only while the flow rises does the smoothed one set the limit. In mode 2 it
    lives in the C kernels, and was saved as it was when the culvert was made.
    """
    whole = make_domain('whole', mode, rising=True)
    evolve(whole, END)
    expected = results(whole)
    assert expected['culvert volume'] > 1.0

    first = make_domain('first', mode, rising=True)
    first.set_checkpointing(checkpoint_dir='CHECKPOINTS', checkpoint_step=1)
    evolve(first, STOP, after=lambda d: d.save_restart('run.restart'))

    second = make_domain('second', mode, rising=True)
    second.load_restart('run.restart')
    evolve(second, END)
    assert_same(results(second), expected)
    assert_same(continue_from_checkpoint(), expected)


def test_internal_boundary_remembers_the_flow_already_felt():
    """The operator allows for water whose effect is still on its way to the
    enquiry points, so it must know about it after a restart."""

    def make(name):
        domain = make_domain(name, 'legacy')
        op = anuga.Internal_boundary_operator(
            domain, lambda hw, tw: 20.0*num.sign(hw - tw)*num.sqrt(abs(hw - tw)),
            width=10.0, height=1.0, end_points=[[40.0, 10.0], [60.0, 10.0]],
            enquiry_gap=8.0, verbose=False)
        return domain, op

    whole, _ = make('whole')
    evolve(whole, 10.0)
    first, op = make('first')
    evolve(first, 5.0, after=lambda d: d.save_restart('run.restart'))
    second, op2 = make('second')
    second.load_restart('run.restart')
    assert op.felt_Q != 0.0
    assert op2.felt_Q == op.felt_Q
    evolve(second, 10.0)
    for name, value in results(whole).items():
        num.testing.assert_array_equal(results(second)[name], value, err_msg=name)


@pytest.mark.slow
@pytest.mark.parametrize('mode, algorithm, viscosity', CASES)
def test_checkpoint_continues_the_run(mode, algorithm, viscosity):
    """In mode 2 the culverts, rain and inlets of a restored domain did nothing.

    With explicit eddy viscosity, in either mode, it used memory of the process
    that wrote the checkpoint.
    """
    whole = make_domain('whole', mode, algorithm, viscosity=viscosity)
    evolve(whole, END)

    first = make_domain('first', mode, algorithm, viscosity=viscosity)
    first.set_checkpointing(checkpoint_dir='CHECKPOINTS', checkpoint_step=1)
    evolve(first, STOP)

    assert_same(continue_from_checkpoint(), results(whole))


def test_restart_twice_and_the_sww_files_follow_on():
    whole = make_domain('whole', 'legacy', store=True)
    evolve(whole, END)

    def save(domain):
        domain.save_restart('run.restart')

    evolve(make_domain('part_1', 'legacy', store=True), 15.0, after=save)
    for name, start, end in (('part_2', 15.0, 25.0), ('part_3', 25.0, END)):
        domain = make_domain(name, 'legacy', store=True)
        assert domain.load_restart('run.restart') == start
        evolve(domain, end, after=save)

    assert_same(results(domain), results(whole))

    from anuga.file.netcdf import NetCDFFile
    times = []
    for name in ('part_1', 'part_2', 'part_3'):
        with NetCDFFile(name + '.sww') as fid:
            times.append(list(num.array(fid.variables['time'][:])))
    assert times == [[0.0, 5.0, 10.0, 15.0], [15.0, 20.0, 25.0],
                     [25.0, 30.0, 35.0, 40.0]]


def test_load_restart_does_not_let_evolve_overwrite_the_sww():
    evolve(make_domain('run', 'legacy', store=True), 5.0,
           after=lambda d: d.save_restart('run.restart'))
    with pytest.raises(FileExistsError, match='set_name'):
        make_domain('run', 'legacy', store=True).load_restart('run.restart')


def test_load_restart_refuses_another_model():
    evolve(make_domain('first', 'legacy'), 5.0,
           after=lambda d: d.save_restart('run.restart'))

    other = make_domain('other', 'legacy', nx=31)
    with pytest.raises(ValueError, match='triangles'):
        other.load_restart('run.restart')

    other = make_domain('other', 'legacy')
    other.set_quantity('elevation', lambda x, y: bed(x, y) + 0.01)
    before = other.quantities['stage'].centroid_values.copy()
    with pytest.raises(ValueError, match='elevation'):
        other.load_restart('run.restart')
    num.testing.assert_array_equal(
        other.quantities['stage'].centroid_values, before)

    other = make_domain('other', 'legacy')
    anuga.Rate_operator(other, rate=1.0e-6)
    with pytest.raises(ValueError, match='operators'):
        other.load_restart('run.restart')

    other = make_domain('other', 'legacy')
    other.set_starttime(100.0)
    with pytest.raises(ValueError, match='start time'):
        other.load_restart('run.restart')

    other = make_domain('other', 'legacy')
    evolve(other, 5.0)
    with pytest.raises(RuntimeError, match='before evolve'):
        other.load_restart('run.restart')


def test_what_cannot_be_saved_is_refused_by_name():
    domain = make_domain('run', 'legacy')
    anuga.Set_stage_operator(domain, stage=1.0, radius=5.0,
                             center=(80.0, 25.0))
    with pytest.raises(NotImplementedError, match='Set_stage_operator'):
        domain.save_restart('run.restart')

    domain = make_domain('run', 'legacy')
    pump = anuga.pumping_station_function(
        domain=domain, pump_capacity=1.0, hw_to_start_pumping=1.0,
        hw_to_stop_pumping=0.5, initial_pump_rate=0.0,
        pump_rate_of_increase=1.0, pump_rate_of_decrease=1.0)
    anuga.Internal_boundary_operator(
        domain, pump, width=5.0, height=1.0,
        end_points=[[42.0, 10.0], [58.0, 10.0]], enquiry_gap=1.0,
        verbose=False)
    with pytest.raises(NotImplementedError, match='pumping_station_function'):
        domain.save_restart('run.restart')

    domain = make_domain('run', 'legacy')
    domain.add_tracer('dye')
    with pytest.raises(NotImplementedError, match='tracers'):
        domain.save_restart('run.restart')
    assert not glob.glob('run.restart*')


def test_a_save_that_fails_leaves_the_previous_file(monkeypatch):
    domain = make_domain('run', 'legacy')
    evolve(domain, 5.0, after=lambda d: d.save_restart('run.restart'))
    with open('run.restart', 'rb') as fid:
        before = fid.read()

    def killed(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(os, 'fsync', killed)
    with pytest.raises(KeyboardInterrupt):
        domain.save_restart('run.restart')
    with open('run.restart', 'rb') as fid:
        assert fid.read() == before
