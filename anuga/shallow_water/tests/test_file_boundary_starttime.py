"""File_boundary and Field_boundary read their file at the model's present time (#619).

They used the model's absolute time to look up times counted from its start, and so
looked too far ahead whenever the start was not zero.
"""
import netCDF4
import numpy as np
import pytest

import anuga
from anuga.abstract_2d_finite_volumes.file_function import file_function


def _domain():
    d = anuga.rectangular_cross_domain(3, 3)
    d.set_quantity('stage', 1.0)
    return d


@pytest.fixture
def source(tmp_path):
    """Write an sww file whose stage is 1 + 0.001*(absolute time - its start)."""
    def write(start):
        d = _domain()
        d.set_name('source')
        d.set_datadir(str(tmp_path))
        d.set_starttime(start)
        reflective = anuga.Reflective_boundary(d)
        d.set_boundary({t: reflective for t in d.get_boundary_tags()})
        for _ in d.evolve(yieldstep=10.0, duration=200.0):
            pass
        path = str(tmp_path / 'source.sww')
        with netCDF4.Dataset(path, 'a') as f:
            f['stage'][:] = 1.0 + 0.001*f['time'][:][:, None]
        return path
    return write


def _stage(boundary):
    file_boundary = getattr(boundary, 'file_boundary', boundary)
    return boundary.evaluate(*next(iter(file_boundary.boundary_indices)))[0]


@pytest.mark.parametrize('cls', [anuga.File_boundary, anuga.Field_boundary])
@pytest.mark.parametrize('file_start, model_start, begins', [
    (0.0, 0.0, 0.0),
    (50.0, 0.0, 50.0),       # the model's start is moved to that of the file
    (50.0, 50.0, 50.0),
    (50.0, 80.0, 80.0),
    (0.0, 40.0, 40.0),
])
def test_boundary_reads_the_present_time(source, cls, file_start, model_start, begins):
    d = _domain()
    d.set_starttime(model_start)
    boundary = cls(source(file_start), d)
    assert d.get_starttime() == begins
    for elapsed in (0.0, 30.0):
        d.set_relative_time(elapsed)
        assert _stage(boundary) == pytest.approx(1.0 + 0.001*(begins + elapsed - file_start), abs=1e-6)


def test_start_set_after_the_boundary(source):
    d = _domain()
    boundary = anuga.File_boundary(source(0.0), d)
    d.set_starttime(40.0)
    d.set_relative_time(30.0)
    assert _stage(boundary) == pytest.approx(1.07, abs=1e-6)


@pytest.mark.parametrize('mode', ['legacy', 'unified'])
def test_water_level_follows_the_file(source, mode):
    """In a run: a slow rise at the boundary, from a file that starts at 50 s."""
    d = _domain()
    d.store = False
    boundary = anuga.File_boundary(source(50.0), d)
    d.set_boundary({t: boundary for t in d.get_boundary_tags()})
    d.set_compute_mode(mode)
    for _ in d.evolve(yieldstep=50.0, duration=100.0):
        pass
    # 1.1 at 100 s; the old look-up gave 1.15
    assert d.quantities['stage'].centroid_values.mean() == pytest.approx(1.1, abs=0.005)


def test_a_run_can_reach_the_end_of_the_file(source):
    d = _domain()
    start = 56.1
    assert (start + 200.0) - start > 200.0      # round-off that would pass the end
    d.set_starttime(start)
    boundary = anuga.File_boundary(source(start), d)
    d.set_relative_time(200.0)
    assert _stage(boundary) == pytest.approx(1.2, abs=1e-6)


def test_default_boundary_after_the_end_and_mean_stage(source):
    d = _domain()
    boundary = anuga.Field_boundary(source(50.0), d, mean_stage=0.5,
                                    default_boundary=anuga.Dirichlet_boundary([0.2, 0.0, 0.0]))
    d.set_relative_time(199.0)
    assert _stage(boundary) == pytest.approx(1.199 + 0.5, abs=1e-6)
    d.set_relative_time(201.0)
    assert _stage(boundary) == pytest.approx(0.2 + 0.5)


@pytest.mark.parametrize('model_start', [0.0, 50.0, 80.0])
def test_file_function_in_absolute_and_relative_time(source, model_start):
    path = source(50.0)
    points = [[0.5, 0.5]]
    d = _domain()
    d.set_starttime(model_start)
    absolute = file_function(path, d, quantities='stage', interpolation_points=points,
                             use_relative_time=False)
    relative = file_function(path, d, quantities='stage', interpolation_points=points)
    d.set_relative_time(30.0)
    expected = 1.0 + 0.001*(d.get_time() - 50.0)
    assert np.squeeze(absolute(d.get_time(), point_id=0)) == pytest.approx(expected, abs=1e-6)
    assert np.squeeze(relative(d.get_relative_time(), point_id=0)) == pytest.approx(expected, abs=1e-6)


def test_time_limit_is_an_absolute_time(source):
    path = source(50.0)
    for use_relative_time, last in ((True, 100.0), (False, 150.0)):
        f = file_function(path, quantities='stage', interpolation_points=[[0.5, 0.5]],
                          use_relative_time=use_relative_time, time_limit=150.0)
        assert f.get_time()[-1] == last
