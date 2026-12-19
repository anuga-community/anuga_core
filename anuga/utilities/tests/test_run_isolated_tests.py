"""anuga_run_isolated_tests runs the tests pytest collects, whatever their ids
and whichever directory it is started from."""

import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

import anuga

TESTS = """
import pytest

@pytest.mark.parametrize('x', [1, 2], ids=['two words', 'a::b'])
def test_param(x):
    assert x

class TestGroup:
    def test_method(self):
        pass
"""


def _runner():
    for p in (Path(anuga.__file__).parents[1] / 'scripts' / 'anuga_run_isolated_tests.py',
              Path(sysconfig.get_path('scripts')) / 'anuga_run_isolated_tests'):
        if p.is_file():
            return str(p)
    pytest.skip('anuga_run_isolated_tests is not installed')


def _run(cwd, *args, **env):
    return subprocess.run([sys.executable, _runner(), *args], cwd=cwd,
                          env=dict(os.environ, **env), capture_output=True,
                          text=True, timeout=300)


@pytest.fixture
def project(tmp_path):
    """A package whose rootdir is neither its own directory nor the cwd."""
    root = tmp_path / 'project'
    package = root / 'isopkg' / 'tests'
    package.mkdir(parents=True)
    (root / 'pytest.ini').write_text('[pytest]\n')
    (root / 'isopkg' / '__init__.py').write_text('')
    (package / '__init__.py').write_text('')
    (package / 'test_sample.py').write_text(TESTS)
    (tmp_path / 'elsewhere').mkdir()
    return root


def test_path_target_from_another_directory(project):
    done = _run(project.parent / 'elsewhere', str(project / 'isopkg'))
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'pass=3' in done.stdout


def test_pyargs_target_from_another_directory(project):
    done = _run(project.parent / 'elsewhere', '--pyargs', 'isopkg',
                PYTHONPATH=str(project))
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'pass=3' in done.stdout


def test_select_by_keyword(project):
    done = _run(project, 'isopkg/tests/test_sample.py', '-k', 'method')
    assert done.returncode == 0, done.stdout + done.stderr
    assert 'pass=1' in done.stdout
