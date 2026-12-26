"""Check an installed ANUGA wheel: python check_wheel.py

Run by python-publish-pypi.yml in an environment that holds only the wheel and
what pip installed with it, so that a library missing from the wheel shows
here and not at a user's. Loads every compiled module, then runs a small dam
break in both compute modes and checks that no water is lost.
"""

import importlib
import os
import re
import subprocess
import sys
import tempfile
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import distribution
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')

import numpy as np

import anuga

ROOT = Path(anuga.__file__).resolve().parent


def load_compiled_modules():
    """Import every compiled module in the package; return how many."""
    names = set()
    for path in ROOT.rglob('*'):
        for suffix in EXTENSION_SUFFIXES:
            if path.name.endswith(suffix):
                parts = path.relative_to(ROOT.parent).parts
                names.add('.'.join(parts[:-1] + (path.name[:-len(suffix)],)))
                break
    for name in sorted(names):
        importlib.import_module(name)
    return len(names)


def check_openmp_library():
    """On Linux, check that OpenMP comes from the environment, not the system.

    The build machines have a libgomp of their own; a user's may not.
    """
    maps = Path('/proc/self/maps')
    if not maps.exists():
        return
    paths = {line.split(maxsplit=5)[5] for line in maps.read_text().splitlines()
             if 'libgomp' in line}
    outside = [p for p in paths if not Path(p).is_relative_to(ROOT.parent)]
    assert paths and not outside, f'libgomp is not from the wheel: {outside}'
    print(f'libgomp: {", ".join(sorted(Path(p).name for p in paths))}')


def check_macos_version():
    """On macOS, check that no library needs a newer macOS than the wheel's tag."""
    if sys.platform != 'darwin':
        return
    tags = [line.split()[1] for line in distribution('anuga').read_text('WHEEL').splitlines()
            if line.startswith('Tag:')]
    target = min(tuple(map(int, re.search(r'macosx_(\d+)_(\d+)_', t).groups())) for t in tags)
    libraries = [p for p in ROOT.rglob('*') if p.suffix in ('.so', '.dylib') and p.is_file()]
    for path in libraries:
        out = subprocess.run(['otool', '-l', str(path)], check=True,
                             capture_output=True, text=True).stdout
        found = re.search(r'\bminos (\d+)\.(\d+)', out)
        assert found, f'{path.name}: no minimum macOS version'
        needs = tuple(map(int, found.groups()))
        assert needs <= target, f'{path.name} needs macOS {needs}, the tag says {target}'
    print(f'{len(libraries)} libraries run on macOS {target[0]}.{target[1]} or later')


def dam_break(mode):
    """Run a closed dam break for 5 s; return the stage at the centroids."""
    domain = anuga.create_domain_from_regions(
        [[0, 0], [20, 0], [20, 10], [0, 10]],
        boundary_tags={'wall': [0, 1, 2, 3]},
        maximum_triangle_area=0.5,
        mesh_filename=f'{mode}.msh')
    domain.set_name(mode)
    domain.set_compute_mode(mode)
    domain.set_quantity('elevation', 0.0)
    domain.set_quantity('friction', 0.03)
    domain.set_quantity('stage', lambda x, y: np.where(x < 10, 2.0, 0.5))
    domain.set_boundary({'wall': anuga.Reflective_boundary(domain)})

    before = domain.get_water_volume()
    for _ in domain.evolve(yieldstep=1.0, finaltime=5.0):
        pass
    after = domain.get_water_volume()
    assert abs(after - before) < 1e-9 * before, (
        f'{mode}: volume went from {before} to {after} m^3')

    stage = domain.quantities['stage'].centroid_values.copy()
    assert np.isfinite(stage).all(), f'{mode}: stage is not finite'
    assert stage.max() < 1.99, f'{mode}: the dam did not break'
    assert Path(f'{mode}.sww').stat().st_size > 0
    print(f'{mode}: {len(stage)} triangles, volume {after:.6f} m^3')
    return stage


def main():
    assert 'site-packages' in ROOT.parts, f'not an installed wheel: {ROOT}'
    print(f'anuga {anuga.__version__}, Python {sys.version.split()[0]}, {ROOT}')

    count = load_compiled_modules()
    assert count > 0, 'no compiled modules in the wheel'
    print(f'{count} compiled modules load')
    check_openmp_library()
    check_macos_version()

    home = os.getcwd()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        os.chdir(tmp)
        try:
            legacy, unified = dam_break('legacy'), dam_break('unified')
        finally:
            os.chdir(home)
    difference = abs(legacy - unified).max()
    assert difference < 1e-6, f'the compute modes differ by {difference} m'
    print(f'the compute modes agree to {difference:.1e} m')


if __name__ == '__main__':
    main()
