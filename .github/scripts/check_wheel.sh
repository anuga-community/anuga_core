#!/usr/bin/env bash
# Install a wheel as a user would, and check that it works:
#
#   check_wheel.sh <build environment> <python version> <wheel>
#
# The build environment is a conda environment, not active, with uv in it. It
# is moved out of the way for the check: the compiled modules can hold its path
# and would find there a library that is missing from the wheel. The check has
# a Python of its own (uv's), and only what pip installs with the wheel.
set -euo pipefail

build=$1 version=$2 wheel=$(realpath "$3")
script=$(realpath "$(dirname "$0")/check_wheel.py")

work=$(mktemp -d)
cp "$build"/bin/uv "$work"/uv 2>/dev/null || cp "$build"/Scripts/uv.exe "$work"/uv.exe

mv "$build" "$build.hidden"
trap 'cd /; mv "$build.hidden" "$build"' EXIT

cd "$work"      # away from the source folder, which holds another `anuga`
./uv venv --quiet --seed --managed-python --python "$version" env
python=env/bin/python
[ -e "$python" ] || python=env/Scripts/python.exe

"$python" -m pip install --quiet --disable-pip-version-check "$wheel"
"$python" "$script"
