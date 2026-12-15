"""The nvc header guard in the top-level meson.build lists headers by hand.

Meson gives nvc no -MD/-MF, so ninja tracks no header dependencies for nvc
builds. The guard makes each listed header a reconfigure dependency and puts a
digest of them in every C compile command, so editing one rebuilds all C
objects (issue #563). A header missing from the list gets no such protection,
and nothing else would notice, so check the list against the headers on disk.

meson.build lives outside the installed package, so this skips unless run from
a source checkout.
"""

import re
from pathlib import Path

import pytest

import anuga

ROOT = Path(anuga.__file__).resolve().parents[1]
MESON_BUILD = ROOT / 'meson.build'

pytestmark = pytest.mark.skipif(not MESON_BUILD.is_file(),
                                reason='needs a source checkout')


def _guarded():
    block = re.search(r'nvc_guarded_headers = \[(.*?)\]',
                      MESON_BUILD.read_text(), re.S)
    assert block, 'nvc_guarded_headers not found in meson.build'
    return set(re.findall(r"'([^']+)'", block.group(1)))


def _on_disk():
    return {p.relative_to(ROOT).as_posix() for p in (ROOT / 'anuga').rglob('*.h')}


def test_every_header_is_guarded():
    missing = sorted(_on_disk() - _guarded())
    assert missing == [], 'add these to nvc_guarded_headers in meson.build: %s' % missing


def test_every_guarded_header_exists():
    assert sorted(_guarded() - _on_disk()) == []
