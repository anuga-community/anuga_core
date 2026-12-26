"""Check that .zenodo.json agrees with CITATION.cff.

Zenodo describes each release from .zenodo.json and then ignores CITATION.cff,
which GitHub's "Cite this repository" button reads. Run by lint.yml from the
top of the repository; needs pyyaml.
"""
import json
import sys

import yaml

from zenodo_validation_reports import creators_from_citation

with open('.zenodo.json', encoding='utf-8') as f:
    zenodo = json.load(f)
with open('CITATION.cff', encoding='utf-8') as f:
    citation = yaml.safe_load(f)

expected = {
    'title': citation['title'],
    'creators': creators_from_citation('CITATION.cff'),
    'license': citation['license'],
    'keywords': citation['keywords'],
}
errors = [f'{key}: .zenodo.json has {zenodo.get(key)!r}, CITATION.cff has {value!r}'
          for key, value in expected.items() if zenodo.get(key) != value]
# Zenodo takes these from the release itself; here they would only go stale.
errors += [f'{key}: leave it out of .zenodo.json' for key in ('version', 'publication_date')
           if key in zenodo]
if errors:
    sys.exit('\n'.join(errors))
print('.zenodo.json agrees with CITATION.cff')
