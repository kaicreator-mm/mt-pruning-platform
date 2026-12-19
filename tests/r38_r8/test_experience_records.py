"""Every experience record committed under the results of the round is written once, with the
17 fields of the format and a scope, none of them empty, in the order of the format. Standard
library only: the flat document of r8_common.yaml_document is read here without a YAML library."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ('scripts/r38_r8', 'scripts/r38_r7', 'scripts/r38_r6_1', 'scripts/r38_r6/b01', 'scripts/r38_r5/b01',
           'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import r8_common  # noqa: E402

RECORDS = sorted((ROOT / 'docs/research/r38-r8/results').glob('*/experience/*.yaml'))


def read(path):
    """The flat document: a key and its value on a line, or a key and the lines of its list."""
    record, last = {}, None
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('  - '):
            record[last].append(json.loads(line[4:]))
        elif line and not line.startswith(' '):
            key, value = line.split(':', 1)
            last = key.strip()
            record[last] = json.loads(value.strip()) if value.strip() else []
    return record


class ExperienceRecordTests(unittest.TestCase):
    def test_every_committed_record_holds_the_fields_once_and_none_empty(self):
        self.assertTrue(RECORDS)
        ids = []
        for path in RECORDS:
            with self.subTest(record=str(path.relative_to(ROOT))):
                record = read(path)
                self.assertEqual(tuple(record), r8_common.EXPERIENCE_FIELDS)
                self.assertEqual([key for key, value in record.items() if r8_common.empty(value)], [])
                self.assertIn(record['experiment_id'], path.name)
                ids.append(record['experiment_id'])
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == '__main__':
    unittest.main()
