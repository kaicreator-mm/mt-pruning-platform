"""R39-DENSE-R1: every experience record holds its seventeen fields and is written from the receipts."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common  # noqa: E402
import r39_experience as experience  # noqa: E402


class Records(unittest.TestCase):
    def test_seventeen_fields_and_a_scope(self):
        self.assertEqual(len(experience.FIELDS), 17)
        self.assertEqual(experience.missing({'scope': 'x'}), list(experience.FIELDS))
        self.assertEqual(experience.missing(dict.fromkeys(experience.FIELDS, 0)), ['scope'])
        self.assertEqual(experience.missing(dict(dict.fromkeys(experience.FIELDS, 'v'), scope='s')), [])

    def test_the_emitted_record_is_one_quoted_scalar_per_line(self):
        record = dict(dict.fromkeys(experience.FIELDS, 'a "quoted" value\nwith a line break and 缅甸语'), scope='s')
        record['actual_training_updates'] = 3
        record['positive_findings'] = ['one', 'two']
        lines = experience.emit(record).splitlines()
        self.assertEqual([l.split(':')[0] for l in lines[:1]], ['experiment_id'])
        self.assertEqual([l for l in lines if l.startswith('  - ')], ['  - "one"', '  - "two"'])
        self.assertIn('actual_training_updates: 3', lines)
        for line in lines:
            if line.endswith(':') or line.startswith('  - '):
                continue
            field, scalar = line.split(': ', 1)
            value = json.loads(scalar)
            self.assertTrue(isinstance(value, (str, int)))
        with self.assertRaises(ValueError):
            experience.emit({'experiment_id': 'x'})

    def test_every_finished_node_yields_a_complete_record_from_its_receipt(self):
        tmp = tempfile.TemporaryDirectory()
        original = common.RESULTS
        common.RESULTS = Path(tmp.name)
        try:
            finished = [node for node in experience.RECORDS if (original / node / 'receipt.json').is_file()]
            self.assertTrue({'R00', 'D01', 'D02', 'D03', 'P02'} <= set(finished))
            for node in finished:                      # the receipts of the round, and a registered plan where a node has one
                (common.RESULTS / node).mkdir()
                (common.RESULTS / node / 'receipt.json').write_bytes((original / node / 'receipt.json').read_bytes())
                if (original / node / 'plan.json').is_file():
                    (common.RESULTS / node / 'plan.json').write_bytes((original / node / 'plan.json').read_bytes())
            for node in finished:                      # a builder waits for the receipt of its node
                record, path, digest = experience.write(node)
                self.assertEqual(experience.missing(record), [])
                self.assertEqual(common.sha256_file(path), digest)
                self.assertEqual(path.parent, common.RESULTS / node / 'experience')
                with self.assertRaises(FileExistsError):
                    experience.write(node)
        finally:
            common.RESULTS = original
        tmp.cleanup()


if __name__ == '__main__':
    unittest.main()
