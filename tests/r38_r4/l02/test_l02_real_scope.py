import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/r38_r4/l02'))

import l02_real_worker


class RealDataScopeTests(unittest.TestCase):
    def test_alt110_new_training_is_fail_closed(self):
        self.assertIs(l02_real_worker.ALT110_NEW_TRAINING_ADMITTED, False)
        with self.assertRaisesRegex(RuntimeError, 'DATA_SCOPE_HOLD'):
            l02_real_worker.require_current_data_scope()


if __name__ == '__main__':
    unittest.main()
