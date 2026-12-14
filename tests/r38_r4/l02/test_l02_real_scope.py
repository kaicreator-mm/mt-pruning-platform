import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/r38_r4/l02'))

import l02_real_worker


class RealDataScopeTests(unittest.TestCase):
    def test_alt110_owner_reauthorization_is_explicit_and_scoped(self):
        self.assertIs(l02_real_worker.ALT110_NEW_TRAINING_ADMITTED, True)
        self.assertEqual(
            l02_real_worker.require_current_data_scope(),
            'OWNER_20261215_USE_ALT_DATA_FINE_TUNE_L02_CORE_LIMITED')


if __name__ == '__main__':
    unittest.main()
