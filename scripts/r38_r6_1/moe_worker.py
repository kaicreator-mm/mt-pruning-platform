"""R38-R6.1 grouped-MoE check wrapper.

The R5 worker file and its panel-pinned hash stay unchanged. Only this process redirects the
check to the R6.1 identity, which covers kv_generate's optional post-block hook.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / 'r38_r5' / 'b01', HERE.parent / 'r38_r4' / 'l02'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import b01_worker

MOECHECK_BATCH = 'r38-r6-1-moecheck-v1'
b01_worker.BATCHES['moecheck'] = MOECHECK_BATCH

if __name__ == '__main__':
    b01_worker.main()
