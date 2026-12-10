import sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
import grouped_recovery as d
class RecoveryTest(unittest.TestCase):
    def test_history_roots_separate_and_budget(self):
        self.assertEqual(d.segment_dir({'index':11,'arm':'FUSION_OFF'}).root.parent.parent,d.OLD_OUT)
        self.assertEqual(d.segment_dir({'index':12,'arm':'FUSION_OFF'}).root.parent.parent,d.OUT)
        self.assertEqual(d.ORIGINAL_DEADLINE,1797510014.8991466)
        d.budget(d.OLD_WALL,12,12,13,163,completed=11)
        with self.assertRaises(ValueError):d.budget(d.OLD_WALL,204,12,13,163,completed=11)
    def test_wait_busy_then_idle_no_reservation(self):
        t=[0]
        def sleep(n):t[0]+=n
        with patch.object(d.base,'guard_idle'),patch.object(d,'host_check'),patch.object(d,'cpu_load',side_effect=[16.93,6.,5.9]),patch.object(d.time,'time',return_value=d.ORIGINAL_DEADLINE-20000):
            n=d.wait_admissible(lambda:d.OLD_WALL+t[0],12,12,13,163,11,d.ORIGINAL_DEADLINE,clock=lambda:t[0],sleep=sleep)
        self.assertEqual(n,60)
    def test_wait_deadline_shared_and_absolute(self):
        t=[0]
        def sleep(n):t[0]+=n
        with patch.object(d.base,'guard_idle'),patch.object(d,'host_check'),patch.object(d,'cpu_load',return_value=20.),patch.object(d.time,'time',return_value=d.ORIGINAL_DEADLINE-20000):
            with self.assertRaises(ValueError):d.wait_admissible(lambda:d.OLD_WALL+t[0],12,12,13,163,11,d.ORIGINAL_DEADLINE,clock=lambda:t[0],sleep=sleep,wait_deadline=60)
        self.assertEqual(t[0],60)
        with patch.object(d.time,'time',return_value=d.ORIGINAL_DEADLINE-100):
            with self.assertRaises(ValueError):d.wait_admissible(lambda:d.OLD_WALL,12,12,13,163,11,d.ORIGINAL_DEADLINE)
    def test_historical_pin_rejects_drift(self):
        with patch.object(d,'file_hash',return_value='0'*64):
            with self.assertRaises(ValueError):d.inherited({})
    def test_no_unapproved_dispatch(self):
        with patch.object(d.base,'comment',return_value='VERDICT=ACCEPT_SCOPED'):
            with self.assertRaises(ValueError):d.admit(1)
