import unittest,json
from refusal import classify,parse
RAW='{"time":"2026-12-11T10:54:42Z","event":"acquire_refused","holder":"r38-r3-el03-controller","batch":"r38-r3-el03-v2-46b5bf5-once","kind":"gpu","reasons":""GPU_BUSY_OR_UNKNOWN used=339MiB apps=1"","gpu_used_mib":339,"gpu_apps":1,"mt_units":"""","mt_procs":0,"load1":0.45}'
P=dict(worker_dir_absent=True,unit_inactive=True,main_pid=0,control_pid=0,history_complete=True)
OK='PREWORKER_RESOURCE_REFUSED_NO_REPLAY'; HOLD='HOLD_NO_REPLAY'
class Tests(unittest.TestCase):
    def run_case(self,**kw):
        return classify(**(dict(rc=75,batch='r38-r3-el03-v2-46b5bf5-once',holder='r38-r3-el03-controller',exact_batch_lines=[RAW],source_proof=P)|kw))
    def test_actual_archived(self): self.assertEqual(self.run_case(),OK)
    def test_valid_json(self): self.assertEqual(self.run_case(exact_batch_lines=[json.dumps(parse(RAW))]),OK)
    def test_duplicate_event(self): self.assertEqual(self.run_case(exact_batch_lines=[RAW,RAW]),HOLD)
    def test_acquire_release(self):
        for event in ('acquire','release'):
            with self.subTest(event=event): self.assertEqual(self.run_case(exact_batch_lines=[RAW.replace('acquire_refused',event)]),HOLD)
    def test_wrong_identity(self):
        for kw in (dict(batch='wrong'),dict(holder='wrong'),dict(exact_batch_lines=[RAW.replace('"gpu"','"cpu"')])):
            with self.subTest(kw=kw): self.assertEqual(self.run_case(**kw),HOLD)
    def test_non75(self): self.assertEqual(self.run_case(rc=0),HOLD)
    def test_no_worker_proof(self):
        for p in ({},P|{'worker_dir_absent':False},P|{'main_pid':1},P|{'history_complete':False},P|{'main_pid':False}):
            with self.subTest(p=p): self.assertEqual(self.run_case(source_proof=p),HOLD)
    def test_unknown_malformed(self): self.assertEqual(self.run_case(exact_batch_lines=[RAW.replace('"kind":"gpu"','"kind":""gpu""')]),HOLD)
    def test_duplicate_key(self): self.assertEqual(self.run_case(exact_batch_lines=[RAW.replace('"kind":"gpu"','"kind":"gpu","kind":"gpu"')]),HOLD)
    def test_ambiguous_history(self): self.assertEqual(self.run_case(exact_batch_lines=[RAW,'{"event":"acquire"}']),HOLD)
    def test_missing_history(self): self.assertEqual(self.run_case(exact_batch_lines=[]),HOLD)
if __name__=='__main__':unittest.main()
