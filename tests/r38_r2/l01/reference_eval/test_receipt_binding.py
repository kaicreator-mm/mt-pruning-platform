import sys,tempfile,unittest,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from segments import Segments,sha
from receipt_binding import manifest,verify
class TestBinding(unittest.TestCase):
    def test_edited_valid_tokens_and_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'req';p=[1,2,3];s=Segments(root,{'prompt_ids_sha256':sha(p),'request':'fixture'},limit=32,eos=99)
            s.create();s.run_next(p,lambda prefix,cap,eos:([4]*cap,'LENGTH',1),clock=lambda:0)
            m=manifest(s);pin=sha(m)
            self.assertEqual(verify(s,m,trusted_manifest_sha256=pin)['segments'],1)
            r=root/'001.result.json';x=json.loads(r.read_text());x['tokens'][0]=5;r.write_text(json.dumps(x))
            self.assertEqual(s.state()['tokens'][0],5)
            with self.assertRaises(ValueError):verify(s,m,trusted_manifest_sha256=pin)
            with self.assertRaises(ValueError):verify(s,manifest(s),trusted_manifest_sha256=pin)
    def test_terminal_and_request_binding(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'req';p=[1];s=Segments(root,{'prompt_ids_sha256':sha(p),'request':'fixture'},limit=32,eos=99)
            s.create();s.run_next(p,lambda *_:([],'EOS',1),clock=lambda:0)
            m=manifest(s);self.assertEqual(verify(s,m,trusted_manifest_sha256=sha(m))['stop'],'EOS')
            bad={**m,'segment_count':0}
            with self.assertRaises(ValueError):verify(s,bad,trusted_manifest_sha256=sha(m))
