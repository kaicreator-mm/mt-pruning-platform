import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts/r38_r2/l01/reference_eval'))
from segments import Segments,sha,read,MAX_SEGMENT
class TestSegments(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)/'req';self.prompt=[1,2,3];self.eos=99
        self.identity=dict(arm='fixture',request='fixture',prompt_ids_sha256=sha(self.prompt),checkpoint='fixture')
        self.calls=0
    def tearDown(self):self.tmp.cleanup()
    def fake(self,prefix,cap,eos):
        out=[];calls=0
        for _ in range(cap):
            calls+=len(prefix)+len(out)
            if len(prefix)+len(out)>=38:return out,'EOS',calls
            out.append((sum(prefix+out)+len(prefix)+len(out))%97)
        return out,'LENGTH',calls
    def make(self,limit):
        s=Segments(self.root,self.identity,limit=limit,eos=self.eos);s.create();return s
    def execute(self,s):
        while s.state()['stop'] is None:
            s.run_next(self.prompt,self.fake,clock=lambda:0)
            s=Segments(self.root,self.identity,limit=s.limit,eos=self.eos)
        return s.state()
    def test_exact_full_prefix_eos(self):
        s=self.make(64);actual=self.execute(s);expected=self.fake(self.prompt,64,self.eos)
        self.assertEqual((actual['tokens'],actual['stop'],actual['calls']),expected)
        self.assertEqual(actual['segments'],3)
        with self.assertRaises(ValueError):s.run_next(self.prompt,self.fake,clock=lambda:0)
    def test_exact_length_cap(self):
        s=self.make(33);actual=self.execute(s);expected=self.fake(self.prompt,33,self.eos)
        self.assertEqual((actual['tokens'],actual['stop'],actual['calls']),expected)
        self.assertEqual(actual['segments'],3)
    def test_failure_consumed_no_retry(self):
        s=self.make(64)
        def fail(*args):raise RuntimeError('fixture interruption')
        with self.assertRaises(RuntimeError):s.run_next(self.prompt,fail,clock=lambda:0)
        self.assertTrue((self.root/'001.attempt.json').exists())
        with self.assertRaisesRegex(ValueError,'incomplete consumed'):s.run_next(self.prompt,self.fake,clock=lambda:0)
        with self.assertRaises(FileExistsError):s.create()
    def test_prompt_and_checkpoint_drift(self):
        s=self.make(64)
        with self.assertRaises(ValueError):s.run_next([4],self.fake,clock=lambda:0)
        self.assertFalse((self.root/'001.attempt.json').exists())
        bad=Segments(self.root,{**self.identity,'checkpoint':'other'},limit=64,eos=self.eos)
        with self.assertRaises(ValueError):bad.state()
    def test_future_and_modified_receipt(self):
        s=self.make(64);s.run_next(self.prompt,self.fake,clock=lambda:0)
        (self.root/'003.attempt.json').write_text('{}')
        with self.assertRaises(ValueError):s.state()
        (self.root/'003.attempt.json').unlink()
        p=self.root/'001.result.json';x=read(p);x['attempt_sha256']='changed';import json;p.write_text(json.dumps(x))
        with self.assertRaises(ValueError):s.state()
    def test_zero_token_eos(self):
        s=self.make(640);a=s.run_next(self.prompt,lambda *_:([],'EOS',3),clock=lambda:0)
        self.assertEqual(a['tokens'],[]);self.assertEqual(a['stop'],'EOS')
