import hashlib
from pathlib import Path
import tempfile
import unittest
import torch
from matched_loop import WindowAdapter
from candidate_forward import Candidate
from runtime_binding import verify_file,verify_runtime,restore_l01_adapter


def sha(data): return hashlib.sha256(data).hexdigest()


class Tests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.root=Path(self.t.name)
        self.a=WindowAdapter();self.path=self.root/'22.pt'
        self.ck=dict(plan_sha256='a'*64,arm='L15_18_LOOP',update=22,adapter=self.a.state_dict(),optimizer={'ignored':True})
        torch.save(self.ck,self.path)
    def tearDown(self):self.t.cleanup()
    def restore(self,**kw):
        args=dict(checkpoint_sha=sha(self.path.read_bytes()),plan_sha='a'*64,arm='L15_18_LOOP',update=22);args.update(kw)
        return restore_l01_adapter(self.path,**args)
    def test_artifact_digest_and_magic(self):
        p=self.root/'fixture.gguf';p.write_bytes(b'GGUFfixture')
        self.assertEqual(verify_file(p,sha(p.read_bytes()),expected_bytes=11,gguf=True)['bytes'],11)
        for kwargs in (dict(expected_bytes=12),dict(expected_bytes=True)):
            with self.assertRaises(ValueError):verify_file(p,sha(p.read_bytes()),**kwargs)
        with self.assertRaises(ValueError):verify_file(p,'0'*64)
        p.write_bytes(b'fake');
        with self.assertRaises(ValueError):verify_file(p,sha(p.read_bytes()),gguf=True)
    def test_exact_runtime_rejects_substitute(self):
        (self.root/'i61_gguf_model.py').write_text('fixture')
        with self.assertRaisesRegex(ValueError,'digest'):verify_runtime(self.root,{})
    def test_restore_and_lift(self):
        s=self.restore();self.assertEqual(set(s),{'A','B','g','b'})
        self.assertTrue(all(torch.equal(v,self.a.state_dict()[k]) for k,v in s.items()))
        c=Candidate(WindowAdapter,s,axis='rank',rank=16)
        self.assertTrue(torch.equal(c.adapter.A[:4],s['A']));self.assertTrue(torch.equal(c.adapter.B[:,:4],s['B']))
        self.assertEqual(torch.count_nonzero(c.adapter.B[:,4:]).item(),0)
    def test_reject_checkpoint_identity(self):
        for kwargs in (dict(checkpoint_sha='0'*64),dict(plan_sha='b'*64),dict(arm='L3_PAR'),dict(arm='L3_LOOP'),dict(update=21)):
            with self.assertRaises(ValueError):self.restore(**kwargs)
    def test_reject_wrong_state(self):
        self.ck['adapter']['A']=torch.ones(4,2048,dtype=torch.float16);torch.save(self.ck,self.path)
        with self.assertRaises(ValueError):self.restore()
        self.ck['adapter']['A']=torch.full((4,2048),float('nan'));torch.save(self.ck,self.path)
        with self.assertRaises(ValueError):self.restore()

if __name__=='__main__':unittest.main()
