import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from successor_boundary import Boundary, canonical, digest, DEADLINE
from successor_journal import Journal
from successor_worker import bind_attempt, paths


class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        root=Path(tmp.name); stage=root/'stage';ops=root/'ops';stage.mkdir();ops.mkdir()
        self.v=SimpleNamespace(STAGE=stage,base=SimpleNamespace(OPS=ops),
            read=lambda p:json.loads(p.read_bytes()),sha=lambda o:digest(canonical(o)),
            identity=lambda r:{'index':r['index']},EOS=120025,
            Segments=lambda root,*a,**k:SimpleNamespace(root=root),
            verify=lambda *a,**k:dict(stop=None,tokens=[]))
        self.out,self.ctrl=paths(self.v);self.out.mkdir()
        with patch('successor_journal.metadata'):
            self.j=Journal(self.ctrl,b'fixture',{'index':66},admission_sha='a'*64)
        # Fixture entry pin differs deliberately from actual source metadata pin.
        self.patch=patch('successor_worker.METADATA_SHA',digest(b'fixture'));self.patch.start();self.addCleanup(self.patch.stop)
        self.d=self.ctrl/'067';self.d.mkdir();(self.out/'066/segments').mkdir(parents=True)
        self.g=dict(segments=4,start_decision=0,end_decision_exclusive=64)
        self.row=dict(index=66,prompt_tokens=10,lease_groups=[self.g]);self.p={'rows':[{}]*65+[self.row]}
        self.a=self.j.reserve(index=66,slot=67,planned_segments=4,planned_decisions=64,
            current_request_decisions=0,elapsed=30890,now=DEADLINE-20000)
        self.att=dict(slot=67,index=66,admission=100,batch='r38-r2-l01-formal-recovery-v4-067',
            group_index=0,group=self.g,prompt_tokens=10,outer_deadline_epoch=DEADLINE,
            identity_sha256=self.v.sha(self.v.identity(self.row)),journal_attempt_sha256=self.a,
            prior_manifest_sha256='c'*64)
        self.write_att();(self.d/'prior.json').write_bytes(canonical({}))
    def write_att(self): (self.d/'attempt.json').write_bytes(canonical(self.att))
    def bind(self): return bind_attempt(self.v,self.p,100,67,'a'*64)
    def test_valid(self):
        d,a,r,g,seg=self.bind();self.assertEqual((d,a,r,g,seg.root),(self.d,self.att,self.row,self.g,self.out/'066/segments'))
    def test_replay_marker(self):
        (self.d/'worker-attempt.json').touch()
        with self.assertRaises(ValueError):self.bind()
    def test_identity_drift(self):
        self.att['journal_attempt_sha256']='0'*64;self.write_att()
        with self.assertRaises(ValueError):self.bind()
    def test_wrong_prompt(self):
        self.att['prompt_tokens']=11;self.write_att()
        with self.assertRaises(ValueError):self.bind()
    def test_wrong_group(self):
        self.att['group']={'segments':2};self.write_att()
        with self.assertRaises(ValueError):self.bind()
    def test_prefix_drift(self):
        self.v.verify=lambda *a,**k:dict(stop=None,tokens=[1])
        with self.assertRaises(ValueError):self.bind()
    def test_wrong_slot(self):
        with self.assertRaises(ValueError):bind_attempt(self.v,self.p,100,66,'a'*64)

if __name__=='__main__':unittest.main()
