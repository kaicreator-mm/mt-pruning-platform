import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,Mock
from successor_boundary import Boundary,canonical,digest,DEADLINE
from successor_journal import Journal
from successor_backend import SourceBackend
from successor_history import LAST_EXTERNAL


class Seg:
    def __init__(self,root,*a,**k):self.root=root
    def state(self):return dict(segments=0,stop=None,tokens=[])
    def create(self):self.root.mkdir();(self.root/'request.json').write_bytes(b'new')


class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        stage=Path(tmp.name)/'stage';ops=Path(tmp.name)/'ops';stage.mkdir();ops.mkdir()
        self.raw=b'fixture'; self.pin=digest(self.raw)
        for target,value in [('successor_journal.metadata',Mock()),('successor_backend.METADATA_SHA',self.pin)]:
            p=patch(target,value);p.start();self.addCleanup(p.stop)
        self.ctrl=ops/'reference-formal-recovery-v4';self.out=stage/'reference-formal-recovery-v4'
        self.j=Journal(self.ctrl,self.raw,{'index':66},admission_sha='a'*64)
        self.v=SimpleNamespace(STAGE=stage,base=SimpleNamespace(OPS=ops,snapshot=Mock(),comment=Mock(return_value='previous')),
            WAIT_CAP=1800,wait_admissible=Mock(),progress=Mock(),Segments=Seg,identity=lambda r:{'index':r['index']},EOS=120025,
            sha=lambda x:digest(canonical(x)),manifest=lambda s:dict(segment_count=0,stop=None,files={'request.json':self.pin}),
            verify=lambda *a,**k:dict(stop=None,tokens=[]))
        self.h=dict(seals=[{'lease':str(i)} for i in range(65)],external=LAST_EXTERNAL,request66=self.raw)
        self.a=Mock(return_value='a'*64);self.b=SourceBackend(self.v,self.j,self.h,100,self.a,lambda:30890)
        self.row=dict(index=66,prompt_tokens=10);self.g=dict(segments=1,start_decision=0,end_decision_exclusive=16)
    def test_import_exact(self):
        self.b.open_request(self.row,imported=True)
        self.assertEqual((self.out/'066/segments/request.json').read_bytes(),self.raw)
        with self.assertRaises(FileExistsError):self.b.open_request(self.row,imported=True)
    def test_metadata_drift(self):
        (self.ctrl/'imported-request-066.json').write_bytes(b'bad')
        with self.assertRaises(ValueError):self.b.open_request(self.row,imported=True)
    def test_shared_wait_deadline(self):
        self.b.guard(Boundary(),self.row,0);d=self.b.wait_deadline
        self.b.guard(Boundary(),self.row,0)
        self.assertEqual(self.b.wait_deadline,d)
        self.b.guard(Boundary(),self.row,1)
        self.assertEqual(self.b.wait_key,(66,1));self.assertEqual(self.v.base.snapshot.call_count,3)
    def test_authority_pin_drift(self):
        self.assertEqual(self.b.authority('p'),'a'*64)
        with self.assertRaises(ValueError):self.b.authority('q')
    def test_no_lease_without_reservation(self):
        self.b.open_request(self.row,imported=True)
        with patch('successor_backend.subprocess.run') as run:
            with self.assertRaises(ValueError):self.b.execute_reconciled(self.row,0,self.g,67,'a'*64)
            run.assert_not_called()
    def test_external_drift_before_lease(self):
        self.b.open_request(self.row,imported=True);self.b.authority('p')
        a=self.j.reserve(index=66,slot=67,planned_segments=1,planned_decisions=16,current_request_decisions=0,elapsed=30890,now=DEADLINE-20000)
        with patch('successor_backend.subprocess.run') as run:
            with self.assertRaises(ValueError):self.b.execute_reconciled(self.row,0,self.g,67,a)
            run.assert_not_called()
    def test_separate_root_never_reopened(self):
        with self.assertRaises(FileExistsError):SourceBackend(self.v,self.j,self.h,100,self.a,lambda:30890)

    def test_partial_group_does_not_project_incomplete_matched_group(self):
        from dataclasses import replace
        from grouped_continuation import progress
        self.b.elapsed=lambda:100000
        self.v.progress=Mock(side_effect=progress)
        row=dict(index=67,prompt_tokens=10)
        initial=replace(Boundary(),completed=66,reserved_requests=67,leases=132)
        self.b.guard(initial,row,0)
        partial=replace(initial,reserved_requests=68,leases=133,segments=278,
                        decisions=4018,request_decisions=128)
        self.assertGreaterEqual(384-partial.leases,192-partial.completed)
        with self.assertRaises(ValueError):progress(100000,133,66)
        self.b.guard(partial,row,1)
        self.v.progress.assert_called_once_with(100000,132,66)
        self.assertEqual(self.v.wait_admissible.call_count,2)
        self.assertEqual(self.v.base.snapshot.call_count,2)

    def test_new_matched_group_overprojection_still_holds(self):
        from dataclasses import replace
        from grouped_continuation import progress
        self.b.elapsed=lambda:100000
        self.v.progress=Mock(side_effect=progress)
        state=replace(Boundary(),completed=72,reserved_requests=73,leases=145)
        self.assertGreaterEqual(384-state.leases,192-state.completed)
        with self.assertRaises(ValueError):
            self.b.guard(state,dict(index=73,prompt_tokens=10),0)
        self.v.progress.assert_called_once_with(100000,145,72)
        self.v.wait_admissible.assert_called_once()
        self.v.base.snapshot.assert_not_called()

if __name__=='__main__':unittest.main()
