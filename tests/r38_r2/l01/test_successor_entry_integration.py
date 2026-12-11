"""CPU integration using the exact inherited V3 receipt primitives.

Stage the three independently pinned V3 modules beside these tests. Scientific
greedy outputs, resource admission, lease invocation and GitHub POST are fixtures.
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
from successor_boundary import Boundary, canonical, digest, DEADLINE
from successor_journal import Journal
from successor_loop import run_remaining
from successor_backend import SourceBackend
from segments import Segments, read, write, sha
from receipt_binding import file_hash, manifest, verify
from grouped_continuation import run_group, reconcile, WALL_CAP
import successor_entry as entry


class EntryTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.code=Path(tmp.name)
        for f in entry.FILES:(self.code/f).write_text(f)
        self.patches=[patch.object(entry,'CODE',self.code),patch.object(entry,'__file__',str(self.code/'successor_entry.py')),
                      patch.object(entry.time,'time',return_value=DEADLINE-20000)]
        for x in self.patches:x.start();self.addCleanup(x.stop)
        common=dict(training_seal='train',resource_plan_sha256='plan',runtime_sha256='runtime',
            lease_sha256='lease',metric_sha256='metric',metric_metadata_sha256='metadata',
            math_flags={},resource_policy='policy')
        self.old=common|dict(files=entry.V3_FILES)
        self.a=common|entry.EXPECTED|entry.PINS|dict(schema='r38-r2-l01-grouped-recovery/v4',
            prior_admission=entry.PRIOR_ID,owner_id=entry.OWNER_ID,design_id=entry.DESIGN_ID,
            head='h',tree='t',review_id=1,jit_id=2,files={f:file_hash(self.code/f) for f in entry.FILES})
        self.receipts={entry.OWNER_ID:'OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_ONE_SUCCESSOR_OWNER_AUTHORIZATION\nOWNER_AUTHORIZATION_RECORDED_IMPLEMENTATION_REVIEW_PENDING',
            entry.DESIGN_ID:'VERDICT=ACCEPT_SCOPED\nBOUNDED_SUCCESSOR_DESIGN=ACCEPT_SCOPED_ONE_SUCCESSOR_ONLY',
            1:entry.REVIEW_LABEL+'\nROLE=INDEPENDENT_NON_IMPLEMENTER\nVERDICT=ACCEPT_SCOPED\nEXACT_HEAD=h\nEXACT_TREE=t',
            2:entry.JIT_LABEL+'\nSTATUS=PASS_SCOPED_SOURCE_CURRENTNESS_JIT\nEXACT_HEAD=h\nEXACT_TREE=t'}
        for k,i in [('owner',entry.OWNER_ID),('design',entry.DESIGN_ID),('review',1),('jit',2)]:
            self.a[k+'_body_sha256']=digest(self.receipts[i].encode())
        self.base=SimpleNamespace(comment=lambda i:self.receipts[i],branch=lambda _: 'h',api=lambda _: {'tree':{'sha':'t'}})
        self.v=SimpleNamespace(base=self.base,admit=lambda _:self.old)
    def check(self):
        self.receipts[9]=entry.LABEL+json.dumps(self.a)
        return entry.check_admission(self.v,9,entry.PLAN_CANONICAL)
    def test_exact(self): self.assertEqual(self.check()[0],self.a)
    def test_budget_drift(self):
        self.a['segment_cap']=640
        with self.assertRaises(ValueError):self.check()
    def test_owner_receipt_drift(self):
        self.receipts[entry.OWNER_ID]+=' edited'
        with self.assertRaises(ValueError):self.check()
    def test_review_not_pass(self):
        self.receipts[1]=self.receipts[1].replace('ACCEPT_SCOPED','HOLD')
        self.a['review_body_sha256']=digest(self.receipts[1].encode())
        with self.assertRaises(ValueError):self.check()
    def test_jit_not_pass(self):
        self.receipts[2]=self.receipts[2].replace('PASS_SCOPED_SOURCE_CURRENTNESS_JIT','HOLD')
        self.a['jit_body_sha256']=digest(self.receipts[2].encode())
        with self.assertRaises(ValueError):self.check()
    def test_code_drift(self):
        (self.code/'successor_worker.py').write_text('drift')
        with self.assertRaises(ValueError):self.check()
    def test_branch_drift(self):
        self.base.branch=lambda _:'other'
        with self.assertRaises(ValueError):self.check()


class BackendIntegration(unittest.TestCase):
    def test_complete_synthetic_panel(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        root=Path(tmp.name);stage=root/'stage';ops=root/'ops';stage.mkdir();ops.mkdir()
        ctrl=ops/'reference-formal-recovery-v4';out=stage/'reference-formal-recovery-v4'
        prompt=[1,2]; mem=dict(peak_allocated_mib=1.,peak_reserved_mib=2.)
        plan={'rows':[dict(index=i,prompt_tokens=2,lease_groups=[dict(segments=40,start_decision=0,
            end_decision_exclusive=640,max_segment_scenario_seconds=10.,scenario_seconds=100.)]) for i in range(1,193)]}
        identity=lambda r:dict(index=r['index'],prompt_ids_sha256=sha(prompt),routed_expert_visits_per_token=376)
        raw=canonical(dict(identity=identity(plan['rows'][65]),limit=640,eos=120025,vocab=120832,max_segment=16))
        lastbody='synthetic prior'; last=dict(comment=65,body_sha256=digest(lastbody.encode()),seal_sha256='b'*64)
        history=dict(request66=raw,identity66=identity(plan['rows'][65]),external=last,
            seals=[dict(lease='old'+str(i),segments=270 if i==0 else 0,actual_decisions=3890 if i==0 else 0) for i in range(65)])
        releases=[]; comments={65:lastbody}
        base=SimpleNamespace(OPS=ops,LEASE=root/'fixture-lease',PYTHON=root/'fixture-python',
            releases=lambda:releases,comment=comments.__getitem__,guard_idle=Mock(),snapshot=Mock())
        def terminal_check(seg,pin):
            t=read(seg.root.parent/'terminal.json');s=seg.state()
            assert file_hash(seg.root.parent/'terminal.json')==pin
            assert t['prediction_tokens']==s['tokens'] and t['stop']==s['stop']
            assert t['forward_routed_expert_calls']==s['calls']
        def external(cid,slot,z,prior):
            b='OUTPUT_LABEL=MT_PRUNING_R38_R2_L01_FORMAL_GROUP_RELEASE\n'+canonical(dict(admission=cid,slot=slot,
                previous_external=prior,seal_sha256=sha(z),seal=z)).decode()
            comments[slot]=b
            return dict(comment=slot,body_sha256=digest(b.encode()),seal_sha256=sha(z))
        v=SimpleNamespace(STAGE=stage,base=base,WAIT_CAP=1800,WALL_CAP=WALL_CAP,EOS=120025,
            METRIC_PIN='m'*64,Segments=Segments,identity=identity,read=read,write=write,sha=sha,
            file_hash=file_hash,manifest=manifest,verify=verify,reconcile=reconcile,
            terminal_check=terminal_check,external_seal=external,config=lambda:plan,
            host_check=Mock(),cpu_load=lambda:0.,wait_admissible=Mock(),progress=Mock())
        calls=[]
        def fake_lease(cmd,**kwargs):
            slot=int(cmd[-1]);d=ctrl/f'{slot:03}';a=read(d/'attempt.json')
            row=plan['rows'][a['index']-1];seg=Segments(out/f"{row['index']:03}"/'segments',identity(row),limit=640,eos=120025)
            lease='new'+str(slot);calls.append(slot)
            write(d/'worker-attempt.json',dict(attempt_sha256=sha(a),lease=lease))
            def greedy(ids,n,eos):return [5],'EOS',376*(2*len(ids)+1)
            result=run_group(seg,prompt,a['group'],greedy,lambda:mem,lambda:5000.,
                clock=lambda:1.,score=lambda _:10.,decode=lambda _:'fixture')
            t=result['terminal'];t['metric_sha256']=v.METRIC_PIN;write(seg.root.parent/'terminal.json',t)
            write(d/'worker.json',dict(attempt_sha256=sha(a),lease=lease,batch=a['batch'],
                manifest=result['manifest'],segments=result['segments'],terminal_sha256=file_hash(seg.root.parent/'terminal.json'),
                memory=mem,load_inclusive_seconds=1.,metric_sha256=v.METRIC_PIN))
            releases.append(dict(event='release',unit=lease,batch=a['batch'],project='mt-pruning-platform',kind='gpu',
                rc=0,tree_terminated=True,wall_ms=1000))
            return SimpleNamespace(returncode=0)
        with patch('successor_journal.metadata'),patch('successor_backend.METADATA_SHA',digest(raw)),patch('successor_backend.LAST_EXTERNAL',last),patch('successor_backend.verify_v3_history',return_value=history),patch('successor_backend.subprocess.run',side_effect=fake_lease),patch('successor_backend.time.time',return_value=DEADLINE-20000):
            j=Journal(ctrl,raw,identity(plan['rows'][65]),admission_sha='a'*64)
            b=SourceBackend(v,j,history,9,lambda *_:'a'*64,lambda:30890)
            s=run_remaining(j,plan,plan_pin=digest(canonical(plan)),backend=b,elapsed=lambda:30890,now=lambda:DEADLINE-20000)
            self.assertEqual((s.completed,s.reserved_requests,s.leases,s.segments,s.decisions),(192,193,193,397,4144))
            self.assertEqual(calls,list(range(67,194)))
            self.assertEqual(len(releases),127)
            self.assertEqual((out/'066/segments/request.json').read_bytes(),raw)
            # Final replay rejects altered on-disk terminal bytes, not just counts.
            t=out/'192/terminal.json';t.write_bytes(t.read_bytes()+b' ')
            with self.assertRaises(AssertionError):b.final_reconcile(s)


if __name__=='__main__':unittest.main()
