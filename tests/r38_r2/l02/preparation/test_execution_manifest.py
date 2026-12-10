import copy
from pathlib import Path
import tempfile
import unittest
import torch
from training_ledger import canonical,sha,TrainingLedger
from execution_manifest import compile_manifest,bind_eval
from eval_ledger import EvalLedger
from segment_train import run_segment
from candidate_forward import Candidate
from matched_loop import WindowAdapter
from test_packed_loss import setup,decode
from packed_loss import make_loss
from packed_generate import generate
import io


def fixture():
    fit={g:dict(group=g,role='fit',direction=d,ids=[1,2,3],start=1) for g,d in [('f1','zh-my'),('f2','my-zh')]}
    schedules=[[dict(group=g,row_sha256=sha(canonical(r))) for g,r in fit.items()]]
    ev={str(i):dict(group=str(i),role=r,direction=d,ids=[1,2],reference='fixture') for i,(r,d) in enumerate((('calibration','zh-my'),('calibration','my-zh'),('selection','zh-my'),('selection','my-zh')))}
    receipt=dict(disposition='POSITIVE_L01',requests_reconciled=192,semantic_review='PASS',both_directions=True,baseline=dict(arm='L15_18_LOOP',window=[15,18],rank=4,visits=2,checkpoint_sha256='a'*64,fit_sha256=sha(canonical(fit)),eval_sha256=sha(canonical(ev))))
    plan=dict(receipt_sha256=sha(canonical(receipt)),checkpoint_sha256='a'*64,window=[15,18],schedule_sha256=sha(canonical(schedules)),candidates=[dict(axis='state',rank=4,visits=2)])
    return receipt,sha(canonical(receipt)),plan,fit,schedules,ev


class Tests(unittest.TestCase):
    def test_axes_and_budgets(self):
        args=list(fixture());args[2]['candidates'] += [dict(axis='rank',rank=16,visits=2),dict(axis='depth',rank=4,visits=3)]
        m=compile_manifest(*args);self.assertEqual(m['totals'],dict(arms=6,updates=6,requests=24));self.assertEqual(len(m['pairs']),3)
        args[2]['candidates'][0]['visits']=3
        with self.assertRaises(ValueError):compile_manifest(*args)
    def test_bundle_drift(self):
        for index in (3,4,5):
            args=list(fixture())
            if index==3:args[3]['f1']['ids'][0]=99
            elif index==4:args[4][0].reverse()
            else:args[5]['0']['reference']='changed'
            with self.assertRaises(ValueError):compile_manifest(*args)
    def test_end_to_end(self):
        args=fixture();manifest=compile_manifest(*args);fit,schedules,ev=args[3:];m,a,_,_=setup();m.eval();training={}
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for arm,cfg in manifest['arms'].items():
                c=Candidate(WindowAdapter,a.state_dict(),**cfg);o=torch.optim.AdamW(c.parameters(),lr=.001,weight_decay=0)
                l=TrainingLedger(root/arm,dict(manifest_sha256=sha(canonical(manifest)),arm=arm),manifest['schedule'],create=True)
                run_segment(l,m,c,o,schedules,fit,make_loss(decode,(15,18),width=8,vocab=17),updates=1);training[arm]=l
            p=bind_eval(manifest,training);l=EvalLedger(root/'eval',p,sha(canonical(p)),create=True)
            def invoke(arm,ck,ids):
                c=Candidate(WindowAdapter,a.state_dict(),**manifest['arms'][arm]);c.load_state_dict(torch.load(io.BytesIO(ck),weights_only=True)['adapter']);c.eval()
                out=generate(m,c,decode,(15,18),ids,n_predict=2,eos=0,context_limit=8,width=8,vocab=17)
                return dict(**out,text='fixture')
            for _ in range(manifest['totals']['requests']):l.run_next(training,ev,invoke,lambda h,r:0.)
            self.assertEqual(len(l.scan()[0]),8)
            with self.assertRaises(ValueError):bind_eval(manifest,{'wrong':next(iter(training.values()))})

if __name__=='__main__':unittest.main()
