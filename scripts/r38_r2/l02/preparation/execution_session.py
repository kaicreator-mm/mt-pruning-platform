"""Local single-writer L02 execution composition; does not authorize or load GPU."""
import io
import math
from pathlib import Path
import torch
from candidate_forward import Candidate
from execution_manifest import bind_eval
from eval_ledger import EvalLedger
from packed_generate import generate
from packed_loss import make_loss
from runtime_binding import restore_l01_adapter, require_sha
from segment_train import run_segment, pinned_rows
from training_ledger import TrainingLedger, canonical, exclusive, sha, sync_dir


class ExecutionSession:
    def __init__(self, root, manifest, manifest_sha, settings, settings_sha, checkpoint,
                 model, adapter_factory, decode, tokenizer_decode, *, create=False):
        if sha(canonical(manifest)) != manifest_sha or sha(canonical(settings)) != settings_sha:
            raise ValueError('execution identity')
        if set(settings) != {'predecessor_plan_sha256','model_sha256','lr','seed','vocab','n_predict','eos','context_limit'}:
            raise ValueError('settings schema')
        require_sha(settings['model_sha256'])
        if type(settings['lr']) not in (int,float) or not math.isfinite(settings['lr']) or settings['lr'] <= 0:
            raise ValueError('learning rate')
        if type(settings['seed']) is not int or not 0 <= settings['seed'] < 2**32:
            raise ValueError('seed')
        v,n,e,limit=(settings[k] for k in ('vocab','n_predict','eos','context_limit'))
        if any(type(x) is not int for x in (v,n,e,limit)) or v<2 or n<1 or not 0<=e<v or limit<=n:
            raise ValueError('generation settings')
        self.root=Path(root);self.manifest=manifest;self.manifest_sha=manifest_sha
        self.settings=settings;self.settings_sha=settings_sha
        self.window=tuple(manifest['window']);self.model=model.eval()
        self.factory=adapter_factory;self.decode=decode;self.tokenizer_decode=tokenizer_decode
        arm={(3,3):'L3_LOOP',(15,18):'L15_18_LOOP'}.get(self.window)
        if arm is None:raise ValueError('window')
        self.state=restore_l01_adapter(checkpoint,checkpoint_sha=manifest['checkpoint_sha256'],plan_sha=settings['predecessor_plan_sha256'],arm=arm,update=22)
        self.header=canonical(dict(manifest_sha256=manifest_sha,settings_sha256=settings_sha))
        if create:
            self.root.mkdir(mode=0o700);sync_dir(self.root.parent)
            exclusive(self.root/'session.json',self.header)
        self.check_identity()

    def check_identity(self):
        if (self.root/'session.json').read_bytes()!=self.header or sha(canonical(self.manifest))!=self.manifest_sha or sha(canonical(self.settings))!=self.settings_sha:
            raise ValueError('session identity drift')

    def candidate(self, arm):
        return Candidate(self.factory,self.state,seed=self.settings['seed'],**self.manifest['arms'][arm]).to(self.model.emb.device)

    def ledger(self, arm, *, create=False):
        if arm not in self.manifest['arms']:raise ValueError('unknown arm')
        return TrainingLedger(self.root/arm,dict(manifest_sha256=self.manifest_sha,arm=arm),self.manifest['schedule'],create=create)

    def train(self, arm, schedules, fit, *, updates, check_resource):
        self.check_identity()
        if arm not in self.manifest['arms']:raise ValueError('unknown arm')
        if tuple(sha(canonical(s)) for s in schedules)!=tuple(self.manifest['schedule']):raise ValueError('schedule drift')
        if sorted(fit)!=self.manifest['fit_groups']:raise ValueError('fit group drift')
        for s in schedules:
            for r in pinned_rows(s,fit):
                if len(r['ids'])>self.settings['context_limit'] or max(r['ids'])>=self.settings['vocab']:
                    raise ValueError('fit context or vocabulary')
        check_resource()
        c=self.candidate(arm);o=torch.optim.AdamW(c.parameters(),lr=self.settings['lr'],weight_decay=0)
        l=self.ledger(arm,create=not (self.root/arm).exists())
        loss=make_loss(self.decode,self.window,width=2048,vocab=self.settings['vocab'])
        def checked_loss(m,c,row):
            check_resource();value=loss(m,c,row);check_resource();return value
        return run_segment(l,self.model,c,o,schedules,fit,checked_loss,updates=updates)

    def evaluate_next(self, rows, score, *, check_resource):
        self.check_identity()
        training={a:self.ledger(a) for a in self.manifest['arms']}
        p=bind_eval(self.manifest,training)
        if set(rows)!=set(p['groups']) or any(sha(canonical(r))!=p['groups'][g]['row_sha256'] for g,r in rows.items()):raise ValueError('evaluation bundle drift')
        s=self.settings
        if any(len(r['ids'])+s['n_predict']>s['context_limit'] or max(r['ids'])>=s['vocab'] for r in rows.values()):raise ValueError('evaluation context or vocabulary')
        check_resource()
        l=EvalLedger(self.root/'eval',p,sha(canonical(p)),create=not (self.root/'eval').exists())
        def invoke(arm,ck,ids):
            c=self.candidate(arm);state=torch.load(io.BytesIO(ck),map_location='cpu',weights_only=True)
            c.load_state_dict(state['adapter'],strict=True);c.eval()
            out=generate(self.model,c,self.decode,self.window,ids,n_predict=s['n_predict'],eos=s['eos'],context_limit=s['context_limit'],width=2048,vocab=s['vocab'],check_resource=check_resource)
            return dict(**out,text=self.tokenizer_decode(out['tokens']))
        return l.run_next(training,rows,invoke,score)
