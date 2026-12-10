"""Prepared matched evaluation ledger; trusted private single writer only."""
import json
import re
from pathlib import Path
from training_ledger import canonical, exclusive, sha, sync_dir


def valid_sha(x):
    return isinstance(x, str) and re.fullmatch('[0-9a-f]{64}', x) is not None


class EvalLedger:
    def __init__(self, root, plan, expected_sha, *, create=False):
        self.root = Path(root)
        raw = canonical(plan)
        if sha(raw) != expected_sha:
            raise ValueError('plan digest')
        self.plan = json.loads(raw)
        self.identity = expected_sha
        arms, groups = self.plan['arms'], self.plan['groups']
        if not 2 <= len(arms) <= 6 or any(set(a) != {'ledger_identity','checkpoint_sha256'} or not all(valid_sha(v) for v in a.values()) for a in arms.values()):
            raise ValueError('arm bindings')
        if not groups or len(arms)*len(groups)>768:
            raise ValueError('request budget')
        fit = self.plan['fit_groups']
        if len(set(fit)) != len(fit) or set(groups)&set(fit):
            raise ValueError('fit/eval overlap')
        for p in groups.values():
            if set(p)!= {'role','direction','row_sha256'} or p['role'] not in ('calibration','selection') or p['direction'] not in ('zh-my','my-zh') or not valid_sha(p['row_sha256']):
                raise ValueError('evaluation role or row pin')
        for role in ('calibration','selection'):
            counts=[sum(p['role']==role and p['direction']==d for p in groups.values()) for d in ('zh-my','my-zh')]
            if not counts[0] or counts[0]!=counts[1]:
                raise ValueError('balanced role panel')
        self.order=tuple((a,g) for role in ('calibration','selection') for g in sorted(groups) if groups[g]['role']==role for a in sorted(arms))
        if create:
            self.root.mkdir(mode=0o700);sync_dir(self.root.parent)
            exclusive(self.root/'plan.json',raw)
        if (self.root/'plan.json').read_bytes()!=raw:
            raise ValueError('ledger plan drift')

    def scan(self):
        if sha((self.root/'plan.json').read_bytes())!=self.identity:
            raise ValueError('ledger plan drift')
        entries={p.name for p in self.root.iterdir()}-{'plan.json'}
        done=[];previous=self.identity
        for i,(arm,group) in enumerate(self.order,1):
            name=f'{i:04d}'
            if name not in entries:break
            entries.remove(name);folder=self.root/name
            if not folder.is_dir() or {p.name for p in folder.iterdir()}!={'attempt.json','private.json','result.json'}:
                raise ValueError('incomplete consumed request: HOLD')
            a=self.attempt(i,arm,group,previous);raw=(folder/'result.json').read_bytes();r=json.loads(raw)
            if (folder/'attempt.json').read_bytes()!=a or r.get('attempt_sha256')!=sha(a) or r.get('private_sha256')!=sha((folder/'private.json').read_bytes()):
                raise ValueError('receipt binding')
            previous=sha(raw);done.append(r)
        if entries:raise ValueError('noncontiguous requests')
        return done,previous

    def attempt(self,i,arm,group,previous):
        return canonical(dict(plan_sha256=self.identity,index=i,arm=arm,group=group,previous=previous,**self.plan['groups'][group],**self.plan['arms'][arm]))

    def run_next(self, training, rows, generate, score):
        # Require every exact training arm to have a sealed terminal checkpoint.
        if set(training)!=set(self.plan['arms']):raise ValueError('training arm coverage')
        for arm,l in training.items():
            p=self.plan['arms'][arm];done,_=l.scan()
            if l.identity!=p['ledger_identity'] or len(done)!=len(l.schedule) or done[-1]['checkpoint_sha256']!=p['checkpoint_sha256']:
                raise ValueError('training not complete or wrong checkpoint')
        done,previous=self.scan();i=len(done)+1
        if i>len(self.order):raise ValueError('request budget exhausted')
        arm,group=self.order[i-1];p=self.plan['groups'][group]
        row=json.loads(canonical(rows[group]))
        if set(row)!={'group','role','direction','ids','reference'} or row['group']!=group or row['role']!=p['role'] or row['direction']!=p['direction'] or sha(canonical(row))!=p['row_sha256']:
            raise ValueError('evaluation row binding')
        if not isinstance(row['ids'],list) or not row['ids'] or any(type(x) is not int or x<0 for x in row['ids']) or not isinstance(row['reference'],str) or not row['reference']:
            raise ValueError('evaluation row content')
        l=training[arm];ck=(l.root/f'{len(l.schedule):04d}'/'checkpoint.pt').read_bytes()
        if sha(ck)!=self.plan['arms'][arm]['checkpoint_sha256']:raise ValueError('checkpoint drift')
        folder=self.root/f'{i:04d}';folder.mkdir(mode=0o700);sync_dir(self.root)
        a=self.attempt(i,arm,group,previous);exclusive(folder/'attempt.json',a)
        # The callback receives sealed checkpoint bytes and prompt, never the reference.
        pred=generate(arm,ck,row['ids'])
        if set(pred)!={'tokens','text','stop','decisions','routed_expert_calls'} or not isinstance(pred['text'],str) or not isinstance(pred['tokens'],list) or any(type(t) is not int or t<0 for t in pred['tokens']) or pred['stop'] not in ('EOS','LENGTH') or type(pred['decisions']) is not int or pred['decisions']!=len(pred['tokens'])+int(pred['stop']=='EOS') or pred['decisions']<1 or type(pred['routed_expert_calls']) is not int or pred['routed_expert_calls']<0:
            raise ValueError('prediction contract')
        metric=score(pred['text'],row['reference'])
        if type(metric) not in (float,int) or not 0<=metric<=100:raise ValueError('score range')
        private=canonical(pred);r=dict(index=i,arm=arm,group=group,role=p['role'],direction=p['direction'],attempt_sha256=sha(a),private_sha256=sha(private),score=metric,stop=pred['stop'],decisions=pred['decisions'],routed_expert_calls=pred['routed_expert_calls'],semantic='PENDING_INDEPENDENT_REVIEW')
        receipt=canonical(r);exclusive(folder/'private.json',private);exclusive(folder/'result.json',receipt)
        return r
