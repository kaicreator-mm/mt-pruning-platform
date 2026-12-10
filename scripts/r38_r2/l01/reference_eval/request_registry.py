"""Reference-only request integration candidate. Private source state, no CLI.
The controller must supply a trusted prior manifest and actual lease releases.
No raw text or token export in manifests. No model or GPU dispatch here.
"""
import math
from pathlib import Path
from segments import Segments,sha,read,write,require,sync
from receipt_binding import manifest,file_hash
ROLES=('calibration','selection')
ARMS=('L3_LOOP','L3_PAR','L15_18_LOOP','L15_18_PAR','L3_RESIDUAL','FUSION_OFF')
def schedule(plan):
    require(plan['max_new_generation_requests']==192,'request budget drift')
    require(tuple(a['id'] for a in plan['arms'])==ARMS,'arm drift')
    require(set(plan['eval_roles'])==set(ROLES),'role drift')
    rows=[];groups=set()
    for role in ROLES:
        items=plan['eval_roles'][role]
        require(len(items)==16 and sum(x['direction']=='my-zh' for x in items)==8 and sum(x['direction']=='zh-my' for x in items)==8,'role balance')
        for q in items:
            require(q['group'] not in groups,'duplicate group')
            groups.add(q['group'])
            for arm in ARMS:
                rows.append(dict(index=len(rows)+1,arm=arm,group=q['group'],role=role,direction=q['direction'],request_sha256=q['request_sha256']))
    require(len(rows)==192,'registry cardinality')
    return rows
def validate_pins(pins):
    require(set(pins)=={'plan_sha256','role_sha256','base_sha256','checkpoint_sha256','runtime_sha256','decoder_sha256','tokenizer_sha256','reference_code_sha256'},'identity closure')
    require(all(isinstance(v,str) and len(v)==64 and all(c in '0123456789abcdef' for c in v) for v in pins.values()),'invalid pins')
def identity(row,prompt,pins):
    validate_pins(pins)
    require(isinstance(prompt,list) and 0<len(prompt)<=1408 and all(type(t)==int and 0<=t<120832 for t in prompt),'prompt token scope')
    return {**row,'prompt_ids_sha256':sha(prompt),'pins':pins}
def release_ok(receipt,releases):
    rows=[x for x in releases if x.get('unit')==receipt['lease'] and x.get('event')=='release']
    return len(rows)==1 and rows[0].get('batch')==receipt['batch'] and rows[0].get('project')=='mt-pruning-platform' and rows[0].get('rc')==0 and rows[0].get('tree_terminated') is True
class Registry:
    def __init__(self,root,plan,pin):
        self.root=root;self.rows=schedule(plan);self.plan_pin=pin
    def _dir(self,i):return self.root/f'{i:03}'
    def _seg(self,d):
        x=read(d/'segments/request.json')
        return Segments(d/'segments',x['identity'],limit=x['limit'],eos=x['eos'],vocab=x['vocab'])
    def snapshot(self,*,releases=None):
        if not self.root.exists():
            return dict(plan_sha256=self.plan_pin,requests=[],completed=0)
        entries=[];completed=0;common=None;checkpoints={};units=set();batches=set()
        dirs=sorted(self.root.iterdir())
        for i,d in enumerate(dirs,1):
            require(i<=192 and d==self._dir(i) and d.is_dir(),'noncanonical request registry')
            require(i==1 or entries[-1]['terminal_sha256'] is not None,'request before preceding terminal')
            s=self._seg(d);row=self.rows[i-1]
            require(all(s.identity.get(k)==v for k,v in row.items()),'request identity/order drift')
            pins=s.identity['pins'];validate_pins(pins)
            require(pins['plan_sha256']==self.plan_pin,'registry plan drift')
            shared={k:v for k,v in pins.items() if k!='checkpoint_sha256'}
            if common is None:common=shared
            require(shared==common,'cross-request runtime/code/role drift')
            require(checkpoints.setdefault(row['arm'],pins['checkpoint_sha256'])==pins['checkpoint_sha256'],'cross-request checkpoint drift')
            if row['arm']=='FUSION_OFF':require(pins['checkpoint_sha256']==pins['base_sha256'],'frozen baseline drift')
            require(s.limit==640 and s.eos==120025 and s.vocab==120832,'decoder cap drift')
            state=s.state();m=manifest(s)
            files={};allowed={'segments'}
            for n in range(1,state['segments']+1):
                a=d/f'{n:03}.lease-attempt.json';r=d/f'{n:03}.lease-result.json'
                allowed.update((a.name,r.name))
                require(a.is_file() and r.is_file(),'unreconciled lease segment')
                att=read(a);res=read(r)
                require(att['index']==n and res['lease']==att['lease'] and res['batch']==att['batch'],'lease identity drift')
                require(res['lease'] not in units and res['batch'] not in batches,'reused lease or batch')
                units.add(res['lease']);batches.add(res['batch'])
                require(res['attempt_sha256']==file_hash(a),'lease attempt pin drift')
                require(res['segment_attempt_sha256']==file_hash(s.root/f'{n:03}.attempt.json') and res['segment_result_sha256']==file_hash(s.root/f'{n:03}.result.json'),'lease result byte drift')
                if releases is not None:require(release_ok(res,releases),'missing successful lease release')
                files[a.name]=file_hash(a);files[r.name]=file_hash(r)
            terminal=d/'terminal.json';th=None
            if terminal.exists():
                allowed.add(terminal.name);r=read(terminal)
                require(state['stop'] is not None and r['stop']==state['stop'] and r['prediction_tokens']==state['tokens'],'terminal token drift')
                require(r['prediction_sha256']==__import__('hashlib').sha256(r['prediction'].encode()).hexdigest(),'prediction digest drift')
                require(r['forward_routed_expert_calls']==state['calls'] and math.isfinite(r['chrf2pp']) and 0<=r['chrf2pp']<=100,'terminal metrics drift')
                require(r['request_identity_sha256']==sha(s.identity) and r['semantic_guards']=='PENDING_INDEPENDENT_REFERENCE_REVIEW','terminal identity/guard')
                th=file_hash(terminal);completed+=1
            require((state['stop'] is None)==(th is None),'missing terminal scoring or premature terminal')
            require({p.name for p in d.iterdir()}==allowed,'unexpected/partial request artifacts')
            entries.append(dict(index=i,identity_sha256=sha(s.identity),segment_manifest=m,lease_receipt_hashes=files,terminal_sha256=th))
        return dict(plan_sha256=self.plan_pin,requests=entries,completed=completed)
    def preflight(self,prior,prior_pin,releases,row,prompt,pins,lease,batch):
        # prior manifest MUST be captured/pinned by controller outside this
        # mutable source directory after actual successful lease release.
        require(sha(prior)==prior_pin,'external prior pin drift')
        require(self.snapshot(releases=releases)==prior,'prior registry byte drift')
        idx=prior['completed']+1
        require(1<=idx<=192 and row==self.rows[idx-1],'canonical request order')
        ident=identity(row,prompt,pins)
        require(pins['plan_sha256']==self.plan_pin,'plan identity drift')
        require(isinstance(lease,str) and lease and isinstance(batch,str) and batch,'lease identity missing')
        d=self._dir(idx)
        if d.exists():
            s=self._seg(d);require(s.identity==ident,'resume identity drift')
        for entry in prior['requests']:
            existing=self._seg(self._dir(entry['index']))
            old=existing.identity['pins']
            require(all(v==old[k] for k,v in pins.items() if k!='checkpoint_sha256'),'cross-request runtime/code/role drift')
            if existing.identity['arm']==row['arm']:
                require(old['checkpoint_sha256']==pins['checkpoint_sha256'],'cross-request checkpoint drift')
            for f in self._dir(entry['index']).glob('*.lease-attempt.json'):
                x=read(f);require(x['lease']!=lease and x['batch']!=batch,'reused lease or batch')
        if row['arm']=='FUSION_OFF':require(pins['checkpoint_sha256']==pins['base_sha256'],'frozen baseline drift')
        return d,ident
    def run_next(self,prior,prior_pin,releases,row,prompt,pins,lease,batch,greedy,decode,score,clock):
        d,ident=self.preflight(prior,prior_pin,releases,row,prompt,pins,lease,batch)
        if d.exists():
            s=self._seg(d)
        else:
            self.root.mkdir(mode=0o700,exist_ok=True)
            d.mkdir(mode=0o700,exist_ok=False);sync(self.root)
            s=Segments(d/'segments',ident,limit=640,eos=120025);s.create()
        before=s.state();n=before['segments']+1
        # One dispatch, one bounded segment; unsuccessful attempt is HOLD.
        a=d/f'{n:03}.lease-attempt.json'
        write(a,dict(index=n,lease=lease,batch=batch,prior_registry_sha256=prior_pin))
        after=s.run_next(prompt,greedy,clock=clock)
        write(d/f'{n:03}.lease-result.json',dict(index=n,lease=lease,batch=batch,attempt_sha256=file_hash(a),segment_attempt_sha256=file_hash(s.root/f'{n:03}.attempt.json'),segment_result_sha256=file_hash(s.root/f'{n:03}.result.json')))
        if after['stop'] is not None:
            hyp=decode(after['tokens']);value=score(hyp)
            require(isinstance(hyp,str) and type(value) in (int,float) and math.isfinite(value) and 0<=value<=100,'metric result')
            write(d/'terminal.json',dict(request_identity_sha256=sha(ident),prediction=hyp,prediction_tokens=after['tokens'],prediction_sha256=__import__('hashlib').sha256(hyp.encode()).hexdigest(),stop=after['stop'],chrf2pp=value,wall_seconds=after['wall_seconds'],forward_routed_expert_calls=after['calls'],semantic_guards='PENDING_INDEPENDENT_REFERENCE_REVIEW',packed_only=True))
        # This is a provisional readback only. Controller must check actual
        # release and externally pin snapshot(releases=...) before next call.
        return self.snapshot()
