"""R35 wave01: actual captured-state same-input routed MoE and channel function probe.
Read-only source weights/captures; source-group fit-only channel/paired selection; no model inference.
Run under existing CPU lease, with bounded BLAS threads. All local proxies, not translation.
"""
import collections as C,hashlib as H,importlib.util,json,os,pathlib as P,sys,time
import numpy as np
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';A=D/'ngram-fusion-structure-v1';O=R/'r35-wave01-functional-v1'
PAIRS=((15,16),(30,31),(40,41));LAYERS=sorted({l for pair in PAIRS for l in pair})
def need(x,m):
    if not x:raise ValueError(m)
def sha(p):
    h=H.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def js(p,pin=None):
    if pin:need(sha(p)==pin,'pin '+str(p))
    return json.loads(p.read_bytes())
def dump(p,j):
    with p.open('x') as f:json.dump(j,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    return sha(p)
def rank(v,n):
    return np.lexsort((np.arange(len(v)),-v))[:n]
def act(G,U):return (G/(1+np.exp(-np.clip(G,-80,80))))*U
def rel(t,y):return np.linalg.norm(t-y,axis=1)/np.maximum(np.linalg.norm(t,axis=1),1e-12)
def summary(e,meta):
    out={}
    for split in ('fit','holdout'):
      for d in ('zh-my','my-zh'):
        for phase in ('prefill','decode','both'):
          g=C.defaultdict(list)
          for x,m in zip(e,meta):
            if m['split']==split and m['direction']==d and (phase=='both' or phase==m['phase']):g[m['id']].append(float(x))
          vals=np.array([np.mean(v) for v in g.values()])
          need(len(vals)==16,'cohort')
          out[f'{split}/{d}/{phase}']={'n':len(vals),'mean':float(vals.mean()),'max':float(vals.max())}
    return out
def selftest():
    x=np.arange(768,dtype=np.float32);need(len(rank(x,512))==512 and rank(x,512)[0]==767,'rank')
    z=np.zeros(4);need(rank(z,2).tolist()==[0,1],'tie')
    t=np.ones((2,4));need(np.allclose(rel(t,t),0) and np.allclose(rel(t,np.zeros_like(t)),1),'rel')
    need(np.isfinite(act(np.array([-100.,0.,100.]),np.ones(3))).all(),'finite')
    rng=np.random.default_rng(3515);need(len(set(rng.choice(768,512,replace=False)))==512,'random')
    print('SELFTEST_PASS 5',flush=True)
def main():
    import gguf
    start=time.monotonic()
    lease=js(P.Path.home()/'.cache/v100-shared-lease/lease.json');need(lease['kind']=='cpu' and lease['batch']==lease['unit']=='r35-wave01-functional-v1' and lease['project']=='mt-pruning-platform','lease');need('/r35-wave01-functional-v1.service' in P.Path('/proc/self/cgroup').read_text(),'cgroup')
    source=R/'r33-code-v3/r33_c01_complement.py';need(sha(source)=='7c2b50030bb6855189091530fac0e4d244327e4ee8539f9007bf6588391b3cc9','parser')
    imp=R/'r33-code-v3/r33_evidence_import.py';need(sha(imp)=='7859b4334862b448a7c0e14dbc890dea2031197127f30880bb9d22523d648f36','import')
    sys.path.insert(0,str(source.parent));s=importlib.util.spec_from_file_location('reuse',source);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    p=js(A/'plan.json','f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87');c=js(A/'capture-complete.json','ea20bd1502fe6ebbd9e0e4b0592f189eb4b3afd6ef2d56055e7cef34acf5b6b2')
    need(len(p['rows'])==160 and len(c['files'])==160,'capture manifest')
    # Reuse old audit for article/source and native200 split; recheck exact current lineage via existing importer.
    dataset,manifest=m.base.dataset();native=m.base.js(R/'r31-k64-small-v1/flores-zhmy200.json',m.base.PINS['native'])['rows']
    nativecanon={m.base.canon(x['source']) for x in native}
    chosen=set()
    for d in ('zh-my','my-zh'):
        fit=sorted((x for x in p['rows'] if x['direction']==d and x['split']=='fit'),key=lambda x:H.sha256(('r35-wave01-fit:'+x['id']).encode()).hexdigest())
        held=[x for x in p['rows'] if x['direction']==d and x['split']=='holdout']
        need(len(fit)==64 and len(held)==16,'split')
        chosen.update(x['id'] for x in fit[:16]+held)
    need(len(chosen)==64,'unique sources')
    meta=[];states=[];pins={};groups=C.defaultdict(set);article=C.defaultdict(set)
    for i,q in enumerate(p['rows']):
        if q['id'] not in chosen:continue
        row=dataset[q['id']];need(row['source_sha256']==q['source_sha256'] and row['direction']==q['direction'] and row['split']==('train' if q['split']=='fit' else 'dev'),'lineage')
        canon=m.base.canon(row['source']);need(canon not in nativecanon,'native overlap');groups[q['split']].add(canon);article[q['split']].add(row['article'])
        f=A/'fusion'/f'{i}-1.bin';k=str(f.relative_to(D));h=c['files'][k];need(f.stat().st_size==h['bytes'] and sha(f)==h['sha256'],'raw '+k);pins[k]=h['sha256']
        mid=len(q['prefix'])//2;need(mid>0,'decode')
        z,_=m.trace(f,q,LAYERS,[0,mid])
        for step,ts in z:
            meta.append({'id':q['id'],'direction':q['direction'],'split':q['split'],'phase':'prefill' if step==0 else 'decode','step':step});states.append(ts)
    need(len(states)==128 and not(groups['fit']&groups['holdout']) and not(article['fit']&article['holdout']),'isolation')
    print('CAPTURE_PASS 64 groups 128 states',flush=True)
    model=D/'anchor-fusion-v1/k64-q4mp.gguf';need(sha(model)=='a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170','fusion hash')
    reader=gguf.GGUFReader(model);ts={t.name:t for t in reader.tensors};need(len(ts)==766,'inventory')
    weight_hashes={};bridges={};pairs={};width=None
    fitmask=np.array([x['split']=='fit' for x in meta])
    X={l:np.stack([s[f'ffn_norm-{l}'] for s in states]).astype(np.float32) for l in LAYERS}
    Y={l:np.stack([s[f'ffn_moe_out-{l}'] for s in states]).astype(np.float32) for l in LAYERS}
    def raw(name,slot=None):
        t=ts[name];v=t.data if slot is None else t.data[slot];weight_hashes[f'{name}/{slot}']=H.sha256(v.tobytes()).hexdigest()
        x=gguf.quants.dequantize(v,t.tensor_type).astype(np.float32,copy=False);need(np.isfinite(x).all(),'weights')
        return x
    for donor,target in PAIRS:
        computed={}
        for l in (donor,target):
            # Own native inputs plus target inputs for donor same-state transfer; no same ID claim across layers.
            xx=np.concatenate([X[l],X[target]]) if l==donor else X[l];n=len(xx)
            pre=f'blk.{l}.';w=raw(pre+'ffn_gate_inp.weight');b=raw(pre+'exp_probs_b')
            need(w.shape==(64,2048) and b.shape==(64,),'router')
            prob=1/(1+np.exp(-np.clip(xx@w.T,-80,80)));ids,ws=m.route(prob,prob+b,range(64))
            out=np.zeros_like(xx);arms={a:np.zeros_like(X[l]) for a in ('activation','magnitude','random')} if l==15 else None
            cover=0;fit_counts=[]
            for slot in sorted(set(ids.ravel())):
                idx=np.where((ids==slot).any(1))[0];wt=(ws[idx]*(ids[idx]==slot)).sum(1).astype(np.float32)
                g,u,d=[raw(pre+'ffn_'+tag+'_exps.weight',int(slot)) for tag in ('gate','up','down')]
                need(g.shape==u.shape==(768,2048) and d.shape==(2048,768),'expert shape')
                a=act(xx[idx]@g.T,xx[idx]@u.T)
                out[idx]+=(a@d.T)*wt[:,None]
                if arms is not None:
                    own=idx<len(X[l]);oi=idx[own];av=a[own];ow=wt[own]
                    fit=fitmask[oi];fit_counts.append({'slot':int(slot),'fit_positions':int(fit.sum()),'held_positions':int((~fit).sum())})
                    mag=np.sum(d*d,axis=0)
                    # Only fit activations and current expert down column magnitude. No dev activations used for choice.
                    score=np.mean((av[fit]*ow[fit,None])**2,axis=0)*mag if fit.any() else mag
                    cover+=int(fit.any())
                    choices={'activation':rank(score,512),'magnitude':rank(mag,512),'random':np.random.default_rng(351500+int(slot)).choice(768,512,replace=False)}
                    for key,ch in choices.items():arms[key][oi]+=(av[:,ch]@d[:,ch].T)*ow[:,None]
            own=out[:len(states)];err=rel(Y[l],own)
            actual_ids=np.stack([s[f'ffn_moe_topk-{l}'] for s in states]).astype(int);actual_w=np.stack([s[f'ffn_moe_weights_scaled-{l}'] for s in states])
            for i in range(len(states)):
                need(set(ids[i])==set(actual_ids[i]),f'route parity {l}/{i}')
                need(max(abs(float(ws[i,j])-float(actual_w[i,list(actual_ids[i]).index(e)])) for j,e in enumerate(ids[i]))<=.005,'router weights')
            need(float(err.max())<=.15,'native bridge '+str(l))
            bridges[str(l)]={'max':float(err.max()),'mean':float(err.mean()),'states':128,'route_exact':128}
            computed[l]=out
            if arms is not None:
                stats={k:summary(rel(own,v),meta) for k,v in arms.items()}
                used_held=sum(x['held_positions']>0 for x in fit_counts);uncovered=sum(x['held_positions']>0 and x['fit_positions']==0 for x in fit_counts)
                width={'layer':15,'width':512,'full_width':768,'fit_observed_slots':cover,'held_active_slots':used_held,'held_active_unobserved_fit':uncovered,'fit_counts':fit_counts,'relative_error_to_full_computed':stats,'gross_bank_payload_saving_estimate_bytes':sum(int(ts[pre+'ffn_'+tag+'_exps.weight'].n_bytes)//3 for tag in ('gate','up','down')),'limits':'Simulated deletion on actual quantized-weight activations; no physical model or training.'}
            print('BRIDGE',l,bridges[str(l)],flush=True)
        # donor computed on exact target normalized input; target bank own output, same input, same top8 budget.
        own=computed[target];don=computed[donor][len(states):]
        errs=rel(own,don);pairs[f'{donor}->{target}']={'direct':summary(errs,meta),'cosine_mean':float(np.mean(np.sum(own*don,axis=1)/np.maximum(np.linalg.norm(own,axis=1)*np.linalg.norm(don,axis=1),1e-12))),'zero_output_relative_error':1.0}
    need(width is not None,'width')
    # Fixed fit-only pair selector; holdout is a descriptive boundary, not used to choose.
    choice=min(pairs,key=lambda k:(max(pairs[k]['direct'][f'fit/{d}/both']['mean'] for d in ('zh-my','my-zh')),k))
    out={'status':'ACTUAL_SAME_INPUT_AND_CHANNEL_PROBE_NOT_QUALITY','groups':64,'states':128,'source_ids':sorted(chosen),'source_roles':meta,'capture_hashes':pins,'weight_hashes':weight_hashes,'bridges':bridges,'pairs':pairs,'fit_only_pair_for_bounded_adapter':choice,'width':width,'seconds':time.monotonic()-start,'model_sha256':'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170','limits':'Historical fit/holdout already exposed; not independent fresh translation. Routed FFN+router only, no full block or KV equivalence. No new inference or model training. All states source-balanced; actual local relative error is not product quality.'}
    print('RESULT',dump(O/'result.json',out),json.dumps({k:out[k] for k in ('status','groups','states','bridges','pairs','fit_only_pair_for_bounded_adapter','width','seconds')},allow_nan=False),flush=True)
if __name__=='__main__':
    selftest()
    if sys.argv[1:]==['--run']:
        try:main()
        except Exception as e:
            if not (O/'failed.json').exists():dump(O/'failed.json',{'status':'FAIL_CLOSED','error':str(e),'type':type(e).__name__})
            raise
    else:need(sys.argv[1:]==['--selftest'],'mode')
