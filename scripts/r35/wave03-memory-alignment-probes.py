"""R35 N01/M01 real captured-state probes, no new model or inference."""
import pathlib as P,json,hashlib as H,collections as C,sys,importlib.util,re,unicodedata as U,time,decimal
import numpy as np
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';A=D/'ngram-fusion-structure-v1';O=R/'r35-wave03-probes-v1';OLD=R/'r35-wave01-functional-v1'
def need(x,m):
    if not x:raise ValueError(m)
def sha(p):
    h=H.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def js(p,h=None):
    if h:need(sha(p)==h,'pin '+str(p))
    return json.loads(p.read_bytes())
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def dump(p,j):
    with p.open('x') as f:json.dump(j,f,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    return sha(p)
UNITS={'year':r'ခုနှစ်|နှစ်|年','percent':r'ရာခိုင်နှုန်း|百分比|%','day':r'ရက်|天|日','month':r'လ|个月|月','hour':r'နာရီ|小时','kg':r'ကီလိုဂရမ်|公斤|千克|kg','km':r'ကီလိုမီတာ|公里|千米|km','usd':r'အမေရိကန်ဒေါ်လာ|ဒေါ်လာ|美元|USD'}
# A deliberately narrow complete explicit number+unit surface grammar, not Burmese word segmentation.
NUM=r'[0-9]+(?:\.[0-9]+)?'
PAT=re.compile(r'(?<![0-9.])('+NUM+r')\s*('+ '|'.join(sorted((u for v in UNITS.values() for u in v.split('|')),key=lambda x:-len(x)))+r')',re.I)
MAP={u.casefold():k for k,v in UNITS.items() for u in v.split('|')}
def typed(s):
    s=U.normalize('NFKC',s).translate(str.maketrans('၀၁၂၃၄၅၆၇၈၉','0123456789'))
    # Reject comma-grouped values rather than accidentally matching a suffix.
    if re.search(r'[0-9],[0-9]',s):return None
    spans=list(PAT.finditer(s));prefix=list(re.finditer(r'\$\s*('+NUM+r')',s))
    vals=[]
    for x in spans:
        k=MAP[x[2].casefold()];v=str(decimal.Decimal(x[1]).normalize())
        # Chinese 年 and Burmese နှစ် can denote durations; distinguish a four-digit year from duration.
        if k=='year' and not (decimal.Decimal(x[1])==int(decimal.Decimal(x[1])) and 1000<=int(decimal.Decimal(x[1]))<=2999):k='year_duration'
        vals.append((k,v))
    vals.extend(('usd',str(decimal.Decimal(x[1]).normalize())) for x in prefix)
    if len(set(vals))!=1:return None
    return '|'.join(vals[0])
def summary(e,meta,w,mask=None):
    if mask is None:return w.summary(e,meta)
    o={}
    for d in ('zh-my','my-zh'):
        ix=[i for i,m in enumerate(meta) if m['split']=='holdout' and m['direction']==d and mask[i]]
        g=C.defaultdict(list)
        for i in ix:g[meta[i]['id']].append(float(e[i]))
        v=[float(np.mean(x)) for x in g.values()]
        o[d]={'n':len(v),'mean':float(np.mean(v)) if v else None,'max':max(v) if v else None}
    return o
def selftest():
    for a,b in [('2024年','၂၀၂၄ ခုနှစ်'),('12%','၁၂ ရာခိုင်နှုန်း'),('3公斤','၃ ကီလိုဂရမ်'),('5美元','$5')]:need(typed(a)==typed(b) and typed(a) is not None,'typed '+a)
    need(typed('12天、3月') is None and typed('1,200公斤') is None and typed('3年')!=typed('2024年'),'abstain')
    print('SELFTEST_PASS_TYPED_UNITS',flush=True)
def main(pin):
    import gguf
    from scipy.optimize import linear_sum_assignment
    t0=time.monotonic();c=js(O/'contract.json',pin);need(c['id']=='R35_WAVE03_MEMORY_AND_ALIGNMENT_PROBES','contract')
    lease=js(P.Path.home()/'.cache/v100-shared-lease/lease.json');need(lease['kind']=='cpu' and lease['batch']==lease['unit']=='r35-wave03-probes-v1' and lease['project']=='mt-pruning-platform','lease');need('/r35-wave03-probes-v1.service' in P.Path('/proc/self/cgroup').read_text(),'cgroup')
    old=js(OLD/'result.json',c['source_receipt']);need(sha(OLD/'wave01-functional-probe.py')=='3e4a15431e1cebff02dd3fe2103752b4f7197d10559b2fe335d2e820419386f1','old code');w=load(OLD/'wave01-functional-probe.py','wave01')
    source=R/'r33-code-v3/r33_c01_complement.py';need(sha(source)=='7c2b50030bb6855189091530fac0e4d244327e4ee8539f9007bf6588391b3cc9','parser');need(sha(source.parent/'r33_evidence_import.py')=='7859b4334862b448a7c0e14dbc890dea2031197127f30880bb9d22523d648f36','import')
    sys.path.insert(0,str(source.parent));m=load(source,'reuse')
    dataset,manifest=m.base.dataset();native=m.base.js(R/'r31-k64-small-v1/flores-zhmy200.json',m.base.PINS['native'])['rows'];need(not ({m.base.canon(x['source']) for x in native}&{m.base.canon(x['source']) for x in dataset.values() if x['split']=='train'}),'native isolation')
    p=js(A/'plan.json',m.base.PINS['plan']);states=[];meta=[];pins={}
    for i,q in enumerate(p['rows']):
        if q['id'] not in old['source_ids']:continue
        row=dataset[q['id']];need(row['source_sha256']==q['source_sha256'] and row['direction']==q['direction'] and row['split']==('train' if q['split']=='fit' else 'dev'),'lineage')
        f=A/'fusion'/f'{i}-1.bin';k=str(f.relative_to(D));need(sha(f)==old['capture_hashes'][k],'trace');pins[k]=old['capture_hashes'][k]
        for step,z in m.trace(f,q,[15],[0,len(q['prefix'])//2])[0]:
            states.append(z);meta.append(dict(id=q['id'],direction=q['direction'],split=q['split'],phase='prefill' if step==0 else 'decode',step=step))
    need(meta==old['source_roles'] and len(states)==128,'exact source roles')
    fit=np.array([x['split']=='fit' for x in meta]);X=np.stack([s['ffn_norm-15'] for s in states]);Y=np.stack([s['ffn_moe_out-15'] for s in states]);need(X.shape==(128,2048),'shape')
    fusion=D/'anchor-fusion-v1/k64-q4mp.gguf';teacher=R/'r30-fast-teacher-v1/k128-q4_k_m.gguf';need(sha(fusion)==c['source_model'] and sha(teacher)==c['teacher'],'model')
    ts={a:{t.name:t for t in gguf.GGUFReader(path).tensors} for a,path in [('fusion',fusion),('teacher',teacher)]};need(all(len(t)==766 for t in ts.values()),'inventory')
    pre='blk.15.';weights={}
    def raw(a,name,slot=None):
        t=ts[a][pre+name];v=t.data if slot is None else t.data[slot];h=H.sha256(v.tobytes()).hexdigest();weights[f'{a}/{pre+name}/{slot}']=h
        if a=='fusion':need(old['weight_hashes'][f'{pre+name}/{slot}']==h,'weight parity')
        z=gguf.quants.dequantize(v,t.tensor_type).astype(np.float32,copy=False);need(np.isfinite(z).all(),'finite');return z
    def mats(a,e):return [raw(a,'ffn_'+tag+'_exps.weight',int(e)) for tag in ('gate','up','down')]
    def router(a,n):
        p=1/(1+np.exp(-np.clip(X@raw(a,'ffn_gate_inp.weight').T,-80,80)));return m.route(p,p+raw(a,'exp_probs_b'),range(n))
    ids,ws=router('fusion',64);out=np.zeros_like(X);removed=np.zeros_like(X)
    for slot in sorted(set(ids.ravel())):
        ix=np.where((ids==slot).any(1))[0];wt=(ws[ix]*(ids[ix]==slot)).sum(1).astype(np.float32);g,u,d=mats('fusion',slot);act=w.act(X[ix]@g.T,X[ix]@u.T);mag=np.sum(d*d,axis=0)
        score=np.mean((act[fit[ix]]*wt[fit[ix],None])**2,axis=0)*mag if fit[ix].any() else mag;ch=w.rank(score,512);drop=np.setdiff1d(np.arange(768),ch)
        out[ix]+=(act@d.T)*wt[:,None];removed[ix]+=(act[:,drop]@d[:,drop].T)*wt[:,None]
    for i,s in enumerate(states):
        ai=s['ffn_moe_topk-15'].astype(int);aw=s['ffn_moe_weights_scaled-15'];need(set(ai)==set(ids[i]),'route');need(max(abs(float(ws[i,j])-float(aw[list(ai).index(e)])) for j,e in enumerate(ids[i]))<=.005,'route weights')
    bridge=float(w.rel(Y,out).max());need(bridge<=.15,'bridge')
    baseline=out-removed;err=w.rel(out,baseline);need(abs(w.summary(err,meta)['holdout/zh-my/both']['mean']-old['width']['relative_error_to_full_computed']['activation']['holdout/zh-my/both']['mean'])<1e-6,'width parity')
    print('ACTUAL_BRIDGE_PASS',bridge,flush=True)
    # Fit-only semantic surface key admission. Full dev target evaluation only after keys fixed.
    counts=C.defaultdict(list);units=C.Counter()
    for a in dataset.values():
        if a['split']!='train':continue
        k=typed(a['source'])
        if k:counts[(a['direction'],k)].append((a['article'],typed(a['target'])==k))
    admitted={k:len(v) for k,v in counts.items() if len(set(a for a,b in v))>=2 and sum(b for a,b in v)/len(v)>=.9}
    cov={};matched_ids={}
    for d in ('zh-my','my-zh'):
        dev=sorted([a for a in dataset.values() if a['split']=='dev' and a['direction']==d],key=lambda a:a['id']);need(len(dev)==200,'dev')
        keys=[typed(a['source']) for a in dev];refs=[typed(a['target']) for a in dev];ix=[i for i,k in enumerate(keys) if (d,k) in admitted]
        correct=sum(keys[i]==refs[i] for i in ix);wrong=sum(keys[i]==refs[(i+1)%len(dev)] for i in ix)
        cov[d]={'dev_sources':len(dev),'unambiguous_typed_sources':sum(k is not None for k in keys),'matched':len(ix),'correct':correct,'wrong_rotated_reference_match':wrong,'agreement':correct/len(ix) if ix else None,'wrong_agreement':wrong/len(ix) if ix else None,'admitted_keys':sum(a==d for a,k in admitted)}
        matched_ids[d]=[dev[i]['id'] for i in ix]
    memrows=C.defaultdict(list)
    for i,a in enumerate(meta):
        if not fit[i]:continue
        k=typed(dataset[a['id']]['source'])
        if (a['direction'],k) in admitted:memrows[(a['direction'],a['phase'],k)].append(i)
    memory={k:np.mean(removed[ix],axis=0).astype(np.float16).astype(np.float32) for k,ix in memrows.items() if len({meta[i]['id'] for i in ix})>=2}
    got=np.zeros(128,bool);wronggot=np.zeros(128,bool);pred=baseline.copy();wrongpred=baseline.copy();hit_records=[]
    for i,a in enumerate(meta):
        if fit[i]:continue
        k=typed(dataset[a['id']]['source']);key=(a['direction'],a['phase'],k)
        if key not in memory:continue
        got[i]=True;pred[i]+=memory[key]
        other=sorted(k2 for k2 in memory if k2[:2]==key[:2] and k2!=key)
        if other:wronggot[i]=True;wrongpred[i]+=memory[other[0]]
        hit_records.append({'id':a['id'],'phase':a['phase'],'key':k,'wrong_key_available':bool(other)})
    matched=got&wronggot;ec=w.rel(out,pred);ew=w.rel(out,wrongpred)
    nstat={'zero':summary(err,meta,w,matched),'memory':summary(ec,meta,w,matched),'wrong':summary(ew,meta,w,matched)}
    ng={}
    for d in ('zh-my','my-zh'):
        a=cov[d];z=nstat['zero'][d];v=nstat['memory'][d];q=nstat['wrong'][d];ii=[i for i,m1 in enumerate(meta) if matched[i] and m1['direction']==d];worst=max([float(ec[i]/max(err[i],1e-12)-1) for i in ii],default=None)
        ok=(a['matched']>=10 and a['agreement']>=.9 and a['wrong_agreement']<=.1 and z['n']>=4 and v['mean']<=.9*z['mean'] and v['mean']<=.9*q['mean'] and worst<=.05)
        ng[d]={'pass':bool(ok),'worst_matched_state_relative_worsening':worst}
    nresult={'corpus_coverage':cov,'admitted_keys':{d+'/'+k:n for (d,k),n in admitted.items()},'memory_keys':['/'.join(k) for k in sorted(memory)],'memory_value_bytes':len(memory)*2048*2,'memory_key_utf8_bytes':sum(len('/'.join(k).encode()) for k in memory),'matched_source_ids':matched_ids,'capture_hits':hit_records,'matched_with_wrong_control':nstat,'all_held_zero':w.summary(err,meta),'all_held_memory':w.summary(ec,meta),'gates':ng,'pass':all(v['pass'] for v in ng.values()),'limits':'Typed explicit numeral+unit agreement is narrow automatic reference evidence, not semantic gold. Centroid of actually removed contribution, no neural memory training, no physical removal, phase and source key only. Unmatched abstain.'}
    print('N01',json.dumps({'coverage':cov,'memory_keys':len(memory),'matched':nstat,'pass':nresult['pass']}),flush=True)
    # M01 fit-only choose a deleted teacher expert and a coactivated retained expert.
    mask=m.load_mask(R/'r28-mask-design/out/mask-robust64.json',m.base.PINS['mask'])['15'];need(len(mask)==64,'mask')
    ti,tw=router('teacher',128);directions=('zh-my','my-zh');fitdir={d:fit&np.array([a['direction']==d for a in meta]) for d in directions}
    mass=np.zeros((len(X),128),np.float32)
    for i in range(len(X)):mass[i,ti[i]]=tw[i]
    pairs=[]
    for donor in sorted(set(range(128))-set(mask)):
        dm=[float(mass[fitdir[d],donor].mean()) for d in directions]
        if min(dm)<=0:continue
        for recipient in mask:
            co=[float(np.minimum(mass[fitdir[d],donor],mass[fitdir[d],recipient]).mean()) for d in directions]
            if min(co)>0:pairs.append((min(co),min(dm),-donor,-recipient,co,dm))
    mr={'eligible_pairs':len(pairs),'pass':False}
    if pairs:
        _,_,nd,nr,co,dm=max(pairs);de=-nd;re=-nr;slot=mask.index(re)
        # Actual same-state functions; do not infer expert semantic ownership.
        g,u,d=mats('fusion',slot);G,U,Dn=mats('teacher',de)
        def forward(g,u,d):return w.act(X@g.T,X@u.T)@d.T
        rec=forward(g,u,d);don=forward(G,U,Dn);target=(rec+don)*.5
        a=w.act(X[fit]@g.T,X[fit]@u.T);b=w.act(X[fit]@G.T,X[fit]@U.T)
        def norm(z):return z/np.maximum(np.linalg.norm(z,axis=0,keepdims=True),1e-12)
        h=norm(a).T@norm(b);dc=norm(d).T@norm(Dn);joint=(h+dc)*.5
        rix,cix=linear_sum_assignment(-np.abs(joint));need(np.array_equal(rix,np.arange(768)) and len(set(cix))==768,'assignment')
        sign=np.where(joint[rix,cix]>=0,1,-1).astype(np.float32)
        pg=G[cix];pu=U[cix]*sign[:,None];pd=Dn[:,cix]*sign[None,:]
        eq=float(w.rel(don,forward(pg,pu,pd)).max());need(eq<1e-4,'permutation sign invariance')
        rng=np.random.default_rng(351503);rnd=rng.permutation(768)
        def merge(a,b,c):return forward((g+a)*.5,(u+b)*.5,(d+c)*.5)
        arms={'aligned':merge(pg,pu,pd),'unaligned':merge(G,U,Dn),'random':merge(G[rnd],U[rnd],Dn[:,rnd]),'recipient':rec}
        stats={k:w.summary(w.rel(target,z),meta) for k,z in arms.items()};gates={}
        for dr in directions:
            k='holdout/'+dr+'/both';v=stats['aligned'][k];gains={a:1-v['mean']/max(stats[a][k]['mean'],1e-12) for a in ('unaligned','random','recipient')}
            gates[dr]={'mean':v['mean'],'worst':v['max'],'gains':gains,'pass':v['mean']<=.85 and v['max']<=1 and min(gains.values())>=.1}
        mr.update(donor_original_id=de,recipient_original_id=re,recipient_local_slot=slot,fit_coactivation_mass=co,fit_donor_mass=dm,permutation_max_relative_error=eq,assignment_mean_abs_similarity=float(np.abs(joint[rix,cix]).mean()),permutation=cix.tolist(),signs=sign.astype(int).tolist(),stats=stats,gates=gates,**{'pass':all(v['pass'] for v in gates.values())})
    print('M01',json.dumps({k:v for k,v in mr.items() if k not in ('permutation','signs','stats')}),flush=True)
    j={'status':'ACTUAL_N01_M01_LOCAL_PROBES_NOT_MODEL_QUALITY','contract_sha256':pin,'source_receipt_sha256':c['source_receipt'],'fit_states':64,'held_states':64,'capture_hashes':pins,'weight_hashes':weights,'native_fusion_bridge_max':bridge,'N01':nresult,'M01':mr,'seconds':time.monotonic()-t0}
    print('RESULT',dump(O/'result.json',j),flush=True)
if __name__=='__main__':
    selftest()
    if sys.argv[1:]!=['--selftest']:
        try:main(sys.argv[1])
        except Exception as e:
            if not (O/'failed.json').exists():dump(O/'failed.json',{'status':'FAIL_CLOSED','error':str(e),'type':type(e).__name__})
            raise
