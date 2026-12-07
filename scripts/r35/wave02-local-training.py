"""R35 wave02 bounded L02/W02 actual captured-state training. CPU only."""
import pathlib as P,sys,json,hashlib as H,importlib.util,os,time,collections as C
import numpy as np
import torch as T
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';A=D/'ngram-fusion-structure-v1';OLD=R/'r35-wave01-functional-v1';O=R/'r35-wave02-local-training-v1'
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
def dump(p,j):
    with p.open('x') as f:json.dump(j,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    return sha(p)
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main(contract_sha):
    import gguf
    t0=time.monotonic();T.set_num_threads(4);T.set_num_interop_threads(1)
    c=js(O/'contract.json',contract_sha);need(c['id']=='R35_WAVE02_FIXED_LOCAL_TRAINING','contract')
    lease=js(P.Path.home()/'.cache/v100-shared-lease/lease.json');need(lease['kind']=='cpu' and lease['project']=='mt-pruning-platform' and lease['batch']==lease['unit']=='r35-wave02-local-training-v1','lease');need('/r35-wave02-local-training-v1.service' in P.Path('/proc/self/cgroup').read_text(),'cgroup')
    old=js(OLD/'result.json',c['source_receipt_sha256']);need(sha(OLD/'wave01-functional-probe.py')=='3e4a15431e1cebff02dd3fe2103752b4f7197d10559b2fe335d2e820419386f1','old code');w=load(OLD/'wave01-functional-probe.py','wave01')
    source=R/'r33-code-v3/r33_c01_complement.py';need(sha(source)=='7c2b50030bb6855189091530fac0e4d244327e4ee8539f9007bf6588391b3cc9','parser')
    need(sha(source.parent/'r33_evidence_import.py')=='7859b4334862b448a7c0e14dbc890dea2031197127f30880bb9d22523d648f36','import')
    sys.path.insert(0,str(source.parent));m=load(source,'reuse')
    p=js(A/'plan.json','f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87')
    states=[];meta=[];pins={}
    for i,q in enumerate(p['rows']):
        if q['id'] not in old['source_ids']:continue
        f=A/'fusion'/f'{i}-1.bin';k=str(f.relative_to(D));need(sha(f)==old['capture_hashes'][k],'capture');pins[k]=old['capture_hashes'][k]
        for step,ts in m.trace(f,q,[15,16],[0,len(q['prefix'])//2])[0]:
            states.append(ts);meta.append(dict(id=q['id'],direction=q['direction'],split=q['split'],phase='prefill' if step==0 else 'decode',step=step))
    need(meta==old['source_roles'] and len(states)==128,'exact source order')
    fit=np.array([x['split']=='fit' for x in meta]);need(fit.sum()==64,'fit')
    fi=T.tensor(np.flatnonzero(fit),dtype=T.long);held=T.tensor(np.flatnonzero(~fit),dtype=T.long)
    model=D/'anchor-fusion-v1/k64-q4mp.gguf';need(sha(model)==c['source_model_sha256'],'model')
    ts={t.name:t for t in gguf.GGUFReader(model).tensors}
    X={l:np.stack([s[f'ffn_norm-{l}'] for s in states]).astype(np.float32) for l in (15,16)}
    Y={l:np.stack([s[f'ffn_moe_out-{l}'] for s in states]).astype(np.float32) for l in (15,16)}
    def raw(name,slot=None):
        t=ts[name];v=t.data if slot is None else t.data[slot];key=f'{name}/{slot}';need(H.sha256(v.tobytes()).hexdigest()==old['weight_hashes'][key],'weight '+key)
        a=gguf.quants.dequantize(v,t.tensor_type).astype(np.float32,copy=False);need(np.isfinite(a).all(),'finite');return a
    def reconstruct(l,xx,do_width=False):
        pre=f'blk.{l}.';rw=raw(pre+'ffn_gate_inp.weight');b=raw(pre+'exp_probs_b')
        prob=1/(1+np.exp(-np.clip(xx@rw.T,-80,80)));ids,ws=m.route(prob,prob+b,range(64));out=np.zeros_like(xx)
        arms={k:{'out':np.zeros_like(X[l]),'rows':[],'slots':[],'features':[],'indices':{}} for k in ('activation','magnitude')} if do_width else {}
        for slot in sorted(set(ids.ravel())):
            idx=np.where((ids==slot).any(1))[0];wt=(ws[idx]*(ids[idx]==slot)).sum(1).astype(np.float32)
            g,u,d=[raw(pre+'ffn_'+tag+'_exps.weight',int(slot)) for tag in ('gate','up','down')]
            a=w.act(xx[idx]@g.T,xx[idx]@u.T);out[idx]+=(a@d.T)*wt[:,None]
            if do_width:
                own=idx<len(states);oi=idx[own];av=a[own];ow=wt[own];f=fit[oi]
                mag=np.sum(d*d,axis=0);score=np.mean((av[f]*ow[f,None])**2,axis=0)*mag if f.any() else mag
                for key,ch in [('activation',w.rank(score,512)),('magnitude',w.rank(mag,512))]:
                    z=arms[key];z['indices'][str(int(slot))]=ch.tolist()
                    z['out'][oi]+=(av[:,ch]@d[:,ch].T)*ow[:,None]
                    z['rows'].extend(oi.tolist());z['slots'].extend([int(slot)]*len(oi));z['features'].append(av[:,ch]*ow[:,None])
        for i,s in enumerate(states):
            ai=s[f'ffn_moe_topk-{l}'].astype(int);aw=s[f'ffn_moe_weights_scaled-{l}'];need(set(ai)==set(ids[i]),'route')
            need(max(abs(float(ws[i,j])-float(aw[list(ai).index(e)])) for j,e in enumerate(ids[i]))<=.005,'weight route')
        need(float(w.rel(Y[l],out[:128]).max())<=.15,'bridge')
        return out,arms
    donor,arms=reconstruct(15,np.concatenate([X[15],X[16]]),True);target,_=reconstruct(16,X[16])
    need(np.allclose(w.summary(w.rel(target,donor[128:]),meta)['holdout/zh-my/both']['mean'],old['pairs']['15->16']['direct']['holdout/zh-my/both']['mean'],atol=1e-6),'loop replay')
    for k,z in arms.items():
        need(np.allclose(w.summary(w.rel(donor[:128],z['out']),meta)['holdout/my-zh/both']['mean'],old['width']['relative_error_to_full_computed'][k]['holdout/my-zh/both']['mean'],atol=1e-6),'width replay')
    print('REPLAY_PASS',flush=True)
    def tensor(a):return T.from_numpy(np.asarray(a,dtype=np.float32))
    def measure(y,base):return w.summary(w.rel(y,base),meta)
    def train(kind,base,y,features,slots=None,rows=None):
        seed=3516 if kind=='loop' else 35512;gen=T.Generator().manual_seed(seed)
        yt=tensor(y);bt=tensor(base);norm=yt.norm(dim=1).clamp_min(1e-12)
        # normalize features by fit-only global RMS; output correction normalized by fit target RMS.
        if rows is None:
            x=tensor(features);scale=x[fi].square().mean().sqrt().clamp_min(1e-8);x=x/scale
            a=T.nn.Parameter(T.randn((2048,32),generator=gen)*.02);b=T.nn.Parameter(T.zeros((32,2048)))
            def forward(ix):return (x[ix]@a)@b
        else:
            rr=T.tensor(rows,dtype=T.long);ss=T.tensor(slots,dtype=T.long);x=tensor(features)
            flags=T.tensor(fit)[rr];scale=x[flags].square().mean().sqrt().clamp_min(1e-8);x=x/scale
            a=T.nn.Parameter(T.randn((64,512,8),generator=gen)*.02);b=T.nn.Parameter(T.zeros((64,8,2048)))
            # Group expert occurrences once, no held rows in training forward/gradient.
            def forward(ix):
                out=T.zeros((128,2048));mask=T.zeros(128,dtype=T.bool);mask[ix]=True
                for e in range(64):
                    q=(ss==e)&mask[rr]
                    if q.any():out=out.index_add(0,rr[q],(x[q]@a[e])@b[e])
                return out[ix]
        outscale=yt[fi].square().mean().sqrt().clamp_min(1e-8)
        opt=T.optim.Adam([a,b],lr=.003)
        def loss(ix):return (((bt[ix]+forward(ix)*outscale-yt[ix]).norm(dim=1)/norm[ix])**2).mean()
        need(float(forward(fi).abs().max())==0,'zero init')
        losses=[];grad=None
        for step in range(64):
            opt.zero_grad(set_to_none=True);v=loss(fi);need(T.isfinite(v).item(),'loss');v.backward()
            if step==0:grad=[float(z.grad.norm()) for z in (a,b)];need(grad[1]>0 and grad[0]==0,'first step gradient')
            opt.step();losses.append(float(v.detach()))
        with T.no_grad():pred=(bt+forward(T.arange(128))*outscale).numpy()
        need(np.isfinite(pred).all() and T.isfinite(a).all().item() and T.isfinite(b).all().item(),'finite result')
        return dict(stats=measure(y,pred),losses=losses,first_gradient=grad,parameters=a.numel()+b.numel(),feature_scale=float(scale),output_scale=float(outscale)),a.detach().numpy(),b.detach().numpy()
    result={'status':'ACTUAL_FIXED_LOCAL_GRADIENT_TRAINING_NOT_MODEL_QUALITY','contract_sha256':contract_sha,'source_receipt_sha256':c['source_receipt_sha256'],'fit_states':64,'held_states':64,'source_groups':64,'capture_hashes':pins,'loop':{},'width':{}}
    for name,base in [('donor',donor[128:]),('zero',np.zeros_like(target))]:
        z,a,b=train('loop',base,target,X[16]);z['untrained']=measure(target,base);need(z['parameters']==131072,'loop params')
        np.savez(O/f'loop-{name}.npz',A=a,B=b,feature_scale=z['feature_scale'],output_scale=z['output_scale']);z['artifact_sha256']=sha(O/f'loop-{name}.npz');result['loop'][name]=z
        print('LOOP',name,z['losses'][0],z['losses'][-1],flush=True)
    for name,z in arms.items():
        f=np.concatenate(z['features']);q,a,b=train('width',z['out'],donor[:128],f,z['slots'],z['rows'])
        q['untrained']=measure(donor[:128],z['out']);need(q['parameters']==1310720,'width params')
        np.savez(O/f'width-{name}.npz',A=a,B=b,feature_scale=q['feature_scale'],output_scale=q['output_scale']);q['artifact_sha256']=sha(O/f'width-{name}.npz');q['channel_indices']=z['indices'];result['width'][name]=q
        print('WIDTH',name,q['losses'][0],q['losses'][-1],flush=True)
    def gate(a,ctrl):
        checks={}
        for d in ('zh-my','my-zh'):
            k='holdout/'+d+'/both';v=a['stats'][k];u=a['untrained'][k];ct=ctrl['stats'][k]
            phases=[f'holdout/{d}/{p}' for p in ('prefill','decode')]
            checks[d]=dict(mean=v['mean'],worst=v['max'],gain_untrained=1-v['mean']/u['mean'],gain_control=1-v['mean']/max(ct['mean'],1e-12),phases={p:a['stats'][p]['mean'] for p in phases},passed=v['mean']<=.15 and v['max']<=.25 and v['mean']<=.9*u['mean'] and v['mean']<=.9*ct['mean'] and all(a['stats'][p]['mean']<=min(.15,a['untrained'][p]['mean']) for p in phases))
        return checks,all(v['passed'] for v in checks.values())
    for k,a,b in [('loop','donor','zero'),('width','activation','magnitude')]:
        checks,ok=gate(result[k][a],result[k][b]);result[k]['gate']={'checks':checks,'local_pass':ok}
    result['seconds']=time.monotonic()-t0;result['limits']='Actual CPU gradients on selected historical captured states, not end-to-end model training, no fresh generation or formal semantic qualification. Theoretical byte estimates only; no physical model.'
    print('RESULT',dump(O/'result.json',result),json.dumps({k:result[k]['gate'] for k in ('loop','width')}),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--selftest']:
        a=T.nn.Parameter(T.ones((3,2)));b=T.nn.Parameter(T.zeros((2,4)));y=(T.ones((1,3))@a)@b;need(float(y.abs().max())==0,'init');(y-T.ones_like(y)).square().mean().backward();need(float(a.grad.norm())==0 and float(b.grad.norm())>0,'grad');print('SELFTEST_PASS_ZERO_INIT_GRADIENT')
    else:
        try:main(sys.argv[1])
        except Exception as e:
            if not (O/'failed.json').exists():dump(O/'failed.json',{'status':'FAIL_CLOSED','error':str(e),'type':type(e).__name__})
            raise
