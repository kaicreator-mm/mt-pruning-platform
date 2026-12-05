"""I24 fact-span scoring, using capture-wave v1 binary format. No synthetic EOS."""
import hashlib
import json
import math
import struct
from pathlib import Path
import numpy as np

V = 120832
MODELS = {"teacher": 128, "fusion": 64}

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def need(ok, why):
    if not ok:
        raise ValueError(why)

def prepare(manifest, out):
    data = json.loads(manifest.read_text())
    need(data['status'] == 'SCOPED_BUILDER_LOCAL_FACT_DIAGNOSTIC_PLAN_NOT_EXECUTED', 'manifest status')
    rows = data['rows']
    need(len(rows) == 6 and len({r['id'] for r in rows}) == 6, 'source count')
    need(all(sum(r['direction'] == d for r in rows) == 3 for d in ('zh-my', 'my-zh')), 'direction count')
    paths = []
    for r in rows:
        p, a, b = r['prompt'], r['reference'], r['contrast']
        need(r['semantic_review'] == 'SCOPED_BUILDER_LOCAL_FACT_PASS' and r['training_eligible'] is False, 'scope')
        need(p and a and b and a[0] != b[0] and b[0] == r['original_greedy_wrong_token'], 'first divergence')
        need(all(type(t) is int and 0 <= t < V for t in p+a+b), 'token range')
        need(120025 not in a+b and len(p)+max(len(a), len(b)) <= 512, 'span boundary')
        for label, tokens in [('reference', a), ('contrast', b)]:
            paths.append(dict(id=r['id'], direction=r['direction'], label=label, prompt=p, forced=tokens))
    need(len({tuple(r['prompt']) for r in rows}) == 6, 'duplicate prefix')
    out.mkdir(mode=0o700)
    inp = out/'inputs.txt'
    inp.write_text(str(len(paths))+'\n'+''.join(f"{len(q['prompt'])} {len(q['forced'])}\n"+' '.join(map(str,q['prompt']+q['forced']))+'\n' for q in paths))
    (out/'plan.json').write_text(json.dumps(dict(rows=paths, manifest_sha256=sha(manifest), inputs_sha256=sha(inp), models=data['models']), sort_keys=True))

def score(f, q, width):
    n,k = len(q['prompt']),len(q['forced'])
    lp, ranks, digest, argmax = [], [], hashlib.sha256(), None
    with f.open('rb') as h:
        need(h.read(24) == struct.pack('<6i',0x52333231,V,n,n+k,width,0), 'header')
        pos = 0
        while pos < n+k:
            c = min(32,n-pos) if pos<n else 1
            need(h.read(12)==struct.pack('<3i',pos,c,0), 'record position')
            pos += c
            raw = h.read(V*4)
            need(len(raw)==V*4, 'short logits')
            v = np.frombuffer(raw,dtype='<f4').astype(np.float64)
            need(np.isfinite(v).all(), 'nonfinite logits')
            if pos<=n: digest.update(raw)
            if n<=pos<n+k:
                t=q['forced'][pos-n]
                z=v-v.max()
                lp.append(float(z[t]-np.log(np.exp(z).sum())))
                ranks.append(int((v>v[t]).sum())+1)
                if pos==n: argmax=int(v.argmax())
        need(h.read(4)==struct.pack('<i',-1) and h.read(1)==b'', 'terminal')
    need(len(lp)==k, 'score count')
    return dict(first=lp[0], continuation=math.fsum(lp[1:]), span=math.fsum(lp), mean=math.fsum(lp)/k, tokens=k, first_rank=ranks[0], first_argmax=argmax, prefix_logits_sha256=digest.hexdigest())

def analyze(out):
    p=json.loads((out/'plan.json').read_text()); paths=p['rows']
    need(sha(out/'inputs.txt')==p['inputs_sha256'] and len(paths)==12, 'plan')
    rows=[];files={}
    for arm in MODELS:
        need({f.name for f in (out/arm).glob('*.bin')}=={f'{j}-0.bin' for j in range(12)}, 'capture set')
    for i in range(0,len(paths),2):
        a,b=paths[i:i+2]
        need(a['id']==b['id'] and a['direction']==b['direction'] and a['prompt']==b['prompt'] and a['label']=='reference' and b['label']=='contrast' and a['forced'][0]!=b['forced'][0], 'pair')
        arms={}
        for arm,width in MODELS.items():
            ss=[]
            for j,q in ((i,a),(i+1,b)):
                f=out/arm/f'{j}-0.bin'; files[str(f.relative_to(out))]=sha(f); ss.append(score(f,q,width))
            u,v=ss
            need(u['prefix_logits_sha256']==v['prefix_logits_sha256'], 'paired prefix logits mismatch')
            delta={key:u[key]-v[key] for key in ('first','continuation','span','mean')}
            need(abs(delta['span']-delta['first']-delta['continuation'])<1e-8, 'decomposition')
            arms[arm]=dict(reference=u,contrast=v,delta=delta,original_wrong_is_argmax=(v['first_argmax']==b['forced'][0]))
        rows.append(dict(id=a['id'],direction=a['direction'],arms=arms))
    need(len(files)==24 and len({r['id'] for r in rows})==6, 'result count')
    result=dict(status='I24_LOCAL_SPAN_DIAGNOSTIC',plan_sha256=sha(out/'plan.json'),files=files,rows=rows,limits='Span and mean probabilities have length/wording bias; greedy witness mismatch limits interpretation. No EOS, no training or promotion.')
    with (out/'result.json').open('x') as f: json.dump(result,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
    return result

if __name__=='__main__':
    import sys
    if len(sys.argv)==4 and sys.argv[1]=='prepare': prepare(Path(sys.argv[2]),Path(sys.argv[3]))
    elif len(sys.argv)==3 and sys.argv[1]=='analyze': analyze(Path(sys.argv[2]))
    else: raise SystemExit('usage: prepare MANIFEST OUT | analyze OUT')
