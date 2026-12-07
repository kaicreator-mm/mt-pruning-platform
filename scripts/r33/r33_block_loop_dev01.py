"""Frozen prospective builder-authored bilingual panel, full block loop native comparison.
Uses the exact native witness runner after the real parity witness. No training.
"""
import collections,hashlib,json,os,pathlib as P,subprocess,time,unicodedata
import numpy as np
from tokenizers import Tokenizer
from sacrebleu.metrics import CHRF
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';B=R/'r28-flex/build/bin';C=R/'r20-r1/conda';I=R/'r33-evidence-v1/block-loop-runtime-v1';W=R/'r33-evidence-v1/block-loop-witness-v3';O=R/'r33-evidence-v1/block-loop-dev01-v1'
M=D/'anchor-fusion-v1/k64-q4mp.gguf';F=R/'r31-scale-training-v1/risk-frozen-v1/dataset-frozen'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()
def pin(p,h):assert sha(p)==h,(str(p),sha(p),h)
def dump(p,x):
    with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,sort_keys=True)
    return sha(p)
def canon(s):return ''.join(unicodedata.normalize('NFC',s).casefold().split())
def main():
    for p,h in [(M,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'),(I/'libllama.so.1.1.0','83b518440e0c5cd87cc2a5b90dfe8f459acff1dba3fc0830d19e2f21ffae69f4'),(W/'result.json','d7e8214685604542f4059c677c83be06d97deb6125ce99908101b04e4fe72e25'),(F/'dataset-manifest.json','b5930713047cc7799d2e914d5d1939dac2e72898b5430f1d445f17639d639a6d'),(R/'r31-scale-training-v1/scale-input.jsonl','a9c47ad902e37470994b542e5468f04b9d9088cfc0416a40ef62b21102c384a1'),(R/'r31-k64-small-v1/flores-zhmy200.json','2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63')]:pin(p,h)
    w=json.loads((W/'result.json').read_text());assert w['status']=='ACTUAL_FULL_BLOCK_NATIVE_WITNESS_PASS'
    assert all(z['logits_exact'] and z['tokens_exact'] for k in ('off_parity','identity_parity') for z in w[k])
    for p,h in w['files'].items():pin(W/p,h)
    wp=json.loads((W/'plan.json').read_text());pin(W/'plan.json',w['plan_sha256']);pin(W/'witness',wp['runner'])
    panel=P.Path(__file__).with_name('block-loop-dev01.json');rows=json.loads(panel.read_text())['rows']
    assert len(rows)==len({x['id'] for x in rows})==len({x['group'] for x in rows})==len({canon(x['source']) for x in rows})==16
    assert collections.Counter(x['direction'] for x in rows)=={'zh-my':8,'my-zh':8}
    corpus=[];inputs={}
    manifest=json.loads((F/'dataset-manifest.json').read_text())
    for split in ('train','dev'):
        path=F/(split+'-lineage.jsonl');pin(path,manifest['files'][path.name]['sha256'])
        a=[json.loads(z) for z in path.open()];assert len(a)==(2000 if split=='train' else 400);corpus+=a;inputs[str(path.relative_to(R))]=sha(path)
    path=R/'r31-scale-training-v1/scale-input.jsonl';a=[json.loads(z) for z in path.open()];assert len(a)==4000;corpus+=a;inputs[str(path.relative_to(R))]=sha(path)
    path=R/'r31-k64-small-v1/flores-zhmy200.json';a=json.loads(path.read_text())['rows'];assert len(a)==200;corpus+=a;inputs[str(path.relative_to(R))]=sha(path)
    known={canon(x['source']) for x in corpus};assert not known&{canon(x['source']) for x in rows}
    # Also check source strings in historical small plans, no raw #13 material access.
    plans=[]
    for base in (D,R/'r33-evidence-v1'):
        for p in sorted(base.glob('*/plan.json')):
            r=json.loads(p.read_text());a=r.get('rows',[])
            if isinstance(a,list):
                known.update(canon(x['source']) for x in a if isinstance(x,dict) and isinstance(x.get('source'),str));plans.append(dict(path=str(p.relative_to(R)),sha256=sha(p)))
    assert not known&{canon(x['source']) for x in rows}
    tokfile=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json'
    pin(tokfile,'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7');tok=Tokenizer.from_file(str(tokfile))
    # Reproduce historical exact tokenization by deriving templates from pinned known source.
    old=D/'ffn-loop-actual-v1/plan.json';pin(old,'20875e121bec003ec67885b58fcf7d9ac040dd75e14d8113a9efdfd25a35a266')
    oldrows=json.loads(old.read_text())['rows'];templates={}
    for d in ('zh-my','my-zh'):
        x=next(t for t in oldrows if t['direction']==d);txt=tok.decode(x['prompt_ids'],skip_special_tokens=False);assert txt.count(x['source'])==1
        a,b=txt.split(x['source']);assert tok.encode(txt,add_special_tokens=False).ids==x['prompt_ids'];templates[d]=(a,b)
    for x in rows:
        a,b=templates[x['direction']];x['prompt_ids']=tok.encode(a+x['source']+b,add_special_tokens=False).ids
        assert 0<len(x['prompt_ids'])<=1408
    O.mkdir(mode=0o700);panel_txt=O/'panel.txt'
    with panel_txt.open('x') as f:
        f.write(str(len(rows))+'\n')
        for x in rows:f.write(('0' if x['direction']=='zh-my' else '1')+' '+str(len(x['prompt_ids']))+' '+' '.join(map(str,x['prompt_ids']))+'\n')
    plan=dict(model=sha(M),runtime=sha(I/'libllama.so'),witness=sha(W/'result.json'),runner=sha(W/'witness'),panel_source=sha(panel),panel_tokens=sha(panel_txt),rows=rows,source_overlap=0,known_unique_source_count=len(known),historical_corpus_pins=inputs,historical_plans=plans,gpu_layers=999,context=2048,batch=32,scope='Builder-authored prospective 16 common-use groups; exact normalized overlap check vs existing training/dev/native200 and historical source plans, not semantic dedup or independent gold; no training. Two paired arms only. Both-direction chrF nondecrease, EOS and no material fact loss, actual cost; semantic review required before any promotion.')
    ph=dump(O/'plan.json',plan);runs={};metric=CHRF(word_order=2)
    for mode in ('off','loop'):
        out=O/mode;log=O/(mode+'.log')
        e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE=mode,MT_R32_FFN_LOOP_MODE='off',LD_LIBRARY_PATH=str(I)+':'+str(B)+':'+str(C/'lib'))
        start=time.monotonic();peak=0
        with log.open('x') as f:
            proc=subprocess.Popen([str(W/'witness'),str(M),str(panel_txt),str(out),str(I/'libllama.so.1.1.0'),'999'],stdout=f,stderr=subprocess.STDOUT,env=e)
            try:
                while proc.poll() is None:
                    assert time.monotonic()-start<900,'arm timeout'
                    q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
                    if q.returncode==0:peak=max(peak,int(q.stdout.strip().splitlines()[0]))
                    time.sleep(1)
                assert proc.returncode==0,(mode,proc.returncode,str(log))
            finally:
                if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
        assert len(list(out.glob('*.json')))==16
        for i,x in enumerate(rows):
            a=json.loads((out/f'{i}.json').read_text());assert a['mode']==mode and a['direction']==(0 if x['direction']=='zh-my' else 1)
            assert a['raw_tokens'] and a['finish'] in ('stop','length') and all(0<=t<120832 for t in a['raw_tokens'])
            assert a['kv_final']==len(x['prompt_ids'])+len(a['raw_tokens'])-2
            z=np.fromfile(out/f'{i}.logits.f32',dtype='<f4');assert z.shape==(120832,) and np.isfinite(z).all()
            a['text']=tok.decode(a['raw_tokens'][:-1] if a['finish']=='stop' else a['raw_tokens'],skip_special_tokens=True)
            a['sentence_chrf']=metric.sentence_score(a['text'],[x['reference']]).score
            x.setdefault('arms',{})[mode]=a
        runs[mode]=dict(sampled_peak_mib=peak,seconds=time.monotonic()-start,log_sha256=sha(log))
        print('ARM',mode,runs[mode],flush=True)
    summary={}
    for d in ('zh-my','my-zh'):
        a=[x for x in rows if x['direction']==d];z={}
        for mode in ('off','loop'):
            v=[x['arms'][mode] for x in a]
            z[mode]=dict(chrf=metric.corpus_score([x['text'] for x in v],[[r['reference'] for r in a]]).score,length=sum(x['finish']=='length' for x in v),decode_tok_s=sum(len(x['raw_tokens'])-1 for x in v)*1000/sum(x['decode_ms'] for x in v),prefill_ms=sum(x['prefill_ms'] for x in v),changed_vs_off=sum(x['raw_tokens']!=r['arms']['off']['raw_tokens'] for r,x in zip(a,v)))
        delta=np.array([x['arms']['loop']['sentence_chrf']-x['arms']['off']['sentence_chrf'] for x in a]);ix=np.random.default_rng(127).integers(0,8,(10000,8))
        summary[d]=dict(arms=z,paired_mean=float(delta.mean()),paired_ci95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())
    files={str(p.relative_to(O)):sha(p) for p in O.glob('*/*') if p.is_file()};files.update({str(p.relative_to(O)):sha(p) for p in O.glob('*.log')})
    result=dict(status='ACTUAL_FULL_BLOCK_PAIRED_OUTPUTS_PENDING_SEMANTIC_REVIEW',plan_sha256=ph,rows=rows,summary=summary,runs=runs,files=files,admitted=False,scope=plan['scope'])
    print('RESULT',dump(O/'result.json',result),json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
