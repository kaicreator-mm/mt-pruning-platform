"""L02 fixed three-arm actual comparison, original frozen development16.
Same repaired runtime and physical K64 model; global top4 cap and one extra
FFN pass only at L18. Not full-network top4x2, not dynamic-depth, no weight edits.
"""
import hashlib,json,os,pathlib as P,subprocess,time,sys,collections
import numpy as np
from tokenizers import Tokenizer
from sacrebleu.metrics import CHRF
R=P.Path.home()/'.cache/mt-pruning';D=R/'r32-capability-recovery-v2';A=D/'ffn-loop-actual-v1';I=R/'r33-evidence-v1/l01-copy-repair-v1';B=R/'r28-flex/build/bin';O=R/'r33-evidence-v1/l02-fixed-loop-v1';M=D/'anchor-fusion-v1/k64-q4mp.gguf';C=R/'r20-r1/conda'
ARMS={'k8_once':(8,'off'),'k4_once':(4,'off'),'k4_loop_l18':(4,'loop')}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()
def pin(p,h):assert sha(p)==h,(str(p),sha(p),h)
def dump(p,x):
    with p.open('x') as f:json.dump(x,f,ensure_ascii=False,sort_keys=True,indent=2)
    return sha(p)
def main():
    for f,h in [(M,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'),(I/'libllama.so','7c79b0efe2f2b657bedd05e0990e7a2afc8483eaa27d4e6456fbe7cb54199c86'),(I/'witness-result.json','511ac323d73199467bb4c1d3c3315d8aea693ec842484a2218b1ac1e073bfe43'),(D/'loop0-greedy','4a614c429dd597083690bbc64a68409ed721b13a43fe552aae068adeba0b26f8'),(D/'loop0-expert-slot','64d4c64ce114499426b77909600e50730d19c5a712a27426c587cf56179e2a12'),(A/'plan.json','20875e121bec003ec67885b58fcf7d9ac040dd75e14d8113a9efdfd25a35a266'),(A/'panel.txt','e6455eed93cf25ae97cb585f5cb3804c7fa0a3c29ab68f4da0fa8aeaee9b2fde'),(A/'witness.txt','3be3b138e9b2b96abd8a9afa17260b1f44f98f8c63df4fca5fff9a9ce0d62a6e')]:pin(f,h)
    prev=json.loads((I/'witness-result.json').read_text());assert all(x['off_equal'] and x['loop_finish']=='stop' for x in prev['rows'])
    for f,h in prev['files'].items():pin(I/f,h)
    old=json.loads((A/'plan.json').read_text());rows=old['rows']
    assert len(rows)==len({r['group'] for r in rows})==16
    assert collections.Counter(r['direction'] for r in rows)=={'zh-my':8,'my-zh':8}
    assert all(not (A/a).exists() for a in ('off','scale','loop'))
    # Bind the text inputs to exact plan token IDs, not just the file hash.
    vals=list(map(int,(A/'panel.txt').read_text().split()));assert vals[0]==16;pos=1
    for r in rows:
        n=len(r['prompt_ids']);assert vals[pos:pos+2]==[0 if r['direction']=='zh-my' else 1,n] and vals[pos+2:pos+2+n]==r['prompt_ids'];pos+=2+n
    assert pos==len(vals)
    tokenizer=R/'hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06/tokenizer.json';pin(tokenizer,'ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7')
    O.mkdir(mode=0o700)
    plan=dict(status='FROZEN_L02_FIXED_THREE_ARMS',source_plan=sha(A/'plan.json'),panel=sha(A/'panel.txt'),model=sha(M),runtime=sha(I/'libllama.so'),arms=ARMS,scope='historically frozen 16 dev sources, 8/dir; may be exposed in subsequent research; not independent qualification. Global top4 all MoE layers, recurrence at L18 only; per-token nominal routed expert evaluations 376/188/192 across47 MoE layers; actual L18 trace dispatch evidence, not full model hardware counters.')
    ph=dump(O/'plan.json',plan)
    def env(k,m):return dict(os.environ,LLAMA_EXPERT_USED_OVERRIDE=str(k),MT_R32_FFN_LOOP_MODE=m,LD_LIBRARY_PATH=str(I)+':'+str(B)+':'+str(C/'lib'),CUDA_VISIBLE_DEVICES='0')
    # Same diagnostic first-batch actual shape evidence, then no-hook free generation.
    dispatch={};runs={}
    for label,(k,m) in ARMS.items():
        t=O/(label+'-trace.jsonl');log=O/(label+'-trace.log')
        with log.open('x') as f:
            subprocess.run([str(D/'loop0-expert-slot'),str(M),str(A/'witness.txt'),str(t),str(I/'libllama.so'),'24'],env=env(k,m),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
        a=[json.loads(x) for x in t.read_text().splitlines()]
        assert a[-1]=={'terminal':'finite_prefix','pos':32}
        assert all(x.get('nonfinite',0)==0 and x.get('logits_nonfinite',0)==0 for x in a)
        ids=[x for x in a if x.get('detail')=='ffn_moe_topk-18'];passes=2 if m=='loop' else 1
        assert len(ids)==passes and all(x['shape'][0]==k and len(x['ids'])==32*k and all(0<=z<64 for z in x['ids']) for x in ids)
        dispatch[label]=dict(passes=passes,slots=sum(len(x['ids']) for x in ids),trace_sha256=sha(t))
        print('DISPATCH',label,dispatch[label],flush=True)
    tok=Tokenizer.from_file(str(tokenizer));metric=CHRF(word_order=2)
    for r in rows:r['arms']={}
    for label,(k,m) in ARMS.items():
        out=O/label;log=O/(label+'.log');start=time.monotonic();peak=0
        with log.open('x') as f:
            q=subprocess.Popen([str(D/'loop0-greedy'),str(M),str(A/'panel.txt'),str(out),str(I/'libllama.so')],env=env(k,m),stdout=f,stderr=subprocess.STDOUT)
            try:
                while q.poll() is None:
                    assert time.monotonic()-start<900,'arm timeout'
                    z=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
                    if z.returncode==0:peak=max(peak,int(z.stdout.strip().splitlines()[0]))
                    time.sleep(2)
                assert q.returncode==0,(label,q.returncode)
            finally:
                if q.poll() is None:q.terminate();q.wait(timeout=15)
        assert len(list(out.glob('*.json')))==16
        runs[label]=dict(peak_sample_mib=peak,wall_seconds=time.monotonic()-start,log_sha256=sha(log))
        for i,r in enumerate(rows):
            x=json.loads((out/f'{i}.json').read_text());assert x['mode']==m and x['direction']==(0 if r['direction']=='zh-my' else 1) and x['finish'] in ('stop','length')
            assert x['raw_tokens'] and all(0<=v<120832 for v in x['raw_tokens'])
            assert x['kv_final']==len(r['prompt_ids'])+len(x['raw_tokens'])-2
            text=tok.decode(x['raw_tokens'][:-1] if x['finish']=='stop' else x['raw_tokens'],skip_special_tokens=True)
            r['arms'][label]=dict(x,text=text,sentence_chrf=metric.sentence_score(text,[r['reference']]).score)
        print('ARM',label,runs[label],flush=True)
    summary={}
    for d in ('zh-my','my-zh'):
        a=[r for r in rows if r['direction']==d];z={}
        for label in ARMS:
            v=[r['arms'][label] for r in a];z[label]=dict(chrf=metric.corpus_score([x['text'] for x in v],[[r['reference']] for r in a]).score,length=sum(x['finish']=='length' for x in v),decode_tok_s=sum(len(x['raw_tokens'])-1 for x in v)*1000/sum(x['decode_ms'] for x in v),prefill_ms=sum(x['prefill_ms'] for x in v),changed_vs_k8=sum(x['raw_tokens']!=r['arms']['k8_once']['raw_tokens'] for r,x in zip(a,v)))
        ix=np.random.default_rng(127).integers(0,8,(10000,8));comp={}
        for u,v in [('k4_once','k8_once'),('k4_loop_l18','k8_once'),('k4_loop_l18','k4_once')]:
            delta=np.array([r['arms'][u]['sentence_chrf']-r['arms'][v]['sentence_chrf'] for r in a]);comp[u+'-'+v]=dict(mean=float(delta.mean()),ci95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())
        summary[d]=dict(arms=z,comparisons=comp)
    files={str(f.relative_to(O)):sha(f) for f in list(O.glob('*/*.json'))+list(O.glob('*.log'))+list(O.glob('*-trace.jsonl'))};assert len(files)==57
    result=dict(status='ACTUAL_L02_PAIRED_OUTPUTS_PENDING_SEMANTIC_REVIEW',plan_sha256=ph,dispatch=dispatch,runs=runs,summary=summary,rows=rows,files=files,limits=plan['scope']+' GPU memory sampled; chrF and EOS alone not semantic admission. No L03/L04, native200 or new physical model.')
    print('RESULT',dump(O/'result.json',result),json.dumps(summary),flush=True)
if __name__=='__main__':main()
