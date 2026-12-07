"""Frozen full-block witness, original/off/identity/loop, exact matched GPU placement."""
import hashlib,json,os,pathlib as P,subprocess,time
import numpy as np
R=P.Path.home()/'.cache/mt-pruning'; D=R/'r32-capability-recovery-v2';B=R/'r28-flex/build/bin'; C=R/'r20-r1/conda'; I=R/'r33-evidence-v1/block-loop-runtime-v1'; O=R/'r33-evidence-v1/block-loop-witness-v3'
M=D/'anchor-fusion-v1/k64-q4mp.gguf'; W=D/'ffn-loop-actual-v1/witness.txt'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()
def pin(p,h):assert sha(p)==h,(str(p),sha(p),h)
def dump(p,x):
    with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,sort_keys=True)
    return sha(p)
def main():
    for p,h in [(M,'a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170'),(W,'3be3b138e9b2b96abd8a9afa17260b1f44f98f8c63df4fca5fff9a9ce0d62a6e'),(B/'libllama.so.1.1.0','8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110'),(I/'libllama.so.1.1.0','83b518440e0c5cd87cc2a5b90dfe8f459acff1dba3fc0830d19e2f21ffae69f4'),(I/'build-result.json','8675f7daed1cd827f1d3d483b4877f9f59f2811624b6de60c00d463869b3ac59')]:pin(p,h)
    v=list(map(int,W.read_text().split()));assert v[0]==2;pos=1;meta=[]
    for i in range(2):
        d,n=v[pos:pos+2];pos+=2;assert d in (0,1) and 0<n<1408
        ids=v[pos:pos+n];pos+=n;assert len(ids)==n and all(0<=t<120832 for t in ids)
        meta.append((d,n))
    assert pos==len(v) and {d for d,n in meta}=={0,1}
    O.mkdir(mode=0o700)
    src=P.Path(__file__).with_name('r33_block_loop_witness.cpp')
    exe=O/'witness'
    env=dict(os.environ,PATH=str(C/'bin')+':'+os.environ.get('PATH',''),LD_LIBRARY_PATH=str(C/'lib'))
    cmd=[str(C/'bin/x86_64-conda-linux-gnu-g++'),'-std=c++17','-O2','-I'+str(R/'r28-flex/llama.cpp/include'),'-I'+str(R/'r28-flex/llama.cpp/ggml/include'),str(src),'-L'+str(B),'-lllama','-lggml','-lggml-cpu','-lggml-cuda','-lggml-base','-Wl,-rpath-link,'+str(B),str(C/'targets/x86_64-linux/lib/stubs/libcuda.so'),'-ldl','-o',str(exe)]
    subprocess.run(cmd,env=env,check=True,timeout=120)
    plan=dict(model=sha(M),input=sha(W),runtime=sha(I/'libllama.so'),runner_source=sha(src),runner=sha(exe),gpu_layers=999,context=2048,batch=32,window=[15,19],carry=.125,exit=.25,scope='2 historical prompts, native numerical and EOS witness only, no prospective quality admission')
    ph=dump(O/'plan.json',plan)
    runs={}; rows={}
    def arm(name,mode,lib):
        out=O/name;log=O/(name+'.log')
        e=dict(os.environ,CUDA_VISIBLE_DEVICES='0',LLAMA_EXPERT_USED_OVERRIDE='8',MT_R33_BLOCK_LOOP_MODE=mode,MT_R32_FFN_LOOP_MODE='off',LD_LIBRARY_PATH=str(lib.parent)+':'+str(B)+':'+str(C/'lib'))
        start=time.monotonic();peak=0
        with log.open('x') as f:
            proc=subprocess.Popen([str(exe),str(M),str(W),str(out),str(lib),'999'],stdout=f,stderr=subprocess.STDOUT,env=e)
            try:
                while proc.poll() is None:
                    assert time.monotonic()-start<600,'arm timeout'
                    q=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
                    if q.returncode==0:peak=max(peak,int(q.stdout.strip().splitlines()[0]))
                    time.sleep(1)
                assert proc.returncode==0,(name,proc.returncode,str(log))
            finally:
                if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
        x=[]
        for i,(d,n) in enumerate(meta):
            a=json.loads((out/f'{i}.json').read_text())
            assert a['direction']==d and a['mode']==mode and a['finish']=='stop' and a['raw_tokens']
            assert a['kv_final']==n+len(a['raw_tokens'])-2
            z=np.fromfile(out/f'{i}.logits.f32',dtype='<f4')
            assert z.shape==(120832,) and np.isfinite(z).all()
            x.append(dict(a,first_logits_sha256=sha(out/f'{i}.logits.f32')))
        rows[name]=x
        runs[name]=dict(peak_mib=peak,seconds=time.monotonic()-start,log_sha256=sha(log))
        print('ARM',name,runs[name],flush=True)
    def compare(a,b,exact=False):
        out=[]
        for i in range(2):
            x=np.fromfile(O/a/f'{i}.logits.f32',dtype='<f4').astype(np.float64)
            y=np.fromfile(O/b/f'{i}.logits.f32',dtype='<f4').astype(np.float64)
            z=dict(i=i,relative_l2=float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)),max_abs=float(np.max(np.abs(x-y))),logits_exact=bool(np.array_equal(x,y)),tokens_exact=rows[a][i]['raw_tokens']==rows[b][i]['raw_tokens'])
            out.append(z)
            if exact:assert z['logits_exact'] and z['tokens_exact'],z
            else:assert z['relative_l2']<=1e-5 and z['tokens_exact'],z
        return out
    original=B/'libllama.so.1.1.0';new=I/'libllama.so.1.1.0'
    arm('original','off',original);arm('off','off',new);off=compare('original','off',True)
    arm('identity','identity',new);identity=compare('off','identity')
    arm('loop','loop',new)
    changed=[rows['loop'][i]['raw_tokens']!=rows['off'][i]['raw_tokens'] for i in range(2)]
    diff=[]
    for i in range(2):
        x=np.fromfile(O/'off'/f'{i}.logits.f32',dtype='<f4').astype(np.float64)
        y=np.fromfile(O/'loop'/f'{i}.logits.f32',dtype='<f4').astype(np.float64)
        diff.append(float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)))
    assert max(diff)>1e-7,'nonzero loop ineffective'
    files={str(p.relative_to(O)):sha(p) for p in O.glob('*/*') if p.is_file()}
    files.update({str(p.relative_to(O)):sha(p) for p in O.glob('*.log')})
    result=dict(status='ACTUAL_FULL_BLOCK_NATIVE_WITNESS_PASS',plan_sha256=ph,runs=runs,off_parity=off,identity_parity=identity,nonzero_loop_first_logit_relative_l2=diff,nonzero_loop_token_changed=changed,rows=rows,files=files,admitted_for_quality=False,scope=plan['scope'])
    print('RESULT',dump(O/'result.json',result),json.dumps({k:v for k,v in result.items() if k not in ('rows','files')},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
