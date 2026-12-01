"""Verify a mixed-precision (q4mp) K64 candidate against the mixed-precision control:
every non-target tensor byte-identical to the control, every LoRA target kept in
F16, and (when the merged F16 is given) each target payload exactly equal to it.
Proves tuned-vs-control differs only by the merged F16 delta. CPU only.
Usage: python -I -B verify-mp.py <control_q4mp> <tuned_q4mp> [<tuned_f16>] <out.json>
"""
import hashlib,json,os,pathlib,sys
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning")
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"))
import numpy as np,gguf
ROUTER_TARGETS={f"blk.{l}.ffn_gate_inp.weight" for l in range(1,48)}
ROUTER=os.environ.get("ROUTER_TARGETS")=="1"   # k64r exports also carry router LoRA deltas (F32 tensors)
TARGETS=set()
for l in range(48):
    for gn in ("q","k","v","output"):TARGETS.add(f"blk.{l}.attn_{gn}.weight")
    for a in ("gate","up","down"):TARGETS.add(f"blk.{l}.ffn_{a}"+("_shexp" if l else "")+".weight")
if ROUTER:TARGETS|=ROUTER_TARGETS
def need(v,m):
    if not v:raise ValueError(m)
def digest(t):
    h=hashlib.sha256();v=memoryview(t.data).cast("B")
    for i in range(0,len(v),8<<20):h.update(v[i:i+(8<<20)])
    return h.hexdigest()
def main(ctrl,tuned,f16,out):
    need(len(TARGETS)==(383 if ROUTER else 336),"target set")
    c={t.name:t for t in gguf.GGUFReader(ctrl).tensors};u={t.name:t for t in gguf.GGUFReader(tuned).tensors}
    need(set(c)==set(u) and len(c)==766,"tensor inventory")
    fm={x.name:x for x in gguf.GGUFReader(f16).tensors} if f16 else {}
    names=sorted(c);targets=sorted(TARGETS&set(c));same=0;unexpected=[];targets_changed=[];types={}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:   # hashlib releases the GIL; a serial pass is ~7 min per file
        dc=dict(zip(names,ex.map(lambda k:digest(c[k]),names)));du=dict(zip(names,ex.map(lambda k:digest(u[k]),names)))
        if fm:df=dict(zip(targets,ex.map(lambda k:digest(fm[k]),targets)))
    for k,t in c.items():
        s=u[k];need(t.tensor_type==s.tensor_type and tuple(t.shape)==tuple(s.shape),"type/shape "+k)
        types[str(s.tensor_type)]=types.get(str(s.tensor_type),0)+1
        if k in TARGETS:
            want=gguf.GGMLQuantizationType.F32 if k in ROUTER_TARGETS else gguf.GGMLQuantizationType.F16
            need(s.tensor_type==want,"target type "+k)
            if fm:need(fm[k].tensor_type==want and df[k]==du[k],"payload mismatch "+k)
            targets_changed.append(dict(name=k,changed_vs_control=int((np.frombuffer(s.data,dtype=s.data.dtype)!=np.frombuffer(t.data,dtype=t.data.dtype)).sum()),elements=int(np.prod(s.shape))))
        elif dc[k]==du[k]:same+=1
        else:unexpected.append(k)
    changed=sum(x["changed_vs_control"] for x in targets_changed);n=sum(x["elements"] for x in targets_changed)
    res=dict(status="PASS_MIXED_PRECISION_PROVENANCE" if not unexpected else "FAIL_NON_TARGET_DIFFERENCE",control=str(ctrl),tuned=str(tuned),tuned_f16=str(f16) if f16 else None,same_untouched=same,unexpected_untouched_differences=unexpected,targets_f16=len(targets_changed),target_elements=n,target_elements_changed_vs_control=changed,target_changed_frac=changed/max(1,n),tensor_types=types,limitations="Byte-level provenance of the export only; not a translation-quality measure.")
    with P(out).open("x") as f:json.dump(res,f,indent=2)
    print(json.dumps({k:v for k,v in res.items() if k not in ("limitations",)}),flush=True)
    need(not unexpected,"non-target tensors differ")
if __name__=="__main__":main(*sys.argv[1:5])
