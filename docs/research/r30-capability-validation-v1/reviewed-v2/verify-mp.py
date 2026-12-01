"""Verify a mixed-precision (q4mp) K64 candidate against the mixed-precision control:
every non-target tensor byte-identical to the control, every LoRA target kept in
F16, and (when the merged F16 is given) each target payload exactly equal to it.
Proves tuned-vs-control differs only by the merged F16 delta. CPU only.
Usage: python -I -B verify-mp.py <control_q4mp> <tuned_q4mp> [<tuned_f16>] <out.json>
"""
import hashlib,json,pathlib,sys
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning")
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"))
import numpy as np,gguf
TARGETS=set()
for l in range(48):
    for gn in ("q","k","v","output"):TARGETS.add(f"blk.{l}.attn_{gn}.weight")
    for a in ("gate","up","down"):TARGETS.add(f"blk.{l}.ffn_{a}"+("_shexp" if l else "")+".weight")
def need(v,m):
    if not v:raise ValueError(m)
def digest(t):
    h=hashlib.sha256();v=memoryview(t.data).cast("B")
    for i in range(0,len(v),8<<20):h.update(v[i:i+(8<<20)])
    return h.hexdigest()
def main(ctrl,tuned,f16,out):
    need(len(TARGETS)==336,"target set")
    c={t.name:t for t in gguf.GGUFReader(ctrl).tensors};u={t.name:t for t in gguf.GGUFReader(tuned).tensors}
    need(set(c)==set(u) and len(c)==766,"tensor inventory")
    same=0;unexpected=[];targets=[];types={}
    for k,t in c.items():
        s=u[k];need(t.tensor_type==s.tensor_type and tuple(t.shape)==tuple(s.shape),"type/shape "+k)
        types[str(s.tensor_type)]=types.get(str(s.tensor_type),0)+1
        eq=digest(t)==digest(s)
        if k in TARGETS:
            need(s.tensor_type==gguf.GGMLQuantizationType.F16,"target not F16 "+k)
            if f16:
                f={x.name:x for x in gguf.GGUFReader(f16).tensors}[k];need(f.tensor_type==gguf.GGMLQuantizationType.F16 and digest(f)==digest(s),"F16 payload mismatch "+k)
            targets.append(dict(name=k,changed_vs_control=int((np.frombuffer(s.data,dtype=np.float16)!=np.frombuffer(t.data,dtype=np.float16)).sum()),elements=int(np.prod(s.shape))))
        elif eq:same+=1
        else:unexpected.append(k)
    changed=sum(x["changed_vs_control"] for x in targets);n=sum(x["elements"] for x in targets)
    res=dict(status="PASS_MIXED_PRECISION_PROVENANCE" if not unexpected else "FAIL_NON_TARGET_DIFFERENCE",control=str(ctrl),tuned=str(tuned),tuned_f16=str(f16) if f16 else None,same_untouched=same,unexpected_untouched_differences=unexpected,targets_f16=len(targets),target_elements=n,target_elements_changed_vs_control=changed,target_changed_frac=changed/max(1,n),tensor_types=types,limitations="Byte-level provenance of the export only; not a translation-quality measure.")
    with P(out).open("x") as f:json.dump(res,f,indent=2)
    print(json.dumps({k:v for k,v in res.items() if k not in ("limitations",)}),flush=True)
    need(not unexpected,"non-target tensors differ")
if __name__=="__main__":main(*sys.argv[1:5])
