"""Quantized retention of the low-LR K64 LoRA delta.

For each merged target tensor: dequantize control Q4 (robust64) and tuned Q4,
compare against the F16-level adapter delta (B@A)*2 from the checkpoint.
Reports how much of the LoRA update survives Q4_K_M and whether the surviving
change is aligned with the update or quantization noise. CPU only, no inference.
"""
import hashlib,importlib.util,json,pathlib,sys
P=pathlib.Path
R=P("/home/cc/.cache/mt-pruning")
D=R/"r30-k64-distill-v2/delivery"
CTRL=R/"r28-candidates/robust64-q4_k_m.gguf"
CTRL_SHA="b0bcd20f43f76cf4a7a54cc55148413f4962c001508d2209e6d4968409ac4731"
sys.path.insert(0,str(R/"r28-flex/llama.cpp/gguf-py"))
import numpy as np,gguf,torch
from gguf import quants
def need(v,m):
    if not v:raise ValueError(m)
def main():
    spec=importlib.util.spec_from_file_location("merge",R/"r30-k64-distill-v2/merge.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    mapping=m.pairs();ck=R/"r28-candidates/robust64-q4_k_m.gguf"
    need(m.sha(ck)==CTRL_SHA,"control")
    ctrl={t.name:t for t in gguf.GGUFReader(ck).tensors}
    torch.set_num_threads(2)
    out={}
    for arm in ("teacher","reference"):
        d=D/arm;q=json.loads((d/"q4-receipt.json").read_text());mr=json.loads((d/"merge-receipt.json").read_text())
        need(q["status"]=="COMPLETE_MATCHED_Q4_RESEARCH" and m.sha(d/"k64-distill-q4_k_m.gguf")==q["tuned_q4_sha256"],"tuned digest")
        st=torch.load(R/"r30-k64-distill-v2/runs"/("r30-k64-distill-"+arm+"-v2")/"step-8.pt",map_location="cpu",weights_only=True)
        ad=st["adapters"];tuned={t.name:t for t in gguf.GGUFReader(d/"k64-distill-q4_k_m.gguf").tensors}
        rows=[]
        for key,hf,gg in mapping:
            w0=quants.dequantize(ctrl[gg].data,ctrl[gg].tensor_type).astype(np.float64)
            w1=quants.dequantize(tuned[gg].data,tuned[gg].tensor_type).astype(np.float64)
            need(w0.shape==w1.shape,"shape")
            A,B=ad[key+".A"],ad[key+".B"]
            dl=(B@A).float().numpy().astype(np.float64)*2
            need(dl.shape==w0.shape,"delta shape")
            dq=w1-w0;changed=dq!=0
            rows.append(dict(name=gg,n=int(w0.size),q4_changed=int(changed.sum()),q4_changed_frac=float(changed.mean()),
                rms_w=float(np.sqrt((w0**2).mean())),rms_lora_f16=float(np.sqrt((dl**2).mean())),rms_q4_delta=float(np.sqrt((dq**2).mean())),
                cos_q4_vs_lora=float((dq*dl).sum()/max(1e-30,np.sqrt((dq**2).sum()*(dl**2).sum()))),
                cos_w_vs_lora=float((w0*dl).sum()/max(1e-30,np.sqrt((w0**2).sum()*(dl**2).sum()))),
                lora_rel_rms=float(np.sqrt((dl**2).mean())/max(1e-30,np.sqrt((w0**2).mean())))))
        n=sum(r["n"] for r in rows);ch=sum(r["q4_changed"] for r in rows)
        sw=sum(r["rms_w"]**2*r["n"] for r in rows);sl=sum(r["rms_lora_f16"]**2*r["n"] for r in rows);sq=sum(r["rms_q4_delta"]**2*r["n"] for r in rows)
        out[arm]=dict(tensors=len(rows),weights=n,q4_changed_weights=ch,q4_changed_frac=ch/n,
            lora_rel_rms=(sl/sw)**.5,q4_delta_rel_rms=(sq/sw)**.5,retention_energy=(sq/sl)**.5 if sl else None,
            mean_cos_q4_vs_lora=float(np.mean([r["cos_q4_vs_lora"] for r in rows])),mean_cos_w_vs_lora=float(np.mean([r["cos_w_vs_lora"] for r in rows])),
            tensors_with_zero_q4_change=sum(1 for r in rows if r["q4_changed"]==0),per_tensor=rows)
        print(arm,json.dumps({k:v for k,v in out[arm].items() if k!="per_tensor"}),flush=True)
    dest=P(sys.argv[1])
    with dest.open("x") as f:json.dump(dict(status="Q4_LORA_RETENTION_DIAGNOSTIC_RESEARCH_ONLY",control_q4_sha256=CTRL_SHA,arms=out,
        limitations="Dequantized Q4_K_M comparison of 336 merged attention/shared tensors; routed experts untouched; not a translation-quality measure."),f,indent=1)
if __name__=="__main__":main()
