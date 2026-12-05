"""Component factorial traces: reuse exact baseline/anchor/fusion wave."""
import pathlib as P, json, hashlib, collections as C, importlib.util
import numpy as np
R=P.Path.home()/".cache/mt-pruning"; D=R/"r32-capability-recovery-v2"; O=D/"component-intervention-v1"; W=D/"whole-model-wave-v1"
spec=importlib.util.spec_from_file_location("wave",D/"whole-model-wave.py"); w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
def main():
    w.check(W/"result.json","7f9f6ef551e0a4577421f4717960bd342b65d00eef4009fcac9e97cee6fca515")
    w.check(O/"receipt.json","54e7f45a2b900bad07139fc8f17642fdf6a8ac356394026ff0ef19fdef475dd4")
    w.check(D/"whole-model-wave.py","475e6b2b952e0a9d098c5a136dff0a947c43b8337badc2b252f1b526d013b2c1")
    old=w.rd(W/"result.json"); p=w.rd(W/"plan.json");w.check(W/"inputs.txt",p["input_sha256"])
    mask=w.rd(R/"r28-mask-design/out/mask-robust64.json");mask=mask.get("kept") or mask
    assert hashlib.sha256(json.dumps(mask,sort_keys=True,separators=(",",":")).encode()).hexdigest()=="b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3"
    for n in ("attention","ffn"): assert len(list((O/n).glob("*.bin")))==24
    traces={}; records=[]; layers=[]
    for i,row in enumerate(p["rows"]):
        tr={}
        for name in ("teacher","base","s214","fusion","attention","ffn"):
            for on in (0,1):
                if name in ("teacher","base"): path=D/("teacher" if name=="teacher" else "student")/f'{row["source_index"]}-{on}.bin'
                else: path=(W if name in ("s214","fusion") else O)/name/f"{i}-{on}.bin"
                key=str(path.relative_to(D));h=w.sha(path)
                if name not in ("attention","ffn"): assert h==old["files"][key],key
                traces[key]=h;tr[name,on]=w.read_trace(path,row,128 if name=="teacher" else 64,on)
        for steps in zip(*(tr[k] for k in tr)):
            z=dict(zip(tr,steps));pos,ph,teacher,_=z["teacher",0];assert all(v[:2]==(pos,ph) for v in steps)
            for name in ("s214","attention","ffn","fusion"):
                a=z[name,0][2];st=z[name,1][3];tt=z["teacher",1][3];anchor=z["s214",1][3]
                records.append(dict(id=row["id"],direction=row["direction"],phase=ph,position=pos,model=name,teacher_kl=w.kl(teacher,a),anchor_kl=w.kl(z["s214",0][2],a),observer_kl=w.kl(a,z[name,1][2])))
                for l in range(48):
                    k=str(l);r=dict(id=row["id"],direction=row["direction"],phase=ph,position=pos,model=name,layer=l)
                    for tag in ("ffn_norm","l_out"):
                        t=tag+"-"+k;r[tag+"_anchor_rel"]=w.rel(anchor[t],st[t]);r[tag+"_teacher_rel"]=w.rel(tt[t],st[t])
                    if l:
                        t="ffn_moe_out-"+k;r["moe_anchor_rel"]=w.rel(anchor[t],st[t])
                        route=lambda v,teacher:set(int(x) if teacher else mask[k][int(x)] for x in v["ffn_moe_topk-"+k])
                        a0,t0,c0=route(anchor,False),route(tt,True),route(st,False);assert len(a0)==len(t0)==len(c0)==8
                        r["route_anchor_overlap"]=len(a0&c0);r["route_teacher_overlap"]=len(t0&c0)
                    layers.append(r)
    assert len(traces)==144 and len([k for k in traces if k.startswith("component-intervention-v1/")])==48
    def bal(rows,k):
        by=C.defaultdict(list)
        for r in rows:by[r["id"]].append(float(r[k]))
        assert len(by)==6
        return float(np.mean([np.mean(x) for x in by.values()]))
    groups={}; detail={}
    arms=("s214","attention","ffn","fusion")
    for d in ("zh-my","my-zh"):
        for ph in ("prefill","decode"):
            group={}
            for a in arms:
                rr=[r for r in records if (r["direction"],r["phase"],r["model"])==(d,ph,a)]
                ll=[r for r in layers if (r["direction"],r["phase"],r["model"])==(d,ph,a)]
                group[a]={k:bal(rr,k) for k in ("teacher_kl","anchor_kl","observer_kl")}
                group[a]["route_anchor_overlap"]=bal([r for r in ll if r["layer"]],"route_anchor_overlap")
                group[a]["route_teacher_overlap"]=bal([r for r in ll if r["layer"]],"route_teacher_overlap")
                group[a]["last_layer_teacher_rel"]=bal([r for r in ll if r["layer"]==47],"l_out_teacher_rel")
                detail[d+"/"+ph+"/"+a]=[dict(layer=l,**{k:bal([r for r in ll if r["layer"]==l],k) for k in ("ffn_norm_anchor_rel","l_out_anchor_rel","l_out_teacher_rel")+(("moe_anchor_rel","route_anchor_overlap","route_teacher_overlap") if l else ())}) for l in range(48)]
            group["teacher_kl_interaction"]=group["fusion"]["teacher_kl"]-group["attention"]["teacher_kl"]-group["ffn"]["teacher_kl"]+group["s214"]["teacher_kl"]
            groups[d+"/"+ph]=group
    ph=w.save(O/"factorial-trace-positions.json",records);lh=w.save(O/"factorial-trace-layers.json",layers)
    result={"status":"ACTUAL_MATCHED_COMPONENT_TRACE_OBSERVATION","files":traces,"groups":groups,"layers":detail,"positions_sha256":ph,"layers_sha256":lh,"limits":"12 historical calibration prompts, fixed teacher prefix, prefill chunk endpoints, teacher Q4 vs MP, observer effect; cross-state observations not local causality; descriptive interaction, no significance claim."}
    print("RESULT",w.save(O/"factorial-trace-result.json",result),json.dumps(groups),flush=True)
if __name__=="__main__":main()
