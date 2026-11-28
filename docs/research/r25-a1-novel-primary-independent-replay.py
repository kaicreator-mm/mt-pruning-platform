"""Independent stdlib receipt/aggregate replay for R25 A1.

This is an independent script environment, not non-author review or fresh model
inference. It never imports the capture runner or its numerical environment.
"""
import argparse,hashlib,json,math,os,pathlib,sys,time,uuid
P=pathlib.Path;R=P.home()/".cache/mt-pruning";RR=R/"r23-results"
GPU=R/"r23-cuda-chunk-search-v1";USB=R/"r23g-recovery-ssd-38ed4798"
REC="ae81e98342add7ea9d366f0d1f1c7fa2d5e6f84c432331a6870ecc25ff72d5ad"
GPU_PLAN="2e9221141b0038fffd5706993c79d2f3ea9b5b8cfda986819ec3d4c44206447b"
PARENT_PLAN="a80858f97ff201b3cf62f25c779ab0786bb6d0a60973204c6fc1f3dd1f8c700b"
LAYERS=tuple(range(1,48))
def need(x,m):
    if not x:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def pin(p,h):
    need(p.is_file() and not p.is_symlink(),"regular "+str(p));b=p.read_bytes();need(sha(b)==h,"sha256 "+str(p));return b
def blob(b):return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def pinblob(p,h):
    b=p.read_bytes();need(blob(b)==h,"blob "+str(p));return b
def mean(v):return math.fsum(v)/len(v)
def publish(p,x):
    b=canon(x)+b"\n";need(not p.exists(),"replay output exists");t=p.with_name("."+p.name+uuid.uuid4().hex+".tmp")
    with t.open("xb") as f:f.write(b);f.flush();os.fsync(f.fileno())
    os.replace(t,p);return sha(b)
def check_mask(m):
    need(set(m)==set(map(str,LAYERS)),"layers")
    for v in m.values():need(len(v)==96 and v==sorted(set(v)) and all(type(i) is int and 0<=i<128 for i in v),"96 IDs")
def reconstruct(plan):
    gpu=json.loads(pin(GPU/"gpu-propagation-plan.json",GPU_PLAN));pd=json.loads(pin(RR/"r23h-all8-one-swap-prefill-v1/plan.json",PARENT_PLAN));parent=next(x["kept"] for x in pd["candidates"] if x["name"]=="l42_remove63_add120")
    need(gpu["rows"]==[r["id"] for r in plan["rows"]],"frozen rows");need(len(gpu["novel"])==19,"19 names")
    byname={c["name"]:c for c in plan["candidates"]};need(set(byname)==set(gpu["novel"]),"candidate names")
    for i,n in enumerate(gpu["novel"]):
        m=gpu["novel_masks"][n];check_mask(m);c=byname[n];need(m==c["kept"] and sha(canon(m))==gpu["masks"][n]==c["mask_sha256"],"mask binding")
        changes=[]
        for l in map(str,LAYERS):
            rem=sorted(set(parent[l])-set(m[l]));add=sorted(set(m[l])-set(parent[l]))
            if rem or add:need(len(rem)==len(add)==1,"one swap");changes.append(dict(layer=int(l),remove=rem[0],add=add[0]))
        need(changes==c["changes"] and len(changes) in (2,3) and c["wave"]==(i//6+1 if i<12 else 3),"changes/wave")
def check_receipt(x,c,r,index,ah):
    need(x["status"]=="PROPAGATED_FIXED_TRAJECTORY_DIAGNOSTIC_NOT_QUALITY" and x["teacher_restored"] is True and x["teacher"]==plan_global["teacher"] and x["admission_sha256"]==ah,"status/provenance")
    need(x["index"]==index and x["id"]==r["id"] and x["line"]==r["line"] and x["direction"]==r["direction"] and x["consumed_prefix"]==r["teacher_prefix_tokens"] and x["mask_sha256"]==c["mask_sha256"],"row/mask")
    want={(l,"prefill" if j==0 else "decode",j) for l in LAYERS for j in range(9)}
    for side in ("original96","candidate96"):
        a=x[side];need({(q["layer"],q["phase"],q["step"]) for q in a["layer"]}==want and len(a["layer"])==423,"layer inventory")
        for q in a["layer"]:
            need(q["tokens"]==(2 if q["step"]==0 else 1) and type(q["exact_sets"]) is int and 0<=q["exact_sets"]<=q["tokens"],"route counts")
            need(all(math.isfinite(q[k]) and q[k]>=0 for k in ("hidden_input_nmse","moe_output_nmse","mean_overlap")) and q["mean_overlap"]<=8,"layer values")
        need(len(a["logits"])==9,"logit rows")
        for key in ("teacher_hashes","masked_hashes"):
            need(len(a[key])==9 and all(q["step"]==j and len(q["sha256"])==64 and type(q["next"]) is int and q["next"]>=0 for j,q in enumerate(a[key])),"logit hashes")
        for j,q in enumerate(a["logits"]):
            need(q["step"]==j and math.isfinite(q["nmse"]) and math.isfinite(q["teacher_to_masked_kl"]) and q["teacher_argmax"]==a["teacher_hashes"][j]["next"] and q["masked_argmax"]==a["masked_hashes"][j]["next"],"logit values")
    need(x["original96"]["teacher_hashes"]==x["candidate96"]["teacher_hashes"],"same teacher")
def aggregate(rs):
    need(len(rs)==10,"10 receipts");groups={}
    for d in ("zh-my","my-zh"):
        for phase in ("prefill","decode"):
            g=d+"/"+phase;groups[g]={}
            for side in ("original96","candidate96"):
                z=[v for x in rs if x["direction"]==d for v in x[side]["logits"] if (v["step"]==0)==(phase=="prefill")]
                need(len(z)==(8 if d=="zh-my" else 2)*(1 if phase=="prefill" else 8),"positions")
                groups[g][side]=dict(kl=mean([v["teacher_to_masked_kl"] for v in z]),nmse=mean([v["nmse"] for v in z]),argmax_mismatch=sum(v["teacher_argmax"]!=v["masked_argmax"] for v in z),positions=len(z))
    violations=[g+"/"+k for g in groups for k in ("kl","nmse","argmax_mismatch") if groups[g]["candidate96"][k]>groups[g]["original96"][k]+1e-12]
    gaps={g+"/"+k:groups[g]["candidate96"][k]-groups[g]["original96"][k] for g in groups for k in ("kl","nmse","argmax_mismatch")}
    return groups,violations,gaps
def frontier(groups):
    ans=[]
    for n in sorted(groups):
        a=[groups[n][g]["candidate96"][k] for g in sorted(groups[n]) for k in ("kl","nmse","argmax_mismatch")];dominated=False
        for q in sorted(groups):
            if q==n:continue
            b=[groups[q][g]["candidate96"][k] for g in sorted(groups[q]) for k in ("kl","nmse","argmax_mismatch")]
            if all(x<=y+1e-12 for x,y in zip(b,a)) and any(x<y-1e-12 for x,y in zip(b,a)):dominated=True;break
        if not dominated:ans.append(n)
    return ans
def replay(root):
    global plan_global
    pm=json.loads((root/"prepare-manifest.json").read_bytes());plan=json.loads(pin(root/"run-plan.json",pm["run_plan_sha256"]));plan_global=plan
    admission=json.loads(pin(root/"admission.json",pm["admission_sha256"]));json.loads(pin(root/"a0-inventory.json",pm["a0_inventory_sha256"]));ah=pm["admission_sha256"]
    need(plan["research"]==pm["research"]==admission["research"] and admission["run_plan_sha256"]==pm["run_plan_sha256"],"source/admission")
    need((root/"exit-code").read_text().strip()=="0" and json.loads((root/"terminal.json").read_bytes())["status"]=="R25_A1_COMPLETE_NOT_TRANSLATION_QUALITY","terminal")
    reconstruct(plan);manifest=json.loads((root/"receipt-manifest.json").read_bytes())["receipts"];need(len(manifest)==190,"190 manifest rows")
    keys=set();paths=set();bykey={}
    for q in manifest:
        key=(q["candidate"],q["index"]);need(key not in keys and q["path"] not in paths,"duplicate receipt");keys.add(key);paths.add(q["path"]);bykey[key]=q
    need(keys=={(c["name"],i) for c in plan["candidates"] for i in plan["indices"]},"exact key coverage")
    recovery=json.loads(pin(USB/"recovery-receipt.json",REC));old={}
    for i in plan["indices"]:old[i]=json.loads(pin(RR/"r23g-l38-propagation-v1"/f"{i:02d}.json",recovery["receipt_sha256"][i]))
    caps={}
    for c in plan["candidates"]:
        rs=[]
        for index,r in zip(plan["indices"],plan["rows"]):
            q=bykey[(c["name"],index)];need(q["path"]==f"wave-{c['wave']}/{c['name']}-{index:02d}.json" and q["id"]==r["id"],"receipt path/id")
            raw=pin(root/q["path"],q["sha256"]);x=json.loads(raw);check_receipt(x,c,r,index,ah);need(x["original96"]==old[index]["original96"],"historical original96");rs.append(x)
        caps[c["name"]]=rs
    groups={};viol={};gaps={};eligible=[]
    for n,rs in caps.items():groups[n],viol[n],gaps[n]=aggregate(rs);eligible += [n] if not viol[n] else []
    eligible.sort();report_raw=(root/"report.json").read_bytes();report=json.loads(report_raw)
    need(report["groups"]==groups and report["violations"]==viol and report["gaps"]==gaps,"overall aggregates")
    need(report["primary_gate_pass"]==eligible and report["pareto_frontier"]==frontier(groups),"overall gate/frontier")
    need(report["completed_candidates"]==19 and report["completed_candidate_trajectories"]==190 and report["completed_control_teacher_trajectories"]==report["completed_control_original96_trajectories"]==10,"counts")
    for w in (1,2,3):
        wr=json.loads(pin(root/f"wave-{w}"/"report.json",report["wave_report_sha256"][str(w)]));names=[c["name"] for c in plan["candidates"] if c["wave"]==w];wg={n:groups[n] for n in names};wv={n:viol[n] for n in names};wp=sorted(n for n in names if not viol[n])
        need(wr["groups"]==wg and wr["violations"]==wv and wr["primary_gate_pass"]==wp and wr["pareto_frontier"]==frontier(wg),"wave "+str(w))
    out=dict(status="R25_A1_INDEPENDENT_SCRIPT_REPLAY_PASS",actual_independence="separate stdlib Python process and independently implemented receipt/aggregate replay on V100; not non-author review or independent model inference",python=sys.version,research=plan["research"],run_plan_sha256=pm["run_plan_sha256"],admission_sha256=ah,report_sha256=sha(report_raw),receipt_manifest_sha256=sha((root/"receipt-manifest.json").read_bytes()),receipts_verified=190,candidates_verified=19,historical_original96_rows_verified=10,primary_gate_pass=eligible,pareto_frontier=frontier(groups),next_node="A2" if eligible else "A3.1",translation_quality="NOT_RUN",holdout_fresh="NOT_OPENED",time=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
    h=publish(root/"independent-script-replay.json",out);print(json.dumps(dict(status=out["status"],report_sha256=h,primary_gate_pass=eligible,next_node=out["next_node"]),sort_keys=True))
def selftest():
    g={}
    for n,base in (("a",1.0),("b",2.0)):
        g[n]={d+"/"+p:{side:dict(kl=base,nmse=base,argmax_mismatch=int(base)) for side in ("original96","candidate96")} for d in ("zh-my","my-zh") for p in ("prefill","decode")}
    need(frontier(g)==["a"],"pareto selftest")
    try:mean([])
    except Exception:pass
    else:raise AssertionError("empty mean")
    print(json.dumps(dict(status="PASS_R25_REPLAY_SELFTEST",real_receipts="NOT_RUN")))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=P,default=R/"r25-a1-novel-primary-v1");ap.add_argument("--selftest",action="store_true");q=ap.parse_args()
    if q.selftest:selftest()
    else:replay(q.root)
if __name__=="__main__":main()
