"""Build the deterministic R25 A3.1 24-mask Fit-only search plan.

No model inference. Candidates are exact-Fit recombinations around the three
nearest A1 masks plus predeclared complementary swaps; all known masks are
removed by digest before freezing the 24 unique candidates.
"""
import argparse,hashlib,itertools,json,os,pathlib,uuid
P=pathlib.Path;R=P.home()/".cache/mt-pruning";RR=R/"r23-results"
A1=R/"r25-a1-novel-primary-v1";GPU=R/"r23-cuda-chunk-search-v1";SCREEN=R/"r23h-pareto-screen-v1"
GPU_PLAN="2e9221141b0038fffd5706993c79d2f3ea9b5b8cfda986819ec3d4c44206447b"
A1_REPORT="4f074568638ac0115f14534600133b52e7a39f90ac3c69096a2fb4cff6d8365b"
A1_REPLAY="ec0db85dcfc19c9d1f429979ac210c12b369d48da5e4fb4db57d16cb4686808a"
PARENT_PLAN="a80858f97ff201b3cf62f25c779ab0786bb6d0a60973204c6fc1f3dd1f8c700b"
ORIGINAL_BLOB="d8bcafe0fe1d8c6bacd0a425dfde57890b18f1ed"
LAYERS=tuple(range(1,48))
def need(x,m):
    if not x:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def pin(p,h):
    need(p.is_file() and not p.is_symlink(),"regular "+str(p));b=p.read_bytes();need(sha(b)==h,"pin "+str(p));return b
def pinblob(p,h):
    b=p.read_bytes();need(hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==h,"blob "+str(p));return b
def publish(p,x):
    need(not p.exists(),"output exists "+str(p));b=canon(x)+b"\n";t=p.with_name("."+p.name+uuid.uuid4().hex+".tmp")
    with t.open("xb") as f:f.write(b);f.flush();os.fsync(f.fileno())
    os.replace(t,p);return sha(b)
def mask(m):
    need(set(m)==set(map(str,LAYERS)) and all(len(v)==96 and v==sorted(set(v)) and all(type(i) is int and 0<=i<128 for i in v) for v in m.values()),"47x96 mask")
def changes(parent,m):
    out=[]
    for l in map(str,LAYERS):
        rem=sorted(set(parent[l])-set(m[l]));add=sorted(set(m[l])-set(parent[l]))
        if rem or add:need(len(rem)==len(add)==1,"single swap "+l);out.append(dict(layer=int(l),remove=rem[0],add=add[0]))
    return out
def swap(m,layer,remove,add):
    out={k:v[:] for k,v in m.items()};l=str(layer);need(remove in out[l] and add not in out[l],"applicable swap");out[l]=sorted((set(out[l])-{remove})|{add});mask(out);return out
def seen_inventory(a1plan,gpu,parent):
    seen={v for v in gpu["masks"].values() if isinstance(v,str)}|{c["mask_sha256"] for c in a1plan["candidates"]}|{sha(canon(parent))};sources=[]
    for c in a1plan["candidates"]:seen.add(c["mask_sha256"])
    original=json.loads(pinblob(SCREEN/"original.json",ORIGINAL_BLOB))["candidates"]["96"]["kept"];seen.add(sha(canon(original)))
    paths=[RR/"r23h-l42-l10-l15-primary-v1/admission.json",RR/"r23h-l42-l40-decode-targeted-primary-v1/admission.json",RR/"r23h-all8-one-swap-primary-v1/admission.json",RR/"r23h-all8-one-swap-prefill-v1/plan.json"]
    for p in paths:
        raw=p.read_bytes();d=json.loads(raw);sources.append(dict(path=str(p),sha256=sha(raw)))
        if isinstance(d.get("candidates"),dict):seen.update(d["candidates"].values())
        if isinstance(d.get("candidates"),list):seen.update(c["mask_sha256"] for c in d["candidates"])
        if isinstance(d.get("baselines"),list):seen.update(c["mask_sha256"] for c in d["baselines"])
    need(len(seen)>=50,"broad seen registry");return seen,sources
def build_plan():
    pm=json.loads((A1/"prepare-manifest.json").read_bytes());a1plan=json.loads(pin(A1/"run-plan.json",pm["run_plan_sha256"]));report=json.loads(pin(A1/"report.json",A1_REPORT));replay=json.loads(pin(A1/"independent-script-replay.json",A1_REPLAY))
    need(report["primary_gate_pass"]==[] and replay["status"]=="R25_A1_INDEPENDENT_SCRIPT_REPLAY_PASS" and replay["primary_gate_pass"]==[] and replay["next_node"]=="A3.1","A1 rejection/replay")
    gpu=json.loads(pin(GPU/"gpu-propagation-plan.json",GPU_PLAN));pd=json.loads(pin(RR/"r23h-all8-one-swap-prefill-v1/plan.json",PARENT_PLAN));parent=next(x["kept"] for x in pd["candidates"] if x["name"]=="l42_remove63_add120");mask(parent)
    byname={c["name"]:c for c in a1plan["candidates"]};genes={}
    for layer in (25,32,34,36,39):
        found=[q for c in a1plan["candidates"] for q in c["changes"] if q["layer"]==layer];need(found and all(q==found[0] for q in found),"consistent gene "+str(layer));genes[layer]=found[0]
    seen,sources=seen_inventory(a1plan,gpu,parent);pool=[];local=set();excluded=[]
    def add(name,m,family):
        h=sha(canon(m));ch=changes(parent,m);need(2<=len(ch)<=5,"bounded changed layers")
        item=dict(name=name,kept=m,mask_sha256=h,changes=ch,wave=1,family=family)
        if h in seen or h in local:excluded.append(dict(name=name,mask_sha256=h,reason="PREVIOUS_OR_DUPLICATE"));return
        local.add(h);pool.append(item)
    def recombine(name,layers):
        m={k:v[:] for k,v in parent.items()}
        for l in layers:m=swap(m,l,genes[l]["remove"],genes[l]["add"])
        add(name,m,"exact_A1_swap_recombination")
    recombine("pair_32_36",(32,36))
    for ls in itertools.combinations((25,32,34,36,39),4):recombine("quad_"+"_".join(map(str,sorted(ls,reverse=True))),ls)
    recombine("quint_39_36_34_32_25",(25,32,34,36,39))
    bases=("joint_39_36","joint_32_34_25","joint_39_32")
    for n in bases:add(n+"__l10_100_42",swap(byname[n]["kept"],10,100,42),"decode_NMSE_complement")
    for n in bases:
        for rem,addid in ((58,13),(58,84),(62,13),(62,84)):add(n+f"__l40_{rem}_{addid}",swap(byname[n]["kept"],40,rem,addid),"decode_layer40_factorial")
    for n in bases:
        for rem,addid in ((4,6),(71,64)):add(n+f"__l15_{rem}_{addid}",swap(byname[n]["kept"],15,rem,addid),"bidirectional_layer15_complement")
    need(len(pool)>=24,"24 unique candidates after seen filtering");candidates=pool[:24];excluded += [dict(name=c["name"],mask_sha256=c["mask_sha256"],reason="OVER_BUDGET") for c in pool[24:]]
    return dict(status="R25_A3_ROUND1_FROZEN_FIT_ONLY_PLAN",round=1,parent_a1_run_plan_sha256=pm["run_plan_sha256"],parent_a1_report_sha256=A1_REPORT,parent_a1_independent_replay_sha256=A1_REPLAY,gpu_plan_sha256=GPU_PLAN,parent_l42_mask_sha256=sha(canon(parent)),generation_rule="Predeclared exact recombination: missing pair 32+36, all five 4-subsets and the 5-subset of A1 layers {25,32,34,36,39}; add L10 100->42 and L40 58/62->13/84 to three nearest A1 parents; fill remaining budget with L15 4->6 and 71->64 on those parents. Freeze first 24 digest-unique unseen masks in that order. No GPU rank, Holdout, Fresh or free generation.",expected_basis={n:dict(mask_sha256=byname[n]["mask_sha256"],violations=report["violations"][n]) for n in bases},seen_mask_sha256=sorted(seen),seen_sources=sources,excluded=excluded,candidates=candidates,rows=a1plan["rows"],indices=a1plan["indices"],teacher=a1plan["teacher"],corpus_sha256=a1plan["corpus_sha256"],baseline_sha256=a1plan["baseline_sha256"],holdout_fresh="FORBIDDEN",wave_sizes=[24],top_k=8,budget=dict(max_rounds=3,this_round_masks=24,this_round_exact_candidate_trajectories=240,no_refit_on_holdout_validation_test=True))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=P);ap.add_argument("--check",action="store_true");q=ap.parse_args();p=build_plan()
    if q.check:
        if q.output:need(json.loads(q.output.read_bytes())==p,"frozen plan mismatch")
        print(json.dumps(dict(status="PASS_R25_A3_ROUND1_PLAN",candidates=len(p["candidates"]),unique=len({c["mask_sha256"] for c in p["candidates"]}),excluded=len(p["excluded"]),families=sorted({c["family"] for c in p["candidates"]}))))
    if q.output:
        h=publish(q.output,p) if not q.check else sha(q.output.read_bytes());print(json.dumps(dict(plan_sha256=h,output=str(q.output))))
if __name__=="__main__":main()
