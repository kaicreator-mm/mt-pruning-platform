"""Freeze the at-most-two exploratory candidates after the final Fit rejection."""
import argparse,hashlib,json,os,pathlib,uuid
P=pathlib.Path;R=P.home()/".cache/mt-pruning";FINAL=R/"r25-a3-round3-primary-v1"
REPORT="a056514fbc6c877a95ea41247142dcfa09ed43ba26f67d8640996192be2250a6";REPLAY="df0e5025131a6d4b08e32b144532228bf0bd80897d2b9c2730e062eae2e30bc1"
def need(x,m):
    if not x:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def pin(p,h):
    b=p.read_bytes();need(sha(b)==h,"pin "+str(p));return b
def score(report,n):
    g=report["groups"][n];ratios=[g[d][side][k]/max(g[d]["original96"][k],1e-30) for d in g for side in ("candidate96",) for k in ("kl","nmse","argmax_mismatch") if g[d]["original96"][k]>0]
    return dict(max_ratio=max(ratios),mean_ratio=sum(ratios)/len(ratios))
def build():
    pm=json.loads((FINAL/"prepare-manifest.json").read_bytes());plan=json.loads(pin(FINAL/"run-plan.json",pm["run_plan_sha256"]));report=json.loads(pin(FINAL/"report.json",REPORT));replay=json.loads(pin(FINAL/"independent-script-replay.json",REPLAY));need(report["primary_gate_pass"]==replay["primary_gate_pass"]==[] and replay["next_node"]=="A3_BUDGET_EXHAUSTED","final rejection")
    by={c["name"]:c for c in plan["candidates"]};frontier=report["pareto_frontier"]
    robust=sorted(frontier,key=lambda n:(score(report,n)["max_ratio"],len(report["violations"][n]),score(report,n)["mean_ratio"],n));first=robust[0]
    complementary=sorted((n for n in frontier if report["violations"][n]==["my-zh/prefill/kl"]),key=lambda n:(score(report,n)["max_ratio"],score(report,n)["mean_ratio"],n));need(complementary,"complementary candidate");second=complementary[0];need(second!=first,"distinct candidates")
    candidates=[]
    for i,n in enumerate((first,second),1):
        c=by[n];candidates.append(dict(id=f"r25p{i}",name=n,kept=c["kept"],mask_sha256=c["mask_sha256"],violations=report["violations"][n],heuristic=score(report,n),selection_reason="minimum worst metric ratio on final Pareto frontier" if i==1 else "best distinct my-zh/Prefill-KL-only Pareto candidate for directional complementarity"))
    return dict(status="R25_EXPLORATORY_PILOT_ONLY_SELECTION",final_run_plan_sha256=pm["run_plan_sha256"],final_report_sha256=REPORT,final_independent_replay_sha256=REPLAY,selection_rule="First: minimize worst candidate/Original96 ratio over all 12 primary metrics on the final Pareto frontier. Second: among a disjoint violation family containing only my-zh/prefill/kl, minimize the same worst ratio. Freeze exactly these two before any model build or native output. No candidate replacement based on pilot results.",candidates=candidates,baseline_model="native-greedy-runs/128-pilot",pilot_protocol="R21 corrected native /completion; existing six-direction smoke plus zh-my/my-zh deterministic repeats; 8 requests",sequential_resource_policy="Build r25p1 F16, run native smoke and score, verify all raw evidence, then remove only its reproducible GGUF bytes before building r25p2; retain all receipts and require at least 20GiB free after each build",formal_quality_gate="NOT_EVALUATED",holdout_fresh="FORBIDDEN",fit_search="A3_BUDGET_EXHAUSTED_NO_MORE_CANDIDATES",k80_k64="NOT_AUTHORIZED")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=P,required=True);ap.add_argument("--check",action="store_true");q=ap.parse_args();p=build()
    if q.check:need(json.loads(q.output.read_bytes())==p,"selection mismatch")
    if not q.check:
        need(not q.output.exists(),"selection exists");b=canon(p)+b"\n";t=q.output.with_name("."+q.output.name+uuid.uuid4().hex+".tmp")
        with t.open("xb") as f:f.write(b);f.flush();os.fsync(f.fileno())
        os.replace(t,q.output)
    print(json.dumps(dict(status=p["status"],selection_sha256=sha(q.output.read_bytes()),candidates=[c["name"] for c in p["candidates"]])))
if __name__=="__main__":main()
