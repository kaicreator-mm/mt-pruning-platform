"""R25 A3.3 final-round robust-minimax recombination plan."""
import argparse,importlib.util,json,pathlib,sys
P=pathlib.Path;R=P.home()/".cache/mt-pruning";RR=R/"r23-results";A1=R/"r25-a1-novel-primary-v1";A2=R/"r25-a3-round2-primary-v1"
D=P(__file__).resolve().parent;A3R1=R/"r25-a3-round1-primary-v1"
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
prev=load("r25_a3_round1_plan",D/"r25-a3-round1-plan.py");p2=load("r25_a3_round2_plan",D/"r25-a3-round2-plan.py")
A2_REPORT="8b226c153783cd8bdc5f1740ca418c5d0b17d0d5d51821a0c4b75330f193eeab";A2_REPLAY="6f95cd4dfc1cc4aa368a720ae1dddfe8ef20e5597f1bf7e313aa1ce4c7e2d606";BEST=p2.BEST
PARENTS=("joint_39_36__l40_58_84__genes_25_32_34","joint_39_36__l40_58_84__l42_120_47","joint_39_36__l40_58_84__genes_34","joint_39_36__l40_58_84__l10_100_42__l15_4_64")
def need(x,m):
    if not x:raise ValueError(m)
def build_plan():
    a1pm=json.loads((A1/"prepare-manifest.json").read_bytes());a1plan=json.loads(prev.pin(A1/"run-plan.json",a1pm["run_plan_sha256"]));a2pm=json.loads((A2/"prepare-manifest.json").read_bytes());a2plan=json.loads(prev.pin(A2/"run-plan.json",a2pm["run_plan_sha256"]));a2report=json.loads(prev.pin(A2/"report.json",A2_REPORT));a2replay=json.loads(prev.pin(A2/"independent-script-replay.json",A2_REPLAY))
    need(a2report["primary_gate_pass"]==[] and a2replay["status"]=="R25_A3_ROUND2_INDEPENDENT_SCRIPT_REPLAY_PASS" and a2replay["next_node"]=="A3.3","A3.2 rejection/replay")
    gpu=json.loads(prev.pin(prev.GPU/"gpu-propagation-plan.json",prev.GPU_PLAN));pd=json.loads(prev.pin(RR/"r23h-all8-one-swap-prefill-v1/plan.json",prev.PARENT_PLAN));parent=next(x["kept"] for x in pd["candidates"] if x["name"]=="l42_remove63_add120")
    seen=set(a2plan["seen_mask_sha256"])|{c["mask_sha256"] for c in a2plan["candidates"]};sources=list(a2plan["seen_sources"])+[dict(path=str(A2/"report.json"),sha256=A2_REPORT),dict(path=str(A2/"independent-script-replay.json"),sha256=A2_REPLAY)]
    by={c["name"]:c for c in a2plan["candidates"]};r1report=json.loads(prev.pin(A3R1/"report.json",p2.A3_REPORT));bestmetrics=p2.metrics(r1report,BEST);original={d:a2report["groups"][PARENTS[0]][d]["original96"] for d in bestmetrics}
    def eff(name):return p2.effect(a2report,name,bestmetrics)
    aux={}
    for layer,rem,adds in ((10,100,(42,95)),(10,78,(42,95)),(15,4,(6,64)),(15,71,(6,64))):
        for addid in adds:aux[(layer,rem,addid)]=eff(f"{BEST}__l{layer}_{rem}_{addid}")
    pairs={(r,a):eff(f"{BEST}__l10_100_42__l15_{r}_{a}") for r,a in ((4,6),(4,64),(71,6),(71,64))}
    recover={(r,a):eff(f"{BEST}__l42_{r}_{a}") for r,a in ((120,63),(120,47),(126,47),(126,63))}
    dual=eff("joint_39_36__l40_58_13__62_84");genes={g:eff(f"{BEST}__genes_{g}") for g in (25,32,34)}
    pool=[];local=set();excluded=[]
    def optional(m,layer,rem,addid):
        try:return prev.swap(m,layer,rem,addid)
        except ValueError:return None
    def add(name,m,family,pred):
        if m is None:excluded.append(dict(name=name,reason="INAPPLICABLE_ON_PARENT"));return
        h=prev.sha(prev.canon(m));ch=p2.bounded_changes(parent,m);need(2<=len(ch)<=8,"round-3 changed-swap bound");sc=p2.score(pred,original);item=dict(name=name,kept=m,mask_sha256=h,changes=ch,wave=1,family=family,heuristic=sc)
        if h in seen or h in local:excluded.append(dict(name=name,mask_sha256=h,reason="PREVIOUS_OR_DUPLICATE"));return
        local.add(h);pool.append(item)
    for pn in PARENTS:
        pm=p2.metrics(a2report,pn);bm=by[pn]["kept"]
        for (layer,rem,addid),e in aux.items():add(pn+f"__l{layer}_{rem}_{addid}",optional(bm,layer,rem,addid),"final_aux_complement",p2.predicted(pm,[e]))
        for (rem,addid),e in recover.items():add(pn+f"__l42_{rem}_{addid}",optional(bm,42,rem,addid),"final_L42_recovery",p2.predicted(pm,[e]))
        if pn!=PARENTS[3]:add(pn+"__l40_dual",optional(bm,40,62,13),"final_L40_dual",p2.predicted(pm,[dual]))
        if pn in PARENTS[:2]:
            for (rem,addid),e in pairs.items():
                m=optional(bm,10,100,42);m=optional(m,15,rem,addid) if m is not None else None;add(pn+f"__l10_100_42__l15_{rem}_{addid}",m,"final_L10_L15_pair",p2.predicted(pm,[e]))
    for g,e in genes.items():add(PARENTS[3]+f"__gene_{g}",prev.swap(by[PARENTS[3]]["kept"],g,next(c for c in by[BEST+"__genes_"+str(g)]["changes"] if c["layer"]==g)["remove"],next(c for c in by[BEST+"__genes_"+str(g)]["changes"] if c["layer"]==g)["add"]),"final_gene_balance",p2.predicted(p2.metrics(a2report,PARENTS[3]),[e]))
    need(len(pool)>=24,"final pool");pool.sort(key=lambda c:(c["heuristic"]["predicted_violations"],c["heuristic"]["max_ratio"],c["heuristic"]["mean_ratio"],c["name"]));candidates=pool[:24];excluded += [dict(name=c["name"],mask_sha256=c["mask_sha256"],reason="OVER_BUDGET") for c in pool[24:]]
    return dict(status="R25_A3_ROUND3_FROZEN_FIT_ONLY_PLAN",round=3,parent_a1_run_plan_sha256=a1pm["run_plan_sha256"],parent_a1_report_sha256=prev.A1_REPORT,parent_a1_independent_replay_sha256=prev.A1_REPLAY,parent_a3_round2_plan_sha256=a2pm["run_plan_sha256"],parent_a3_round2_report_sha256=A2_REPORT,parent_a3_round2_independent_replay_sha256=A2_REPLAY,parent_l42_mask_sha256=prev.sha(prev.canon(parent)),generation_rule="Final bounded round. Starting from four exact near/Pareto A3.2 parents, enumerate complementary L10/L15/L42/L40 swaps and L10+L15 pairs, plus one gene balance on the L10+L15 parent. Rank with the same Fit-only robust-minimax additive heuristic and freeze the first 24 digest-unique unseen masks. No further search round is allowed and no heuristic admits a mask.",expected_basis={n:dict(mask_sha256=by[n]["mask_sha256"],violations=a2report["violations"][n]) for n in PARENTS},seen_mask_sha256=sorted(seen),seen_sources=sources,excluded=excluded,candidates=candidates,rows=a1plan["rows"],indices=a1plan["indices"],teacher=a1plan["teacher"],corpus_sha256=a1plan["corpus_sha256"],baseline_sha256=a1plan["baseline_sha256"],holdout_fresh="FORBIDDEN",wave_sizes=[24],top_k=8,budget=dict(max_rounds=3,this_round_masks=24,this_round_exact_candidate_trajectories=240,final_round=True,no_refit_on_holdout_validation_test=True))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=P);ap.add_argument("--check",action="store_true");q=ap.parse_args();p=build_plan()
    if q.check:
        if q.output:need(json.loads(q.output.read_bytes())==p,"plan mismatch")
        print(json.dumps(dict(status="PASS_R25_A3_ROUND3_PLAN",candidates=len(p["candidates"]),unique=len({c["mask_sha256"] for c in p["candidates"]}),excluded=len(p["excluded"]))))
    if q.output:
        h=prev.publish(q.output,p) if not q.check else prev.sha(q.output.read_bytes());print(json.dumps(dict(plan_sha256=h,output=str(q.output))))
if __name__=="__main__":main()
