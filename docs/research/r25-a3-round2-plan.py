"""R25 A3.2: robust-minimax ordering of exact-residual recombinations."""
import argparse,importlib.util,itertools,json,math,pathlib,sys
P=pathlib.Path;R=P.home()/".cache/mt-pruning";RR=R/"r23-results";A1=R/"r25-a1-novel-primary-v1";A3=R/"r25-a3-round1-primary-v1"
D=P(__file__).resolve().parent
s=importlib.util.spec_from_file_location("r25_a3_round1_plan",D/"r25-a3-round1-plan.py");prev=importlib.util.module_from_spec(s);sys.modules["r25_a3_round1_plan"]=prev;s.loader.exec_module(prev)
A3_REPORT="b3faf361fd5b82eec8ca01b7e0487427ed13b1f28f2740b12d08896ee0172530";A3_REPLAY="a27a2d99b12225aeb2cd21c533fba825d20a69095601989ecd63dafb5df0c946"
L10L15_REPORT="f6519ae29eca0680a222d541b5206ba871351098ccf1d7aea8b19881d7062477";ALL8_REPORT="ee15437ded90997b609668bbd6d5ba778161309360942919c2623cfe0e463d1f"
BEST="joint_39_36__l40_58_84";PAIR="joint_39_36"
def need(x,m):
    if not x:raise ValueError(m)
def metrics(doc,name):
    g=doc["groups"]
    if name in g:return {d:g[name][d]["candidate96"] for d in g[name]}
    return {d:g[d]["candidate96"] for d in g}
def effect(doc,name,base):
    m=metrics(doc,name);return {d:{k:m[d][k]-base[d][k] for k in ("kl","nmse","argmax_mismatch")} for d in m}
def predicted(base,effects):
    return {d:{k:base[d][k]+sum(e[d][k] for e in effects) for k in ("kl","nmse","argmax_mismatch")} for d in base}
def score(pred,original):
    ratios=[pred[d][k]/max(original[d][k],1e-30) for d in pred for k in ("kl","nmse","argmax_mismatch") if original[d][k]>0]
    violations=sum(pred[d][k]>original[d][k]+1e-12 for d in pred for k in ("kl","nmse","argmax_mismatch"))
    return dict(predicted_violations=violations,max_ratio=max(ratios),mean_ratio=math.fsum(ratios)/len(ratios))
def bounded_changes(parent,m):
    out=[]
    for l in map(str,prev.LAYERS):
        rem=sorted(set(parent[l])-set(m[l]));add=sorted(set(m[l])-set(parent[l]))
        if rem or add:
            need(len(rem)==len(add) and 1<=len(rem)<=2,"at most two swaps "+l)
            for r,a in zip(rem,add):out.append(dict(layer=int(l),remove=r,add=a))
    return out
def build_plan():
    a1pm=json.loads((A1/"prepare-manifest.json").read_bytes());a1plan=json.loads(prev.pin(A1/"run-plan.json",a1pm["run_plan_sha256"]));a1report=json.loads(prev.pin(A1/"report.json",prev.A1_REPORT));a1replay=json.loads(prev.pin(A1/"independent-script-replay.json",prev.A1_REPLAY))
    a3pm=json.loads((A3/"prepare-manifest.json").read_bytes());a3plan=json.loads(prev.pin(A3/"run-plan.json",a3pm["run_plan_sha256"]));a3report=json.loads(prev.pin(A3/"report.json",A3_REPORT));a3replay=json.loads(prev.pin(A3/"independent-script-replay.json",A3_REPLAY))
    need(a3report["primary_gate_pass"]==[] and a3replay["status"]=="R25_A3_ROUND1_INDEPENDENT_SCRIPT_REPLAY_PASS" and a3replay["next_node"]=="A3.2","A3.1 rejection/replay")
    gpu=json.loads(prev.pin(prev.GPU/"gpu-propagation-plan.json",prev.GPU_PLAN));pd=json.loads(prev.pin(RR/"r23h-all8-one-swap-prefill-v1/plan.json",prev.PARENT_PLAN));parent=next(x["kept"] for x in pd["candidates"] if x["name"]=="l42_remove63_add120")
    seen,sources=prev.seen_inventory(a1plan,gpu,parent);seen.update(a3plan["seen_mask_sha256"]);seen.update(c["mask_sha256"] for c in a3plan["candidates"]);sources += [dict(path=str(A3/"report.json"),sha256=A3_REPORT),dict(path=str(A3/"independent-script-replay.json"),sha256=A3_REPLAY)]
    a1by={c["name"]:c for c in a1plan["candidates"]};a3by={c["name"]:c for c in a3plan["candidates"]};base0=metrics(a1report,PAIR);best=metrics(a3report,BEST);original={d:a1report["groups"][PAIR][d]["original96"] for d in base0}
    l42doc=json.loads(prev.pin(RR/"r23h-all8-one-swap-primary-v1/report.json",prev.L42_REPORT if hasattr(prev,"L42_REPORT") else "0760d92157809e5e88a25af5188066060764f21470d5f581986bbf26676d2495"));l42base=metrics(l42doc,"l42_remove63_add120")
    auxdoc=json.loads(prev.pin(RR/"r23h-l42-l10-l15-primary-v1/report.json",L10L15_REPORT));all8doc=json.loads(prev.pin(RR/"r23h-pareto-winner-propagation-v2/report.json",ALL8_REPORT));all8base=metrics(all8doc,"all8")
    singles=((58,13),(58,84),(62,13),(62,84));l40effects={(r,a):effect(a3report,f"{PAIR}__l40_{r}_{a}",base0) for r,a in singles}
    genes={25:"joint_39_36_25",32:"joint_39_32_36",34:"joint_39_34_36"};geneeffects={g:effect(a1report,n,base0) for g,n in genes.items()}
    auxeffects={}
    for layer,rem,adds in ((10,100,(42,95)),(10,78,(42,95)),(15,4,(6,64)),(15,71,(6,64))):
        for add in adds:auxeffects[(layer,rem,add)]=effect(auxdoc,f"l42_63_120_l{layer}_{rem}_{add}",l42base)
    l42effect={d:{k:all8base[d][k]-l42base[d][k] for k in ("kl","nmse","argmax_mismatch")} for d in l42base}
    pool=[];local=set();excluded=[]
    def add(name,m,family,pred):
        h=prev.sha(prev.canon(m));ch=bounded_changes(parent,m);need(2<=len(ch)<=6,"changed-layer bound");sc=score(pred,original);item=dict(name=name,kept=m,mask_sha256=h,changes=ch,wave=1,family=family,heuristic=sc)
        if h in seen or h in local:excluded.append(dict(name=name,mask_sha256=h,reason="PREVIOUS_OR_DUPLICATE"));return
        local.add(h);pool.append(item)
    for a,b in ((13,84),(84,13)):
        m=prev.swap(a1by[PAIR]["kept"],40,58,a);m=prev.swap(m,40,62,b);add(f"{PAIR}__l40_58_{a}__62_{b}",m,"L40_dual_factorial",predicted(base0,[l40effects[(58,a)],l40effects[(62,b)]]))
    for size in (1,2,3):
        for gs in itertools.combinations((25,32,34),size):
            m={k:v[:] for k,v in a3by[BEST]["kept"].items()}
            for g in gs:m=prev.swap(m,g,next(c for c in a1by[genes[g]]["changes"] if c["layer"]==g)["remove"],next(c for c in a1by[genes[g]]["changes"] if c["layer"]==g)["add"])
            add(BEST+"__genes_"+"_".join(map(str,gs)),m,"A1_gene_robust_combination",predicted(best,[geneeffects[g] for g in gs]))
    for layer,rem,adds in ((10,100,(42,95)),(10,78,(42,95)),(15,4,(6,64)),(15,71,(6,64))):
        for addid in adds:
            m=prev.swap(a3by[BEST]["kept"],layer,rem,addid);add(BEST+f"__l{layer}_{rem}_{addid}",m,"L10_L15_direction_complement",predicted(best,[auxeffects[(layer,rem,addid)]]))
    for rem,addid in ((120,63),(120,47),(126,47),(126,63)):
        m=prev.swap(a3by[BEST]["kept"],42,rem,addid);add(BEST+f"__l42_{rem}_{addid}",m,"L42_reverse_recovery",predicted(best,[l42effect]))
    for l15rem,l15add in ((4,6),(4,64),(71,6),(71,64)):
        m=prev.swap(a3by[BEST]["kept"],10,100,42);m=prev.swap(m,15,l15rem,l15add);add(BEST+f"__l10_100_42__l15_{l15rem}_{l15add}",m,"L10_L15_pair_factorial",predicted(best,[auxeffects[(10,100,42)],auxeffects[(15,l15rem,l15add)]]))
    need(len(pool)>=24,"24-candidate pool");pool.sort(key=lambda c:(c["heuristic"]["predicted_violations"],c["heuristic"]["max_ratio"],c["heuristic"]["mean_ratio"],c["name"]));candidates=pool[:24];excluded += [dict(name=c["name"],mask_sha256=c["mask_sha256"],reason="OVER_BUDGET") for c in pool[24:]]
    return dict(status="R25_A3_ROUND2_FROZEN_FIT_ONLY_PLAN",round=2,parent_a1_run_plan_sha256=a1pm["run_plan_sha256"],parent_a1_report_sha256=prev.A1_REPORT,parent_a1_independent_replay_sha256=prev.A1_REPLAY,parent_a3_round1_plan_sha256=a3pm["run_plan_sha256"],parent_a3_round1_report_sha256=A3_REPORT,parent_a3_round1_independent_replay_sha256=A3_REPLAY,parent_l42_mask_sha256=prev.sha(prev.canon(parent)),generation_rule="Add exact residual deltas within Fit only. Enumerate L40 dual swaps, all 1/2/3-gene additions on the nearest A3.1 parent, L10/L15 complements, L42 reversions and L10+L15 pairs. Rank by predicted violation count, then worst and mean metric ratio (robust minimax); freeze the first 24 digest-unique unseen masks. Heuristics never admit or reject a candidate without exact Fit.",expected_basis=dict(parent=BEST,parent_mask_sha256=a3by[BEST]["mask_sha256"],parent_violations=a3report["violations"][BEST]),seen_mask_sha256=sorted(seen),seen_sources=sources,excluded=excluded,candidates=candidates,rows=a1plan["rows"],indices=a1plan["indices"],teacher=a1plan["teacher"],corpus_sha256=a1plan["corpus_sha256"],baseline_sha256=a1plan["baseline_sha256"],holdout_fresh="FORBIDDEN",wave_sizes=[24],top_k=8,budget=dict(max_rounds=3,this_round_masks=24,this_round_exact_candidate_trajectories=240,no_refit_on_holdout_validation_test=True))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=P);ap.add_argument("--check",action="store_true");q=ap.parse_args();p=build_plan()
    if q.check:
        if q.output:need(json.loads(q.output.read_bytes())==p,"plan mismatch")
        print(json.dumps(dict(status="PASS_R25_A3_ROUND2_PLAN",candidates=len(p["candidates"]),unique=len({c["mask_sha256"] for c in p["candidates"]}),excluded=len(p["excluded"]))))
    if q.output:
        h=prev.publish(q.output,p) if not q.check else prev.sha(q.output.read_bytes());print(json.dumps(dict(plan_sha256=h,output=str(q.output))))
if __name__=="__main__":main()
