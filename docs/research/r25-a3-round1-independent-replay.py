"""Independent stdlib replay for the R25 A3.1 240-receipt batch."""
import argparse,importlib.util,json,pathlib,sys,time
P=pathlib.Path;R=P.home()/".cache/mt-pruning";RR=R/"r23-results"
D=P(__file__).resolve().parent
s=importlib.util.spec_from_file_location("r25_replay_lib",D/"r25-a1-novel-primary-independent-replay.py");rep=importlib.util.module_from_spec(s);sys.modules["r25_replay_lib"]=rep;s.loader.exec_module(rep)
A1=R/"r25-a1-novel-primary-v1"
def need(x,m):
    if not x:raise ValueError(m)
def verify_plan(plan):
    rnd=plan["round"];need(plan["status"]==f"R25_A3_ROUND{rnd}_FROZEN_FIT_ONLY_PLAN" and rnd in (1,2,3) and plan["wave_sizes"]==[24] and len(plan["candidates"])==24,"plan/budget")
    need(len({c["mask_sha256"] for c in plan["candidates"]})==24 and not ({c["mask_sha256"] for c in plan["candidates"]}&set(plan["seen_mask_sha256"])),"unique/unseen")
    a1pm=json.loads((A1/"prepare-manifest.json").read_bytes());a1=json.loads(rep.pin(A1/"run-plan.json",plan["parent_a1_run_plan_sha256"]));report=json.loads(rep.pin(A1/"report.json",plan["parent_a1_report_sha256"]));replay=json.loads(rep.pin(A1/"independent-script-replay.json",plan["parent_a1_independent_replay_sha256"]))
    need(a1["rows"]==plan["rows"] and a1["indices"]==plan["indices"] and report["primary_gate_pass"]==[] and replay["next_node"]=="A3.1","A1 lineage")
    if rnd>=2:
        prior=R/f"r25-a3-round{rnd-1}-primary-v1";ppm=json.loads((prior/"prepare-manifest.json").read_bytes());json.loads(rep.pin(prior/"run-plan.json",plan[f"parent_a3_round{rnd-1}_plan_sha256"]));pr=json.loads(rep.pin(prior/"report.json",plan[f"parent_a3_round{rnd-1}_report_sha256"]));prr=json.loads(rep.pin(prior/"independent-script-replay.json",plan[f"parent_a3_round{rnd-1}_independent_replay_sha256"]));need(pr["primary_gate_pass"]==[] and prr["next_node"]==f"A3.{rnd}","prior round lineage")
    pd=json.loads(rep.pin(RR/"r23h-all8-one-swap-prefill-v1/plan.json",rep.PARENT_PLAN));parent=next(x["kept"] for x in pd["candidates"] if x["name"]=="l42_remove63_add120")
    for c in plan["candidates"]:
        rep.check_mask(c["kept"]);need(rep.sha(rep.canon(c["kept"]))==c["mask_sha256"] and c["wave"]==1,"mask binding");changes=[]
        for l in map(str,rep.LAYERS):
            rem=sorted(set(parent[l])-set(c["kept"][l]));add=sorted(set(c["kept"][l])-set(parent[l]))
            if rem or add:
                need(len(rem)==len(add) and 1<=len(rem)<=(1 if rnd==1 else 2),"bounded per-layer swaps")
                for rid,aid in zip(rem,add):changes.append(dict(layer=int(l),remove=rid,add=aid))
        need(changes==c["changes"] and 2<=len(changes)<=(5 if rnd==1 else (6 if rnd==2 else 8)),"bounded changes")
def replay(root):
    pm=json.loads((root/"prepare-manifest.json").read_bytes());plan=json.loads(rep.pin(root/"run-plan.json",pm["run_plan_sha256"]));rep.plan_global=plan
    admission=json.loads(rep.pin(root/"admission.json",pm["admission_sha256"]));json.loads(rep.pin(root/"a0-inventory.json",pm["a0_inventory_sha256"]));ah=pm["admission_sha256"]
    need(pm["research"]==admission["research"] and admission["run_plan_sha256"]==pm["run_plan_sha256"],"identity");verify_plan(plan);rnd=plan["round"];tag=f"R25_A3_ROUND{rnd}"
    need((root/"exit-code").read_text().strip()=="0" and json.loads((root/"terminal.json").read_bytes())["status"]==tag+"_COMPLETE_NOT_TRANSLATION_QUALITY","terminal")
    manifest=json.loads((root/"receipt-manifest.json").read_bytes())["receipts"];need(len(manifest)==240,"240 receipts");bykey={}
    for q in manifest:
        key=(q["candidate"],q["index"]);need(key not in bykey,"duplicate");bykey[key]=q
    need(set(bykey)=={(c["name"],i) for c in plan["candidates"] for i in plan["indices"]},"coverage")
    recovery=json.loads(rep.pin(rep.USB/"recovery-receipt.json",rep.REC));old={i:json.loads(rep.pin(RR/"r23g-l38-propagation-v1"/f"{i:02d}.json",recovery["receipt_sha256"][i])) for i in plan["indices"]}
    groups={};viol={};gaps={};eligible=[]
    for c in plan["candidates"]:
        rs=[]
        for index,r in zip(plan["indices"],plan["rows"]):
            q=bykey[(c["name"],index)];need(q["path"]==f"wave-1/{c['name']}-{index:02d}.json" and q["id"]==r["id"],"path/id");x=json.loads(rep.pin(root/q["path"],q["sha256"]));rep.check_receipt(x,c,r,index,ah);need(x["original96"]==old[index]["original96"],"Original96");rs.append(x)
        groups[c["name"]],viol[c["name"]],gaps[c["name"]]=rep.aggregate(rs)
        if not viol[c["name"]]:eligible.append(c["name"])
    eligible.sort();raw=(root/"report.json").read_bytes();report=json.loads(raw)
    need(report["groups"]==groups and report["violations"]==viol and report["gaps"]==gaps and report["primary_gate_pass"]==eligible and report["pareto_frontier"]==rep.frontier(groups),"aggregates/gate")
    need(report["completed_candidates"]==24 and report["completed_candidate_trajectories"]==240 and report["completed_control_teacher_trajectories"]==report["completed_control_original96_trajectories"]==10,"counts")
    next_node=(f"A2.{rnd}" if eligible else (f"A3.{rnd+1}" if rnd<3 else "A3_BUDGET_EXHAUSTED"))
    out=dict(status=tag+"_INDEPENDENT_SCRIPT_REPLAY_PASS",actual_independence="separate stdlib Python process using only replay-library code on V100; not non-author review or independent model inference",python=sys.version,research=admission["research"],run_plan_sha256=pm["run_plan_sha256"],admission_sha256=ah,report_sha256=rep.sha(raw),receipt_manifest_sha256=rep.sha((root/"receipt-manifest.json").read_bytes()),receipts_verified=240,candidates_verified=24,historical_original96_rows_verified=10,primary_gate_pass=eligible,pareto_frontier=rep.frontier(groups),next_node=next_node,translation_quality="NOT_RUN",holdout_fresh="NOT_OPENED",time=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
    h=rep.publish(root/"independent-script-replay.json",out);print(json.dumps(dict(status=out["status"],replay_sha256=h,primary_gate_pass=eligible,next_node=out["next_node"]),sort_keys=True))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=P,default=R/"r25-a3-round1-primary-v1");ap.add_argument("--selftest",action="store_true");q=ap.parse_args()
    if q.selftest:rep.selftest();print(json.dumps(dict(status="PASS_R25_A3_REPLAY_SELFTEST",real_receipts="NOT_RUN")))
    else:replay(q.root)
if __name__=="__main__":main()
