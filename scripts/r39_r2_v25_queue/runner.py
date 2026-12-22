#!/usr/bin/env python3
"""Resource-aware, bounded queue of exploratory v2.5 LoRA experiments."""
import json, os, subprocess, time
from pathlib import Path
S=Path(__file__).resolve().parent
D=Path.home()/".cache/mt-pruning/r39-r2-v25-queue-20261223"
PY=Path.home()/"venvs/mt-r39-dense-r1/bin/python"
LEASE="/home/cc/audio-kg-full-two-r10/operator/research-r9/lease/v100_lease.sh"
LIMIT=12*3600
def write(p,obj):
    with p.open("x") as f: json.dump(obj,f,indent=2,sort_keys=True); f.write("\n")
def event(kind,**kw):
    with (D/"queue-events.jsonl").open("a") as f:
        f.write(json.dumps({"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"event":kind,**kw})+"\n")
        f.flush(); os.fsync(f.fileno())
    print(kind,kw,flush=True)
def run_lease(name,minutes,deadline):
    while time.monotonic()<deadline:
        left=int((deadline-time.monotonic())//60)-1
        if left<2: return 124
        bound=min(minutes,left,170)
        with (D/"logs"/(name+".lease.log")).open("a") as log:
            cmd=[LEASE,"run","--holder","mt-r39r2-v25-queue","--project","mt-pruning-platform",
                 "--batch","r39-r2-v25-"+name,"--kind","gpu","--max-minutes",str(bound),
                 "--unit","mt-r39r2-v25-"+name,"--","/bin/bash",str(S/"worker.sh"),str(S),str(D),name]
            rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
        if rc!=75: return rc
        event("lease_busy",name=name)
        time.sleep(min(60,max(0,deadline-time.monotonic())))
    return 124
def main():
    (D/"logs").mkdir(exist_ok=False)
    start=time.monotonic(); deadline=start+LIMIT
    write(D/"queue-start.json",{"max_wall_hours":12,"status":"EXPLORATORY","source":"v2.5 subset_25k",
        "selection":"min directional corpus chrF++ delta, then mean; same dev panel is reused for selection",
        "fixed_arms":[["a-10k", "10K",2400,0,0.75],["b-25k","25K",2400,0,0.75],
                      ["c-balanced","25K",2400,0,0.5],["d-zh-focus","25K",2400,0,0.25]],
        "adaptive":"repeat best seed 1, extend best recipe to 3200 steps, then optional seed 2 within budget"})
    event("start")
    if run_lease("base",35,deadline)!=0:
        event("base_failed");write(D/"queue-summary.json",{"status":"BASE_FAILED"});return
    done=[]; timings=[]
    def estimate(steps):
        if not timings: return steps*3.0+900
        rate=max(t[0] for t in timings[-3:]); overhead=max(t[1] for t in timings[-3:])
        return steps*rate*1.12+overhead*1.15+90
    def arm(name,tier,steps,seed,weight):
        expected=estimate(steps)
        if deadline-time.monotonic()<expected+120:
            event("skipped_budget",name=name,estimated_seconds=round(expected));return False
        event("plan",name=name,tier=tier,steps=steps,seed=seed,my_weight=weight)
        cmd=[str(PY),"-B",str(S/"plan.py"),"--name",name,"--tier",tier,"--steps",str(steps),
             "--seed",str(seed),"--my-weight",str(weight)]
        with (D/"logs"/(name+".plan.log")).open("x") as log:
            rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
        if rc:
            event("plan_failed",name=name,rc=rc);return False
        t=time.monotonic(); rc=run_lease(name,170,deadline); elapsed=time.monotonic()-t
        receipt=D/"training"/name/"receipt.json"; paired=D/"evaluation"/name/"paired.json"
        if rc or not receipt.exists() or not paired.exists():
            event("arm_failed",name=name,rc=rc,seconds=round(elapsed));return False
        tr=json.loads(receipt.read_text()); stats=json.loads(paired.read_text())["directions"]
        training=tr["seconds"]; timings.append((training/steps,max(120,elapsed-training)))
        delta={d:stats[d]["corpus_delta"] for d in ("my-zh","zh-my")}
        item={"name":name,"tier":tier,"steps":steps,"seed":seed,"my_weight":weight,"delta":delta,
              "training_seconds":training,"wall_seconds":round(elapsed,1)}
        done.append(item);event("arm_complete",**item);return True
    for cfg in (("a-10k","10K",2400,0,0.75),("b-25k","25K",2400,0,0.75),
                ("c-balanced","25K",2400,0,0.5),("d-zh-focus","25K",2400,0,0.25)):
        arm(*cfg)
    initial=list(done)
    def best(items):
        return max(items,key=lambda x:(min(x["delta"].values()),sum(x["delta"].values())))
    if initial:
        winner=best(initial)
        arm("e-repeat",winner["tier"],2400,1,winner["my_weight"])
        arm("f-longer",winner["tier"],3200,0,winner["my_weight"])
        for n in (3200,2400,1600,1200):
            if deadline-time.monotonic()>=estimate(n)+120:
                arm("g-seed2",winner["tier"],n,2,winner["my_weight"]);break
    status="COMPLETE" if len(done)==7 else "BOUNDED_PARTIAL"
    write(D/"queue-summary.json",{"status":status,"elapsed_seconds":round(time.monotonic()-start),
          "completed":done,"best":best(done)["name"] if done else None,
          "limitations":["reused same-lineage development panel","no independent semantic qualification","no protected holdout read",
                         "selection across multiple arms is exploratory","no model promotion"]})
    event("finish",status=status,completed=len(done))
if __name__=="__main__": main()
