#!/usr/bin/env python3
"""Freeze a direction-balanced schedule and recipe for one exploratory arm."""
import argparse, hashlib, json, random, os
from pathlib import Path
H=Path(__file__).resolve().parent
RUN=Path(os.environ.get("R39_RUN_DIR", str(Path.home()/".cache/mt-pruning/r39-r2-v25-queue-20261223")))
MODEL=Path.home()/".cache/mt-pruning/r39-r1-hf/hy-mt3-1.8b"
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def write(p,x):
    with p.open("x",encoding="utf-8") as f: json.dump(x,f,separators=(",",":"),ensure_ascii=False); f.write("\n")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--name",required=True); ap.add_argument("--tier",choices=("10K","25K"),required=True)
    ap.add_argument("--steps",type=int,required=True); ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--my-weight",type=float,choices=(0.25,0.5,0.75),required=True)
    a=ap.parse_args()
    if a.steps<1 or not a.name.replace("-","").isalnum(): raise ValueError("invalid arm")
    prep=RUN/"prepared"; src=prep/"fit_tokens.jsonl"; summary=json.loads((prep/"summary.json").read_text())
    if sha(src)!=summary["files"][src.name]: raise ValueError("fit hash")
    with src.open() as f: rows=[json.loads(x) for x in f]
    rows=[r for r in rows if a.tier=="25K" or r["tier"] in ("5K","10K")]
    byid={r["id"]:r for r in rows}
    if len(byid)!=len(rows) or any(r["split"]!="fit" for r in rows): raise ValueError("fit identity")
    rng=random.Random(a.seed); pools={d:sorted(r["id"] for r in rows if r["direction"]==d) for d in ("my-zh","zh-my")}
    if not all(pools.values()): raise ValueError("empty direction")
    queues={d:[] for d in pools}; batches=[]
    for _ in range(a.steps):
        batch=[]
        for d in pools:
            for _ in range(8):
                if not queues[d]: queues[d]=pools[d][:]; rng.shuffle(queues[d])
                batch.append(queues[d].pop())
        batches.append(batch)
    out=RUN/"recovery"/"plans"/a.name; out.mkdir(parents=True,exist_ok=False)
    schedule=out/"reviewed_augmented.json"; write(schedule,batches)
    flat=[i for b in batches for i in b]
    recipe={"rank":16,"alpha":32,"dropout":0.0,"lr":0.00005,"weight_decay":0.0,
            "microbatch":4,"clip":1.0,"warmup_share":0.05,"loss_weighting":"mean_of_sentence_means",
            "modules":["q_proj","k_proj","v_proj","o_proj"],"active_directions":["my-zh","zh-my"],
            "direction_weights":{"my-zh":a.my_weight,"zh-my":1-a.my_weight},
            "max_supervised_tokens_per_microbatch":512}
    plan={"schema":"r39-r2-paired-plan-v1","release_ready":False,"experiment":vars(a),
          "model_config_sha256":sha(MODEL/"config.json"),"trainer_sha256":sha(H/"train.py"),"checkpoint_sha256":sha(H/"checkpoint.py"),
          "planner_sha256":sha(Path(__file__)),"prepared_summary_sha256":sha(prep/"summary.json"),
          "tokens_sha256":sha(src),"steps":a.steps,"per_direction":8,"seed":a.seed,"recipe":recipe,
          "arms":{"reviewed_augmented":{"schedule_sha256":sha(schedule),"draws":len(flat),
             "unique_sampled":len(set(flat)),"pool_rows":len(rows),
             "direction_supervised_tokens":{d:sum(len(byid[i]["response_ids"]) for i in flat if byid[i]["direction"]==d) for d in pools}}}}
    write(out/"plan.json",plan)
    print(json.dumps({"arm":a.name,"steps":a.steps,"unique":len(set(flat)),"pool":len(rows)}),flush=True)
if __name__=="__main__": main()
