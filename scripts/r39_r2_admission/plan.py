#!/usr/bin/env python3
"""Create paired, direction-balanced trial schedules without loading the model."""
import argparse
import collections
import hashlib
import json
import pathlib
import random


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            h.update(x)
    return h.hexdigest()


def read(p):
    with p.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def schedule(rows, steps, per_direction, seed):
    pools = {d: [r["id"] for r in rows if r["direction"] == d] for d in ("zh-my", "my-zh")}
    if not all(pools.values()):
        raise ValueError("both directions required")
    rng = random.Random(seed)
    queues = {d: [] for d in pools}
    result = []
    for _ in range(steps):
        batch = []
        for d in pools:
            for _ in range(per_direction):
                if not queues[d]:
                    queues[d] = list(pools[d])
                    rng.shuffle(queues[d])
                batch.append(queues[d].pop())
        result.append(batch)
    return result


def match_expansion(base_batches, rows, seed):
    """Match expansion response lengths to each base draw, without replacement."""
    byid = {r["id"]: r for r in rows}
    pools = {d: [r for r in rows if r["direction"] == d and r["bucket"] == "01_expansion_review"]
             for d in ("zh-my", "my-zh")}
    rng = random.Random(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    result = []
    for batch in base_batches:
        matched = []
        for rid in batch:
            base = byid[rid]
            length = len(base["response_ids"])
            pool = pools[base["direction"]]
            if pool:
                idx = min(range(len(pool)), key=lambda i: abs(len(pool[i]["response_ids"]) - length))
                delta = abs(len(pool[idx]["response_ids"]) - length)
                if delta <= max(2, int(length * 0.05)):
                    matched.append(pool.pop(idx)["id"])
                    continue
            matched.append(rid)
        result.append(matched)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepared", type=pathlib.Path, required=True)
    p.add_argument("--output", type=pathlib.Path, required=True)
    p.add_argument("--model", type=pathlib.Path, required=True)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--per-direction", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.output.exists() or min(a.steps, a.per_direction) < 1:
        raise SystemExit("new output and positive limits required")
    summary = json.loads((a.prepared / "summary.json").read_text())
    src = a.prepared / "fit_tokens.jsonl"
    if summary["schema"] != "r39-r2-training-preparation-v1" or digest(src) != summary["files"][src.name]:
        raise SystemExit("prepared data mismatch")
    rows = read(src)
    if len({r["id"] for r in rows}) != len(rows) or any(r["split"] != "fit" for r in rows):
        raise SystemExit("invalid fit rows")
    arms = {"reviewed_base": [r for r in rows if r["bucket"] in ("02_existing_A1_review", "03_historical_review")],
            "reviewed_augmented": rows}
    base = schedule(arms["reviewed_base"], a.steps, a.per_direction, a.seed)
    plans = {"reviewed_base": base, "reviewed_augmented": match_expansion(base, rows, a.seed)}
    byid = {r["id"]: r for r in rows}
    a.output.mkdir(parents=True)
    facts = {}
    for name, batches in plans.items():
        path = a.output / (name + ".json")
        path.write_text(json.dumps(batches, separators=(",", ":")) + "\n")
        sampled = [rid for batch in batches for rid in batch]
        facts[name] = {"pool_rows": len(arms[name]), "unique_sampled": len(set(sampled)),
                       "draws": len(sampled), "supervised_tokens": sum(len(byid[x]["response_ids"]) for x in sampled),
                       "schedule_sha256": digest(path),
                       "expansion_draws": sum(byid[x]["bucket"] == "01_expansion_review" for x in sampled),
                       "direction_supervised_tokens": {d: sum(len(byid[x]["response_ids"]) for x in sampled
                                                              if byid[x]["direction"] == d)
                                                       for d in ("zh-my", "my-zh")},
                       "direction_draws": dict(collections.Counter(byid[x]["direction"] for x in sampled))}
    plan = {"schema": "r39-r2-paired-plan-v1", "release_ready": False,
            "model_config_sha256": digest(a.model / "config.json"),
            "trainer_sha256": digest(pathlib.Path(__file__).with_name("train.py")),
            "planner_sha256": digest(pathlib.Path(__file__)),
            "prepared_summary_sha256": digest(a.prepared / "summary.json"), "tokens_sha256": digest(src),
            "steps": a.steps, "per_direction": a.per_direction, "seed": a.seed,
            "recipe": {"rank": 16, "alpha": 32, "dropout": 0.0, "lr": 0.00005, "weight_decay": 0.0,
                       "microbatch": 4, "clip": 1.0, "warmup_share": 0.05,
                       "loss_weighting": "mean_of_direction_token_means",
                       "modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
            "matching": "Each base draw is paired with an unused expansion row within 5% or 2 response tokens; otherwise reuse the base draw.",
            "arms": facts, "note": "Matched steps, direction draws and approximate response lengths. Source lengths and content differ. No evaluation data used."}
    (a.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(facts))


if __name__ == "__main__":
    main()


