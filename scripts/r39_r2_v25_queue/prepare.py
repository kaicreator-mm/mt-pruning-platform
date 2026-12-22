#!/usr/bin/env python3
"""Prepare v2.5 exploratory fit and a newly reserved, same-lineage dev panel."""
import collections, gzip, hashlib, json, os, pathlib, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts/r39_r2_admission"))
sys.path.insert(0, str(ROOT / "scripts/r39_preflight"))
from overlap_audit import Index, norm, read_lines, file_hash
from tokenize_candidates import encode
CACHE = Path.home() / ".cache/mt-pruning"
RUN = CACHE / "r39-r2-v25-queue-20261223"
MODEL = CACHE / "r39-r1-hf/hy-mt3-1.8b"
EXPECTED = "22a77c7cb2b87f777414629848e153cc38216181b52685411c8465c8fdcbcb93"
def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def write(p, rows):
    with p.open("x", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
def jsonnew(p, obj):
    with p.open("x", encoding="utf-8") as f: json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True); f.write("\n")
def main():
    source = RUN / "subset_25k.jsonl.gz"
    if file_hash(source) != EXPECTED: raise ValueError("25K checksum")
    with gzip.open(source, "rt", encoding="utf-8") as f: rows = [json.loads(x) for x in f if x.strip()]
    if len(rows) != 25000 or len({r["id"] for r in rows}) != len(rows): raise ValueError("25K IDs")
    if any(r["subset_assignment"] not in ("5K","10K","25K") for r in rows): raise ValueError("unexpected tier")
    for r in rows:
        if r["direction"] not in ("my-zh","zh-my") or not all(sha(r[k]) == r[k+"_sha256"] for k in ("source","target")):
            raise ValueError("row identity " + r["id"])
    tiers = collections.Counter(r["subset_assignment"] for r in rows)
    if tiers != {"5K":5000,"10K":5000,"25K":15000}: raise ValueError("tier mismatch")
    reserved = json.loads((CACHE / "r39-r2-v2-fresh-dev-v1/manifest.json").read_text())["reserved_families"]
    old_families = {(r["direction"], r["family_id"]) for r in reserved}
    excluded_groups = {r["reconciled_group_id"] for r in rows if (r["direction"],r["scenario_family_id"]) in old_families}
    # Only already-used fit data is read. The old dev panel and calibration pool are never opened.
    old = CACHE / "r39-r2-data-catalog-v1/prepared-final-v1/fit_tokens.jsonl"
    if file_hash(old) != "452786ef4ea87e4d4a46ba831577eafab856793b44c74aad2f6a0802b2fa79c7": raise ValueError("old fit identity")
    anchors = Index()
    for r in read_lines(old):
        if r["split"] != "fit": raise ValueError("non-fit anchor")
        anchors.add_pair(r)
    scale = CACHE / "r39-r2-gemini-scale-v1"
    sm = json.loads((scale/"prepared/summary.json").read_text())
    ids = {r["id"] for r in read_lines(scale/"selected_ids.jsonl")}
    if len(ids) != sm["selected_10k"]: raise ValueError("scale selection")
    for name, h in sm["input_sha256"].items():
        p = scale/"input"/name
        if file_hash(p) != h: raise ValueError("scale checksum")
        for r in read_lines(p):
            if r["id"] in ids: anchors.add_pair(r)
    groups = collections.defaultdict(list)
    for r in rows: groups[r["reconciled_group_id"]].append(r)
    # Freeze entire novel groups before any training or decoding.
    panel_groups, panel = set(), []
    for direction in ("my-zh","zh-my"):
        n = 0
        for gid in sorted(groups, key=lambda g: sha("v25-dev-20261223:"+g)):
            members = groups[gid]
            if gid in excluded_groups or gid in panel_groups or len(members) < 4: continue
            if any(r["direction"] != direction for r in members): continue
            if any(anchors.overlaps_pair(r) for r in members): continue
            panel_groups.add(gid)
            for r in sorted(members, key=lambda r: sha("v25-row:"+r["id"]))[:8]:
                panel.append({"token_record_sha256":sha(r["id"]), "semantic_family":gid,
                  "direction":direction, "source":r["source"], "reference":r["target"], "screen":False})
            n += 1
            if n == 12: break
        if n < 8: raise ValueError("insufficient unseen development groups " + direction + ": " + str(n))
    # Exclude nearby training groups as well as exact group membership.
    dev_index = Index()
    for r in panel: dev_index.add_pair({"direction":r["direction"],"source":r["source"],"target":r["reference"]})
    near_groups = {r["reconciled_group_id"] for r in rows if r["reconciled_group_id"] not in panel_groups and dev_index.overlaps_pair(r)}
    blocked = excluded_groups | panel_groups | near_groups
    fit = [r for r in rows if r["reconciled_group_id"] not in blocked]
    if len(fit) < 10000: raise ValueError("too few fit rows")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    out = RUN/"prepared"; out.mkdir(mode=0o700)
    counts, rejected = collections.Counter(), []
    with (out/"fit_tokens.jsonl").open("x", encoding="utf-8") as f:
        for r in sorted(fit, key=lambda x: x["id"]):
            try: t = encode(tok, r)
            except ValueError as e:
                rejected.append({"id":r["id"],"reason":str(e)}); continue
            if len(t["prompt_ids"])+len(t["response_ids"]) > 1024:
                rejected.append({"id":r["id"],"reason":"over_1024"}); continue
            obj = {"id":r["id"],"direction":r["direction"],"split":"fit","bucket":"v25",
                   "tier":r["subset_assignment"],"group":r["reconciled_group_id"], **t}
            f.write(json.dumps(obj, separators=(",", ":"))+"\n")
            counts[(r["subset_assignment"],r["direction"])] += 1
    write(out/"excluded_tokenization.jsonl", rejected)
    write(out/"panel.jsonl", panel)
    summary = {"schema":"r39-r2-training-preparation-v1","release_ready":False,
      "input_sha256":EXPECTED,"tokenizer_sha256":file_hash(MODEL/"tokenizer.json"),
      "counts":{str(k):v for k,v in counts.items()},"original_rows":len(rows),"fit_rows":sum(counts.values()),
      "panel_rows":len(panel),"panel_groups":len(panel_groups),"reserved_groups":len(excluded_groups),
      "near_excluded_groups":len(near_groups),"tokenization_excluded":len(rejected),
      "blocked_groups":sorted(blocked),"files":{p.name:file_hash(p) for p in out.iterdir()},
      "limitations":["v2.5 self-reviewed synthetic data; exploratory use only",
       "new panel is same-lineage synthetic, not independent qualification",
       "no calibration or protected evaluation text read; 24 prior panel families excluded",
       "trigram overlap screening cannot exclude semantic duplicates"]}
    jsonnew(out/"summary.json",summary)
    print(json.dumps({k:summary[k] for k in ("fit_rows","panel_rows","panel_groups","reserved_groups","near_excluded_groups","tokenization_excluded")}), flush=True)
if __name__ == "__main__": main()
