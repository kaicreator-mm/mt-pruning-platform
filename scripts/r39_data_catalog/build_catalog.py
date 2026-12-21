#!/usr/bin/env python3
"""Build a local, non-promoting R39 bilingual asset catalog."""
import argparse
import collections
import hashlib
import json
import math
import pathlib
import re
import unicodedata

def digest(data):
    return hashlib.sha256(data).hexdigest()

def norm(s):
    return re.sub(r"[\s\u200b]+", "", unicodedata.normalize("NFC", s or ""))

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")

def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def metadata_field(line, key):
    # Extract only identity fields from protected rows.
    m = re.search(r'"' + re.escape(key) + r'"\s*:\s*("(?:\\.|[^"\\])*"|null)', line)
    return json.loads(m.group(1)) if m else None

class Groups:
    def __init__(self):
        self.p = {}
    def root(self, x):
        self.p.setdefault(x, x)
        root = x
        while self.p[root] != root:
            root = self.p[root]
        while self.p[x] != x:
            parent = self.p[x]
            self.p[x] = root
            x = parent
        return root
    def link(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.p[max(a,b)] = min(a,b)

def candidate(text, origin, kind="reference", verdict="PENDING"):
    return {"text": text, "sha256": digest(text.encode("utf-8")), "origin": origin, "kind": kind, "verdict": verdict}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", type=pathlib.Path, required=True)
    ap.add_argument("--stage", type=pathlib.Path, required=True)
    ap.add_argument("--teacher-root", type=pathlib.Path)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit("Output already exists. Choose a new version directory.")
    legacy, stage = args.legacy, args.stage
    snapshot = legacy / "d03-v2/rows.jsonl"
    if file_hash(snapshot) != "564bc2b7c668e6492250c337fcbf1f7fad03f2a4190d115518e2a363ebf10c48":
        raise SystemExit("D03 snapshot identity mismatch")
    records, locked, oldgroups = {}, set(), {}
    stats = collections.Counter()
    exceptions, inventory = [], []
    def fault(origin, id_, reason):
        exceptions.append({"origin": origin, "id": id_, "reason": reason})
        stats["exception:" + reason] += 1
    def inventory_file(path, name, kind):
        inventory.append({"path": name, "kind": kind, "bytes": path.stat().st_size,
                          "sha256": file_hash(path)})
    inventory_file(snapshot, "legacy/d03-v2/rows.jsonl", "legacy_snapshot")
    with snapshot.open(encoding="utf-8") as f:
        for line in f:
            role = metadata_field(line, "role")
            if role != "fit":
                id_ = metadata_field(line, "id")
                if id_:
                    locked.add(id_)
                for key in ("group", "family", "unified_group"):
                    g = metadata_field(line, key)
                    if g: oldgroups.setdefault(g, set()).add(role)
                stats["legacy_excluded:" + str(role)] += 1
                continue
            x = json.loads(line)
            id_ = x["id"]
            if id_ in records:
                raise ValueError("Duplicate legacy ID: " + id_)
            src = x.get("source") or x.get("text") or ""
            rec = {"id": id_, "source": src, "direction": x.get("direction"),
                   "kind": x.get("kind"), "track": x.get("track"), "role": "fit",
                   "family_id": x.get("family"), "legacy_group": x.get("unified_group") or x.get("group"),
                   "origins": ["legacy/d03-v2"], "candidates": [], "reviews": [],
                   "release_ready": False, "flags": []}
            if x.get("target"):
                rec["candidates"].append(candidate(x["target"], "legacy/d03-v2"))
            if x.get("spans"): rec["spans"] = x["spans"]
            records[id_] = rec
            stats["legacy_fit:" + str(x.get("kind"))] += 1

    # Inventory historical files by hash, including documents and dictionaries.
    # They are not promoted into bilingual sentence pairs.
    for folder in ("raw", "d01-v2", "d02"):
        root = legacy / folder
        if root.exists():
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix in (".jsonl", ".json"):
                    inventory_file(p, "legacy/" + str(p.relative_to(legacy)), "historical_asset")

    def ingest(x, origin):
        id_ = x.get("id")
        sid = x.get("source_id") or id_
        if not id_ or not sid:
            fault(origin, id_, "missing_id"); return
        if sid in locked or id_ in locked or (sid not in records and x.get("family_id") in oldgroups):
            stats["excluded_protected_id"] += 1; return
        src = x.get("source") or ""
        direction = x.get("direction")
        if not src or direction not in ("zh-my", "my-zh"):
            fault(origin, id_, "invalid_source_or_direction"); return
        target = x.get("teacher_target") or x.get("target")
        if sid in records:
            rec = records[sid]
            if norm(rec["source"]) != norm(src) or rec["direction"] != direction:
                fault(origin, id_, "id_source_conflict"); return
        elif id_ in records:
            rec = records[id_]
            if norm(rec["source"]) != norm(src) or rec["direction"] != direction:
                fault(origin, id_, "id_source_conflict"); return
        else:
            rec = {"id": sid, "source": src, "direction": direction, "kind": "gating" if x.get("track") in ("A4","B4") else "pair",
                   "track": x.get("track"), "role": "unassigned", "family_id": x.get("family_id"),
                   "legacy_group": None, "origins": [], "candidates": [], "reviews": [],
                   "release_ready": False, "flags": ["needs_split_and_semantic_review"]}
            records[sid] = rec
        rec["origins"].append(origin + "#" + id_)
        if x.get("family_id"):
            rec.setdefault("family_aliases", []).append(x["family_id"])
        if target:
            kind = "teacher" if x.get("teacher_target") else "reference_candidate"
            c = candidate(target, origin + "#" + id_, kind)
            if not any(z["text"] == target and z["kind"] == kind for z in rec["candidates"]):
                rec["candidates"].append(c)
        for key in ("pair_id", "changed_factor", "variant", "negative_target", "error_type",
                    "error_description", "capabilities", "phenomena", "domain", "register",
                    "semantic_constraints", "teacher_model", "self_review_status", "alignments",
                    "sense_id", "sense_candidates", "context_evidence", "visible_source_prefix",
                    "full_source", "candidate_sense_id", "expected_action", "evidence_visible",
                    "variant_id", "changed_fact", "affected_spans", "expected_relation",
                    "entity_id", "name_status", "source_evidence", "negative_sample_policy",
                    "source_sha256", "source_origin", "teacher_provider", "uncertainty_note"):
            if key in x and x[key] is not None:
                rec.setdefault("annotations", []).append({"origin": origin + "#" + id_, key: x[key]})
        stats["ingested:" + origin.split("/")[0]] += 1

    for wave in ("wave01", "wave02", "wave03"):
        for p in sorted((stage / wave).rglob("*.jsonl")):
            origin = wave + "/" + str(p.relative_to(stage / wave))
            inventory_file(p, origin, "candidate_shard")
            with p.open(encoding="utf-8-sig") as f:
                for line in f:
                    if line.strip(): ingest(json.loads(line), origin)

    for p in sorted((stage / "quality").rglob("*.jsonl")):
        origin = "quality/" + str(p.relative_to(stage / "quality"))
        inventory_file(p, origin, "review_shard")
        for line in p.open(encoding="utf-8-sig"):
            if not line.strip(): continue
            x = json.loads(line)
            id_ = x.get("id")
            if id_ in locked:
                stats["excluded_protected_id"] += 1; continue
            rec = records.get(id_)
            if not rec or norm(rec["source"]) != norm(x.get("source")) or rec["direction"] != x.get("direction"):
                fault(origin, id_, "review_source_unmatched"); continue
            if not any(c["text"] == x.get("original_target") for c in rec["candidates"]):
                fault(origin, id_, "review_target_unmatched"); continue
            verdict = x.get("verdict", "PENDING")
            rec["reviews"].append({"origin": origin, "verdict": verdict,
                "issues": x.get("issue_categories", []), "evidence": x.get("review_evidence"),
                "review_version": x.get("review_version"), "independence": "unverified"})
            if verdict == "REVISE" and x.get("revised_target"):
                rec["candidates"].append(candidate(x["revised_target"], origin, "revision", "REVIEW_CANDIDATE"))
            stats["quality:" + verdict] += 1

    if args.teacher_root:
        sets = ("K01B/gemini-v1.set.json", "K01C/k128-v2.set.json",
                *("review/k01w%02d/teacher-set.json" % n for n in range(1,5)))
        for rel in sets:
            p = args.teacher_root / rel
            if not p.exists():
                fault(rel, None, "teacher_set_missing"); continue
            inventory_file(p, "teacher/" + rel, "teacher_decisions")
            data = read_json(p)
            directory = pathlib.Path(data["candidates_directory"]).resolve()
            if not directory.is_relative_to(args.teacher_root.resolve()):
                fault(rel, None, "teacher_directory_outside_root"); continue
            by_id = {}
            for path in sorted(directory.glob("*.json")):
                x = read_json(path)
                if "text" in x and "id" in x:
                    key = (x["id"], x.get("text_sha256"))
                    if key in by_id and by_id[key]["text"] != x["text"]:
                        raise ValueError("Conflicting teacher candidate")
                    by_id[key] = x
            for row in data["rows"]:
                id_ = row["id"]
                if id_ in locked: continue
                rec = records.get(id_)
                if not rec or rec["role"] != "fit" or rec["direction"] != row["direction"]:
                    fault(rel, id_, "teacher_source_unmatched"); continue
                x = by_id.get((id_, row.get("text_sha256")))
                if x is None:
                    fault(rel, id_, "teacher_candidate_missing"); continue
                text = x.get("text", "")
                if digest(text.encode("utf-8")) != row.get("text_sha256"):
                    fault(rel, id_, "teacher_text_hash_mismatch"); continue
                verdict = row.get("decision", "PENDING")
                rec["candidates"].append(candidate(text, "teacher/" + rel, "teacher", verdict))
                rec["reviews"].append({"origin": "teacher/" + rel, "verdict": verdict,
                    "unit_sha256": row.get("unit_sha256"), "text_sha256": row.get("text_sha256"),
                    "independence": "builder_readers"})
                stats["teacher:" + rel + ":" + verdict] += 1

    terms = []
    term_file = legacy / "d01-v2/dictionary-E4.jsonl"
    if term_file.exists():
        seen_terms = set()
        for line in term_file.open(encoding="utf-8"):
            if not line.strip(): continue
            x = json.loads(line)
            id_ = x.get("entity_id")
            if not id_ or id_ in seen_terms:
                fault("legacy/d01-v2/dictionary-E4.jsonl", id_, "duplicate_or_missing_term_id")
                continue
            seen_terms.add(id_)
            terms.append({"id": id_, "origin": "legacy/d01-v2/dictionary-E4.jsonl",
                          "role": "unassigned", "release_ready": False, "entry": x})
        stats["dictionary_entries"] = len(terms)

    # Link source identities and declared families without changing historical roles.
    groups = Groups()
    identities, declared = {}, {}
    for id_, rec in sorted(records.items()):
        groups.root(id_)
        for key in ((rec["direction"], norm(rec["source"])),):
            if key[1]:
                if key in identities: groups.link(id_, identities[key])
                else: identities[key] = id_
        g = rec.get("legacy_group")
        if g:
            if g in declared: groups.link(id_, declared[g])
            else: declared[g] = id_
        for family in set([rec.get("family_id")] + rec.get("family_aliases", [])):
            if not family: continue
            key = ("family", family)
            if key in declared: groups.link(id_, declared[key])
            else: declared[key] = id_

    # Exact reverse-direction links through candidate translations.
    language_sources = collections.defaultdict(list)
    for id_, rec in records.items():
        if rec["kind"] == "doc" or rec["direction"] not in ("zh-my", "my-zh"): continue
        src_lang = rec["direction"].split("-")[0]
        src = norm(rec["source"])
        if len(src) >= 12: language_sources[(src_lang, src)].append(id_)
    for id_, rec in records.items():
        if rec["direction"] not in ("zh-my", "my-zh"): continue
        target_lang = rec["direction"].split("-")[1]
        for c in rec["candidates"]:
            if c["verdict"] == "REJECT": continue
            for other in language_sources.get((target_lang, norm(c["text"])), ()):
                groups.link(id_, other)

    # Near-source pairs use the historical character trigram Jaccard threshold.
    # Short strings are excluded and remain subject to manual review.
    postings, grams = collections.defaultdict(list), {}
    near_edges = 0
    for id_, rec in sorted(records.items()):
        if rec["kind"] == "doc" or not rec["direction"]: continue
        s = norm(rec["source"])
        if len(s) < 12: continue
        g = {s[i:i+3] for i in range(len(s)-2)}
        if not g: continue
        prefix = sorted(g)[:len(g)-math.ceil(0.8*len(g))+1]
        hits = set()
        for t in prefix: hits.update(postings[(rec["direction"], t)])
        for other in hits:
            h = grams[other]
            if min(len(g),len(h)) < 0.8*max(len(g),len(h)): continue
            if len(g & h) / len(g | h) >= 0.8:
                if groups.root(id_) != groups.root(other): near_edges += 1
                groups.link(id_, other)
        grams[id_] = g
        for t in prefix: postings[(rec["direction"], t)].append(id_)
    members = collections.defaultdict(list)
    for id_ in records: members[groups.root(id_)].append(id_)
    for ids in members.values():
        gid = digest(("\n".join(sorted(ids))).encode())[:24]
        roles = {records[i]["role"] for i in ids}
        for id_ in ids:
            rec = records[id_]
            rec["catalog_group"] = gid
            if len(roles) > 1: rec["flags"].append("mixed_role_group")
            if any(g in oldgroups for g in [rec.get("legacy_group"), rec.get("family_id")] + rec.get("family_aliases", [])):
                rec["flags"].append("historical_group_collision")

    # Views are references into the catalog, never independent training releases.
    views = collections.defaultdict(list)
    for id_, rec in sorted(records.items()):
        kinds = {rec.get("track")}
        ann = rec.get("annotations", [])
        views["all"].append({"id": id_, "group": rec["catalog_group"], "role": rec["role"]})
        if rec["kind"] == "doc" or rec["track"] == "E1":
            views["monolingual"].append({"id": id_})
        if rec["candidates"] and rec["kind"] == "pair":
            views["translation"].append({"id": id_})
        if kinds & {"L", "B5", "A5", "T04"}:
            views["contrastive"].append({"id": id_})
        if kinds & {"B3", "A3", "T03", "T05"}:
            views["context"].append({"id": id_})
        if kinds & {"E2", "E3", "B1", "B4", "A2", "A4", "A6", "B6"}:
            views["terminology_or_memory"].append({"id": id_})
        if rec["reviews"] and any(v.get("verdict") == "REVISE" for v in rec["reviews"]):
            views["revision_candidates"].append({"id": id_})
        if any("negative_target" in a for a in ann):
            views["constructed_preference"].append({"id": id_})

    args.output.mkdir(parents=True)
    write_lines(args.output / "records.jsonl", (records[k] for k in sorted(records)))
    write_lines(args.output / "terms.jsonl", terms)
    write_lines(args.output / "inventory.jsonl", sorted(inventory, key=lambda x:x["path"]))
    write_lines(args.output / "exceptions.jsonl", exceptions)
    for name, rows in sorted(views.items()):
        write_lines(args.output / "views" / (name + ".jsonl"), rows)
    summary = {"schema": "r39-data-catalog-v1", "records": len(records),
        "roles": dict(collections.Counter(r["role"] for r in records.values())),
        "tracks": dict(collections.Counter(str(r["track"]) for r in records.values())),
        "directions": dict(collections.Counter(str(r["direction"]) for r in records.values())),
        "groups": len(members), "terms": len(terms), "near_group_links": near_edges,
        "views": {k:len(v) for k,v in sorted(views.items())}, "counts": dict(stats),
        "exceptions": len(exceptions), "release_ready": False,
        "limitations": ["New records require semantic and split review.",
         "Protected non-fit text was not used for duplicate comparison.",
         "Near matching covers same-direction sources of at least 12 normalized characters.",
         "Views overlap and cannot be summed. No automatic training admission."]}
    write_json(args.output / "summary.json", summary)
    outputs = [{"path": str(p.relative_to(args.output)), "sha256": file_hash(p),
                "bytes": p.stat().st_size} for p in sorted(args.output.rglob("*")) if p.is_file()]
    write_json(args.output / "manifest.json", {"schema": "r39-data-catalog-v1", "outputs": outputs,
         "legacy_snapshot_sha256": file_hash(snapshot), "builder_sha256": file_hash(pathlib.Path(__file__)), "release_ready": False})
    print(json.dumps({k:summary[k] for k in ("records","roles","groups","terms","near_group_links","views","exceptions")}, sort_keys=True))

if __name__ == "__main__":
    main()

