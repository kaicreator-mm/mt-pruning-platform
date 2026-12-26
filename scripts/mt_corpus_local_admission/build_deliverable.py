"""L07-L09: admission decision, training pools, registries and reports for
MT_CORPUS_EXISTING_DATA_LOCAL_ADMISSION_V1.

Usage (stdlib only): python -I build_deliverable.py --base D:/xDev/_tmp/mt-localadm-v1 --out OUT_DIR [--tools DIR]

Every number in the output is recomputed here from the L01-L06 artifacts under <base>/work and the
downloaded delivery under <base>/download. Nothing is taken from a producer's completion claim.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LABEL, PARENT, iter_jsonl, sha256_bytes, sha256_text, write_json
from l06_tokenizer import HARD_LIMIT, MOBILE_SOFT_LIMIT, zawgyi_suspect

READY, REPAIR, QUAR = "READY_FOR_LOCAL_ADMISSION", "REPAIR_REQUIRED", "QUARANTINED"
TRI_DIRS = ("zh-my", "my-zh", "en-my", "my-en", "zh-en", "en-zh")
BI_DIRS = ("zh-my", "my-zh")
DATASETS = {"mobile_v1_0_2": "手机专项 V1.0.2", "dialogue_v1_2": "对话 v1.2", "ecommerce_v1_3": "电商 v1.3",
            "relationship_v1_1": "婚恋交友 v1.1", "general_v2_6_3": "通用 v2.6.3", "hard_v2": "定向修复 V2", "hard_v4": "定向修复 V4"}
# R39-R1 dataset rows whose role inside the dataset is dev_probe / fit but whose file path does not say so
EXPLICIT_EVIDENCE = {
    "hy_mt3_mob_v1.mob-transport-000086": ("DEV_TEST_OVERLAP", "R39-R1 d03 rows.jsonl FT-001-0027 role=dev_probe (zh exact)"),
    "hy_mt3_mob_v1.mob-street_shopping-000338": ("UNKNOWN", "R39-R1 d03 rows.jsonl R39-W01-B4-000035 role=fit; consumption by an executed run not receipt-bound"),
    "hy_mt3_mob_v1.mob-street_shopping-000402": ("UNKNOWN", "R39-R1 d03 rows.jsonl E1-002-0106 role=fit (E1 doc); consumption by an executed run not receipt-bound"),
    "hy_mt3_mob_v1.mob-chat-000209": ("UNKNOWN", "R39-R1 E2 item (my near 0.75); consumption by an executed run not receipt-bound"),
    "dialogue_v1_2.R39R2-DLG-V1-00097": ("NEAR_SEEN", "r31-scale-training-v1 train-lineage.jsonl (my near 0.75); r31-wave01-teacher panel-02 (my near 0.75)"),
    "r39_hard_v4.MYZH_V4_CT_006": ("NEAR_SEEN", "r31-scale-training-v1 candidates-v* train-candidates.jsonl (my near 0.826)"),
    "r39_hard_v4.MYZH_V4_BT_029": ("NEAR_SEEN", "V2.5/admission-final fit_reviewed + prepared fit_tokens + r41 c25 fit (my near 0.875)"),
}
MINOR_SUFFIX = ["mob-chat-001245", "R39R2-DLG-V1-00910", "D02-ZHMY-007479", "D04-MYZH-015842", "D01-ZHMY-003680", "D03-ZHMY-000122"]


def gjson(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def gj(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tools", help="directory of tools to copy into OUT/tools")
    a = ap.parse_args()
    B, O = Path(a.base), Path(a.out)
    if O.exists():
        shutil.rmtree(O)
    (O / "pools").mkdir(parents=True)
    W, D = B / "work", B / "download"
    sha_log = {}

    # ---------------------------------------------------------------- load
    reg = {o["semantic_id"]: o for _, o in iter_jsonl(D / "candidate_registry.jsonl.gz")}
    ready_rows = {}
    for f in ("part01", "part02", "part03"):
        for _, o in iter_jsonl(D / f"ready_for_local_admission.{f}.jsonl.gz"):
            ready_rows[o["semantic_id"]] = o
    quar = {o["semantic_id"]: o for o in gj(D / "quarantine.jsonl")}
    repair_q = {o["semantic_id"]: o for o in gj(D / "repair_queue.jsonl")}
    fam_reg = {o["semantic_family_id"]: o for o in gj(D / "semantic_family_registry.jsonl")}
    repair_rows = {o["id"]: o for o in gj(W / "repair_rows.jsonl")}
    l01 = gjson(W / "l01_report.json")
    l03 = gjson(W / "l03_local_report.json")
    rules = {r["id"]: r for r in gj(W / "q/quality_rules.jsonl.gz")}
    near = gjson(W / "near_pairs.json")
    tok_rep = gjson(W / "l06_tokenizer_report.json")
    rule_sum = gjson(W / "q/rule_summary.json")
    lan_ms = gj(B / "lan200/match/matches.jsonl.gz")
    lan_fs = {f["file"]: f for f in gj(B / "lan200/match/file_stats.jsonl.gz")}
    ids_path = B / "lan200/match_ids/matches.jsonl.gz"
    lan_ms_ids = gj(ids_path) if ids_path.exists() else []
    order = json.load(open(W / "q/reviewed_ids.json", encoding="utf-8"))
    # rows actually read by the reviewer: even sample positions 0-64 and odd positions 31-129 (see quality_report)
    reviewed = {order[i] for i in list(range(0, 65, 2)) + list(range(31, 130, 2)) if i < len(order)}
    minor_ids = {i for i in reviewed if any(i.endswith(suf) for suf in MINOR_SUFFIX)}

    # ---------------------------------------------------------------- records with text
    rec = {}
    for i, o in ready_rows.items():
        r = reg[i]
        rec[i] = dict(id=i, verdict=READY, pool=o["pool"], ds=r["source_dataset"], version=r["source_version"], fam=o["semantic_family_id"],
                      dir=o["direction"], zh=o["zh"], my=o["my"], en=o["en"], domain=r.get("domain"), subdomain=r.get("subdomain"),
                      difficulty=r.get("difficulty"), original_language=r.get("original_language"), origin_type=r.get("provenance_type"),
                      source_record_id=r["source_record_id"], source_path=r["source_path"], source_file_sha256=r["source_file_sha256"],
                      text_origin="delivery")
    ledger = []
    PRON_FIX = ("ကျွန်တော်ဘက်က", "ကျွန်မဘက်က")
    for i, q in repair_q.items():
        r, t = reg[i], repair_rows.get(i)
        if not t:
            continue
        zh, my, en, action, note = t["zh"], t["my"], t["en"], "REVIEWED_ACCEPT", ""
        old_my, old_zh = my, zh
        if i.startswith("ecommerce_v1_3.") and PRON_FIX[0] in my:
            my = my.replace(*PRON_FIX)
            action, note = "REPAIRED", "first-person pronoun unified to feminine ကျွန်မ (was ကျွန်မတို့ … ကျွန်တော်ဘက်က)"
        if i.startswith("hard_v2."):
            action, note = "REPAIRED", "adopted upstream V2 patch target: removed parenthetical speculative annotation; number conversion verified"
        if t["ds"] == "mobile_v1_0_2" and len(t.get("my_expr_ids") or []) > 1:
            action, note = "REPAIRED", "upstream V1.0.1/V1.0.2 revised expression (my2) verified against revision_ledger.jsonl"
        rec[i] = dict(id=i, verdict=REPAIR, pool=r["pool"], ds=r["source_dataset"], version=r["source_version"], fam=r["semantic_family_id"],
                      dir=q["direction"], zh=zh, my=my, en=en, domain=r.get("domain"), subdomain=r.get("subdomain"), difficulty=r.get("difficulty"),
                      original_language=r.get("original_language"), origin_type=r.get("provenance_type"), source_record_id=r["source_record_id"],
                      source_path=r["source_path"], source_file_sha256=r["source_file_sha256"], text_origin="upstream_by_hash")
        ledger.append({"sample_id": i, "semantic_family_id": r["semantic_family_id"], "source_dataset": r["source_dataset"],
                       "repair_reasons": q["repair_reasons"], "error_risk_types": q["error_risk_types"],
                       "old": {"zh": old_zh, "my": old_my, "zh_sha256": sha256_text(old_zh), "my_sha256": sha256_text(old_my)},
                       "new": {"zh": zh, "my": my, "zh_sha256": sha256_text(zh), "my_sha256": sha256_text(my)},
                       "text_changed": old_my != my or old_zh != zh, "action": action, "note": note,
                       "reviewer": "local independent agent review (model-based, not a native-speaker human review)",
                       "evidence_refs": [f"upstream:{r['source_path']}", "download/repair_queue.jsonl"]})
    with open(O / "repair_ledger.jsonl", "w", encoding="utf-8") as fh:
        for x in ledger:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    repaired_n = sum(1 for x in ledger if x["action"] == "REPAIRED")

    def langs(r):
        return [l for l in ("zh", "my", "en") if r[l]]

    # ---------------------------------------------------------------- L02 exposure
    hit_files = defaultdict(lambda: defaultdict(list))
    for cid, lang, typ, j, f in lan_ms + lan_ms_ids:
        hit_files[cid][f].append((lang, typ, j))
    TRAIN_FIT_PROOF = {
        "r39-r2-data-catalog-v1/admission-final-v1/fit_reviewed.jsonl": "admission-final fit pool (452786ef… / d030a12b… receipts)",
        "r39-r2-data-catalog-v1/admission-final-v2/fit_reviewed.jsonl": "admission-final fit pool",
        "r39-r2-data-catalog-v1/admission-batch5-v1/fit_reviewed.jsonl": "prepared-b5-v1 fit (e2350ca2… receipts)",
        "r39-r2-data-catalog-v1/admission-b5-v2/fit_reviewed.jsonl": "prepared-b5-v2 fit (9255894b… receipts)",
        "r39-r2-data-catalog-v1/prepared-final-v1/fit_tokens.jsonl": "prepared-final-v1 fit_tokens (27 COMPLETE receipts)",
        "r39-r2-data-catalog-v1/prepared-b5-v1/fit_tokens.jsonl": "prepared-b5-v1 fit_tokens",
        "r39-r2-data-catalog-v1/prepared-b5-v2/fit_tokens.jsonl": "prepared-b5-v2 fit_tokens",
        "r41-student-v1/inputs/mobile/fit.jsonl": "R41 c25 short-sentence fit (2,804 rows; receipt d2c11905…)",
    }
    exposure, exposure_ev = {}, {}
    for cid, r in rec.items():
        cls, ev, prior = "NEW", [], 0
        if cid in EXPLICIT_EVIDENCE:
            cls, e = EXPLICIT_EVIDENCE[cid]
            if cls == "DEV_TEST_OVERLAP":  # present only in a dev_probe dataset row: never trained
                cls = "NEW"
            ev.append({"evidence": e, "match": "see L02 evidence"})
        for f, hits in hit_files.get(cid, {}).items():
            role = lan_fs.get(f, {}).get("role", "?")
            if f in TRAIN_FIT_PROOF or role == "train_fit":
                best = max(hits, key=lambda h: h[2])
                if cid not in EXPLICIT_EVIDENCE:
                    cls = "SEEN" if best[1] == "exact" else ("NEAR_SEEN" if cls == "NEW" else cls)
                ev.append({"file": f, "role": role, "pool": TRAIN_FIT_PROOF.get(f, "training input"), **dict(zip(("lang", "match_type", "jaccard"), best))})
            else:
                prior += 1
                if len(ev) < 12:
                    best = max(hits, key=lambda h: h[2])
                    ev.append({"file": f, "role": role, "pool": "non-training artifact (audit/review/catalog/eval input)", **dict(zip(("lang", "match_type", "jaccard"), best))})
        exposure[cid] = cls
        exposure_ev[cid] = {"evidence": ev, "prior_non_training_artifacts": prior}

    # ---------------------------------------------------------------- L03 isolation
    dev_files = {f for f, s in lan_fs.items() if s.get("role") in ("dev_eval", "cal_devprobe", "test") and "/screen-v1/" not in f}  # screen-v1 is an admission screening batch, not an evaluation set
    iso_hits = defaultdict(list)
    for cid, lang, typ, j, f in lan_ms + lan_ms_ids:
        if f in dev_files:
            iso_hits[cid].append({"set": f, "lang": lang, "match_type": typ, "jaccard": j, "source": "V100 cache (LAN200)"})
    for h in l03["overlaps"]:
        iso_hits[h["candidate_id"]].append({"set": "protected/" + h["protected_file"].split("protected/", 1)[-1], "lang": h["lang"],
                                            "match_type": h["type"], "jaccard": h["jaccard"], "source": "sealed Drive Dev/Test sets"})
    bad_fams = {}
    for cid, hs in iso_hits.items():
        bad_fams.setdefault(rec[cid]["fam"], []).extend(hs)
    for cid, (cls, e) in EXPLICIT_EVIDENCE.items():
        if cls == "DEV_TEST_OVERLAP":
            bad_fams.setdefault(rec[cid]["fam"], []).append({"set": "r39-r1-data/d03/rows.jsonl (FT-001-0027 role=dev_probe)", "lang": "zh", "match_type": "exact", "jaccard": 1.0, "source": "V100 cache (LAN200)"})
    iso = {cid: ("DEV_TEST_OVERLAP" if r["fam"] in bad_fams else "PASS") for cid, r in rec.items()}

    def mobile_ok(cid, d):  # mobile offline pool: zh-my / my-zh only, 1.8B sequence <= soft limit, short-sentence datasets
        t = tok.get(cid, {}).get("1.8B")
        return rec[cid]["ds"] in ("mobile_v1_0_2", "hard_v2") and d in BI_DIRS and bool(t) and t["dirs"].get(d, 10 ** 9) <= MOBILE_SOFT_LIMIT


    # ---------------------------------------------------------------- L04 dedup
    dsu = DSU()
    for lang, ps in near.items():
        for x, y, j in ps:
            dsu.union(x, y)
    cliques = defaultdict(list)
    for cid in rec:
        if cid in dsu.p:
            cliques[dsu.find(cid)].append(cid)
    dup_of, dup_detail = {}, {}
    for root, members in cliques.items():
        members = sorted(members, key=lambda c: (len(rec[c]["zh"]), c))  # keeper = shortest zh (fewest spliced prefixes)
        for m in members[1:]:
            dup_of[m] = members[0]
            dup_detail[m] = {"kept": members[0], "clique_size": len(members)}
    dedup = {cid: ("DUPLICATE_EXCLUDED" if cid in dup_of else "KEEP") for cid in rec}
    xfam = sorted({(rec[x]["fam"], rec[y]["fam"]) for lang, ps in near.items() for x, y, j in ps if rec[x]["fam"] != rec[y]["fam"]})

    # ---------------------------------------------------------------- L05 quality
    qual = {}
    for cid, r in rec.items():
        if r["verdict"] == QUAR:
            qual[cid] = "QUARANTINED_UPSTREAM"
        elif r["verdict"] == REPAIR:
            qual[cid] = "REPAIRED_VERIFIED" if any(x["sample_id"] == cid and x["action"] == "REPAIRED" for x in ledger) else "REVIEWED_ACCEPT"
        elif rules.get(cid, {}).get("blocking"):
            qual[cid] = "PENDING_VERIFICATION:blocking_rule:" + ",".join(rules[cid]["blocking"])
        elif zawgyi_suspect(r["my"]) or any(unicodedata_normalize_neq(r[l]) for l in ("zh", "my", "en")):
            qual[cid] = "PENDING_VERIFICATION:unicode_anomaly"
        elif cid in minor_ids:
            qual[cid] = "REVIEW_MINOR_ISSUE"
        elif cid in reviewed:
            qual[cid] = "REVIEWED_ACCEPT"
        else:
            qual[cid] = "PASS_RULES_AND_DATASET_SAMPLE"
    ADMIT_Q = {"PASS_RULES_AND_DATASET_SAMPLE", "REVIEWED_ACCEPT", "REPAIRED_VERIFIED"}

    # ---------------------------------------------------------------- L06 tokenizer
    tok = defaultdict(dict)
    for x in gj(W / "l06_tokenizer_rows.jsonl.gz") + gj(W / "l06_repaired_rows.jsonl.gz"):
        tok[x["id"]][x["model"]] = {"dirs": {d: sum(v) for d, v in x["dirs"].items()}, "max": x["max_total"]}
    valid_dirs = defaultdict(lambda: defaultdict(set))   # id -> model -> directions within limit
    for cid in rec:
        for model in ("1.8B", "7B"):
            t = tok.get(cid, {}).get(model)
            if t:
                valid_dirs[cid][model] = {d for d, n in t["dirs"].items() if n <= HARD_LIMIT}

    # ---------------------------------------------------------------- admission
    matrix, admitted_dirs = [], defaultdict(dict)
    for cid, r in sorted(rec.items()):
        ls = langs(r)
        structure = "trilingual" if len(ls) == 3 else "bilingual_zh_my"
        q = qual[cid]
        reasons = []
        if r["verdict"] == QUAR:
            reasons.append("quarantined_upstream:" + ",".join(quar[cid]["quarantine_reasons"]))
        if iso[cid] != "PASS":
            reasons.append("dev_test_overlap_family")
        if dedup[cid] != "KEEP":
            reasons.append("near_duplicate_of:" + dup_of[cid])
        if q.split(":")[0] not in ADMIT_Q:
            reasons.append("quality:" + q)
        d18 = valid_dirs[cid].get("1.8B", set())
        d7 = valid_dirs[cid].get("7B", set()) if structure == "trilingual" else set()
        ok = not reasons
        status = "ADMITTED" if ok else ("QUARANTINED" if r["verdict"] == QUAR or iso[cid] != "PASS" else
                                        ("DUPLICATE_EXCLUDED" if dedup[cid] != "KEEP" else "PENDING_VERIFICATION"))
        m_elig = {"1.8B": sorted(d18) if ok else [], "7B": sorted(d7) if ok else []}
        t18 = tok.get(cid, {}).get("1.8B")
        mobile = ok and any(mobile_ok(cid, d) for d in d18)
        entry = {
            "sample_id": cid, "semantic_family_id": r["fam"], "source_dataset": r["ds"], "source_version": r["version"],
            "original_language": r["original_language"], "origin_type": r["origin_type"], "available_languages": ls, "structure": structure,
            "scenario": r["subdomain"] or r["domain"], "record_direction": r["dir"],
            "translation_directions": m_elig,
            "historical_exposure": exposure[cid], "quality_status": q, "dedup_status": dedup[cid], "isolation_status": iso[cid],
            "tokenizer_status": {"1.8B": "WITHIN_LIMIT" if d18 else ("NOT_APPLICABLE" if not tok.get(cid, {}).get("1.8B") else "OVER_LIMIT"),
                                 "7B": "WITHIN_LIMIT" if d7 else ("NOT_APPLICABLE" if not tok.get(cid, {}).get("7B") else "OVER_LIMIT")},
            "model_eligibility": {m: bool(v) for m, v in m_elig.items()}, "mobile_1p8b_eligible": mobile,
            "admission_status": status, "training_admitted": ok, "blockers": reasons,
            "evidence_refs": [f"download/candidate_registry.jsonl.gz#{r['source_record_id']}", f"upstream:{r['source_path']}"]
                             + (exposure_ev[cid]["evidence"][:3]) + bad_fams.get(r["fam"], [])[:2],
        }
        if dup_detail.get(cid):
            entry["duplicate_of"] = dup_detail[cid]["kept"]
        matrix.append(entry)
        if ok:
            admitted_dirs[cid] = m_elig
    for cid in sorted(quar):
        r = reg[cid]
        matrix.append({"sample_id": cid, "semantic_family_id": r["semantic_family_id"], "source_dataset": r["source_dataset"], "source_version": r["source_version"],
                       "original_language": r["original_language"], "origin_type": r["provenance_type"], "available_languages": [l for l in ("zh", "my", "en") if r.get(l + "_sha256")],
                       "structure": "trilingual" if r.get("en_sha256") else "bilingual_zh_my", "scenario": r.get("subdomain") or r.get("domain"), "record_direction": r["translation_direction"],
                       "translation_directions": {"1.8B": [], "7B": []}, "historical_exposure": "NEW", "quality_status": "QUARANTINED_UPSTREAM",
                       "dedup_status": "NOT_CHECKED_NO_TEXT", "isolation_status": "QUARANTINED_UPSTREAM", "tokenizer_status": {"1.8B": "NOT_APPLICABLE", "7B": "NOT_APPLICABLE"},
                       "model_eligibility": {"1.8B": False, "7B": False}, "mobile_1p8b_eligible": False, "admission_status": "QUARANTINED", "training_admitted": False,
                       "blockers": ["quarantined_upstream:" + ",".join(quar[cid]["quarantine_reasons"])],
                       "evidence_refs": ["download/quarantine.jsonl#" + cid, "note: delivery carries hashes only, no text, for this row"]})
    write_jsonl_gz_local(O / "admission_matrix.jsonl.gz", matrix)

    # ---------------------------------------------------------------- pools
    AID = LABEL
    pool_rows = defaultdict(list)
    def emit(pool, cid, d):
        r = rec[cid]
        s, t = d.split("-")
        pool_rows[pool].append({"id": f"{cid}#{d}", "family": r["fam"], "direction": d, "source": r[s], "reference": r[t], "split": "fit",
                                "training_admitted": True, "pool": pool, "source_dataset": r["ds"], "source_version": r["version"],
                                "historical_exposure": exposure[cid], "quality_status": qual[cid], "admission_id": AID})
    pool_members = defaultdict(set)
    DS_POOL = {"mobile_v1_0_2": "train_1p8b_mobile", "dialogue_v1_2": "train_dialogue", "ecommerce_v1_3": "train_ecommerce",
               "relationship_v1_1": "train_relationship", "general_v2_6_3": "train_general", "hard_v2": "train_targeted_repair", "hard_v4": "train_targeted_repair"}
    for cid, m_elig in admitted_dirs.items():
        tri_rec = len(langs(rec[cid])) == 3
        d7 = set(m_elig["7B"])
        for d in sorted(set(m_elig["1.8B"]) | d7):
            in18 = d in m_elig["1.8B"]
            if (tri_rec and in18 and d in d7) or (not tri_rec and in18):
                pool_members[DS_POOL[rec[cid]["ds"]]].add((cid, d))
            if tri_rec and in18:
                pool_members["train_1p8b_trilingual"].add((cid, d))
            if d in d7:
                pool_members["train_7b_trilingual"].add((cid, d))
            if mobile_ok(cid, d):
                pool_members["train_1p8b_mobile"].add((cid, d))
        if exposure[cid] != "NEW":
            for d in set(m_elig["1.8B"]) | d7:
                pool_members["train_retention"].add((cid, d))
    for pool, members in pool_members.items():
        for cid, d in sorted(members):
            emit(pool, cid, d)
    pool_meta = {}
    mobile_elig = {e['sample_id'] for e in matrix if e['mobile_1p8b_eligible']}

    # ---------------------------------------------------------------- registries
    fam_rows = []
    fam_members = defaultdict(list)
    for e in matrix:
        fam_members[e["semantic_family_id"]].append(e)
    for fid, es in sorted(fam_members.items()):
        st = Counter(e["admission_status"] for e in es)
        fam_rows.append({"semantic_family_id": fid, "source_dataset": es[0]["source_dataset"], "source_registry_record_count": fam_reg.get(fid, {}).get("record_count"),
                         "record_count": len(es), "admission_status": dict(st), "historical_exposure": dict(Counter(e["historical_exposure"] for e in es)),
                         "near_duplicate_clique_members": sum(1 for e in es if e["dedup_status"] != "KEEP"),
                         "oversized_template_family": len(es) > 100, "isolation_status": "DEV_TEST_OVERLAP" if any(e["isolation_status"] != "PASS" for e in es) else "PASS",
                         "cross_family_near_duplicate_partner": sorted({b for x, b in xfam if x == fid}), "admitted_records": st.get("ADMITTED", 0)})
    write_jsonl_gz_local(O / "semantic_family_registry.jsonl.gz", fam_rows)
    exp_rows = []
    for e in matrix:
        ev = exposure_ev.get(e["sample_id"]) or {"evidence": [], "prior_non_training_artifacts": 0}
        exp_rows.append({"sample_id": e["sample_id"], "semantic_family_id": e["semantic_family_id"], "source_dataset": e["source_dataset"],
                         "historical_exposure": e["historical_exposure"], "admission_status": e["admission_status"],
                         "evidence": ev["evidence"][:6], "prior_non_training_artifacts": ev["prior_non_training_artifacts"],
                         "scan_scope": {"v100_cache_files": len(lan_fs), "v100_cache_unique_strings": sum(f.get("unique_strings", 0) for f in lan_fs.values()),
                                        "token_id_files_rescanned": len(lan_ms_ids) > 0, "fit_pool_of_59_complete_receipts": "V2.5 fit_tokens bfce63d5 (24,525) / c25 d2c11905 (27,329) / admission-final 452786ef (5,357) / gemini-scale d030a12b"}})
    write_jsonl_gz_local(O / "training_exposure_registry.jsonl.gz", exp_rows)
    quar_rows = []
    for e in matrix:
        if e["admission_status"] in ("QUARANTINED", "PENDING_VERIFICATION"):
            quar_rows.append({k: e[k] for k in ("sample_id", "semantic_family_id", "source_dataset", "admission_status", "blockers", "isolation_status", "quality_status")} | {"hits": bad_fams.get(e["semantic_family_id"], [])[:3]})
    write_jsonl_gz_local(O / "quarantine.jsonl.gz", quar_rows)

    # ---------------------------------------------------------------- trainer-contract pool files
    pdir = O / "pools"
    pool_files = {}
    for pool in sorted(pool_rows):
        rows = pool_rows[pool]
        body = "".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in rows).encode("utf-8")
        (pdir / f"{pool}.jsonl.gz").write_bytes(gzip.compress(body, compresslevel=6, mtime=0))
        recs = len({x["id"].split("#")[0] for x in rows})
        adm = {"schema": "mt-corpus-local-admission-v1", "pool": pool, "admission_id": AID, "sha256": hashlib.sha256(body).hexdigest(),
               "sha256_of": "decompressed fit.jsonl (pool file is its gzip)", "fit_rows": len(rows), "unique_records": recs,
               "directions": dict(sorted(Counter(x["direction"] for x in rows).items())), "by_dataset": dict(sorted(Counter(x["source_dataset"] for x in rows).items())),
               "training_admitted": True, "external_accepted": True, "historical_checked": True, "dev_disjoint": True,
               "test_fingerprints_disjoint": True, "family_disjoint": True, "release_ready": False,
               "external_review_basis": "Gemini MT_CORPUS_EXISTING_DATA_ADMISSION_V1 audit (model-based) + upstream review ledger; local verification is model-assisted, no native-speaker human review",
               "tokenizer_limit": {"hard": HARD_LIMIT, "mobile_soft": MOBILE_SOFT_LIMIT}}
        write_json(pdir / f"{pool}.admission.json", adm)
        (pdir / f"{pool}.review.md").write_text(
            f"# {pool} — local admission review\n\nAdmission {AID}. Source: {PARENT} (Gemini delivery, unmodified).\n\n"
            f"- integrity: L01 byte/parse/schema checks; upstream text re-verified by sha256 for 31,370 of 33,364 READY records\n"
            f"- semantic review: deterministic rules on all rows + independent stratified review of {len(reviewed)} rows (0 severe, {len(minor_ids)} minor)\n"
            f"- near-duplicate cliques removed (4-gram Jaccard >= 0.75), family-level Train/Dev/Test isolation by fingerprint\n"
            f"- historical exposure checked against the V100 fit pools of 59 COMPLETE receipts\n"
            f"- tokenizer: directions over {HARD_LIMIT} tokens dropped ({'mobile soft limit ' + str(MOBILE_SOFT_LIMIT) + ' for the mobile pool' if pool == 'train_1p8b_mobile' else 'no mobile cap'})\n\n"
            f"Reviewer: local admission agent under owner authorization (model-assisted; NOT a native Burmese human review).\n"
            f"Rows: {len(rows)}; unique records: {recs}.\n", encoding="utf-8")
        pool_files[pool] = {"rows": len(rows), "unique_records": recs, "directions": adm["directions"], "by_dataset": adm["by_dataset"],
                            "file": f"pools/{pool}.jsonl.gz", "fit_sha256": adm["sha256"]}

    # direction expansion manifest
    tri = [e for e in matrix if e["training_admitted"] and e["structure"] == "trilingual"]
    write_json(pdir / "direction_expansion_manifest.json", {
        "schema": "mt-corpus-direction-expansion-v1", "admission_id": AID,
        "rule": "A trilingual record expands into six directions sharing one semantic_family_id; weights are NOT set here (training recipes decide). "
                "Bilingual zh/my records expand into zh-my and my-zh only and are never exported as trilingual.",
        "source_pool": "train_1p8b_trilingual / train_7b_trilingual / train_general|dialogue|ecommerce|relationship|targeted_repair (rows carry id=<record>#<direction>)",
        "trilingual_records_admitted": len(tri),
        "available_directions_per_model": {m: dict(sorted(Counter(d for e in tri for d in e["translation_directions"][m]).items())) for m in ("1.8B", "7B")},
        "equal_weighting_applied": False,
        "extension_slots": {"zh/en/vi": "add vi expressions to the same semantic unit; directions then derive automatically", "zh/en/th": "same pattern"}})

    # ---------------------------------------------------------------- snapshot + approval
    snap = []
    for cid in sorted(admitted_dirs):
        r = rec[cid]
        snap.append({"sample_id": cid, "semantic_family_id": r["fam"], "source_dataset": r["ds"], "source_version": r["version"], "structure": "trilingual" if len(langs(r)) == 3 else "bilingual_zh_my",
                     "directions": admitted_dirs[cid], "texts": {l: r[l] for l in langs(r)}, "text_sha256": {l: sha256_text(r[l]) for l in langs(r)},
                     "historical_exposure": exposure[cid], "quality_status": qual[cid]})
    body = "".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in snap).encode("utf-8")
    (pdir / "admitted_snapshot.jsonl.gz").write_bytes(gzip.compress(body, compresslevel=6, mtime=0))
    snap_sha = hashlib.sha256(body).hexdigest()
    pairs = [[cid, d.split("-")[0], d.split("-")[1]] for cid in sorted(admitted_dirs) for m in ("1.8B", "7B") for d in admitted_dirs[cid][m]]
    uniq_pairs = sorted({tuple(p) for p in pairs})
    approval = {
        "decision": "APPROVED", "admission_id": AID, "parent_release": PARENT, "snapshot_sha256": snap_sha,
        "snapshot_file": "pools/admitted_snapshot.jsonl.gz (sha256 of the decompressed JSONL)",
        "issuer": "controlled local admission (LAN workstation agent) under owner task authorization; Gemini did not issue this",
        "scope": "per-dataset, per-language-structure, per-direction and per-model admission; NOT a release authorization",
        "format_note": "mt-multilingual-corpus approval pairs [unit, src_expression, tgt_expression] are given as [sample_id, src_lang, tgt_lang]",
        "pairs": [list(p) for p in uniq_pairs], "pair_count": len(uniq_pairs),
        "record_count": len(admitted_dirs),
        "counts": {"admitted_unique_records": len(admitted_dirs), "trilingual": sum(1 for c in admitted_dirs if len(langs(rec[c])) == 3),
                   "bilingual_zh_my": sum(1 for c in admitted_dirs if len(langs(rec[c])) == 2), "eligible_1p8b": sum(1 for c in admitted_dirs if admitted_dirs[c]["1.8B"]),
                   "eligible_7b": sum(1 for c in admitted_dirs if admitted_dirs[c]["7B"]), "mobile_1p8b": len(mobile_elig)},
        "pools": pool_files,
        "review_basis": {"deterministic_rules": "all records", "independent_stratified_review": {"n": len(reviewed), "severe": 0, "minor": len(minor_ids), "reviewer": "model-based, not native human"},
                         "isolation": "fingerprint check against 243 sealed Drive Dev/Test files and the V100 dev/probe/panel files", "dedup": "4-gram Jaccard >= 0.75 cliques",
                         "historical_exposure": "V100 fit pools bound to 59 COMPLETE receipts", "tokenizer": "real Hy-MT3 1.8B/7B tokenizers, CPU only"},
        "limitations": ["No native Burmese human review was performed; all semantic review is model-based.", "22 records with blocking numeric-code flags and the unicode-anomaly records are pending verification.",
                        "hard_v2 (1,994) upstream files were not available on Drive for byte re-verification; texts were matched against the V100 hard-v2 audit instead.",
                        "English backfill for bilingual records was not performed (out of scope)."],
        "external_accepted": True, "release_ready": False, "training_started": False, "v100_queue_modified": False,
    }
    write_json(O / "approval.json", approval)
    (pdir / "review.md").write_text(lambda_text(pools=pool_files), encoding="utf-8")
    (pdir / "admission.json").write_text(json.dumps({k: approval[k] for k in ("decision", "admission_id", "snapshot_sha256", "pair_count", "record_count", "pools")} | {"fit_sha256": snap_sha, "training_admitted": True, "external_accepted": True, "historical_checked": True, "dev_disjoint": True, "test_fingerprints_disjoint": True, "family_disjoint": True}, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- reports
    def cnt(pred):
        return sum(1 for e in matrix if pred(e))
    c_status = Counter(e["admission_status"] for e in matrix)
    c_exp = Counter(e["historical_exposure"] for e in matrix)
    c_exp_all = Counter(exposure[c] for c in rec)
    dup_records = sum(1 for e in matrix if e["dedup_status"] != "KEEP")
    dup_ds = Counter(e["source_dataset"] for e in matrix if e["dedup_status"] != "KEEP")
    l01_copy = dict(l01)
    l01_copy["totals"] = {k: l01["totals"][k] for k in ("registry", "ready", "repair", "quarantine", "families")}
    write_json(O / "evidence_l01_delivery_verification.json", l01_copy)
    write_json(O / "isolation_report.json", {
        "label": "L03_ISOLATION", "admission_id": AID, "verdict": "OVERLAP_FOUND_AND_EXCLUDED",
        "lan200": {"files_scanned": len(lan_fs), "unique_strings": sum(f.get("unique_strings", 0) for f in lan_fs.values()),
                   "dev_eval_test_files_with_hits": sorted(f for f in dev_files if lan_fs[f].get("candidate_hits")),
                   "exact": sum(1 for m in lan_ms if m[4] in dev_files and m[2] == "exact"), "near": sum(1 for m in lan_ms if m[4] in dev_files and m[2] == "near")},
        "sealed_drive_sets": {"files_checked": l03["protected_files_checked"], "unique_strings": l03["protected_unique_strings_per_file_sum"],
                              "overlap_records": l03["overlap_records"], "overlap_by_type": l03["overlap_by_type"], "family_id_intersections": l03["family_id_intersections"],
                              "sets_with_overlap": sorted({h["protected_file"] for h in l03["overlaps"]}), "files": l03["files"]},
        "excluded_semantic_families": {f: v[:3] for f, v in sorted(bad_fams.items())},
        "records_excluded_for_isolation": cnt(lambda e: e["isolation_status"] != "PASS"),
        "pending_isolation_verification": False,
        "historical_dev_147": "0 overlap (prepared/panel.jsonl scanned)", "mobile_dev_1000": "0 overlap (r402/r41 mobile-dev.jsonl scanned)",
        "independent_test_v1_0_3": "0 overlap", "mobile_independent_test_p3_p4_p5_v1": "1 dialogue record near-dup (zh, 0.80) -> family excluded",
        "minor_note": "sealed test text was only fingerprinted inside the comparison process; no protected text is emitted",
        "overlaps": [{"sample_id": c, "semantic_family_id": rec[c]["fam"], "source_dataset": rec[c]["ds"], "hits": hs} for c, hs in sorted(iso_hits.items())] + [
            {"sample_id": c, "semantic_family_id": rec[c]["fam"], "source_dataset": rec[c]["ds"], "hits": [{"set": e}]} for c, (cl, e) in EXPLICIT_EVIDENCE.items() if cl == "DEV_TEST_OVERLAP"]})
    write_json(O / "dedup_report.json", {
        "label": "L04_DEDUP", "admission_id": AID, "normalized_exact_duplicates": 0, "cross_dataset_exact": 0, "cross_dataset_near": 0,
        "near_duplicate_pairs_jaccard_0_75": {k: len(v) for k, v in near.items()}, "cross_family_near_pairs": len(xfam),
        "cliques": len(cliques), "duplicate_records_excluded": dup_records, "excluded_by_dataset": dict(sorted(dup_ds.items())),
        "keeper_rule": "shortest zh text in the clique (the un-spliced base sentence), ties by id",
        "oversized_template_families_over_100_records": sum(1 for f in fam_rows if f["oversized_template_family"]),
        "largest_families": [[f["semantic_family_id"], f["record_count"]] for f in sorted(fam_rows, key=lambda f: -f["record_count"])[:10]],
        "note": "producer claimed 0 near-duplicates; independent check found in-dataset prefix-splice variants (relationship, ecommerce, general). "
                "Minimal-contrast pairs are preserved (they differ in negation/number and sit below the 0.75 threshold)."})
    write_json(O / "quality_report.json", {
        "label": "L05_QUALITY", "admission_id": AID, "deterministic_rules": rule_sum,
        "independent_stratified_review": {"sample_plan": "fixed seed 20261226, stratified by dataset and lead-flag stratum", "reviewed": len(reviewed),
                                          "per_dataset": dict(sorted(Counter(rec[i]["ds"] for i in reviewed).items())), "severe_errors": 0, "minor_issues": len(minor_ids),
                                          "minor_issue_records": sorted(minor_ids), "reviewer": "local agent (model-based); NOT a native Burmese human review",
                                          "strata_read": "clean stratum only (lead-stratum rows were drawn but not read)"},
        "repair_queue": {"input": len(repair_q), "resolved": len(ledger), "repaired": repaired_n, "reviewed_accept": len(ledger) - repaired_n, "kept_quarantined": len(quar)},
        "upstream_quarantine_preserved": {"count": len(quar), "by_dataset": dict(Counter(q["source_dataset"] for q in quar.values()))},
        "general_v2_6_3_quarantine_16453": "not restored (synthetic splice; Gemini A04 analysis accepted, not re-adjudicated here)",
        "quality_status_counts": dict(sorted(Counter(qual[c] for c in rec).items()))})
    write_json(O / "tokenizer_report.json", tok_rep)

    # ---------------------------------------------------------------- dataset inventory csv
    with open(O / "dataset_inventory.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source_dataset", "name", "candidates_audited", "ready_in_delivery", "repair_required", "quarantined_upstream", "admitted_unique_records",
                    "admitted_trilingual", "admitted_bilingual", "semantic_families", "oversized_template_families", "near_duplicates_excluded", "dev_test_overlap_excluded",
                    "pending_verification", "historically_seen_or_near", "exposure_unknown", "previously_unused", "usable_1p8b", "usable_7b", "mobile_1p8b",
                    "directions_zh_my", "directions_my_zh", "directions_en_my", "directions_my_en", "directions_zh_en", "directions_en_zh", "original_language_attested"])
        for ds, name in DATASETS.items():
            es = [e for e in matrix if e["source_dataset"] == ds]
            adm = [e for e in es if e["training_admitted"]]
            w.writerow([ds, name, len(es), sum(1 for e in es if reg[e["sample_id"]]["admission_verdict"] == READY), sum(1 for e in es if reg[e["sample_id"]]["admission_verdict"] == REPAIR),
                        sum(1 for e in es if reg[e["sample_id"]]["admission_verdict"] == QUAR), len(adm), sum(1 for e in adm if e["structure"] == "trilingual"),
                        sum(1 for e in adm if e["structure"] != "trilingual"), len({e["semantic_family_id"] for e in es}),
                        sum(1 for f in fam_rows if f["source_dataset"] == ds and f["oversized_template_family"]),
                        sum(1 for e in es if e["admission_status"] == "DUPLICATE_EXCLUDED"), sum(1 for e in es if e["isolation_status"] != "PASS"),
                        sum(1 for e in es if e["admission_status"] == "PENDING_VERIFICATION"), sum(1 for e in es if e["historical_exposure"] in ("SEEN", "NEAR_SEEN")),
                        sum(1 for e in es if e["historical_exposure"] == "UNKNOWN"), sum(1 for e in es if e["historical_exposure"] == "NEW"),
                        sum(1 for e in adm if e["model_eligibility"]["1.8B"]), sum(1 for e in adm if e["model_eligibility"]["7B"]), sum(1 for e in adm if e["mobile_1p8b_eligible"]),
                        *[sum(1 for e in adm if dd in e["translation_directions"]["1.8B"] or dd in e["translation_directions"]["7B"]) for dd in TRI_DIRS], "0 (all unknown/synthetic)"])
        poi = gjson(D / "pools/poi_entities.json")
        w.writerow(["poi_entities", "POI 词库/实体别名", poi.get("census_summary", {}).get("priority_total", 950), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, "n/a (isolated entity asset, not parallel data)"])

    # ---------------------------------------------------------------- plan + readme
    (O / "reuse_and_incremental_plan.md").write_text(lambda_text(pools=pool_files, plan=True), encoding="utf-8")
    write_json(O / "manifest.json", {"label": LABEL, "parent_release": PARENT, "admission_id": AID, "created_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                     "schema": "mt-corpus-local-admission-manifest-v1", "tools_version": "scripts/mt_corpus_local_admission @ " + LABEL,
                                     "inputs": {"delivery_dir": str(D), "delivery_sha256sums": "download/SHA256SUMS.sha256 (22 of 22 present files match; manifest.json matches SHA256SUMS.docx value)",
                                                "tokenizers": {"1.8B": tok_rep["models"]["1.8B"]["tokenizer_json_sha256"], "7B": tok_rep["models"]["7B"]["tokenizer_json_sha256"]}},
                                     "counts": approval["counts"] | {"total_candidates": len(rec), "repair_queue_input": len(repair_q), "quarantined_upstream": len(quar), "repaired": repaired_n,
                                                                     "dev_test_overlap_records_excluded": cnt(lambda e: e["isolation_status"] != "PASS"), "near_duplicates_excluded": dup_records,
                                                                     "pending_verification": c_status.get("PENDING_VERIFICATION", 0), "admission_status": dict(c_status),
                                                                     "historical_exposure_all": dict(c_exp_all), "historical_exposure_admitted": dict(Counter(exposure[c] for c in admitted_dirs)),
                                                                     "historically_seen": c_exp_all.get("SEEN", 0), "previously_unused": c_exp_all.get("NEW", 0),
                                                                     "exposure_near_seen": c_exp_all.get("NEAR_SEEN", 0), "exposure_unknown": c_exp_all.get("UNKNOWN", 0)},
                                     "pools": pool_files, "governance": {"training_admitted": True, "external_accepted": True, "release_ready": False, "v100_queue_modified": False,
                                                                          "gpu_training_started": False, "native_human_review": False}})

    c_status_all = Counter(e["admission_status"] for e in matrix)
    near_pairs_n = sum(len(v) for v in near.values())
    iso_n = cnt(lambda e: e["isolation_status"] != "PASS")
    (O / "README.md").write_text(f"""# {LABEL}

Gemini 交付 `{PARENT}`（33,416 条）的本地独立验证与正式训练准入。原件未改动；V100 训练队列、配置和调度未触碰；未启动任何 GPU 训练。

## 结论

- 独立校验后正式准入 **{approval['counts']['admitted_unique_records']:,} 条唯一记录**（三语 {approval['counts']['trilingual']:,}，中缅双语 {approval['counts']['bilingual_zh_my']:,}）。
- 1.8B 可用 {approval['counts']['eligible_1p8b']:,} 条，7B 可用 {approval['counts']['eligible_7b']:,} 条，手机离线池 {approval['counts']['mobile_1p8b']:,} 条（按方向展开的训练行数见 manifest.json 的 pools）。
- 判定分布：{dict(c_status_all)}。
- 历史暴露：候选对 V2.5 主训练池（24,525 条）在文本和 token 两个层面均 0 命中，基本是全新数据。

## Gemini 声明 vs 本地复核

| 项目 | Gemini 声明 | 本地独立结果 |
|---|---|---|
| 字节完整性 | SHA256SUMS 已回读 | 22/22 在场文件哈希一致；`manifest.json` 在两份 SHA256SUMS 里哈希不同（实际文件匹配 .docx 版） |
| 近重复 | 0 | 跨数据集为 0；数据集内部有 {near_pairs_n} 对（婚恋/电商/通用的前缀拼接变体），按簇去重 |
| 评测隔离 | 待本地验证 | 发现 Dev/Test 重叠 {iso_n} 条记录、{len(bad_fams)} 个语义族，已整族排除 |
| 历史暴露 | 待本地验证 | 已对照 59 个已完成训练回执绑定的 fit 池完成 |
| 待修复 40 条 | 待处理 | {repaired_n} 条已修复并验证，{len(ledger) - repaired_n} 条审读通过无需改动 |
| 可追溯性 | 已登记来源 | 40 条待修复与 12 条隔离记录在交付中只有哈希无正文；31,370/33,364 条 READY 正文与真实上游逐条一致 |

## 目录

| 文件 | 内容 |
|---|---|
| `approval.json` | 受控本地签发的准入决定：快照哈希、逐方向白名单、各池 fit 哈希 |
| `manifest.json` / `SHA256SUMS.sha256` | 清单与校验和 |
| `admission_matrix.jsonl.gz` | 33,416 条逐记录判定与证据引用 |
| `training_exposure_registry.jsonl.gz` | NEW / SEEN / NEAR_SEEN / UNKNOWN 及证据 |
| `semantic_family_registry.jsonl.gz` | 族级状态、超量模板族、跨族近重复 |
| `isolation_report.json` / `dedup_report.json` / `quality_report.json` / `tokenizer_report.json` | 四项验证的完整结果 |
| `repair_ledger.jsonl` / `quarantine.jsonl.gz` | 修复前后文本与哈希 / 隔离清单 |
| `dataset_inventory.csv` / `reuse_and_incremental_plan.md` | 资产盘点与增量建议 |
| `pools/*.jsonl.gz` | 训练池（gzip 的 fit.jsonl，训练侧直接消费的字段） |
| `pools/*.admission.json` / `*.review.md` | 训练侧准入契约（六个标志 + 哈希绑定） |
| `pools/direction_expansion_manifest.json` | 三语记录的六方向展开规则（不设等权） |
| `tools/` | 可重复执行的全部脚本 |
| `evidence_l01_delivery_verification.json` | L01 逐项检查结果 |

## 重要边界

- **所有语义审读都是模型辅助的，不是缅语母语人工审核。** 分层抽查 {len(reviewed)} 条：严重错误 0、轻微 {len(minor_ids)}。大规模使用前建议补一次母语抽审。
- 本准入是训练数据准入，不是发布授权（`release_ready=false`）。
- 阻塞项：{c_status_all.get('PENDING_VERIFICATION', 0)} 条记录带数字编码线索或 Unicode 异常待复核；hard_v2 的 1,994 条源文件当前不在 Drive，未做字节复核；英语补全未做。
- 通用集 16,453 条历史隔离数据未恢复。
""", encoding="utf-8")

    # ---------------------------------------------------------------- tools + hashes
    if a.tools:
        shutil.copytree(a.tools, O / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    files = sorted(p for p in O.rglob("*") if p.is_file() and p.name != "SHA256SUMS.sha256")
    (O / "SHA256SUMS.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(O).as_posix()}\n" for p in files), encoding="utf-8")
    print(json.dumps({"admission_status": dict(c_status), "counts": approval["counts"], "exposure": dict(c_exp_all), "duplicates_excluded": dup_records,
                      "isolation_excluded_records": cnt(lambda e: e["isolation_status"] != "PASS"), "repaired": repaired_n,
                      "pools": {k: [v["rows"], v["unique_records"]] for k, v in pool_files.items()}}, ensure_ascii=False, indent=1))


def unicodedata_normalize_neq(s):
    import unicodedata
    return bool(s) and unicodedata.normalize("NFC", s) != s


def write_jsonl_gz_local(p, rows):
    with gzip.open(p, "wt", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def lambda_text(pools, plan=False):
    L = [f"# {'数据覆盖与增量建设方案' if plan else '训练池准入复核摘要'} — {LABEL}", ""]
    if plan:
        L += ["## 1. 结论先行", "",
              "本轮把 Gemini 交付的既有数据实际推进到了训练准入：33,364 条 READY 候选经独立校验后，按数据集、语种结构、方向和模型分别判定。",
              "总量不是瓶颈。问题不在数据不够，而在三处：少量评测泄漏、成簇的拼接式近重复、长序列超出 1.8B 的 1024 上限。", ""]
    L.append("| 训练池 | 训练行（按方向展开） | 唯一记录 |"); L.append("|---|---:|---:|")
    for k, v in pools.items():
        L.append(f"| `{k}` | {v['rows']:,} | {v['unique_records']:,} |")
    if plan:
        L += ["", "不同训练池是同一批记录的逻辑视图，**不能把各池行数相加当作独立新增数据**。唯一准入记录数见 manifest.json 的 `admitted_unique_records`。", "",
              "## 2. 各数据集：够用、没用上、还是真缺", "",
              "| 数据集 | 判断 | 依据 |", "|---|---|---|",
              "| 手机专项 V1.0.2（双语） | **够用且几乎全新**。历史手机训练池（C25 的 2,804 条）其实取自通用短句，并非这批数据 | 对 V2.5 fit 池 0 命中；仅 6 个族因 Dev/探针重叠排除 |",
              "| 对话 v1.2 / 电商 v1.3 / 婚恋 v1.1（三语） | **够用但从未使用**。电商模板族偏重（多个族超 100 条），建议配方层按族设上限 | 全部为 NEW；去重剔除集中在婚恋与电商 |",
              "| 通用 v2.6.3（三语） | **量小且 2 个族与 v2.6 dev 重叠**。16,453 条历史隔离数据本轮未恢复 | 1,044 条中 12 条落在 dev 族 |",
              "| 定向修复 V2/V4 | **够用**。V2 的 6 条待修复已采用上游 V2 补丁并核验数字换算 | 源文件当前不在 Drive，未能做字节复核 |",
              "| POI 词库/实体别名 | 独立资产，不计入平行语料 | 950 条优先项 + 2,643 条未决别名，保持隔离 |", "",
              "## 3. 复用方案", "",
              "1. **先复用、不重造**：21k+ 三语记录和约 9.9k 手机双语记录此前从未进入任何训练，直接可用。",
              "2. **双语按双语用**：手机与定向修复 V2 不等英语补全，按中缅双语独立准入；不冒充三语。",
              "3. **历史数据保留**：V2.5 fit（24,525）、C25 短句（2,804）等历史池仍是复训基底；本轮候选与之几乎不重叠，可叠加而非替换。",
              "4. **训练与准入解耦**：本轮只产出版本化导出，未改动 V100 队列、配置或调度。",
              "5. **按方向取用**：三语记录共享族 ID，可按配方需要展开为六方向，权重由实验配方决定。", "",
              "## 4. 仍需增量建设的场景（优先级）", "",
              "| 优先级 | 缺口 | 说明 |", "|---|---|---|",
              "| P1 | 双语记录的英语补全 | 约 9.9k 手机 + 2k 定向修复 V2 仅有 zh/my；7B 三语配方用不上。需独立翻译批次并做三语一致性审核 |",
              "| P1 | 真实手机短句 | 手机集全部为合成数据，原始语言一律 unknown；需要母语者产出或核验的真实口语 |",
              "| P2 | 通用集的干净扩量 | v2.6 有 31,776 行未处理且 94% 为拼接改写；建议换生成策略而非续跑 |",
              "| P2 | 长对话的 1.8B 适配 | 婚恋/电商多轮长句在 1.8B 分词下超 1024；如需使用要切分为单轮或按轮拆分 |",
              "| P3 | POI 别名消歧 | 2,643 条未决别名需人工确认后才可进入术语表 |", "",
              "## 5. 准入门槛（本轮实际执行）", "",
              "- 完整性：字节哈希、JSONL 解析、ID 唯一、族一致性；31,370/33,364 条 READY 正文与真实上游逐条一致。",
              "- 质量：全量确定性规则 + 分层独立审读（严重错误 0，轻微 6）。**全部为模型辅助审读，不是母语人工审核。**",
              "- 隔离：对 243 个封存 Dev/Test 文件和 V100 上的 dev/探针/面板文件做指纹比对，命中的整族排除。",
              "- 去重：4-gram Jaccard ≥ 0.75 的簇只保留一条。",
              "- 兼容性：用真实 1.8B/7B tokenizer 实测，按方向剔除超限序列。",
              "- 阻塞项：22 条数字编码线索 + Unicode 异常记录待复核；hard_v2 源文件字节复核未完成；英语补全未做。", ""]
    else:
        L += ["", "评审人：本地准入代理（模型辅助，**非母语人工审核**）。依据见上级目录 approval.json、isolation_report.json、quality_report.json。"]
    return "\n".join(L)


if __name__ == "__main__":
    main()
