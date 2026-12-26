"""V1.1 focused-delta builder: applies reviewed decisions on top of the frozen V1 admission.

Everything not touched by a decision is inherited from the V1 admission matrix byte-for-byte (same sample_id,
same semantic_family_id). Changed records are re-derived with the same rules V1 used (quality gate, per-model
token limits, mobile soft limit), re-tokenized with the real Hy-MT3 tokenizers when their text changed.

Usage (venv python, CPU only):
  python -I build_v11.py --v1 V1_DIR --download DELIVERY_DIR --work V1_WORK --decisions decisions.json \
      --review quality_review_delta.jsonl --provenance source_provenance_report.json \
      --tok18 DIR --tok7b DIR --repo REPO_ROOT --out OUT_DIR [--loader actual_loader_validation.json]

Pools are written in the layout the real trainer reads: pools/<pool>/fit.jsonl + admission.json + review.md,
with admission.json carrying sha256 (fit.jsonl) and review_sha256, which the V1 pool files lacked.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LANGS, sha256_text, write_json  # noqa: E402
from l06_tokenizer import HARD_LIMIT, MOBILE_SOFT_LIMIT, Model, zawgyi_suspect  # noqa: E402

LABEL = "MT_CORPUS_LOCAL_ADMISSION_V1_1_FOCUSED_DELTA"
PARENT = "MT_CORPUS_EXISTING_DATA_LOCAL_ADMISSION_V1"
BI_DIRS = ("my-zh", "zh-my")
FLAGS = ("training_admitted", "external_accepted", "historical_checked", "dev_disjoint", "test_fingerprints_disjoint", "family_disjoint")
ADMIT_Q = {"PASS_RULES_AND_DATASET_SAMPLE", "REVIEWED_ACCEPT", "REPAIRED_VERIFIED", "REVIEW_MINOR_ISSUE_ADMITTED"}
DS_POOL = {"mobile_v1_0_2": "train_1p8b_mobile", "dialogue_v1_2": "train_dialogue", "ecommerce_v1_3": "train_ecommerce",
           "relationship_v1_1": "train_relationship", "general_v2_6_3": "train_general", "hard_v2": "train_targeted_repair",
           "hard_v4": "train_targeted_repair"}
# Pools the real R40/R41/R42 1.8B loader and the 7B QLoRA prepare step can consume: they only accept zh-my / my-zh.
LOADER_POOLS = {"train_zhmy_1p8b": "1.8B", "train_zhmy_7b": "7B"}
REVIEWER = "local agent review (model-assisted; NOT a native Burmese human review)"


def gj(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def body_of(rows):
    return "".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in rows).encode("utf-8")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def nfc_neq(s: str) -> bool:
    return bool(s) and unicodedata.normalize("NFC", s) != s


def main():
    ap = argparse.ArgumentParser()
    for k in ("v1", "download", "work", "decisions", "review", "provenance", "tok18", "tok7b", "repo", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--loader", help="actual_loader_validation.json produced by the LAN200 dry-run")
    ap.add_argument("--loader-exclude", help="rows the real 1.8B loader rejected (id=<record>#<direction>, reason); removed from the 1.8B whitelist")
    a = ap.parse_args()
    V1, D, W, O = Path(a.v1), Path(a.download), Path(a.work), Path(a.out)
    if O.exists():
        shutil.rmtree(O)
    (O / "pools").mkdir(parents=True)
    sys.path.insert(0, a.repo)
    from mtpruning.corpus import build_prompt

    # ---------------------------------------------------------------- V1 frozen state
    v1m = {e["sample_id"]: e for e in gj(V1 / "admission_matrix.jsonl.gz")}
    v1snap = {s["sample_id"]: s for s in gj(V1 / "pools/admitted_snapshot.jsonl.gz")}
    v1_approval = json.loads((V1 / "approval.json").read_text(encoding="utf-8"))
    v1_ledger = gj(V1 / "repair_ledger.jsonl")
    v1_manifest = json.loads((V1 / "manifest.json").read_text(encoding="utf-8"))
    decisions = {d["sample_id"]: d for d in json.loads(Path(a.decisions).read_text(encoding="utf-8"))}
    for sid, d in decisions.items():
        assert sid in v1m, sid

    # text for every record a decision touches
    texts = {}
    for sid in decisions:
        if sid in v1snap:
            texts[sid] = dict(v1snap[sid]["texts"])
    need = [s for s in decisions if s not in texts]
    if need:
        want = set(need)
        for f in ("part01", "part02", "part03"):
            for o in gj(D / f"ready_for_local_admission.{f}.jsonl.gz"):
                if o["semantic_id"] in want:
                    texts[o["semantic_id"]] = {l: o[l] for l in LANGS if o.get(l)}
    repair_rows = {o["id"]: o for o in gj(W / "repair_rows.jsonl")}
    for sid in need:
        if sid not in texts:
            r = repair_rows[sid]
            texts[sid] = {l: r[l] for l in LANGS if r.get(l)}
    assert all(s in texts for s in decisions), [s for s in decisions if s not in texts]

    # V1 per-model token lengths for records whose text did not change
    tok = defaultdict(dict)
    for x in gj(W / "l06_tokenizer_rows.jsonl.gz") + gj(W / "l06_repaired_rows.jsonl.gz"):
        tok[x["id"]][x["model"]] = {d: sum(v) for d, v in x["dirs"].items()}

    # ---------------------------------------------------------------- tokenize changed records with the real tokenizers
    changed = [s for s, d in decisions.items() if d.get("changes")]
    models = {}
    for name, path in (("1.8B", Path(a.tok18)), ("7B", Path(a.tok7b))):
        models[name] = Model(path, name) if changed else None
    tok_report = {"records_retokenized": len(changed), "tokenizer_json_sha256": {}, "template_check": {}}
    for name, m in models.items():
        if not m:
            continue
        tok_report["tokenizer_json_sha256"][name] = sha((m.path / "tokenizer.json").read_bytes())
        jobs, enc = [], {l: {} for l in LANGS}
        for sid in changed:
            o = texts[sid]
            for l in LANGS:
                if o.get(l) and o[l] not in enc[l]:
                    enc[l][o[l]] = m.tok([o[l]], add_special_tokens=False)["input_ids"][0]
            for s in LANGS:
                for t in LANGS:
                    if s != t and o.get(s) and o.get(t):
                        jobs.append((sid, f"{s}-{t}", build_prompt(s, t, o[s])[0]))
        pids = m.prompt_ids_batch([j[2] for j in jobs])
        n_chk, n_bad = m.check_template([j[2] for j in jobs], pids)
        tok_report["template_check"][name] = {"sampled": n_chk, "mismatch": n_bad}
        for (sid, d, _), pi in zip(jobs, pids):
            s, t = d.split("-")
            tok[sid][name][d] = len(pi) + len(enc[t][texts[sid][t]]) + 1  # prompt + response + eos, same measure as L06

    # ---------------------------------------------------------------- apply decisions
    matrix, new_texts, quality = [], {}, {}
    delta = []
    new_ledger, v1_ledger_out = [], []
    v1_text_changed = {x["sample_id"] for x in v1_ledger if x["text_changed"]}
    for sid in sorted(v1m):
        e = dict(v1m[sid])
        v1_status = e["admission_status"]
        d = decisions.get(sid)
        if d is None:
            if sid in v1snap:
                new_texts[sid] = dict(v1snap[sid]["texts"])
            quality[sid] = e["quality_status"]
        else:
            assert d["action"] in ("REVIEW_ACCEPT", "REPAIR", "KEEP_PENDING", "QUARANTINE"), d
            old = dict(texts[sid])
            new = dict(old)
            for lang, txt in (d.get("changes") or {}).items():
                assert txt != old[lang], (sid, lang)
                new[lang] = txt
            for lang in LANGS:  # a repair must not break the record's structure
                assert bool(old.get(lang)) == bool(new.get(lang)), sid
            if d["action"] in ("REVIEW_ACCEPT", "REPAIR"):
                q = "REPAIRED_VERIFIED" if d["action"] == "REPAIR" else d.get("quality_status", "REVIEWED_ACCEPT")
                if d.get("admit") is False:  # text fixed, but the record still fails review: stays out of every pool
                    q = "PENDING_VERIFICATION:" + d.get("quality_status", "review_unresolved")
            elif d["action"] == "KEEP_PENDING":
                q = "PENDING_VERIFICATION:" + d.get("quality_status", "review_unresolved")
            else:
                q = "REVIEW_QUARANTINED"
            quality[sid] = q
            if d["action"] == "REPAIR":
                if d.get("admit") is not False:
                    new_texts[sid] = new
                new_ledger.append({
                    "sample_id": sid, "semantic_family_id": e["semantic_family_id"], "source_dataset": e["source_dataset"],
                    "v1_admission_status": v1_status, "modified_fields": sorted(d["changes"]), "repair_reason": d["reason"],
                    "issue_type": d.get("issue_type", ""), "review_result": d["review_result"],
                    "old": {l: old[l] for l in LANGS if old.get(l)} | {l + "_sha256": sha256_text(old[l]) for l in LANGS if old.get(l)},
                    "new": {l: new[l] for l in LANGS if new.get(l)} | {l + "_sha256": sha256_text(new[l]) for l in LANGS if new.get(l)},
                    "evidence_refs": d.get("evidence_refs", []), "reviewer": REVIEWER, "ledger_version": LABEL})
            elif d["action"] == "REVIEW_ACCEPT":
                if sid not in v1snap:
                    new_texts[sid] = new
            e["quality_status"] = q
            e["blockers"] = [b for b in e["blockers"] if not b.startswith("quality:")] + (
                [] if q in ADMIT_Q else ["quality:" + q])
        # re-derive admission for touched records (and keep V1 verdicts for everything else)
        if d is not None:
            structure = e["structure"]
            ok = not e["blockers"]
            status = "ADMITTED" if ok else ("QUARANTINED" if e["isolation_status"] != "PASS" or quality[sid] == "REVIEW_QUARANTINED"
                                            else "DUPLICATE_EXCLUDED" if e["dedup_status"] == "DUPLICATE_EXCLUDED" else "PENDING_VERIFICATION")
            t18 = {dr: n for dr, n in tok.get(sid, {}).get("1.8B", {}).items() if n <= HARD_LIMIT}
            t7 = {dr: n for dr, n in tok.get(sid, {}).get("7B", {}).items() if n <= HARD_LIMIT} if structure == "trilingual" else {}
            e["translation_directions"] = {"1.8B": sorted(t18) if ok else [], "7B": sorted(t7) if ok else []}
            e["model_eligibility"] = {m: bool(v) for m, v in e["translation_directions"].items()}
            e["mobile_1p8b_eligible"] = ok and e["source_dataset"] in ("mobile_v1_0_2", "hard_v2") and any(
                dr in BI_DIRS and n <= MOBILE_SOFT_LIMIT for dr, n in t18.items())
            e["admission_status"], e["training_admitted"] = status, ok
            e["admission_id"] = LABEL
            e["v1_admission_status"] = v1_status
            e["evidence_refs"] = e["evidence_refs"] + [f"repair_ledger.jsonl#{sid}", f"quality_review_delta.jsonl#{sid}"]
        if e["isolation_status"] == "QUARANTINED_UPSTREAM" and e["historical_exposure"] == "NEW":
            e["historical_exposure"] = "NOT_EVALUATED_UPSTREAM_QUARANTINED"  # no text in the delivery: never scanned
        if e["training_admitted"] and sid not in new_texts:
            new_texts[sid] = dict(v1snap[sid]["texts"])
        matrix.append(e)
        # V1 -> V1.1 change ledger (mutually exclusive)
        repaired_here = any(x["sample_id"] == sid for x in new_ledger)
        if v1_status == "ADMITTED" and not e["training_admitted"]:
            cls = "ADMISSION_REVOKED"  # was in the V1 whitelist, is not any more (resulting status kept below)
        elif v1_status != "ADMITTED" and e["training_admitted"]:
            cls = "NEWLY_ADMITTED"
        elif v1_status != e["admission_status"]:
            cls = "QUARANTINED" if e["admission_status"] == "QUARANTINED" else "PENDING"
        elif repaired_here:
            cls = "REPAIRED"
        else:
            cls = "UNCHANGED"
        delta.append({"sample_id": sid, "semantic_family_id": e["semantic_family_id"], "source_dataset": e["source_dataset"],
                      "v1_status": v1_status, "v1_1_status": e["admission_status"], "change": cls,
                      "text_changed_in_v1_1": any(x["sample_id"] == sid for x in new_ledger),
                      "text_changed_in_v1": sid in v1_text_changed, "reason": (d or {}).get("reason", "")})

    for x in v1_ledger:
        y = dict(x)
        y["ledger_version"], y["inherited_from"] = PARENT, PARENT
        y["action"] = "UPSTREAM_REVISION_ADOPTED_NO_LOCAL_CHANGE" if (x["action"] == "REPAIRED" and not x["text_changed"]) else x["action"]
        v1_ledger_out.append(y)
    assert sum(x["text_changed_in_v1_1"] for x in delta) == len(new_ledger)
    # ---------------------------------------------------------------- real-loader row rule (response tokens, chat template)
    loader_x = json.loads(Path(a.loader_exclude).read_text(encoding="utf-8")) if a.loader_exclude else []
    lx_rec = defaultdict(set)
    for x in loader_x:
        cid, dr = x["id"].split("#")
        lx_rec[cid].add(dr)
    lx_rows = 0
    for e in matrix:
        if e["sample_id"] in lx_rec and e["training_admitted"]:
            gone = [d for d in e["translation_directions"]["1.8B"] if d in lx_rec[e["sample_id"]]]
            e["loader_excluded_directions_1p8b"] = {d: next(x["reason"] for x in loader_x if x["id"] == e["sample_id"] + "#" + d) for d in gone}
            e["translation_directions"]["1.8B"] = [d for d in e["translation_directions"]["1.8B"] if d not in lx_rec[e["sample_id"]]]
            e["model_eligibility"]["1.8B"] = bool(e["translation_directions"]["1.8B"])
            e["mobile_1p8b_eligible"] = e["mobile_1p8b_eligible"] and any(
                d in e["translation_directions"]["1.8B"] and d in BI_DIRS and tok.get(e["sample_id"], {}).get("1.8B", {}).get(d, 10 ** 9) <= MOBILE_SOFT_LIMIT
                for d in BI_DIRS)
            lx_rows += len(gone)
            if not e["translation_directions"]["1.8B"] and not e["translation_directions"]["7B"]:
                e["training_admitted"], e["admission_status"] = False, "PENDING_VERIFICATION"
                e["blockers"].append("no_direction_survives_real_loader_rule")
    for x in delta:
        x["directions_cut_by_real_loader_rule"] = x["sample_id"] in lx_rec
    for name, rows in (("admission_matrix.jsonl.gz", matrix), ("admission_delta.jsonl.gz", delta)):
        (O / name).write_bytes(gzip.compress(body_of(rows), compresslevel=6, mtime=0))

    # ---------------------------------------------------------------- snapshot
    admitted = {e["sample_id"]: e for e in matrix if e["training_admitted"]}
    snap = [{"sample_id": s, "semantic_family_id": admitted[s]["semantic_family_id"], "source_dataset": admitted[s]["source_dataset"],
             "source_version": admitted[s]["source_version"], "structure": admitted[s]["structure"], "directions": admitted[s]["translation_directions"],
             "texts": new_texts[s], "text_sha256": {l: sha256_text(t) for l, t in new_texts[s].items()},
             "historical_exposure": admitted[s]["historical_exposure"], "quality_status": quality[s]} for s in sorted(admitted)]
    snap_body = body_of(snap)
    (O / "admitted_snapshot.jsonl.gz").write_bytes(gzip.compress(snap_body, compresslevel=6, mtime=0))
    snap_sha = sha(snap_body)

    # ---------------------------------------------------------------- pools
    pool_members = defaultdict(set)
    for cid, e in admitted.items():
        tri = e["structure"] == "trilingual"
        d18, d7 = set(e["translation_directions"]["1.8B"]), set(e["translation_directions"]["7B"])
        for dr in sorted(d18 | d7):
            in18 = dr in d18
            if (tri and in18 and dr in d7) or (not tri and in18):
                pool_members[DS_POOL[e["source_dataset"]]].add((cid, dr))
            if tri and in18:
                pool_members["train_1p8b_trilingual"].add((cid, dr))
            if dr in d7:
                pool_members["train_7b_trilingual"].add((cid, dr))
            if e["mobile_1p8b_eligible"] and dr in BI_DIRS and in18 and tok.get(cid, {}).get("1.8B", {}).get(dr, 10 ** 9) <= MOBILE_SOFT_LIMIT:
                pool_members["train_1p8b_mobile"].add((cid, dr))
            if dr in BI_DIRS and in18:
                pool_members["train_zhmy_1p8b"].add((cid, dr))
            if dr in BI_DIRS and dr in d7:
                pool_members["train_zhmy_7b"].add((cid, dr))
        if e["historical_exposure"] != "NEW":
            for dr in set(d18) | d7:
                pool_members["train_retention"].add((cid, dr))

    def emit(cid, dr):
        s, t = dr.split("-")
        return {"id": f"{cid}#{dr}", "family": admitted[cid]["semantic_family_id"], "direction": dr, "source": new_texts[cid][s],
                "reference": new_texts[cid][t], "split": "fit", "training_admitted": True, "pool": None, "source_dataset": admitted[cid]["source_dataset"],
                "source_version": admitted[cid]["source_version"], "historical_exposure": admitted[cid]["historical_exposure"],
                "quality_status": quality[cid], "admission_id": LABEL}

    review_rows = [json.loads(l) for l in open(a.review, encoding="utf-8") if l.strip()]
    rv = Counter((r["verdict"], r.get("stratum", "")) for r in review_rows)
    rv_d03 = Counter(r["verdict"] for r in review_rows if r.get("stage") == "D03")
    pools_meta = {}
    for pool in sorted(pool_members):
        rows = [emit(c, d) for c, d in sorted(pool_members[pool])]
        for x in rows:
            x["pool"] = pool
        pdir = O / "pools" / pool
        pdir.mkdir()
        body = body_of(rows)
        (pdir / "fit.jsonl").write_bytes(body)
        loader_pool = pool in LOADER_POOLS
        review_md = (
            f"# {pool} — local admission review ({LABEL})\n\nParent: {PARENT} (frozen, unmodified). Decisions applied on top of it are listed in "
            f"admission_delta.jsonl.gz and repair_ledger.jsonl.\n\n"
            f"- integrity: V1 L01 byte/parse/schema checks; hard_v2 source chain byte-verified on LAN200 (see source_provenance_report.json)\n"
            f"- semantic review: deterministic rules on all rows; planned stratified sample of {len([r for r in review_rows if r.get('stage') == 'D04'])} rows "
            f"read with per-row records ({rv.get(('OK', 'clean'), 0) + rv.get(('OK', 'lead'), 0)} OK, {rv.get(('MINOR', 'clean'), 0) + rv.get(('MINOR', 'lead'), 0)} minor, "
            f"{rv.get(('SEVERE', 'clean'), 0) + rv.get(('SEVERE', 'lead'), 0)} severe); template clusters of the severe findings repaired ({len([r for r in review_rows if r.get('stage') == 'D04-CLUSTER'])} rows); V1 pending queue {len([r for r in review_rows if r.get('stage') == 'D03'])} rows adjudicated\n"
            f"- near-duplicate cliques and family-level Train/Dev/Test isolation inherited from V1; no isolation lifted\n"
            f"- historical exposure inherited from V1 (fit pools of 59 COMPLETE receipts)\n"
            f"- tokenizer: real Hy-MT3 tokenizers; directions over {HARD_LIMIT} tokens dropped"
            + (f"; mobile soft limit {MOBILE_SOFT_LIMIT}" if pool == "train_1p8b_mobile" else "") + "\n"
            + ("- directions restricted to zh-my / my-zh: the only directions the current 1.8B (plan.py DIRS) and 7B (prepare.py schedule) trainers accept\n"
               if loader_pool else "- contains en-* directions: the current trainers do not accept them; a trainer change is required before use\n")
            + f"\nReviewer: {REVIEWER}. Rows: {len(rows)}; unique records: {len({x['id'].split('#')[0] for x in rows})}.\n")
        (pdir / "review.md").write_text(review_md, encoding="utf-8", newline="\n")
        pdirs = {x["direction"] for x in rows}
        adm = {"schema": "mt-corpus-local-admission-v1.1", "pool": pool, "admission_id": LABEL, "parent_admission_id": PARENT,
               "fit_file": "fit.jsonl", "sha256": sha(body), "sha256_of": "bytes of fit.jsonl (trainer digest)",
               "review_sha256": sha((pdir / "review.md").read_bytes()), "fit_rows": len(rows),
               "unique_records": len({x["id"].split("#")[0] for x in rows}),
               "directions": dict(sorted(Counter(x["direction"] for x in rows).items())),
               "by_dataset": dict(sorted(Counter(x["source_dataset"] for x in rows).items())),
               **{k: True for k in FLAGS}, "release_ready": False,
               "trainer_directions_supported": pdirs <= set(BI_DIRS),
               "external_review_basis": "Gemini audit + upstream review ledger + local model-assisted verification; no native-speaker human review",
               "tokenizer_limit": {"hard": HARD_LIMIT, **({"mobile_soft": MOBILE_SOFT_LIMIT} if pool == "train_1p8b_mobile" else {})}}
        write_json(pdir / "admission.json", adm)
        pools_meta[pool] = {"rows": len(rows), "unique_records": adm["unique_records"], "directions": adm["directions"], "by_dataset": adm["by_dataset"],
                            "file": f"pools/{pool}/fit.jsonl", "fit_sha256": adm["sha256"], "review_sha256": adm["review_sha256"],
                            "trainer_directions_supported": pdirs <= set(BI_DIRS)}

    # ---------------------------------------------------------------- registries, ledger, review
    for name, rows in (("repair_ledger.jsonl", v1_ledger_out + new_ledger), ("quality_review_delta.jsonl", review_rows)):
        (O / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8", newline="\n")
    shutil.copy(a.provenance, O / "source_provenance_report.json")
    bi = [e for e in matrix if e["training_admitted"] and e["structure"] == "bilingual_zh_my"]
    up = [{"sample_id": e["sample_id"], "semantic_family_id": e["semantic_family_id"], "source_dataset": e["source_dataset"],
           "source_version": e["source_version"], "zh_sha256": sha256_text(new_texts[e["sample_id"]]["zh"]),
           "my_sha256": sha256_text(new_texts[e["sample_id"]]["my"]), "original_language": e["original_language"],
           "admission_status": "ADMITTED", "admission_id": LABEL,
           "eligible_for_upgrade": True,
           "upgrade_rule": "an en candidate is mergeable only if this record is still ADMITTED at merge time and the candidate's zh_sha256/my_sha256 "
                           "equal the values above; otherwise the candidate is STALE",
           "text_differs_from_parent_delivery": e["sample_id"] in v1_text_changed or e["sample_id"] in {x["sample_id"] for x in new_ledger}}
          for e in sorted(bi, key=lambda x: x["sample_id"])]
    (O / "bilingual_upgrade_contract.jsonl.gz").write_bytes(gzip.compress(body_of(up), compresslevel=6, mtime=0))
    pending = [e for e in matrix if e["admission_status"] == "PENDING_VERIFICATION"]
    (O / "quarantine.jsonl.gz").write_bytes(gzip.compress(body_of([
        {k: e[k] for k in ("sample_id", "semantic_family_id", "source_dataset", "admission_status", "blockers", "isolation_status", "quality_status")}
        for e in matrix if e["admission_status"] in ("QUARANTINED", "PENDING_VERIFICATION")]), compresslevel=6, mtime=0))

    # ---------------------------------------------------------------- counts (one derivation for every report)
    def cnt(pred):
        return sum(1 for e in matrix if pred(e))
    iso_q = [e for e in matrix if e["admission_status"] == "QUARANTINED"]
    counts = {
        "total_records": len(matrix), "records_with_text": cnt(lambda e: e["isolation_status"] != "QUARANTINED_UPSTREAM"),
        "upstream_quarantined_no_text": cnt(lambda e: e["isolation_status"] == "QUARANTINED_UPSTREAM"),
        "admission_status": dict(sorted(Counter(e["admission_status"] for e in matrix).items())),
        "admitted_unique_records": len(admitted),
        "trilingual": cnt(lambda e: e["training_admitted"] and e["structure"] == "trilingual"),
        "bilingual_zh_my": cnt(lambda e: e["training_admitted"] and e["structure"] == "bilingual_zh_my"),
        "eligible_1p8b": cnt(lambda e: e["training_admitted"] and e["translation_directions"]["1.8B"]),
        "eligible_7b": cnt(lambda e: e["training_admitted"] and e["translation_directions"]["7B"]),
        "mobile_1p8b": cnt(lambda e: e["mobile_1p8b_eligible"]),
        "isolation": {"dev_test_overlap_records": cnt(lambda e: e["isolation_status"] == "DEV_TEST_OVERLAP"),
                      "dev_test_overlap_families": len({e["semantic_family_id"] for e in matrix if e["isolation_status"] == "DEV_TEST_OVERLAP"}),
                      "upstream_quarantined_not_a_leak": cnt(lambda e: e["isolation_status"] == "QUARANTINED_UPSTREAM"),
                      "quarantined_total": len(iso_q)},
        "dedup": {"raw_duplicate_hits_with_text": cnt(lambda e: e["dedup_status"] == "DUPLICATE_EXCLUDED"),
                  "duplicate_hits_that_are_also_dev_test_overlap": cnt(lambda e: e["dedup_status"] == "DUPLICATE_EXCLUDED" and e["isolation_status"] == "DEV_TEST_OVERLAP"),
                  "final_duplicate_excluded": cnt(lambda e: e["admission_status"] == "DUPLICATE_EXCLUDED"),
                  "parent_reported_992": "980 text rows flagged duplicate + 12 upstream-quarantined rows (no text, never dedup-checked)"},
        "historical_exposure_all": dict(sorted(Counter(e["historical_exposure"] for e in matrix).items())),
        "historical_exposure_admitted": dict(sorted(Counter(e["historical_exposure"] for e in admitted.values()).items())),
        "pending_verification": len(pending),
        "quality_status": dict(sorted(Counter(e["quality_status"] for e in matrix).items())),
        "delta_v1_to_v1_1": dict(sorted(Counter(x["change"] for x in delta).items())),
        "repaired_in_v1_1": len(new_ledger), "repaired_in_v1_text_changed": len(v1_text_changed),
        "review": {"planned_sample": sum(1 for r in review_rows if r.get("stage") == "D04"),
                   "sample_verdicts": {k: sum(1 for r in review_rows if r.get("stage") == "D04" and r["verdict"] == k) for k in ("OK", "MINOR", "SEVERE")},
                   "sample_by_stratum": {f"{k}:{st}": sum(1 for r in review_rows if r.get("stage") == "D04" and r["verdict"] == k and r.get("stratum") == st)
                                         for k in ("OK", "MINOR", "SEVERE") for st in ("clean", "lead")},
                   "v1_pending_adjudicated": {k: sum(1 for r in review_rows if r.get("stage") == "D03" and r["verdict"] == k) for k in ("OK", "MINOR", "SEVERE")},
                   "cluster_extension_rows_repaired": sum(1 for r in review_rows if r.get("stage") == "D04-CLUSTER"),
                   "reviewer": REVIEWER},
        "real_loader_rule": {"rows_removed_from_1p8b_whitelist": lx_rows, "records_touched": sum(1 for s in lx_rec if s in admitted),
                             "rule": "R40/R41/R42 plan.extra: 0 < response_tokens < 512 and prompt+response < 1024 (zh-my / my-zh)"},
        "valid_bilingual_upgrade_records": len(up),
        "bilingual_upgrade_records_with_text_repaired": sum(1 for u in up if u["text_differs_from_parent_delivery"]),
    }
    approval = {"decision": "APPROVED", "admission_id": LABEL, "parent_release": PARENT,
                "parent_snapshot_sha256": v1_approval["snapshot_sha256"], "snapshot_sha256": snap_sha,
                "snapshot_file": "admitted_snapshot.jsonl.gz (sha256 of the decompressed JSONL)",
                "issuer": "controlled local admission (LAN workstation agent) under owner task authorization; Gemini did not issue this",
                "scope": "per-dataset, per-language-structure, per-direction and per-model admission; NOT a release authorization",
                "format_note": v1_approval.get("format_note", ""),
                "pair_count": sum(len(v) for e in admitted.values() for v in e["translation_directions"].values()),
                "record_count": len(admitted), "counts": {k: counts[k] for k in ("admitted_unique_records", "trilingual", "bilingual_zh_my", "eligible_1p8b", "eligible_7b", "mobile_1p8b")},
                "pools": pools_meta, "release_ready": False, "training_started": False, "v100_queue_modified": False,
                "limitations": ["All semantic review is model-assisted; no native Burmese human review was performed.",
                                f"{len(pending)} records remain PENDING_VERIFICATION and are not admitted.",
                                "Current trainers accept zh-my / my-zh only; six-direction pools need a trainer change before use.",
                                "Trilingual upgrade of bilingual records is not issued here; it waits for the Gemini merge verification."]}
    (O / "approval.json").write_text(json.dumps(approval | {"pairs": [[s, d.split("-")[0], d.split("-")[1]] for s in sorted(admitted)
                                                                      for v in admitted[s]["translation_directions"].values() for d in v]}, ensure_ascii=False), encoding="utf-8")
    write_json(O / "approval_summary.json", approval)
    write_json(O / "manifest.json", {"label": LABEL, "parent_release": PARENT, "admission_id": LABEL, "schema": "mt-corpus-local-admission-manifest-v1.1",
                                     "parent_manifest_sha256": sha((V1 / "manifest.json").read_bytes()),
                                     "inputs": {"v1_delivery": PARENT, "decisions": len(decisions), "retokenized_records": len(changed)},
                                     "tokenizer_recheck": tok_report, "counts": counts, "pools": pools_meta,
                                     "governance": {"training_started": False, "v100_queue_modified": False, "release_ready": False, "external_accepted": True}})
    write_json(O / "counts_reconciliation.json", {"source_of_truth": "admission_matrix.jsonl.gz (re-derived by build_v11.py)", "counts": counts,
                                                    "v1_reported": {"total_candidates": v1_manifest["counts"]["total_candidates"], "near_duplicates_excluded": v1_manifest["counts"]["near_duplicates_excluded"],
                                                                    "dev_test_overlap_records_excluded": v1_manifest["counts"]["dev_test_overlap_records_excluded"],
                                                                    "historical_exposure_all": v1_manifest["counts"]["historical_exposure_all"], "reviewed": 83, "minor_issues": 4}})
    with open(O / "dataset_inventory.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_dataset", "records", "admitted", "trilingual", "bilingual", "duplicate_excluded", "dev_test_overlap", "upstream_quarantined",
                    "pending", "near_seen", "unknown", "not_evaluated_no_text", "repaired_v1_1", "newly_admitted", "rows_zhmy_1p8b", "rows_zhmy_7b"])
        for ds in sorted({e["source_dataset"] for e in matrix}):
            E = [e for e in matrix if e["source_dataset"] == ds]
            P = lambda pred: sum(1 for e in E if pred(e))  # noqa: E731
            w.writerow([ds, len(E), P(lambda e: e["training_admitted"]), P(lambda e: e["training_admitted"] and e["structure"] == "trilingual"),
                        P(lambda e: e["training_admitted"] and e["structure"] == "bilingual_zh_my"), P(lambda e: e["admission_status"] == "DUPLICATE_EXCLUDED"),
                        P(lambda e: e["isolation_status"] == "DEV_TEST_OVERLAP"), P(lambda e: e["isolation_status"] == "QUARANTINED_UPSTREAM"),
                        P(lambda e: e["admission_status"] == "PENDING_VERIFICATION"), P(lambda e: e["historical_exposure"] == "NEAR_SEEN"),
                        P(lambda e: e["historical_exposure"] == "UNKNOWN"), P(lambda e: e["historical_exposure"] == "NOT_EVALUATED_UPSTREAM_QUARANTINED"),
                        sum(1 for x in new_ledger if x["source_dataset"] == ds), sum(1 for x in delta if x["source_dataset"] == ds and x["change"] == "NEWLY_ADMITTED"),
                        pools_meta.get("train_zhmy_1p8b", {}).get("by_dataset", {}).get(ds, 0), pools_meta.get("train_zhmy_7b", {}).get("by_dataset", {}).get(ds, 0)])
    if a.loader:
        shutil.copy(a.loader, O / "actual_loader_validation.json")
    c = counts
    (O / "README.md").write_text(f"""# {LABEL}

对冻结的 `{PARENT}` 做限定增量整改后的正式准入资产。V1 原交付未改动；未启动 GPU 训练；V100 训练队列、配置未触碰。

## 结论

- 正式准入 **{c['admitted_unique_records']:,} 条**（三语 {c['trilingual']:,}，中缅双语 {c['bilingual_zh_my']:,}）；相对 V1：{c['delta_v1_to_v1_1']}。
- 本轮修复 {c['repaired_in_v1_1']} 条；仍有 {c['pending_verification']} 条待复核、未准入。
- 全部语义审读是模型辅助，**不是缅语母语人工审核**。

## 统计口径（均由 admission_matrix 重新计算，见 counts_reconciliation.json）

| 口径 | 数值 | 说明 |
|---|---|---|
| 记录总数 | {c['total_records']:,} | 有正文 {c['records_with_text']:,} + 上游隔离无正文 {c['upstream_quarantined_no_text']} |
| 近重复 | 原始命中 {c['dedup']['raw_duplicate_hits_with_text']}，最终排除 {c['dedup']['final_duplicate_excluded']} | 其中 1 条同时命中 Dev/Test 重叠，归入隔离；V1 报的 992 = 980 + 12 条无正文记录 |
| 隔离 | {c['isolation']['quarantined_total']} | Dev/Test 重叠 {c['isolation']['dev_test_overlap_records']} 条 / {c['isolation']['dev_test_overlap_families']} 族；上游隔离 {c['isolation']['upstream_quarantined_not_a_leak']} 条，不计入评测泄漏 |
| 历史暴露 | {c['historical_exposure_all']} | 上游隔离记录无正文，从未扫描，不再计入 NEW |

## 训练接入

- `pools/train_zhmy_1p8b`、`pools/train_zhmy_7b`：只含 zh-my / my-zh，是当前真实训练器接受的全部方向。
- 其余池沿用 V1 划分，六方向池里的 en-* 方向当前训练器不接受，使用前需要改训练器。
- 每个池目录含 `fit.jsonl`、`admission.json`（六个标志 + fit 哈希 + `review_sha256`）、`review.md`，即 `plan.admitted()` 读取的布局。
- 真实加载器 dry-run 结果见 `actual_loader_validation.json`。

## 目录

| 文件 | 内容 |
|---|---|
| `approval.json` / `approval_summary.json` | 本轮准入决定、快照哈希、逐方向白名单 |
| `admission_matrix.jsonl.gz` | {c['total_records']:,} 条逐记录判定 |
| `admission_delta.jsonl.gz` | V1 → V1.1 变更账本（UNCHANGED / REPAIRED / NEWLY_ADMITTED / ADMISSION_REVOKED / QUARANTINED / PENDING） |
| `admitted_snapshot.jsonl.gz` | 准入记录正文与哈希 |
| `bilingual_upgrade_contract.jsonl.gz` | {c['valid_bilingual_upgrade_records']:,} 条双语记录的三语合并契约 |
| `repair_ledger.jsonl` | V1 台账（继承）+ 本轮修复 |
| `quality_review_delta.jsonl` | 逐条审读记录 |
| `source_provenance_report.json` | hard_v2 来源链字节核验 |
| `actual_loader_validation.json` | 真实训练加载器 dry-run 与负向测试 |
| `counts_reconciliation.json` / `dataset_inventory.csv` | 口径对账与盘点 |
""", encoding="utf-8")
    print(json.dumps({k: c[k] for k in ("admission_status", "delta_v1_to_v1_1", "repaired_in_v1_1", "pending_verification", "trilingual", "bilingual_zh_my", "review")}, ensure_ascii=False))
    print({p: (m["rows"], m["unique_records"]) for p, m in pools_meta.items()})


if __name__ == "__main__":
    main()
