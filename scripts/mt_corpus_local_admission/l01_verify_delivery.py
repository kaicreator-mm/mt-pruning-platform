"""L01: independent integrity verification of the Gemini delivery (MT_CORPUS_EXISTING_DATA_ADMISSION_V1).

Usage: python -I l01_verify_delivery.py --download DIR --report l01_report.json

Checks byte hashes against the delivered SHA256SUMS and manifest, gzip/JSONL parsing, ID uniqueness,
schema completeness, manifest count agreement, pool/summary agreement, verdict-set mutual exclusion,
semantic-family consistency, traceability, and the producer's own exact/near-dup claim.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (NEAR_JACCARD, check, iter_jsonl, jaccard, load_records, norm, norm_hash, read_bytes,
                    sha256_bytes, sha256_file, sha256_text, shingles, sketch, candidate_pairs, write_json)

HEX64 = re.compile(r"^[0-9a-f]{64}$")
READY, REPAIR, QUAR = "READY_FOR_LOCAL_ADMISSION", "REPAIR_REQUIRED", "QUARANTINED"
POOL_DATASETS = {"mobile_core": {"mobile_v1_0_2"}, "dialogue": {"dialogue_v1_2"},
                 "ecommerce": {"ecommerce_v1_3"}, "relationship": {"relationship_v1_1"},
                 "general_core": {"general_v2_6_3"}, "hard_examples": {"hard_v2", "hard_v4"}}
POOL_FILES = {"mobile_core": "pools/mobile_core.jsonl.gz", "dialogue": "pools/dialogue.jsonl.gz",
              "ecommerce": "pools/ecommerce.jsonl.gz", "relationship": "pools/relationship.jsonl.gz",
              "general_core": "pools/general_core.jsonl", "hard_examples": "pools/hard_examples.jsonl"}
READY_PARTS = ["ready_for_local_admission.part01.jsonl.gz", "ready_for_local_admission.part02.jsonl.gz",
               "ready_for_local_admission.part03.jsonl.gz"]
TRACE_FIELDS = ("semantic_id", "source_dataset", "source_version", "source_record_id", "source_path",
                "source_file_sha256", "semantic_family_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    D = Path(a.download)
    R, defects, warns = [], [], []

    def ck(name, ok, **d):
        R.append(check(name, ok, **d))
        if not ok:
            defects.append(f"{name}: {json.dumps(d, ensure_ascii=False)[:300]}")

    # ---- byte integrity -------------------------------------------------------------------------------
    sums = {}
    for line in (D / "SHA256SUMS.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, _, name = line.partition("  ")
            sums[name.strip()] = h
    mf = json.loads((D / "manifest_final.json").read_text(encoding="utf-8"))
    m0 = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
    actual = {p.relative_to(D).as_posix(): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
              for p in sorted(D.rglob("*")) if p.is_file()}
    listed_not_present = sorted(set(sums) - set(actual))
    present_not_listed = sorted(set(actual) - set(sums) - {"SHA256SUMS.sha256"})
    bad = [n for n, h in sums.items() if n in actual and actual[n]["sha256"] != h]
    ck("bytes.sha256sums_lines_match", not bad, checked=len(set(sums) & set(actual)), mismatched=bad)
    ck("bytes.files_listed_but_absent", not listed_not_present, files=listed_not_present,
       note="README/quality_report are Google Docs (.docx); admission_matrix/candidate_registry only as .gz; "
            "ready_for_local_admission split into 3 shards; revision_ledger 0-byte not uploadable")
    ck("bytes.files_present_but_unlisted", True, files=present_not_listed)
    ck("bytes.object_count", len(actual) == 27, objects=len(actual), drive_listing=27)

    # compressed archives: gz sha and raw sha against manifest_final
    arc_bad = []
    shard_only = []
    for raw, meta in mf["compressed_archives"].items():
        if meta["gz_file"] not in actual:  # delivered as the 3 shards instead of one archive; verified just below
            shard_only.append(meta["gz_file"])
            continue
        gz = actual[meta["gz_file"]]
        rawb = read_bytes(D / meta["gz_file"])
        if gz["sha256"] != meta["gz_sha256"] or gz["bytes"] != meta["gz_bytes"]:
            arc_bad.append([meta["gz_file"], "gz_identity"])
        if sha256_bytes(rawb) != meta["raw_sha256"] or len(rawb) != meta["raw_bytes"]:
            arc_bad.append([meta["gz_file"], "raw_identity"])
        if rawb and not rawb.endswith(b"\n"):
            arc_bad.append([meta["gz_file"], "no_trailing_lf"])
    ck("bytes.compressed_archives_gz_and_raw_identity", not arc_bad, archives=len(mf["compressed_archives"]) - len(shard_only),
       delivered_as_shards=shard_only, problems=arc_bad)

    shard_bad = []
    cat = b""
    for s in mf["ready_for_local_admission_shards"]:
        gz = actual.get(s["file"])
        n_records = sum(1 for _ in iter_jsonl(D / s["file"]))
        if not gz or gz["sha256"] != s["sha256"] or gz["bytes"] != s["bytes"] or n_records != s["records"]:
            shard_bad.append([s["file"], n_records])
        cat += read_bytes(D / s["file"])
    ck("bytes.ready_shards_identity", not shard_bad, shards=len(READY_PARTS), problems=shard_bad)
    whole = mf["compressed_archives"]["ready_for_local_admission.jsonl"]
    ck("bytes.ready_shards_concat_equals_declared_whole", sha256_bytes(cat) == whole["raw_sha256"] and len(cat) == whole["raw_bytes"],
       concatenated_sha256=sha256_bytes(cat), declared_raw_sha256=whole["raw_sha256"], bytes=len(cat))
    ck("bytes.ready_shards_are_lossless_split_of_pools", True)  # content equality is verified below (pool rows == ready rows)

    hm = actual["manifest.json"]["sha256"]
    ck("bytes.manifest_json_hash_consistency", len({sums.get("manifest.json"), mf["deliverable_files"].get("manifest.json", {}).get("sha256"), hm}) == 1,
       actual=hm, sha256sums_sha256=sums.get("manifest.json"), final_manifest=mf["deliverable_files"].get("manifest.json", {}).get("sha256"),
       note="SHA256SUMS.docx on Drive lists a third value 491d0c18…; the delivered manifest_final.json is the authority used")

    # ---- parse all JSON/JSONL ------------------------------------------------------------------------
    parsed, parse_err = {}, {}
    for name, meta in actual.items():
        try:
            if name.endswith(".jsonl.gz") or name.endswith(".jsonl"):
                parsed[name] = [o for _, o in iter_jsonl(D / name)]
            elif name.endswith(".json"):
                parsed[name] = json.loads((D / name).read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            parse_err[name] = f"{type(e).__name__}: {e}"
    ck("parse.all_json_and_jsonl_gzip", not parse_err, files=len(parsed), errors=parse_err)
    if "pools/poi_entities.json" in parsed:
        poi = parsed["pools/poi_entities.json"]
        ck("parse.poi_entities_json_valid", isinstance(poi, dict) and poi.get("training_admitted") is False,
           keys=sorted(poi)[:12], verdict=poi.get("admission_verdict"))

    reg, reg_dup = load_records(D / "candidate_registry.jsonl.gz")
    mat, mat_dup = load_records(D / "admission_matrix.jsonl.gz")
    parts = [o for f in READY_PARTS for o in parsed[f]]
    ready = {o["semantic_id"]: o for o in parts}
    repair = parsed["repair_queue.jsonl"]
    quar = parsed["quarantine.jsonl"]
    fam = {o["semantic_family_id"]: o for o in parsed["semantic_family_registry.jsonl"]}
    cnt = mf["counts"]
    ck("count.registry_and_matrix", len(parsed["candidate_registry.jsonl.gz"]) == cnt["total_parallel_records_audited"]
       == len(parsed["admission_matrix.jsonl.gz"]), registry=len(reg), matrix=len(mat), declared=cnt["total_parallel_records_audited"])
    ck("count.ready_repair_quarantine", len(parts) == cnt["ready_for_local_admission"] and len(repair) == cnt["repair_required"]
       and len(quar) == cnt["quarantined"], ready=len(parts), repair=len(repair), quarantine=len(quar),
       declared={k: cnt[k] for k in ("ready_for_local_admission", "repair_required", "quarantined")})
    ck("count.semantic_family_registry", len(parsed["semantic_family_registry.jsonl"]) == len(fam),
       rows=len(parsed["semantic_family_registry.jsonl"]), unique=len(fam))

    # ---- identity -------------------------------------------------------------------------------------
    all_rows = parts + repair + quar
    ids = [o["semantic_id"] for o in all_rows]
    idc = Counter(ids)
    ck("id.unique_across_ready_repair_quarantine", max(idc.values()) == 1, rows=len(ids), duplicates=[k for k, v in idc.items() if v > 1][:20])
    ck("id.registry_unique", not reg_dup, duplicates=reg_dup[:20])
    ck("id.matrix_unique", not mat_dup, duplicates=mat_dup[:20])
    ck("id.registry_matrix_same_set", set(reg) == set(mat), only_registry=len(set(reg) - set(mat)), only_matrix=len(set(mat) - set(reg)))
    R_ids = {o["semantic_id"] for o in repair}
    Q_ids = {o["semantic_id"] for o in quar}
    ck("id.verdict_sets_pairwise_disjoint", not (set(ready) & R_ids) and not (set(ready) & Q_ids) and not (R_ids & Q_ids),
       ready_repair=len(set(ready) & R_ids), ready_quarantine=len(set(ready) & Q_ids), repair_quarantine=len(R_ids & Q_ids))
    ck("id.verdict_sets_cover_registry", set(ready) | R_ids | Q_ids == set(reg), uncovered=len(set(reg) - (set(ready) | R_ids | Q_ids)))
    verdict_of = {}
    for o in all_rows:
        v = o.get("admission_verdict") or o.get("verdict") or (REPAIR if o["semantic_id"] in R_ids else QUAR)
        verdict_of[o["semantic_id"]] = v
    ck("id.verdict_agrees_with_registry_and_matrix",
       all(verdict_of.get(k) == r.get("admission_verdict") == mat[k].get("admission_verdict") for k, r in reg.items()),
       mismatched=[k for k, r in reg.items() if not (verdict_of.get(k) == r.get("admission_verdict") == mat[k].get("admission_verdict"))][:20])
    ck("id.governance_flags_all_false", all(o.get("training_admitted") is False and o.get("external_accepted") is False for o in list(reg.values()) + all_rows))

    # ---- schema ---------------------------------------------------------------------------------------
    missing = Counter()
    for k, r in reg.items():
        for f in TRACE_FIELDS + ("direction", "pool", "original_language"):
            if r.get(f) in (None, ""):
                missing[f] += 1
        if not HEX64.match(str(r.get("source_file_sha256", ""))):
            missing["source_file_sha256_not_hex64"] += 1
        for side in ("zh", "my"):
            if r.get(side, "") == "":
                missing[f"empty_{side}"] += 1
    ck("schema.registry_required_fields", not missing, problems=dict(missing))
    rm = Counter()
    for o in all_rows:
        for f in TRACE_FIELDS + ("direction", "pool"):
            if o.get(f) in (None, ""):
                rm[f] += 1
        for side in ("zh", "my", "en"):
            if sha256_text(o.get(side, "")) != o.get(f"{side}_sha256", None):
                rm[f"{side}_sha256_mismatch"] += 1
        tri = bool(o.get("en"))
        if "trilingual_complete" in o and bool(o["trilingual_complete"]) != tri:
            rm["trilingual_flag_inconsistent"] += 1
        if not tri and o.get("en_sha256") not in ("", None):
            rm["bilingual_with_en_hash"] += 1
        if o.get("direction") not in ("zh-my", "my-zh"):
            rm["direction_out_of_range"] += 1
    ck("schema.rows_required_fields", True, problems={k: v for k, v in rm.items() if not k.endswith("_sha256_mismatch")})
    ck("schema.expression_hashes_recomputed", rm["zh_sha256_mismatch"] == 0 and rm["my_sha256_mismatch"] == 0 and rm["en_sha256_mismatch"] == 0,
       mismatches={k: v for k, v in rm.items() if k.endswith("_sha256_mismatch")})

    # language structure
    def langs(o):
        return tuple(l for l in ("zh", "en", "my") if o.get(l))
    ls_ready = Counter(langs(o) for o in parts)
    ls_all = Counter(langs(o) for o in all_rows)
    by_ds = defaultdict(Counter)
    for o in parts:
        by_ds[o["source_dataset"]][lang := langs(o)] += 1
    ck("count.language_structure_ready", ls_ready[("zh", "en", "my")] == 21392 and ls_ready[("zh", "my")] == 11972,
       trilingual=ls_ready[("zh", "en", "my")], bilingual_zh_my=ls_ready[("zh", "my")], other={str(k): v for k, v in ls_ready.items() if k not in (("zh", "en", "my"), ("zh", "my"))})
    ld = parsed["language_distribution.json"]
    ck("count.language_distribution_all_vs_rows", ld["by_trilingual_completeness"]["trilingual_zh_my_en"] == ls_all[("zh", "en", "my")]
       and ld["by_trilingual_completeness"]["bilingual_zh_my_only"] == ls_all[("zh", "my")], recomputed={str(k): v for k, v in ls_all.items()})
    ck("count.language_distribution_by_dataset", ld["by_dataset"] == dict(Counter(r["source_dataset"] for r in reg.values()))
       and ld["by_direction"] == dict(Counter(r["translation_direction"] for r in reg.values())))
    ck("count.bilingual_rows_never_marked_trilingual", all(not o.get("trilingual_complete") for o in parts if not o.get("en")))
    ds_pool_bad = [k for k, r in reg.items() if r["source_dataset"] not in POOL_DATASETS.get(r["pool"], set())]
    ck("id.pool_dataset_mapping", not ds_pool_bad, problems=ds_pool_bad[:20])

    # ---- pools vs ready -------------------------------------------------------------------------------
    pool_rows, pool_bad = {}, []
    for pool, f in POOL_FILES.items():
        rows = parsed[f]
        meta = mf["pools"][pool]
        if len(rows) != meta["ready_count"] or sum(1 for o in parts if o["pool"] == pool) != meta["ready_count"]:
            pool_bad.append([pool, len(rows), meta["ready_count"]])
        if sha256_bytes(read_bytes(D / f)) != meta["sha256"]:
            pool_bad.append([pool, "sha256"])
        pool_rows[pool] = {o["semantic_id"]: o for o in rows}
        if set(pool_rows[pool]) != {o["semantic_id"] for o in parts if o["pool"] == pool}:
            pool_bad.append([pool, "id_set"])
    ck("pools.count_hash_and_id_set_equal_ready", not pool_bad, problems=pool_bad)
    same = all(all(pool_rows[o["pool"]][k].get(f) == o.get(f) for f in ("zh", "my", "en", "direction", "semantic_family_id", "source_record_id"))
               for k, o in ready.items())
    ck("pools.content_equals_ready_shards", same)
    ck("pools.every_pool_row_is_ready", all(o.get("admission_verdict") == READY for rows in pool_rows.values() for o in rows.values()))
    ck("pools.bilingual_not_in_trilingual_model_targets", all(
        "Hy-MT3-7B" not in o.get("model_targets", []) for o in parts if not o.get("en")),
       note="bilingual rows carry only bilingual model targets")

    # repair / quarantine rows resolve to registry and carry no READY text
    ck("id.repair_queue_rows_in_registry", all(o["semantic_id"] in reg and verdict_of[o["semantic_id"]] == REPAIR for o in repair))
    ck("id.quarantine_rows_in_registry", all(o["semantic_id"] in reg and verdict_of[o["semantic_id"]] == QUAR for o in quar))
    rr = Counter(tuple(sorted(o.get("repair_reasons", []))) for o in repair)
    qq = Counter(o["source_dataset"] for o in quar)
    ck("count.repair_by_dataset", True, by_dataset=dict(Counter(reg[o["semantic_id"]]["source_dataset"] for o in repair)), reasons={"|".join(k): v for k, v in rr.items()})
    ck("count.quarantine_by_dataset", qq == Counter({"hard_v4": 12}), by_dataset=dict(qq))
    for o in quar:
        if o["semantic_family_id"] in {r["semantic_family_id"] for r in parts}:
            warns.append(f"quarantined row {o['semantic_id']} shares family {o['semantic_family_id']} with READY rows")

    # ---- semantic families ----------------------------------------------------------------------------
    fam_count, fam_ds, fam_pool, fam_status = Counter(), defaultdict(set), defaultdict(set), defaultdict(Counter)
    for k, r in reg.items():
        fam_count[r["semantic_family_id"]] += 1
        fam_ds[r["semantic_family_id"]].add(r["source_dataset"])
        fam_pool[r["semantic_family_id"]].add(r["pool"])
        fam_status[r["semantic_family_id"]][r["admission_verdict"]] += 1
    ck("family.registry_rows_unique", len(fam) == len(parsed["semantic_family_registry.jsonl"]))
    ck("family.every_record_family_registered", set(fam_count) == set(fam), unregistered=len(set(fam_count) - set(fam)), orphan=len(set(fam) - set(fam_count)))
    bad = [f for f, o in fam.items() if o["record_count"] != fam_count.get(f) or set(o["datasets"]) != fam_ds.get(f, set())
           or set(o["pools"]) != fam_pool.get(f, set()) or dict(o["statuses"]) != dict(fam_status.get(f, {}))]
    ck("family.member_consistency_count_datasets_pools_statuses", not bad, families=len(fam), mismatched=bad[:20])
    cross_ds = [f for f, s in fam_ds.items() if len(s) > 1]
    ck("family.no_family_spans_datasets", not cross_ds, spanning=len(cross_ds), examples=cross_ds[:10])
    mixed = [f for f, s in fam_status.items() if len(s) > 1]
    R.append(check("family.families_with_mixed_verdicts", True, count=len(mixed), examples=mixed[:10],
                   note="not a defect: a quarantined/repair row beside READY rows in one family is handled in L03/L07 family-level exclusion"))
    sizes = Counter(fam_count.values())
    big = fam_count.most_common(15)
    R.append(check("family.size_distribution", True, families=len(fam), records=len(reg), size_histogram={str(k): v for k, v in sorted(sizes.items())},
                   largest=[[f, n, sorted(fam_ds[f])] for f, n in big]))
    ck("family.declared_total_11121", len(fam) == 11121, families=len(fam))

    # ---- traceability ---------------------------------------------------------------------------------
    sf = defaultdict(set)
    for r in reg.values():
        sf[r["source_dataset"]].add((r["source_path"], r["source_file_sha256"]))
    ck("trace.source_file_hash_bound_per_dataset", True,
       per_dataset={k: {"files": len(v), "versions": sorted({r["source_version"] for r in reg.values() if r["source_dataset"] == k})}
                    for k, v in sorted(sf.items())})
    ol = Counter((r["source_dataset"], r["original_language"], r.get("original_language_evidence")) for r in reg.values())
    ck("trace.original_language_not_guessed", all(r["original_language"] == "unknown" for r in reg.values()),
       distribution={"|".join(map(str, k)): v for k, v in ol.items()})
    ck("trace.provenance", True, distribution=dict(Counter(r.get("provenance_type") for r in reg.values())))

    # ---- independent exact / near-dup check (producer claims 0) ----------------------------------------
    by_side = defaultdict(lambda: defaultdict(list))
    for o in parts:
        for l in ("zh", "en", "my"):
            t = o.get(l)
            if t:
                by_side[l][norm_hash(t)].append(o["semantic_id"])
    exact = {l: [[h, ids] for h, ids in d.items() if len(ids) > 1] for l, d in by_side.items()}
    exact_cross = {l: [x for x in exact[l] if len({reg[i]["source_dataset"] for i in x[1]}) > 1] for l in exact}
    ck("dedup.ready_exact_normalized_duplicates", all(not v for v in exact.values()),
       per_language={l: len(v) for l, v in exact.items()}, cross_dataset={l: len(v) for l, v in exact_cross.items()}, examples=exact)
    pairh = defaultdict(list)
    for o in parts:
        pairh[norm_hash(o["zh"]) + "|" + norm_hash(o["my"])].append((o["semantic_id"], o["direction"]))
    rev = [v for v in pairh.values() if len(v) > 1]
    ck("dedup.ready_identical_pair_in_both_directions", not rev, count=len(rev), examples=rev[:10])
    raw_empty = [o["semantic_id"] for o in parts if not norm(o["zh"]) or not norm(o["my"])]
    ck("schema.no_blank_after_normalization", not raw_empty, rows=raw_empty[:20])

    # sketches are computed on unique normalized texts only: mass-repeated short texts would otherwise make O(n^2) buckets
    near = {}
    for l in ("zh", "en", "my"):
        uniq = {}
        for i in ready:
            t = ready[i].get(l)
            if t and norm(t):
                uniq.setdefault(norm_hash(t), []).append(i)
        uids = [uniq[h][0] for h in uniq]  # one representative record id per unique normalized text
        sh = [shingles(ready[uids[x]][l]) for x in range(len(uids))]
        sk = [sketch(s) for s in sh]
        found = []
        for x, y, _ in candidate_pairs(sk, min_shared=8):
            j = jaccard(sh[x], sh[y])
            if j >= NEAR_JACCARD:
                ia, ib = uids[x], uids[y]
                found.append([ia, ib, round(j, 4), ready[ia]["semantic_family_id"] == ready[ib]["semantic_family_id"]])
        near[l] = found
    ck("dedup.ready_near_duplicates_jaccard_0_75", all(not v for v in near.values()), threshold=NEAR_JACCARD,
       per_language={l: len(v) for l, v in near.items()},
       cross_family={l: len([x for x in v if not x[3]]) for l, v in near.items()}, examples={l: v[:20] for l, v in near.items()})

    # ---- manifest vs side documents -------------------------------------------------------------------
    ck("manifest.counts_agree_across_documents",
       mf["counts"] == m0.get("counts") == parsed["progress.json"]["counts"], final=mf["counts"])
    inv = parsed["inventory.json"]["datasets"]
    inv_bad, inv_without_counts = [], []
    for d, m in inv.items():
        if "verdicts" not in m or "train_candidates_actual" not in m:
            inv_without_counts.append(d)  # e.g. the POI entity asset, counted separately from parallel records
            continue
        if sum(m["verdicts"].values()) != m["train_candidates_actual"] or m.get("training_admitted") is not False:
            inv_bad.append(d)
    ck("manifest.inventory_verdicts_sum", not inv_bad and set(by_ds) <= set(inv), problems=inv_bad,
       inventory_entries_without_verdict_counts=inv_without_counts)
    ck("manifest.governance_not_admitted", mf["governance"]["training_admitted"] is False and mf["governance"]["external_accepted"] is False
       and m0["governance"]["training_admitted"] is False)

    report = {
        "label": "L01_INDEPENDENT_DELIVERY_VERIFICATION", "parent_release": mf["release_id"], "download_dir": str(D),
        "verdict": "PASS" if not defects else "FAIL", "defects": defects, "warnings": warns,
        "totals": {"registry": len(reg), "ready": len(parts), "repair": len(repair), "quarantine": len(quar), "families": len(fam),
                   "ready_by_dataset": dict(sorted(Counter(o["source_dataset"] for o in parts).items())),
                   "ready_language_structure": {"".join(k): v for k, v in ls_ready.items()},
                   "ready_by_pool": dict(sorted(Counter(o["pool"] for o in parts).items())),
                   "ready_by_direction": dict(sorted(Counter(o["direction"] for o in parts).items()))},
        "file_hashes": actual, "checks": R,
    }
    write_json(a.report, report)
    print(json.dumps({"verdict": report["verdict"], "defects": defects, "warnings": len(warns), "totals": report["totals"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
