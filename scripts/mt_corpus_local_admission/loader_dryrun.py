"""Dry-run of the REAL trainer loaders against V1.1 pools. CPU only (tokenizers only, no model, no GPU, no queue).

Run on LAN200 with `nice`, from a scratch copy of the live trainer code (plan.py / train.py / mt7b_common.py are
copied byte-for-byte and hash-checked against the live files; nothing under ~/.cache/mt-pruning is written).

  nice -n 15 python loader_dryrun.py --live ~/.cache/mt-pruning --pools /tmp/mtadm11/pools --out report.json

Checks per pool:
  1. plan.admitted(folder): six flags, sha256 of fit.jsonl, review_sha256, non-empty review.md  (the real contract)
  2. every row through the exact checks of plan.extra(): split, direction, id/family not in the R40 fit or dev panels,
     normalized source/reference disjoint from the dev panels, prompt/response token limits
  3. the genuine plan.extra() end-to-end on the zh-my pool (writes fit_tokens to scratch only)
  4. 7B: mt7b_common.encode + the prepare.py 1024 limit on the 7B pool
Negative tests prove that the real code rejects tampered inputs.
"""
import argparse, hashlib, json, os, shutil, sys, tempfile, traceback
from pathlib import Path


def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", required=True)
    ap.add_argument("--pools", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    live, pools = Path(a.live).expanduser(), Path(a.pools)
    out = {"gpu_used": False, "queue_touched": False, "models_loaded": False, "pools": {}, "negative_tests": [], "code": {}}
    scratch = Path(tempfile.mkdtemp(prefix="mtadm11-loader-"))
    try:
        # ---- byte-identical copies of the live trainer code (live dir is never imported from or written to)
        for rel in ("r42-queue-v1/plan.py", "r42-queue-v1/train.py", "r42-queue-v1/checkpoint.py",
                    "r39-r2-7b-qlora-formal-20261224/mt7b_common.py"):
            src = live / rel
            dst = scratch / Path(rel).name
            shutil.copy(src, dst)
            out["code"][rel] = {"live_sha256": fsha(src), "copy_sha256": fsha(dst)}
            assert out["code"][rel]["live_sha256"] == out["code"][rel]["copy_sha256"]
        sys.path.insert(0, str(scratch))
        shutil.copy(live / "r42-queue-v1/mobile-dev.jsonl", scratch / "mobile-dev.jsonl")  # plan.extra reads ROOT/mobile-dev.jsonl
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        import plan
        from mt7b_common import encode as encode7b, MODEL as M7
        from transformers import AutoTokenizer
        tok18 = AutoTokenizer.from_pretrained(str(plan.M), local_files_only=True)
        out["tokenizer_1p8b_sha256"] = fsha(plan.M / "tokenizer.json")
        out["tokenizer_1p8b_matches_r40_prepared"] = out["tokenizer_1p8b_sha256"] == plan.read(plan.PRE / "summary.json")["tokenizer_sha256"]
        tok7 = AutoTokenizer.from_pretrained(str(M7), local_files_only=True)
        out["tokenizer_7b_sha256"] = fsha(M7 / "tokenizer.json")
        out["trainer_directions_1p8b"] = list(plan.DIRS)
        out["trainer_row_rule_1p8b"] = "0 < len(response_ids) < 512 and len(prompt_ids)+len(response_ids) < 1024 and eos not in response_ids"
        out["trainer_row_rule_7b"] = "mt7b_common.encode chat-template prompt+response; len(prompt)+len(response) <= 1024"
        old = plan.lines(plan.PRE / "fit_tokens.jsonl")
        old_ids = {r["id"] for r in old}
        block, panel_fams = set(), set()
        for p in (plan.PRE / "panel.jsonl", live / "r42-queue-v1/mobile-dev.jsonl"):
            for r in plan.lines(p):
                panel_fams.add(r["semantic_family"])
                for k in ("source", "reference"):
                    block.add(plan.norm(r[k]))
        out["dev_reference"] = {"r40_fit_rows": len(old), "dev_panel_families": len(panel_fams), "dev_normalized_strings": len(block)}

        def check_rows(rows, tag):
            """Exactly the row checks of plan.extra(), non-fatal, so every rejection is counted."""
            seen, bad = set(), []
            for r in rows:
                d, i = r["direction"], r["id"]
                why = None
                if not (r["split"] == "fit" and d in plan.DIRS and i not in old_ids and r["family"] and r["family"] not in panel_fams
                        and r["training_admitted"] is True):
                    why = "contract_fields_or_id_or_family"
                else:
                    s, t = r["source"], r["reference"]
                    pair = (d, plan.norm(s), plan.norm(t))
                    if not (all(pair) and pair not in seen and not block.intersection(pair[1:])):
                        why = "empty_or_repeated_pair" if not all(pair) or pair in seen else "dev_overlap_normalized_text"
                    else:
                        seen.add(pair)
                        x = tok18.apply_chat_template([dict(role="user", content=plan.build_prompt(*d.split("-"), s)[0])], tokenize=True, add_generation_prompt=True)
                        if not isinstance(x, list):
                            x = x["input_ids"]
                        y = tok18.encode(t, add_special_tokens=False)
                        if not 0 < len(y) < 512:
                            why = "response_tokens_out_of_0_512"
                        elif len(x) + len(y) >= 1024:
                            why = "prompt_plus_response_ge_1024"
                        elif tok18.eos_token_id in y:
                            why = "eos_in_response"
                if why:
                    bad.append({"id": i, "direction": d, "reason": why})
            return {"rows": len(rows), "rejected": len(bad), "rejected_by_reason": dict(__import__("collections").Counter(b["reason"] for b in bad)),
                    "rejected_ids": [{"id": b["id"], "reason": b["reason"]} for b in bad], "check": tag}

        sys.path.insert(0, str(plan.SRC.parents[1]))
        from mtpruning.corpus import build_prompt
        plan.build_prompt = build_prompt
        for pdir in sorted(p for p in pools.iterdir() if p.is_dir()):
            name, res = pdir.name, {}
            try:
                rows = plan.admitted(pdir)  # the real contract check
                res["admitted_contract"] = "PASS"
                res["fit_rows"] = len(rows)
                dirs = sorted({r["direction"] for r in rows})
                res["directions_in_pool"] = dirs
                if set(dirs) <= set(plan.DIRS):
                    res["rows_1p8b"] = check_rows(rows, "plan.extra row checks")
                    # the genuine function, end to end, on a scratch copy (it needs an empty output dir)
                    if name == "train_zhmy_1p8b":
                        prep = scratch / "prepared"
                        before = len(old)
                        new = plan.extra(pdir, prep, old)
                        res["genuine_plan_extra"] = {"status": "PASS", "new_rows": len(new), "fit_tokens_rows": before + len(new),
                                                     "scratch_fit_tokens_sha256": fsha(prep / "fit_tokens.jsonl")}
                else:
                    res["rows_1p8b"] = {"rejected": len(rows), "reason": "directions outside plan.DIRS: " + ",".join(sorted(set(dirs) - set(plan.DIRS)))}
                if "7b" in name:
                    bad, n = [], 0
                    for r in rows:
                        try:
                            p_, t_ = encode7b(tok7, r["source"], r["reference"], r["direction"])
                            n += 1
                            if len(p_) + len(t_) > 1024:
                                bad.append({"id": r["id"], "direction": r["direction"], "reason": "over_1024"})
                        except ValueError as e:
                            bad.append({"id": r["id"], "direction": r["direction"], "reason": "encode:" + str(e)})
                    res["rows_7b"] = {"rows": len(rows), "encoded": n, "rejected": len(bad), "rejected_ids": bad[:200]}
            except Exception as e:  # the real loader's own refusal
                res["admitted_contract"] = "FAIL"
                res["error"] = type(e).__name__ + ": " + str(e)[:300]
            out["pools"][name] = res

        # ---- negative tests on scratch copies of the zh-my pool: each must be refused by the real code
        base = pools / "train_zhmy_1p8b"
        def tamper(mutate, label, use_extra=False):
            d = scratch / ("neg-" + label)
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(base, d)
            # negative tests run on the first 200 rows with a refreshed fit hash, so each case isolates one defect
            write_rows(d, rows_of(d)[:200], refresh=True)
            mutate(d)
            try:
                if use_extra:
                    plan.extra(d, scratch / ("negprep-" + label), old)
                else:
                    plan.admitted(d)
                out["negative_tests"].append({"test": label, "rejected": False})
            except (ValueError, KeyError) as e:  # the real loader's own refusal (check() raises ValueError; a missing key raises KeyError)
                out["negative_tests"].append({"test": label, "rejected": True, "error": type(e).__name__ + ": " + str(e)[:160]})
            except Exception as e:  # harness problem, not a refusal
                out["negative_tests"].append({"test": label, "rejected": False, "error": "HARNESS:" + type(e).__name__ + ": " + str(e)[:160]})
        def edit_adm(d, **kw):
            adm = plan.read(d / "admission.json"); adm.update(kw); plan.save(d / "admission.json", adm)
        def rows_of(d):
            return plan.lines(d / "fit.jsonl")
        def write_rows(d, rows, refresh=False):
            b = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            (d / "fit.jsonl").write_bytes(b)
            if refresh:
                adm = plan.read(d / "admission.json"); adm["sha256"] = plan.digest(d / "fit.jsonl"); plan.save(d / "admission.json", adm)
        V1 = json.loads((pools / "loader_exclusions.json").read_text()) if (pools / "loader_exclusions.json").exists() else {}
        pfam = sorted(panel_fams)[0]
        dev_src = plan.lines(plan.PRE / "panel.jsonl")[0]["source"]
        def first(d):
            r = rows_of(d); r[0] = dict(r[0]); return r
        tamper(lambda d: (d / "fit.jsonl").write_bytes((d / "fit.jsonl").read_bytes()[:-2] + b"x\n"), "wrong_fit_hash")
        tamper(lambda d: (d / "review.md").write_text("tampered review\n"), "wrong_review_hash")
        tamper(lambda d: edit_adm(d, dev_disjoint=False), "flag_false")
        def drop_key(d):
            adm = plan.read(d / "admission.json"); adm.pop("review_sha256"); plan.save(d / "admission.json", adm)
        tamper(drop_key, "missing_review_sha256_v1_defect")
        def unadm(d):
            r = first(d); r[0]["training_admitted"] = False; write_rows(d, r, True)
        tamper(unadm, "unadmitted_row", True)
        def illeg(d):
            r = first(d); r[0]["direction"] = "en-my"; write_rows(d, r, True)
        tamper(illeg, "illegal_direction_en-my", True)
        def fam(d):
            r = first(d); r[0]["family"] = pfam; write_rows(d, r, True)
        tamper(fam, "isolated_family_in_dev_panel", True)
        def devtext(d):
            r = first(d); r[0]["source"] = dev_src; write_rows(d, r, True)
        tamper(devtext, "dev_source_text", True)
        out["negative_tests_all_rejected"] = all(t["rejected"] for t in out["negative_tests"])
        out["scratch_dir"] = str(scratch)
    except Exception as e:
        out["fatal"] = traceback.format_exc()[-1500:]
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in out if k not in ("pools", "negative_tests")}, ensure_ascii=False)[:1500])
    for n, r in out["pools"].items():
        print(n, {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "rejected_ids"}) for k, v in r.items()})


if __name__ == "__main__":
    main()
