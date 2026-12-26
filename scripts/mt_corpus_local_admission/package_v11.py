"""Package step for the V1.1 delivery: loader reports, tools copy, SHA256SUMS.

Usage: python -I package_v11.py --out OUT_DIR --tools SCRIPT_DIR --loader-pass1 R1.json --loader-pass2 R2.json
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    for k in ("out", "tools", "loader_pass1", "loader_pass2"):
        ap.add_argument("--" + k.replace("_", "-"), required=True)
    a = ap.parse_args()
    O = Path(a.out)
    p1, p2 = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a.loader_pass1, a.loader_pass2))
    tri = {"1.8B": {"plan.admitted contract": {n: r["admitted_contract"] for n, r in p2["pools"].items()},
                    "train_zhmy_1p8b rows": p2["pools"]["train_zhmy_1p8b"].get("rows_1p8b", {}).get("rejected"),
                    "genuine plan.extra end-to-end": p2["pools"]["train_zhmy_1p8b"].get("genuine_plan_extra") or p2["pools"]["train_zhmy_1p8b"].get("error")},
           "7B": {"contract": "the 7B formal trainer (prepare.py) has no admission.json contract; it validates the token path only",
                  "train_zhmy_7b rows": {k: v for k, v in p2["pools"]["train_zhmy_7b"]["rows_7b"].items() if k != "rejected_ids"}}}
    tri["ACTUAL_LOADER_1P8B_PASS"] = all(v == "PASS" for v in tri["1.8B"]["plan.admitted contract"].values()) and tri["1.8B"]["train_zhmy_1p8b rows"] == 0 \
        and isinstance(tri["1.8B"]["genuine plan.extra end-to-end"], dict)
    tri["ACTUAL_LOADER_7B_PASS"] = tri["7B"]["train_zhmy_7b rows"]["rejected"] == 0
    tri["NEGATIVE_TESTS_PASS"] = bool(p2["negative_tests"]) and all(t["rejected"] for t in p2["negative_tests"])
    val = {"label": "ACTUAL_LOADER_VALIDATION", "run_host": "LAN200 (CPU, tokenizers only, nice; no GPU, no model, no queue access)",
           "trainer_code_sha256": p2["code"], "tokenizer_sha256": {"1.8B": p2["tokenizer_1p8b_sha256"], "7B": p2["tokenizer_7b_sha256"]},
           "tokenizer_1p8b_matches_r40_prepared": p2["tokenizer_1p8b_matches_r40_prepared"],
           "trainer_directions_1p8b": p2["trainer_directions_1p8b"], "trainer_row_rule_1p8b": p2["trainer_row_rule_1p8b"],
           "trainer_row_rule_7b": p2["trainer_row_rule_7b"], "dev_reference": p2["dev_reference"],
           "behaviour": {"prompt": "mtpruning.corpus.build_prompt (Chinese prompt iff source is zh; English otherwise)",
                         "chat_template": "each model's own chat_template.jinja via apply_chat_template (1.8B adds BOS + hy_User wrapper; 7B inline role markers)",
                         "loss_mask": "train.py: labels = [-100]*len(prompt) + response (+ eos); only response tokens supervised",
                         "truncation": "none: rows with prompt+response > 1024 are dropped, never truncated; plan.extra additionally requires 0 < response < 512"},
           "results": tri, "negative_tests": p2["negative_tests"],
           "pass_1_before_exclusions": {"train_zhmy_1p8b_rows_rejected": p1["pools"]["train_zhmy_1p8b"]["rows_1p8b"]["rejected_by_reason"],
                                        "genuine_plan_extra": p1["pools"]["train_zhmy_1p8b"].get("error"),
                                        "note": "these rows were removed from the 1.8B whitelist before pass 2 (see counts.real_loader_rule)"},
           "v1_defect_confirmed": "a pool admission.json without review_sha256 is refused with KeyError (negative test missing_review_sha256_v1_defect); "
                                  "V1 pools also shipped fit.jsonl gzip-compressed, which the trainer does not read"}
    (O / "actual_loader_validation.json").write_text(json.dumps(val, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    if (O / "tools").exists():
        shutil.rmtree(O / "tools")
    shutil.copytree(a.tools, O / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    files = sorted(p for p in O.rglob("*") if p.is_file() and p.name != "SHA256SUMS.sha256")
    (O / "SHA256SUMS.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(O).as_posix()}\n" for p in files), encoding="utf-8", newline="\n")
    print(json.dumps(tri, ensure_ascii=False)[:600])
    print("files", len(files))


if __name__ == "__main__":
    main()
