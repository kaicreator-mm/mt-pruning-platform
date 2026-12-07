"""Verify all110 fit rows against exact source/token/teacher identities; no text output."""
import collections
import hashlib
import json
import pathlib
import sys


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    inputs = pathlib.Path(sys.argv[1])
    root = pathlib.Path(sys.argv[2])
    fit = json.loads((inputs / "conditional-fit-binding.json").read_text(encoding="utf-8"))
    scale = read_jsonl(root / "r29-alt-scale-v1/train.tokens.jsonl")
    distill = read_jsonl(root / "r30-distill-v3/data/train.jsonl")
    tokens = {row["id"]: row for row in scale + distill}
    source_panel = json.loads((root / "r30-distill-v3/panels/alt-train480.json").read_text(encoding="utf-8"))["rows"]
    sources = {row["alt_id"]: row for row in source_panel}
    journal = read_jsonl(root / "r30-teacher-alt480-v1/K128q4/runs.jsonl")
    teacher = {row["id"]: row for row in journal if not row["repeat"]}
    mismatches = []
    for expected in fit["conditional_selected"]:
        row_id = expected["id"]
        row = tokens.get(row_id)
        source = sources.get(row_id.removeprefix("t:"))
        errors = []
        if row is None:
            mismatches.append({"id": row_id, "errors": ["missing_tokens"]})
            continue
        ids = row["input_ids"]
        start = row["response_start"]
        if hashlib.sha256(canonical(ids)).hexdigest() != expected["token_record_sha256"]:
            errors.append("token_record_sha256")
        if len(ids) != expected["tokens"] or len(ids) - start != expected["response_tokens"]:
            errors.append("token_counts")
        if row["direction"] != expected["direction"] or row["article"] != expected["article"]:
            errors.append("identity")
        if not 0 < start < len(ids) or ids[-1] != 120025:
            errors.append("response_or_eos")
        if source is None:
            errors.append("missing_source_panel")
        else:
            if sha_text(source["source"]) != expected["source_sha256"]:
                errors.append("source_sha256")
            if ids[:start] != source["prompt_ids"]:
                errors.append("prompt_ids")
            if expected["target_kind"] == "ALT_HUMAN_REFERENCE" and sha_text(source["reference"]) != expected["target_sha256"]:
                errors.append("target_sha256")
        if expected["target_kind"] == "LOCAL_K128_ALT_DISTILLATION":
            generated = teacher.get(row_id)
            if generated is None:
                errors.append("missing_teacher")
            else:
                if sha_text(generated["text"]) != expected["target_sha256"]:
                    errors.append("teacher_target_sha256")
                if ids[start:] != generated["raw_tokens"] and ids[start:] != generated["tokens"] + [120025]:
                    errors.append("teacher_suffix")
        if errors:
            mismatches.append({"id": row_id, "errors": errors})
    result = {
        "status": "PASS" if not mismatches else "FAIL",
        "fit_rows": len(fit["conditional_selected"]),
        "fit_verified": len(fit["conditional_selected"]) - len(mismatches),
        "fit_mismatches": mismatches,
        "fit_directions": dict(collections.Counter(row["direction"] for row in fit["conditional_selected"])),
        "source_text_printed": False,
        "model_execution": "NOT_RUN",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
