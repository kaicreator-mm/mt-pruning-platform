"""Build the exact R37.1 fit-only training plan; no evaluation data or text output."""
import collections
import hashlib
import json
import pathlib
import sys
import time

ALPHA = [0.5, 0.4375, 0.375, 0.3125, 0.25, 0.1875, 0.125, 0.0625, 0.0, 0.0, 0.0]
FIT_SHA = "34f06d493aa2cfbfc733974a4d15db1f8f2f33ae0ddc7b8489a5023cfb647a37"
CONTRACT_SHA = "9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def validate_schedule(binding):
    rows = binding["conditional_selected"]
    assert len(rows) == 110 and len({row["id"] for row in rows}) == 110
    by_id = {row["id"]: row for row in rows}
    assert collections.Counter(row["direction"] for row in rows) == {"zh-my": 55, "my-zh": 55}
    assert collections.Counter(row["target_kind"] for row in rows) == {"ALT_HUMAN_REFERENCE": 54, "LOCAL_K128_ALT_DISTILLATION": 56}
    assert binding["tokens_per_arm"] == 21157 and binding["updates"] == 11
    assert binding["max_length"] == 253 and binding["max_response"] == 200
    assert binding["proposed_optimizer"] == {
        "accumulation": 10,
        "clip": 1.0,
        "expected_trainable_params": 10076160,
        "expected_trainable_tensors": 672,
        "loss": "per-source complete response mean CE times .1, equal source/direction weight; both arms identical except alpha",
        "lr": 5e-05,
        "microbatch": 1,
        "optimizer": "AdamW",
        "rank": 8,
        "scale": 2,
        "seed": 127,
    }
    used = []
    for index, step in enumerate(binding["steps"]):
        assert step["update"] == index and step["direct_alpha"] == 0.0
        assert step["donor_alpha"] == ALPHA[index]
        assert len(step["ids"]) == 10 and len(set(step["ids"])) == 10
        assert step["weights"] == [0.1] * 10
        assert collections.Counter(by_id[row_id]["direction"] for row_id in step["ids"]) == {"zh-my": 5, "my-zh": 5}
        assert step["tokens"] == sum(by_id[row_id]["tokens"] for row_id in step["ids"])
        for direction in ("zh-my", "my-zh"):
            expected = sum(by_id[row_id]["response_tokens"] for row_id in step["ids"] if by_id[row_id]["direction"] == direction)
            assert step["response_tokens"][direction] == expected
        used.extend(step["ids"])
    assert len(used) == len(set(used)) == 110 and set(used) == set(by_id)
    assert sum(step["tokens"] for step in binding["steps"]) == 21157
    return by_id


def prepare(inputs, cache, output):
    started = time.monotonic()
    inputs = pathlib.Path(inputs)
    cache = pathlib.Path(cache)
    output = pathlib.Path(output)
    binding_path = inputs / "conditional-fit-binding.json"
    contract_path = inputs / "common-research-contract.json"
    assert sha(binding_path) == FIT_SHA
    assert sha(contract_path) == CONTRACT_SHA
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    by_id = validate_schedule(binding)
    tokens = {
        row["id"]: row
        for filename in ("r29-alt-scale-v1/train.tokens.jsonl", "r30-distill-v3/data/train.jsonl")
        for row in read_jsonl(cache / filename)
    }
    panel = json.loads((cache / "r30-distill-v3/panels/alt-train480.json").read_text(encoding="utf-8"))["rows"]
    sources = {row["alt_id"]: row for row in panel}
    journal = read_jsonl(cache / "r30-teacher-alt480-v1/K128q4/runs.jsonl")
    teacher = {row["id"]: row for row in journal if not row["repeat"]}
    rows = []
    for expected in binding["conditional_selected"]:
        row_id = expected["id"]
        token_row = tokens[row_id]
        ids = token_row["input_ids"]
        start = token_row["response_start"]
        assert hashlib.sha256(canonical(ids)).hexdigest() == expected["token_record_sha256"]
        assert len(ids) == expected["tokens"] and len(ids) - start == expected["response_tokens"]
        assert token_row["direction"] == expected["direction"] and token_row["article"] == expected["article"]
        assert 0 < start < len(ids) <= 253 and ids[-1] == 120025
        source = sources[row_id.removeprefix("t:")]
        assert sha_text(source["source"]) == expected["source_sha256"]
        assert ids[:start] == source["prompt_ids"]
        if expected["target_kind"] == "ALT_HUMAN_REFERENCE":
            assert sha_text(source["reference"]) == expected["target_sha256"]
        else:
            generated = teacher[row_id]
            assert sha_text(generated["text"]) == expected["target_sha256"]
            assert ids[start:] == generated["raw_tokens"] or ids[start:] == generated["tokens"] + [120025]
        rows.append({
            "id": row_id,
            "article": expected["article"],
            "direction": expected["direction"],
            "target_kind": expected["target_kind"],
            "input_ids": ids,
            "response_start": start,
            "tokens": len(ids),
            "response_tokens": len(ids) - start,
            "source_sha256": expected["source_sha256"],
            "target_sha256": expected["target_sha256"],
            "token_record_sha256": expected["token_record_sha256"],
        })
    plan = {
        "schema": "R37.1-D03-FIT-PLAN-v1",
        "fit_binding_sha256": FIT_SHA,
        "common_contract_sha256": CONTRACT_SHA,
        "rows": rows,
        "schedule": binding["steps"],
        "tokens_per_arm": 21157,
        "updates_per_arm": 11,
        "alpha_schedule": ALPHA,
        "seed": 127,
        "source_text_embedded": False,
        "evaluation_data_consumed": False,
        "wall_seconds": time.monotonic() - started,
    }
    assert not output.exists()
    output.write_text(json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": "PASS", "plan_sha256": sha(output), "rows": len(rows), "tokens_per_arm": 21157, "updates_per_arm": 11}, sort_keys=True))
    return plan


if __name__ == "__main__":
    prepare(*sys.argv[1:4])
