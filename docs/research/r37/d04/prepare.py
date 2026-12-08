"""D04 compatibility gate and exact request construction. No model execution, no generation."""
import hashlib
import importlib
import io
import json
import pathlib
import sys
import zipfile

CONTRACT_SHA256 = "9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc"
REJECTED_INTERIM_PANEL = "2cf1ef9297fd0978e1c0077c355d42add390d967a2fa4200569c63f930c527ca"
VERSIONS = {"transformers": "5.12.1", "tokenizers": "0.22.2", "numpy": "2.2.6", "sacrebleu": "2.6.0"}
ARMS = ("fusion", "direct", "donor")
ROLES = ("fresh_zh-my", "fresh_my-zh", "retention_zh-my", "retention_my-zh")


def sha(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_text(text):
    return sha_bytes(text.encode("utf-8"))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def write_json(path, value):
    with pathlib.Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return sha(path)


def request_body_matches(spec, request):
    """The frozen request-spec file is the request body; the contract's evaluation.request adds two descriptive
    fields (server context and the greedy property) that are never sent."""
    descriptive = {key: value for key, value in request.items() if key in ("context", "greedy")}
    return descriptive == {"context": 2048, "greedy": True} and {key: value for key, value in request.items() if key not in descriptive} == spec


def prepare(inputs, work):
    inputs, work = pathlib.Path(inputs), pathlib.Path(work)
    versions = {name: importlib.import_module(name).__version__ for name in VERSIONS}
    assert versions == VERSIONS, versions
    contract = json.loads((inputs / "common-research-contract.json").read_text(encoding="utf-8"))
    assert sha(inputs / "common-research-contract.json") == CONTRACT_SHA256
    assert contract["contract_id"] == "R37.1-COMMON-RESEARCH-CONTRACT-v1" and contract["status"] == "FROZEN_RESEARCH_ONLY"
    panel_raw = (inputs / "evaluation-panel.json").read_bytes()
    spec_raw = (inputs / "request-spec.json").read_bytes()
    assert sha_bytes(panel_raw) == contract["artifacts"]["evaluation_panel"]["sha256"] == "daa1595d7ccea6ea2ba548aafcf09d702d1ae59c6a5cd10982b9e679b7294119"
    assert sha_bytes(panel_raw) != contract["artifacts"]["evaluation_panel"]["rejected_interim_sha256"] == REJECTED_INTERIM_PANEL
    assert sha_bytes(spec_raw) == contract["artifacts"]["request_spec"]["sha256"] == "d7ada97740674b58aac9aaa75709915e66df156ebd7af16c32cdf0957921e2e4"
    panel = json.loads(panel_raw)
    spec = json.loads(spec_raw)
    assert request_body_matches(spec, contract["evaluation"]["request"])
    cache = pathlib.Path.home() / ".cache/mt-pruning"
    d03_root = cache / "r37-d03-donor-migration-v1"
    d03 = json.loads((d03_root / "d03-execution-result.json").read_text(encoding="utf-8"))
    assert d03["schema"] == "R37.1-D03-EXECUTION-RESULT-v1" and d03["status"] == "COMPLETE_MATCHED_TRAINING_AND_PHYSICAL_EXPORTS"
    models = {
        "fusion": {"path": cache / "r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf", "sha256": contract["models"]["student"]["sha256"]},
        "direct": {"path": d03_root / "direct/k64-r37.gguf", "sha256": d03["direct"]["model_sha256"]},
        "donor": {"path": d03_root / "donor/k64-r37.gguf", "sha256": d03["donor"]["model_sha256"]},
    }
    corpus_path = inputs / "mtpruning/corpus.py"
    tokenizer_spec = contract["models"]["tokenizer"]
    assert sha(corpus_path) == tokenizer_spec["corpus_py_sha256"]
    snapshot = cache / "hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots" / tokenizer_spec["snapshot"]
    assert sha(snapshot / "tokenizer.json") == tokenizer_spec["tokenizer_json_sha256"]
    assert sha(snapshot / "tokenizer_config.json") == tokenizer_spec["tokenizer_config_sha256"]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
    assert tokenizer.eos_token_id == tokenizer_spec["eos_token"]
    archive = cache / "r29-alt-pilot-v1/ALT-Parallel-Corpus-20191206.zip"
    assert sha(archive) == contract["artifacts"]["corpus"]["sha256"]
    with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as zipped:
        originals = {
            language: dict(
                line.split("\t", 1)
                for line in zipped.read(f"ALT-Parallel-Corpus-20191206/data_{language}.txt").decode("utf-8-sig").splitlines()
                if "\t" in line
            )
            for language in ("zh", "my")
        }
    sys.path.insert(0, str(inputs))
    from mtpruning.corpus import build_prompt
    rows, references = [], {}
    for expected in panel:
        row_id = expected["id"]
        source_language, target_language = expected["direction"].split("-")
        source = originals[source_language][row_id].strip()
        reference = originals[target_language][row_id].strip()
        assert sha_text(source) == expected["source_sha256"] and sha_text(reference) == expected["reference_sha256"], row_id
        prompt, _ = build_prompt(source_language, target_language, source)
        assert sha_text(prompt) == expected["prompt_text_sha256"], row_id
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_dict=True)["input_ids"]
        assert isinstance(ids, list) and all(isinstance(value, int) for value in ids), row_id
        assert len(ids) == expected["prompt_tokens"], row_id
        assert sha_bytes(canonical(ids)) == expected["prompt_token_sha256"], row_id
        request = dict(spec)
        request["prompt"] = ids
        assert sha_bytes(canonical(request)) == expected["request_sha256"], row_id
        assert expected["role"] in ROLES and expected["role"].endswith("_" + expected["direction"]), row_id
        rows.append({"index": len(rows), "id": row_id, "role": expected["role"], "direction": expected["direction"], "repeat": False,
                     "request": request, "request_sha256": expected["request_sha256"], "source_sha256": expected["source_sha256"],
                     "reference_sha256": expected["reference_sha256"], "prompt_text_sha256": expected["prompt_text_sha256"],
                     "prompt_token_sha256": expected["prompt_token_sha256"]})
        references[row_id] = {"source": source, "reference": reference, "role": expected["role"], "direction": expected["direction"]}
    assert len(rows) == 96 and len(references) == 96
    assert {role: sum(row["role"] == role for row in rows) for role in ROLES} == {"fresh_zh-my": 32, "fresh_my-zh": 32, "retention_zh-my": 16, "retention_my-zh": 16}
    for row_id in contract["data"]["evaluation"]["fixed_repeat_ids"]:
        original = next(row for row in rows if row["id"] == row_id and not row["repeat"])
        rows.append({**original, "index": len(rows), "repeat": True})
    assert len(rows) == contract["data"]["evaluation"]["requests_per_model"] == 98
    body = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    with (work / "requests.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(body)
    with (work / "references.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(references, handle, ensure_ascii=False, sort_keys=True, indent=1)
        handle.write("\n")
    import subprocess
    native = contract["runtime"]["native"]
    runtime_hashes = {name: sha(pathlib.Path(native["binary_directory"]) / name) for name in native["hashes"]}
    assert runtime_hashes == native["hashes"]
    assert {"context": 2048, "batch": 512, "n_cpu_moe": 0, "extra_args": []} == native["profile"]
    model_identities = {}
    for arm in ARMS:
        model = models[arm]
        actual = sha(model["path"])
        assert actual == model["sha256"] and model["path"].stat().st_size == contract["models"]["student"]["bytes"], arm
        model_identities[arm] = {"path": str(model["path"]), "sha256": actual, "bytes": model["path"].stat().st_size, "full_hash_rechecked": True}
    assert len({model_identities[arm]["sha256"] for arm in ARMS}) == 3
    result = {
        "schema": "R37.1-D04-COMPATIBILITY-PREFLIGHT-v1",
        "status": "PASS",
        "contract_sha256": CONTRACT_SHA256,
        "panel_sha256": sha_bytes(panel_raw),
        "request_spec_sha256": sha_bytes(spec_raw),
        "d03_execution_result_sha256": sha(d03_root / "d03-execution-result.json"),
        "package_versions": versions,
        "python": sys.version.split()[0],
        "tokenizer_files": {"tokenizer.json": tokenizer_spec["tokenizer_json_sha256"], "tokenizer_config.json": tokenizer_spec["tokenizer_config_sha256"], "corpus.py": tokenizer_spec["corpus_py_sha256"]},
        "alt_archive_sha256": contract["artifacts"]["corpus"]["sha256"],
        "requests_verified": 96,
        "requests_per_model": 98,
        "fixed_repeat_ids": contract["data"]["evaluation"]["fixed_repeat_ids"],
        "role_counts": {role: sum(row["role"] == role and not row["repeat"] for row in rows) for role in ROLES},
        "requests_sha256": sha(work / "requests.jsonl"),
        "references_sha256": sha(work / "references.json"),
        "request_sha256_by_index": [row["request_sha256"] for row in rows],
        "models": model_identities,
        "native_runtime_hashes": runtime_hashes,
        "native_profile": native["profile"],
        "model_execution": "NOT_RUN",
        "generation_requests": 0,
        "limits": "Compatibility identities only. No generation, output or quality result.",
    }
    write_json(work / "preflight-result.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "request_sha256_by_index"}, sort_keys=True), flush=True)


if __name__ == "__main__":
    prepare(*sys.argv[1:3])
