"""Reconstruct all96 ALT evaluation requests and verify exact hashes; no text output."""
import hashlib
import io
import json
import pathlib
import sys
import zipfile


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_text(text):
    return sha_bytes(text.encode("utf-8"))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def main():
    inputs = pathlib.Path(sys.argv[1])
    root = pathlib.Path(sys.argv[2])
    panel = json.loads((inputs / "evaluation-panel.json").read_text(encoding="utf-8"))
    request_spec = json.loads((inputs / "request-spec.json").read_text(encoding="utf-8"))
    import transformers
    import tokenizers
    assert transformers.__version__ == "5.12.1", transformers.__version__
    assert tokenizers.__version__ == "0.22.2", tokenizers.__version__
    corpus_path = root.parent.parent / "mt-pruning-platform/mtpruning/corpus.py"
    assert sha_bytes(corpus_path.read_bytes()) == "5d536eaa8cd5e1a1b6798dbc89469349033ede228b083f88ef0bbd95b1c3d183"
    sys.path.insert(0, str(root.parent.parent / "mt-pruning-platform"))
    from mtpruning.corpus import build_prompt
    from transformers import AutoTokenizer
    snapshot = root / "hf_home/hub/models--tencent--Hy-MT3-30B-A3B/snapshots/08ae9acea91abe265c6236e757e49d8851e1ce06"
    assert sha_bytes((snapshot / "tokenizer.json").read_bytes()) == "ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7"
    assert sha_bytes((snapshot / "tokenizer_config.json").read_bytes()) == "3b5adc69f617f4999e636a53f0024aaded19d0b1830d2c8b4ac43b7af044fd7f"
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
    archive = root / "r29-alt-pilot-v1/ALT-Parallel-Corpus-20191206.zip"
    assert sha_bytes(archive.read_bytes()) == "05f7b31b517d4c4e074bb7fb57277758c0e3e15d1ad9cfc5727e9bce79b07bbd"
    with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as zipped:
        originals = {
            language: dict(
                line.split("\t", 1)
                for line in zipped.read(f"ALT-Parallel-Corpus-20191206/data_{language}.txt").decode("utf-8-sig").splitlines()
                if "\t" in line
            )
            for language in ("zh", "my")
        }
    mismatches = []
    for expected in panel:
        row_id = expected["id"]
        source_language, target_language = expected["direction"].split("-")
        source = originals[source_language][row_id].strip()
        reference = originals[target_language][row_id].strip()
        errors = []
        if sha_text(source) != expected["source_sha256"]:
            errors.append("source_sha256")
        if sha_text(reference) != expected["reference_sha256"]:
            errors.append("reference_sha256")
        prompt, _ = build_prompt(source_language, target_language, source)
        if sha_text(prompt) != expected["prompt_text_sha256"]:
            errors.append("prompt_text_sha256")
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )["input_ids"][0].tolist()
        if len(ids) != expected["prompt_tokens"]:
            errors.append("prompt_tokens")
        if sha_bytes(canonical(ids)) != expected["prompt_token_sha256"]:
            errors.append("prompt_token_sha256")
        request = dict(request_spec)
        request["prompt"] = ids
        if sha_bytes(canonical(request)) != expected["request_sha256"]:
            errors.append("request_sha256")
        if errors:
            mismatches.append({"id": row_id, "errors": errors})
    result = {
        "status": "PASS" if not mismatches else "FAIL",
        "evaluation_rows": len(panel),
        "evaluation_verified": len(panel) - len(mismatches),
        "evaluation_mismatches": mismatches,
        "tokenizer_versions": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
        "source_text_printed": False,
        "model_execution": "NOT_RUN",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
