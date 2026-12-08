"""D04 corpus chrF++, frozen paired bootstrap and mechanical gates from actual generation records."""
import hashlib
import json
import pathlib
import random
import sys

import numpy as np
import sacrebleu
from sacrebleu.metrics import CHRF

CONTRACT_SHA256 = "9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc"
ARMS = ("fusion", "direct", "donor")
ROLES = ("fresh_zh-my", "fresh_my-zh", "retention_zh-my", "retention_my-zh")
COMPARISONS = (("direct", "fusion"), ("donor", "fusion"), ("donor", "direct"))   # (candidate, control): direct versus Fusion, donor versus Fusion, donor versus direct
RESOURCE = {"decode_tokens_per_second_min_relative": 0.95, "prefill_ms_per_token_max_relative": 1.1, "peak_vram_mib_max": 16384, "deployment_bytes_max": 11294002976}
BOOTSTRAP = {"resamples": 2000, "seed": 127, "quantiles": [0.025, 0.975]}


def sha(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()]


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return sha(path)


def metric():
    return CHRF(char_order=6, word_order=2, beta=2, lowercase=False, whitespace=False, eps_smoothing=False)


def corpus_stats(chrf, hypotheses, references):
    """Per-sentence chrF++ match statistics; their integer sum gives the corpus score."""
    return np.asarray(chrf._extract_corpus_statistics(hypotheses, [references]), dtype=np.int64)


def score_from_stats(chrf, stats):
    return chrf._compute_score_from_stats(stats.sum(axis=0).tolist()).score


def paired_bootstrap(chrf, control, candidate, resamples=2000, seed=127):
    """Frozen contract algorithm: random.Random(seed), n indices drawn with replacement per resample,
    corpus chrF++ of candidate and control recomputed on identical indices, delta taken."""
    n = len(control)
    assert len(candidate) == n and n > 0
    rng = random.Random(seed)
    deltas = np.empty(resamples)
    for step in range(resamples):
        index = rng.choices(range(n), k=n)
        deltas[step] = score_from_stats(chrf, candidate[index]) - score_from_stats(chrf, control[index])
    low, high = np.percentile(deltas, [2.5, 97.5], method="linear")
    return {"delta": score_from_stats(chrf, candidate) - score_from_stats(chrf, control),
            "ci95_low": float(low), "ci95_high": float(high), "resamples": resamples, "seed": seed,
            "index_draw": "random.Random(seed).choices(range(n), k=n)"}


def exact_recomputation_check(chrf, control_hyps, candidate_hyps, references, control, candidate, seed=127, checks=5):
    """The statistics shortcut must equal a literal corpus_score on the resampled sentences."""
    rng = random.Random(seed)
    n = len(references)
    for _ in range(checks):
        index = rng.choices(range(n), k=n)
        literal_control = chrf.corpus_score([control_hyps[i] for i in index], [[references[i] for i in index]]).score
        literal_candidate = chrf.corpus_score([candidate_hyps[i] for i in index], [[references[i] for i in index]]).score
        assert literal_control == score_from_stats(chrf, control[index]) and literal_candidate == score_from_stats(chrf, candidate[index])


def output_flags(record):
    tokens = record["tokens"]
    flags = []
    if record["stop_type"] != "eos":
        flags.append("finish_" + record["stop_type"])
    if record["truncated"]:
        flags.append("prompt_truncated")
    if not record["text"].strip():
        flags.append("empty")
    if len(tokens) >= 16 and len(set(tokens)) < 0.5 * len(tokens):
        flags.append("degenerate_repetition")
    return flags


def gain_gate(deltas):
    return all(value >= 0 for value in deltas.values()) and max(deltas.values()) >= 1


def nondecreasing(deltas):
    return all(value >= 0 for value in deltas.values())


def launch_signature(command):
    """A recorded server command without its model path and its port, for comparing the launches of the arms."""
    assert command.count("--model") == 1 and command.count("--port") == 1
    return tuple(item for position, item in enumerate(command) if position not in (command.index("--model") + 1, command.index("--port") + 1))


def check_launch(signature, profile):
    """The launch the arms shared is the frozen native profile: its context, batch and n_cpu_moe, one slot, no warmup."""
    for flag, key in (("--ctx-size", "context"), ("--batch-size", "batch"), ("--n-cpu-moe", "n_cpu_moe")):
        assert signature.count(flag) == 1 and signature[signature.index(flag) + 1] == str(profile[key]), flag
    assert signature.count("--parallel") == 1 and signature[signature.index("--parallel") + 1] == "1"
    assert "--no-warmup" in signature


def score(work):
    assert sacrebleu.__version__ == "2.6.0" and np.__version__ == "2.2.6", (sacrebleu.__version__, np.__version__)
    work = pathlib.Path(work)
    contract = load_json(work / "inputs/common-research-contract.json")
    assert sha(work / "inputs/common-research-contract.json") == CONTRACT_SHA256
    evaluation = contract["evaluation"]
    assert evaluation["metric"]["char_order"] == 6 and evaluation["metric"]["word_order"] == 2 and evaluation["metric"]["beta"] == 2
    assert evaluation["metric"]["lowercase"] is False and evaluation["metric"]["whitespace"] is False and evaluation["metric"]["eps_smoothing"] is False
    assert evaluation["metric"]["groups"] == list(ROLES) and evaluation["paired_bootstrap"]["resamples"] == BOOTSTRAP["resamples"] and evaluation["paired_bootstrap"]["seed"] == BOOTSTRAP["seed"]
    assert evaluation["paired_bootstrap"]["quantiles"] == BOOTSTRAP["quantiles"]
    assert evaluation["resource_gate"] == RESOURCE
    preflight = load_json(work / "preflight-result.json")
    requests = read_jsonl(work / "requests.jsonl")
    references = load_json(work / "references.json")
    assert sha(work / "requests.jsonl") == preflight["requests_sha256"] and sha(work / "references.json") == preflight["references_sha256"]
    chrf = metric()
    arms, inputs, launches = {}, {"preflight-result.json": sha(work / "preflight-result.json"), "requests.jsonl": sha(work / "requests.jsonl"), "references_sha256": preflight["references_sha256"]}, set()
    for arm in ARMS:
        out = work / arm
        complete = load_json(out / "complete.json")
        assert complete["status"] == "NATIVE_GREEDY_RECORDS_COMPLETE_NOT_QUALITY" and complete["arm"] == arm
        assert complete["preflight_sha256"] == inputs["preflight-result.json"] and complete["requests_sha256"] == inputs["requests.jsonl"]
        assert complete["model_sha256"] == preflight["models"][arm]["sha256"] and complete["model_bytes"] == preflight["models"][arm]["bytes"]
        assert complete["generation_requests_sent"] == complete["requests"] == 98 and complete["failed_attempts"] == 0
        assert complete["total_slots_by_session"] == [1] * complete["sessions"], arm
        launches.add(launch_signature(complete["server_command"]))
        records = read_jsonl(out / "runs.jsonl")
        assert len(records) == 98 and [row["index"] for row in records] == list(range(98))
        assert [row["request_sha256"] for row in records] == [row["request_sha256"] for row in requests]
        assert all(row["arm"] == arm and row["model_sha256"] == complete["model_sha256"] for row in records)
        for row, request in zip(records, requests):
            assert (row["id"], row["role"], row["direction"], row["repeat"]) == (request["id"], request["role"], request["direction"], request["repeat"])
            assert hashlib.sha256(json.dumps(row["tokens"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest() == row["tokens_sha256"]
        repeats = {}
        for repeat in (row for row in records if row["repeat"]):
            original = next(row for row in records if row["id"] == repeat["id"] and not row["repeat"])
            repeats[repeat["id"]] = {"text_equal": repeat["text"] == original["text"], "tokens_equal": repeat["tokens"] == original["tokens"], "role": original["role"]}
        assert len(repeats) == 2
        unique = [(row, request) for row, request in zip(records, requests) if not row["repeat"]]
        assert len(unique) == 96 and len({row["id"] for row, _ in unique}) == 96
        outputs = {role: [row for row, _ in unique if row["role"] == role] for role in ROLES}
        assert {role: len(rows) for role, rows in outputs.items()} == preflight["role_counts"]
        assert all(references[request["id"]]["role"] == row["role"] and references[request["id"]]["direction"] == row["direction"]
                   and sha_text(references[request["id"]]["reference"]) == request["reference_sha256"]
                   and sha_text(references[request["id"]]["source"]) == request["source_sha256"] for row, request in unique)
        hyps = {role: [row["text"] for row in outputs[role]] for role in ROLES}
        refs = {role: [references[request["id"]]["reference"] for row, request in unique if row["role"] == role] for role in ROLES}
        stats = {role: corpus_stats(chrf, hyps[role], refs[role]) for role in ROLES}
        corpus = {role: chrf.corpus_score(hyps[role], [refs[role]]).score for role in ROLES}
        assert all(corpus[role] == score_from_stats(chrf, stats[role]) for role in ROLES)
        predicted_n = sum(row["tokens_predicted"] for row in records)
        prompt_n = sum(row["timings"]["prompt_n"] for row in records)
        arms[arm] = {
            "complete.json": sha(out / "complete.json"), "runs.jsonl": sha(out / "runs.jsonl"), "model_sha256": complete["model_sha256"], "model_bytes": complete["model_bytes"],
            "hyps": hyps, "refs": refs, "stats": stats,
            "corpus_chrf_pp": corpus,
            "exact_repeats": repeats,
            "exact_repeats_all_equal": all(item["text_equal"] and item["tokens_equal"] for item in repeats.values()),
            "finish": {kind: sum(row["stop_type"] == kind for row in records) for kind in sorted({row["stop_type"] for row in records})},
            "flag_counts": {flag: sum(flag in output_flags(row) for row in records) for flag in sorted({flag for row in records for flag in output_flags(row)})},
            "flag_ids": {flag: [row["id"] for row, _ in unique if flag in output_flags(row)] for flag in sorted({flag for row in records for flag in output_flags(row)})},
            "output_tokens": predicted_n,
            "decode_tokens_per_second": predicted_n / (sum(row["timings"]["predicted_ms"] for row in records) / 1000.0),
            "prefill_ms_per_token": sum(row["timings"]["prompt_ms"] for row in records) / prompt_n,
            "vram_peak_mib": complete["vram_peak_mib"],
            "wall_seconds": complete["wall_seconds"],
            "text_sha256_by_id": {row["id"]: hashlib.sha256(row["text"].encode("utf-8")).hexdigest() for row, _ in unique},
        }
        inputs[arm + "/complete.json"], inputs[arm + "/runs.jsonl"] = arms[arm]["complete.json"], arms[arm]["runs.jsonl"]
    assert len(launches) == 1, "the arms were not launched alike"
    launch = next(iter(launches))
    check_launch(launch, contract["runtime"]["native"]["profile"])
    roles, comparisons = {}, {}
    for candidate, control in COMPARISONS:
        entry = {}
        for split in ("fresh", "retention"):
            for direction in ("zh-my", "my-zh"):
                role = f"{split}_{direction}"
                n = len(arms[control]["hyps"][role])
                exact_recomputation_check(chrf, arms[control]["hyps"][role], arms[candidate]["hyps"][role], arms[control]["refs"][role], arms[control]["stats"][role], arms[candidate]["stats"][role])
                boot = paired_bootstrap(chrf, arms[control]["stats"][role], arms[candidate]["stats"][role], BOOTSTRAP["resamples"], BOOTSTRAP["seed"])
                assert boot["delta"] == arms[candidate]["corpus_chrf_pp"][role] - arms[control]["corpus_chrf_pp"][role]
                entry[role] = {"n": n, "control_chrf_pp": arms[control]["corpus_chrf_pp"][role], "candidate_chrf_pp": arms[candidate]["corpus_chrf_pp"][role], **boot}
        comparisons[f"{candidate}_vs_{control}"] = {
            "control": control, "candidate": candidate, "by_role": entry,
            "gain_gate_fresh_pass": gain_gate({role: entry[role]["delta"] for role in ROLES if role.startswith("fresh_")}),
            "retention_gate_pass": nondecreasing({role: entry[role]["delta"] for role in ROLES if role.startswith("retention_")}),
        }
    baseline = arms["fusion"]
    resource = {}
    for arm in ARMS:
        entry = {
            "decode_tokens_per_second": arms[arm]["decode_tokens_per_second"],
            "decode_tokens_per_second_relative_to_fusion": arms[arm]["decode_tokens_per_second"] / baseline["decode_tokens_per_second"],
            "prefill_ms_per_token": arms[arm]["prefill_ms_per_token"],
            "prefill_ms_per_token_relative_to_fusion": arms[arm]["prefill_ms_per_token"] / baseline["prefill_ms_per_token"],
            "vram_peak_mib": arms[arm]["vram_peak_mib"],
            "deployment_bytes": arms[arm]["model_bytes"],
        }
        entry["pass"] = (entry["decode_tokens_per_second_relative_to_fusion"] >= RESOURCE["decode_tokens_per_second_min_relative"]
                         and entry["prefill_ms_per_token_relative_to_fusion"] <= RESOURCE["prefill_ms_per_token_max_relative"]
                         and entry["vram_peak_mib"] <= RESOURCE["peak_vram_mib_max"] and entry["deployment_bytes"] <= RESOURCE["deployment_bytes_max"])
        resource[arm] = entry
    output_changes = [arm for arm in ARMS if any(set(arms[arm]["flag_ids"][flag]) - set(baseline["flag_ids"].get(flag, [])) for flag in arms[arm]["flag_ids"])]
    result = {
        "schema": "R37.1-D04-SCORE-RESULT-v1",
        "status": "SCORED_PENDING_INDEPENDENT_BLINDED_SEMANTIC_REVIEW",
        "contract_sha256": CONTRACT_SHA256,
        "versions": {"sacrebleu": sacrebleu.__version__, "numpy": np.__version__},
        "metric": evaluation["metric"],
        "paired_bootstrap": BOOTSTRAP,
        "inputs": inputs,
        "launch": {"identical_across_arms": True, "command_without_model_and_port": list(launch), "total_slots_per_session": 1},
        "arms": {arm: {key: value for key, value in arms[arm].items() if key not in ("hyps", "refs", "stats")} for arm in ARMS},
        "comparisons": comparisons,
        "resource_gate": resource,
        "mechanical": {
            "all_exact_repeats_equal": all(arms[arm]["exact_repeats_all_equal"] for arm in ARMS),
            "new_flag_ids_vs_fusion": output_changes,
            "gain": {name: item["gain_gate_fresh_pass"] for name, item in comparisons.items()},
            "retention": {name: item["retention_gate_pass"] for name, item in comparisons.items()},
            "resource": {arm: entry["pass"] for arm, entry in resource.items()},
        },
        "semantic_gate": "PENDING_INDEPENDENT_BLINDED_SOURCE_FACT_REVIEW",
        "significance_claim": False,
        "limits": "Frozen-threshold scores and mechanical gates only. No verdict until the independent blinded semantic review is bound.",
    }
    write_json(work / "score-result.json", result)
    print(json.dumps(result["mechanical"], sort_keys=True), flush=True)
    print(json.dumps({arm: arms[arm]["corpus_chrf_pp"] for arm in ARMS}, sort_keys=True), flush=True)


if __name__ == "__main__":
    score(*sys.argv[1:2])
