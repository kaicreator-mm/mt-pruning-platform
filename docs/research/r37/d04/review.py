"""D04 independent blinded source-fact review: build blinded packets, then bind verdicts into the terminal result."""
import hashlib
import json
import pathlib
import random
import sys

ARMS = ("fusion", "direct", "donor")
ROLES = ("fresh_zh-my", "fresh_my-zh", "retention_zh-my", "retention_my-zh")
COMPARISONS = (("direct", "fusion"), ("donor", "fusion"), ("donor", "direct"))   # (candidate, control)
CATEGORIES = ("fact", "entity", "quantity", "unit", "role", "negation")
CAP = {"gpu_min": 60, "cpu_min": 30, "new_free_generation_requests": 294, "arm_max": 3}
LANGUAGE = {"zh": "Chinese", "my": "Burmese"}
REVIEW_RULES = {
    "serious_error": "the blinded reviewer lists at least one of fact, entity, quantity, unit, role or negation for that output",
    "new_serious_error_row": "serious_error(candidate) and not serious_error(control); gate needs zero",
    "material_regression_row": "control judged an adequate translation of the source and candidate not; gate needs zero",
    "new_truncation_row": "candidate ended at the 640-token limit and control ended at EOS; gate needs zero",
    "abnormal_eos_row": "EOS with empty or degenerate output that the control does not have; gate needs zero",
    "unresolved_hold_row": "the reviewer marked HOLD for candidate or control and the two outputs differ; gate needs zero",
}


def sha(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()]


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return sha(path)


def records(work, arm):
    rows = read_jsonl(pathlib.Path(work) / arm / "runs.jsonl")
    return {row["id"]: row for row in rows if not row["repeat"]}


def blinding(work):
    """One secret arm-to-label mapping per role; fixed before any packet is built."""
    path = pathlib.Path(work) / "review" / "blinding.json"
    if path.exists():
        return load_json(path)
    mapping = {}
    for index, role in enumerate(ROLES):
        labels = ["M1", "M2", "M3"]
        random.Random(127 + index).shuffle(labels)
        mapping[role] = dict(zip(ARMS, labels))
    pathlib.Path(work, "review").mkdir(parents=True, exist_ok=True)
    write_json(path, mapping)
    return mapping


def packet(work, role):
    work = pathlib.Path(work)
    mapping = blinding(work)[role]
    references = load_json(work / "references.json")
    arms = {arm: records(work, arm) for arm in ARMS}
    ids = [row_id for row_id, item in references.items() if item["role"] == role]
    source_language, target_language = role.split("_")[1].split("-")
    lines = [f"# Blinded translation review, group {role}", "",
             f"Direction: {LANGUAGE[source_language]} source, {LANGUAGE[target_language]} output. {len(ids)} rows.", "",
             "Each row shows the SOURCE, a human REFERENCE and three outputs labelled M1, M2 and M3. The labels are anonymous.", ""]
    for number, row_id in enumerate(ids, 1):
        source, reference = references[row_id]["source"], references[row_id]["reference"]
        lines += [f"## Row {number} (id {row_id})", "", "SOURCE:", source, "", "REFERENCE:", reference, ""]
        for label in sorted(mapping.values()):
            arm = next(name for name, code in mapping.items() if code == label)
            row = arms[arm][row_id]
            note = " (ended at the length limit)" if row["stop_type"] != "eos" else ""
            lines += [f"{label}{note}:", row["text"] if row["text"].strip() else "(empty output)", ""]
    lines += ["## End of group", ""]
    path = pathlib.Path(work) / "review" / f"{role}-packet.md"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
    print(json.dumps({"role": role, "rows": len(ids), "packet_sha256": sha(path)}), flush=True)


def verdicts(work, role):
    """Validated reviewer verdicts for one role; every row and every label must be present exactly once."""
    path = pathlib.Path(work) / "review" / f"{role}-verdict.json"
    data = load_json(path)
    assert data["role"] == role and data["group"] == role
    mapping = blinding(work)[role]
    references = load_json(pathlib.Path(work) / "references.json")
    ids = [row_id for row_id, item in references.items() if item["role"] == role]
    rows = data["rows"]
    assert [row["id"] for row in rows] == ids, role
    for row in rows:
        assert set(row["outputs"]) == set(mapping.values()), row["id"]
        for output in row["outputs"].values():
            assert isinstance(output["adequate"], bool) and isinstance(output["hold"], bool), row["id"]
            assert output["serious"] == [] or set(output["serious"]) <= set(CATEGORIES), row["id"]
            assert not (output["hold"] and output["serious"]), row["id"]
    return {row["id"]: row["outputs"] for row in rows}, sha(path)


def semantic(work):
    mapping = blinding(work)
    reviewed = {role: verdicts(work, role) for role in ROLES}
    arms = {arm: records(work, arm) for arm in ARMS}
    result = {}
    for candidate, control in COMPARISONS:
        entry = {key: [] for key in ("new_serious_error_rows", "material_regression_rows", "new_truncation_rows", "abnormal_eos_rows", "unresolved_hold_rows")}
        for role in ROLES:
            outputs, verdict_sha = reviewed[role]
            for row_id, judged in outputs.items():
                pair = (judged[mapping[role][control]], judged[mapping[role][candidate]])
                control_row, candidate_row = arms[control][row_id], arms[candidate][row_id]
                if pair[1]["serious"] and not pair[0]["serious"]:
                    entry["new_serious_error_rows"].append(row_id)
                if pair[0]["adequate"] and not pair[1]["adequate"]:
                    entry["material_regression_rows"].append(row_id)
                if control_row["stop_type"] == "eos" and candidate_row["stop_type"] != "eos":
                    entry["new_truncation_rows"].append(row_id)
                abnormal = lambda row: row["stop_type"] == "eos" and (not row["text"].strip() or (len(row["tokens"]) >= 16 and len(set(row["tokens"])) < 0.5 * len(row["tokens"])))
                if abnormal(candidate_row) and not abnormal(control_row):
                    entry["abnormal_eos_rows"].append(row_id)
                if (pair[0]["hold"] or pair[1]["hold"]) and control_row["text"] != candidate_row["text"]:
                    entry["unresolved_hold_rows"].append(row_id)
        entry["counts"] = {key: len(value) for key, value in entry.items() if key != "counts"}
        entry["pass"] = all(not value for key, value in entry.items() if key != "counts")
        result[f"{candidate}_vs_{control}"] = entry
    return result, {role: reviewed[role][1] for role in ROLES}


def lease_seconds():
    raw = (pathlib.Path.home() / ".cache/v100-shared-lease/history.ndjson").read_bytes()
    seconds = {"gpu": 0.0, "cpu": 0.0}
    batches = []
    for line in raw.split(b"\n"):
        line = line.lstrip(b"\x00")
        if not line.startswith(b'{"time":"2026-12-') or b'"project":"mt-pruning-platform"' not in line or b'"batch":"r37-d04-' not in line or b'"event":"release"' not in line:
            continue
        row = json.loads(line.replace(b'"mt_units":""""', b'"mt_units":""'))
        seconds[row["kind"]] += int(row["wall_ms"]) / 1000
        batches.append({"batch": row["batch"], "kind": row["kind"], "rc": row["rc"], "wall_seconds": int(row["wall_ms"]) / 1000})
    return seconds, batches


def finalize(work):
    work = pathlib.Path(work)
    contract = load_json(work / "inputs/common-research-contract.json")
    score = load_json(work / "score-result.json")
    assert score["schema"] == "R37.1-D04-SCORE-RESULT-v1" and score["status"] == "SCORED_PENDING_INDEPENDENT_BLINDED_SEMANTIC_REVIEW"
    semantic_gate, verdict_shas = semantic(work)
    preflight = load_json(work / "preflight-result.json")
    completes = {arm: load_json(work / arm / "complete.json") for arm in ARMS}
    requests = sum(item["requests"] for item in completes.values())
    sent = sum(item["generation_requests_sent"] for item in completes.values())
    assert requests == CAP["new_free_generation_requests"] and len(completes) <= CAP["arm_max"]
    assert sent == requests and all(item["failed_attempts"] == 0 for item in completes.values())
    seconds, batches = lease_seconds()
    gates, outcomes = {}, {}
    for candidate, control in COMPARISONS:
        name = f"{candidate}_vs_{control}"
        comparison = score["comparisons"][name]
        gates[name] = {"gain_fresh": comparison["gain_gate_fresh_pass"], "retention_nondecreasing": comparison["retention_gate_pass"],
                       "semantic": semantic_gate[name]["pass"], "resource": score["resource_gate"][candidate]["pass"]}
        outcomes[name] = all(gates[name].values())
    direct_pass = outcomes["direct_vs_fusion"]
    donor_pass = outcomes["donor_vs_fusion"] and outcomes["donor_vs_direct"]
    outcome = ("DIRECT_AND_DONOR_GAIN_PASS" if direct_pass and donor_pass else "DIRECT_ONLY_PASS_DONOR_NOT_PROVEN" if direct_pass
               else "DONOR_GAIN_PASS_DIRECT_NOT_PASS" if donor_pass else "NO_GO")
    result = {
        "schema": "R37.1-D04-EXECUTION-RESULT-v1",
        "status": outcome,
        "contract_sha256": score["contract_sha256"],
        "preflight_sha256": sha(work / "preflight-result.json"),
        "score_result_sha256": sha(work / "score-result.json"),
        "requests": requests,
        "generation_requests_sent": sent,
        "arms": {arm: {"complete_sha256": sha(work / arm / "complete.json"), "runs_sha256": sha(work / arm / "runs.jsonl"),
                       "model_sha256": completes[arm]["model_sha256"], "model_bytes": completes[arm]["model_bytes"],
                       "corpus_chrf_pp": score["arms"][arm]["corpus_chrf_pp"], "exact_repeats_all_equal": score["arms"][arm]["exact_repeats_all_equal"],
                       "vram_peak_mib": completes[arm]["vram_peak_mib"]} for arm in ARMS},
        "comparisons": {name: {"by_role": score["comparisons"][name]["by_role"], "gates": gates[name], "pass": outcomes[name],
                               "semantic_detail": {key: value for key, value in semantic_gate[name].items() if key != "pass"}} for name in gates},
        "resource_gate": score["resource_gate"],
        "review_rules": REVIEW_RULES,
        "review_verdict_sha256": verdict_shas,
        "direct_pass_vs_fusion": direct_pass,
        "donor_pass_vs_fusion_and_direct": donor_pass,
        "donor_mechanism_proven": False,
        "budget": {"gpu_lease_seconds": seconds["gpu"], "cpu_lease_seconds": seconds["cpu"], "gpu_cap_seconds": CAP["gpu_min"] * 60, "cpu_cap_seconds": CAP["cpu_min"] * 60,
                   "new_free_generation_requests": requests, "request_cap": CAP["new_free_generation_requests"], "leases": batches},
        "significance_claim": False,
        "product_qualification": "NOT_ESTABLISHED",
        "limits": "Frozen-threshold research evaluation with one independent blinded reviewer per group. Not human gold, not a product gate, not a release.",
    }
    assert seconds["gpu"] <= CAP["gpu_min"] * 60 and seconds["cpu"] <= CAP["cpu_min"] * 60
    write_json(work / "d04-execution-result.json", result)
    print(json.dumps({key: result[key] for key in ("status", "requests", "direct_pass_vs_fusion", "donor_pass_vs_fusion_and_direct", "budget")}, sort_keys=True), flush=True)
    print(json.dumps({name: gates[name] for name in gates}, sort_keys=True), flush=True)


if __name__ == "__main__":
    {"packet": packet, "finalize": finalize}[sys.argv[1]](*sys.argv[2:])
