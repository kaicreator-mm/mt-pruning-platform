"""Aggregate exact D03 training/export evidence and matched-arm invariants."""
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from export import validate_steps


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return sha(path)


def verify(work):
    work = pathlib.Path(work)
    plan = load(work / "fit-plan.json")
    preflight = load(work / "preflight-result.json")
    assert preflight["status"] == "PASS" and preflight["plan_sha256"] == sha(work / "fit-plan.json")
    arms = {}
    for arm in ("direct", "donor"):
        result = load(work / arm / "result.json")
        export = load(work / arm / "export-result.json")
        native = load(work / arm / "native-result.json")
        assert result["status"] == "COMPLETE" and result["completed_updates"] == 11
        assert result["arm"] == export["arm"] == native["arm"] == arm
        assert result["preflight_sha256"] == sha(work / "preflight-result.json")
        assert export["training_result_sha256"] == sha(work / arm / "result.json")
        assert export["checkpoint_sha256"] == result["checkpoint_sha256"]
        assert native["export_result_sha256"] == sha(work / arm / "export-result.json")
        assert result["initial_hashes"] == preflight["initial_hashes"]
        assert result["target_hashes"] == preflight["target_hashes"]
        assert result["frozen_hashes"] == preflight["frozen_hashes"]
        terms = [json.loads(line) for line in (work / arm / "steps.jsonl").read_text().splitlines()]
        assert sha(work / arm / "steps.jsonl") == result["steps_sha256"]
        validate_steps(plan, terms, arm)
        assert export["status"] == "PHYSICAL_EXPORT_PENDING_NATIVE_VERIFY"
        assert native["status"] == "NATIVE_LOAD_PASS" and native["generation_requests"] == 0
        assert export["output_sha256"] == native["model_sha256"] and export["output_bytes"] == native["model_bytes"] == 11294002976
        assert export["targets"] == 336 and export["untouched"] == 430
        assert native["experts_per_layer"] == 64 and native["expert_layers"] == 47 and native["logical_layers"] == 48 and native["top_k"] == 8
        assert native["deployment_donor_dependency"] is False
        arms[arm] = {"result": result, "export": export, "native": native, "terms": terms}
    assert arms["direct"]["result"]["initial_hashes"] == arms["donor"]["result"]["initial_hashes"]
    for index in range(11):
        direct_rows = arms["direct"]["terms"][index]["rows"]
        donor_rows = arms["donor"]["terms"][index]["rows"]
        assert [row["id"] for row in direct_rows] == [row["id"] for row in donor_rows]
        assert [row["weight"] for row in direct_rows] == [row["weight"] for row in donor_rows] == [0.1] * 10
        assert arms["direct"]["terms"][index]["alpha"] == 0.0
        assert arms["donor"]["terms"][index]["alpha"] == plan["schedule"][index]["donor_alpha"]
    assert all(row["donor_extra_expert_calls"] == 0 for step in arms["direct"]["terms"] for row in step["rows"])
    assert all(row["donor_extra_expert_calls"] == 0 for step in arms["donor"]["terms"][-3:] for row in step["rows"])
    assert any(row["donor_extra_expert_calls"] > 0 for step in arms["donor"]["terms"][:8] for row in step["rows"])
    gpu_seconds = preflight["preflight_seconds"] + sum(arms[arm]["result"]["wall_seconds"] + arms[arm]["native"]["wall_seconds"] for arm in arms)
    cpu_seconds = plan.get("wall_seconds", 0.0) + sum(arms[arm]["export"]["wall_seconds"] for arm in arms)
    peak_vram = max([preflight["max_length"]["peak"]["peak_reserved_mib"]] + [arms[arm]["result"]["peak"]["peak_reserved_mib"] for arm in arms] + [arms[arm]["native"]["peak_vram_mib"] for arm in arms])
    assert gpu_seconds <= 240 * 60 and cpu_seconds <= 120 * 60 and peak_vram <= 16384
    result = {
        "schema": "R37.1-D03-EXECUTION-RESULT-v1",
        "status": "COMPLETE_MATCHED_TRAINING_AND_PHYSICAL_EXPORTS",
        "plan_sha256": sha(work / "fit-plan.json"),
        "preflight_sha256": sha(work / "preflight-result.json"),
        "direct": {
            "training_result_sha256": sha(work / "direct/result.json"),
            "checkpoint_sha256": arms["direct"]["result"]["checkpoint_sha256"],
            "export_result_sha256": sha(work / "direct/export-result.json"),
            "native_result_sha256": sha(work / "direct/native-result.json"),
            "model_sha256": arms["direct"]["export"]["output_sha256"],
            "model_bytes": arms["direct"]["export"]["output_bytes"],
            "changed_adapter_tensors": arms["direct"]["result"]["changed_adapter_tensors"],
            "wall_seconds": arms["direct"]["result"]["wall_seconds"],
        },
        "donor": {
            "training_result_sha256": sha(work / "donor/result.json"),
            "checkpoint_sha256": arms["donor"]["result"]["checkpoint_sha256"],
            "export_result_sha256": sha(work / "donor/export-result.json"),
            "native_result_sha256": sha(work / "donor/native-result.json"),
            "model_sha256": arms["donor"]["export"]["output_sha256"],
            "model_bytes": arms["donor"]["export"]["output_bytes"],
            "changed_adapter_tensors": arms["donor"]["result"]["changed_adapter_tensors"],
            "wall_seconds": arms["donor"]["result"]["wall_seconds"],
            "extra_expert_calls": arms["donor"]["result"]["donor_accounting"]["extra_expert_calls"],
            "expert_triple_loads": arms["donor"]["result"]["donor_accounting"]["expert_triple_loads"],
            "forward_calls": arms["donor"]["result"]["donor_accounting"]["forward_calls"],
            "donor_seconds": arms["donor"]["result"]["donor_accounting"]["donor_seconds"],
        },
        "initial_hashes_match": True,
        "trainable_tensors": 672,
        "trainable_parameters": 10076160,
        "untouched_tensors_per_arm": 430,
        "gpu_seconds": gpu_seconds,
        "gpu_minutes": gpu_seconds / 60,
        "cpu_seconds": cpu_seconds,
        "cpu_minutes": cpu_seconds / 60,
        "peak_vram_mib": peak_vram,
        "new_free_generation_requests": 0,
        "model_quality": "NOT_RUN",
        "d04_admission": "PENDING_NORMAL_D03_INDEPENDENT_ACCEPTANCE_INTEGRATION_AND_NATIVE_READBACK",
        "limits": "Actual fit-only matched training and physical/native exports. No translation quality, product qualification or D04 result."
    }
    write(work / "d03-execution-result.json", result)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    verify(*sys.argv[1:2])
