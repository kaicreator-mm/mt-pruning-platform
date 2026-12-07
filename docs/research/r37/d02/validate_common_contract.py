"""Mechanical R37.1 common-contract validation; no semantic re-review or model execution."""
import collections
import copy
import hashlib
import json
import pathlib
import subprocess
import sys

FIT_SHA = "34f06d493aa2cfbfc733974a4d15db1f8f2f33ae0ddc7b8489a5023cfb647a37"
PANEL_SHA = "daa1595d7ccea6ea2ba548aafcf09d702d1ae59c6a5cd10982b9e679b7294119"
REQUEST_SHA = "d7ada97740674b58aac9aaa75709915e66df156ebd7af16c32cdf0957921e2e4"
DELTA_SHA = "e5823b4ccacae4b198d153d03fbb789d7bffdf54476568cc34c1db18510fe489"
OLD_PANEL_SHA = "2cf1ef9297fd0978e1c0077c355d42add390d967a2fa4200569c63f930c527ca"
ALPHA = [0.5, 0.4375, 0.375, 0.3125, 0.25, 0.1875, 0.125, 0.0625, 0.0, 0.0, 0.0]
FIT_PATH = "docs/research/r37/d02/conditional-fit-binding.json"
PANEL_PATH = "docs/research/r37/d02/evaluation-panel.json"
REQUEST_PATH = "docs/research/r37/d02/request-spec.json"
CONTRACT_PATH = "docs/research/r37/d02/common-research-contract.json"
DELTA_PATH = "docs/research/r37/r37.1/qualification-delta.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def tracked(root, path):
    try:
        subprocess.check_output(["git", "-C", str(root), "ls-files", "--error-unmatch", path], stderr=subprocess.DEVNULL)
        return True
    except subprocess.CalledProcessError:
        return False


def read_artifact(root, path, ref=None):
    if ref is not None or tracked(root, path):
        return git(root, "show", f"{ref or 'HEAD'}:{path}")
    return (root / path).read_bytes()


def load_json(root, path, ref=None):
    return json.loads(read_artifact(root, path, ref).decode("utf-8"))


def validate_fit(fit):
    rows = fit["conditional_selected"]
    assert len(rows) == 110
    assert len({row["id"] for row in rows}) == 110
    directions = collections.Counter(row["direction"] for row in rows)
    assert directions == {"zh-my": 55, "my-zh": 55}, directions
    kinds = collections.Counter(row["target_kind"] for row in rows)
    assert kinds == {"ALT_HUMAN_REFERENCE": 54, "LOCAL_K128_ALT_DISTILLATION": 56}, kinds
    assert fit["groups_per_direction"] == 55
    assert fit["sequences_per_arm"] == 110
    assert fit["tokens_per_arm"] == 21157
    assert fit["updates"] == 11 and fit["pure_updates"] == 3
    assert fit["max_length"] == 253 and fit["max_response"] == 200
    assert max(row["tokens"] for row in rows) == 253
    assert max(row["response_tokens"] for row in rows) == 200
    assert sum(row["tokens"] for row in rows) == 21157
    by_id = {row["id"]: row for row in rows}
    steps = fit["steps"]
    assert len(steps) == 11
    used = []
    for index, step in enumerate(steps):
        assert step["update"] == index
        assert step["direct_alpha"] == 0.0
        assert step["donor_alpha"] == ALPHA[index]
        assert len(step["ids"]) == 10 and len(set(step["ids"])) == 10
        assert step["weights"] == [0.1] * 10
        step_directions = collections.Counter(by_id[row_id]["direction"] for row_id in step["ids"])
        assert step_directions == {"zh-my": 5, "my-zh": 5}, step_directions
        assert step["tokens"] == sum(by_id[row_id]["tokens"] for row_id in step["ids"])
        for direction in ("zh-my", "my-zh"):
            expected = sum(by_id[row_id]["response_tokens"] for row_id in step["ids"] if by_id[row_id]["direction"] == direction)
            assert step["response_tokens"][direction] == expected
        used.extend(step["ids"])
    assert len(used) == len(set(used)) == 110 and set(used) == set(by_id)
    assert sum(step["tokens"] for step in steps) == 21157
    for direction in ("zh-my", "my-zh"):
        assert sum(step["response_tokens"][direction] for step in steps) == fit["response_tokens"][direction]
    assert fit["response_tokens"] == {"my-zh": 906, "zh-my": 7579}
    optimizer = fit["proposed_optimizer"]
    assert optimizer == {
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
    return rows


def validate_panel(rows):
    assert len(rows) == 96
    assert len({row["id"] for row in rows}) == 96
    assert len({row["article"] for row in rows}) == 96
    assert len({row["source_sha256"] for row in rows}) == 96
    assert len({row["request_sha256"] for row in rows}) == 96
    counts = collections.Counter(row["role"] for row in rows)
    assert counts == {"fresh_my-zh": 32, "fresh_zh-my": 32, "retention_my-zh": 16, "retention_zh-my": 16}, counts
    for row in rows:
        assert row["role"] == ("retention_" if row["role"].startswith("retention") else "fresh_") + row["direction"]
        assert 43 <= row["prompt_tokens"] <= 600
        assert row["prompt_tokens"] + 640 <= 2048
        for field in ("source_sha256", "reference_sha256", "prompt_text_sha256", "prompt_token_sha256", "request_sha256"):
            assert len(row[field]) == 64 and all(c in "0123456789abcdef" for c in row[field])
    assert min(row["prompt_tokens"] for row in rows) == 43
    assert max(row["prompt_tokens"] for row in rows) == 600
    ids = {row["id"] for row in rows}
    assert {"SNT.252300.10831", "SNT.232638.17517"} <= ids
    return rows


def validate_request(request):
    expected = {
        "cache_prompt": False,
        "dry_multiplier": 0.0,
        "dynatemp_range": 0.0,
        "frequency_penalty": 0.0,
        "ignore_eos": False,
        "min_p": 0.0,
        "mirostat": 0,
        "n_predict": 640,
        "presence_penalty": 0.0,
        "repeat_last_n": 0,
        "repeat_penalty": 1.0,
        "return_tokens": True,
        "seed": 0,
        "stop": [],
        "stream": False,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "xtc_probability": 0.0,
    }
    assert request == expected, request
    return request


def validate_contract_static(contract):
    assert contract["schema"] == contract["contract_id"] == "R37.1-COMMON-RESEARCH-CONTRACT-v1"
    assert contract["status"] == "FROZEN_RESEARCH_ONLY"
    assert contract["integration_base"] == "165b52d3e8b35d153f225f2b6abee9cb5d2b107b"
    assert contract["artifacts"]["evaluation_panel"]["sha256"] == PANEL_SHA
    assert contract["artifacts"]["evaluation_panel"]["rejected_interim_sha256"] == OLD_PANEL_SHA
    assert PANEL_SHA != OLD_PANEL_SHA
    assert contract["artifacts"]["fit_binding"]["sha256"] == FIT_SHA
    assert contract["artifacts"]["request_spec"]["sha256"] == REQUEST_SHA
    assert contract["authorities"]["delta_sha256"] == DELTA_SHA
    assert contract["authorities"]["formal_product_qualification"] == "NOT_ESTABLISHED"
    student = contract["models"]["student"]
    assert student["sha256"] == "a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
    assert student["bytes"] == 11294002976 and student["tensors"] == 766
    assert student["experts_per_moe_layer"] == 64 and student["top_k"] == 8 and student["logical_layers"] == 48
    assert contract["models"]["teacher"]["frozen"] is True
    assert contract["models"]["teacher"]["deployment_dependency"] is False
    assert contract["models"]["mask"]["sha256"] == "b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3"
    assert contract["training"]["alpha_schedule"] == ALPHA
    assert contract["training"]["direct_alpha_schedule"] == [0.0] * 11
    assert contract["training"]["pure_final_updates"] == 3
    assert contract["training"]["technical_repairs_max"] == 1
    assert contract["training"]["seed"] == 127
    adapter = contract["training"]["adapter"]
    assert adapter["rank"] == 8 and adapter["scale"] == 2.0
    assert adapter["expected_trainable_tensors"] == 672 and adapter["expected_trainable_parameters"] == 10076160
    optimizer = contract["training"]["optimizer"]
    assert optimizer["name"] == "AdamW" and optimizer["lr"] == 0.00005
    assert optimizer["betas"] == [0.9, 0.999] and optimizer["eps"] == 1e-8 and optimizer["weight_decay"] == 0.01
    assert optimizer["amsgrad"] is False and optimizer["maximize"] is False
    assert optimizer["foreach"] is None and optimizer["fused"] is None
    assert contract["donor"]["layer"] == 15
    assert contract["donor"]["max_extra_deleted_expert_calls_per_token_per_forward"] == 8
    assert contract["donor"]["original_teacher_weights_without_renormalization"] is True
    assert contract["donor"]["teacher_or_donor_resident_at_deployment"] is False
    assert contract["preflight"]["max_phases"] == 8 and contract["preflight"]["fit_data_only"] is True
    assert len(contract["preflight"]["required"]) == 8
    assert contract["preflight"]["parity_tolerance"] == {"rtol": 0.0, "atol": 0.0}
    assert contract["export"]["output_bytes"] == 11294002976
    assert contract["export"]["required_tensor_counts"] == {"total": 766, "modified_targets": 336, "untouched": 430}
    evaluation = contract["evaluation"]
    assert evaluation["metric"]["package"] == "sacrebleu2.6.0"
    assert evaluation["metric"]["char_order"] == 6 and evaluation["metric"]["word_order"] == 2 and evaluation["metric"]["beta"] == 2
    assert evaluation["paired_bootstrap"]["resamples"] == 2000 and evaluation["paired_bootstrap"]["seed"] == 127
    assert evaluation["paired_bootstrap"]["significance_claim"] is False
    assert evaluation["resource_gate"]["peak_vram_mib_max"] == 16384
    assert evaluation["resource_gate"]["deployment_bytes_max"] == 11294002976
    assert evaluation["resource_gate"]["decode_tokens_per_second_min_relative"] == 0.95
    assert evaluation["resource_gate"]["prefill_ms_per_token_max_relative"] == 1.10
    request = dict(evaluation["request"])
    context = request.pop("context")
    greedy = request.pop("greedy")
    assert context == 2048 and greedy is True
    validate_request(request)
    assert contract["budgets"]["D03"] == {"cpu_min": 120, "gpu_min": 240, "new_free_generation_requests": 0, "preflight_max": 8, "training_arms": 2}
    assert contract["budgets"]["D04"] == {"cpu_min": 30, "gpu_min": 60, "new_free_generation_requests": 294, "arms": 3}
    assert contract["budgets"]["gpu_lease_minutes_max"] == 45
    assert contract["budgets"]["disk_free_hard_floor_bytes"] == 12 * 1024**3
    assert len(contract["runtime"]["native"]["hashes"]) == 9
    assert contract["runtime"]["evaluation"]["required_tokenizer_versions"] == {"transformers": "5.12.1", "tokenizers": "0.22.2", "numpy": "2.2.6"}
    assert contract["runtime"]["evaluation"]["metric_versions"] == {"sacrebleu": "2.6.0", "numpy": "2.2.6"}


def validate_all(root, ref=None):
    root = pathlib.Path(root).resolve()
    fit_bytes = read_artifact(root, FIT_PATH, ref)
    panel_bytes = read_artifact(root, PANEL_PATH, ref)
    request_bytes = read_artifact(root, REQUEST_PATH, ref)
    contract_bytes = read_artifact(root, CONTRACT_PATH, ref)
    delta_bytes = read_artifact(root, DELTA_PATH, ref)
    assert sha(fit_bytes) == FIT_SHA, sha(fit_bytes)
    assert sha(panel_bytes) == PANEL_SHA, sha(panel_bytes)
    assert sha(request_bytes) == REQUEST_SHA, sha(request_bytes)
    assert sha(delta_bytes) == DELTA_SHA, sha(delta_bytes)
    fit = json.loads(fit_bytes)
    panel = json.loads(panel_bytes)
    request = json.loads(request_bytes)
    contract = json.loads(contract_bytes)
    fit_rows = validate_fit(fit)
    panel_rows = validate_panel(panel)
    validate_request(request)
    validate_contract_static(contract)
    assert not {row["article"] for row in fit_rows} & {row["article"] for row in panel_rows}
    assert not {row["id"] for row in fit_rows} & {row["id"] for row in panel_rows}
    requirements_blob = git(root, "rev-parse", f"{ref or 'HEAD'}:requirements.txt").decode().strip()
    assert requirements_blob == "dcfd2fd26d80f339f879e9e00bd3083196c6925d", requirements_blob
    return {
        "status": "PASS",
        "contract_id": contract["contract_id"],
        "common_contract_sha256": sha(contract_bytes),
        "fit_binding_sha256": sha(fit_bytes),
        "evaluation_panel_sha256": sha(panel_bytes),
        "request_spec_sha256": sha(request_bytes),
        "qualification_delta_sha256": sha(delta_bytes),
        "requirements_git_blob": requirements_blob,
        "fit_rows": 110,
        "fit_per_direction": {"zh-my": 55, "my-zh": 55},
        "tokens_per_arm": 21157,
        "updates_per_arm": 11,
        "evaluation_groups": 96,
        "requests_per_model": 98,
        "total_requests": 294,
        "trainable_tensors": 672,
        "trainable_parameters": 10076160,
        "model_bytes": 11294002976,
        "semantic_review": "NOT_RUN_EXISTING_INDEPENDENT_ACCEPTANCE_CONSUMED",
        "model_execution": "NOT_RUN",
        "provider_ci": "NOT_RUN",
        "product_qualification": "NOT_ESTABLISHED"
    }


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    ref = sys.argv[2] if len(sys.argv) > 2 else None
    result = validate_all(root, ref)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    print("COMMON_CONTRACT_SHA256=" + result["common_contract_sha256"])
    print("D02_MECHANICAL_GATE=PASS")


if __name__ == "__main__":
    main()
