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
CONTRACT_SHA = "9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc"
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
    if ref is not None:
        return git(root, "show", f"{ref}:{path}")
    raw = (root / path).read_bytes()
    if tracked(root, path):
        # These are LF-canonical text artifacts; Windows worktrees may expose CRLF.
        return raw.replace(b"\r\n", b"\n")
    return raw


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


def _validate_contract_static(contract):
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
    assert contract["authorities"]["q02"] == "ORIGINAL_PRIVATE_CUSTODY_AND_QUALIFIED_HUMAN_GATE_UNCHANGED"
    assert contract["artifacts"]["corpus"]["sha256"] == "05f7b31b517d4c4e074bb7fb57277758c0e3e15d1ad9cfc5727e9bce79b07bbd"
    assert contract["artifacts"]["requirements"]["git_blob"] == "dcfd2fd26d80f339f879e9e00bd3083196c6925d"
    data = contract["data"]
    assert data["fit"] == {
        "research_eligible": 110,
        "per_direction": {"zh-my": 55, "my-zh": 55},
        "target_kinds": {"ALT_HUMAN_REFERENCE": 54, "LOCAL_K128_ALT_DISTILLATION": 56},
        "human_gold": False,
        "source_weight": 0.1,
        "sequences_per_arm": 110,
        "tokens_per_arm": 21157,
        "response_tokens": {"zh-my": 7579, "my-zh": 906, "total": 8485},
        "max_sequence_tokens": 253,
        "max_response_tokens": 200,
        "updates_per_arm": 11,
        "microbatch": 1,
        "gradient_accumulation": 10,
        "rows_per_update_per_direction": 5,
        "schedule_ref": "artifacts.fit_binding.steps; exact IDs, order and per-source weights are inherited without reordering",
    }
    assert data["evaluation"] == {
        "unique_groups": 96,
        "fresh_per_direction": 32,
        "retention_per_direction": 16,
        "fixed_repeat_ids": ["SNT.252300.10831", "SNT.232638.17517"],
        "requests_per_model": 98,
        "models": ["fusion", "direct", "donor_withdrawn"],
        "total_requests": 294,
        "output_feedback_forbidden": True,
        "roles_disjoint_from_fit_and_n01": True,
        "reconciliation_receipt": "#48/7491526799",
    }
    assert data["forbidden_sources"] == ["native200", "#13", "N01 eligibility/challenge/exposure groups", "held outputs", "future target/reference retrieval"]
    student = contract["models"]["student"]
    assert student["sha256"] == "a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170"
    assert student["bytes"] == 11294002976 and student["tensors"] == 766
    assert student["experts_per_moe_layer"] == 64 and student["top_k"] == 8 and student["logical_layers"] == 48
    assert contract["models"]["teacher"]["frozen"] is True
    assert contract["models"]["teacher"]["deployment_dependency"] is False
    assert contract["models"]["teacher"]["sha256"] == "5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619"
    assert contract["models"]["teacher"]["bytes"] == 18236702240
    assert contract["models"]["mask"]["sha256"] == "b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3"
    tokenizer = contract["models"]["tokenizer"]
    assert tokenizer["snapshot"] == "08ae9acea91abe265c6236e757e49d8851e1ce06"
    assert tokenizer["tokenizer_json_sha256"] == "ad96ef9f641b79bb63807bea87cecf1dd0534325b463dad44cccbb3d0c571db7"
    assert tokenizer["tokenizer_config_sha256"] == "3b5adc69f617f4999e636a53f0024aaded19d0b1830d2c8b4ac43b7af044fd7f"
    assert tokenizer["corpus_py_sha256"] == "5d536eaa8cd5e1a1b6798dbc89469349033ede228b083f88ef0bbd95b1c3d183"
    assert tokenizer["vocab_size"] == 120832 and tokenizer["eos_token"] == 120025
    assert tokenizer["actual_freeze_validation"] == {"job": "job_01M98VRRQG00NQ6JEDXTHVVTTV", "exit_code": 0, "transformers": "5.12.1", "tokenizers": "0.22.2", "numpy": "2.2.6"}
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
    training = contract["training"]
    assert training["arms"] == ["direct_alpha_zero", "donor_withdrawal"]
    assert training["same_initialization_required"] is True
    assert training["gradient_clipping_global_norm"] == 1.0
    assert training["loss"] == "For each row, full response-token mean cross entropy over the complete untruncated response, multiplied by 0.1; backward per row in frozen order. Equal source weight, five rows per direction per update; log per-direction token counts and gradient norms."
    assert training["zero_grad"] == "set_to_none before every update; frozen buffer identity and _version must remain unchanged"
    assert "cannot depend on evaluation output" in training["checkpoint"]
    runtime = contract["runtime"]
    assert runtime["training"]["python"] == "3.10.20 conda-forge GCC 14.3.0"
    assert runtime["training"]["torch"] == "2.5.1+cu121" and runtime["training"]["cuda_runtime"] == "12.1"
    assert runtime["training"]["numpy"] == "2.2.6"
    assert runtime["training"]["base_sources"] == {
        "scripts/r32-recovery/i61_gguf_model.py": "a432080fcd56e76435f8d69edf62044aa75e618c39b15a5e42bfd1f83359dd35",
        "scripts/r32-recovery/i60_gguf_linear.py": "f36d237e38492f80fa64632998bc81aa0582f37cfb9e589c0f55fabfb28ba7c6",
        "docs/research/r37/d01/i61_donor_bridge.py": "f5faa6f6269f6fabc3b8f35eecd7bddb52d0c0554ba61ba7323c03e18033682d",
        "docs/research/r37/d01/detached_donor.py": "5a2e4ae59fbb8d243531b157e52a02db5cffe8ae9fdcb334137f2f3372534b61",
    }
    assert runtime["training"]["generated_donor_source_expected_sha256"] == "a587a7fe1d89b3d8eafe2aeb872452c75b84cb3e6a9a47fc6987c8908c696ae6"
    assert "must bind the exact new trainer/preflight/exporter" in runtime["training"]["d03_implementation_binding"]
    assert runtime["native"]["profile"] == {"context": 2048, "batch": 512, "n_cpu_moe": 0, "extra_args": []}
    assert contract["donor"]["layer"] == 15
    assert contract["donor"]["max_extra_deleted_expert_calls_per_token_per_forward"] == 8
    assert contract["donor"]["original_teacher_weights_without_renormalization"] is True
    assert contract["donor"]["teacher_or_donor_resident_at_deployment"] is False
    assert contract["donor"]["teacher_training"] is False
    assert contract["donor"]["formula"] == "student_routed + alpha * stopgrad(deleted_teacher_weighted_output(current_student_h))"
    assert contract["donor"]["teacher_top_k"] == 8
    assert contract["donor"]["kept_expert_ids_from_mask"] is True
    assert contract["donor"]["planned_accounting_from_fit"] == {"active_tokens": 15305, "active_chunks": 995, "max_extra_expert_calls_one_forward": 122440, "max_dequantized_expert_triples_one_forward": 63680, "max_extra_macs_one_forward": 577744404480}
    assert set(contract["donor"]["actual_accounting_required"]) == {"current student h hashes", "teacher route/expert calls", "donor output hashes", "alpha", "checkpoint recomputation identity", "per-direction losses/gradients", "extra wall time and memory"}
    assert contract["preflight"]["max_phases"] == 8 and contract["preflight"]["fit_data_only"] is True
    assert contract["preflight"]["evaluation_data_forbidden"] is True
    assert len(contract["preflight"]["required"]) == 8
    assert {item["name"] for item in contract["preflight"]["required"]} == {"identity", "alpha_zero_parity", "actual_l15_donor", "current_state_recompute", "checkpoint_recompute", "finite_gradient_update", "max_length_resources", "total_budget"}
    assert contract["preflight"]["parity_tolerance"] == {"rtol": 0.0, "atol": 0.0}
    assert contract["preflight"]["provider_relative_error_max"] == 0.0001
    assert contract["preflight"]["router_weight_delta_max"] == 0.005
    assert contract["preflight"]["native_bridge_relative_error_max"] == 0.15
    assert set(contract["preflight"]["stop_conditions"]) == {"any identity mismatch", "provider call at alpha0", "nonfinite output or gradient", "parity or checkpoint mismatch", "unauthorized tensor change", "resource/budget overrun", "more than one technical repair", "any evaluation-driven training change"}
    assert contract["export"]["output_bytes"] == 11294002976
    assert contract["export"]["required_tensor_counts"] == {"total": 766, "modified_targets": 336, "untouched": 430}
    assert "signed-zero" in contract["export"]["method"] and "no adapter-only" in contract["export"]["method"]
    assert contract["export"]["required"] == ["native runtime loads exported model", "64 experts per MoE layer", "48 logical layers and Top8", "no deployment donor/K128/cache/sidecar dependency", "all unauthorized tensor payloads identical", "exact model SHA256 and training/checkpoint/export receipts", "actual output bytes equal frozen student bytes"]
    evaluation = contract["evaluation"]
    assert evaluation["metric"] == {
        "name": "corpus chrF++",
        "package": "sacrebleu2.6.0",
        "char_order": 6,
        "word_order": 2,
        "beta": 2,
        "lowercase": False,
        "whitespace": False,
        "eps_smoothing": False,
        "groups": ["fresh_zh-my", "fresh_my-zh", "retention_zh-my", "retention_my-zh"],
    }
    assert evaluation["paired_bootstrap"] == {
        "algorithm": "Python random.Random(127) reset independently for each role/direction/comparison; 2000 resamples with replacement of n paired source-group indices; recompute corpus chrF++ for candidate and control on identical indices and take delta",
        "resamples": 2000,
        "seed": 127,
        "quantiles": [0.025, 0.975],
        "numpy": "2.2.6 linear",
        "significance_claim": False,
    }
    assert evaluation["comparisons"] == ["direct versus Fusion", "donor_withdrawn versus Fusion", "donor_withdrawn versus direct"]
    assert evaluation["gain_gate"] == "For every applicable comparison, both direction deltas >=0 and at least one direction delta >=1 chrF++; direct is separately registered versus Fusion and donor must additionally pass versus direct."
    assert evaluation["retention_gate"] == "Retention chrF++ is nondecreasing in each direction for every applicable anchor/matched-control comparison."
    assert evaluation["semantic_gate"] == "Independent blinded source-fact and output review; no new serious fact/entity/quantity/unit/role/negation error, material regression, new truncation, abnormal EOS or unresolved HOLD."
    assert evaluation["actual_measurements_required"] == ["per-role/direction corpus scores and paired deltas/CI", "raw outputs and exact repeats", "EOS/finish/truncation", "throughput/prefill/VRAM/model bytes", "independent blinded source-fact verdicts"]
    assert evaluation["post_output_changes_forbidden"] == ["sample/checkpoint selection", "metric or threshold change", "training plan change", "output reuse for training/tuning"]
    assert evaluation["resource_gate"] == {"decode_tokens_per_second_min_relative": 0.95, "prefill_ms_per_token_max_relative": 1.10, "peak_vram_mib_max": 16384, "deployment_bytes_max": 11294002976}
    request = dict(evaluation["request"])
    context = request.pop("context")
    greedy = request.pop("greedy")
    assert context == 2048 and greedy is True
    validate_request(request)
    assert contract["budgets"]["D02"] == {"cpu_min": 30, "gpu_min": 0, "new_free_generation_requests": 0}
    assert contract["budgets"]["D03"] == {"cpu_min": 120, "gpu_min": 240, "new_free_generation_requests": 0, "preflight_max": 8, "training_arms": 2}
    assert contract["budgets"]["D04"] == {"cpu_min": 30, "gpu_min": 60, "new_free_generation_requests": 294, "arm_max": 3}
    assert "arms" not in contract["budgets"]["D04"]
    assert contract["budgets"]["gpu_lease_minutes_max"] == 45
    assert contract["budgets"]["cpu_source_host_lease_minutes_max"] == 30
    assert contract["budgets"]["disk_free_hard_floor_bytes"] == 12 * 1024**3
    assert contract["budgets"]["disk_free_management_fraction"] == 0.15
    assert contract["budgets"]["persistent_evidence"] == "/home/cc/.cache/mt-pruning/r37-d03-* and /home/cc/.cache/mt-pruning/r37-d04-*; never /tmp-only or aliyun-sg temporary storage"
    assert len(contract["runtime"]["native"]["hashes"]) == 9
    assert contract["runtime"]["evaluation"]["required_tokenizer_versions"] == {"transformers": "5.12.1", "tokenizers": "0.22.2", "numpy": "2.2.6"}
    assert contract["runtime"]["evaluation"]["metric_versions"] == {"sacrebleu": "2.6.0", "numpy": "2.2.6"}
    assert "Before first output" in contract["runtime"]["evaluation"]["compatibility_gate"]
    assert "never silently substitute" in contract["runtime"]["evaluation"]["compatibility_gate"]


def validate_contract_static(contract):
    try:
        _validate_contract_static(contract)
    except KeyError as error:
        raise AssertionError(f"missing frozen contract field: {error}") from error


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
    assert sha(contract_bytes) == CONTRACT_SHA, sha(contract_bytes)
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
