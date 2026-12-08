"""Unit tests for the D04 scoring, journal and blinded-review logic (no model, no GPU)."""
import ast
import json
import pathlib
import shutil
import random
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import generate
import prepare
import review
import score


def make_review_work(directory):
    """One row per role; three arms whose outputs are told apart by text."""
    work = pathlib.Path(directory)
    references = {f"SNT.{role}": {"source": f"source {role}", "reference": f"reference {role}", "role": role, "direction": role.split("_")[1]} for role in review.ROLES}
    (work / "references.json").write_text(json.dumps(references), encoding="utf-8")
    for arm in review.ARMS:
        (work / arm).mkdir()
        rows = [{"id": row_id, "repeat": False, "text": f"output {arm} {row_id}", "stop_type": "eos", "tokens": list(range(20))} for row_id in references]
        (work / arm / "runs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return work, references


def write_verdicts(work, judged):
    """judged: {(arm, row_id): {adequate, serious, hold}} -> one verdict file per role using the secret labels."""
    mapping = review.blinding(work)
    for role in review.ROLES:
        row_id = f"SNT.{role}"
        rows = {"role": role, "group": role, "rows": [{"id": row_id, "outputs": {mapping[role][arm]: judged[(arm, row_id)] for arm in review.ARMS}}]}
        (work / "review" / f"{role}-verdict.json").write_text(json.dumps(rows), encoding="utf-8")
    return mapping


class ReviewTests(unittest.TestCase):
    def clean(self, arm, row_id):
        return (arm, row_id), {"adequate": True, "serious": [], "hold": False}

    def test_blinding_is_a_bijection_per_role_and_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            work, _ = make_review_work(directory)
            first = review.blinding(work)
            self.assertEqual(first, review.blinding(work))
            for role in review.ROLES:
                self.assertEqual(sorted(first[role]), sorted(review.ARMS))
                self.assertEqual(sorted(first[role].values()), ["M1", "M2", "M3"])

    def test_semantic_gate_counts_each_rule(self):
        with tempfile.TemporaryDirectory() as directory:
            work, _ = make_review_work(directory)
            judged = dict(self.clean(arm, f"SNT.{role}") for arm in review.ARMS for role in review.ROLES)
            direct = work / "direct" / "runs.jsonl"
            rows = [json.loads(line) for line in direct.read_text(encoding="utf-8").splitlines()]
            rows[0].update(text="wrong name output", stop_type="limit")
            direct.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            judged[("direct", "SNT.fresh_zh-my")] = {"adequate": False, "serious": ["entity"], "hold": False}
            judged[("donor", "SNT.fresh_my-zh")] = {"adequate": False, "serious": [], "hold": False}
            donor = work / "donor" / "runs.jsonl"
            rows = [json.loads(line) for line in donor.read_text(encoding="utf-8").splitlines()]
            rows[2].update(text="different output under hold")
            donor.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            judged[("donor", "SNT.retention_zh-my")] = {"adequate": True, "serious": [], "hold": True}
            write_verdicts(work, judged)
            gate, _ = review.semantic(work)
            self.assertEqual(gate["direct_vs_fusion"]["new_serious_error_rows"], ["SNT.fresh_zh-my"])
            self.assertEqual(gate["direct_vs_fusion"]["new_truncation_rows"], ["SNT.fresh_zh-my"])
            self.assertFalse(gate["direct_vs_fusion"]["pass"])
            self.assertEqual(gate["donor_vs_fusion"]["material_regression_rows"], ["SNT.fresh_my-zh"])
            self.assertEqual(gate["donor_vs_fusion"]["unresolved_hold_rows"], ["SNT.retention_zh-my"])
            self.assertEqual(gate["donor_vs_fusion"]["new_serious_error_rows"], [])
            self.assertEqual(gate["donor_vs_direct"]["material_regression_rows"], ["SNT.fresh_my-zh"])
            self.assertEqual(gate["donor_vs_direct"]["unresolved_hold_rows"], ["SNT.retention_zh-my"])

    def test_identical_arms_pass_the_semantic_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            work, _ = make_review_work(directory)
            for arm in ("direct", "donor"):
                (work / arm / "runs.jsonl").write_bytes((work / "fusion" / "runs.jsonl").read_bytes())
            write_verdicts(work, dict(self.clean(arm, f"SNT.{role}") for arm in review.ARMS for role in review.ROLES))
            gate, _ = review.semantic(work)
            self.assertTrue(all(item["pass"] for item in gate.values()))

    def test_hold_on_identical_outputs_is_not_unresolved(self):
        with tempfile.TemporaryDirectory() as directory:
            work, _ = make_review_work(directory)
            (work / "direct" / "runs.jsonl").write_bytes((work / "fusion" / "runs.jsonl").read_bytes())
            judged = dict(self.clean(arm, f"SNT.{role}") for arm in review.ARMS for role in review.ROLES)
            judged[("fusion", "SNT.fresh_my-zh")] = {"adequate": True, "serious": [], "hold": True}
            write_verdicts(work, judged)
            gate, _ = review.semantic(work)
            self.assertEqual(gate["direct_vs_fusion"]["unresolved_hold_rows"], [])

    def test_verdict_validation_rejects_unknown_category_and_missing_label(self):
        with tempfile.TemporaryDirectory() as directory:
            work, _ = make_review_work(directory)
            judged = dict(self.clean(arm, f"SNT.{role}") for arm in review.ARMS for role in review.ROLES)
            judged[("direct", "SNT.fresh_my-zh")] = {"adequate": False, "serious": ["style"], "hold": False}
            write_verdicts(work, judged)
            with self.assertRaises(AssertionError):
                review.semantic(work)
            path = work / "review" / "fresh_zh-my-verdict.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            del data["rows"][0]["outputs"]["M1"]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(AssertionError):
                review.verdicts(work, "fresh_zh-my")

    def test_packet_uses_labels_only(self):
        with tempfile.TemporaryDirectory() as directory:
            work, _ = make_review_work(directory)
            review.packet(work, "fresh_zh-my")
            text = (work / "review" / "fresh_zh-my-packet.md").read_text(encoding="utf-8")
            mapping = review.blinding(work)["fresh_zh-my"]
            for label in ("M1", "M2", "M3"):
                self.assertIn(f"{label}:", text)
                arm = next(name for name, code in mapping.items() if code == label)
                self.assertIn(f"{label}:\noutput {arm} SNT.fresh_zh-my", text)
            self.assertEqual(text.count("## Row 1"), 1)
            with self.assertRaises(FileExistsError):
                review.packet(work, "fresh_zh-my")


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.chrf = score.metric()
        self.refs = ["Our manager will submit the report before the end of the month.", "Each envelope contains twenty banknotes."]
        self.control = ["The manager will submit the report before the end of the month.", "Each envelope contains twenty banknotes."]
        self.candidate = ["Our manager shall submit the report before the end of the month.", "Every envelope contains twenty banknotes."]

    def test_statistics_sum_equals_corpus_score(self):
        stats = score.corpus_stats(self.chrf, self.control, self.refs)
        self.assertEqual(score.score_from_stats(self.chrf, stats), self.chrf.corpus_score(self.control, [self.refs]).score)
        self.assertEqual(stats.shape[0], 2)
        self.assertTrue((stats >= 0).all())

    def test_resampled_statistics_equal_literal_corpus_score(self):
        control, candidate = score.corpus_stats(self.chrf, self.control, self.refs), score.corpus_stats(self.chrf, self.candidate, self.refs)
        score.exact_recomputation_check(self.chrf, self.control, self.candidate, self.refs, control, candidate)

    def test_bootstrap_is_deterministic_and_contract_drawn(self):
        control, candidate = score.corpus_stats(self.chrf, self.control, self.refs), score.corpus_stats(self.chrf, self.candidate, self.refs)
        first = score.paired_bootstrap(self.chrf, control, candidate, 200, 127)
        second = score.paired_bootstrap(self.chrf, control, candidate, 200, 127)
        self.assertEqual(first, second)
        self.assertEqual(first["resamples"], 200)
        self.assertLessEqual(first["ci95_low"], first["ci95_high"])
        self.assertEqual(first["delta"], self.chrf.corpus_score(self.candidate, [self.refs]).score - self.chrf.corpus_score(self.control, [self.refs]).score)
        # Reproduce the frozen draw independently: same seed, n indices with replacement per resample.
        rng = random.Random(127)
        expected = []
        for _ in range(200):
            index = rng.choices(range(2), k=2)
            expected.append(score.score_from_stats(self.chrf, candidate[index]) - score.score_from_stats(self.chrf, control[index]))
        self.assertEqual(first["ci95_low"], float(score.np.percentile(expected, 2.5, method="linear")))
        self.assertEqual(first["ci95_high"], float(score.np.percentile(expected, 97.5, method="linear")))

    def test_identical_arms_give_zero_delta_and_interval(self):
        stats = score.corpus_stats(self.chrf, self.control, self.refs)
        boot = score.paired_bootstrap(self.chrf, stats, stats, 50, 127)
        self.assertEqual((boot["delta"], boot["ci95_low"], boot["ci95_high"]), (0.0, 0.0, 0.0))

    def test_seed_reset_per_comparison(self):
        stats = score.corpus_stats(self.chrf, self.control, self.refs)
        self.assertEqual(score.paired_bootstrap(self.chrf, stats, stats, 10, 127), score.paired_bootstrap(self.chrf, stats, stats, 10, 127))


class GateTests(unittest.TestCase):
    def test_gain_gate(self):
        self.assertTrue(score.gain_gate({"zh-my": 0.5, "my-zh": 1.2}))
        self.assertFalse(score.gain_gate({"zh-my": -0.1, "my-zh": 3.0}))
        self.assertFalse(score.gain_gate({"zh-my": 0.9, "my-zh": 0.9}))
        self.assertTrue(score.gain_gate({"zh-my": 0.0, "my-zh": 1.0}))

    def test_nondecreasing(self):
        self.assertTrue(score.nondecreasing({"zh-my": 0.0, "my-zh": 0.3}))
        self.assertFalse(score.nondecreasing({"zh-my": -1e-9, "my-zh": 5.0}))

    def test_output_flags(self):
        base = {"stop_type": "eos", "truncated": False, "text": "abc", "tokens": [1, 2, 3]}
        self.assertEqual(score.output_flags(base), [])
        self.assertEqual(score.output_flags({**base, "stop_type": "limit"}), ["finish_limit"])
        self.assertEqual(score.output_flags({**base, "truncated": True}), ["prompt_truncated"])
        self.assertEqual(score.output_flags({**base, "text": "  "}), ["empty"])
        self.assertEqual(score.output_flags({**base, "tokens": [7] * 20}), ["degenerate_repetition"])


class PrepareTests(unittest.TestCase):
    def frozen(self):
        path = contract_path()
        contract = json.loads(path.read_text(encoding="utf-8"))
        spec = json.loads((path.parent / "request-spec.json").read_text(encoding="utf-8"))
        return spec, contract["evaluation"]["request"]

    def test_frozen_request_spec_is_the_body_of_the_contract_request(self):
        spec, request = self.frozen()
        self.assertTrue(prepare.request_body_matches(spec, request))
        self.assertEqual(sorted(set(request) - set(spec)), ["context", "greedy"])

    def test_request_body_mismatch_is_rejected(self):
        spec, request = self.frozen()
        self.assertFalse(prepare.request_body_matches({**spec, "temperature": 0.7}, request))
        self.assertFalse(prepare.request_body_matches({**spec, "extra": 1}, request))
        self.assertFalse(prepare.request_body_matches(spec, {**request, "context": 4096}))
        self.assertFalse(prepare.request_body_matches(spec, {key: value for key, value in request.items() if key != "greedy"}))


def source_path(repo_relative, deployed):
    """A frozen input: from the repository tree, or from the deployed layout under the work directory."""
    here = pathlib.Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / repo_relative
        if candidate.is_file():
            return candidate
    deployed_path = here.parent.parent / deployed
    assert deployed_path.is_file(), "frozen input not found: " + repo_relative
    return deployed_path


def contract_path():
    return source_path("docs/research/r37/d02/common-research-contract.json", "inputs/common-research-contract.json")


def frozen_spec():
    return json.loads(contract_path().parent.joinpath("request-spec.json").read_text(encoding="utf-8"))


def server_response(request, text, tokens, model="/models/k64-r37.gguf"):
    """A response in the shape of the pinned server: the request's sampling values echoed, the whole prompt evaluated."""
    settings = {key: value for key, value in request.items() if key not in ("cache_prompt", "return_tokens", "prompt")}
    return {"content": text, "tokens": tokens, "model": model, "generation_settings": settings, "stop_type": "eos", "truncated": False, "stopping_word": "",
            "tokens_predicted": len(tokens), "tokens_evaluated": len(request["prompt"]), "timings": {"prompt_n": len(request["prompt"]), "cache_n": 0}}


class ServerLaunchTests(unittest.TestCase):
    # The command recorded for the same anchor in the R34 native evaluation (r32-anchor-fusion-native200-v1/fusion/run-plan.json).
    RECORDED = ["/home/cc/.cache/mt-pruning/r28-flex/build/bin/llama-server", "--model", "/home/cc/.cache/mt-pruning/r32-capability-recovery-v2/anchor-fusion-v1/k64-q4mp.gguf",
                "--n-gpu-layers", "99", "--n-cpu-moe", "0", "--ctx-size", "2048", "--batch-size", "512", "--threads", "16", "--parallel", "1", "--cache-type-k", "f16",
                "--cache-type-v", "f16", "--no-warmup", "--host", "127.0.0.1", "--port", "57065", "--log-verbosity", "2147483647",
                "--temp", "0", "--top-k", "1", "--top-p", "1", "--seed", "0", "--n-predict", "640"]

    def test_command_equals_the_recorded_r34_baseline_command(self):
        self.assertEqual(generate.server_command(pathlib.Path(self.RECORDED[0]).parent, pathlib.Path(self.RECORDED[2]), 57065), self.RECORDED)
        self.assertEqual(generate.profile_flags(self.RECORDED), generate.SERVER_PROFILE)
        self.assertEqual(set(generate.LAUNCH_FLAGS) | set(generate.SAMPLER_FLAGS), set(generate.SERVER_PROFILE))

    def test_profile_is_the_contract_profile_and_the_verifier_profile(self):
        """Context, batch and n_cpu_moe are the frozen profile; the other flags are what the repository's R34 verifier demands."""
        contract = json.loads(contract_path().read_text(encoding="utf-8"))
        profile = contract["runtime"]["native"]["profile"]
        self.assertEqual(profile, {"context": 2048, "batch": 512, "n_cpu_moe": 0, "extra_args": []})
        self.assertEqual(generate.SERVER_PROFILE["--ctx-size"], str(profile["context"]))
        self.assertEqual(generate.SERVER_PROFILE["--batch-size"], str(profile["batch"]))
        self.assertEqual(generate.SERVER_PROFILE["--n-cpu-moe"], str(profile["n_cpu_moe"]))
        verifier = ast.parse(source_path("scripts/r34/verify-d03-native200.py", "inputs/r34/verify-d03-native200.py").read_text(encoding="utf-8"))
        demanded = [ast.literal_eval(node.iter.func.value) for node in ast.walk(verifier)
                    if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Attribute) and isinstance(node.iter.func.value, ast.Dict)]
        self.assertEqual(len(demanded), 1)
        self.assertEqual(demanded[0], generate.SERVER_PROFILE)

    def test_profile_flags_reject_an_absent_or_repeated_flag(self):
        self.assertEqual(generate.profile_flags(self.RECORDED), generate.SERVER_PROFILE)
        without_slot = [item for position, item in enumerate(self.RECORDED) if position not in (self.RECORDED.index("--parallel"), self.RECORDED.index("--parallel") + 1)]
        with self.assertRaises(AssertionError):
            generate.profile_flags(without_slot)


class ResponseCheckTests(unittest.TestCase):
    def setUp(self):
        self.model = "/models/k64-r37.gguf"
        self.request = {**frozen_spec(), "prompt": [1, 2, 3]}

    def test_server_account_of_the_frozen_request_is_accepted(self):
        response = server_response(self.request, "x", [9, 120025])
        self.assertEqual(len([key for key in self.request if key in response["generation_settings"]]), 17)
        self.assertTrue(generate.response_matches(self.request, response, self.model))

    def test_deviation_is_rejected(self):
        response = server_response(self.request, "x", [9, 120025])
        echo = {**response, "generation_settings": {**response["generation_settings"], "temperature": 0.7}}
        cached = {**response, "timings": {**response["timings"], "cache_n": 2}}
        short = {**response, "tokens_evaluated": 2}
        count = {**response, "tokens_predicted": 1}
        other = {**response, "model": "/models/other.gguf"}
        for changed in (echo, cached, short, count, other):
            self.assertFalse(generate.response_matches(self.request, changed, self.model))


class JournalTests(unittest.TestCase):
    def setUp(self):
        def row(row_id, role, direction, repeat, prompt):
            request = {**frozen_spec(), "prompt": prompt}
            return {"id": row_id, "role": role, "direction": direction, "repeat": repeat, "request": request, "request_sha256": generate.sha_bytes(generate.canonical(request))}
        self.model = "/models/k64-r37.gguf"
        self.requests = [row("a", "fresh_zh-my", "zh-my", False, [1, 2]), row("b", "fresh_my-zh", "my-zh", True, [3])]
        self.raw = [json.dumps(server_response(self.requests[0]["request"], "x", [9, 120025]), sort_keys=True).encode(),
                    json.dumps({**server_response(self.requests[1]["request"], "y", [5]), "stop_type": "limit"}, sort_keys=True).encode()]

    def test_canonical_request_hash(self):
        request = {"prompt": [1, 2], "temperature": 0.0, "top_k": 1}
        self.assertEqual(generate.canonical(request), b'{"prompt":[1,2],"temperature":0.0,"top_k":1}')

    def test_journal_validation_and_orphan_adoption(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory)
            self.assertEqual(generate.journal_records(out, self.requests, "direct", "m", self.model), ([], 0))
            (out / "request-000").mkdir()
            (out / "request-000" / "response.json").write_bytes(self.raw[0])
            done, adopted = generate.journal_records(out, self.requests, "direct", "m", self.model)
            self.assertEqual((len(done), adopted), (1, 1))
            self.assertTrue(done[0]["adopted_after_interruption"] and done[0]["wall_seconds"] is None)
            record = {**generate.record_from_response(1, self.requests[1], json.loads(self.raw[1]), self.raw[1], "direct", "m"), "wall_seconds": 0.5, "adopted_after_interruption": False}
            (out / "request-001").mkdir()
            (out / "request-001" / "response.json").write_bytes(self.raw[1])
            generate.append_jsonl(out / "runs.jsonl", record)
            done, adopted = generate.journal_records(out, self.requests, "direct", "m", self.model)
            self.assertEqual((len(done), adopted), (2, 0))
            self.assertEqual(done[1], record)

    def test_journal_rejects_tampered_response(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory)
            (out / "request-000").mkdir()
            (out / "request-000" / "response.json").write_bytes(self.raw[0])
            generate.journal_records(out, self.requests, "direct", "m", self.model)
            (out / "request-000" / "response.json").write_bytes(self.raw[0] + b" ")
            with self.assertRaises(AssertionError):
                generate.journal_records(out, self.requests, "direct", "m", self.model)

    def test_journal_rejects_arm_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory)
            (out / "request-000").mkdir()
            (out / "request-000" / "response.json").write_bytes(self.raw[0])
            generate.journal_records(out, self.requests, "direct", "m", self.model)
            with self.assertRaises(AssertionError):
                generate.journal_records(out, self.requests, "donor", "m", self.model)

    def test_orphan_response_that_fails_the_response_check_is_not_adopted(self):
        """A persisted answer the server's own account does not support is a stop, never a record."""
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory)
            cached = json.loads(self.raw[0])
            cached["timings"]["cache_n"] = 2
            (out / "request-000").mkdir()
            (out / "request-000" / "response.json").write_bytes(json.dumps(cached, sort_keys=True).encode())
            with self.assertRaises(AssertionError):
                generate.journal_records(out, self.requests, "direct", "m", self.model)
            self.assertFalse((out / "runs.jsonl").exists())


class ScorePipelineTests(unittest.TestCase):
    """End-to-end synthetic scoring: needs the real sacrebleu 2.6.0 and numpy 2.2.6."""

    def make_score_work(self, directory):
        work = pathlib.Path(directory)
        (work / "inputs").mkdir()
        shutil.copyfile(contract_path(), work / "inputs/common-research-contract.json")
        roles = [role for role, count in (("fresh_zh-my", 32), ("fresh_my-zh", 32), ("retention_zh-my", 16), ("retention_my-zh", 16)) for _ in range(count)]
        ids = [f"SNT.1.{index}" for index in range(96)]
        references = {row_id: {"source": f"source number {i} with content {i % 7}", "reference": f"sentence number {i} talks about topic {i % 7} and ends with words alpha beta",
                               "role": roles[i], "direction": roles[i].split("_")[1]} for i, row_id in enumerate(ids)}
        body = json.dumps(references, ensure_ascii=False, sort_keys=True, indent=1) + "\n"
        (work / "references.json").write_text(body, encoding="utf-8", newline="\n")
        requests = [{"id": row_id, "role": references[row_id]["role"], "direction": references[row_id]["direction"], "repeat": False,
                     "request_sha256": generate.sha_bytes(f"request {i}".encode()), "source_sha256": score.sha_text(references[row_id]["source"]),
                     "reference_sha256": score.sha_text(references[row_id]["reference"])} for i, row_id in enumerate(ids)]
        requests += [{**requests[0], "repeat": True}, {**requests[1], "repeat": True}]
        (work / "requests.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in requests), encoding="utf-8", newline="\n")
        (work / "preflight-result.json").write_text(json.dumps({"status": "PASS", "requests_sha256": generate.sha(work / "requests.jsonl"), "references_sha256": generate.sha(work / "references.json"),
                                                                 "role_counts": {"fresh_zh-my": 32, "fresh_my-zh": 32, "retention_zh-my": 16, "retention_my-zh": 16},
                                                                 "models": {arm: {"sha256": generate.sha_bytes(arm.encode()), "bytes": 11294002976} for arm in score.ARMS}}), encoding="utf-8")
        for arm in score.ARMS:
            (work / arm).mkdir()
            records = []
            for index, request in enumerate(requests):
                i = int(request["id"].split(".")[2])
                text = references[request["id"]]["reference"] if arm == "direct" else f"sentence number {i} talks about topic {(i + 1) % 7} and ends with words alpha beta"
                tokens = list(range(len(text.split()))) + [120025]
                records.append({"index": index, "id": request["id"], "role": request["role"], "direction": request["direction"], "repeat": request["repeat"], "arm": arm,
                                "model_sha256": generate.sha_bytes(arm.encode()), "request_sha256": request["request_sha256"], "text": text, "tokens": tokens,
                                "tokens_sha256": generate.sha_bytes(generate.canonical(tokens)), "stop_type": "eos", "truncated": False, "tokens_predicted": len(tokens),
                                "timings": {"prompt_n": 50, "prompt_ms": 100.0, "predicted_n": len(tokens), "predicted_ms": 500.0}})
            (work / arm / "runs.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records), encoding="utf-8", newline="\n")
            complete = {"status": "NATIVE_GREEDY_RECORDS_COMPLETE_NOT_QUALITY", "arm": arm, "preflight_sha256": generate.sha(work / "preflight-result.json"),
                        "requests_sha256": generate.sha(work / "requests.jsonl"), "model_sha256": generate.sha_bytes(arm.encode()), "model_bytes": 11294002976,
                        "generation_requests_sent": 98, "requests": 98, "failed_attempts": 0, "vram_peak_mib": 11265, "wall_seconds": 100.0,
                        "server_command": generate.server_command(pathlib.Path("/bin"), pathlib.Path(f"/models/{arm}.gguf"), 1000 + score.ARMS.index(arm)),
                        "total_slots_by_session": [1], "sessions": 1}
            (work / arm / "complete.json").write_text(json.dumps(complete), encoding="utf-8")
        return work

    def test_end_to_end_synthetic_scoring_directions_and_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            work = self.make_score_work(directory)
            score.score(work)
            result = json.loads((work / "score-result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "SCORED_PENDING_INDEPENDENT_BLINDED_SEMANTIC_REVIEW")
            direct = result["comparisons"]["direct_vs_fusion"]
            self.assertTrue(direct["gain_gate_fresh_pass"] and direct["retention_gate_pass"])
            self.assertEqual(direct["control"], "fusion")
            self.assertEqual(direct["candidate"], "direct")
            self.assertTrue(all(item["delta"] > 0 and item["ci95_low"] > 0 for item in direct["by_role"].values()))
            donor = result["comparisons"]["donor_vs_fusion"]
            self.assertFalse(donor["gain_gate_fresh_pass"])
            self.assertTrue(donor["retention_gate_pass"])
            self.assertTrue(all(item["delta"] == 0.0 and item["ci95_low"] == 0.0 and item["ci95_high"] == 0.0 for item in donor["by_role"].values()))
            self.assertTrue(all(item["delta"] < 0 for item in result["comparisons"]["donor_vs_direct"]["by_role"].values()))
            self.assertEqual(result["arms"]["direct"]["corpus_chrf_pp"]["fresh_zh-my"], 100.0)
            launch = result["launch"]["command_without_model_and_port"]
            self.assertTrue(result["launch"]["identical_across_arms"] and result["launch"]["total_slots_per_session"] == 1)
            self.assertEqual([launch[launch.index(flag) + 1] for flag in ("--ctx-size", "--batch-size", "--parallel")], ["2048", "512", "1"])
            # a differently launched arm is refused: four slots, or another batch size
            with tempfile.TemporaryDirectory() as other:
                other_work = self.make_score_work(other)
                path = other_work / "donor" / "complete.json"
                complete = json.loads(path.read_text(encoding="utf-8"))
                path.write_text(json.dumps({**complete, "total_slots_by_session": [4]}), encoding="utf-8")
                with self.assertRaises(AssertionError):
                    score.score(other_work)
                command = list(complete["server_command"])
                command[command.index("--batch-size") + 1] = "256"
                path.write_text(json.dumps({**complete, "server_command": command}), encoding="utf-8")
                with self.assertRaises(AssertionError):
                    score.score(other_work)
            self.assertTrue(result["mechanical"]["all_exact_repeats_equal"] and result["mechanical"]["new_flag_ids_vs_fusion"] == [])
            self.assertTrue(all(result["resource_gate"][arm]["pass"] for arm in score.ARMS))
            self.assertEqual(result["resource_gate"]["direct"]["decode_tokens_per_second_relative_to_fusion"], 1.0)
            with self.assertRaises(FileExistsError):
                score.score(work)

    def test_bootstrap_matches_corpus_score_on_resamples(self):
        chrf = score.metric()
        references = ["The manager will submit the report before the end of the month.", "Each envelope contains twenty banknotes.", "Rain fell on the northern hills."]
        control = ["The manager submits the report before the end of the month.", "Every envelope contains twenty banknotes.", "Rain fell on the hills."]
        candidate = ["Our manager will submit the report before the end of the month.", "Each envelope contains twenty notes.", "Rain fell on the northern hills."]
        boot = score.paired_bootstrap(chrf, score.corpus_stats(chrf, control, references), score.corpus_stats(chrf, candidate, references), 200, 127)
        self.assertEqual(boot["delta"], chrf.corpus_score(candidate, [references]).score - chrf.corpus_score(control, [references]).score)
        score.exact_recomputation_check(chrf, control, candidate, references, score.corpus_stats(chrf, control, references), score.corpus_stats(chrf, candidate, references), checks=20)


if __name__ == "__main__":
    unittest.main()
