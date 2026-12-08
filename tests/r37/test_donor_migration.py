import importlib.util
import json
import pathlib
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FIT = load("fit_plan", ROOT / "scripts/r37/donor_migration/fit_plan.py")
EXPORT = load("donor_export", ROOT / "scripts/r37/donor_migration/export.py")
TRAIN = load("donor_train", ROOT / "scripts/r37/donor_migration/train.py")
VERIFY = load("verify_terminal", ROOT / "scripts/r37/donor_migration/verify_terminal.py")
NATIVE = load("native_verify", ROOT / "scripts/r37/donor_migration/native_verify.py")


def binding():
    return json.loads((ROOT / "docs/research/r37/d02/conditional-fit-binding.json").read_text(encoding="utf-8"))


def plan_and_terms(arm):
    source = binding()
    rows = []
    for row in source["conditional_selected"]:
        rows.append({
            "id": row["id"],
            "direction": row["direction"],
            "response_start": row["tokens"] - row["response_tokens"],
            "response_tokens": row["response_tokens"],
            "tokens": row["tokens"],
        })
    terms = []
    for step in source["steps"]:
        by_id = {row["id"]: row for row in rows}
        term_rows = []
        for row_id, weight in zip(step["ids"], step["weights"]):
            row = by_id[row_id]
            term_rows.append({
                "id": row_id,
                "direction": row["direction"],
                "prompt_tokens": row["response_start"],
                "target_tokens": row["response_tokens"],
                "sequence_tokens": row["tokens"],
                "weight": weight,
                "nll": 0.5,
                "donor_extra_expert_calls": 1 if arm == "donor" and step["donor_alpha"] else 0,
                "seconds": 0.1,
            })
        terms.append({
            "update": step["update"] + 1,
            "alpha": 0.0 if arm == "direct" else step["donor_alpha"],
            "rows": term_rows,
            "grad_norm": 1.0,
            "direction_grad_norms": {"zh-my": 1.0, "my-zh": 2.0},
        })
    return {"rows": rows, "schedule": source["steps"]}, terms


class DonorMigrationTests(unittest.TestCase):
    def test_exact_fit_schedule(self):
        rows = FIT.validate_schedule(binding())
        self.assertEqual(len(rows), 110)
        self.assertEqual(FIT.ALPHA[-3:], [0.0, 0.0, 0.0])
        self.assertEqual(FIT.CONTRACT_SHA, "9b291c931e6f64dc7b60af36da567f566b52e74e12c57ed40a2b4d81300428fc")

    def test_fit_schedule_rejects_alpha_mutation(self):
        value = binding()
        value["steps"][0]["donor_alpha"] = 0.0
        with self.assertRaises(AssertionError):
            FIT.validate_schedule(value)

    def test_direct_and_donor_step_validation(self):
        for arm in ("direct", "donor"):
            plan, terms = plan_and_terms(arm)
            EXPORT.validate_steps(plan, terms, arm)
            self.assertEqual(len(terms), 11)
            if arm == "donor":
                self.assertTrue(all(row["donor_extra_expert_calls"] == 0 for step in terms[-3:] for row in step["rows"]))

    def test_step_validation_rejects_direction_mutation(self):
        plan, terms = plan_and_terms("direct")
        terms[0]["rows"][0]["direction"] = "my-zh" if terms[0]["rows"][0]["direction"] == "zh-my" else "zh-my"
        with self.assertRaises(AssertionError):
            EXPORT.validate_steps(plan, terms, "direct")

    def test_optimizer_state_comparison_canonicalizes_devices(self):
        class Tensor:
            def __init__(self, device):
                self.device = device
            def detach(self):
                return self
            def cpu(self):
                return Tensor("cpu")
        class FakeTorch:
            @staticmethod
            def is_tensor(value):
                return isinstance(value, Tensor)
            @staticmethod
            def equal(left, right):
                return left.device == right.device == "cpu"
        TRAIN.optimizer_equal({"state": [Tensor("cuda")]}, {"state": [Tensor("cpu")]}, FakeTorch)

    def expert_tensors(self, down=(64, 2048, 630)):
        """A 766-tensor model whose expert banks follow the anchor shapes given."""
        tensors = {}
        for layer in range(1, 48):
            for operation, shape in (("gate", (64, 768, 1152)), ("up", (64, 768, 1152)), ("down", down)):
                tensors[f"blk.{layer}.ffn_{operation}_exps.weight"] = type("Tensor", (), {"data": type("Data", (), {"shape": shape})()})
        for index in range(766 - len(tensors)):
            tensors[f"other.{index}"] = type("Tensor", (), {"data": type("Data", (), {"shape": (1,)})()})
        return tensors

    def test_native_bank_geometry_comes_from_the_frozen_anchor(self):
        anchor = self.expert_tensors()
        shapes = NATIVE.bank_shapes(dict(anchor), anchor)
        self.assertEqual(shapes, {"gate": {(64, 768, 1152): 47}, "up": {(64, 768, 1152): 47}, "down": {(64, 2048, 630): 47}})
        self.assertTrue(all(shape[0] == 64 for banks in shapes.values() for shape in banks))

    def test_native_bank_rejects_geometry_drift_from_anchor(self):
        anchor = self.expert_tensors()
        exported = dict(anchor)
        exported["blk.1.ffn_gate_exps.weight"] = type("Tensor", (), {"data": type("Data", (), {"shape": (64, 768, 2048)})()})
        with self.assertRaises(AssertionError):
            NATIVE.bank_shapes(exported, anchor)
        exported = dict(anchor)
        del exported["blk.47.ffn_down_exps.weight"]
        with self.assertRaises(AssertionError):
            NATIVE.bank_shapes(exported, anchor)

    def test_native_bank_rejects_experts_off_axis_zero(self):
        anchor = self.expert_tensors()
        for tensors in (anchor,):
            tensors["blk.1.ffn_down_exps.weight"] = type("Tensor", (), {"data": type("Data", (), {"shape": (2048, 630, 64)})()})
        with self.assertRaises(AssertionError):
            NATIVE.bank_shapes(dict(anchor), anchor)

    def test_native_architecture_is_read_from_gguf_metadata(self):
        class Field:
            def __init__(self, value):
                self.value = value

            def contents(self):
                return self.value

        reader = type("Reader", (), {"fields": {"hy_v3." + key: Field(value) for key, value in NATIVE.ARCHITECTURE.items()}})()
        self.assertEqual(NATIVE.architecture(reader), {"block_count": 48, "expert_count": 64, "expert_used_count": 8})
        reader.fields["hy_v3.expert_count"] = Field(128)
        self.assertNotEqual(NATIVE.architecture(reader), NATIVE.ARCHITECTURE)

    def test_lease_empty_mt_units_quote_is_normalized_without_bypass(self):
        state = TRAIN.parse_lease_bytes(b'{"project":"mt-pruning-platform","mt_units":"""","mt_procs":0}')
        self.assertEqual(state["mt_units"], "")
        self.assertTrue(state["normalized_empty_mt_units"])
        with self.assertRaises(AssertionError):
            TRAIN.parse_lease_bytes(b'{"mt_units":"bad""}')

    def test_donor_instrumentation_counts_deleted_experts(self):
        class FakeProvider:
            def __init__(self):
                self.router = np.eye(2, dtype=np.float32)
                self.bias = np.zeros(2, dtype=np.float32)
                self.kept = frozenset({0})
                self.load_expert = lambda index: (None, None, None)
            def __call__(self, hidden):
                return np.zeros_like(hidden)
        provider = TRAIN.CountingDonor(FakeProvider(), np)
        output = provider(np.ones((2, 2), dtype=np.float32))
        self.assertEqual(output.shape, (2, 2))
        self.assertEqual(provider.forward_calls, 1)
        self.assertEqual(provider.extra_expert_calls, 2)
        self.assertEqual(provider.max_extra_per_token, 1)
        self.assertEqual(len(provider.rows[0]["h_sha256"]), 64)
        self.assertEqual(len(provider.rows[0]["donor_sha256"]), 64)

    def test_signed_zero_and_export_delta_dtype(self):
        weight = np.array([-0.0, 1.0, 2.0], dtype=np.float16)
        zero = np.array([0.0, 1.0, 2.0], dtype=np.float16)
        updated = np.array([0.0, 1.0, 3.0], dtype=np.float16)
        delta = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        out, negative_zero, zero_delta = EXPORT.preserve_zero_delta(weight, zero, updated, delta)
        self.assertEqual((negative_zero, zero_delta), (1, 2))
        self.assertEqual(out.view(np.uint16)[0], 0x8000)
        self.assertEqual(out[2], 3)
        with self.assertRaises(AssertionError):
            EXPORT.preserve_zero_delta(weight, zero, updated, delta.astype(np.float16))

    def test_nonzero_noop_discrepancy_rejected(self):
        weight = np.array([1.0], dtype=np.float16)
        with self.assertRaises(AssertionError):
            EXPORT.preserve_zero_delta(weight, np.array([2.0], dtype=np.float16), weight, np.array([0.0], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
