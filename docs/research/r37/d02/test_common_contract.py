import copy
import importlib.util
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location("validate_common_contract", ROOT / "docs/research/r37/d02/validate_common_contract.py")
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)


class CommonContractTests(unittest.TestCase):
    def test_actual_frozen_inputs(self):
        result = VALIDATOR.validate_all(ROOT)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["fit_rows"], 110)
        self.assertEqual(result["evaluation_groups"], 96)
        self.assertEqual(result["updates_per_arm"], 11)

    def test_fit_schedule_rejects_direction_imbalance(self):
        fit = VALIDATOR.load_json(ROOT, VALIDATOR.FIT_PATH)
        first = fit["steps"][0]["ids"][0]
        replacement = next(row["id"] for row in fit["conditional_selected"] if row["direction"] == "my-zh" and row["id"] not in fit["steps"][0]["ids"])
        fit["steps"][0]["ids"][0] = replacement
        with self.assertRaises(AssertionError):
            VALIDATOR.validate_fit(fit)

    def test_fit_schedule_rejects_alpha_change(self):
        fit = VALIDATOR.load_json(ROOT, VALIDATOR.FIT_PATH)
        fit["steps"][0]["donor_alpha"] = 0.0
        with self.assertRaises(AssertionError):
            VALIDATOR.validate_fit(fit)

    def test_panel_rejects_missing_group(self):
        panel = VALIDATOR.load_json(ROOT, VALIDATOR.PANEL_PATH)
        panel.pop()
        with self.assertRaises(AssertionError):
            VALIDATOR.validate_panel(panel)

    def test_request_and_interim_panel_identity(self):
        request = VALIDATOR.load_json(ROOT, VALIDATOR.REQUEST_PATH)
        VALIDATOR.validate_request(request)
        self.assertEqual(VALIDATOR.sha(VALIDATOR.read_artifact(ROOT, VALIDATOR.REQUEST_PATH)), VALIDATOR.REQUEST_SHA)
        self.assertNotEqual(VALIDATOR.PANEL_SHA, VALIDATOR.OLD_PANEL_SHA)
        contract = VALIDATOR.load_json(ROOT, VALIDATOR.CONTRACT_PATH)
        self.assertEqual(contract["artifacts"]["evaluation_panel"]["rejected_interim_sha256"], VALIDATOR.OLD_PANEL_SHA)

    def test_contract_hash_is_mandatory(self):
        raw = VALIDATOR.read_artifact(ROOT, VALIDATOR.CONTRACT_PATH)
        self.assertEqual(VALIDATOR.sha(raw), VALIDATOR.CONTRACT_SHA)

    def test_static_rejects_removed_quality_gates(self):
        contract = VALIDATOR.load_json(ROOT, VALIDATOR.CONTRACT_PATH)
        weakened = copy.deepcopy(contract)
        del weakened["evaluation"]["gain_gate"]
        del weakened["evaluation"]["retention_gate"]
        del weakened["evaluation"]["semantic_gate"]
        with self.assertRaises(AssertionError):
            VALIDATOR.validate_contract_static(weakened)

    def test_static_rejects_bootstrap_drift(self):
        contract = VALIDATOR.load_json(ROOT, VALIDATOR.CONTRACT_PATH)
        weakened = copy.deepcopy(contract)
        weakened["evaluation"]["paired_bootstrap"]["algorithm"] = "sentence mean"
        weakened["evaluation"]["paired_bootstrap"]["numpy"] = "latest"
        with self.assertRaises(AssertionError):
            VALIDATOR.validate_contract_static(weakened)

    def test_d04_uses_frozen_arm_cap_key(self):
        contract = VALIDATOR.load_json(ROOT, VALIDATOR.CONTRACT_PATH)
        self.assertEqual(contract["budgets"]["D04"]["arm_max"], 3)
        self.assertNotIn("arms", contract["budgets"]["D04"])
        weakened = copy.deepcopy(contract)
        weakened["budgets"]["D04"]["arms"] = weakened["budgets"]["D04"].pop("arm_max")
        with self.assertRaises(AssertionError):
            VALIDATOR.validate_contract_static(weakened)


if __name__ == "__main__":
    unittest.main()
