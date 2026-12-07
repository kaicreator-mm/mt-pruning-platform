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


if __name__ == "__main__":
    unittest.main()
