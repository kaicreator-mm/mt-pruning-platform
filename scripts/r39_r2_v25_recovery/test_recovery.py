"""CPU-only checks for checkpoint restoration and recovery bookkeeping."""
import json
import os
import re
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import checkpoint
import recover


class FakeCuda:
    def __init__(self):
        self.state = None
    def get_rng_state_all(self):
        return [self.state.clone()]
    def set_rng_state_all(self, values):
        self.state = values[0].clone()
    def device_count(self):
        return 1


class TorchProxy:
    def __init__(self, torch):
        self.torch = torch
        self.cuda = FakeCuda()
        self.cuda.state = torch.get_rng_state()
    def __getattr__(self, name):
        return getattr(self.torch, name)


class CheckpointTest(unittest.TestCase):
    def test_resume_matches_uninterrupted(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        torch.set_num_threads(1)
        torch.manual_seed(13)
        proxy = TorchProxy(torch)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.2))
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            def step(m, o):
                o.zero_grad()
                loss = m(torch.randn(3, 4)).square().mean()
                loss.backward()
                o.step()
            for _ in range(2):
                step(model, opt)
            (out / "steps.jsonl").write_text('{"step":1}\n{"step":2}\n')
            checkpoint.save(proxy, out, model, opt, scaler, 2, "plan", 1.5)
            for _ in range(2):
                step(model, opt)
            expected = {k: v.clone() for k, v in model.state_dict().items()}
            # Simulate a partial log suffix and a newly initialized process.
            with (out / "steps.jsonl").open("a") as f:
                f.write('{"step":3}\n{"step":')
            other = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.2))
            opt2 = torch.optim.AdamW(other.parameters(), lr=0.001)
            self.assertEqual(checkpoint.restore(proxy, out, other, opt2, scaler, "plan", 4), (2, 1.5))
            self.assertEqual(len((out / "steps.jsonl").read_text().splitlines()), 2)
            for _ in range(2):
                step(other, opt2)
            for k, v in other.state_dict().items():
                self.assertTrue(torch.equal(v, expected[k]), k)
            with self.assertRaises(ValueError):
                checkpoint.restore(proxy, out, other, opt2, scaler, "wrong-plan", 4)


class SupervisorTest(unittest.TestCase):
    def test_service_name_does_not_block_shared_lease(self):
        name = 'mt-pruning-v25-recovery.service'
        self.assertIsNone(re.match(r'^r[0-9]+-', name))
        self.assertTrue((Path(__file__).parent / name).is_file())


    def test_fixed_order_selection_and_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, completed = [], {}
            def launch(spec):
                calls.append(spec)
                n, tier, steps, seed, weight = spec
                completed[n] = dict(name=n, tier=tier, steps=steps, seed=seed, my_weight=weight,
                                    delta={"my-zh": weight, "zh-my": 1 - weight})
            def result(spec):
                item = completed.get(spec[0])
                return item if item and (item["tier"], item["steps"], item["seed"], item["my_weight"]) == tuple(spec[1:]) else None
            with patch.object(recover, "D", root), patch.object(recover, "R", root / "recovery"), \
                 patch.object(recover, "original_running", return_value=False), \
                 patch.object(recover, "base_folder", return_value=root), \
                 patch.object(recover, "result", side_effect=result), \
                 patch.object(recover, "launch", side_effect=launch):
                recover.supervise()
                self.assertEqual(len(calls), 7)
                self.assertEqual(calls[4][0], "e-repeat")
                self.assertEqual(calls[4][-1], 0.5)
                self.assertEqual(calls[-1][2], 3200)
                self.assertTrue((root / "recovery/complete.json").exists())
                recover.supervise()
                self.assertEqual(len(calls), 7)

    def test_valid_train_rejects_incomplete_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "receipt.json").write_text('{"status":"COMPLETE_UNEVALUATED"}')
            self.assertFalse(recover.valid_train(p, p, ("a-10k", "10K", 2400, 0, 0.75)))


if __name__ == "__main__":
    unittest.main()
