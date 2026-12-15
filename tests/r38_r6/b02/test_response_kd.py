import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
for _p in ('scripts/r38_r6/b02', 'scripts/r38_r4/l02'):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

from response_ce import response_ce
from response_kd import response_kd

VOCAB, WIDTH, LENGTH, START = 50, 8, 12, 5
RESPONSE = LENGTH - START


class ResponseKdTests(unittest.TestCase):
    """The output distillation term of R38-R6 B02, on a toy model."""

    def setUp(self):
        generator = torch.Generator().manual_seed(0)
        self.head_weight = torch.randn(WIDTH, VOCAB, generator=generator) / 4
        self.ids = torch.randint(0, VOCAB, (LENGTH,), generator=generator)
        self.hidden = torch.randn(1, LENGTH, WIDTH, generator=generator, requires_grad=True)
        self.logits = lambda v: v @ self.head_weight  # noqa: E731

    def one_hot(self):
        return self.ids[START:, None], torch.ones(RESPONSE, 1)

    def soft(self, k=3):
        """Distinct token ids per position with a normalized distribution over them."""
        ids = torch.stack([torch.randperm(VOCAB)[:k] for _ in range(RESPONSE)])
        return ids, F.softmax(torch.randn(RESPONSE, k, generator=torch.Generator().manual_seed(1)), dim=1)

    def test_a_one_hot_teacher_at_temperature_one_is_the_response_cross_entropy(self):
        ids, probs = self.one_hot()
        kd = response_kd(self.hidden, self.ids, START, ids, probs, self.logits)
        ce = response_ce(self.hidden, self.ids, START, self.logits)
        self.assertAlmostEqual(kd.item(), ce.item(), places=5)

    def test_a_soft_teacher_is_the_expectation_of_the_token_losses(self):
        ids, probs = self.soft()
        kd = response_kd(self.hidden, self.ids, START, ids, probs, self.logits)
        logp = F.log_softmax(self.logits(self.hidden[:, START - 1:-1])[0], dim=-1)
        expected = -(probs * logp.gather(1, ids)).sum() / RESPONSE
        self.assertAlmostEqual(kd.item(), expected.item(), places=5)

    def test_the_temperature_scales_the_loss_by_its_square(self):
        ids, probs = self.one_hot()
        temperature = 2.0
        kd = response_kd(self.hidden, self.ids, START, ids, probs, self.logits, temperature=temperature)
        logp = F.log_softmax(self.logits(self.hidden[:, START - 1:-1])[0] / temperature, dim=-1)
        expected = -logp.gather(1, ids).sum() / RESPONSE * temperature * temperature
        self.assertAlmostEqual(kd.item(), expected.item(), places=5)

    def test_chunks_and_checkpointing_do_not_change_the_loss(self):
        ids, probs = self.soft()
        plain = response_kd(self.hidden, self.ids, START, ids, probs, self.logits)
        for chunk in (1, 3, 8, 32):
            self.assertAlmostEqual(response_kd(self.hidden, self.ids, START, ids, probs, self.logits,
                                               chunk=chunk).item(), plain.item(), places=5)
        self.assertAlmostEqual(response_kd(self.hidden, self.ids, START, ids, probs, self.logits,
                                           training=True).item(), plain.item(), places=5)

    def test_the_gradient_reaches_the_hidden_states_and_is_the_one_of_the_expectation(self):
        ids, probs = self.soft()
        kd = response_kd(self.hidden, self.ids, START, ids, probs, self.logits, training=True)
        kd.backward()
        gradient = self.hidden.grad[0, START - 1:-1]
        self.assertTrue(bool(torch.isfinite(gradient).all()) and float(gradient.abs().sum()) > 0.0)
        # The prompt positions take no gradient.
        self.assertEqual(float(self.hidden.grad[0, :START - 1].abs().sum()), 0.0)
        # Against the explicit expectation on a fresh graph.
        other = self.hidden.detach().clone().requires_grad_(True)
        logp = F.log_softmax(self.logits(other[:, START - 1:-1])[0], dim=-1)
        (-(probs * logp.gather(1, ids)).sum() / RESPONSE).backward()
        self.assertTrue(torch.allclose(gradient, other.grad[0, START - 1:-1], atol=1e-6))

    def test_bad_teachers_and_settings_are_refused(self):
        ids, probs = self.soft()
        cases = {
            'not renormalized': (ids, probs * 0.9),
            'negative mass': (ids, torch.cat([torch.full((RESPONSE, 1), -0.1), probs[:, 1:]], dim=1)),
            'wrong length': (ids[:-1], probs[:-1]),
            'wrong dtype': (ids, probs.double()),
        }
        for name, (bad_ids, bad_probs) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                response_kd(self.hidden, self.ids, START, bad_ids, bad_probs, self.logits)
        for temperature in (0, -1.0, 11.0, '1'):
            with self.subTest(temperature), self.assertRaises(ValueError):
                response_kd(self.hidden, self.ids, START, ids, probs, self.logits, temperature=temperature)
        with self.assertRaises(ValueError):
            response_kd(self.hidden, self.ids, START, ids, probs, self.logits, chunk=0)
        with self.assertRaises(ValueError):                 # an output head without the batch axis
            response_kd(self.hidden, self.ids, START, ids, probs, lambda v: v[0])


if __name__ == '__main__':
    unittest.main()
