"""R39-DENSE-R1: the Loop on a tiny random model of the same architecture (scripts/r39_specialization/l01_loop)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1], HERE.parents[1] / 'scripts' / 'r39_specialization', HERE.parents[1] / 'scripts' / 'r39_specialization' / 'l01_loop',
           HERE.parents[1] / 'scripts' / 'r39_specialization' / 'p01_baseline'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import l01_common  # noqa: E402
import l01_model  # noqa: E402

try:
    import torch  # noqa: E402
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class WindowRule(unittest.TestCase):
    def test_the_highest_mean_wins_and_a_smaller_window_inside_one_percent_is_preferred(self):
        signal = [0.1, 0.5, 0.9, 0.9, 0.3, 0.2, 0.2, 0.2]
        candidates = l01_common.windows(signal)
        self.assertEqual(len(candidates), 7 + 6 + 5)
        self.assertEqual(l01_common.choose(candidates), {'start': 2, 'size': 2, 'score': 0.9})
        self.assertEqual(l01_common.choose(l01_common.windows([0.1, 0.9, 0.9, 0.9, 0.1])),
                         {'start': 1, 'size': 2, 'score': 0.9})             # a window of 2 ties with the best: the smaller
        self.assertEqual(l01_common.choose([{'start': 0, 'size': 4, 'score': 1.0}, {'start': 2, 'size': 3, 'score': 0.995},
                                            {'start': 5, 'size': 2, 'score': 0.98}]),
                         {'start': 2, 'size': 3, 'score': 0.995})            # within one percent: the smaller window
        self.assertEqual(l01_common.choose([{'start': 3, 'size': 2, 'score': 0.6}, {'start': 0, 'size': 2, 'score': 0.6}]),
                         {'start': 0, 'size': 2, 'score': 0.6})             # among equals the earlier
        with self.assertRaises(ValueError):
            l01_common.choose([])


@unittest.skipUnless(HAS_TORCH, 'torch unavailable')
class TinyModel(unittest.TestCase):
    LAYERS, HIDDEN = 6, 32

    def setUp(self):
        from transformers import HunYuanDenseV1Config, HunYuanDenseV1ForCausalLM
        torch.manual_seed(0)
        config = HunYuanDenseV1Config(vocab_size=256, hidden_size=self.HIDDEN, intermediate_size=64,
                                      num_hidden_layers=self.LAYERS, num_attention_heads=4, num_key_value_heads=2,
                                      head_dim=8, max_position_embeddings=512, pad_token_id=0, bos_token_id=1,
                                      eos_token_id=2, tie_word_embeddings=True)
        self.model = HunYuanDenseV1ForCausalLM(config).eval()
        self.ids = torch.randint(3, 256, (2, 12))
        self.mask = torch.ones_like(self.ids)

    def logits(self, **values):
        return self.output(**values).logits

    def output(self, **values):
        with torch.inference_mode():
            return self.model(input_ids=self.ids, attention_mask=self.mask, **values)

    def test_every_arm_starts_as_the_base_and_the_layers_go_back(self):
        base = self.logits()
        names = [name for name, _ in self.model.named_parameters()]
        for arm in l01_model.STRUCTURAL:
            with self.subTest(arm=arm):
                block = l01_model.install(self.model, (2, 3), arm)
                self.assertTrue(torch.equal(self.logits(), base))
                cached = self.output(use_cache=True)                           # the same through a prefill with a cache
                self.assertTrue(torch.equal(cached.logits, base))
                # a second visit writes under the index of its layer plus the number of the layers
                self.assertEqual(len(cached.cache.layers), self.LAYERS + (2 + 3 if arm in l01_model.SECOND_PASS else 0))
                self.assertEqual(sum(p.numel() for p in l01_model.trainable(block)), 2 * self.HIDDEN ** 2)
                # the block names the parameters of its layers and its two matrices, each once
                self.assertEqual(len(list(block.named_parameters())), len(list(block.layers.named_parameters())) + 2)
                self.assertEqual(float(block.output.weight.detach().abs().sum()), 0.0)
                nonzero = float(block.reentry.weight.detach().abs().sum()) > 0
                self.assertEqual(nonzero, arm != 'direct')
                l01_model.uninstall(self.model, block)
                self.assertTrue(torch.equal(self.logits(), base))
        self.assertEqual([name for name, _ in self.model.named_parameters()], names)
        self.assertTrue(all(not isinstance(layer, l01_model.window_class()[0]) for layer in self.model.model.layers))

    def test_the_cache_holds_a_visit_of_its_own_and_it_reads_nothing_of_the_first(self):
        with torch.inference_mode():
            base = self.model(input_ids=self.ids, attention_mask=self.mask, use_cache=True)
        self.assertEqual(len(base.cache.layers), self.LAYERS)
        block = l01_model.install(self.model, (2, 3), 'loop')
        self.logits()                                             # a forward without a cache makes the copies first
        self.assertEqual([layer.self_attn.layer_idx for layer in block.layers], [2, 3, 4])    # the layers keep their index
        self.assertTrue(all(layer.self_attn is not twin.self_attn for layer, twin in zip(block.layers, block.visits())))
        with torch.no_grad():
            block.output.weight.copy_(torch.eye(self.HIDDEN))       # a test state: the second visit reaches the output
        seen = []
        handle = block.visits()[0].self_attn.register_forward_pre_hook(
            lambda module, args, kwargs: seen.append((kwargs['hidden_states'], kwargs['position_embeddings'])), with_kwargs=True)
        out = self.output(use_cache=True)
        handle.remove()
        cache = out.cache
        self.assertEqual(len(seen), 1)                                  # a hook on a copy is not a hook on its layer
        self.assertEqual(len(cache.layers), self.LAYERS + 2 + 3)          # the places of layers 6 and 7 stay empty
        self.assertEqual(sorted(layer.get_seq_length() for layer in cache.layers), [0, 0] + [12] * (self.LAYERS + 3))
        self.assertEqual([twin.self_attn.layer_idx for twin in block.visits()], [8, 9, 10])
        for n in range(3):
            self.assertTrue(torch.equal(cache.layers[2 + n].keys, base.cache.layers[2 + n].keys))
            self.assertTrue(torch.equal(cache.layers[2 + n].values, base.cache.layers[2 + n].values))
        states, (cos, sin) = seen[0]
        attention = block.layers[0].self_attn
        with torch.inference_mode():                      # keys and values of the second visit, by hand
            shape = (states.shape[0], states.shape[1], 2, 8)
            keys = attention.k_proj(states).view(shape).transpose(1, 2)
            queries = attention.q_proj(states).view(states.shape[0], states.shape[1], 4, 8).transpose(1, 2)
            from transformers.models.hunyuan_v1_dense.modeling_hunyuan_v1_dense import apply_rotary_pos_emb
            _, keys = apply_rotary_pos_emb(queries, keys, cos, sin)
            values = attention.v_proj(states).view(shape).transpose(1, 2)
            keys = attention.key_layernorm(keys)
        stored = cache.layers[self.LAYERS + 2]
        self.assertTrue(torch.allclose(stored.keys, keys, atol=1e-5))
        self.assertTrue(torch.allclose(stored.values, values, atol=1e-5))
        self.assertFalse(torch.equal(stored.keys, cache.layers[2].keys))    # the two visits are two streams
        self.assertFalse(torch.equal(out.logits, base.logits))               # the test state is not the base any more

    def test_token_by_token_with_the_cache_agrees_with_the_whole_prefix(self):
        start = self.logits()
        for arm in ('loop', 'equal_compute_nonloop', 'direct'):
            with self.subTest(arm=arm):
                block = l01_model.install(self.model, (1, 2), arm)
                self.assertTrue(torch.equal(self.output(use_cache=True).logits, start))      # the base with a cache too
                with torch.no_grad():
                    block.output.weight.copy_(torch.eye(self.HIDDEN))
                    block.reentry.weight.copy_(torch.eye(self.HIDDEN) * 0.2)
                whole = self.logits()
                cache, steps = None, []
                with torch.inference_mode():
                    for n in range(1, self.ids.shape[1] + 1):
                        out = self.model(input_ids=self.ids[:, n - 1:n], attention_mask=self.mask[:, :n], cache=cache, use_cache=True)
                        cache = out.cache
                        steps.append(out.logits[:, -1])
                stepwise = torch.stack(steps, dim=1)
                self.assertTrue(torch.allclose(stepwise, whole, atol=1e-4))
                self.assertTrue(torch.equal(stepwise.argmax(-1), whole.argmax(-1)))
                l01_model.uninstall(self.model, block)

    def test_the_state_learns_and_the_base_does_not_move(self):
        labels = self.ids.clone()
        labels[:, 0] = -100
        base = self.logits()
        for arm in l01_model.STRUCTURAL:
            with self.subTest(arm=arm):
                block = l01_model.install(self.model, (2, 3), arm)
                for parameter in self.model.parameters():
                    parameter.requires_grad_(False)
                for parameter in l01_model.trainable(block):
                    parameter.requires_grad_(True)
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
                self.model.config.use_cache = False
                self.assertTrue(all(twin.gradient_checkpointing for twin in block.visits()))
                frozen = {name: p.detach().clone() for name, p in self.model.named_parameters() if not p.requires_grad}
                optimizer = torch.optim.AdamW(l01_model.trainable(block), lr=1e-2)
                self.model.train()
                first = self.model(input_ids=self.ids, attention_mask=self.mask, labels=labels).loss
                first.backward()
                grad_re, grad_out = (p.grad.norm().item() for p in l01_model.trainable(block))
                self.assertGreater(grad_out, 0.0)
                self.assertEqual(grad_re == 0.0, arm != 'direct')       # behind a zero output R has no gradient yet
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                for _ in range(3):
                    self.model(input_ids=self.ids, attention_mask=self.mask, labels=labels).loss.backward()
                    self.assertGreater(block.reentry.weight.grad.norm().item(), 0.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                self.model.eval()
                with torch.inference_mode():
                    block.watch = {}
                    after = self.model(input_ids=self.ids, attention_mask=self.mask).logits
                self.assertGreater(block.watch['output'], 0.0)
                self.assertGreater(float((after - base).abs().max()), 0.0)   # the trained state left the base
                for name, value in frozen.items():
                    self.assertTrue(torch.equal(dict(self.model.named_parameters())[name], value))
                l01_model.uninstall(self.model, block)
                self.model.gradient_checkpointing_disable()
                self.model.config.use_cache = True

    def test_a_saved_state_comes_back_on_another_base_of_the_same_weights(self):
        block = l01_model.install(self.model, (3, 2), 'loop')
        with torch.no_grad():
            block.output.weight.copy_(torch.eye(self.HIDDEN) * 0.3)
        before = self.logits()
        with tempfile.TemporaryDirectory() as tmp:
            files = l01_model.save(block, tmp)
            self.assertEqual(sorted(files), ['loop_config.json', 'loop_state.safetensors'])
            l01_model.uninstall(self.model, block)
            restored, config = l01_model.restore(self.model, tmp)
            self.assertEqual((config['window'], config['mode']), ([3, 2], 'loop'))
            self.assertTrue(torch.equal(self.logits(), before))
            self.assertTrue(torch.equal(restored.output.weight, block.output.weight))
            l01_model.uninstall(self.model, restored)
            self.assertTrue(torch.equal(self.logits(), self.logits()))
        with self.assertRaises(ValueError):
            l01_model.install(self.model, (0, 99), 'loop')              # a window outside the layers
        with self.assertRaises(ValueError):
            l01_model.install(self.model, (0, 2), 'adapter')            # an arm the plan does not name


if __name__ == '__main__':
    unittest.main()
