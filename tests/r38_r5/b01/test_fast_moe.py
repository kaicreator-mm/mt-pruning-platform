import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for rel in ('scripts/r38_r4/l02', 'scripts/r38_r5/b01', str(Path(__file__).resolve().parent)):
    sys.path.insert(0, str(ROOT / rel))

import torch
from torch import nn

import fast_moe
import kv_generate
import test_kv_generate as toy
from adapter import MultiLayerOutputAdapter

LAYERS = (3, 11, 23, 37)


def routed_mlp():
    return toy.ToyMoE(toy.WIDTH, 6, experts=10, top_k=8)


class GroupedMoETests(unittest.TestCase):
    def test_forward_and_input_gradient_match_pinned_moe_bitwise(self):
        torch.manual_seed(21)
        mlp = routed_mlp()
        for tokens in (1, 3, 7, 16):
            base = torch.randn(1, tokens, toy.WIDTH)
            for requires_grad in (False, True):
                mine, reference = base.clone().requires_grad_(requires_grad), base.clone().requires_grad_(requires_grad)
                actual = fast_moe.grouped_moe(mlp, mine, toy.decode_toy)
                expected = mlp(reference)
                self.assertTrue(torch.equal(actual, expected))
                if requires_grad:
                    actual.square().sum().backward()
                    expected.square().sum().backward()
                    self.assertTrue(torch.equal(mine.grad, reference.grad))

    def test_run_blocks_matches_block_by_block_reference_with_checkpointing(self):
        torch.manual_seed(23)
        model = nn.ModuleList(toy.Block() for _ in range(48))
        for index, block in enumerate(model):
            if index % 3:
                block.mlp = routed_mlp()
            for parameter in block.parameters():
                parameter.requires_grad_(False)
        adapter = MultiLayerOutputAdapter(toy.WIDTH, LAYERS, rank=2, alpha=4)
        with torch.no_grad():
            for name, parameter in adapter.named_parameters():
                if name.endswith('up.weight'):
                    parameter.copy_(torch.randn_like(parameter) * 0.02)
        other = MultiLayerOutputAdapter(toy.WIDTH, LAYERS, rank=2, alpha=4)
        other.load_state_dict(adapter.state_dict())
        x = torch.randn(1, 5, toy.WIDTH)

        def pinned(block, value, hook, experts):
            # The pinned path calls the block's own MoE module.
            return kv_generate.prefill_block(block, value, hook, toy.THETA, None)[0]

        def grouped(block, value, hook, experts):
            return kv_generate.prefill_block(block, value, hook, toy.THETA, experts)[0]

        for training in (False, True):
            for candidate, block_forward in ((adapter, grouped), (other, pinned)):
                fast_moe.run_blocks(model, x, candidate, LAYERS, kv_generate.rot, training=training,
                                    decode=toy.decode_toy, block_forward=block_forward).square().mean().backward()
            for (name, parameter), (_, expected) in zip(adapter.named_parameters(), other.named_parameters()):
                self.assertTrue(torch.equal(parameter.grad, expected.grad), name)

    def test_run_blocks_accepts_the_real_block_forward_signature(self):
        """The production path passes kv_generate.prefill_block itself: its fourth positional
        parameter is the RoPE theta, so the expert function must go by keyword."""
        torch.manual_seed(29)
        model = nn.ModuleList(toy.Block() for _ in range(48))
        for index, block in enumerate(model):
            if index % 3:
                block.mlp = routed_mlp()
            for parameter in block.parameters():
                parameter.requires_grad_(False)
        adapter = MultiLayerOutputAdapter(toy.WIDTH, LAYERS, rank=2, alpha=4)
        other = MultiLayerOutputAdapter(toy.WIDTH, LAYERS, rank=2, alpha=4)
        other.load_state_dict(adapter.state_dict())
        x = torch.randn(1, 5, toy.WIDTH)

        def pinned(block, value, hook, experts):
            # The production path relies on prefill_block's own RoPE theta; the pinned
            # comparison uses the same theta and the block's own MoE module.
            return kv_generate.prefill_block(block, value, hook, kv_generate.ROPE_THETA, None)[0]

        for training in (False, True):
            direct = fast_moe.run_blocks(model, x, adapter, LAYERS, kv_generate.rot, training=training,
                                         decode=toy.decode_toy, block_forward=kv_generate.prefill_block)
            reference = fast_moe.run_blocks(model, x, other, LAYERS, kv_generate.rot, training=training,
                                            decode=toy.decode_toy, block_forward=pinned)
            loss = reference.square().mean()
            self.assertTrue(torch.equal(direct, reference))
            if training:
                direct.square().mean().backward()
                loss.backward()
                for (name, parameter), (_, expected) in zip(adapter.named_parameters(), other.named_parameters()):
                    self.assertTrue(torch.equal(parameter.grad, expected.grad), name)

    def test_run_blocks_refuses_mismatched_adapter_or_trainable_base(self):
        model = nn.ModuleList(toy.Block() for _ in range(48))
        for block in model:
            for parameter in block.parameters():
                parameter.requires_grad_(False)
        adapter = MultiLayerOutputAdapter(toy.WIDTH, LAYERS, rank=2, alpha=4)
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            fast_moe.run_blocks(model, torch.randn(1, 2, toy.WIDTH), adapter, (1, 2, 3, 4), kv_generate.rot,
                                training=False, decode=toy.decode_toy, block_forward=kv_generate.prefill_block)
        next(model[0].parameters()).requires_grad_(True)
        with self.assertRaisesRegex(ValueError, 'frozen'):
            fast_moe.run_blocks(model, torch.randn(1, 2, toy.WIDTH), adapter, LAYERS, kv_generate.rot,
                                training=False, decode=toy.decode_toy, block_forward=kv_generate.prefill_block)


if __name__ == '__main__':
    unittest.main()
