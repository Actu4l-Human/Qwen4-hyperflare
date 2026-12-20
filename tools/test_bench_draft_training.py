"""CPU checks for the one-anchor distillation pilot (no checkpoint required)."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import bench_draft_training as pilot


class DraftTrainingTest(unittest.TestCase):
    def test_prefix_stops_even_when_later_proposals_match(self):
        self.assertEqual(pilot.accepted_prefix([1, 2, 3], [1, 4, 3]), 1)
        self.assertEqual(pilot.accepted_prefix([1, 2], [3, 2]), 0)
        self.assertEqual(pilot.accepted_prefix([1, 2], [1, 2]), 2)
        with self.assertRaises(ValueError):
            pilot.accepted_prefix([1, 2], [3])

    def test_split_rejects_identical_tokenized_prompts_across_kinds(self):
        prompts = [('code', [1, 2]), ('edit', [3, 4]), ('agent', [5, 6]),
                   ('code', [7]), ('edit', [8]), ('agent', [1, 2])]
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            pilot.split_prompts(prompts)

    def test_teacher_taps_exclude_padding_and_keep_layer_order(self):
        taps = pilot.Taps((19, 23), 2)
        taps(None, 19, [1, 2, 99])
        with self.assertRaises(ValueError):
            taps.ordered()
        taps(None, 23, [4, 5, 98])
        self.assertEqual(taps.ordered(), [[1, 2], [4, 5]])

    @unittest.skipUnless(find_spec('torch'), 'requires the managed Python for tiny CPU tensor checks')
    def test_future_block_rows_cannot_change_earlier_predictions_or_stop_gradients(self):
        import torch

        rng = torch.Generator(device='cpu').manual_seed(417)
        config = SimpleNamespace(layers=1, block_size=8, conv_group_size=2, text={
            'head_dim': 4, 'rms_norm_eps': 1e-6, 'sliding_window': 16,
            'rope_parameters': {'rope_theta': 10000000}, 'dflash_config': {'selector_top_k': 4}})

        def tensor(*shape):
            return torch.randn(shape, generator=rng, dtype=torch.bfloat16, device='cpu') * 0.3

        weights = {'fc.weight': tensor(8, 40), 'hidden_norm.weight': tensor(8), 'norm.weight': tensor(8)}
        shapes = {'input_layernorm': (8,), 'post_attention_layernorm': (8,),
                  'self_attn.q_proj': (8, 8), 'self_attn.k_proj': (4, 8), 'self_attn.v_proj': (4, 8),
                  'self_attn.o_proj': (8, 8), 'self_attn.q_norm': (4,), 'self_attn.k_norm': (4,),
                  'mlp.up_proj': (16, 8), 'mlp.gate_proj': (16, 8), 'mlp.down_proj': (8, 16)}
        for name, shape in shapes.items():
            weights[f'layers.0.{name}.weight'] = tensor(*shape).float().requires_grad_()
        for name in ('mlp_conv', 'attention_conv'):
            weights[f'layers.0.{name}.kernel_projection.weight'] = tensor(16, 8)
            weights[f'layers.0.{name}.base_kernel'] = tensor(2, 2, 8)
        example = SimpleNamespace(features=tensor(4, 40), inputs=torch.tensor([0] + [31] * 7),
                                  logits=tensor(7, 32).float())
        embedding = tensor(32, 8)
        args = (torch, config, weights, embedding)
        with torch.no_grad():
            original = pilot.draft_rows(*args, example)
            example.inputs[4:] = 2
            changed = pilot.draft_rows(*args, example)
            self.assertTrue(torch.equal(original[:3], changed[:3]))
            self.assertFalse(torch.equal(original[3:], changed[3:]))
        loss = pilot.evaluate_block(*args, tensor(32, 8), example)
        loss.backward()
        for name in ('self_attn.v_proj', 'mlp.down_proj'):
            grad = weights[f'layers.0.{name}.weight'].grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0.0)

    def test_projection_separates_optimizer_from_offline_features(self):
        sizes = pilot.project_bytes(parameters=100, updated=20, features=32, vocabulary=1000)
        self.assertEqual(sizes['draft_with_adamw'], 80 * 2 + 20 * 16)
        self.assertEqual(sizes['all_draft_with_adamw'], 1600)
        self.assertEqual(sizes['million_token_bf16_taps_and_logits'], 2_064_000_000)
        self.assertEqual(sizes['million_token_bf16_taps_top32_int32_bf16'], 256_000_000)


if __name__ == '__main__':
    unittest.main()
