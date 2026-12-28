"""CPU-only contracts: run with the managed accuracy exporter's Python."""
from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(
    all(find_spec(name) for name in ('b12x', 'hyperflare_recipes', 'ignition')),
    'requires the managed exporter environment',
)
class AttentionAccuracyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from hyperflare_recipes.recipes.qwen38 import attention

        cls.torch = torch
        cls.attention = attention

    def test_sm121_long_fp8_prefill_runs_native_attention(self):
        for rows, cc, cache_only in (
            (512, (12, 1), False),
            (513, (12, 1), False),
            (2048, (12, 1), False),
            (513, (12, 0), False),
            (513, (12, 1), True),
        ):
            with self.subTest(rows=rows, capability=cc, cache_only=cache_only):
                self.check_prefill_dispatch(rows, cc, cache_only)

    def check_prefill_dispatch(self, rows, cc, cache_only):
        from ignition.preparation.tuning import RecordedPreparationSession

        a, torch = self.attention, self.torch
        cpu, cuda = torch.device('cpu'), torch.device('cuda:0')
        norm = torch.nn.RMSNorm(256, eps=1e-6)
        index_norm = SimpleNamespace(weight=torch.ones(128))
        module = SimpleNamespace(config=SimpleNamespace(rms_norm_eps=1e-6), q_norm=norm, k_norm=norm,
                                 indexer=SimpleNamespace(q_layernorm=index_norm, k_layernorm=index_norm))
        scratch = a.QSAScratch.allocate(rows, cpu, q_heads=16, kv_heads=2, hidden_size=1)
        state = a.QSAState.allocate(pages=32, slots=1, device=cpu)
        metadata = a.QSAMetadata.allocate(tokens=rows, batch=1, context=2048, device=cpu)
        rotary = a.RotaryTables(torch.ones(2048, 32), torch.zeros(2048, 32), torch.zeros(32, dtype=torch.int64))
        source = SimpleNamespace(shape=scratch.output.shape, dtype=torch.bfloat16, device=cuda, is_cuda=True)
        weight = torch.empty(1, 1, dtype=torch.bfloat16)
        weights = dict.fromkeys(('qkv_proj', 'indexer.index_qk_proj', 'o_proj'), weight)
        weights.update(k_scale=torch.ones(1), v_scale=torch.ones(1))
        session = Mock(spec=RecordedPreparationSession)
        # Keep planning and the functional dispatch real. Stop at compilation and CUDA submission.
        with (
            patch.object(torch.cuda, 'get_device_capability', return_value=cc),
            patch.object(a, 'UnquantizedProjection'),
            patch.object(a.qsa, 'bind', autospec=True) as bind,
            patch.object(a.qsa, 'run', autospec=True) as run,
        ):
            prepared = a.PreparedAttention(module, weights, source, scratch, state, metadata, rotary,
                                           session=session, name='prefill', cache_only=cache_only)
            prepared.functional(session=session)
            prepared.functional_qsa(scratch.output, prepared.binding_kwargs, prepared.dynamic(),
                                    torch.empty(0, dtype=torch.uint8))

        bind.assert_called_once()
        query = bind.call_args.args[0].query
        self.assertEqual(query.max_q_rows, rows)
        self.assertEqual(query.kv_dtype, 'float8_e4m3fn')
        self.assertFalse(query.selected_forward_fp8)
        run.assert_called_once()
        self.assertIs(run.call_args.args[0], bind.return_value)
        self.assertEqual(run.call_args.kwargs['cache_only'], cache_only)
        self.assertFalse(run.call_args.kwargs['selection_only'], 'native QSA must also run attention')
        self.assertFalse(run.call_args.kwargs.get('groups_only', False))

    def test_only_direct_sm121_bf16_and_fp8_candidates_require_four_kv_warps(self):
        from b12x.preparation import DeviceIdentity

        torch, qsa = self.torch, self.attention.qsa
        gb10 = DeviceIdentity('nvidia', (12, 1), 48, 'gb10')
        gb202 = DeviceIdentity('nvidia', (12, 0), 170, 'gb202')
        b200 = DeviceIdentity('nvidia', (10, 0), 148, 'b200')
        caps = qsa.Caps(
            device='cuda:0', max_batch=1, max_raw_state_slots=1, max_q_rows=65, max_seq_len=4096,
            num_main_cache_pages=64, num_compressed_cache_pages=64, main_page_size=64, compressed_page_size=16,
            q_heads=32, kv_heads=2, kv_dtype=torch.float8_e4m3fn,
        )
        baseline_plan = qsa.plan(caps)
        tuning = baseline_plan.contract
        for device, shape, expected in (
            (gb10, {}, {4}),
            (gb10, {'kv_dtype': None, 'kv_format': 'bfloat16'}, {4}),
            (gb10, {'q_heads': 16, 'kv_heads': 1, 'max_q_rows': 129}, {4}),
            (gb10, {'max_q_rows': 64}, {1, 2, 4}),
            (gb10, {'q_heads': 16, 'kv_heads': 1, 'max_q_rows': 128}, {1, 2, 4}),
            (gb10, {'attention_splits': 2}, {1, 2, 4}),
            (gb10, {'q_heads': 64}, {1, 2, 4}),
            (gb10, {'kv_dtype': None, 'kv_format': 'nvfp4_4o6kv'}, {1, 2, 4}),
            # FlashInfer enforces the same direct-prefill constraint on SM120 as on SM121.
            (gb202, {}, {4}),
            (gb202, {'kv_dtype': None, 'kv_format': 'bfloat16'}, {4}),
            (gb202, {'max_q_rows': 64}, {1, 2, 4}),
            (b200, {}, {1, 2, 4}),
            (None, {}, {1, 2, 4}),
        ):
            query = qsa.plan(replace(caps, **shape)).query
            for effort in ('off', 'default', 'audit'):
                with self.subTest(device=device, shape=shape, effort=effort):
                    candidate = replace(query, autotune_effort=effort)
                    default = tuning.default_config(candidate, device)
                    want = expected if effort != 'off' else ({4} if expected == {4} else {2})
                    configs = {cfg for _, cfg in tuning.choices(candidate, device)}
                    self.assertIn(default, configs)
                    self.assertEqual({cfg.sparse_gqa_direct_kv_warps for cfg in configs}, want)

        # Explicit diagnostics pins, also used by selection-only callers, are not autotuned.
        query = baseline_plan.query
        for warps in (1, 2, 4):
            pin = replace(tuning.default_config(query, gb10), sparse_gqa_direct_kv_warps=warps)
            self.assertEqual(tuning.configure(query, device=gb10, override=pin).pinned, pin)


if __name__ == '__main__':
    unittest.main()
