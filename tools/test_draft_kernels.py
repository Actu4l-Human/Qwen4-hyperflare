"""CPU checks with the managed exporter, PYTHONPATH pointing at NEXT recipes and TRITON_INTERPRET=1."""
import importlib.util
import os
import sys
import tempfile
import unittest

if __package__:
    from .bench_draft_kernels import variant
else:
    from bench_draft_kernels import variant


@unittest.skipUnless(os.environ.get('TRITON_INTERPRET') == '1' and
                     importlib.util.find_spec('hyperflare_recipes'), 'requires managed Triton interpreter')
class DraftKernelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch

    def variant(self, name, component):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        loaded = variant(tmp, name, component)
        self.addCleanup(sys.modules.pop, loaded.__name__)
        return loaded

    def test_uniform_search_never_increases_any_block_error(self):
        t = self.torch
        v = self.variant('mse-head', 'vocabulary')
        weight = t.randn(7, 8, 16, generator=t.Generator().manual_seed(271)).bfloat16().float()
        weight[0].zero_()
        weight[1] *= 1e-6
        scale = 2688. / weight.abs().amax()
        bounds = t.tensor(v._E2M1_BOUNDS)
        levels = t.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
        base = weight.abs().amax(-1) / 6 * scale
        def error(s):
            gain = (s.float() / scale).unsqueeze(-1)
            codes = t.bucketize(weight.abs() / gain.clamp_min(1e-30), bounds)
            return (weight.abs() - levels[codes] * gain).square().sum(-1)
        original = error(base.clamp_max(448).to(t.float8_e4m3fn))
        best = v._minimum_error_scale(weight, base, scale, bounds, levels)
        self.assertEqual(best.dtype, t.float8_e4m3fn)
        self.assertTrue((error(best) <= original).all())
        self.assertLess(error(best).sum(), original.sum())
        self.assertTrue((best[0].float() == 0).all())

    def test_sorted_shortlist_keeps_score_identity_penalties_and_mask(self):
        t = self.torch
        s = self.variant('sorted-head', 'draft_sampling')
        ids = t.tensor([[35, 9, 30, 0]])
        scores = t.tensor([[3., 99., 2., 1.]])
        histogram = t.zeros(1, 64, dtype=t.int32)
        histogram[0, 35] = 1
        params = t.tensor([[1., 1., 0., 2., .25, .125]])
        mask = t.tensor([[-1 ^ (1 << 9), -1]], dtype=t.int32)
        keys = t.empty(64, dtype=t.int64)
        maximum, valid = t.empty(1), t.empty(1, dtype=t.bool)
        one = t.ones(1, dtype=t.int32)
        s._draft_shortlist_score_candidates[(1,)](scores, ids, histogram, t.tensor([[35]]),
            t.tensor([0]), one, one, one, one, one, params, mask, one, keys, maximum, valid,
            t.empty_like(one), t.empty(1), 64, 2, 1, 4, 4, CAPACITY=1, BATCH=1, V=64,
            PREFIX=1, SUPPORT=4, POOL=64, K=64, RUNNING=1)
        self.assertTrue(valid.item())
        self.assertEqual(maximum.item(), 2.)
        self.assertEqual((2147483647 - (keys[:4] & 2147483647)).tolist(), [0, 9, 30, 35])
        self.assertEqual((keys[3:] == -(2**63)).sum().item(), 60)
        self.assertEqual((keys[[0, 2, 3]] >> 32).int().view(t.float32).tolist(), [1., 2., 1.])
        self.assertLess(keys[1], keys[0])

    def test_packed_scores_follow_owner_prefix_and_skip_padding(self):
        t = self.torch
        s = self.variant('compact-verify', 'speculation')
        starts = t.tensor([0, 2, 3], dtype=t.int32)
        owners = t.tensor([0, 0, 1, 1])
        slots = t.tensor([1, 0])
        hist = t.zeros(2, 32, dtype=t.int32)
        hist[0, 4] = 1
        params = t.tensor([[1., 1., 0., 2., 0., 0.], [1., 1., 0., 4., 0., 0.]])
        logits = t.full((4, 32), 4.)
        scores, maxima = t.empty_like(logits), t.empty(4)
        mask = t.full((2, 1), -1, dtype=t.int32)
        mask[1, 0] = -1 ^ (1 << 10)
        s._target_scores_kernel[(4, 1)](logits, hist, t.tensor([[4, 1], [5, 2]]), slots, params, mask,
            t.tensor([0, 1]), t.tensor([2, 1]), slots, slots, slots, mask, scores, maxima,
            32, 1, 0, 2, 4, CAPACITY=2, WIDTH=3, V=32, PREFIX_OFFSET=0, MAX_PREFIX=2,
            HAS_3D_GRAMMAR=False, HAS_TOKEN_LIMITS=True, HAS_SAMPLE_INDICES=False,
            HAS_ASYNC_GRAMMAR=False, HAS_ROW_OFFSETS=False, MAX_PACKED_ROWS=1,
            ASYNC_MASK_WORDS=1, MAX_MASK_ROWS=1, COL_OFFSET=0, TOTAL_WIDTH=3, BLOCK=32,
            BLOCKS=1, PackedRequests=owners, PackedStarts=starts, PACKED_BATCH=2)
        self.assertEqual(scores[:3, 4].tolist(), [4., 1., 2.])
        self.assertEqual(scores[:3, 10].tolist(), [-t.inf, -t.inf, 4.])
        self.assertTrue(maxima[3].isnan())
    def test_compact_chain_rejection_and_short_bonus_are_read_only(self):
        t = self.torch
        s = self.variant('compact-verify', 'speculation')
        draft = t.zeros(2, 2, 32)
        draft[0, 0, 9] = draft[0, 1, 14] = 1
        draft[1] = t.nan
        target = t.zeros(4, 32)
        target[0, 9] = target[1, 17] = target[2, 20] = target[3, 11] = 1
        orig = draft.clone(), target.clone()
        ids = t.tensor([[9, 14], [0, 0]], dtype=t.int32)
        limits = t.tensor([3, 1], dtype=t.int32)
        indices = t.tensor([0, 1, 2, 3, -1, -1])
        valid = t.ones(2, dtype=t.bool)
        pos, accepted, count, offered, independent, emitted = [t.empty_like(limits) for _ in range(6)]
        u = t.empty(2)
        seeds = t.tensor([591, 42])
        inc = t.empty_like(seeds)
        tokens, survival = t.empty(2, 3, dtype=t.int64), t.empty(2, 2)
        kw = dict(COMPACT_ROWS=4, WIDTH=3, VOCAB=32, COMPACT_TARGET=True, LIMITED=True, HAS_DUMMY=False)
        s._verify_chain_prefix_kernel[(2,)](draft, target, ids, valid, indices, limits, limits, target,
            seeds, t.zeros_like(seeds), pos, u, independent, emitted, tokens, accepted, count, offered,
            inc, survival, DRAW_RES=4, **kw)
        sums, last = t.empty(2, 2), t.empty(2, 2, dtype=t.int32)
        args = draft, target, indices, limits, limits, target, pos
        s._verify_chain_residual_sum_kernel[(2, 2)](*args, sums, last, CHUNKS=2, BLOCK=16, **kw)
        s._verify_chain_residual_sample_kernel[(2,)](*args, u, sums, last, tokens, CHUNKS=2,
                                                     CHUNKS_PAD=16, BLOCK=16, **kw)
        self.assertEqual(count.tolist(), [2, 1])
        self.assertEqual(accepted.tolist(), [1, 0])
        self.assertEqual(tokens[0].tolist(), [9, 17, -1])
        self.assertEqual(tokens[1, 0].item(), 11)
        self.assertEqual(survival[0].tolist(), [1., 0.])
        t.testing.assert_close((draft, target), orig, equal_nan=True)
