"""Run with the Ignition interpreter and TRITON_INTERPRET=1 (no GPU needed)."""
import os
import unittest

import bench_qsa_grouped as bench


@unittest.skipUnless(os.environ.get('TRITON_INTERPRET') == '1', 'requires CPU Triton interpreter')
class QsaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.ops = bench.load_candidate()

    @staticmethod
    def launch(fn, grid, *args, **kwargs):
        fn[grid](*args, **kwargs)

    def test_ragged_request_boundary_causal_page_and_padding(self):
        t = self.torch
        query = t.ones((12, 4, 128))
        cache = t.empty((5, 16, 136))
        cache.copy_(t.arange(1, 6)[:, None, None])
        table = t.tensor([[3, 1, -1], [4, 2, -1]], dtype=t.int32)[:, :2]
        positions = t.tensor([59, 63, 67, *range(61, 69), -1])
        counts = t.full((12,), -1, dtype=t.int32)
        merge = counts.clone()
        scores = t.full((12, 35), -99.)[:, :32]
        self.ops.grouped_score(self.launch, query, positions, t.tensor([66, 68]),
                               t.tensor([0, 3, 11], dtype=t.int32), cache, table,
                               scores, counts, merge, 32, 16)
        self.assertEqual(counts.tolist(), [15, 16, 16, 15, 15, 16, 16, 16, 16, 17, 17, 0])
        self.assertTrue(t.equal(merge, counts))
        expected = t.full_like(scores, -99.)
        for row, n in enumerate(counts.tolist()):
            for group in range(n):
                expected[row, group] = (table[int(row >= 3), group // 16] + 1) * 4 * 128 ** .5
        t.testing.assert_close(scores, expected)

    def test_ties_straddle_partitions_and_stale_suffix_never_wins(self):
        t = self.torch
        scores = t.full((4, 16392), 1000.)[:, :16384]
        lengths = t.tensor([16383, 7027, 3, 0], dtype=t.int32)
        scores[0, :16383] = 1.
        scores[0, 15989:16012] = 1.0000001192092896
        scores[1, :7027] = t.arange(7027) % 19
        scores[2, :3] = t.tensor([2., 0., 2.])
        scratch = bench.workspace(t, scores)
        self.ops.parallel_topk(self.launch, scores, lengths, **scratch)
        for row, n in enumerate(lengths.tolist()):
            expected = sorted(range(n), key=lambda i: (-float(scores[row, i]), i))[:512]
            ids = scratch['stable_ids'][row].tolist()
            self.assertEqual(sorted(i for i in ids if i != -1), sorted(expected))
            for col, index in enumerate(ids):
                self.assertEqual(float(scratch['stable_values'][row, col]),
                                 float(scores[row, index]) if index >= 0 else -float('inf'))
