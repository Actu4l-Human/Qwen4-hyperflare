import unittest

from bench_scheduler import histogram_p95


class HistogramTest(unittest.TestCase):
    def test_subtracts_server_history_before_finding_a_cumulative_quantile(self):
        # The historic slow burst is not part of the measured 20 requests.
        before = {0.01: 0, 0.1: 0, 1.0: 100, float('inf'): 100}
        after = {0.01: 12, 0.1: 19, 1.0: 119, float('inf'): 120}
        self.assertEqual(histogram_p95(before, after, 20), 0.1)
        self.assertIsNone(histogram_p95(before, after, 18))

    def test_unavailable_counts_resets_and_unbounded_tail_are_not_finite_measurements(self):
        inf = float('inf')
        for start, end in (({}, {}), ({1: 5, inf: 5}, {1: 2, inf: 8}),
                           ({1: 7, inf: 7}, {1: 9, inf: 10}),
                           ({1: 1, inf: 2}, {1: 5, inf: 5}),
                           ({1: 0, inf: 0}, {2: 3, inf: 3})):
            self.assertIsNone(histogram_p95(start, end, 3))
