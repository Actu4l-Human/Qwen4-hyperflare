"""CPU tests for the scheduler used by the full-checkpoint GPU benchmark."""

import unittest
from types import SimpleNamespace

import bench_layers
from bench_layers import LayerPacing, overlap_gaps, pack_ple_rows


class LayerPacingTest(unittest.TestCase):
    def trace(self, layers_per_slice, decode_steps=3):
        trace = []
        remaining = iter(range(decode_steps))
        next_token = next(remaining, None)

        def ready():
            return next_token is not None

        def decode():
            nonlocal next_token
            trace.append(('decode', next_token))
            next_token = next(remaining, None)

        def prefill(on_layer):
            for layer in range(1, 6):
                trace.append(('layer', layer))
                if on_layer is not None:
                    on_layer(layer)
            trace.append(('arrival token', 0))
            return 'result'

        scheduler = LayerPacing(layers=5, layers_per_slice=layers_per_slice)
        result, slices = scheduler.prefill(prefill, ready=ready, decode=decode)
        self.assertEqual(result, 'result')
        return trace, slices

    def test_decodes_between_real_layers_and_keeps_tail(self):
        trace, slices = self.trace(2)
        self.assertEqual(trace, [
            ('layer', 1), ('layer', 2), ('decode', 0),
            ('layer', 3), ('layer', 4), ('decode', 1),
            ('layer', 5), ('arrival token', 0),
        ])
        self.assertEqual(slices, ((0, 2), (2, 4), (4, 5)))

    def test_no_decode_or_opt_out_executes_full_prompt_without_yield(self):
        off = self.trace(0)
        self.assertEqual(off, self.trace(2, decode_steps=0))
        self.assertEqual(off, ([('layer', 1), ('layer', 2), ('layer', 3), ('layer', 4),
                               ('layer', 5), ('arrival token', 0)], ((0, 5),)))

    def test_stops_yielding_when_decode_drains(self):
        trace, slices = self.trace(1, decode_steps=1)
        self.assertEqual(trace, [('layer', 1), ('decode', 0), ('layer', 2), ('layer', 3),
                                 ('layer', 4), ('layer', 5), ('arrival token', 0)])
        self.assertEqual(slices, ((0, 1), (1, 5)))

    def test_readiness_is_rechecked_if_the_first_budget_boundary_is_idle(self):
        trace = []
        layer = 0

        def forward(after_layer):
            nonlocal layer
            for layer in range(1, 6):
                after_layer(layer)

        scheduler = LayerPacing(layers=5, layers_per_slice=2)
        _, slices = scheduler.prefill(forward, ready=lambda: layer in (0, 3),
                                      decode=lambda: trace.append(layer))
        self.assertEqual(trace, [3])
        self.assertEqual(slices, ((0, 3), (3, 5)))

    def test_new_arrival_interrupts_even_when_decode_is_idle_then_deadlines_drive_decode(self):
        trace = []
        pending = True
        layer = 0

        def forward(after_layer):
            nonlocal layer
            for layer in range(1, 9):
                after_layer(layer)

        def request():
            nonlocal pending
            trace.append(('request', layer))
            pending = False

        _, slices = LayerPacing(8, 1).prefill(
            forward, ready=lambda: 3 <= layer < 7, decode=lambda: trace.append(('decode', layer)),
            deadline=lambda: layer in (1, 4, 6, 7, 8),
            request_ready=lambda: pending and layer >= 2, request=request)
        self.assertEqual(trace, [('request', 2), ('decode', 4), ('decode', 6)])
        self.assertEqual(slices, ((0, 2), (2, 4), (4, 6), (6, 8)))

    def test_fixed_slices_service_simultaneous_work_at_one_boundary_decode_first(self):
        trace = []
        layer = 0

        def forward(after_layer):
            nonlocal layer
            for layer in range(1, 6):
                after_layer(layer)

        _, slices = LayerPacing(5, 3).prefill(
            forward, ready=lambda: True, decode=lambda: trace.append(('decode', layer)),
            request_ready=lambda: layer >= 1, request=lambda: trace.append(('request', layer)))
        self.assertEqual(trace, [('decode', 3), ('request', 3)])
        self.assertEqual(slices, ((0, 3), (3, 5)))

    def test_deadline_reserves_measured_decode_and_layer_time(self):
        due = bench_layers.decode_due
        self.assertFalse(due(250, elapsed_ms=120, decode_ms=80, layer_ms=25))
        self.assertTrue(due(250, elapsed_ms=145, decode_ms=80, layer_ms=25))
        self.assertTrue(due(250, elapsed_ms=120, decode_ms=80, layer_ms=55))
        self.assertTrue(due(250, elapsed_ms=90, decode_ms=80, layer_ms=20, request_ms=75))
    def test_invalid_slice_size_does_not_silently_disable_pacing(self):
        for size in (-1, 5, 6):
            with self.subTest(size=size), self.assertRaises(ValueError):
                LayerPacing(layers=5, layers_per_slice=size)


class LayerBenchmarkTest(unittest.TestCase):
    def test_grade_exposes_latency_win_that_costs_more_than_fixed(self):
        def row(worst, ttft, short, wall):
            return {'all_decode_gap_ms': {'max': worst}, 'arrival_ttft_ms': ttft,
                    'request_ttft_ms': short, 'workload_ms': wall}

        compared = bench_layers.compare_trials(
            [row(200, 1100, 120, 2200), row(260, 1000, 110, 2100)],
            [row(240, 1200, 200, 2000), row(250, 1300, 210, 2000)])
        self.assertEqual(compared['median_paired_delta_ms'],
                         {'worst_gap': -15, 'arrival_ttft': -200, 'request_ttft': -90, 'workload': 150})
        self.assertEqual(compared['grade'], 'tradeoff')
    def test_grade_catches_stream_stall_after_long_request_completed(self):
        def row(overlap, worst):
            return {'overlap_decode_gap_ms': {'max': overlap}, 'all_decode_gap_ms': {'max': worst},
                    'arrival_ttft_ms': 1000, 'request_ttft_ms': 200, 'workload_ms': 3000}

        compared = bench_layers.compare_trials([row(140, 330)], [row(200, 220)])
        self.assertEqual(compared['median_paired_delta_ms']['worst_gap'], 110)
        self.assertEqual(compared['grade'], 'worse')

    def test_overlap_gaps_include_wait_until_first_post_arrival_decode(self):
        self.assertEqual(overlap_gaps([0, 2, 5, 8, 10], arrival=2, finished=6), [3, 3])
        self.assertEqual(overlap_gaps([0, 2, 8, 10], arrival=2, finished=6), [6])

    def test_ple_rows_follow_packed_hash_order_across_shard_offsets(self):
        sources = (SimpleNamespace(path='a', offset=2, nbytes=4),
                   SimpleNamespace(path='b', offset=1, nbytes=4))
        mappings = {'a': b'XXaAbBYYYY', 'b': b'XcCdDZZ'}
        self.assertEqual(pack_ple_rows([3, -1, 0, 2], mappings, sources, row_bytes=2),
                         b'dD\0\0aAcC')
        with self.assertRaises(ValueError):
            pack_ple_rows([4], mappings, sources, row_bytes=2)
        with self.assertRaises(ValueError):
            pack_ple_rows([-2], mappings, sources, row_bytes=2)


if __name__ == '__main__':
    unittest.main()
