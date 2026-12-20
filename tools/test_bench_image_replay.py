import unittest

import bench_image_replay as bench


class ImageReplay(unittest.TestCase):
    def test_counter_proof_cannot_be_replaced_by_latency(self):
        counts = dict(hits=1, misses=1, encodes=1, pairs=0)
        self.assertTrue(bench.confirmed('packed', 'duplicate', counts))
        self.assertFalse(bench.confirmed('packed', 'duplicate', dict(counts, encodes=2)))
        self.assertFalse(bench.confirmed('packed', 'duplicate', dict(counts, misses=None)))
        self.assertFalse(bench.confirmed('packed', 'isolated', counts))
        self.assertFalse(bench.confirmed('packed', 'unscoped', counts))
        self.assertFalse(bench.confirmed('packed', 'cold', dict(hits=0, misses=2, pairs=0, encodes=2)))
        self.assertTrue(bench.confirmed('cache', 'cold', dict(hits=0, misses=2, pairs=0, encodes=2)))
        self.assertTrue(bench.confirmed('baseline', 'cold', {}))
        self.assertFalse(bench.confirmed('baseline', 'cold', counts))

    def test_cross_scope_control_is_identical_and_replay_moves_the_same_bytes(self):
        cases = dict(bench.cases(23))
        cold, _, salt = cases['cold'][0]
        isolated, _, other = cases['isolated'][0]
        self.assertEqual(cold, isolated)
        self.assertNotEqual(salt, other)
        self.assertIsNone(cases['unscoped'][0][2])

        def images(messages):
            return [p for p in messages[0]['content'] if p['type'] == 'image_url']

        a, b = images(cold)
        self.assertNotEqual(a, b)
        reversed_messages, _, reversed_salt = cases['reversed'][0]
        self.assertEqual(images(reversed_messages), [b, a])
        self.assertEqual(salt, reversed_salt)
        shifted = cases['shifted'][0][0]
        self.assertEqual(images(shifted), [a, b])
        self.assertGreater(len(shifted[0]['content'][0]['text']), len(cold[0]['content'][0]['text']))
        for role in ('duplicate', 'parallel_isolated'):
            (first, _, left), (second, _, right) = cases[role]
            self.assertEqual(images(first), images(second))
            self.assertNotEqual(first, second)
            self.assertEqual(left == right, role == 'duplicate')

    def test_order_matters_and_both_images_are_required(self):
        self.assertTrue(bench.correct('Blue, red.', ('blue', 'red')))
        self.assertFalse(bench.correct('Red blue', ('blue', 'red')))
        self.assertFalse(bench.correct('Red', ('red', 'red')))
        self.assertFalse(bench.correct('Blue, red, red', ('blue', 'red')))

    def test_p95_uses_high_tail(self):
        self.assertEqual(bench.p95([9, 1, 4]), 9)
        self.assertEqual(bench.p95(range(20, 0, -1)), 19)
