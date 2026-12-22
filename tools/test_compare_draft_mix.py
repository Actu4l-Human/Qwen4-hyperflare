import copy
import unittest

import compare_draft_mix as compare


def receipt():
    waves = []
    for kind, n, elapsed, total, offered, accepted in [('python', 1, 3., 12, 10, 5), ('code', 2, 1., 2, 2, 2)]:
        rows = [dict(request_sha256=str(i) + ('0' if n == 1 else '1') * 63, seed=i, valid=True,
                     cached_tokens=0, first_delta_s=.2, completion_tokens=total, prompt_tokens=55,
                     correct=True if n == 1 else None) for i in range(n)]
        waves.append(dict(kind=kind, clients=n, rows=rows, wall_s=elapsed,
                          counters=dict(mtp_offered=offered, mtp_accepted=accepted)))
    return dict(schema='draft-mix-v1', split='benchmark', seed=123, complete=True,
                sampling_summary={'temperature': {'implied': .7}}, waves=waves)


class CompareDraftTest(unittest.TestCase):
    def test_output_growth_cannot_masquerade_as_shorter_wall_time(self):
        a = receipt()
        b = copy.deepcopy(a)
        b['waves'][0]['rows'][0].update(correct=False, completion_tokens=16)
        result = compare.compare(a, b)
        self.assertEqual(result['all']['control']['acceptance'], 7 / 12)
        self.assertEqual(result['all']['candidate']['correct'], 0)
        self.assertEqual(result['all']['wall_change_pct'], 0.)
        self.assertLess(result['all']['seconds_per_token_change_pct'], 0.)
        self.assertEqual(result['by_kind']['code']['candidate']['graded'], 0)

    def test_matching_one_response_does_not_attribute_a_bursts_counters_to_it(self):
        a = receipt()
        self.assertNotIn('same_output', compare.compare(a, a))
        for wave in a['waves']:
            for row in wave['rows']:
                row.update(answer_sha256='e' * 64, truncated=False)
        b = copy.deepcopy(a)
        b['waves'][1]['rows'][1]['answer_sha256'] = 'd' * 64
        result = compare.compare(a, b)
        self.assertEqual(result['all']['candidate']['requests'], 3)
        matched = result['same_output']
        self.assertEqual(matched['control']['requests'], 1)
        self.assertEqual(matched['candidate']['acceptance'], .5)
        b['waves'][0]['rows'][0]['completion_tokens'] += 1
        self.assertNotIn('same_output', compare.compare(a, b))

    def test_unobserved_neural_counters_are_not_zero(self):
        a = receipt()
        b = copy.deepcopy(a)
        del b['waves'][0]['counters']['mtp_accepted']
        self.assertIsNone(compare.compare(a, b)['all']['candidate']['acceptance'])
        b['waves'][0]['counters'].update(mtp_accepted=11)
        with self.assertRaises(ValueError):
            compare.compare(a, b)

    def test_never_pair_mismatched_cache_inputs_or_sample_settings(self):
        a = receipt()
        for change in (dict(cached_tokens=1), dict(prompt_tokens=35), dict(seed=10), dict(valid=False),
                       dict(request_sha256='0'*64), dict(completion_tokens=None), dict(correct=False)):
            b = copy.deepcopy(a)
            b['waves'][1]['rows'][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare.compare(a, b)
        for change in (dict(split='test'), dict(complete=False), dict(sampling_summary={}),
                       dict(waves=a['waves'][:1]), dict(waves=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare.compare(a, a | change)

    def test_fixed_schedules_with_missing_replies_are_not_timing_wins(self):
        a = receipt()
        for bad in (float('inf'), -1.0, True, float('nan')):
            a['waves'][0]['wall_s'] = bad
            with self.assertRaises(ValueError):
                compare.compare(a, a)
