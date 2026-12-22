from concurrent.futures import ThreadPoolExecutor
import json
import unittest
from unittest.mock import patch

import bench_draft_mix as mix
import client


class MixTest(unittest.TestCase):
    def test_calibration_cannot_accidentally_replay_an_evaluation_prompt(self):
        seen = set()
        for split in mix.SPLITS:
            for n, task, jobs in mix.schedule(split):
                self.assertEqual(len(jobs), n)
                for job in jobs:
                    prompt = json.dumps(job.messages, sort_keys=True)
                    self.assertNotIn(prompt, seen)
                    seen.add(prompt)
                    if task in ('python', 'config'):
                        self.assertNotIn(job.want, job.messages[0]['content'])

    def test_filtered_waves_preserve_exact_full_schedule_requests(self):
        full = list(mix.schedule('benchmark'))
        subset = list(mix.schedule('benchmark', clients=[1, 4, 8], kinds=['code', 'tools']))
        self.assertEqual(subset, [w for w in full if w[0] != 2 and w[1] in ('code', 'tools')])
        self.assertEqual({(n, k) for n, k, _ in subset},
                         {(1, 'code'), (4, 'code'), (8, 'code'), (1, 'tools'), (4, 'tools'), (8, 'tools')})

    def test_report_separates_concurrency_and_kind_with_real_wall_time(self):
        def sample(n, kind, wall, correct):
            return dict(clients=n, kind=kind, wall_s=wall,
                        counters={'mtp_accepted': 12, 'mtp_offered': 16},
                        rows=[dict(valid=True, correct=correct, completion_tokens=30)] * n)

        report = mix.breakdown([sample(1, 'code', 2, None), sample(4, 'code', 3, None),
                                sample(4, 'tools', 1, False)])
        self.assertEqual(report['code']['4']['tokens_per_s'], 40.)
        self.assertEqual(report['code']['1']['tokens_per_s'], 15.)
        self.assertEqual(report['code']['1']['graded'], 0)
        self.assertEqual(report['tools']['4']['graded'], 4)
        self.assertEqual(report['tools']['4']['correct'], 0)
        self.assertEqual(report['tools']['4']['mtp_acceptance'], .75)

    def test_timing_never_opts_into_confidence_collection(self):
        salts = [mix.cache_scope(split) for split in mix.SPLITS]
        for split, salt in zip(mix.SPLITS, salts, strict=True):
            self.assertEqual(salt.startswith('qwen4-draft-v1:'), split != 'benchmark')
            self.assertNotEqual(salt, mix.cache_scope(split))
        with self.assertRaises(ValueError):
            mix.cache_scope('unrecognized')

    def test_edit_grader_rejects_truncation_or_deleted_lines_even_with_the_new_value(self):
        job = mix.fixture('config', 1001)
        reply = client.Reply()
        reply.content, reply.finish_reason = job.want + '\n', 'stop'
        self.assertTrue(job.grade(reply))
        reply.finish_reason = 'length'
        self.assertFalse(job.grade(reply))
        reply.content, reply.finish_reason = '\n'.join(job.want.splitlines()[:-1]), 'stop'
        self.assertFalse(job.grade(reply))

    def test_failed_required_tool_keeps_its_place_without_inventing_usage(self):
        job = mix.fixture('tools', 63897)
        with (ThreadPoolExecutor(max_workers=1) as pool, patch.object(mix, 'counts', return_value={}),
              patch.object(mix.bp, 'require_idle'), patch.object(client, 'chat',
              side_effect=client.ApiError('sensitive stream diagnostic'))):
            wave = mix.wave(pool, 'tools', [job], 'benchmark')
            with self.assertRaises(client.ApiError):
                mix.wave(pool, 'tools', [job], 'train')
        self.assertNotIn('sensitive', json.dumps(wave))
        self.assertEqual(wave['rows'][0]['request_sha256'], job.digest)
        success = dict(wall_s=1., rows=[dict(valid=True, correct=True, completion_tokens=24)])
        summary = mix.summarize([wave, success])
        self.assertEqual((summary['requests'], summary['graded'], summary['correct']), (2, 2, 1))
        self.assertEqual(summary['failed_requests'], 1)
        self.assertEqual(summary['wall_s'], wave['wall_s'] + 1.)
        self.assertIsNone(summary['completion_tokens'])
        self.assertIsNone(summary['tokens_per_s'])

    def test_ungraded_request_failure_is_not_an_incorrect_exact_grade(self):
        job = mix.fixture('prose', 63867)
        with (ThreadPoolExecutor(max_workers=1) as pool, patch.object(mix, 'counts', return_value={}),
              patch.object(mix.bp, 'require_idle'), patch.object(client, 'chat', side_effect=client.ApiError('failed'))):
            wave = mix.wave(pool, 'prose', [job], 'benchmark')
        summary = mix.summarize([wave])
        self.assertEqual((summary['failed_requests'], summary['graded']), (1, 0))

    def test_timing_separates_graph_capacity_from_requests_and_rejects_resets(self):
        def scrape(rows):
            lines = []
            for i, name in enumerate(('rounds', 'gpu_nanoseconds', 'emitted_tokens')):
                key = f'flare_speculative_{name}_total'
                lines.append(f'# TYPE {key} counter')
                for (b, w), counts in rows.items():
                    lines.append(f'{key}{{batch="{b}",width="{w}"}} {counts[i]}')
            return mix.program_counts('\n'.join(lines))

        start = scrape({(1, 8): (100, 5000, 400)})
        end = scrape({(1, 8): (102, 5100, 405), (4, 3): (2, 0, 11)})
        self.assertEqual(mix.program_delta(start, end), [
            dict(batch=1, width=8, rounds=2, gpu_ns=100, emitted=5),
            dict(batch=4, width=3, rounds=2, gpu_ns=None, emitted=11)])
        self.assertIsNone(mix.program_delta(end, start))
        self.assertIsNone(mix.program_delta(mix.program_counts(''), end))

    def test_counters_keep_copy_distinct_from_neural_and_missing_from_zero(self):
        raw = ('flare_speculative_drafts_total{depth="2",source="copy",outcome="accepted"} 2\n'
               'flare_speculative_drafts_total{depth="1",source="copy",outcome="accepted"} 12\n'
               'flare_speculative_drafts_total{depth="1",source="mtp",outcome="accepted"} 17\n'
               'flare_speculative_drafts_total{depth="1",source="copy",outcome="offered"} 0\n')
        totals = mix.source_counts(raw)
        self.assertEqual(totals['copy_accepted'], 14)
        self.assertEqual(totals['mtp_accepted'], 17)
        self.assertEqual(totals['copy_offered'], 0)
        self.assertNotIn('mtp_offered', totals)
