from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bench_parallel_repair as bench
import bench_tasks
import client


class ParallelRepairTest(unittest.TestCase):
    def test_every_lane_rotates_through_all_cases_and_survives_image_substitution(self):
        control = list(bench.plan(61937, 0))
        self.assertEqual(len(control), 12)
        self.assertEqual(len({job.seed for jobs in control for job in jobs}), 96)
        for lane in range(8):
            self.assertCountEqual([jobs[lane].name for jobs in control], bench_tasks.repair_cases())
        for jobs in control:
            self.assertEqual(len({job.name for job in jobs}), 8)
        for images in (1, 2):
            scopes = set()
            for mixed, plain in zip(bench.plan(61937, images), control, strict=True):
                self.assertEqual(mixed[:-images], plain[:-images])
                for first, followup in mixed[-images:]:
                    self.assertEqual(first.salt, followup.salt)
                    self.assertNotIn(first.salt, scopes)
                    scopes.add(first.salt)
                    self.assertEqual(first.want.split(), followup.want.split()[::-1])

    def test_shared_context_crosses_repair_lanes_only_within_one_burst(self):
        requests = []

        def record(messages, **options):
            requests.append((messages[0]['content'], options['cache_salt']))
            raise client._HttpError(503, 'refused')

        jobs = next(bench.plan(61937, 1))
        with patch.object(client, 'chat', side_effect=record), ThreadPoolExecutor(8) as pool:
            seen = set()
            for scope, count in [('isolated', 7), ('shared', 1), ('shared', 1)]:
                requests.clear()
                burst = bench.burst(pool, jobs, 'test', workspace=scope,
                                    reasoning=client.wire_reasoning('off'), max_tokens=1024)
                repairs = [(text, salt) for text, salt in requests if isinstance(text, str)]
                self.assertEqual(len(repairs), 7)
                self.assertEqual(len({text for text, _ in repairs}), 1)
                system = repairs[0][0]
                self.assertIn('manifest', system)
                self.assertTrue(system.endswith(bench.loop.SYSTEM))
                scopes = {salt for _, salt in repairs}
                self.assertEqual(len(scopes), count)
                self.assertTrue(seen.isdisjoint(scopes))
                self.assertNotIn(jobs[-1][0].salt, scopes)
                seen.update(scopes)
                for value in (system, *scopes):
                    self.assertNotIn(value, json.dumps(burst))

    def test_refusals_retain_all_attempts_and_no_credentials_or_throughput(self):
        def refuse(*args, **kwargs):
            self.assertEqual(client.current_key(), '')
            raise client._HttpError(503, 'private server message')

        jobs = next(bench.plan(61937, 1))
        with (patch.dict(os.environ, {'API_KEY': 'ambient-key'}),
              patch.object(client, 'chat', side_effect=refuse), ThreadPoolExecutor(8) as pool):
            burst = bench.burst(pool, jobs, 'private-model', reasoning=client.wire_reasoning('off'), max_tokens=1024)
        stats = bench.summarize([burst])
        self.assertEqual(stats['repairs']['outcomes'], {'request_error': 7})
        self.assertEqual(stats['repairs']['turns'], 7)
        self.assertEqual(stats['repairs']['latency_s']['n'], 7)
        self.assertEqual(stats['images']['errors'], 2)
        self.assertEqual(stats['request_errors'], 9)
        self.assertIsNone(stats['repairs_per_minute'])
        for value in ('private', 'ambient-key', 'Work order', 'base64,', jobs[-1][0].salt):
            self.assertNotIn(value, json.dumps(burst))

    def test_budget_adds_repair_headroom_and_does_not_apply_to_images(self):
        repairs, images = [], []

        def record(messages, **options):
            (repairs if 'tools' in options else images).append(options)
            raise client._HttpError(503, 'refused')

        with (TemporaryDirectory() as tmp, patch.object(bench.bp, 'preflight', return_value=('model', 8)),
              patch.object(client, 'chat', side_effect=record), redirect_stdout(StringIO())):
            file = Path(tmp) / 'receipt'
            self.assertEqual(bench.main(['--receipt', str(file), '--effort', 'high', '--thinking-budget', '128']), 2)
            data = json.loads(file.read_text())
        self.assertEqual(data['model'], 'model')
        self.assertEqual(data['thinking_token_budget'], 128)
        self.assertEqual(data['max_tokens'] - data['thinking_token_budget'] - 1, 1024)
        self.assertEqual(len(repairs), 84)
        self.assertEqual(len(images), 24)
        for options in repairs:
            self.assertEqual(options['reasoning_effort'], 'high')
            self.assertEqual(options['thinking_token_budget'], 128)
            self.assertEqual(options['max_tokens'], data['max_tokens'])
            self.assertEqual(options['timeout'], data['timeout_s'])
        for options in images:
            self.assertEqual(options['timeout'], data['image_timeout_s'])
            for key, value in data['image_sampling'].items():
                self.assertEqual(options[key], value)
            self.assertFalse(options['thinking'])
            self.assertNotIn('thinking_token_budget', options)

    def test_interrupted_measurements_preserve_already_dispatched_rows(self):
        for calibrating in (True, False):
            failure = client.ApiError('private performance counters')
            with (self.subTest(calibrating=calibrating), TemporaryDirectory() as tmp,
                  patch.object(bench.bp, 'preflight', return_value=('model', 8)),
                  patch.object(bench.bp, 'calibrate', side_effect=failure),
                  patch.object(bench.bp, 'require_idle', side_effect=[{}, failure]),
                  patch.object(client, 'chat', side_effect=client.ApiError('private refusal')),
                  redirect_stderr(StringIO()) as log):
                path = Path(tmp) / 'receipt'
                options = ['--calibrate'] if calibrating else ['--workspace', 'shared']
                self.assertEqual(bench.main(['--receipt', str(path), *options]), client.CANNOT_RUN)
                receipt = json.loads(path.read_text())
                self.assertNotIn('private', path.read_text() + log.getvalue())
                self.assertFalse(receipt['complete'])
                self.assertFalse(receipt['usable'])
                self.assertNotIn('summary', receipt)
                if calibrating:
                    self.assertEqual(receipt['error'], 'calibration-failed')
                    self.assertEqual(receipt['bursts'], [])
                else:
                    self.assertEqual(receipt['error'], 'counters-failed')
                    burst, = receipt['bursts']
                    self.assertEqual(burst['rank'], 0)
                    self.assertEqual([r['status'] for r in burst['repairs']], ['request_error'] * 7)
                    self.assertEqual(len(burst['images'][0]['turns']), 2)

    def test_invalid_budget_is_rejected_before_creating_a_receipt(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'receipt'
            for effort, budget in [('off', '128'), ('low', '0'), ('xhigh', str(2**31 - 1025))]:
                with self.subTest(effort=effort):
                    with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                        bench.main(['--receipt', str(file), '--effort', effort, '--thinking-budget', budget])
                    self.assertEqual(exc.exception.code, client.CANNOT_RUN)
                    self.assertFalse(file.exists())

    def test_only_correct_repairs_earn_credit_but_every_burst_costs_time(self):
        good = dict(status='success', success=True, turns=2, tool_calls=1, tool_calls_served=1,
                    model_wall_s=3, elapsed_s=3, completion_tokens=15, completion_tokens_observed=15,
                    total_tokens=125, total_tokens_observed=125)
        wrong = dict(good, status='truncated', success=False, elapsed_s=6)
        bursts = [dict(repairs=[good, good], images=[], elapsed_s=4, overlap_s=2),
                  dict(repairs=[good, wrong], images=[], elapsed_s=6, overlap_s=3)]
        stats = bench.summarize(bursts)
        self.assertTrue(stats['usable'])
        self.assertEqual(stats['repairs_per_minute'], 18)
        self.assertEqual(stats['repairs']['success_rate'], .75)
        self.assertEqual(stats['repairs']['latency_s']['max'], 6)
        self.assertEqual(stats['repairs']['total_tokens'], 500)
        self.assertIsNone(bench.summarize([bursts[0], dict(bursts[1], overlap_s=0)])['repairs_per_minute'])
        for key in ('total_tokens', 'completion_tokens'):
            partial = dict(bursts[1], repairs=[good, dict(wrong, **{key: None})])
            self.assertIsNone(bench.summarize([bursts[0], partial])['repairs_per_minute'])
        self.assertEqual(bench.summarize([dict(bursts[1], repairs=[wrong, wrong])])['repairs_per_minute'], 0)
        bad = dict(kind='image', completed=True, valid=False, exact=False, error='bad-image-usage')
        pair = dict(turns=[bad, bad], elapsed_s=2, exact=False)
        unmetered = bench.summarize([dict(bursts[1], images=[pair])])
        self.assertEqual(unmetered['meter_errors'], 2)
        self.assertIsNone(unmetered['repairs_per_minute'])

    def test_failed_discovery_is_anonymous_and_cannot_replace_a_receipt(self):
        def fail(*args, **kwargs):
            self.assertEqual(client.current_key(), '')
            self.assertEqual(client.endpoint(), 'http://127.0.0.1:8888')
            raise client.ApiError('private diagnostic')

        with (TemporaryDirectory() as tmp, patch.object(client, 'get_json', side_effect=fail),
              patch.object(client, 'API_URL', 'unused'), client.using_key('ambient-key')):
            path = Path(tmp) / 'run.json'
            args = ['--receipt', str(path)]
            self.assertEqual(bench.main(args), 2)
            self.assertEqual(client.API_URL, 'unused')
            self.assertEqual(client.current_key(), 'ambient-key')
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            raw = path.read_text()
            self.assertFalse(json.loads(raw)['usable'])
            self.assertNotIn('private', raw)
            self.assertNotIn('ambient-key', raw)
            with self.assertRaises(client.ApiError):
                bench.main(args)
            self.assertEqual(path.read_text(), raw)
