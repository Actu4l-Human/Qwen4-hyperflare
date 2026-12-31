from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bench_coding_vision as panel
import client


class CodingVisionTest(unittest.TestCase):
    def test_control_preserves_coding_lanes_and_each_session_has_its_own_scope(self):
        control = panel.plan(61937, 0, 0)
        first, replay = panel.plan(61937, 2, 0)
        self.assertEqual(len({job.salt for job in first}), 8)
        for lane, (job, followup) in enumerate(zip(first, replay, strict=True)):
            self.assertEqual(job.salt, followup.salt)
            if job.kind == 'image':
                initial = job.request['messages'][0]['content']
                repeated = followup.request['messages'][0]['content']
                self.assertEqual(initial[1], repeated[1])
                self.assertNotEqual(initial[0], repeated[0])
                self.assertNotEqual(job.want, followup.want)
            else:
                self.assertEqual(job.request, control[0][lane].request)
                self.assertEqual(followup.request, control[1][lane].request)
                self.assertEqual(job.request['tool_choice'], 'required')
                self.assertEqual(followup.request['tool_choice'], 'none')
                self.assertIn('tool', [m['role'] for m in followup.request['messages']])
        self.assertEqual(sum(job.kind == 'image' for job in first), 2)

    def test_reversed_colors_are_well_formed_but_not_exact_and_truncation_is_invalid(self):
        reply = client.Reply()
        reply.content, reply.finish_reason = 'blue red', 'stop'
        self.assertEqual(panel.grade_image(reply, 'red blue'), (True, 'wrong-colors'))
        reply.finish_reason = 'length'
        self.assertFalse(panel.grade_image(reply, 'blue red')[0])

    def test_missing_image_usage_cannot_count_as_measured_work(self):
        job = next(j for j in panel.plan(61937, 1, 0)[0] if j.kind == 'image')
        reply = client.Reply()
        reply.seconds, reply.first_token_s = 1.5, .4
        reply.content, reply.finish_reason = 'wrong colors', 'stop'
        reply.usage = dict(prompt_tokens=100, completion_tokens=3)
        for image in (0, True, 101):
            reply.usage['prompt_tokens_details'] = {'multimodal_tokens': {'image': image}}
            self.assertEqual(panel.measure(job, reply)['error'], 'bad-image-usage')

    def test_http_errors_keep_every_lane_but_no_credential_body_or_throughput(self):
        def refuse(*args, **kwargs):
            self.assertEqual(client.current_key(), '')
            raise client._HttpError(503, 'untrusted server diagnostic')

        jobs, _ = panel.plan(61937, 1, 0)
        with (patch.dict(os.environ, {'API_KEY': 'must-not-send'}),
              patch.object(client, 'chat', side_effect=refuse), ThreadPoolExecutor(8) as pool):
            wave = panel.wave(pool, jobs, 'local')
        self.assertEqual((wave['requests'], wave['errors'], wave['completed']), (8, 8, 0))
        self.assertEqual([r['error'] for r in wave['rows']], ['http-503'] * 8)
        self.assertIsNone(wave['tokens_per_s'])
        self.assertIsNone(wave['ttft_s'])
        encoded = json.dumps(wave)
        for content in ('untrusted', 'must-not-send', 'fixture/', 'base64,', jobs[0].salt):
            self.assertNotIn(content, encoded)

    def test_p95_keeps_wrong_grades_and_rate_uses_wave_wall_not_sum_of_requests(self):
        rows = [dict(kind='edit', valid=True, exact=i < 19, completed=True, error=None,
                     ttft_s=i / 100, latency_s=i / 10, completion_tokens=10) for i in range(1, 21)]
        summary = panel.summarize(rows, 5, concurrent=True)
        self.assertEqual(summary['latency_s']['p95'], 1.9)
        self.assertEqual(summary['ttft_s']['p95'], .19)
        self.assertEqual(summary['by_kind']['edit']['exact'], 18)
        self.assertEqual(summary['tokens_per_s'], 40)
        self.assertIsNone(panel.summarize(rows, 5, concurrent=False)['tokens_per_s'])

    def test_failed_preflight_writes_private_receipt_and_refuses_to_overwrite_it(self):
        with (TemporaryDirectory() as tmp, patch.object(client, 'API_URL', 'unchanged'),
              patch.object(panel.bp, 'preflight', side_effect=client.ApiError('sensitive'))):
            path = Path(tmp) / 'trial.json'
            args = ['--url', 'http://127.0.0.1:8888', '--receipt', str(path)]
            with self.assertRaises(client.ApiError):
                panel.main(args)
            self.assertEqual(client.API_URL, 'unchanged')
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertFalse(json.loads(path.read_text())['complete'])
            self.assertNotIn('sensitive', path.read_text())
            path.write_text('keep this result')
            with self.assertRaises(client.ApiError):
                panel.main(args)
            self.assertEqual(path.read_text(), 'keep this result')
