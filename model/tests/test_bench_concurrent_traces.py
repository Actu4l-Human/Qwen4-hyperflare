import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import bench_concurrent_traces as traces
import client


class ConcurrentTracesTest(unittest.TestCase):
    def test_small_server_is_refused_before_inference_and_client_settings_survive(self):
        def discover(path, *args, **kwargs):
            self.assertEqual(client.endpoint(), 'http://127.0.0.1:8001')
            self.assertEqual(client.current_key(), '')
            if path == '/health':
                return {'status': 'ok'}
            return {'data': [{'id': 'test', 'flare': {'max_concurrency': 7}}]}

        with (TemporaryDirectory() as tmp, patch.object(traces.aa, 'load_trace', return_value=[]),
              patch.object(client, 'get_json', side_effect=discover), patch.dict(os.environ, MODEL='test'),
              patch.object(client, 'API_URL', 'unchanged'), client.using_key('ambient-key')):
            path = Path(tmp) / 'trial.json'
            with self.assertRaisesRegex(client.ApiError, 'need 8 lanes'):
                traces.main(['--port', '8001', '--receipt', str(path)])
            self.assertFalse(path.exists())
            self.assertEqual(client.API_URL, 'unchanged')
            self.assertEqual(client.current_key(), 'ambient-key')

    def test_partial_failure_counts_all_turns_without_reporting_a_rate(self):
        rendezvous = threading.Barrier(2, timeout=5)

        def answer(url, body, timeout, policy):
            self.assertEqual(client.current_key(), '')
            rendezvous.wait()
            if body['max_tokens'] == 3:
                return dict(failure='short_output', wall_s=.4)
            return dict(completion_tokens=4, prompt_tokens=9, cached_prompt_tokens=0,
                        ttft_s=.1, visible_ttft_s=.2, wall_s=.5)

        messages = [dict(role='system', content='private text')]
        jobs = [(task, [dict(messages=messages, target_output_tokens=n)])
                for task, n in zip(traces.aa.TASKS[:2], (3, 4))]
        with patch.dict(os.environ, API_KEY='ambient-key'), patch.object(traces.aa, 'run_turn', answer):
            result = traces.run(jobs, 'http://127.0.0.1:8888', 'test', 1)
        stats = result['aggregate']
        self.assertGreater(result['overlap_s'], 0)
        self.assertEqual((stats['attempted_turns'], stats['succeeded_turns']), (2, 1))
        self.assertEqual(stats['failure_counts'], {'short_output': 1})
        self.assertEqual((stats['requested_completion_tokens'], stats['completion_tokens']), (7, 4))
        self.assertIsNone(result['tokens_per_s'])
        self.assertNotIn('completion_tokens_per_wall_s', stats)
        self.assertNotIn('private text', json.dumps(result))
