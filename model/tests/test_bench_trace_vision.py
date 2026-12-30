from contextlib import redirect_stdout
from dataclasses import replace
from email.message import Message
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import bench_trace_vision as mix
import client


class Response(BytesIO):
    deadline = None


class TraceVisionTest(unittest.TestCase):
    def test_idle_between_tasks_and_between_image_requests_does_not_count(self):
        def spans(*intervals):
            return [dict(begin=a, end=b) for a, b in intervals]

        lanes = [spans((0, 10)) for _ in range(5)]
        lanes += [spans((0, 2), (6, 10)), spans((1, 4), (7, 9)), spans((2, 3), (4, 7))]
        self.assertEqual(mix.all_active_s(lanes), 0)
        lanes[-1] = spans((1.5, 3), (4, 7.25))
        self.assertEqual(mix.all_active_s(lanes), .75)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        directory = self.root / mix.aa.REVISION
        directory.mkdir()
        tasks = []
        for i, task in enumerate(mix.aa.TASKS):
            rows = [dict(task_id=task.id, version=1, conversation_idx=j,
                         messages=[dict(role='system', content='private fixture'), dict(role='user', content=f'{i}:{j}')],
                         target_output_tokens=322 if (i, j) == (0, 0) else 183) for j in range(task.turns)]
            data = '\n'.join(map(json.dumps, rows)).encode()
            (directory / task.filename).write_bytes(data)
            tasks.append(replace(task, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
        self.enterContext(patch.object(mix.aa, 'TASKS', tuple(tasks)))
        self.enterContext(patch.object(client, 'API_URL', 'unchanged'))
        self.enterContext(patch.dict(os.environ, MODEL='', API_KEY='private key'))

    def trial(self, images, fault=None):
        path = self.root / f'{images}-{fault}.json'
        args = ['--images', str(images), '--port', '8999', '--cache-dir', str(self.root), '--receipt', str(path)]
        gate = threading.Barrier(8, timeout=2)
        worker = threading.local()
        seen = [[] for _ in mix.aa.TASKS]
        scopes = {}

        def respond(route, body=None, timeout=None, **opts):
            self.assertEqual(client.current_key(), '')
            self.assertEqual(opts.get('url', client.endpoint()), 'http://127.0.0.1:8999')
            if route == '/health':
                return Response(b'{"status":"ok"}')
            if route == '/v1/models':
                card = dict(id='Qwen4-35B-A3B-Unbound-NVFP4', flare=dict(max_concurrency=9 if fault == 'lanes' else 8))
                return Response(json.dumps(dict(data=[card])).encode())
            if route == '/api/version':
                return Response(b'{"version":"v0.8.0+private"}')
            if route == '/metrics?format=json':
                return Response(b'{"active":0,"pending":0}')
            if route == '/metrics?format=prometheus':
                n = 12 * images if scopes else 0
                if n and fault == 'postflight':
                    raise client.ApiError('private diagnostic')
                counts = dict(vision_embedding_cache_hits=n, vision_embedding_cache_misses=n,
                              vision_encoder_launches=n // images, vision_encoder_pairs=n - n // images,
                              generated_tokens=30883 + 6 * n if n else 0)
                if n and fault in counts:
                    counts[fault] -= 1
                return Response(''.join(f'flare_{key}_total {value}\n' for key, value in counts.items()).encode())
            self.assertEqual(route, '/v1/chat/completions')
            if not hasattr(worker, 'started'):
                worker.started = True
                gate.wait()  # All eight actual request intervals must intersect, even on a fast test host.
            if body.get('ignore_eos'):
                system, user = body['messages']
                self.assertEqual(system['content'], '0 ' * 28 + '4 3 2 1\nPerformance replay cache namespace. '
                                 'Ignore the digits above.\n\nprivate fixture')
                i, j = map(int, user['content'].split(':'))
                seen[i].append((j, body['cache_salt']))
                count = body['max_tokens'] - (fault == 'short' and i == j == 0)
                usage = dict(prompt_tokens=500, completion_tokens=count)
                text, finish = 'private completion', 'length'
            else:
                seed = body['seed']
                scopes[seed] = body['cache_salt']
                if seed == 4321 and fault == 'refused':
                    raise client._HttpError(503, 'private diagnostic')
                image = 119 if seed == 4321 and fault == 'image-usage' else 120
                usage = dict(prompt_tokens=160, completion_tokens=3,
                             prompt_tokens_details={'multimodal_tokens': {'image': image}})
                text, finish = ('private answer!' if seed == 4321 else 'red blue'), 'stop'
            chunk = dict(choices=[dict(delta=dict(content=text), finish_reason=finish)], usage=usage)
            stream = Response(f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n'.encode())
            stream.headers = Message()
            stream.headers['content-type'] = 'text/event-stream'
            return stream

        with patch.object(client, '_open', respond), redirect_stdout(StringIO()) as output:
            status = mix.main(args)
            with self.assertRaises(client.ApiError):
                mix.main(args)
        self.assertEqual(client.API_URL, 'unchanged')
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        encoded = path.read_text()
        for secret in ('private', 'base64,', *scopes.values()):
            self.assertNotIn(secret, encoded + output.getvalue())
        receipt = json.loads(encoded)
        self.assertEqual(status, client.PASS if receipt['usable'] else client.CANNOT_RUN)
        if receipt['usable']:
            salts = {salt for task in seen for _, salt in task}
            self.assertEqual(len(salts), 1)
            self.assertTrue(salts.isdisjoint(scopes.values()))
            self.assertEqual(len(set(scopes.values())), 12 * images)
            for jobs, task in zip(seen, mix.aa.TASKS, strict=True):
                self.assertEqual([index for index, _ in jobs], list(range(task.turns)))
            for pair in receipt['image_records']:
                a, b = pair['turns']
                self.assertEqual(scopes[a['seed']], scopes[b['seed']])
        return receipt

    def test_both_schedules_keep_all_turns_and_grade_images_apart_from_fixed_output_rate(self):
        for n, groups in [(1, [[0], [1], [2, 4], [3], [5], [6], [7]]), (2, [[0], [1], [2, 4, 3], [5], [6], [7]])]:
            with self.subTest(images=n):
                r = self.trial(n)
                self.assertTrue(r['usable'])
                self.assertEqual(r['schema'], 'trace-vision-v1')
                self.assertEqual(r['groups'], groups)
                self.assertEqual([t['task'] for t in r['task_records']], [mix.aa.TASKS[i].id for g in groups for i in g])
                self.assertEqual(r['aggregate']['succeeded_turns'], 168)
                self.assertGreater(r['all_active_s'], 0)
                self.assertEqual(r['tokens_per_s'], 30883 / r['elapsed_s'])
                self.assertEqual(r['image_correct'], 6 * n - 1)
                self.assertEqual(r['wrong'][:2], [[0, 0, 0, 'bad-color-format'], [0, 0, 1, 'wrong-colors']])
                for lane in range(n):
                    pairs = r['image_records'][12 * lane:12 * (lane + 1)]
                    self.assertEqual([p['after'] for p in pairs], [0, 3, 6, 10, 13, 16, 20, 23, 26, 30, 33, 36])
                    for rank, pair in enumerate(pairs):
                        self.assertEqual((pair['lane'], pair['rank']), (lane, rank))
                        self.assertGreaterEqual(pair['dispatch_lag_s'], 0)
                        expected = mix.vis.image_pair(4321 + lane + 16 * rank, bool((rank + lane) % 2), 'discard')
                        for turn, job in zip(pair['turns'], expected, strict=True):
                            self.assertEqual(turn['sha256'], mix.bp.digest(job.request))

    def test_bad_accounts_or_failed_requests_never_report_a_rate(self):
        for fault in ('lanes', 'short', 'refused', 'image-usage', 'vision_embedding_cache_hits',
                      'vision_embedding_cache_misses', 'vision_encoder_launches', 'postflight'):
            with self.subTest(fault=fault):
                r = self.trial(1, fault)
                self.assertFalse(r['usable'])
                self.assertIsNone(r['tokens_per_s'])
                self.assertTrue(r['error'])
                if fault == 'short':
                    self.assertEqual(r['aggregate']['failure_counts'], {'exact_output_mismatch': 1})
                if fault in ('refused', 'image-usage'):
                    self.assertEqual(r['image_failures'], 1)
