"""Exercise the launcher readiness probe against a bounded local Helios-shaped API."""
import http.server
import json
import os
import threading
import time
import unittest
from unittest.mock import patch

import client
from hyperflare_ready import probe

KEY = 'synthetic-readiness-key'
MODEL = 'test/served-model'
HEALTH = '/health'
MODELS = '/v1/models'
CHAT = '/v1/chat/completions'


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self):
        server = self.server
        path = self.path.removeprefix(server.prefix)
        auth = self.headers.get('Authorization')
        request = json.loads(self.rfile.read(int(self.headers['Content-Length']))) if self.command == 'POST' else None
        server.requests.append((path, auth, request))
        time.sleep(server.delays.get(path, 0))
        headers = {}
        if server.redirect == path:
            status, body = 302, b''
            headers['Location'] = server.redirect_to
        elif path in (MODELS, CHAT) and server.key and auth != 'Bearer ' + server.key:
            status, body = server.anonymous_status, server.rejection
        else:
            status, body = server.responses.get(path, (404, b''))
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        try:
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass  # the probe can close early on a timeout or HTTP error

    do_GET = do_POST = answer


class ReadinessTest(unittest.TestCase):
    def serve(self, key=''):
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.url = f'http://127.0.0.1:{server.server_port}'
        server.requests, server.key, server.prefix = [], key, ''
        server.anonymous_status, server.rejection = 401, {'error': {'message': 'missing or invalid API key'}}
        server.delays, server.redirect, server.redirect_to = {}, None, None
        server.responses = {
            HEALTH: (200, {'status': 'ok'}),
            MODELS: (200, {'object': 'list', 'data': [{'id': MODEL, 'object': 'model'}]}),
            CHAT: (200, {'model': MODEL, 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'OK'},
                                                     'finish_reason': 'stop'}]}),
        }
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True).start()
        return server

    def test_keyed_server_requires_public_health_auth_guard_and_real_chat(self):
        server, proxy = self.serve(KEY), self.serve()
        server.prefix = '/gateway'
        with patch.dict(os.environ, API_KEY='ambient-key', MODEL='ambient-model', NO_PROXY='', no_proxy='',
                        http_proxy=proxy.url, HTTP_PROXY=proxy.url):
            self.assertIsNone(probe(server.url + '/gateway/v1/', MODEL, KEY, 2))
        self.assertFalse(proxy.requests)
        self.assertEqual([(path, auth) for path, auth, _ in server.requests], [
            (HEALTH, None), (MODELS, None), (MODELS, 'Bearer ' + KEY), (CHAT, 'Bearer ' + KEY),
        ])
        request = server.requests[-1][2]
        self.assertEqual(request['model'], MODEL)
        self.assertEqual(request['chat_template_kwargs'], {'enable_thinking': False})
        self.assertFalse(request.get('stream'))
        self.assertTrue(0 < request['max_tokens'] <= 32)
        self.assertEqual(request['messages'][0]['role'], 'user')
        self.assertTrue(request['messages'][0]['content'].strip())

    def test_open_server_rejected_before_chat_when_key_expected(self):
        server = self.serve()
        with self.assertRaisesRegex(client.ApiError, 'anonymous'):
            probe(server.url, MODEL, KEY, 2)
        self.assertEqual([(path, auth) for path, auth, _ in server.requests], [(HEALTH, None), (MODELS, None)])

    def test_wrong_key_or_unexpected_auth_status_does_not_disclose_server_text(self):
        server = self.serve(KEY)
        wrong = 'synthetic-wrong-key'
        server.rejection = {'error': {'message': f'reflected {wrong}, {KEY}'}}
        for status, probe_key in ((401, wrong), (503, KEY)):
            with self.subTest(status=status), self.assertRaisesRegex(client.ApiError, f'HTTP {status}') as caught:
                server.anonymous_status = status
                probe(server.url, MODEL, probe_key, 2)
            self.assertNotIn('reflected', str(caught.exception))
            self.assertNotIn(probe_key, str(caught.exception))
        self.assertNotIn(CHAT, [path for path, _, _ in server.requests])

    def test_rejects_redirects_without_sending_the_key_to_the_target(self):
        server, target = self.serve(KEY), self.serve()
        server.redirect, server.redirect_to = CHAT, target.url + CHAT + '?reflected=' + KEY
        with self.assertRaisesRegex(client.ApiError, 'redirect') as caught:
            probe(server.url, MODEL, KEY, 2)
        self.assertNotIn(KEY, str(caught.exception))
        self.assertFalse(target.requests)

    def test_rejects_sleeping_or_invalid_health(self):
        server = self.serve()
        for body in ({'status': 'sleeping', 'level': 2}, [], b'not-json'):
            with self.subTest(body=body), self.assertRaisesRegex(client.ApiError, '/health'):
                server.responses[HEALTH] = (200, body)
                probe(server.url, MODEL, '', 2)
        self.assertTrue(all(path == HEALTH for path, _, _ in server.requests))

    def test_rejects_wrong_or_ambiguous_advertised_model(self):
        server = self.serve()
        for data in ([{'id': MODEL + '-other'}], [{'id': MODEL}, {'id': 'other'}], {'id': MODEL}, []):
            with self.subTest(data=data), self.assertRaisesRegex(client.ApiError, '/v1/models'):
                server.responses[MODELS] = (200, {'data': data})
                probe(server.url, MODEL, '', 2)
        self.assertNotIn(CHAT, [path for path, _, _ in server.requests])

    def test_rejects_unfinished_blank_reasoning_only_or_degenerate_completion(self):
        server = self.serve()
        for text, finish in ((None, 'length'), ('   ', 'stop'), ('OK', None), ('OK', 'error'),
                             ('abababab', 'length'), ([], 'stop')):
            with self.subTest(text=text, finish=finish), self.assertRaises(client.ApiError):
                server.responses[CHAT] = (200, {'choices': [{'message': {'content': text, 'reasoning_content': 'thinking'},
                                                           'finish_reason': finish}]})
                probe(server.url, MODEL, '', 2)

    def test_deadline_is_shared_across_requests(self):
        server = self.serve()
        server.delays = {HEALTH: .13, MODELS: .13, CHAT: .6}
        start = time.monotonic()
        with self.assertRaisesRegex(client.ApiError, 'timed out'):
            probe(server.url, MODEL, '', .35)
        self.assertLess(time.monotonic() - start, .55)

    def test_keyless_probe_does_not_use_ambient_key(self):
        server = self.serve()
        with patch.dict(os.environ, API_KEY='ambient-key'):
            probe(server.url, MODEL, '', 2)
        self.assertEqual([(path, auth) for path, auth, _ in server.requests],
                         [(HEALTH, None), (MODELS, None), (CHAT, None)])


if __name__ == '__main__':
    unittest.main()
