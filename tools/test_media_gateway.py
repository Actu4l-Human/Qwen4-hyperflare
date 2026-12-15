"""Exercise the media bridge against disposable loopback HTTP servers, without media decoders."""
from contextlib import contextmanager, redirect_stderr
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import socket
import threading
import unittest
from unittest.mock import patch

if __package__:
    from . import media_gateway as gateway
else:
    import media_gateway as gateway


MODELS = '/v1/models'
CHAT = '/v1/chat/completions'
MEDIA = {'model': 'local', 'messages': [{'role': 'user', 'content': [
    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}},
]}]}
DELTA = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{"}}]}}]}\n\n'
USAGE = b'data: {"choices":[],"usage":{"total_tokens":13}}\n\ndata: [DONE]\n\n'


@contextmanager
def serving(server):
    with server:
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()


class UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.do_POST()

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.server.respond(self, body)

    def reply(self, body, status=200, **headers):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def start_events(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()

    def chunk(self, data):
        self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n')


@contextmanager
def bridge(respond, **options):
    upstream = ThreadingHTTPServer(('127.0.0.1', 0), UpstreamHandler)
    upstream.respond = respond
    with serving(upstream) as port, serving(gateway.GatewayServer(0, port, **options)) as gateway_port:
        yield gateway_port


def exchange(port, method='GET', path=MODELS, body=None, headers=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
    try:
        headers = dict(headers or {})
        if body is not None:
            headers.setdefault('Content-Type', 'application/json')
        conn.request(method, path, body, headers)
        with conn.getresponse() as response:
            return response.status, response.headers, response.read()
    finally:
        conn.close()


def raw_exchange(port, target, headers, body=b'', method='POST'):
    with socket.create_connection(('127.0.0.1', port), timeout=2) as conn:
        conn.sendall(f'{method} {target} HTTP/1.1\r\n'.encode() + headers + b'\r\n' + body)
        with http.client.HTTPResponse(conn) as response:
            response.begin()
            return response.status, response.headers, response.read()


class GatewayTests(unittest.TestCase):
    def test_invalid_cli_port_does_not_echo_an_accidental_credential(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as stopped:
            gateway.main(['--port', 'fixture-token'])
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn('--port', stderr.getvalue())
        self.assertNotIn('fixture-token', stderr.getvalue())

    def test_text_and_tool_round_trip_does_not_contact_models_or_forward_cookies(self):
        reply = b'{"choices":[{"message":{"tool_calls":[{"id":"call_1"}]}}],"usage":{"total_tokens":5}}'
        seen = []

        def respond(handler, body):
            seen.append((handler.command, handler.path, handler.headers.get('Authorization'),
                         handler.headers.get('Cookie'), body))
            handler.reply(reply)

        body = (b'{"model":"m","messages":[{"role":"assistant","content":null,"tool_calls":[]},'
                rb'{"role":"tool","tool_call_id":"call_0","content":"\"quoted\""},'
                b'{"role":"user","content":[{"type":"text","text":"again"}]}],'
                b'"tools":[{"type":"function","function":{"name":"x"}}]}')
        with patch.dict('os.environ', {'API_KEY': 'ambient', 'http_proxy': 'http://127.0.0.1:0', 'no_proxy': ''}):
            with bridge(respond) as port:
                status, _, actual = exchange(port, 'POST', CHAT, body, {'Cookie': 'not-for-upstream'})
        self.assertEqual((status, actual), (200, reply))
        self.assertEqual(seen, [('POST', CHAT, None, None, body)])

    def test_media_auth_is_checked_every_time_before_adaptation(self):
        permitted = True
        actions = []

        def respond(handler, body):
            auth = handler.headers.get('Authorization')
            actions.append((handler.path, auth))
            if handler.path == MODELS and not permitted:
                handler.reply(b'{"error":"fixture-token"}', 401)
            elif handler.path == CHAT:
                actions.append(json.loads(body)['messages'][0]['content'])
                handler.reply(b'{"choices":[]}')
            else:
                handler.reply(b'{"data":[{"id":"local"}]}')

        def adapt(body):
            actions.append('decoded')
            body['messages'][0]['content'] = 'normalized image'
            return body

        with bridge(respond, adapter=adapt) as port:
            headers = {'Authorization': 'Bearer fixture-token'}
            status, _, _ = exchange(port, 'POST', CHAT, json.dumps(MEDIA).encode(), headers)
            self.assertEqual(status, 200)
            permitted = False
            status, _, refused = exchange(port, 'POST', CHAT, json.dumps(MEDIA).encode(), headers)
        self.assertEqual(status, 401)
        self.assertNotIn(b'fixture-token', refused)
        self.assertEqual(actions, [(MODELS, 'Bearer fixture-token'), 'decoded', (CHAT, 'Bearer fixture-token'),
                                   'normalized image', (MODELS, 'Bearer fixture-token')])

    def test_followup_with_cached_media_still_requires_upstream_authorization(self):
        allowed = True
        seen = []

        def respond(handler, _):
            seen.append(handler.path)
            handler.reply(b'{}', status=200 if allowed else 401)

        def convert(raw, **kwargs):
            return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}

        module = gateway.adapt_chat.__module__
        with patch(module + '.image_part', side_effect=convert) as prepare:
            with bridge(respond, cache_bytes=1 << 20) as port:
                headers = {'Authorization': 'Bearer fixture-token'}
                body = json.dumps(MEDIA)
                self.assertEqual(exchange(port, 'POST', CHAT, body, headers)[0], 200)
                self.assertEqual(exchange(port, 'POST', CHAT, body, headers)[0], 200)
                allowed = False
                self.assertEqual(exchange(port, 'POST', CHAT, body, headers)[0], 401)
            self.assertEqual(prepare.call_count, 1)
        self.assertEqual(seen, [MODELS, CHAT, MODELS, CHAT, MODELS])

    def test_missing_media_runtime_is_not_attributed_to_user_input(self):
        def unavailable(body):
            raise gateway.MediaUnavailable('private host configuration')

        with bridge(lambda handler, _: handler.reply(b'{}'), adapter=unavailable) as port:
            status, _, reply = exchange(port, 'POST', CHAT, json.dumps(MEDIA))
        self.assertEqual(status, 503)
        self.assertNotIn(b'private host configuration', reply)

    def test_health_and_models_are_proxied_but_redirects_are_inert(self):
        seen = []

        def respond(handler, _):
            seen.append((handler.path, handler.headers.get('Authorization')))
            if handler.path == '/health':
                handler.reply(b'{"status":"ok"}')
            else:
                handler.reply(b'{"reflected":"fixture-token"}', 307, Location='/health')

        with bridge(respond) as port:
            self.assertEqual(exchange(port, path='/health')[2], b'{"status":"ok"}')
            status, headers, body = exchange(port, headers={'Authorization': 'Bearer fixture-token'})
            self.assertEqual(exchange(port, path='/stats')[0], 404)
        self.assertEqual(status, 502)
        self.assertNotIn('Location', headers)
        self.assertNotIn(b'fixture-token', body)
        self.assertEqual(seen, [('/health', None), (MODELS, 'Bearer fixture-token')])

    def test_rejects_ambiguous_framing_and_browser_or_nonlocal_requests(self):
        seen = []
        with bridge(lambda *_: seen.append('contacted')) as port:
            host = f'Host: 127.0.0.1:{port}\r\n'.encode()
            post = b'Content-Type: application/json\r\n'
            cases = [
                (CHAT, host + b'Content-Length: 2\r\nContent-Length: 2\r\n', 400),
                (CHAT, host + b'Content-Length: 2\r\nTransfer-Encoding: chunked\r\n', 400),
                (CHAT, host + b'Content-Length: 2, 2\r\n', 400),
                (CHAT, host + b'Content-Length : 2\r\n', 400),
                (CHAT, host + b'Content-Length: 2\r\n folded\r\n', 400),
                (CHAT, host + b'Content-Length: 2\r\nExpect: 100-continue\r\n', 400),
                (CHAT, host + b'Content-Length: 2\r\nContent-Encoding: gzip\r\n', 400),
                (CHAT, host + b'Content-Length: 2\r\nAuthorization: Basic abc\r\n', 400),
                (CHAT, b'Host: example.test\r\nContent-Length: 2\r\n', 400),
                (CHAT, host + b'Origin: http://example.test\r\nContent-Length: 2\r\n', 403),
                (CHAT, host + b'Sec-Fetch-Mode: cors\r\nContent-Length: 2\r\n', 403),
                (f'http://127.0.0.1:{port}{CHAT}', host + b'Content-Length: 2\r\n', 400),
            ]
            for target, headers, expected in cases:
                with self.subTest(target=target, headers=headers):
                    status, reply_headers, _ = raw_exchange(port, target, headers + post, b'{}')
                    self.assertEqual(status, expected)
                    self.assertNotIn('Access-Control-Allow-Origin', reply_headers)
        self.assertEqual(seen, [])

    def test_invalid_json_never_reaches_models_or_chat(self):
        seen = []
        with bridge(lambda *_: seen.append('contacted')) as port:
            for body in (b'{"model":"m","messages":[{"role":"user","role":"assistant"}]}',
                         b'{"temperature":NaN}', b'{"messages":[]}{"messages":[]}',
                         b'{"model":"\xff"}', b'[]'):
                with self.subTest(body=body):
                    self.assertEqual(exchange(port, 'POST', CHAT, body)[0], 400)
        self.assertEqual(seen, [])

    def test_limits_wire_before_body_and_expansion_before_upstream_chat(self):
        seen = []

        def respond(handler, _):
            seen.append(handler.path)
            handler.reply(b'{"data":[{"id":"local"}]}')

        with bridge(respond, adapter=lambda _: {'messages': [{'content': 'x' * 512}]}) as port:
            headers = (f'Host: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n'
                       'Content-Length: 100663297\r\n').encode()
            self.assertEqual(raw_exchange(port, CHAT, headers)[0], 413)
            self.assertEqual(seen, [])
            with patch.object(gateway, 'MAX_EXPANDED_REQUEST', 256):
                self.assertEqual(exchange(port, 'POST', CHAT, json.dumps(MEDIA).encode())[0], 413)
        self.assertEqual(seen, [MODELS])

    def test_stream_forwards_tool_delta_before_usage_exists(self):
        release_usage = threading.Event()

        def respond(handler, _):
            handler.start_events()
            handler.chunk(DELTA)
            if release_usage.wait(3):
                handler.chunk(USAGE)
                handler.chunk(b'')

        with bridge(respond) as port:
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            try:
                conn.request('POST', CHAT, b'{"messages":[],"stream":true,"stream_options":{"include_usage":true}}',
                             {'Content-Type': 'application/json'})
                with conn.getresponse() as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.read(len(DELTA)), DELTA)
                    release_usage.set()
                    self.assertEqual(response.read(), USAGE)
            finally:
                release_usage.set()
                conn.close()

    def test_broken_upstream_stream_is_not_rewritten_as_a_successful_end(self):
        def respond(handler, _):
            handler.start_events()
            handler.chunk(DELTA)
            handler.close_connection = True  # premature EOF, no final chunk

        with bridge(respond) as port:
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            try:
                conn.request('POST', CHAT, b'{"messages":[],"stream":true}', {'Content-Type': 'application/json'})
                with conn.getresponse() as response:
                    self.assertEqual(response.read(len(DELTA)), DELTA)
                    with self.assertRaises(http.client.IncompleteRead):
                        response.read()
            finally:
                conn.close()

    def test_busy_media_request_leaves_no_unbounded_waiting_handlers(self):
        adapting = threading.Event()
        release = threading.Event()
        accepted = []

        def respond(handler, _):
            accepted.append(handler.path)
            handler.reply(b'{}')

        def adapt(body):
            adapting.set()
            release.wait(3)
            return body

        with patch.object(gateway, 'MAX_CONNECTIONS', 1), bridge(respond, adapter=adapt) as port:
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            try:
                conn.request('POST', CHAT, json.dumps(MEDIA), {'Content-Type': 'application/json'})
                self.assertTrue(adapting.wait(2))
                self.assertEqual(exchange(port)[0], 503)
                release.set()
                with conn.getresponse() as response:
                    self.assertEqual(response.status, 200)
                    response.read()
            finally:
                release.set()
                conn.close()
        self.assertEqual(accepted, [MODELS, CHAT])

    def test_incomplete_request_times_out_without_reaching_upstream(self):
        seen = []
        with patch.object(gateway, 'REQUEST_TIMEOUT', 0.15):
            with bridge(lambda *_: seen.append('contacted')) as port:
                headers = (f'Host: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n'
                           'Content-Length: 2\r\n').encode()
                self.assertEqual(raw_exchange(port, CHAT, headers, b'{')[0], 408)
        self.assertEqual(seen, [])


if __name__ == '__main__':
    unittest.main()
