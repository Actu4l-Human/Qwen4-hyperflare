"""Decode burst accounting: queue time is real and unfinished bursts have no rate."""
import contextlib
import io
import threading
import unittest
from unittest.mock import patch

import bench_streams as streams


class DecodeBurstTest(unittest.TestCase):
    def test_queued_clients_with_different_lengths_share_one_wall_interval(self):
        # One lane, two clients: two seconds of work then three more, whatever the thread order.
        lock = threading.Lock()
        clock = 100
        work = iter(((10, 2), (16, 3)))

        def serve(*_):
            nonlocal clock
            with lock:
                count, duration = next(work)
                clock += duration
                return {'completion_tokens': count, 'decode_tps': 12, 'ttft': 0.25}

        with patch.object(streams.B, 'run', side_effect=serve), patch.object(streams, 'now', side_effect=lambda: clock):
            result = streams.decode('test', 2, 32)
        self.assertEqual(result['output'], 26)
        self.assertEqual(result['wall'], 5)
        self.assertAlmostEqual(result['aggregate_tps'], 26 / 5)
        self.assertEqual(result['decode_tps'], 12)

    def test_current_decode_time_excludes_first_token(self):
        stats = streams.B.normalize({'seconds': 0.5}, {'completion_tokens': 11}, 0.2)
        with patch.object(streams.B, 'run', return_value=stats):
            self.assertEqual(streams.decode('test', 1, 32)['decode_tps'], 20)

    def test_failed_worker_never_yields_partial_throughput(self):
        for error in (SystemExit('HTTP 401: set API_KEY'), ValueError('private response')):
            with self.subTest(error=type(error)), patch.object(streams.B, 'run', side_effect=[
                {'completion_tokens': 10, 'decode_tps': 12, 'ttft': 0.25}, error
            ]), self.assertRaises(SystemExit) as raised:
                streams.decode('test', 2, 32)
            self.assertNotIn('private response', str(raised.exception))
            if isinstance(error, SystemExit):
                self.assertIn('API_KEY', str(raised.exception))

    def test_missing_counts_or_decode_evidence_do_not_become_zero(self):
        for key, value in (('completion_tokens', None), ('completion_tokens', True), ('decode_tps', None)):
            row = {'completion_tokens': 10, 'decode_tps': 12, 'ttft': 0.25, key: value}
            with self.subTest(key=key), patch.object(streams.B, 'run', return_value=row), self.assertRaises(SystemExit):
                streams.decode('test', 1, 32)

    def test_two_bursts_use_their_median_not_the_faster_burst(self):
        def burst(rate):
            return {'output': 30, 'wall': 30 / rate, 'aggregate_tps': rate, 'decode_tps': 42, 'ttft': 0.25}

        with patch.object(streams, 'decode', side_effect=[burst(2), burst(10), burst(30)] * 2), \
                patch.object(streams.sys, 'argv', ['bench_streams.py', streams.client.API_URL, '--streams', '1',
                                                   '--decode-only', '--reps', '2']), \
                patch.object(streams.client, 'model_id', return_value='m'), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            streams.main()
        self.assertEqual(out.getvalue().count('20.0 tok/s aggregate'), 2)
        self.assertNotIn('30.0 tok/s aggregate', out.getvalue())

    def test_a_bad_address_or_an_unlisted_model_stops_before_any_burst(self):
        """The URL argument is validated (and the model listed) before a timed request: one line on stderr, exit 1."""
        self.enterContext(patch.object(streams.client, 'API_URL', 'http://127.0.0.1:9'))
        for url, why in (('http://user:secret@127.0.0.1:9', 'API_URL'), ('http://127.0.0.1:9/v1?k=x', 'API_URL')):
            with self.subTest(url=url), patch.object(streams.sys, 'argv', ['bench_streams.py', url, '--decode-only']), \
                    patch.object(streams, 'decode') as burst, self.assertRaises(SystemExit) as stopped:
                streams.main()
            # sys.exit(message): one line, and a process exit status of 1 (the subprocess cases in test_client_transport)
            self.assertEqual(len(str(stopped.exception.code).splitlines()), 1)
            self.assertIn(why, str(stopped.exception.code))
            self.assertNotIn('secret', str(stopped.exception.code))
            burst.assert_not_called()
        with patch.object(streams.sys, 'argv', ['bench_streams.py', streams.client.API_URL, '--decode-only']), \
                patch.object(streams.client, 'model_id', side_effect=streams.client.ApiError('/v1/models lists no model')), \
                patch.object(streams, 'decode') as burst, self.assertRaises(SystemExit) as stopped:
            streams.main()
        self.assertEqual(str(stopped.exception.code), '/v1/models lists no model')
        burst.assert_not_called()


if __name__ == '__main__':
    unittest.main()
