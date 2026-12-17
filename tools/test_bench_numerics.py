"""Exercise the numerics CLI offline; no model, sockets or receipt files."""
import hashlib
import io
import json
import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from unittest.mock import mock_open, patch

import bench_numerics as bench
import client


MODEL = 'Qwen4-35B-A3B-Unbound-NVFP4'
TEXT = 'untrusted reply content must never enter the receipt'


def legacy_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def response(choice, n, prompt=101, cached=0):
    return dict(model=MODEL, choices=[dict(index=0, finish_reason='length', **choice)],
                usage=dict(prompt_tokens=prompt, completion_tokens=n, total_tokens=prompt + n,
                           prompt_tokens_details=dict(cached_tokens=cached)))


def chat_reply(n=1):
    chosen = dict(token='token_id:22', logprob=-1., top_logprobs=[
        dict(token='token_id:9', logprob=-.2), dict(token='token_id:5', logprob=-.2),
        dict(token='token_id:22', logprob=-1.)])
    return response(dict(message=dict(role='assistant', content=TEXT), token_ids=[22] * n,
                         logprobs=dict(content=[chosen] * n)), n)


class NumericsTests(unittest.TestCase):
    def run_cli(self, mode, respond, *, reference=None, url='http://127.0.0.1:18892'):
        args = ['--mode', mode, '--receipt', 'tools/offline-numerics-receipt-unused.json']
        encoded = reference if isinstance(reference, bytes) else json.dumps(reference).encode()
        if reference is not None:
            args += ['--reference', 'offline-reference-unused.json']
        with (patch.object(client, 'API_URL', url),
              patch.object(client, 'model_id', return_value=MODEL),
              patch.object(client, 'response_bytes', side_effect=respond),
              patch.object(bench, 'write_receipt') as write,
              patch('pathlib.Path.open', mock_open(read_data=encoded)),
              redirect_stdout(io.StringIO())):
            try:
                self.assertEqual(bench.main(args), 0)
            except client.ApiError:
                write.assert_not_called()
                raise
        return write.call_args.args[1]

    def test_greedy_replays_argmax_not_sampled_token_and_keeps_legacy_hashes(self):
        trajectories = defaultdict(int)
        tokenize_sizes = []

        def respond(path, body, timeout):
            if path == '/tokenize':
                self.assertEqual(body['max_tokens'], 64)
                self.assertEqual(body['chat_template_kwargs'], {'enable_thinking': False})
                tokenize_sizes.append(len(body['messages'][0]['content']))
                return b'{"count": 2, "tokens": [31, 32]}'
            self.assertEqual(path, '/v1/completions')
            step = trajectories[body['cache_salt']]
            trajectories[body['cache_salt']] += 1
            self.assertEqual(body['prompt'], [31, 32] + [5] * step)
            self.assertEqual((body['seed'], body['max_tokens'], body['ignore_eos']), (59127, 1, True))
            return json.dumps(response(dict(text=TEXT, logprobs=dict(tokens=['token_id:22'],
                token_logprobs=[-1.0], top_logprobs=[{'token_id:9': -.2, 'token_id:5': -.2, 'token_id:22': -1.0}])),
                1, prompt=step + 2, cached=max(0, step - 1))).encode()

        receipt = self.run_cli('greedy', respond)
        self.assertEqual(len(tokenize_sizes), 4)
        self.assertEqual(list(trajectories.values()), [32] * 16)
        self.assertEqual(len(receipt['rows']), 16)
        for row in receipt['rows']:
            self.assertEqual(row['input'], legacy_hash([31, 32]))
            self.assertEqual(row['greedy_ids'], legacy_hash([5] * 32))
            self.assertEqual(row['score_path'], legacy_hash([-.2] * 32))
            self.assertEqual(row['matched_chosen'], 0)
        self.assertNotIn(TEXT, json.dumps(receipt))
        self.assertNotIn('token_id:', json.dumps(receipt))

    def test_sampled_disagreement_is_reported_as_a_successful_measurement(self):
        bodies = []

        def respond(path, body, timeout):
            bodies.append(body)
            self.assertEqual(path, '/v1/chat/completions')
            self.assertEqual((body['max_tokens'], body['top_logprobs'], body['return_token_ids']), (128, 2, True))
            return json.dumps(chat_reply(n=1 + (len(bodies) <= 5))).encode()

        receipt = self.run_cli('sampled', respond)
        self.assertEqual(len(bodies), 25)
        self.assertEqual([b['seed'] for b in bodies], list(range(97123, 97128)) * 5)
        self.assertEqual(len({b['cache_salt'] for b in bodies}), 25)
        self.assertEqual(receipt['summary']['compared'], 20)
        self.assertEqual(receipt['summary']['token_hash'], 0)
        self.assertEqual(receipt['rows'][0]['top_hash'], legacy_hash(['token_id:9'] * 2))

    def test_scores_match_stable_identity_not_ephemeral_salts(self):
        salts = set()

        def respond(path, body, timeout):
            self.assertNotIn(body['cache_salt'], salts)
            salts.add(body['cache_salt'])
            self.assertEqual((body['max_tokens'], body['top_logprobs'], body['top_k']), (1, 3, 20))
            raw = chat_reply()
            del raw['choices'][0]['token_ids']  # Score requests do not request a separate token_ids list.
            return json.dumps(raw).encode()

        first = self.run_cli('scores', respond)
        self.assertEqual(len(first['rows']), 256)
        self.assertEqual(first['rows'][0]['best_hash'], legacy_hash(5))
        legacy_body = dict(model=MODEL, messages=[dict(role='user', content=
                           "Implement a stable sort in Python by the field 'level'; input [255,850,42]."
                           " Explain big-O. Use a docstring.")], max_tokens=1, temperature=.7,
                           chat_template_kwargs=dict(enable_thinking=False), top_k=20, top_p=.95,
                           seed=7203, cache_salt='agreement-0', return_tokens_as_token_ids=True,
                           logprobs=True, top_logprobs=3)
        self.assertEqual(first['rows'][0]['signature'], legacy_hash(legacy_body))
        second = self.run_cli('scores', respond, reference=first)
        self.assertEqual(len(salts), 512)
        self.assertEqual(second['summary']['matched'], 256)
        self.assertEqual(second['summary']['median_abs_score_diff'], 0)
        old_rows = [dict(row, best='token_id:9', score=-.5) for row in first['rows']]
        for row in old_rows:
            del row['best_hash']
        legacy = b'\n'.join(json.dumps(row).encode() for row in old_rows)
        changed = self.run_cli('scores', respond, reference=legacy)
        self.assertEqual(changed['summary']['matched'], 0)
        self.assertAlmostEqual(changed['summary']['median_abs_score_diff'], .3)
        first['rows'][0]['prompt'] += 1
        with self.assertRaisesRegex(client.ApiError, 'prompt token count'):
            self.run_cli('scores', respond, reference=first)
        first['rows'][0]['prompt'] -= 1
        first['rows'][-1]['signature'] = 'a' * 64
        with self.assertRaisesRegex(client.ApiError, 'input identity'):
            self.run_cli('scores', lambda *_: self.fail('invalid reference should not cause requests'), reference=first)

    def test_bad_logprobs_or_declared_ids_never_become_evidence(self):
        def chosen(raw):
            return raw['choices'][0]['logprobs']['content'][0]

        cases = {
            'nonfinite candidate': lambda raw: chosen(raw)['top_logprobs'][0].update(logprob=float('nan')),
            'boolean chosen score': lambda raw: chosen(raw).update(logprob=False),
            'aliased token id': lambda raw: chosen(raw)['top_logprobs'][1].update(token='token_id:09'),
            'duplicate candidate': lambda raw: chosen(raw)['top_logprobs'][1].update(token='token_id:9'),
            'conflicting token id': lambda raw: chosen(raw).update(token_id=19),
            'wrong sampled ids': lambda raw: raw['choices'][0].update(token_ids=[11]),
            'truncated logprobs': lambda raw: raw['choices'][0]['logprobs'].update(content=[]),
        }
        for label, mutate in cases.items():
            with self.subTest(label=label):
                raw = chat_reply()
                mutate(raw)
                with self.assertRaises(client.ApiError):
                    self.run_cli('sampled', lambda *_: json.dumps(raw).encode())

    def test_invalid_cache_accounting_or_choice_index_is_rejected(self):
        for cached in (None, False, -1, 1, 102):
            with self.subTest(cached=cached):
                raw = chat_reply()
                raw['usage']['prompt_tokens_details']['cached_tokens'] = cached
                with self.assertRaisesRegex(client.ApiError, 'cache'):
                    self.run_cli('scores', lambda *_: json.dumps(raw).encode())
        raw = chat_reply()
        del raw['usage']['prompt_tokens_details']
        with self.assertRaisesRegex(client.ApiError, 'cache'):
            self.run_cli('scores', lambda *_: json.dumps(raw).encode())
        raw = chat_reply()
        raw['choices'][0]['index'] = False
        with self.assertRaises(client.ApiError):
            self.run_cli('scores', lambda *_: json.dumps(raw).encode())

    def test_remote_destination_is_rejected_before_transport(self):
        with self.assertRaises(client.ApiError):
            self.run_cli('scores', lambda *_: self.fail('unexpected request'), url='http://example.test:18892')

    def test_server_error_cannot_echo_response_text(self):
        def respond(*_):
            raise client._HttpError(500, TEXT)

        with self.assertRaisesRegex(client.ApiError, 'HTTP 500') as failure:
            self.run_cli('scores', respond)
        self.assertNotIn(TEXT, str(failure.exception))

    def test_duplicate_json_logprob_keys_are_not_silently_collapsed(self):
        reply = json.dumps(chat_reply()).replace('"logprob": -0.2', '"logprob": 0, "logprob": -0.2', 1)
        with self.assertRaises(client.ApiError):
            self.run_cli('scores', lambda *_: reply.encode())


if __name__ == '__main__':
    unittest.main()
