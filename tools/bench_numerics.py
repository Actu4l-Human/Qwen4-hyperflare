#!/usr/bin/env python3
"""Measure Qwen4 next-token scores and repeatability on a dedicated loopback server.

Greedy replays the reported argmax, not the sampled token; sampled uses fixed
seeds. Scores compare reported top candidates, not full logits or bitwise
model equivalence. This is not a throughput benchmark. Mismatches are results.
"""
import hashlib
import json
from pathlib import Path
import random
import re
import secrets
from urllib.parse import urlsplit

import bench
import client
from receipts import write_receipt

MODEL = 'Qwen4-35B-A3B-Unbound-NVFP4'
SCHEMA = 'bench-numerics-v1'
CHAT = '/v1/chat/completions'
SAMPLING = dict(temperature=.7, top_p=.95, top_k=20, return_tokens_as_token_ids=True)
GREEDY = (
    (0, 'Write Python code to merge two sorted linked lists, with tests.'),
    (768, 'Summarize the above text in four paragraphs, using examples.'),
    (4096, 'Write a Python program for generating similar text with a novel vocabulary. Include unit tests.'),
    (9830, 'Give a detailed five-paragraph explanation of the structure of the generated text.'),
)
SAMPLED = (
    (0, 'Implement a Python dictionary using a persistent trie. Include a docstring and tests.'),
    (512, 'Give a detailed summary of this text in three paragraphs.'),
    (4096, 'Write a program that counts occurrences of each word in this text. Explain it carefully.'),
    (12000, 'Describe which subjects this text covers in detail.'),
    (32000, 'Write a python program to transform the given input into 20-word chunks with overlap. Include unit tests.'),
)


def require(condition, message='missing or invalid token/logprob evidence'):
    if not condition:
        raise client.ApiError(message)


def sha(value):
    # Keep the default JSON separators: the campaign hashes used this encoding.
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate JSON keys in benchmark evidence')
    return obj


def request(path, body, timeout):
    try:
        raw = client.response_bytes(path, body, timeout)
        return json.loads(raw, object_pairs_hook=unique_object)
    except client._HttpError as exc:
        raise client.ApiError(f'{path} returned HTTP {exc.status}') from None
    except (client.ApiError, ValueError, OSError, RecursionError):
        raise client.ApiError(f'{path} did not return usable JSON evidence') from None


def tokens(value, length=None):
    require(isinstance(value, list) and value and (length is None or len(value) == length))
    require(all(type(t) is int and 0 <= t < 2**32 for t in value))
    return value


def token_id(label):
    require(isinstance(label, str) and re.fullmatch(r'token_id:(?:0|[1-9][0-9]{0,9})', label))
    ident = int(label.removeprefix('token_id:'))
    require(ident < 2**32)
    return ident


def score(value):
    require(bench._finite_number(value) and value <= 0)
    return value


def scored_token(row):
    ident = token_id(row['token'])
    if 'token_id' in row:
        require(type(row['token_id']) is int and row['token_id'] == ident)
    return ident, score(row['logprob'])


def usage(raw, maximum, *, cold, prompt=None):
    u = raw['usage']
    p, n, total = (u[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'))
    require(all(type(v) is int for v in (p, n, total)) and p > 0 and 1 <= n <= maximum and total == p + n
            and (prompt is None or p == prompt), 'missing or invalid completion usage')
    details = u.get('prompt_tokens_details')
    c = details.get('cached_tokens') if isinstance(details, dict) else None
    require(type(c) is int and 0 <= c <= p and (not cold or c == 0), 'invalid cache accounting or cold cache hit')
    return p, n, c


def chat_evidence(body, timeout):
    raw = request(CHAT, body, timeout)
    p, n, _ = usage(raw, body['max_tokens'], cold=True)
    choice = client.completion_choices(raw, 1)[0]
    sampled = body.get('return_token_ids', False)
    require(choice['finish_reason'] in ('stop', 'length') and (not sampled or choice['message'].get('content')))
    logs = choice['logprobs']['content']
    require(isinstance(logs, list) and len(logs) == n)
    chosen, tops = [], []
    for row in logs:
        chosen.append(scored_token(row)[0])
        top = row['top_logprobs']
        require(isinstance(top, list) and len(top) >= 2)
        values = dict(map(scored_token, top))
        require(len(values) == len(top))
        tops.append(values)
    if sampled or 'token_ids' in choice:
        require(tokens(choice['token_ids'], n) == chosen, 'conflicting declared token IDs')
    return p, chosen, tops


def messages(size, seed, task):
    return [dict(role='user', content=(bench.prose(size, seed) + '\n\n' if size else '') + task)]


def greedy(salt):
    for idx, (size, task) in enumerate(GREEDY):
        raw = request('/tokenize', dict(model=MODEL, messages=messages(size, 6526 + idx, task),
                                       chat_template_kwargs=dict(enable_thinking=False), max_tokens=64), 30)
        start = tokens(raw['tokens'])
        require('count' not in raw or (type(raw['count']) is int and raw['count'] == len(start)))
        body = dict(model=MODEL, prompt=start, seed=59127, max_tokens=1, logprobs=3, ignore_eos=True, **SAMPLING)
        input_hash, request_hash = sha(start), sha(body)
        for rep in range(4):
            ids, scores, matched, uncached = start.copy(), [], 0, 0
            replay = dict(body, prompt=ids, cache_salt=f'{salt}-{idx}-{rep}')
            for step in range(32):
                raw = request('/v1/completions', replay, 55)
                p, _, c = usage(raw, 1, cold=step == 0, prompt=len(ids))
                choices = raw['choices']
                require(isinstance(choices, list) and len(choices) == 1)
                choice = choices[0]
                require(type(choice['index']) is int and choice['index'] == 0 and choice['finish_reason'] in ('stop', 'length'))
                log = choice['logprobs']
                samples, chosen, tops = (log[k] for k in ('tokens', 'token_logprobs', 'top_logprobs'))
                require(all(isinstance(seq, list) and len(seq) == 1 for seq in (samples, chosen, tops)))
                sampled_id = token_id(samples[0])
                score(chosen[0])
                if 'token_ids' in choice:
                    require(tokens(choice['token_ids'], 1) == [sampled_id])
                require(isinstance(tops[0], dict) and len(tops[0]) >= 3)
                top = {token_id(t): score(v) for t, v in tops[0].items()}
                winner = min(top, key=lambda t: (-top[t], t))
                ids.append(winner)
                scores.append(top[winner])
                matched += winner == sampled_id
                uncached += p - c
            yield dict(idx=idx, rep=rep, prompt=len(start), input=input_hash, request_sha256=request_hash,
                       greedy_ids=sha(ids[len(start):]), length=len(scores), score_path=sha(scores),
                       matched_chosen=matched, uncached=uncached)


def sampled(salt):
    inputs = []
    for idx, (size, task) in enumerate(SAMPLED):
        msg = messages(size, 81712 + idx, task)
        body = client.chat_body(msg, seed=97123 + idx, max_tokens=128, return_token_ids=True,
                                logprobs=True, top_logprobs=2, **SAMPLING)
        inputs.append((body, sha(msg), sha(body)))
    for rep in range(5):
        for idx, (body, input_hash, request_hash) in enumerate(inputs):
            p, chosen, tops = chat_evidence(dict(body, cache_salt=f'{salt}-{rep}-{idx}'), 90)
            # The sampled campaign kept server order on ties.
            ids = [max(row, key=row.get) for row in tops]
            scores = [row[t] for row, t in zip(tops, ids, strict=True)]
            yield dict(idx=idx, rep=rep, prompt=p, input_hash=input_hash, request_sha256=request_hash,
                       output=len(chosen), token_hash=sha(chosen), top_hash=sha([f'token_id:{t}' for t in ids]),
                       score_hash=sha(scores), first_top_hash=sha(ids[0]), first_score=scores[0])


def score_bodies():
    rng = random.Random(72595)
    for i in range(64):
        a, b, c = rng.sample(range(1000), 3)
        s, t, u = rng.sample(bench.WORDS, 3)
        cases = (
            ('code', f'Implement a stable sort in Python by the field {s!r}; input [{a},{b},{c}]. Explain big-O. Use a docstring.'),
            ('prose', bench.prose(128 + i * 12, 7092 + i) + '\n\nSummarize the passage using only the five most important words.'),
            ('math', f'What is {a} + {b} * {c}? Start with the numeric answer.'),
            ('tool', f'Give JSON only, with {s}, {t} and {u} as the keys, and {a}, {b} and {c} for the values, respectively.'),
        )
        for j, (kind, prompt) in enumerate(cases, 4 * i):
            # Hash the historical logical salt rather than the fresh namespace sent to the server.
            yield j, kind, client.chat_body(messages(0, 0, prompt), seed=7203 + j, max_tokens=1,
                                             logprobs=True, top_logprobs=3, cache_salt=f'agreement-{j}', **SAMPLING)


def scores(salt, reference):
    cases = [(idx, kind, body, sha(body)) for idx, kind, body in score_bodies()]
    if reference is not None:
        for (idx, kind, _, signature), ref in zip(cases, reference, strict=True):
            require((ref['id'], ref['kind'], ref['signature']) == (idx, kind, signature),
                    'reference input identity does not match')
    for idx, kind, body, signature in cases:
        p, _, tops = chat_evidence(dict(body, cache_salt=f'{salt}-{idx}'), 45)
        if reference is not None:
            require(reference[idx]['prompt'] == p, 'reference prompt token count does not match')
        top = tops[0]
        winner, runner_up, *_ = sorted(top, key=lambda t: (-top[t], t))
        yield dict(id=idx, kind=kind, prompt=p, signature=signature, best_hash=sha(winner),
                   score=top[winner], margin=top[winner] - top[runner_up])


def load_reference(path):
    try:
        with path.open('rb') as f:
            raw = f.read((1 << 20) + 1)
        require(0 < len(raw) <= 1 << 20, 'invalid reference size')
        try:
            ref = json.loads(raw, object_pairs_hook=unique_object)
        except json.JSONDecodeError:
            # Read the historical agreement JSONL without retaining any raw token ID in the output.
            rows = [json.loads(line, object_pairs_hook=unique_object) for line in raw.splitlines()]
            ref = dict(schema=SCHEMA, mode='scores', model=MODEL, rows=rows)
            for row in rows:
                row['best_hash'] = sha(token_id(row.pop('best')))
        require((ref['schema'], ref['mode'], ref['model']) == (SCHEMA, 'scores', MODEL))
        rows = ref['rows']
        require(isinstance(rows, list) and len(rows) == 256)
        for row in rows:
            require(type(row['id']) is int and type(row['prompt']) is int and row['prompt'] > 0)
            require(isinstance(row['best_hash'], str) and re.fullmatch(r'[0-9a-f]{64}', row['best_hash']))
            score(row['score'])
        return rows
    except (client.ApiError, OSError, KeyError, TypeError, ValueError, RecursionError):
        raise client.ApiError('invalid scores reference receipt') from None


def summarize(mode, rows, reference):
    if mode == 'scores':
        if reference is None:
            return dict(cold_next_tokens=len(rows))
        pairs = list(zip(rows, reference, strict=True))
        differences = sorted(abs(a['score'] - b['score']) for a, b in pairs)
        lo, hi = differences[127:129]  # 256 comparisons; avoid overflowing on the mean.
        return dict(compared=len(pairs), matched=sum(a['best_hash'] == b['best_hash'] for a, b in pairs),
                    matched_score=differences.count(0), median_abs_score_diff=lo + (hi - lo) / 2)
    keys = (('greedy_ids', 'score_path') if mode == 'greedy' else
            ('token_hash', 'top_hash', 'score_hash', 'first_top_hash', 'first_score'))
    input_key = 'input' if mode == 'greedy' else 'input_hash'
    summary = dict.fromkeys(('compared', *keys), 0)
    first = {}
    for row in rows:
        control = first.setdefault(row['idx'], row)
        if row['rep']:
            require((row['prompt'], row[input_key]) == (control['prompt'], control[input_key]),
                    'repeat input identity does not match')
            summary['compared'] += 1
            for key in keys:
                summary[key] += row[key] == control[key]
    return summary


def main(argv=None):
    parser = client.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--mode', choices=('greedy', 'sampled', 'scores'), required=True)
    parser.add_argument('--receipt', type=Path, required=True, help='new JSON result path')
    parser.add_argument('--reference', type=Path, help='scores receipt or campaign agreement JSONL')
    args = parser.parse_args(argv)
    require(not args.reference or args.mode == 'scores', '--reference requires --mode scores')
    host = urlsplit(client.endpoint()).hostname
    require(host != 'localhost' and client._is_loopback(host), 'use a dedicated numeric loopback endpoint')
    require(args.receipt.parent.is_dir() and not (args.receipt.exists() or args.receipt.is_symlink()),
            'choose a new receipt path with an existing parent directory')
    reference = load_reference(args.reference) if args.reference else None
    try:
        model = client.model_id()
    except client.ApiError:
        raise client.ApiError('cannot discover the model on the loopback server') from None
    require(model == MODEL, 'server must serve the campaign Qwen4 checkpoint name')
    salt = secrets.token_hex(16)
    try:
        rows = list(scores(salt, reference) if args.mode == 'scores' else {'greedy': greedy, 'sampled': sampled}[args.mode](salt))
        summary = summarize(args.mode, rows, reference)
    except (AttributeError, KeyError, TypeError, IndexError):
        raise client.ApiError('missing or malformed benchmark evidence') from None
    write_receipt(args.receipt, dict(schema=SCHEMA, mode=args.mode, model=MODEL, rows=rows, summary=summary))
    print(f'{args.mode}: {json.dumps(summary)}')
    return 0


if __name__ == '__main__':
    client.run(main)
