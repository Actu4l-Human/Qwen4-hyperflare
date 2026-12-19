#!/usr/bin/env python3
"""Measure a cold short prompt arriving behind one busy decoder on a dedicated Flare server.

Run once per scheduler policy. Per-request latencies are observed over HTTP;
Prometheus p95s are bucket upper bounds for both requests, not point estimates.
"""
import json
import math
import re
import secrets
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import bench_prefill as bp
import client
from receipts import write_receipt


HISTOGRAMS = ('request_queue_seconds', 'request_prefill_seconds', 'time_to_first_token_seconds')


def histograms():
    metrics = client.response_bytes('/metrics?format=prometheus', timeout=10).decode()
    result = {name: {} for name in HISTOGRAMS}
    for name, limit, count in re.findall(r'^flare_(\w+)_bucket\{le="([0-9.e+-]+|\+Inf)"\} (\d+)$', metrics, re.M):
        if name in result:
            result[name][float(limit)] = int(count)
    return result


def histogram_p95(before, after, requests):
    if not before or before.keys() != after.keys() or math.inf not in before:
        return None
    previous, p95 = 0, None
    for limit in sorted(after):
        count = after[limit] - before[limit]
        if count < previous:
            return None
        if p95 is None and count >= math.ceil(0.95 * requests) and math.isfinite(limit):
            p95 = limit
        previous = count
    return p95 if previous == requests else None


def short_prompt(model, seed, target):
    code = str(100000 + seed % 900000)
    # Keep a message boundary immediately before the question, and measure
    # actual rendered lengths rather than assuming one word equals one token.
    messages = [dict(role='system', content='Ignore the padding.'),
                dict(role='user', content=f'Return the following ID verbatim and nothing else: {code}')]
    for _ in range(3):
        count = bp.tokenize(model=model, messages=messages, max_tokens=24,
                            chat_template_kwargs={'enable_thinking': False})
        if count == target:
            return messages, code
        if count > target:
            break
        messages[0]['content'] += ' a' * (target - count)
    raise client.ApiError('the tokenizer could not produce the exact scheduler fixture length')


def probe(pool, model, seed, target, tokens):
    messages, answer = short_prompt(model, seed, target)
    namespace = secrets.token_hex(8)
    background = [{'role': 'user', 'content': 'List consecutive integers starting at 1, separated by commas, up to 3000.'}]
    body = client.chat_body(background, stream=True, temperature=0.7, seed=seed, max_tokens=tokens,
                            ignore_eos=True, cache_salt=f'decoder-{namespace}')

    def arriving_request():
        start = time.perf_counter()
        reply = client.chat(messages, max_tokens=24, stream=True, temperature=0.7, seed=seed,
                            cache_salt=f'arrival-{namespace}', timeout=360)
        if (reply.prompt_tokens != target or reply.cached_tokens != 0 or reply.first_token_s is None
                or not 0 <= reply.first_token_s <= reply.seconds):
            raise client.ApiError('missing or mismatched cold prompt measurements')
        return start, reply

    submitted, usage, chunks = None, None, 0
    start = time.perf_counter()
    with client._open(bp.CHAT, body, 360, status_only=True) as response:
        for event in client.stream_events(bp.CHAT, response):
            choices = event.get('choices')
            if choices and (choices[0].get('delta') or {}).get('content'):
                chunks += 1
                if chunks == 8:
                    submitted = pool.submit(arriving_request)
                last = time.perf_counter()
            if event.get('usage'):
                usage = bp.exact_usage(event['usage'])
    end = time.perf_counter()
    if submitted is None or not usage or usage['completion_tokens'] != tokens or usage['cached_tokens'] != 0:
        raise client.ApiError('decoder did not run cold for the requested number of tokens')
    arrival, reply = submitted.result()
    if arrival >= last:
        raise client.ApiError('the short prompt was not submitted during generation')
    return dict(seed=seed, short_tokens=target, short_ttft_s=reply.first_token_s, short_wall_s=reply.seconds,
                short_first_before_decoder_finished=arrival + reply.first_token_s < last,
                correct=reply.finish_reason == 'stop' and reply.content.strip() == answer,
                decoder_wall_s=end - start, decoder_tps=tokens / (end - start), arrival_offset_s=arrival - start)


def main():
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--reps', type=int, default=4)
    parser.add_argument('--tokens', type=int, default=512)
    parser.add_argument('--seed', type=int, default=14123)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.reps <= 32 or not 128 <= args.tokens <= 8192 or not 0 <= args.seed <= 2**31 - 100:
        parser.error('use 1–32 repetitions, 128–8192 decode tokens and a nonnegative 31-bit seed')
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error('use a dedicated local Flare endpoint')
    model, lanes = bp.preflight(2)
    before = histograms()
    with ThreadPoolExecutor(max_workers=1) as pool:
        rows = [probe(pool, model, args.seed + i, target, args.tokens)
                for i, target in enumerate((129, 343, 1483) * args.reps)]
    bp.require_idle(previous_burst=True)
    after = histograms()
    bounds = {name: histogram_p95(before[name], after[name], 2 * len(rows)) for name in HISTOGRAMS}
    summary = dict(short_ttft_s=bp.distribution(row['short_ttft_s'] for row in rows),
                   per_length_p50_s={n: statistics.median(r['short_ttft_s'] for r in rows if r['short_tokens'] == n)
                                     for n in (129, 343, 1483)},
                   exact=sum(row['correct'] for row in rows),
                   first_before_finish=sum(row['short_first_before_decoder_finished'] for row in rows),
                   decoder_tps=statistics.median(row['decoder_tps'] for row in rows),
                   server_p95_upper_bounds=bounds)
    write_receipt(args.receipt, dict(model=model, lanes=lanes, decoder_tokens=args.tokens, rows=rows, summary=summary))
    print(json.dumps(summary, indent=2))
    return int(summary['exact'] != len(rows) or summary['first_before_finish'] != len(rows))


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (client.ApiError, OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        print(f'Could not measure scheduling ({type(exc).__name__}): {client._one_line(exc)}')
        raise SystemExit(2)
