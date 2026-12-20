#!/usr/bin/env python3
"""Concurrent native prefix restores alongside an already-decoding request.

Use a fresh disk-only store and private (0700) session directory per binary.
Run --phase prime, cleanly restart to drain writes and drop GPU residency,
then --phase restore and --phase isolated with the same session and options.
Use separate receipts. Client counts exclude the decoder: eight simultaneous
arrivals on eight lanes necessarily queue at least one request. No store is
cleared. Native inter-token histograms measure committing steps, not individual
drafted tokens. Client gaps measure nonempty content deltas, which may batch.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import secrets
import threading
import time
from urllib.parse import urlsplit

import bench_prefill as bp
from bench_prefix_store import fixture, SAMPLING
from cache_scope import namespace
import client
from receipts import write_receipt


def histogram():
    text = bp.server_call(client.response_bytes, '/metrics?format=prometheus', timeout=10).decode()
    completed = re.search(r'^flare_requests_completed_total (\d+)$', text, re.M)
    if not completed:
        raise client.ApiError('missing native completion count')
    buckets = {le: int(n) for le, n in re.findall(
        r'^flare_inter_token_latency_seconds_bucket\{le="([0-9.]+|\+Inf)"\} (\d+)$', text, re.M)}
    return int(completed[1]), buckets


def native_gaps(before, after):
    if before.keys() != after.keys() or '+Inf' not in before:
        raise client.ApiError('missing native inter-token histogram')
    counts = {le: after[le] - before[le] for le in sorted(before, key=float)}
    n = counts['+Inf']
    if n <= 0 or list(counts.values()) != sorted(counts.values()) or min(counts.values()) < 0:
        raise client.ApiError('invalid native inter-token histogram delta')

    def bound(p):
        upper = next(le for le, count in counts.items() if count >= math.ceil(p * n))
        return None if upper == '+Inf' else float(upper)

    return dict(n=n, p95_upper_s=bound(.95), p99_upper_s=bound(.99), cumulative=counts)


def window_gaps(times, start, stop):
    # Include the stall spanning the first arrival and the one spanning last TTFT.
    gaps = sorted(b - a for a, b in zip(times, times[1:]) if b > start and a < stop)
    if not gaps:
        return None
    return {**bp.distribution(gaps), 'p99': gaps[math.ceil(.99 * len(gaps)) - 1]}


def confirm(phase, cached, size, metrics):
    if metrics.get('host_cache_fetch_failed') != 0 or metrics.get('host_cache_store_failed') != 0:
        return False
    if phase == 'restore':
        used = metrics.get('host_reused_tokens') or 0
        return (metrics.get('host_cache_hits') == len(cached)
                and (metrics.get('host_cache_fetched') or 0) >= len(cached)
                and (metrics.get('host_cache_bytes_in') or 0) > 0
                and all(.9 * size <= n <= size for n in cached)
                and .9 * size * len(cached) <= used <= sum(cached))
    return (all(n == 0 for n in cached) and metrics.get('host_cache_hits') == 0
            and metrics.get('host_reused_tokens') == 0 and metrics.get('host_cache_bytes_in') == 0
            and (phase != 'prime' or (metrics.get('host_cache_stored') or 0) > 0))


def decoder(model, seed, count, started):
    messages = [dict(role='user', content='Count from 1 to 10000 in order, one integer per line. No commentary.')]
    body = client.chat_body(messages, model=model, stream=True, seed=seed, **SAMPLING,
                            max_tokens=count, ignore_eos=True, cache_salt=secrets.token_hex(32))
    times = []
    usage = finish = None
    try:
        with bp.server_call(client._open, bp.CHAT, body, 600, status_only=True) as response:
            for event in client.stream_events(bp.CHAT, response):
                if event.get('usage'):
                    usage = event['usage']
                for choice in event.get('choices', []):
                    if (choice.get('delta') or {}).get('content'):
                        times.append(time.perf_counter())
                        if len(times) == 8:
                            started.set()
                    if choice.get('finish_reason'):
                        finish = choice['finish_reason']
    except (OSError, http.client.HTTPException) as exc:
        raise client.ApiError(f'decoder stream failed ({type(exc).__name__})') from None
    finally:
        started.set()
    usage = bp.exact_usage(usage)
    if finish != 'length' or usage['completion_tokens'] != count or usage['cached_tokens'] != 0 or len(times) < 9:
        raise client.ApiError('incomplete or non-cold concurrent decoder')
    return times, usage


def lookup(job, barrier, model, size):
    messages, answer, seed, salt = job
    barrier.wait(timeout=10)
    start = time.perf_counter()
    reply = bp.server_call(client.chat, messages, model=model, seed=seed, stream=True, **SAMPLING,
                           max_tokens=24, cache_salt=salt, timeout=600)
    if (reply.prompt_tokens != size or reply.cached_tokens is None or not 0 <= reply.cached_tokens <= size
            or reply.first_visible_s is None or not 0 <= reply.first_visible_s <= reply.seconds):
        raise client.ApiError('incomplete restore timing or usage')
    return start, dict(seed=seed, prompt_sha256=bp.digest(messages), prompt_tokens=size,
                       cached_tokens=reply.cached_tokens, ttft_s=reply.first_visible_s, wall_s=reply.seconds,
                       correct=reply.finish_reason == 'stop' and not reply.tool_calls and reply.content.strip() == answer)


def burst(args, model, clients, rep, key):
    seed = args.seed + rep * 100 + clients * 10
    jobs = []
    for i in range(clients):
        salt = hashlib.blake2b(f'{args.tokens}:{seed+i}'.encode(), key=key, digest_size=32).hexdigest()
        jobs.append((*fixture(model, args.tokens, seed + i), seed + i, salt))
    before = bp.require_idle()
    count0, initial = histogram()
    started = threading.Event()
    barrier = threading.Barrier(clients)
    with ThreadPoolExecutor(max_workers=clients + 1) as pool:
        active = pool.submit(decoder, model, seed + 9, args.decode, started)
        if not started.wait(timeout=60):
            raise client.ApiError('decoder did not start')
        if active.done():
            active.result()
            raise client.ApiError('decoder ended before dispatch')
        lookups = [pool.submit(lookup, job, barrier, model, args.tokens) for job in jobs]
        results = [f.result() for f in lookups]
        # The runtime merges each request's histogram at completion, not per
        # step. A scrape between the two completions isolates the decoder.
        count1, middle = histogram()
        mid_time = time.perf_counter()
        times, usage = active.result()
    delta = bp.metric_deltas(before, bp.require_idle(previous_burst=True))
    count2, final = histogram()
    if count2 - count0 != clients + 1:
        raise client.ApiError('native completion count does not match dedicated load')
    native = native_gaps(initial, final)
    decoder_native = (native_gaps(middle, final)
                      if count1 - count0 == clients and mid_time < times[-1] else None)
    start = min(t for t, _ in results)
    stop = max(t + row['ttft_s'] for t, row in results)
    rows = [dict(row, dispatch_s=t-start) for t, row in results]
    overlap = sum(times[0] < t and t + row['ttft_s'] < times[-1] for t, row in results)
    verified = confirm(args.phase, [row['cached_tokens'] for row in rows], args.tokens, delta)
    return dict(clients=clients, rep=rep, lookups=rows, decoder=usage, confirmed=verified,
                overlapped_through_ttft=overlap, last_ttft_s=stop-start,
                burst_wall_s=max(t + row['wall_s'] for t, row in results) - start,
                ttft_s=bp.distribution(row['ttft_s'] for row in rows),
                decoder_arrival_gaps_s=window_gaps(times, start, stop),
                decoder_all_gaps_s=window_gaps(times, times[0], times[-1]),
                native_all_step_gaps=native, native_decoder_step_gaps=decoder_native,
                counters={k: v for k, v in delta.items() if v is not None})


def main():
    p = client.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('prime', 'restore', 'isolated'), required=True)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--clients', default='1,4,8')
    p.add_argument('--reps', type=int, default=1)
    p.add_argument('--tokens', type=int, default=8192)
    p.add_argument('--seed', type=int, default=72719)
    p.add_argument('--decode', type=int, default=1024)
    args = p.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        p.error('use a dedicated loopback server')
    if (args.receipt.exists() or args.receipt.is_symlink() or not args.receipt.parent.is_dir()
            or args.receipt.resolve() == args.session.resolve()):
        p.error('choose a new receipt separate from the session in an existing directory')
    if args.phase == 'prime' and (args.session.exists() or args.session.is_symlink()):
        p.error('prime requires a fresh session file')
    if not re.fullmatch(r'[148](?:,[148]){0,2}', args.clients):
        p.error('use comma-separated client counts from 1,4,8')
    counts = list(map(int, args.clients.split(',')))
    if not (len(set(counts)) == len(counts) and 1 <= args.reps <= 32 and 1024 <= args.tokens <= 131072
            and 0 <= args.seed < 2**31 - 4096 and 64 <= args.decode <= 32768):
        p.error('use unique counts, 1..32 repetitions, 1024..131072 tokens, 64..32768 decode and a nonnegative seed')
    model, lanes = bp.preflight(max(counts))
    key = bytes.fromhex(namespace(args.session, create=args.phase == 'prime'))
    if args.phase == 'isolated':
        key = secrets.token_bytes(32)
    rows = []
    for rep in range(args.reps):
        for clients in counts:
            row = burst(args, model, clients, rep, key)
            rows.append(row)
            print(json.dumps({k: row[k] for k in ('clients', 'rep', 'confirmed', 'overlapped_through_ttft',
                                                   'ttft_s', 'decoder_arrival_gaps_s')}), flush=True)
    summary = dict(bursts=len(rows), confirmed=sum(row['confirmed'] for row in rows),
                   fully_overlapped=sum(row['overlapped_through_ttft'] == row['clients'] for row in rows),
                   correct=sum(job['correct'] for row in rows for job in row['lookups']), requests=sum(counts)*args.reps)
    write_receipt(args.receipt, dict(schema='restore-load-v1', phase=args.phase, model=model, lanes=lanes,
                  seed=args.seed, decode=args.decode, tokens=args.tokens, rows=rows, summary=summary))
    print(json.dumps(summary))
    return (client.PASS if summary['correct'] == summary['requests'] and
            summary['confirmed'] == summary['fully_overlapped'] == len(rows) else client.FAIL)


if __name__ == '__main__':
    client.run(main)
