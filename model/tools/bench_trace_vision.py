#!/usr/bin/env python3
"""Replay all eight pinned coding traces alongside one or two image clients.

Prepare the trace cache with tools/bench_agentperf.py --prepare. Use an idle
8-lane loopback server with scoped image caching. Coding tokens/s counts only
fixed-output trace completions over the entire client span. Overlap measures
clients, not GPU occupancy. Exit 0 for a usable trial even if image grades are
imperfect, 2 for an unusable measurement. No tools are executed.
"""
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import threading
import time

import bench_coding_vision as vis
from bench_concurrent_traces import aa, bp, client, replay


MODEL = 'Qwen4-35B-A3B-Unbound-NVFP4'
GROUPS = {
    1: ((0,), (1,), (2, 4), (3,), (5,), (6,), (7,)),
    2: ((0,), (1,), (2, 4, 3), (5,), (6,), (7,)),
}
PACER = 6
ARRIVALS = tuple(rank * 40 // 12 for rank in range(12))
TURNS = 168
QUOTA = 30883


def workload(cache_dir, seed, images):
    traces = [(task, aa.load_trace(cache_dir / aa.REVISION, task)) for task in aa.TASKS]
    if len(traces) != vis.LANES or (aa.TASKS[PACER].id, aa.TASKS[PACER].turns) != ('django__django-14500', 40):
        raise aa.BenchError('unexpected pinned task schedule')
    budgets = [aa.request_body(row, MODEL, '', 'exact', seed)['max_tokens'] for _, rows in traces for row in rows]
    if len(budgets) != TURNS or sum(budgets) != QUOTA:
        raise aa.BenchError('unexpected pinned trace quotas')
    pairs = [[vis.image_pair(seed + 16 * rank + lane, bool((rank + lane) % 2), secrets.token_hex(16))
              for rank in range(len(ARRIVALS))] for lane in range(images)]
    return traces, pairs


def all_active_s(lanes):
    """Sweep actual task and image-request intervals, never a lane's enclosing span."""
    if len(lanes) != vis.LANES:
        return 0.
    events = []
    for lane in lanes:
        previous = 0
        for row in lane:
            if not previous <= row['begin'] < row['end']:
                return 0.
            events.extend(((row['begin'], 1), (row['end'], -1)))
            previous = row['end']
    active = last = 0.
    depth = 0
    for at, delta in sorted(events):
        if depth == vis.LANES:
            active += at - last
        depth += delta
        last = at
    return active


def dispatch(url, seed, traces, pairs):
    # Each timestamp is published once, just before replay constructs that turn.
    releases = {turn: Future() for turn in ARRIVALS}
    start = threading.Barrier(vis.LANES, timeout=30)
    salt = secrets.token_hex(16)
    prefix = f'{" ".join(f"{seed:032d}")}\nPerformance replay cache namespace. Ignore the digits above.\n\n'

    def pace(rows):
        for turn, row in enumerate(rows):
            if turn in releases:
                releases[turn].set_result(time.perf_counter())
            yield row

    def text(ids):
        records = []
        try:
            for position, i in enumerate(ids):
                task, rows = traces[i]
                gate = start if position == 0 else threading.Barrier(1)
                item, begin, end = replay(url, MODEL, task, pace(rows) if i == PACER else rows, prefix, seed, gate, salt)
                records.append(dict(item, begin=begin, end=end))
            return records
        finally:
            if PACER in ids:
                for release in releases.values():
                    release.cancel()  # Wake waiting image clients if replay stopped early.

    def images(lane):
        start.wait()
        records = []
        for rank, (turn, pair) in enumerate(zip(ARRIVALS, pairs[lane], strict=True)):
            scheduled = releases[turn].result(timeout=330)
            replies = []
            for job in pair:
                begin, end, reply, error = vis.send(job, MODEL)
                if reply is None:
                    result = dict(valid=False, exact=False, error=error)
                else:
                    result = vis.measure(job, reply)
                    if not result['error'] and result['image_tokens'] != 120:
                        result['error'] = 'bad-image-usage'
                replies.append(dict(result, begin=begin, end=end, seed=job.request['seed'], sha256=bp.digest(job.request)))
            records.append(dict(lane=lane, rank=rank, after=turn, turns=replies,
                                dispatch_lag_s=replies[0]['begin'] - scheduled, latency_s=replies[-1]['end'] - scheduled))
        return records

    with ThreadPoolExecutor(vis.LANES) as pool:
        coding = [pool.submit(text, ids) for ids in GROUPS[len(pairs)]]
        vision = [pool.submit(images, lane) for lane in range(len(pairs))]
        return [job.result() for job in coding], [job.result() for job in vision]


def summarize(coding, vision, counters, error):
    tasks = [task for lane in coding for task in lane]
    pairs = [pair for lane in vision for pair in lane]
    pictures = [[row for pair in lane for row in pair['turns']] for lane in vision]
    lanes = coding + pictures
    first = min(lane[0]['begin'] for lane in lanes)
    for lane in lanes:
        for row in lane:
            row['begin'] -= first
            row['end'] -= first
    wall = max(lane[-1]['end'] for lane in lanes)
    active = all_active_s(lanes)

    turns = [row for task in tasks for row in task['turns']]
    for row in turns:
        if 'failure' not in row and not (row['ttft_s'] and 0 < row['ttft_s'] <= row['wall_s']):
            row['failure'] = 'bad-timing'
    stats = aa.aggregate(turns)
    stats['sum_turn_wall_s'] = stats.pop('wall_s')
    del stats['completion_tokens_per_wall_s']
    wrong = [(pair['lane'], pair['after'], step, row.get('reason'))
             for pair in pairs for step, row in enumerate(pair['turns']) if not row['exact']]
    failed = sum(row['error'] is not None for lane in pictures for row in lane)
    expected = len(vision) * len(ARRIVALS)
    complete = (stats['attempted_turns'] == stats['succeeded_turns'] == TURNS
                and stats['completion_tokens'] == stats['requested_completion_tokens'] == QUOTA
                and len(pairs) == expected and not failed)
    hits = counters.get('vision_embedding_cache_hits')
    misses = counters.get('vision_embedding_cache_misses')
    launches = counters.get('vision_encoder_launches')
    packed = counters.get('vision_encoder_pairs')
    if not complete:
        error = 'incomplete-workload'
    elif not active:
        error = 'no-eight-client-overlap'
    elif not error and not (hits == misses == expected and launches is not None and packed is not None
                            and launches + packed == expected):
        error = 'vision-counter-mismatch'
    return dict(complete=complete, usable=error is None, error=error, elapsed_s=wall, all_active_s=active,
                tokens_per_s=QUOTA / wall if error is None else None, image_correct=2 * len(pairs) - len(wrong),
                image_failures=failed, wrong=wrong, pair_p95_s=bp.distribution(p['latency_s'] for p in pairs)['p95'],
                aggregate=stats, task_records=tasks, image_records=pairs, counters=counters)


def run(args, url):
    traces, pairs = workload(args.cache_dir, args.seed, args.images)
    model, lanes = bp.preflight(vis.LANES)
    if lanes != vis.LANES or model != MODEL:
        raise aa.BenchError(f'need exactly {vis.LANES} lanes serving {MODEL}')
    _, context, version, _ = aa.endpoint_metadata(url, model)
    if context is not None and context < max(task.context for task in aa.TASKS):
        raise aa.BenchError('advertised context too small')
    before = bp.require_idle()
    coding, vision = dispatch(url, args.seed, traces, pairs)
    try:
        counters = bp.metric_deltas(before, bp.require_idle(previous_burst=True))
        error = None
    except client.ApiError:
        counters, error = {}, 'postflight failed'
    return dict(model=model, lanes=lanes, engine_version=version, **summarize(coding, vision, counters, error))


def main(argv=None):
    parser = aa.Parser(description=__doc__)
    parser.add_argument('--images', type=int, choices=GROUPS, required=True, help='concurrent image clients')
    parser.add_argument('--seed', type=int, default=4321)
    parser.add_argument('--port', type=int, default=8888)
    parser.add_argument('--cache-dir', type=Path, default=aa.DEFAULT_CACHE)
    parser.add_argument('--receipt', type=Path, required=True, help='new private JSON file')
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 0 <= args.seed < 2**31 - 200:
        parser.error('invalid port or seed')
    receipt = dict(schema='trace-vision-v1', revision=aa.REVISION, groups=GROUPS[args.images], images=args.images,
                   seed=args.seed, usable=False, complete=False, tokens_per_s=None)
    previous = client.API_URL
    try:
        with (open(args.receipt, 'x', encoding='utf-8', opener=lambda path, flags: os.open(path, flags, 0o600)) as file,
              client.using_key('')):
            client.API_URL = f'http://127.0.0.1:{args.port}'
            try:
                receipt.update(run(args, client.API_URL))
            except aa.BenchError as exc:
                receipt['error'] = str(exc)
            except client.ApiError:
                receipt['error'] = 'preflight-failed'
            except (threading.BrokenBarrierError, CancelledError, TimeoutError):
                receipt['error'] = 'dispatch-failed'
            json.dump(receipt, file, allow_nan=False)
            file.write('\n')
    except OSError:
        raise client.ApiError('could not write receipt (path must be new and writable)') from None
    finally:
        client.API_URL = previous
    keys = ('seed', 'images', 'usable', 'error', 'elapsed_s', 'tokens_per_s', 'all_active_s',
            'image_correct', 'image_failures', 'wrong', 'pair_p95_s')
    print(json.dumps({k: receipt[k] for k in keys if k in receipt}, allow_nan=False))
    return client.PASS if receipt['usable'] else client.CANNOT_RUN


if __name__ == '__main__':
    client.run(main)
