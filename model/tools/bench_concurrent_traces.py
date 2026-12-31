#!/usr/bin/env python3
"""Replay one pinned AgentPerf trace per client on a dedicated loopback Flare server.

This measures fixed-output transport, not successful edits or an AgentPerf score.
Each client replays recorded history in order, never a generated answer. No tools
are executed. Prepare the trace cache with tools/bench_agentperf.py --prepare.
The tasks drain at different times. Throughput covers the entire run, not just
the window with eight active clients. Client overlap is not GPU occupancy.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import bench_agentperf as aa
import bench_prefill as bp
import client


def replay(url, model, task, rows, prefix, seed, start, salt):
    turns = []
    with client.using_key(''):
        start.wait(timeout=30)
        begin = time.perf_counter()
        for row in rows:
            body = aa.request_body(row, model, prefix, 'exact', seed)
            body['cache_salt'] = salt
            result = aa.run_turn(url, body, 300, 'exact')
            turns.append(dict(result, requested_completion_tokens=body['max_tokens']))
        end = time.perf_counter()
    return dict(task=task.id, elapsed_s=end - begin, turns=turns), begin, end


def run(traces, url, model, seed):
    start = threading.Barrier(len(traces))
    prefix = f'{" ".join(f"{seed:032d}")}\nPerformance replay cache namespace. Ignore the digits above.\n\n'
    salt = secrets.token_hex(16)
    with ThreadPoolExecutor(len(traces)) as pool:
        jobs = [pool.submit(replay, url, model, task, rows, prefix, seed, start, salt) for task, rows in traces]
        tasks, starts, ends = zip(*(job.result() for job in jobs))
    elapsed = max(ends) - min(starts)
    overlap = max(0., min(ends) - max(starts))
    summary = aa.aggregate([row for task in tasks for row in task['turns']])
    # The serial aggregate sums overlapping requests. Only the client span measures throughput.
    summary['sum_turn_wall_s'] = summary.pop('wall_s')
    del summary['completion_tokens_per_wall_s']
    usable = not summary['failed_turns'] and overlap > 0
    return dict(tasks=tasks, aggregate=summary, elapsed_s=elapsed, overlap_s=overlap,
                mean_active_clients=sum(task['elapsed_s'] for task in tasks) / elapsed,
                tokens_per_s=summary['completion_tokens'] / elapsed if usable else None)


def main(argv=None):
    parser = aa.Parser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, default=aa.DEFAULT_CACHE)
    parser.add_argument('--port', type=int, default=8888)
    parser.add_argument('--seed', type=int, default=4321, help='sampling and prompt seed; cache scope is fresh per run')
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 0 <= args.seed < 2**32:
        parser.error('invalid port or seed')
    url = f'http://127.0.0.1:{args.port}'
    try:
        traces = [(task, aa.load_trace(args.cache_dir / aa.REVISION, task)) for task in aa.TASKS]
        with client.using_key(''):
            previous_url = client.API_URL
            try:
                client.API_URL = url
                model, lanes = bp.preflight(len(traces))
            finally:
                client.API_URL = previous_url
            _, context, version, _ = aa.endpoint_metadata(url, model)
        if context is not None and context < max(task.context for task in aa.TASKS):
            raise aa.BenchError('advertised context too small')
        with open(args.receipt, 'x', encoding='utf-8', opener=lambda path, flags: os.open(path, flags, 0o600)) as file:
            result = run(traces, url, model, args.seed)
            json.dump(dict(schema='concurrent-traces-v1', revision=aa.REVISION, seed=args.seed,
                           model=client._one_line(model), engine_version=version, lanes=lanes,
                           clients=len(traces), context=context, **result),
                      file, allow_nan=False)
            file.write('\n')
    except aa.BenchError as exc:
        raise client.ApiError(str(exc)) from None
    except OSError:
        raise client.ApiError('check the local trace cache and choose a new receipt path') from None
    print(json.dumps({k: v for k, v in result.items() if k != 'tasks'}))
    return client.PASS if result['tokens_per_s'] else client.CANNOT_RUN


if __name__ == '__main__':
    client.run(main)
