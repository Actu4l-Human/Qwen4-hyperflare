#!/usr/bin/env python3
"""Run twelve eight-client bursts of closed-loop synthetic repairs on dedicated local Flare.

Each image lane replaces one repair per burst with two questions about one PNG.
Repairs/min counts solved cases over the sum of burst spans, including wrong answers,
image work and the repair loop's own tool processing and grading. Overlap is between
client sessions, not necessarily GPU work. Exit 0 for usable data, 2 otherwise.
Use --workspace isolated or shared to add the same synthetic file manifest to
the repairs. Only shared permits coding clients to reuse that prefix within
a burst. Images and separate bursts always have independent scopes.
Effort applies only to repairs. A thinking budget adds to the 1,024-token turn
limit; it does not reduce the space available for tool arguments or the answer.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
import json
import os
from pathlib import Path
import random
import secrets
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import bench_agents as agents
import bench_coding_vision as panel
import bench_prefill as bp
import bench_repair_loop as loop
import bench_tasks
import client
import request_policy


CASES = bench_tasks.repair_cases()
LANES = panel.LANES
ANSWER_TOKENS = 1024
TIMEOUT_S = 150


@dataclass(frozen=True)
class Repair:
    name: str
    seed: int


def plan(seed, images):
    # Rotations keep cases distinct within a burst and preserve each surviving lane across arms.
    order = list(CASES)
    random.Random(bench_tasks.seeded_value(seed, 'order', 0)).shuffle(order)
    for rank in range(len(order)):
        jobs = []
        for lane in range(LANES):
            if lane < LANES - images:
                name = order[(rank + lane) % len(order)]
                jobs.append(Repair(name, bench_tasks.seeded_value(seed, name, lane)))
            else:
                sample = seed + 2 * LANES * rank + lane
                jobs.append(panel.image_pair(sample, bool((sample + rank) % 2), secrets.token_hex(16)))
        yield jobs


@cache
def workspace_prompt():
    files = (f'src/module_{i // 16:02d}/part_{i:04d}.py  tests/test_part_{i:04d}.py' for i in range(512))
    return ('Workspace manifest (background only; the work order identifies the task):\n'
            + '\n'.join(files) + '\n\n' + loop.SYSTEM)


def burst(pool, jobs, model, *, reasoning, max_tokens, workspace=None):
    gate = threading.Barrier(LANES, timeout=20)
    system = workspace_prompt() if workspace else loop.SYSTEM
    scope = secrets.token_hex(16) if workspace == 'shared' else None

    def one(job):
        with client.using_key(''):
            gate.wait()
            if isinstance(job, Repair):
                start = time.perf_counter()
                row = loop.attempt(job.name, CASES[job.name], model=model, seed=job.seed,
                                   reasoning=reasoning, max_tokens=max_tokens, timeout=TIMEOUT_S,
                                   system=system, cache_salt=scope)
                return start, time.perf_counter(), row
            pair = [panel.send(turn, model) for turn in job]
            return pair[0][0], pair[-1][1], pair

    try:
        starts, ends, results = zip(*pool.map(one, jobs))
    except threading.BrokenBarrierError:
        return dict(error='dispatch-timeout', elapsed_s=0., overlap_s=0., repairs=[], images=[])

    # All workers have finished. Only grades and numeric meters leave the burst.
    epoch = min(starts)
    repairs, images = [], []
    for lane, (job, start, end, result) in enumerate(zip(jobs, starts, ends, results, strict=True)):
        session = dict(lane=lane, offset_s=start - epoch, elapsed_s=end - start)
        if isinstance(job, Repair):
            repairs.append(dict(**session, case=job.name, seed=job.seed, **result))
        else:
            turns = []
            for turn, (begin, finish, reply, error) in zip(job, result, strict=True):
                grade = panel.measure(turn, reply) if error is None else dict(error=error, valid=False, exact=False)
                turns.append(dict(kind=turn.kind, seed=turn.request['seed'], elapsed_s=finish - begin,
                                  completed=error is None, **grade))
            images.append(dict(**session, turns=turns, exact=all(t['exact'] for t in turns)))
    return dict(elapsed_s=max(ends) - epoch, overlap_s=max(0., min(ends) - max(starts)),
                repairs=repairs, images=images)


def summarize(bursts):
    elapsed = sum(b['elapsed_s'] for b in bursts)
    concurrent = all(b['overlap_s'] > 0 for b in bursts)
    rows = [r for b in bursts for r in b['repairs']]
    repairs = loop.summarize(rows)
    repairs.update(turns=sum(r['turns'] for r in rows), failures=len(rows) - repairs['successes'],
                   latency_s=bp.distribution(r['elapsed_s'] for r in rows))
    pairs = [p for b in bursts for p in b['images']]
    turns = [t for p in pairs for t in p['turns']]
    images = None
    if pairs:
        images = panel.summarize(turns, elapsed, concurrent)['by_kind']['image']
        images.update(pairs=len(pairs), exact_pairs=sum(p['exact'] for p in pairs),
                      pair_latency_s=bp.distribution(p['elapsed_s'] for p in pairs))

    failed = ('request_error', 'timeout')
    request_errors = sum(r['status'] in failed for r in rows) + sum(not t['completed'] for t in turns)
    meter_errors = sum(r['status'] not in failed and (r['completion_tokens'] is None or r['total_tokens'] is None)
                       for r in rows) + sum(t['completed'] and t['error'] is not None for t in turns)
    usable = concurrent and not request_errors and not meter_errors
    return dict(elapsed_s=elapsed, overlap_s=bp.distribution(b['overlap_s'] for b in bursts),
                concurrent=concurrent, dispatch_failures=sum(bool(b.get('error')) for b in bursts),
                request_errors=request_errors, meter_errors=meter_errors, repairs=repairs, images=images,
                usable=usable, repairs_per_minute=60 * repairs['successes'] / elapsed if usable else None)


def main(argv=None):
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=int, choices=(0, 1, 2), default=1, help='image clients per burst')
    parser.add_argument('--workspace', choices=('isolated', 'shared'),
                        help='add a synthetic file manifest, with private or shared per-burst repair scopes')
    parser.add_argument('--calibrate', action='store_true', help='warm scheduler timings on unrelated private prompts')
    parser.add_argument('--effort', choices=loop.EFFORTS, default='off', help='reasoning for repair clients only')
    parser.add_argument('--thinking-budget', type=int, help='reasoning tokens per repair turn (default 2048 unless off)')
    parser.add_argument('--seed', type=int, default=61937)
    parser.add_argument('--port', type=int, default=8888)
    parser.add_argument('--receipt', type=Path, required=True, help='new private JSON file')
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 0 <= args.seed <= 2**31 - 2 * LANES * len(CASES):
        parser.error('use port 1 to 65535 and a nonnegative 31-bit seed with room for image offsets')
    budget = args.thinking_budget
    if budget is None and args.effort != 'off':
        budget = 2048
    try:
        reasoning = request_policy.reasoning(None, ANSWER_TOKENS, effort=args.effort, budget=budget)
    except ValueError as error:
        parser.error(str(error))
    max_tokens = reasoning.pop('max_tokens')
    receipt = dict(schema='parallel-repair-v1', clients=LANES, images=args.images, seed=args.seed,
                   planned_repairs=(LANES - args.images) * len(CASES), planned_image_requests=2 * args.images * len(CASES),
                   effort=args.effort, thinking_token_budget=budget, max_tokens=max_tokens,
                   timeout_s=TIMEOUT_S, sampling=bench_tasks.SAMPLING,
                   image_timeout_s=panel.TIMEOUT_S, image_sampling=agents.SAMPLING,
                   workspace=args.workspace, complete=False, usable=False, bursts=[])
    previous_url = client.API_URL
    try:
        with (open(args.receipt, 'x', encoding='utf-8', opener=lambda path, flags: os.open(path, flags, 0o600)) as file,
              client.using_key('')):
            client.API_URL = f'http://127.0.0.1:{args.port}'
            phase = 'preflight'
            bursts = receipt['bursts']
            try:
                model, lanes = bp.preflight(LANES)
                receipt.update(model=client._one_line(model), lanes=lanes)
                if args.calibrate:
                    phase = 'calibration'
                    receipt['calibration'] = bp.calibrate()
                    bp.require_idle(previous_burst=True)
                phase = 'counters'
                with ThreadPoolExecutor(LANES) as pool:
                    for rank, jobs in enumerate(plan(args.seed, args.images)):
                        if args.workspace:
                            before = bp.require_idle()
                        row = burst(pool, jobs, model, reasoning=reasoning, max_tokens=max_tokens, workspace=args.workspace)
                        row['rank'] = rank
                        bursts.append(row)
                        if args.workspace:
                            row['server_counter_deltas'] = bp.metric_deltas(before, bp.require_idle(previous_burst=True))
            except client.ApiError:
                json.dump(dict(receipt, error=f'{phase}-failed'), file, allow_nan=False)
                print(f'parallel repair: {phase} failed', file=sys.stderr)
                return client.CANNOT_RUN
            summary = summarize(bursts)
            receipt.update(summary=summary, usable=summary['usable'],
                           complete=not summary['dispatch_failures'] and not summary['request_errors'])
            json.dump(receipt, file, indent=2, allow_nan=False)
            file.write('\n')
    except OSError:
        raise client.ApiError('could not write receipt (path must be new and writable)') from None
    finally:
        client.API_URL = previous_url
    print(json.dumps(summary, allow_nan=False))
    return client.PASS if summary['usable'] else client.CANNOT_RUN


if __name__ == '__main__':
    client.run(main)
