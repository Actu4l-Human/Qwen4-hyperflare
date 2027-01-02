#!/usr/bin/env python3
"""Two synchronized eight-client waves per repetition on a dedicated local Flare server.

Coding lanes request strict tools, then edit using only fixture calls and results.
Image lanes ask two different questions about one PNG in a fresh private scope.
Client overlap does not establish GPU overlap. Repeating an image does not prove a cache hit.
Exit 0 for exact answers, 1 for grading failures, 2 for unusable measurements.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
import json
import os
from pathlib import Path
import random
import re
import secrets
import sys
import threading
import time
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import bench_agents as agents
import bench_prefill as bp
import client
import visioncheck


LANES = 8
TIMEOUT_S = 180


@dataclass(frozen=True, repr=False)
class Job:
    kind: str
    request: dict
    want: list | dict | str
    salt: str


@cache
def image(alternate):
    return visioncheck.image_part(visioncheck.png(alternate=alternate))


def image_pair(sample, alternate, salt):
    part = image(alternate)
    circle, square = ('green', 'orange') if alternate else ('red', 'blue')

    def question(seed, shapes, answer):
        # Change the prefix before the attachment so an unchanged prompt cannot answer the replay.
        text = (f'Item {seed}. What color is each shape, {shapes}? '
                'Reply only with two lowercase color names separated by one space.')
        messages = [dict(role='user', content=[dict(type='text', text=text), part])]
        return Job('image', dict(messages=messages, seed=seed, max_tokens=32), answer, salt)

    return (question(sample, 'circle then square', f'{circle} {square}'),
            question(sample + LANES, 'square then circle', f'{square} {circle}'))


def plan(seed, images, rep):
    first, replay = [], []
    for lane in range(LANES):
        sample = seed + 2 * LANES * rep + lane
        salt = secrets.token_hex(16)
        if lane >= LANES - images:
            initial, followup = image_pair(sample, bool((sample + rep) % 2), salt)
            first.append(initial)
            replay.append(followup)
        else:
            _, messages, history, calls, edit = agents.fixture((LANES + 1) * rep + lane, random.Random(sample))
            tools = dict(tools=agents.TOOLS, parallel_tool_calls=len(calls) > 1)
            first.append(Job('tools', dict(messages=messages, seed=sample, max_tokens=256,
                                           tool_choice='required', **tools), calls, salt))
            replay.append(Job('edit', dict(messages=messages + history, seed=sample + LANES, max_tokens=384,
                                           tool_choice='none', **tools), edit, salt))
    return first, replay


def grade_image(reply, want):
    if reply.finish_reason != 'stop' or reply.tool_calls:
        return False, 'no-complete-image-answer'
    answer = reply.content.strip()
    if not re.fullmatch('[a-z]+ [a-z]+', answer):
        return False, 'bad-color-format'
    return True, None if answer == want else 'wrong-colors'


GRADES = {'tools': agents.grade_tools, 'edit': agents.grade_edit, 'image': grade_image}


def measure(job, reply):
    valid, reason = GRADES[job.kind](reply, job.want)
    timing = agents.timing(reply)
    details = reply.usage.get('prompt_tokens_details') or {}
    multi = details.get('multimodal_tokens') or {}
    visual = multi.get('image', 0) if isinstance(multi, dict) else None
    visual = visual if type(visual) is int and visual >= 0 else None
    error = None
    if (not timing['valid'] or not timing['first_delta_s']
            or timing['completion_tokens'] > job.request['max_tokens']):
        error = 'bad-timing-or-usage'
    elif visual is None or visual > timing['prompt_tokens'] or bool(visual) != (job.kind == 'image'):
        error = 'bad-image-usage'
    return dict(valid=valid, exact=valid and reason is None, reason=reason, error=error,
                finish=reply.finish_reason if reply.finish_reason in bp.FINISH_REASONS else 'other',
                ttft_s=timing['first_delta_s'], latency_s=timing['wall_s'], image_tokens=visual,
                prompt_tokens=timing['prompt_tokens'], cached_tokens=timing['cached_tokens'],
                completion_tokens=timing['completion_tokens'])


def summarize(rows, wall_s, concurrent):
    def stats(group):
        measured = [r for r in group if r['error'] is None]
        errors = len(group) - len(measured)
        return dict(requests=len(group), completed=sum(r['completed'] for r in group), errors=errors,
                    valid=sum(r['valid'] for r in group), exact=sum(r['exact'] for r in group),
                    ttft_s=bp.distribution(r['ttft_s'] for r in measured),
                    latency_s=bp.distribution(r['latency_s'] for r in measured),
                    completion_tokens=None if errors else sum(r['completion_tokens'] for r in group))

    overall = stats(rows)
    tokens = overall['completion_tokens']
    by_kind = {}
    for name in GRADES:
        group = [r for r in rows if r['kind'] == name]
        if group:
            by_kind[name] = stats(group)
    return dict(**overall, by_kind=by_kind, concurrent=concurrent, wall_s=wall_s,
                tokens_per_s=tokens / wall_s if concurrent and tokens is not None else None)


def send(job, model):
    # The client's credential override is context-local, not inherited by pool workers.
    with client.using_key(''):
        start = time.perf_counter()
        try:
            reply = client.chat(model=model, stream=True, thinking=False, timeout=TIMEOUT_S,
                                cache_salt=job.salt, **agents.SAMPLING, **job.request)
        except client._HttpError as exc:
            return start, time.perf_counter(), None, f'http-{exc.status}'
        except client.ApiError:
            return start, time.perf_counter(), None, 'request-failed'
        return start, time.perf_counter(), reply, None


def wave(pool, jobs, model):
    gate = threading.Barrier(len(jobs), timeout=20)

    def dispatch(job):
        try:
            gate.wait()
        except threading.BrokenBarrierError:
            now = time.perf_counter()
            return now, now, None, 'dispatch-timeout'
        return send(job, model)

    # Finish all streams before parsing edit ASTs or computing request fingerprints.
    batch = list(pool.map(dispatch, jobs))
    starts, ends, _, _ = zip(*batch)
    wall = max(ends) - min(starts)
    overlap = max(0., min(ends) - max(starts))
    rows = []
    for lane, (job, (start, end, reply, error)) in enumerate(zip(jobs, batch, strict=True)):
        result = measure(job, reply) if reply is not None else dict(valid=False, exact=False, error=error)
        rows.append(dict(lane=lane, kind=job.kind, seed=job.request['seed'], request_sha256=bp.digest(job.request),
                         elapsed_s=end - start, completed=reply is not None, **result))
    return dict(rows=rows, overlap_s=overlap, **summarize(rows, wall, concurrent=overlap > 0))


def run_panel(args, model):
    waves = []
    pairs = {name: dict(total=0, completed=0, valid=0, exact=0) for name in ('coding', 'image')}
    with ThreadPoolExecutor(LANES) as pool:
        for rep in range(args.reps):
            for phase, jobs in zip(('tools', 'edit'), plan(args.seed, args.images, rep), strict=True):
                waves.append(dict(rep=rep, phase=phase, **wave(pool, jobs, model)))
            for first, replay in zip(waves[-2]['rows'], waves[-1]['rows'], strict=True):
                pair = pairs['image' if first['kind'] == 'image' else 'coding']
                pair['total'] += 1
                for key in ('completed', 'valid', 'exact'):
                    pair[key] += first[key] and replay[key]
    summary = summarize([r for w in waves for r in w['rows']], sum(w['wall_s'] for w in waves),
                        concurrent=all(w['concurrent'] for w in waves))
    summary['pairs'] = pairs
    return waves, summary


def main(argv=None):
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True, help='numeric loopback Flare URL, e.g. http://127.0.0.1:8888')
    parser.add_argument('--seed', type=int, default=61937)
    parser.add_argument('--images', choices=(0, 1, 2), type=int, default=1, help='image lanes per wave, 0 for coding only')
    parser.add_argument('--reps', type=int, default=1, help='number of two-wave sessions, 1 to 64')
    parser.add_argument('--receipt', type=Path, required=True, help='new private JSON file')
    args = parser.parse_args(argv)
    if not 1 <= args.reps <= 64 or not 0 <= args.seed <= 2**31 - 2 * LANES * args.reps:
        parser.error('use 1 to 64 repetitions and a nonnegative 31-bit seed with room for offsets')
    url = client.normalize_api_url(args.url)
    parts = urlsplit(url)
    port = f':{parts.port}' if parts.port else ''
    if parts.path or parts.netloc not in ('127.0.0.1' + port, '[::1]' + port):
        parser.error('use 127.0.0.1 or [::1] with no path except optional /v1')
    previous_url = client.API_URL
    receipt = dict(schema='coding-vision-v1', seed=args.seed, reps=args.reps, images=args.images, clients=LANES,
                   sampling=agents.SAMPLING, timeout_s=TIMEOUT_S, complete=False, passed=False,
                   timing='TTFT to first content/reasoning/tool delta; latency through stream end. '
                          'Quantiles use measured requests including wrong answers. Wall is the sum of client '
                          'wave spans, excluding setup and grading. Tokens/s uses all completion tokens over wall.')
    try:
        with (open(args.receipt, 'x', encoding='utf-8', opener=lambda path, flags: os.open(path, flags, 0o600)) as file,
              client.using_key('')):
            client.API_URL = url
            try:
                model, lanes = bp.preflight(LANES)
            except client.ApiError:
                json.dump(dict(receipt, error='preflight-failed'), file, allow_nan=False)
                raise
            waves, summary = run_panel(args, model)
            usable = not summary['errors'] and summary['concurrent']
            passed = usable and summary['exact'] == summary['requests']
            receipt.update(model=client._one_line(model), lanes=lanes, waves=waves, summary=summary,
                           complete=summary['completed'] == summary['requests'], passed=passed)
            json.dump(receipt, file, indent=2, allow_nan=False)
            file.write('\n')
    except OSError:
        raise client.ApiError('could not write receipt (path must be new and writable)') from None
    finally:
        client.API_URL = previous_url
    print(json.dumps(summary, allow_nan=False))
    if not usable:
        return client.CANNOT_RUN
    return client.PASS if passed else client.FAIL


if __name__ == '__main__':
    client.run(main)
