#!/usr/bin/env python3
"""Compare DFlash2 on a fixed, cold, synthetic mixture at 1, 2, 4 and 8 lanes.

Use train, calibration and test only for confidence capture with distinct
server run IDs. Reserve benchmark for timing on uninstrumented cores. No tool
executes and no generated text, credentials or cache salts enter the receipt.
During timing, a failed stream counts against its grade, is never retried and
makes aggregate throughput unknown. Exit 2 reports any request failure.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import secrets
import sys
import threading
import time
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import bench_agents as agents
import bench_prefill as bp
import client
from receipts import write_receipt


SPLITS = {'train': 11037, 'calibration': 28061, 'test': 47339, 'benchmark': 63667}
KINDS = ('python', 'config', 'tools', 'edit', 'code', 'prose')
CLIENTS = (1, 2, 4, 8)
WORDS = 'white pine stone rust copper river spruce blue fern cloud north tower meadow port'.split()


@dataclass(frozen=True)
class Job:
    kind: str
    seed: int
    messages: list
    limit: int
    want: object = None
    tools: dict | None = None

    @property
    def digest(self):
        return bp.digest([self.messages, self.tools, self.limit, self.seed])

    def grade(self, reply):
        if self.kind in ('tools', 'edit'):
            grader = agents.grade_tools if self.kind == 'tools' else agents.grade_edit
            valid, reason = grader(reply, self.want)
            return valid and reason is None
        if self.want is None:
            return None
        return (reply.finish_reason == 'stop' and not reply.tool_calls
                and reply.content.removesuffix('\n').removesuffix('\r') == self.want)


def fixture(kind, seed):
    rng = random.Random(seed)
    if kind in ('tools', 'edit'):
        _, messages, replay, calls, edit = agents.fixture(seed, rng)
        tool = kind == 'tools'
        return Job(kind, seed, messages if tool else messages + replay, 256 if tool else 384,
                   calls if tool else edit, dict(tools=agents.TOOLS, tool_choice='required' if tool else 'none',
                                               parallel_tool_calls=len(calls) > 1))
    if kind in ('python', 'config'):
        lines = [f'    "{rng.choice(WORDS)}_{i:02d}": "{rng.choice(WORDS)}-{rng.randrange(100, 999)}",'
                 if kind == 'python' else f'{rng.choice(WORDS)}_{i:02d} = "{rng.choice(WORDS)}-{rng.randrange(100, 999)}"'
                 for i in range(16)]
        index = rng.randrange(2, 14)
        old = lines[index]
        new = old.replace(' = "', ' = "revised-').replace(': "', ': "revised-')
        if kind == 'python':
            lines = ['REGISTRY = {', *lines, '}']
        content = '\n'.join(lines)
        prompt = (f'Edit file {seed}. Replace just the exact line\n{old}\nwith\n{new}\n'
                  'Return the entire edited file. Keep all other characters, spaces and line breaks. '
                  'No Markdown, explanations, or extra lines. Original file:\n' + content)
        return Job(kind, seed, [dict(role='user', content=prompt)], 384, content.replace(old, new))
    if kind == 'code':
        item = rng.choice(('priority queue', 'ring buffer', 'ordered set', 'directed graph', 'document index'))
        language = rng.choice(('Python', 'C++', 'JavaScript', 'Go'))
        prompt = f'Implement a {item} in {language}. Use a capacity of {seed}. Explain it and give tests.'
    elif kind == 'prose':
        item = rng.choice(('a city water system', 'a gallery', 'a market', 'a railway', 'a summer garden'))
        prompt = f'Write a long story about {item} serving a town of {seed} people. Use a conversational style.'
    else:
        raise ValueError('unknown fixture')
    return Job(kind, seed, [dict(role='user', content=prompt)], 256)


def schedule(split, *, clients=CLIENTS, kinds=KINDS):
    base = SPLITS[split]
    schedule = [(n, task) for n in CLIENTS for task in KINDS]
    random.Random(base).shuffle(schedule)
    # Filter after numbering so each subset retains its full-run prompts and seeds.
    for i, (n, task) in enumerate(schedule):
        if n in clients and task in kinds:
            yield n, task, [fixture(task, base + i * 10 + lane) for lane in range(n)]


def source_counts(text):
    totals = {}
    pattern = r'^flare_speculative_drafts_total\{depth="\d+",source="(copy|mtp)",outcome="(offered|accepted)"\} (\d+)$'
    for source, outcome, value in re.findall(pattern, text, re.M):
        key = source + '_' + outcome
        totals[key] = totals.get(key, 0) + int(value)
    return totals


_PROGRAMS = ('rounds', 'gpu_nanoseconds', 'emitted_tokens')


def program_counts(text):
    """CUDA time includes proposal + verification. Batch/width are graph capacities, not active counts."""
    if any(f'# TYPE flare_speculative_{name}_total counter' not in text for name in _PROGRAMS):
        return None
    programs = {}
    pattern = (r'^flare_speculative_(rounds|gpu_nanoseconds|emitted_tokens)_total'
               r'\{batch="(\d+)",width="(\d+)"\} (\d+)$')
    for metric, batch, width, value in re.findall(pattern, text, re.M):
        key = int(batch), int(width)
        programs.setdefault(key, {})[metric] = int(value)
    return programs


def program_delta(before, after):
    # Native metrics omit all widths for a batch until its first launch.
    if before is None or after is None or not before.keys() <= after.keys():
        return None
    rows = []
    for key, counts in sorted(after.items()):
        prior = before.get(key)
        if len(counts) != len(_PROGRAMS) or (prior is not None and prior.keys() != counts.keys()):
            return None
        rounds, ns, emitted = (counts[k] - (prior[k] if prior else 0) for k in _PROGRAMS)
        if min(rounds, ns, emitted) < 0 or not rounds and (ns or emitted):
            return None
        if rounds:
            rows.append(dict(batch=key[0], width=key[1], rounds=rounds, gpu_ns=ns or None, emitted=emitted))
    return rows


def counts():
    text = bp.server_call(client.response_bytes, '/metrics?format=prometheus', timeout=10).decode()
    return source_counts(text) | {'programs': program_counts(text)}


def cache_scope(split):
    """Opt the calibration splits in explicitly; never label ordinary traffic or readiness."""
    if split not in SPLITS:
        raise ValueError('unknown draft split')
    prefix = '' if split == 'benchmark' else 'qwen4-draft-v1:'
    return prefix + secrets.token_hex(16)


def wave(pool, kind, jobs, split):
    start = None

    def release():
        nonlocal start
        start = time.perf_counter()

    gate = threading.Barrier(len(jobs), timeout=20, action=release)

    def send(job):
        salt = cache_scope(split)
        gate.wait()
        try:
            reply = bp.server_call(client.chat, job.messages, max_tokens=job.limit, seed=job.seed, timeout=180,
                                   cache_salt=salt, stream=True, **agents.SAMPLING, **(job.tools or {}))
        except client.ApiError:
            if split != 'benchmark':
                raise  # Never fit a cutoff on a partially observed calibration run.
            return dict(valid=False, error='request-failed', elapsed_s=time.perf_counter() - start,
                        request_sha256=job.digest, seed=job.seed, correct=False if job.want is not None else None,
                        prompt_tokens=None, completion_tokens=None, cached_tokens=None, wall_s=None)
        elapsed = time.perf_counter() - start
        row = agents.timing(reply)
        if not row['valid'] or row['cached_tokens'] != 0 or row['completion_tokens'] > job.limit:
            raise client.ApiError('missing timing, invalid output budget, or non-cold prompt')
        answer = [reply.content, reply.reasoning, [(c.get('name'), c.get('arguments')) for c in reply.tool_calls]]
        row.update(correct=job.grade(reply), request_sha256=job.digest, elapsed_s=elapsed, seed=job.seed,
                   answer_sha256=bp.digest(answer), truncated=reply.finish_reason == 'length')
        return row

    before = counts()
    rows = list(pool.map(send, jobs))
    bp.require_idle(previous_burst=True)
    after = counts()
    programs = program_delta(before.pop('programs', None), after.pop('programs', None))
    delta = {k: after[k] - before[k] for k in before if k in after and after[k] >= before[k]}
    return dict(kind=kind, clients=len(jobs), wall_s=max(r['elapsed_s'] for r in rows),
                counters=delta, programs=programs, rows=rows)


def summarize(waves):
    rows = [r for w in waves for r in w['rows']]
    wall = sum(w['wall_s'] for w in waves)
    failed = sum(not r['valid'] for r in rows)
    tokens = None if failed else sum(r['completion_tokens'] for r in rows)
    return dict(requests=len(rows), failed_requests=failed, wall_s=wall, completion_tokens=tokens,
                tokens_per_s=None if failed else tokens / wall,
                graded=sum(r['correct'] is not None for r in rows), correct=sum(r['correct'] is True for r in rows))


def breakdown(waves):
    """One synchronized wave per workload and concurrency, never pool unlike tasks."""
    result = {}
    for wave in waves:
        detail = summarize([wave])
        counts = wave['counters']
        offered = counts.get('mtp_offered')
        accepted = counts.get('mtp_accepted')
        detail['mtp_acceptance'] = accepted / offered if offered and accepted is not None else None
        result.setdefault(wave['kind'], {})[str(wave['clients'])] = detail
    return result


def main():
    p = client.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=SPLITS, default='benchmark')
    p.add_argument('--clients', type=int, choices=CLIENTS, nargs='+', default=CLIENTS)
    p.add_argument('--kinds', choices=KINDS, nargs='+', default=KINDS,
                   help='code and prose measure free generation; python/config/tools/edit have exact grades')
    p.add_argument('--receipt', type=Path, required=True)
    args = p.parse_args()
    if args.receipt.exists() or args.receipt.is_symlink():
        p.error('choose a new receipt')
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        p.error('use a dedicated loopback server')
    model, _ = bp.preflight(max(args.clients))
    if client.model_id() != model:
        raise client.ApiError('model changed before measurement')
    with ThreadPoolExecutor(max_workers=max(args.clients)) as pool:
        jobs = schedule(args.split, clients=args.clients, kinds=args.kinds)
        waves = [wave(pool, kind, batch, args.split) for _, kind, batch in jobs]
    summary = summarize(waves)
    summary['by_kind_and_clients'] = breakdown(waves)
    write_receipt(args.receipt, dict(schema='draft-mix-v1', split=args.split, seed=SPLITS[args.split], waves=waves,
                                    complete=not summary['failed_requests'],
                                    sampling_summary=client.sampling_summary(agents.SAMPLING, metadata=client.model_sampling()),
                                    summary=summary))
    print(json.dumps(summary))
    if summary['failed_requests']:
        return client.CANNOT_RUN
    return client.PASS if summary['correct'] == summary['graded'] else client.FAIL


if __name__ == '__main__':
    client.run(main)
