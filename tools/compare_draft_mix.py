#!/usr/bin/env python3
"""Compare two complete, cold bench_draft_mix receipts. Never infer missing acceptance.

Resample paired bursts, not individual concurrent requests. The interval is
conditional on this workload mix; it does not capture machine or run-order
drift. Model revision, core flags and runtime must be verified separately.
When answer hashes exist, also show whole bursts with equal visible answers,
tool arguments, reasoning, length and truncation. This post-hoc subset is a
diagnostic, not a replacement for the full panel or evidence of token parity.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re

from bench_draft_mix import CLIENTS, KINDS, summarize


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _work(receipt):
    if (receipt['schema'] != 'draft-mix-v1' or receipt['split'] != 'benchmark'
            or receipt['complete'] is not True or not receipt['sampling_summary'] or not receipt['waves']):
        raise ValueError('require complete, uninstrumented benchmark receipts with sampling metadata')
    work = []
    seen = set()
    for wave in receipt['waves']:
        kind, n = wave['kind'], wave['clients']
        if (kind not in KINDS or type(n) is not int or n not in CLIENTS or n != len(wave['rows'])
                or not _positive(wave['wall_s']) or (kind, n) in seen):
            raise ValueError('missing, duplicate or invalid burst')
        seen.add((kind, n))
        for row in wave['rows']:
            if (row['valid'] is not True or type(row['cached_tokens']) is not int or row['cached_tokens'] != 0
                    or not re.fullmatch('[a-f0-9]{64}', row['request_sha256']) or type(row['seed']) is not int
                    or any(type(row[k]) is not int or row[k] <= 0 for k in ('completion_tokens', 'prompt_tokens'))
                    or not _positive(row['first_delta_s']) or row['first_delta_s'] > wave['wall_s']
                    or not (row['correct'] is None if kind in ('code', 'prose') else type(row['correct']) is bool)):
                raise ValueError('expected valid cold rows with matched grade coverage and timings')
            if 'answer_sha256' in row and (not re.fullmatch('[a-f0-9]{64}', row['answer_sha256'])
                                           or type(row['truncated']) is not bool):
                raise ValueError('invalid answer fingerprint or truncation flag')
            work.append((kind, n, row['seed'], row['request_sha256'], row['prompt_tokens']))
    return receipt['seed'], receipt['sampling_summary'], work


def _arm(waves):
    result = summarize(waves)
    first = sorted(row['first_delta_s'] for wave in waves for row in wave['rows'])
    result['first_delta_p95_s'] = first[math.ceil(.95 * len(first)) - 1]
    offered = accepted = 0
    complete = True
    for wave in waves:
        counts = wave['counters']
        n, a = counts.get('mtp_offered'), counts.get('mtp_accepted')
        if n is None or a is None:
            complete = False
        elif type(n) is not int or type(a) is not int or not 0 <= a <= n:
            raise ValueError('inconsistent speculative counters')
        else:
            offered += n
            accepted += a
    result.update(offered=offered if complete else None, accepted=accepted if complete else None,
                  acceptance=accepted / offered if complete and offered else None)
    return result


def _effect(pairs, interval=False):
    a, b = map(_arm, zip(*pairs))
    wall = b['wall_s'] / a['wall_s']
    result = dict(control=a, candidate=b, wall_change_pct=100 * (wall - 1),
                  seconds_per_token_change_pct=100 * (wall * a['completion_tokens'] / b['completion_tokens'] - 1))
    if interval and len(pairs) >= 4:
        data = [(x['wall_s'], y['wall_s'], sum(r['completion_tokens'] for r in x['rows']),
                 sum(r['completion_tokens'] for r in y['rows'])) for x, y in pairs]
        rng = random.Random(29064)
        deltas = []
        for _ in range(2000):
            old, new, old_tokens, new_tokens = map(sum, zip(*rng.choices(data, k=len(data))))
            deltas.append(100 * (new * old_tokens / (old * new_tokens) - 1))
        deltas.sort()
        result['paired_burst_interval_95_pct'] = [deltas[49], deltas[1949]]
    return result


def compare(control, candidate):
    if _work(control) != _work(candidate):
        raise ValueError('requests, ordering, seeds, prompt counts or sampling differ')
    pairs = list(zip(control['waves'], candidate['waves'], strict=True))
    result = {'all': _effect(pairs, interval=True)}
    # Counters cover the whole burst, never individual lanes. A hash is
    # optional so pre-fingerprint receipts can still contribute to `all`.
    matched = [(a, b) for a, b in pairs if all(
        x.get('answer_sha256') and x['answer_sha256'] == y.get('answer_sha256')
        and x['truncated'] == y['truncated'] and x['completion_tokens'] == y['completion_tokens']
        for x, y in zip(a['rows'], b['rows'], strict=True))]
    if matched:
        result['same_output'] = _effect(matched)
        result['same_output']['bursts'] = [(a['kind'], a['clients']) for a, _ in matched]
    for key in ('kind', 'clients'):
        groups = defaultdict(list)
        for a, b in pairs:
            groups[str(a[key])].append((a, b))
        result['by_' + key] = {name: _effect(group) for name, group in sorted(groups.items())}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('control', type=Path)
    p.add_argument('candidate', type=Path)
    args = p.parse_args()
    try:
        data = compare(json.loads(args.control.read_bytes()), json.loads(args.candidate.read_bytes()))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        p.error(str(error))
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
