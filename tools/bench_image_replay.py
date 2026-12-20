#!/usr/bin/env python3
"""Measure attachment replay and two-segment encoding on an idle native loopback Flare server.

Use the same seed and repetitions on a fresh default server (--mode baseline), a signed
multi-vision core with >=4 entries and FLARE_VISION_PACK_PAIRS=0 (--mode cache), and
that same core with pairing enabled (--mode packed). The barrier proves simultaneous
client dispatch, not GPU overlap. Process-wide counters require an exclusive server.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import secrets
import statistics
import struct
import threading
import time
from urllib.parse import urlsplit
import zlib

import bench_media
import bench_prefill as bp
import client
from receipts import write_receipt
import visioncheck


# Expected (scoped hits, scoped misses, total attachments). Unscoped inputs
# still run an encoder, but can neither consume nor publish cache entries.
WORK = {
    'cold': (0, 2, 2), 'shifted': (2, 0, 2), 'reversed': (2, 0, 2),
    'mixed': (1, 1, 2), 'mixed_first': (1, 1, 2), 'repeated': (1, 1, 2),
    'duplicate': (1, 1, 2), 'isolated': (0, 2, 2), 'parallel_isolated': (0, 2, 2),
    'unscoped': (0, 0, 2), 'unscoped_again': (0, 0, 2),
}
PAIRABLE = {'cold', 'isolated', 'unscoped', 'unscoped_again'}


def confirmed(mode, role, counters):
    hits, misses, attachments = WORK[role]
    if mode == 'baseline':
        # Stock upstream builds have no embedding counters at all.
        return (all(counters.get(key) in (None, 0) for key in ('hits', 'misses', 'pairs'))
                and counters.get('encodes') in (None, attachments))
    pairs = int(mode == 'packed' and role in PAIRABLE)
    expected = dict(hits=hits, misses=misses, encodes=attachments - hits - pairs, pairs=pairs)
    return all(type(counters.get(key)) is int and counters[key] == count for key, count in expected.items())


def correct(answer, want):
    return tuple(re.findall(r'\w+', answer.casefold())) == want


def p95(values):
    values = sorted(values)
    return values[math.ceil(.95 * len(values)) - 1]


def panel(color, width, height):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    pixels = (b'\0' + bytes(color) * width) * height
    return visioncheck.image_part(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
                                  + chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b''))


def cases(seed):
    # Different patch counts exercise segment boundaries and feature offsets.
    parts = {'red': panel((255, 0, 0), 320, 320), 'blue': panel((0, 0, 255), 512, 288),
             'green': panel((0, 200, 0), 352, 288), 'yellow': panel((255, 255, 0), 288, 384)}
    scope, shared = secrets.token_hex(16), secrets.token_hex(16)

    def probe(index, colors, salt=scope, shift=0):
        content = [dict(type='text', text=f'{seed}-{index}. ' + 'Look carefully. ' * shift)]
        for position, color in enumerate(colors, 1):
            content.extend((dict(type='text', text=f'Panel {position}: '), parts[color]))
        content.append(dict(type='text', text=f'Name the solid color of each panel in order. '
                            f'Reply with exactly {len(colors)} color names and no other words. Include repeats.'))
        return [dict(role='user', content=content)], colors, salt

    pair = ('red', 'blue')
    yield 'cold', [probe(1, pair)]
    yield 'shifted', [probe(2, pair, shift=9)]
    yield 'reversed', [probe(3, pair[::-1], shift=2)]
    yield 'mixed', [probe(4, ('blue', 'green'))]
    yield 'mixed_first', [probe(5, ('yellow', 'green'))]
    yield 'isolated', [probe(1, pair, secrets.token_hex(16))]
    yield 'unscoped', [probe(6, pair, None)]
    yield 'unscoped_again', [probe(7, pair, None)]
    yield 'repeated', [probe(8, ('yellow', 'yellow'), secrets.token_hex(16))]
    yield 'duplicate', [probe(9, ('blue',), shared), probe(10, ('blue',), shared, shift=3)]
    yield 'parallel_isolated', [probe(11, ('red',), secrets.token_hex(16)),
                                probe(12, ('red',), secrets.token_hex(16), shift=3)]


def snapshot(after=False):
    idle = bp.require_idle(previous_burst=after)
    data = {key: idle.get('vision_embedding_cache_' + key) for key in ('hits', 'misses', 'evictions')}
    metrics = bp.server_call(client.response_bytes, '/metrics?format=prometheus', timeout=5)
    for name, value in re.findall(rb'^flare_vision_encoder_(launches|pairs)_total ([0-9]{1,20})$', metrics, re.M):
        data['encodes' if name == b'launches' else 'pairs'] = int(value)
    return data


def wave(pool, role, probes, seed, mode):
    before = snapshot()
    barrier = threading.Barrier(len(probes), timeout=10)

    def send(item):
        index, (messages, want, salt) = item
        opts = {} if salt is None else {'cache_salt': salt}
        barrier.wait()
        start = time.perf_counter()
        reply = bp.server_call(client.chat, messages, stream=True, timeout=180, max_tokens=32,
                               seed=seed + index, temperature=.7, top_p=.95, top_k=20, **opts)
        end = time.perf_counter()
        row = bench_media.measurements(reply, 0, len(want))
        row.update(request_sha256=bp.digest(messages), seed=seed + index,
                   correct=reply.finish_reason == 'stop' and not reply.tool_calls and correct(reply.content, want))
        return start, end, row

    batch = list(pool.map(send, enumerate(probes)))
    after = snapshot(True)
    counts = {k: after[k] - value if type(value) is int and type(after.get(k)) is int and 0 <= value <= after[k]
              else None for k, value in before.items()}
    starts, ends, rows = zip(*batch)
    overlap = min(ends) - max(starts)
    proven = (confirmed(mode, role, counts) and overlap > 0
              and all(row['cached_tokens'] + row['image_tokens'] <= row['prompt_tokens'] for row in rows)
              and (role not in ('isolated', 'parallel_isolated') or not any(row['cached_tokens'] for row in rows)))
    return dict(role=role, counters=counts, requests=rows, wall_s=max(ends) - min(starts),
                overlap_s=overlap if len(rows) > 1 else None, confirmed=proven)


def summarize(waves):
    result = {}
    for role in WORK:
        group = [w for w in waves if w['role'] == role]
        rows = [row for w in group for row in w['requests']]
        if not rows:
            continue
        stats = dict(requests=len(rows), correct=sum(row['correct'] for row in rows),
                     confirmed_waves=sum(w['confirmed'] for w in group),
                     p95_wall_s=p95(w['wall_s'] for w in group))
        for key in ('ttft_s', 'prefill_s', 'elapsed_s'):
            values = [row[key] for row in rows]
            stats['median_' + key], stats['p95_' + key] = statistics.median(values), p95(values)
        result[role] = stats
    return result


def main():
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('baseline', 'cache', 'packed'), default='packed')
    parser.add_argument('--seed', type=int, default=48921)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error('use a dedicated loopback service')
    if not 1 <= args.reps <= 64 or not 0 <= args.seed <= 2**31 - 2048:
        parser.error('use 1–64 repetitions and a nonnegative 31-bit seed with room for offsets')
    if args.receipt.exists() or args.receipt.is_symlink():
        parser.error('choose a new receipt')
    model, lanes = bp.preflight(2)
    waves = []
    receipt = dict(schema='bench-image-replay-v1', model=client._one_line(model), lanes=lanes, mode=args.mode,
                   seed=args.seed, reps=args.reps, waves=waves, complete=False)
    write_receipt(args.receipt, receipt)
    with ThreadPoolExecutor(2) as pool:
        for rep in range(args.reps):
            seed = args.seed + 32 * rep
            for i, (role, probes) in enumerate(cases(seed)):
                result = wave(pool, role, probes, seed + i * 2, args.mode)
                waves.append(dict(rep=rep, **result))
                print(role, result['counters'], 'confirmed:', result['confirmed'], flush=True)
                write_receipt(args.receipt, receipt)
    passed = all(w['confirmed'] and all(row['correct'] for row in w['requests']) for w in waves)
    receipt.update(complete=True, passed=passed, summary=summarize(waves))
    write_receipt(args.receipt, receipt)
    print(json.dumps(receipt['summary']))
    return client.PASS if passed else client.FAIL


if __name__ == '__main__':
    client.run(main)
