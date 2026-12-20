#!/usr/bin/env python3
"""Compare uniform JPEG stills and Qwen temporal pairs on dedicated loopback servers.

Run --mode stills on the default build and --mode temporal on the matching
patched build, using the same seed, frame count and repetitions. Receipts
contain no replies or frame bytes. An incorrect answer records a completed
measurement but fails the quality check.
"""
from dataclasses import replace
import hashlib
from pathlib import Path
import time
from urllib.parse import urlsplit

import bench_media
import client
from media_cases import Case, cases
from receipts import write_receipt
from temporal_input import prepare_video


SAMPLER = dict(temperature=.7, top_p=.95, top_k=20, max_tokens=96, thinking=False)


def panel(seed):
    # One text control, the existing image controls and every generated video.
    yield Case('text-arithmetic', 'text', b'', '', 'What is 17 plus 25? Reply only with the number.', ('42',))
    for case in cases(seed, ('image', 'video')):
        yield case
        if case.name == 'video-holds':
            # The square replaces the circle at frame 12 of 24, at 8 fps.
            yield replace(case, name='video-time', question=(
                'At approximately what time does the circle change into the square? '
                'Choose the nearest time in seconds from 0.5, 1.5, 2.5. Reply only with the number.'),
                expected=('1.5',))


def run_case(case, mode, frames, seed, trial):
    start = time.perf_counter()
    sample = {}
    if case.kind == 'video':
        parts, sample = prepare_video(case.data, mode, frames)
    elif case.kind == 'image':
        parts = bench_media.prepare(case, 'auto', frames)
    else:
        parts = []
    content = [{'type': 'text', 'text': f'Sample {trial:08d}.\n'}, *parts,
               {'type': 'text', 'text': '\n' + case.question}]
    elapsed = time.perf_counter() - start
    reply = client.chat([{'role': 'user', 'content': content}], stream=True, timeout=180, seed=seed, **SAMPLER)
    slots = sum(p['type'] == 'image_url' for p in parts)
    row = bench_media.measurements(reply, elapsed, slots)
    row.update(case=case.name, kind=case.kind, mode=mode, seed=seed, finish=reply.finish_reason,
               input_sha256=hashlib.sha256(case.data).hexdigest(),
               correct=reply.finish_reason == 'stop' and not reply.tool_calls and case.correct(reply.content),
               **sample)
    return row


def main():
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=('stills', 'temporal'))
    parser.add_argument('--frames', type=int, default=8, choices=range(2, 17, 2))
    parser.add_argument('--reps', type=int, default=1)
    parser.add_argument('--seed', type=int, default=6131)
    parser.add_argument('--receipt', required=True, type=Path)
    args = parser.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error('use a dedicated loopback Flare endpoint')
    if not 1 <= args.reps <= 100 or not 0 <= args.seed < 2**31:
        parser.error('choose 1–100 repetitions and a nonnegative 31-bit seed')
    if args.receipt.exists() or args.receipt.is_symlink():
        parser.error('choose a new receipt path')
    rows = []
    receipt = dict(schema='hyperflare-temporal-v1', model=client.model_id(), mode=args.mode,
                   frames=args.frames, sampling='uniform', detail='auto', sampler=SAMPLER,
                   seed=args.seed, reps=args.reps, rows=rows, complete=False)
    write_receipt(args.receipt, receipt)
    for rep in range(args.reps):
        seed = args.seed + rep
        for case in panel(seed):
            row = run_case(case, args.mode, args.frames, seed, len(rows))
            rows.append(row)
            write_receipt(args.receipt, receipt)
            print(f"{case.name}: correct={row['correct']} {row['ttft_s']:.3f}s to first token, "
                  f"{row['image_tokens']} visual tokens", flush=True)
    receipt.update(complete=True, summary=list(bench_media.summarize(rows)))
    write_receipt(args.receipt, receipt)
    return client.PASS if all(r['correct'] for r in rows) else client.FAIL


if __name__ == '__main__':
    client.run(main)
