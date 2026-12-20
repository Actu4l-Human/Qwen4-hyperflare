#!/usr/bin/env python3
"""Send a local clip to a temporal-patched Qwen vision server on loopback."""
import base64
import struct
import sys
from urllib.parse import urlsplit

import client
import media_input


def _sample_times(items):
    if not isinstance(items, list) or not 2 <= len(items) <= 16 or len(items) % 2:
        raise client.ApiError('temporal input needs 1–8 complete frame pairs')
    times = []
    for item in items:
        ms = item.get('ms') if isinstance(item, dict) else None
        if type(ms) is not int or not 0 <= ms <= 120_000 or times and ms <= times[-1]:
            raise client.ApiError('invalid video timestamps')
        if item.get('mime') != 'image/jpeg':
            raise client.ApiError('expected JPEG frames')
        times.append(ms)
    return times


def paired_parts(items):
    """Pack ordered worker samples as pairs; the server renders the midpoint tokens."""
    times = _sample_times(items)
    parts = []
    for i in range(0, len(items), 2):
        first, second = (media_input._image_bytes(items[j]) for j in (i, i + 1))
        if 12 + len(first) + len(second) > 2 << 20:
            raise client.ApiError('temporal pair exceeds 2 MiB')
        header = struct.pack('>III', times[i], times[i + 1], len(first))
        encoded = base64.b64encode(b''.join((header, first, second))).decode('ascii')
        parts.append({'type': 'image_url', 'image_url': {'url': 'data:image/x-qwen-pair;base64,' + encoded}})
    return parts


def prepare_video(data, mode='temporal', frames=8, sampling='uniform'):
    """Run only the repository sandboxed decoder, in both comparison arms."""
    if type(frames) is not int or frames not in range(2, 17, 2) or sampling != 'uniform':
        raise client.ApiError('select an even number of uniform samples from 2 to 16')
    if mode not in ('stills', 'temporal'):
        raise client.ApiError('unknown video mode')
    result = media_input.run_worker('video', data, frames=frames, detail='auto', sampling=sampling)
    items = result.get('frames')
    if not isinstance(items, list) or len(items) > frames:
        raise client.ApiError('invalid sample count')
    # For a short odd-length source resample with an even budget. Keep both
    # endpoints, never invent a second frame or pad a dropped event with itself.
    if len(items) >= 3 and len(items) % 2:
        return prepare_video(data, mode, len(items) - 1, sampling)
    times = _sample_times(items)
    duration = result.get('duration_ms')
    if duration is not None and (type(duration) is not int or not 0 <= duration <= 120_000):
        raise client.ApiError('invalid video duration')
    metadata = dict(sample_ms=times, duration_ms=duration,
                    pair_midpoints_s=[(a + b) / 2000 for a, b in zip(times[::2], times[1::2])])
    intro = f'Video duration: {duration/1000:.3f} seconds. ' if duration else ''
    if mode == 'temporal':
        parts = [{'type': 'text', 'text': intro}] if intro else []
        parts.extend(paired_parts(items))
    else:
        parts = []
        for i, (item, ms) in enumerate(zip(items, times), 1):
            label = f'Video sample {i}/{len(items)} at {ms/1000:.3f} seconds:\n'
            parts.append({'type': 'text', 'text': (intro if i == 1 else '') + label})
            parts.append(media_input._image(item))
    return parts, metadata


def main():
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--frames', type=int, default=8, choices=range(2, 17, 2))
    parser.add_argument('question')
    args = parser.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error('use a loopback temporal Flare endpoint')
    data = media_input.read_local(args.video, media_input.LIMITS['video'])
    parts, metadata = prepare_video(data, frames=args.frames)
    print('Sample timestamps (ms):', *metadata['sample_ms'], file=sys.stderr)
    parts.append({'type': 'text', 'text': '\n' + args.question})
    reply = client.chat([{'role': 'user', 'content': parts}], max_tokens=512, temperature=.7, top_p=.95, top_k=20)
    print(reply.content)
    return client.PASS if reply.finish_reason == 'stop' and not reply.tool_calls else client.FAIL


if __name__ == '__main__':
    client.run(main)
