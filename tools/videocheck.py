#!/usr/bin/env python3
"""Probe video input with a four-second clip: a red circle, then a blue square.

Start the recipe with VISION=1 VIDEO=1 before running this check, or with VIDEO=0 for --off.
Usage: tools/videocheck.py [--clip PATH] [--off]      (API_URL / PORT / MODEL as in client.py)
The default clip is 8 PNG frames at 2 frames a second (4 red circle, then 4 blue square) that gst-launch-1.0
encodes as VP8 WebM; without it the result is UNCHECKED unless --clip names a clip (WebM, MP4, MOV or MKV).
Checks, each printed PASS or FAIL:
  1. models:  /v1/models lists video in input_types (--off: lists none).
  2. tokens:  /tokenize of the clip holds "<x.y seconds>" and two or more <|video_pad|> groups
              (--off: the inline clip is refused with HTTP 400).
  3. order:   a greedy reply names the red circle before the blue square.
  4. remote:  an https video_url is refused with HTTP 400 naming --vision-urls.
Exit 0 all pass, 1 any fails, 2 could not run, 3 unchecked.
"""
import argparse
import atexit
import base64
import os
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True           # no tools/__pycache__ from importing client and visioncheck
import client  # noqa: E402
import visioncheck  # noqa: E402

VIDEO_PAD = 248057                       # <|video_pad|>: one a row of a video group
FRAMES, FPS = 8, 2                       # the default clip: 4 seconds, half red circle, half blue square
MIME = {'.webm': 'video/webm', '.mp4': 'video/mp4', '.mov': 'video/quicktime', '.mkv': 'video/x-matroska'}
QUESTION = 'Which shape appears first and which appears later? Name colour and shape.'
REMOTE = 'https://example.com/a.webm'


class NoClip(RuntimeError):
    """The default clip could not be made; --clip PATH names one instead."""


_clip = None                             # the default clip's bytes, encoded once a run


def default_clip() -> bytes:
    """The default clip: 8 PNG frames (red circle, then blue square) at 2 fps, as VP8 WebM."""
    global _clip
    if _clip is None:
        gst = shutil.which('gst-launch-1.0')
        if not gst:
            raise NoClip('gst-launch-1.0 is not installed, so the default clip cannot be encoded; '
                         'name a clip with --clip PATH')
        work = tempfile.mkdtemp(prefix='videocheck-')
        atexit.register(shutil.rmtree, work, ignore_errors=True)
        shapes = (visioncheck.png(shape='circle'), visioncheck.png(shape='square'))
        for i in range(FRAMES):
            with open(os.path.join(work, f'f{i:03d}.png'), 'wb') as f:
                f.write(shapes[i >= FRAMES // 2])
        target = os.path.join(work, 'clip.webm')
        try:
            done = subprocess.run([gst, '-q', 'multifilesrc', f'location={os.path.join(work, "f%03d.png")}',
                                  'index=0', f'caps=image/png,framerate={FPS}/1', '!', 'pngdec', '!',
                                  'videoconvert', '!', 'vp8enc', 'deadline=1', '!', 'webmmux', '!',
                                  'filesink', f'location={target}'], capture_output=True, text=True, timeout=300)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise NoClip(f'gst-launch-1.0 could not encode the default clip ({exc}); name a clip with --clip PATH') from None
        lines = done.stderr.strip().splitlines()
        if done.returncode != 0 or not os.path.getsize(target):
            raise NoClip(f'gst-launch-1.0 could not encode the default clip: {lines[-1] if lines else done.returncode}; '
                         'name a clip with --clip PATH')
        with open(target, 'rb') as f:
            _clip = f.read()
    return _clip


def part(path=None) -> dict:
    """A video_url content part holding the file at `path` (MIME from its suffix), else the default clip."""
    if path is None:
        mime, data = 'video/webm', default_clip()
    else:
        try:
            with open(path, 'rb') as f:
                data = f.read()
        except OSError as exc:
            raise client.ApiError(f'cannot read the clip {path}: {exc.strerror or exc}') from None
        if not data:
            raise client.ApiError(f'the clip {path} is empty')
        mime = MIME.get(os.path.splitext(path)[1].lower(), 'application/octet-stream')
    return {'type': 'video_url', 'video_url': {'url': f'data:{mime};base64,' + base64.b64encode(data).decode()}}


def conversation(video: dict) -> list:
    return [{'role': 'user', 'content': [video, {'type': 'text', 'text': QUESTION}]}]


def groups_of(tokens: list) -> int:
    """The disjoint runs of <|video_pad|> in a prompt's ids: one a frame group."""
    return sum(1 for i, t in enumerate(tokens) if t == VIDEO_PAD and (i == 0 or tokens[i - 1] != VIDEO_PAD))


def refused(call, *words):
    """(ok, why): `call` answered HTTP 400 whose text names every one of `words`; any other HTTP status is not a
    verdict and is raised (client.run exits 2)."""
    head = ' answered HTTP 400: '
    try:
        r = call()
    except client.ApiError as exc:
        if head not in str(exc):
            raise
        message = str(exc).split(head, 1)[1]
        missing = [w for w in words if w.lower() not in message.lower()]
        return not missing, f'HTTP 400 that does not name {missing}: {message}' if missing else f'HTTP 400: {message}'
    return False, f'the server accepted it: {r.content.strip()[:200]!r}'


def check_models(video: bool):
    """(ok, why): the models /v1/models lists have video among their input types exactly when `video`."""
    types = [m.get('input_types') for m in client.get_json('/v1/models')['data']]
    if not types or not all(isinstance(t, list) for t in types):
        raise client.ApiError(f'/v1/models lists no input_types: {types!r}')
    if all(('video' in t) == video for t in types):
        return True, f'input_types {types} ' + ('list video' if video else 'list no video')
    return False, f'input_types {types} on a server that should ' + ('list video' if video else 'list no video')


def check_tokens(messages: list):
    """(ok, why): the prompt holds "<x.y seconds>" and two or more frame groups of <|video_pad|> rows."""
    out = client.post_json('/tokenize', {'model': client.model_id(), 'messages': messages,
                                         'return_token_strs': True}, timeout=600)
    tokens, strs = out.get('tokens') or [], out.get('token_strs') or []
    groups, timed = groups_of(tokens), 'seconds>' in ''.join(strs)
    seen = f'{out.get("count")} prompt tokens: {groups} video groups ({tokens.count(VIDEO_PAD)} <|video_pad|> rows)'
    if groups >= 2 and timed:
        return True, seen + ', with their "<x.y seconds>" times'
    return False, seen + ' and ' + ('a' if timed else 'no') + ' "seconds>" time; 2 or more groups and a time wanted'


def check_order(reply: client.Reply):
    """(ok, why): the reply names the red circle before the blue square."""
    low = reply.content.lower()
    at = {w: low.find(w) for w in ('red', 'circle', 'blue', 'square')}
    if all(n >= 0 for n in at.values()) and max(at['red'], at['circle']) < min(at['blue'], at['square']):
        return True, 'red circle before blue square'
    missing = [w for w, n in at.items() if n < 0]
    return False, ('the reply names no ' + ', '.join(missing) if missing else
                   'the reply does not name the red circle before the blue square') + f': {reply.content.strip()[:160]!r}'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--clip', help='a clip to send instead of the generated one (WebM, MP4, MOV or MKV)')
    parser.add_argument('--off', action='store_true', help='check a server started with VIDEO=0 instead')
    args = parser.parse_args()
    try:
        clip = part(args.clip)
    except NoClip as exc:
        print(f'videocheck: UNCHECKED: {exc}', flush=True)
        return client.UNCHECKED
    results = []

    def report(name: str, outcome: tuple):
        ok, why = outcome
        results.append(ok)
        print(('PASS ' if ok else 'FAIL ') + f'{name}: {why}', flush=True)

    report('models', check_models(not args.off))
    if args.off:
        report('inline', refused(lambda: client.chat(conversation(clip), max_tokens=200, timeout=600), 'video'))
    else:
        try:
            report('tokens', check_tokens(conversation(clip)))
            reply = client.chat(conversation(clip), max_tokens=200, timeout=600)
        except client.ApiError as exc:
            # a refused clip is a failed check on a VIDEO=1 server; any other error (500, unreachable) is not a run
            if ' answered HTTP 400: ' not in str(exc):
                raise
            report('tokens' if str(exc).startswith('/tokenize ') else 'order', (False, str(exc)))
            reply = None
        if reply is not None:
            print(f'reply ({reply.prompt_tokens} prompt tokens): {reply.content.strip()}', flush=True)
            report('order', check_order(reply))
        remote = {'type': 'video_url', 'video_url': {'url': REMOTE}}
        report('remote', refused(lambda: client.chat(conversation(remote), max_tokens=16, timeout=120), '--vision-urls'))
    passed = sum(results)
    print(f'videocheck: {passed}/{len(results)} passed', flush=True)
    return client.PASS if passed == len(results) else client.FAIL


if __name__ == "__main__":
    client.run(main)
