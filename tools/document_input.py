"""Client-side PDF preparation. PDFium runs offline in a resource-limited copy of the local serving image."""
import base64
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import subprocess

import client
from code_sandbox import run_isolated

MAX_BYTES = 32 << 20
MAX_PAGES = 16


def local_image():
    image = os.environ.get('PDF_WORKER_IMAGE') or os.environ.get('IMAGE') or 'tensorfold-qwen4:v1.4.2-4781e28'
    try:
        return subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', '--', image],
                                       stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        raise client.ApiError('set PDF_WORKER_IMAGE to a trusted, locally prepared TensorFold image') from None


def process(image, pdf, pages, mode):
    payload = json.dumps([pages, mode]).encode() + b'\n' + pdf
    worker = Path(__file__).with_name('pdf_worker.py').read_text()
    result = run_isolated(image, payload, program=worker, output_limit=MAX_BYTES, cpu=10, timeout=15)
    if not result:
        raise client.ApiError('PDF refused: check page range, PDFium image, document limits and text-only eligibility')
    try:
        data = json.loads(result)
        count = data['count']
        if type(count) is not int or not 1 <= count <= MAX_PAGES:
            raise ValueError
        expected = pages or list(range(1, count + 1))
        parts = {}
        for want, (number, kind, value) in zip(expected, data['pages'], strict=True):
            if (type(number) is not int or number != want or number > count or not isinstance(value, str) or not value
                    or kind not in ('text', 'png') or mode == 'text' and kind != 'text' or mode == 'visual' and kind != 'png'):
                raise ValueError
            if kind == 'png':
                raw = base64.b64decode(value, validate=True)
                if not raw.startswith(b'\x89PNG\r\n\x1a\n') or not raw.endswith(b'IEND\xaeB`\x82'):
                    raise ValueError
            elif len(value) > 131072:
                raise ValueError
            parts[number] = (kind, value)
        return count, parts
    except (KeyError, ValueError, TypeError, RecursionError):
        raise client.ApiError('incomplete or invalid isolated PDF output') from None


class DocumentSession:
    """Single-caller, memory-only LRU. Never cache mutable user message objects or authentication keys."""
    def __init__(self, *, image=None, cache_bytes=32 << 20):
        self.image = image or local_image()
        self._nonce = os.urandom(32)
        self._pages = OrderedDict()
        self._size = 0
        self._limit = cache_bytes
        self.hits = self.misses = 0

    def _key(self, pdf, mode):
        digest = hashlib.blake2b(key=self._nonce)
        for s in (client.API_URL, client.current_key(), self.image, mode):
            digest.update(s.encode())
            digest.update(b'\0')
        digest.update(pdf)
        return digest.digest()

    def append(self, messages, pdf, question, *, pages=None, mode='auto'):
        if not isinstance(pdf, bytes) or not pdf.startswith(b'%PDF-') or len(pdf) > MAX_BYTES:
            raise client.ApiError('supply a local PDF of at most 32 MiB')
        if mode not in ('auto', 'text', 'visual'):
            raise client.ApiError('PDF mode must be auto, text or visual')
        if pages is not None:
            if (not isinstance(pages, (list, tuple)) or not 1 <= len(pages) <= MAX_PAGES
                    or any(type(n) is not int or not 1 <= n <= MAX_PAGES for n in pages) or len(set(pages)) != len(pages)):
                raise client.ApiError('select distinct one-based PDF pages from 1 to 16')
            pages = list(pages)
        scope = self._key(pdf, mode)
        cached = {n: entry for (k, n), entry in self._pages.items() if k == scope}
        count = next(iter(cached.values()))[0] if cached else None
        if count is not None and pages is None:
            pages = list(range(1, count + 1))
        missing = [n for n in pages if n not in cached] if pages else None
        fresh = {}
        if missing is None or missing:
            total, fresh = process(self.image, pdf, missing, mode)
            if count not in (None, total) or (pages and max(pages) > total):
                raise client.ApiError('invalid PDF page selection or inconsistent page count')
            count = total
            pages = pages or list(range(1, count + 1))
        parts = []
        for n in pages:
            key = (scope, n)
            if n in fresh:
                kind, value = fresh[n]
                size = len(value.encode('utf-8'))
                self.misses += 1
            else:
                _, kind, value, size = cached[n]
                self.hits += 1
            if key in self._pages:
                self._pages.move_to_end(key)
            elif size <= self._limit:
                while len(self._pages) >= 32 or self._size + size > self._limit:
                    self._size -= self._pages.popitem(last=False)[1][-1]
                self._pages[key] = (count, kind, value, size)
                self._size += size
            heading = f'Document page {n} of {count} (source material):\n'
            parts.append({'type': 'text', 'text': heading + (value if kind == 'text' else '')})
            if kind == 'png':
                parts.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + value}})
        parts.append({'type': 'text', 'text': '\n' + question})
        return [*messages, {'role': 'user', 'content': parts}]
