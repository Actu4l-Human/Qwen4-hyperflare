#!/usr/bin/env python3
"""Probe PDF input by sending generated documents with Helvetica 48 pt codes, one a page.

Start the recipe with VISION=1 PDF=1 before running this check.
Usage: tools/pdfcheck.py [--pages-limit N] [--off]     (API_URL / PORT / MODEL / API_KEY as in client.py;
       thinking off, greedy, 200 reply tokens). The document is written here, standard library only: page i
       (counting from 1) carries only `CODE {word}-{40+i}` in Helvetica at 48 pt, words AMBER, BIRCH, CEDAR, ...
Checks, each printed PASS or FAIL:
  1. codes:   a two-page PDF as a file part (file_data data URL) answers "List every CODE value in the
              document." with both codes, AMBER-41 and BIRCH-42.
  2. pages:   a PDF of --pages-limit + 1 pages gets HTTP 400 naming "at most N pages".
  3. urls:    a file part with a remote file_url gets HTTP 400 naming "URLs are not accepted".
With --off, the server runs without PDF input: only check 1 is sent and passes when it is refused with HTTP 400
naming "--vision-pdf".
Exit 0 all pass, 1 any fails, 2 could not run.
"""
import argparse
import base64
import re
import sys

sys.dont_write_bytecode = True           # no tools/__pycache__ from importing client
import client  # noqa: E402

WORDS = ('AMBER', 'BIRCH', 'CEDAR', 'DUNE', 'ELDER', 'FROST', 'GROVE', 'HOLLY', 'IRIS', 'JUNIPER',
         'KELP', 'LARK', 'MAPLE', 'NETTLE', 'OAK', 'PINE', 'QUILL', 'REED', 'SYCAMORE', 'THISTLE')
SIZE = 48                                 # the code's font size in points
MARGIN, BASELINE = 72, 650                # letter page (612 x 792 pt): text at the left margin, 72 pt under the top


def code(i: int) -> str:
    """The only text on page i (counting from 1): CODE {word}-{40+i}."""
    return f'CODE {WORDS[(i - 1) % len(WORDS)]}-{40 + i}'


def missing_codes(text: str, pages: int) -> list[str]:
    """Check the values, independent of the model's choice of reply format."""
    values = set(re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', text.lower()))
    expected = [code(i).split(' ', 1)[1] for i in range(1, pages + 1)]
    return [value for value in expected if value.lower() not in values]


def pdf(pages: int) -> bytes:
    """A valid PDF 1.4 document of `pages` independent pages, each holding only its code at 48 pt Helvetica.

    Objects in order: catalog, page tree, one Helvetica font, then a page and its content stream a pair. Every
    page has its own MediaBox, Resources and Contents. The xref table gives each object's byte offset.
    """
    return text_pdf([[code(i + 1)] for i in range(pages)], size=SIZE)


def text_pdf(page_lines, *, size):
    """Render the checks' fixed ASCII labels, one list of lines per page."""
    streams = []
    for lines in page_lines:
        if any(c in line for line in lines for c in '()\\\r\n'):
            raise ValueError('fixture labels cannot contain PDF delimiters or line breaks')
        text = ' 0 -56 Td '.join(f'({line}) Tj' for line in lines)
        streams.append(f'BT /F1 {size} Tf {MARGIN} {BASELINE} Td {text} ET'.encode('ascii'))
    return pdf_streams(streams)


def pdf_streams(streams):
    """Assemble the checks' ASCII labels or vector graphics, one content stream per page."""
    pages = len(streams)
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>',
               f'<< /Type /Pages /Kids [{" ".join(f"{4 + 2 * i} 0 R" for i in range(pages))}] /Count {pages} >>'.encode(),
               b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>']
    for i, stream in enumerate(streams):
        objects.append(f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] '
                       f'/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>'.encode())
        objects.append(b'<< /Length %d >>\nstream\n' % len(stream) + stream + b'\nendstream')
    out = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f'{n} 0 obj\n'.encode() + body + b'\nendobj\n'
    start = len(out)
    out += f'xref\n0 {len(objects) + 1}\n'.encode() + b'0000000000 65535 f \n'
    out += b''.join(b'%010d 00000 n \n' % offset for offset in offsets)
    out += (f'trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n').encode()
    return bytes(out)


def part(pages: int) -> dict:
    """The file content part of a `pages`-page document that `pdf(pages)` writes; reusable by mixed-media checks."""
    return {'type': 'file', 'file': {'filename': 't.pdf',
                                     'file_data': 'data:application/pdf;base64,'
                                                  + base64.b64encode(pdf(pages)).decode()}}


def _pdf_part_with_url(url: str) -> dict:
    return {'type': 'file', 'file': {'filename': 't.pdf', 'file_url': url}}


ASK = [{'type': 'text', 'text': 'List every CODE value in the document.'}]


def refused(reply_error: client.ApiError, status: int, *words: str) -> bool:
    """True when a refusal is HTTP `status` and its message names every one of `words`."""
    text = str(reply_error)
    return f'HTTP {status}' in text and all(word in text for word in words)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--pages-limit', type=int, default=16, help='the page limit the server enforces (default 16)')
    p.add_argument('--off', action='store_true', help='the server runs without PDF input: check 1 must be refused')
    a = p.parse_args()
    if a.pages_limit < 1:
        p.error('--pages-limit must be at least 1')
    client.model_id()
    results = []

    if a.off:
        try:
            client.chat([{'role': 'user', 'content': [part(2)] + ASK}], max_tokens=200, timeout=600)
        except client.ApiError as exc:
            ok = refused(exc, 400, '--vision-pdf')
            results.append((ok, f'off: a two-page PDF is refused: {exc}' if ok
                              else f'off: the refusal does not name --vision-pdf with HTTP 400: {exc}'))
        else:
            results.append((False, 'off: the server accepted a PDF without --vision-pdf'))
    else:
        try:
            reply = client.chat([{'role': 'user', 'content': [part(2)] + ASK}], max_tokens=200, timeout=600)
        except client.ApiError as exc:
            results.append((False, f'codes: a two-page PDF was refused: {exc}'))
        else:
            text = reply.content.strip()
            missing = missing_codes(text, 2)
            print(f'reply ({reply.prompt_tokens} prompt tokens): {text}')
            results.append((not missing, 'codes: the reply lists both codes' if not missing
                            else f'codes: the reply lacks {missing}'))

        try:
            client.chat([{'role': 'user', 'content': [part(a.pages_limit + 1)] + ASK}], max_tokens=200, timeout=600)
        except client.ApiError as exc:
            want = f'at most {a.pages_limit} pages'
            ok = refused(exc, 400, want)
            results.append((ok, f'pages: {a.pages_limit + 1} pages are refused: {exc}' if ok
                              else f'pages: the refusal is not HTTP 400 naming "{want}": {exc}'))
        else:
            results.append((False, f'pages: the server accepted a {a.pages_limit + 1}-page PDF'))

        try:
            client.chat([{'role': 'user', 'content': [_pdf_part_with_url('https://example.com/a.pdf')] + ASK}],
                        max_tokens=200, timeout=600)
        except client.ApiError as exc:
            ok = refused(exc, 400, 'URLs are not accepted')
            results.append((ok, f'urls: a remote file_url is refused: {exc}' if ok
                              else f'urls: the refusal is not HTTP 400 naming "URLs are not accepted": {exc}'))
        else:
            results.append((False, 'urls: the server accepted a remote file_url'))

    for ok, why in results:
        print(('PASS ' if ok else 'FAIL ') + why, flush=True)
    passed = sum(ok for ok, _ in results)
    print(f'pdfcheck: {passed}/{len(results)} passed', flush=True)
    return client.PASS if passed == len(results) else client.FAIL


if __name__ == "__main__":
    client.run(main)
