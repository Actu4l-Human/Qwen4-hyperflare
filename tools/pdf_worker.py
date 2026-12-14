"""Fixed stdin worker for document_input. Run only inside the isolated TensorFold image."""
import base64
import ctypes as c
import json
import math
import os
import re
import struct
import sys
import zlib

P, I, F, U = c.c_void_p, c.c_int, c.c_float, c.c_uint


def bindings():
    lib = c.CDLL('/opt/tensorfold/native/lib/libpdfium.so')
    for name, result, args in (
        ('FPDF_InitLibrary', None, []), ('FPDF_LoadMemDocument', P, [P, I, P]), ('FPDF_GetPageCount', I, [P]),
        ('FPDF_LoadPage', P, [P, I]), ('FPDF_ClosePage', None, [P]), ('FPDF_CloseDocument', None, [P]),
        ('FPDFPage_CountObjects', I, [P]), ('FPDFPage_GetObject', P, [P, I]), ('FPDFPageObj_GetType', I, [P]),
        ('FPDFPage_GetRotation', I, [P]), ('FPDFPage_GetAnnotCount', I, [P]), ('FPDFTextObj_GetTextRenderMode', I, [P]),
        ('FPDFPageObj_GetBounds', I, [P]*5), ('FPDFPageObj_GetFillColor', I, [P]*5), ('FPDFPageObj_GetMatrix', I, [P, P]),
        ('FPDFText_LoadPage', P, [P]), ('FPDFText_CountChars', I, [P]), ('FPDFText_GetText', I, [P, I, I, P]),
        ('FPDFText_ClosePage', None, [P]), ('FPDF_GetPageWidthF', F, [P]), ('FPDF_GetPageHeightF', F, [P]),
        ('FPDFBitmap_Create', P, [I]*3), ('FPDFBitmap_Destroy', None, [P]), ('FPDFBitmap_GetBuffer', P, [P]),
        ('FPDFBitmap_GetStride', I, [P]), ('FPDFBitmap_FillRect', I, [P, I, I, I, I, U]),
        ('FPDF_RenderPageBitmap', None, [P, P, I, I, I, I, I, I])):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
    lib.FPDF_InitLibrary()
    return lib


def simple_text(lib, page):
    """Conservative fast path: upright black text in reading order, one object per line, no graphics."""
    count = lib.FPDFPage_CountObjects(page)
    if not 0 < count <= 2048 or lib.FPDFPage_GetRotation(page) or lib.FPDFPage_GetAnnotCount(page):
        return None
    bottom = lib.FPDF_GetPageHeightF(page)
    right = lib.FPDF_GetPageWidthF(page)
    for i in range(count):
        obj = lib.FPDFPage_GetObject(page, i)
        if not obj or lib.FPDFPageObj_GetType(obj) != 1 or lib.FPDFTextObj_GetTextRenderMode(obj) != 0:
            return None
        matrix = (F * 6)()
        if not lib.FPDFPageObj_GetMatrix(obj, matrix) or matrix[0] <= 0 or matrix[3] <= 0 or matrix[1] or matrix[2]:
            return None
        box, ink = [F() for _ in range(4)], [U() for _ in range(4)]
        if not lib.FPDFPageObj_GetBounds(obj, *map(c.byref, box)) or not lib.FPDFPageObj_GetFillColor(obj, *map(c.byref, ink)):
            return None
        x, y, end, top = [v.value for v in box]
        if not (0 <= x < end <= right and 0 <= y < top <= bottom) or [v.value for v in ink] != [0, 0, 0, 255]:
            return None
        bottom = y
    tp = lib.FPDFText_LoadPage(page)
    if not tp:
        return None
    try:
        n = lib.FPDFText_CountChars(tp)
        if not 0 < n <= 65536:
            return None
        buffer = (c.c_ushort * (2*n + 1))()
        length = lib.FPDFText_GetText(tp, 0, n, buffer)
        if not 1 < length <= len(buffer):
            return None
        text = bytes(buffer)[:2*(length - 1)].decode('utf-16-le', 'replace').replace('\r\n', '\n').strip()
        if not text or re.search(r'\ufffd|[\x00-\x09\x0b-\x1f]| {3,}|\|', text):
            return None
        return text
    finally:
        lib.FPDFText_ClosePage(tp)


def render(lib, page, pages):
    width, height = lib.FPDF_GetPageWidthF(page), lib.FPDF_GetPageHeightF(page)
    if not (1 <= width <= 32768 and 1 <= height <= 32768):
        raise ValueError('page dimensions')
    scale = min(2.0, 2048 / max(width, height), math.sqrt(15_000_000 / pages / width / height))
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    bmp = lib.FPDFBitmap_Create(w, h, 0)
    if not bmp:
        raise ValueError('bitmap allocation')
    try:
        lib.FPDFBitmap_FillRect(bmp, 0, 0, w, h, 0xffffffff)
        lib.FPDF_RenderPageBitmap(bmp, page, 0, 0, w, h, 0, 1)
        stride, ptr = lib.FPDFBitmap_GetStride(bmp), lib.FPDFBitmap_GetBuffer(bmp)
        if not ptr or stride < w*4:
            raise ValueError('bitmap layout')
        # PDFium supplies BGRx. Convert one scanline at a time, preserving chart colours.
        raw = bytearray((3*w+1)*h)
        for i in range(h):
            line = c.string_at(ptr + i*stride, 4*w)
            start = (3*w+1)*i + 1
            for j in range(3):
                raw[start+j:start+3*w:3] = line[2-j::4]
    finally:
        lib.FPDFBitmap_Destroy(bmp)

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data))
    header = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(raw, 3)) + chunk(b'IEND', b'')
    return base64.b64encode(png).decode('ascii')


def main():
    os.environ.clear()
    selection, mode = json.loads(sys.stdin.buffer.readline(512))
    pdf = sys.stdin.buffer.read((32 << 20) + 1)
    if not pdf.startswith(b'%PDF-') or len(pdf) > 32 << 20:
        raise ValueError('invalid PDF input')
    lib = bindings()
    doc = lib.FPDF_LoadMemDocument(pdf, len(pdf), None)
    if not doc:
        raise ValueError('PDF could not be opened')
    try:
        count = lib.FPDF_GetPageCount(doc)
        if not 1 <= count <= 16:
            raise ValueError('page count')
        output = []
        for number in selection or range(1, count + 1):
            if not 1 <= number <= count:
                raise ValueError('page selection')
            page = lib.FPDF_LoadPage(doc, number - 1)
            if not page:
                raise ValueError('could not load page')
            try:
                text = simple_text(lib, page) if mode != 'visual' else None
                if text:
                    output.append([number, 'text', text])
                elif mode == 'text':
                    raise ValueError('not simple text')
                else:
                    output.append([number, 'png', render(lib, page, count)])
            finally:
                lib.FPDF_ClosePage(page)
        json.dump({'count': count, 'pages': output}, sys.stdout)
    finally:
        lib.FPDF_CloseDocument(doc)


if __name__ == '__main__':
    main()
