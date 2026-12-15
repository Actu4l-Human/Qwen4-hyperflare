import base64
import contextlib
import copy
import ctypes.util
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import client
import media_input as media
import pdfcheck
import visioncheck


HERE = Path(__file__).parent
FILTER = sys.platform.startswith('linux') and ctypes.util.find_library('seccomp')
HAS_IMAGES = FILTER and importlib.util.find_spec('PIL')


class InputChecks(unittest.TestCase):
    def test_text_only_and_tool_history_do_not_require_media_packages(self):
        body = {'messages': [{'role': 'assistant', 'content': None, 'tool_calls': []},
                             {'role': 'tool', 'content': 'answer'}, {'role': 'user', 'content': 'ok'}],
                'stream': True, 'seed': 123}
        self.assertEqual(media.adapt_chat(body), body)

    def test_rejects_paths_urls_and_malformed_inline_attachments(self):
        for part in [
            {'type': 'image_url', 'image_url': {'url': 'file:///etc/passwd'}},
            {'type': 'video_url', 'video_url': {'url': 'https://example.invalid/clip.mp4'}},
            {'type': 'file', 'file': {'file_url': 'file:///tmp/private.pdf'}},
            {'type': 'text', 'text': 'question', 'url': 'https://example.invalid'},
            {'type': 'input_file', 'file_data': 'file:///tmp/private.pdf'},
            {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,AA==', 'unexpected': 1}},
            {'type': 'file', 'file': {'file_data': 'data:application/pdf;base64,AA==', 'pages': '1,2'}},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,@@'}},
            {'type': 'image_url', 'image_url': {'url': 'data:text/plain;base64,YQ=='}},
            {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,YQ==', 'frames': True}},
            {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,YQ==', 'frames': 17}},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,YQ==', 'detail': ['low']}},
        ]:
            with self.subTest(part=part['type']), self.assertRaises(client.ApiError) as cm:
                media.adapt_chat({'messages': [{'role': 'user', 'content': [part]}]})
            self.assertNotIn('private.pdf', str(cm.exception))
            self.assertNotIn('base64,', str(cm.exception))

    def test_cache_keys_include_scope_bytes_and_options_and_do_not_share_mutations(self):
        def request(scope, detail, source):
            url = 'data:image/png;base64,' + base64.b64encode(source).decode()
            content = [{'type': 'image_url', 'image_url': {'url': url, 'detail': detail}}]
            body = {'messages': [{'role': 'user', 'content': content}]}
            out = media.adapt_chat(body, cache=cache, scope=scope)
            return out['messages'][0]['content'][0]['image_url']

        def convert(raw, *, mime, detail):
            return {'type': 'image_url', 'image_url': {'url': f'prepared-{detail}-{raw.hex()}'}}

        cache = media.MediaCache(1 << 20)
        with patch.object(media, 'image_part', side_effect=convert) as prepare:
            request('first', 'low', b'a')['url'] = 'modified'
            self.assertEqual(request('first', 'low', b'a')['url'], 'prepared-low-61')
            self.assertEqual(request('second', 'low', b'a')['url'], 'prepared-low-61')
            self.assertEqual(request('first', 'high', b'a')['url'], 'prepared-high-61')
            self.assertEqual(request('first', 'low', b'b')['url'], 'prepared-low-62')
            self.assertEqual(prepare.call_count, 4)
            cache = media.MediaCache(1)
            request('first', 'low', b'a')
            request('first', 'low', b'a')
            self.assertEqual(prepare.call_count, 6)

    def test_cli_rejects_remote_upload_before_opening_file(self):
        with patch.object(client, 'API_URL', 'https://example.invalid'), patch.object(
                sys, 'argv', ['client.py', '--image', '/does/not/exist', 'explain']):
            with self.assertRaisesRegex(client.ApiError, 'loopback'):
                client._cli()

    def test_cli_invalid_media_combinations(self):
        for args in (['--video', 'a', '--pdf', 'b'], ['--frames', '2'], ['--pages', '1'],
                     ['--image', 'a', '--sampling', 'scene'], ['--pdf', 'a', '--detail', 'high']):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), patch.object(
                    sys, 'argv', ['client.py', *args, 'why?']), self.assertRaises(SystemExit) as cm:
                client._cli()
            self.assertEqual(cm.exception.code, client.CANNOT_RUN)

    def test_local_reads_are_bounded_and_do_not_open_a_fifo_for_input(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'x'
            p.write_bytes(b'a' * 17)
            with self.assertRaises(client.ApiError):
                media.read_local(p, 16)
            fifo = Path(folder) / 'fifo'
            os.mkfifo(fifo)
            with self.assertRaises(client.ApiError):
                media.read_local(fifo, 100)

    @unittest.skipUnless(FILTER, 'requires Linux libseccomp')
    def test_filter_denies_local_file_access_and_socket_creation(self):
        program = '''import errno, os, socket, sys
sys.path.insert(0,sys.argv[1]); import media_worker
media_worker.restrict()
for action in (lambda: open('/dev/null','rb'), socket.socket):
    try: action()
    except PermissionError as e: assert e.errno == errno.EPERM
    else: sys.exit(1)
print('restricted')'''
        proc = subprocess.run([sys.executable, '-IB', '-c', program, str(HERE.resolve())],
                              capture_output=True, timeout=5, env={'LC_ALL': 'C.UTF-8'})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, b'restricted\n')


@unittest.skipUnless(HAS_IMAGES, 'requires media dependencies and Linux libseccomp')
class RealMedia(unittest.TestCase):
    @staticmethod
    def image(data):
        from PIL import Image
        return Image.open(io.BytesIO(base64.b64decode(data['image_url']['url'].split(',',1)[1],validate=True)))

    def test_budget_and_image_orientation_are_preserved(self):
        from PIL import Image, ImageDraw
        im = Image.new('RGB',(3200,1800),'red')
        ImageDraw.Draw(im).rectangle((1600,0,3199,1799),fill='blue')
        exif=Image.Exif();exif[274]=6
        data=io.BytesIO();im.save(data,format='JPEG',exif=exif)
        for detail,area in [('low',256*1024),('auto',1024*1024),('high',4*1024*1024)]:
            with self.subTest(detail=detail):
                new=self.image(media.image_part(data.getvalue(), detail=detail))
                self.assertLessEqual(new.width*new.height,area)
                self.assertGreater(new.width*new.height,area*.75)
                self.assertGreater(new.height,new.width)
                self.assertGreater(new.getpixel((20,20))[0],200)
                self.assertGreater(new.getpixel((20,new.height-20))[2],200)

    def test_still_codecs_preserve_content_and_composite_transparency(self):
        from PIL import Image
        for kind in ('JPEG', 'GIF', 'PNG', 'WEBP'):
            with self.subTest(kind=kind):
                im = Image.new('RGB', (200, 150), 'red')
                raw = io.BytesIO()
                im.save(raw, format=kind)
                new = self.image(media.image_part(raw.getvalue()))
                r, g, b = new.getpixel((20, 20))
                self.assertTrue(r > 200 and g < 40 and b < 40)
        data = io.BytesIO()
        Image.new('RGBA', (40, 50), (0, 0, 0, 0)).save(data, format='PNG')
        self.assertEqual(self.image(media.image_part(data.getvalue())).getpixel((10, 10)), (255, 255, 255))

    def test_png_gray16_keeps_midtones_and_exact_transparency(self):
        import struct
        import zlib

        def chunk(kind, data):
            return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

        # Construct the exact 16-bit samples, independent of the host PNG encoder.
        header = struct.pack('>IIBBBBB', 6, 4, 16, 0, 0, 0, 0)
        line = b'\0' + struct.pack('>6H', 0, 999, 1000, 1001, 32768, 65535)
        for transparency in (b'', chunk(b'tRNS', struct.pack('>H', 1000))):
            raw = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + transparency
                   + chunk(b'IDAT', zlib.compress(line * 4)) + chunk(b'IEND', b''))
            with self.image(media.image_part(raw)) as result:
                expected = [0, 4, 255 if transparency else 4, 4, 128, 255]
                self.assertEqual([result.getpixel((x, 1)) for x in range(6)], [(v, v, v) for v in expected])

    def test_multipicture_camera_jpeg_uses_primary_not_preview(self):
        from PIL import Image
        raw = io.BytesIO()
        Image.new('RGB', (1200, 600), 'red').save(raw, 'MPO', save_all=True,
                                                   append_images=[Image.new('RGB', (150, 75), 'blue')])
        with self.image(media.image_part(raw.getvalue(), mime='image/jpeg')) as primary:
            self.assertEqual(primary.size, (1200, 600))
            self.assertGreater(primary.getpixel((32, 32))[0], 200)

    def test_animated_and_corrupt_images_are_not_silently_accepted(self):
        from PIL import Image
        data=io.BytesIO()
        Image.new('RGB',(64,64),'red').save(data,format='GIF',save_all=True,
                                            append_images=[Image.new('RGB',(64,64),'blue')])
        for raw in (data.getvalue(),b'not an image',visioncheck.png()[:100]):
            with self.assertRaises(client.ApiError):
                media.image_part(raw)

    def test_image_history_stays_ordered_and_private(self):
        first=visioncheck.image_part(visioncheck.png(shape='circle'))
        last=visioncheck.image_part(visioncheck.png(shape='square'))
        request={'messages':[{'role':'system','content':'brief'}, {'role':'user','content':[
            first,{'type':'text','text':'left to right'},last]}], 'max_tokens':77,'stream':True}
        before=copy.deepcopy(request);out=media.adapt_chat(request)
        self.assertEqual(request,before)
        self.assertEqual(out['messages'][0],request['messages'][0]);self.assertEqual(out['max_tokens'],77)
        parts=out['messages'][1]['content'];self.assertEqual(parts[1]['text'],'left to right')
        self.assertEqual(self.image(parts[0]).getpixel((120,120)),(220,30,30))
        self.assertEqual(self.image(parts[2]).getpixel((340,100)),(30,60,220))

    @unittest.skipUnless(importlib.util.find_spec('pypdfium2'), 'requires PDFium')
    def test_pdf_conversion_keeps_selected_order_and_question(self):
        part=pdfcheck.part(3);part['file'].update(pages=[3,1],mode='text')
        out=media.adapt_chat({'messages':[{'role':'user','content':[part,*pdfcheck.ASK]}]})
        a,b,ask=out['messages'][0]['content']
        self.assertIn('CEDAR-43',a['text']);self.assertIn('AMBER-41',b['text'])
        self.assertEqual(ask,pdfcheck.ASK[0])
