import os
import unittest
from unittest.mock import patch

import client
import agent_cache
import bench_documents as bench
import pdfcheck
import document_input as docs


PDF = b'%PDF-1.4\nfixture'


class PageSessionTest(unittest.TestCase):
    def setUp(self):
        self.worker = patch.object(docs, 'process')
        self.process = self.worker.start()
        self.addCleanup(self.worker.stop)
        self.process.side_effect = lambda image, data, pages, mode: (3, {
            p: ('text', 'test page ' + str(p)) for p in pages or [1, 2, 3]})
        self.session = docs.DocumentSession(image='sha256:' + 'd'*64)

    def test_append_does_not_surgically_edit_prompt_or_share_mutable_parts(self):
        original = [{'role': 'user', 'content': 'existing'}]
        updated = self.session.append(original, PDF, 'find', pages=[3, 1])
        self.assertEqual(original, [{'role': 'user', 'content': 'existing'}])
        self.assertEqual(updated[:-1], original)
        parts = updated[-1]['content']
        self.assertIn('test page 3', parts[0]['text'])
        self.assertIn('test page 1', parts[1]['text'])
        self.assertNotIn('test page 2', str(updated))
        parts[0]['text'] = 'changed'
        replay = self.session.append([], PDF, 'second', pages=[3])
        self.assertIn('test page 3', str(replay))
        self.assertEqual(self.session.hits, 1)
        self.session.append([], PDF, 'all')
        self.assertEqual(self.session.hits, 3)
        self.assertEqual(self.process.call_args.args[2], [2])

    def test_key_endpoint_mode_and_bytes_are_security_boundaries(self):
        with patch.dict(os.environ, API_KEY='first-secret'):
            self.session.append([], PDF, 'ask', pages=[1])
            self.session.append([], PDF + b'other', 'ask', pages=[1])
            self.session.append([], PDF, 'ask', pages=[1], mode='text')
            with patch.object(client, 'API_URL', 'http://localhost:9999'):
                self.session.append([], PDF, 'ask', pages=[1])
            with patch.dict(os.environ, API_KEY='second-secret'):
                self.session.append([], PDF, 'ask', pages=[1])
            self.assertEqual(self.session.hits, 0)
            self.session.append([], PDF, 'ask', pages=[1])
            self.assertEqual(self.session.hits, 1)
            self.assertNotIn('first-secret', repr(vars(self.session)))

    def test_bounds_and_invalid_selections(self):
        for pages in ([], [0], [1, 1], [True], [17], [-1]):
            with self.subTest(pages=pages), self.assertRaises(client.ApiError):
                self.session.append([], PDF, 'ask', pages=pages)
        for data in (b'', b'not-pdf', b'https://example.invalid/a.pdf', b'%PDF-' + b'a' * (32 << 20)):
            with self.assertRaises(client.ApiError):
                self.session.append([], data, 'ask')
        self.process.assert_not_called()
        with self.assertRaises(client.ApiError):
            self.session.append([], PDF, 'ask', pages=[5])

    def test_cache_limit_does_not_drop_any_requested_page(self):
        s = docs.DocumentSession(image='sha256:'+'a'*64, cache_bytes=1)
        for _ in range(2):
            reply = s.append([], PDF, 'ask')
            self.assertIn('test page 3', str(reply))
        self.assertEqual(s.hits, 0)


class DocumentTrialTest(unittest.TestCase):
    def test_append_keeps_preceding_turns_and_both_documents(self):
        plan = [t for t in agent_cache.program(4, True, 128) if t['label'].startswith('document/')][:5]
        native = list(bench.turns(plan, 'append', None))
        self.assertEqual(native[1], plan[1]['messages'])
        self.assertEqual(native[2][:len(native[1])], native[1])
        self.assertEqual(native[2][-1]['content'][0], plan[2]['messages'][1]['content'][1])
        self.assertEqual(native[4][-1], plan[4]['messages'][-1])
        self.assertFalse(bench.correct(2, '3 or 4'))
        self.assertTrue(bench.correct(0, 'AMBER-41, BIRCH-42'))
        self.assertFalse(bench.correct(0, 'AMBER-41'))

    @unittest.skipUnless(os.environ.get('PDF_WORKER_IMAGE'), 'requires a trusted prepared local PDFium image')
    def test_isolated_pdfium_mixed_selection_and_limits(self):
        doc = docs.DocumentSession()
        # Black text, a vector shape and an inline grayscale scan.
        fixture = pdfcheck.pdf_streams([b'BT /F1 24 Tf 72 620 Td (AMBER-41) Tj ET',
            b'1 0 0 rg 10 20 300 400 re f',
            b'q 120 0 0 120 72 240 cm BI /W 2 /H 2 /CS /G /BPC 8 ID \\x00\\xff\\xff\\x00 EI Q'])
        parts = doc.append([], fixture, 'read')[0]['content']
        self.assertIn('AMBER-41', parts[0]['text'])
        self.assertEqual([p['type'] for p in parts].count('image_url'), 2)
        self.assertEqual(doc.append([], fixture, 'again', pages=[2])[0]['content'][1], parts[2])
        self.assertEqual(doc.hits, 1)
        for data, opts in ((fixture, {'mode': 'text'}), (pdfcheck.pdf(17), {'pages': [1]}), (b'%PDF-broken', {})):
            with self.assertRaises(client.ApiError):
                doc.append([], data, 'read', **opts)
        all_pages = doc.append([], pdfcheck.pdf(16), 'read', mode='text')
        self.assertIn('PINE-56', str(all_pages))


class WorkerOutputTest(unittest.TestCase):
    def test_bad_worker_output_never_reaches_a_request(self):
        for raw in (None, b'not-json', b'{"count":17,"pages":[]}',
                    b'{"count":1,"pages":[[1,"png","broken"]]}', b'{"count":2,"pages":[[1,"text","only"]]}'):
            with patch.object(docs, 'run_isolated', return_value=raw), self.assertRaises(client.ApiError):
                docs.process('sha256:'+'d'*64, PDF, None, 'auto')
