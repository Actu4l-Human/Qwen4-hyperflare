import math
import os
from pathlib import Path
import tempfile
import unittest

import client
import context_select as cs


class SelectionTests(unittest.TestCase):
    def test_symbol_definitions_and_named_files_survive_a_distant_join(self):
        files = {'old.py': 'def expiry_ms_old(t):\n    return 0\n' * 30,
                 'time.py': 'def expiry_ms(t):\n    return factor * t\n',
                 'units.py': 'factor = 1000\n'}
        result = cs.select(files, 'What does expiry_ms(2) in time.py return using factor from units.py?', budget=150)
        self.assertFalse(result.fallback)
        self.assertIn('factor = 1000', result.text)
        self.assertIn('return factor * t', result.text)
        self.assertNotIn('expiry_ms_old', result.text)
        cs.verify(result, files)

    def test_conflict_and_whole_number_never_cherry_pick_one_record(self):
        sources = {'old': 'previous AB-300 used port 8080', 'new': 'revised AB-300 uses 8100',
                   'unrelated': 'AB-300A uses 18080\n' * 50}
        result = cs.select(sources, 'For AB-300, is 8080 current?', budget=123)
        self.assertFalse(result.fallback)
        self.assertIn('8080', result.text)
        self.assertIn('8100', result.text)
        self.assertNotIn('18080', result.text)
        all_text = cs.select(sources, 'AB-300', budget=55)
        self.assertTrue(all_text.fallback)
        self.assertIn('18080', all_text.text)
        self.assertNotIn('AB-300', repr(result))

    def test_page_markers_and_symbol_lines_are_cited_from_the_original(self):
        pages = {'book': 'Document page 1 of 2\n'+'unrelated\n'*80+'Document page 2 of 2\nЗаказ ЛТ-733 закрыт.\n'}
        r = cs.select(pages, 'Покажи ЛТ-733.', budget=135)
        cs.verify(r, pages)
        self.assertFalse(r.fallback)
        self.assertIn('закрыт', r.text)
        self.assertNotIn('unrelated', r.text)
        self.assertIn('83', r.citations[0])
        self.assertIn('page 2', r.citations[0])
        with self.assertRaises(client.ApiError):
            cs.verify(r, {'book':pages['book'].replace('закрыт','открыт')})

    def test_missing_evidence_falls_back_and_long_input_does_not_hide_exact_matches(self):
        docs = {'data.txt':'x'*2000 + '\nexact ID-771: Oslo\n' + 'y'*3000}
        r = cs.select(docs, 'Where is ID-771?', budget=66)
        self.assertEqual(r.citations, ('data.txt:2-2',))
        self.assertLessEqual(len(r.text), 66)
        self.assertIn('Oslo', r.text)
        self.assertTrue(cs.select(docs, 'missing', budget=120).fallback)
        unrelated = lambda rows: [[1,0] if s == 'xenon' else [0,1] for s in rows]
        self.assertTrue(cs.select(docs, 'xenon', embed=unrelated, budget=70).fallback)

    def test_semantic_ranking_with_no_word_in_common_and_bad_vectors(self):
        docs = {'page-1':'the last train leaves at 13:40', 'page-2':'buses only\n'*75}
        def embed(rows):
            return [[0,1] if 'buses' in s else [1,0] for s in rows]
        r = cs.select(docs, 'последний поезд', embed=embed, budget=85)
        self.assertIn('13:40', r.text)
        self.assertNotIn('buses', r.text)
        for vectors in ([[1]], [[math.nan]]*3, [[1],[3,2],[2]], [[0]]*3):
            with self.assertRaises(client.ApiError):
                cs.select(docs, 'последний поезд', embed=lambda x: vectors, budget=85)

    def test_only_regular_nonsecret_files_are_opened(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ordinary = root/'module.py'
            ordinary.write_text('def square(x): return x*x')
            self.assertIn(str(ordinary), cs.files([ordinary]))
            (root/'link').symlink_to(ordinary)
            (root/'dir').symlink_to(root)
            (root/'.env').write_text('placeholder')
            (root/'bin').write_bytes(b'x\0')
            os.mkfifo(root/'pipe')
            for path in ('link','dir/module.py','.env','bin','pipe','.'):
                with self.subTest(name=path), self.assertRaises(client.ApiError):
                    cs.files([root/path])
            with self.assertRaises(client.ApiError):
                cs.select({'broken\nlabel':'text'}, 'question')
