import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import client
import pdfcheck


class PdfCheckTest(unittest.TestCase):
    def test_retrieves_complete_code_values_regardless_of_format(self):
        for text, expected in (
            ('| CODE |\n| --- |\n| AMBER-41 |\n| BIRCH-42 |', client.PASS),
            ('CODE amber-41; CODE BIRCH-42', client.PASS),
            ('CODE AMBER-41; BIRCH-420', client.FAIL),
            ('CODE AMBER-41; NOT-BIRCH-42', client.FAIL),
        ):
            with self.subTest(text=text):
                response = SimpleNamespace(content=text, prompt_tokens=3835)
                outcomes = [response, client.ApiError('HTTP 400: at most 16 pages'),
                            client.ApiError('HTTP 400: URLs are not accepted')]
                with (patch.object(pdfcheck.sys, 'argv', ['pdfcheck.py']),
                      patch.object(client, 'model_id', return_value='test-model'),
                      patch.object(client, 'chat', side_effect=outcomes),
                      contextlib.redirect_stdout(io.StringIO())):
                    self.assertEqual(pdfcheck.main(), expected)
