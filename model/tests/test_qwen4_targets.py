"""Public alternate snapshot pins and fused expert ingestion; no dependency on CUDA."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'model' / 'scripts'


class AlternateTargetTest(unittest.TestCase):
    def view(self, target, *args):
        return subprocess.run([sys.executable, '-IB', SCRIPTS / 'qwen4_view.py', '--checkpoint', target, *args],
                              capture_output=True, text=True)

    def test_download_list_pins_all_indexed_shards_and_no_checkpoint_code(self):
        for name, shards in [('chiseled', 4), ('swift', 34), ('mako-pro', 34), ('mako-speed', 34),
                             ('qwen', 33), ('unbound-bf16', 33), ('omp', 33), ('pi', 33), ('kaio', 33), ('super', 33)]:
            result = self.view(name, '--list-files')
            self.assertEqual(result.returncode, 0, result.stderr)
            files = result.stdout.splitlines()
            self.assertEqual(len([f for f in files if f.endswith('.safetensors')]), shards)
            self.assertIn('tokenizer-compat/tokenizer.json', files)
            self.assertIn('model.safetensors.index.json', files)
            self.assertFalse(any(f.endswith('.py') or '..' in Path(f).parts for f in files))
            self.assertEqual('hf_quant_config.json' in files, name == 'chiseled')
            self.assertEqual('model-00011-weights.safetensors' in files, name in ('swift', 'mako-pro', 'mako-speed'))

    def test_target_requires_adapter_and_rejects_wrong_bytes_even_with_missing_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / 'adapter'
            adapter.mkdir()
            for target, size in [('pi', 1148), ('kaio', 1607), ('super', 1149)]:
                with self.subTest(target=target):
                    cmd = [sys.executable, '-IB', SCRIPTS / 'qwen4_view.py', '--checkpoint', target,
                           '--snapshot-only', root / 'missing']
                    absent = subprocess.run(cmd, capture_output=True, text=True)
                    self.assertEqual(absent.returncode, 2)
                    self.assertIn('requires --adapter', absent.stderr)
                    (adapter / 'adapter_config.json').write_bytes(b' ' * size)
                    invalid = subprocess.run([*cmd, '--adapter', adapter], capture_output=True, text=True)
                    self.assertEqual(invalid.returncode, 3, invalid.stderr)
                    self.assertIn('adapter_config.json', invalid.stderr)
                    self.assertIn('sha256', invalid.stderr)

    def test_missing_adapter_never_authorizes_overwriting_wrong_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'config.json').write_text('{}')
            result = self.view('kaio', '--adapter', root / 'missing', '--snapshot-only', root)
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertIn('config.json', result.stderr)

    def test_omp_adapter_checks_its_own_pinned_inputs_before_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / 'adapter'
            adapter.mkdir()
            (adapter / 'adapter_config.json').write_text('{}')
            result = self.view('omp', '--adapter', adapter, Path(tmp) / 'missing', Path(tmp) / 'out')
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertIn('adapter_config.json', result.stderr)
            self.assertFalse((Path(tmp) / 'out').exists())
            (Path(tmp) / 'out').mkdir()
            again = self.view('omp', '--adapter', adapter, Path(tmp) / 'missing', Path(tmp) / 'out')
            self.assertEqual(again.returncode, 3, again.stderr)
            self.assertIn('adapter_config.json', again.stderr)
            self.assertEqual(self.view('qwen', '--adapter', adapter, '--list-files').returncode, 2)

    def test_never_replace_incomplete_snapshot_containing_wrong_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / 'input'
            view = Path(tmp) / 'view'
            snapshot.mkdir()
            for name in ('swift', 'chiseled'):
                absent = self.view(name, snapshot, view)
                self.assertEqual(absent.returncode, 1, absent.stderr)
                (snapshot / 'config.json').write_text(json.dumps({'model_type': 'bogus'}))
                mismatch = self.view(name, snapshot, view)
                self.assertEqual(mismatch.returncode, 3, mismatch.stderr)
                self.assertIn('config.json', mismatch.stderr)
                self.assertFalse(view.exists())
                (snapshot / 'config.json').unlink()

    def test_untrusted_normalized_manifest_requires_moving_the_entire_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            view = Path(tmp) / 'view'
            view.mkdir()
            manifest = view / 'qwen4-normalized.json'
            manifest.write_text('{}')
            result = self.view('chiseled', Path(tmp) / 'source', view)
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertIn('entire normalized view', result.stderr)
            self.assertNotIn('Move the file aside', result.stderr)
            self.assertEqual(manifest.read_text(), '{}')

    def test_existing_fp8_cannot_be_relabeled_as_bfloat(self):
        result = self.view('unbound', '--ple-dtype', 'bf16', '--list-files')
        self.assertEqual(result.returncode, 2)
        self.assertIn('FP8', result.stderr)
