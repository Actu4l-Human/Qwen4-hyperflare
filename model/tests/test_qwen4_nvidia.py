#!/usr/bin/env python3
"""Offline checks for the NVIDIA ModelOpt export view."""
import contextlib
import hashlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "model" / "scripts"
sys.path.insert(0, str(SCRIPTS))

PLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
INDEX = "model.safetensors.index.json"


class NvidiaViewTest(unittest.TestCase):
    def test_download_excludes_hub_code_and_uses_the_compatibility_tokenizer(self):
        result = subprocess.run([sys.executable, "-IB", str(SCRIPTS / "qwen4_nvidia.py"), "--list-files"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertCountEqual(result.stdout.splitlines(), [
            "config.json", "hf_quant_config.json", "generation_config.json", "preprocessor_config.json", INDEX,
            "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json",
            "tokenizer-compat/chat_template.jinja", *(f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)),
        ])

    def snapshot(self):
        import qwen4_nvidia as nvidia
        import qwen4_view as view

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = root / "snapshot"
        self.view = root / "view"
        self.shard = self.source / "model-00001-of-00001.safetensors"
        (self.source / "tokenizer-compat").mkdir(parents=True)
        layers = {f"model.language_model.layers.{i}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
                  for i in range(40)}
        layers[PLE] = {"quant_algo": "FP8"}
        quant = {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
        assets = {
            "config.json": {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
                            "text_config": {"hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256,
                                            "num_experts_per_tok": 8, "moe_intermediate_size": 512},
                            "quantization_config": {"quant_method": "modelopt", **quant}},
            "hf_quant_config.json": {"producer": {"name": "modelopt"}, "quantization": quant},
            "tokenizer-compat/tokenizer.json": {"model": {"type": "BPE"}},
        }
        # Reduce the tensor set, not the actual pin, header, index, or view checks.
        data = bytes.fromhex("387e80fe") + struct.pack("<f", 0.015625)
        header = {
            f"{PLE}.shard_0.weight": {"dtype": "F8_E4M3", "shape": [2, 2], "data_offsets": [0, 4]},
            f"{PLE}.weight_scale": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
        }
        encoded = json.dumps(header).encode()
        self.shard.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
        assets[INDEX] = {"weight_map": dict.fromkeys(header, self.shard.name)}
        for name, body in assets.items():
            (self.source / name).write_text(json.dumps(body))
        (self.source / "tokenizer.json").write_text("{}")
        (self.source / "processing_qwen4.py").write_text("raise RuntimeError('not trusted')")

        def pin(name):
            raw = (self.source / name).read_bytes()
            return hashlib.sha256(raw).hexdigest(), len(raw)

        pins = view.Pins({self.shard.name: pin(self.shard.name)}, {name: pin(name) for name in assets})
        self.enterContext(patch.object(nvidia, "PINS", pins))
        self.enterContext(patch.object(view, "SAMPLES", {f"{PLE}.shard_0.weight": ("F8_E4M3", [2, 2]),
                                                        f"{PLE}.weight_scale": ("F32", [1])}))
        return nvidia.main

    def invoke(self, main, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            return main(list(map(str, args))), out.getvalue()

    def test_preserves_fp8_table_and_rejects_a_substituted_tokenizer(self):
        main = self.snapshot()
        before = self.shard.read_bytes()
        status, text = self.invoke(main, "--check", self.source, self.view)
        self.assertEqual(status, 1, text)
        self.assertFalse(self.view.exists())
        status, text = self.invoke(main, self.source, self.view)
        self.assertEqual(status, 0, text)
        self.assertEqual((self.view / self.shard.name).resolve(), self.shard)
        self.assertEqual(self.shard.read_bytes(), before)
        self.assertFalse((self.view / "processing_qwen4.py").exists())
        tokenizer = self.view / "tokenizer.json"
        self.assertEqual(tokenizer.resolve(), self.source / "tokenizer-compat/tokenizer.json")
        tokenizer.unlink()
        tokenizer.symlink_to(self.source / "tokenizer.json")
        status, text = self.invoke(main, "--check", self.source, self.view)
        self.assertEqual(status, 2, text)
        self.assertEqual(tokenizer.resolve(), self.source / "tokenizer.json")

    def test_corrupt_shard_takes_precedence_over_missing_asset(self):
        main = self.snapshot()
        (self.source / "tokenizer-compat/tokenizer.json").unlink()
        status, text = self.invoke(main, "--snapshot-only", self.source)
        self.assertEqual(status, 1, text)
        with self.shard.open("r+b") as file:
            file.seek(-1, 2)
            file.write(b"!")
        status, text = self.invoke(main, "--snapshot-only", self.source)
        self.assertEqual(status, 3, text)
        self.assertIn(self.shard.name, text)


if __name__ == "__main__":
    unittest.main()
