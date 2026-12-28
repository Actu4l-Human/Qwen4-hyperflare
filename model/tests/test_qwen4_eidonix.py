#!/usr/bin/env python3
"""CPU tests for the pinned Eidonix export view."""
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "model" / "scripts"
EXPERT = "model.language_model.layers.{}.mlp.experts"
PLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
INDEX = "model.safetensors.index.json"
MXFP8 = {1, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16}


class EidonixViewTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.snapshot = self.root / "cache"
        self.snapshot.mkdir()
        self.view = self.root / "view"
        self.shard = self.snapshot / "custom-experts.safetensors"
        layers = {EXPERT.format(i): {"quant_algo": "MXFP8" if i in MXFP8 else "NVFP4",
                                     "group_size": 32 if i in MXFP8 else 16} for i in range(40)}
        layers[PLE] = {"quant_algo": "NVFP4", "group_size": 16}
        self.config = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
                       "text_config": {"hidden_size": 32, "num_hidden_layers": 40, "num_experts": 2,
                                       "num_experts_per_tok": 1, "moe_intermediate_size": 32, "vocab_size": 16,
                                       "ple_embedding_dtype": "nvfp4"},
                       "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                                               "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
                                               "quantized_layers": layers}}
        self.sidecar = {"producer": {"name": "modelopt"}, "quantization": {
            "quant_algo": "MIXED_PRECISION", "kv_cache_quant_algo": "FP8", "quantized_layers": {
                **dict.fromkeys((EXPERT.format(i) for i in range(40)), {"quant_algo": "NVFP4", "group_size": 16}),
                PLE: {"quant_algo": "FP8"}}}}
        self.tensors = {}
        for layer in range(40):
            for expert in range(2):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    key = f"{EXPERT.format(layer)}.{expert}.{projection}"
                    if layer in MXFP8:
                        specs = [("weight", "F8_E4M3", [32, 32]), ("weight_scale", "U8", [32, 1])]
                    else:
                        specs = [("weight", "U8", [32, 16]), ("weight_scale", "F8_E4M3", [32, 2]),
                                 ("weight_scale_2", "F32", []), ("input_scale", "F32", [])]
                    for suffix, dtype, shape in specs:
                        self.tensors[f"{key}.{suffix}"] = (dtype, shape)
        for i in range(2):
            self.tensors[f"{PLE}.shard_{i}.weight"] = ("U8", [5, 64])
            self.tensors[f"{PLE}.shard_{i}.weight_scale"] = ("F8_E4M3", [5, 8])
        self.tensors[f"{PLE}.weight_scale_2"] = ("F32", [1])
        self.tensors["mtp.layers.0.mlp.experts.gate_up_proj"] = ("BF16", [2, 64, 32])
        self.tensors["mtp.layers.0.mlp.experts.down_proj"] = ("BF16", [2, 32, 32])
        self.tensors["lm_head.weight"] = ("BF16", [16, 32])
        for i in range(3, 40, 4):
            for proj in ("k", "v"):
                self.tensors[f"model.language_model.layers.{i}.self_attn.{proj}_proj.{proj}_scale"] = ("F32", [])
        tokenizer = self.snapshot / "tokenizer-compat"
        tokenizer.mkdir()
        (tokenizer / "tokenizer.json").write_text('{"asset":"pinned"}')
        (self.snapshot / "tokenizer.json").write_text('{"asset":"unused"}')
        (self.snapshot / "modeling_qwen4.py").write_text("raise RuntimeError('not trusted')\n")

    def repin(self, *, zero_tensor=None):
        for file, data in (("config.json", self.config), ("hf_quant_config.json", self.sidecar),
                           (INDEX, {"weight_map": dict.fromkeys(self.tensors, self.shard.name)})):
            (self.snapshot / file).write_text(json.dumps(data))
        header, payload = {}, bytearray()
        for name, (dtype, shape) in self.tensors.items():
            start = len(payload)
            datum = {"BF16": bytes(2), "F32": struct.pack("<f", float(name != zero_tensor))}.get(dtype, b"\0")
            payload.extend(datum * math.prod(shape))
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
        data = json.dumps(header).encode()
        self.shard.write_bytes(struct.pack("<Q", len(data)) + data + payload)
        names = ("config.json", "hf_quant_config.json", INDEX, "tokenizer-compat/tokenizer.json", self.shard.name)
        return {name: (hashlib.sha256((self.snapshot / name).read_bytes()).hexdigest(),
                       (self.snapshot / name).stat().st_size) for name in names}

    def invoke(self, *args, pins=None):
        command = [sys.executable, "-B", "-I", str(SCRIPTS / "qwen4_eidonix.py")]
        if pins is not None:
            command = [sys.executable, "-B", "-I", "-c", f"""
import sys
sys.path.insert(0, {str(SCRIPTS)!r})
import qwen4_eidonix as e
from qwen4_view import Pins
files = {pins!r}
e.PINS = Pins({{k: v for k, v in files.items() if k.endswith('.safetensors')}},
              {{k: v for k, v in files.items() if not k.endswith('.safetensors')}})
e.GEOMETRY = {{**e.GEOMETRY, 'hidden_size': 32, 'num_experts': 2, 'num_experts_per_tok': 1,
               'moe_intermediate_size': 32, 'vocab_size': 16}}
e.PLE_PLANES = 2
e.PLE_ROWS = 5
sys.exit(e.main(sys.argv[1:]))
"""]
        return subprocess.run([*command, *map(str, args)], capture_output=True, text=True)

    def test_download_list_requests_only_pinned_data_paths(self):
        result = self.invoke("--list-files")
        self.assertEqual(result.returncode, 0, result.stderr)
        files = result.stdout.splitlines()
        self.assertIn("custom-moe-l16-mxfp8-0017.safetensors", files)
        self.assertIn("custom-ple-nvfp4-0021.safetensors", files)
        self.assertIn("tokenizer-compat/tokenizer.json", files)
        self.assertFalse(any(name.endswith(".py") for name in files))

    def test_view_reconciles_stale_sidecar_and_does_not_rewrite_weights(self):
        pins = self.repin()
        created = self.invoke("--state", self.root / "state", self.snapshot, self.view, pins=pins)
        self.assertEqual(created.returncode, 0, created.stderr)
        corrected = json.loads((self.view / "hf_quant_config.json").read_text())["quantization"]
        self.assertEqual(corrected["kv_cache_quant_algo"], "FP8")
        self.assertEqual(corrected["quantized_layers"][EXPERT.format(16)], {"quant_algo": "MXFP8", "group_size": 32})
        self.assertEqual(corrected["quantized_layers"][EXPERT.format(39)], {"quant_algo": "NVFP4", "group_size": 16})
        self.assertEqual(corrected["quantized_layers"][PLE], {"quant_algo": "NVFP4", "group_size": 16})
        self.assertEqual((self.view / self.shard.name).resolve(), self.shard)
        self.assertEqual(json.loads((self.view / "tokenizer.json").read_text()), {"asset": "pinned"})
        self.assertFalse((self.view / "modeling_qwen4.py").exists())
        self.assertEqual(json.loads((self.snapshot / "hf_quant_config.json").read_text()), self.sidecar)
        checked = self.invoke("--check", self.snapshot, self.view, pins=pins)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        (self.view / "hf_quant_config.json").write_text('{}')
        self.assertEqual(self.invoke("--check", self.snapshot, self.view, pins=pins).returncode, 2)

    def test_wrong_precision_in_one_expert_prevents_publication(self):
        key = f"{EXPERT.format(16)}.1.down_proj.weight_scale"
        self.tensors[key] = ("F8_E4M3", [32, 2])
        result = self.invoke(self.snapshot, self.view, pins=self.repin())
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(key, result.stderr)
        self.assertFalse(self.view.exists())

    def test_missing_late_layer_kv_scale_or_wrong_scalar_is_not_accepted(self):
        name = "model.language_model.layers.39.self_attn.v_proj.v_scale"
        pins = self.repin(zero_tensor=name)
        zero = self.invoke("--snapshot-only", self.snapshot, pins=pins)
        self.assertEqual(zero.returncode, 2, zero.stderr)
        self.assertIn(name, zero.stderr)
        del self.tensors[name]
        missing = self.invoke("--snapshot-only", self.snapshot, pins=self.repin())
        self.assertEqual(missing.returncode, 2, missing.stderr)
        self.assertIn(name, missing.stderr)

    def test_bad_present_file_takes_precedence_over_incomplete_snapshot(self):
        pins = self.repin()
        (self.snapshot / "tokenizer-compat/tokenizer.json").unlink()
        with self.shard.open("r+b") as file:
            file.seek(-1, os.SEEK_END)
            file.write(b"!")
        result = self.invoke("--snapshot-only", self.snapshot, pins=pins)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn(self.shard.name, result.stderr)


if __name__ == "__main__":
    unittest.main()
