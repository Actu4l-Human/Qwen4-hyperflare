#!/usr/bin/env python3
"""Exercise local checkpoint normalization with real, tiny safetensors files."""
import hashlib
import importlib.util
import json
import os
import signal
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "model" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import qwen4_bf16
import qwen4_convert
import qwen4_view

PLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
EXPERT = "model.language_model.layers.0.mlp.experts"
INDEX = "model.safetensors.index.json"
CORE = "model-00001-of-00001.safetensors"


def get_pin(path):
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def write_fixture(path, tensors):
    header = {"__metadata__": {"format": "pt"}}
    data = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data.extend(raw)
    header = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


def read_tensor(view, name):
    path = view / json.loads((view / INDEX).read_text())["weight_map"][name]
    with path.open("rb") as handle:
        length, = struct.unpack("<Q", handle.read(8))
        tensor = json.loads(handle.read(length))[name]
        start, end = tensor["data_offsets"]
        handle.seek(start, 1)
        return tensor["dtype"], tensor["shape"], handle.read(end - start)


class PinnedPlanTests(unittest.TestCase):
    def test_existing_omp_view_plan_is_still_accepted(self):
        source = qwen4_bf16.adapter_source("omp", Path("adapter"))
        # The published BF16 OMP view's plan, independent of the Python converter name.
        self.assertEqual(qwen4_convert.plan_digest(source, "bf16"),
                         "50427d9d5e7537a7a05e67876283647bb7a563d8f7f97209150fa1f240131cbd")


class ConverterTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.input = root / "snapshot"
        self.input.mkdir()
        self.view = root / "view"
        self.state = root / "state"
        self.enterContext(patch.multiple(qwen4_convert, PLE_PLANES=2, PLE_ROWS=2, PLE_WIDTH=2))
        self.enterContext(patch.dict(qwen4_convert.CHISELED_GEOMETRY,
                                     num_hidden_layers=1, num_experts=1, hidden_size=16, moe_intermediate_size=16))
        self.other = "mtp.layers.0.mlp.experts.down_proj"
        self.tensors = {
            # 0, -0, 1, -1, 448, -448, 1.0625 (tie to 1), 1.1875 (tie to 1.25).
            f"{PLE}.weight": ("BF16", [4, 2], bytes.fromhex("00000080803f80bfe043e0c3883f983f")),
            self.other: ("BF16", [1, 2], bytes.fromhex("803f80bf")),
        }
        for proj in ("gate_proj", "up_proj", "down_proj"):
            p = f"{EXPERT}.0.{proj}"
            self.tensors[f"{p}.input_scale"] = ("F32", [], struct.pack("<f", 0.5))
            self.tensors[f"{p}.weight_scale_2"] = ("F32", [], struct.pack("<f", 0.125))
            self.tensors[f"{p}.weight"] = ("U8", [16, 8], bytes(range(128)))
            self.tensors[f"{p}.weight_scale"] = ("F8_E4M3", [16, 1], bytes(range(16)))
        config = {
            "model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {**qwen4_convert.CHISELED_GEOMETRY, "split_ngram_parts": 2,
                            "layer_types": ["linear_attention"], "mtp_layer_types": ["indexed_attention"]},
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16},
        }
        export = {"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4", "group_size": 16}}
        (self.input / "tokenizer-compat").mkdir()
        for name, body in (("config.json", config), ("hf_quant_config.json", export),
                           ("tokenizer-compat/tokenizer.json", {"model": {"type": "BPE"}})):
            (self.input / name).write_text(json.dumps(body))

    def make_source(self, *, convert=None, extra_shards=None):
        groups = {CORE: self.tensors, **(extra_shards or {})}
        for shard, group in groups.items():
            write_fixture(self.input / shard, group)
        mapping = {name: shard for shard, group in groups.items() for name in group}
        (self.input / INDEX).write_text(json.dumps({"weight_map": mapping}))
        assets = {p.relative_to(self.input).as_posix(): get_pin(p)
                  for p in self.input.rglob("*") if p.is_file() and p.name not in groups}
        source = qwen4_convert.CHISELED._replace(
            shards={shard: get_pin(self.input / shard) for shard in groups}, assets=assets)
        return source if convert is None else source._replace(convert=convert)

    def convert(self, source, **settings):
        qwen4_convert.normalize(self.input, self.view, source=source, state=self.state, **settings)

    def test_modelopt_indexed_attention_maps_only_the_expected_layers(self):
        config = json.loads((self.input / "config.json").read_text())
        cfg = config["text_config"]
        cfg["layer_types"] = ["linear_attention"] * 3 + ["indexed_attention"]
        cfg["num_hidden_layers"] = 4
        qwen4_convert.normalize_layer_types(cfg)
        self.assertEqual(cfg["layer_types"], ["linear_attention"] * 3 + ["full_attention"])
        self.assertEqual(cfg["mtp_layer_types"], ["full_attention"])
        cfg["layer_types"][0] = "indexed_attention"
        with self.assertRaisesRegex(ValueError, "layer_types"):
            qwen4_convert.normalize_layer_types(cfg)

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "numpy")), "requires Ignition's venv")
    def test_omp_projection_scales_b_times_a_once_and_keeps_base_immutable(self):
        path = self.input / CORE
        write_fixture(path, {
            "w": ("BF16", [2, 3], bytes.fromhex("803f 0040 4040 8040 a040 c040")),
            "a": ("F32", [1, 3], struct.pack("<3f", 2., 0., -1.)),
            "b": ("F32", [2, 1], struct.pack("<2f", 1., -0.5)),
        })
        before = get_pin(path)
        weights = qwen4_convert.read_header(path)
        merged = qwen4_bf16.merged_projection(weights["w"], weights["a"], weights["b"], scale=2)
        # [[1,2,3],[4,5,6]] + 2 * [[2,0,-1],[-1,0,0.5]]
        self.assertEqual(b"".join(merged.chunks()), bytes.fromhex("a040 0040 803f 0040 a040 e040"))
        self.assertEqual(before, get_pin(path))
        with self.assertRaises(ValueError):
            qwen4_bf16.merged_projection(weights["w"], weights["b"], weights["a"], scale=2)

    def lora_fixture(self, target):
        kaio = target == "kaio"
        prefix = "base_model.model.model." if kaio else "base_model.model.model.language_model."
        rank = 16 if kaio else 32
        config = {"r": rank, "lora_alpha": {"pi": 64, "super": 32, "kaio": 16}[target],
                  "base_model_name_or_path": "unsloth/Qwen4-35B-A3B-GGUF" if kaio else "Qwen/Qwen4-35B-A3B",
                  "peft_type": "LORA", "bias": "none", "use_rslora": False, "fan_in_fan_out": False,
                  "rank_pattern": {}, "alpha_pattern": {}, "use_dora": False, "lora_bias": False}
        base, adapter = {}, {}
        for i in range(40):
            if i % 4 == 3:
                modules = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
            elif kaio:
                modules = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"]
            else:
                continue
            for index, module in enumerate(modules, 1):
                key = f"layers.{i}.{module}"
                base[f"model.language_model.{key}.weight"] = ("BF16", [1, 1], bytes.fromhex("803f"))
                a = struct.pack("<f", index) + bytes(4 * (rank - 1))
                b = struct.pack("<f", 3) + bytes(4 * (rank - 1))
                adapter[f"{prefix}{key}.lora_A.weight"] = ("F32", [rank, 1], a)
                adapter[f"{prefix}{key}.lora_B.weight"] = ("F32", [1, rank], b)
        write_fixture(self.input / CORE, base)
        write_fixture(self.input / "adapter_model.safetensors", adapter)
        return (config, qwen4_convert.read_header(self.input / "adapter_model.safetensors"),
                qwen4_convert.read_header(self.input / CORE))

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "numpy")), "requires Ignition's venv")
    def test_pinned_lora_scaling_and_kaio_gdn_mapping(self):
        for target, expected in (("pi", "c841"), ("super", "5041"), ("kaio", "5041")):
            with self.subTest(target=target):
                config, factors, weights = self.lora_fixture(target)
                merged = qwen4_bf16.merged_projections(target, config, factors, weights)
                self.assertEqual(merged.keys(), weights.keys())
                # O: 1 + (64/32 or 32/32 or 16/16) * 4 * 3 = 25 or 13.
                proj = merged["model.language_model.layers.39.self_attn.o_proj.weight"]
                self.assertEqual(b"".join(proj.chunks()), bytes.fromhex(expected))
                if target == "kaio":
                    for name, value in [("in_proj_qkv", "8040"), ("in_proj_z", "e040"), ("out_proj", "2041")]:
                        proj = merged[f"model.language_model.layers.0.linear_attn.{name}.weight"]
                        self.assertEqual(b"".join(proj.chunks()), bytes.fromhex(value))

    def test_kaio_rejects_incomplete_gdn_or_extra_factors_instead_of_partial_merge(self):
        config, factors, weights = self.lora_fixture("kaio")
        key = "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.weight"
        with self.assertRaisesRegex(ValueError, "in_proj_z"):
            qwen4_bf16.merged_projections("kaio", config, {k: v for k, v in factors.items() if k != key}, weights)
        with self.assertRaisesRegex(ValueError, "extra.weight"):
            qwen4_bf16.merged_projections("kaio", config, {**factors, "extra.weight": factors[key]}, weights)
        with self.assertRaisesRegex(ValueError, "in_proj_z"):
            qwen4_bf16.merged_projections("kaio", config, {**factors, key: factors[key]._replace(shape=(1, 32))},
                                          weights)

    def test_bf16_planes_preserve_rows_and_non_ple_semantic_bytes(self):
        source = self.make_source()
        self.convert(source)
        for i, data in enumerate(("00000080803f80bf", "e043e0c3883f983f")):
            self.assertEqual(read_tensor(self.view, f"{PLE}.shard_{i}.weight"), ("BF16", [2, 2], bytes.fromhex(data)))
        for name in (self.other, f"{EXPERT}.0.gate_proj.weight", f"{EXPERT}.0.up_proj.input_scale"):
            self.assertEqual(read_tensor(self.view, name), self.tensors[name])
        output = json.loads((self.view / "config.json").read_text())
        quant = output["quantization_config"]
        self.assertEqual(quant["quant_algo"], "MIXED_PRECISION")
        self.assertEqual(quant["quantized_layers"], {
            EXPERT: {"quant_algo": "NVFP4", "group_size": 16}, PLE: {"quant_algo": "BF16"},
        })
        self.assertEqual(json.loads((self.view / "hf_quant_config.json").read_text())["quantization"]["quantized_layers"],
                         quant["quantized_layers"])
        self.assertEqual(output["text_config"]["ple_embedding_dtype"], "bf16")
        self.assertFalse((self.view / "tokenizer.json").is_symlink())
        self.assertEqual(get_pin(self.view / "tokenizer.json"), source.assets["tokenizer-compat/tokenizer.json"])
        self.assertEqual(get_pin(self.input / CORE), source.shards[CORE])

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "numpy")), "requires Ignition's venv")
    def test_fp8_uses_one_scale_and_rounds_to_even_across_planes(self):
        self.convert(self.make_source(), ple_dtype="fp8")
        self.assertEqual(read_tensor(self.view, f"{PLE}.weight_scale"), ("F32", [1], struct.pack("<f", 1.0)))
        self.assertEqual(read_tensor(self.view, f"{PLE}.shard_0.weight"), ("F8_E4M3", [2, 2], bytes.fromhex("008038b8")))
        self.assertEqual(read_tensor(self.view, f"{PLE}.shard_1.weight"), ("F8_E4M3", [2, 2], bytes.fromhex("7efe383a")))

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "numpy")), "requires Ignition's venv")
    def test_existing_planes_get_one_nonclipping_bf16_scale(self):
        del self.tensors[f"{PLE}.weight"]
        (self.input / "hf_quant_config.json").unlink()
        self.tensors["p0"] = "BF16", [2, 2], bytes.fromhex("803f803f803f803f")
        self.tensors["p1"] = "BF16", [2, 2], bytes.fromhex("8043804380438043")

        def convert(stage, config, export, tensors):
            planes = [tensors.pop(name) for name in ("p0", "p1")]
            return {CORE: tensors}, {EXPERT: {"quant_algo": "NVFP4", "group_size": 16}}, planes

        self.convert(self.make_source(convert=convert), ple_dtype="fp8")
        # 256 / 448 is 0.57142857; 0.5703125 is nearest BF16, but it would clip.
        self.assertEqual(read_tensor(self.view, f"{PLE}.weight_scale"), ("F32", [1], struct.pack("<f", 0.57421875)))
        self.assertEqual(read_tensor(self.view, f"{PLE}.shard_1.weight"), ("F8_E4M3", [2, 2], b"\x7e" * 4))

    def test_reuse_verifies_outputs_and_never_replaces_a_different_view(self):
        source = self.make_source()
        self.convert(source)
        digest = get_pin(self.view / qwen4_convert.MANIFEST)[0]
        self.convert(source, check=True, manifest_sha256=digest)
        with self.assertRaises(ValueError):
            self.convert(source, ple_dtype="fp8", manifest_sha256=digest)
        stray = self.view / "model.safetensors"
        stray.symlink_to(CORE)
        with self.assertRaisesRegex(ValueError, "files do not match"):
            self.convert(source, check=True, manifest_sha256=digest)
        stray.unlink()
        path = self.view / CORE
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with self.assertRaises(qwen4_view.PinMismatch):
            self.convert(source, check=True, manifest_sha256=digest)
        self.assertNotEqual(path.read_bytes(), data)

    def test_modified_weights_and_a_rewritten_manifest_cannot_authorize_one_another(self):
        source = self.make_source()
        self.convert(source)
        metadata = self.view / qwen4_convert.MANIFEST
        digest = get_pin(metadata)[0]
        self.convert(source, check=True, manifest_sha256=digest)
        weight = self.view / CORE
        payload = weight.read_bytes()
        weight.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
        manifest = json.loads(metadata.read_text())
        manifest["files"][CORE]["sha256"] = get_pin(weight)[0]
        metadata.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        with self.assertRaises(qwen4_view.PinMismatch):
            self.convert(source, check=True, manifest_sha256=digest)

    def test_unknown_conversion_cannot_publish_a_new_view(self):
        with self.assertRaises(qwen4_view.PinMismatch):
            self.convert(self.make_source(), manifest_sha256="0" * 64)
        self.assertFalse(self.view.exists())

    def test_mismatched_gate_up_activation_scale_does_not_publish(self):
        self.tensors[f"{EXPERT}.0.up_proj.input_scale"] = ("F32", [], struct.pack("<f", 0.25))
        with self.assertRaisesRegex(ValueError, "input_scale"):
            self.convert(self.make_source())
        self.assertFalse(self.view.exists())
        self.assertEqual(list(self.view.parent.glob(".view-*")), [])

    def test_unmodified_shard_is_copied_independently(self):
        extra = "model-00002-of-00002.safetensors"
        source = self.make_source(extra_shards={extra: {"lm_head.weight": ("BF16", [1], b"\x80\x3f")}})
        self.convert(source)
        original, derived = self.input / extra, self.view / extra
        self.assertFalse(derived.is_symlink())
        self.assertEqual(get_pin(derived), source.shards[extra])
        derived.write_bytes(b"changed")
        self.assertEqual(get_pin(original), source.shards[extra])

    def test_killed_converter_only_reclaims_its_own_interrupted_stage(self):
        source = self.make_source()
        unrelated = self.view.parent / ".view-unrelated"
        unrelated.mkdir(mode=0o700)
        (unrelated / "keep").write_text("mine")
        pid = os.fork()
        if pid == 0:
            try:
                with qwen4_convert.staging(self.view) as stage:
                    (stage / "partial").write_bytes(b"incomplete")
                    os.kill(os.getpid(), signal.SIGKILL)
            finally:
                os._exit(1)
        self.assertEqual(os.waitpid(pid, 0)[1], signal.SIGKILL)
        self.assertEqual(len(list(self.view.parent.rglob("partial"))), 1)
        self.convert(source)
        self.assertFalse(list(self.view.parent.rglob("partial")))
        self.assertEqual((unrelated / "keep").read_text(), "mine")
        self.assertEqual(read_tensor(self.view, self.other), self.tensors[self.other])

    def test_concurrent_build_never_removes_a_live_stage(self):
        source = self.make_source()
        with qwen4_convert.staging(self.view) as stage:
            part = stage / "partial"
            part.write_bytes(b"in flight")
            with self.assertRaisesRegex(ValueError, "in progress"):
                self.convert(source)
            self.assertEqual(part.read_bytes(), b"in flight")
        self.assertFalse(self.view.exists())

    def test_concurrent_empty_destination_is_not_replaced(self):
        def convert(stage, config, export, tensors):
            self.view.mkdir()
            return qwen4_convert.convert_chiseled(stage, config, export, tensors)

        with self.assertRaisesRegex(ValueError, "cannot publish"):
            self.convert(self.make_source(convert=convert))
        self.assertEqual(list(self.view.iterdir()), [])
        self.assertEqual(list(self.view.parent.glob(".view-*")), [])

    def test_never_writes_into_input_snapshot(self):
        source = self.make_source()
        self.view = self.input / "export"
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            self.convert(source)
        self.assertFalse(self.view.exists())

    def test_tampered_pinned_metadata_does_not_publish(self):
        source = self.make_source()
        (self.input / "tokenizer-compat/tokenizer.json").write_text("{}")
        with self.assertRaises(qwen4_view.PinMismatch):
            self.convert(source)
        self.assertFalse(self.view.exists())


if __name__ == "__main__":
    unittest.main()
