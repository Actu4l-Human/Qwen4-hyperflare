#!/usr/bin/env python3
"""Exercise the Qwen4 view CLI with small, isolated snapshot fixtures."""
import hashlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "model" / "scripts" / "qwen4_view.py"


def load_validator():
    """The real validator, unmodified: its DEFAULT_CHECKPOINT is the recipe's, so the tests follow the recipe."""
    spec = importlib.util.spec_from_file_location("qwen4_view_reference", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VALIDATOR = load_validator()
DEFAULT, OTHER = VALIDATOR.DEFAULT_CHECKPOINT, next(n for n in VALIDATOR.MANIFESTS if n != VALIDATOR.DEFAULT_CHECKPOINT)
EXPERTS = "model.language_model.layers.0.mlp.experts"
PLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
INDEX = "model.safetensors.index.json"
# Only the large dimensions change in this fixture. Keep real byte ranges and the gate-projection layout.
SMALL = {
    f"{PLE}.shard_0.weight": ("F8_E4M3", [12, 128]),
    "mtp.layers.0.mlp.experts.gate_up_proj": ("BF16", [2, 16, 32]),
    "mtp.layers.0.mlp.experts.down_proj": ("BF16", [2, 32, 8]),
}


def put_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def make_shard(path, tensors):
    sizes = {"U8": 1, "F8_E4M3": 1, "BF16": 2, "F32": 4}
    header, offset = {}, 0
    for key, (dtype, shape) in tensors.items():
        size = sizes[dtype]
        for n in shape:
            size *= n
        header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    data = json.dumps(header).encode()
    with path.open("wb") as file:
        file.write(struct.pack("<Q", len(data)) + data)
        file.truncate(file.tell() + offset)


class CheckpointView(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.snapshot = root / "hf" / "snapshot"
        self.compat = self.snapshot / "tokenizer-compat"
        self.compat.mkdir(parents=True)
        self.view = root / "hf" / "view"
        self.shard = self.snapshot / "model-00001-of-00001.safetensors"
        layers = {f"model.language_model.layers.{i}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
                  for i in range(40)}
        layers[PLE] = {"quant_algo": "FP8"}
        q = {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}
        self.config = {
            "model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {"hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256,
                            "num_experts_per_tok": 8, "moe_intermediate_size": 512},
            "quantization_config": {"quant_method": "modelopt", **q},
        }
        put_json(self.snapshot / "config.json", self.config)
        put_json(self.snapshot / "hf_quant_config.json", {"producer": {"name": "modelopt"}, "quantization": q})
        put_json(self.snapshot / "preprocessor_config.json", {"patch_size": 16})
        put_json(self.snapshot / "generation_config.json", {"temperature": 1.0})
        put_json(self.snapshot / "tokenizer_config.json", {"tokenizer_class": "Qwen4Tokenizer"})
        put_json(self.compat / "tokenizer_config.json", {"tokenizer_class": "PreTrainedTokenizerFast"})
        put_json(self.compat / "tokenizer.json", {"model": {"type": "BPE"}})
        (self.compat / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
        self.tensors = {
            f"{EXPERTS}.0.gate_proj.weight": ("U8", [512, 1024]),
            f"{EXPERTS}.0.gate_proj.weight_scale": ("F8_E4M3", [512, 128]),
            f"{EXPERTS}.0.gate_proj.weight_scale_2": ("F32", []),
            f"{EXPERTS}.0.gate_proj.input_scale": ("F32", []),
            f"{PLE}.weight_scale": ("F32", [1]),
            **SMALL,
        }
        make_shard(self.shard, self.tensors)
        put_json(self.snapshot / INDEX, {"weight_map": dict.fromkeys(self.tensors, self.shard.name)})
        self.script = root / "tool" / "qwen4_view.py"
        self.script.parent.mkdir()
        self.state = root / "state"
        self.pin()

    other = OTHER  # the checkpoint that is not the recipe's default
    def pin(self):
        """Test-only CLI driver: import the real validator with a pin for this small checkpoint."""
        data = self.shard.read_bytes()
        self.pins = {self.shard.name: (hashlib.sha256(data).hexdigest(), len(data))}
        self.assets = {}
        for name in ("config.json", "hf_quant_config.json", INDEX, "preprocessor_config.json", "generation_config.json",
                     "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/chat_template.jinja"):
            data = (self.snapshot / name).read_bytes()
            self.assets[name] = (hashlib.sha256(data).hexdigest(), len(data))
        self.script.write_text(f"""import sys
sys.path.insert(0, {str(SCRIPT.parent)!r})
import qwen4_view
# the fixture stands in for whichever manifest the recipe serves by default
qwen4_view.MANIFESTS[{DEFAULT!r}] = qwen4_view.Pins({self.pins!r}, {self.assets!r})
qwen4_view.SAMPLES.update({SMALL!r})
sys.exit(qwen4_view.main(sys.argv[1:]))
""", encoding="utf-8")

    def run_view(self, *args, script=None):
        return subprocess.run([sys.executable, "-I", str(script or self.script), *args],
                              capture_output=True, text=True)

    def invoke(self, *args, script=None):
        return self.run_view(*args, str(self.snapshot), str(self.view), script=script)

    def rejects(self, detail, script=None):
        result = self.invoke(script=script)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(detail, result.stderr)
        self.assertFalse(self.view.exists())

    def flip_payload_byte(self, restore_mtime):
        """Same size, one payload byte changed; optionally with the old mtime put back."""
        before = self.shard.stat()
        with self.shard.open("r+b") as file:
            file.seek(-1, 2)
            file.write(b"\x01")
        if restore_mtime:
            os.utime(self.shard, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(self.shard.stat().st_size, before.st_size)
        if restore_mtime:
            self.assertEqual(self.shard.stat().st_mtime_ns, before.st_mtime_ns)

    def load_module(self):
        spec = importlib.util.spec_from_file_location("qwen4_view_under_test", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.MANIFESTS[DEFAULT] = module.Pins(self.pins, self.assets)
        module.SAMPLES.update(SMALL)
        return module

    def test_ready_view_keeps_snapshot_immutable_and_is_reused(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.view / self.shard.name).resolve(), self.shard)
        self.assertEqual((self.view / INDEX).resolve(), self.snapshot / INDEX)
        self.assertEqual((self.view / "tokenizer_config.json").resolve(), self.compat / "tokenizer_config.json")
        self.assertEqual((self.view / "preprocessor_config.json").resolve(),
                         self.snapshot / "preprocessor_config.json")
        self.assertFalse((self.snapshot / "tokenizer.json").exists())
        inode = self.view.stat().st_ino
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.view.stat().st_ino, inode)

    def test_check_only_refuses_missing_view_without_creating_it(self):
        result = self.invoke("--check")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing checkpoint view", result.stderr)
        self.assertFalse(self.view.exists())

    def test_check_only_accepts_valid_view_but_refuses_substituted_link(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.invoke("--check")
        self.assertEqual(result.returncode, 0, result.stderr)
        config_link = self.view / "config.json"
        config_link.unlink()
        config_link.symlink_to("../snapshot/generation_config.json")
        result = self.invoke("--check")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("does not match", result.stderr)

    def test_rejects_incomplete_shard(self):
        self.shard.unlink()
        self.rejects(self.shard.name)

    def test_rejects_missing_preprocessor_config(self):
        (self.snapshot / "preprocessor_config.json").unlink()
        self.rejects("preprocessor_config.json")

    def test_every_asset_is_hashed_on_warm_start_even_with_same_length_and_mtime(self):
        self.assertEqual(self.invoke("--state", str(self.state)).returncode, 0)
        for name in self.assets:
            with self.subTest(name=name):
                path = self.snapshot / name
                original, before = path.read_bytes(), path.stat()
                damaged = original[:-1] + bytes([original[-1] ^ 1])
                path.write_bytes(damaged)
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
                result = self.invoke("--check", "--state", str(self.state))
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertIn(name, result.stderr)
                self.assertEqual(path.read_bytes(), damaged)
                path.write_bytes(original)

    def test_absent_metadata_can_be_fetched_but_empty_metadata_cannot(self):
        for name in self.assets:
            with self.subTest(name=name):
                path = self.snapshot / name
                original = path.read_bytes()
                path.unlink()
                result = self.run_view("--snapshot-only", str(self.snapshot))
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(name, result.stderr)
                path.touch()
                result = self.invoke()
                self.assertEqual(result.returncode, 3, result.stderr)
                self.assertIn(name, result.stderr)
                self.assertFalse(self.view.exists())
                path.write_bytes(original)

    def test_rejects_wrong_model_shape(self):
        self.config["text_config"]["hidden_size"] = 2560
        put_json(self.snapshot / "config.json", self.config)
        self.pin()  # a pinned but structurally invalid checkpoint must still be rejected
        self.rejects("hidden_size")

    def test_rejects_wrong_quantization(self):
        self.config["quantization_config"]["quant_algo"] = "NVFP4"
        put_json(self.snapshot / "config.json", self.config)
        self.pin()
        self.rejects("MIXED_PRECISION")

    def test_rejects_missing_compat_tokenizer(self):
        (self.compat / "tokenizer.json").unlink()
        self.rejects("tokenizer-compat/tokenizer.json")

    def test_rejects_wrong_expert_layout(self):
        name = f"{EXPERTS}.0.gate_proj.weight_scale"
        self.tensors[name] = ("BF16", [512, 128])
        make_shard(self.shard, self.tensors)
        self.pin()
        self.rejects(name)

    def test_rejects_index_destination_outside_snapshot(self):
        put_json(self.snapshot / INDEX, {"weight_map": {"outside": "../outside.safetensors"}})
        self.pin()
        self.rejects("../outside.safetensors")

    def test_production_validator_refuses_an_unpinned_snapshot(self):
        self.rejects("config.json", script=SCRIPT)

    def test_other_checkpoint_cannot_reuse_a_verified_snapshot_or_marker(self):
        self.assertEqual(self.invoke("--state", self.state).returncode, 0)
        old_link = (self.view / INDEX).readlink()
        for mode in ("--check", "--snapshot-only"):
            args = ("--checkpoint", self.other, "--state", self.state, mode, self.snapshot)
            result = self.run_view(*args, *([self.view] if mode == "--check" else []))
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertIn("config.json", result.stderr)
        self.assertEqual((self.view / INDEX).readlink(), old_link)
        self.assertEqual(self.invoke("--check", "--state", self.state).returncode, 0)

    def test_structurally_valid_index_cannot_substitute_other_shards(self):
        put_json(self.snapshot / INDEX, {"weight_map": dict.fromkeys(self.tensors, "other.safetensors")})
        self.pin()
        self.rejects("not the pinned checkpoint's")

    def test_rejects_a_shard_file_outside_the_index_and_the_pins(self):
        (self.snapshot / "model-00002-of-00001.safetensors").write_bytes(b"x")
        self.rejects("outside the pinned set")

    def test_rejects_same_size_corruption_with_or_without_state_and_restored_mtime(self):
        for restore_mtime in (False, True):
            with self.subTest(restore_mtime=restore_mtime):
                make_shard(self.shard, self.tensors)
                module = self.load_module()
                with patch.object(module.time, "time_ns", return_value=self.shard.stat().st_ctime_ns + module.SETTLE_NS):
                    module.prepare_view(self.snapshot, self.view, pins=module.MANIFESTS[DEFAULT], state=self.state)
                self.flip_payload_byte(restore_mtime)
                for args in (("--state", str(self.state)), ()):
                    for mode in ("--check", "--snapshot-only"):
                        result = (self.run_view(*args, mode, str(self.snapshot)) if mode == "--snapshot-only"
                                  else self.invoke(*args, mode))
                        self.assertEqual(result.returncode, 3, result.stderr)
                        self.assertIn("content is not the pinned shard", result.stderr)
                        self.assertIn("cache was not changed or fetched over", result.stderr)
                self.assertEqual(self.shard.read_bytes()[-1], 1)  # left as found, never repaired here

    def test_changed_during_hash_cannot_seed_a_verified_record(self):
        module = self.load_module()
        real = module.file_hash

        def changing(file, size):
            digest = real(file, size)
            if file.name == str(self.shard):
                self.flip_payload_byte(restore_mtime=True)
            return digest

        with patch.object(module, 'file_hash', changing), self.assertRaisesRegex(module.PinMismatch, 'changed'):
            module.checkpoint_files(self.snapshot, self.state, module.MANIFESTS[DEFAULT])
        self.assertFalse(self.state.exists())

    def test_state_record_skips_rehashing_unchanged_shards_and_stays_private(self):
        module = self.load_module()
        calls = []
        real = module.file_hash
        def counted(file, size):
            if file.name == str(self.shard):
                calls.append(file.name)
            return real(file, size)

        module.file_hash = counted
        args = ["--state", str(self.state), "--snapshot-only", str(self.snapshot)]
        with patch.object(module.time, "time_ns", return_value=self.shard.stat().st_ctime_ns):
            self.assertEqual(module.main(args), 0)
        with patch.object(module.time, "time_ns", return_value=self.shard.stat().st_ctime_ns + module.SETTLE_NS):
            self.assertEqual(module.main(args), 0)
        self.assertEqual(len(calls), 2)  # the first record was too fresh to trust
        self.assertEqual(module.main(args), 0)
        self.assertEqual(len(calls), 2)
        (record,) = (self.state / "qwen4-view").glob("*.json")
        self.assertEqual(record.stat().st_mode & 0o777, 0o600)
        self.assertEqual(record.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(sorted(p.name for p in self.snapshot.iterdir()),
                         sorted(["config.json", "hf_quant_config.json", "preprocessor_config.json", "generation_config.json",
                                 "tokenizer_config.json", "tokenizer-compat", self.shard.name, INDEX]))
        for damage in ("public", "junk", "foreign pins"):
            with self.subTest(damage=damage):
                if damage == "public":
                    record.chmod(0o644)
                elif damage == "junk":
                    record.write_text("{not json")
                    record.chmod(0o600)
                else:
                    data = {"version": 1, "pins": "0" * 64, "snapshot": str(self.snapshot.resolve()), "shards": {}}
                    record.write_text(json.dumps(data))
                    record.chmod(0o600)
                before = len(calls)
                self.assertEqual(module.main(args), 0)
                self.assertEqual(len(calls), before + 1)  # an untrusted record means a full hash, never a refusal


if __name__ == "__main__":
    unittest.main()
