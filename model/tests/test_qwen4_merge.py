#!/usr/bin/env python3
"""Offline regressions for converting the pinned DFlash2 GGUF."""
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "model" / "scripts"
SCRIPT = SCRIPTS / "qwen4_merge.py"
sys.path.insert(0, str(SCRIPTS))


def gguf(tensors, metadata=()):
    """A GGUF v3 with explicit (name, GGML shape, type, offset, bytes) records."""
    def string(text):
        encoded = text.encode()
        return struct.pack("<Q", len(encoded)) + encoded

    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)))
    for key, tag, value in metadata:
        header += string(key) + struct.pack("<I", tag) + value
    for name, shape, ggml_type, offset, _ in tensors:
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack(f"<{len(shape)}QIQ", *shape, ggml_type, offset)
    header += bytes(-len(header) % 32)
    data = bytearray(max(offset + len(payload) for _, _, _, offset, payload in tensors))
    for _, _, _, offset, payload in tensors:
        data[offset:offset + len(payload)] = payload
    return bytes(header + data)


class MergeCliTest(unittest.TestCase):
    def test_cli_never_publishes_unpinned_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "merge.gguf", Path(tmp) / "output"
            source.write_bytes(b"unverified model")
            result = subprocess.run([sys.executable, "-B", str(SCRIPT), str(source), str(output)],
                                    capture_output=True, text=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("published BF16 GGUF", result.stderr)
            self.assertFalse(output.exists())


class MergeFormatTest(unittest.TestCase):
    def test_conversion_checks_staged_outputs_before_publishing(self):
        import qwen4_merge as merge

        trusted = gguf([("norm", (1,), 0, 0, bytes.fromhex("0000803f"))])
        header = b'{"norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}'
        header += b" " * (-len(header) % 8)
        weights = struct.pack("<Q", len(header)) + header + bytes.fromhex("803f")
        config = b'{}\n'
        pins = {name: (len(data), hashlib.sha256(data).hexdigest())
                for name, data in (("config.json", config), ("model.safetensors", weights))}
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "merge.gguf", Path(tmp) / "output"
            source.write_bytes(trusted)
            with (patch.object(merge, "SOURCE_SIZE", len(trusted)),
                  patch.object(merge, "SOURCE_SHA256", hashlib.sha256(trusted).hexdigest()),
                  patch.object(merge, "CONFIG", {}),
                  patch.object(merge, "expected_metadata", return_value={}),
                  patch.object(merge, "expected_tensors", return_value={"norm": ("norm.weight", (1,), 0)}),
                  patch.object(merge, "OUTPUT_PINS", pins)):
                with patch.dict(pins, {"config.json": (len(config), "0" * 64)}):
                    with self.assertRaisesRegex(ValueError, "config.json: SHA-256 mismatch"):
                        merge.convert(source, output)
                self.assertFalse(output.exists())
                merge.convert(source, output)
                self.assertEqual((output / "model.safetensors").read_bytes(), weights)
                source.unlink()
                merge.convert(source, output)
                self.assertEqual((output / "config.json").read_bytes(), config)

    def test_same_size_payload_tampering_stops_before_writing(self):
        import qwen4_merge as merge

        trusted = gguf([("norm", (1,), 0, 0, bytes.fromhex("0000803f"))])
        tampered = trusted[:-1] + b"\x7f"
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "merge.gguf", Path(tmp) / "output"
            source.write_bytes(tampered)
            with (patch.object(merge, "SOURCE_SIZE", len(trusted)),
                  patch.object(merge, "SOURCE_SHA256", hashlib.sha256(trusted).hexdigest())):
                with self.assertRaisesRegex(ValueError, "published BF16 GGUF"):
                    merge.convert(source, output)
            self.assertFalse(output.exists())

    def test_gguf_axes_and_payload_preserve_signed_bf16_bits(self):
        import qwen4_merge as merge

        # GGUF lists fastest-first dimensions. Neither matrix order nor raw BF16
        # words should change; norm bytes must narrow from F32, retaining -0.
        source = io.BytesIO(gguf([
            ("norm", (2,), 0, 0, bytes.fromhex("0000803f00000080")),
            ("ffn", (3, 2), 30, 32, bytes.fromhex("803f00c040408040a040c040")),
        ]))
        schema = {"ffn": ("linear.weight", (2, 3), 30), "norm": ("norm.weight", (2,), 0)}
        output = io.BytesIO()
        # The real writer also emits the safetensors header and aligns it to 8 bytes.
        merge.write_weights(source, output, schema, {})
        blob = output.getvalue()
        length, = struct.unpack_from("<Q", blob)
        self.assertEqual(length % 8, 0)
        header = json.loads(blob[8:8 + length])
        self.assertEqual(header, {
            "linear.weight": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
            "norm.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [12, 16]},
        })
        self.assertEqual(blob[8 + length:].hex(), "803f00c040408040a040c040803f0080")

    def test_f32_payload_rounds_to_nearest_even(self):
        import qwen4_merge as merge

        # Just below, exactly at, and just above a half ULP; odd tie must round
        # up, even tie down. The same rounding rule applies to a negative tie.
        floats = struct.pack("<6I", 0x3f807fff, 0x3f808000, 0x3f808001, 0x3f818000, 0xbf818000, 0x80000000)
        source = io.BytesIO(gguf([("norm", (6,), 0, 0, floats)]))
        output = io.BytesIO()
        merge.write_weights(source, output, {"norm": ("norm.weight", (6,), 0)}, {})
        self.assertTrue(output.getvalue().endswith(bytes.fromhex("803f803f813f823f82bf0080")))

    def test_non_finite_float_is_rejected(self):
        import qwen4_merge as merge

        source = io.BytesIO(gguf([("norm", (1,), 0, 0, bytes.fromhex("0100807f"))]))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            merge.write_weights(source, io.BytesIO(), {"norm": ("norm.weight", (1,), 0)}, {})

    def test_rejects_mismatched_geometry_and_overlapping_payloads(self):
        import qwen4_merge as merge

        for shape, second_offset, diagnostic in [((2, 3), 32, "shape"), ((3, 2), 0, "overlap")]:
            with self.subTest(shape=shape, second_offset=second_offset):
                source = io.BytesIO(gguf([
                    ("first", shape, 30, 0, bytes(12)),
                    ("second", (2,), 30, second_offset, bytes(4)),
                ]))
                schema = {"first": ("first.weight", (2, 3), 30), "second": ("second.weight", (2,), 30)}
                with self.assertRaisesRegex(ValueError, diagnostic):
                    merge.write_weights(source, io.BytesIO(), schema, {})

    def test_rejects_gguf_with_wrong_feature_taps(self):
        import qwen4_merge as merge

        # Raw GGUF has one-based features (e.g., 20), unlike the native config.
        metadata = [("dflash.target_layers", 9, struct.pack("<IQIIIII", 5, 5, 19, 23, 27, 31, 35))]
        source = io.BytesIO(gguf([("norm", (1,), 0, 0, bytes(4))], metadata))
        with self.assertRaisesRegex(ValueError, "dflash.target_layers"):
            merge.write_weights(source, io.BytesIO(), {"norm": ("norm.weight", (1,), 0)},
                                {"dflash.target_layers": (9, (5, (20, 24, 28, 32, 36)))})

    def test_existing_output_must_match_both_pins_and_single_file_layout(self):
        import qwen4_merge as merge

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            config, weights = output / "config.json", output / "model.safetensors"
            config.write_bytes(b"config")
            weights.write_bytes(b"weights")
            pins = {path.name: (len(body), hashlib.sha256(body).hexdigest())
                    for path, body in ((config, b"config"), (weights, b"weights"))}
            with patch.object(merge, "OUTPUT_PINS", pins):
                merge.check_output(output)
                weights.write_bytes(b"altered")
                with self.assertRaisesRegex(ValueError, "model.safetensors: SHA-256 mismatch"):
                    merge.check_output(output)
                weights.write_bytes(b"weights")
                (output / "model.safetensors.index.json").symlink_to(output / "missing")
                with self.assertRaisesRegex(ValueError, "unexpected model.safetensors.index.json"):
                    merge.check_output(output)


if __name__ == "__main__":
    unittest.main()
