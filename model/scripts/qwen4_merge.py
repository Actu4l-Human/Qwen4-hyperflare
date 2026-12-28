#!/usr/bin/env python3
"""Convert the published Agent Merge BF16 GGUF to a native Qwen4 DFlash2 draft."""

import argparse
import hashlib
import json
from math import prod
import os
from pathlib import Path
import stat
import struct
import tempfile

# ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge@12bf66bee23b4d766aff8561c7956492831a5c85
SOURCE_SIZE = 801_484_832
SOURCE_SHA256 = "df2d819aee92d0d92019915e726a922d5c150e88b95cd524b43fc7df08538c9e"
OUTPUT_PINS = {
    "config.json": (1_081, "e211377cc322b6accdc2bd434506fc297f91ec552bb2c31e1d69d5a05dcaaf80"),
    "model.safetensors": (790_326_328, "62d74e59145b6fab4b75f6dbfb94515857c2b7d3e7556d1f318fa18f833fc91a"),
}

ALIGNMENT = 32
BUFFER_SIZE = 1 << 20
F32, BF16 = 0, 30
CONFIG = {
    "architectures": ["DFlash2DraftModel"],
    "model_type": "qwen3",
    "dtype": "bfloat16",
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_hidden_layers": 5,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 248320,
    "max_position_embeddings": 1048576,
    "rms_norm_eps": 1e-6,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "tie_word_embeddings": False,
    "is_causal": True,
    "sliding_window": 2048,
    "use_sliding_window": True,
    "layer_types": ["sliding_attention"] * 5,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                        "partial_rotary_factor": 1.0, "use_fope": False},
    "dflash_config": {
        "block_size": 8, "conv_kernel_size": 2, "conv_group_size": 16,
        "selector_rank": 256, "selector_top_k": 16, "mask_token_id": 248077,
        "target_layer_ids": [19, 23, 27, 31, 35],
    },
}


def expected_metadata():
    c, d = CONFIG, CONFIG["dflash_config"]
    return {
        "general.architecture": (8, "dflash"),
        "general.file_type": (4, 32),  # GGUF mostly-BF16 file type
        "dflash.block_count": (4, c["num_hidden_layers"]),
        "dflash.context_length": (4, c["max_position_embeddings"]),
        "dflash.embedding_length": (4, c["hidden_size"]),
        "dflash.feed_forward_length": (4, c["intermediate_size"]),
        "dflash.attention.head_count": (4, c["num_attention_heads"]),
        "dflash.attention.head_count_kv": (4, c["num_key_value_heads"]),
        "dflash.attention.key_length": (4, c["head_dim"]),
        "dflash.attention.value_length": (4, c["head_dim"]),
        "dflash.attention.causal": (7, c["is_causal"]),
        "dflash.attention.sliding_window": (4, c["sliding_window"]),
        "dflash.attention.sliding_window_pattern": (9, (7, (True,) * c["num_hidden_layers"])),
        "dflash.attention.layer_norm_rms_epsilon": (6, struct.unpack("<f", struct.pack("<f", c["rms_norm_eps"]))[0]),
        "dflash.rope.freq_base": (6, c["rope_parameters"]["rope_theta"]),
        "dflash.rope.dimension_count": (4, c["head_dim"]),
        "dflash.rope.dimension_sections": (9, (5, (c["head_dim"] // 2, 0, 0, 0))),
        "dflash.block_size": (4, d["block_size"]),
        "dflash.conv_kernel_size": (4, d["conv_kernel_size"]),
        "dflash.conv_group_size": (4, d["conv_group_size"]),
        "dflash.selector_rank": (4, d["selector_rank"]),
        "dflash.selector_top_k": (4, d["selector_top_k"]),
        "dflash.logit_scale": (6, 1.0),
        # GGUF references the layer output as the input to the next layer.
        "dflash.target_layers": (9, (5, tuple(layer + 1 for layer in d["target_layer_ids"]))),
        "tokenizer.ggml.mask_token_id": (4, d["mask_token_id"]),
    }


def expected_tensors():
    c, d = CONFIG, CONFIG["dflash_config"]
    h, i, head = c["hidden_size"], c["intermediate_size"], c["head_dim"]
    q, kv = c["num_attention_heads"] * head, c["num_key_value_heads"] * head
    taps, rank = d["conv_kernel_size"], d["selector_rank"]
    conv_channels = 2 * taps * (h // d["conv_group_size"])
    return {
        "fc.weight": ("fc.weight", (h, h * len(d["target_layer_ids"])), BF16),
        "enc.output_norm.weight": ("hidden_norm.weight", (h,), F32),
        "output_norm.weight": ("norm.weight", (h,), F32),
        "selector_hidden.weight": ("candidate_selector.hidden_projection.weight", (rank, h), BF16),
        "selector_predecessor.weight": ("candidate_selector.predecessor_codebook", (c["vocab_size"], rank), BF16),
        "selector_successor.weight": ("candidate_selector.successor_codebook", (c["vocab_size"], rank), BF16),
        **{f"blk.{layer}.{gguf}": (f"layers.{layer}.{native}", shape, dtype)
           for layer in range(c["num_hidden_layers"])
           for gguf, native, shape, dtype in (
                ("attn_q.weight", "self_attn.q_proj.weight", (q, h), BF16),
                ("attn_k.weight", "self_attn.k_proj.weight", (kv, h), BF16),
                ("attn_v.weight", "self_attn.v_proj.weight", (kv, h), BF16),
                ("attn_output.weight", "self_attn.o_proj.weight", (h, q), BF16),
                ("attn_q_norm.weight", "self_attn.q_norm.weight", (head,), F32),
                ("attn_k_norm.weight", "self_attn.k_norm.weight", (head,), F32),
                ("attn_norm.weight", "input_layernorm.weight", (h,), F32),
                ("ffn_norm.weight", "post_attention_layernorm.weight", (h,), F32),
                ("ffn_gate.weight", "mlp.gate_proj.weight", (i, h), BF16),
                ("ffn_up.weight", "mlp.up_proj.weight", (i, h), BF16),
                ("ffn_down.weight", "mlp.down_proj.weight", (h, i), BF16),
                ("attn_conv_base", "attention_conv.base_kernel", (2, taps, h), F32),
                ("attn_conv_proj.weight", "attention_conv.kernel_projection.weight", (conv_channels, h), BF16),
                ("ffn_conv_base", "mlp_conv.base_kernel", (2, taps, h), F32),
                ("ffn_conv_proj.weight", "mlp_conv.kernel_projection.weight", (conv_channels, h), BF16),
           )},
    }


_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_layout(source, schema, required_metadata):
    """Validate GGUF v3 descriptors without allocating tokenizer arrays."""
    file_size = source.seek(0, os.SEEK_END)
    source.seek(0)
    limit = min(file_size, 16 << 20)

    def raw(size, *, skip=False):
        if source.tell() + size > limit:
            raise ValueError("truncated or oversized GGUF header")
        return source.seek(size, os.SEEK_CUR) if skip else source.read(size)

    def fields(fmt):
        return struct.unpack("<" + fmt, raw(struct.calcsize("<" + fmt)))

    def string(*, skip=False):
        size, = fields("Q")
        if not skip and size > 1024:
            raise ValueError("oversized GGUF name or string metadata")
        data = raw(size, skip=skip)
        return None if skip else data.decode("utf-8")

    magic, version, tensor_count, metadata_count = fields("4sIQQ")
    if (magic, version) != (b"GGUF", 3) or tensor_count != len(schema) or metadata_count > 128:
        raise ValueError("invalid GGUF v3 header or tensor count")
    seen = set()
    for _ in range(metadata_count):
        key = string()
        tag, = fields("I")
        if key in seen:
            raise ValueError(f"duplicate GGUF metadata: {key}")
        seen.add(key)
        expected = required_metadata.get(key)
        skip = expected is None and key != "general.alignment"
        if tag == 9:
            element, count = fields("IQ")
            if count > 1_000_000 or (not skip and count > 32):
                raise ValueError(f"oversized GGUF array: {key}")
            if element == 8 and skip:
                for _ in range(count):
                    string(skip=True)
                continue
            if element not in _SCALARS:
                raise ValueError(f"unsupported GGUF array type: {key}")
            fmt = f"{count}{_SCALARS[element]}"
            if skip:
                raw(struct.calcsize("<" + fmt), skip=True)
                continue
            value = element, fields(fmt)
        elif tag == 8:
            value = string(skip=skip)
        elif tag in _SCALARS:
            value, = fields(_SCALARS[tag])
        else:
            raise ValueError(f"unsupported GGUF metadata type: {key}")
        if (expected is not None and (tag, value) != expected) or (
                key == "general.alignment" and (tag, value) != (4, ALIGNMENT)):
            raise ValueError(f"unexpected GGUF metadata: {key}")
    if missing := required_metadata.keys() - seen:
        raise ValueError(f"missing GGUF metadata: {', '.join(sorted(missing))}")

    descriptors = {}
    for _ in range(tensor_count):
        key = string()
        if key not in schema or key in descriptors:
            raise ValueError(f"unexpected or duplicate GGUF tensor: {key}")
        native, shape, expected_type = schema[key]
        ndim, = fields("I")
        # GGUF describes axes fastest-first; its payload rows need no transpose.
        if ndim != len(shape) or fields(f"{ndim}Q")[::-1] != shape:
            raise ValueError(f"{key}: unexpected GGUF shape")
        ggml_type, offset = fields("IQ")
        if ggml_type != expected_type or offset % ALIGNMENT:
            raise ValueError(f"{key}: unexpected GGUF tensor type or alignment")
        count = prod(shape)
        descriptors[key] = (native, shape, ggml_type, offset, count)

    base = (source.tell() + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    end = 0
    for _, _, dtype, offset, count in sorted(descriptors.values(), key=lambda entry: entry[3]):
        if offset < end:
            raise ValueError("GGUF tensors overlap")
        end = offset + count * (4 if dtype == F32 else 2)
        if base + end > file_size:
            raise ValueError("GGUF tensor exceeds file size")
    if base + end != file_size:
        raise ValueError("unexpected data at end of GGUF")
    return base, sorted(descriptors.values())


def write_weights(source, output, schema, required_metadata):
    base, descriptors = read_layout(source, schema, required_metadata)
    header = {}
    end = 0
    for name, shape, _, _, count in descriptors:
        start, end = end, end + 2 * count
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}
    encoded = json.dumps(header, separators=(",", ":")).encode("ascii")
    encoded += b" " * (-len(encoded) % 8)
    output.write(struct.pack("<Q", len(encoded)))
    output.write(encoded)
    for name, _, dtype, offset, count in descriptors:
        source.seek(base + offset)
        if dtype == F32:
            # GGUF keeps the small normalization and conv-base tensors in F32;
            # native DFlash2 requires BF16. Preserve signed zero and ties-to-even.
            blob = source.read(4 * count)
            if len(blob) != 4 * count:
                raise ValueError(f"{name}: unexpected end of GGUF tensor")
            rounded = bytearray(2 * count)
            for i, (word,) in enumerate(struct.iter_unpack("<I", blob)):
                if word & 0x7f800000 == 0x7f800000:
                    raise ValueError(f"{name}: non-finite F32 weight")
                struct.pack_into("<H", rounded, 2 * i, (word + 0x7fff + ((word >> 16) & 1)) >> 16)
            output.write(rounded)
        else:
            remaining = 2 * count
            while remaining:
                block = source.read(min(remaining, BUFFER_SIZE))
                if not block:
                    raise ValueError(f"{name}: unexpected end of GGUF tensor")
                output.write(block)
                remaining -= len(block)


def check_output(directory):
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError(f"expected a prepared Agent Merge directory: {directory}")
    for name in ("manifest.json", "model.safetensors.index.json"):
        path = directory / name
        if path.exists() or path.is_symlink():
            raise ValueError(f"unexpected {name} in {directory}")
    for name, (size, digest) in OUTPUT_PINS.items():
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"expected a regular file: {path}")
        with path.open("rb") as source:
            if os.fstat(source.fileno()).st_size != size or hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"{path}: SHA-256 mismatch")


def convert(gguf, directory):
    if directory.exists() or directory.is_symlink():
        check_output(directory)
        return
    with gguf.open("rb") as source:
        info = os.fstat(source.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_size != SOURCE_SIZE
                or hashlib.file_digest(source, "sha256").hexdigest() != SOURCE_SHA256):
            raise ValueError("input is not the pinned published BF16 GGUF")
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".agent-merge-", dir=directory.parent) as temp:
            staging = Path(temp)
            with (staging / "model.safetensors").open("wb") as output:
                write_weights(source, output, expected_tensors(), expected_metadata())
            (staging / "config.json").write_bytes(encode_config())
            check_output(staging)
            if not directory.exists() and not directory.is_symlink():
                try:
                    staging.rename(directory)
                    return
                except OSError:
                    if not directory.exists():
                        raise
            # A concurrent run may have published the same verified result.
            check_output(directory)


def encode_config():
    return (json.dumps(CONFIG, sort_keys=True, indent=2) + "\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                    usage="%(prog)s INPUT.gguf OUTPUT_DIRECTORY | %(prog)s --check OUTPUT_DIRECTORY")
    parser.add_argument("--check", action="store_true", help="verify an existing output without an input GGUF")
    parser.add_argument("paths", type=Path, metavar="PATH", nargs="+")
    args = parser.parse_args()
    if len(args.paths) != (1 if args.check else 2):
        parser.error("expected one path with --check, or an input GGUF and output directory")
    try:
        if args.check:
            check_output(args.paths[0])
        else:
            convert(*args.paths)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
