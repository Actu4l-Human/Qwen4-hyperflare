#!/usr/bin/env python3
"""Expose a verified Eidonix hybrid checkpoint as a data-only Ignition view.

Exit status: 0 verified; 1 absent/incomplete; 2 invalid input or view;
3 a present checkpoint file failed its pin (do not fetch over it).
"""
import argparse
import json
import math
import os
import stat
import struct
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

if __name__ == "__main__":
    # Isolated Python (-I) does not include the trusted script directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen4_convert import PLE_PLANES, PLE_ROWS, PLE_WIDTH, read_header, read_pinned
from qwen4_view import EXPERT, GEOMETRY as QWEN4_GEOMETRY, INDEX, PLE, IncompleteCheckpoint, PinMismatch, Pins, verify_pins

REPOSITORY = "eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid"
REVISION = "4590c68c1b492faeb5385458e517aa9746225192"
# SHA-256 and size of the publisher's files at this exact revision, not cache blob IDs.
PINS = Pins({
    "custom-dense-bf16-restored.safetensors": ("365e7f744d76d31f80572d8cf3e734e35bff334778e322f0f501cad15a6f704c", 281808984),
    "custom-dense-mxfp8-0005.safetensors": ("bc79e0774064d4693ad18f7148946e4441d9bcb3db2053a410bf788aca586c2e", 1307828672),
    "custom-kept-0000.safetensors": ("5a8b3e3087550d3401b77206abca86ce4d2aec5dc38c0c4999f4c20431537384", 4147175656),
    "custom-kept-0001.safetensors": ("c488016e986aa40254bbd95bb2eb687ef61ec184570ae64c5e096130a0276159", 4298758780),
    "custom-kept-0002.safetensors": ("3e11a90f4bab247d05986905d449301cbc62c2cac28d0f911e7791e7f6cf0281", 4299075912),
    "custom-kept-0003.safetensors": ("8a205b489aa8fdebf645a61fd651c6a501f8db24924bd1783854ae572984f8dc", 5320484860),
    "custom-kept-0004.safetensors": ("df2d060fda94a1fe046a549b7eca8565d6a1d16f05e9da18dcb8deaeb1b327a6", 72986368),
    "custom-moe-l01-mxfp8-0006.safetensors": ("58a6d892accd4c1963ca4580c92d8e9976eb9984a40e742617450aff81eaff4f", 830686368),
    "custom-moe-l04-mxfp8-0007.safetensors": ("c53f64dd39114cd8ebb621a9334db287a4032138f4d5810a3e2fd9da2193435c", 830686368),
    "custom-moe-l05-mxfp8-0008.safetensors": ("9af0f94e0c14e4299e03e2f23a3b5297a29641cf25747dc087b832747f3919b5", 830686368),
    "custom-moe-l06-mxfp8-0009.safetensors": ("0f2913eb6e7c94138d9287065204df9e6549d6e4ea837d6867730b65e1b03bb2", 830686368),
    "custom-moe-l08-mxfp8-0010.safetensors": ("b26f99ea94d12a2b531f978f14656ea97278b966be412726cc55ea3f4d2480ed", 830686368),
    "custom-moe-l10-mxfp8-0011.safetensors": ("fb9b6cd2197c078f34360f2c0398494a07670a63b9427303d3d66746936cdd70", 830687904),
    "custom-moe-l11-mxfp8-0012.safetensors": ("e6cc2ad12cc99ab522d0f8cb4dd545bab66e50564309c9ac97de8486539e8f8b", 830687904),
    "custom-moe-l12-mxfp8-0013.safetensors": ("164db55167d2478463f36a1a80bcaef1a6a4af7948debd9fc1e8b8528fe47e90", 830687904),
    "custom-moe-l13-mxfp8-0014.safetensors": ("94be5158ba1c9cf2884f4dd6648b9409e21c248cd1b70ebdcce0da8afc2361ff", 830687904),
    "custom-moe-l14-mxfp8-0015.safetensors": ("1fe2f526ea7f64be548f8b4ae30761ee6b9442c55190468b037a2c25b83be271", 830687904),
    "custom-moe-l15-mxfp8-0016.safetensors": ("5da3b8e901b37e62c242f0029052c57e8a551ebbe05c08ba2d4a6cf99c825f1e", 830687904),
    "custom-moe-l16-mxfp8-0017.safetensors": ("a36dcf1c101de3dfd9f460a3c5bdfd7a5c63b86a5cbf2f2eec89ea2451423dc4", 830687904),
    "custom-ple-nvfp4-0018.safetensors": ("cfa85bb633747ad759cb52309191fe980ede2f23e1c84ee6d6cd574b646683c7", 3240084252),
    "custom-ple-nvfp4-0019.safetensors": ("c925283078d69f6638cb8e30c8bc0dd5a155ad9e1c1f15c242bafedcaa4adab3", 3240084136),
    "custom-ple-nvfp4-0020.safetensors": ("cbf6aecb826b6ac106785c5069568bf1dfae036045b295774310cb890495e2a2", 3240084152),
    "custom-ple-nvfp4-0021.safetensors": ("fdbc07a7b05c60814b2f44d6b1cf0e0e2be9c800b6604619f48cbe2213ac7ac6", 1800046768),
}, {
    "config.json": ("94b95a36154fba89cefa54e46672a199c888251930e0234ec56244cbcbf3d1ce", 85667),
    "generation_config.json": ("1580cfd94bd7542aff2e93bff1addca01d4cda5c2b1bfba637bf7741afde0212", 214),
    "hf_quant_config.json": ("0ef8db1e780b7725e7defcd771b9e5a02b22d667c7b39515a0ca1c8fcf2c380d", 39796),
    INDEX: ("8ca0be8d0793a8c51b1bc4e305970b458c93b999d0622334d8841b9728c46e8c", 11440317),
    "preprocessor_config.json": ("87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b", 476),
    "tokenizer-compat/chat_template.jinja": ("33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0", 11897),
    "tokenizer-compat/tokenizer.json": ("acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e", 13305274),
    "tokenizer-compat/tokenizer_config.json": ("316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9", 8645),
})
MXFP8_LAYERS = frozenset((1, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16))
GEOMETRY = {**QWEN4_GEOMETRY, "vocab_size": 248320}
NVFP4 = {"quant_algo": "NVFP4", "group_size": 16}
MXFP8 = {"quant_algo": "MXFP8", "group_size": 32}
SIDECAR = "hf_quant_config.json"


def read_metadata(snapshot, pins):
    config = json.loads(read_pinned(snapshot / "config.json", pins.assets["config.json"]))
    if config.get("model_type") != "qwen4_moe" or config.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise ValueError("config.json: expected Qwen4MoeForConditionalGeneration")
    text = config["text_config"]
    for name, expected in {**GEOMETRY, "ple_embedding_dtype": "nvfp4"}.items():
        if text.get(name) != expected:
            raise ValueError(f"config.json: text_config.{name} must be {expected}")
    quant = config["quantization_config"]
    if (quant.get("quant_method") != "modelopt" or quant.get("quant_algo") != "MIXED_PRECISION"
            or quant.get("kv_cache_scheme") != {"dynamic": False, "num_bits": 8, "type": "float"}):
        raise ValueError("config.json: expected mixed ModelOpt precision with calibrated FP8 KV")
    layers = quant["quantized_layers"]
    for i in range(GEOMETRY["num_hidden_layers"]):
        prefix = EXPERT.format(i)
        expected = MXFP8 if i in MXFP8_LAYERS else NVFP4
        if layers.get(prefix) != expected:
            raise ValueError(f"config.json: {prefix} must use {expected['quant_algo']}")
    if layers.get(PLE) != NVFP4:
        raise ValueError(f"config.json: {PLE} must use group-16 NVFP4")
    export = json.loads(read_pinned(snapshot / SIDECAR, pins.assets[SIDECAR]))
    if (export["producer"].get("name") != "modelopt"
            or export["quantization"].get("kv_cache_quant_algo") != "FP8"):
        raise ValueError(f"{SIDECAR}: expected ModelOpt with FP8 KV")
    # The published sidecar describes the pre-hybrid checkpoint. Preserve the
    # calibration summary, but trust the pinned config plus the tensor headers.
    export["quantization"].update(quant_algo="MIXED_PRECISION", quantized_layers=layers)
    return (json.dumps(export, sort_keys=True, separators=(",", ":")) + "\n").encode()


def expected_tensors():
    hidden, local = GEOMETRY["hidden_size"], GEOMETRY["moe_intermediate_size"]
    experts = GEOMETRY["num_experts"]
    for layer in range(GEOMETRY["num_hidden_layers"]):
        mxfp8 = layer in MXFP8_LAYERS
        for expert in range(experts):
            for proj, rows, columns in (("gate_proj", local, hidden), ("up_proj", local, hidden),
                                        ("down_proj", hidden, local)):
                root = f"{EXPERT.format(layer)}.{expert}.{proj}"
                if mxfp8:
                    yield f"{root}.weight", "F8_E4M3", (rows, columns)
                    yield f"{root}.weight_scale", "U8", (rows, columns // 32)
                else:
                    yield f"{root}.weight", "U8", (rows, columns // 2)
                    yield f"{root}.weight_scale", "F8_E4M3", (rows, columns // 16)
                    yield f"{root}.weight_scale_2", "F32", ()
                    yield f"{root}.input_scale", "F32", ()
        if layer % 4 == 3:
            for proj in ("k", "v"):
                yield f"model.language_model.layers.{layer}.self_attn.{proj}_proj.{proj}_scale", "F32", ()
    for i in range(PLE_PLANES):
        yield f"{PLE}.shard_{i}.weight", "U8", (PLE_ROWS, PLE_WIDTH // 2)
        yield f"{PLE}.shard_{i}.weight_scale", "F8_E4M3", (PLE_ROWS, PLE_WIDTH // 16)
    yield f"{PLE}.weight_scale_2", "F32", (1,)
    yield "mtp.layers.0.mlp.experts.gate_up_proj", "BF16", (experts, 2 * local, hidden)
    yield "mtp.layers.0.mlp.experts.down_proj", "BF16", (experts, hidden, local)
    yield "lm_head.weight", "BF16", (GEOMETRY["vocab_size"], hidden)


def validate_storage(snapshot, pins):
    mapping = json.loads(read_pinned(snapshot / INDEX, pins.assets[INDEX]))["weight_map"]
    index = defaultdict(set)
    for name, shard in mapping.items():
        if shard not in pins.shards:
            raise ValueError(f"{INDEX}: unpinned shard {shard!r}")
        index[shard].add(name)
    if index.keys() != pins.shards.keys():
        raise ValueError(f"{INDEX}: shard set does not match the pinned Eidonix checkpoint")
    expected = defaultdict(dict)
    for name, dtype, shape in expected_tensors():
        if name not in mapping:
            raise ValueError(f"{INDEX}: missing tensor {name}")
        expected[mapping[name]][name] = dtype, shape
    for shard, names in index.items():
        path = snapshot / shard
        tensors = read_header(path)
        if tensors.keys() != names:
            raise ValueError(f"{path}: tensor header and index disagree")
        with path.open("rb") as file:
            for name, (dtype, shape) in expected[shard].items():
                tensor = tensors[name]
                if tensor.dtype != dtype or tensor.shape != shape:
                    raise ValueError(f"{name}: expected {dtype} {shape}, got {tensor.dtype} {tensor.shape}")
                if name.endswith((".k_scale", ".v_scale")) or name == f"{PLE}.weight_scale_2":
                    file.seek(tensor.offset)
                    (scale,) = struct.unpack("<f", file.read(4))
                    if not math.isfinite(scale) or scale <= 0:
                        raise ValueError(f"{name}: scale must be finite and positive")


def prepare_view(snapshot, view, pins, sidecar, *, check):
    links = {Path(name).name: Path(os.path.relpath(snapshot / name, view))
             for name in (*pins.shards, *pins.assets) if name != SIDECAR}
    if view.is_symlink() or view.exists():
        metadata = view / SIDECAR
        if (not view.is_dir() or view.is_symlink()
                or {p.name for p in view.iterdir()} != links.keys() | {SIDECAR}
                or any(not (view / name).is_symlink() or (view / name).readlink() != link
                       for name, link in links.items())
                or not stat.S_ISREG(metadata.lstat().st_mode)
                or metadata.stat().st_size != len(sidecar) or metadata.read_bytes() != sidecar):
            raise ValueError(f"{view}: existing Eidonix view disagrees with the source; choose a fresh view path")
    else:
        if check:
            raise IncompleteCheckpoint(f"{view}: missing checkpoint view; run scripts/prepare.sh")
        view.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=view.parent) as temporary:
            stage = Path(temporary) / "view"
            stage.mkdir()
            for name, link in links.items():
                (stage / name).symlink_to(link)
            (stage / SIDECAR).write_bytes(sidecar)
            stage.rename(view)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, help="private directory for shard integrity receipts")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-files", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--snapshot-only", action="store_true")
    parser.add_argument("paths", type=Path, nargs="*")
    args = parser.parse_args(argv)
    if len(args.paths) != (0 if args.list_files else 1 if args.snapshot_only else 2):
        parser.error("expected SNAPSHOT VIEW, --snapshot-only SNAPSHOT or --list-files")
    if args.list_files:
        print(*PINS.assets, *PINS.shards, sep="\n")
        return 0
    snapshot = args.paths[0].absolute()
    try:
        verify_pins(snapshot, args.state, PINS)
        sidecar = read_metadata(snapshot, PINS)
        validate_storage(snapshot, PINS)
        if not args.snapshot_only:
            view = args.paths[1].absolute()
            prepare_view(snapshot, view, PINS, sidecar, check=args.check)
            print(f"Qwen4 Eidonix hybrid checkpoint verified: {view}")
    except PinMismatch as exc:
        print(f"Qwen4 Eidonix checkpoint: {exc}; move the file aside before fetching again", file=sys.stderr)
        return 3
    except IncompleteCheckpoint as exc:
        print(f"Qwen4 Eidonix checkpoint: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, AttributeError, KeyError, struct.error) as exc:
        print(f"Qwen4 Eidonix checkpoint: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
