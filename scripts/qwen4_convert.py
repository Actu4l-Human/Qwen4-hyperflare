"""Normalize a pinned Qwen4 A3B checkpoint into an Ignition-compatible, independent export view.

Library only; qwen4_view.py owns the command line. normalize() verifies the pinned input with qwen4_view, converts
into a private staging directory next to VIEW, and publishes it with one rename. Input files are only read. The
published view records every output's SHA-256 in qwen4-normalized.json. The launcher pins this manifest independently
of the cache. Reuse verifies the view (through qwen4_view's private stat record when a state directory is given).

Normalized layout (flat directory): config.json, hf_quant_config.json, model.safetensors.index.json, tokenizer and
preprocessor assets at the root, the converted model shards, and ple-NNNNN-of-00128.safetensors holding one plane of
the n-gram embedding table each. Plane i is
  {PLE}.shard_{i}.weight   BF16 [PLE_ROWS, PLE_WIDTH]      (ple_dtype="bf16"; no scale tensor)
  {PLE}.shard_{i}.weight   F8_E4M3 [PLE_ROWS, PLE_WIDTH]   (ple_dtype="fp8"), with in the first file
  {PLE}.weight_scale       F32 [1]  one positive scalar, exactly BF16-representable: value = fp8 * scale.
The FP8 scale is the smallest BF16 not below max|x| / 448, so no element clips; elements round to nearest even.

A Source supplies pins and convert(stage, config, export, tensors) -> (shards, quantized_layers, ple_planes):
config and export are the parsed pinned config.json and hf_quant_config.json ({} if unpinned) and may be mutated;
tensors maps every source tensor name to a Tensor; the returned shards map output shard names to
{tensor name: Tensor | Generated} and ple_planes are the PLE_PLANES BF16 Tensors in plane order. A returned shard whose
names and Tensors equal a pinned source shard of the same name is copied unchanged and keeps the pinned digest.

FP8 conversion and LoRA merges need torch and numpy (Ignition's Python). Everything else is standard library.
"""
import contextlib
import ctypes
import fcntl
import hashlib
import json
import math
import os
import shutil
import stat
import struct
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

import qwen4_view as qv
from qwen4_view import EXPERT, INDEX, PLE

MANIFEST = "qwen4-normalized.json"
SCHEMA = "qwen4-normalized/1"
PLE_DTYPES = ("bf16", "fp8")
PLE_PLANES = 128
PLE_ROWS = 1250028
PLE_WIDTH = 128
FP8_MAX = 448.0
MAX_HEADER = 100_000_000
MAX_ASSET = 64 << 20
CHUNK = 16 << 20
FICLONE = 0x40049409
DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
               "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
GENERATED = (INDEX, "config.json", "hf_quant_config.json")
# Data-only assets exposed at the view root; tokenizer-compat/ copies win over same-named root files.
ASSET_NAMES = ("preprocessor_config.json", "video_preprocessor_config.json", "generation_config.json",
               "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt")
CHISELED_GEOMETRY = {
    "vocab_size": 248320, "hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256,
    "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "ngram_size": 3, "heads_per_ngram": 8,
    "ple_embed_dim": 2048, "ple_layer_ids": [2],
}


class Tensor(NamedTuple):
    """A tensor stored in a safetensors file: absolute byte offset of its data, row-major."""
    path: Path
    offset: int
    dtype: str
    shape: tuple[int, ...]

    @property
    def nbytes(self):
        return math.prod(self.shape) * DTYPE_BYTES[self.dtype]


class Generated(NamedTuple):
    """A tensor produced on demand; chunks() returns fresh byte chunks totalling nbytes."""
    dtype: str
    shape: tuple[int, ...]
    chunks: Callable[[], Iterable[bytes | memoryview]]

    @property
    def nbytes(self):
        return math.prod(self.shape) * DTYPE_BYTES[self.dtype]


class Source(NamedTuple):
    repo: str
    revision: str
    shards: dict
    assets: dict
    convert: Callable
    # Existing plans use Python's qualified name. Shared converters can retain
    # a published plan identifier even if their implementation is renamed.
    converter_id: str | None = None


def _read_exact(file, buffer):
    view = memoryview(buffer)
    filled = 0
    while filled < len(view):
        count = file.readinto(view[filled:])
        if not count:
            raise ValueError(f"{file.name}: truncated tensor data")
        filled += count


def read_chunks(tensor, size=CHUNK):
    """Yield the tensor's bytes in bounded chunks; the yielded view is reused, consume it before advancing."""
    remaining = tensor.nbytes
    if not remaining:
        return
    buffer = bytearray(min(size, remaining))
    view = memoryview(buffer)
    with tensor.path.open("rb", buffering=0) as file:
        file.seek(tensor.offset)
        while remaining:
            part = view[:min(len(buffer), remaining)]
            _read_exact(file, part)
            remaining -= len(part)
            yield part


def read_header(path):
    """Tensors of one safetensors file; the data must be tightly packed and described exactly."""
    with path.open("rb") as file:
        size = os.fstat(file.fileno()).st_size
        prefix = file.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        length, = struct.unpack("<Q", prefix)
        if not 0 < length <= min(MAX_HEADER, size - 8):
            raise ValueError(f"{path}: invalid safetensors header size")
        try:
            header = json.loads(file.read(length))
        except ValueError as exc:
            raise ValueError(f"{path}: invalid safetensors header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{path}: invalid safetensors header")
    start = 8 + length
    tensors = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype, shape, (first, last) = entry["dtype"], entry["shape"], entry["data_offsets"]
            ok = (dtype in DTYPE_BYTES and isinstance(shape, list) and all(type(n) is int and n >= 0 for n in shape)
                  and type(first) is int and type(last) is int)
        except (KeyError, TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"{path}: invalid tensor entry {name}")
        tensor = Tensor(path, start + first, dtype, tuple(shape))
        if first < 0 or last > size - start or last - first != tensor.nbytes:
            raise ValueError(f"{path}: invalid tensor byte range at {name}")
        tensors[name] = tensor
    end = 0
    for name, tensor in sorted(tensors.items(), key=lambda pair: (pair[1].offset, pair[1].nbytes)):
        if tensor.offset != start + end:
            raise ValueError(f"{path}: overlap or hole at {name}")
        end += tensor.nbytes
    if start + end != size:
        raise ValueError(f"{path}: tensor ranges do not cover the file")
    return tensors


def read_pinned(path, pin):
    """A small pinned file, rechecked against its digest at the moment it is used."""
    digest, size = pin
    if size > MAX_ASSET:
        raise ValueError(f"{path}: too large to load")
    with path.open("rb") as file:
        data = file.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise qv.PinMismatch(f"{path}: changed after it was verified")
    return data


def split_ple(table):
    """The table as PLE_PLANES contiguous BF16 row planes, without copying."""
    shape = (PLE_PLANES * PLE_ROWS, PLE_WIDTH)
    if table.dtype != "BF16" or table.shape != shape:
        raise ValueError(f"{PLE}.weight: expected BF16 {list(shape)}, got {table.dtype} {list(table.shape)}")
    step = PLE_ROWS * PLE_WIDTH * DTYPE_BYTES["BF16"]
    return [table._replace(offset=table.offset + i * step, shape=(PLE_ROWS, PLE_WIDTH)) for i in range(PLE_PLANES)]


def fp8_scale(amax):
    """Smallest positive BF16 not below amax / 448, or unity for an all-zero table."""
    if amax == 0:
        return 1.0
    exact = amax / FP8_MAX
    bits, = struct.unpack("<I", struct.pack("<f", exact))
    if struct.unpack("<f", struct.pack("<I", bits))[0] < exact:
        bits += 1
    high = (bits >> 16) + bool(bits & 0xFFFF)
    return struct.unpack("<f", struct.pack("<I", high << 16))[0]


def _torch():
    try:
        import numpy  # noqa: F401  (Tensor.numpy)
        import torch
    except ImportError as exc:
        raise ValueError("FP8 PLE conversion needs torch and numpy; run it with Ignition's Python") from exc
    return torch


def bf16_amax(planes):
    torch = _torch()
    top = 0.0
    for plane in planes:
        for raw in read_chunks(plane):
            peak = torch.frombuffer(raw, dtype=torch.bfloat16).abs().max().item()
            if not math.isfinite(peak):
                raise ValueError(f"{plane.path}: non-finite value in the PLE table")
            top = max(top, peak)
    return top


def _fp8_chunks(plane, scale):
    torch = _torch()
    # float32 division may use a reciprocal; use float64 for the only scales whose reciprocal would overflow.
    dtype = torch.float64 if scale < 2**-127 else torch.float32
    divisor = torch.tensor(scale, dtype=dtype, device="cpu")
    for raw in read_chunks(plane):
        values = torch.frombuffer(raw, dtype=torch.bfloat16).to(dtype).div_(divisor).clamp_(-FP8_MAX, FP8_MAX)
        yield memoryview(values.to(torch.float8_e4m3fn).view(torch.uint8).numpy())


def _ple_files(planes, ple_dtype):
    if len(planes) != PLE_PLANES:
        raise ValueError(f"expected {PLE_PLANES} PLE planes, got {len(planes)}")
    for plane in planes:
        if not isinstance(plane, Tensor) or plane.dtype != "BF16" or plane.shape != (PLE_ROWS, PLE_WIDTH):
            raise ValueError(f"PLE planes must be BF16 Tensors of shape {[PLE_ROWS, PLE_WIDTH]}")
    files = {}
    scale = fp8_scale(bf16_amax(planes)) if ple_dtype == "fp8" else None
    for i, plane in enumerate(planes):
        name = f"ple-{i + 1:05d}-of-{PLE_PLANES:05d}.safetensors"
        if scale is None:
            files[name] = {f"{PLE}.shard_{i}.weight": plane}
            continue
        files[name] = {f"{PLE}.shard_{i}.weight": Generated(
            "F8_E4M3", plane.shape, lambda plane=plane: _fp8_chunks(plane, scale))}
        if not i:
            files[name][f"{PLE}.weight_scale"] = Generated("F32", (1,), lambda: [struct.pack("<f", scale)])
    return files


def _scalar(stack, handles, tensor, name):
    file = handles.get(tensor.path)
    if file is None:
        file = handles[tensor.path] = stack.enter_context(tensor.path.open("rb"))
    file.seek(tensor.offset)
    raw = file.read(4)
    if len(raw) != 4 or not math.isfinite(value := struct.unpack("<f", raw)[0]) or value <= 0:
        raise ValueError(f"{name}: scale must be finite and positive")
    return raw


def normalize_layer_types(text):
    """ModelOpt spells Qwen4's indexed full-attention blocks differently from Qwen4Exp."""
    expected = ["indexed_attention" if i % 4 == 3 else "linear_attention" for i in range(text["num_hidden_layers"])]
    if text.get("layer_types") != expected or text.get("mtp_layer_types") != ["indexed_attention"]:
        raise ValueError("config.json: unexpected Qwen4 decoder or MTP layer_types")
    text["layer_types"] = ["full_attention" if name == "indexed_attention" else name for name in expected]
    text["mtp_layer_types"] = ["full_attention"]


def convert_chiseled(stage, config, export, tensors):
    """Validate the pinned Chiseled checkpoint and split its PLE table; every other tensor stays as stored."""
    del stage
    if config.get("model_type") != "qwen4_moe" or config.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise ValueError("config.json: expected qwen4_moe / Qwen4MoeForConditionalGeneration")
    text = config.get("text_config", {})
    for key, expected in CHISELED_GEOMETRY.items():
        if text.get(key) != expected:
            raise ValueError(f"config.json: text_config.{key} must be {expected}")
    if text.get("split_ngram_parts") != PLE_PLANES or text.get("ple_embedding_dtype") is not None:
        raise ValueError(f"config.json: expected split_ngram_parts {PLE_PLANES} and no ple_embedding_dtype")
    normalize_layer_types(text)
    for where, quant in (("config.json quantization_config", config.get("quantization_config", {})),
                         ("hf_quant_config.json quantization", export.get("quantization", config.get("quantization_config", {})))):
        if (quant.get("quant_algo"), quant.get("group_size"), quant.get("kv_cache_quant_algo")) != ("NVFP4", 16, None):
            raise ValueError(f"{where}: expected group-16 NVFP4 with unquantized KV")
    if config["quantization_config"].get("quant_method") != "modelopt":
        raise ValueError("config.json: expected ModelOpt quantization")
    table = tensors.pop(f"{PLE}.weight", None)
    if table is None:
        raise ValueError(f"missing required tensor {PLE}.weight")
    planes = split_ple(table)
    g = CHISELED_GEOMETRY
    hidden, inter, layers = g["hidden_size"], g["moe_intermediate_size"], {}
    shapes = {"gate_proj": (inter, hidden), "up_proj": (inter, hidden), "down_proj": (hidden, inter)}
    expected = set()
    with contextlib.ExitStack() as stack:
        handles = {}
        for layer in range(g["num_hidden_layers"]):
            prefix = EXPERT.format(layer)
            layers[prefix] = {"quant_algo": "NVFP4", "group_size": 16}
            for expert in range(g["num_experts"]):
                activation = {}
                for proj, (rows, columns) in shapes.items():
                    base = f"{prefix}.{expert}.{proj}"
                    for suffix, dtype, shape in (("weight", "U8", (rows, columns // 2)),
                                                 ("weight_scale", "F8_E4M3", (rows, columns // 16)),
                                                 ("weight_scale_2", "F32", ()), ("input_scale", "F32", ())):
                        name = f"{base}.{suffix}"
                        tensor = tensors.get(name)
                        if tensor is None or (tensor.dtype, tensor.shape) != (dtype, shape):
                            raise ValueError(f"{name}: expected {dtype} {list(shape)}")
                        expected.add(name)
                        if dtype == "F32":
                            raw = _scalar(stack, handles, tensor, name)
                            if suffix == "input_scale":
                                activation[proj] = raw
                if activation["gate_proj"] != activation["up_proj"]:
                    raise ValueError(f"{prefix}.{expert}: gate/up input_scale differ; fused NVFP4 requires equal scales")
    for name in tensors:
        routed = ".mlp.experts." in name and not name.startswith("mtp.")
        if name not in expected and (routed or name.endswith((".weight_scale", ".weight_scale_2", ".input_scale"))):
            raise ValueError(f"{name}: unexpected quantized tensor")
    shards = defaultdict(dict)
    for name, tensor in tensors.items():
        shards[tensor.path.name][name] = tensor
    return dict(shards), layers, planes


CHISELED_REPO = "WarCollarIndustries/Qwen4-35B-A3B-Chiseled-NVFP4"
CHISELED_REVISION = "ade21818ea2487f9bd35a4e44319e41ca0474487"
CHISELED = Source(
    CHISELED_REPO, CHISELED_REVISION,
    # https://huggingface.co/api/models/WarCollarIndustries/Qwen4-35B-A3B-Chiseled-NVFP4/tree/ade21818ea2487f9bd35a4e44319e41ca0474487
    {
        "model-00001-of-00004.safetensors": ("c2abd0947ddc1507561ccdc19e19b41e280320b9d75428b531757bfb710a903b", 42034233384),
        "model-00002-of-00004.safetensors": ("0fa991d99917a026c805a930ca8fbcd19e501e1f862e650775979123c96eb3d8", 10007642144),
        "model-00003-of-00004.safetensors": ("868399e0be975edc6c590aec60aad72702776a2a76909f8f22e42584a2f3049c", 10007887688),
        "model-00004-of-00004.safetensors": ("3d4fb91bb6fb8dae79623a70d5cd704da08085185283c7471fda158084b12d91", 5308631832),
    },
    # Digests checked against the Hub's git blob ids and LFS oids and against the downloaded files.
    {
        "config.json": ("b3b4b14bdf14fcb88e6cde19cb6bbd71c87188fd4989a65346abe89fcedac481", 22771),
        "hf_quant_config.json": ("c77e5d40d44b6d7f05f92ad60c5d90e92b3895788907832cc49b9d2e1222ad55", 17367),
        INDEX: ("87d0ba4fa91b7a04ced7ab05bce12a51193e7cd62918e947b1e1b431790bbfbf", 13196482),
        "generation_config.json": ("ad0d4b09833a529d17847b4eb7ac932124ea43ecaf06a58f4f04f8d337c2981c", 214),
        "preprocessor_config.json": ("87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b", 476),
        "tokenizer-compat/chat_template.jinja": ("33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0", 11897),
        "tokenizer-compat/merges.txt": ("c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd", 3600846),
        "tokenizer-compat/tokenizer.json": ("acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e", 13305274),
        "tokenizer-compat/tokenizer_config.json": ("316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9", 8645),
        "tokenizer-compat/vocab.json": ("af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42", 6970804),
    },
    convert_chiseled,
)
CHISELED_SHARDS = CHISELED.shards
CHISELED_ASSETS = CHISELED.assets


def plan_digest(source, ple_dtype):
    body = {
        "schema": SCHEMA, "repo": source.repo, "revision": source.revision,
        "convert": source.converter_id or source.convert.__qualname__,
        "shards": sorted(source.shards.items()), "assets": sorted(source.assets.items()), "ple_dtype": ple_dtype,
        "geometry": CHISELED_GEOMETRY, "ple": [PLE_PLANES, PLE_ROWS, PLE_WIDTH],
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _group_source(snapshot, source):
    mapping = json.loads(read_pinned(snapshot / INDEX, source.assets[INDEX])).get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{INDEX}: expected a nonempty weight_map")
    named = defaultdict(set)
    for name, shard in mapping.items():
        if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"{INDEX}: invalid root-level shard name {shard!r}")
        named[shard].add(name)
    qv.require_pinned_set(snapshot, named, source.shards)
    groups = {}
    for shard in sorted(source.shards):
        groups[shard] = read_header(snapshot / shard)
        if groups[shard].keys() != named[shard]:
            raise ValueError(f"{snapshot / shard}: tensor header and index disagree")
    return groups


def _chunks(tensor):
    return read_chunks(tensor) if isinstance(tensor, Tensor) else tensor.chunks()


def _publish(file, written, digest, chunk):
    file.write(chunk)
    digest.update(chunk)
    return written + len(chunk)


def _write_shard(path, tensors):
    entries, offset = {}, 0
    for name in sorted(tensors):
        tensor = tensors[name]
        entries[name] = {"dtype": tensor.dtype, "shape": list(tensor.shape), "data_offsets": [offset, offset + tensor.nbytes]}
        offset += tensor.nbytes
    header = json.dumps({"__metadata__": {"format": "pt"}, **entries}, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    digest = hashlib.sha256()
    with path.open("xb") as file:
        written = _publish(file, 0, digest, struct.pack("<Q", len(header)) + header)
        for name in sorted(tensors):
            before = written
            for chunk in _chunks(tensors[name]):
                written = _publish(file, written, digest, chunk)
            if written - before != tensors[name].nbytes:
                raise ValueError(f"{name}: produced {written - before} bytes, expected {tensors[name].nbytes}")
        file.flush()
        os.fsync(file.fileno())
        return digest.hexdigest(), written, qv.stat_key(os.fstat(file.fileno()))


def _copy_unchanged(source, path):
    with source.open("rb") as origin, path.open("xb") as target:
        try:
            fcntl.ioctl(target.fileno(), FICLONE, origin.fileno())
        except OSError:
            # shutil uses the platform's fast copy when available.
            shutil.copyfile(source, path)
        os.fsync(target.fileno())
        return qv.stat_key(os.fstat(target.fileno()))


def _put(stage, files, name, data):
    path = stage / name
    with path.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    files[name] = (hashlib.sha256(data).hexdigest(), len(data))


def _normalized_metadata(config, export, layers, ple_dtype):
    layers = {**layers, PLE: {"quant_algo": "FP8" if ple_dtype == "fp8" else "BF16"}}
    quant = {key: value for key, value in (config.get("quantization_config") or {}).items()
             if key not in ("config_groups", "group_size", "quant_algo", "quantized_layers", "kv_cache_quant_algo")}
    config["quantization_config"] = {**quant, "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                                     "quantized_layers": layers}
    config.setdefault("text_config", {})["ple_embedding_dtype"] = ple_dtype
    old = export.get("quantization") or {}
    inner = {"quant_algo": "MIXED_PRECISION", "kv_cache_quant_algo": None, "quantized_layers": layers}
    if "exclude_modules" in old:
        inner["exclude_modules"] = old["exclude_modules"]
    return config, {"producer": export.get("producer") or quant.get("producer") or {"name": "modelopt"}, "quantization": inner}


def _asset_destinations(assets):
    chosen = {}
    for name in sorted(assets):
        if name in GENERATED:
            continue
        base = Path(name).name
        if base not in ASSET_NAMES:
            continue
        if base not in chosen or name.startswith("tokenizer-compat/"):
            chosen[base] = name
    return chosen


def _build(snapshot, stage, source, ple_dtype):
    groups = _group_source(snapshot, source)
    tensors = {name: tensor for group in groups.values() for name, tensor in group.items()}
    config = json.loads(read_pinned(snapshot / "config.json", source.assets["config.json"]))
    export = (json.loads(read_pinned(snapshot / "hf_quant_config.json", source.assets["hf_quant_config.json"]))
              if "hf_quant_config.json" in source.assets else {})
    shards, layers, planes = source.convert(stage, config, export, tensors)
    planes = tuple(planes)
    outputs = {**shards, **_ple_files(planes, ple_dtype)}
    if len(outputs) != len(shards) + len(planes) or not outputs:
        raise ValueError("converted shard names collide")
    files, keys, weight_map, total = {}, {}, {}, 0
    for name in sorted(outputs):
        if Path(name).name != name or not name.endswith(".safetensors") or name in (MANIFEST, *GENERATED):
            raise ValueError(f"invalid output shard name {name!r}")
        group = outputs[name]
        if name in source.shards and group == groups[name]:
            files[name] = source.shards[name]
            keys[name] = _copy_unchanged(snapshot / name, stage / name)
        else:
            digest, size, keys[name] = _write_shard(stage / name, group)
            files[name] = (digest, size)
        for tensor in group:
            if weight_map.setdefault(tensor, name) != name:
                raise ValueError(f"{tensor}: stored in two output shards")
        total += sum(t.nbytes for t in group.values())
    config, export = _normalized_metadata(config, export, layers, ple_dtype)
    for name, body in (("config.json", config), ("hf_quant_config.json", export),
                       (INDEX, {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))})):
        _put(stage, files, name, json.dumps(body, indent=2, sort_keys=True).encode() + b"\n")
    for base, name in _asset_destinations(source.assets).items():
        _put(stage, files, base, read_pinned(snapshot / name, source.assets[name]))
    manifest = {"schema": SCHEMA, "plan": plan_digest(source, ple_dtype), "repo": source.repo, "revision": source.revision,
                "ple_dtype": ple_dtype, "total_size": total,
                "files": {name: {"sha256": digest, "size": size} for name, (digest, size) in sorted(files.items())}}
    with (stage / MANIFEST).open("xb") as file:
        file.write(json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n")
        file.flush()
        os.fsync(file.fileno())
    return manifest, keys


def _manifest_pins(files):
    pins = {name: (entry["sha256"], entry["size"]) for name, entry in files.items()}
    return qv.Pins({n: p for n, p in pins.items() if n.endswith(".safetensors")},
                   {n: p for n, p in pins.items() if not n.endswith(".safetensors")})


def _read_manifest(view, plan, manifest_sha256):
    path = view / MANIFEST
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1 << 20:
        raise ValueError(f"{path}: missing or invalid normalized manifest")
    raw = path.read_bytes()
    if manifest_sha256 is None or hashlib.sha256(raw).hexdigest() != manifest_sha256:
        raise qv.PinMismatch(f"{path}: not the pinned normalization manifest")
    manifest = json.loads(raw)
    files = manifest.get("files")
    ok = (manifest.get("schema") == SCHEMA and isinstance(files, dict) and all(name in files for name in GENERATED) and all(
        Path(name).name == name and name != MANIFEST and isinstance(entry, dict)
        and isinstance(entry.get("sha256"), str) and len(entry["sha256"]) == 64
        and all(c in "0123456789abcdef" for c in entry["sha256"])
        and type(entry.get("size")) is int and entry["size"] > 0 for name, entry in files.items()))
    if not ok:
        raise ValueError(f"{view / MANIFEST}: not a {SCHEMA} manifest")
    if manifest.get("plan") != plan:
        raise ValueError(f"{view}: existing normalized view was made from other pins or options; choose a fresh view path")
    entries = list(view.iterdir())
    if {p.name for p in entries} != {*files, MANIFEST} or any(p.is_symlink() for p in entries):
        raise ValueError(f"{view}: files do not match {MANIFEST}")
    return manifest


def _seed_record(view, state, pins, keys):
    """Let the next launch skip hashing files this run wrote and hashed: only if their stat is unchanged since."""
    if state is None or not keys:
        return
    pause = qv.SETTLE_NS - (time.time_ns() - max(max(key[3], key[4]) for key in keys.values()))
    if pause > 0:
        time.sleep(pause / 1e9)
    fresh = {}
    for name, key in keys.items():
        path = view / name
        if name in pins.shards and not path.is_symlink() and qv.stat_key(path.stat()) == key:
            fresh[name] = {"path": str(path.resolve()), "sha256": pins.shards[name][0], "stat": key,
                           "checked_ns": time.time_ns()}
    if fresh:
        qv.Record(state, view, pins.shards).save(fresh)


def _rename_new(stage, view):
    # Linux renameat2 with RENAME_NOREPLACE preserves even a racing empty destination directory.
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    at_fdcwd, noreplace = -100, 1
    if rename(at_fdcwd, os.fsencode(stage), at_fdcwd, os.fsencode(view), noreplace) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), view)


@contextlib.contextmanager
def staging(view):
    """Serialize builders across STATE_DIRs sharing a cache. A Swift stage can exceed 100 GiB."""
    name = hashlib.sha256(os.fsencode(view.name)).hexdigest()
    lock = view.parent / f".qwen4-{name}.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "r+b") as held:
        info = os.fstat(held.fileno())
        if not qv.Record.private(info, stat.S_ISREG):
            raise ValueError(f"{lock}: expected a private conversion lock")
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"{view}: another conversion is in progress") from None
        if view.is_symlink() or view.exists():
            raise ValueError(f"{view}: another conversion finished; retry preparation")
        # A unique lock inode, not a filename, identifies abandoned builds.
        if info.st_nlink > 1:
            for old in view.parent.glob(".view-*"):
                try:
                    if not qv.Record.private(old.lstat(), stat.S_ISDIR):
                        continue
                    marker = (old / ".building").lstat()
                except FileNotFoundError:
                    continue
                if os.path.samestat(marker, info):
                    shutil.rmtree(old)
        with tempfile.TemporaryDirectory(prefix=".view-", dir=view.parent) as folder:
            os.link(lock, Path(folder) / ".building", follow_symlinks=False)
            stage = Path(folder) / "payload"
            stage.mkdir(mode=0o700)
            yield stage


def normalize(snapshot, view, *, ple_dtype="bf16", state=None, check=False, source=CHISELED, manifest_sha256=None):
    """Create VIEW from the pinned SNAPSHOT, or verify an existing VIEW made from the same pins and options.

    Only a first-time calibration from verified sources may omit manifest_sha256. Reusing files in a writable
    cache always requires a manifest digest supplied independently of that cache.
    Returns the view's manifest. An existing view is never replaced or repaired: a mismatch raises ValueError
    (qwen4_view.PinMismatch if a file's content differs, IncompleteCheckpoint if files are missing).
    """
    if ple_dtype not in PLE_DTYPES:
        raise ValueError(f"ple_dtype must be one of {PLE_DTYPES}")
    snapshot, view = Path(snapshot).absolute(), Path(view).absolute()
    state = Path(state).absolute() if state is not None else None
    origin, target = snapshot.resolve(), view.resolve()
    if target.is_relative_to(origin) or origin.is_relative_to(target):
        raise ValueError("input snapshot and output view must not overlap")
    if state is not None and (state.resolve().is_relative_to(origin) or state.resolve().is_relative_to(target)):
        raise ValueError("state must be outside the input snapshot and output view")
    if view.is_symlink() or view.exists():
        if not view.is_dir() or view.is_symlink():
            raise ValueError(f"{view}: existing normalized view is not a directory; choose a fresh view path")
        manifest = _read_manifest(view, plan_digest(source, ple_dtype), manifest_sha256)
        qv.verify_pins(view, state, _manifest_pins(manifest["files"]))
        return manifest
    if check:
        raise qv.IncompleteCheckpoint(f"{view}: missing normalized checkpoint view; run scripts/prepare.sh")
    seen = {}
    for name in source.shards:
        try:
            seen[name] = qv.stat_key((snapshot / name).stat())
        except FileNotFoundError:
            continue  # verify_pins reports missing files and checks all present files.
    qv.verify_pins(snapshot, state, qv.Pins(source.shards, source.assets))
    if seen.keys() != source.shards.keys():
        raise qv.IncompleteCheckpoint(f"{snapshot}: shards arrived during verification; retry preparation")
    view.parent.mkdir(parents=True, exist_ok=True)
    with staging(view) as stage:
        manifest, keys = _build(snapshot, stage, source, ple_dtype)
        if manifest_sha256 is not None:
            _read_manifest(stage, plan_digest(source, ple_dtype), manifest_sha256)
        for name, key in seen.items():
            if qv.stat_key((snapshot / name).stat()) != key:
                raise qv.PinMismatch(f"{snapshot / name}: changed during conversion")
        fd = os.open(stage, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            _rename_new(stage, view)
        except OSError as exc:
            raise ValueError(f"{view}: cannot publish normalized view: {exc}") from exc
    _seed_record(view, state, _manifest_pins(manifest["files"]), keys)
    return manifest
