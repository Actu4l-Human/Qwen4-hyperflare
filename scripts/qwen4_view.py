#!/usr/bin/env python3
"""Validate a Qwen4 A3B ModelOpt snapshot and link a local Hyperflare export view.

Usage: qwen4_view.py [--checkpoint NAME] [--adapter DIR] [--state DIR] [--check|--snapshot-only] SNAPSHOT [VIEW]
For omp, pi, kaio and super, SNAPSHOT is the official Qwen BF16 snapshot
and DIR contains the two pinned adapter files (the r32/ directory for super).
Alternate sources are normalized into separate directories; their n-gram
table is kept at BF16 unless --ple-dtype fp8 is explicitly selected.
The caller owns the revision-keyed destination. An existing view is checked,
not replaced. Tokenizer compatibility assets are exposed at the view root for
Ignition's native tokenizer and prompt frontend; Hub Python is never linked.

Every conversion verifies the metadata and shards against pinned SHA-256 digests.
With --state, a private record in DIR/qwen4-view remembers each verified shard
by device, inode, size, mtime_ns and ctime_ns, so an unchanged checkpoint is
not read again on every launch. The record lives outside the snapshot and the
view, and nothing here ever writes the Hub cache.

Exit status: 0 verified; 1 absent or incomplete; 2 invalid input or view;
3 an existing file does not match its pin (do not fetch over it, move it aside).
"""
import argparse
import hashlib
import json
import os
import stat
import struct
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

INDEX = "model.safetensors.index.json"
EXPERT = "model.language_model.layers.{}.mlp.experts"
PLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
GEOMETRY = {"hidden_size": 2048, "num_hidden_layers": 40, "num_experts": 256,
            "num_experts_per_tok": 8, "moe_intermediate_size": 512}
# Published LFS oid (SHA-256) and size, not the Xet blob names under the local cache:
# https://huggingface.co/api/models/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4/tree/d5c7e9e04dd78be803bea6836f82159aa1dc822e
DEALIGN_SHARDS = {
    "model-00001-of-00011.safetensors": ("bfcb6f29e0f10783441b635b8181df87851c82a287efc69a3e03cab45b0fa445", 4160097564),
    "model-00002-of-00011.safetensors": ("0aff413abe4c75b19fb4b40067a35d3510610413bac5b53417edc5e9baf50640", 4160097448),
    "model-00003-of-00011.safetensors": ("cfd375a077c095b21684daaca6690ffce595f102743a864bbbc9f9f43166f00d", 4160097448),
    "model-00004-of-00011.safetensors": ("dbfb6799beeec4f188af52e655448f0f02f670bca3cc8e89308c895171ec4a7a", 4160097448),
    "model-00005-of-00011.safetensors": ("2067f31968d8a63a3607e25807d7735624bd65f85d3e04c37f7d06121cc6c049", 3840089976),
    "model-00006-of-00011.safetensors": ("1a93b320dc8df7da302466ae7f9b17a2dbc0280b577de9825f5d2b154cb5fd4d", 4796508768),
    "model-00007-of-00011.safetensors": ("0d9f5b618438140d8a89743f06ab3f73a1fdff9b4d90eb5fd41a98ae6cd0e7dd", 3464754824),
    "model-00008-of-00011.safetensors": ("768ea63d6dac1da34483583c84d794486a496eadfd04e55cf1dd5be2e9aacd80", 4534004816),
    "model-00009-of-00011.safetensors": ("7043edb301304f0b491434fb27a8bcbfd272b157f6ad2d4063cec47b4fbb9c53", 4534035536),
    "model-00010-of-00011.safetensors": ("c92f2858f981947a0976ebdcd73f7373b649a1042b37519a9d1a07d82b0c40fc", 4534035536),
    "model-00011-of-00011.safetensors": ("ebb03fa83c47fd8c2ae5e4a96de4e2cbd4206c60f04886f46943a82860113d33", 4534035536),
}
# https://huggingface.co/api/models/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/2925ce097da1f7840a408eb57cc64f5460ef07f2
UNBOUND_SHARDS = {
    "model-00001-of-00011.safetensors": ("566336d97ebfd9aeb83093cf024d40a73240790201dc6c4010e3aa442f189f63", 4320101152),
    "model-00002-of-00011.safetensors": ("8cb0444328c504137fca8ade50c3b4a9f6220cdd94c4a41e25a0bd77d30d5ab5", 4320101160),
    "model-00003-of-00011.safetensors": ("af172e98b6e71431dcaf0ce3c54c418af3b5771703d15d6bb11c19e52de9d35a", 4320101160),
    "model-00004-of-00011.safetensors": ("082608a9178ef1ef898637e4efcdf538db94a22257f704cc9d359254e13950f3", 4320101168),
    "model-00005-of-00011.safetensors": ("8fbb9547980711d6650a4711561d72df9495c657912726d5c567cf24070a970b", 3200074952),
    "model-00006-of-00011.safetensors": ("a08ab26f53c75dfb33d4a4eb2b4c8ac014f3ee51c39cc17f6af78f5dc4e3838a", 5001858756),
    "model-00007-of-00011.safetensors": ("2f0af6f69c48183acbb4eca4161e5a045166deb6f57f362a69a971d5652ebb80", 5003655704),
    "model-00008-of-00011.safetensors": ("70e0b52edb152b379f2c66c4f8534f6c4ced7e6d5366e0a56890c2c10baa6e48", 4985053736),
    "model-00009-of-00011.safetensors": ("9ae67d3aeead703b09705165f289be41469306e77a3f396d9742ac5b789fb25d", 5003360472),
    "model-00010-of-00011.safetensors": ("324ca5876e10a91ceac049c24cd3a65215cc56585dca4e4dff460752accc5c03", 4783456968),
    "model-00011-of-00011.safetensors": ("367f88bb517355a26207ba4414cec3eca215340f5c0816bf7f2e21a9f29dade5", 1620050576),
}
# v2.0 republishes shards 6-10 (routed experts and vision); every other file is byte-identical to v1.4:
# https://huggingface.co/api/models/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/95721525dade08e7b8de950ffc2bbf4525b99715
UNBOUND_V2_SHARDS = {
    **UNBOUND_SHARDS,
    "model-00006-of-00011.safetensors": ("1595598851aaa95da464341dae3a34340a775388f4ddddccdaea2e59a481f825", 5001858756),
    "model-00007-of-00011.safetensors": ("eb2298bf052f5d806f46d226696b761a40dd1f8f9402183b49c93712c193f3b8", 5003655704),
    "model-00008-of-00011.safetensors": ("42261820f1add397d57cccbaf6d90c1f59ed19a9b8ae0b6de4e6e929cf8deb5a", 4985053736),
    "model-00009-of-00011.safetensors": ("807c171947477ebf7ef2a444bfbd480fdb5cbb2b505fbfe8d67f353fcc45e81c", 5003360472),
    "model-00010-of-00011.safetensors": ("492b3d90b2c493616af9ac3ae2828004dde1a63007e27e755129f56697d3f6f1", 4783456968),
}
# Byte-identical at both revisions, including the template's line endings. Never load repository Python.
COMMON_ASSETS = {
    "preprocessor_config.json": ("87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b", 476),
    "generation_config.json": ("fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc", 201),
    "tokenizer-compat/tokenizer.json": ("acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e", 13305274),
    "tokenizer-compat/tokenizer_config.json": ("316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9", 8645),
    "tokenizer-compat/chat_template.jinja": ("33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0", 11897),
}


class Pins(NamedTuple):
    shards: dict
    assets: dict


# Native preparation selects this manifest; the standalone validator also permits comparison.
DEFAULT_CHECKPOINT = "unbound"

MANIFESTS = {
    "dealign": Pins(DEALIGN_SHARDS, {
        "config.json": ("ced06c3eaf3e688100385c95d014a27118fa496666cf42ff998b73cdcca5ffa5", 26083),
        "hf_quant_config.json": ("3849d06de4e6199bb3160d9069b10622649d071b5fe2bdab00e2a537012aa720", 5059),
        INDEX: ("10df88487ce1085ebb09e806ec148d6787e1d177a7cee67fa5acbef8a9933565", 13708824),
        **COMMON_ASSETS,
    }),
    "unbound": Pins(UNBOUND_SHARDS, {
        "config.json": ("a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7", 26083),
        "hf_quant_config.json": ("dacf3dea8f63a9bc102a4b87368266b19af6a5d1a15284921ce8e1f2902fe228", 19278),
        INDEX: ("d9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c", 13708825),
        **COMMON_ASSETS,
    }),
}
MANIFESTS["unbound-v2"] = Pins(UNBOUND_V2_SHARDS, MANIFESTS["unbound"].assets)
# SHA-256 of the complete normalized manifest, measured from the verified
# source files. Never trust the cache to supply its own weight checksums.
NORMALIZED_MANIFESTS = {
    ("chiseled", "bf16"): "222be1590db612cc5ecda6aaf057c59849893c6a07a3d36711ba3c6d2660dec3",
    ("chiseled", "fp8"): "2aadd00888fc87b277cae83d7a625cf7bc0f3a9244e2029aa84ac52543fbddd3",
    ("swift", "bf16"): "3c2334dd32c4cee840d1ead2844f67732c58884ef2b4f5f8b7752e8c0b11ca70",
    ("swift", "fp8"): "354eaa10b709d32c3cb58ae35478f9f3081bd773bdf3839aa78b54df239f40fa",
    ("mako-pro", "bf16"): "49c6dfb97921e938eff61f9be9794f0b4c6ec023f66388411b3554fe46946f24",
    ("mako-pro", "fp8"): "53afb67b4ae465980da0309c1914cb1c2f8a1f536c0941430a6bd479c38878af",
    ("mako-speed", "bf16"): "091c707ff176bfe5899e078ec36e635fdd702618b49517e870ccae4e96a1b870",
    ("mako-speed", "fp8"): "eb4bc2b615c57105b6cd50605345e36b23f65177882b6a0e9db5ad14ceef6c69",
    ("qwen", "bf16"): "ae39f26692946178429dc0b1499e6f843ff989f1bcf5467b6dce04d13d122cc4",
    ("qwen", "fp8"): "dc3b96fe2d470eed4473faa2d2e71b5b149581a7ee7cc5868b19334c8a7d6129",
    ("unbound-bf16", "bf16"): "5693429a84cc63f2932deb5f6176c19403aa67b694e9fb80b9480c2a791af065",
    ("unbound-bf16", "fp8"): "297011eb3ba7d6eaf5881b01fb5025f07856561489cb9a429c7bd7338b93674e",
    ("omp", "bf16"): "ee5ed0e303aa0ad9a7bdaaa9dfe856011b7a1901bed94ae0d83387c310b148b1",
    ("omp", "fp8"): "60caaccfda43fe44b5d27249af9392eb9a6d60be233262bcde1036fe29e5dfaf",
    # The adapter merge changes only projection shards. Other file digests
    # come from the verified Qwen manifest with the same embedding dtype.
    ("pi", "bf16"): "422c61886dfd952ba09da763b925f003c74b2620b1f453755e5af4b7adf9b0f9",
    ("pi", "fp8"): "3922380cf5c5ddb9993aa336c7d1b6cc60bcf844cfadb8b2babe27c632d9433c",
    ("kaio", "bf16"): "a1df29a9305b59e6f399da71c9d57df07cb189ca904b3c4cfc0673ef52b32cc1",
    ("kaio", "fp8"): "83ec6605b5d947135fa7f1fc3d8436c32f841960370d73cd533dff07abf1daa8",
    ("super", "bf16"): "1b7a925bfde278be8277ed7c327a564e1a699b4782660ec4aff2ed77748fefd1",
    ("super", "fp8"): "1a759427102b78e7eaec46160777ed95cb2c50f912123b2934f06e8065f6fdff",
}
SAMPLES = {
    f"{EXPERT.format(0)}.0.gate_proj.weight": ("U8", [512, 1024]),
    f"{EXPERT.format(0)}.0.gate_proj.weight_scale": ("F8_E4M3", [512, 128]),
    f"{EXPERT.format(0)}.0.gate_proj.weight_scale_2": ("F32", []),
    f"{EXPERT.format(0)}.0.gate_proj.input_scale": ("F32", []),
    f"{PLE}.shard_0.weight": ("F8_E4M3", [1250028, 128]),
    f"{PLE}.weight_scale": ("F32", [1]),
    "mtp.layers.0.mlp.experts.gate_up_proj": ("BF16", [256, 1024, 2048]),
    "mtp.layers.0.mlp.experts.down_proj": ("BF16", [256, 2048, 512]),
}
RECORD_VERSION = 1
CHUNK = 8 << 20
# A record only vouches for a file whose last change is at least this far before the end of its verification: a
# later write then leaves a ctime that is newer than the recorded one even on a coarse-grained clock or filesystem.
SETTLE_NS = 1_000_000_000


class IncompleteCheckpoint(ValueError):
    """Files are missing, but all present files match their pins."""


class PinMismatch(ValueError):
    """An asset is not the publisher's file; replacing it is the operator's call."""


def json_object(path):
    try:
        with path.open(encoding="utf-8") as file:
            result = json.load(file)
    except (ValueError, OSError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return result


def validate_config(snapshot):
    config = json_object(snapshot / "config.json")
    if config.get("model_type") != "qwen4_moe" or config.get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise ValueError("config.json: expected qwen4_moe / Qwen4MoeForConditionalGeneration")
    text = config.get("text_config", {})
    for name, expected in GEOMETRY.items():
        if text.get(name) != expected:
            raise ValueError(f"config.json: text_config.{name} must be {expected}")
    quant = config.get("quantization_config", {})
    export = json_object(snapshot / "hf_quant_config.json")
    if quant.get("quant_method") != "modelopt" or export.get("producer", {}).get("name") != "modelopt":
        raise ValueError("expected ModelOpt quantization in both checkpoint configs")
    for file, meta in (("config.json", quant), ("hf_quant_config.json", export.get("quantization", {}))):
        if meta.get("quant_algo") != "MIXED_PRECISION":
            raise ValueError(f"{file}: expected ModelOpt MIXED_PRECISION")
        layers = meta.get("quantized_layers", {})
        for i in range(GEOMETRY["num_hidden_layers"]):
            name = EXPERT.format(i)
            layer = layers.get(name, {})
            if layer.get("quant_algo") != "NVFP4" or layer.get("group_size") != 16:
                raise ValueError(f"{file}: {name} must use group-16 NVFP4")
        if layers.get(PLE, {}).get("quant_algo") != "FP8":
            raise ValueError(f"{file}: {PLE} must use FP8")


def validate_shard(path, names):
    with path.open("rb") as file:
        prefix = file.read(8)
        size = os.fstat(file.fileno()).st_size
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        length, = struct.unpack("<Q", prefix)
        if not 0 < length <= min(100_000_000, size - 8):
            raise ValueError(f"{path}: invalid safetensors header size")
        try:
            header = json.loads(file.read(length))
        except ValueError as exc:
            raise ValueError(f"{path}: invalid safetensors header: {exc}") from exc
    if not isinstance(header, dict) or header.keys() - {"__metadata__"} != names:
        raise ValueError(f"{path}: tensor header and index disagree")
    payload_size = size - length - 8
    for name in names:
        tensor = header[name]
        start, end = tensor.get("data_offsets", (None, None))
        if type(start) is not int or type(end) is not int or not 0 <= start <= end <= payload_size:
            raise ValueError(f"{path}: invalid data offsets for {name}")
        if name in SAMPLES and (tensor.get("dtype"), tensor.get("shape")) != SAMPLES[name]:
            raise ValueError(f"{path}: unexpected dtype or shape for {name}")


def file_hash(file, size):
    """SHA-256 of an open checkpoint file, streamed with bounded memory."""
    digest = hashlib.sha256()
    buffer = bytearray(min(CHUNK, size))
    view = memoryview(buffer)
    while size := file.readinto(buffer):
        digest.update(view[:size])
    return digest.hexdigest()


def stat_key(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


class Record:
    """The private marker for one snapshot: STATE/qwen4-view/<sha256 of the snapshot path>.json, mode 0600.

    It binds every verified shard to the pinned digest set, the shard's real path and its stat. A record that is
    missing, foreign, public, malformed or for other pins is ignored (the shards are hashed again); one that cannot
    be written costs a rehash on the next launch, never a refusal.
    """

    def __init__(self, state, snapshot, shards):
        self.snapshot = str(snapshot.resolve())
        self.directory = Path(state) / "qwen4-view"
        self.path = self.directory / (hashlib.sha256(self.snapshot.encode()).hexdigest() + ".json")
        self.pins = hashlib.sha256(json.dumps(sorted(shards.items()), separators=(",", ":")).encode()).hexdigest()
        self.shards = self.load()

    @staticmethod
    def private(info, kind):
        return kind(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077

    def load(self):
        try:
            if not self.private(self.directory.lstat(), stat.S_ISDIR) or not self.private(self.path.lstat(), stat.S_ISREG):
                return {}
            fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as file:
                data = json.loads(file.read(1 << 20))
            if (data["version"], data["pins"], data["snapshot"]) != (RECORD_VERSION, self.pins, self.snapshot):
                return {}
            return {name: entry for name, entry in data["shards"].items() if self.well_formed(entry)}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return {}

    @staticmethod
    def well_formed(entry):
        return (isinstance(entry, dict) and isinstance(entry.get("path"), str) and isinstance(entry.get("sha256"), str)
                and isinstance(entry.get("checked_ns"), int) and isinstance(entry.get("stat"), list)
                and len(entry["stat"]) == 5 and all(type(n) is int for n in entry["stat"]))

    def vouches(self, name, real, key, digest):
        entry = self.shards.get(name)
        return (entry is not None and entry["path"] == real and entry["sha256"] == digest
                and entry["stat"] == key and entry["checked_ns"] - max(key[3], key[4]) >= SETTLE_NS)

    def save(self, fresh):
        shards = {**self.shards, **fresh}
        body = {"version": RECORD_VERSION, "pins": self.pins, "snapshot": self.snapshot, "shards": shards}
        temporary = None
        try:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not self.private(self.directory.lstat(), stat.S_ISDIR):
                return
            handle, temporary = tempfile.mkstemp(dir=self.directory, prefix=".record-")
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump(body, file, sort_keys=True)
            os.replace(temporary, self.path)
            temporary = None
        except OSError:
            pass
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass


def require_pinned_set(snapshot, shards, expected):
    """The index and the snapshot directory must both hold exactly the pinned shards."""
    if shards.keys() != expected.keys():
        raise ValueError(f"{INDEX}: shard set is not the pinned checkpoint's {len(expected)} shards")
    stray = sorted(p.name for p in snapshot.glob("model-*.safetensors") if p.name not in expected)
    if stray:
        raise ValueError(f"{snapshot}: shard files outside the pinned set: {', '.join(stray)}")


def verify_pins(snapshot, state, pins):
    """Check every present file before treating a partial snapshot as safe to fetch. Cache only shards."""
    record = Record(state, snapshot, pins.shards) if state is not None else None
    fresh, missing = {}, []
    for name in (*pins.assets, *pins.shards):
        path = snapshot / name
        shard = name in pins.shards
        kind = "shard" if shard else "asset"
        digest, size = (pins.shards if shard else pins.assets)[name]
        try:
            before = path.stat()  # Hub snapshot entries link to blobs: the blob's identity counts.
        except FileNotFoundError:
            missing.append(name)
            continue
        if not stat.S_ISREG(before.st_mode) or before.st_size != size:
            raise PinMismatch(f"{path}: expected a regular file of {size} bytes for the pinned {kind}")
        key = stat_key(before)
        if shard and record is not None:
            real = str(path.resolve())
            if record.vouches(name, real, key, digest):
                continue
        with path.open("rb", buffering=0) as file:
            actual = file_hash(file, size)
            checked = time.time_ns()
            if stat_key(os.fstat(file.fileno())) != key or stat_key(path.stat()) != key:
                raise PinMismatch(f"{path}: changed while it was verified")
        if actual != digest:
            raise PinMismatch(f"{path}: content is not the pinned {kind} (sha256 {actual})")
        if shard and record is not None:
            fresh[name] = {"path": real, "sha256": digest, "stat": key, "checked_ns": checked}
    if record is not None and fresh:
        record.save(fresh)
    if missing:
        raise IncompleteCheckpoint(f"{snapshot}: missing checkpoint files: {', '.join(missing)}")


def checkpoint_files(snapshot, state, pins):
    verify_pins(snapshot, state, pins)
    validate_config(snapshot)
    mapping = json_object(snapshot / INDEX).get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{INDEX}: expected a nonempty weight_map")
    shards = defaultdict(set)
    for name, shard in mapping.items():
        if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"{INDEX}: invalid root-level shard name {shard!r}")
        shards[shard].add(name)
    for name in SAMPLES:
        if name not in mapping:
            raise ValueError(f"{INDEX}: missing required tensor {name}")
    require_pinned_set(snapshot, shards, pins.shards)
    for shard, names in shards.items():
        validate_shard(snapshot / shard, names)
    return {Path(name).name: snapshot / name for name in (*shards, *pins.assets)}


def prepare_view(snapshot, view, *, pins, check=False, state=None):
    files = checkpoint_files(snapshot, state, pins)
    if view.is_symlink() or view.exists():
        if not view.is_dir() or view.is_symlink() or {p.name for p in view.iterdir()} != files.keys() or any(
                not (view / name).is_symlink() or (view / name).readlink() != Path(os.path.relpath(source, view))
                for name, source in files.items()):
            raise ValueError(f"{view}: existing checkpoint view does not match {snapshot}; choose a fresh view path")
    else:
        if check:
            raise IncompleteCheckpoint(f"{view}: missing checkpoint view; run scripts/prepare.sh")
        view.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=view.parent) as stage:
            temp = Path(stage) / "view"
            temp.mkdir()
            for name, source in files.items():
                (temp / name).symlink_to(os.path.relpath(source, view))
            temp.rename(view)
    print(f"Qwen4 A3B ModelOpt checkpoint verified: {view}")


def main(argv):
    parser = argparse.ArgumentParser(prog="qwen4_view.py")
    parser.add_argument("--checkpoint", choices=(*MANIFESTS, "chiseled", "swift", "qwen", "unbound-bf16",
                                                 "omp", "pi", "kaio", "super", "mako-pro", "mako-speed"),
                        default=DEFAULT_CHECKPOINT)
    parser.add_argument("--adapter", type=Path, help="pinned adapter directory (use r32/ for super)")
    parser.add_argument("--ple-dtype", choices=("bf16", "fp8"))
    parser.add_argument("--state", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--snapshot-only", action="store_true")
    mode.add_argument("--list-files", action="store_true")
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args(argv)
    if len(args.paths) != (0 if args.list_files else 1 if args.snapshot_only else 2):
        parser.error("expected SNAPSHOT VIEW, --snapshot-only SNAPSHOT or --list-files")
    source = adapter_pins = None
    if args.checkpoint in MANIFESTS:
        if args.ple_dtype == "bf16":
            parser.error("this checkpoint already stores FP8 embeddings")
        pins = MANIFESTS[args.checkpoint]
    else:
        # -I omits the script directory. Load only the trusted checkout's
        # converters, never a similarly named file in the source snapshot.
        if __name__ == "__main__":
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            sys.modules["qwen4_view"] = sys.modules[__name__]
        from qwen4_convert import CHISELED, normalize
        from qwen4_swift import SWIFT
        if args.checkpoint in ("chiseled", "swift"):
            source = CHISELED if args.checkpoint == "chiseled" else SWIFT
        else:
            from qwen4_bf16 import ADAPTERS, MAKO_PRO, MAKO_SPEED, QWEN, UNBOUND_BF16, adapter_source
            if args.checkpoint in ADAPTERS:
                if not args.list_files and not args.adapter:
                    parser.error(f"--checkpoint {args.checkpoint} requires --adapter")
                adapter_pins = ADAPTERS[args.checkpoint].pins
                source = adapter_source(args.checkpoint, args.adapter)
            else:
                source = {"qwen": QWEN, "unbound-bf16": UNBOUND_BF16,
                          "mako-pro": MAKO_PRO, "mako-speed": MAKO_SPEED}[args.checkpoint]
        pins = Pins(source.shards, source.assets)
    if args.adapter and adapter_pins is None:
        parser.error("--adapter is only valid for omp, pi, kaio and super")
    # Keep the download list and validated files in the same manifest.
    if args.list_files:
        print(*pins.assets, *pins.shards, sep="\n")
        return 0
    state = args.state.absolute() if args.state else None
    try:
        if source is not None:
            snapshot = args.paths[0].absolute()
            if args.adapter:
                adapter = args.adapter.resolve()
                if state and state.resolve().is_relative_to(adapter):
                    raise ValueError("state must be outside the adapter snapshot")
                if not args.snapshot_only and args.paths[1].resolve().is_relative_to(adapter):
                    raise ValueError("output view must be outside the adapter snapshot")
                try:
                    verify_pins(args.adapter, state, adapter_pins)
                except IncompleteCheckpoint:
                    # A missing adapter must not authorize fetching over a bad base.
                    verify_pins(snapshot, state, pins)
                    raise
            if args.snapshot_only:
                verify_pins(snapshot, state, pins)
                names = json_object(snapshot / INDEX)["weight_map"].values()
                require_pinned_set(snapshot, dict.fromkeys(names), pins.shards)
            else:
                dtype = args.ple_dtype or "bf16"
                view = args.paths[1].absolute()
                if args.checkpoint == "kaio" and not args.check and not view.exists():
                    print("Qwen4 kaio: transferring GGUF-trained LoRA to the official BF16 base, "
                          "not reproducing the original 4-bit model.", file=sys.stderr)
                try:
                    normalize(snapshot, view, state=state, check=args.check, source=source, ple_dtype=dtype,
                              manifest_sha256=NORMALIZED_MANIFESTS[args.checkpoint, dtype])
                except (ValueError, IncompleteCheckpoint) as exc:
                    if not view.exists() and not view.is_symlink():
                        raise
                    print(f"Qwen4 checkpoint: {exc}. If the view is damaged, move the entire normalized view "
                          f"{view} aside and rerun scripts/prepare.sh. Keep the original snapshot.", file=sys.stderr)
                    return 3 if isinstance(exc, PinMismatch) else 2
                print(f"Qwen4 {args.checkpoint} ({dtype} embeddings) verified: {view}")
        elif args.snapshot_only:
            checkpoint_files(args.paths[0].absolute(), state, pins)
        else:
            prepare_view(*(path.absolute() for path in args.paths), pins=pins, check=args.check, state=state)
    except PinMismatch as exc:
        print(f"Qwen4 checkpoint: {exc}; the cache was not changed or fetched over. Move the file aside, "
              "then run scripts/prepare.sh", file=sys.stderr)
        return 3
    except IncompleteCheckpoint as exc:
        print(f"Qwen4 checkpoint: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print(f"Qwen4 checkpoint: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
