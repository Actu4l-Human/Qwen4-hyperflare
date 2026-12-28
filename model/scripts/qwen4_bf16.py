"""Pinned BF16 Qwen4 and Mako sources and their supported LoRA projections.

Use qwen4_view.py. Never import Hub Python or load a pickle. Each model
uses Swift's fused-expert conversion; only differing file pins are listed.
"""
import json
from typing import NamedTuple

from qwen4_convert import Generated, read_chunks, read_header, read_pinned
from qwen4_swift import SWIFT
from qwen4_view import GEOMETRY, INDEX, Pins


def _shards(changes):
    return {**SWIFT.shards, **{f"model-{n:05d}-of-00033.safetensors": pin for n, pin in changes.items()}}


MAKO_PRO = SWIFT._replace(
    repo="SharkQuant/Mako-Pro-Qwen4-35B-A3B-BF16", revision="718c55cabaabc89cab704e8291eb876d912b6470",
    shards=_shards({
        19: ("f7d1d244bde07bcfb7d8fc1666ec357e9064c9e1ddbabbaac36ac6296ab5feb4", 3238003368),
        27: ("aedd6205890cd2145c52dc88f0b3a9d022dd2f4fcd25153ff4e3d0db9647578f", 3292529624),
        31: ("a1f5e5009a9650085faa3d8d9eb61b6f055d7aea171e8e0c3424b6b96024d045", 3990681312),
        32: ("0eac9e929a75de89a333a951e35c60ef12cad3f2355a7e56e7bd387f2fa4acf8", 3983571640),
        33: ("6187e33bcdca5e5949df2607b2e4056b2ae5a6833fc4069199d325d277dc7b0c", 1775812056),
    }),
)

MAKO_SPEED = SWIFT._replace(
    repo="SharkQuant/Mako-Speed-Qwen4-35B-A3B-BF16", revision="6a674c07968a0dcb787cba6dd6bbbdd9e6d18164",
    shards=_shards({
        19: ("f733ee9e6274c49e5c47301cf8cbb03524a06f703582dfd27f3344b8189820bd", 3238003368),
        27: ("9493b30385a16a7901b62a634093032fd89be50a08a3564ca7a48e8b18d1b089", 3292529624),
        31: ("325bad5574d5aea6cd17574957e7a46c490e09ceaa14ae8ffd38e1c8fe725ca8", 3990681312),
        32: ("08042d0141b8d9b6683a01aba4b378cef8f51603be46af29b90d6eb215e4eea9", 3983571640),
        33: ("a635d7ab35a053971d2ec0e959b4a8f3a7a20f84c90232b6836c6ebea85a6c6b", 1775812056),
    }),
)

QWEN = SWIFT._replace(
    repo="Qwen/Qwen4-35B-A3B", revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
    assets={**SWIFT.assets, INDEX: ("0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947", 150088)},
    shards=_shards({
        11: ("fffcdb3f48d07ba205a2c268e33de09fdbe8e6f84134a84f61c2f24bba984e81", 3657863056),
        12: ("40d540e2978e05d088f83514012da5d0af293fc93bfb6805922915eddc41bbfd", 3758097088),
        13: ("9f0e53b093e383e5094d78776288912ddd6f22cb455ae11911167e207d6f6561", 3221226048),
        14: ("b90ae5dfa42b65d406537bf7325bf66e2458e535271c8988b259ee7705d56cb0", 3221226048),
        15: ("c7981bd332476b6f129b9b06a082b5200792eaa23c78a8f66c45c78b601c93e0", 3221226048),
        16: ("d16bc0f0645b20b3e69b62c9b0ad70464cf4507158da52af3d4a41dbcea16eb6", 3221226048),
        17: ("29ff0d4b9865f8f3eb8f9b880838d694784f2d30e073ce9778db59d221be74bb", 3221291720),
        18: ("a09b09057cdb1621da2715158b94b9f90ba69aec5ca7e2e854fdd0ef7e3bab2a", 3221226048),
        19: ("3aef173e0c7d7d9d57cad34ca7fd8ddf25cd388d954b66584351a1cbe1477ee8", 3238003400),
        20: ("5fe2bf09c2b79565ba1e7ca0b9073696b2c7f640c4fbae14ea764b7e1cfaee29", 3223389032),
        21: ("3ce355340220964cec43e80402abdead97509ced363795275813aa17111f0607", 3225420512),
        22: ("f3c4b078e4cbe7922797294fbabe4a2c9d53c86dce2f1248a7efbbe6e1120e84", 3221226048),
        23: ("87a0ffac7540780cd412f98ffffd4036b1f944699bd59c8fea445e3f24eac4a4", 3221242576),
        24: ("47f2123ba0debbacf836e9eba9c14b41455f1ffb9a290e55938900f8436a4285", 3221226048),
        25: ("6431fbd1cc52602fb46e742c2a216522212ed3ba4cebc157a107b0251bcb86be", 3222274752),
        26: ("8c23f517390f25e7c0055f106d3e62617f36a8e8155c4b11564d1ff1713baba8", 3221226048),
        27: ("eaa49b3fea36f5f95493041e681e93bb87b593a5e96d64a852cc7200bb0c2f3a", 3292529656),
        28: ("bc0b4441e9367b0bac72c40d5dc34ae289237c9bb9890f1c7d5e74f87f655990", 3223323344),
        29: ("52b574aedde474bc0628d10f5ba200cc7940ae6827ca9925ec438ef0fc058e4c", 3221291736),
        30: ("e740b7b0c20952d7b1469da82fe041473f8e5527b93f71781b4c894050ffc865", 3221242576),
        31: ("666d902ca53b8fe0be9053cb79a30337ded64a500432c16094e75c77c9e0f0b3", 3990681344),
        32: ("38bdaf8a27f15e6d82ae29932db913535edf8cff958e08f18d55a12726930a24", 3983571640),
        33: ("2d1211f241b8887c6b9cd19a67b52e0ddb8d5d23dc33d9fbb9e6dd9e09c1de6e", 1775812056),
    }),
)
del QWEN.shards["model-00011-weights.safetensors"]


# Same tokenizer, architecture, index, tensor shapes and shard lengths as QWEN.
# Both controls go through the same fused BF16 -> W4A16 export, independently
# of the production Unbound ModelOpt W4A4 checkpoint.
_UNBOUND_DIGESTS = (
    "c52864e9940cd7743550e0578f6a18089fa6df16ea43d17b2600d9015edd3372",
    "6ee5750ca19af89d0c255bbe76d82a3ae48ed003250144b86c46966519f3a6ef",
    "10f5c7faf7a7815d88d18df59a15e9e2b5f33e3108b51fa1c2b2d4fd64bd91b2",
    "fbaaf514921a46cf2b012b1463f7b748f9dbd2cb314ad3c6bd8f9609dda9aace",
    "40aacbf8c2805d110932fea3c806d9a946c15c27346dcadff99303dcf3acd1d3",
    "f6ae366dc854a1f273510b5720376c9b2911e755e4a599bc7151c635feeac462",
    "eea96665319a02d4103e3b30f736567f5a85bbf87dfa026880b4e4f28e8ccaaa",
    "8e68b48287b3361b7c2062bae2a08f5144a50442f04e41ea59f49e5e1415a60b",
    "7ff3d0f25b0899a08d8a00edc0745bafb4a04e71b312093446b3d10493d12847",
    "f1bcd92c7b453c82116b264dde0c67652d36abead7365f45d84f89a45b7d6bb4",
    "5aaec64314bd02ae06bd1ef5f1868d6f9803a45139db9f5fe076a7e51b394eeb",
    "8c2b6db41176384cedc8e3c4ca4d9ff70cc4f732f086821cffdd4e79b8358494",
    "5fd2fcb32f50219e126a70b18d6de701a83aa4ad03c69f82c594fcb3631bc4b3",
    "500a004d21f07ef3b693a30c6cd6b9c6ec416c023ab34a7785c56c51f9621593",
    "8fcb21b0b724b6d2f8588bec5b7815d9f6937fb25d915e9eb40f8746c7dbd05a",
    "536de74ffa4540069bfea58a73b2bdcf5ceaca50bc2626314b59e9c8e802917e",
    "382250df587d59ea12389e27b0ed9e597b51334eb887fa0f98cd2c0d53e7db51",
    "2a371c253058ecd9b9cd43df08592810ffe98beca8a342e75ae3570939586927",
    "29e001e4dadcf9c94ad8d2d948a1510136b5a444c2f12235436da2c9d9d1c2d6",
    "36f987806e6c24beaf43ce9b44b409c70e2807c25cfd687fc645f42a892a3c41",
    "82b16f95285067beea78a216ac55bcb292e6a82eb05a90e1dd125dad2b90ad5c",
    "7c622c066ebcdfc505aa96d641e3055af81226a2f0800ffdf4eb5e5f73d59884",
    "aeca74e33f4f8f4661a2f138bcd349ae0965efa48c1d61f9ca349d908e9be024",
)
UNBOUND_BF16 = QWEN._replace(
    repo="nokeepai/Qwen4-35B-A3B-Unbound", revision="51d1db697eb4613ba5aa478d485f0df0feb06190",
    shards={**QWEN.shards, **{
        name: (digest, QWEN.shards[name][1])
        for name, digest in zip((f"model-{i:05d}-of-00033.safetensors" for i in range(11, 34)),
                                _UNBOUND_DIGESTS, strict=True)
    }},
)


class Adapter(NamedTuple):
    repo: str
    revision: str
    pins: Pins


# Pins are relative to --adapter, the directory containing both files.
ADAPTERS = {
    "omp": Adapter(
        "harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview", "ecaef21bad89d58f2bd0f063fbf004355f2c9336",
        Pins({"adapter_model.safetensors": ("28fadd7f40b6124c418b4555679c7167cf7c07521f4f6b9bb7c33ab5b22428f7", 27537056)},
             {"adapter_config.json": ("358862b933b65eff968501beeb2a38cc9f471dff0e85ec67c8c86229d3420789", 1149)})),
    "pi": Adapter(
        "harness-hub/Qwen4-35B-A3B-pi-adapted", "a611deb0aa902252cea5898bdbef556713887fed",
        Pins({"adapter_model.safetensors": ("5f061474dc444496764d8f69412aba779024b3918b0a2ac1412547e28c6cf482", 27537056)},
             {"adapter_config.json": ("6a61af19e908ab2faf632ae651ecddf21c7ce5fee0f8f231e322a5b971c7a5ab", 1148)})),
    "kaio": Adapter(
        "kaio-compute/qwen4-35b-a3b-tool-calling-lora", "a7cf93894780b83e713c91f6a32a31c3c932c741",
        Pins({"adapter_model.safetensors": ("2e604a41e6773e2fc34dfb389dd69d157bda9f13c1555c04ad831d35a4cb2c49", 57052240)},
             {"adapter_config.json": ("49cba88b13eab3d90abec01588f10e49c32ade610998a3dee8359c89d0e93fce", 1607)})),
    "super": Adapter(  # r32/ only
        "pragmaticcs/Qwen4-35B-A3B-Pi-Hermes-OpenCode-Codex-OMP-Merged-SuperAdapter",
        "9b8d0ebd9ac8a0f5a5413aa30c43f5f97df1ac26",
        Pins({"adapter_model.safetensors": ("86d7d1c51b5df501cb68fa71149096864f17b2dffa0807df970eff047dbe7459", 27537024)},
             {"adapter_config.json": ("8c9f5e9f3f62beab661a464a7fb658366948ad361d87ed79d4326f5025d1eec6", 1149)})),
}


def merged_projection(weight, a, b, *, scale):
    """W + (alpha/r) B A. Fixed FP32 accumulation order, one BF16 rounding."""
    if (weight.dtype != "BF16" or a.dtype != "F32" or b.dtype != "F32" or len(weight.shape) != 2
            or len(a.shape) != 2 or len(b.shape) != 2 or a.shape[0] != b.shape[1]
            or (b.shape[0], a.shape[1]) != weight.shape):
        raise ValueError("adapter and attention projection do not match")

    def chunks():
        import torch
        # Bound temporary tensors, including on machines without an efficient
        # BF16 GEMM. Separate multiply/add avoids BLAS-dependent reduction order.
        left, right = (torch.frombuffer(next(read_chunks(t, t.nbytes)), dtype=torch.float32).view(t.shape)
                       for t in (b, a))
        n = weight.shape[1]
        for i, buf in enumerate(read_chunks(weight, 256 * n * 2)):
            base = torch.frombuffer(buf, dtype=torch.bfloat16).view(-1, n)
            rows = left[i * 256:i * 256 + len(base)]
            delta = torch.zeros_like(base, dtype=torch.float32)
            for j in range(right.shape[0]):
                delta.add_(rows[:, j:j + 1] * right[j])
            output = delta.mul_(scale).add_(base).to(torch.bfloat16)
            if not torch.isfinite(output).all():
                raise ValueError("non-finite merged LoRA projection")
            yield memoryview(output.view(torch.uint8).numpy()).cast("B")

    return Generated("BF16", weight.shape, chunks)


def merged_projections(target, config, factors, tensors):
    """Consume every pinned PEFT pair exactly once, without executing its module selectors."""
    # Kaio saved the text-only CausalLM namespace, not ConditionalGeneration's
    # language_model wrapper. Its F32 LoRAs are ordinary PEFT matrices, not GGUF
    # blocks. Transfer to the official BF16 base is not a reproduction of Q4.
    kaio = target == "kaio"
    base = "unsloth/Qwen4-35B-A3B-GGUF" if kaio else QWEN.repo
    if (config["base_model_name_or_path"] != base or config["peft_type"] != "LORA"
            or config["bias"] != "none" or any(config.get(key) for key in (
                "rank_pattern", "alpha_pattern", "fan_in_fan_out", "use_rslora", "use_dora", "lora_bias"))):
        raise ValueError(f"{target}: unsupported adapter configuration")
    # All four configs use a single rank and alpha, with no per-module overrides.
    # Pi/OMP: 64/32; Super r32: 32/32; Kaio (including GDN): 16/16.
    rank = config["r"]
    scale = config["lora_alpha"] / rank
    prefix = "base_model.model.model." if kaio else "base_model.model.model.language_model."
    merged = {}
    for layer in range(GEOMETRY["num_hidden_layers"]):
        if layer % 4 == 3:
            block, projections = "self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")
        elif kaio:
            block, projections = "linear_attn", ("in_proj_qkv", "in_proj_z", "out_proj")
        else:
            continue
        for proj in projections:
            stem = f"layers.{layer}.{block}.{proj}"
            name = f"model.language_model.{stem}.weight"
            w = tensors.get(name)
            a, b = (factors.pop(f"{prefix}{stem}.lora_{part}.weight", None) for part in "AB")
            if w is None or a is None or b is None or a.shape[:1] != (rank,):
                raise ValueError(f"{target}: missing projection, incomplete pair or wrong adapter rank: {name}")
            try:
                merged[name] = merged_projection(w, a, b, scale=scale)
            except ValueError as exc:
                raise ValueError(f"{target}: {name}: {exc}") from exc
    if factors:
        raise ValueError(f"{target}: unsupported additional adapter weight: {next(iter(factors))}")
    return merged


def adapter_source(target, adapter):
    spec = ADAPTERS[target]

    def convert(stage, config, export, tensors):
        shards, layers, planes = QWEN.convert(stage, config, export, tensors)
        settings = json.loads(read_pinned(adapter / "adapter_config.json", spec.pins.assets["adapter_config.json"]))
        factors = read_header(adapter / "adapter_model.safetensors")
        for name, projection in merged_projections(target, settings, factors, tensors).items():
            shards[tensors[name].path.name][name] = projection
        return shards, layers, planes

    converter_id = "omp_source.<locals>.convert" if target == "omp" else "qwen4-bf16-lora/1"
    return QWEN._replace(repo=spec.repo, revision=spec.revision, convert=convert, converter_id=converter_id)
