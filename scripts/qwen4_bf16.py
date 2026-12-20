"""Pinned BF16 Qwen4 and Mako sources and the OMP xhigh preview LoRA.

Use qwen4_view.py. Never import Hub Python or load a pickle. Each model
uses Swift's fused-expert conversion; only differing file pins are listed.
"""
from qwen4_convert import Generated, read_chunks, read_header
from qwen4_swift import SWIFT
from qwen4_view import INDEX, Pins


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

OMP_REPO = "harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview"
OMP_REVISION = "ecaef21bad89d58f2bd0f063fbf004355f2c9336"
OMP_PINS = Pins(
    {"adapter_model.safetensors": ("28fadd7f40b6124c418b4555679c7167cf7c07521f4f6b9bb7c33ab5b22428f7", 27537056)},
    {"adapter_config.json": ("358862b933b65eff968501beeb2a38cc9f471dff0e85ec67c8c86229d3420789", 1149)},
)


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
                raise ValueError("non-finite merged OMP projection")
            yield memoryview(output.view(torch.uint8).numpy()).cast("B")

    return Generated("BF16", weight.shape, chunks)


def omp_source(adapter):
    """Only the pinned r=32, alpha=64, attention-only adapter is supported."""
    def convert(stage, config, export, tensors):
        shards, layers, planes = QWEN.convert(stage, config, export, tensors)
        factors = read_header(adapter / "adapter_model.safetensors")
        for layer in range(3, 40, 4):
            for proj in ("q", "k", "v", "o"):
                stem = f"model.language_model.layers.{layer}.self_attn.{proj}_proj"
                name = stem + ".weight"
                w = tensors.get(name)
                a, b = (factors.pop(f"base_model.model.{stem}.lora_{part}.weight", None) for part in "AB")
                if w is None or a is None or b is None or a.shape[0] != 32:
                    raise ValueError(f"unexpected OMP adapter layout: {name}")
                shards[w.path.name][name] = merged_projection(w, a, b, scale=64 / 32)
        if factors:
            raise ValueError("unexpected additional OMP adapter weights")
        return shards, layers, planes

    return QWEN._replace(repo=OMP_REPO, revision=OMP_REVISION, convert=convert)
