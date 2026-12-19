"""Swift's pinned BF16 sources, consumed by Ignition's fused W4A16 expert loader."""
from collections import defaultdict

from qwen4_convert import PLE_PLANES, Source
from qwen4_view import COMMON_ASSETS, EXPERT, GEOMETRY, INDEX, PLE


# Published LFS SHA-256s, including the separate first expert shard.
SWIFT_SHARDS = {
    "model-00001-of-00033.safetensors": ("8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980", 3840087952),
    "model-00002-of-00033.safetensors": ("d2a8ff40a2b7c3b35748dea244a2ccd6e39a8cb7a9fffa27d5bf7e1afd40fefb", 3840087968),
    "model-00003-of-00033.safetensors": ("cfd22a6460b68b546f030d45ec2b3aadb8533ec7bf892ec7465f5fb17eaebe71", 3840087968),
    "model-00004-of-00033.safetensors": ("04315039a4bf4e8db8015ea58252997982064e70ff1c05de0f8b012d99e3b1be", 3840087968),
    "model-00005-of-00033.safetensors": ("41d12065433d708ff932f6afab0023fdf7a11cb739ed48cafd683614f583a044", 3840087968),
    "model-00006-of-00033.safetensors": ("d1ed925b6c04a25805199b398ddc6b36c13a65fe533a1d5760b98c3e6918fdce", 3840087968),
    "model-00007-of-00033.safetensors": ("0bd48269eebf069e28e7ae44f1b63313e10a69c2bcfa1319d2240d3a2d892751", 3840087968),
    "model-00008-of-00033.safetensors": ("c1db7c60efe11de5d13915f2fb76cbaff5377fc10ec1888aaf800c36cb893779", 3840087968),
    "model-00009-of-00033.safetensors": ("e46d2f21ee3bacce976e531a09bc08b37609e9ed4c4929cf9b973592b9efe640", 3840087976),
    "model-00010-of-00033.safetensors": ("5351b09ce9de1f430a3c50b90a1b6b6c17eef3b3299d8468ffc378b0908a5017", 3840087976),
    "model-00011-of-00033.safetensors": ("15c49a73ddea94af7d6e3b7ef0c343caddbbb25de974417b56a08634f04cbf4b", 2560058664),
    "model-00011-weights.safetensors": ("2f6864429a933004b4cde907b5f8bdfb1b16fb1332b947d6b4f35d02f916f0ec", 1097804424),
    "model-00012-of-00033.safetensors": ("ce12fc38d2b1bcdd1c465583992c5b358d52af3d3927af8875e796788fc9d4ba", 3758097056),
    "model-00013-of-00033.safetensors": ("dc57bc8f1668abbb17ac9071fed46b823fffcfcbbf1dae3b0371fbc151feafce", 3221226016),
    "model-00014-of-00033.safetensors": ("60114061802ccad46c6b34de50282f7be22da9308d70f6c4fdfc31f67e4cb600", 3221226016),
    "model-00015-of-00033.safetensors": ("d30042012bf8c5f8ffb1223756fcd6ff4425d97e5f54f7ff652a1e73beafcae3", 3221226016),
    "model-00016-of-00033.safetensors": ("1ed0ef5f43623e2fed7561999dcaef87ef0d5d4bb2dd8e14e76ca29808c71df5", 3221226016),
    "model-00017-of-00033.safetensors": ("7c8a838a76b748c694a4f6bf718ddd23f04382b1697f4239a546a796e7c2c819", 3221291688),
    "model-00018-of-00033.safetensors": ("09990e2ec7323932052d5056a21d723da7d7e709b229e6273899ba8b6c35ba10", 3221226016),
    "model-00019-of-00033.safetensors": ("6f46c9fdb0cf1feb08752bc38d246c6693f89fde8a6de37cc57b29a494675d67", 3238003368),
    "model-00020-of-00033.safetensors": ("f651bf2a90e9c23d9e8df16cd9cdb52a9e541940bf53ebe9bf963079a9e7c3fa", 3223389000),
    "model-00021-of-00033.safetensors": ("d01e85ca59a7cc7a0e2731a8ce8eeaa25640ba0c6d408e32bba3ed282b599bb2", 3225420480),
    "model-00022-of-00033.safetensors": ("1081b4e97d5d9b0ad5c5728dd0ecc096270222abf6ba5f81e334d13f057d2d9b", 3221226016),
    "model-00023-of-00033.safetensors": ("4caa88c5650dbd15ba658483b76da854dee750dc107884abd504c8f63fbff902", 3221242544),
    "model-00024-of-00033.safetensors": ("4e8d01c47dd89c1a09f499e7a4b4eb0eeeaffa9e307485df7ed058f8a126dbd2", 3221226016),
    "model-00025-of-00033.safetensors": ("0e8ac8c806fc9797c64114d5b35c418ffd6909cdd6ebc8eeb4e929653408d49e", 3222274720),
    "model-00026-of-00033.safetensors": ("b55947b3524f990d4a37835f552039ac90ee5dfa2438fbc71dffb2bccfc5bb6e", 3221226016),
    "model-00027-of-00033.safetensors": ("701a14a745bdab628a2217cf15c72b61ffc750f64d7a50e8c0949efa17dc4ce9", 3292529624),
    "model-00028-of-00033.safetensors": ("f72188d9e3c18470338a604583b9824619f8f54c7999715b51a1772fcbe49129", 3223323312),
    "model-00029-of-00033.safetensors": ("c3a0a5754e1b63e9120ebe878fe80ed06beafa3c89a65c7d6cdce1b33bb00414", 3221291704),
    "model-00030-of-00033.safetensors": ("96fad4766723fec4553de860b98c5ea7432563c2becd95666daf62e64c7ba879", 3221242544),
    "model-00031-of-00033.safetensors": ("35d1d678d52f1dd77b041bea8ebe1342496748ae8df0b494e8556ddf2e669ec0", 3990681312),
    "model-00032-of-00033.safetensors": ("51e81e7c4d586c433b4bd65843927084f93a390ade61e8770dfc1a7a8e6b23b4", 3983571640),
    "model-00033-of-00033.safetensors": ("ffc018d91c15f43d8d309093a3071263cfe92c39f6b5287cbbf45129eb493d64", 1775812056),
}
SWIFT_ASSETS = {
    "config.json": ("14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba", 3831),
    INDEX: ("fab374d1875c4253b5a86fea1adb86079b594248dc0dfa27c4958442f9d00bf9", 150077),
    **COMMON_ASSETS,
}


def _swift_tensors(stage, config, export, tensors):
    # Do not synthesize A4 input scales: these are fused, uncalibrated BF16
    # sources. The extended recipe quantizes one expert at a time at export.
    planes = [tensors.pop(f"{PLE}.shard_{i}.weight") for i in range(PLE_PLANES)]
    layers = {}
    for layer in range(GEOMETRY["num_hidden_layers"]):
        prefix = EXPERT.format(layer)
        for proj, shape in (("gate_up_proj", (256, 1024, 2048)), ("down_proj", (256, 2048, 512))):
            tensor = tensors[f"{prefix}.{proj}"]
            if tensor.dtype != "BF16" or tensor.shape != shape:
                raise ValueError(f"{prefix}.{proj}: expected BF16 {shape}")
        layers[prefix] = {"quant_algo": "BF16"}
    shards = defaultdict(dict)
    for name, tensor in tensors.items():
        shards[tensor.path.name][name] = tensor
    return shards, layers, planes


SWIFT = Source("ukisai/Swift-Qwen4-35B-A3B", "1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f",
               SWIFT_SHARDS, SWIFT_ASSETS, _swift_tensors)
