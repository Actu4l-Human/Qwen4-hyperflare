"""The one patched Flare runtime: its patch set and the directory that names it."""
import hashlib

# Applied in this order to the selected release.
VISION_PATCHES = {
    'hyperflare-vision-embeddings.patch': '6894dda14c860f18413fc06198c987f67a3a2e4a87c26bad4bc9d798efd3ddbf',
    'hyperflare-multi-vision.patch': '316ac9cceb8938fde7350f73c991688d688dd0fe70dfdb3a5d59a2e345ee6bf2',
    'hyperflare-retention.patch': '4c7df78f6cb6cc300ea32df2201ffa631e2c7f79df22b85fea1167872ba73219',
    # Upstream PRs #1266, #1288, #1320 and #1270, rebased onto the three local patches above.
    'hyperflare-pr1266-shared-snapshot-pages.patch': 'db2e5b61bf0b9ae7e974ec45845912c744f46f4d961954802822e052cd2ca918',
    'hyperflare-pr1288-speculative-occupancy-costs.patch':
        '1a8d3533ea6b5164c2d651deecab72913ac173f09d56f7ebc8c009770c7a8546',
    'hyperflare-pr1320-vision-slot-release.patch': '0089122fe43535da0f21bfa2970829a399e0f67a82475fbc7200d5b80c239a53',
    'hyperflare-pr1270-divergence-checkpoints.patch': 'c1fbe232aa8c9d9624015b68512e53bdddcc37bb0bd67e00e454024970228955',
    # Upstream PR #1377: maps cores exported on 4 KiB-page hosts on 64 KiB-page kernels.
    'hyperflare-pr1377-host-page-size.patch': '314d481aeaf79626025bf7cbcb18bda46c0f0f50dc3f6e4566bcf1045c023db0',
    # Local: a required Qwen tool call starts at the call instead of after free prose.
    'hyperflare-qwen-required-tool-entry.patch': 'f983d30613edfc31630d8f06e5e64083905e427e9273a8031175dc636e36f6a4',
    # Upstream PR #1352: a long message also checkpoints its last full prefill chunk when snapshot rows are free.
    'hyperflare-pr1352-chunk-end-checkpoints.patch': 'ed844f071eec14c165b05a46d770f8c602f13a902f7a1f4e44b12aea474d3c41',
}
# Flare cannot report its patches, so the directory names the set: changing it installs a new build.
PATCH_SET = hashlib.sha256(''.join(f'{n} {d}\n' for n, d in VISION_PATCHES.items()).encode()).hexdigest()[:12]


def runtime_dir(release):
    return f'flare-{release}-vision-{PATCH_SET}'
