"""Install the project-local Spark runtime or exporter; never install into the user's PATH."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile

from qwen4_assets import install_build_tools, install_flare, install_rust
from spark_prereqs import ensure_prerequisites


PROJECT = Path(__file__).resolve().parents[1]
HYPERFLARE = '395a4a2185b16318098862e7cdcdc34799d68de8'
RECIPES = '8b3f1bccb15081df973e6d62da1f382de5937c57'
# One release builds the attachment exporters and the runtime that serves their cores.
HYPERFLARE_0711 = 'bf94837e48acaba844eea1718be6f32c2115d4c2'
RECIPES_0711 = '92d9f7f3f32347698bef4111c2bcd6d4d7fba1f9'
EXPORTER_PYTHON = 'cpython-3.12.16-linux-aarch64-gnu'
# #417 changes just this component in the recipe package; its parent file
# is byte-identical to RECIPES. Do not pull in unrelated branch changes.
HC_REVISION = '12bc3ae234af855eca6aba58ba7d6a4379c72c00'
HC_SOURCE = 'hyperflare_recipes/components/hyperconnection_combine.py'
HC_SHA256 = 'b701a393fc3352b87b575d2b3dfb37fd1d8ec1cc7b03d6cd9348b5d6ee624a02'
_VISION_RUNTIME = 'runtime-0.7.11-vision'
_VISION_REVISION = HYPERFLARE_0711
_VISION_PATCHES = {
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
}
# One runtime per managed release: the stock 0.7.5 archive, and the patched source
# build that serves every 0.7.11 core, with or without the attachment cache.
RUNTIMES = {
    'runtime': ('flare', '0.7.5'),
    # The help text cannot tell patch sets apart; a new patch set needs a new directory.
    _VISION_RUNTIME: ('flare-0.7.11-vision', '0.7.11'),
}
GB10 = '2a609f33da9d1704204503b8eb5a30cceb9d9133'
# Commit plus a digest of the exact b12x source tree used in each benchmark.
KERNELS = {
    'exporter-gb10-dec19': ('b0e67f2f8c58be337a13abf65f81694fd95370a9',
                            '5e16cc7c712fd90789a121763959b9072693335f131aa4269feedcd9f342918e'),
    'exporter-qsa': ('6ef5eec05c32efae57d29138401d9c89e6d78ccb',
                     '6ae4bc1617b24e933c39c83417fc18156eec34aef181d61eaf3e4e99584e329d'),
    'exporter-gb10': (GB10, '7435a70b45192b94b08cb7a6ef6b112504f08ac926df6f964727794a4c57391b'),
    'exporter-gb10-tc': (GB10, 'c14212e1d5674fa8e8577c03da1c8a483b62843c00e3d3f95233543c91d193bf'),
    'exporter-gb10-pipeline': (GB10, 'c8de5164021bec7857d60c72d88a4b6bb29aaf735054d8e8651bb90ae3e49c43'),
}
# These are independent ports against the patched release, not a moving upstream branch.
NEXT = ('packed', 'drafters', 'next', 'native')
EXPORTERS_0711 = {
    'exporter-0.7.11-multi-vision': (
        'patches/hyperflare-qwen4-079-base.patch',
        'patches/hyperflare-qwen4-079-multi-vision.patch',
    ),
    # The same recipe with two more pinned drafters. Dari installations keep their exporter.
    'exporter-0.7.11-multi-vision-drafters': (
        'patches/hyperflare-qwen4-079-base.patch',
        'patches/hyperflare-qwen4-079-multi-vision.patch',
        'patches/hyperflare-qwen4-079-drafters.patch',
    ),
    'exporter-0.7.11-bf12': (
        'patches/hyperflare-recipes-bf12-csr.patch',
        'patches/hyperflare-qwen4-079-base.patch',
        'patches/hyperflare-qwen4-079-multi-vision.patch',
        'patches/hyperflare-qwen4-079-bf12-head.patch',
    ),
}
EXPORTERS = {
    'exporter': (),
    'exporter-drafters': ('drafters',),
    'exporter-packed': ('packed', 'drafters'),
    'exporter-nvfp4-kv': ('nvfp4-kv',),
    'exporter-next': NEXT,
    **{f'exporter-next-{name}': (*NEXT, name) for name in
       ('agent-merge', 'hybrid-experts', 'replay', 'hybrid-draft', 'vision-embeddings', 'layer-pacing',
        'hidraft', 'mse-head', 'sorted-head', 'compact-verify', 'pdl')},
    'exporter-next-adaptive-draft': (*NEXT, 'hybrid-draft', 'adaptive-draft'),
    'exporter-next-multi-vision': (*NEXT, 'vision-embeddings', 'multi-vision'),
    'exporter-next-qsa-index': NEXT,
    'exporter-next-hc': NEXT,
    'exporter-next-accurate': (*NEXT, 'accuracy'),
    'exporter-next-accurate-hc': (*NEXT, 'accuracy'),
    **{component: ('packed', 'drafters') if component == 'exporter-gb10-dec19' else ('drafters',)
       for component in KERNELS},
    **EXPORTERS_0711,
}
COMPONENTS = (*RUNTIMES, *EXPORTERS)
INPUTS = {
    'patches/hyperflare-prepare-deps.patch': '9c99ec0f339084103b0288761b8fd17336fdfa35c809026f75d0f44242ffb65e',
    'patches/hyperflare-qwen4-ple.patch': 'af98728d3c949900d4bdb342e3e8e754d32bf49cbe482a44b134cd7dad86297a',
    'patches/hyperflare-qwen4-kv-tail.patch': '73714a33b7b83214d75a2c88f9913ced859745980a265761549c05e5dcd16736',
    'patches/hyperflare-qwen4-drafters.patch': '0061a3eab543997b1c7e542c308e97fe84f3b2d2a49a550a0fba3b6d10874eb7',
    'patches/hyperflare-qwen4-packed.patch': 'a785efacf09b220dbe32bf81189908fd7db951c5229333646541db6136f32232',
    'patches/hyperflare-qwen4-next.patch': 'ce262326ad3f2591091da58ab1f99c3847111cf8465a3e49ec8b70fd2e18605b',
    'patches/hyperflare-qwen4-agent-merge.patch': '7e45a9512005e0e28643aeb5d12423256011417374d596a6b73a2b66c967ac1c',
    'patches/hyperflare-qwen4-hybrid-experts.patch': '5e6b20ff21eb5f4ce1e2b04815af9e550c6465aca4cbb166e2105a4ae18014f9',
    'patches/hyperflare-qwen4-replay.patch': 'fc135ce5369a53a78f1fd3e8341bf6e248c689db488d668bfc90d6eb752471dc',
    'patches/hyperflare-qwen4-hybrid-draft.patch': '936c7dbbea51aa51ef9a4d3c8a4b162285492b9f74a6e6f3058ccc4033571a93',
    'patches/hyperflare-qwen4-vision-embeddings.patch': '83a8a39ea6a68f2ae35ace2235dcd87680ccb9095649785e68d234e63a342403',
    'patches/hyperflare-qwen4-layer-pacing.patch': '5abba04b55af324d022c00360179df665e80a5d5e0e34e55ee142afe2c3db212',
    'patches/hyperflare-qwen4-hidraft.patch': '18705348d9d7b592a0eef7d1716bd55ddc05a4c042963ebe10fa6541f058e72b',
    'patches/hyperflare-qwen4-adaptive-draft.patch': '541dd1183bed3f83ba58ba864d290d1a1c46c66527e769083e92e5b54c48831e',
    'patches/hyperflare-qwen4-multi-vision.patch': '8c781c79ff1c85d2f9a2a7f3cd10b3a80795b994535f48fc8c23d6477629cf78',
    'patches/hyperflare-qwen4-mse-head.patch': '77cf7ba653a3e089c251670be711a2af7c9c92830b138969a1a43c4940aa24e5',
    'patches/hyperflare-qwen4-sorted-head.patch': '453d75d985e244f0abac358c9bc6b86383ebdafa32105f6b4eaf0dd60be317a2',
    'patches/hyperflare-qwen4-compact-verify.patch': '44b583fe6743e2b68ff0a57085e3f911caa341f361dc986b8568b85f59b4834d',
    'patches/hyperflare-pdl.patch': '56dce5217784db66e33fb23d8e05b7d85b9cb605fd2cfaead6477df13724dc74',
    'patches/hyperflare-qwen4-pdl.patch': '566aecd80c234fc12636da4a208f44818272776aef8643baf94b8cd3ba51962c',
    'patches/flashinfer-grouped-qsa.patch': '5c68be91f79a60c2e478c6d76f2f12a0048df4ef701c9a3de5da8237b22f8f19',
    'patches/hyperflare-qwen4-native.patch': 'edd16443569dc9863d448a38e7feb69ba86372ca9a52299dfc304fd003d8c037',
    'patches/hyperflare-qwen4-accuracy.patch': 'da3bcd82630782ce0efa390d9422b8e8d29fdad3173acb48da07906fe32ff549',
    'patches/flashinfer-qwen4-four-warps.patch': '6acd2f387e858c260e183544739c5d27c89ae5cb84049cb9a0c087232c208e47',
    'patches/hyperflare-qwen4-nvfp4-kv.patch': '399c01609c050f8a65858daa25209fee2766ddf920274b77058cee6ef829b7e9',
    'patches/flashinfer-gb10-tc.patch': '7b64ee7b561ea5699a158fdc6cb3398f8bd352b4f4f7f4e9325a290835a254aa',
    'patches/hyperflare-no-gpu-kv-codec.patch': '31590dd0a40253cc498c16c0dfcf49b5fea5b23f805b5e0fc80327aa09b1de23',
    'patches/hyperflare-forward-cache-python.patch': '3c66f5af7046faacd6ea00870d762679918fd028aa4a64a487614684d0165481',
    'patches/hyperflare-qwen4-079-base.patch': '76b924a8ef0589e074a76f9b50902d0cccfd65a14aec9a905fb2c55b71154db9',
    'patches/hyperflare-qwen4-079-multi-vision.patch': 'cf317eca110bece151252c3d573ddc132ecd799cc9077ece88086d8eb51d0fbf',
    'patches/hyperflare-qwen4-079-drafters.patch': 'f82831a4e5d6411b1044360da2a73953be256cb37b01808e24ea5467d8da19dd',
    'patches/hyperflare-recipes-bf12-csr.patch': 'db8b564ec478d7e41df78afce69168fdb61fc331a84a6ec015a35a50f78b965e',
    'patches/hyperflare-qwen4-079-bf12-head.patch': '3d33e92bc9a533151ec741ff990542bd80f8230e7288eea540c8ad60f7ba6cc8',
    'requirements/uv.lock': '999ceb8e401414789fdc9dcbf97055d11c7d333937e6e7ec7a1180e66139aae2',
    'requirements/uv-079.lock': 'c1d30b2be8253e88e94f728e5d578f8fd504a54773b1d999b94c77041d89b346',
}


def check_host():
    if os.geteuid() == 0:
        raise RuntimeError('Run the Spark setup as your normal user, not root.')
    if (sys.platform != 'linux' or platform.machine() != 'aarch64'
            or platform.freedesktop_os_release()['ID'] != 'ubuntu'):
        raise RuntimeError('Automatic setup requires DGX Spark (Ubuntu arm64). '
                           'For a manual installation set FLARE_BIN and IGNITION_BIN.')


def _verify_kernels(source, expected):
    digest = hashlib.sha256()
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise RuntimeError('unexpected symlink in experimental kernels')
        if not path.is_dir():
            digest.update(path.relative_to(source).as_posix().encode() + b'\0')
            with path.open('rb') as f:
                digest.update(hashlib.file_digest(f, 'sha256').digest())
    if digest.hexdigest() != expected:
        raise RuntimeError('experimental b12x source SHA-256 mismatch; refusing to install')


def _kernel_source(stage, component, run):
    revision, digest = KERNELS[component]
    package = 'flashinfer/experimental/b12x'
    repo = stage / 'kernel-source'
    # #547 spans several commits. Take only the kernel diff, not its older base.
    pipeline = ('c3cd65bd46d363fbdec7d05109a7595935d667e5', '2b9fc91eb88dea6757e854eddf5d86fdcfc4830c')
    extra = pipeline if component == 'exporter-gb10-pipeline' else ()
    run('git', 'init', '-q', repo)
    git = ('git', '-C', repo)
    run(*git, 'fetch', '--no-tags', '--depth=1', 'https://github.com/local-inference-lab/flashinfer.git',
        revision, *extra)
    run(*git, 'checkout', '-q', revision, '--', package)
    if extra:
        patch = stage / 'pipeline.patch'
        with patch.open('xb') as output:
            run(*git, 'diff', '--full-index', *pipeline, '--', package, stdout=output)
        run(*git, 'apply', patch)
    elif component == 'exporter-gb10-tc':
        run(*git, 'apply', PROJECT / 'patches/flashinfer-gb10-tc.patch')
    _verify_kernels(repo / package, digest)
    return repo / package


def _build_environment(stage):
    # The toolchain and caches are project-local; nothing inherits Hub tokens,
    # ambient Git configuration, or installer/compiler overrides from the caller.
    return dict(HOME=str(stage), PATH=f'{stage}/rust/bin:/usr/bin:/bin', LC_ALL='C.UTF-8',
                GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0',
                GIT_ALLOW_PROTOCOL='https', CARGO_HOME=str(stage.parent / 'cache/cargo'),
                CARGO_BUILD_JOBS='10', CARGO_NET_GIT_FETCH_WITH_CLI='true',
                CUDA_HOME=os.environ.get('CUDA_HOME') or '/usr/local/cuda')


def build_vision_runtime(stage, lock_fd):
    print('[setup] Downloading and verifying the Rust build tools...', flush=True)
    install_rust(stage)
    env = _build_environment(stage)
    env['PATH'] = f"{stage}/rust/bin:{env['CUDA_HOME']}/bin:/usr/bin:/bin"
    env['CARGO_TARGET_DIR'] = str(stage / 'target')

    def run(*args, cwd=stage):
        subprocess.run(args, cwd=cwd, env=env, check=True, stdin=subprocess.DEVNULL, pass_fds=(lock_fd,))

    source = stage / 'hyperflare'
    release = RUNTIMES[_VISION_RUNTIME][1]
    print(f'[setup] Fetching the pinned Flare {release} source...', flush=True)
    run('git', 'init', '-q', source)
    run('git', '-C', source, 'fetch', '--no-tags', '--depth=1',
        'https://github.com/NVIDIA/hyperflare-inference.git', _VISION_REVISION)
    run('git', '-C', source, 'checkout', '-q', '--detach', _VISION_REVISION)
    for name in _VISION_PATCHES:
        run('git', '-C', source, 'apply', stage / name)
    print(f'[setup] Building Flare {release} with attachment vision cache, turn retention, four upstream scheduler '
          'fixes, the 64 KiB-page host mapping fix and required Qwen tool calls. This can take a while.', flush=True)
    run(stage / 'rust/bin/cargo', 'build', '--locked', '--release', '--manifest-path',
        'flare-cli/Cargo.toml', '--bin', 'flare', cwd=source)
    return stage / 'target/release/flare'


def build_exporter(stage, lock_fd, component):
    print('[setup] Downloading and verifying uv and the Rust build tools...', flush=True)
    install_build_tools(stage)
    cache = stage.parent / 'cache'
    venv = stage / 'venv'
    env = _build_environment(stage) | dict(UV_CACHE_DIR=str(cache / 'uv'), UV_PROJECT_ENVIRONMENT=str(venv))

    def run(*args, stdout=None):
        # A surviving build subprocess must keep a retry from reclaiming its cwd.
        subprocess.run(args, cwd=stage, env=env, check=True, stdin=subprocess.DEVNULL,
                       stdout=stdout, pass_fds=(lock_fd,))

    is_0711 = component in EXPORTERS_0711
    hf_rev = HYPERFLARE_0711 if is_0711 else HYPERFLARE
    rec_rev = RECIPES_0711 if is_0711 else RECIPES
    print('[setup] Fetching the pinned Hyperflare and Qwen4 recipe sources...', flush=True)
    for directory, repo, revision in (
        ('hyperflare', 'NVIDIA/hyperflare-inference', hf_rev),
        ('recipes', 'local-inference-lab/hyperflare-recipes', rec_rev),
    ):
        run('git', 'init', '-q', directory)
        run('git', '-C', directory, 'fetch', '--no-tags', '--depth=1', f'https://github.com/{repo}.git', revision)
        run('git', '-C', directory, 'checkout', '-q', '--detach', revision)
    run('git', '-C', 'hyperflare', 'apply', PROJECT / 'patches/hyperflare-prepare-deps.patch')
    if is_0711:
        run('git', '-C', 'hyperflare', 'apply', PROJECT / 'patches/hyperflare-no-gpu-kv-codec.patch')
        run('git', '-C', 'hyperflare', 'apply', PROJECT / 'patches/hyperflare-forward-cache-python.patch')
        for patch in EXPORTERS_0711[component]:
            run('git', '-C', 'recipes', 'apply', PROJECT / patch)
    else:
        if component == 'exporter-next-pdl':
            run('git', '-C', 'hyperflare', 'apply', PROJECT / 'patches/hyperflare-pdl.patch')
        run('git', '-C', 'recipes', 'apply', PROJECT / 'patches/hyperflare-qwen4-ple.patch',
            PROJECT / 'patches/hyperflare-qwen4-kv-tail.patch')
        for patch in EXPORTERS[component]:
            run('git', '-C', 'recipes', 'apply', PROJECT / f'patches/hyperflare-qwen4-{patch}.patch')
    if component.endswith('-hc'):
        run('git', '-C', 'recipes', 'fetch', '--no-tags', '--depth=1',
            'https://github.com/local-inference-lab/hyperflare-recipes.git', HC_REVISION)
        run('git', '-C', 'recipes', 'checkout', HC_REVISION, '--', HC_SOURCE)
        if hashlib.sha256((stage / 'recipes' / HC_SOURCE).read_bytes()).hexdigest() != HC_SHA256:
            raise RuntimeError('SM121 hyperconnection component digest mismatch')
    kernels = _kernel_source(stage, component, run) if component in KERNELS else None
    # Upstream's Python lock is unchanged from 0.7.9 through 0.7.11.
    lockfile = 'requirements/uv-079.lock' if is_0711 else 'requirements/uv.lock'
    shutil.copyfile(PROJECT / lockfile, stage / 'hyperflare/uv.lock')
    print('[setup] Building Ignition and installing the locked preparation environment. This can take a while.',
          flush=True)
    uv = stage / 'uv/uv'
    # uv clones its pinned Git dependencies from its own local object cache.
    env['GIT_ALLOW_PROTOCOL'] = 'https:file'
    # Ubuntu 26.04 ships no Python 3.12. uv verifies this CPython build against the digest
    # pinned in its own release; it lives outside the stage because every exporter venv links to it.
    env['UV_PYTHON_INSTALL_DIR'] = str(stage.parent / 'python')
    run(uv, 'python', 'install', EXPORTER_PYTHON)
    run(uv, 'sync', '--locked', '--require-build-hashes', '--project', 'hyperflare',
        '--python', EXPORTER_PYTHON, '--managed-python', '--no-python-downloads', '--extra', 'prepare')
    run(uv, 'pip', 'install', '--python', venv / 'bin/python', '--no-deps', '--no-build-isolation', './recipes')
    if component == 'exporter-next-qsa-index':
        # Patch copies, never uv's hardlinked files or another exporter.
        relative = Path('b12x/attention/qsa')
        installed = venv / 'lib/python3.12/site-packages/flashinfer/experimental' / relative
        patched = stage / 'recipes' / relative
        patched.mkdir(parents=True)
        for name in ('_contract.py', '_kernels.py'):
            shutil.copyfile(installed / name, patched / name)
        run('git', '-C', 'recipes', 'apply', PROJECT / 'patches/flashinfer-grouped-qsa.patch')
        for name in ('_contract.py', '_kernels.py', '_grouped.py'):
            (patched / name).replace(installed / name)
        run(venv / 'bin/python', '-I', '-c', 'import b12x.attention.qsa._grouped')
    if 'accuracy' in EXPORTERS[component]:
        # uv can hardlink files to its cache. Patch a separate copy under the
        # private source tree and atomically replace only this venv's file.
        relative = 'flashinfer/experimental/b12x/attention/qsa/_tuning.py'
        installed = venv / 'lib/python3.12/site-packages' / relative
        patched = stage / 'recipes' / relative
        patched.parent.mkdir(parents=True)
        shutil.copyfile(installed, patched)
        run('git', '-C', 'recipes', 'apply', PROJECT / 'patches/flashinfer-qwen4-four-warps.patch')
        if hashlib.sha256(patched.read_bytes()).hexdigest() != 'ee0d1c542476a30cc1a139babb65bccf134b38e7198383d0e26eefb056d36d6d':
            raise RuntimeError('unexpected FlashInfer sparse attention tuning source')
        patched.replace(installed)
        run(venv / 'bin/python', '-I', '-c', 'import b12x.attention.qsa')
    if kernels:
        # Replace only the subpackage in this unpublished venv, not uv's shared
        # files or any installed exporter. Keep the original tree for comparison.
        installed = venv / 'lib/python3.12/site-packages/flashinfer/experimental/b12x'
        installed.rename(stage / 'original-b12x')
        kernels.rename(installed)
        shutil.rmtree(stage / 'kernel-source')
        run(venv / 'bin/python', '-I', '-c', 'import b12x, b12x.preparation')
    run(venv / 'bin/python', '-I', '-c', 'import flare_heliopause, hyperflare_recipes, ignition, huggingface_hub')
    run(venv / 'bin/ignition', 'export', '--help', stdout=subprocess.DEVNULL)


def _reclaim_interrupted(root, lock_fd):
    # A directory name alone is not evidence of an interrupted installation.
    # Only unfinished stages carry a hard link to this checkout's locked inode.
    lock = os.fstat(lock_fd)
    if lock.st_nlink == 1:
        return
    for stage in root.glob('build-*'):
        info = stage.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            continue
        try:
            marker = (stage / '.installing').lstat()
        except FileNotFoundError:
            continue
        if os.path.samestat(marker, lock):
            shutil.rmtree(stage)


def _verify_vision_runtime(binary, home, lock_fd):
    if binary.is_symlink() or not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError('missing regular Flare executable')
    env = dict(HOME=str(home), PATH='/usr/bin:/bin', LC_ALL='C.UTF-8')

    def probe(*args):
        return subprocess.check_output([binary, *args], env=env, stdin=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, timeout=15, pass_fds=(lock_fd,))

    try:
        release = RUNTIMES[_VISION_RUNTIME][1]
        if probe('--version').strip() not in (b'flare 0.0.0', f'flare {release}'.encode()):
            raise RuntimeError(f'unexpected Flare version (expected {release} or the untagged 0.0.0 build)')
        flags = set(re.findall(rb'^\s*(?:-[a-zA-Z],\s+)?(--[a-z][a-z0-9-]*)(?=\s|$)',
                               probe('run', '--help'), re.MULTILINE))
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('cannot inspect the Flare executable') from exc
    if b'--vision-attachment-cache-entries' not in flags:
        raise RuntimeError('Flare does not support --vision-attachment-cache-entries')
    legacy_flags = {b'--mtp-adaptive-verification-alpha', b'--mtp-max-verification-token-budget'}
    if b'--scheduler-policy' not in flags or flags & legacy_flags:
        raise RuntimeError('Flare does not support the 0.7.9 scheduler')
    if b'--no-scheduler-cost-cache' not in flags:
        # Flare 0.7.7 can hide this flag in help but still accepts it before --help.
        try:
            probe('run', '--no-scheduler-cost-cache', '--help')
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError('Flare does not support --no-scheduler-cost-cache') from exc


def _install_vision_runtime(root, lock, target):
    fd = lock.fileno()
    _reclaim_interrupted(root, fd)
    stage = Path(tempfile.mkdtemp(dir=root, prefix='build-'))
    try:
        os.link(lock.name, stage / '.installing')
        for name, digest in _VISION_PATCHES.items():
            patch = PROJECT / 'patches' / name
            data = patch.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError(f'{patch}: SHA-256 mismatch; restore the pinned checkout before building')
            (stage / name).write_bytes(data)
        ensure_prerequisites()
        binary = build_vision_runtime(stage, fd)
        _verify_vision_runtime(binary, stage, fd)
        publish = stage / 'runtime'
        publish.mkdir(mode=0o700)
        binary.rename(publish / 'flare')
        publish.rename(target)
    except Exception:
        shutil.rmtree(stage)
        raise
    # On KeyboardInterrupt a subprocess can survive with the lock. Leave its cwd
    # and marker intact for a later locked retry, just as for a killed installer.
    shutil.rmtree(stage)


def _install_exporter(root, lock, component):
    for name, digest in INPUTS.items():
        if hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'{name}: SHA-256 mismatch; restore the pinned checkout before preparing')
    ensure_prerequisites()
    _reclaim_interrupted(root, lock.fileno())
    # Venv scripts and editable builds record absolute paths. Publish a link, never
    # move an installed venv or expose a partially built one to another launch.
    stage = Path(tempfile.mkdtemp(dir=root, prefix='build-'))
    marker = stage / '.installing'
    try:
        os.link(lock.name, marker)
        build_exporter(stage, lock.fileno(), component)
        for name in ('ignition', 'hf'):
            if not os.access(stage / 'venv/bin' / name, os.X_OK):
                raise RuntimeError(f'exporter installation did not provide {name}')
        marker.unlink()
        (root / component).symlink_to(stage.name, target_is_directory=True)
    finally:
        if not (root / component).is_symlink():
            shutil.rmtree(stage)


def ensure(root, component, *, offline):
    if component not in COMPONENTS:
        raise ValueError('unknown setup component')
    root.parent.mkdir(mode=0o700, exist_ok=True)
    work = root.parent.lstat()
    if not stat.S_ISDIR(work.st_mode) or work.st_uid != os.getuid():
        raise RuntimeError(f'{root.parent} must be a real directory you own')
    if work.st_mode & 0o022:
        raise RuntimeError(f'{root.parent} is group- or world-writable. For a personal checkout run: chmod go-w work')
    root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError(f'{root} must be a private directory you own (chmod 700)')
    with (root / 'setup.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Spark tool setup is already running in this checkout') from None
        target = root / (RUNTIMES[component][0] if component in RUNTIMES else component)
        if target.exists() or target.is_symlink():
            if component == _VISION_RUNTIME:
                try:
                    if target.is_symlink():
                        raise RuntimeError('expected a local Flare installation, not a symlink')
                    _verify_vision_runtime(target / 'flare', target, lock.fileno())
                except RuntimeError as exc:
                    raise RuntimeError(f'{exc}; move {target} aside and retry') from exc
                _reclaim_interrupted(root, lock.fileno())
                return
            # is_file() follows venv/bin/python, so an OS upgrade that removed its interpreter fails here.
            expected = ('flare',) if component in RUNTIMES else ('venv/bin/ignition', 'venv/bin/hf', 'venv/bin/python')
            if not all((target / path).is_file() and os.access(target / path, os.X_OK) for path in expected):
                raise RuntimeError(f'incomplete installation: move {target} aside and retry')
            return
        if offline:
            raise RuntimeError(f'{component} is not installed; unset HF_HUB_OFFLINE to install it')
        check_host()
        if component in EXPORTERS:
            _install_exporter(root, lock, component)
        elif component == _VISION_RUNTIME:
            _install_vision_runtime(root, lock, target)
        else:
            version = RUNTIMES[component][1]
            print(f'[setup] Downloading and verifying Flare {version} for Linux arm64...', flush=True)
            with tempfile.TemporaryDirectory(dir=root) as stage:
                binary = install_flare(Path(stage))
                if subprocess.check_output([binary, '--version'], text=True, timeout=15).strip() != f'flare {version}':
                    raise RuntimeError('unexpected Flare version; refusing to install')
                binary.parent.rename(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=COMPONENTS)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        ensure(Path(os.environ['QWEN4_TOOLS']), args.component, offline=os.getenv('HF_HUB_OFFLINE') == '1')
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f'[setup] ERROR: {exc}')
    except KeyboardInterrupt:
        sys.exit(130)
