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

from qwen4_assets import install_build_tools, install_rust
from spark_prereqs import ensure_prerequisites


PROJECT = Path(__file__).resolve().parents[1]
# FLARE_VERSION selects a row; unset selects LATEST. One row builds the exporter and the
# runtime of a launch. Pin a release here only once every shipped patch applies to it,
# and list it in scripts/config.sh as well.
LATEST = '0.7.11'
RELEASES = {
    # release: (NVIDIA/hyperflare-inference revision, local-inference-lab/hyperflare-recipes revision)
    '0.7.11': ('bf94837e48acaba844eea1718be6f32c2115d4c2', '92d9f7f3f32347698bef4111c2bcd6d4d7fba1f9'),
}
EXPORTER_PYTHON = 'cpython-3.12.16-linux-aarch64-gnu'
# The one runtime patch set, applied in this order to the selected release.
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
# The help text cannot tell patch sets apart; a new patch set needs a new directory.
RUNTIMES = {f'runtime-{release}-vision': (f'flare-{release}-vision', release) for release in RELEASES}
# Recipe patch stacks, each applied to the release's recipes in this order. A variant is one
# independently qualified stack; an installed exporter is never rebuilt when its row changes,
# so a changed stack needs a new variant name.
_BASE = ('patches/hyperflare-qwen4-079-base.patch', 'patches/hyperflare-qwen4-079-multi-vision.patch')
VARIANTS = {
    # Every profile, pinned drafter and FP8- or NVFP4-table target, with or without the attachment cache.
    'multi-vision': _BASE,
    # The same recipe with two more pinned drafters. Dari installations keep their exporter.
    'multi-vision-drafters': (*_BASE, 'patches/hyperflare-qwen4-079-drafters.patch'),
    'bf12': ('patches/hyperflare-recipes-bf12-csr.patch', *_BASE, 'patches/hyperflare-qwen4-079-bf12-head.patch'),
    # BF16 layout: fused BF16 routed experts of the BF16 sources and merged adapters, and BF16 n-gram tables.
    'native': (*_BASE, 'patches/hyperflare-qwen4-native.patch'),
    # Eidonix: NVFP4 and MXFP8 routed experts in one checkpoint.
    'hybrid-experts': (*_BASE, 'patches/hyperflare-qwen4-hybrid-experts.patch'),
    # Carries the BF16 layout so the drafter exports for every target except Eidonix.
    'agent-merge': (*_BASE, 'patches/hyperflare-qwen4-native.patch', 'patches/hyperflare-qwen4-agent-merge.patch'),
    'sorted-head': (*_BASE, 'patches/hyperflare-qwen4-sorted-head.patch'),
    'compact-verify': (*_BASE, 'patches/hyperflare-qwen4-compact-verify.patch'),
    # Deferred recurrent updates kept across speculative rounds.
    'replay': (*_BASE, 'patches/hyperflare-qwen4-replay.patch'),
    'hybrid-draft': (*_BASE, 'patches/hyperflare-qwen4-hybrid-draft.patch'),
    'adaptive-draft': (*_BASE, 'patches/hyperflare-qwen4-hybrid-draft.patch',
                       'patches/hyperflare-qwen4-adaptive-draft.patch'),
    # NVFP4 4-or-6 KV pages for the Qwen4 sparse attention; upstream's generic KV dtype group does not cover it.
    'nvfp4-kv': (*_BASE, 'patches/hyperflare-qwen4-nvfp4-kv.patch'),
}
EXPORTERS = {f'exporter-{release}-{variant}': (release, patches)
             for release in RELEASES for variant, patches in VARIANTS.items()}
COMPONENTS = (*RUNTIMES, *EXPORTERS)
INPUTS = {
    'patches/hyperflare-prepare-deps.patch': '9c99ec0f339084103b0288761b8fd17336fdfa35c809026f75d0f44242ffb65e',
    'patches/hyperflare-no-gpu-kv-codec.patch': '31590dd0a40253cc498c16c0dfcf49b5fea5b23f805b5e0fc80327aa09b1de23',
    'patches/hyperflare-forward-cache-python.patch': '3c66f5af7046faacd6ea00870d762679918fd028aa4a64a487614684d0165481',
    'patches/hyperflare-qwen4-079-base.patch': '76b924a8ef0589e074a76f9b50902d0cccfd65a14aec9a905fb2c55b71154db9',
    'patches/hyperflare-qwen4-079-multi-vision.patch': 'cf317eca110bece151252c3d573ddc132ecd799cc9077ece88086d8eb51d0fbf',
    'patches/hyperflare-qwen4-079-drafters.patch': 'f82831a4e5d6411b1044360da2a73953be256cb37b01808e24ea5467d8da19dd',
    'patches/hyperflare-recipes-bf12-csr.patch': 'db8b564ec478d7e41df78afce69168fdb61fc331a84a6ec015a35a50f78b965e',
    'patches/hyperflare-qwen4-079-bf12-head.patch': '3d33e92bc9a533151ec741ff990542bd80f8230e7288eea540c8ad60f7ba6cc8',
    'patches/hyperflare-qwen4-native.patch': '265ea6291ef58135e5a830967ef8600690235356659da403cb2a2631f14890f7',
    'patches/hyperflare-qwen4-hybrid-experts.patch': '8245e3ede0425b02075cc14cb2034948ae4354eeb34a8ef2fc7cb7c8e4d657d6',
    'patches/hyperflare-qwen4-agent-merge.patch': '7e45a9512005e0e28643aeb5d12423256011417374d596a6b73a2b66c967ac1c',
    'patches/hyperflare-qwen4-sorted-head.patch': '453d75d985e244f0abac358c9bc6b86383ebdafa32105f6b4eaf0dd60be317a2',
    'patches/hyperflare-qwen4-hybrid-draft.patch': '304279b430b6bcb45c77d1bf68b2f1f4a82fdfef4cda1c04e3c01e3ae2799bd0',
    'patches/hyperflare-qwen4-adaptive-draft.patch': 'ce3e9adcb7b6640e5e1c54ca0a8bfbea87875e37789a2364e8681919be93d069',
    'patches/hyperflare-qwen4-nvfp4-kv.patch': 'a072e0a57a0a2de1a7f999e4179eec5058b908519663d3f982568920bdb0ed13',
    'patches/hyperflare-qwen4-compact-verify.patch': '4d020403b3820d962b895d8ec8233bc0383a1fa7eb16bbc457d270b701fde973',
    'patches/hyperflare-qwen4-replay.patch': 'c5feb79f5e4c76fed540920744a93b4678d4532bb0962c41449e19057de11573',
    # Upstream's Python lock is unchanged from 0.7.9 through 0.7.11.
    'requirements/uv.lock': 'c1d30b2be8253e88e94f728e5d578f8fd504a54773b1d999b94c77041d89b346',
}


def check_host():
    if os.geteuid() == 0:
        raise RuntimeError('Run the Spark setup as your normal user, not root.')
    if (sys.platform != 'linux' or platform.machine() != 'aarch64'
            or platform.freedesktop_os_release()['ID'] != 'ubuntu'):
        raise RuntimeError('Automatic setup requires DGX Spark (Ubuntu arm64). '
                           'For a manual installation set FLARE_BIN and IGNITION_BIN.')


def _build_environment(stage):
    # The toolchain and caches are project-local; nothing inherits Hub tokens,
    # ambient Git configuration, or installer/compiler overrides from the caller.
    return dict(HOME=str(stage), PATH=f'{stage}/rust/bin:/usr/bin:/bin', LC_ALL='C.UTF-8',
                GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0',
                GIT_ALLOW_PROTOCOL='https', CARGO_HOME=str(stage.parent / 'cache/cargo'),
                CARGO_BUILD_JOBS='10', CARGO_NET_GIT_FETCH_WITH_CLI='true',
                CUDA_HOME=os.environ.get('CUDA_HOME') or '/usr/local/cuda')


def build_vision_runtime(stage, lock_fd, release):
    print('[setup] Downloading and verifying the Rust build tools...', flush=True)
    install_rust(stage)
    env = _build_environment(stage)
    env['PATH'] = f"{stage}/rust/bin:{env['CUDA_HOME']}/bin:/usr/bin:/bin"
    env['CARGO_TARGET_DIR'] = str(stage / 'target')

    def run(*args, cwd=stage):
        subprocess.run(args, cwd=cwd, env=env, check=True, stdin=subprocess.DEVNULL, pass_fds=(lock_fd,))

    source = stage / 'hyperflare'
    revision = RELEASES[release][0]
    print(f'[setup] Fetching the pinned Flare {release} source...', flush=True)
    run('git', 'init', '-q', source)
    run('git', '-C', source, 'fetch', '--no-tags', '--depth=1',
        'https://github.com/NVIDIA/hyperflare-inference.git', revision)
    run('git', '-C', source, 'checkout', '-q', '--detach', revision)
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

    release, patches = EXPORTERS[component]
    hf_rev, rec_rev = RELEASES[release]
    print(f'[setup] Fetching the pinned Hyperflare {release} and Qwen4 recipe sources...', flush=True)
    for directory, repo, revision in (
        ('hyperflare', 'NVIDIA/hyperflare-inference', hf_rev),
        ('recipes', 'local-inference-lab/hyperflare-recipes', rec_rev),
    ):
        run('git', 'init', '-q', directory)
        run('git', '-C', directory, 'fetch', '--no-tags', '--depth=1', f'https://github.com/{repo}.git', revision)
        run('git', '-C', directory, 'checkout', '-q', '--detach', revision)
    # A patch that no longer applies to the selected release stops the build here.
    for patch in ('patches/hyperflare-prepare-deps.patch', 'patches/hyperflare-no-gpu-kv-codec.patch',
                  'patches/hyperflare-forward-cache-python.patch'):
        run('git', '-C', 'hyperflare', 'apply', PROJECT / patch)
    for patch in patches:
        run('git', '-C', 'recipes', 'apply', PROJECT / patch)
    shutil.copyfile(PROJECT / 'requirements/uv.lock', stage / 'hyperflare/uv.lock')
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


def _verify_vision_runtime(binary, home, lock_fd, release):
    if binary.is_symlink() or not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError('missing regular Flare executable')
    env = dict(HOME=str(home), PATH='/usr/bin:/bin', LC_ALL='C.UTF-8')

    def probe(*args):
        return subprocess.check_output([binary, *args], env=env, stdin=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, timeout=15, pass_fds=(lock_fd,))

    try:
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
        raise RuntimeError(f'Flare does not provide the Hyperflare {release} scheduler')
    if b'--no-scheduler-cost-cache' not in flags:
        # Flare can hide this flag in help but still accepts it before --help.
        try:
            probe('run', '--no-scheduler-cost-cache', '--help')
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError('Flare does not support --no-scheduler-cost-cache') from exc


def _install_vision_runtime(root, lock, target, release):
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
        binary = build_vision_runtime(stage, fd, release)
        _verify_vision_runtime(binary, stage, fd, release)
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
            if component in RUNTIMES:
                try:
                    if target.is_symlink():
                        raise RuntimeError('expected a local Flare installation, not a symlink')
                    _verify_vision_runtime(target / 'flare', target, lock.fileno(), RUNTIMES[component][1])
                except RuntimeError as exc:
                    raise RuntimeError(f'{exc}; move {target} aside and retry') from exc
                _reclaim_interrupted(root, lock.fileno())
                return
            # is_file() follows venv/bin/python, so an OS upgrade that removed its interpreter fails here.
            expected = ('venv/bin/ignition', 'venv/bin/hf', 'venv/bin/python')
            if not all((target / path).is_file() and os.access(target / path, os.X_OK) for path in expected):
                raise RuntimeError(f'incomplete installation: move {target} aside and retry')
            return
        if offline:
            raise RuntimeError(f'{component} is not installed; unset HF_HUB_OFFLINE to install it')
        check_host()
        if component in EXPORTERS:
            _install_exporter(root, lock, component)
        else:
            _install_vision_runtime(root, lock, target, RUNTIMES[component][1])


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
