"""Manage a single local Hyperflare server on Linux. Invoked by start.sh and stop.sh."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import fcntl
import ipaddress
import json
import math
import os
from pathlib import Path
import pwd
import re
import secrets
import select
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time
import tomllib

from client import ApiError
from hyperflare_ready import probe


_LEGACY_FLARE = '0.7.5'
# Assumed for an undeclared custom binary with the agent preset; check_runtime verifies it.
_MODERN_FLARE = '0.7.9'
# The newest managed release. scripts/config.sh selects it; see qwen4_setup.HYPERFLARE_0711.
_LATEST_FLARE = '0.7.11'
_MODERN_FLARES = ('0.7.7', _MODERN_FLARE, _LATEST_FLARE)
_ALPHA_FLAG = '--mtp-adaptive-verification-alpha'
_MAX_VERIFICATION_FLAG = '--mtp-max-verification-token-budget'
_COST_CACHE_FLAG = '--no-scheduler-cost-cache'
_POLICY_FLAG = '--scheduler-policy'
_COALESCE_FLAG = '--scheduler-prefix-coalesce-max-wait-ms'
_VISION_FLAG = '--vision-embedding-cache-entries'
_ATTACHMENT_FLAG = '--vision-attachment-cache-entries'


class LaunchError(Exception):
    pass


@dataclass(frozen=True, repr=False)
class ActiveProcess:
    fd: int
    pid: int
    port: int
    command: list[str]
    snapshot: bytes


def number(value, name, limit):
    if not re.fullmatch('[1-9][0-9]{0,6}', value) or int(value) > limit:
        raise LaunchError(f'{name} must be between 1 and {limit}')
    return int(value)


def verification_alpha(value):
    """Match Flare's scalar or strictly ascending max_batch:exponent schedule."""
    previous = 0
    for item in value.split(','):
        if ':' in value or ',' in value:
            limit, _, item = item.partition(':')
            batch = number(limit, 'DFLASH_ALPHA batch size', 8)
            if batch <= previous:
                raise LaunchError('DFLASH_ALPHA batch limits must be strictly increasing')
            previous = batch
        if not re.fullmatch(r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?', item):
            raise LaunchError('DFLASH_ALPHA must be a positive number or a max_batch:alpha schedule')
        alpha = float(item)
        if not math.isfinite(alpha) or alpha <= 0:
            raise LaunchError('DFLASH_ALPHA must be finite and positive')
    return value


def options():
    env = os.environ
    action = sys.argv[1]
    parser = argparse.ArgumentParser(prog=f'./{action}.sh', allow_abbrev=False,
                                     description='Manage native Qwen4 Hyperflare serving. See .env.example for settings.')
    if action == 'start':
        parser.add_argument('mode', nargs='?', choices=['restart'], help='replace an existing managed server')
        parser.add_argument('--preset', choices=('default', 'agent'), default=env.get('FLARE_PRESET', 'default'),
                            help='agent uses balanced scheduling without saved timings; managed Hyperflare 0.7.11 already does')
        parser.add_argument('--core', default=env.get('FLARE_CORE'), help='absolute path to a prepared Flare core')
        parser.add_argument('--parallel', default=env['PARALLEL'], help='maximum concurrent requests (1–8)')
        parser.add_argument('--context', default=env.get('CONTEXT', '393216'), help='shared KV token limit')
        parser.add_argument('--foreground', action='store_true', help='show Flare prompts and stay attached')
    parser.add_argument('--dry-run', action='store_true', help='print the plan without writing or starting anything')
    args = parser.parse_args(sys.argv[2:])
    args.dry_run |= env['DRY_RUN'] == '1'
    args.stop_timeout = number(env.get('STOP_TIMEOUT', '30'), 'STOP_TIMEOUT', 3600)
    if action == 'stop':
        return args
    args.parallel = number(args.parallel, 'PARALLEL', 8)
    if env['PREFILL_CHUNK_SIZE'] == '512' and args.parallel != 1:
        raise LaunchError('the 512-row reference requires PARALLEL=1')
    if env.get('PACKED_PREFILL') == '1' and args.parallel == 1:
        raise LaunchError('PACKED_PREFILL requires PARALLEL >= 2')
    args.parallel_draft = env['FLARE_PROFILE'] != 'mtp'
    args.alpha_override = env.get('DFLASH_ALPHA')
    if args.preset not in ('default', 'agent'):
        raise LaunchError('FLARE_PRESET must be default or agent')
    if env.get('QWEN4_AUTO_VISION') == '1' and (args.parallel == 1 or args.core):
        # Also pass the resolved choice to prepare.sh, which re-reads .env.
        env.update(VISION_MULTI_IMAGE='0', VISION_EMBEDDING_CACHE_ENTRIES='0')
        env.pop('FLARE_VISION_PACK_PAIRS', None)
    args.attachments = env.get('VISION_MULTI_IMAGE') == '1'
    args.managed = not env.get('FLARE_BIN')
    # scripts/config.sh resolves the one release of a launch; never choose it again
    # here. Only an undeclared custom binary is guessed, and check_runtime probes it.
    args.version = env['QWEN4_RELEASE']
    if not args.managed and not env.get('FLARE_VERSION') and args.preset == 'agent':
        args.version = _MODERN_FLARE
    agent = args.preset == 'agent' or args.attachments or (args.managed and args.version == _LATEST_FLARE)
    check_retired_tuning(args)
    args.pdl = env.get('QWEN4_EXPERIMENT') == 'pdl'
    if args.pdl and args.version not in _MODERN_FLARES:
        raise LaunchError('PDL needs dependency readback from Flare 0.7.7 or later, which no managed release '
                          'builds for its exporter; set a custom FLARE_BIN and its FLARE_VERSION')
    # Kernel-only patches have no upstream reproduction flag. A manual path
    # cannot establish which implementation produced it; use its own marker.
    if args.core and env.get('QWEN4_EXPERIMENT', 'stock') not in ('stock', 'pdl'):
        raise LaunchError('kernel experiments require a separate managed export; unset FLARE_CORE and omit --core')
    if args.parallel_draft:
        concurrent = env['FLARE_PROFILE'] == 'dflash2-mxfp8' and args.parallel > 1
        default_alpha = '1:1.5,2:1.5,4:1.0,8:0.8' if concurrent else '1.5'
        args.alpha = default_alpha if args.alpha_override is None else verification_alpha(args.alpha_override)
    args.marker = Path(env['BATCH_CORE_MARKER'] if args.parallel_draft and args.parallel > 1 else env['CORE_MARKER'])
    args.shared_cuts = env.get('SHARED_PREFIX_CHECKPOINTS', '0')
    if args.shared_cuts not in ('0', '1'):
        raise LaunchError('SHARED_PREFIX_CHECKPOINTS must be 0 or 1')
    args.vision_rows = env.get('VISION_EMBEDDING_CACHE_ENTRIES', '0')
    # Single-image and per-attachment graphs have different selector layouts.
    args.vision_flag = _ATTACHMENT_FLAG if args.attachments else _VISION_FLAG
    args.trace = env.get('FLARE_QWEN4_DRAFT_TRACE')
    args.replay = env.get('FLARE_QWEN4_GDN_REPLAY') == '1'
    for opt, enabled in (('SHARED_PREFIX_CHECKPOINTS', args.shared_cuts == '1'),
                         ('VISION_EMBEDDING_CACHE_ENTRIES', args.vision_rows != '0' and not args.attachments),
                         ('FLARE_QWEN4_DRAFT_TRACE', args.trace)):
        if enabled and (args.managed or args.version not in _MODERN_FLARES):
            raise LaunchError(f'{opt} requires a compatible patched FLARE_BIN, with FLARE_VERSION set to its '
                              'release (0.7.7 or later)')
    # The preset never selects a release. It only names scheduler settings of the modern runtimes.
    if args.preset == 'agent' and args.version not in _MODERN_FLARES:
        raise LaunchError(f'the agent preset needs Hyperflare {_LATEST_FLARE}, but these settings select '
                          f'{args.version}; set FLARE_VERSION={_LATEST_FLARE} on a profile it builds or drop the preset')
    args.policy = env.get('FLARE_SCHEDULER_POLICY', 'balanced' if agent else None)
    if args.policy not in (None, 'balanced', 'interactive', 'throughput'):
        raise LaunchError('FLARE_SCHEDULER_POLICY must be balanced, interactive or throughput')
    cost_cache = env.get('SCHEDULER_COST_CACHE', '0' if agent else '1')
    if cost_cache not in ('0', '1'):
        raise LaunchError('SCHEDULER_COST_CACHE must be 0 or 1')
    args.no_cost_cache = cost_cache == '0'
    args.coalesce = env.get('PREFIX_COALESCE_MS', '0')
    if args.coalesce != '0':
        number(args.coalesce, 'PREFIX_COALESCE_MS', 15000)
        if args.managed or args.parallel == 1:
            raise LaunchError('PREFIX_COALESCE_MS requires a coalescing-capable FLARE_BIN and PARALLEL >= 2')
    # Must match qwen4_setup.RUNTIMES: the stock 0.7.5 archive, or the patched source
    # build of the newest release, which serves its cores with or without the image cache.
    suffix = '' if args.version == _LEGACY_FLARE else f'-{_LATEST_FLARE}-vision'
    args.runtime_component = f'runtime{suffix}'
    args.binary = env.get('FLARE_BIN') or str(Path(env['QWEN4_TOOLS']) / f'flare{suffix}' / 'flare')
    args.release_line = None
    if args.managed and not env.get('IGNITION_BIN'):
        parts = 'runtime (FLARE_CORE supplies the core)' if args.core else 'exporter and runtime'
        unset = '' if env.get('FLARE_VERSION') else ' (FLARE_VERSION unset)'
        args.release_line = f'Hyperflare {args.version}: {parts}{unset}'
    args.trust_store = env.get('FLARE_TRUST_STORE')
    if args.managed and not args.trust_store:
        args.trust_store = str(Path(env['STATE_DIR']) / 'trust.toml')
    args.context = number(args.context, 'CONTEXT', 1048576)
    args.wait = number(env.get('WAIT_TIMEOUT', '600'), 'WAIT_TIMEOUT', 86400)
    args.inspect_timeout = number(env.get('INSPECT_TIMEOUT', '60'), 'INSPECT_TIMEOUT', 3600)
    args.port = number(env.get('PORT', '8888'), 'PORT', 65535)
    args.host = env.get('HOST', '127.0.0.1')
    disk = env.get('PREFIX_CACHE_DISK_GIB', '0')
    args.disk_gib = 0 if disk == '0' else number(disk, 'PREFIX_CACHE_DISK_GIB', 1024)
    args.cache_age = number(env.get('PREFIX_CACHE_MAX_AGE_SECONDS', '3600'), 'PREFIX_CACHE_MAX_AGE_SECONDS', 604800)
    if args.disk_gib and args.host != '127.0.0.1':
        raise LaunchError('PREFIX_CACHE_DISK_GIB is for a single trusted loopback service only')
    if args.trace and args.host != '127.0.0.1':
        raise LaunchError('draft tracing requires a trusted loopback service')
    if args.host not in ('127.0.0.1', '0.0.0.0'):
        raise LaunchError('HOST must be 127.0.0.1 or 0.0.0.0')
    default_model = env.get('ADAPTER_REPO', env['PINNED_MODEL'])
    args.model = env.get('SERVED_NAME', default_model.split('/')[-1])
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_./-]{0,199}', args.model):
        raise LaunchError('invalid SERVED_NAME')
    args.key_file = env.get('FLARE_API_KEY_FILE')
    args.publisher = env.get('FLARE_PUBLISHER_KEYS')
    if args.host == '0.0.0.0' and not args.key_file:
        raise LaunchError('non-loopback serving requires FLARE_API_KEY_FILE')
    for name, path in [('FLARE_CORE', args.core), ('FLARE_API_KEY_FILE', args.key_file),
                       ('FLARE_PUBLISHER_KEYS', args.publisher), ('FLARE_TRUST_STORE', args.trust_store)]:
        if path and not Path(path).is_absolute():
            raise LaunchError(f'{name} must be an absolute path')
    if env.get('FOREGROUND', '0') not in ('0', '1') or env.get('PREPARE', 'auto') not in ('auto', '0'):
        raise LaunchError('FOREGROUND must be 0 or 1; PREPARE must be auto or 0')
    args.foreground |= env.get('FOREGROUND') == '1'
    args.auto = env.get('PREPARE', 'auto') == 'auto'
    return args


def read_key(path):
    if not path:
        return ''
    info = Path(path).stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise LaunchError('FLARE_API_KEY_FILE must be a private regular file you own (chmod 600)')
    key = Path(path).read_bytes().removesuffix(b'\n')
    if not re.fullmatch(rb'[!-~]{1,4096}', key):
        raise LaunchError('FLARE_API_KEY_FILE must contain a single printable ASCII key without whitespace')
    return key.decode('ascii')


def resolve_core(args):
    if args.core:
        return args.core
    try:
        path = args.marker.read_text().strip()
    except FileNotFoundError:
        return None
    if not Path(path).is_absolute() or '\n' in path or '\r' in path:
        raise LaunchError(f'invalid {args.marker}; run scripts/prepare.sh')
    return path


def prepare_core(args, lock_fd=None):
    if not args.auto:
        raise LaunchError('no prepared core; run scripts/prepare.sh or set FLARE_CORE')
    env = os.environ | {'PARALLEL': str(args.parallel), 'DRY_RUN': str(int(args.dry_run))}
    if args.dry_run:
        subprocess.run(['scripts/prepare.sh'], check=True, env=env)
        return f"<core recorded in {args.marker}>"
    env['QWEN4_PREPARE_LOCK_FD'] = str(lock_fd)
    subprocess.run(['scripts/prepare.sh'], check=True, env=env, pass_fds=(lock_fd,))
    core = resolve_core(args)
    if core is None:
        raise LaunchError('scripts/prepare.sh did not record a prepared core')
    return core


def check_retired_tuning(args):
    if args.version in _MODERN_FLARES and args.alpha_override is not None:
        raise LaunchError(f'Flare {args.version} does not support DFLASH_ALPHA; unset it or use Flare {_LEGACY_FLARE}')


def check_runtime(args, env):
    """Validate capabilities before exporting a core or stopping an active server."""
    probe = subprocess.run([args.binary, '--version'], env=env, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=args.inspect_timeout)
    reported = probe.stdout.strip() if probe.returncode == 0 else b''
    # Source builds report 0.0.0: a custom binary, or the managed build of the newest
    # release. Require the modern scheduler and the exact flags below; never accept
    # that version for the stock 0.7.5 archive.
    modern_source = args.version in _MODERN_FLARES and reported == b'flare 0.0.0'
    if not modern_source and (args.managed or args.version in _MODERN_FLARES):
        if reported != f'flare {args.version}'.encode():
            raise LaunchError(f'FLARE_VERSION={args.version} requires a Flare {args.version} binary')
    elif reported in tuple(f'flare {v}'.encode() for v in _MODERN_FLARES):
        args.version = reported.decode().split()[1]
    check_retired_tuning(args)
    if args.managed and args.version == _LEGACY_FLARE:
        return

    required = {}
    if args.shared_cuts == '1':
        required['--shared-prefix-checkpoints'] = 'SHARED_PREFIX_CHECKPOINTS'
    if args.vision_rows != '0':
        required[args.vision_flag] = 'VISION_EMBEDDING_CACHE_ENTRIES'
    if args.disk_gib:
        for suffix in ('disk', 'disk-limit', 'memory', 'max-age'):
            required['--prefix-cache-' + suffix] = 'PREFIX_CACHE_DISK_GIB'
    if args.parallel_draft and args.version not in _MODERN_FLARES:
        required[_ALPHA_FLAG] = 'DFLASH_ALPHA' if args.alpha_override is not None else 'DFlash2 verification'
        if args.parallel == 1:
            required[_MAX_VERIFICATION_FLAG] = 'single-lane DFlash2 verification'
    if args.policy is not None:
        required[_POLICY_FLAG] = 'FLARE_SCHEDULER_POLICY'
    if args.coalesce != '0':
        required[_COALESCE_FLAG] = 'PREFIX_COALESCE_MS; use a patched runtime or set it to 0'
    flags = set()
    if required or args.no_cost_cache or modern_source or args.trace:
        help_text = subprocess.check_output([args.binary, 'run', '--help'], env=env,
                                            stdin=subprocess.DEVNULL, timeout=args.inspect_timeout)
        flags = set(re.findall(rb'^\s*(?:-[a-zA-Z],\s+)?(--[a-z][a-z0-9-]*)(?=\s|$)', help_text, re.MULTILINE))
        if args.trace and b'qwen4-draft-v1:' not in help_text:
            raise LaunchError('FLARE_BIN does not support FLARE_QWEN4_DRAFT_TRACE; build the hybrid-draft patch')
        if args.trace and 'DFLASH_DRAFT_SCALE' in env and b'qwen4_draft_v2' not in help_text:
            raise LaunchError('scaled confidence traces require the adaptive-draft runtime patch')
    if modern_source and (_POLICY_FLAG.encode() not in flags or _ALPHA_FLAG.encode() in flags
                          or _MAX_VERIFICATION_FLAG.encode() in flags):
        raise LaunchError(f'custom source build does not support the selected FLARE_VERSION={args.version} scheduler')
    for flag, setting in required.items():
        if flag.encode() not in flags:
            raise LaunchError(f'FLARE_BIN does not support {setting} ({flag})')
    if args.no_cost_cache and _COST_CACHE_FLAG.encode() not in flags:
        # 0.7.7 hides this option. Clap validates the flag before `--help`
        # exits, without loading a core or starting serving.
        probe = subprocess.run([args.binary, 'run', _COST_CACHE_FLAG, '--help'], env=env,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=args.inspect_timeout)
        if probe.returncode != 0:
            raise LaunchError(f'FLARE_BIN does not support SCHEDULER_COST_CACHE=0 ({_COST_CACHE_FLAG})')


def cache_path(args):
    # Runtime versions can discard unknown record formats during recovery.
    return Path(os.environ['STATE_DIR']) / f'prefix-cache-{args.version}'


def ensure_cache_directory(path):
    """Only hand Flare a private directory created for its own eviction policy."""
    marker = path / '.qwen4-prefix-store'
    try:
        info = path.lstat()
    except FileNotFoundError:
        # The launcher holds prepare.lock. Publish the marker and its directory
        # together so an interrupted first start cannot strand an unmarked store.
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            store = Path(tmp) / 'store'
            store.mkdir(mode=0o700)
            (store / marker.name).touch(mode=0o600, exist_ok=False)
            store.rename(path)
        return
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise LaunchError(f'prefix cache must be a private directory you own: {path}')
    try:
        tag = marker.lstat()
    except FileNotFoundError:
        raise LaunchError(f'not a managed prefix cache: {path}') from None
    if (not stat.S_ISREG(tag.st_mode) or tag.st_mode & 0o077 or tag.st_uid != os.getuid()
            or tag.st_size or tag.st_nlink != 1):
        raise LaunchError(f'invalid prefix cache marker: {marker}')


def commands(args, core):
    binary = args.binary
    common = [core, '--tensor-parallel', '1']
    local_profile = Path(os.environ['STATE_DIR']) / 'development-publisher.json'
    if args.publisher:
        common.extend(['--publisher-keys', args.publisher])
    elif local_profile.is_file() and Path(core).is_relative_to((local_profile.parent / 'cores').resolve()):
        common.extend(['--publisher-keys', str(local_profile)])
    if args.trust_store:
        common.extend(['--trust-store', args.trust_store])
    inspect = [binary, 'inspect', *common, '--json']
    run = [binary, 'run', *common, '--gpus', '0', '--verify-weights', '--no-advertise',
           '--host', args.host, '--port', str(args.port), '--served-model-name', args.model,
           '--max-concurrency', str(args.parallel), '--kv-cache-limit', str(args.context)]
    if args.parallel_draft:
        run.extend(['--embedding-table-storage', 'ram'])
        if args.version not in _MODERN_FLARES:
            # This is a total row budget, not a per-lane limit. Let the scheduler
            # select from the full packed catalog when batching requests.
            if args.parallel == 1:
                run.extend([_MAX_VERIFICATION_FLAG, '7'])
            run.extend([_ALPHA_FLAG, args.alpha])
    if args.disk_gib:
        run.extend(['--prefix-cache-memory', '0', '--prefix-cache-disk', str(cache_path(args)),
                    '--prefix-cache-disk-limit', f'{args.disk_gib}G', '--prefix-cache-max-age', f'{args.cache_age}s'])
    elif args.parallel_draft:
        run.extend(['--prefix-cache-memory', '0', '--prefix-cache-disk-limit', '0'])
    if args.policy is not None:
        run.extend([_POLICY_FLAG, args.policy])
    if args.no_cost_cache:
        run.append(_COST_CACHE_FLAG)
    if args.coalesce != '0':
        run.extend([_COALESCE_FLAG, args.coalesce])
    if args.shared_cuts == '1':
        run.append('--shared-prefix-checkpoints')
    if args.vision_rows != '0':
        run.extend([args.vision_flag, args.vision_rows])
    if os.environ['HF_HUB_OFFLINE'] == '1':
        run.append('--offline')
    if args.key_file:
        run.extend(['--api-key-file', args.key_file])
    return inspect, run


def recorded_identity(record, snapshot):
    invalid = LaunchError(f'invalid service record {record}; no signal sent')
    try:
        data = json.loads(snapshot)
    except (ValueError, RecursionError):
        raise invalid from None
    if not isinstance(data, dict):
        raise invalid
    pid, nonce, command, port = (data.get(name) for name in ('pid', 'nonce', 'command', 'port'))
    if (type(pid) is not int or not 0 < pid < 2**31
            or not isinstance(nonce, str) or not re.fullmatch('[0-9a-f]{48}', nonce)
            or not isinstance(command, list) or len(command) < 3
            or any(not isinstance(arg, str) or not arg or '\0' in arg for arg in command)
            or not Path(command[0]).is_absolute() or command[1] != 'run' or not Path(command[2]).is_absolute()
            or type(port) is not int or not 0 < port <= 65535):
        raise invalid
    return pid, nonce, command, port


def discard_record(record, snapshot):
    # Hold the management lock and never remove a different record.
    try:
        if record.read_bytes() == snapshot:
            record.unlink()
    except FileNotFoundError:
        pass


def exited(fd, timeout=0):
    return bool(select.select([fd], [], [], timeout)[0])


def matches_command(proc, command):
    argv = (proc / 'cmdline').read_bytes().removesuffix(b'\0').split(b'\0')
    # A shebang may prepend an interpreter and its argument. Compare the
    # original launch arguments without relying on a now-replaced executable.
    return len(command) <= len(argv) <= len(command) + 2 and all(
        os.fsencode(arg) == actual for arg, actual in zip(reversed(command), reversed(argv)))


@contextmanager
def owned_process(record):
    """Pin the PID before checking its per-launch nonce, including across PID reuse."""
    try:
        snapshot = record.read_bytes()
    except FileNotFoundError:
        yield None
        return
    pid, nonce, command, port = recorded_identity(record, snapshot)
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        pass
    else:
        try:
            if not exited(fd):
                marker = f'QWEN4_LAUNCH_ID={nonce}'.encode()
                proc = Path(f'/proc/{pid}')
                try:
                    ours = (proc.stat().st_uid == os.getuid()
                            and marker in (proc / 'environ').read_bytes().split(b'\0')
                            and matches_command(proc, command))
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    ours = False
                if not exited(fd):
                    if not ours:
                        raise LaunchError('recorded Flare process identity could not be verified; no signal sent; '
                                          'state retained')
                    yield ActiveProcess(fd, pid, port, command, snapshot)
                    return
        finally:
            os.close(fd)
    discard_record(record, snapshot)
    yield None


def stop(active, record, timeout):
    if not active:
        print('No managed Hyperflare process running.')
        return
    try:
        signal.pidfd_send_signal(active.fd, signal.SIGTERM)
    except ProcessLookupError:
        pass
    if not exited(active.fd, timeout):
        raise LaunchError(f'Flare still draining after {timeout}s; state retained')
    discard_record(record, active.snapshot)
    print(f'Stopped Hyperflare (PID {active.pid}); core retained.')


def listening_sockets(host, port, *, overlapping=False):
    """Return local IPv4 TCP listeners for this bind address and optional overlaps."""
    address = f'{int.from_bytes(ipaddress.IPv4Address(host).packed, sys.byteorder):08X}'
    wanted_port = f'{port:04X}'
    with open('/proc/net/tcp') as table:
        next(table)
        sockets = set()
        for line in table:
            row = line.split()
            bound, local_port = row[1].split(':')
            if (local_port == wanted_port and row[3] == '0A'
                    and (address == bound or (overlapping and '00000000' in (address, bound)))):
                sockets.add(f'socket:[{row[9]}]')
    return sockets


def owns_listeners(pid, sockets):
    """Do not probe or take down a server if an unknown process also occupies its endpoint."""
    if sockets:
        try:
            for fd in Path(f'/proc/{pid}/fd').iterdir():
                try:
                    sockets.discard(os.readlink(fd))
                except FileNotFoundError:  # descriptors may close during enumeration
                    continue
                if not sockets:
                    return True
        except (FileNotFoundError, ProcessLookupError):  # process may exit during enumeration
            pass
    return False


def precheck_port(args, active):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((args.host, args.port))
        except OSError as exc:
            if not (exc.errno == errno.EADDRINUSE and active and args.port == active.port
                    and owns_listeners(active.pid, listening_sockets(args.host, args.port, overlapping=True))
                    and not exited(active.fd)):
                raise


def watched_probe(url, model, key, remaining, check_exit):
    # An accepted socket can outlive the listener PID. Watch the pidfd without
    # shortening the chat deadline for a live server or joining a stalled probe.
    done = Event()
    error = None

    def request():
        nonlocal error
        try:
            probe(url, model, key, remaining)
        except BaseException as exc:
            error = exc
        finally:
            done.set()

    Thread(target=request, daemon=True).start()
    while not done.wait(0.1):
        check_exit()
    check_exit()
    if error is not None:
        raise error


def ready(fd, pid, args, key, child=None):
    url = f'http://127.0.0.1:{args.port}'
    deadline = time.monotonic() + args.wait
    last = 'not listening'

    def check_exit(timeout=0):
        if exited(fd, timeout):
            if child is not None:
                status = child.poll()
                raise LaunchError(f'Flare exited with status {status}')
            raise LaunchError(f'Flare (PID {pid}) exited while waiting for readiness')

    while time.monotonic() < deadline:
        check_exit()
        try:
            listening = owns_listeners(pid, listening_sockets(args.host, args.port))
        except OSError:
            check_exit()
            raise
        check_exit()
        remaining = deadline - time.monotonic()
        if listening and remaining > 0:
            try:
                watched_probe(url, args.model, key, remaining, check_exit)
            except ApiError as exc:
                last = str(exc)
            else:
                print(f'Hyperflare ready: {url}/v1  model={args.model}  PID={pid}', flush=True)
                return
        check_exit(max(0, min(0.25, deadline - time.monotonic())))
    check_exit()
    raise LaunchError(f'readiness timeout: {last}')


def _prefetch_table(core, done):
    """Overlap Linux page-cache fills with Flare's own signed payload verification."""
    try:
        directory = os.open(Path(core).parent / 'weights', os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open('engram-0-weights.safetensors', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                         dir_fd=directory)
        finally:
            os.close(directory)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > 20 * 1024**3:
                return
            # The Spark NVMe read-ahead window is 128 KiB. Larger hints can
            # leave gaps that stall the single digest of this 19.1 GiB table.
            window = 128 * 1024
            for offset in range(0, info.st_size, window):
                if done.is_set():
                    break
                os.posix_fadvise(fd, offset, window, os.POSIX_FADV_WILLNEED)
        finally:
            os.close(fd)
    except OSError:
        # Packed cores and filesystems without this hint still load through Flare.
        return


def _needs_review(store, publisher):
    """Choose the terminal, not trust: only Flare authenticates and accepts a signer."""
    if not publisher:
        return False
    try:
        with store.open('rb') as stream:
            trusted = tomllib.load(stream).get('trusted', [])
    except FileNotFoundError:
        return True
    return not any(entry.get('fingerprint') == publisher['fingerprint']
                   and entry.get('namespace') == publisher['namespace'] for entry in trusted)


def start(args, state, record, active, lock_fd):
    key = read_key(args.key_file)
    core = resolve_core(args)
    if core is None and active:
        raise LaunchError('no prepared core for these settings; stop the managed Hyperflare process before '
                          'running scripts/prepare.sh, or set FLARE_CORE')
    reuse = active and args.mode != 'restart'
    if not reuse:
        precheck_port(args, active)
    if core is not None and not Path(core).is_file():
        raise LaunchError(f'missing core {core}; run scripts/prepare.sh or correct FLARE_CORE')
    if core is None and not args.auto:
        raise LaunchError('no prepared core; run scripts/prepare.sh or set FLARE_CORE')
    if reuse and args.managed and args.binary != active.command[0]:
        raise LaunchError('different serving settings; use ./start.sh restart')
    if args.managed and not reuse:
        setup_env = {k: os.environ[k] for k in ('QWEN4_TOOLS', 'HF_HUB_OFFLINE', 'CUDA_HOME') if k in os.environ}
        subprocess.run([sys.executable, '-EBs', 'tools/qwen4_setup.py', args.runtime_component],
                       check=True, env=setup_env)
    binary = shutil.which(args.binary)
    if not binary:
        raise LaunchError(f'FLARE_BIN not found: {args.binary}')
    args.binary = os.path.abspath(binary)
    env = os.environ.copy()
    for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'API_KEY', 'SECOND_API_KEY', 'TENSORFOLD_API_KEY'):
        env.pop(name, None)
    check_runtime(args, env)
    if reuse:
        if args.trace:
            raise LaunchError('start a fresh process for each trace run; use ./start.sh restart')
        if args.attachments and json.loads(active.snapshot).get('vision_pack_pairs') != env['FLARE_VISION_PACK_PAIRS']:
            raise LaunchError('different image packing settings; use ./start.sh restart')
        _, run = commands(args, core)
        if run != active.command:
            raise LaunchError('different serving settings; use ./start.sh restart')
        try:
            ready(active.fd, active.pid, args, key)
        finally:
            if exited(active.fd):
                discard_record(record, active.snapshot)
        return None
    if core is None:
        core = prepare_core(args, lock_fd)
    inspect, run = commands(args, core)
    # Inspect the signature and companions before taking down a working server.
    try:
        report = json.loads(subprocess.check_output(inspect, env=env, timeout=args.inspect_timeout))
    except subprocess.TimeoutExpired:
        raise LaunchError(f'Flare inspect timed out after {args.inspect_timeout}s') from None
    model = report.get('model') if isinstance(report, dict) else None
    capacity = model.get('max_active') if isinstance(model, dict) else None
    if type(capacity) is not int or capacity < args.parallel:
        raise LaunchError(f'core does not advertise capacity for {args.parallel} requests; '
                          'lower PARALLEL or re-export with scripts/prepare.sh')
    # An old explicit core overrides the marker. Do not silently serve it
    # under a new target's name, even when SERVED_NAME is a custom alias.
    if env['QWEN4_TARGET'] != 'unbound':
        target = env['PINNED_MODEL'].replace('/', '-')
        suffix = f"-{env['QWEN4_TARGET']}-{env['ADAPTER_REVISION']}" if 'ADAPTER_REPO' in env else ''
        expected = f"{target}-{env['PINNED_REVISION']}{suffix}-ple-{env['PLE_DTYPE']}"
        if model.get('model_id') != expected:
            raise LaunchError('core does not match QWEN4_TARGET and PLE_DTYPE; '
                              'unset FLARE_CORE or select the matching export')
    preparation = report.get('preparation')
    flags = preparation.get('reproduction_args') if isinstance(preparation, dict) else None
    if not args.trace and isinstance(flags, list) and '--dflash2-draft-trace' in flags:
        raise LaunchError('trace-only core; set FLARE_QWEN4_DRAFT_TRACE with its patched runtime or use a normal core')
    if isinstance(flags, list) and '--qwen4-pdl' in flags and args.version not in _MODERN_FLARES:
        raise LaunchError('PDL core needs dependency readback from a custom FLARE_BIN built from Flare 0.7.7 or later')
    if isinstance(flags, list) and args.vision_rows == '0' and _ATTACHMENT_FLAG in flags:
        raise LaunchError('attachment cache core requires VISION_MULTI_IMAGE=1 and matching VISION_EMBEDDING_CACHE_ENTRIES')
    scale = env.get('DFLASH_DRAFT_SCALE')
    if args.vision_rows != '0' or args.trace or args.replay or args.pdl or scale or env.get('DFLASH_HYBRID', 'off') != 'off':
        if not isinstance(flags, list):
            raise LaunchError('missing core preparation metadata for experimental options')
        if args.pdl and '--qwen4-pdl' not in flags:
            raise LaunchError('core does not contain --qwen4-pdl; select the matching export')
        for flag, value in ((args.vision_flag, args.vision_rows),
                            ('--dflash2-draft-scale', scale if scale != '1.00' or '--dflash2-draft-scale' in flags else None),
                            ('--dflash2-hybrid-draft', env.get('DFLASH_HYBRID', 'off')),
                            ('--dflash2-cutoff-model', env.get('DFLASH_CUTOFF_MODEL'))):
            if value not in (None, '', '0', 'off'):
                if flag not in flags or flags[flags.index(flag) + 1:flags.index(flag) + 2] != [value]:
                    raise LaunchError(f'core does not match {flag}; select the matching export')
        if args.trace and '--dflash2-draft-trace' not in flags:
            raise LaunchError('core does not contain the draft trace instrumentation')
        if args.replay and '--gdn-replay' not in flags:
            raise LaunchError('core does not contain GDN replay; select the matching export')
    metadata = report.get('core')
    publisher = metadata.get('publisher') if isinstance(metadata, dict) else None
    # Native Linux Flare resolves its default from the account, not an overridden HOME.
    store = (Path(args.trust_store) if args.trust_store else
             Path(pwd.getpwuid(os.getuid()).pw_dir) / '.config/flare/trust.toml')
    review = _needs_review(store, publisher)
    if review:
        if not (sys.stdin.isatty() and sys.stderr.isatty()):
            raise LaunchError('first use requires publisher and terms review; run ./start.sh in an interactive terminal')
        print('First use: review the publisher and terms in Flare. This run stays in the foreground.',
              file=sys.stderr, flush=True)
        args.foreground = True
    precheck_port(args, active)
    if args.disk_gib:
        ensure_cache_directory(cache_path(args))
    if active:
        stop(active, record, args.stop_timeout)
    nonce = secrets.token_hex(24)
    env['QWEN4_LAUNCH_ID'] = nonce
    log = state / 'flare.log'
    if args.foreground:
        child = subprocess.Popen(run, env=env)
    else:
        print(f'Hyperflare log: {log}', flush=True)
        with log.open('ab') as output:
            child = subprocess.Popen(run, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                     stderr=subprocess.STDOUT, start_new_session=True)
    settings = dict(pid=child.pid, nonce=nonce, command=run, port=args.port)
    if args.attachments:
        settings['vision_pack_pairs'] = env['FLARE_VISION_PACK_PAIRS']
    snapshot = json.dumps(settings).encode()
    recorded = False
    try:
        temp = record.with_suffix('.tmp')
        temp.write_bytes(snapshot)
        temp.replace(record)
        recorded = True
        fd = os.pidfd_open(child.pid)
        done = Event()
        try:
            # Human review can outlast WAIT_TIMEOUT. Flare persists approval only
            # after verification, or exits on refusal. Neither case is a timeout.
            while review and not exited(fd, 0.25) and _needs_review(store, publisher):
                pass
            if (not args.core and report.get('engram_tables') == 1
                    and isinstance(metadata, dict) and metadata.get('signatures_verified') is True):
                Thread(target=_prefetch_table, args=(core, done), daemon=True).start()
            ready(fd, child.pid, args, key, child)
        finally:
            done.set()
            os.close(fd)
    except BaseException as startup_error:
        try:
            child.terminate()
            child.wait(timeout=args.stop_timeout)
            discard_record(record, snapshot)
        except subprocess.TimeoutExpired:
            recovery = 'state retained' if recorded else 'could not record recovery state'
            raise LaunchError(f'{str(startup_error) or "startup interrupted"}; Flare (PID {child.pid}) still draining '
                              f'after {args.stop_timeout}s; {recovery}') from None
        except (OSError, KeyboardInterrupt) as cleanup_error:
            raise LaunchError(f'{str(startup_error) or "startup interrupted"}; '
                              f'cleanup failed: {str(cleanup_error) or "interrupted"}') from None
        raise
    return (child, snapshot) if args.foreground else None


def main():
    args = options()
    state = Path(os.environ['STATE_DIR'])
    record = state / 'service.json'
    stopping = sys.argv[1] == 'stop'
    if args.dry_run:
        if stopping:
            print(f'Stop the managed Flare process recorded in {record}')
        else:
            if args.release_line:
                print(args.release_line)
            if args.managed and not Path(args.binary).is_file():
                if args.version == _LATEST_FLARE:
                    print(f'Would build the pinned, patched Flare {args.version} runtime at {args.binary}')
                else:
                    print(f'Would install the verified Flare {args.version} runtime at {args.binary}')
            if args.attachments:
                print(f"Vision attachment cache: {args.vision_rows} entries, "
                      f"FLARE_VISION_PACK_PAIRS={os.environ['FLARE_VISION_PACK_PAIRS']}")
            core = resolve_core(args) or prepare_core(args)
            for cmd in commands(args, core):
                print(shlex.join(cmd))
        return 0
    if stopping and not state.exists():
        stop(None, record, args.stop_timeout)
        return 0
    if not stopping and args.release_line:
        print(args.release_line, flush=True)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = state.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise LaunchError('STATE_DIR must be private and owned by you (chmod 700)')
    # Share the existing preparation lock; auto-prepare inherits this descriptor.
    with (state / 'prepare.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise LaunchError('another start, stop or prepare is already running') from None
        with owned_process(record) as active:
            if stopping:
                stop(active, record, args.stop_timeout)
                return 0
            foreground = start(args, state, record, active, lock.fileno())
        if foreground:
            child, snapshot = foreground
            fcntl.flock(lock, fcntl.LOCK_UN)
            try:
                return child.wait()
            except KeyboardInterrupt:
                child.terminate()
                child.wait(timeout=args.stop_timeout)
                return 130
            finally:
                if child.poll() is not None:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    discard_record(record, snapshot)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, LaunchError, subprocess.SubprocessError) as exc:
        sys.exit(f'Hyperflare: {exc}')
    except KeyboardInterrupt:
        sys.exit(130)
