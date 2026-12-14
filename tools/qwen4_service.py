"""Manage a single local Hyperflare server on Linux. Invoked by start.sh and stop.sh."""
import argparse
import fcntl
import ipaddress
import json
import os
from pathlib import Path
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
import time

from client import ApiError
from hyperflare_ready import probe


class LaunchError(Exception):
    pass


def number(value, name, limit):
    if not re.fullmatch('[1-9][0-9]{0,6}', value) or int(value) > limit:
        raise LaunchError(f'{name} must be between 1 and {limit}')
    return int(value)


def options():
    env = os.environ
    action = sys.argv[1]
    parser = argparse.ArgumentParser(prog=f'./{action}.sh', allow_abbrev=False,
                                     description='Manage native Qwen4 Hyperflare serving. See .env.example for settings.')
    if action == 'start':
        parser.add_argument('mode', nargs='?', choices=['restart'], help='replace an existing managed server')
        parser.add_argument('--core', default=env.get('FLARE_CORE'), help='absolute path to a prepared Flare core')
        parser.add_argument('--parallel', default=env['PARALLEL'], help='maximum concurrent requests (1–8)')
        parser.add_argument('--context', default=env.get('CONTEXT', '262144'), help='shared KV token limit')
        parser.add_argument('--foreground', action='store_true', help='show Flare prompts and stay attached')
    parser.add_argument('--dry-run', action='store_true', help='print the plan without writing or starting anything')
    args = parser.parse_args(sys.argv[2:])
    args.dry_run |= env['DRY_RUN'] == '1'
    args.stop_timeout = number(env.get('STOP_TIMEOUT', '30'), 'STOP_TIMEOUT', 3600)
    if action == 'stop':
        return args
    args.parallel = number(args.parallel, 'PARALLEL', 8)
    args.dflash = env['FLARE_PROFILE'] == 'dflash2'
    if args.dflash and args.parallel != 1:
        raise LaunchError('dflash2 requires PARALLEL=1 for its tuned verification budget')
    args.trust_store = env.get('FLARE_TRUST_STORE')
    args.context = number(args.context, 'CONTEXT', 1048576)
    args.wait = number(env.get('WAIT_TIMEOUT', '600'), 'WAIT_TIMEOUT', 86400)
    args.port = number(env.get('PORT', '8888'), 'PORT', 65535)
    args.host = env.get('HOST', '127.0.0.1')
    if args.host not in ('127.0.0.1', '0.0.0.0'):
        raise LaunchError('HOST must be 127.0.0.1 or 0.0.0.0')
    args.model = env.get('SERVED_NAME', env['PINNED_MODEL'].split('/')[-1])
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
    marker = Path(os.environ['CORE_MARKER'])
    if not marker.exists():
        if not args.auto:
            raise LaunchError('no prepared core; run scripts/prepare.sh or set FLARE_CORE')
        env = os.environ | {'PARALLEL': str(args.parallel), 'DRY_RUN': '1' if args.dry_run else '0'}
        subprocess.run(['scripts/prepare.sh'], check=True, env=env)
        if args.dry_run:
            return f'<core recorded in {marker}>'
    path = marker.read_text().strip()
    if not Path(path).is_absolute() or '\n' in path:
        raise LaunchError(f'invalid {marker}; run scripts/prepare.sh')
    return path


def commands(args, core):
    binary = os.environ['FLARE_BIN']
    common = [core, '--tensor-parallel', '1']
    if args.publisher:
        common.extend(['--publisher-keys', args.publisher])
    if args.trust_store:
        common.extend(['--trust-store', args.trust_store])
    inspect = [binary, 'inspect', *common, '--json']
    run = [binary, 'run', *common, '--gpus', '0', '--verify-weights', '--no-advertise',
           '--host', args.host, '--port', str(args.port), '--served-model-name', args.model,
           '--max-concurrency', str(args.parallel), '--kv-cache-limit', str(args.context)]
    if args.dflash:
        run.extend(['--embedding-table-storage', 'ram', '--mtp-max-verification-token-budget', '7',
                    '--mtp-adaptive-verification-alpha', '1.5',
                    '--prefix-cache-memory', '0', '--prefix-cache-disk-limit', '0'])
    if args.key_file:
        run.extend(['--api-key-file', args.key_file])
    return inspect, run


def owned_process(record):
    """Pin the PID before checking its per-launch nonce, including across PID reuse."""
    if not record.exists():
        return None
    data = json.loads(record.read_text())
    pid = data['pid']
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        record.unlink()
        return None
    if select.select([fd], [], [], 0)[0]:
        os.close(fd)
        record.unlink()
        return None
    marker = f"QWEN4_LAUNCH_ID={data['nonce']}".encode()
    proc = Path(f'/proc/{pid}')
    try:
        ours = proc.stat().st_uid == os.getuid() and marker in (proc / 'environ').read_bytes().split(b'\0')
    except (FileNotFoundError, ProcessLookupError):
        ours = False
    if not ours:
        os.close(fd)
        print('Ignoring stale Flare PID; no signal sent.', file=sys.stderr)
        record.unlink()
        return None
    return fd, data


def stop(active, record, timeout):
    if not active:
        print('No managed Hyperflare process running.')
        return
    fd, data = active
    try:
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        if not select.select([fd], [], [], timeout)[0]:
            raise LaunchError(f'Flare still draining after {timeout}s; state retained')
    except ProcessLookupError:
        pass
    finally:
        os.close(fd)
    record.unlink()
    print(f"Stopped Hyperflare (PID {data['pid']}); core retained.")


def owns_listener(pid, host, port):
    """Do not send a bearer token to another service occupying the requested port."""
    address = f'{int.from_bytes(ipaddress.IPv4Address(host).packed, sys.byteorder):08X}:{port:04X}'
    with open('/proc/net/tcp') as table:
        sockets = {f'socket:[{row[9]}]' for line in table
                   if (row := line.split())[1] == address and row[3] == '0A'}
    if not sockets:
        return False
    for fd in Path(f'/proc/{pid}/fd').iterdir():
        try:
            if os.readlink(fd) in sockets:
                return True
        except FileNotFoundError:  # descriptors may close during enumeration
            continue
    return False


def ready(pid, args, key, child=None):
    url = f'http://127.0.0.1:{args.port}'
    deadline = time.monotonic() + args.wait
    last = 'not listening'
    while (remaining := deadline - time.monotonic()) > 0:
        if child and child.poll() is not None:
            raise LaunchError(f'Flare exited with status {child.returncode}')
        if owns_listener(pid, args.host, args.port):
            try:
                probe(url, args.model, key, remaining)
            except ApiError as exc:
                last = str(exc)
            else:
                print(f'Hyperflare ready: {url}/v1  model={args.model}  PID={pid}', flush=True)
                return
        time.sleep(min(0.25, remaining))
    raise LaunchError(f'readiness timeout: {last}')


def start(args, state, record, active):
    key = read_key(args.key_file)
    binary = shutil.which(os.environ['FLARE_BIN'])
    if not binary:
        raise LaunchError('flare not installed; add it to PATH or set FLARE_BIN')
    os.environ['FLARE_BIN'] = os.path.abspath(binary)
    core = resolve_core(args)
    if not Path(core).is_file():
        raise LaunchError(f'missing core {core}; run scripts/prepare.sh or correct FLARE_CORE')
    inspect, run = commands(args, core)
    env = os.environ.copy()
    for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'API_KEY', 'SECOND_API_KEY', 'TENSORFOLD_API_KEY'):
        env.pop(name, None)
    if active and args.mode != 'restart':
        fd, data = active
        try:
            if run != data['command']:
                raise LaunchError('different serving settings; use ./start.sh restart')
            ready(data['pid'], args, key)
        finally:
            os.close(fd)
        return None
    # Inspect the signature and companions before taking down a working server.
    report = json.loads(subprocess.check_output(inspect, env=env))
    capacity = report.get('model', {}).get('max_active')
    if type(capacity) is not int or capacity < args.parallel:
        raise LaunchError(f'core does not advertise capacity for {args.parallel} requests; '
                          'lower PARALLEL or re-export with scripts/prepare.sh')
    if not active or args.port != active[1]['port']:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((args.host, args.port))
    if active:
        stop(active, record, args.stop_timeout)
    nonce = secrets.token_hex(24)
    env['QWEN4_LAUNCH_ID'] = nonce
    log = state / 'flare.log'
    if args.foreground:
        child = subprocess.Popen(run, env=env)
    else:
        print(f'Hyperflare log: {log}. For first-use publisher review, run ./start.sh --foreground.', flush=True)
        with log.open('ab') as output:
            child = subprocess.Popen(run, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                     stderr=subprocess.STDOUT, start_new_session=True)
    try:
        temp = record.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(pid=child.pid, nonce=nonce, command=run, port=args.port)))
        temp.replace(record)
        ready(child.pid, args, key, child)
    except (OSError, LaunchError, KeyboardInterrupt):
        child.terminate()
        child.wait(timeout=args.stop_timeout)
        record.unlink(missing_ok=True)
        raise
    return child if args.foreground else None


def main():
    args = options()
    state = Path(os.environ['STATE_DIR'])
    record = state / 'service.json'
    stopping = sys.argv[1] == 'stop'
    if args.dry_run:
        if stopping:
            print(f'Stop the managed Flare process recorded in {record}')
        else:
            for cmd in commands(args, resolve_core(args)):
                print(shlex.join(cmd))
        return 0
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    if state.stat().st_uid != os.getuid() or state.stat().st_mode & 0o077:
        raise LaunchError('STATE_DIR must be private and owned by you (chmod 700)')
    with (state / 'start.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise LaunchError('another start or stop is already running') from None
        active = owned_process(record)
        if stopping:
            stop(active, record, args.stop_timeout)
            return 0
        child = start(args, state, record, active)
    if child:
        try:
            return child.wait()
        except KeyboardInterrupt:
            child.terminate()
            child.wait(timeout=args.stop_timeout)
            return 130
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, LaunchError, subprocess.SubprocessError) as exc:
        sys.exit(f'Hyperflare: {exc}')
    except KeyboardInterrupt:
        sys.exit(130)
