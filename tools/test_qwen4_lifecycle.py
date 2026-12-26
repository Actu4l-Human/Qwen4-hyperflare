"""Exercise the native launcher against a short-lived local HTTP process, without a GPU."""
import json
import os
import select
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]

# Only the external executable is substituted. Use a real listener, PID and signals.
SERVER = '''#!/usr/bin/env python3
import http.server, json, os, signal, sys, time
from pathlib import Path

a = sys.argv[1:]
if a[0] == 'inspect':
    if started := os.getenv('INSPECT_STARTED'):
        Path(started).touch()
    if delay := os.getenv('INSPECT_DELAY'):
        time.sleep(float(delay))
    core = {'signatures_verified': True}
    if os.getenv('REVIEW'):
        core['publisher'] = {'fingerprint': 'a' * 64, 'namespace': 'fixture'}
    model = {'max_active': int(os.getenv('CAPACITY', '1')), 'model_id': os.getenv('CORE_ID', 'fixture')}
    print(json.dumps({'model': model, 'engram_tables': 1, 'core': core,
                      'preparation': {'reproduction_args': json.loads(os.getenv('PREP_FLAGS', 'null'))}}))
    sys.exit(1 if 'invalid' in Path(a[1]).name else 0)
assert 'HF_TOKEN' not in os.environ
version = os.getenv('FIXTURE_FLARE_VERSION', '0.7.5')
new_runtime = version in ('0.7.7', '0.7.9', '0.7.11') or bool(os.getenv('MODERN_SOURCE_BUILD'))
legacy = ('--mtp-max-verification-token-budget', '--mtp-adaptive-verification-alpha')
if a == ['--version']:
    print(f'flare {version}')
    sys.exit(0)
assert a[0] == 'run'
hidden_cost = new_runtime or bool(os.getenv('HIDDEN_COST_SUPPORT'))
if a[-1] == '--help':
    if a[1:-1] and (a[1:-1] != ['--no-scheduler-cost-cache'] or os.getenv('NO_SCHEDULER_SUPPORT')):
        sys.exit(2)
    if not os.getenv('NO_SCHEDULER_SUPPORT'):
        print('      --scheduler-policy <MODE>')
        if not hidden_cost:
            print('      --no-scheduler-cost-cache')
    if not new_runtime:
        for flag in legacy:
            print(f'      {flag} <VALUE>')
    if not os.getenv('NO_PREFIX_DISK'):
        for suffix in ('disk', 'memory', 'max-age', 'disk-limit'):
            print('      --prefix-cache-' + suffix + ' <VALUE>')
    if os.getenv('SHARED_CUTS'):
        print('      --shared-prefix-checkpoints')
    if os.getenv('VISION_ROWS') == 'multi':
        print('      --vision-attachment-cache-entries <N>')
    elif os.getenv('VISION_ROWS'):
        print('      --vision-embedding-cache-entries <N>')
    if os.getenv('COALESCE_SUPPORT'):
        print('      --scheduler-prefix-coalesce-max-wait-ms <MS>')
    sys.exit(0)
if new_runtime:
    assert not any(flag in a for flag in legacy)
if '--vision-attachment-cache-entries' in a:
    assert os.getenv('FLARE_VISION_PACK_PAIRS') == os.getenv('EXPECTED_PAIRING', '0')
arg = lambda flag: a[a.index(flag) + 1]
if os.getenv('REVIEW'):
    import tomllib
    trust = Path(arg('--trust-store'))
    signer = {'fingerprint': 'a' * 64, 'namespace': 'fixture'}
    if not trust.exists() or signer not in tomllib.loads(trust.read_text())['trusted']:
        assert sys.stdin.isatty() and sys.stderr.isatty()
        assert '--dangerously-approve-key' not in a and '--dangerously-accept-publisher' not in a
        print('REVIEW FIXTURE', file=sys.stderr, flush=True)
        if input() != 'fixture':
            sys.exit(17)
        trust.write_text('[[trusted]]\\nnamespace = "fixture"\\nfingerprint = "' + 'a' * 64 + '"\\n')
model = arg('--served-model-name')
key = Path(arg('--api-key-file')).read_text().strip() if '--api-key-file' in a else ''
if delay := os.getenv('START_DELAY'):
    time.sleep(float(delay))
if 'EXIT_BEFORE_LISTEN' in os.environ:
    sys.exit(17)
if release := os.getenv('DRAIN_RELEASE'):
    def drain(*_):
        if Path(release).exists():
            sys.exit(0)
    signal.signal(signal.SIGTERM, drain)
class Handler(http.server.BaseHTTPRequestHandler):
    def send(self, data, status=200):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        if self.path == '/health':
            if (trigger := os.getenv('EXIT_DURING_PROBE')) and Path(trigger).exists():
                if replacement := os.getenv('REPLACE_DURING_PROBE'):
                    Path(os.environ['STATE_DIR'], 'service.json').write_text(replacement)
                # Keep the accepted socket open after the listener PID dies to exercise
                # process monitoring rather than prompt HTTP disconnect handling.
                if os.fork():
                    os._exit(17)
                self.server.socket.close()
                self.connection.settimeout(5)
                try:
                    self.connection.recv(1)
                except TimeoutError:
                    pass
                os._exit(0)
            self.send({'status': 'sleeping' if model == 'asleep' else 'ok'})
        elif key and self.headers.get('Authorization') != 'Bearer ' + key:
            self.send({'error': {'message': 'Unauthorized'}}, 401)
        elif self.path == '/v1/models':
            self.send({'data': [{'id':model}]})
        else:
            self.send({}, 404)
    def do_POST(self):
        if key and self.headers.get('Authorization') != 'Bearer ' + key:
            return self.send({}, 401)
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert self.path == '/v1/chat/completions' and body['model'] == model
        self.send({'model': model, 'choices': [{'index':0, 'finish_reason':'stop',
                   'message':{'role':'assistant','content':'OK'}}]})
http.server.HTTPServer((arg('--host'), int(arg('--port'))), Handler).serve_forever()
'''


class Lifecycle(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = self.root / 'state'
        for script in ('start.sh', 'stop.sh', 'scripts/config.sh', 'scripts/prepare.sh',
                       'scripts/qwen4_view.py', 'scripts/qwen4_convert.py', 'scripts/qwen4_swift.py',
                       'tools/qwen4_service.py', 'tools/hyperflare_ready.py', 'tools/client.py', 'tools/request_policy.py'):
            (self.root / script).parent.mkdir(exist_ok=True)
            shutil.copy2(ROOT / script, self.root / script)
        self.core = self.root / 'model core.safetensors'
        self.core.touch()
        binary = self.root / 'flare'
        binary.write_text(SERVER)
        binary.chmod(0o700)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        self.env = dict(PATH=os.environ['PATH'], HOME=str(self.root), PORT=str(port),
                        STATE_DIR=str(self.state), FLARE_CORE=str(self.core),
                        FLARE_BIN=str(binary), PARALLEL='1', WAIT_TIMEOUT='4', STOP_TIMEOUT='2')

    @property
    def record(self):
        return self.state / 'service.json'

    def invoke(self, *args, stop=False, prepare=False, ok=True, errors=(), **env):
        script = 'scripts/prepare.sh' if prepare else 'stop.sh' if stop else 'start.sh'
        result = subprocess.run([self.root / script, *args], env=self.env | env,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        for error in errors:
            self.assertIn(error, result.stderr)
        self.assertNotIn('Traceback', result.stderr)
        return result.stdout

    def configure_prepare(self):
        # Standalone preparation tests exercise the real pinned-view verifier. Here
        # substitute that boundary so these cases exercise locking and export intent.
        (self.root / 'scripts/qwen4_view.py').write_text('print("Verified fixture checkpoint")\n')
        activity = self.root / 'prepare-activity'
        ignition = self.root / 'ignition'
        ignition.write_text('''#!/bin/sh
set -eu
printf 'export\\n' >> "$ACTIVITY"
mkdir -p "$ENTRY"
printf 'core data' > "$ENTRY/model.safetensors"
printf 'Exported cache entry: %s\\n' "$ENTRY"
''')
        ignition.chmod(0o700)
        self.env.update(IGNITION_BIN=str(ignition), ACTIVITY=str(activity), ENTRY=str(self.root / 'export'))
        return activity

    def wait_for_inspection(self, marker, startup):
        deadline = time.monotonic() + 4
        while not marker.exists() and startup.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(marker.exists())

    def test_dry_run_is_inert_and_preserves_paths_and_overrides(self):
        out = self.invoke('--parallel', '2', DRY_RUN='1', PARALLEL='1', HF_TOKEN='private-test-value')
        self.assertNotIn('private-test-value', out)
        cmd = shlex.split(out.splitlines()[-1])
        self.assertEqual(cmd[:3], [self.env['FLARE_BIN'], 'run', str(self.core)])
        self.assertEqual(cmd[cmd.index('--max-concurrency') + 1], '2')
        self.assertIn('--verify-weights', cmd)
        self.assertNotIn('--dangerously-approve-key', cmd)
        self.assertFalse(self.state.exists())

    def test_default_shared_kv_leaves_checkpoint_room_for_a_256k_prompt(self):
        cmd = shlex.split(self.invoke(DRY_RUN='1').splitlines()[-1])
        self.assertEqual(cmd[cmd.index('--kv-cache-limit') + 1], '393216')
        cmd = shlex.split(self.invoke('--context', '262144', DRY_RUN='1').splitlines()[-1])
        self.assertEqual(cmd[cmd.index('--kv-cache-limit') + 1], '262144')

    def test_nvme_prefix_cache_is_private_bounded_reusable_and_opt_in(self):
        self.addCleanup(self.invoke, stop=True)
        config = self.root / '.env'
        config.write_text('PREFIX_CACHE_DISK_GIB=3\nPREFIX_CACHE_MAX_AGE_SECONDS=7200\n')
        plan = shlex.split(self.invoke('--dry-run').splitlines()[-1])
        directory = Path(plan[plan.index('--prefix-cache-disk') + 1])
        self.assertEqual(directory.parent, self.state)
        self.assertFalse(self.state.exists())
        self.invoke()
        self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
        control = json.loads(self.record.read_text())
        command = control['command']
        for flag, limit in (('disk-limit', '3G'), ('memory', '0'), ('max-age', '7200s')):
            self.assertEqual(command[command.index('--prefix-cache-' + flag) + 1], limit)
        self.invoke()
        self.assertEqual(json.loads(self.record.read_text())['pid'], control['pid'])
        self.invoke(PREFIX_CACHE_DISK_GIB='2', ok=False, errors=('restart',))
        self.invoke(stop=True)
        self.invoke()
        self.assertTrue(directory.is_dir())
        config.unlink()
        self.invoke('restart')
        command = json.loads(self.record.read_text())['command']
        self.assertNotIn('--prefix-cache-disk', command)
        self.assertEqual(command[command.index('--prefix-cache-disk-limit') + 1], '0')
        self.assertTrue(directory.is_dir())

    def test_interrupted_first_cache_publication_leaves_the_next_start_recoverable(self):
        from unittest.mock import patch
        import qwen4_service as service
        path = self.root / 'cache'
        with patch.object(Path, 'touch', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                service.ensure_cache_directory(path)
        self.assertFalse(path.exists())
        service.ensure_cache_directory(path)
        self.assertEqual(path.stat().st_mode & 0o777, 0o700)
        self.assertTrue((path / '.qwen4-prefix-store').is_file())

    def test_cache_preflight_rejects_public_or_foreign_storage_without_stopping(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        serving = self.record.read_bytes()
        key = self.root / 'key'
        key.write_text('private-test-key')
        key.chmod(0o600)
        settings = {'PREFIX_CACHE_DISK_GIB': '2'}
        for bad in ({'PREFIX_CACHE_DISK_GIB': '0.5'}, {'PREFIX_CACHE_DISK_GIB': '-1'},
                    {'PREFIX_CACHE_MAX_AGE_SECONDS': 'off'}, {'PREFIX_CACHE_MAX_AGE_SECONDS': '0'},
                    {'HOST': '0.0.0.0', 'FLARE_API_KEY_FILE': str(key)}, {'NO_PREFIX_DISK': '1'}):
            with self.subTest(bad=bad):
                self.invoke('restart', **(settings | bad), ok=False, errors=('PREFIX_CACHE',))
                self.assertEqual(self.record.read_bytes(), serving)
        cmd = shlex.split(self.invoke('--dry-run', **settings).splitlines()[-1])
        directory = Path(cmd[cmd.index('--prefix-cache-disk') + 1])
        other = self.root / 'unrelated'
        other.mkdir(mode=0o700)
        directory.symlink_to(other, target_is_directory=True)
        self.invoke('restart', **settings, ok=False, errors=('prefix cache',))
        self.assertEqual(list(other.iterdir()), [])
        directory.unlink()
        directory.mkdir(mode=0o700)
        (directory / 'other.ckpt').write_text('preserve')
        self.invoke('restart', **settings, ok=False, errors=('prefix cache',))
        self.assertEqual((directory / 'other.ckpt').read_text(), 'preserve')
        self.assertEqual(self.record.read_bytes(), serving)
        directory.rename(self.root / 'unowned')
        self.invoke('restart', **settings)
        after = self.record.read_bytes()
        directory.chmod(0o755)
        self.invoke('restart', **settings, ok=False, errors=('prefix cache',))
        self.assertEqual(self.record.read_bytes(), after)

    def test_dotenv_is_literal_and_cannot_override_exported_values(self):
        marker = self.root / 'unexpected'
        (self.root / '.env').write_text(f'PORT=8000\nSERVED_NAME=test-alias\nHF_CACHE=/data/$(touch {marker})\n')
        cmd = shlex.split(self.invoke('--dry-run').splitlines()[-1])
        self.assertEqual(cmd[cmd.index('--port') + 1], self.env['PORT'])
        self.assertEqual(cmd[cmd.index('--served-model-name') + 1], 'test-alias')
        self.assertFalse(marker.exists())

    def test_dflash_profile_never_reuses_an_mtp_export(self):
        self.state.mkdir(mode=0o700)
        (self.state / 'core.path').write_text(str(self.core) + '\n')
        env = dict(FLARE_CORE='', PREPARE='0', FLARE_PROFILE='dflash2')
        self.invoke('--dry-run', ok=False, **env)
        other = self.root / 'dflash model.safetensors'
        (self.state / 'core-dflash2.path').write_text(str(other) + '\n')
        out = self.invoke('--dry-run', FLARE_TRUST_STORE=str(self.root / 'trust.toml'), **env)
        inspect, run = map(shlex.split, out.splitlines())
        for cmd in (inspect, run):
            self.assertEqual(cmd[2], str(other))
            self.assertEqual(cmd[cmd.index('--trust-store') + 1], str(self.root / 'trust.toml'))
        self.assertEqual(run[run.index('--mtp-max-verification-token-budget') + 1], '7')
        self.assertEqual(run[run.index('--mtp-adaptive-verification-alpha') + 1], '1.5')
        self.assertEqual(run[run.index('--embedding-table-storage') + 1], 'ram')
        self.invoke('--dry-run', '--parallel', '2', ok=False, **env)
        self.invoke('--dry-run', ok=False, FLARE_PROFILE='unknown')

    def test_dflash_parallel_override_uses_batch_core_and_shared_budget(self):
        self.state.mkdir(mode=0o700)
        batch = self.root / 'multi-lane.safetensors'
        (self.state / 'core-dflash2-batch.path').write_text(str(batch) + '\n')
        (self.state / 'core-dflash2.path').write_text(str(self.core) + '\n')
        env = dict(FLARE_CORE='', PREPARE='0', FLARE_PROFILE='dflash2')
        for lanes in ('2', '4', '8'):
            out = self.invoke('--dry-run', '--parallel', lanes, PARALLEL='1', **env)
            inspect, run = map(shlex.split, out.splitlines())
            self.assertEqual((inspect[2], run[2]), (str(batch), str(batch)))
            self.assertEqual(run[run.index('--max-concurrency') + 1], lanes)
            self.assertNotIn('--mtp-max-verification-token-budget', run)
            self.assertNotIn('--mtp-verification-token-budget', run)
        out = self.invoke('--dry-run', '--parallel', '1', PARALLEL='4', **env)
        self.assertEqual(shlex.split(out.splitlines()[-1])[2], str(self.core))

    def test_drafter_and_chunk_select_matching_core_on_parallel_override(self):
        self.state.mkdir(mode=0o700)
        (self.root / '.env').write_text('FLARE_PROFILE=dflash2-head\nDFLASH_DRAFTER=agent-v1\n'
                                       'PREFILL_CHUNK_SIZE=8192\nB12X_DYNAMIC_DETERMINISTIC_OUTPUT=1\n')
        env = dict(FLARE_CORE='', PREPARE='0', PARALLEL='1')
        (self.state / 'core-dflash2-head-batch.path').write_text(str(self.core) + '\n')
        self.invoke('--dry-run', '--parallel', '4', ok=False, **env)
        marker = self.state / 'core-dflash2-head-agent-v1-p8192-deterministic-batch.path'
        marker.write_text(str(self.root / 'alternate core') + '\n')
        run = shlex.split(self.invoke('--dry-run', '--parallel', '4', **env).splitlines()[-1])
        self.assertEqual(run[2], str(self.root / 'alternate core'))
        self.assertNotIn('--mtp-max-verification-token-budget', run)
        self.invoke('--dry-run', ok=False, **env)

    def test_verification_schedule_preserves_capacity_and_requires_restart(self):
        (self.root / '.env').write_text('FLARE_PROFILE=dflash2-mxfp8\nDFLASH_ALPHA=1:1.5,2:1.5,4:1.0,8:0.8\n')
        cmd = shlex.split(self.invoke('--dry-run', '--parallel', '8').splitlines()[-1])
        self.assertEqual(cmd[cmd.index('--mtp-adaptive-verification-alpha') + 1], '1:1.5,2:1.5,4:1.0,8:0.8')
        self.assertNotIn('--mtp-max-verification-token-budget', cmd)
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_bytes()
        self.invoke(ok=False, DFLASH_ALPHA='0.8', errors=('restart',))
        for invalid in ('0', '-1', 'inf', 'nan', '1:1.2,1:1', '4:1,2:2', '0:1', '1:0', '2:', '1,2:1', '1:1,'):
            with self.subTest(invalid=invalid):
                self.invoke('restart', ok=False, DFLASH_ALPHA=invalid, errors=('DFLASH_ALPHA',))
                self.assertEqual(self.record.read_bytes(), original)
        self.invoke('restart', DFLASH_ALPHA='0.8')
        cmd = json.loads(self.record.read_bytes())['command']
        self.assertEqual(cmd[cmd.index('--mtp-adaptive-verification-alpha') + 1], '0.8')

    def test_packed_marker_follows_cli_lanes_and_never_substitutes_singleton_graphs(self):
        self.state.mkdir(mode=0o700)
        env = dict(FLARE_CORE='', PREPARE='0', FLARE_PROFILE='dflash2', PARALLEL='1')
        (self.root / '.env').write_text('PACKED_PREFILL=1\n')
        (self.state / 'core-dflash2-batch.path').write_text(str(self.core) + '\n')
        self.invoke('--dry-run', ok=False, errors=('PACKED_PREFILL',), **env)
        self.invoke('--dry-run', '--parallel', '8', ok=False, **env)
        packed = self.root / 'packed'
        (self.state / 'core-dflash2-batch-packed.path').write_text(str(packed) + '\n')
        launch = self.invoke('--dry-run', '--parallel', '8', **env)
        self.assertEqual(shlex.split(launch.splitlines()[-1])[2], str(packed))
        self.invoke('--dry-run', '--parallel', '8', ok=False, PACKED_PREFILL='0',
                    KV_CACHE_FORMAT='nvfp4_4o6kv', **env)

    def test_image_slot_selection_never_silently_reuses_a_different_batch_core(self):
        self.state.mkdir(mode=0o700)
        (self.root / '.env').write_text('DFLASH_IMAGE_SLOTS=4\n')
        env = dict(FLARE_CORE='', PREPARE='0', FLARE_PROFILE='dflash2-mxfp8', PARALLEL='1',
                   DFLASH_DRAFTER='radixark', PACKED_PREFILL='0')
        batch = self.root / 'one-vision-slot.safetensors'
        media = self.root / 'four-vision-slots.safetensors'
        (self.state / 'core-dflash2-mxfp8.path').write_text(str(self.core) + '\n')
        (self.state / 'core-dflash2-mxfp8-batch.path').write_text(str(batch) + '\n')
        self.invoke('--dry-run', '--parallel', '8', ok=False, **env)
        (self.state / 'core-dflash2-mxfp8-batch-images4.path').write_text(str(media) + '\n')
        for lanes, override, expected in [('8', {}, media), ('8', {'DFLASH_IMAGE_SLOTS': '1'}, batch),
                                           ('1', {}, self.core)]:
            with self.subTest(lanes=lanes, override=override):
                out = self.invoke('--dry-run', '--parallel', lanes, **env, **override)
                inspect, run = map(shlex.split, out.splitlines())
                self.assertEqual((inspect[2], run[2]), (str(expected), str(expected)))

    def test_reference_prefill_uses_effective_cli_lane_count(self):
        args = dict(FLARE_PROFILE='dflash2', PARALLEL='8', FLARE_CORE='', PREFILL_CHUNK_SIZE='512')
        self.invoke('--dry-run', ok=False, **args, errors=('512',))
        plan = self.invoke('--dry-run', '--parallel', '1', **args)
        self.assertIn('core-dflash2-p512.path', plan)
        self.assertIn('--prefill-chunk-size 512', plan)

    def test_alternate_target_and_embedding_must_match_before_restart(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_bytes()
        options = dict(QWEN4_TARGET='chiseled', FLARE_PROFILE='dflash2-mxfp8', SERVED_NAME='local')
        expected = ('WarCollarIndustries-Qwen4-35B-A3B-Chiseled-NVFP4-'
                    'ade21818ea2487f9bd35a4e44319e41ca0474487-ple-bf16')
        for bad in ('fixture', expected.replace('bf16', 'fp8'), expected + '-other'):
            with self.subTest(bad=bad):
                self.invoke('restart', **options, CORE_ID=bad, ok=False, errors=('QWEN4_TARGET',))
                self.assertEqual(self.record.read_bytes(), original)
        self.invoke('restart', **options, CORE_ID=expected)
        self.assertNotEqual(self.record.read_bytes(), original)

    def test_explicit_core_must_match_adapter_revision_and_scale_before_restart(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_bytes()
        options = dict(FLARE_PROFILE='dflash2-mxfp8', SERVED_NAME='local')
        base = 'Qwen-Qwen4-35B-A3B-c93e56b88723044caa5fb44d752795e41f7a0cc8'
        for target in ('pi', 'super', 'kaio'):
            self.invoke('restart', **options, QWEN4_TARGET=target, CORE_ID=base + '-ple-bf16',
                        ok=False, errors=('QWEN4_TARGET',))
        for flags in ([], ['--dflash2-draft-scale', '1.10'], ['--dflash2-draft-scale']):
            self.invoke('restart', **options, DFLASH_DRAFT_SCALE='1.15', PREP_FLAGS=json.dumps(flags),
                        ok=False, errors=('--dflash2-draft-scale',))
        self.assertEqual(self.record.read_bytes(), original)
        self.invoke('restart', **options, DFLASH_DRAFT_SCALE='1.15',
                    PREP_FLAGS=json.dumps(['--dflash2-draft-scale', '1.15']))
        self.assertNotEqual(self.record.read_bytes(), original)

    def test_incompatible_vision_binary_or_core_keeps_current_service(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_bytes()
        options = dict(FLARE_PROFILE='dflash2-mxfp8', FLARE_PRESET='agent', VISION_EMBEDDING_CACHE_ENTRIES='8')
        old, new = '--vision-embedding-cache-entries', '--vision-attachment-cache-entries'
        # A custom binary declares its release; the attachment cache exists only on 0.7.11.
        self.invoke('restart', **options, VISION_MULTI_IMAGE='1', VISION_ROWS='multi', FIXTURE_FLARE_VERSION='0.7.11',
                    PREP_FLAGS=json.dumps([new, '8']), ok=False, errors=('FLARE_VERSION=0.7.11',))
        self.assertEqual(self.record.read_bytes(), original)
        for enabled, binary, core, required in (
                ('1', 'single', new, new), ('0', 'multi', old, old),
                ('1', 'multi', old, new), ('0', 'single', new, old)):
            release = dict(FLARE_VERSION='0.7.11', FIXTURE_FLARE_VERSION='0.7.11') if enabled == '1' else dict(
                FIXTURE_FLARE_VERSION='0.7.9')
            self.invoke('restart', **options, **release, VISION_MULTI_IMAGE=enabled, VISION_ROWS=binary,
                        PREP_FLAGS=json.dumps([core, '8']), ok=False, errors=(required,))
            self.assertEqual(self.record.read_bytes(), original)
        options['FLARE_VERSION'] = '0.7.11'
        self.invoke('restart', **options, VISION_MULTI_IMAGE='1', VISION_ROWS='multi', FIXTURE_FLARE_VERSION='0.7.9',
                    PREP_FLAGS=json.dumps([new, '8']), ok=False, errors=('Flare 0.7.11 binary',))
        self.assertEqual(self.record.read_bytes(), original)
        options['FIXTURE_FLARE_VERSION'] = '0.7.11'
        self.invoke('restart', **options, VISION_MULTI_IMAGE='1', VISION_ROWS='multi',
                    PREP_FLAGS=json.dumps([new, '8']))
        self.assertIn(new, json.loads(self.record.read_text())['command'])
        record = self.record.read_bytes()
        self.invoke(**options, VISION_MULTI_IMAGE='1', VISION_ROWS='multi')
        self.assertEqual(self.record.read_bytes(), record)
        self.invoke(**options, VISION_MULTI_IMAGE='1', VISION_ROWS='multi', FLARE_VISION_PACK_PAIRS='1',
                    ok=False, errors=('restart',))
        self.assertEqual(self.record.read_bytes(), record)
        self.invoke('restart', **options, VISION_MULTI_IMAGE='1', VISION_ROWS='multi',
                    FLARE_VISION_PACK_PAIRS='1', EXPECTED_PAIRING='1', PREP_FLAGS=json.dumps([new, '8']))
        self.assertNotEqual(json.loads(record)['pid'], json.loads(self.record.read_bytes())['pid'])

    def test_patched_kernel_build_cannot_be_selected_with_a_stock_override(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_bytes()
        for kind in ('grouped-qsa', 'mse-head', 'compact-verify', 'sorted-head'):
            self.invoke('restart', QWEN4_EXPERIMENT=kind, FLARE_PROFILE='dflash2-mxfp8',
                        ok=False, errors=('FLARE_CORE',))
        self.assertEqual(self.record.read_bytes(), original)

    def test_pdl_requires_dependency_readback_before_replacing_a_server(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_bytes()
        options = dict(FLARE_PROFILE='dflash2-mxfp8', QWEN4_EXPERIMENT='pdl')
        self.invoke('restart', **options, PREP_FLAGS='["--qwen4-pdl"]', ok=False, errors=('0.7.7',))
        self.invoke('restart', **options, FLARE_PRESET='agent', FIXTURE_FLARE_VERSION='0.7.9',
                    PREP_FLAGS='[]', ok=False, errors=('--qwen4-pdl',))
        self.assertEqual(self.record.read_bytes(), original)

    def test_dflash_batch_cold_launch_checks_capacity_before_replacing_single_core(self):
        self.state.mkdir(mode=0o700)
        single = self.state / 'core-dflash2.path'
        single.write_text(str(self.core) + '\n')
        activity = self.configure_prepare()
        self.env.update(FLARE_CORE='', FLARE_PROFILE='dflash2')
        self.invoke('--parallel', '4', ok=False, errors=('capacity',))
        self.assertEqual(activity.read_text(), 'export\n')
        self.assertEqual(single.read_text(), str(self.core) + '\n')
        self.assertEqual((self.state / 'core-dflash2-batch.path').read_text().strip(),
                         str(self.root / 'export/model.safetensors'))
        self.assertFalse(self.record.exists())

    def test_legacy_mxfp8_export_does_not_shadow_original_weights(self):
        self.state.mkdir(mode=0o700)
        (self.state / 'core-dflash2.path').write_text(str(self.core) + '\n')
        env = dict(FLARE_CORE='', PREPARE='0', FLARE_PROFILE='dflash2-mxfp8',
                   DFLASH_DRAFTER='radixark', PACKED_PREFILL='0', DFLASH_IMAGE_SLOTS='1')
        self.invoke('--dry-run', ok=False, **env)
        target = self.root / 'fast model.safetensors'
        (self.state / 'core-dflash2-mxfp8.path').write_text(str(target) + '\n')
        out = self.invoke('--dry-run', **env)
        run = shlex.split(out.splitlines()[-1])
        self.assertEqual(run[2], str(target))
        self.assertIn('--verify-weights', run)
        self.assertEqual(run[run.index('--embedding-table-storage') + 1], 'ram')
        (self.state / 'core-dflash2-batch.path').write_text(str(self.core) + '\n')
        self.invoke('--dry-run', '--parallel', '2', ok=False, **env)
        batch = self.root / 'fast batch.safetensors'
        (self.state / 'core-dflash2-mxfp8-batch.path').write_text(str(batch) + '\n')
        out = self.invoke('--dry-run', '--parallel', '8', **env)
        run = shlex.split(out.splitlines()[-1])
        self.assertEqual(run[2], str(batch))
        self.assertNotIn('--mtp-max-verification-token-budget', run)
        out = self.invoke('--dry-run', FLARE_PROFILE='dflash2', FLARE_CORE='', PREPARE='0')
        self.assertEqual(shlex.split(out.splitlines()[-1])[2], str(self.core))

    def test_table_read_ahead_cannot_block_launch_on_a_nonregular_companion(self):
        self.state.mkdir(mode=0o700)
        (self.state / 'core-dflash2.path').write_text(str(self.core) + '\n')
        weights = self.core.parent / 'weights'
        weights.mkdir()
        os.mkfifo(weights / 'engram-0-weights.safetensors')
        self.addCleanup(self.invoke, stop=True)
        out = self.invoke(FLARE_PROFILE='dflash2', FLARE_CORE='', PREPARE='0')
        self.assertIn('Hyperflare ready', out)
        self.assertIn('--verify-weights', json.loads(self.record.read_text())['command'])

    def test_example_and_cli_lanes_select_the_same_core_for_export_and_launch(self):
        shutil.copy2(ROOT / '.env.example', self.root / '.env')
        del self.env['PARALLEL']
        self.env.update(FLARE_CORE='', IGNITION_BIN='/missing/ignition')
        for flags, lanes in (([], '8'), (['--parallel', '1'], '1'), (['--parallel', '2'], '2')):
            with self.subTest(lanes=lanes):
                out = self.invoke('--dry-run', *flags)
                args = shlex.split(next(line.removeprefix('Would run:') for line in out.splitlines()
                                        if line.startswith('Would run:')))
                run = shlex.split(out.splitlines()[-1])
                for cmd in (args, run):
                    self.assertEqual(cmd[cmd.index('--max-concurrency') + 1], lanes)
                self.assertEqual(args[args.index('--dflash2-drafter') + 1], 'dari')
                alpha = run[run.index('--mtp-adaptive-verification-alpha') + 1]
                if lanes == '1':
                    self.assertNotIn('--packed-prefill', args)
                    self.assertNotIn('--image-concurrency', args)
                    self.assertIn('core-dflash2-mxfp8-dari.path', run[2])
                    self.assertIn('--mtp-max-verification-token-budget', run)
                    self.assertEqual(alpha, '1.5')
                else:
                    self.assertIn('--packed-prefill', args)
                    self.assertEqual(args[args.index('--image-concurrency') + 1], '2')
                    self.assertIn('core-dflash2-mxfp8-dari-batch-packed-images2.path', run[2])
                    self.assertNotIn('--mtp-max-verification-token-budget', run)
                    self.assertEqual(alpha, '1:1.5,2:1.5,4:1.0,8:0.8')
                self.assertNotIn('--scheduler-prefix-coalesce-max-wait-ms', run)
        self.assertFalse(self.state.exists())

    def test_automatic_cache_respects_effective_lanes_manual_paths_and_stock_rollback(self):
        self.env.update(FLARE_BIN='', FLARE_CORE='', PARALLEL='1')
        flag = '--vision-attachment-cache-entries'
        for template in (False, True):
            if template:
                shutil.copy2(ROOT / '.env.example', self.root / '.env')
            for n in ('1', '2', '8'):
                with self.subTest(lanes=n, template=template):
                    plan = self.invoke('--dry-run', '--parallel', n)
                    export = shlex.split(next(line[10:] for line in plan.splitlines() if line.startswith('Would run:')))
                    run = shlex.split(plan.splitlines()[-1])
                    if n == '1':
                        self.assertNotIn(flag, export)
                        self.assertNotIn(flag, run)
                        self.assertIn('core-dflash2-mxfp8-dari-0.7.11.path', run[2])
                    else:
                        for cmd in (export, run):
                            self.assertEqual(cmd[cmd.index(flag) + 1], '8')
                        self.assertIn('dari-multi-vision8-0.7.11-batch-packed-images2.path', run[2])
                    # One lane drops the image cache, not the release, and the export records what the launch reads.
                    recorded = next(line for line in plan.splitlines() if 'Would record' in line).rsplit(' ', 1)[-1]
                    self.assertEqual(run[2], f'<core recorded in {recorded}>')
                    self.assertIn('/exporter-0.7.11-multi-vision/venv/bin/ignition', export[0])
                    self.assertIn('--no-scheduler-cost-cache', run)
                    self.assertEqual(run[run.index('--scheduler-policy') + 1], 'balanced')
                    self.assertNotIn('--mtp-adaptive-verification-alpha', run)
                    self.assertTrue(run[0].endswith('/flare-0.7.11-vision/flare'))
        self.env['PARALLEL'] = '8'
        stock, uncached = 'core-dflash2-mxfp8-dari-batch-packed-images2.path', \
            'core-dflash2-mxfp8-dari-0.7.11-batch-packed-images2.path'
        for override, record in ((dict(FLARE_BIN='/manual/flare'), stock), (dict(IGNITION_BIN='/manual/ignition'), stock),
                                 (dict(VISION_EMBEDDING_CACHE_ENTRIES='0'), uncached), (dict(FLARE_VERSION='0.7.5'), stock)):
            with self.subTest(override=override):
                plan = self.invoke('--dry-run', **override)
                self.assertNotIn(flag, plan)
                self.assertIn(record, plan)
        plan = self.invoke('--dry-run', '--core', str(self.core))
        self.assertNotIn(flag, plan)
        self.assertEqual(shlex.split(plan.splitlines()[-1])[2], str(self.core))
        self.assertFalse(self.state.exists())

    def test_bind_address_changes_only_the_listener_and_key(self):
        self.env.update(FLARE_BIN='', FLARE_CORE='')
        network = dict(HOST='0.0.0.0', FLARE_API_KEY_FILE='/private/key')

        def plan(**settings):
            *steps, run = self.invoke('--dry-run', **settings).splitlines()
            run = shlex.split(run)
            for flag in ('--host', '--api-key-file'):
                if flag in run:
                    del run[run.index(flag):run.index(flag) + 2]
            return steps, run

        for profile in (dict(PARALLEL='8'), dict(PARALLEL='1'),
                        dict(PARALLEL='8', VISION_EMBEDDING_CACHE_ENTRIES='0'),
                        dict(PARALLEL='8', VISION_EMBEDDING_CACHE_ENTRIES='0', FLARE_PRESET='agent'),
                        dict(PARALLEL='8', VISION_EMBEDDING_CACHE_ENTRIES='16', VISION_MULTI_IMAGE='1')):
            with self.subTest(profile=profile):
                self.assertEqual(plan(**profile, **network), plan(**profile))
        run = shlex.split(self.invoke('--dry-run', PARALLEL='8', **network).splitlines()[-1])
        self.assertEqual(run[run.index('--host') + 1], '0.0.0.0')
        self.assertEqual(run[run.index('--api-key-file') + 1], '/private/key')
        self.assertEqual(run[run.index('--vision-attachment-cache-entries') + 1], '8')
        self.assertIn('core-dflash2-mxfp8-dari-multi-vision8-0.7.11-batch-packed-images2.path', run[2])
        self.assertTrue(run[0].endswith('/flare-0.7.11-vision/flare'), run[0])

    def test_single_lane_bf12_does_not_reuse_the_mxfp8_head(self):
        self.env.update(FLARE_BIN='', FLARE_CORE='', PARALLEL='8')
        self.state.mkdir(mode=0o700)
        for mxfp8_head in ('core-dflash2-mxfp8-dari.path', 'core-dflash2-mxfp8-dari-0.7.11.path'):
            (self.state / mxfp8_head).write_text(str(self.core))
        plan = self.invoke('--parallel', '1', '--dry-run', TARGET_HEAD_QUANTIZATION='bf12')
        self.assertIn('--target-head-quantization bf12', plan)
        self.assertIn('/exporter-0.7.11-bf12/venv/bin/ignition', plan)
        run = shlex.split(plan.splitlines()[-1])
        self.assertIn('core-dflash2-mxfp8-dari-0.7.11-bf12.path', run[2])
        self.assertTrue(run[0].endswith('/flare-0.7.11-vision/flare'), run[0])
        # The BF12 head exists only in the newest exporter; never pair it with the 0.7.5 runtime.
        self.invoke('--dry-run', TARGET_HEAD_QUANTIZATION='bf12', FLARE_VERSION='0.7.5', ok=False,
                    errors=('TARGET_HEAD_QUANTIZATION=bf12 requires Hyperflare 0.7.11',))
        self.assertFalse((self.root / 'work').exists())

    def test_attachment_cache_rejects_unavailable_kernel_profile(self):
        self.invoke('--dry-run', FLARE_BIN='', FLARE_CORE='', PARALLEL='8',
                    VISION_MULTI_IMAGE='1', VISION_EMBEDDING_CACHE_ENTRIES='8',
                    B12X_PROFILE='gb10-dec19', ok=False, errors=('B12X_PROFILE',))
    def test_packing_in_dotenv_is_runtime_only_when_switching_to_one_lane(self):
        self.env.update(FLARE_BIN='', FLARE_CORE='', PARALLEL='8')
        (self.root / '.env').write_text('FLARE_VISION_PACK_PAIRS=1\n')
        batch = self.invoke('--dry-run')
        self.assertIn('FLARE_VISION_PACK_PAIRS=1', batch)
        self.assertIn('--vision-attachment-cache-entries 8', batch)
        single = self.invoke('--parallel', '1', '--dry-run')
        self.assertIn('core-dflash2-mxfp8-dari-0.7.11.path', single)
        self.assertNotIn('vision-attachment-cache', single)
        self.assertNotIn('FLARE_VISION_PACK_PAIRS', single)
        self.invoke('--dry-run', VISION_EMBEDDING_CACHE_ENTRIES='0', ok=False,
                    errors=('FLARE_VISION_PACK_PAIRS',))
        self.invoke('--dry-run', FLARE_VISION_PACK_PAIRS='always', ok=False, errors=('FLARE_VISION_PACK_PAIRS',))

    def test_old_stock_record_is_served_only_by_its_own_release(self):
        self.state.mkdir(mode=0o700)
        stock = self.state / 'core-dflash2-mxfp8-dari-batch-packed-images2.path'
        stock.write_text(str(self.core) + '\n')
        self.env.update(FLARE_BIN='', FLARE_CORE='', PARALLEL='8', PREPARE='0')
        self.invoke('--dry-run', ok=False, errors=('no prepared core',))
        # Turning the image cache off keeps the release, so the 0.7.5 core still has no 0.7.11 runtime.
        self.invoke('--dry-run', VISION_EMBEDDING_CACHE_ENTRIES='0', ok=False, errors=('no prepared core',))
        run = shlex.split(self.invoke('--dry-run', FLARE_VERSION='0.7.5').splitlines()[-1])
        self.assertEqual(run[2], str(self.core))
        self.assertTrue(run[0].endswith('/work/spark-0.7.5/flare/flare'), run[0])
        self.assertEqual(stock.read_text(), str(self.core) + '\n')

    def test_one_release_builds_the_exporter_the_runtime_and_the_record(self):
        self.env.update(FLARE_BIN='', FLARE_CORE='', PARALLEL='8')
        new, multi, bf12 = 'flare-0.7.11-vision', 'exporter-0.7.11-multi-vision', 'exporter-0.7.11-bf12'
        cases = (
            ({}, (), '0.7.11', multi, new, 'core-dflash2-mxfp8-dari-multi-vision8-0.7.11-batch-packed-images2.path'),
            (dict(VISION_EMBEDDING_CACHE_ENTRIES='0'), (), '0.7.11', multi, new,
             'core-dflash2-mxfp8-dari-0.7.11-batch-packed-images2.path'),
            ({}, ('--parallel', '1'), '0.7.11', multi, new, 'core-dflash2-mxfp8-dari-0.7.11.path'),
            (dict(TARGET_HEAD_QUANTIZATION='bf12'), (), '0.7.11', bf12, new,
             'core-dflash2-mxfp8-dari-multi-vision8-0.7.11-bf12-batch-packed-images2.path'),
            (dict(TARGET_HEAD_QUANTIZATION='bf12', VISION_EMBEDDING_CACHE_ENTRIES='0'), (), '0.7.11', bf12, new,
             'core-dflash2-mxfp8-dari-0.7.11-bf12-batch-packed-images2.path'),
            (dict(TARGET_HEAD_QUANTIZATION='bf12', FLARE_PROFILE='dflash2'), (), '0.7.11', bf12, new,
             'core-dflash2-0.7.11-bf12-batch.path'),
            (dict(VISION_EMBEDDING_CACHE_ENTRIES='0'), ('--preset', 'agent'), '0.7.11', multi, new,
             'core-dflash2-mxfp8-dari-0.7.11-batch-packed-images2.path'),
            (dict(FLARE_VERSION='0.7.11', VISION_EMBEDDING_CACHE_ENTRIES='0'), (), '0.7.11', multi, new,
             'core-dflash2-mxfp8-dari-0.7.11-batch-packed-images2.path'),
            (dict(FLARE_VERSION='0.7.5'), (), '0.7.5', 'exporter-packed', 'flare',
             'core-dflash2-mxfp8-dari-batch-packed-images2.path'),
            (dict(FLARE_PROFILE='dflash2'), (), '0.7.5', 'exporter', 'flare', 'core-dflash2-batch.path'),
            (dict(FLARE_PROFILE='mtp', PARALLEL='1'), (), '0.7.5', 'exporter', 'flare', 'core.path'),
            (dict(QWEN4_EXPERIMENT='mse-head'), (), '0.7.5', 'exporter-next-mse-head', 'flare',
             'core-dflash2-mxfp8-dari-mse-head-batch-packed-images2.path'),
        )
        for settings, flags, release, exporter, runtime, record in cases:
            with self.subTest(settings=settings, flags=flags):
                plan = self.invoke('--dry-run', *flags, **settings)
                export = next(line for line in plan.splitlines() if line.startswith('Would run:'))
                run = shlex.split(plan.splitlines()[-1])
                self.assertIn(f'/work/spark-0.7.5/{exporter}/venv/bin/ignition', export)
                self.assertEqual(run[0], str(self.root / 'work/spark-0.7.5' / runtime / 'flare'))
                self.assertEqual(run[2], f'<core recorded in {self.state / record}>')
                if settings.get('FLARE_PROFILE') != 'mtp':
                    self.assertEqual('--mtp-adaptive-verification-alpha' in run, release == '0.7.5')
                unset = '' if 'FLARE_VERSION' in settings else ' (FLARE_VERSION unset)'
                self.assertIn(f'Hyperflare {release}: exporter and runtime{unset}\n', plan)
        self.assertFalse(self.state.exists())
        self.assertFalse((self.root / 'work').exists())

    def test_settings_a_release_cannot_build_are_refused_not_downgraded(self):
        self.env.update(FLARE_BIN='', FLARE_CORE='', PARALLEL='8')
        for settings, flags, error in (
                (dict(FLARE_VERSION='0.7.5', TARGET_HEAD_QUANTIZATION='bf12'), (), 'requires Hyperflare 0.7.11'),
                (dict(FLARE_VERSION='0.7.5', VISION_MULTI_IMAGE='1', VISION_EMBEDDING_CACHE_ENTRIES='8'), (),
                 'requires Hyperflare 0.7.11'),
                # The message names what blocks the newest release, not settings that are already unset.
                (dict(DFLASH_DRAFTER='prexon', FLARE_PROFILE='dflash2'), (), 'builds only Unbound dflash2-mxfp8'),
                (dict(VISION_MULTI_IMAGE='1', VISION_EMBEDDING_CACHE_ENTRIES='8', DFLASH_ALPHA='1.5'), (),
                 'unset DFLASH_ALPHA'),
                (dict(FLARE_BIN='/custom/flare', VISION_MULTI_IMAGE='1', VISION_EMBEDDING_CACHE_ENTRIES='8'), (),
                 'unset IGNITION_BIN and FLARE_BIN'),
                (dict(FLARE_VERSION='0.7.5'), ('--preset', 'agent'), 'agent preset'),
                (dict(FLARE_PROFILE='mtp', PARALLEL='1'), ('--preset', 'agent'), 'agent preset'),
                (dict(FLARE_VERSION='0.7.11', FLARE_PROFILE='mtp', PARALLEL='1'), (), 'FLARE_VERSION=0.7.11 builds only'),
                (dict(FLARE_VERSION='0.7.11', QWEN4_TARGET='nvidia'), (), 'FLARE_VERSION=0.7.11 builds only'),
                (dict(FLARE_VERSION='0.7.11', QWEN4_EXPERIMENT='mse-head'), (), 'FLARE_VERSION=0.7.11 builds only'),
                (dict(FLARE_VERSION='0.7.11', DFLASH_ALPHA='1.5'), (), 'DFLASH_ALPHA'),
                (dict(FLARE_VERSION='0.7.7'), (), 'no matching managed exporter'),
                (dict(FLARE_VERSION='0.7.9'), (), 'no matching managed exporter'),
                (dict(FLARE_VERSION='0.7.10'), (), 'FLARE_VERSION must be')):
            with self.subTest(settings=settings, flags=flags):
                self.invoke('--dry-run', *flags, **settings, ok=False, errors=(error,))
        self.assertFalse(self.state.exists())
        self.assertFalse((self.root / 'work').exists())

    def test_uncached_newest_release_exports_and_serves_with_its_own_tools(self):
        # Substitute the network/build step only. With the image cache off, the release
        # still builds the exporter, the runtime and the kernel cache of the launch.
        self.configure_prepare()
        Path(self.env['IGNITION_BIN']).write_text('''#!/bin/sh
set -eu
printf 'export\\n' >> "$ACTIVITY"
while [ $# -gt 0 ]; do
  if [ "$1" = --config ]; then cp "$2" "$ENTRY.config"; fi
  shift
done
mkdir -p "$ENTRY"
printf 'core data' > "$ENTRY/model.safetensors"
printf 'Exported cache entry: %s\\n' "$ENTRY"
''')
        (self.root / 'tools/qwen4_setup.py').write_text('''import os, shutil, sys
from pathlib import Path
tools = Path(os.environ["QWEN4_TOOLS"])
source, target = {"runtime-0.7.11-vision": ("flare", tools / "flare-0.7.11-vision/flare"),
                  "exporter-0.7.11-multi-vision": ("ignition", tools / "exporter-0.7.11-multi-vision/venv/bin/ignition"),
                  }[sys.argv[1]]
if not target.exists():
    target.parent.mkdir(parents=True)
    shutil.copy2(source, target)
''')
        (self.root / '.env').write_text(f'PORT={self.env["PORT"]}\nVISION_EMBEDDING_CACHE_ENTRIES=0\n')
        self.env = {k: self.env[k] for k in ('HOME', 'ACTIVITY', 'ENTRY')}
        self.env.update(PATH=os.defpath, CAPACITY='8', FIXTURE_FLARE_VERSION='0.0.0', MODERN_SOURCE_BUILD='1')
        self.state = self.root / '.local/state/qwen4-hyperflare'
        self.addCleanup(self.invoke, stop=True)
        started = self.invoke()
        self.assertIn('Hyperflare ready', started)
        self.assertIn('Hyperflare 0.7.11: exporter and runtime (FLARE_VERSION unset)\n', started)
        command = json.loads(self.record.read_text())['command']
        marker = self.state / 'core-dflash2-mxfp8-dari-0.7.11-batch-packed-images2.path'
        self.assertEqual(command[2], marker.read_text().strip())
        self.assertEqual(command[0], str(self.root / 'work/spark-0.7.5/flare-0.7.11-vision/flare'))
        self.assertEqual(command[command.index('--max-concurrency') + 1], '8')
        self.assertEqual(command[command.index('--scheduler-policy') + 1], 'balanced')
        self.assertIn('--no-scheduler-cost-cache', command)
        self.assertNotIn('--vision-attachment-cache-entries', command)
        self.assertNotIn('--mtp-adaptive-verification-alpha', command)
        # The 0.7.5 exporters tune into "kernels"; the newest exporters never share it.
        config = tomllib.loads((self.root / 'export.config').read_text())
        self.assertEqual(Path(config['paths']['kernel_cache']), self.state / 'kernels-0711-multi-vision')
        self.assertEqual((self.root / 'prepare-activity').read_text(), 'export\n')

    def test_reject_world_readable_or_blank_credentials(self):
        key = self.root / 'api-key'
        key.write_text('test-only-secret')
        key.chmod(0o644)
        self.invoke(ok=False, FLARE_API_KEY_FILE=str(key))
        key.chmod(0o600)
        key.write_text('\n')
        self.invoke(ok=False, HOST='0.0.0.0', FLARE_API_KEY_FILE=str(key))
        self.assertFalse((self.state / 'service.json').exists())

    def test_fail_closed_before_starting_or_preparing(self):
        for bad in ({'HOST': '0.0.0.0'}, {'PORT': '65536'}, {'PARALLEL': '0'},
                    {'CONTEXT': '-5'}, {'MODEL_ID': 'other'}, {'DRY_RUN': 'true'},
                    {'FLARE_CORE': '', 'PREPARE': '0'}, {'FLARE_CORE': '/nonexistent/model.safetensors'}):
            with self.subTest(bad=bad):
                self.invoke(ok=False, **bad)
        self.assertFalse((self.state / 'service.json').exists())

    def test_reuse_restart_and_stop_with_private_key(self):
        key = self.root / 'key'
        key.write_text('test-only-secret\n')
        key.chmod(0o600)
        self.env['FLARE_API_KEY_FILE'] = str(key)
        self.addCleanup(self.invoke, stop=True)
        out = self.invoke(HF_TOKEN='not-for-inference')
        record = self.state / 'service.json'
        self.assertNotIn('test-only-secret', out + record.read_text())
        pid = json.loads(record.read_text())['pid']
        self.invoke()
        self.assertEqual(json.loads(record.read_text())['pid'], pid)
        self.invoke(ok=False, SERVED_NAME='changed')
        invalid = self.root / 'invalid.safetensors'
        invalid.touch()
        self.invoke('restart', ok=False, FLARE_CORE=str(invalid))
        self.invoke('restart', '--parallel', '2', ok=False)
        os.kill(pid, 0)
        self.invoke('restart', SERVED_NAME='changed')
        self.assertNotEqual(json.loads(record.read_text())['pid'], pid)
        self.invoke(stop=True)
        self.assertFalse(record.exists())
        self.assertTrue(self.core.exists())

    def test_cold_start_prepares_once_and_reuses_its_export(self):
        activity = self.configure_prepare()
        self.env['FLARE_CORE'] = ''
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_text()
        self.invoke()
        self.assertEqual(activity.read_text(), 'export\n')
        self.assertEqual(self.record.read_text(), original)

    def test_clean_clone_installs_once_and_stops_from_another_shell(self):
        # Substitute the network/build step only, not the scripts or the serving process.
        self.configure_prepare()
        (self.root / 'tools/qwen4_setup.py').write_text('''import os, shutil, sys
from pathlib import Path
assert "HF_TOKEN" not in os.environ
tools = Path(os.environ["QWEN4_TOOLS"])
if sys.argv[1] == "runtime-0.7.11-vision":
    source, target = "flare", tools / "flare-0.7.11-vision/flare"
else:
    assert sys.argv[1] == "exporter-0.7.11-multi-vision"
    source, target = "ignition", tools / sys.argv[1] / "venv/bin/ignition"
if not target.exists():
    target.parent.mkdir(parents=True)
    shutil.copy2(source, target)
    with open("installed", "a") as log:
        print(source, file=log)
''')
        (self.root / '.env').write_text(f'PORT={self.env["PORT"]}\nHF_TOKEN=fixture-only\n')
        self.env = {k: self.env[k] for k in ('HOME', 'ACTIVITY', 'ENTRY')}
        fixture = dict(PATH=os.defpath, CAPACITY='8', FIXTURE_FLARE_VERSION='0.0.0',
                       MODERN_SOURCE_BUILD='1', VISION_ROWS='multi',
                       PREP_FLAGS=json.dumps(['--vision-attachment-cache-entries', '8']))
        self.env.update(fixture)
        self.state = self.root / '.local/state/qwen4-hyperflare'
        self.assertIn('flare-0.7.11-vision', self.invoke('--dry-run'))
        self.assertFalse((self.root / 'work').exists())
        self.assertFalse(self.state.exists())
        self.addCleanup(self.invoke, stop=True)
        self.assertIn('Hyperflare ready', self.invoke())
        process = self.record.read_bytes()
        marker = self.state / 'core-dflash2-mxfp8-dari-multi-vision8-0.7.11-batch-packed-images2.path'
        command = json.loads(process)['command']
        self.assertEqual(command[2], marker.read_text().strip())
        self.assertEqual(command[command.index('--max-concurrency') + 1], '8')
        self.assertEqual(command[command.index('--vision-attachment-cache-entries') + 1], '8')
        self.assertIn('--verify-weights', command)
        self.assertIn('--no-scheduler-cost-cache', command)
        self.assertNotIn('--mtp-adaptive-verification-alpha', command)
        self.invoke()
        self.assertEqual(self.record.read_bytes(), process)
        self.invoke('restart', VISION_ROWS='single', ok=False, errors=('--vision-attachment-cache-entries',))
        self.invoke('restart', PREP_FLAGS='[]', ok=False, errors=('--vision-attachment-cache-entries',))
        self.assertEqual(self.record.read_bytes(), process)
        self.env = dict(HOME=str(self.root), PATH=os.defpath)
        self.invoke(stop=True)
        self.assertFalse(self.record.exists())
        self.assertIn('Hyperflare ready', self.invoke(HF_HUB_OFFLINE='1', **fixture))
        self.assertEqual((self.root / 'installed').read_text(), 'flare\nignition\n')
        self.assertEqual((self.root / 'prepare-activity').read_text(), 'export\n')

    def test_first_use_needs_a_terminal_and_matches_both_identity_fields(self):
        trust = self.root / 'trust.toml'
        trust.write_text('[[trusted]]\nnamespace="other"\nfingerprint="' + 'a' * 64 + '"\n'
                         '[[trusted]]\nnamespace="fixture"\nfingerprint="' + 'b' * 64 + '"\n')
        self.env.update(FLARE_TRUST_STORE=str(trust), REVIEW='1')
        self.invoke(ok=False, errors=('interactive terminal',))
        self.assertFalse(self.record.exists())
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        self.addCleanup(self.invoke, stop=True)
        with subprocess.Popen([self.root / 'start.sh'], env=self.env | {'WAIT_TIMEOUT': '1'},
                              stdin=slave, stderr=slave, stdout=subprocess.PIPE, text=True) as process:
            try:
                output = b''
                while b'REVIEW FIXTURE' not in output:
                    self.assertTrue(select.select([master], [], [], 5)[0], output)
                    output += os.read(master, 4096)
                # Reading the terms can take longer than the readiness timeout.
                self.assertFalse(select.select([process.stdout], [], [], 1.2)[0])
                os.write(master, b'fixture\n')
                self.assertTrue(select.select([process.stdout], [], [], 5)[0])
                self.assertIn('Hyperflare ready', process.stdout.readline())
                self.invoke(stop=True)
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                process.wait(timeout=5)
        self.assertIn('Hyperflare ready', self.invoke())

    def test_managed_publisher_does_not_hide_a_manual_export_signer(self):
        self.state.mkdir(mode=0o700)
        profile = self.state / 'development-publisher.json'
        profile.write_text('[]')
        marker = self.state / 'core.path'
        marker.write_text(str(self.core))
        self.env.update(FLARE_CORE='', FLARE_PROFILE='mtp')
        for line in self.invoke('--dry-run').splitlines():
            self.assertNotIn('--publisher-keys', shlex.split(line))
        marker.write_text(str(self.state / 'cores/model.safetensors'))
        for line in self.invoke('--dry-run').splitlines():
            cmd = shlex.split(line)
            self.assertEqual(cmd[cmd.index('--publisher-keys') + 1], str(profile))
        other = self.root / 'manual.json'
        for line in self.invoke('--dry-run', FLARE_PUBLISHER_KEYS=str(other)).splitlines():
            cmd = shlex.split(line)
            self.assertEqual(cmd[cmd.index('--publisher-keys') + 1], str(other))

    @unittest.skipUnless(Path('/usr/bin/python3.12').is_file(), 'needs Ubuntu system Python 3.12')
    def test_start_and_stop_are_independent_of_an_activated_python(self):
        wrong = self.root / 'python3'
        wrong.write_text('#!/bin/sh\nexit 71\n')
        wrong.chmod(0o700)
        path = f'{self.root}:{os.defpath}'
        self.assertIn('--verify-weights', self.invoke('--dry-run', PATH=path))
        self.assertIn('No managed', self.invoke(stop=True, PATH=path))
        self.assertFalse(self.state.exists())

    def test_bad_explicit_executables_do_not_trigger_automatic_installs(self):
        self.invoke(ok=False, FLARE_BIN='/missing/runtime', errors=('FLARE_BIN',))
        self.invoke(prepare=True, ok=False, IGNITION_BIN='/missing/ignition', errors=('IGNITION_BIN',))
        self.assertFalse((self.root / 'work').exists())

    def test_isolated_scheduler_timing_does_not_disable_gpu_prefix_reuse(self):
        (self.root / '.env').write_text('SCHEDULER_COST_CACHE=0\n')
        settings = dict(FLARE_PROFILE='dflash2', PARALLEL='4')
        run = shlex.split(self.invoke('--dry-run', **settings).splitlines()[-1])
        self.assertIn('--no-scheduler-cost-cache', run)
        self.assertNotIn('--no-prefix-cache', run)
        self.assertNotIn('--no-scheduler-cost-cache', self.invoke('--dry-run', SCHEDULER_COST_CACHE='1', **settings))
        self.invoke('--dry-run', ok=False, SCHEDULER_COST_CACHE='never', errors=('SCHEDULER_COST_CACHE',))
        self.assertFalse(self.state.exists())

    def test_managed_runtime_dry_run_names_the_release_without_running_flare(self):
        for settings, directory, step, legacy in (
                (dict(FLARE_VERSION='0.7.5', FLARE_PROFILE='dflash2'), 'flare', 'Would install the verified Flare 0.7.5', True),
                ({}, 'flare-0.7.11-vision', 'Would build the pinned, patched Flare 0.7.11', False)):
            with self.subTest(settings=settings):
                out = self.invoke('--dry-run', FLARE_BIN='', **settings)
                run = shlex.split(out.splitlines()[-1])
                self.assertEqual(run[0], str(self.root / 'work/spark-0.7.5' / directory / 'flare'))
                self.assertIn(step, out)
                self.assertEqual('--mtp-max-verification-token-budget' in run, legacy)
                self.assertEqual('--mtp-adaptive-verification-alpha' in run, legacy)
                self.assertIn('--verify-weights', run)
        self.assertFalse(self.state.exists())
        self.assertFalse((self.root / 'work').exists())

    def test_agent_preset_adds_nothing_on_the_newest_release_and_is_refused_on_the_older_one(self):
        self.state.mkdir(mode=0o700)
        marker = self.state / 'core-dflash2-mxfp8-dari-0.7.11-batch-packed-images2.path'
        marker.write_text(str(self.core) + '\n')
        options = dict(FLARE_BIN='', FLARE_CORE='', PARALLEL='8', PREPARE='0', VISION_EMBEDDING_CACHE_ENTRIES='0')

        def plan(*args, **env):
            return shlex.split(self.invoke('--dry-run', *args, **options, **env).splitlines()[-1])

        original = plan()
        (self.root / '.env').write_text('FLARE_PRESET=agent\n')
        agent = plan()
        self.assertEqual(agent, original)
        self.assertEqual(agent, plan('--preset', 'agent', FLARE_PRESET='default'))
        self.assertEqual(original, plan('--preset', 'default'))
        self.assertEqual(agent[2], str(self.core))
        self.assertTrue(agent[0].endswith('/flare-0.7.11-vision/flare'))
        self.assertIn('--verify-weights', agent)
        self.assertNotIn('--mtp-adaptive-verification-alpha', agent)
        self.assertIn('--no-scheduler-cost-cache', agent)
        self.assertEqual(agent[agent.index('--scheduler-policy') + 1], 'balanced')
        override = plan(SCHEDULER_COST_CACHE='1', FLARE_SCHEDULER_POLICY='interactive')
        self.assertNotIn('--no-scheduler-cost-cache', override)
        self.assertEqual(override[override.index('--scheduler-policy') + 1], 'interactive')
        # The preset never selects a release, so it is refused where the release is 0.7.5.
        for older in (dict(FLARE_VERSION='0.7.5'), dict(FLARE_PROFILE='dflash2')):
            with self.subTest(older=older):
                self.invoke('--dry-run', **options, **older, ok=False, errors=('agent preset needs Hyperflare 0.7.11',))
        self.assertEqual(marker.read_text(), str(self.core) + '\n')
        self.assertFalse((self.root / 'work').exists())

    def test_invalid_agent_preset_or_conflicting_tuning_cannot_stop_a_running_server(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_bytes()
        for options, field in [({'FLARE_PRESET': 'fastest'}, 'FLARE_PRESET'),
                               ({'FLARE_PRESET': 'agent', 'FLARE_VERSION': '0.7.5'}, 'FLARE_VERSION'),
                               ({'FLARE_PRESET': 'agent', 'DFLASH_ALPHA': '1.0'}, 'DFLASH_ALPHA')]:
            self.invoke('restart', ok=False, errors=(field,), **options)
            self.assertEqual(self.record.read_bytes(), original)
        self.invoke('restart', '--preset', 'agent', FIXTURE_FLARE_VERSION='0.7.9')
        self.assertIn('--no-scheduler-cost-cache', json.loads(self.record.read_text())['command'])
        self.invoke('restart', '--preset', 'default')
        self.assertEqual(json.loads(self.record.read_text())['command'], json.loads(original)['command'])

    def test_managed_release_switch_needs_a_restart_and_serves_with_its_own_runtime(self):
        # Replace only the download boundary; real staging paths and lifecycle
        # operations must use the runtime of the release selected for each launch.
        flare = Path(self.env['FLARE_BIN'])
        setup = self.root / 'tools/qwen4_setup.py'
        setup.write_text(f'''import os, shutil, sys
from pathlib import Path
root = Path(os.environ['QWEN4_TOOLS'])
path = root / {{'runtime': 'flare', 'runtime-0.7.11-vision': 'flare-0.7.11-vision'}}[sys.argv[1]] / 'flare'
path.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2({str(flare)!r}, path)
''')
        self.addCleanup(self.invoke, stop=True)
        older = dict(FLARE_BIN='', FLARE_VERSION='0.7.5')
        self.invoke(**older)
        original = json.loads(self.record.read_text())
        self.assertTrue(original['command'][0].endswith('/work/spark-0.7.5/flare/flare'))
        self.assertIn('--mtp-adaptive-verification-alpha', original['command'])
        newest = dict(FLARE_BIN='', FIXTURE_FLARE_VERSION='0.7.11')
        self.invoke(ok=False, errors=('restart',), **newest)
        self.assertEqual(json.loads(self.record.read_text()), original)
        # The installed binary must be the selected release before the live server is replaced.
        self.invoke('restart', FLARE_BIN='', ok=False, errors=('requires a Flare 0.7.11 binary',))
        self.assertEqual(json.loads(self.record.read_text()), original)
        self.invoke('restart', **newest)
        updated = json.loads(self.record.read_text())
        self.assertNotEqual(updated['pid'], original['pid'])
        self.assertEqual(updated['command'][2], original['command'][2])
        self.assertTrue(updated['command'][0].endswith('/work/spark-0.7.5/flare-0.7.11-vision/flare'))
        self.assertNotIn('--mtp-adaptive-verification-alpha', updated['command'])
        self.assertEqual(updated['command'][updated['command'].index('--scheduler-policy') + 1], 'balanced')
        reused = self.invoke(**newest)
        self.assertIn('Hyperflare ready', reused)
        self.assertIn('Hyperflare 0.7.11: runtime (FLARE_CORE supplies the core) (FLARE_VERSION unset)\n', reused)
        self.invoke('restart', **older)
        self.assertEqual(json.loads(self.record.read_text())['command'], original['command'])

    def test_custom_runtime_dry_run_uses_selected_version_without_probing(self):
        path = self.root / 'unavailable-flare'
        run = shlex.split(self.invoke('--dry-run', FLARE_VERSION='0.7.7', FLARE_BIN=str(path),
                                     FLARE_PROFILE='dflash2').splitlines()[-1])
        self.assertEqual(run[0], str(path))
        self.assertNotIn('--mtp-max-verification-token-budget', run)
        self.assertNotIn('--mtp-adaptive-verification-alpha', run)
        self.invoke('--dry-run', FLARE_VERSION='0.7.7', DFLASH_ALPHA='1.5', ok=False, errors=('DFLASH_ALPHA',))
        self.assertFalse(self.state.exists())

    def test_native_new_runtime_omits_retired_flags_and_accepts_hidden_timing_opt_out(self):
        self.addCleanup(self.invoke, stop=True)
        settings = dict(FIXTURE_FLARE_VERSION='0.7.7', SCHEDULER_COST_CACHE='0', FLARE_PROFILE='dflash2',
                        FLARE_SCHEDULER_POLICY='interactive')
        self.invoke(**settings)
        cmd = json.loads(self.record.read_text())['command']
        self.assertEqual(cmd[cmd.index('--scheduler-policy') + 1], 'interactive')
        self.assertIn('--no-scheduler-cost-cache', cmd)
        self.assertIn('--verify-weights', cmd)
        self.assertNotIn('--no-prefix-cache', cmd)
        self.assertNotIn('--mtp-max-verification-token-budget', cmd)
        self.assertNotIn('--mtp-adaptive-verification-alpha', cmd)
        self.assertIn('Hyperflare ready', self.invoke(**settings))

    def test_unversioned_source_requires_explicit_new_cli_and_matching_flags(self):
        self.addCleanup(self.invoke, stop=True)
        settings = dict(FIXTURE_FLARE_VERSION='0.0.0', FLARE_PROFILE='dflash2')
        self.invoke(**settings, FLARE_VERSION='0.7.7', ok=False, errors=('FLARE_VERSION',))
        self.invoke(**settings, MODERN_SOURCE_BUILD='1', ok=False, errors=('DFlash2',))
        self.invoke(**settings, FLARE_VERSION='0.7.7', MODERN_SOURCE_BUILD='1', SCHEDULER_COST_CACHE='0')
        cmd = json.loads(self.record.read_text())['command']
        self.assertNotIn('--mtp-max-verification-token-budget', cmd)
        self.assertNotIn('--mtp-adaptive-verification-alpha', cmd)
        self.assertIn('--verify-weights', cmd)

    def test_custom_runtime_can_accept_timing_opt_out_without_listing_it_in_help(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke(FIXTURE_FLARE_VERSION='0.7.5-custom', HIDDEN_COST_SUPPORT='1', SCHEDULER_COST_CACHE='0')
        cmd = json.loads(self.record.read_text())['command']
        self.assertIn('--no-scheduler-cost-cache', cmd)
        self.assertIn('--mtp-max-verification-token-budget', cmd)
        self.assertIn('--mtp-adaptive-verification-alpha', cmd)

    def test_unsupported_explicit_tuning_cannot_replace_an_active_service(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_bytes()
        for settings, setting in [
            ({'FIXTURE_FLARE_VERSION': '0.7.7', 'DFLASH_ALPHA': '1.5'}, 'DFLASH_ALPHA'),
            ({'NO_SCHEDULER_SUPPORT': '1', 'SCHEDULER_COST_CACHE': '0'}, 'SCHEDULER_COST_CACHE'),
            ({'FIXTURE_FLARE_VERSION': '0.7.7', 'NO_SCHEDULER_SUPPORT': '1',
              'SCHEDULER_COST_CACHE': '0'}, 'SCHEDULER_COST_CACHE'),
            ({'NO_SCHEDULER_SUPPORT': '1', 'FLARE_SCHEDULER_POLICY': 'balanced'}, 'FLARE_SCHEDULER_POLICY'),
        ]:
            with self.subTest(setting=setting):
                self.invoke('restart', ok=False, errors=(setting,), **settings)
                self.assertEqual(self.record.read_bytes(), original)
        self.assertIn('Hyperflare ready', self.invoke())

    def test_only_explicit_scheduler_policy_overrides_runtime_configuration(self):
        run = shlex.split(self.invoke('--dry-run').splitlines()[-1])
        self.assertNotIn('--scheduler-policy', run)
        for policy in ('balanced', 'interactive', 'throughput'):
            with self.subTest(policy=policy):
                run = shlex.split(self.invoke('--dry-run', FLARE_SCHEDULER_POLICY=policy).splitlines()[-1])
                self.assertEqual(run[run.index('--scheduler-policy') + 1], policy)
        self.invoke('--dry-run', FLARE_SCHEDULER_POLICY='fastest', ok=False, errors=('FLARE_SCHEDULER_POLICY',))
        self.assertFalse(self.state.exists())

    def test_incompatible_runtime_blocks_cold_batch_export(self):
        activity = self.configure_prepare()
        self.invoke(ok=False, FLARE_CORE='', FLARE_PROFILE='dflash2-mxfp8',
                    PARALLEL='8', PREFIX_COALESCE_MS='5000', errors=('PREFIX_COALESCE_MS',))
        self.assertFalse(activity.exists())
        self.assertFalse(self.record.exists())

    def test_checkpoint_and_encoder_options_require_capable_local_runtimes_before_restart(self):
        self.addCleanup(self.invoke, stop=True)
        settings = dict(FIXTURE_FLARE_VERSION='0.7.9', FLARE_PRESET='agent', PARALLEL='8', CAPACITY='8')
        self.invoke(**settings)
        original = self.record.read_text()
        for name, value in [('SHARED_PREFIX_CHECKPOINTS', '1'), ('VISION_EMBEDDING_CACHE_ENTRIES', '4'),
                            ('FLARE_QWEN4_DRAFT_TRACE', 'train-01')]:
            self.invoke('restart', **settings, **{name: value}, ok=False, errors=(name,))
            self.assertEqual(self.record.read_text(), original)
            self.invoke('--dry-run', **settings, FLARE_BIN='', **{name: value}, ok=False, errors=('FLARE_BIN',))
        self.invoke('restart', **settings, SHARED_PREFIX_CHECKPOINTS='1', SHARED_CUTS='1')
        self.assertIn('--shared-prefix-checkpoints', json.loads(self.record.read_text())['command'])
        active = self.record.read_text()
        self.invoke('restart', FLARE_QWEN4_GDN_REPLAY='1', ok=False, errors=('preparation metadata',))
        self.assertEqual(self.record.read_text(), active)
        self.invoke('--dry-run', SHARED_PREFIX_CHECKPOINTS='on', ok=False, errors=('SHARED_PREFIX_CHECKPOINTS',))

    def test_prefix_wait_requires_capable_runtime_before_replacing_a_live_process(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_text()
        settings = dict(CAPACITY='8', PARALLEL='4', PREFIX_COALESCE_MS='5000')
        self.invoke('restart', ok=False, errors=('PREFIX_COALESCE_MS',), **settings)
        self.assertEqual(self.record.read_text(), original)
        self.invoke()
        self.invoke('restart', **settings, COALESCE_SUPPORT='1')
        command = json.loads(self.record.read_text())['command']
        self.assertEqual(command[command.index('--scheduler-prefix-coalesce-max-wait-ms') + 1], '5000')

    def test_prefix_wait_rejects_unsupported_configuration_before_setup(self):
        (self.root / '.env').write_text('PARALLEL=4\nPREFIX_COALESCE_MS=5000\n')
        self.invoke('--dry-run', ok=False, errors=('FLARE_BIN',), FLARE_BIN='')
        self.invoke('--dry-run', '--parallel', '1', ok=False, errors=('PARALLEL',))
        for invalid in ('-1', '15001', '2.5', 'nan'):
            self.invoke('--dry-run', ok=False, errors=('PREFIX_COALESCE_MS',), PREFIX_COALESCE_MS=invalid)
        self.assertNotIn('--scheduler-prefix-coalesce', self.invoke('--dry-run', PREFIX_COALESCE_MS='0'))
        self.assertFalse(self.state.exists())

    def test_live_server_blocks_missing_profile_export_and_standalone_prepare(self):
        activity = self.configure_prepare()
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_text()
        alternate = dict(FLARE_CORE='', FLARE_PROFILE='dflash2')
        self.invoke(ok=False, errors=('prepare',), **alternate)
        self.invoke('restart', ok=False, errors=('prepare',), **alternate)
        self.invoke(prepare=True, ok=False, errors=('managed',), **alternate)
        self.assertFalse(activity.exists())
        self.assertEqual(self.record.read_text(), original)
        self.invoke()

    def test_standalone_prepare_cannot_export_during_startup(self):
        activity = self.configure_prepare()
        inspecting = self.root / 'inspecting'
        self.addCleanup(self.invoke, stop=True)
        with subprocess.Popen([self.root / 'start.sh'], env=self.env | {
            'INSPECT_STARTED': str(inspecting), 'INSPECT_DELAY': '2',
        }, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as startup:
            self.wait_for_inspection(inspecting, startup)
            self.invoke(prepare=True, ok=False, errors=('already running',))
            out, err = startup.communicate(timeout=6)
            self.assertEqual(startup.returncode, 0, out + err)
        self.assertFalse(activity.exists())

    def test_restart_inspection_timeout_preserves_original_service(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_text()
        self.invoke('restart', ok=False, errors=('inspect', 'timed out'),
                    INSPECT_DELAY='2', INSPECT_TIMEOUT='1', WAIT_TIMEOUT='4')
        self.assertEqual(self.record.read_text(), original)
        self.invoke()

    def test_restart_rechecks_occupancy_before_stopping_original_service(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_text()
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        inspecting = self.root / 'inspecting'
        with subprocess.Popen([self.root / 'start.sh', 'restart'], env=self.env | {
            'PORT': str(port), 'INSPECT_STARTED': str(inspecting), 'INSPECT_DELAY': '2',
        }, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as startup:
            self.wait_for_inspection(inspecting, startup)
            with socket.socket() as listener:
                listener.bind(('127.0.0.1', port))
                listener.listen()
                out, err = startup.communicate(timeout=6)
                self.assertNotEqual(startup.returncode, 0, out + err)
        self.assertEqual(self.record.read_text(), original)
        self.invoke()

    def test_wildcard_restart_refuses_a_foreign_listener_on_the_same_port(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_text()
        key = self.root / 'key'
        key.write_text('test-only-secret\n')
        key.chmod(0o600)
        with socket.socket() as listener:
            listener.bind(('127.0.0.2', int(self.env['PORT'])))
            listener.listen()
            self.invoke('restart', ok=False, HOST='0.0.0.0', FLARE_API_KEY_FILE=str(key))
        self.assertEqual(self.record.read_text(), original)
        self.invoke()

    def test_stop_uses_only_its_essential_configuration(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_text()
        for invalid_state in ('relative', ''):
            self.invoke(stop=True, ok=False, errors=('STATE_DIR',), STATE_DIR=invalid_state)
        self.invoke(stop=True, ok=False, errors=('STOP_TIMEOUT',), STOP_TIMEOUT='0')
        self.invoke(stop=True, ok=False, errors=('DRY_RUN',), DRY_RUN='maybe')
        self.assertEqual(self.record.read_text(), original)
        (self.root / '.env').write_text('FLARE_PROFILE=unknown\nOLD_LAUNCH_SETTING=value\nSTOP_TIMEOUT=2\n')
        self.invoke(stop=True, HF_CACHE='relative', PARALLEL='0', MODEL_ID='obsolete',
                    HOST='invalid', PORT='invalid', PREPARE='invalid', WAIT_TIMEOUT='invalid')
        self.assertFalse(self.record.exists())

    def test_invalid_records_fail_without_signalling_the_original_server(self):
        self.addCleanup(self.invoke, stop=True)
        self.invoke()
        original = self.record.read_text()
        data = json.loads(original)
        try:
            for bad in ([], {k: v for k, v in data.items() if k != 'pid'},
                        *(data | {'pid': pid} for pid in (True, str(data['pid']), 1.5, -1, 2**40)),
                        data | {'nonce': []}, data | {'nonce': 'not-a-launch-id'},
                        data | {'command': 'flare run'}, data | {'command': [1]},
                        data | {'port': False}):
                with self.subTest(record=bad):
                    content = json.dumps(bad)
                    self.record.write_text(content)
                    self.invoke(stop=True, ok=False, errors=('invalid', 'service.json'))
                    self.assertEqual(self.record.read_text(), content)
        finally:
            self.record.write_text(original)
        self.invoke()

    def test_reuse_waits_for_a_delayed_listener(self):
        self.state.mkdir(mode=0o700)
        run = shlex.split(self.invoke('--dry-run').splitlines()[-1])
        nonce = '1' * 48
        env = self.env | {'QWEN4_LAUNCH_ID': nonce, 'START_DELAY': '0.7'}
        with subprocess.Popen(run, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
            try:
                self.record.write_text(json.dumps(dict(pid=server.pid, nonce=nonce, command=run,
                                                       port=int(self.env['PORT']))))
                self.assertIn('Hyperflare ready', self.invoke())
                self.assertEqual(json.loads(self.record.read_text())['pid'], server.pid)
            finally:
                if server.poll() is None:
                    server.terminate()
                server.wait(timeout=3)

    def test_new_process_exit_before_listening_reports_status_and_clears_state(self):
        self.invoke(ok=False, errors=('exited with status 17',), EXIT_BEFORE_LISTEN='1')
        self.assertFalse(self.record.exists())

    def test_reuse_detects_process_exit_during_an_inflight_probe(self):
        trigger = self.root / 'exit-during-probe'
        self.addCleanup(self.invoke, stop=True)
        self.invoke(EXIT_DURING_PROBE=str(trigger))
        trigger.touch()
        started = time.monotonic()
        self.invoke(ok=False, errors=('exited',), WAIT_TIMEOUT='8')
        self.assertLess(time.monotonic() - started, 4)
        self.assertFalse(self.record.exists())

    def test_reuse_exit_does_not_remove_a_different_record(self):
        trigger = self.root / 'exit-during-probe'
        replacement = '{"separate": "record"}'
        self.addCleanup(self.invoke, stop=True)
        self.invoke(EXIT_DURING_PROBE=str(trigger), REPLACE_DURING_PROBE=replacement)
        self.addCleanup(self.record.write_text, self.record.read_text())
        trigger.touch()
        self.invoke(ok=False, errors=('exited',))
        self.assertEqual(self.record.read_text(), replacement)

    def test_startup_failure_with_slow_drain_keeps_error_and_recovery_record(self):
        release = self.root / 'release-drain'
        self.addCleanup(self.invoke, stop=True)
        self.addCleanup(release.touch)
        self.invoke(ok=False, errors=('readiness timeout', 'still draining'), SERVED_NAME='asleep',
                    WAIT_TIMEOUT='1', STOP_TIMEOUT='1', DRAIN_RELEASE=str(release))
        pid = json.loads(self.record.read_text())['pid']
        with socket.create_connection(('127.0.0.1', int(self.env['PORT'])), timeout=1):
            os.kill(pid, 0)
        release.touch()
        self.invoke(stop=True)
        self.assertFalse(self.record.exists())

    def test_cached_core_and_foreign_pid_protection(self):
        self.state.mkdir(mode=0o700)
        (self.state / 'core.path').write_text(str(self.core) + '\n')
        self.env.update(FLARE_CORE='', FLARE_PROFILE='mtp')
        self.addCleanup(self.invoke, stop=True)
        self.invoke(PREPARE='0')
        record = self.state / 'service.json'
        original = record.read_text()
        data = json.loads(original)
        # A descendant may inherit the nonce without being the serving command.
        other = subprocess.Popen(['sleep', '15'], env=self.env | {'QWEN4_LAUNCH_ID': data['nonce']})
        try:
            foreign = json.dumps(dict(data, pid=other.pid))
            record.write_text(foreign)
            self.invoke(stop=True, ok=False, errors=('no signal sent',))
            self.assertIsNone(other.poll())
            self.assertEqual(record.read_text(), foreign)
        finally:
            record.write_text(original)
            other.terminate()
            other.wait()

    def test_timeout_does_not_leave_a_listener(self):
        self.invoke(SERVED_NAME='asleep', WAIT_TIMEOUT='1', ok=False)
        self.assertFalse((self.state / 'service.json').exists())
        with socket.socket() as sock:
            self.assertNotEqual(sock.connect_ex(('127.0.0.1', int(self.env['PORT']))), 0)

    def test_foreground_can_be_stopped_from_another_terminal(self):
        with subprocess.Popen([self.root / 'start.sh', '--foreground'], env=self.env,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as process:
            try:
                self.assertTrue(select.select([process.stdout], [], [], 6)[0])
                self.assertIn('Hyperflare ready', process.stdout.readline())
            finally:
                self.invoke(stop=True)
                process.wait(timeout=5)

    def test_occupied_port_blocks_cold_preparation_before_export(self):
        activity = self.configure_prepare()
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', int(self.env['PORT'])))
            listener.listen()
            self.invoke(ok=False, FLARE_CORE='')
        self.assertFalse(activity.exists())
        self.assertFalse(self.record.exists())
