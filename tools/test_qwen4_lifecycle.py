"""Exercise the native launcher against a short-lived local HTTP process, without a GPU."""
import json
import os
import select
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

# Only the external executable is substituted. Use a real listener, PID and signals.
SERVER = '''#!/usr/bin/env python3
import http.server, json, os, sys
from pathlib import Path

a = sys.argv[1:]
if a[0] == 'inspect':
    print(json.dumps({'model': {'max_active': 1}}))
    sys.exit(1 if 'invalid' in Path(a[1]).name else 0)
assert a[0] == 'run'
assert 'HF_TOKEN' not in os.environ
arg = lambda flag: a[a.index(flag) + 1]
model = arg('--served-model-name')
key = Path(arg('--api-key-file')).read_text().strip() if '--api-key-file' in a else ''
class Handler(http.server.BaseHTTPRequestHandler):
    def send(self, data, status=200):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        if self.path == '/health':
            self.send({'status': 'sleeping' if model == 'asleep' else 'ok'})
        elif key and self.headers.get('Authorization') != 'Bearer ' + key:
            self.send({'error': {'message': 'Unauthorized'}}, 401)
        elif self.path == '/v1/models':
            self.send({'data': [{'id':model}]})
        else:
            self.send({}, 404)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if key and self.headers.get('Authorization') != 'Bearer ' + key:
            return self.send({}, 401)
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
                       'scripts/qwen4_view.py', 'tools/qwen4_service.py', 'tools/hyperflare_ready.py', 'tools/client.py'):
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
                        FLARE_BIN=str(binary), WAIT_TIMEOUT='4', STOP_TIMEOUT='2')

    def invoke(self, *args, stop=False, ok=True, **env):
        result = subprocess.run([self.root / ('stop.sh' if stop else 'start.sh'), *args],
                                env=self.env | env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return result.stdout

    def test_dry_run_is_inert_and_preserves_paths_and_overrides(self):
        out = self.invoke('--parallel', '2', DRY_RUN='1', PARALLEL='1', HF_TOKEN='private-test-value')
        self.assertNotIn('private-test-value', out)
        cmd = shlex.split(out.splitlines()[-1])
        self.assertEqual(cmd[:3], [self.env['FLARE_BIN'], 'run', str(self.core)])
        self.assertEqual(cmd[cmd.index('--max-concurrency') + 1], '2')
        self.assertIn('--verify-weights', cmd)
        self.assertNotIn('--dangerously-approve-key', cmd)
        self.assertFalse(self.state.exists())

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

    def test_cold_cli_dry_run_does_not_attempt_export(self):
        out = self.invoke('--dry-run', FLARE_CORE='', IGNITION_BIN='/missing/ignition')
        self.assertIn('core.path', out)
        self.assertFalse(self.state.exists())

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

    def test_cached_core_and_foreign_pid_protection(self):
        self.state.mkdir(mode=0o700)
        (self.state / 'core.path').write_text(str(self.core) + '\n')
        self.env['FLARE_CORE'] = ''
        self.addCleanup(self.invoke, stop=True)
        self.invoke(PREPARE='0')
        record = self.state / 'service.json'
        original = record.read_text()
        other = subprocess.Popen(['sleep', '15'])
        try:
            record.write_text(json.dumps(dict(json.loads(original), pid=other.pid)))
            self.invoke(stop=True)
            self.assertIsNone(other.poll())
            self.assertFalse(record.exists())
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

    def test_occupied_port_cannot_answer_for_new_process(self):
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', int(self.env['PORT'])))
            listener.listen()
            self.invoke(ok=False)
        self.assertFalse((self.state / 'service.json').exists())
