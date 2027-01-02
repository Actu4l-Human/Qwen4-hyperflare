#!/usr/bin/env python3
"""Exercise native preparation offline with the real pinned-view verifier."""
import fcntl
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import tomllib
import test_qwen4_view

ROOT = Path(__file__).resolve().parents[2]
PINNED = next(p['version'] for p in tomllib.loads((ROOT / 'requirements/uv.lock').read_text())['package']
              if p['name'] == 'transformers')
MODEL = "nokeepai/Qwen4-35B-A3B-Unbound-NVFP4"
REV = "2925ce097da1f7840a408eb57cc64f5460ef07f2"
DSPINE2 = "tencent/Qwen4-35B-A3B-DSpine2-b8"
DSPINE2_REV = "8b1d19b17fe6ca9231eee11a6302c3782d5c97b7"


class PrepareTest(unittest.TestCase):
    def setUp(self):
        fixture = test_qwen4_view.CheckpointView()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.checkout = root / "recipe checkout"
        scripts = self.checkout / "scripts"
        scripts.mkdir(parents=True)
        shutil.copytree(ROOT / 'model', self.checkout / 'model', ignore=shutil.ignore_patterns('tests', 'patches', 'tools'))
        (self.checkout / 'tools').mkdir()
        shutil.copy2(ROOT / 'tools/stack.py', self.checkout / 'tools')
        (self.checkout / 'requirements').mkdir()
        shutil.copy2(ROOT / 'requirements/uv.lock', self.checkout / 'requirements')
        shutil.copy2(ROOT / "scripts/prepare.sh", scripts / "prepare.sh")
        shutil.copy2(fixture.script, self.checkout / "model/scripts/qwen4_view.py")
        shutil.copy2(ROOT / "scripts/config.sh", scripts / "config.sh")
        self.cache = root / "HF cache"
        self.state = root / "private state"
        self.snapshot = self.cache / "hub" / "models--nokeepai--Qwen4-35B-A3B-Unbound-NVFP4" / "snapshots" / REV
        self.entry = root / "core cache" / "leased entry"
        self.core = self.entry / "model.safetensors"
        self.marker = self.state / "core-0.8.1-r2.path"
        self.activity = root / "activity"
        self.bin = root / "bin"
        self.bin.mkdir()
        self.ignition = self.bin / "test ignition"
        self.env = {
            "PATH": f"{self.bin}:{os.defpath}", "STATE_DIR": str(self.state), "HF_CACHE": str(self.cache),
            "IGNITION_BIN": str(self.ignition), "ENTRY": str(self.entry), "ACTIVITY": str(self.activity),
            "SOURCE": str(fixture.snapshot), "SNAPSHOT": str(self.snapshot),
            "FLARE_PROFILE": "mtp",  # The fixture exporter below accepts only an MTP core.
        }
        shutil.copytree(fixture.snapshot, self.snapshot)
        self.command("hf", f'''
set -eu
printf 'download\\n' >> "$ACTIVITY"
[ "$1" = download ] && [ "$2" = '{MODEL}' ] || exit 70
shift 2
[ "$1" = --revision ] && [ "$2" = '{REV}' ] || exit 71
shift 2
[ "$1" = --cache-dir ] && [ "$2" = "$HF_CACHE/hub" ] || exit 72
shift 2
for name in "$@"; do
    [ -f "$SOURCE/$name" ] || exit 73
    if [ ! -e "$SNAPSHOT/$name" ]; then
        mkdir -p "$(dirname "$SNAPSHOT/$name")"
        cp "$SOURCE/$name" "$SNAPSHOT/$name"
    fi
done
''')
        self.command('python', f'echo {PINNED}')
        self.command(self.ignition.name, f'''
set -eu
printf 'export\\n' >> "$ACTIVITY"
[ "$#" = 9 ] && [ "$1" = export ] || exit 80
view=$2
[ "$3 $4 $5 $6 $7 $8 $9" = "--gpus 0 --max-concurrency ${{PARALLEL:-1}} --mtp-expert-quantization nvfp4 --no-gpu-kv-codec" ] || exit 81
case "$view" in /*) ;; *) exit 82 ;; esac
cmp "$view/tokenizer_config.json" "$SOURCE/tokenizer-compat/tokenizer_config.json"
cmp "$view/chat_template.jinja" "$SOURCE/tokenizer-compat/chat_template.jinja"
cmp "$view/preprocessor_config.json" "$SOURCE/preprocessor_config.json"
cmp "$view/{fixture.shard.name}" "$SOURCE/{fixture.shard.name}"
[ ! -e "$view/tokenization_qwen4.py" ] || exit 83
case "${{EXPORT_RESULT:-success}}" in
    missing) ;;
    *) mkdir -p "$ENTRY"; printf 'core data' > "$ENTRY/model.safetensors" ;;
esac
case "${{EXPORT_RESULT:-success}}" in
    malformed) printf 'Exported core: %s\\n' "$ENTRY"; exit 0 ;;
    duplicate) printf 'Exported cache entry: %s\\n' "$ENTRY" ;;
esac
printf 'Exported cache entry: %s\\n' "$ENTRY"
printf 'Hugging Face target: nvidia/test-core\\n'
[ "${{EXPORT_RESULT:-success}}" != failed ] || exit 5
''')

    def command(self, name, body):
        path = self.bin / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)

    def prepare(self, *args, **env):
        return subprocess.run([self.checkout / "scripts/prepare.sh", *args], cwd=self.checkout.parent,
                              env={**self.env, **env}, capture_output=True, text=True, timeout=5)

    def test_rejects_vulnerable_or_unverifiable_transformers_before_asset_access(self):
        shutil.rmtree(self.snapshot)
        for command, reason in [('echo 5.23.0', 'found 5.23.0'), ('exit 1', 'cannot verify Transformers')]:
            with self.subTest(command=command):
                self.command('python', command)
                result = self.prepare()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
                self.assertFalse(self.activity.exists())
                self.assertFalse(self.marker.exists())

    def test_export_records_the_announced_primary_not_an_older_cache_entry(self):
        old = self.entry.with_name("older entry") / "model.safetensors"
        old.parent.mkdir(parents=True)
        old.write_text("unrelated core")
        self.state.mkdir(mode=0o700)
        self.marker.write_text(f"{old}\n")
        (self.snapshot / "tokenization_qwen4.py").write_text("raise AssertionError('never execute remote code')\n")
        with self.marker.open() as previous_marker:
            result = self.prepare(PARALLEL="3")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(previous_marker.read(), f"{old}\n")
        self.assertEqual(self.marker.read_text(), f"{self.core}\n")
        self.assertEqual(self.activity.read_text(), "export\n")
        self.assertEqual(old.read_text(), "unrelated core")

    def test_downloads_missing_assets_and_verifies_before_export(self):
        shutil.rmtree(self.snapshot)
        result = self.prepare()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.activity.read_text(), "download\nexport\n")
        self.assertEqual(self.marker.read_text(), f"{self.core}\n")

    def test_exporter_sibling_hf_works_without_activating_its_environment(self):
        shutil.rmtree(self.snapshot)
        result = self.prepare(PATH=os.defpath)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.activity.read_text(), "download\nexport\n")

    def test_offline_missing_checkpoint_never_invokes_downloader(self):
        shutil.rmtree(self.snapshot)
        result = self.prepare(HF_HUB_OFFLINE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("HF_HUB_OFFLINE", result.stderr)
        self.assertFalse(self.activity.exists())
        self.assertFalse(self.marker.exists())

    def test_tampered_present_asset_prevents_download_even_if_another_is_missing(self):
        processor = self.snapshot / "preprocessor_config.json"
        original = processor.read_bytes()
        damaged = original[:-1] + b"!"
        processor.write_bytes(damaged)
        (self.snapshot / self.fixture.shard.name).unlink()
        result = self.prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("content is not the pinned asset", result.stderr)
        self.assertEqual(processor.read_bytes(), damaged)
        self.assertFalse(self.activity.exists())
        self.assertFalse(self.marker.exists())

    def test_incomplete_download_cannot_reach_export(self):
        (self.snapshot / self.fixture.shard.name).unlink()
        self.command("hf", "printf 'download\\n' >> \"$ACTIVITY\"")
        result = self.prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(self.fixture.shard.name, result.stderr)
        self.assertEqual(self.activity.read_text(), "download\n")
        self.assertFalse(self.marker.exists())

    def test_failure_or_unusable_export_output_preserves_last_core(self):
        self.state.mkdir(mode=0o700)
        self.marker.write_text("/old/model.safetensors\n")
        for mode in ("missing", "failed", "malformed", "duplicate"):
            with self.subTest(mode=mode):
                self.core.unlink(missing_ok=True)
                result = self.prepare(EXPORT_RESULT=mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.marker.read_text(), "/old/model.safetensors\n")
                self.assertEqual(sorted(path.name for path in self.state.iterdir()),
                                 ["core-0.8.1-r2.path", "prepare.lock", "qwen4-view"])

    def test_existing_modified_view_fails_without_downloading_or_replacing_it(self):
        result = self.prepare()
        self.assertEqual(result.returncode, 0, result.stderr)
        view = (self.cache / "hyperflare-qwen4" / f"{MODEL.replace('/', '-')}-{REV}")
        unexpected = view / "unexpected.py"
        unexpected.write_text("unverified view contents\n")
        result = self.prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("existing checkpoint view does not match", result.stderr)
        self.assertEqual(self.activity.read_text(), "export\n")
        self.assertEqual(unexpected.read_text(), "unverified view contents\n")
        self.assertEqual(self.marker.read_text(), f"{self.core}\n")

    def test_lock_contention_stops_before_export(self):
        self.state.mkdir(mode=0o700)
        with (self.state / "prepare.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = self.prepare()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already running", result.stderr)
        self.assertFalse(self.activity.exists())
        self.assertFalse(self.marker.exists())

    def test_dry_run_needs_neither_cache_nor_tools_and_writes_no_state(self):
        shutil.rmtree(self.cache)
        result = self.prepare(DRY_RUN="1", IGNITION_BIN="not-installed", PARALLEL="3")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"{MODEL}@{REV}", result.stdout)
        self.assertIn("--gpus 0 --max-concurrency 3 --mtp-expert-quantization nvfp4", result.stdout)
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.state.exists())
        self.assertFalse(self.activity.exists())

    def test_dflash_export_is_draft_only_and_separate_from_mtp(self):
        result = self.prepare(DRY_RUN='1', FLARE_PROFILE='dflash2')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--speculative-method dflash2 --mtp-draft-tokens 7', result.stdout)
        self.assertIn('--online-mxfp8-scope draft', result.stdout)
        self.assertIn('--draft-head-quantization nvfp4', result.stdout)
        self.assertNotIn('--mtp-expert-quantization', result.stdout)
        self.assertIn('core-dflash2-0.8.1-r2.path', result.stdout)
        self.assertNotIn('--image-concurrency', result.stdout)
        for lanes in ('2', '4', '8'):
            with self.subTest(lanes=lanes):
                dry = self.prepare(FLARE_PROFILE='dflash2', PARALLEL=lanes, DRY_RUN='1')
                self.assertEqual(dry.returncode, 0, dry.stderr)
                self.assertIn('--max-concurrency ' + lanes, dry.stdout)
                self.assertIn('--image-concurrency 1', dry.stdout)
                self.assertIn('--online-mxfp8-scope draft', dry.stdout)
                self.assertIn('core-dflash2-0.8.1-r2-batch.path', dry.stdout)
        self.assertNotEqual(self.prepare(FLARE_PROFILE='dflash2', PARALLEL='9').returncode, 0)
        self.assertFalse(self.activity.exists())

    def test_concurrent_default_exports_two_image_slots_and_a_matching_packed_core(self):
        del self.env['FLARE_PROFILE']
        default = self.prepare(DRY_RUN='1', IGNITION_BIN='')
        self.assertEqual(default.returncode, 0, default.stderr)
        for arg in ('/exporter-0.8.1-dspine2-r2/venv/bin/ignition', '--max-concurrency 8', '--image-concurrency 2',
                    '--packed-prefill', '--speculative-method dspine2', '--online-mxfp8-scope all', '--no-gpu-kv-codec',
                    f'Would verify {DSPINE2}@{DSPINE2_REV}', '--draft-checkpoint', '--no-mtp-adaptive-verification',
                    '--vision-attachment-cache-entries 8', 'core-dflash2-mxfp8-dspine2-multi-vision8-0.8.1-r2-batch-packed-images2.path'):
            self.assertIn(arg, default.stdout)
        self.assertNotIn('--dflash2-drafter', default.stdout)
        bf12 = self.prepare(DRY_RUN='1', IGNITION_BIN='', TARGET_HEAD_QUANTIZATION='bf12')
        self.assertEqual(bf12.returncode, 0, bf12.stderr)
        for arg in ('/exporter-0.8.1-bf12-r2/venv/bin/ignition', '--target-head-quantization bf12',
                    '--no-gpu-kv-codec', 'bf12-batch-packed-images2.path'):
            self.assertIn(arg, bf12.stdout)
        self.assertNotIn('--language-model-only', default.stdout)
        network = self.prepare(DRY_RUN='1', IGNITION_BIN='', HOST='0.0.0.0')
        self.assertEqual((network.returncode, network.stdout), (0, default.stdout), network.stderr)
        for settings in (dict(VISION_EMBEDDING_CACHE_ENTRIES='0'), dict(VISION_MULTI_IMAGE='0')):
            with self.subTest(settings=settings):
                uncached = self.prepare(DRY_RUN='1', IGNITION_BIN='', **settings)
                self.assertEqual(uncached.returncode, 0, uncached.stderr)
                self.assertIn('/exporter-0.8.1-dspine2-r2/venv/bin/ignition', uncached.stdout)
                self.assertIn('core-dflash2-mxfp8-dspine2-0.8.1-r2-batch-packed-images2.path', uncached.stdout)
                self.assertIn('--no-gpu-kv-codec', uncached.stdout)
                self.assertNotIn('--vision-attachment-cache-entries', uncached.stdout)
        (self.checkout / '.env').write_text('FLARE_VISION_PACK_PAIRS=1\n')
        single = self.prepare(DRY_RUN='1', IGNITION_BIN='', PARALLEL='1')
        self.assertEqual(single.returncode, 0, single.stderr)
        for arg in ('/exporter-0.8.1-dspine2-r2/venv/bin/ignition', '--max-concurrency 1', '--no-gpu-kv-codec',
                    'core-dflash2-mxfp8-dspine2-0.8.1-r2.path'):
            self.assertIn(arg, single.stdout)
        for arg in ('--vision-attachment-cache-entries', '--packed-prefill', '--image-concurrency'):
            self.assertNotIn(arg, single.stdout)
        custom = self.prepare(DRY_RUN='1', VISION_MULTI_IMAGE='1', VISION_EMBEDDING_CACHE_ENTRIES='8')
        self.assertNotEqual(custom.returncode, 0, custom.stdout)
        self.assertIn('unset IGNITION_BIN', custom.stderr)
        self.assertFalse(self.state.exists())

    def test_newest_release_drafters_get_their_own_exporter_and_core_or_are_refused(self):
        del self.env['FLARE_PROFILE']
        options = dict(DRY_RUN='1', IGNITION_BIN='')
        for draft in ('prexon', 'prexon-v10', 'kyoko', 'psionic'):
            with self.subTest(draft=draft):
                result = self.prepare(**options, DFLASH_DRAFTER=draft)
                self.assertEqual(result.returncode, 0, result.stderr)
                for arg in ('/exporter-0.8.1-multi-vision-drafters-r2/venv/bin/ignition', f'--dflash2-drafter {draft}',
                            '--packed-prefill', '--no-gpu-kv-codec', '--vision-attachment-cache-entries 8',
                            f'core-dflash2-mxfp8-{draft}-multi-vision8-0.8.1-r2-batch-packed-images2.path'):
                    self.assertIn(arg, result.stdout)
                explicit = self.prepare(**options, DFLASH_DRAFTER=draft, VISION_MULTI_IMAGE='1',
                                        VISION_EMBEDDING_CACHE_ENTRIES='16')
                self.assertEqual(explicit.returncode, 0, explicit.stderr)
                self.assertIn('/exporter-0.8.1-multi-vision-drafters-r2/venv/bin/ignition', explicit.stdout)
                self.assertIn(f'core-dflash2-mxfp8-{draft}-multi-vision16-0.8.1-r2-batch-packed-images2.path', explicit.stdout)
                network = self.prepare(**options, DFLASH_DRAFTER=draft, HOST='0.0.0.0')
                self.assertEqual((network.returncode, network.stdout), (0, result.stdout), network.stderr)
                # The same exporter builds the uncached and single-lane cores of this release.
                for settings, record in ((dict(PARALLEL='1'), f'core-dflash2-mxfp8-{draft}-0.8.1-r2.path'),
                                         (dict(VISION_EMBEDDING_CACHE_ENTRIES='0'),
                                          f'core-dflash2-mxfp8-{draft}-0.8.1-r2-batch-packed-images2.path')):
                    with self.subTest(settings=settings):
                        uncached = self.prepare(**options, DFLASH_DRAFTER=draft, **settings)
                        self.assertEqual(uncached.returncode, 0, uncached.stderr)
                        self.assertIn('/exporter-0.8.1-multi-vision-drafters-r2/venv/bin/ignition', uncached.stdout)
                        self.assertIn(f'--dflash2-drafter {draft}', uncached.stdout)
                        self.assertIn(record, uncached.stdout)
                        self.assertNotIn('--vision-attachment-cache-entries', uncached.stdout)
                for settings in (dict(FLARE_PROFILE='dflash2-head'), dict(TARGET_HEAD_QUANTIZATION='bf12')):
                    with self.subTest(settings=settings):
                        refused = self.prepare(**options, DFLASH_DRAFTER=draft, **settings)
                        self.assertNotEqual(refused.returncode, 0, refused.stdout)
                        self.assertRegex(refused.stderr, 'DFLASH_DRAFTER|Dari')
                        self.assertNotIn('Would run', refused.stdout)
        self.assertFalse(self.state.exists())

    def test_dspine2_previews_its_pinned_export_and_never_shares_a_dari_marker(self):
        opts = dict(DRY_RUN='1', FLARE_PROFILE='dflash2-mxfp8', IGNITION_BIN='')
        for geometry, suffix in (
            (dict(PARALLEL='1'), '-0.8.1-r2.path'),
            (dict(PARALLEL='2', PACKED_PREFILL='0', DFLASH_IMAGE_SLOTS='1', VISION_MULTI_IMAGE='0'),
             '-0.8.1-r2-batch.path'),
            (dict(PARALLEL='8', VISION_MULTI_IMAGE='1', VISION_EMBEDDING_CACHE_ENTRIES='8'),
             '-multi-vision8-0.8.1-r2-batch-packed-images2.path'),
        ):
            with self.subTest(geometry=geometry):
                draft = self.prepare(**opts, **geometry, DFLASH_DRAFTER='dspine2', HF_HUB_OFFLINE='1')
                dari = self.prepare(**opts, **geometry, DFLASH_DRAFTER='dari')
                self.assertEqual(draft.returncode, 0, draft.stderr)
                self.assertEqual(dari.returncode, 0, dari.stderr)
                for arg in ('/exporter-0.8.1-dspine2-r2/venv/bin/ignition', f'{DSPINE2}@{DSPINE2_REV}',
                            'HF_HUB_OFFLINE=1', f'/snapshots/{DSPINE2_REV}', '--speculative-method dspine2',
                            '--draft-checkpoint', '--mtp-draft-tokens 7', '--online-mxfp8 --online-mxfp8-scope all',
                            '--no-mtp-adaptive-verification', '--no-gpu-kv-codec',
                            f'core-dflash2-mxfp8-dspine2{suffix}'):
                    self.assertIn(arg, draft.stdout)
                self.assertIn('/exporter-0.8.1-multi-vision-r2/venv/bin/ignition', dari.stdout)
                self.assertIn('--dflash2-drafter dari', dari.stdout)
                self.assertIn(f'core-dflash2-mxfp8-dari{suffix}', dari.stdout)
                self.assertNotIn(f'core-dflash2-mxfp8-dari{suffix}', draft.stdout)
                self.assertNotIn('--dflash2-drafter', draft.stdout)
                self.assertNotIn('--draft-head-quantization', draft.stdout)
                self.assertNotIn('--tether-ple', draft.stdout)
                if geometry.get('VISION_MULTI_IMAGE') == '1':
                    self.assertIn('--vision-attachment-cache-entries 8', draft.stdout)
                    self.assertIn('--image-concurrency 2', draft.stdout)
                    self.assertIn('--packed-prefill', draft.stdout)
                else:
                    self.assertNotIn('--vision-attachment-cache-entries', draft.stdout)
                    self.assertNotIn('--packed-prefill', draft.stdout)
        self.assertFalse(self.state.exists())
        self.assertFalse(self.activity.exists())

    def test_dspine2_refuses_conflicting_export_settings_in_dry_run(self):
        defaults = dict(DRY_RUN='1', DFLASH_DRAFTER='dspine2', FLARE_PROFILE='dflash2-mxfp8', IGNITION_BIN='')
        for conflict, diagnostic in (
            (dict(QWEN4_TARGET='unbound-v2'), 'Unbound'),
            (dict(QWEN4_TARGET='qwen'), 'Unbound'),
            (dict(FLARE_PROFILE='mtp'), 'dflash2-mxfp8'),
            (dict(FLARE_PROFILE='tether-mxfp8'), 'dflash2-mxfp8'),
            (dict(FLARE_PROFILE='dflash2-head'), 'dflash2-mxfp8'),
            (dict(FLARE_PROFILE='dflash2'), 'dflash2-mxfp8'),
            (dict(KV_CACHE_FORMAT='nvfp4_4o6kv'), 'KV'),
            (dict(TARGET_HEAD_QUANTIZATION='bf12'), 'TARGET_HEAD_QUANTIZATION'),
            (dict(DRAFT_HEAD_QUANTIZATION='nvfp4'), 'DRAFT_HEAD_QUANTIZATION'),
            (dict(ONLINE_MXFP8_SCOPE='draft'), 'ONLINE_MXFP8'),
            (dict(MIXED_PREFILL='1'), 'MIXED_PREFILL'),
            (dict(TENSOR_PARALLEL='2'), 'TENSOR_PARALLEL'),
            (dict(MTP_DRAFT_TOKENS='6'), 'MTP_DRAFT_TOKENS'),
            (dict(FLARE_QWEN4_GDN_REPLAY='1'), 'replay'),
            (dict(QWEN4_EXPERIMENT='compact-verify'), 'compact-verify'),
            (dict(DFLASH_HYBRID='copy'), 'hybrid-draft'),
            (dict(DFLASH_HYBRID='learned', DFLASH_CUTOFF_MODEL='v1:1,1,1,1,1'), 'hybrid-draft'),
            (dict(DFLASH_DRAFT_SCALE='1.05'), 'adaptive-draft'),
            (dict(FLARE_QWEN4_DRAFT_TRACE='test-run'), 'hybrid-draft'),
            (dict(IGNITION_BIN='/custom/ignition'), 'IGNITION_BIN'),
        ):
            with self.subTest(conflict=conflict):
                result = self.prepare(**(defaults | conflict))
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(diagnostic, result.stderr)
                self.assertNotIn('Would run:', result.stdout)
        self.assertFalse(self.state.exists())

    def test_dspine2_verifies_its_two_pinned_files_before_export(self):
        opts = dict(FLARE_PROFILE='dflash2-mxfp8', IGNITION_BIN='')
        draft = (self.cache / 'hub' / f'models--{DSPINE2.replace("/", "--")}' / 'snapshots' / DSPINE2_REV)
        # Substitute the network/tool installer and GPU exporter boundaries only.
        tools = self.checkout / 'tools'
        (tools / 'toolchain.py').write_text(
            "import sys\nif sys.argv[1:] != ['exporter-0.8.1-dspine2-r2']: sys.exit('wrong exporter')\n"
        )
        managed = self.checkout / 'work/tools/exporter-0.8.1-dspine2-r2/venv/bin'
        managed.mkdir(parents=True)
        (managed / 'ignition').symlink_to(self.ignition)
        (managed / 'python').symlink_to(self.bin / 'python')
        self.command('hf', f'''
set -eu
printf 'download\\n' >> "$ACTIVITY"
[ "$#" = 8 ] && [ "$1" = download ] && [ "$2" = '{DSPINE2}' ] || exit 70
[ "$3" = --revision ] && [ "$4" = '{DSPINE2_REV}' ] || exit 71
[ "$5" = --cache-dir ] && [ "$6" = "$HF_CACHE/hub" ] || exit 72
[ "$7" = config.json ] && [ "$8" = model.safetensors ] || exit 73
mkdir -p -- '{draft}'
printf 'wrong' > '{draft}/config.json'
''')
        missing = self.prepare(**opts, HF_HUB_OFFLINE='1')
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn('HF_HUB_OFFLINE', missing.stderr)
        self.assertFalse(self.activity.exists())
        invalid = self.prepare(**opts)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn('DSpine2 config.json SHA-256 mismatch', invalid.stderr)
        self.assertEqual(self.activity.read_text(), 'download\n')
        invalid = self.prepare(**opts)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn('DSpine2 config.json SHA-256 mismatch', invalid.stderr)
        self.assertEqual(self.activity.read_text(), 'download\n')
        (draft / 'config.json').unlink()
        (draft / 'model.safetensors').write_bytes(b'wrong')
        invalid = self.prepare(**opts)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn('DSpine2 model.safetensors SHA-256 mismatch', invalid.stderr)
        self.assertEqual(self.activity.read_text(), 'download\n')
        self.assertFalse(list(self.state.glob('core-*.path')))

    def test_single_lane_and_batched_mxfp8_use_separate_markers(self):
        result = self.prepare(DRY_RUN='1', FLARE_PROFILE='dflash2-mxfp8', PARALLEL='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--online-mxfp8-scope all', result.stdout)
        self.assertIn('--draft-head-quantization nvfp4', result.stdout)
        self.assertIn('core-dflash2-mxfp8-dari-0.8.1-r2.path', result.stdout)
        self.assertNotIn('--image-concurrency', result.stdout)
        self.assertNotIn('--packed-prefill', result.stdout)
        batch = self.prepare(DRY_RUN='1', FLARE_PROFILE='dflash2-mxfp8', PARALLEL='8',
                             PACKED_PREFILL='0', DFLASH_DRAFTER='radixark', DFLASH_IMAGE_SLOTS='1')
        self.assertEqual(batch.returncode, 0, batch.stderr)
        self.assertIn('--online-mxfp8-scope all', batch.stdout)
        self.assertIn('--max-concurrency 8', batch.stdout)
        self.assertIn('core-dflash2-mxfp8-0.8.1-r2-batch.path', batch.stdout)
        self.assertNotIn('--packed-prefill', batch.stdout)
        self.assertNotIn('--dflash2-drafter', batch.stdout)
        self.assertFalse(self.activity.exists())

    def test_optional_dflash_exports_cannot_reuse_other_cores(self):
        settings = dict(FLARE_PROFILE='dflash2-head', DRY_RUN='1', IGNITION_BIN='')
        for draft in ('dari', 'agent-v1', 'quant-mind', 'blackwellboy', 'incoai'):
            with self.subTest(draft=draft):
                result = self.prepare(**settings, PARALLEL='8', DFLASH_DRAFTER=draft, DFLASH_IMAGE_SLOTS='2',
                                      PREFILL_CHUNK_SIZE='8192', B12X_DYNAMIC_DETERMINISTIC_OUTPUT='1')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('/exporter-0.8.1-multi-vision-r2/venv/bin/ignition', result.stdout)
                for option in ('--dflash2-drafter ' + draft, '--target-head-quantization mxfp8',
                               '--online-mxfp8-scope draft', '--draft-head-quantization nvfp4',
                               '--prefill-chunk-size 8192', '--image-concurrency 2'):
                    self.assertIn(option, result.stdout)
                self.assertIn(f'core-dflash2-head-{draft}-0.8.1-r2-p8192-deterministic-batch-images2.path', result.stdout)
        for key, value in (('DFLASH_DRAFTER', '../dari'), ('PREFILL_CHUNK_SIZE', '16384'),
                           ('B12X_DYNAMIC_DETERMINISTIC_OUTPUT', 'yes')):
            result = self.prepare(**settings, **{key: value})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(key, result.stderr)
        self.assertNotEqual(self.prepare(FLARE_PROFILE='mtp', DFLASH_DRAFTER='dari').returncode, 0)
        self.assertFalse(self.state.exists())

    def test_small_reference_prefill_is_an_independent_single_lane_export(self):
        args = dict(FLARE_PROFILE='dflash2', PREFILL_CHUNK_SIZE='512', DFLASH_DRAFTER='dari',
                    B12X_DYNAMIC_DETERMINISTIC_OUTPUT='1', DRY_RUN='1')
        result = self.prepare(**args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('core-dflash2-dari-0.8.1-r2-p512-deterministic.path', result.stdout)
        self.assertIn('--prefill-chunk-size 512', result.stdout)
        self.assertIn('--online-mxfp8-scope draft', result.stdout)
        self.assertNotIn('--packed-prefill', result.stdout)
        self.assertNotEqual(self.prepare(**args, PARALLEL='8').returncode, 0)
        self.assertFalse(self.state.exists())

    def test_experimental_drafters_use_the_default_exporter_but_distinct_cores(self):
        opts = dict(DRY_RUN='1', IGNITION_BIN='', FLARE_PROFILE='dflash2-mxfp8')
        for draft in ('agent-v2', 'agent-v3'):
            trial = self.prepare(**opts, DFLASH_DRAFTER=draft)
            self.assertEqual(trial.returncode, 0, trial.stderr)
            self.assertIn('/exporter-0.8.1-multi-vision-r2/venv/bin/ignition', trial.stdout)
            self.assertIn('--dflash2-drafter ' + draft, trial.stdout)
            self.assertIn(f'core-dflash2-mxfp8-{draft}-0.8.1-r2-batch-packed-images2.path', trial.stdout)
        self.assertFalse(self.state.exists())

    def test_agent_merge_rejects_a_wrong_local_source_instead_of_exporting_or_downloading(self):
        opts = dict(FLARE_PROFILE='dflash2-mxfp8', DFLASH_DRAFTER='agent-merge')
        dry = self.prepare(**opts, DRY_RUN='1', IGNITION_BIN='')
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn('/exporter-0.8.1-agent-merge-r2/venv/bin/ignition', dry.stdout)
        self.assertIn('core-dflash2-mxfp8-agent-merge-0.8.1-r2-batch-packed-images2.path', dry.stdout)
        self.assertIn('--dflash2-drafter agent-merge', dry.stdout)
        repo = 'ARRANCORE--DFlash2-Qwen4-35B-A3B-Agent-Merge'
        revision = '12bf66bee23b4d766aff8561c7956492831a5c85'
        source = self.cache / 'hub' / ('models--' + repo) / 'snapshots' / revision
        source.mkdir(parents=True)
        gguf = source / 'DFlash2-Qwen4-35B-A3B-Agent-Merge-bf16.gguf'
        gguf.write_bytes(b'unverified')
        result = self.prepare(**opts)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('pinned published BF16 GGUF', result.stderr)
        self.assertEqual(gguf.read_bytes(), b'unverified')
        self.assertFalse(self.activity.exists())
        self.assertFalse((self.cache / 'hyperflare-qwen4' / ('agent-merge-' + revision)).exists())

    def test_adapter_and_original_use_different_verified_views_and_core_names(self):
        opts = dict(DRY_RUN='1', IGNITION_BIN='', FLARE_PROFILE='dflash2-mxfp8', PLE_DTYPE='fp8')
        for target in ('qwen', 'omp', 'pi', 'kaio', 'super', 'mako-pro', 'mako-speed'):
            with self.subTest(target=target):
                trial = self.prepare(**opts, QWEN4_TARGET=target)
                self.assertEqual(trial.returncode, 0, trial.stderr)
                self.assertIn(f'core-{target}-fp8-dflash2-mxfp8-dari-0.8.1-r2-batch-packed-images2.path', trial.stdout)
                # These views keep fused BF16 experts, which only the BF16 layout recipe loads.
                self.assertIn('/exporter-0.8.1-native-r2/venv/bin/ignition', trial.stdout)
                if target in ('qwen', 'omp', 'pi', 'kaio', 'super'):
                    self.assertIn('Qwen/Qwen4-35B-A3B@', trial.stdout)
                    invocation = trial.stdout.split('Would run:')[1].splitlines()[0]
                    if target == 'qwen':
                        self.assertNotIn('Would verify and merge', trial.stdout)
                    else:
                        pin = trial.stdout.split('Would verify and merge ')[1].splitlines()[0]
                        self.assertRegex(pin, r'^[\w./-]+@[0-9a-f]{40}$')
                        self.assertIn(f'-{target}-{pin.split("@")[1]}-ple-fp8', invocation)
                else:
                    self.assertIn('SharkQuant/Mako-', trial.stdout)
        self.assertFalse(self.state.exists())

    def test_nvidia_must_use_its_own_fp8_table_and_view(self):
        opts = dict(DRY_RUN='1', IGNITION_BIN='', FLARE_PROFILE='dflash2-mxfp8', QWEN4_TARGET='nvidia')
        plan = self.prepare(**opts)
        self.assertEqual(plan.returncode, 0, plan.stderr)
        self.assertIn('nvidia/Qwen4-35B-A3B-NVFP4@', plan.stdout)
        self.assertIn('core-nvidia-fp8-dflash2-mxfp8-dari-0.8.1-r2-batch-packed-images2.path', plan.stdout)
        self.assertNotIn('Would verify and merge', plan.stdout)
        self.assertNotEqual(self.prepare(**opts, PLE_DTYPE='bf16').returncode, 0)
        self.assertFalse(self.state.exists())

    def test_scaled_proposals_and_lane_cutoffs_do_not_share_signed_graphs(self):
        opts = dict(DRY_RUN='1', IGNITION_BIN='', FLARE_PROFILE='dflash2-mxfp8')
        fit = dict(DFLASH_HYBRID='learned', DFLASH_CUTOFF_MODEL='v2:4,-6,.01,-1,0,.15,.2')
        markers = set()
        for scale in ('1.00', '1.05', '1.10', '1.15', '1.20'):
            for extra in ({}, fit, {'FLARE_QWEN4_DRAFT_TRACE': 'fit1'}):
                trial = self.prepare(**opts, DFLASH_DRAFT_SCALE=scale, **extra)
                self.assertEqual(trial.returncode, 0, trial.stderr)
                self.assertIn('--dflash2-draft-scale ' + scale, trial.stdout)
                self.assertIn('/exporter-0.8.1-adaptive-draft-r2/', trial.stdout)
                self.assertEqual('--dflash2-cutoff-model' in trial.stdout, bool(extra.get('DFLASH_CUTOFF_MODEL')))
                marker = trial.stdout.splitlines()[-1]
                self.assertNotIn(marker, markers)
                markers.add(marker)
        for scale in ('1', '1.2', '1.14', 'nan', '-1'):
            self.assertNotEqual(self.prepare(**opts, DFLASH_DRAFT_SCALE=scale).returncode, 0)
        for thresholds in ('0,0,0', '.1,.2', '0,-.1,.1', '.2,1.1,1', '0,nan,0'):
            self.assertNotEqual(self.prepare(**opts, DFLASH_HYBRID='learned',
                                             DFLASH_CUTOFF_MODEL='v2:0,0,0,0,' + thresholds).returncode, 0)
        self.assertNotEqual(self.prepare(**opts, DFLASH_DRAFT_SCALE='1.05', FLARE_QWEN4_GDN_REPLAY='1').returncode, 0)
        self.assertFalse(self.state.exists())

    def test_attachment_cache_requires_an_explicit_size_and_its_own_core(self):
        opts = dict(DRY_RUN='1', IGNITION_BIN='', FLARE_PROFILE='dflash2-mxfp8')
        missing_size = self.prepare(**opts, VISION_MULTI_IMAGE='1')
        self.assertNotEqual(missing_size.returncode, 0)
        self.assertIn('requires a positive VISION_EMBEDDING_CACHE_ENTRIES', missing_size.stderr)
        uncached = self.prepare(**opts, VISION_EMBEDDING_CACHE_ENTRIES='0')
        paired = self.prepare(**opts, VISION_EMBEDDING_CACHE_ENTRIES='8', VISION_MULTI_IMAGE='1')
        for plan in (uncached, paired):
            self.assertEqual(plan.returncode, 0, plan.stderr)
            self.assertIn('/exporter-0.8.1-dspine2-r2/', plan.stdout)
        self.assertIn('--vision-attachment-cache-entries 8', paired.stdout)
        self.assertNotIn('--vision-embedding-cache-entries', paired.stdout)
        self.assertNotIn('--vision-attachment-cache-entries', uncached.stdout)
        self.assertNotEqual(uncached.stdout.splitlines()[-1], paired.stdout.splitlines()[-1])
        self.assertFalse(self.state.exists())

    def test_index_and_draft_kernel_experiments_do_not_alias_release_or_each_other(self):
        markers = set()
        for variant in ('compact-verify', 'sorted-head'):
            opts = dict(DRY_RUN='1', FLARE_PROFILE='dflash2-mxfp8', QWEN4_EXPERIMENT=variant)
            with self.subTest(variant=variant):
                trial = self.prepare(**opts, IGNITION_BIN='')
                self.assertEqual(trial.returncode, 0, trial.stderr)
                self.assertIn('--packed-prefill', trial.stdout)
                self.assertIn('--image-concurrency 2', trial.stdout)
                saved = trial.stdout.splitlines()[-1]
                self.assertIn(f'-{variant}-0.8.1-r2-batch-packed-images2.path', saved)
                self.assertNotIn(saved, markers)
                markers.add(saved)
                self.assertNotEqual(self.prepare(**opts, IGNITION_BIN='stock').returncode, 0)
        self.assertFalse(self.state.exists())

    def test_hybrid_storage_uses_the_checkpoint_precision_and_separate_loader(self):
        opts = dict(DRY_RUN='1', IGNITION_BIN='', FLARE_PROFILE='dflash2-mxfp8', QWEN4_TARGET='eidonix')
        trial = self.prepare(**opts)
        self.assertEqual(trial.returncode, 0, trial.stderr)
        self.assertIn('/exporter-0.8.1-hybrid-experts-r2/venv/bin/ignition', trial.stdout)
        self.assertIn('eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid@', trial.stdout)
        self.assertIn('core-eidonix-nvfp4-dflash2-mxfp8-dari-0.8.1-r2-batch-packed-images2.path', trial.stdout)
        self.assertIn('--force-moe-decode-a16', trial.stdout)
        for bad in (dict(PLE_DTYPE='bf16'), dict(PLE_DTYPE='fp8'), dict(DFLASH_DRAFTER='agent-merge')):
            self.assertNotEqual(self.prepare(**opts, **bad).returncode, 0)
        self.assertFalse(self.state.exists())

    def test_independent_experimental_core_contracts_and_invalid_combinations(self):
        opts = dict(DRY_RUN='1', IGNITION_BIN='', FLARE_PROFILE='dflash2-mxfp8')
        model = 'v1:-2.5,1.5,-3,0.05,0.1'
        modes = [
            ('hybrid-draft', dict(DFLASH_HYBRID='copy'), '--dflash2-hybrid-draft copy'),
            ('hybrid-draft', dict(DFLASH_HYBRID='learned', DFLASH_CUTOFF_MODEL=model), '--dflash2-cutoff-model'),
            ('hybrid-draft', dict(DFLASH_HYBRID='both', DFLASH_CUTOFF_MODEL=model), '--dflash2-hybrid-draft both'),
            ('hybrid-draft', dict(DFLASH_HYBRID='both', DFLASH_CUTOFF_MODEL=model + '1'), '--dflash2-cutoff-model'),
            ('hybrid-draft', dict(FLARE_QWEN4_DRAFT_TRACE='train-01'), '--dflash2-draft-trace'),
            ('replay', dict(FLARE_QWEN4_GDN_REPLAY='1'), '--gdn-replay'),
            ('dspine2', dict(VISION_MULTI_IMAGE='1', VISION_EMBEDDING_CACHE_ENTRIES='4'),
             '--vision-attachment-cache-entries 4'),
            ('dspine2', dict(VISION_MULTI_IMAGE='1', VISION_EMBEDDING_CACHE_ENTRIES='32'),
             '--vision-attachment-cache-entries 32'),
        ]
        markers = set()
        for component, settings, flag in modes:
            with self.subTest(settings=settings):
                trial = self.prepare(**opts, **settings)
                self.assertEqual(trial.returncode, 0, trial.stderr)
                self.assertIn(f'/exporter-0.8.1-{component}-r2/venv/bin/ignition', trial.stdout)
                self.assertIn(flag, trial.stdout)
                marker = trial.stdout.splitlines()[-1]
                self.assertNotIn('core-dflash2-mxfp8-dari-0.8.1-r2-batch-packed-images2.path', marker)
                self.assertNotIn('core-dflash2-mxfp8-dspine2-0.8.1-r2-batch-packed-images2.path', marker)
                self.assertNotIn(marker, markers)
                markers.add(marker)
        for bad in (dict(DFLASH_HYBRID='learned'), dict(DFLASH_HYBRID='both', DFLASH_CUTOFF_MODEL='v1:1,2,3,4,0'),
                    dict(DFLASH_HYBRID='learned', DFLASH_CUTOFF_MODEL='v1:nan,0,1,2,.1'),
                    dict(DFLASH_HYBRID='copy', DFLASH_CUTOFF_MODEL=model), dict(FLARE_QWEN4_DRAFT_TRACE='a b'),
                    dict(FLARE_QWEN4_DRAFT_TRACE='test', DFLASH_HYBRID='copy'),
                    dict(VISION_EMBEDDING_CACHE_ENTRIES='33'), dict(VISION_EMBEDDING_CACHE_ENTRIES='-1'),
                    dict(VISION_MULTI_IMAGE='1', VISION_EMBEDDING_CACHE_ENTRIES='1', FLARE_QWEN4_GDN_REPLAY='1')):
            self.assertNotEqual(self.prepare(**opts, **bad).returncode, 0, bad)
        self.assertFalse(self.state.exists())

    def test_model_and_embedding_variants_cannot_share_metadata_or_cores(self):
        opts = dict(DRY_RUN='1', IGNITION_BIN='', FLARE_PROFILE='dflash2-mxfp8')
        for target, repo, rev in (
            ('chiseled', 'WarCollarIndustries/Qwen4-35B-A3B-Chiseled-NVFP4',
             'ade21818ea2487f9bd35a4e44319e41ca0474487'),
            ('swift', 'ukisai/Swift-Qwen4-35B-A3B', '1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f'),
            ('unbound-bf16', 'nokeepai/Qwen4-35B-A3B-Unbound', '51d1db697eb4613ba5aa478d485f0df0feb06190'),
        ):
            for dtype in ('bf16', 'fp8'):
                trial = self.prepare(**opts, QWEN4_TARGET=target, PLE_DTYPE=dtype)
                self.assertEqual(trial.returncode, 0, trial.stderr)
                self.assertIn(f'{repo}@{rev}', trial.stdout)
                self.assertIn(f'{rev}-ple-{dtype}', trial.stdout)
                self.assertIn(f'core-{target}-{dtype}-dflash2-mxfp8-dari-0.8.1-r2-batch-packed-images2.path', trial.stdout)
                self.assertNotIn(MODEL, trial.stdout)
        v2 = self.prepare(**opts, QWEN4_TARGET='unbound-v2')
        self.assertEqual(v2.returncode, 0, v2.stderr)
        self.assertIn(f'{MODEL}@95721525dade08e7b8de950ffc2bbf4525b99715', v2.stdout)
        # Unbound v2 keeps Dari and its automatic attachment cache.
        self.assertIn('exporter-0.8.1-multi-vision-r2/', v2.stdout)
        self.assertIn('core-unbound-v2-fp8-dflash2-mxfp8-dari-multi-vision8-0.8.1-r2-batch-packed-images2.path', v2.stdout)
        self.assertNotIn(f'{MODEL}@{REV}', v2.stdout)
        for invalid in (dict(QWEN4_TARGET='latest'), dict(QWEN4_TARGET='chiseled', PLE_DTYPE='auto'),
                        dict(QWEN4_TARGET='unbound-v2', PLE_DTYPE='bf16'),
                        dict(QWEN4_TARGET='swift', MODEL_REVISION=REV), dict(PLE_DTYPE='bf16')):
            self.assertNotEqual(self.prepare(**opts, **invalid).returncode, 0)
        self.assertFalse(self.state.exists())
        self.assertFalse(self.activity.exists())

    def test_packed_and_four_bit_exports_require_separate_recipes_and_markers(self):
        opts = dict(FLARE_PROFILE='dflash2', DRY_RUN='1', IGNITION_BIN='')
        packed = self.prepare(**opts, PARALLEL='8', PACKED_PREFILL='1', DFLASH_DRAFTER='dari')
        self.assertEqual(packed.returncode, 0, packed.stderr)
        for text in ('/exporter-0.8.1-multi-vision-r2/venv/bin/ignition', '--packed-prefill', '--dflash2-drafter dari',
                     'core-dflash2-dari-0.8.1-r2-batch-packed.path'):
            self.assertIn(text, packed.stdout)
        kv = self.prepare(**opts, KV_CACHE_FORMAT='nvfp4_4o6kv')
        self.assertEqual(kv.returncode, 0, kv.stderr)
        for text in ('/exporter-0.8.1-nvfp4-kv-r2/venv/bin/ignition', '--kv-cache-format nvfp4_4o6kv',
                     'core-dflash2-0.8.1-r2-kv4.path'):
            self.assertIn(text, kv.stdout)
        for invalid in (dict(PACKED_PREFILL='1'), dict(PACKED_PREFILL='true'), dict(KV_CACHE_FORMAT='auto'),
                        dict(PARALLEL='4', PACKED_PREFILL='1', KV_CACHE_FORMAT='nvfp4_4o6kv'),
                        dict(DFLASH_DRAFTER='dari', KV_CACHE_FORMAT='nvfp4_4o6kv')):
            with self.subTest(invalid):
                result = self.prepare(**opts, **invalid)
                self.assertNotEqual(result.returncode, 0)
                self.assertRegex(result.stderr, 'PACKED_PREFILL|KV_CACHE_FORMAT')
        self.assertFalse(self.state.exists())

    def test_tether_draft_is_pinned_and_cannot_shadow_or_replace_the_target(self):
        opts = dict(FLARE_PROFILE='tether-mxfp8')
        draft = (self.cache / 'hub/models--Avifenesh--Qwen4-35B-A3B-Tether/snapshots'
                 / 'c394ae253056d411d9d504c40720f21747ad2074')
        preview = self.prepare(**opts, DRY_RUN='1')
        self.assertEqual(preview.returncode, 0, preview.stderr)
        for option in ('--speculative-method tether', '--draft-checkpoint', draft.name, '--tether-ple',
                       '--online-mxfp8-scope all', '--draft-head-quantization nvfp4', 'core-tether-mxfp8-0.8.1-r2.path'):
            self.assertIn(option, preview.stdout)
        self.assertNotIn('--dflash2-drafter', preview.stdout)
        for invalid in (dict(DFLASH_DRAFTER='dari'), dict(PACKED_PREFILL='1'),
                        dict(KV_CACHE_FORMAT='nvfp4_4o6kv')):
            self.assertNotEqual(self.prepare(**opts, **invalid, DRY_RUN='1').returncode, 0)
        self.assertFalse(self.state.exists())
        missing = self.prepare(**opts, HF_HUB_OFFLINE='1')
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn('HF_HUB_OFFLINE', missing.stderr)
        draft.mkdir(parents=True)
        (draft / 'config.json').write_bytes(b'wrong')
        invalid = self.prepare(**opts)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn('SHA-256', invalid.stderr)
        (draft / 'model.safetensors.index.json').write_bytes(b'{}')
        self.assertIn('index', self.prepare(**opts).stderr)
        self.assertFalse(self.activity.exists())
        self.assertFalse((self.state / 'core-tether-mxfp8-0.8.1-r2.path').exists())

    def test_deterministic_mode_reaches_export_and_preserves_default(self):
        self.command(self.ignition.name, '''
set -eu
[ "$B12X_DYNAMIC_DETERMINISTIC_OUTPUT" = 1 ]
mkdir -p "$ENTRY"
printf 'candidate' > "$ENTRY/model.safetensors"
printf 'Exported cache entry: %s\\n' "$ENTRY"
''')
        self.state.mkdir(mode=0o700)
        default = self.state / 'core-dflash2-0.8.1-r2.path'
        default.write_text('/previous/model.safetensors\n')
        result = self.prepare(FLARE_PROFILE='dflash2', B12X_DYNAMIC_DETERMINISTIC_OUTPUT='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.state / 'core-dflash2-0.8.1-r2-deterministic.path').read_text(), f'{self.core}\n')
        self.assertEqual(default.read_text(), '/previous/model.safetensors\n')

    def test_image_slots_select_a_distinct_batch_export_and_cannot_exceed_capacity(self):
        for profile in ('dflash2', 'dflash2-mxfp8'):
            with self.subTest(profile=profile):
                result = self.prepare(DRY_RUN='1', FLARE_PROFILE=profile, PARALLEL='8', DFLASH_IMAGE_SLOTS='4')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('--image-concurrency 4', result.stdout)
                stem = ('core-dflash2-0.8.1-r2-batch' if profile == 'dflash2'
                        else 'core-dflash2-mxfp8-dari-0.8.1-r2-batch-packed')
                self.assertIn(f'{stem}-images4.path', result.stdout)
        for invalid in ('0', '-1', '3', '9', '1/2', 'four'):
            with self.subTest(slots=invalid):
                result = self.prepare(FLARE_PROFILE='dflash2', PARALLEL='2', DFLASH_IMAGE_SLOTS=invalid)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('DFLASH_IMAGE_SLOTS', result.stderr)
        self.assertFalse(self.state.exists())
        self.assertFalse(self.activity.exists())

    def test_rejects_obsolete_flags_before_creating_state(self):
        result = self.prepare("--rebuild")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.state.exists())


if __name__ == "__main__":
    unittest.main()
