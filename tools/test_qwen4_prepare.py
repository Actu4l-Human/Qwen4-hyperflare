#!/usr/bin/env python3
"""Exercise native preparation offline with the real pinned-view verifier."""
import fcntl
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import test_qwen4_view

ROOT = Path(__file__).resolve().parents[1]
MODEL = "nokeepai/Qwen4-35B-A3B-Unbound-NVFP4"
REV = "2925ce097da1f7840a408eb57cc64f5460ef07f2"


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
        shutil.copy2(ROOT / "scripts/prepare.sh", scripts / "prepare.sh")
        shutil.copy2(fixture.script, scripts / "qwen4_view.py")
        shutil.copy2(ROOT / "scripts/config.sh", scripts / "config.sh")
        self.cache = root / "HF cache"
        self.state = root / "private state"
        self.snapshot = self.cache / "hub" / "models--nokeepai--Qwen4-35B-A3B-Unbound-NVFP4" / "snapshots" / REV
        self.entry = root / "core cache" / "leased entry"
        self.core = self.entry / "model.safetensors"
        self.marker = self.state / "core.path"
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
        self.command(self.ignition.name, f'''
set -eu
printf 'export\\n' >> "$ACTIVITY"
[ "$#" = 8 ] && [ "$1" = export ] || exit 80
view=$2
[ "$3 $4 $5 $6 $7 $8" = "--gpus 0 --max-concurrency ${{PARALLEL:-1}} --mtp-expert-quantization nvfp4" ] || exit 81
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
                                 ["core.path", "prepare.lock", "qwen4-view"])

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
        self.assertIn('core-dflash2.path', result.stdout)
        self.assertNotIn('--image-concurrency', result.stdout)
        for lanes in ('2', '4', '8'):
            with self.subTest(lanes=lanes):
                dry = self.prepare(FLARE_PROFILE='dflash2', PARALLEL=lanes, DRY_RUN='1')
                self.assertEqual(dry.returncode, 0, dry.stderr)
                self.assertIn('--max-concurrency ' + lanes, dry.stdout)
                self.assertIn('--image-concurrency 1', dry.stdout)
                self.assertIn('--online-mxfp8-scope draft', dry.stdout)
                self.assertIn('core-dflash2-batch.path', dry.stdout)
        self.assertNotEqual(self.prepare(FLARE_PROFILE='dflash2', PARALLEL='9').returncode, 0)
        self.assertFalse(self.activity.exists())

    def test_concurrent_default_exports_two_image_slots_and_a_matching_packed_core(self):
        del self.env['FLARE_PROFILE']
        default = self.prepare(DRY_RUN='1', IGNITION_BIN='')
        self.assertEqual(default.returncode, 0, default.stderr)
        for arg in ('/exporter-packed/venv/bin/ignition', '--max-concurrency 8', '--image-concurrency 2',
                    '--packed-prefill', '--dflash2-drafter dari', '--online-mxfp8-scope all',
                    'core-dflash2-mxfp8-dari-batch-packed-images2.path'):
            self.assertIn(arg, default.stdout)
        self.assertNotIn('--language-model-only', default.stdout)
        self.assertFalse(self.state.exists())

    def test_single_lane_and_legacy_mxfp8_use_separate_markers(self):
        result = self.prepare(DRY_RUN='1', FLARE_PROFILE='dflash2-mxfp8', PARALLEL='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--online-mxfp8-scope all', result.stdout)
        self.assertIn('--draft-head-quantization nvfp4', result.stdout)
        self.assertIn('core-dflash2-mxfp8-dari.path', result.stdout)
        self.assertNotIn('--image-concurrency', result.stdout)
        self.assertNotIn('--packed-prefill', result.stdout)
        batch = self.prepare(DRY_RUN='1', FLARE_PROFILE='dflash2-mxfp8', PARALLEL='8',
                             PACKED_PREFILL='0', DFLASH_DRAFTER='radixark', DFLASH_IMAGE_SLOTS='1')
        self.assertEqual(batch.returncode, 0, batch.stderr)
        self.assertIn('--online-mxfp8-scope all', batch.stdout)
        self.assertIn('--max-concurrency 8', batch.stdout)
        self.assertIn('core-dflash2-mxfp8-batch.path', batch.stdout)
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
                self.assertIn('/exporter-drafters/venv/bin/ignition', result.stdout)
                for option in ('--dflash2-drafter ' + draft, '--target-head-quantization mxfp8',
                               '--online-mxfp8-scope draft', '--draft-head-quantization nvfp4',
                               '--prefill-chunk-size 8192', '--image-concurrency 2'):
                    self.assertIn(option, result.stdout)
                self.assertIn(f'core-dflash2-head-{draft}-p8192-deterministic-batch-images2.path', result.stdout)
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
        self.assertIn('core-dflash2-dari-p512-deterministic.path', result.stdout)
        self.assertIn('--prefill-chunk-size 512', result.stdout)
        self.assertIn('--online-mxfp8-scope draft', result.stdout)
        self.assertNotIn('--packed-prefill', result.stdout)
        self.assertNotEqual(self.prepare(**args, PARALLEL='8').returncode, 0)
        self.assertFalse(self.state.exists())

    def test_experimental_exports_do_not_reuse_a_release_core_or_compiler(self):
        opts = dict(DRY_RUN='1', IGNITION_BIN='', FLARE_PROFILE='dflash2-mxfp8')
        for draft in ('agent-v2', 'agent-v3'):
            trial = self.prepare(**opts, DFLASH_DRAFTER=draft)
            self.assertEqual(trial.returncode, 0, trial.stderr)
            self.assertIn('/exporter-next/venv/bin/ignition', trial.stdout)
            self.assertIn('--dflash2-drafter ' + draft, trial.stdout)
            self.assertIn(f'core-dflash2-mxfp8-{draft}-batch-packed-images2.path', trial.stdout)
        for kernels in ('hc', 'accurate', 'accurate-hc'):
            trial = self.prepare(**opts, PREFILL_KERNELS=kernels)
            self.assertEqual(trial.returncode, 0, trial.stderr)
            self.assertIn(f'/exporter-next-{kernels}/venv/bin/ignition', trial.stdout)
            self.assertIn(f'-dari-{kernels}-batch-packed-images2.path', trial.stdout)
        for invalid in (dict(PREFILL_KERNELS='../other'), dict(PREFILL_KERNELS='accurate', B12X_PROFILE='gb10'),
                        dict(PREFILL_KERNELS='hc', KV_CACHE_FORMAT='nvfp4_4o6kv'),
                        dict(DFLASH_DRAFTER='agent-v3', B12X_PROFILE='gb10')):
            trial = self.prepare(**opts, **invalid)
            self.assertNotEqual(trial.returncode, 0)
        self.assertFalse(self.state.exists())

    def test_model_and_embedding_variants_cannot_share_metadata_or_cores(self):
        opts = dict(DRY_RUN='1', IGNITION_BIN='', FLARE_PROFILE='dflash2-mxfp8')
        for target, repo, rev in (
            ('chiseled', 'WarCollarIndustries/Qwen4-35B-A3B-Chiseled-NVFP4',
             'ade21818ea2487f9bd35a4e44319e41ca0474487'),
            ('swift', 'ukisai/Swift-Qwen4-35B-A3B', '1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f'),
        ):
            for dtype in ('bf16', 'fp8'):
                trial = self.prepare(**opts, QWEN4_TARGET=target, PLE_DTYPE=dtype)
                self.assertEqual(trial.returncode, 0, trial.stderr)
                self.assertIn(f'{repo}@{rev}', trial.stdout)
                self.assertIn(f'{rev}-ple-{dtype}', trial.stdout)
                self.assertIn(f'core-{target}-{dtype}-dflash2-mxfp8-dari-batch-packed-images2.path', trial.stdout)
                self.assertNotIn(MODEL, trial.stdout)
        for invalid in (dict(QWEN4_TARGET='latest'), dict(QWEN4_TARGET='chiseled', PLE_DTYPE='auto'),
                        dict(QWEN4_TARGET='swift', MODEL_REVISION=REV), dict(PLE_DTYPE='bf16')):
            self.assertNotEqual(self.prepare(**opts, **invalid).returncode, 0)
        self.assertNotEqual(self.prepare(DRY_RUN='1', QWEN4_TARGET='swift').returncode, 0)
        self.assertFalse(self.state.exists())
        self.assertFalse(self.activity.exists())

    def test_packed_and_four_bit_exports_require_separate_recipes_and_markers(self):
        opts = dict(FLARE_PROFILE='dflash2', DRY_RUN='1', IGNITION_BIN='')
        packed = self.prepare(**opts, PARALLEL='8', PACKED_PREFILL='1', DFLASH_DRAFTER='dari')
        self.assertEqual(packed.returncode, 0, packed.stderr)
        for text in ('/exporter-packed/venv/bin/ignition', '--packed-prefill', '--dflash2-drafter dari',
                     'core-dflash2-dari-batch-packed.path'):
            self.assertIn(text, packed.stdout)
        kv = self.prepare(**opts, KV_CACHE_FORMAT='nvfp4_4o6kv')
        self.assertEqual(kv.returncode, 0, kv.stderr)
        for text in ('/exporter-nvfp4-kv/venv/bin/ignition', '--kv-cache-format nvfp4_4o6kv',
                     'core-dflash2-kv4.path'):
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
                       '--online-mxfp8-scope all', '--draft-head-quantization nvfp4', 'core-tether-mxfp8.path'):
            self.assertIn(option, preview.stdout)
        self.assertNotIn('--dflash2-drafter', preview.stdout)
        for invalid in (dict(DFLASH_DRAFTER='dari'), dict(PACKED_PREFILL='1'),
                        dict(KV_CACHE_FORMAT='nvfp4_4o6kv'), dict(B12X_PROFILE='gb10')):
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
        self.assertFalse((self.state / 'core-tether-mxfp8.path').exists())

    def test_kernel_variants_never_overwrite_the_release_or_use_an_unpatched_binary(self):
        opts = dict(DRY_RUN='1', FLARE_PROFILE='dflash2-mxfp8', PARALLEL='8', DFLASH_DRAFTER='dari')
        for variant in ('qsa', 'gb10', 'gb10-tc', 'gb10-pipeline'):
            with self.subTest(variant=variant):
                result = self.prepare(**opts, IGNITION_BIN='', B12X_PROFILE=variant)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f'/exporter-{variant}/venv/bin/ignition', result.stdout)
                self.assertIn(f'core-dflash2-mxfp8-dari-b12x-{variant}-batch-images2.path', result.stdout)
                self.assertNotIn('--packed-prefill', result.stdout)
                self.assertIn('--dflash2-drafter dari', result.stdout)
        for overrides in (dict(B12X_PROFILE='../../other'), dict(B12X_PROFILE='gb10', PACKED_PREFILL='1'),
                          dict(B12X_PROFILE='qsa', IGNITION_BIN=str(self.ignition))):
            result = self.prepare(**opts, **overrides)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('B12X_PROFILE', result.stderr)
        self.assertFalse(self.activity.exists())
        self.assertFalse(self.state.exists())

    def test_deterministic_mode_reaches_export_and_preserves_default(self):
        self.command(self.ignition.name, '''
set -eu
[ "$B12X_DYNAMIC_DETERMINISTIC_OUTPUT" = 1 ]
mkdir -p "$ENTRY"
printf 'candidate' > "$ENTRY/model.safetensors"
printf 'Exported cache entry: %s\\n' "$ENTRY"
''')
        self.state.mkdir(mode=0o700)
        default = self.state / 'core-dflash2.path'
        default.write_text('/previous/model.safetensors\n')
        result = self.prepare(FLARE_PROFILE='dflash2', B12X_DYNAMIC_DETERMINISTIC_OUTPUT='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.state / 'core-dflash2-deterministic.path').read_text(), f'{self.core}\n')
        self.assertEqual(default.read_text(), '/previous/model.safetensors\n')

    def test_image_slots_select_a_distinct_batch_export_and_cannot_exceed_capacity(self):
        for profile in ('dflash2', 'dflash2-mxfp8'):
            with self.subTest(profile=profile):
                result = self.prepare(DRY_RUN='1', FLARE_PROFILE=profile, PARALLEL='8', DFLASH_IMAGE_SLOTS='4')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('--image-concurrency 4', result.stdout)
                stem = 'core-dflash2-batch' if profile == 'dflash2' else 'core-dflash2-mxfp8-dari-batch-packed'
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
