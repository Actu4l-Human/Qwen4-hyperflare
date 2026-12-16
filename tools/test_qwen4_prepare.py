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

    def test_target_conversion_requires_explicit_profile_and_separate_marker(self):
        result = self.prepare(DRY_RUN='1', FLARE_PROFILE='dflash2-mxfp8')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--online-mxfp8-scope all', result.stdout)
        self.assertIn('--draft-head-quantization nvfp4', result.stdout)
        self.assertIn('core-dflash2-mxfp8.path', result.stdout)
        self.assertNotIn('--language-model-only', result.stdout)
        batch = self.prepare(DRY_RUN='1', FLARE_PROFILE='dflash2-mxfp8', PARALLEL='8')
        self.assertEqual(batch.returncode, 0, batch.stderr)
        self.assertIn('--online-mxfp8-scope all', batch.stdout)
        self.assertIn('--max-concurrency 8', batch.stdout)
        self.assertIn('core-dflash2-mxfp8-batch.path', batch.stdout)
        self.assertFalse(self.activity.exists())

    def test_image_slots_select_a_distinct_batch_export_and_cannot_exceed_capacity(self):
        for profile in ('dflash2', 'dflash2-mxfp8'):
            with self.subTest(profile=profile):
                result = self.prepare(DRY_RUN='1', FLARE_PROFILE=profile, PARALLEL='8', DFLASH_IMAGE_SLOTS='4')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('--image-concurrency 4', result.stdout)
                self.assertIn(f'core-{profile}-batch-images4.path', result.stdout)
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
