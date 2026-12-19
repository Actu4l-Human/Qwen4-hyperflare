"""Offline failure and recovery cases for the project-local installer."""
import fcntl
import os
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

import qwen4_setup as setup


class SetupTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'work' / 'spark'
        self.root.parent.mkdir(mode=0o700)
        self.enterContext(patch.object(setup, 'check_host'))
        self.prereqs = self.enterContext(patch.object(setup, 'ensure_prerequisites'))
        self.build = self.enterContext(patch.object(setup, 'build_exporter'))
        self.download = self.enterContext(patch.object(setup, 'install_flare'))

    def test_offline_missing_tools_never_prompt_or_download(self):
        for component in ('runtime', 'exporter'):
            with self.assertRaisesRegex(RuntimeError, 'HF_HUB_OFFLINE'):
                setup.ensure(self.root, component, offline=True)
        self.prereqs.assert_not_called()
        self.download.assert_not_called()
        self.build.assert_not_called()

    @staticmethod
    def provide_exporter(stage, lock_fd, component):
        binaries = stage / 'venv/bin'
        binaries.mkdir(parents=True)
        for name in ('hf', 'ignition'):
            (binaries / name).symlink_to('/bin/true')

    def test_build_failure_cannot_publish_an_incomplete_environment(self):
        def build(stage, lock_fd, component):
            self.provide_exporter(stage, lock_fd, component)
            if not complete:
                raise RuntimeError('failed build')

        self.build.side_effect = build
        complete = False
        with self.assertRaisesRegex(RuntimeError, 'failed build'):
            setup.ensure(self.root, 'exporter', offline=False)
        self.assertFalse((self.root / 'exporter').exists())
        complete = True
        setup.ensure(self.root, 'exporter', offline=False)
        setup.ensure(self.root, 'exporter', offline=True)
        self.assertEqual(self.build.call_count, 2)
        self.assertTrue((self.root / 'exporter/venv/bin/ignition').is_file())
        self.assertTrue((self.root / 'exporter/venv/bin/hf').is_file())
        self.download.assert_not_called()

    def test_alternative_drafter_exporter_never_replaces_or_reuses_stock(self):
        self.build.side_effect = self.provide_exporter
        setup.ensure(self.root, 'exporter', offline=False)
        stock = (self.root / 'exporter').resolve()
        with self.assertRaisesRegex(RuntimeError, 'HF_HUB_OFFLINE'):
            setup.ensure(self.root, 'exporter-drafters', offline=True)
        setup.ensure(self.root, 'exporter-drafters', offline=False)
        self.assertNotEqual((self.root / 'exporter-drafters').resolve(), stock)
        self.assertEqual((self.root / 'exporter').resolve(), stock)
        setup.ensure(self.root, 'exporter-drafters', offline=True)
        self.assertEqual(self.build.call_count, 2)

    def test_kernel_tree_rejects_redirects_and_modified_payloads_before_activation(self):
        import hashlib

        source = self.root.parent / 'source'
        source.mkdir()
        payload = source / 'kernel.c'
        payload.write_bytes(b'original')
        expected = hashlib.sha256(b'kernel.c\0' + hashlib.sha256(b'original').digest()).hexdigest()
        setup._verify_kernels(source, expected)
        payload.write_bytes(b'modified')
        with self.assertRaisesRegex(RuntimeError, 'SHA-256'):
            setup._verify_kernels(source, expected)
        target = self.root.parent / 'outside'
        target.write_bytes(b'original')
        payload.unlink()
        payload.symlink_to(target)
        with self.assertRaisesRegex(RuntimeError, 'symlink'):
            setup._verify_kernels(source, expected)

    def test_retry_reclaims_only_its_interrupted_builds(self):
        def interrupt(stage, lock_fd, component):
            (stage / 'partial').write_bytes(b'incomplete')
            os.kill(os.getpid(), sig)

        self.build.side_effect = self.provide_exporter
        setup.ensure(self.root, 'exporter', offline=False)
        previous = self.root / 'previous'
        (self.root / 'exporter').rename(previous)
        unrelated = self.root / 'build-other'
        unrelated.mkdir()
        (unrelated / 'keep').touch()
        for sig in (signal.SIGHUP, signal.SIGKILL):
            pid = os.fork()
            if pid == 0:
                try:
                    signal.signal(signal.SIGHUP, signal.SIG_DFL)
                    self.build.side_effect = interrupt
                    setup.ensure(self.root, 'exporter', offline=False)
                finally:
                    os._exit(1)
            self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), -sig)
            stages = [p for p in self.root.glob('build-*') if not p.is_symlink() and (p / 'partial').exists()]
            self.assertEqual(len(stages), 1)
            if sig == signal.SIGHUP:
                # A moved directory is no longer ours to remove, even if it still
                # contains the installer's marker and the original name links to it.
                outside = self.root.parent / 'moved'
                stages[0].rename(outside)
                stages[0].symlink_to(outside)
        setup.ensure(self.root, 'exporter', offline=False)
        self.assertFalse(stages[0].exists())
        self.assertTrue((outside / 'partial').is_file())
        self.assertTrue((unrelated / 'keep').exists())
        self.assertTrue((previous / 'venv/bin/ignition').is_file())
        self.assertTrue((self.root / 'exporter/venv/bin/ignition').is_file())

    def test_runtime_only_publishes_a_matching_release_and_needs_no_compiler(self):
        def download(stage, *, version):
            cli = stage / 'flare/flare'
            cli.parent.mkdir()
            cli.write_text(f'#!/bin/sh\necho flare {reported}\n')
            cli.chmod(0o700)
            return cli

        self.download.side_effect = download
        reported = '0.0.0'
        with self.assertRaisesRegex(RuntimeError, 'version'):
            setup.ensure(self.root, 'runtime', offline=False)
        self.assertFalse((self.root / 'flare').exists())
        reported = '0.7.5'
        setup.ensure(self.root, 'runtime', offline=False)
        setup.ensure(self.root, 'runtime', offline=True)
        self.assertEqual(self.download.call_count, 2)
        self.prereqs.assert_not_called()
        self.build.assert_not_called()
        self.assertTrue(os.access(self.root / 'flare/flare', os.X_OK))
        with self.assertRaisesRegex(RuntimeError, 'HF_HUB_OFFLINE'):
            setup.ensure(self.root, 'runtime-0.7.7', offline=True)
        with self.assertRaisesRegex(RuntimeError, 'version'):
            setup.ensure(self.root, 'runtime-0.7.7', offline=False)
        reported = '0.7.7'
        setup.ensure(self.root, 'runtime-0.7.7', offline=False)
        setup.ensure(self.root, 'runtime-0.7.7', offline=True)
        self.assertIn('flare 0.7.7', (self.root / 'flare-0.7.7/flare').read_text())
        self.assertIn('flare 0.7.5', (self.root / 'flare/flare').read_text())
        self.assertEqual(self.download.call_args.kwargs, {'version': '0.7.7'})

    def test_different_state_directories_cannot_race_on_shared_tools(self):
        self.root.mkdir(mode=0o700)
        with (self.root / 'setup.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, 'already running'):
                setup.ensure(self.root, 'runtime', offline=False)
        self.download.assert_not_called()

    def test_shared_writable_install_root_is_not_used(self):
        self.root.mkdir()
        self.root.chmod(0o777)
        with self.assertRaisesRegex(RuntimeError, 'private'):
            setup.ensure(self.root, 'runtime', offline=False)
        self.download.assert_not_called()

    def test_group_writable_work_directory_explains_how_to_secure_it(self):
        self.root.parent.chmod(0o775)
        with self.assertRaisesRegex(RuntimeError, 'chmod go-w work'):
            setup.ensure(self.root, 'runtime', offline=False)
        self.assertFalse(self.root.exists())
        self.download.assert_not_called()

    def test_locally_modified_patch_blocks_build_before_downloading(self):
        with patch.object(setup, 'PROJECT', self.root.parent.parent):
            patches = setup.PROJECT / 'patches'
            patches.mkdir()
            (patches / 'hyperflare-prepare-deps.patch').write_bytes(b'not the pinned patch')
            with self.assertRaisesRegex(RuntimeError, 'SHA-256'):
                setup.ensure(self.root, 'exporter', offline=False)
        self.prereqs.assert_not_called()
        self.build.assert_not_called()
