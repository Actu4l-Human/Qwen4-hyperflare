"""Offline failure and recovery cases for the project-local installer."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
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
        self.rust = self.enterContext(patch.object(setup, 'install_rust',
                                                   side_effect=AssertionError('unexpected Rust download')))

    def test_offline_missing_tools_never_prompt_or_download(self):
        for component in ('runtime', 'runtime-0.7.9-vision', 'exporter', 'exporter-0.7.9-multi-vision',
                          'exporter-0.7.9-multi-vision-drafters', 'exporter-0.7.9-bf12'):
            with self.assertRaisesRegex(RuntimeError, 'HF_HUB_OFFLINE'):
                setup.ensure(self.root, component, offline=True)
        self.prereqs.assert_not_called()
        self.download.assert_not_called()
        self.build.assert_not_called()

    @staticmethod
    def provide_exporter(stage, lock_fd, component):
        binaries = stage / 'venv/bin'
        binaries.mkdir(parents=True)
        for name in ('hf', 'ignition', 'python'):
            (binaries / name).symlink_to('/bin/true')

    def test_exporter_whose_interpreter_was_removed_is_not_reused(self):
        self.build.side_effect = self.provide_exporter
        setup.ensure(self.root, 'exporter', offline=False)
        python = self.root / 'exporter/venv/bin/python'
        python.unlink()
        python.symlink_to(self.root / 'removed-by-os-upgrade/python3.12')
        with self.assertRaisesRegex(RuntimeError, 'incomplete installation: move .*exporter aside'):
            setup.ensure(self.root, 'exporter', offline=False)
        self.assertEqual(self.build.call_count, 1)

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

    @staticmethod
    def provide_vision_runtime(binary, *, version='0.0.0', vision='--vision-attachment-cache-entries',
                               scheduler='--scheduler-policy', cost=True):
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_text(f'''#!/bin/sh
case "$*" in
    '--version') printf '%s\\n' 'flare {version}' ;;
    'run --help') printf '%s\\n' '      {vision} <N>' '      {scheduler} <MODE>' ;;
    'run --no-scheduler-cost-cache --help') exit {int(not cost)} ;;
    *) exit 2 ;;
esac
''')
        binary.chmod(0o700)
        return binary

    def test_vision_runtime_can_be_reused_offline_without_build_tools(self):
        def build(stage, lock_fd):
            (stage / 'scratch').touch()
            return self.provide_vision_runtime(stage / 'flare')

        component = 'runtime-0.7.9-vision'
        with patch.object(setup, 'build_vision_runtime', side_effect=build):
            setup.ensure(self.root, component, offline=False)
        target = self.root / 'flare-0.7.10-vision-3'
        self.assertEqual(sorted(p.name for p in target.iterdir()), ['flare'])
        self.assertEqual(list(self.root.glob('build-*')), [])
        with patch.object(setup, 'build_vision_runtime', side_effect=AssertionError('offline build')):
            setup.ensure(self.root, component, offline=True)
        self.prereqs.assert_called_once()
        self.download.assert_not_called()
        self.build.assert_not_called()

    def test_vision_runtime_rejects_incompatible_or_damaged_installations(self):
        self.root.mkdir(mode=0o700)
        target = self.root / 'flare-0.7.10-vision-3/flare'
        cases = (
            {'version': '0.7.5'},
            {'vision': '--vision-attachment-cache-entries-extra'},
            {'scheduler': '--mtp-adaptive-verification-alpha'},
            {'cost': False},
            None,
        )
        for options in cases:
            with self.subTest(options=options):
                self.provide_vision_runtime(target, **(options or {}))
                if options is None:
                    target.write_bytes(b'truncated executable')
                before = target.read_bytes()
                with self.assertRaisesRegex(RuntimeError, 'move .*flare-0.7.10-vision-3 aside'):
                    setup.ensure(self.root, 'runtime-0.7.9-vision', offline=True)
                self.assertEqual(target.read_bytes(), before)
        self.prereqs.assert_not_called()
        self.download.assert_not_called()

    def test_vision_runtime_does_not_publish_a_failed_or_incompatible_build(self):
        self.root.mkdir(mode=0o700)
        previous = self.provide_vision_runtime(self.root / 'flare/flare', version='0.7.5')
        agent = self.provide_vision_runtime(self.root / 'flare-0.7.9/flare', version='0.7.9')
        before = (previous.read_bytes(), agent.read_bytes())
        component = 'runtime-0.7.9-vision'
        target = self.root / 'flare-0.7.10-vision-3'

        def build(stage, lock_fd):
            binary = self.provide_vision_runtime(stage / 'flare', vision='--vision-embedding-cache-entries')
            if command_fails:
                raise subprocess.CalledProcessError(1, ['cargo', 'build'])
            return binary

        with patch.object(setup, 'build_vision_runtime', side_effect=build):
            command_fails = True
            with self.assertRaises(subprocess.CalledProcessError):
                setup.ensure(self.root, component, offline=False)
            self.assertFalse(target.exists())
            self.assertEqual(list(self.root.glob('build-*')), [])
            command_fails = False
            with self.assertRaisesRegex(RuntimeError, 'vision-attachment-cache-entries'):
                setup.ensure(self.root, component, offline=False)
        self.assertFalse(target.exists())
        self.assertEqual(list(self.root.glob('build-*')), [])
        self.assertEqual((previous.read_bytes(), agent.read_bytes()), before)

    def test_vision_runtime_build_uses_a_pinned_source_and_sanitized_environment(self):
        def run(command, **options):
            env = options['env']
            stage = Path(env['HOME'])
            (fd,) = options['pass_fds']
            self.assertTrue(os.path.samestat(os.fstat(fd), (self.root / 'setup.lock').stat()))
            with (self.root / 'setup.lock').open('a') as other:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(env['CUDA_HOME'], '/custom/cuda')
            self.assertEqual(stage.parent, self.root)
            self.assertEqual(env['GIT_ALLOW_PROTOCOL'], 'https')
            for name in ('HF_TOKEN', 'GITHUB_TOKEN', 'HTTPS_PROXY', 'RUSTFLAGS'):
                self.assertNotIn(name, env)
            if command[0] == 'git':
                return
            self.assertEqual(tuple(command), (stage / 'rust/bin/cargo', 'build', '--locked', '--release',
                                             '--manifest-path', 'flare-cli/Cargo.toml', '--bin', 'flare'))
            self.assertEqual(options['cwd'], stage / 'hyperflare')
            self.provide_vision_runtime(Path(env['CARGO_TARGET_DIR']) / 'release/flare')

        actual_run = subprocess.run

        def command(*args, **kwargs):
            if os.fspath(args[0][0]).endswith('/flare'):
                return actual_run(*args, **kwargs)
            return run(*args, **kwargs)

        self.rust.side_effect = None
        with (patch.dict(os.environ, dict(CUDA_HOME='/custom/cuda', HF_TOKEN='not-forwarded',
                                         GITHUB_TOKEN='not-forwarded', HTTPS_PROXY='not-forwarded',
                                         RUSTFLAGS='not-forwarded')),
              patch.object(setup.subprocess, 'run', side_effect=command) as commands):
            setup.ensure(self.root, 'runtime-0.7.9-vision', offline=False)
        git = [args[0] for args, _ in commands.call_args_list if args[0][0] == 'git']
        revision = '94820e10a32ce33f981276e3a321e67b62901800'
        fetch, = (args for args in git if 'fetch' in args)
        self.assertEqual(fetch[-2:], ('https://github.com/NVIDIA/hyperflare-inference.git', revision))
        checkout, = (args for args in git if 'checkout' in args)
        self.assertEqual(checkout[-2:], ('--detach', revision))
        self.assertEqual([Path(args[-1]).name for args in git if 'apply' in args],
                         ['hyperflare-vision-embeddings.patch', 'hyperflare-multi-vision.patch',
                          'hyperflare-retention.patch', 'hyperflare-pr1266-shared-snapshot-pages.patch',
                          'hyperflare-pr1288-speculative-occupancy-costs.patch',
                          'hyperflare-pr1320-vision-slot-release.patch',
                          'hyperflare-pr1270-divergence-checkpoints.patch',
                          'hyperflare-pr1377-host-page-size.patch',
                          'hyperflare-qwen-required-tool-entry.patch'])

    def test_vision_runtime_refuses_modified_patches_before_native_setup(self):
        vision_patches = tuple(setup._VISION_PATCHES)
        for name in vision_patches:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                project = Path(root)
                patches = project / 'patches'
                patches.mkdir()
                for path in vision_patches:
                    payload = b'modified' if path == name else (setup.PROJECT / 'patches' / path).read_bytes()
                    (patches / path).write_bytes(payload)
                with patch.object(setup, 'PROJECT', project):
                    with self.assertRaisesRegex(RuntimeError, f'{name}: SHA-256 mismatch'):
                        setup.ensure(self.root, 'runtime-0.7.9-vision', offline=False)
        self.prereqs.assert_not_called()

    def test_vision_runtime_retry_reclaims_an_interrupted_build(self):
        component = 'runtime-0.7.9-vision'

        def interrupt(stage, lock_fd):
            (stage / 'partial').touch()
            raise KeyboardInterrupt

        with patch.object(setup, 'build_vision_runtime', side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                setup.ensure(self.root, component, offline=False)
        self.assertFalse((self.root / 'flare-0.7.10-vision-3').exists())
        stage, = self.root.glob('build-*')
        unrelated = self.root / 'build-external'
        unrelated.mkdir()
        with patch.object(setup, 'build_vision_runtime',
                          side_effect=lambda stage, fd: self.provide_vision_runtime(stage / 'flare', version='0.7.10')):
            setup.ensure(self.root, component, offline=False)
        self.assertFalse(stage.exists())
        self.assertTrue(unrelated.is_dir())
        setup.ensure(self.root, component, offline=True)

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
