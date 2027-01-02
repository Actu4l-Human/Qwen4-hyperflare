"""Offline failure and recovery cases for the project-local installer."""
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import stack
import toolchain as setup

DEFAULT_EXPORTER = 'exporter-0.8.1-multi-vision-r2'
DRAFTER_EXPORTER = 'exporter-0.8.1-multi-vision-drafters-r2'
DSPINE2_EXPORTER = 'exporter-0.8.1-dspine2-r2'
DSPINE2_PATCH = 'model/patches/hyperflare-qwen4-dspine2.patch'
RUNTIME = 'runtime-0.8.1-vision'
RUNTIME_DIR = stack.runtime('0.8.1').directory


class SetupTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'work' / 'spark'
        self.root.parent.mkdir(mode=0o700)
        self.enterContext(patch.object(setup, 'check_host'))
        self.prereqs = self.enterContext(patch.object(setup, 'ensure_prerequisites'))
        self.build = self.enterContext(patch.object(setup, 'build_exporter'))
        self.rust = self.enterContext(patch.object(setup, 'install_rust',
                                                   side_effect=AssertionError('unexpected Rust download')))

    def test_offline_missing_tools_never_prompt_or_download(self):
        for component in (*stack.runtimes(), *stack.exporters()):
            with self.subTest(component=component), self.assertRaisesRegex(RuntimeError, 'HF_HUB_OFFLINE'):
                setup.ensure(self.root, component, offline=True)
        self.prereqs.assert_not_called()
        self.rust.assert_not_called()
        self.build.assert_not_called()

    def test_dspine2_requires_a_matching_patch_even_when_the_exporter_exists(self):
        self.provide_exporter(self.root / DSPINE2_EXPORTER, None, None)
        project = Path(self.enterContext(tempfile.TemporaryDirectory()))
        recipe = project / DSPINE2_PATCH
        recipe.parent.mkdir(parents=True)
        recipe.write_bytes(b'modified recipe patch')
        with patch.object(setup, 'PROJECT', project):
            for digest, message in (('', 'not pinned'), ('0' * 64, 'SHA-256 mismatch')):
                inputs = stack.inputs() | {DSPINE2_PATCH: digest}
                with self.subTest(digest=digest), patch.object(stack, 'inputs', return_value=inputs):
                    with self.assertRaisesRegex(RuntimeError, message):
                        setup.ensure(self.root, DSPINE2_EXPORTER, offline=True)
        self.prereqs.assert_not_called()
        self.build.assert_not_called()

    @staticmethod
    def provide_exporter(stage, lock_fd, component):
        binaries = stage / 'venv/bin'
        binaries.mkdir(parents=True)
        lock = stage / 'hyperflare/uv.lock'
        if not lock.exists():
            lock.parent.mkdir(exist_ok=True)
            lock.write_bytes((setup.PROJECT / stack.get()['exporter']['lock']).read_bytes())
        for name in ('hf', 'ignition', 'python'):
            (binaries / name).symlink_to('/bin/true')

    def test_exporter_with_stale_dependencies_must_be_moved_aside(self):
        self.build.side_effect = self.provide_exporter
        setup.ensure(self.root, DEFAULT_EXPORTER, offline=False)
        target = self.root / DEFAULT_EXPORTER
        installed = target / 'hyperflare/uv.lock'
        installed.write_bytes(b'old dependencies')
        for offline in (True, False):
            with self.subTest(offline=offline), self.assertRaisesRegex(RuntimeError, 'move .* aside'):
                setup.ensure(self.root, DEFAULT_EXPORTER, offline=offline)
        self.assertEqual(installed.read_bytes(), b'old dependencies')
        installed.unlink()
        with self.assertRaisesRegex(RuntimeError, 'move .* aside'):
            setup.ensure(self.root, DEFAULT_EXPORTER, offline=True)
        self.assertEqual(self.build.call_count, 1)

    def test_exporter_whose_interpreter_was_removed_is_not_reused(self):
        self.build.side_effect = self.provide_exporter
        setup.ensure(self.root, DEFAULT_EXPORTER, offline=False)
        python = self.root / DEFAULT_EXPORTER / 'venv/bin/python'
        python.unlink()
        python.symlink_to(self.root / 'removed-by-os-upgrade/python3.12')
        with self.assertRaisesRegex(RuntimeError, rf'incomplete installation: move .*{DEFAULT_EXPORTER} aside'):
            setup.ensure(self.root, DEFAULT_EXPORTER, offline=False)
        self.assertEqual(self.build.call_count, 1)

    def test_build_failure_cannot_publish_an_incomplete_environment(self):
        def build(stage, lock_fd, component):
            self.provide_exporter(stage, lock_fd, component)
            if not complete:
                raise RuntimeError('failed build')

        self.build.side_effect = build
        complete = False
        with self.assertRaisesRegex(RuntimeError, 'failed build'):
            setup.ensure(self.root, DEFAULT_EXPORTER, offline=False)
        self.assertFalse((self.root / DEFAULT_EXPORTER).exists())
        complete = True
        setup.ensure(self.root, DEFAULT_EXPORTER, offline=False)
        setup.ensure(self.root, DEFAULT_EXPORTER, offline=True)
        self.assertEqual(self.build.call_count, 2)
        self.assertTrue((self.root / DEFAULT_EXPORTER / 'venv/bin/ignition').is_file())
        self.assertTrue((self.root / DEFAULT_EXPORTER / 'venv/bin/hf').is_file())
        self.rust.assert_not_called()

    def test_alternative_drafter_exporter_never_replaces_or_reuses_the_default(self):
        self.build.side_effect = self.provide_exporter
        setup.ensure(self.root, DEFAULT_EXPORTER, offline=False)
        stock = (self.root / DEFAULT_EXPORTER).resolve()
        with self.assertRaisesRegex(RuntimeError, 'HF_HUB_OFFLINE'):
            setup.ensure(self.root, DRAFTER_EXPORTER, offline=True)
        setup.ensure(self.root, DRAFTER_EXPORTER, offline=False)
        self.assertNotEqual((self.root / DRAFTER_EXPORTER).resolve(), stock)
        self.assertEqual((self.root / DEFAULT_EXPORTER).resolve(), stock)
        setup.ensure(self.root, DRAFTER_EXPORTER, offline=True)
        self.assertEqual(self.build.call_count, 2)

    def test_retry_reclaims_only_its_interrupted_builds(self):
        def interrupt(stage, lock_fd, component):
            (stage / 'partial').write_bytes(b'incomplete')
            os.kill(os.getpid(), sig)

        self.build.side_effect = self.provide_exporter
        setup.ensure(self.root, DEFAULT_EXPORTER, offline=False)
        previous = self.root / 'previous'
        (self.root / DEFAULT_EXPORTER).rename(previous)
        unrelated = self.root / 'build-other'
        unrelated.mkdir()
        (unrelated / 'keep').touch()
        for sig in (signal.SIGHUP, signal.SIGKILL):
            pid = os.fork()
            if pid == 0:
                try:
                    signal.signal(signal.SIGHUP, signal.SIG_DFL)
                    self.build.side_effect = interrupt
                    setup.ensure(self.root, DEFAULT_EXPORTER, offline=False)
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
        setup.ensure(self.root, DEFAULT_EXPORTER, offline=False)
        self.assertFalse(stages[0].exists())
        self.assertTrue((outside / 'partial').is_file())
        self.assertTrue((unrelated / 'keep').exists())
        self.assertTrue((previous / 'venv/bin/ignition').is_file())
        self.assertTrue((self.root / DEFAULT_EXPORTER / 'venv/bin/ignition').is_file())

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
        def build(stage, lock_fd, runtime):
            (stage / 'scratch').touch()
            return self.provide_vision_runtime(stage / 'flare', version=runtime.release)

        component = 'runtime-0.8.1-vision'
        with patch.object(setup, 'build_runtime', side_effect=build):
            setup.ensure(self.root, component, offline=False)
        target = self.root / RUNTIME_DIR
        self.assertEqual(sorted(p.name for p in target.iterdir()), ['flare'])
        self.assertEqual(list(self.root.glob('build-*')), [])
        with patch.object(setup, 'build_runtime', side_effect=AssertionError('offline build')):
            setup.ensure(self.root, component, offline=True)
        self.prereqs.assert_called_once()
        self.rust.assert_not_called()
        self.build.assert_not_called()

    def test_vision_runtime_rejects_incompatible_or_damaged_installations(self):
        self.root.mkdir(mode=0o700)
        target = self.root / RUNTIME_DIR / 'flare'
        cases = (
            {'version': '0.7.5'},
            {'version': '0.7.11'},
            {'version': '0.8.0'},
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
                with self.assertRaisesRegex(RuntimeError, f'move .*{RUNTIME_DIR} aside'):
                    setup.ensure(self.root, 'runtime-0.8.1-vision', offline=True)
                self.assertEqual(target.read_bytes(), before)
        self.prereqs.assert_not_called()
        self.rust.assert_not_called()

    def test_vision_runtime_does_not_publish_a_failed_or_incompatible_build(self):
        self.root.mkdir(mode=0o700)
        previous = self.provide_vision_runtime(self.root / 'flare/flare', version='0.7.5')
        unmanaged = self.provide_vision_runtime(self.root / 'flare-0.7.9/flare', version='0.7.9')
        before = (previous.read_bytes(), unmanaged.read_bytes())
        component = 'runtime-0.8.1-vision'
        target = self.root / RUNTIME_DIR

        def build(stage, lock_fd, runtime):
            binary = self.provide_vision_runtime(stage / 'flare', vision='--vision-embedding-cache-entries')
            if command_fails:
                raise subprocess.CalledProcessError(1, ['cargo', 'build'])
            return binary

        with patch.object(setup, 'build_runtime', side_effect=build):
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
        self.assertEqual((previous.read_bytes(), unmanaged.read_bytes()), before)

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
            setup.ensure(self.root, 'runtime-0.8.1-vision', offline=False)
        git = [args[0] for args, _ in commands.call_args_list if args[0][0] == 'git']
        revision = '457614a194095dfdf84c45a8c4ce35e99d798cc6'
        fetch, = (args for args in git if 'fetch' in args)
        self.assertEqual(fetch[-2:], ('https://github.com/NVIDIA/hyperflare-inference.git', revision))
        checkout, = (args for args in git if 'checkout' in args)
        self.assertEqual(checkout[-2:], ('--detach', revision))
        self.assertEqual([Path(args[-1]).name for args in git if 'apply' in args],
                         ['hyperflare-vision-embeddings.patch', 'hyperflare-multi-vision.patch',
                          'hyperflare-retention.patch',
                          'hyperflare-pr1288-speculative-occupancy-costs.patch',
                          'hyperflare-pr1270-divergence-checkpoints.patch',
                          'hyperflare-qwen-required-tool-entry.patch',
                          'hyperflare-pr1352-chunk-end-checkpoints.patch'])

    def test_prefix_installation_is_separate_verified_and_offline_reusable(self):
        prefix = stack.runtime('0.8.1', coalesce=True)
        ordinary = self.provide_vision_runtime(self.root / RUNTIME_DIR / 'flare')
        self.root.chmod(0o700)
        original = ordinary.read_bytes()
        with self.assertRaisesRegex(RuntimeError, 'HF_HUB_OFFLINE'):
            setup.ensure(self.root, prefix.component, offline=True)

        def build(stage, lock_fd, runtime):
            self.assertEqual(runtime.patches[:-1], stack.runtime('0.8.1').patches)
            self.assertEqual((stage / 'hyperflare-prefix-coalesce.patch').read_bytes(),
                             (setup.PROJECT / 'patches/hyperflare-prefix-coalesce.patch').read_bytes())
            return self.provide_vision_runtime(stage / 'flare', scheduler=flags)

        with patch.object(setup, 'build_runtime', side_effect=build):
            flags = '--scheduler-policy'
            with self.assertRaisesRegex(RuntimeError, 'scheduler-prefix-coalesce'):
                setup.ensure(self.root, prefix.component, offline=False)
            self.assertFalse((self.root / prefix.directory).exists())
            flags += ' <MODE>\n      --scheduler-prefix-coalesce-max-wait-ms'
            setup.ensure(self.root, prefix.component, offline=False)
        setup.ensure(self.root, prefix.component, offline=True)
        self.assertTrue((self.root / prefix.directory / 'flare').is_file())
        self.assertEqual(ordinary.read_bytes(), original)
        self.provide_vision_runtime(self.root / prefix.directory / 'flare')
        with self.assertRaisesRegex(RuntimeError, 'scheduler-prefix-coalesce'):
            setup.ensure(self.root, prefix.component, offline=True)

    def test_vision_runtime_refuses_modified_patches_before_native_setup(self):
        for runtime in stack.runtimes().values():
            self.check_modified_patch(runtime)

    def check_modified_patch(self, runtime):
        vision_patches = [path for path, _ in runtime.patches]
        for name in vision_patches:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                project = Path(root)
                for path in vision_patches:
                    payload = b'modified' if path == name else (setup.PROJECT / path).read_bytes()
                    (project / path).parent.mkdir(parents=True, exist_ok=True)
                    (project / path).write_bytes(payload)
                with patch.object(setup, 'PROJECT', project):
                    with self.assertRaisesRegex(RuntimeError, f'{name}: SHA-256 mismatch'):
                        setup.ensure(self.root, runtime.component, offline=False)
        self.prereqs.assert_not_called()

    def test_vision_runtime_retry_reclaims_an_interrupted_build(self):
        component = 'runtime-0.8.1-vision'

        def interrupt(stage, lock_fd, runtime):
            (stage / 'partial').touch()
            raise KeyboardInterrupt

        with patch.object(setup, 'build_runtime', side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                setup.ensure(self.root, component, offline=False)
        self.assertFalse((self.root / RUNTIME_DIR).exists())
        stage, = self.root.glob('build-*')
        unrelated = self.root / 'build-external'
        unrelated.mkdir()
        with patch.object(setup, 'build_runtime',
                          side_effect=lambda stage, fd, runtime: self.provide_vision_runtime(stage / 'flare', version=runtime.release)):
            setup.ensure(self.root, component, offline=False)
        self.assertFalse(stage.exists())
        self.assertTrue(unrelated.is_dir())
        setup.ensure(self.root, component, offline=True)

    def test_different_state_directories_cannot_race_on_shared_tools(self):
        self.root.mkdir(mode=0o700)
        with (self.root / 'setup.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, 'already running'):
                setup.ensure(self.root, RUNTIME, offline=False)
        self.rust.assert_not_called()

    def test_shared_writable_install_root_is_not_used(self):
        self.root.mkdir()
        self.root.chmod(0o777)
        with self.assertRaisesRegex(RuntimeError, 'private'):
            setup.ensure(self.root, RUNTIME, offline=False)
        self.rust.assert_not_called()

    def test_group_writable_work_directory_explains_how_to_secure_it(self):
        self.root.parent.chmod(0o775)
        with self.assertRaisesRegex(RuntimeError, 'chmod go-w work'):
            setup.ensure(self.root, RUNTIME, offline=False)
        self.assertFalse(self.root.exists())
        self.rust.assert_not_called()

    def test_locally_modified_patch_blocks_build_before_downloading(self):
        project = self.root.parent.parent
        for name in stack.inputs():
            path = project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == 'patches/hyperflare-prepare-deps.patch':
                path.write_bytes(b'not the pinned patch')
            else:
                path.symlink_to(setup.PROJECT / name)
        with patch.object(setup, 'PROJECT', project):
            with self.assertRaisesRegex(RuntimeError, 'SHA-256'):
                setup.ensure(self.root, DEFAULT_EXPORTER, offline=False)
        self.prereqs.assert_not_called()
        self.build.assert_not_called()


class ReleaseSetupTest(unittest.TestCase):
    def setUp(self):
        self.checkout = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.checkout / stack.get()['tools_dir']
        self.enterContext(patch.object(setup, 'check_host'))
        self.enterContext(patch.object(setup, 'ensure_prerequisites'))
        self.enterContext(patch.object(setup, 'install_build_tools'))
        self.enterContext(patch.object(setup, 'install_rust'))

    def test_shell_and_installer_release_pins_agree(self):
        config = setup.PROJECT / 'scripts/config.sh'
        (self.checkout / 'tools').mkdir()
        (self.checkout / 'tools/stack.py').symlink_to(setup.PROJECT / 'tools/stack.py')
        (self.checkout / 'model').symlink_to(setup.PROJECT / 'model')
        releases = subprocess.check_output(
            ['bash', '-euc', 'source "$1" start; printf "%s\\n" "$stack_latest" $stack_releases',
             'bash', str(config)], cwd=self.checkout, env={'HOME': str(self.checkout), 'PATH': os.defpath}, text=True,
        ).splitlines()
        latest, *pinned = releases
        self.assertEqual(pinned, ['0.8.1'])
        self.assertEqual(latest, stack.get()['latest'])
        self.assertCountEqual(pinned, stack.releases())

    def test_all_pinned_exporter_inputs_exist_and_match_their_digests(self):
        for name, digest in stack.inputs().items():
            with self.subTest(name=name):
                path = setup.PROJECT / name
                self.assertTrue(path.is_file(), path)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

    def test_exporter_installs_from_release_pins_with_the_ordered_variant_stack(self):
        ignition_patches = ('hyperflare-prepare-deps.patch', 'hyperflare-no-gpu-kv-codec.patch',
                            'hyperflare-forward-cache-python.patch')

        def build_command(command, *, cwd, **options):
            if command[:3] == ('git', 'init', '-q'):
                (cwd / command[3]).mkdir()
            if command[1:2] == ('sync',):
                SetupTest.provide_exporter(cwd, None, None)

        for release, (runtime_rev, recipes_rev) in stack.releases().items():
            self.assertEqual(recipes_rev, '4e9beaa91ce0af0892a8ff8f0794dcf947c8d864')
            for variant, recipe_patches in stack.get()['exporter']['variants'].items():
                with self.subTest(release=release, variant=variant):
                    component = f'exporter-{release}-{variant}'
                    with self.assertRaises(ValueError):
                        setup.ensure(self.root, component.removesuffix('-r2'), offline=True)
                    with patch.object(setup.subprocess, 'run', side_effect=build_command) as run:
                        setup.ensure(self.root, component, offline=False)
                        commands = [args[0] for args, _ in run.call_args_list]
                        run.reset_mock()
                        setup.ensure(self.root, component, offline=True)
                        run.assert_not_called()
                    self.assertTrue((self.root / component / 'venv/bin/ignition').is_file())
                    fetches = [(cmd[2], *cmd[-2:]) for cmd in commands if cmd[:2] == ('git', '-C') and cmd[3] == 'fetch']
                    self.assertEqual(fetches, [
                        ('hyperflare', 'https://github.com/NVIDIA/hyperflare-inference.git', runtime_rev),
                        ('recipes', 'https://github.com/local-inference-lab/hyperflare-recipes.git', recipes_rev),
                    ])
                    applied = [(cmd[2], Path(cmd[-1]).name) for cmd in commands if cmd[:2] == ('git', '-C') and cmd[3] == 'apply']
                    self.assertEqual(applied, [('hyperflare', p) for p in ignition_patches] +
                                     [('recipes', Path(p).name) for p in recipe_patches])

    def test_first_failed_patch_aborts_build_without_publishing_tools(self):
        for component, directory, patch_name in (
            (DEFAULT_EXPORTER, DEFAULT_EXPORTER, 'hyperflare-qwen4-079-base.patch'),
            (RUNTIME, RUNTIME_DIR, 'hyperflare-vision-embeddings.patch'),
        ):
            with self.subTest(component=component):
                def reject_patch(command, **options):
                    if command[:2] == ('git', '-C') and command[3] == 'apply' and Path(command[-1]).name == patch_name:
                        raise subprocess.CalledProcessError(1, command)

                with patch.object(setup.subprocess, 'run', side_effect=reject_patch) as run:
                    with self.assertRaises(subprocess.CalledProcessError) as failure:
                        setup.ensure(self.root, component, offline=False)
                self.assertEqual(run.call_args.args[0], failure.exception.cmd)
                self.assertEqual(Path(failure.exception.cmd[-1]).name, patch_name)
                self.assertFalse((self.root / directory).exists())
                self.assertEqual(list(self.root.glob('build-*')), [])
