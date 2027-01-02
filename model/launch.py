"""Qwen4 launch checks and Flare options."""

from stack import LaunchError


_ATTACHMENT_FLAG = '--vision-attachment-cache-entries'


def configure(args, env):
    if env['PREFILL_CHUNK_SIZE'] == '512' and args.parallel != 1:
        raise LaunchError('the 512-row reference requires PARALLEL=1')
    if env.get('PACKED_PREFILL') == '1' and args.parallel == 1:
        raise LaunchError('PACKED_PREFILL requires PARALLEL >= 2')
    args.parallel_draft = env['FLARE_PROFILE'] != 'mtp'
    args.batch = args.parallel_draft and args.parallel > 1
    if env.get('QWEN4_AUTO_VISION') == '1' and (args.parallel == 1 or args.core):
        # Also pass the resolved choice to prepare.sh, which re-reads .env.
        env.update(VISION_MULTI_IMAGE='0', VISION_EMBEDDING_CACHE_ENTRIES='0')
        env.pop('FLARE_VISION_PACK_PAIRS', None)
    args.attachments = env.get('VISION_MULTI_IMAGE') == '1'
    # Kernel-only patches have no upstream reproduction flag. A manual path
    # cannot establish which implementation produced it; use its own marker.
    if args.core and env.get('DFLASH_DRAFTER') == 'dspine2' and env.get('QWEN4_AUTO_DRAFTER') != '1':
        raise LaunchError('DSpine2 requires a managed export; unset FLARE_CORE and omit --core')
    if args.core and env.get('QWEN4_EXPERIMENT', 'stock') != 'stock':
        raise LaunchError('kernel experiments require a separate managed export; unset FLARE_CORE and omit --core')
    args.vision_rows = env.get('VISION_EMBEDDING_CACHE_ENTRIES', '0')
    args.trace = env.get('FLARE_QWEN4_DRAFT_TRACE')
    args.replay = env.get('FLARE_QWEN4_GDN_REPLAY') == '1'
    if args.trace and args.managed:
        raise LaunchError('FLARE_QWEN4_DRAFT_TRACE requires a FLARE_BIN built from the selected release '
                          'with the draft trace patch')
    if args.trace and args.host != '127.0.0.1':
        raise LaunchError('draft tracing requires a trusted loopback service')


def required_flags(args, env) -> dict[str, str]:
    if args.vision_rows != '0':
        return {_ATTACHMENT_FLAG: 'VISION_EMBEDDING_CACHE_ENTRIES'}
    return {}


def check_help(args, env, help_text: bytes):
    if args.trace and b'qwen4-draft-v1:' not in help_text:
        raise LaunchError('FLARE_BIN does not support FLARE_QWEN4_DRAFT_TRACE; build the hybrid-draft patch')
    if args.trace and 'DFLASH_DRAFT_SCALE' in env and b'qwen4_draft_v2' not in help_text:
        raise LaunchError('scaled confidence traces require the adaptive-draft runtime patch')


def run_command(args, env, run: list[str]) -> list[str]:
    if args.parallel_draft:
        after_limit = run.index('--kv-cache-limit', 2) + 2
        options = ['--embedding-table-storage', 'ram']
        if not args.disk_gib:
            options.extend(['--prefix-cache-memory', '0', '--prefix-cache-disk-limit', '0'])
        run[after_limit:after_limit] = options
    if args.vision_rows != '0':
        before_local = next((i for i, arg in enumerate(run) if i > 1 and arg in ('--offline', '--api-key-file')),
                            len(run))
        run[before_local:before_local] = [_ATTACHMENT_FLAG, args.vision_rows]
    return run


def check_core(args, env, report: dict):
    # An old explicit core overrides the marker. Do not silently serve it
    # under a new target's name, even when SERVED_NAME is a custom alias.
    if env['QWEN4_TARGET'] != 'unbound':
        target = env['PINNED_MODEL'].replace('/', '-')
        suffix = f"-{env['QWEN4_TARGET']}-{env['ADAPTER_REVISION']}" if 'ADAPTER_REPO' in env else ''
        expected = f"{target}-{env['PINNED_REVISION']}{suffix}-ple-{env['PLE_DTYPE']}"
        if report['model'].get('model_id') != expected:
            raise LaunchError('core does not match QWEN4_TARGET and PLE_DTYPE; '
                              'unset FLARE_CORE or select the matching export')
    preparation = report.get('preparation')
    flags = preparation.get('reproduction_args') if isinstance(preparation, dict) else None
    if not args.trace and isinstance(flags, list) and '--dflash2-draft-trace' in flags:
        raise LaunchError('trace-only core; set FLARE_QWEN4_DRAFT_TRACE with its patched runtime or use a normal core')
    if isinstance(flags, list) and args.vision_rows == '0' and _ATTACHMENT_FLAG in flags:
        raise LaunchError('attachment cache core requires VISION_MULTI_IMAGE=1 and matching VISION_EMBEDDING_CACHE_ENTRIES')
    scale = env.get('DFLASH_DRAFT_SCALE')
    if args.vision_rows != '0' or args.trace or args.replay or scale or env.get('DFLASH_HYBRID', 'off') != 'off':
        if not isinstance(flags, list):
            raise LaunchError('missing core preparation metadata for experimental options')
        for flag, value in ((_ATTACHMENT_FLAG, args.vision_rows),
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


def settings(args, env) -> dict:
    if args.attachments:
        return {'vision_pack_pairs': env['FLARE_VISION_PACK_PAIRS']}
    return {}


def check_reuse(args, env, recorded: dict):
    if args.trace:
        raise LaunchError('start a fresh process for each trace run; use ./start.sh restart')
    if args.attachments and recorded.get('vision_pack_pairs') != env['FLARE_VISION_PACK_PAIRS']:
        raise LaunchError('different image packing settings; use ./start.sh restart')


def dry_run_lines(args, env) -> list[str]:
    if args.attachments:
        return [f"Vision attachment cache: {args.vision_rows} entries, "
                f"FLARE_VISION_PACK_PAIRS={env['FLARE_VISION_PACK_PAIRS']}"]
    return []
