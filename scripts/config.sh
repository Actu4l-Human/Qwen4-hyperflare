# Shared by start, stop and preparation. Read .env as literal data, not shell code.
umask 077
log() { printf '[%s] %s\n' "${0##*/}" "$*"; }
die() { printf '[%s] ERROR: %s\n' "${0##*/}" "$*" >&2; exit 1; }

if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n $_line ]]; do
    [[ $_line =~ ^[[:space:]]*(#|$) ]] && continue
    [[ $_line =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z_0-9]*)=(.*)$ ]] || die 'invalid .env line; use NAME=value'
    _key=${BASH_REMATCH[2]} _value=${BASH_REMATCH[3]}
    case $_key in
      STATE_DIR|DRY_RUN|STOP_TIMEOUT) ;;
      *)
        [[ ${1:-} != stop ]] || continue
        case $_key in
          HOST|PORT|SERVED_NAME|CONTEXT|PARALLEL|DFLASH_IMAGE_SLOTS|FLARE_BIN|IGNITION_BIN|FLARE_CORE|FLARE_PROFILE|FLARE_TRUST_STORE|FLARE_PUBLISHER_KEYS|FLARE_API_KEY_FILE|HF_CACHE|HF_TOKEN|HF_HUB_OFFLINE|CUDA_HOME|PREPARE|FOREGROUND|WAIT_TIMEOUT|INSPECT_TIMEOUT) ;;
          *) die "unsupported .env option $_key; see .env.example for Hyperflare settings" ;;
        esac ;;
    esac
    if [[ $_value =~ ^\"([^\"]*)\"([[:space:]]+#.*)?[[:space:]]*$ || $_value =~ ^\'([^\']*)\'([[:space:]]+#.*)?[[:space:]]*$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%[[:space:]]\#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -v $_key ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# Prefer the Spark OS interpreter even inside a different activated environment.
launcher_python=python3
if [[ -x /usr/bin/python3.12 ]]; then launcher_python=/usr/bin/python3.12; fi
export STATE_DIR=${STATE_DIR-${XDG_STATE_HOME:-$HOME/.local/state}/qwen4-hyperflare}
export DRY_RUN=${DRY_RUN-0}
[[ $STATE_DIR == /* ]] || die 'STATE_DIR must be an absolute path'
[[ $DRY_RUN == 0 || $DRY_RUN == 1 ]] || die 'DRY_RUN must be 0 or 1'
[[ ${1:-} != stop ]] || return 0

export PINNED_MODEL=nokeepai/Qwen4-35B-A3B-Unbound-NVFP4
export PINNED_REVISION=2925ce097da1f7840a408eb57cc64f5460ef07f2
export HF_CACHE=${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}
# Don't pick up a different release or an unpatched exporter from another shell.
export QWEN4_TOOLS="$PWD/work/spark-0.7.5"
case ${HF_HUB_OFFLINE:-0} in
  1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) export HF_HUB_OFFLINE=1 ;;
  0|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo]|[Oo][Ff][Ff]) export HF_HUB_OFFLINE=0 ;;
  *) die 'HF_HUB_OFFLINE must be 0 or 1' ;;
esac
[[ -z ${CUDA_HOME:-} || $CUDA_HOME == /* ]] || die 'CUDA_HOME must be an absolute path'
export PARALLEL=${PARALLEL:-1}
export FLARE_PROFILE=${FLARE_PROFILE:-mtp}
case $FLARE_PROFILE in
  mtp) export CORE_MARKER="$STATE_DIR/core.path" ;;
  dflash2|dflash2-mxfp8)
    export DFLASH_IMAGE_SLOTS=${DFLASH_IMAGE_SLOTS:-1}
    [[ $DFLASH_IMAGE_SLOTS =~ ^[1-8]$ ]] || die 'DFLASH_IMAGE_SLOTS must be 1–8'
    export CORE_MARKER="$STATE_DIR/core-$FLARE_PROFILE.path"
    # A different encoder capacity needs its own export. Preserve the original
    # marker so an existing one-slot core remains available without rebuilding.
    export BATCH_CORE_MARKER="$STATE_DIR/core-$FLARE_PROFILE-batch.path"
    if [[ $DFLASH_IMAGE_SLOTS != 1 ]]; then
      BATCH_CORE_MARKER="$STATE_DIR/core-$FLARE_PROFILE-batch-images$DFLASH_IMAGE_SLOTS.path"
    fi ;;
  *) die 'FLARE_PROFILE must be mtp, dflash2 or dflash2-mxfp8' ;;
esac
[[ $HF_CACHE == /* ]] || die 'HF_CACHE must be an absolute path'
[[ $PARALLEL =~ ^[1-8]$ ]] || die 'PARALLEL must be 1–8'
[[ ${MODEL_ID:-$PINNED_MODEL} == "$PINNED_MODEL" && ${MODEL_REVISION:-$PINNED_REVISION} == "$PINNED_REVISION" ]] ||
  die 'checkpoint overrides are not supported; unset MODEL_ID and MODEL_REVISION'
