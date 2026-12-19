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
          FLARE_PRESET|FLARE_VERSION|FLARE_SCHEDULER_POLICY|QWEN4_TARGET|PLE_DTYPE|PREFILL_KERNELS) ;;
          DFLASH_IMAGE_SLOTS|DFLASH_ALPHA|DFLASH_DRAFTER|PREFILL_CHUNK_SIZE|B12X_DYNAMIC_DETERMINISTIC_OUTPUT) ;;
          PACKED_PREFILL|KV_CACHE_FORMAT|PREFIX_COALESCE_MS|B12X_PROFILE|SCHEDULER_COST_CACHE) ;;
          HOST|PORT|SERVED_NAME|CONTEXT|PARALLEL|FLARE_BIN|IGNITION_BIN|FLARE_CORE|FLARE_PROFILE|FLARE_TRUST_STORE|FLARE_PUBLISHER_KEYS|FLARE_API_KEY_FILE|HF_CACHE|HF_TOKEN|HF_HUB_OFFLINE|CUDA_HOME|PREPARE|FOREGROUND|WAIT_TIMEOUT|INSPECT_TIMEOUT) ;;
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

# The runtime-only preset is resolved after parsing start.sh's CLI. Keep an
# omitted version distinguishable from an explicit, incompatible release pin.
case ${FLARE_VERSION:-} in ''|0.7.5|0.7.7) ;; *) die 'FLARE_VERSION must be 0.7.5 or 0.7.7' ;; esac
export QWEN4_TARGET=${QWEN4_TARGET:-unbound}
case $QWEN4_TARGET in
  unbound)
    export PINNED_MODEL=nokeepai/Qwen4-35B-A3B-Unbound-NVFP4
    export PINNED_REVISION=2925ce097da1f7840a408eb57cc64f5460ef07f2
    [[ ${PLE_DTYPE:-fp8} == fp8 ]] || die 'Unbound ships an FP8 embedding table; unset PLE_DTYPE'
    export PLE_DTYPE=fp8 ;;
  chiseled)
    export PINNED_MODEL=WarCollarIndustries/Qwen4-35B-A3B-Chiseled-NVFP4
    export PINNED_REVISION=ade21818ea2487f9bd35a4e44319e41ca0474487 ;;
  swift)
    export PINNED_MODEL=ukisai/Swift-Qwen4-35B-A3B
    export PINNED_REVISION=1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f ;;
  *) die 'QWEN4_TARGET must be unbound, chiseled or swift' ;;
esac
export PLE_DTYPE=${PLE_DTYPE:-bf16}
[[ $PLE_DTYPE == bf16 || $PLE_DTYPE == fp8 ]] || die 'PLE_DTYPE must be bf16 or fp8'
export PREFILL_KERNELS=${PREFILL_KERNELS:-stock}
case $PREFILL_KERNELS in
  stock|hc|accurate|accurate-hc) ;;
  *) die 'PREFILL_KERNELS must be stock, hc, accurate or accurate-hc' ;;
esac
export HF_CACHE=${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}
# Don't pick up a different release or an unpatched exporter from another shell.
export QWEN4_TOOLS="$PWD/work/spark-0.7.5"
case ${HF_HUB_OFFLINE:-0} in
  1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) export HF_HUB_OFFLINE=1 ;;
  0|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo]|[Oo][Ff][Ff]) export HF_HUB_OFFLINE=0 ;;
  *) die 'HF_HUB_OFFLINE must be 0 or 1' ;;
esac
[[ -z ${CUDA_HOME:-} || $CUDA_HOME == /* ]] || die 'CUDA_HOME must be an absolute path'
export FLARE_PROFILE=${FLARE_PROFILE:-dflash2-mxfp8}
export PREFILL_CHUNK_SIZE=${PREFILL_CHUNK_SIZE:-4096}
export KV_CACHE_FORMAT=${KV_CACHE_FORMAT:-fp8}
export B12X_PROFILE=${B12X_PROFILE:-pinned}

# --parallel is parsed after this file. Keep the batch choice separate from an
# explicit PACKED_PREFILL=1 so a single-lane override can use its own core.
batch_packed=${PACKED_PREFILL:-0}
if [[ $FLARE_PROFILE == dflash2-mxfp8 ]]; then
  : "${PARALLEL:=8}" "${DFLASH_IMAGE_SLOTS:=2}"
  if [[ $KV_CACHE_FORMAT == fp8 ]]; then
    : "${DFLASH_DRAFTER:=dari}"
    if [[ $B12X_PROFILE == pinned ]]; then batch_packed=${PACKED_PREFILL:-1}; fi
  fi
fi
export PARALLEL=${PARALLEL:-1}
export DFLASH_DRAFTER=${DFLASH_DRAFTER:-radixark}
export B12X_DYNAMIC_DETERMINISTIC_OUTPUT=${B12X_DYNAMIC_DETERMINISTIC_OUTPUT:-0}
case $DFLASH_DRAFTER in
  radixark|dari|agent-v1|agent-v2|agent-v3|quant-mind|blackwellboy|incoai) ;;
  *) die 'unsupported DFLASH_DRAFTER; see .env.example' ;;
esac
case $PREFILL_CHUNK_SIZE in
  4096|8192) ;;
  512)
    [[ $FLARE_PROFILE == dflash2 && $B12X_PROFILE == pinned && $KV_CACHE_FORMAT == fp8 ]] ||
      die 'the 512-row reference requires dflash2, pinned kernels and FP8 KV' ;;
  *) die 'PREFILL_CHUNK_SIZE must be 512 (reference), 4096 or 8192' ;;
esac
[[ $B12X_DYNAMIC_DETERMINISTIC_OUTPUT =~ ^[01]$ ]] || die 'B12X_DYNAMIC_DETERMINISTIC_OUTPUT must be 0 or 1'
[[ $batch_packed =~ ^[01]$ ]] || die 'PACKED_PREFILL must be 0 or 1'
case $KV_CACHE_FORMAT in
  fp8) ;;
  nvfp4_4o6kv)
    [[ $DFLASH_DRAFTER == radixark && $batch_packed == 0 ]] ||
      die 'KV_CACHE_FORMAT=nvfp4_4o6kv requires the separate RadixArk recipe without PACKED_PREFILL' ;;
  *) die 'KV_CACHE_FORMAT must be fp8 or nvfp4_4o6kv' ;;
esac
case $B12X_PROFILE in
  pinned) ;;
  qsa|gb10|gb10-tc|gb10-pipeline)
    [[ $FLARE_PROFILE == dflash2* && $batch_packed == 0 && $KV_CACHE_FORMAT == fp8 ]] ||
      die 'experimental B12X_PROFILE requires a DFlash2 profile with FP8 KV and standard prefill' ;;
  *) die 'unsupported B12X_PROFILE; see .env.example' ;;
esac
# The extended recipe includes the packing switch, new drafters and both
# embedding layouts. Never silently reuse an older exporter with the same name.
extended_exporter=
if [[ $QWEN4_TARGET != unbound || $PREFILL_KERNELS != stock || $DFLASH_DRAFTER == agent-v[23] ]]; then
  [[ $FLARE_PROFILE == dflash2* && $B12X_PROFILE == pinned && $KV_CACHE_FORMAT == fp8 ]] ||
    die 'new targets, PREFILL_KERNELS and agent-v2/v3 require DFlash2 with B12X_PROFILE=pinned and FP8 KV'
  extended_exporter=exporter-next
  if [[ $PREFILL_KERNELS != stock ]]; then extended_exporter+="-$PREFILL_KERNELS"; fi
fi
case $FLARE_PROFILE in
  mtp)
    [[ $DFLASH_DRAFTER == radixark && $PREFILL_CHUNK_SIZE == 4096 && $B12X_DYNAMIC_DETERMINISTIC_OUTPUT == 0 &&
       $batch_packed == 0 && $KV_CACHE_FORMAT == fp8 ]] ||
      die 'alternate drafters, prefill, KV and deterministic MoE options require a DFlash2 profile'
    export CORE_MARKER="$STATE_DIR/core.path" ;;
  dflash2|dflash2-head|dflash2-mxfp8|tether-mxfp8)
    if [[ $FLARE_PROFILE == tether-mxfp8 ]]; then
      [[ $DFLASH_DRAFTER == radixark && $batch_packed == 0 && $KV_CACHE_FORMAT == fp8 ]] ||
        die 'Tether uses its own drafter, standard prefill and FP8 KV'
    fi
    export DFLASH_IMAGE_SLOTS=${DFLASH_IMAGE_SLOTS:-1}
    [[ $DFLASH_IMAGE_SLOTS =~ ^[1-8]$ ]] || die 'DFLASH_IMAGE_SLOTS must be 1–8'
    # Only export-time options select a different signed core. Keep the original
    # names for existing installations and let --parallel choose the lane count.
    stem="$STATE_DIR/core"
    if [[ $QWEN4_TARGET != unbound ]]; then stem+="-$QWEN4_TARGET-$PLE_DTYPE"; fi
    stem+="-$FLARE_PROFILE"
    if [[ $DFLASH_DRAFTER != radixark ]]; then stem+="-$DFLASH_DRAFTER"; fi
    if [[ $PREFILL_KERNELS != stock ]]; then stem+="-$PREFILL_KERNELS"; fi
    if [[ $PREFILL_CHUNK_SIZE != 4096 ]]; then stem+="-p$PREFILL_CHUNK_SIZE"; fi
    if [[ $KV_CACHE_FORMAT != fp8 ]]; then stem+="-kv4"; fi
    if [[ $B12X_PROFILE != pinned ]]; then stem+="-b12x-$B12X_PROFILE"; fi
    if [[ $B12X_DYNAMIC_DETERMINISTIC_OUTPUT == 1 ]]; then stem+="-deterministic"; fi
    export CORE_MARKER="$stem.path"
    stem+="-batch"
    if [[ $batch_packed == 1 ]]; then stem+="-packed"; fi
    if [[ $DFLASH_IMAGE_SLOTS != 1 ]]; then stem+="-images$DFLASH_IMAGE_SLOTS"; fi
    export BATCH_CORE_MARKER="$stem.path"
    unset stem ;;
  *) die 'FLARE_PROFILE must be mtp, dflash2, dflash2-head, dflash2-mxfp8 or tether-mxfp8' ;;
esac
[[ $HF_CACHE == /* ]] || die 'HF_CACHE must be an absolute path'
[[ $PARALLEL =~ ^[1-8]$ ]] || die 'PARALLEL must be 1–8'
[[ ${MODEL_ID:-$PINNED_MODEL} == "$PINNED_MODEL" && ${MODEL_REVISION:-$PINNED_REVISION} == "$PINNED_REVISION" ]] ||
  die 'checkpoint overrides are not supported; unset MODEL_ID and MODEL_REVISION'
