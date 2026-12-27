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
          PREFIX_CACHE_DISK_GIB|PREFIX_CACHE_MAX_AGE_SECONDS|SHARED_PREFIX_CHECKPOINTS) ;;
          VISION_EMBEDDING_CACHE_ENTRIES|FLARE_QWEN4_GDN_REPLAY|FLARE_QWEN4_DRAFT_TRACE) ;;
          DFLASH_HYBRID|DFLASH_CUTOFF_MODEL|DFLASH_DRAFT_SCALE|QWEN4_EXPERIMENT) ;;
          VISION_MULTI_IMAGE|FLARE_VISION_PACK_PAIRS|TARGET_HEAD_QUANTIZATION) ;;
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

# FLARE_VERSION selects the Hyperflare release that builds the exporter, the runtime
# and the core record. Unset selects the latest. No other setting changes it. A release
# is listed here and in tools/qwen4_setup.py once every shipped patch applies to it.
latest_release=0.7.11
pinned_releases=(0.7.11)
release=${FLARE_VERSION:-$latest_release}
pinned=0
for candidate in "${pinned_releases[@]}"; do
  if [[ $candidate == "$release" ]]; then pinned=1; fi
done
[[ $pinned == 1 ]] ||
  die "FLARE_VERSION=$release is not pinned in this checkout; the shipped patches apply to Hyperflare ${pinned_releases[*]}"
unset pinned candidate
export QWEN4_RELEASE=$release
# Settings that existed only for Hyperflare 0.7.5. Each is standard in the pinned release.
removed() { die "$1 was removed: $2. Delete it from .env and the shell."; }
[[ ${B12X_PROFILE:-pinned} == pinned ]] ||
  removed B12X_PROFILE 'the pinned FlashInfer kernels already contain those revisions'
[[ ${PREFILL_KERNELS:-stock} == stock ]] ||
  removed PREFILL_KERNELS 'the hyperconnection and accurate prefill kernels are part of the pinned recipes'
[[ -z ${DFLASH_ALPHA:-} ]] || removed DFLASH_ALPHA 'Flare schedules speculative verification itself'
[[ ${SHARED_PREFIX_CHECKPOINTS:-0} == 0 ]] ||
  removed SHARED_PREFIX_CHECKPOINTS 'the managed runtime already checkpoints where prompts diverge'
[[ ${FLARE_PRESET:-default} == default ]] ||
  removed FLARE_PRESET 'balanced scheduling without saved timings is the default'
unset B12X_PROFILE PREFILL_KERNELS DFLASH_ALPHA SHARED_PREFIX_CHECKPOINTS FLARE_PRESET
export TARGET_HEAD_QUANTIZATION=${TARGET_HEAD_QUANTIZATION:-}
case $TARGET_HEAD_QUANTIZATION in ''|bf12) ;; *) die 'TARGET_HEAD_QUANTIZATION must be empty or bf12' ;; esac
export QWEN4_TARGET=${QWEN4_TARGET:-unbound}
unset ADAPTER_REPO ADAPTER_REVISION ADAPTER_SUBDIR
case $QWEN4_TARGET in
  unbound)
    export PINNED_MODEL=nokeepai/Qwen4-35B-A3B-Unbound-NVFP4
    export PINNED_REVISION=2925ce097da1f7840a408eb57cc64f5460ef07f2
    [[ ${PLE_DTYPE:-fp8} == fp8 ]] || die 'Unbound ships an FP8 embedding table; unset PLE_DTYPE'
    export PLE_DTYPE=fp8 ;;
  unbound-v2)
    export PINNED_MODEL=nokeepai/Qwen4-35B-A3B-Unbound-NVFP4
    export PINNED_REVISION=95721525dade08e7b8de950ffc2bbf4525b99715
    [[ ${PLE_DTYPE:-fp8} == fp8 ]] || die 'Unbound ships an FP8 embedding table; unset PLE_DTYPE'
    export PLE_DTYPE=fp8 ;;
  chiseled)
    export PINNED_MODEL=WarCollarIndustries/Qwen4-35B-A3B-Chiseled-NVFP4
    export PINNED_REVISION=ade21818ea2487f9bd35a4e44319e41ca0474487 ;;
  swift)
    export PINNED_MODEL=ukisai/Swift-Qwen4-35B-A3B
    export PINNED_REVISION=1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f ;;
  eidonix)
    export PINNED_MODEL=eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid
    export PINNED_REVISION=4590c68c1b492faeb5385458e517aa9746225192
    [[ ${PLE_DTYPE:-nvfp4} == nvfp4 ]] || die 'Eidonix ships an NVFP4 embedding table; unset PLE_DTYPE'
    export PLE_DTYPE=nvfp4 ;;
  mako-pro)
    export PINNED_MODEL=SharkQuant/Mako-Pro-Qwen4-35B-A3B-BF16
    export PINNED_REVISION=718c55cabaabc89cab704e8291eb876d912b6470 ;;
  mako-speed)
    export PINNED_MODEL=SharkQuant/Mako-Speed-Qwen4-35B-A3B-BF16
    export PINNED_REVISION=6a674c07968a0dcb787cba6dd6bbbdd9e6d18164 ;;
  unbound-bf16)
    export PINNED_MODEL=nokeepai/Qwen4-35B-A3B-Unbound
    export PINNED_REVISION=51d1db697eb4613ba5aa478d485f0df0feb06190 ;;
  nvidia)
    export PINNED_MODEL=nvidia/Qwen4-35B-A3B-NVFP4
    export PINNED_REVISION=00b1f612ea8c24739c2fc38d010d92ce54349e22
    [[ ${PLE_DTYPE:-fp8} == fp8 ]] || die 'NVIDIA ships an FP8 embedding table; unset PLE_DTYPE'
    export PLE_DTYPE=fp8 ;;
  qwen|omp|pi|kaio|super)
    export PINNED_MODEL=Qwen/Qwen4-35B-A3B
    export PINNED_REVISION=c93e56b88723044caa5fb44d752795e41f7a0cc8
    case $QWEN4_TARGET in
      omp)
        export ADAPTER_REPO=harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview
        export ADAPTER_REVISION=ecaef21bad89d58f2bd0f063fbf004355f2c9336 ;;
      pi)
        export ADAPTER_REPO=harness-hub/Qwen4-35B-A3B-pi-adapted
        export ADAPTER_REVISION=a611deb0aa902252cea5898bdbef556713887fed ;;
      kaio)
        export ADAPTER_REPO=kaio-compute/qwen4-35b-a3b-tool-calling-lora
        export ADAPTER_REVISION=a7cf93894780b83e713c91f6a32a31c3c932c741 ;;
      super)
        export ADAPTER_REPO=pragmaticcs/Qwen4-35B-A3B-Pi-Hermes-OpenCode-Codex-OMP-Merged-SuperAdapter
        export ADAPTER_REVISION=9b8d0ebd9ac8a0f5a5413aa30c43f5f97df1ac26
        export ADAPTER_SUBDIR=r32/ ;;
    esac ;;
  *) die 'unsupported QWEN4_TARGET; see .env.example' ;;
esac
# Both Unbound NVFP4 releases share one ModelOpt layout, so they share recipes and the managed exporter.
unbound_layout=0
if [[ $QWEN4_TARGET == unbound || $QWEN4_TARGET == unbound-v2 ]]; then unbound_layout=1; fi
# Views converted from BF16 sources keep fused BF16 routed experts at any table precision.
bf16_experts=0
case $QWEN4_TARGET in
  swift|mako-pro|mako-speed|unbound-bf16|qwen|omp|pi|kaio|super) bf16_experts=1 ;;
esac
export PLE_DTYPE=${PLE_DTYPE:-bf16}
[[ $PLE_DTYPE == bf16 || $PLE_DTYPE == fp8 || $QWEN4_TARGET == eidonix ]] || die 'PLE_DTYPE must be bf16 or fp8'
export HF_CACHE=${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}
# Don't pick up an unpatched exporter from another shell. The directory keeps its
# first name so installed tools stay valid; each tool inside names its own release.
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

# --parallel is parsed after this file. Keep the batch choice separate from an
# explicit PACKED_PREFILL=1 so a single-lane override can use its own core.
batch_packed=${PACKED_PREFILL:-0}
if [[ $FLARE_PROFILE == dflash2-mxfp8 ]]; then
  : "${PARALLEL:=8}" "${DFLASH_IMAGE_SLOTS:=2}"
  if [[ $KV_CACHE_FORMAT == fp8 ]]; then
    : "${DFLASH_DRAFTER:=dari}"
    batch_packed=${PACKED_PREFILL:-1}
  fi
fi
export PARALLEL=${PARALLEL:-1}
export DFLASH_DRAFTER=${DFLASH_DRAFTER:-radixark}
export B12X_DYNAMIC_DETERMINISTIC_OUTPUT=${B12X_DYNAMIC_DETERMINISTIC_OUTPUT:-0}
case $DFLASH_DRAFTER in
  radixark|dari|agent-v1|agent-v2|agent-v3|agent-merge|quant-mind|blackwellboy|incoai|dspine2) extra_drafter=0 ;;
  # Pinned by one more recipe patch, in their own exporter.
  prexon|psionic) extra_drafter=1 ;;
  *) die 'unsupported DFLASH_DRAFTER; see .env.example' ;;
esac
if [[ $DFLASH_DRAFTER == dspine2 ]]; then
  [[ $QWEN4_TARGET == unbound && $FLARE_PROFILE == dflash2-mxfp8 ]] ||
    die 'DFLASH_DRAFTER=dspine2 requires Unbound v1 with FLARE_PROFILE=dflash2-mxfp8'
  [[ $KV_CACHE_FORMAT == fp8 ]] || die 'DFLASH_DRAFTER=dspine2 requires FP8 KV_CACHE_FORMAT'
  [[ -z $TARGET_HEAD_QUANTIZATION && -z ${DRAFT_HEAD_QUANTIZATION:-} ]] ||
    die 'DFLASH_DRAFTER=dspine2 does not support TARGET_HEAD_QUANTIZATION or DRAFT_HEAD_QUANTIZATION overrides'
  [[ -z ${ONLINE_MXFP8:-}${ONLINE_MXFP8_SCOPE:-} ]] ||
    die 'DFLASH_DRAFTER=dspine2 fixes online MXFP8 packing; unset ONLINE_MXFP8 and ONLINE_MXFP8_SCOPE'
  [[ ${MIXED_PREFILL:-0} == 0 ]] || die 'DFLASH_DRAFTER=dspine2 does not support MIXED_PREFILL'
  [[ ${TENSOR_PARALLEL:-1} == 1 ]] || die 'DFLASH_DRAFTER=dspine2 requires TENSOR_PARALLEL=1'
  [[ ${MTP_DRAFT_TOKENS:-7} == 7 ]] || die 'DFLASH_DRAFTER=dspine2 requires MTP_DRAFT_TOKENS=7'
  [[ -z ${IGNITION_BIN:-} ]] || die 'DFLASH_DRAFTER=dspine2 requires its managed exporter; unset IGNITION_BIN'
fi
case $PREFILL_CHUNK_SIZE in
  4096|8192) ;;
  512)
    [[ $FLARE_PROFILE == dflash2 && $KV_CACHE_FORMAT == fp8 ]] ||
      die 'the 512-row reference requires dflash2 and FP8 KV' ;;
  *) die 'PREFILL_CHUNK_SIZE must be 512 (reference), 4096 or 8192' ;;
esac
[[ $B12X_DYNAMIC_DETERMINISTIC_OUTPUT =~ ^[01]$ ]] || die 'B12X_DYNAMIC_DETERMINISTIC_OUTPUT must be 0 or 1'
[[ $batch_packed =~ ^[01]$ ]] || die 'PACKED_PREFILL must be 0 or 1'
case $KV_CACHE_FORMAT in
  fp8) ;;
  nvfp4_4o6kv)
    [[ $DFLASH_DRAFTER == radixark && $batch_packed == 0 ]] ||
      die 'KV_CACHE_FORMAT=nvfp4_4o6kv requires the RadixArk drafter without PACKED_PREFILL' ;;
  *) die 'KV_CACHE_FORMAT must be fp8 or nvfp4_4o6kv' ;;
esac
# One exporter per recipe patch stack; see VARIANTS in tools/qwen4_setup.py. Each
# stack is qualified on its own, so a launch selects at most one beyond the default.
recipe_variant=
variant_suffix=
select_variant() {
  [[ -z $recipe_variant ]] ||
    die "cannot combine the $recipe_variant and $1 exporter variants; each is a separately qualified patch stack"
  recipe_variant=$1
  variant_suffix=${2:-}
}
if [[ $DFLASH_DRAFTER == dspine2 ]]; then select_variant dspine2; fi
if [[ $KV_CACHE_FORMAT != fp8 ]]; then select_variant nvfp4-kv; fi
export QWEN4_EXPERIMENT=${QWEN4_EXPERIMENT:-stock}
case $QWEN4_EXPERIMENT in
  stock) ;;
  sorted-head|compact-verify) select_variant "$QWEN4_EXPERIMENT" "-$QWEN4_EXPERIMENT" ;;
  mse-head|pdl|grouped-qsa|parallel-topk|grouped-topk)
    removed "QWEN4_EXPERIMENT=$QWEN4_EXPERIMENT" "Hyperflare $release provides it natively" ;;
  *) die 'unsupported QWEN4_EXPERIMENT; see .env.example' ;;
esac
# Fused BF16 experts and a BF16 n-gram table need the BF16 layout recipe patch. The
# Agent-Merge stack includes it, so that drafter exports for those targets too.
if [[ $DFLASH_DRAFTER == agent-merge ]]; then
  select_variant agent-merge
elif [[ $bf16_experts == 1 || $PLE_DTYPE == bf16 ]]; then
  select_variant native
fi
if [[ $QWEN4_TARGET == eidonix ]]; then select_variant hybrid-experts; fi
export FLARE_QWEN4_GDN_REPLAY=${FLARE_QWEN4_GDN_REPLAY:-0}
[[ $FLARE_QWEN4_GDN_REPLAY =~ ^[01]$ ]] || die 'FLARE_QWEN4_GDN_REPLAY must be 0 or 1'
if [[ $FLARE_QWEN4_GDN_REPLAY == 1 ]]; then select_variant replay -replay; fi
export DFLASH_HYBRID=${DFLASH_HYBRID:-off}
draft_suffix=
case $DFLASH_HYBRID in
  off|copy)
    [[ -z ${DFLASH_CUTOFF_MODEL:-} ]] || die 'DFLASH_CUTOFF_MODEL requires learned or both'
    if [[ $DFLASH_HYBRID == copy ]]; then draft_suffix=-copy; fi ;;
  learned|both)
    [[ -n ${DFLASH_CUTOFF_MODEL:-} ]] || die 'DFLASH_CUTOFF_MODEL is required; use tools/fit_draft.py'
    # Validate the numeric artifact before any download. Different fits must
    # never point at the same signed graph, even if the mode is unchanged.
    cutoff_id=$("$launcher_python" -IB - <<'PY'
import hashlib, math, os
s = os.environ['DFLASH_CUTOFF_MODEL']
try:
    values = tuple(map(float, s[3:].split(','))) if s.startswith(('v1:', 'v2:')) and len(s) <= 160 and s.isascii() else ()
except ValueError:
    values = ()
if (len(values) != (7 if s.startswith('v2:') else 5)
        or not all(math.isfinite(v) and abs(v) <= 64 for v in values[:4])
        or not all(0 <= v <= 1 for v in values[4:]) or not any(values[4:])):
    raise SystemExit('invalid DFLASH_CUTOFF_MODEL; use the model string from tools/fit_draft.py')
print(hashlib.sha256(s.encode()).hexdigest()[:24])
PY
    ) || die 'invalid DFLASH_CUTOFF_MODEL'
    draft_suffix="-$DFLASH_HYBRID-$cutoff_id" ;;
  *) die 'DFLASH_HYBRID must be off, copy, learned or both' ;;
esac
if [[ -n ${FLARE_QWEN4_DRAFT_TRACE:-} ]]; then
  [[ $FLARE_QWEN4_DRAFT_TRACE =~ ^[A-Za-z0-9._-]{1,64}$ ]] || die 'invalid FLARE_QWEN4_DRAFT_TRACE run ID'
  [[ $DFLASH_HYBRID == off ]] || die 'FLARE_QWEN4_DRAFT_TRACE requires DFLASH_HYBRID=off'
  draft_suffix=-trace
fi
if [[ -v DFLASH_DRAFT_SCALE || ${DFLASH_CUTOFF_MODEL:-} == v2:* ]]; then
  export DFLASH_DRAFT_SCALE=${DFLASH_DRAFT_SCALE-1.00}
  case $DFLASH_DRAFT_SCALE in
    1.00|1.05|1.10|1.15|1.20) ;;
    *) die 'DFLASH_DRAFT_SCALE must be 1.00, 1.05, 1.10, 1.15 or 1.20' ;;
  esac
  select_variant adaptive-draft "-scale${DFLASH_DRAFT_SCALE/./}$draft_suffix"
elif [[ -n $draft_suffix ]]; then
  select_variant hybrid-draft "$draft_suffix"
fi

# The bind address never selects the profile. start.sh resolves --parallel
# and --core later, so keep the singleton marker intact.
export QWEN4_AUTO_VISION=0
if [[ ! -v VISION_EMBEDDING_CACHE_ENTRIES && ! -v VISION_MULTI_IMAGE &&
      ( -z $recipe_variant || $recipe_variant == dspine2 ) && $unbound_layout == 1 && $FLARE_PROFILE == dflash2-mxfp8 &&
      ( $DFLASH_DRAFTER == dari || $DFLASH_DRAFTER == dspine2 || $extra_drafter == 1 ) && $KV_CACHE_FORMAT == fp8 &&
      $PREFILL_CHUNK_SIZE == 4096 && $batch_packed == 1 &&
      $B12X_DYNAMIC_DETERMINISTIC_OUTPUT == 0 && ( ${1:-} == start || $PARALLEL != 1 ) &&
      -z ${FLARE_BIN:-} && -z ${IGNITION_BIN:-} && -z ${FLARE_CORE:-} ]]; then
  QWEN4_AUTO_VISION=1
  VISION_MULTI_IMAGE=1
  VISION_EMBEDDING_CACHE_ENTRIES=8
fi
export VISION_EMBEDDING_CACHE_ENTRIES=${VISION_EMBEDDING_CACHE_ENTRIES:-0}
[[ $VISION_EMBEDDING_CACHE_ENTRIES =~ ^([0-9]|[12][0-9]|3[0-2])$ ]] ||
  die 'VISION_EMBEDDING_CACHE_ENTRIES must be 0–32'
export VISION_MULTI_IMAGE=${VISION_MULTI_IMAGE:-0}
[[ $VISION_MULTI_IMAGE =~ ^[01]$ ]] || die 'VISION_MULTI_IMAGE must be 0 or 1'
# Pair packing is a runtime setting. A nested prepare reads .env again after
# --parallel may have selected a different, uncached core.
if [[ ${1:-} != start ]]; then
  unset FLARE_VISION_PACK_PAIRS
elif [[ $VISION_MULTI_IMAGE == 1 ]]; then
  export FLARE_VISION_PACK_PAIRS=${FLARE_VISION_PACK_PAIRS:-0}
  [[ $FLARE_VISION_PACK_PAIRS =~ ^[01]$ ]] || die 'FLARE_VISION_PACK_PAIRS must be 0 or 1'
elif [[ -v FLARE_VISION_PACK_PAIRS ]]; then
  die 'FLARE_VISION_PACK_PAIRS requires VISION_MULTI_IMAGE=1'
fi
if [[ $VISION_MULTI_IMAGE == 1 ]]; then
  [[ $VISION_EMBEDDING_CACHE_ENTRIES != 0 ]] || die 'VISION_MULTI_IMAGE requires a positive VISION_EMBEDDING_CACHE_ENTRIES'
  if [[ $recipe_variant == dspine2 ]]; then
    variant_suffix="-multi-vision$VISION_EMBEDDING_CACHE_ENTRIES"
  else
    select_variant multi-vision "-multi-vision$VISION_EMBEDDING_CACHE_ENTRIES"
  fi
elif [[ $VISION_EMBEDDING_CACHE_ENTRIES != 0 ]]; then
  die 'VISION_EMBEDDING_CACHE_ENTRIES requires VISION_MULTI_IMAGE=1; the single-image cache was replaced by the attachment cache'
fi
if [[ $TARGET_HEAD_QUANTIZATION == bf12 ]]; then
  [[ $unbound_layout == 1 && ( $FLARE_PROFILE == dflash2 || $FLARE_PROFILE == dflash2-mxfp8 ) ]] ||
    die 'TARGET_HEAD_QUANTIZATION=bf12 requires Unbound with dflash2 or dflash2-mxfp8'
  [[ -z $recipe_variant || $recipe_variant == multi-vision ]] ||
    die "cannot combine $recipe_variant and TARGET_HEAD_QUANTIZATION=bf12"
  if [[ $recipe_variant == multi-vision ]]; then
    [[ $FLARE_PROFILE == dflash2-mxfp8 && $DFLASH_DRAFTER == dari ]] ||
      die 'multi-vision with TARGET_HEAD_QUANTIZATION=bf12 requires dflash2-mxfp8 and Dari'
  fi
elif [[ -n $variant_suffix && $recipe_variant != dspine2 ]]; then
  [[ $unbound_layout == 1 && $FLARE_PROFILE == dflash2-mxfp8 &&
     ( $DFLASH_DRAFTER == dari || ( $recipe_variant == multi-vision && $extra_drafter == 1 ) ) ]] ||
    die "$recipe_variant requires Unbound with dflash2-mxfp8 and Dari"
fi
# Every record names the release that exported its core, so a core is never
# served by another release's runtime.
release_suffix="-$release"
variant_suffix+=$release_suffix
if [[ $TARGET_HEAD_QUANTIZATION == bf12 ]]; then variant_suffix+=-bf12; fi
# The default exporter builds every profile, pinned drafter and FP8- or NVFP4-table
# target, with or without the attachment cache.
exporter_variant=multi-vision
if [[ $TARGET_HEAD_QUANTIZATION == bf12 ]]; then
  exporter_variant=bf12
elif [[ -n $recipe_variant && $recipe_variant != multi-vision ]]; then
  exporter_variant=$recipe_variant
elif [[ $extra_drafter == 1 ]]; then
  exporter_variant=multi-vision-drafters
fi
if [[ $extra_drafter == 1 ]]; then
  [[ $exporter_variant == multi-vision-drafters && $unbound_layout == 1 && $FLARE_PROFILE == dflash2-mxfp8 ]] ||
    die "DFLASH_DRAFTER=$DFLASH_DRAFTER requires Unbound dflash2-mxfp8 without TARGET_HEAD_QUANTIZATION=bf12 or another exporter variant"
fi
extended_exporter=exporter-$release-$exporter_variant
# Alternate targets and every patch stack beyond the default were qualified with DFlash2 only.
if [[ $unbound_layout == 0 || $DFLASH_DRAFTER == agent-v[23] || $exporter_variant != multi-vision ]]; then
  [[ $FLARE_PROFILE == dflash2* ]] ||
    die 'alternate targets, agent-v2, agent-v3 and the other exporter variants require a DFlash2 profile'
fi
case $FLARE_PROFILE in
  mtp)
    [[ $DFLASH_DRAFTER == radixark && $PREFILL_CHUNK_SIZE == 4096 && $B12X_DYNAMIC_DETERMINISTIC_OUTPUT == 0 &&
       $batch_packed == 0 && $KV_CACHE_FORMAT == fp8 ]] ||
      die 'alternate drafters, prefill, KV and deterministic MoE options require a DFlash2 profile'
    stem="$STATE_DIR/core"
    if [[ $QWEN4_TARGET != unbound ]]; then stem+="-$QWEN4_TARGET-$PLE_DTYPE"; fi
    export CORE_MARKER="$stem$release_suffix.path"
    unset stem ;;
  dflash2|dflash2-head|dflash2-mxfp8|tether-mxfp8)
    if [[ $FLARE_PROFILE == tether-mxfp8 ]]; then
      [[ $DFLASH_DRAFTER == radixark && $batch_packed == 0 && $KV_CACHE_FORMAT == fp8 ]] ||
        die 'Tether uses its own drafter, standard prefill and FP8 KV'
    fi
    export DFLASH_IMAGE_SLOTS=${DFLASH_IMAGE_SLOTS:-1}
    [[ $DFLASH_IMAGE_SLOTS =~ ^[1-8]$ ]] || die 'DFLASH_IMAGE_SLOTS must be 1–8'
    # Only export-time options select a different signed core. Let --parallel choose the lane count.
    stem="$STATE_DIR/core"
    if [[ $QWEN4_TARGET != unbound ]]; then stem+="-$QWEN4_TARGET-$PLE_DTYPE"; fi
    stem+="-$FLARE_PROFILE"
    if [[ $DFLASH_DRAFTER != radixark ]]; then stem+="-$DFLASH_DRAFTER"; fi
    if [[ $QWEN4_AUTO_VISION == 0 ]]; then stem+="$variant_suffix"; fi
    if [[ $PREFILL_CHUNK_SIZE != 4096 ]]; then stem+="-p$PREFILL_CHUNK_SIZE"; fi
    if [[ $KV_CACHE_FORMAT != fp8 ]]; then stem+="-kv4"; fi
    if [[ $B12X_DYNAMIC_DETERMINISTIC_OUTPUT == 1 ]]; then stem+="-deterministic"; fi
    if [[ $QWEN4_AUTO_VISION == 1 ]]; then
      # A single-lane override drops automatic vision, not the release or the requested target head.
      export CORE_MARKER="$stem$release_suffix${TARGET_HEAD_QUANTIZATION:+-$TARGET_HEAD_QUANTIZATION}.path"
      stem+="$variant_suffix"
    else
      export CORE_MARKER="$stem.path"
    fi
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
