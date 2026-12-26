#!/usr/bin/env bash
# Verify the pinned Qwen4 checkpoint and export a single-GPU Hyperflare core.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

[[ $# == 0 ]] || die 'usage: scripts/prepare.sh'
hub="$HF_CACHE/hub"
snapshot="$hub/models--${PINNED_MODEL//\//--}/snapshots/$PINNED_REVISION"
view="$HF_CACHE/hyperflare-qwen4/${PINNED_MODEL//\//-}-$PINNED_REVISION"
adapter_args=()
if [[ -n ${ADAPTER_REPO:-} ]]; then
  view+="-$QWEN4_TARGET-$ADAPTER_REVISION"
  adapter="$hub/models--${ADAPTER_REPO//\//--}/snapshots/$ADAPTER_REVISION/${ADAPTER_SUBDIR:-}"
  adapter_args=(--adapter "$adapter")
fi
if [[ $QWEN4_TARGET != unbound ]]; then view+="-ple-$PLE_DTYPE"; fi
if (( PARALLEL == 1 )); then
  [[ ${PACKED_PREFILL:-0} == 0 ]] || die 'PACKED_PREFILL requires PARALLEL >= 2'
  batch_packed=0
elif [[ $PREFILL_CHUNK_SIZE == 512 ]]; then
  die 'the 512-row reference requires PARALLEL=1'
fi
exporter=exporter
if [[ -n $extended_exporter ]]; then
  exporter=$extended_exporter
  [[ $PREFILL_KERNELS == stock || -z ${IGNITION_BIN:-} ]] ||
    die 'PREFILL_KERNELS selects a managed exporter; unset IGNITION_BIN'
  case $recipe_variant in
    mse-head|sorted-head|compact-verify|multi-vision|pdl|qsa-index)
      [[ -z ${IGNITION_BIN:-} ]] || die "$recipe_variant selects a managed exporter; unset IGNITION_BIN" ;;
  esac
  if [[ $TARGET_HEAD_QUANTIZATION == bf12 ]]; then
    [[ -z ${IGNITION_BIN:-} ]] || die 'TARGET_HEAD_QUANTIZATION=bf12 selects a managed exporter; unset IGNITION_BIN'
  fi
  if [[ $QWEN4_RELEASE == "$latest_release" ]]; then
    [[ -z ${IGNITION_BIN:-} ]] || die "Hyperflare $latest_release exports use the managed exporter; unset IGNITION_BIN"
  fi
elif [[ $B12X_PROFILE != pinned ]]; then
  [[ -z ${IGNITION_BIN:-} ]] || die 'B12X_PROFILE selects a managed exporter; unset IGNITION_BIN'
  exporter="exporter-$B12X_PROFILE"
elif [[ $batch_packed == 1 ]]; then
  exporter=exporter-packed
elif [[ $KV_CACHE_FORMAT != fp8 ]]; then
  exporter=exporter-nvfp4-kv
elif [[ $DFLASH_DRAFTER != radixark ]]; then
  exporter=exporter-drafters
fi
managed_bin="$QWEN4_TOOLS/$exporter/venv/bin"
ignition=${IGNITION_BIN:-"$managed_bin/ignition"}
export_cmd=("$ignition" export "$view" --gpus 0 --max-concurrency "$PARALLEL")
if [[ $FLARE_PROFILE != mtp ]]; then
  if (( PARALLEL > 1 )); then
    (( DFLASH_IMAGE_SLOTS <= PARALLEL )) || die 'DFLASH_IMAGE_SLOTS cannot exceed PARALLEL for a batch export'
    CORE_MARKER=$BATCH_CORE_MARKER
    export_cmd+=(--image-concurrency "$DFLASH_IMAGE_SLOTS")
  fi
  # Only the MXFP8 profiles convert all eligible target projections.
  scope=draft
  method=dflash2
  if [[ $FLARE_PROFILE == *-mxfp8 ]]; then scope=all; fi
  if [[ $FLARE_PROFILE == tether-mxfp8 ]]; then
    method=tether
    tether_repo=Avifenesh/Qwen4-35B-A3B-Tether
    tether_rev=c394ae253056d411d9d504c40720f21747ad2074
    tether_dir="$hub/models--${tether_repo//\//--}/snapshots/$tether_rev"
    export_cmd+=(--draft-checkpoint "$tether_dir" --tether-ple)
  fi
  export_cmd+=(--speculative-method "$method" --mtp-draft-tokens 7 --online-mxfp8
               --online-mxfp8-scope "$scope" --draft-head-quantization nvfp4)
  if [[ $TARGET_HEAD_QUANTIZATION == bf12 ]]; then
    export_cmd+=(--target-head-quantization bf12)
  elif [[ $FLARE_PROFILE == dflash2-head ]]; then
    export_cmd+=(--target-head-quantization mxfp8)
  fi
  if [[ $exporter == exporter-$latest_release-* ]]; then
    export_cmd+=(--no-gpu-kv-codec)
  fi
  if [[ $DFLASH_DRAFTER != radixark ]]; then export_cmd+=(--dflash2-drafter "$DFLASH_DRAFTER"); fi
  if [[ $DFLASH_DRAFTER == agent-merge ]]; then
    merge_repo=ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge
    merge_rev=12bf66bee23b4d766aff8561c7956492831a5c85
    merge_name=DFlash2-Qwen4-35B-A3B-Agent-Merge-bf16.gguf
    merge_view="$HF_CACHE/hyperflare-qwen4/agent-merge-$merge_rev"
  fi
  if [[ $PREFILL_CHUNK_SIZE != 4096 ]]; then export_cmd+=(--prefill-chunk-size "$PREFILL_CHUNK_SIZE"); fi
  if [[ $batch_packed == 1 ]]; then export_cmd+=(--packed-prefill); fi
  case $recipe_variant in
    hybrid-experts) export_cmd+=(--force-moe-decode-a16) ;;
    replay) export_cmd+=(--gdn-replay) ;;
    pdl) export_cmd+=(--qwen4-pdl) ;;
    vision-embeddings) export_cmd+=(--vision-embedding-cache-entries "$VISION_EMBEDDING_CACHE_ENTRIES") ;;
    multi-vision) export_cmd+=(--vision-attachment-cache-entries "$VISION_EMBEDDING_CACHE_ENTRIES") ;;
    hybrid-draft|adaptive-draft)
      if [[ -n ${DFLASH_DRAFT_SCALE:-} ]]; then export_cmd+=(--dflash2-draft-scale "$DFLASH_DRAFT_SCALE"); fi
      if [[ -n ${FLARE_QWEN4_DRAFT_TRACE:-} ]]; then
        export_cmd+=(--dflash2-draft-trace)
      else
        export_cmd+=(--dflash2-hybrid-draft "$DFLASH_HYBRID")
        if [[ -n ${DFLASH_CUTOFF_MODEL:-} ]]; then export_cmd+=(--dflash2-cutoff-model "$DFLASH_CUTOFF_MODEL"); fi
      fi ;;
  esac
  if [[ $KV_CACHE_FORMAT != fp8 ]]; then export_cmd+=(--kv-cache-format "$KV_CACHE_FORMAT"); fi
else
  export_cmd+=(--mtp-expert-quantization nvfp4)
fi
if [[ $DRY_RUN == 1 ]]; then
  if [[ -z ${IGNITION_BIN:-} ]]; then
    log "Would check Spark prerequisites and install missing pinned exporter tools under $QWEN4_TOOLS"
    export_cmd+=(--config "$STATE_DIR/<temporary-export-config>")
  fi
  log "Would verify $PINNED_MODEL@$PINNED_REVISION in $snapshot (HF_HUB_OFFLINE=$HF_HUB_OFFLINE)"
  if [[ -n ${ADAPTER_REPO:-} ]]; then log "Would verify and merge $ADAPTER_REPO@$ADAPTER_REVISION"; fi
  if [[ $DFLASH_DRAFTER == agent-merge ]]; then log "Would verify and convert $merge_repo@$merge_rev"; fi
  printf 'Would run:'; printf ' %q' "${export_cmd[@]}"; printf '\n'
  log "Would record the exported model.safetensors path in $CORE_MARKER"
  exit 0
fi

command -v "$launcher_python" >/dev/null || die 'Python 3 is required to verify the checkpoint'
mkdir -p -- "$STATE_DIR"
[[ -O $STATE_DIR && $(stat -Lc %a -- "$STATE_DIR") == 700 ]] || die 'STATE_DIR must be private and owned by you (chmod 700)'
lock="$STATE_DIR/prepare.lock"
if [[ -v QWEN4_PREPARE_LOCK_FD ]]; then
  # Auto-prepare inherits the same open file description from the launcher.
  lock_fd=$QWEN4_PREPARE_LOCK_FD
  [[ $lock_fd =~ ^[1-9][0-9]*$ && "/proc/self/fd/$lock_fd" -ef $lock ]] || die 'invalid inherited preparation lock'
  unset QWEN4_PREPARE_LOCK_FD
else
  exec {lock_fd}>>"$lock"
fi
flock -n "$lock_fd" || die 'another start, stop or prepare is already running'
# Refuse even stale or malformed state here. Only the service manager may
# verify and clear its records; the shared lock excludes a launch in progress.
[[ ! -e $STATE_DIR/service.json && ! -L $STATE_DIR/service.json ]] ||
  die 'managed Hyperflare state exists; run ./stop.sh before preparing a core'

if [[ -z ${IGNITION_BIN:-} ]]; then
  env -i PATH=/usr/bin:/bin QWEN4_TOOLS="$QWEN4_TOOLS" CUDA_HOME="${CUDA_HOME:-}" \
    HF_HUB_OFFLINE="$HF_HUB_OFFLINE" "$launcher_python" -EBs tools/qwen4_setup.py "$exporter"
fi
ignition=$(command -v -- "$ignition") || die "IGNITION_BIN not found: ${IGNITION_BIN:-$managed_bin/ignition}"
download() {
  local repo=$1 revision=$2 hf="${ignition%/*}/hf"
  shift 2
  [[ $HF_HUB_OFFLINE != 1 ]] || die 'checkpoint incomplete; unset HF_HUB_OFFLINE to download missing files'
  if [[ ! -x $hf ]]; then
    hf=$(command -v hf) || die 'hf is required beside IGNITION_BIN or on PATH to download missing files'
  fi
  log "Downloading $repo@$revision"
  HF_HOME="$HF_CACHE" "$hf" download "$repo" --revision "$revision" --cache-dir "$hub" "$@"
}

checkpoint_view() {
  if [[ $QWEN4_TARGET == unbound || $QWEN4_TARGET == unbound-v2 ]]; then
    "$launcher_python" -I scripts/qwen4_view.py --checkpoint "$QWEN4_TARGET" "$@"
  elif [[ $QWEN4_TARGET == eidonix || $QWEN4_TARGET == nvidia ]]; then
    "$launcher_python" -IB "scripts/qwen4_$QWEN4_TARGET.py" "$@"
  else
    # Conversion uses the locked exporter environment, not the OS Python.
    local python="${ignition%/*}/python"
    [[ -x $python ]] || { echo 'Alternate targets require Python beside IGNITION_BIN' >&2; return 2; }
    "$python" -IB scripts/qwen4_view.py --checkpoint "$QWEN4_TARGET" --ple-dtype "$PLE_DTYPE" "${adapter_args[@]}" "$@"
  fi
}
if verification=$(checkpoint_view --state "$STATE_DIR" "$snapshot" "$view" 2>&1); then
  printf '%s\n' "$verification"
else
  status=$?
  printf '%s\n' "$verification" >&2
  # Only missing pinned files are repairable; never overwrite mismatched cache items.
  [[ $status == 1 ]] || exit "$status"
  files=$(checkpoint_view --list-files)
  mapfile -t assets <<< "$files"
  if [[ -n ${ADAPTER_REPO:-} ]]; then
    download "$ADAPTER_REPO" "$ADAPTER_REVISION" "${ADAPTER_SUBDIR:-}adapter_config.json" "${ADAPTER_SUBDIR:-}adapter_model.safetensors"
  fi
  download "$PINNED_MODEL" "$PINNED_REVISION" "${assets[@]}"
  checkpoint_view --state "$STATE_DIR" "$snapshot" "$view"
fi

if [[ $DFLASH_DRAFTER == agent-merge ]]; then
  if [[ -e $merge_view || -L $merge_view ]]; then
    "$launcher_python" -IB scripts/qwen4_merge.py --check "$merge_view"
  else
    gguf="$hub/models--${merge_repo//\//--}/snapshots/$merge_rev/$merge_name"
    if [[ ! -e $gguf && ! -L $gguf ]]; then download "$merge_repo" "$merge_rev" "$merge_name"; fi
    [[ -f $gguf ]] || die 'Agent-Merge requires its pinned BF16 GGUF'
    "$launcher_python" -IB scripts/qwen4_merge.py "$gguf" "$merge_view"
  fi
  export HF_HUB_CACHE="$hub"
fi

if [[ $FLARE_PROFILE == tether-mxfp8 ]]; then
  # Tether requires a local directory. Reject metadata that would take
  # precedence over the verified single-file weights in Ignition.
  check_tether() {
    local asset expected actual
    [[ ! -e $tether_dir/manifest.json && ! -e $tether_dir/model.safetensors.index.json ]] ||
      die 'unexpected Tether manifest or shard index'
    missing=()
    for asset in config.json model.safetensors; do
      if [[ ! -e $tether_dir/$asset && ! -L $tether_dir/$asset ]]; then
        missing+=("$asset")
        continue
      fi
      [[ -f $tether_dir/$asset ]] || die "invalid Tether asset: $asset"
      case $asset in
        config.json) expected=b7b418a7e3312b82abdd7658ea2e3990def4bbe8fe97de51f4347ac2530919f3 ;;
        model.safetensors) expected=608e93b278412cdcc1c1660a747bbf073453b16c20d1f4119c6360f7115fdc3e ;;
      esac
      actual=$(sha256sum < "$tether_dir/$asset")
      [[ ${actual%% *} == "$expected" ]] || die "Tether $asset SHA-256 mismatch"
    done
  }
  check_tether
  if (( ${#missing[@]} )); then
    download "$tether_repo" "$tether_rev" "${missing[@]}"
    check_tether
    (( ${#missing[@]} == 0 )) || die 'Tether checkpoint incomplete after download'
  fi
fi

output=$(mktemp "$STATE_DIR/.prepare.XXXXXXXX")
trap 'rm -f -- "$output" "$output.toml"' EXIT
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN API_KEY SECOND_API_KEY TENSORFOLD_API_KEY
if [[ -z ${IGNITION_BIN:-} ]]; then
  # Ignition keeps the development signer beside its config. Never borrow another
  # installation's signing key, kernel cache or configured checkpoint source.
  kernel_release=
  if [[ $QWEN4_RELEASE == "$latest_release" ]]; then kernel_release=${latest_release//./}; fi
  "$launcher_python" -I - "$hub" "$STATE_DIR" "$kernel_release" > "$output.toml" <<'PY'
import json, os, sys
from pathlib import Path
hub, state, release = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
print('[paths]')
kernels = 'kernels'
if os.environ['B12X_PROFILE'] != 'pinned':
    kernels += '-' + os.environ['B12X_PROFILE']
if os.environ['PREFILL_KERNELS'] != 'stock':
    kernels += '-' + os.environ['PREFILL_KERNELS']
if os.environ['QWEN4_EXPERIMENT'] != 'stock':
    kernels += '-' + os.environ['QWEN4_EXPERIMENT']
# Each exporter release tunes its own kernels. The 0.7.11 exporters share one
# source tree, with or without the attachment cache.
if release:
    kernels += f'-{release}-multi-vision'
if os.environ.get('TARGET_HEAD_QUANTIZATION') == 'bf12':
    kernels += '-bf12'
if 'DFLASH_DRAFT_SCALE' in os.environ:
    kernels += '-adaptive-draft'
if os.environ['B12X_DYNAMIC_DETERMINISTIC_OUTPUT'] == '1':
    kernels += '-deterministic'
for key, path in [('hub_cache', hub), ('core_cache', state / 'cores'), ('kernel_cache', state / kernels)]:
    print(f'{key} = {json.dumps(str(path), ensure_ascii=False)}')
PY
  export_cmd+=(--config "$output.toml")
  export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
  export PATH="$managed_bin:$CUDA_HOME/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 HF_HOME="$HF_CACHE"
  unset PYTHONHOME PYTHONPATH
  # The signed graph contains the selected kernels. Never let an ambient
  # environment variable silently enable a second kernel or change identity.
  case $QWEN4_EXPERIMENT in
    grouped-qsa|grouped-topk) export QWEN4_GROUPED_QSA=1 ;;
    *) unset QWEN4_GROUPED_QSA ;;
  esac
  case $QWEN4_EXPERIMENT in
    parallel-topk|grouped-topk) export QWEN4_PARALLEL_TOPK=1 ;;
    *) unset QWEN4_PARALLEL_TOPK ;;
  esac
fi
# Name the release that built the exporter; a custom runtime may declare another.
exporter_note=
if [[ -z ${IGNITION_BIN:-} ]]; then
  exporter_release=0.7.5
  if [[ $exporter == exporter-$latest_release-* ]]; then exporter_release=$latest_release; fi
  exporter_note=" with the Hyperflare $exporter_release exporter"
fi
log "Exporting $FLARE_PROFILE$exporter_note on GPU 0; first-time tuning and graph capture may take an hour or more."
"${export_cmd[@]}" | tee "$output"

# Ignition prints the leased directory on stdout; it may also print a Hugging Face target.
prefix='Exported cache entry: '
entry=
while IFS= read -r line; do
  [[ $line == "$prefix"* ]] || continue
  [[ -z $entry && -n ${line#"$prefix"} ]] || die 'ignition reported an invalid cache entry'
  entry=${line#"$prefix"}
done < "$output"
[[ -n $entry && -d $entry ]] || die 'ignition did not report an existing cache entry directory'
entry=$(realpath -e -- "$entry")
core="$entry/model.safetensors"
[[ -f $core && -s $core && $core != *$'\n'* && $core != *$'\r'* ]] || die "invalid exported model.safetensors: $core"
printf '%s\n' "$core" > "$output"
mv -fT -- "$output" "$CORE_MARKER"
log "Prepared runtime core: $core"
