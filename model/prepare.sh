# Sourced by scripts/prepare.sh.
model_export_plan() {
  local adapter method scope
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
  # These patches leave no reproduction flag in a core, so only the managed exporter can vouch for them.
  case $recipe_variant in
    sorted-head|compact-verify|multi-vision)
      [[ -z ${IGNITION_BIN:-} ]] || die "$recipe_variant selects a managed exporter; unset IGNITION_BIN" ;;
  esac
  if [[ $TARGET_HEAD_QUANTIZATION == bf12 ]]; then
    [[ -z ${IGNITION_BIN:-} ]] || die 'TARGET_HEAD_QUANTIZATION=bf12 selects a managed exporter; unset IGNITION_BIN'
  fi
  export_args=()
  draft_pins=()
  if [[ $FLARE_PROFILE != mtp ]]; then
    if (( PARALLEL > 1 )); then
      (( DFLASH_IMAGE_SLOTS <= PARALLEL )) || die 'DFLASH_IMAGE_SLOTS cannot exceed PARALLEL for a batch export'
      CORE_MARKER=$BATCH_CORE_MARKER
      export_args+=(--image-concurrency "$DFLASH_IMAGE_SLOTS")
    fi
    # Only the MXFP8 profiles convert all eligible target projections.
    scope=draft
    method=dflash2
    if [[ $FLARE_PROFILE == *-mxfp8 ]]; then scope=all; fi
    if [[ $FLARE_PROFILE == tether-mxfp8 ]]; then
      method=tether
      draft_label=Tether
      draft_repo=Avifenesh/Qwen4-35B-A3B-Tether
      draft_rev=c394ae253056d411d9d504c40720f21747ad2074
      draft_pins=(config.json=b7b418a7e3312b82abdd7658ea2e3990def4bbe8fe97de51f4347ac2530919f3
                  model.safetensors=608e93b278412cdcc1c1660a747bbf073453b16c20d1f4119c6360f7115fdc3e)
    elif [[ $DFLASH_DRAFTER == dspine2 ]]; then
      method=dspine2
      draft_label=DSpine2
      draft_repo=tencent/Qwen4-35B-A3B-DSpine2-b8
      draft_rev=8b1d19b17fe6ca9231eee11a6302c3782d5c97b7
      draft_pins=(config.json=a14008d3d3c814c53f125e384449ea89c6912ad2a9fe8ec0c444734769bac7ad
                  model.safetensors=a2fce3be9c800aac4d8e429abcf5898e362614666bbd4d1337a045e5ee6b1af2)
    fi
    if (( ${#draft_pins[@]} )); then
      draft_dir="$hub/models--${draft_repo//\//--}/snapshots/$draft_rev"
      export_args+=(--draft-checkpoint "$draft_dir")
      if [[ $method == tether ]]; then export_args+=(--tether-ple); fi
    fi
    export_args+=(--speculative-method "$method" --mtp-draft-tokens 7 --online-mxfp8 --online-mxfp8-scope "$scope")
    if [[ $method == dspine2 ]]; then
      export_args+=(--no-mtp-adaptive-verification)
    else
      export_args+=(--draft-head-quantization nvfp4)
    fi
    if [[ $TARGET_HEAD_QUANTIZATION == bf12 ]]; then
      export_args+=(--target-head-quantization bf12)
    elif [[ $FLARE_PROFILE == dflash2-head ]]; then
      export_args+=(--target-head-quantization mxfp8)
    fi
    export_args+=(--no-gpu-kv-codec)
    if [[ $method == dflash2 && $DFLASH_DRAFTER != radixark ]]; then export_args+=(--dflash2-drafter "$DFLASH_DRAFTER"); fi
    if [[ $DFLASH_DRAFTER == agent-merge ]]; then
      merge_repo=ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge
      merge_rev=12bf66bee23b4d766aff8561c7956492831a5c85
      merge_name=DFlash2-Qwen4-35B-A3B-Agent-Merge-bf16.gguf
      merge_view="$HF_CACHE/hyperflare-qwen4/agent-merge-$merge_rev"
    fi
    if [[ $PREFILL_CHUNK_SIZE != 4096 ]]; then export_args+=(--prefill-chunk-size "$PREFILL_CHUNK_SIZE"); fi
    if [[ $batch_packed == 1 ]]; then export_args+=(--packed-prefill); fi
    case $recipe_variant in
      hybrid-experts) export_args+=(--force-moe-decode-a16) ;;
      replay) export_args+=(--gdn-replay) ;;
      hybrid-draft|adaptive-draft)
        if [[ -n ${DFLASH_DRAFT_SCALE:-} ]]; then export_args+=(--dflash2-draft-scale "$DFLASH_DRAFT_SCALE"); fi
        if [[ -n ${FLARE_QWEN4_DRAFT_TRACE:-} ]]; then
          export_args+=(--dflash2-draft-trace)
        else
          export_args+=(--dflash2-hybrid-draft "$DFLASH_HYBRID")
          if [[ -n ${DFLASH_CUTOFF_MODEL:-} ]]; then export_args+=(--dflash2-cutoff-model "$DFLASH_CUTOFF_MODEL"); fi
        fi ;;
    esac
    if [[ $VISION_MULTI_IMAGE == 1 ]]; then export_args+=(--vision-attachment-cache-entries "$VISION_EMBEDDING_CACHE_ENTRIES"); fi
    if [[ $KV_CACHE_FORMAT != fp8 ]]; then export_args+=(--kv-cache-format "$KV_CACHE_FORMAT"); fi
  else
    export_args+=(--mtp-expert-quantization nvfp4 --no-gpu-kv-codec)
  fi
}

model_dry_run_notes() {
  log "Would verify $PINNED_MODEL@$PINNED_REVISION in $snapshot (HF_HUB_OFFLINE=$HF_HUB_OFFLINE)"
  if [[ -n ${ADAPTER_REPO:-} ]]; then log "Would verify and merge $ADAPTER_REPO@$ADAPTER_REVISION"; fi
  if [[ $DFLASH_DRAFTER == agent-merge ]]; then log "Would verify and convert $merge_repo@$merge_rev"; fi
  if (( ${#draft_pins[@]} )); then
    log "Would verify $draft_repo@$draft_rev in $draft_dir (HF_HUB_OFFLINE=$HF_HUB_OFFLINE)"
  fi
}

model_verify_assets() {
  local verification status files assets gguf missing python="${ignition%/*}/python" transformers pinned
  # Check here too: an older custom exporter's recipe guard accepts its own vulnerable pin.
  pinned=$("$launcher_python" -IB -c 'import sys, tomllib
print(next(p["version"] for p in tomllib.load(open(sys.argv[1], "rb"))["package"] if p["name"] == "transformers"))' \
    requirements/uv.lock) || die 'cannot read the pinned Transformers version from requirements/uv.lock'
  transformers=$("$python" -IB -c 'from importlib.metadata import version; print(version("transformers"))') ||
    die "cannot verify Transformers with $python; use the pinned exporter"
  [[ $transformers == "$pinned" ]] ||
    die "Qwen4 requires Transformers $pinned from requirements/uv.lock, found $transformers; rebuild the exporter"
  checkpoint_view() {
    if [[ $QWEN4_TARGET == unbound || $QWEN4_TARGET == unbound-v2 ]]; then
      "$launcher_python" -I model/scripts/qwen4_view.py --checkpoint "$QWEN4_TARGET" "$@"
    elif [[ $QWEN4_TARGET == eidonix || $QWEN4_TARGET == nvidia ]]; then
      "$launcher_python" -IB "model/scripts/qwen4_$QWEN4_TARGET.py" "$@"
    else
      # Conversion uses the locked exporter environment, not the OS Python.
      "$python" -IB model/scripts/qwen4_view.py --checkpoint "$QWEN4_TARGET" --ple-dtype "$PLE_DTYPE" "${adapter_args[@]}" "$@"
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
      "$launcher_python" -IB model/scripts/qwen4_merge.py --check "$merge_view"
    else
      gguf="$hub/models--${merge_repo//\//--}/snapshots/$merge_rev/$merge_name"
      if [[ ! -e $gguf && ! -L $gguf ]]; then download "$merge_repo" "$merge_rev" "$merge_name"; fi
      [[ -f $gguf ]] || die 'Agent-Merge requires its pinned BF16 GGUF'
      "$launcher_python" -IB model/scripts/qwen4_merge.py "$gguf" "$merge_view"
    fi
    export HF_HUB_CACHE="$hub"
  fi

  if (( ${#draft_pins[@]} )); then
    check_draft() {
      local pin asset actual
      # Do not let metadata override the verified single-file weights.
      for asset in manifest.json model.safetensors.index.json; do
        [[ ! -e $draft_dir/$asset && ! -L $draft_dir/$asset ]] ||
          die "unexpected $draft_label manifest or shard index"
      done
      missing=()
      for pin in "${draft_pins[@]}"; do
        asset=${pin%=*}
        if [[ ! -e $draft_dir/$asset && ! -L $draft_dir/$asset ]]; then
          missing+=("$asset")
          continue
        fi
        [[ -f $draft_dir/$asset ]] || die "invalid $draft_label asset: $asset"
        actual=$(sha256sum < "$draft_dir/$asset")
        [[ ${actual%% *} == "${pin#*=}" ]] || die "$draft_label $asset SHA-256 mismatch"
      done
    }
    check_draft
    if (( ${#missing[@]} )); then
      download "$draft_repo" "$draft_rev" "${missing[@]}"
      check_draft
      (( ${#missing[@]} == 0 )) || die "$draft_label checkpoint incomplete after download"
    fi
  fi
}

model_kernel_cache() {
  "$launcher_python" -I - "${STACK_RELEASE//./}" <<'PY'
import os, sys
release = sys.argv[1]
kernels = 'kernels'
if os.environ['QWEN4_EXPERIMENT'] != 'stock':
    kernels += '-' + os.environ['QWEN4_EXPERIMENT']
# Each release tunes its own kernels. Its exporters share one source tree.
kernels += f'-{release}-multi-vision'
if os.environ.get('TARGET_HEAD_QUANTIZATION') == 'bf12':
    kernels += '-bf12'
if 'DFLASH_DRAFT_SCALE' in os.environ:
    kernels += '-adaptive-draft'
if os.environ['B12X_DYNAMIC_DETERMINISTIC_OUTPUT'] == '1':
    kernels += '-deterministic'
print(kernels)
PY
}
