#!/usr/bin/env bash
# Verify the pinned Qwen4 checkpoint and export a single-GPU Hyperflare core.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

[[ $# == 0 ]] || die 'usage: scripts/prepare.sh'
hub="$HF_CACHE/hub"
snapshot="$hub/models--${PINNED_MODEL//\//--}/snapshots/$PINNED_REVISION"
view="$HF_CACHE/hyperflare-qwen4/${PINNED_MODEL//\//-}-$PINNED_REVISION"
export_cmd=("$IGNITION_BIN" export "$view" --gpus 0 --max-concurrency "$PARALLEL")
if [[ $FLARE_PROFILE != mtp ]]; then
  if (( PARALLEL > 1 )); then
    (( DFLASH_IMAGE_SLOTS <= PARALLEL )) || die 'DFLASH_IMAGE_SLOTS cannot exceed PARALLEL for a batch export'
    CORE_MARKER=$BATCH_CORE_MARKER
    export_cmd+=(--image-concurrency "$DFLASH_IMAGE_SLOTS")
  fi
  # Target projection conversion changes logits; keep it opt-in.
  scope=draft
  if [[ $FLARE_PROFILE == dflash2-mxfp8 ]]; then scope=all; fi
  export_cmd+=(--speculative-method dflash2 --mtp-draft-tokens 7 --online-mxfp8
               --online-mxfp8-scope "$scope" --draft-head-quantization nvfp4)
else
  export_cmd+=(--mtp-expert-quantization nvfp4)
fi
if [[ $DRY_RUN == 1 ]]; then
  log "Would verify $PINNED_MODEL@$PINNED_REVISION in $snapshot and download missing pinned files"
  printf 'Would run:'; printf ' %q' "${export_cmd[@]}"; printf '\n'
  log "Would record the exported model.safetensors path in $CORE_MARKER"
  exit 0
fi

command -v python3 >/dev/null || die 'python3 is required to verify the checkpoint'
command -v -- "$IGNITION_BIN" >/dev/null || die "ignition not found: $IGNITION_BIN"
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

checkpoint_view() { python3 -I scripts/qwen4_view.py "$@"; }
if verification=$(checkpoint_view --state "$STATE_DIR" "$snapshot" "$view" 2>&1); then
  printf '%s\n' "$verification"
else
  status=$?
  printf '%s\n' "$verification" >&2
  # Only missing pinned files are repairable; never overwrite mismatched cache items.
  [[ $status == 1 ]] || exit "$status"
  command -v hf >/dev/null || die 'hf is required to download missing checkpoint files'
  files=$(checkpoint_view --list-files)
  mapfile -t assets <<< "$files"
  log "Downloading $PINNED_MODEL@$PINNED_REVISION"
  HF_HOME="$HF_CACHE" hf download "$PINNED_MODEL" --revision "$PINNED_REVISION" --cache-dir "$hub" "${assets[@]}"
  checkpoint_view --state "$STATE_DIR" "$snapshot" "$view"
fi

output=$(mktemp "$STATE_DIR/.prepare.XXXXXXXX")
trap 'rm -f -- "$output"' EXIT
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN API_KEY SECOND_API_KEY TENSORFOLD_API_KEY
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
