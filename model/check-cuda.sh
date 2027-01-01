#!/usr/bin/env bash
# Raw graph replay is a test-only feature. Don't replace the production extension.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
umask 077
release=$(PYTHONPATH=tools python3 -B -c 'import stack; print(stack.get()["latest"])')
exporter=$PWD/work/tools/exporter-$release-multi-vision-r2
export PYO3_PYTHON="$exporter/venv/bin/python" CARGO_HOME="$PWD/work/tools/cache/cargo"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} HF_HUB_OFFLINE=1
export PATH="$exporter/rust/bin:$CUDA_HOME/bin:$PATH"
"$PYO3_PYTHON" -B -m pytest --version
qual=$(mktemp -d "$PWD/work/qualification.XXXXXXXX")
trap 'rm -rf -- "$qual"' EXIT
# Exercise the exact installed recipe with 0.8.1's test fixtures, never patch the installation.
fixtures=model/patches/hyperflare-recipes-081-fixtures.patch
PYTHONPATH=tools python3 -B -c 'import stack, sys, toolchain; toolchain.verify_input(sys.argv[1], stack.inputs()[sys.argv[1]])' "$fixtures"
git init -q "$qual/recipe"
cp -a "$exporter/recipes"/{hyperflare_recipes,qualify,tests} "$qual/recipe/"
git -C "$qual/recipe" apply "$PWD/$fixtures"
(
    cd "$qual/recipe"
    CUDA_VISIBLE_DEVICES='' "$PYO3_PYTHON" -B -m pytest -p no:cacheprovider -q \
        tests/preparation/test_{tuning,benchmark_contract}.py \
        tests/recipes/test_qwen38_{activation_precision,bootstrap,preparation_cleanup,vision_state}.py
)
"$exporter/rust/bin/cargo" build --release --locked --offline --target-dir "$qual" \
    --manifest-path "$exporter/hyperflare/heliopause/Cargo.toml" --features extension-module,qualification
ln -s "$qual/release/libflare_heliopause.so" "$qual/flare_heliopause.so"
export PYTHONPATH="$qual:$exporter/recipes${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES=0 FLARE_RUN_CUDA_TESTS=1 "$PYO3_PYTHON" -B -m pytest -p no:cacheprovider -q \
    "$exporter/recipes/tests/components/test_draft_head_cuda.py" \
    "$exporter/recipes/tests/recipes/test_qwen38_gdn_recovery_cuda.py"
