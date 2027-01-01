#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.1+cpu'
python -m pip install --only-binary=:all: --index-url https://pypi.org/simple 'pytest==9.2.0'

recipe_pin=$(PYTHONPATH=tools python -B -c 'import stack; s = stack.get(); print(s["sources"]["recipes"], s["releases"][s["latest"]]["recipes"])')
read -r recipe_source recipe_rev <<< "$recipe_pin"
recipe_dir=$(mktemp -d "${RUNNER_TEMP:-/tmp}/qwen4-recipes.XXXXXXXX")
trap 'rm -rf -- "$recipe_dir"' EXIT
git -C "$recipe_dir" init -q
git -C "$recipe_dir" fetch --no-tags --depth 1 "https://github.com/$recipe_source.git" "$recipe_rev"
git -C "$recipe_dir" checkout --detach FETCH_HEAD
git -C "$recipe_dir" apply "$PWD/model/patches/hyperflare-qwen4-079-base.patch"
git -C "$recipe_dir" apply "$PWD/model/patches/hyperflare-qwen4-gdn-verify.patch"
git -C "$recipe_dir" apply "$PWD/model/patches/hyperflare-qwen4-079-multi-vision.patch"
git -C "$recipe_dir" apply "$PWD/model/patches/hyperflare-qwen4-transformers-5251.patch"
python -B model/scripts/check-recipe.py "$recipe_dir"
