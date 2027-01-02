# AGENTS.md

## Project Overview

`Qwen4-hyperflare` prepares, locally signs, serves, and benchmarks **Qwen4-35B-A3B-Unbound-NVFP4** (and pinned alternative Qwen4 checkpoints/adapters) on a single **NVIDIA DGX Spark (GB10 / SM121, Ubuntu `aarch64`, Python 3.12)** using **NVIDIA Hyperflare** (`Ignition` for core export and native Rust `flare` for OpenAI-compatible serving on `127.0.0.1:8888/v1`).

The default profile (`dflash2-mxfp8`, `PARALLEL=8`, `DFLASH_IMAGE_SLOTS=2`) pairs Unbound v1.4 NVFP4 with Tencent DSpine2, packed short-text prefill, and an eight-entry scoped attachment cache. Set `DFLASH_DRAFTER=dari` to select the previous drafter and its separate core. The launcher uses one pinned release for the exporter, runtime, and core record. `FLARE_VERSION` unset or empty selects the latest pin, currently the only one, 0.8.1. Generation `r2` pairs Recipes `4e9beaa9` and FlashInfer `2aedcc95`. Keep the generation in every managed exporter, kernel directory and core marker. Every export passes `--no-gpu-kv-codec`, which exists only through `patches/hyperflare-no-gpu-kv-codec.patch`. The managed Flare source build includes stacked turn retention. See the 0.8.1 section of `BENCHMARKS.md` for the signed GPU checks, including single-lane MTP and DFlash2, and concurrent DSpine2 and DFlash2. A passing CPU test or patch check alone does not qualify a serving profile.

## Directory & File Map

- `template.json`, `template.lock` — shared paths and their exact digests. Make shared changes in `hyperflare-template`, then use `python3 tools/template_sync.py update --from ../hyperflare-template`. Keep instance-specific changes in `model/`, `README.md`, `BENCHMARKS.md`, `AGENTS.md` and `.env.example`.
- `start.sh`, `stop.sh` — Bash entrypoints sourcing `scripts/config.sh` and delegating to `tools/service.py`.
- `.env.example` — literal `NAME=value` configuration template (`.env` is gitignored; mode `0600`).
- `README.md` — operator documentation, serving profiles, media gateway usage, and Hyperflare vs. TensorFold comparisons.
- `BENCHMARKS.md` — full GB10 experimental record and reproduction notes (preserve historical measurements).
- `scripts/` — literal `.env` parsing and release selection (`STACK_RELEASE`), export, offline checks and patch verification.
- `model/stack.json` — release, dependency and patch pins. `patches/` contains shared patches; `model/patches/` contains Qwen4-specific patches.
- `model/config.sh`, `model/env-keys.txt`, `model/prepare.sh` and `model/launch.py` — model settings, profiles, markers, checkpoint preparation, export and serving hooks.
- `model/scripts/` — checkpoint verification, view builders, converters and `check-recipe.py` CPU numeric regressions.
- `model/tools/` — draft and kernel studies, including `bench_draft_mix.py`, `fit_draft.py` and `compare_draft_mix.py`. `bench_parallel_repair.py` grades closed-loop repairs alongside images. `bench_coding_vision.py` grades scripted pairs. `bench_concurrent_traces.py` and `bench_trace_vision.py` replay fixed output budgets, not functional grades.
- `requirements/`
  - `uv.lock` — shared frozen dependency lock for all managed Ignition exporters. Use the stack manifest digest and `model/prepare.sh` version gate together.
  - `media.txt` — hash-pinned wheels (`--require-hashes --only-binary :all:`) for the optional local CPU media/PDF/video environment (`work/media`).
- `tools/`
  - Lifecycle & setup: `service.py`, `toolchain.py`, `stack.py`, `assets.py`, `spark_prereqs.py`, `hyperflare_ready.py`.
  - Clients & media bridge: `client.py`, `smart_client.py`, `conversation.py`, `request_policy.py`, `context_select.py`, `media_gateway.py`, `media_input.py`, `media_worker.py`, `image_worker.py`, `video_worker.py`, `pdf_worker.py`, `document_input.py`, `hybrid_ocr.py`.
  - Smoke checks & benchmarks: `visioncheck.py`, `videocheck.py`, `pdfcheck.py`, `thinkcheck.py`, `toolcheck.py`, `lengthcheck.py`, `bench.py`, `bench_streams.py`, `bench_eight.py`, `bench_media.py`, `bench_mixed.py`, `bench_image_replay.py`, `bench_prefill.py`, `bench_agents.py`, `bench_agentperf.py`, `bench_tasks.py`, `bench_repair_loop.py`, `bench_fidelity.py`, `bench_scheduler.py`, `bench_responses.py`, `bench_locality.py`, `bench_chunk_tail.py`, `bench_turn_retention.py`, `bench_restore_load.py`, `qualification.py`, `quality_lab.py`.
  - Unit tests: `tools/test_*.py` and `model/tests/test_*.py` (standard-library `unittest` suite + standalone `tools/test_bench_stats.py`).
- `.github/workflows/offline.yml` — Ubuntu 24.04 Python 3.12 CI running `scripts/check-offline.sh`, isolated media worker tests, and `scripts/check-patches.py`. The `model` job runs `model/ci.sh` to apply the base and multi-vision patches before running `model/scripts/check-recipe.py` on the pinned recipes.

## Verified Commands

### Offline CPU Validation (No GPU, Server, or Weights Required)

```bash
# Syntax-check all shell scripts and run the full CPU unittest suite + stats check
scripts/check-offline.sh

# Apply every patch stack to every pinned release. Fetches sources without local repo arguments.
python3 -B scripts/check-patches.py

# Run a single unittest module during development
PYTHONPATH=tools:model/tools:model/scripts python3 -B -m unittest discover -s model/tests -p 'test_qwen4_lifecycle.py' -v
(cd tools && python3 -B -m unittest test_repo_workflow)

# Optional media decoder tests (Linux with libseccomp.so.2 and requirements/media.txt installed)
python3 -m pip install --require-hashes --only-binary=:all: -r requirements/media.txt
(cd tools && python3 -B -m unittest test_media_input test_video_worker test_pdf_worker \
  test_document_input test_media_gateway test_media_cases test_bench_media test_pdfcheck)
```

### Serving & Core Preparation (DGX Spark GB10, Linux `aarch64`, Python 3.12)

```bash
# Preview resolved runtime, core marker, and flags without side effects
./start.sh --dry-run

# Export a signed core without starting the server (server must be stopped)
scripts/prepare.sh

# Start, restart, or stop the managed native Flare server (default 127.0.0.1:8888)
./start.sh
./start.sh restart
./stop.sh

# Client and smoke checks against a running loopback server
python3 tools/client.py --stream --max-tokens 128 'What is 27 times 31?'
work/media/bin/python tools/visioncheck.py
work/media/bin/python tools/videocheck.py
work/media/bin/python tools/pdfcheck.py
```

There is no configured Python linter, formatter, or package build command. Use `scripts/check-offline.sh`, `scripts/check-patches.py`, and the checks in `.github/workflows/offline.yml`.

## Conventions & Safety Invariants

- **Literal `.env` parsing:** `scripts/config.sh` parses `.env` as data, never sourcing it as shell code. It rejects unknown keys and does not expand `~` or `$HOME`. Precedence is CLI flags > exported environment variables > `.env` > defaults.
- **Pinned digests and patch hygiene:** The runtime builds from pinned source. The installer verifies the downloaded uv and Rust archives, lock, and managed patches. The checkpoint and view builders verify pinned weights and drafters. Never disable SHA-256 verification, execute Python code from Hugging Face repositories, or modify raw snapshots in `$HF_CACHE/hub`. Publish normalized views under `$HF_CACHE/hyperflare-qwen4`.
- **Core record separation:** Incompatible export geometries, drafters, target conversions, recipe variants, or vision-cache modes use distinct `$STATE_DIR/core-*.path` markers. Every marker includes the release. Never reuse an untagged record or a record exported by another release.
- **One release per launch:** `scripts/config.sh` resolves `FLARE_VERSION` once and exports `STACK_RELEASE`. Only versions in `model/stack.json` under `releases` are supported. The exporter, runtime, and core record all derive from that selection. Profiles, cache settings, and explicit executable or core paths do not change it. Reject unsupported combinations rather than downgrading.
- **Patch stacks:** Keep one exporter variant per launch. Port each retained stack to the selected pin or remove it when the pinned sources provide the behavior. Apply manual runtime lab stacks on top of the seven managed patches in `runtime.patches` order (`model/stack.json`). A positive `PREFIX_COALESCE_MS` selects a separate managed runtime with `runtime.coalesce_patch` last, not a new exporter or core. Each runtime directory includes a digest of its patch set. CI runs `scripts/check-patches.py` on every pinned release. Use `--hyperflare DIR --recipes DIR` to reuse local repositories containing the pinned commits.
- **Sandboxed media & client safety:** Media conversion workers (`image_worker.py`, `video_worker.py`, `pdf_worker.py`, `media_gateway.py`) drop privileges with `libseccomp` and process limits; inference clients ignore ambient proxy variables, refuse HTTP redirects, and never send API keys over non-loopback plaintext HTTP.
- **State & secret hygiene:** Keep `STATE_DIR` (`0700`, contains private development signing key and trust store), `.env`, `flare.log`, and `work/` artifacts out of Git. Never fabricate benchmark numbers or alter historical runs in `BENCHMARKS.md`.
