# AGENTS.md

## Project Overview

`Qwen4-hyperflare` prepares, locally signs, serves, and benchmarks **Qwen4-35B-A3B-Unbound-NVFP4** (and pinned alternative Qwen4 checkpoints/adapters) on a single **NVIDIA DGX Spark (GB10 / SM121, Ubuntu `aarch64`, Python 3.12)** using **NVIDIA Hyperflare** (`Ignition` for core export and native Rust `flare` for OpenAI-compatible serving on `127.0.0.1:8888/v1`).

The default profile (`dflash2-mxfp8`, `PARALLEL=8`, `DFLASH_IMAGE_SLOTS=2`) pairs Unbound NVFP4 with the Dari Agent DFlash2 drafter, packed short-text prefill, and an eight-entry scoped attachment cache. The launcher uses one pinned release for the exporter, runtime, and core record. `FLARE_VERSION` unset or empty selects the latest pin, currently the only one, 0.7.11. Every export passes `--no-gpu-kv-codec`, which exists only through `patches/hyperflare-no-gpu-kv-codec.patch`. The managed Flare source build includes stacked turn retention. Only the default profile has been exported and served on the GPU on 0.7.11. Other profiles, targets, drafters, and experiments have CPU checks only.

## Directory & File Map

- `start.sh`, `stop.sh` — Bash entrypoints sourcing `scripts/config.sh` and delegating to `tools/qwen4_service.py`.
- `.env.example` — literal `NAME=value` configuration template (`.env` is gitignored; mode `0600`).
- `README.md` — operator documentation, serving profiles, media gateway usage, and Hyperflare vs. TensorFold comparisons.
- `BENCHMARKS.md` — full GB10 experimental record and reproduction notes (preserve historical measurements).
- `scripts/`
  - `config.sh` — literal `.env` parser, allowlisted variable validation, target/drafter/profile resolution, release resolution (exported as `QWEN4_RELEASE`), and core marker naming.
  - `prepare.sh` — checkpoint verification, view/adapter normalization, managed exporter selection, and Ignition core export.
  - `check-offline.sh` — CPU-only CI gate (`bash -n` across shell scripts, `unittest` discovery under `tools/`, and `tools/test_bench_stats.py`).
  - `check-recipe.py` — extracts and runs CPU numeric regressions against a patched `hyperflare-recipes` checkout.
  - `check-patches.py` — applies every shipped patch stack to every pinned release and checks pinned digests and patch coverage.
  - `qwen4_view.py`, `qwen4_convert.py`, `qwen4_bf16.py`, `qwen4_merge.py`, `qwen4_nvidia.py`, `qwen4_eidonix.py`, `qwen4_swift.py` — hash-verified checkpoint view builders and format/adapter converters (never execute remote model-repo Python or mutate raw Hugging Face snapshots).
- `patches/` — Ignition patches, managed and lab Flare runtime stacks, and Qwen4 recipe stacks for the selected release.
- `requirements/`
  - `uv.lock` — shared frozen dependency lock for all managed Ignition exporters. The upstream Python lock did not change from 0.7.9 through 0.7.11.
  - `media.txt` — hash-pinned wheels (`--require-hashes --only-binary :all:`) for the optional local CPU media/PDF/video environment (`work/media`).
- `tools/`
  - Lifecycle & setup: `qwen4_service.py`, `qwen4_setup.py`, `qwen4_runtime.py` (runtime patch set and its directory), `qwen4_assets.py`, `spark_prereqs.py`, `hyperflare_ready.py`.
  - Clients & media bridge: `client.py`, `smart_client.py`, `conversation.py`, `request_policy.py`, `context_select.py`, `media_gateway.py`, `media_input.py`, `media_worker.py`, `image_worker.py`, `video_worker.py`, `pdf_worker.py`, `document_input.py`, `hybrid_ocr.py`.
  - Smoke checks & benchmarks: `visioncheck.py`, `videocheck.py`, `pdfcheck.py`, `thinkcheck.py`, `toolcheck.py`, `lengthcheck.py`, `bench.py`, `bench_streams.py`, `bench_eight.py`, `bench_media.py`, `bench_mixed.py`, `bench_image_replay.py`, `bench_prefill.py`, `bench_agents.py`, `bench_agentperf.py`, `bench_tasks.py`, `bench_repair_loop.py`, `bench_fidelity.py`, `bench_scheduler.py`, `bench_responses.py`, `bench_locality.py`, `bench_chunk_tail.py`, `bench_turn_retention.py`, `bench_restore_load.py`, `bench_draft_mix.py`, `fit_draft.py`, `compare_draft_mix.py`, `qualification.py`, `quality_lab.py`.
  - Unit tests: `tools/test_*.py` (standard-library `unittest` suite + standalone `tools/test_bench_stats.py`).
- `.github/workflows/offline.yml` — Ubuntu 24.04 Python 3.12 CI running `scripts/check-offline.sh`, isolated media worker tests, and `scripts/check-patches.py`. The `recipe-cpu` job applies the base and multi-vision patches before running `scripts/check-recipe.py` on the pinned recipes.

## Verified Commands

### Offline CPU Validation (No GPU, Server, or Weights Required)

```bash
# Syntax-check all shell scripts and run the full CPU unittest suite + stats check
scripts/check-offline.sh

# Apply every patch stack to every pinned release. Fetches sources without local repo arguments.
python3 -B scripts/check-patches.py

# Run a single unittest module during development
python3 -B -m unittest discover -s tools -p 'test_qwen4_lifecycle.py' -v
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
- **One release per launch:** `scripts/config.sh` resolves `FLARE_VERSION` once and exports `QWEN4_RELEASE`. Only versions in `pinned_releases` and `RELEASES` are supported. The exporter, runtime, and core record all derive from that selection. Profiles, cache settings, and explicit executable or core paths do not change it. Reject unsupported combinations rather than downgrading.
- **Patch stacks:** Keep one exporter variant per launch. Port each retained stack to the selected pin or remove it when the pinned sources provide the behavior. Apply manual runtime lab stacks on top of the ten managed patches in `VISION_PATCHES` order (`tools/qwen4_runtime.py`). The runtime directory name includes a digest of that set, so changing it installs a new build. CI runs `scripts/check-patches.py` on every pinned release. Use `--hyperflare DIR --recipes DIR` to reuse local repositories containing the pinned commits.
- **Sandboxed media & client safety:** Media conversion workers (`image_worker.py`, `video_worker.py`, `pdf_worker.py`, `media_gateway.py`) drop privileges with `libseccomp` and process limits; inference clients ignore ambient proxy variables, refuse HTTP redirects, and never send API keys over non-loopback plaintext HTTP.
- **State & secret hygiene:** Keep `STATE_DIR` (`0700`, contains private development signing key and trust store), `.env`, `flare.log`, and `work/` artifacts out of Git. Never fabricate benchmark numbers or alter historical runs in `BENCHMARKS.md`.
