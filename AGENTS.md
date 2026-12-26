# AGENTS.md

## Project Overview

`Qwen4-hyperflare` prepares, locally signs, serves, and benchmarks **Qwen4-35B-A3B-Unbound-NVFP4** (and pinned alternative Qwen4 checkpoints/adapters) on a single **NVIDIA DGX Spark (GB10 / SM121, Ubuntu `aarch64`, Python 3.12)** using **NVIDIA Hyperflare** (`Ignition` for core export and native Rust `flare` for OpenAI-compatible serving on `127.0.0.1:8888/v1`).

The default profile (`dflash2-mxfp8`, `PARALLEL=8`, `DFLASH_IMAGE_SLOTS=2`) pairs Unbound NVFP4 with the Dari Agent DFlash2 drafter and packed short-text prefill. `FLARE_VERSION` selects one Hyperflare release per managed launch, and that release builds the Ignition exporter, the Flare runtime and the core record. Unset, it resolves to 0.7.11 for the default Unbound `dflash2-mxfp8` family (Dari, Prexon or Psionic) and for `TARGET_HEAD_QUANTIZATION=bf12`, and to 0.7.5 for the older profiles and experiments. On the default profile, both tools come from the same Hyperflare 0.7.11 revision. The 0.7.11 exporters pass `--no-gpu-kv-codec`. The patched 0.7.11 Flare build includes stacked turn retention and an 8-entry scoped per-attachment vision embedding cache.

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
  - `qwen4_view.py`, `qwen4_convert.py`, `qwen4_bf16.py`, `qwen4_merge.py`, `qwen4_nvidia.py`, `qwen4_eidonix.py`, `qwen4_swift.py` — hash-verified checkpoint view builders and format/adapter converters (never execute remote model-repo Python or mutate raw Hugging Face snapshots).
- `patches/` — pinned unified diffs for `hyperflare-inference`, `hyperflare-recipes`, and `flashinfer` (`hyperflare-qwen4-*.patch`, `hyperflare-vision-embeddings.patch`, `hyperflare-multi-vision.patch`, `flashinfer-*.patch`, etc.).
- `requirements/`
  - `uv-079.lock`: frozen dependency lockfile for the managed 0.7.11 Ignition exporters. The upstream lock is unchanged from 0.7.9 through 0.7.11.
  - `uv.lock` — frozen dependency lockfile for legacy 0.7.5 exporter profiles and experiments.
  - `media.txt` — hash-pinned wheels (`--require-hashes --only-binary :all:`) for the optional local CPU media/PDF/video environment (`work/media`).
- `tools/`
  - Lifecycle & setup: `qwen4_service.py`, `qwen4_setup.py`, `qwen4_assets.py`, `spark_prereqs.py`, `hyperflare_ready.py`.
  - Clients & media bridge: `client.py`, `smart_client.py`, `conversation.py`, `request_policy.py`, `context_select.py`, `media_gateway.py`, `media_input.py`, `media_worker.py`, `image_worker.py`, `video_worker.py`, `pdf_worker.py`, `document_input.py`, `temporal_input.py`, `hybrid_ocr.py`.
  - Smoke checks & benchmarks: `visioncheck.py`, `videocheck.py`, `pdfcheck.py`, `thinkcheck.py`, `toolcheck.py`, `lengthcheck.py`, `bench.py`, `bench_streams.py`, `bench_eight.py`, `bench_media.py`, `bench_mixed.py`, `bench_image_replay.py`, `bench_prefill.py`, `bench_agents.py`, `bench_agentperf.py`, `bench_tasks.py`, `bench_repair_loop.py`, `bench_fidelity.py`, `bench_scheduler.py`, `bench_responses.py`, `bench_locality.py`, `bench_turn_retention.py`, `bench_restore_load.py`, `bench_temporal.py`, `bench_draft_mix.py`, `fit_draft.py`, `compare_draft_mix.py`, `qualification.py`, `quality_lab.py`, etc.
  - Unit tests: `tools/test_*.py` (standard-library `unittest` suite + standalone `tools/test_bench_stats.py`).
- `.github/workflows/offline.yml` — Ubuntu 24.04 Python 3.12 CI running `scripts/check-offline.sh`, isolated media worker tests, and `recipe-cpu` patch checks.

## Verified Commands

### Offline CPU Validation (No GPU, Server, or Weights Required)

```bash
# Syntax-check all shell scripts and run the full CPU unittest suite + stats check
scripts/check-offline.sh

# Run a single unittest module during development
python3 -B -m unittest discover -s tools -p 'test_qwen4_lifecycle.py' -v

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

There is no configured Python linter, formatter, or package build command; rely on `scripts/check-offline.sh` and `.github/workflows/offline.yml`.

## Conventions & Safety Invariants

- **Literal `.env` parsing:** `scripts/config.sh` parses `.env` as data, never sourcing it as shell code. Reject unknown keys and shell expansions (`~`, `$HOME`). Precedence is CLI flags > exported environment variables > `.env` > defaults.
- **Pinned digests & patch hygiene:** Every downloaded binary (`flare`, `uv`, Rust sysroot), checkpoint shard, drafter, and patch digest is verified in `tools/qwen4_assets.py`, `tools/qwen4_setup.py`, and `scripts/qwen4_*.py`. Never disable SHA-256 verification, execute Python code from Hugging Face repositories, or modify raw snapshots in `$HF_CACHE/hub` (always publish normalized views under `$HF_CACHE/hyperflare-qwen4`).
- **Core record separation:** Incompatible export geometries, drafters, target conversions, kernel profiles, or vision-cache modes must map to distinct `$STATE_DIR/core-*.path` markers so an incompatible signed core is never silently reused. Every 0.7.11 record carries `-0.7.11`; 0.7.5 records keep their untagged names.
- **One release per managed launch:** `scripts/config.sh` resolves the release once and exports it as `QWEN4_RELEASE`. The exporter, the runtime and the core record all derive from it. Never add a second place that chooses a version. `FLARE_VERSION` accepts `0.7.5` and `0.7.11`. It accepts `0.7.7` and `0.7.9` only with a custom `FLARE_BIN`, and the exporter then stays the 0.7.5 family. Reject any setting that the selected release cannot build. Never pair an exporter from one release with a managed runtime from another.
- **Sandboxed media & client safety:** Media conversion workers (`image_worker.py`, `video_worker.py`, `pdf_worker.py`, `media_gateway.py`) drop privileges with `libseccomp` and process limits; inference clients ignore ambient proxy variables, refuse HTTP redirects, and never send API keys over non-loopback plaintext HTTP.
- **State & secret hygiene:** Keep `STATE_DIR` (`0700`, contains private development signing key and trust store), `.env`, `flare.log`, and `work/` artifacts out of Git. Never fabricate benchmark numbers or alter historical runs in `BENCHMARKS.md`.
