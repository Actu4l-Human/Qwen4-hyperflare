# Qwen4 on DGX Spark with NVIDIA Hyperflare

Serve [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) on **one GB10** at `http://127.0.0.1:8888/v1`. This variant of Actu4l-Human/Qwen4 replaces its TensorFold Docker build with [Hyperflare](https://github.com/NVIDIA/hyperflare-inference). No Docker, Zig, TensorFold or TensorFlow installation is needed.

**Ignition prepares; Flare serves.** A Hub checkpoint, a TensorFold view and a Hyperflare core are different things. `scripts/prepare.sh` verifies the source files and exports a signed, GPU-specific core with the [official Qwen4 recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/58c86ad8f931b2b603a00323cc8a009b7f67c981/docs/models/qwen38.md). `./start.sh` launches the native Rust server, not a Python inference server. Keep the primary core file, its companions and the signing profile together in their respective locations.

[Benchmarks: Hyperflare vs. TensorFold](#benchmarks-hyperflare-vs-tensorfold) · [DFlash2 setup](#single-lane-gb10-performance-profile)

## Quick start

Use a non-root Linux account on the Spark. The launcher requires Bash, Linux pidfds, `/proc` and a working NVIDIA driver. Use **Python 3.12** for the launcher and tools: it is the version used in CI and required by the pinned exporter. Python 3.10 is only the launcher's syntax floor, not a supported runtime. Run commands from this checkout. **Start with a new `.env`** if migrating from TensorFold; see [.env.example](.env.example). Preview the cold path without any downloads, GPU work or state changes:

```bash
./start.sh --dry-run
```

### Already have a signed Qwen4 core?

Install a compatible [Flare CLI](https://github.com/NVIDIA/hyperflare-inference/blob/main/QUICKSTART.md) on `PATH`. Use a single-GPU GB10 export of the intended checkpoint. For a core signed elsewhere, supply the publisher's **public** profile, not their signing key.

```bash
export FLARE_CORE=/data/qwen4/model.safetensors
# export FLARE_PUBLISHER_KEYS=/data/qwen4/publisher.json
./start.sh --foreground
```

This bypasses source checkpoint download and export. **You select the weights** with `FLARE_CORE`: check `flare inspect "$FLARE_CORE" --plain` and the publisher before using it. A serving alias alone doesn't establish checkpoint provenance. Do not pass a raw model shard.

### Prepare from the pinned checkpoint

Use Python 3.12, `uv`, Git, the CUDA toolkit (`nvcc`, CUPTI), Rust/Cargo and the [native build prerequisites](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/docs/model-preparation.md#environment-setup). Allow space for the **43.66 GiB source checkpoint plus** the separate core, export staging, build dependencies and kernel caches. Export runs GPU tuning and graph capture. Use an idle Spark. Don't assume the previous engine's memory or performance figures apply.

Build the exporter and native server from the same Hyperflare commit. Use the [dependency snapshot](requirements/uv.lock), which resolves the FlashInfer fork to [`03328b4a663864ef233962fa633f28043ef5acdd`](https://github.com/local-inference-lab/flashinfer/commit/03328b4a663864ef233962fa633f28043ef5acdd), not today's `main`. The commands below create fresh tool checkouts under ignored `work/`. Do not sync the recipe checkout separately: its upstream dependency declarations still point at moving branches.

```bash
(
  set -e
  mkdir -p work
  git clone https://github.com/NVIDIA/hyperflare-inference.git work/hyperflare
  git -C work/hyperflare checkout --detach 15547d84c9c1b04e965df2614c223a0ed7325a37
  git clone https://github.com/local-inference-lab/hyperflare-recipes.git work/recipes
  git -C work/recipes checkout --detach 58c86ad8f931b2b603a00323cc8a009b7f67c981
  printf '%s  %s\n' af98728d3c949900d4bdb342e3e8e754d32bf49cbe482a44b134cd7dad86297a patches/hyperflare-qwen4-ple.patch | sha256sum --check --strict
  git -C work/recipes apply "$PWD/patches/hyperflare-qwen4-ple.patch"
  cargo build --release --locked --manifest-path work/hyperflare/flare-cli/Cargo.toml
)
```

**New and existing installations:** run this next block once on the pinned Hyperflare checkout, with the recipe patch already applied. It upgrades [Pillow to 13.0.0](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html) and removes [Accelerate](https://github.com/advisories/GHSA-4j2p-28q2-5m79), which Qwen4 preparation does not need. PyTorch and TorchVision remain pinned directly. Updating the lock alone is not sufficient: upstream also pulls in Accelerate through the Transformers `torch` extra.

```bash
(
  set -e
  printf '%s  %s\n' fcc6aabe3d0f7197bd26dad811872e908e0a6536a8c9ecced7926a2cac511871 patches/hyperflare-prepare-deps.patch | sha256sum --check --strict
  git -C work/hyperflare apply "$PWD/patches/hyperflare-prepare-deps.patch"
  cp requirements/uv.lock work/hyperflare/uv.lock
  uv sync --locked --project work/hyperflare --python 3.12 --extra prepare
  uv pip install --python work/hyperflare/.venv/bin/python --no-deps --no-build-isolation ./work/recipes
)
```

The recipe patch handles two differences in this checkpoint: the FP32 embedding-table scale must convert losslessly to BF16, and the gate and up projections of an expert can have distinct NVFP4 weight scales. The export keeps those factors separate and still requires a shared input scale. If you already have `ignition` installed, use the patched recipe environment for this export. Serving a prepared core does not need the patch.

In each shell, put the built tools on `PATH`. The preparation environment includes the `hf` downloader. If needed, supply `HF_TOKEN` through protected credential storage for downloads only.

```bash
export PATH="$PWD/work/hyperflare/flare-cli/target/release:$PWD/work/hyperflare/.venv/bin:$PATH"
flare --version
ignition export --help
scripts/prepare.sh
./start.sh --foreground
```

Preparation checks the [pinned revision](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/2925ce097da1f7840a408eb57cc64f5460ef07f2) and uses a separate view of its ModelOpt shards and compatible tokenizer. No Python from the model repository is run. The source files stay unchanged. Ignition prepares vision and embedded MTP, quantizing the checkpoint's BF16 draft experts to NVFP4 for the core. A successful export records the absolute primary file in `$STATE_DIR/core.path`. Ordinary starts reuse it. If there is no record and `FLARE_CORE` is unset, start runs preparation automatically unless `PREPARE=0`.

### First use and requests

Flare verifies the core and weights. **Review the signing fingerprint, publisher namespace and terms in the foreground terminal.** Approve only if you trust them. The launcher never pre-approves a key. For a default local export, Ignition creates a development signing key and public profile under `~/.config/flare/`; keep the private key secret. See [publisher trust](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/signing.md).

Wait for `Hyperflare ready` after the health, model and chat checks. In a second terminal:

```bash
curl -fsS http://127.0.0.1:8888/v1/models
python3 tools/client.py --stream --max-tokens 128 'What is 27 times 31?'
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-Unbound-NVFP4","messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'
```

Use Ctrl-C to finish the foreground run. Once trusted, `./start.sh` starts in the background with output appended to `$STATE_DIR/flare.log`. Start again to probe an existing matching process, `./start.sh restart` to apply new settings, or `./stop.sh` to send SIGTERM and retain the core. Restart inspects a replacement before stopping the previous process but cannot restore it if GPU loading fails. Stay with the same user and state directory. Treat logs, cache files and keys as private.

## Single-lane GB10 performance profile

Use `dflash2` to preserve the target checkpoint's precision. For faster decoding at the cost of different numerical results, try `dflash2-mxfp8`. Use the same profile for preparation **and** launch. Unset `FLARE_CORE` in both the shell and `.env`: an explicit file overrides the selected export, it does not convert weights.

```bash
export FLARE_PROFILE=dflash2 PARALLEL=1
scripts/prepare.sh
./start.sh --foreground
```

The pinned recipe downloads [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) into Ignition's `paths.hub_cache` (normally `~/.cache/huggingface/hub`, independent of `HF_CACHE`). Both profiles use seven draft positions, MXFP8 draft projections, an NVFP4 draft head and adaptive verification (alpha 1.5, up to seven verification rows for one active lane). Only `dflash2-mxfp8` also converts eligible BF16 **target** projections, including the vocabulary head. The source checkpoint stays unchanged. The target still verifies proposals, but conversion can change answers. Test your prompts before switching.

DFlash2 keeps the 19.1 GiB embedding table in RAM. GPU prefix reuse remains enabled; host and disk prefix retention are disabled. Use `mtp` for a smaller memory footprint. For all managed directory exports, Linux read-ahead overlaps loading the embedding table with Flare's full weight verification. Explicit `FLARE_CORE` paths and packed cores skip this optimization.

**Quality is workload-dependent.** Each profile passed the red-circle/blue-square vision smoke test. On a separate 22-case sample of the local math, structured-output, long-context and image graders, single-lane `dflash2` passed 12 and `dflash2-mxfp8` passed 14. Both missed some long-context totals, OCR and diagram questions. This small sampled run does not establish quality equivalence. For multi-turn use, keep prior messages intact: changing only the end of one large message did not reliably reuse its prefix, while appending chat turns did.

## Concurrent requests on one GB10

For multiple active clients, stop the server first and export a batch core. Choose `PARALLEL=1` for single-request speed or `2`–`8` to reduce queueing under concurrent load. More lanes improve aggregate throughput but can slow each individual stream. They share the KV token budget. One vision slot is reserved; additional image requests queue.

```bash
export FLARE_PROFILE=dflash2 PARALLEL=8
scripts/prepare.sh
./start.sh --foreground
```

The batch profile uses Flare's full packed verification catalog. The seven-row limit is a **total** budget, so applying it to eight lanes would prevent useful speculation. You can serve fewer active lanes than the prepared capacity, for example `./start.sh --parallel 4`. To increase capacity beyond the current batch export, stop and prepare again with the larger `PARALLEL` value.

Each DFlash2 profile records its single-lane core in `$STATE_DIR/core-<profile>.path` and the latest batch core in `$STATE_DIR/core-<profile>-batch.path`. Switching back to `PARALLEL=1` selects the original single-lane export. MTP still uses `core.path`. Set `PREPARE=0` to fail instead of automatically exporting a missing core.

### Choosing a profile on DGX Spark

On one GB10 with a shared 262,144-token KV budget, the faster target conversion helped generation but cost some prompt throughput. Use the original precision for long input and short answers, and try MXFP8 for sustained generation. No change to the target checkpoint on disk is needed.

| Measurement | `dflash2` | `dflash2-mxfp8` |
|---|---:|---:|
| Single lane: code decode, tokens/s | 89.45 | 104.70 |
| Single lane: chat decode, tokens/s | 63.97 | 68.78 |
| Single lane: 25,182-token prefill, tokens/s | 6,078 | 5,858 |
| Single lane: 219,980-token time to first token | 39.91 s | 41.55 s |
| Eight lanes: eight distinct mixed prompts, aggregate tokens/s | 210.07 | 217.34 |
| Eight lanes: repeated code prompt, aggregate tokens/s | 354.4 | 402.2 |
| Eight lanes: repeated prose prompt, aggregate tokens/s | 288.9 | 290.7 |

Single-lane results use the matched workloads described below: five decode trials, three 25K prompts and one 220K prompt per profile. On six other coding prompts and six other prose prompts per profile, total generated intervals divided by total decode time improved from 94.0 to 106.2 and 52.1 to 57.5 tokens/s respectively. Seeds do not guarantee identical sampled text.

Batch figures are medians of three bursts of eight clients, each capped at 160 output tokens. The mixed test sent four different coding tasks and four different prose tasks per burst. The repeated-prompt test shares the prompt and seed across clients; its aggregate rate is **not** a single user's decode rate. To repeat that test, run this against a fresh eight-lane server for each profile:

```bash
python3 tools/bench_streams.py http://127.0.0.1:8888 --streams 1,2,4,8 --sizes 8000,32000 --tokens 160 --reps 3 --seed 9001
```

## Benchmarks: Hyperflare vs TensorFold

In the earlier single-lane comparison on one DGX Spark GB10, **Hyperflare with DFlash2 decoded code 7.1% faster than TensorFold**. Chat decode was effectively tied. Both Hyperflare profiles processed prompts faster than TensorFold at every length tested. At 219,980 input tokens, DFlash2 delivered the first token **33 seconds sooner** than TensorFold in a single run. These historical results predate the optional MXFP8 target conversion.

We ran each configuration separately with the same Qwen4-35B-A3B-Unbound-NVFP4 checkpoint, one active inference lane, a 262,144-token KV budget, vision enabled and thinking disabled. TensorFold v1.4.2 (build `74b1eb92f852`) used embedded MTP. Hyperflare [15547d84](https://github.com/NVIDIA/hyperflare-inference/tree/15547d84c9c1b04e965df2614c223a0ed7325a37) used either the default MTP profile or the [adaptive DFlash2 profile](#single-lane-gb10-performance-profile). The DFlash2 results include the RAM-resident embedding table, so the comparison measures the whole profile, not just the drafter.

### Generation speed

Output tokens per second, higher is better. **Decode** measures server generation only. **Two-client throughput** counts total tokens over elapsed time, including prefill and queueing on the single lane.

| Workload | TensorFold MTP | Hyperflare MTP | Hyperflare DFlash2 |
|---|---:|---:|---:|
| Code decode | 85.99 | 79.56 | 92.11 |
| Chat decode | 63.35 | 62.44 | 62.95 |
| Code, two-client throughput | 86.31 | 83.65 | 93.17 |
| Prose, two-client throughput | 64.54 | 63.15 | 63.11 |

Decode results are medians of five requests per workload. Two-client results are medians of three bursts. We matched prompts and seeds across configurations, capped replies at 256 tokens and used top-p 0.95 and top-k 20. Temperature was 0.7 for code and bursts, and 1.0 for single-client chat.

### Prompt processing and time to first token

Each cell shows **prefill throughput (input tokens/s) / time to first token (seconds)**. Higher throughput and shorter waits are better. Prefill counts only uncached tokens; time to first token is measured at the client.

| Input tokens | Runs per profile | TensorFold MTP | Hyperflare MTP | Hyperflare DFlash2 |
|---:|---:|---:|---:|---:|
| 6,322 | 3 | 3,726 / 1.70 | 5,029 / 1.26 | 5,498 / 1.16 |
| 12,618 | 3 | 3,692 / 3.42 | 5,398 / 2.35 | 6,059 / 2.10 |
| 25,182 | 3 | 3,626 / 6.95 | 5,518 / 4.59 | 6,134 / 4.12 |
| 50,315 | 3 | 3,572 / 14.11 | 5,496 / 9.20 | 6,129 / 8.25 |
| 117,876 | 1 | 3,377 / 34.95 | 5,316 / 22.29 | 5,907 / 20.08 |
| 219,980 | 1 | 3,044 / 72.34 | 4,996 / 44.30 | 5,630 / 39.34 |

The first four rows report medians for fresh synthetic prompts. The two longest prompts were measured once each. These are speed measurements, not a comparison of response quality. The comparison used [bench.py](tools/bench.py) and [bench_streams.py](tools/bench_streams.py) with the sampling settings above and extra long prompts; the default `bench.py` command alone does not reproduce the full comparison.

## Configuration

Flags override exported variables, which override literal `.env` entries. Paths should be absolute. Use `./start.sh --help` for flags.

| Setting | Default and meaning |
|---|---|
| `HOST`, `PORT` | `127.0.0.1`, `8888`. The only other bind is `0.0.0.0` with a key file. mDNS advertising is off. |
| `FLARE_API_KEY_FILE` | Optional owner-only regular file (`chmod 600`) containing one printable bearer key. Use this setting rather than a separate `server.api_key` in Flare's config so the probe has the same credential. |
| `SERVED_NAME` | `Qwen4-35B-A3B-Unbound-NVFP4`. Override when intentionally using another Qwen4 core. |
| `PARALLEL`, `--parallel` | 1, up to 8. Used at export and launch. To increase beyond the prepared capacity, stop and re-export with the larger value. |
| `CONTEXT`, `--context` | 262144 **shared** KV tokens (`--kv-cache-limit`), not a per-request allocation. Actual capacity depends on the prepared core and free memory. |
| `FLARE_CORE`, `--core` | Explicit primary `.safetensors` path instead of the local export record. |
| `FLARE_PUBLISHER_KEYS` | Optional public publisher profile for `flare inspect` and `flare run`. |
| `FLARE_TRUST_STORE` | Optional absolute path to a private Flare trust store. Does not grant new approvals. |
| `FLARE_PROFILE` | `mtp` (default), `dflash2` (original target precision), or `dflash2-mxfp8` (opt-in target conversion). |
| `FLARE_BIN`, `IGNITION_BIN` | `flare`, `ignition` on `PATH`, or paths to the executables. |
| `STATE_DIR`, `HF_CACHE` | Private `${XDG_STATE_HOME:-$HOME/.local/state}/qwen4-hyperflare` and Hub home `${HF_HOME:-$HOME/.cache/huggingface}`. Ignition separately manages its core cache, normally `~/.cache/flare/cores`. |
| `PREPARE`, `FOREGROUND`, `DRY_RUN` | `auto` or `0` (never auto-export); foreground and dry run are each `0` or `1`. |
| `INSPECT_TIMEOUT`, `WAIT_TIMEOUT`, `STOP_TIMEOUT` | 60 seconds for core inspection (1–3600), 600 seconds for readiness and 30 seconds for graceful shutdown. The inspection limit does not apply to export. |

Stop the managed server with `./stop.sh` before preparing a new core. Neither automatic nor standalone preparation starts an export while the server is active. If a replacement core already exists, `./start.sh restart` inspects it before stopping the current service.

Keep loopback for personal use. For remote use prefer an SSH tunnel; a wildcard bind provides **no TLS**, and Hyperflare's health, metrics and worker endpoints remain public even with authentication. The Python client reads `API_URL` and `API_KEY` from its environment, not `.env`; it will not send a key over non-loopback HTTP.

## Verification and compatibility

For a running server, `python3 tools/bench.py` reads Hyperflare's final streaming `timings` and OpenAI `usage` fields. Use `DECODE_ONLY=1 python3 tools/bench.py` to skip the large prefill prompts. Use a Flare build with request timings; older builds may omit them.

For matched sampling, use `python3 tools/bench.py --seed 8321` or `python3 tools/bench_streams.py http://127.0.0.1:8888 --seed 8321`. Both disable thinking and report the requested settings separately from the server's advertised sampling limits. A successful response does not prove the server used the requested temperature. TTFT starts at the request and ends at the first streamed content or reasoning text. Prefill throughput is based on uncached tokens; the streams tool reports the median of individual rates, not the ratio of two medians.

`scripts/check-offline.sh` runs Bash syntax checks and the Python tests, including the standalone benchmark-statistics check. The launcher tests exercise local HTTP processes, not CUDA inference.

The separate `recipe-cpu` CI job applies the patch to a disposable checkout of the pinned recipe. It runs the two embedded numeric tests with CPU PyTorch: lossless BF16 scale conversion (including invalid inputs) and `[up, gate]` expert gain ordering with shared input scales. `scripts/check-recipe.py` extracts only the named tests, their numerical helpers, and the real geometry definitions and prefix they depend on. This avoids loading the recipe's GPU-only imports. It does not test full recipe import, checkpoint loading, graph capture or serving.

### Manual GB10 gate for pin changes

Before promoting a change to the exporter/server commit, recipe commit, lock or patch, keep the previous checkout, tools and both signed cores (including companions and public profiles) intact. Record the candidate and previous source pins, lock and patch digests, and GB10 driver/CUDA versions. Compare the package selections from the frozen lock in two fresh tool checkouts on the same platform before qualifying the candidate.

On an idle GB10, use a separate checkout, private `STATE_DIR` and an empty Ignition `paths.core_cache` in the qualification account's `~/.config/flare/config.toml` so export cannot reuse the previous cores. Use the candidate's matching Ignition and Flare and leave `FLARE_CORE` unset in both the shell and `.env`. Run these steps first with `FLARE_PROFILE=mtp`, then with `FLARE_PROFILE=dflash2`, with `PARALLEL=1` for both:

1. Run `scripts/prepare.sh` and confirm a new signed core was exported. Inspect the primary file and confirm the expected checkpoint, publisher and profile before approving trust.
2. Start with `PREPARE=0 ./start.sh --foreground` and wait for readiness. Check the model list and a known text completion (including streaming), then run `python3 tools/visioncheck.py` and confirm that the colors match their shapes. Stop the server before switching profiles.
3. Promote only after both profiles pass export, readiness, text and vision checks. Record the results with the candidate pins; CPU CI and benchmark timings alone are not qualification.

If qualification fails, keep the previous pins. To roll back after deployment, stop the candidate, restore the previous checkout, recipe patch and frozen lock as a set, and start with the previous Flare binary and the corresponding previous signed core (`FLARE_CORE`, or the previous profile's state directory). Set `PREPARE=0` to prevent an unintended re-export. Do not reuse candidate state or cores for rollback.

Hyperflare is a research runtime. TensorFold's Docker build, patch stack, qualification scripts, DFlash2 presets and benchmark results do not carry over. Use the [Hyperflare DFlash2 profile](#single-lane-gb10-performance-profile) described above. Specialist tools that depend on TensorFold-only endpoints or counters may not work. For supported requests see [Hyperflare's API](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/api.md).

The MIT license covers this project's own code. Hyperflare, its dependencies and model weights have separate terms. Hosted services, APIs and products must credit [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) wherever the model is listed or described.
