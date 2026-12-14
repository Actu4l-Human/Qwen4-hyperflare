# Qwen4 on DGX Spark with NVIDIA Hyperflare

Serve [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) on **one GB10** at `http://127.0.0.1:8888/v1`. This variant of Actu4l-Human/Qwen4 replaces its TensorFold Docker build with [Hyperflare](https://github.com/NVIDIA/hyperflare-inference). No Docker, Zig, TensorFold or TensorFlow installation is needed.

**Ignition prepares; Flare serves.** A Hub checkpoint, a TensorFold view and a Hyperflare core are different things. `scripts/prepare.sh` verifies the source files and exports a signed, GPU-specific core with the [official Qwen4 recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/58c86ad8f931b2b603a00323cc8a009b7f67c981/docs/models/qwen38.md). `./start.sh` launches the native Rust server, not a Python inference server. Keep the primary core file, its companions and the signing profile together in their respective locations.

[Benchmarks: Hyperflare vs. TensorFold](#benchmarks-hyperflare-vs-tensorfold) · [DFlash2 setup](#single-lane-gb10-performance-profile)

## Quick start

Use a non-root Linux account on the Spark. The launcher requires Bash, Python 3.10+ with Linux pidfds, `/proc` and a working NVIDIA driver. Run commands from this checkout. **Start with a new `.env`** if migrating from TensorFold; see [.env.example](.env.example). Preview the cold path without any downloads, GPU work or state changes:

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

One way to keep the exporter and native server on the same revision is to build them together. These commands create isolated tool checkouts under ignored `work/`; run once. The upstream preparation project resolves FlashInfer from its main branch; keep its generated `uv.lock` to reuse the same resolution.

```bash
mkdir -p work
git clone https://github.com/NVIDIA/hyperflare-inference.git work/hyperflare
git -C work/hyperflare checkout --detach 15547d84c9c1b04e965df2614c223a0ed7325a37
git clone https://github.com/local-inference-lab/hyperflare-recipes.git work/recipes
git -C work/recipes checkout --detach 58c86ad8f931b2b603a00323cc8a009b7f67c981
git -C work/recipes apply "$PWD/patches/hyperflare-qwen4-ple.patch"
cargo build --release --locked --manifest-path work/hyperflare/flare-cli/Cargo.toml
uv sync --project work/hyperflare --python 3.12 --extra prepare
uv pip install --python work/hyperflare/.venv/bin/python --no-deps ./work/recipes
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

Set `FLARE_PROFILE=dflash2` for preparation **and** launch. Leave `FLARE_CORE` unset to avoid overriding the profile's selection. The original MTP export remains available in `core.path`; the new one uses `core-dflash2.path`.

```bash
export FLARE_PROFILE=dflash2 PARALLEL=1
scripts/prepare.sh
./start.sh --foreground
```

The pinned recipe downloads [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) into Ignition's `paths.hub_cache` (normally `~/.cache/huggingface/hub`, independent of `HF_CACHE`). It exports seven draft positions, MXFP8 draft projections and an NVFP4 draft head. The target retains its original precision and verifies proposals. The server adapts verification to draft acceptance (up to seven rows, alpha 1.5), keeps the 19.1 GiB embedding table in RAM and disables host/disk prefix retention. GPU prefix reuse remains enabled. This needs more available RAM and may change sampled output. For multiple lanes or lower memory use, select `FLARE_PROFILE=mtp` instead. Stop the old server before exporting or switching profiles.

**Output quality was spot-checked, not benchmarked.** The adaptive profile passed six synthetic image checks and the final vision smoke test. An earlier configuration with a fixed six-row verification budget called the red circle blue. These checks do not establish quality parity with MTP. Test representative prompts and images before switching workloads.

## Benchmarks: Hyperflare vs TensorFold

On one DGX Spark GB10, **Hyperflare with DFlash2 decoded code 7.1% faster than TensorFold**. Chat decode was effectively tied. Both Hyperflare profiles processed prompts faster than TensorFold at every length tested. At 219,980 input tokens, DFlash2 delivered the first token **33 seconds sooner** than TensorFold in a single run.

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
| `FLARE_PROFILE` | `mtp` (default) or `dflash2` (single-lane GB10 profile above). |
| `FLARE_BIN`, `IGNITION_BIN` | `flare`, `ignition` on `PATH`, or paths to the executables. |
| `STATE_DIR`, `HF_CACHE` | Private `${XDG_STATE_HOME:-$HOME/.local/state}/qwen4-hyperflare` and Hub home `${HF_HOME:-$HOME/.cache/huggingface}`. Ignition separately manages its core cache, normally `~/.cache/flare/cores`. |
| `PREPARE`, `FOREGROUND`, `DRY_RUN` | `auto` or `0` (never auto-export); foreground and dry run are each `0` or `1`. |
| `WAIT_TIMEOUT`, `STOP_TIMEOUT` | 600 seconds for readiness after launch; 30 seconds for graceful shutdown. |

Keep loopback for personal use. For remote use prefer an SSH tunnel; a wildcard bind provides **no TLS**, and Hyperflare's health, metrics and worker endpoints remain public even with authentication. The Python client reads `API_URL` and `API_KEY` from its environment, not `.env`; it will not send a key over non-loopback HTTP.

## Verification and compatibility

For a running server, `python3 tools/bench.py` reads Hyperflare's final streaming `timings` and OpenAI `usage` fields. Use `DECODE_ONLY=1 python3 tools/bench.py` to skip the large prefill prompts. Use a Flare build with request timings; older builds may omit them.

`scripts/check-offline.sh` runs shell syntax, Python tests and strict OpenSpec validation. The launcher tests exercise actual local HTTP processes, not CUDA inference. A real export and completion on the target Spark are required to qualify a model/runtime pair.

Hyperflare is a research runtime. TensorFold's Docker build, patch stack, qualification scripts, DFlash2 presets and benchmark results do not carry over. Use the [Hyperflare DFlash2 profile](#single-lane-gb10-performance-profile) described above. Specialist tools that depend on TensorFold-only endpoints or counters may not work. For supported requests see [Hyperflare's API](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/api.md).

The MIT license covers this project's own code. Hyperflare, its dependencies and model weights have separate terms. Hosted services, APIs and products must credit [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) wherever the model is listed or described.
