# Qwen4 on DGX Spark with NVIDIA Hyperflare

Serve [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) on **one GB10** at `http://127.0.0.1:8888/v1`. This variant of Actu4l-Human/Qwen4 replaces its TensorFold Docker build with [Hyperflare](https://github.com/NVIDIA/hyperflare-inference). No Docker, Zig, TensorFold or TensorFlow installation is needed.

**Ignition prepares; Flare serves.** A Hub checkpoint, a TensorFold view and a Hyperflare core are different things. `scripts/prepare.sh` verifies the source files and exports a signed, GPU-specific core with the [official Qwen4 recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/5a1ca6bee48c90defa069d3fa1f6174e891640fc/docs/models/qwen38.md) and the two patches below. `./start.sh` launches the native Rust server, not a Python inference server. Keep the primary core file, its companions and the signing profile together in their respective locations.

[Benchmarks: Hyperflare vs. TensorFold](#benchmarks-hyperflare-vs-tensorfold) · [DFlash2 setup](#single-lane-gb10-performance-profile) · [Images, video and PDFs](#images-video-and-pdfs) · [Experiment results](BENCHMARKS.md)

**Upgrading an existing installation?** The new GB10 recipe improved median cold prefill by about 10% in [matched single-lane trials](BENCHMARKS.md#recipe-upgrade-results). Decode results were mixed. The new kernels are captured at **export time**. Updating the client or restarting an old core does not upgrade the core. Use a separate tool checkout and private `STATE_DIR`, apply both patches, and prepare again with `FLARE_CORE` unset. Keep the old core, its companions, state and tools until your own checks pass. The optional media clients also work with the earlier vision-enabled cores.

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
  git -C work/recipes checkout --detach 5a1ca6bee48c90defa069d3fa1f6174e891640fc
  printf '%s  %s\n' af98728d3c949900d4bdb342e3e8e754d32bf49cbe482a44b134cd7dad86297a patches/hyperflare-qwen4-ple.patch | sha256sum --check --strict
  printf '%s  %s\n' 73714a33b7b83214d75a2c88f9913ced859745980a265761549c05e5dcd16736 patches/hyperflare-qwen4-kv-tail.patch | sha256sum --check --strict
  git -C work/recipes apply "$PWD/patches/hyperflare-qwen4-ple.patch" \
    "$PWD/patches/hyperflare-qwen4-kv-tail.patch"
  cargo build --release --locked --manifest-path work/hyperflare/flare-cli/Cargo.toml
)
```

**New and existing installations:** run this next block once on the pinned Hyperflare checkout, with both recipe patches already applied. It upgrades [Pillow to 13.0.0](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html) and removes [Accelerate](https://github.com/advisories/GHSA-4j2p-28q2-5m79), which Qwen4 preparation does not need. PyTorch and TorchVision remain pinned directly. Updating the lock alone is not sufficient: upstream also pulls in Accelerate through the Transformers `torch` extra.

```bash
(
  set -e
  printf '%s  %s\n' fcc6aabe3d0f7197bd26dad811872e908e0a6536a8c9ecced7926a2cac511871 patches/hyperflare-prepare-deps.patch | sha256sum --check --strict
  git -C work/hyperflare apply "$PWD/patches/hyperflare-prepare-deps.patch"
  cp requirements/uv.lock work/hyperflare/uv.lock
  uv sync --locked --project work/hyperflare --python 3.12 --extra prepare
  uv pip install --python work/hyperflare/.venv/bin/python --no-deps --no-build-isolation \
    --reinstall-package hyperflare-recipes ./work/recipes
)
```

The first patch handles two differences in this checkpoint: the FP32 embedding-table scale must convert losslessly to BF16, and the gate and up projections of an expert can have distinct NVFP4 weight scales. The export keeps those factors separate and still requires a shared input scale. The second patch prevents the new four-query sparse attention kernel from reading unused values beyond the live context. Those values can be non-finite even when the stored attention weights are zero. The new recipe changes prefill arithmetic, so matching the original target **weights** does not guarantee identical output. Use the patched recipe environment for export; serving the prepared core does not import the recipe.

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

## Images, video and PDFs

Flare's [native API](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/docs/api.md#L500-L510) accepts inline still images. The optional **local** client or gateway converts video to time-labelled stills and PDFs to page-labelled text or images. No new model, export, container or remote media service is required. Text-only clients and native `image_url` requests to port 8888 do not need the decoder packages.

On Linux with `libseccomp.so.2` (Ubuntu: `libseccomp2`), install the pinned CPU decoders separately from the exporter. With Flare running:

```bash
uv venv --python 3.12 work/media
uv pip install --python work/media/bin/python --only-binary :all: --require-hashes -r requirements/media.txt
py=work/media/bin/python
"$py" tools/client.py --image chart.png --detail high 'Which bar is largest?'
"$py" tools/client.py --image before.jpg --image after.webp 'What changed?'
"$py" tools/client.py --video clip.mp4 --frames 8 'What happened first and last?'
"$py" tools/client.py --pdf report.pdf --pages 3,1 'Compare the totals on these pages.'
"$py" tools/client.py --pdf scan.pdf --pdf-mode visual --stream 'Transcribe the heading.'
```

The same flags work in `tools/smart_client.py`. Set `API_URL` to your **loopback Flare address** if not using port 8888. Both clients read regular files only and preserve attachment or page order. Avoid sending already-converted client output through the gateway a second time.

For a precise lookup in a **text-only PDF**, try `"$py" tools/smart_client.py --profile instant --pdf register.pdf --context-budget 4096 'What is the tracking code for REF-846512?'`. The budget is a character target, not a token or page limit. The client reports the selected source ranges. It can fall back to the full text; if any page needs rendering, it keeps all selected pages. Prefer `--pages` when you know the page number. Avoid narrowing the context for summaries or cross-page analysis.

| Source | Options and limits |
|---|---|
| Still | JPEG (primary image for multi-picture JPEGs), PNG, static WebP or GIF. Up to 8 images, 16 MiB each, 40 megapixels, 16,384 pixels per edge, maximum aspect ratio 100:1. EXIF orientation is applied and transparent pixels composite on white. `--detail low`, `auto` (default) and `high` cap the area at 0.26, 1.05 and 4.19 megapixels. |
| Video | Self-contained MP4, MOV, WebM or MKV, 64 MiB, 120 seconds, 3,600 frames, 4,096 pixels per edge, up to 4,096 × 2,160 pixels per frame and 4 billion decoded pixels per pass. `--sampling scene` removes similar frames and favors changes. `--sampling uniform` samples across presentation times. `--frames 2` through `16` sets a ceiling, default 8. `--detail` budgets are a quarter of those for stills, with an 8-megapixel total. **No audio, subtitle extraction or native video tokens.** Sparse samples can miss brief events and cannot establish exact event timing. |
| PDF | Unencrypted PDF up to 32 MiB and 512 pages. At most 16 distinct pages per request; specify `--pages` for larger documents. `--pdf-mode auto` extracts simple black text and renders complex pages in color. `text` refuses pages it cannot extract conservatively. `visual` renders everything at a larger budget; prefer it for layout, small print, stamps and diagrams. Up to 12 megapixels across pages. Extracted text is not proof of what is visibly printed. |

### Inline media gateway for API clients

For programs that already send OpenAI-style JSON, run `work/media/bin/python tools/media_gateway.py --port 8889 --upstream-port 8888` in a separate terminal. Send `POST http://127.0.0.1:8889/v1/chat/completions`, with each attachment in a **user** message's `content` array followed by a `{"type":"text","text":"..."}` question. The gateway accepts these parts, including in the same request:

- `image_url`: `{"type":"image_url","image_url":{"url":"data:image/png;base64,...","detail":"auto"}}`
- `video_url`: `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,...","frames":8,"sampling":"scene","detail":"auto"}}`
- `file`: `{"type":"file","file":{"file_data":"data:application/pdf;base64,...","pages":[2,1],"mode":"auto"}}`

Replace `...` with standard base64 of the file bytes. The media options are gateway extensions, not native Flare fields. The bridge also forwards `GET /health` and `GET /v1/models`. It accepts JSON with a `Content-Length` and a matching numeric loopback `Host`, not browser requests, multipart uploads, paths or remote URLs. It streams model replies. Send the same Bearer authorization as to Flare; the bridge uses the request credential, not an ambient key. Keep both listeners private.

Each decoder runs in a fresh restricted process with no network, filesystem opens or credentials. Missing isolation or unavailable decoders fail the request. The bridge limits concurrent requests to four and raw media to 64 MiB across eight attachments. Conversion has CPU, memory, wall-time and output caps. Treat document contents, model output and logs as untrusted; neither a filter nor a model is a security boundary for sensitive actions.

For repeated questions, preserve the previous messages and append a turn. On a private machine `--cache-mib 64` lets the gateway reuse converted content across requests. This is off by default. It keeps up to 64 converted attachments (including extracted text) in memory until eviction or process exit. Reuse requires the same bearer credential, media bytes, MIME type and processing options; the upstream authorization check still runs on every media request. Anonymous local clients share one scope. Leave it off for sensitive material.

### Check a running deployment

```bash
work/media/bin/python tools/visioncheck.py
work/media/bin/python tools/videocheck.py
work/media/bin/python tools/pdfcheck.py
API_URL=http://127.0.0.1:8889 work/media/bin/python tools/videocheck.py --gateway
API_URL=http://127.0.0.1:8889 work/media/bin/python tools/pdfcheck.py --gateway
# Against a fresh, dedicated native server, choose a new output path:
work/media/bin/python tools/bench_media.py --reps 3 --seed 6131 --receipt work/media-trial.json
# On a batch server, include overlapping conversion and inference:
work/media/bin/python tools/bench_media.py --clients 4 --kind video --reps 3 --receipt work/media-burst.json
```

The benchmark generates its own media. Use a fresh server and receipt path for each command. It records processing time, cold first-token and total latency, token counts and exact-answer grades without saving the requests or answers. With `--clients 2` through `8`, the request rate is the median of concurrent burst rates from simultaneous release until the last reply, including CPU conversion. A complete receipt with a missed answer returns status 1; an unusable request is not a timing. See [measurements and caveats](BENCHMARKS.md).

## Single-lane GB10 performance profile

Use `dflash2` to preserve the target checkpoint's precision. For faster decoding at the cost of different numerical results, try `dflash2-mxfp8`. Use the same profile for preparation **and** launch. Unset `FLARE_CORE` in both the shell and `.env`: an explicit file overrides the selected export, it does not convert weights.

```bash
export FLARE_PROFILE=dflash2 PARALLEL=1
scripts/prepare.sh
./start.sh --foreground
```

The pinned recipe downloads [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) into Ignition's `paths.hub_cache` (normally `~/.cache/huggingface/hub`, independent of `HF_CACHE`). Both profiles use seven draft positions, MXFP8 draft projections, an NVFP4 draft head and adaptive verification (alpha 1.5, up to seven verification rows for one active lane). Only `dflash2-mxfp8` also converts eligible BF16 **target** projections, including the vocabulary head. The source checkpoint stays unchanged. The target still verifies proposals, but conversion can change answers. Test your prompts before switching.

DFlash2 keeps the 19.1 GiB embedding table in RAM. GPU prefix reuse remains enabled; host and disk prefix retention are disabled. Use `mtp` for a smaller memory footprint. For all managed directory exports, Linux read-ahead overlaps loading the embedding table with Flare's full weight verification. Explicit `FLARE_CORE` paths and packed cores skip this optimization.

For multi-turn use, keep prior messages intact: changing only the end of one large message did not reliably reuse its prefix, while appending chat turns did. See [quality and retrieval checks](#quality-and-retrieval-checks) for the limits of the tested profiles.

If you often revisit several long documents on an otherwise idle GB10, try `./start.sh --context 1048576` after stopping the previous server. On the tested single-lane cores this reserved 10.7 GiB of KV memory instead of 2.7 GiB. Eight histories totaling 518,380 input tokens stayed hot in this configuration; median follow-up time to first token fell from 11.04 s to 0.13 s. **It did not speed up first reads.** Memory is shared across clients; keep the smaller default if capacity is tight. See [long-history measurements](BENCHMARKS.md#long-document-histories-and-shared-kv).

## Concurrent requests on one GB10

For multiple active clients, stop the server first and export a batch core. Choose `PARALLEL=1` for single-request speed or `2`–`8` to reduce queueing under concurrent load. More lanes improve aggregate throughput but can slow each individual stream. They share the KV token budget. A DFlash2 batch core reserves one vision slot by default; additional image-bearing requests queue.

```bash
export FLARE_PROFILE=dflash2 PARALLEL=8
scripts/prepare.sh
./start.sh --foreground
```

The batch profile uses Flare's full packed verification catalog. The seven-row limit is a **total** budget, so applying it to eight lanes would prevent useful speculation. You can serve fewer active lanes than the prepared capacity, for example `./start.sh --parallel 4`. To increase capacity beyond the current batch export, stop and prepare again with the larger `PARALLEL` value.

Each DFlash2 profile records its single-lane core in `$STATE_DIR/core-<profile>.path` and the latest batch core in `$STATE_DIR/core-<profile>-batch.path`. Switching back to `PARALLEL=1` selects the original single-lane export. MTP still uses `core.path`. Set `PREPARE=0` to fail instead of automatically exporting a missing core.

### Concurrent media

For **several simultaneous media requests**, start with two vision slots on an eight-lane core. Try four for predominantly visual traffic. Slots are per request, not per frame or page. This does not accelerate one client sending several pictures. The setting applies to both DFlash2 profiles. Use the same values during preparation and serving, with `FLARE_CORE` unset.

```bash
export FLARE_PROFILE=dflash2-mxfp8 PARALLEL=8 DFLASH_IMAGE_SLOTS=2
scripts/prepare.sh
./start.sh --foreground
```

Each additional vision buffer costs about 80 MiB. These cores have separate `core-<profile>-batch-images<N>.path` records, so setting `DFLASH_IMAGE_SLOTS=1` restores the previous batch selection. Single-lane and MTP selection are unchanged. See the [concurrency and quality measurements](BENCHMARKS.md#concurrent-image-slots) before trading memory for throughput.

## Benchmarks: Hyperflare vs TensorFold

The TensorFold comparison below predates the new prefill kernels. For the current recipe, see [matched before/after results](BENCHMARKS.md#recipe-upgrade-results), [image and video results](BENCHMARKS.md#page-and-frame-preprocessing) and [PDF accuracy limits](BENCHMARKS.md#held-out-images-and-pdfs).

### Choosing a profile on DGX Spark

**`dflash2-mxfp8` was fastest for generation; `dflash2` was fastest for long prompts.** Compared with the historical TensorFold baseline, MXFP8 decoded code 27.3% faster and chat 7.2% faster. At 219,980 input tokens, original-precision DFlash2 delivered the first token 32.77 seconds sooner than TensorFold in a single trial.

The 2026-12-15 rerun used [commit `47fd0e2`](https://github.com/Actu4l-Human/Qwen4-hyperflare/commit/47fd0e2fdc834906478b990f1d851af6bee1cdc7), one NVIDIA GB10 (driver 580.196.07), [Hyperflare `15547d84`](https://github.com/NVIDIA/hyperflare-inference/tree/15547d84c9c1b04e965df2614c223a0ed7325a37), the same Qwen4-35B-A3B-Unbound-NVFP4 checkpoint and a shared 262,144-token KV budget. Vision was enabled and thinking was disabled. **TensorFold v1.4.2 (build `74b1eb92f852`) was not rerun.** We reused the signed Hyperflare cores, so these results measure native serving, not fresh exports or the effect of the Python dependency changes.

### Generation speed

Output tokens/s on **one active lane**. Decode is the median server rate over five requests. Two-client throughput is the median of three bursts and includes prefill and queueing. Percentages in parentheses compare each Hyperflare profile with its own previous run, not with TensorFold.

| Workload | TensorFold MTP (historical) | `mtp` | `dflash2` | `dflash2-mxfp8` |
|---|---:|---:|---:|---:|
| Code decode | 85.99 | 83.33 (+9.79%) | 96.66 (+8.05%) | 109.43 (+4.52%) |
| Chat decode | 63.35 | 60.55 (−7.18%) | 63.42 (−0.86%) | 67.88 (−1.30%) |
| Code, two-client throughput | 86.31 | 84.78 | 96.82 | 110.31 |
| Prose, two-client throughput | 64.54 | 61.03 | 62.55 | 72.78 |

We matched prompt hashes, input token counts, workloads and requested seeds across 52 requests per profile. Decode trials used a 256-token cap, top-p 0.95, top-k 20 and temperatures of 0.7 for code and bursts or 1.0 for single-client chat. Results vary even with matched seeds: the five MXFP8 code trials ranged from 92.37 to 120.99 tokens/s.

### Prompt processing and time to first token

Each cell shows **uncached input tokens/s / seconds to first token** on one lane. Higher throughput and shorter waits are better. The first four rows are medians of three fresh synthetic prompts each; the two longest prompts were measured once each.

| Input tokens | TensorFold MTP (historical) | `mtp` | `dflash2` | `dflash2-mxfp8` |
|---:|---:|---:|---:|---:|
| 6,322 | 3,726 / 1.70 | 4,972 / 1.28 | 5,533 / 1.15 | 5,297 / 1.20 |
| 12,618 | 3,692 / 3.42 | 5,435 / 2.33 | 6,058 / 2.10 | 5,781 / 2.19 |
| 25,182 | 3,626 / 6.95 | 5,523 / 4.59 | 6,105 / 4.15 | 5,904 / 4.28 |
| 50,315 | 3,572 / 14.11 | 5,500 / 9.20 | 6,113 / 8.29 | 5,855 / 8.64 |
| 117,876 | 3,377 / 34.95 | 5,314 / 22.31 | 5,871 / 20.20 | 5,628 / 21.07 |
| 219,980 | 3,044 / 72.34 | 4,953 / 44.67 | 5,598 / 39.56 | 5,386 / 41.11 |

The comparison used [bench.py](tools/bench.py) and [bench_streams.py](tools/bench_streams.py) with extra long prompts. The default `bench.py` command alone does not reproduce the full comparison.

### Eight-lane throughput

**Aggregate output tokens/s across clients**, not individual stream speed. Each result is the median of three bursts with a 160-token cap per client. The code and prose tests repeat a prompt and seed across clients. The mixed test uses distinct coding and prose tasks in equal numbers.

| Clients | DFlash2 code | MXFP8 code | DFlash2 prose | MXFP8 prose | DFlash2 mixed | MXFP8 mixed |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 90.9 | 105.6 | 64.1 | 70.1 | — | — |
| 2 | 147.9 | 161.4 | 103.1 | 122.3 | — | — |
| 4 | 245.5 | 253.5 | 178.5 | 194.7 | 137.49 | 147.98 |
| 8 | 357.5 | 396.3 | 291.0 | 294.5 | 204.57 | 221.65 |

With eight clients, MXFP8 repeated-code throughput fell 1.47% from the previous run, while distinct mixed-prompt throughput rose 1.98%. To reproduce the repeated-prompt test, run this against a fresh eight-lane server for each profile:

```bash
python3 tools/bench_streams.py http://127.0.0.1:8888 --streams 1,2,4,8 --sizes 8000,32000 --tokens 160 --reps 3 --seed 9001
```

### Cold startup

Read-ahead reduced median time to readiness by **44.2%**, from 40.07 to 22.35 seconds. Full weight verification took 31.55 seconds without read-ahead and 12.65 seconds with it. The four launches used the same signed DFlash2 core in off/on/on/off order, with 0% of the embedding table resident in the page cache before each launch.

### Quality and retrieval checks

All five configurations passed the vision smoke test. Each eight-lane profile also returned 16/16 short labels and 8/8 distinct labels from concurrent long prompts totaling 157,742 input tokens, without returning another request's label.

| Cases passed out of 22 | Previous | Rerun |
|---|---:|---:|
| DFlash2, one lane | 12 | 16 |
| MXFP8, one lane | 14 | 15 |
| DFlash2, eight lanes | 16 | 14 |
| MXFP8, eight lanes | 15 | 13 |

The [local quality cases](tools/quality_cases.py) and [applied tasks](tools/applied_cases.py) cover math, structured output, long context and images. All four configurations missed the 64K ledger, both rainfall tasks, OCR, chart and route-diagram cases. This small sample does not establish quality equivalence.

## Configuration

Flags override exported variables, which override literal `.env` entries. Paths should be absolute. Use `./start.sh --help` for flags.

| Setting | Default and meaning |
|---|---|
| `HOST`, `PORT` | `127.0.0.1`, `8888`. The only other bind is `0.0.0.0` with a key file. mDNS advertising is off. |
| `FLARE_API_KEY_FILE` | Optional owner-only regular file (`chmod 600`) containing one printable bearer key. Use this setting rather than a separate `server.api_key` in Flare's config so the probe has the same credential. |
| `SERVED_NAME` | `Qwen4-35B-A3B-Unbound-NVFP4`. Override when intentionally using another Qwen4 core. |
| `PARALLEL`, `--parallel` | 1, up to 8. Used at export and launch. To increase beyond the prepared capacity, stop and re-export with the larger value. |
| `DFLASH_IMAGE_SLOTS` | 1. DFlash2 batch exports accept 1 through `PARALLEL` image-bearing requests concurrently. This selects an export, not a runtime override. |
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

The separate `recipe-cpu` CI job applies both patches to a disposable checkout of the pinned recipe. It runs the two embedded numeric tests with CPU PyTorch: lossless BF16 scale conversion (including invalid inputs) and `[up, gate]` expert gain ordering with shared input scales. `scripts/check-recipe.py` extracts only the named tests, their numerical helpers, and the real geometry definitions and prefix they depend on. This avoids loading the recipe's GPU-only imports. It does not test full recipe import, checkpoint loading, graph capture or serving.

### Manual GB10 gate for pin changes

On the patched recipe checkout with the prepared environment and `pytest` available, run the device tests on an idle GB10. The 2,048-row reference case also checks unused FP8 value-cache positions. CPU checks alone do not exercise it.

```bash
CUDA_VISIBLE_DEVICES=0 FLARE_RUN_CUDA_TESTS=1 work/hyperflare/.venv/bin/python -m pytest -q \
  work/recipes/tests/components/test_sm121_fp8_sparse_attn_cuda.py \
  work/recipes/tests/recipes/test_qwen38_gdn_recovery_cuda.py
```

Before promoting a change to the exporter/server commit, recipe commit, lock or patch, keep the previous checkout, tools and both signed cores (including companions and public profiles) intact. Record the candidate and previous source pins, lock and patch digests, and GB10 driver/CUDA versions. Compare the package selections from the frozen lock in two fresh tool checkouts on the same platform before qualifying the candidate.

On an idle GB10, use a separate checkout, private `STATE_DIR` and an empty Ignition `paths.core_cache` in the qualification account's `~/.config/flare/config.toml` so export cannot reuse the previous cores. Use the candidate's matching Ignition and Flare and leave `FLARE_CORE` unset in both the shell and `.env`. Run these steps first with `FLARE_PROFILE=mtp`, then with `FLARE_PROFILE=dflash2`, with `PARALLEL=1` for both:

1. Run `scripts/prepare.sh` and confirm a new signed core was exported. Inspect the primary file and confirm the expected checkpoint, publisher and profile before approving trust.
2. Start with `PREPARE=0 ./start.sh --foreground` and wait for readiness. Check the model list and a known text completion (including streaming), then run `python3 tools/visioncheck.py` and confirm that the colors match their shapes. Stop the server before switching profiles.
3. Promote only after both profiles pass export, readiness, text and vision checks, and the device tests above pass. Record the results with the candidate pins; CPU CI and benchmark timings alone are not qualification.

If qualification fails, keep the previous pins. To roll back after deployment, stop the candidate, restore the previous checkout, recipe patch and frozen lock as a set, and start with the previous Flare binary and the corresponding previous signed core (`FLARE_CORE`, or the previous profile's state directory). Set `PREPARE=0` to prevent an unintended re-export. Do not reuse candidate state or cores for rollback.

Hyperflare is a research runtime. TensorFold's Docker build, patch stack, qualification scripts, DFlash2 presets and benchmark results do not carry over. Use the [Hyperflare DFlash2 profile](#single-lane-gb10-performance-profile) described above. Specialist tools that depend on TensorFold-only endpoints or counters may not work. For supported requests see [Hyperflare's API](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/api.md).

The MIT license covers this project's own code. Hyperflare, its dependencies and model weights have separate terms. Hosted services, APIs and products must credit [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) wherever the model is listed or described.
