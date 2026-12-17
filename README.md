# Qwen4 on DGX Spark with NVIDIA Hyperflare

Serve [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) on **one GB10** at `http://127.0.0.1:8888/v1`. This variant of Actu4l-Human/Qwen4 replaces its TensorFold Docker build with [Hyperflare](https://github.com/NVIDIA/hyperflare-inference). No Docker, Zig, TensorFold or TensorFlow installation is needed.

**Ignition prepares; Flare serves.** A Hub checkpoint, a TensorFold view and a Hyperflare core are different things. `scripts/prepare.sh` verifies the source files and exports a signed, GPU-specific core with the [official Qwen4 recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/8b3f1bccb15081df973e6d62da1f382de5937c57/docs/models/qwen38.md) and the [compatibility patches](#prepare-from-the-pinned-checkpoint). `./start.sh` launches the native Rust server, not a Python inference server. Keep the primary core file, its companions and the signing profile together in their respective locations.

[Benchmarks: Hyperflare vs. TensorFold](#benchmarks-hyperflare-vs-tensorfold) · [DFlash2 setup](#single-lane-gb10-performance-profile) · [Images, video and PDFs](#images-video-and-pdfs) · [Experiment results](BENCHMARKS.md)

## Quick start

On an **idle DGX Spark** with Ubuntu arm64, a working NVIDIA driver, Bash, Git and Python 3.12, open a terminal as your normal user. Allow **at least 120 GiB free** for the 43.66 GiB source checkpoint, one compiled core, build dependencies, staging and caches. Additional profiles need more space. The first run needs internet access and can take over an hour.

```bash
git clone https://github.com/Actu4l-Human/Qwen4-hyperflare.git
cd Qwen4-hyperflare
install -m 600 .env.example .env
# Optional: edit .env to change the profile, port or storage locations.
./start.sh
```

The default serves **eight concurrent requests, including up to two image-bearing requests at once**, on `127.0.0.1:8888`. It uses `dflash2-mxfp8`, the pinned [Dari Agent drafter](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/tree/3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9), packed short-text prefill and batch-dependent verification on stock Flare. The 262,144-token KV budget is shared. [Why two vision slots?](#concurrent-media)

`./start.sh --dry-run` previews the plan without installing, downloading or starting anything. The default converts eligible target projections to MXFP8 during preparation; this can change answers. Set `FLARE_PROFILE=dflash2` for original target precision or `FLARE_PROFILE=mtp` and `PARALLEL=1` for the previous lower-memory default. Existing `.env` settings still take precedence.

**What to expect on first use:**

1. The launcher installs the verified Flare 0.7.5 binary and builds the pinned exporter under `work/spark-0.7.5/`. If Ubuntu build packages or the CUDA 13 toolkit are missing, it shows the exact APT command. **Nothing runs with sudo unless you say yes in the terminal.** You can decline and have an administrator install the listed packages instead. It uses existing repositories and indexes, not a driver installer. For a nonstandard toolkit, set `CUDA_HOME` in `.env`.
2. `scripts/prepare.sh` runs automatically. It downloads and verifies the checkpoint and selected drafter, tunes kernels, captures GPU graphs and signs the core. Keep the terminal open. If setup is interrupted, run `./start.sh` again. A failed export does not replace a previous core record.
3. **Review the fingerprint, publisher and terms in Flare.** Type the displayed namespace only if you agree and trust the key. The launcher never approves it for you. This first run stays attached; a noninteractive launch that needs review stops with instructions instead.

### First use and requests

Wait for `Hyperflare ready` after the health, model and chat checks. In a second terminal in the same checkout:

```bash
curl -fsS http://127.0.0.1:8888/v1/models
python3 tools/client.py --stream --max-tokens 128 'What is 27 times 31?'
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-Unbound-NVFP4","messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'
```

Use `./stop.sh` from either terminal, or Ctrl-C on a foreground run. After approval, `./start.sh` reuses the signed core and runs in the background. Run it again to check the same server, `./start.sh restart` to apply new serving settings, or `./start.sh --foreground` to see live logs. No activation script or shell exports are needed. Restart checks a replacement before stopping the old process but cannot restore it if GPU loading fails.

Keep the same account and `STATE_DIR` for all three scripts. Its default is `~/.local/state/qwen4-hyperflare` unless `XDG_STATE_HOME` is set. It holds the service record, `flare.log`, managed core and kernel caches, public profile, private development signing key and [trust store](https://github.com/NVIDIA/hyperflare-inference/blob/v0.7.5/docs/signing.md). Keep this directory private. **Do not copy the signing key to another machine.** The source checkpoint lives under `HF_CACHE` (normally `~/.cache/huggingface`).

### Prepare from the pinned checkpoint

Use `scripts/prepare.sh` directly only to prepare without serving or to re-export. Stop the server first. Set the profile and concurrency in [.env](.env.example) before starting. A new profile with no record is prepared automatically unless `PREPARE=0`; `FLARE_CORE` bypasses preparation entirely. MTP stores the absolute path of the exported `model.safetensors` in `$STATE_DIR/core.path`.

The [installer](tools/qwen4_setup.py) fetches [Hyperflare 0.7.5](https://github.com/NVIDIA/hyperflare-inference/commit/395a4a2185b16318098862e7cdcdc34799d68de8) and the [matching recipes](https://github.com/local-inference-lab/hyperflare-recipes/commit/8b3f1bccb15081df973e6d62da1f382de5937c57) by commit, checks the patch and lock hashes, and uses [verified ARM64 archives](tools/qwen4_assets.py) for Flare, uv and Rust. The [locked preparation environment](requirements/uv.lock) includes `hf` and pins the [FlashInfer fork](https://github.com/local-inference-lab/flashinfer/commit/03328b4a663864ef233962fa633f28043ef5acdd). No global Python package, Rust toolchain or shell profile is changed. For an authenticated download, supply `HF_TOKEN` through protected credential storage; it is not required for the public checkpoint.

- [Preparation dependencies](patches/hyperflare-prepare-deps.patch): verify hashes for isolated ARM64 build dependencies, use Pillow 13 and remove the unused Accelerate dependency, including the Transformers `torch` extra.
- [Qwen4 scale handling](patches/hyperflare-qwen4-ple.patch): require lossless FP32-to-BF16 conversion of the embedding scale and preserve separate NVFP4 expert gate/up scales with a shared input scale.
- [Sparse attention](patches/hyperflare-qwen4-kv-tail.patch): prevent reads of unused, potentially non-finite KV entries past the live context.
- The default `exporter-packed` build combines [packed short-text prefill](patches/hyperflare-qwen4-packed.patch) with [drafter selection](patches/hyperflare-qwen4-drafters.patch). It checks the selected drafter's pinned configuration and weight hashes and includes the draft in the core identity.
- Experimental [four-bit target KV](patches/hyperflare-qwen4-nvfp4-kv.patch) uses a separate exporter. It does not change an existing core.
- [Experimental FlashInfer kernels](BENCHMARKS.md#flashinfer-kernel-trials) replace only the `b12x` subpackage inside a separate, unpublished build directory before installation. The installer checks the final tree digest. They do not upgrade the release environment in place.

Preparation checks the [pinned checkpoint](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/2925ce097da1f7840a408eb57cc64f5460ef07f2) and creates a separate view of its ModelOpt shards and compatible tokenizer. It never runs model-repository Python or rewrites the original files. Ignition prepares vision and, for MTP, quantizes the BF16 draft experts to NVFP4. To work offline after setup, set `HF_HUB_OFFLINE=1`; missing tools or checkpoint files then require an online run.

### Already have a signed Qwen4 core?

Set `FLARE_CORE` in `.env` to the absolute primary file of a single-GPU GB10 export, not a raw model shard. Keep the companions in place. If signed elsewhere, set `FLARE_PUBLISHER_KEYS` to the publisher's **public** profile. `./start.sh` can install just the native CLI and skip the exporter and checkpoint. Confirm the signer and model before accepting: the served name alone does not identify the weights.

Match `FLARE_PROFILE` and `PARALLEL` to an explicit core. To keep the previous single-lane MTP setup, set `FLARE_PROFILE=mtp` and `PARALLEL=1`. To reuse a previous one-slot MXFP8 batch export, set `DFLASH_DRAFTER=radixark`, `DFLASH_IMAGE_SLOTS=1`, `PACKED_PREFILL=0` and `DFLASH_ALPHA=1.5` with the original lane count. The new default does not silently reuse an incompatible record. To adopt it, stop the old server, leave `FLARE_CORE` unset and prepare the new profile; with `PREPARE=0` run `scripts/prepare.sh` explicitly. A custom `IGNITION_BIN` needs the packed and drafter patches.

**Upgrading an older installation?** Stop it using its original settings. Keep the old tools, signed cores, companions and state for rollback. To use automatic setup, remove `FLARE_BIN`, `IGNITION_BIN` and `FLARE_CORE` overrides from both `.env` and the shell and select a fresh private `STATE_DIR`. Re-export each profile for the [new speculative structured output and strict tool support](https://github.com/NVIDIA/hyperflare-inference/pull/1008). To keep an existing manual installation instead, specify both executables and its original `STATE_DIR` in `.env` rather than relying on a previous shell's `PATH`.

## Images, video and PDFs

Flare's [native API](https://github.com/NVIDIA/hyperflare-inference/blob/395a4a2185b16318098862e7cdcdc34799d68de8/docs/api.md#L585-L598) accepts inline still images. The optional **local** client or gateway converts video to time-labelled stills and PDFs to page-labelled text or images. The new `/v1/videos` endpoint is for video generation on other cores, not Qwen4 video input. Text-only clients and native `image_url` requests to port 8888 do not need the decoder packages.

On Linux with `libseccomp.so.2` (Ubuntu: `libseccomp2`), install the pinned CPU decoders separately from the exporter. The default installation provides `uv` under `exporter-packed`. If you prepared a different profile, use its `uv` path or your own `uv` executable.

With Flare running:

```bash
uv=work/spark-0.7.5/exporter-packed/uv/uv
"$uv" venv --python 3.12 work/media
"$uv" pip install --python work/media/bin/python --only-binary :all: --require-hashes -r requirements/media.txt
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

`dflash2` and `dflash2-head` use [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) by default. `dflash2-mxfp8` uses Dari Agent. Managed preparation downloads the drafter into `$HF_CACHE/hub`; a custom `IGNITION_BIN` uses its own `paths.hub_cache`. DFlash2 profiles use seven draft positions, MXFP8 draft projections, an NVFP4 draft head and adaptive verification (alpha 1.5 and a seven-row limit on one lane). `dflash2-head` converts only the **target** vocabulary projection to MXFP8. `dflash2-mxfp8` converts all eligible target projections, including that head. The source checkpoint stays unchanged, but target conversion can change answers.

To test an alternative, stop the server and change **one** export setting in `.env`, then run `./start.sh --dry-run` to see the planned core and `./start.sh` to prepare it. Leave `FLARE_CORE` unset. Changing the drafter, target profile, chunk size or deterministic reduction mode selects a separate core. Restore the previous settings to select the previous core. A custom exporter must already include the patches for the chosen options. Check [measured results and model terms](BENCHMARKS.md#gb10-optimization-trials) before switching.

For **single-client tool use**, try `FLARE_PROFILE=dflash2-mxfp8` with `DFLASH_DRAFTER=dari` and `PARALLEL=1`. With the pinned kernels this cut median tool-selection time from 1.376 to 0.724 seconds. The optional `B12X_PROFILE=gb10` build cut it to 0.668 seconds and saved 522 MiB, but did not show a general coding speedup on held-out prompts. See [combined single-lane results](BENCHMARKS.md#combined-single-lane-results) for the quality and long-context checks.

DFlash2 keeps the 19.1 GiB embedding table in RAM. GPU prefix reuse remains enabled; host and disk prefix retention are disabled. Use `mtp` for a smaller memory footprint. For managed directory exports with one table, Linux read-ahead overlaps loading the embedding table with Flare's full weight verification. Explicit `FLARE_CORE` paths and packed core files skip this optimization.

`tether-mxfp8` is a separate experiment with the [Tether v4 checkpoint](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-Tether/tree/c394ae253056d411d9d504c40720f21747ad2074). It uses the trained n-gram projection, seven proposals and all eligible target conversions. Flare reported **38.1 GiB** of RAM for its two embedding channels. Leave `DFLASH_DRAFTER`, `B12X_PROFILE`, `PACKED_PREFILL` and `KV_CACHE_FORMAT` at their defaults. Preparation downloads and verifies the two Tether files separately from the original model. It was slower on ordinary prompts than the regular MXFP8 profile.

For multi-turn use, keep prior messages intact: changing only the end of one large message did not reliably reuse its prefix, while appending chat turns did. See [quality and retrieval checks](#quality-and-retrieval-checks) for the limits of the tested profiles.

If you often revisit several long documents on an otherwise idle GB10, try `./start.sh --context 1048576` after stopping the previous server. On the tested single-lane cores this reserved 10.7 GiB of KV memory instead of 2.7 GiB. Eight histories totaling 518,380 input tokens stayed hot in this configuration; median follow-up time to first token fell from 11.04 s to 0.13 s. **It did not speed up first reads.** Memory is shared across clients; keep the smaller default if capacity is tight. See [long-history measurements](BENCHMARKS.md#long-document-histories-and-shared-kv).

If memory is the constraint, `KV_CACHE_FORMAT=nvfp4_4o6kv` with RadixArk reduces the reported full-context cache from 10.7 to 6.3 GiB. It needs a new core and was **slower on first reads**. Keep FP8 for speed. See the [equal-memory and long-context comparison](BENCHMARKS.md#four-bit-kv-cache).

## Concurrent requests on one GB10

The default batch core has eight lanes. Choose `PARALLEL=1` for a dedicated single-request core or `2`–`8` to reduce queueing under load. More lanes can slow individual streams. They share the KV token budget. Stop the server before preparing a different core. For example, to keep the target's original precision with eight lanes:

```bash
export FLARE_PROFILE=dflash2 PARALLEL=8
scripts/prepare.sh
./start.sh --foreground
```

The batch profile uses Flare's full packed verification catalog. The seven-row limit is a **total** budget, so applying it to eight lanes would prevent useful speculation. You can serve fewer active lanes than the prepared capacity, for example `./start.sh --parallel 4`. To increase capacity beyond the current batch export, stop and prepare again with the larger `PARALLEL` value.

The default record is `$STATE_DIR/core-dflash2-mxfp8-dari-batch-packed-images2.path`. `--parallel 1` selects `core-dflash2-mxfp8-dari.path` without packing or a batch vision buffer. The two records never substitute for each other. An **explicit** `PACKED_PREFILL=1` requires at least two lanes. MTP still uses `core.path`. Set `PREPARE=0` to fail instead of automatically exporting a missing core.

For **independent short text requests**, `PACKED_PREFILL=1` prepares a separate batch core. With eight simultaneous 93–97-token prompts, median time to first content fell from 466 ms to 181 ms and aggregate output rose from 143 to 312 tokens/s. The same improvement did not carry over to long prompts. See [packed short text](BENCHMARKS.md#packed-short-text) for queueing, quality and latency tradeoffs.

The effective **concurrent image and agent defaults** are shown below. [.env.example](.env.example) sets the profile, lane count and vision slots explicitly. Leave `DFLASH_DRAFTER`, `PACKED_PREFILL` and `DFLASH_ALPHA` commented so they adapt to the profile and lane count. Managed preparation needs neither `FLARE_CORE` nor `IGNITION_BIN`.

```dotenv
FLARE_PROFILE=dflash2-mxfp8
PARALLEL=8
DFLASH_IMAGE_SLOTS=2
DFLASH_DRAFTER=dari
PACKED_PREFILL=1
DFLASH_ALPHA=1:1.5,2:1.5,4:1.0,8:0.8
```

With **one** vision slot, this drafter and schedule reduced median agent tool-selection time from 1.354 to 0.657 s. They did **not** reliably improve ordinary generation, and the local quality score fell from 14/22 to 13/22. The optional shared-prefix runtime is separate; don't set a wait on the stock binary. See [combined eight-lane results](BENCHMARKS.md#combined-eight-lane-results).


### Multiple answers to one prompt

On a batch server, ask for multiple samples in **one buffered request** rather than uploading the same long prompt repeatedly:

```bash
python3 tools/client.py --choices 4 --temperature 0.8 'Suggest a short title for an essay on urban beekeeping.'
```

This sends chat `n=4`. It does not combine different questions or guarantee four distinct answers. The CLI prints choices in index order and reports total output usage once; use `--stream` for a single answer instead. With four answers to the same 8K-token prompt, median completion time fell from 5.71 s to 1.57 s on the [tested eight-lane core](BENCHMARKS.md#one-prompt-or-several). No custom server or re-export is needed if a suitable batch core is already available.

For **different** questions over a common system message, the [experimental shared-prefix runtime](BENCHMARKS.md#isolated-runtime-build) can share GPU prefill across independent requests. On four staggered requests with 27K shared tokens, the burst took 4.90 s instead of 17.34 s **after graph calibration**. It did not help the same workload with a cold scheduler. See the [calibration overhead and isolation checks](BENCHMARKS.md#different-questions-sharing-a-27k-token-prefix) before opting in.

### Concurrent media

A vision slot is one **request** containing images, not one frame or page. The default reserves two slots, so additional image-bearing requests queue. In the [slot comparison](BENCHMARKS.md#replication-and-capacity-choice), two slots improved rotating-media throughput by 10.6% over one and had the lowest p95 first-token latency. More slots did not reliably improve mixed workloads. In the [new two-slot comparison](BENCHMARKS.md#two-vision-slots-matched-to-the-previous-mixed-release-run), the default answered 359/360 graded questions and reduced total burst time from 340.56 to 330.91 s versus the retested release.

For mostly text traffic, set `DFLASH_IMAGE_SLOTS=1`. Changing slots requires a different batch export; use the same settings for preparation and launch. The slot count does not speed up a single request with multiple pictures.

## Benchmarks: Hyperflare vs TensorFold

### Choosing a profile on DGX Spark

- **Structured output:** The largest 0.7.5 gain was [strict JSON on MXFP8](#strict-json-and-tool-calls). Median request time fell from 1.51 s to 0.57 s. Ordinary code and chat results varied by seed.
- **Long prompts:** `dflash2` led at four of six input lengths. At 219,980 tokens, the first token arrived in 36.05 s, versus 35.82 s in the previous Hyperflare run and 72.34 s on TensorFold.
- **Single-client generation:** `dflash2-mxfp8` led on both code and chat in the five-request test. It generated code 16.8% faster and chat 12.4% faster than historical TensorFold. Use `mtp` for lower memory use.

The December 16 run used [Hyperflare 0.7.5](https://github.com/NVIDIA/hyperflare-inference/tree/395a4a2185b16318098862e7cdcdc34799d68de8) and [recipe `8b3f1bcc`](https://github.com/local-inference-lab/hyperflare-recipes/tree/8b3f1bccb15081df973e6d62da1f382de5937c57) with both Qwen4 patches. All six signed cores were freshly exported on one GB10 (driver 580.196.07) with the same Unbound checkpoint, 4,096-token prefill chunks and vision enabled. Thinking was off; shared KV was 262,144 tokens unless noted. For matched benchmarks only, we added `--no-scheduler-cost-cache` to prevent 0.7.5 from restoring graph timings across launches. This does not disable prompt caching.

**Previous** means the full [Qwen4 run at `529366a`](https://github.com/Actu4l-Human/Qwen4-hyperflare/commit/529366aa6ad6cb959b492bfcbf774060a2275596) using [Hyperflare `15547d84`](https://github.com/NVIDIA/hyperflare-inference/tree/15547d84c9c1b04e965df2614c223a0ed7325a37) and [recipe `5a1ca6be`](https://github.com/local-inference-lab/hyperflare-recipes/tree/5a1ca6bee48c90defa069d3fa1f6174e891640fc). The comparison measures the runtime and export together. **TensorFold v1.4.2 (build `74b1eb92f852`) was not rerun.**

### Generation speed

Output tokens/s on **one active lane**. Decode is the median server rate over five requests. Two-client throughput is the median of three bursts and includes prefill and queueing. Percentages compare each Hyperflare profile with its previous full run, not with TensorFold.

| Workload | TensorFold MTP (historical) | `mtp` | `dflash2` | `dflash2-mxfp8` |
|---|---:|---:|---:|---:|
| Code decode | 85.99 | 79.35 (+0.59%) | 96.97 (+9.27%) | 100.47 (−5.83%) |
| Chat decode | 63.35 | 61.05 (−7.12%) | 63.10 (+1.60%) | 71.17 (+3.86%) |
| Code, two-client throughput | 86.31 | 77.02 (−5.83%) | 91.84 (−5.30%) | 108.61 (+5.11%) |
| Prose, two-client throughput | 64.54 | 60.45 (−4.36%) | 62.81 (−7.93%) | 72.38 (−2.23%) |

We matched prompt hashes, input token counts, workloads and requested seeds across 52 requests per profile. The scored decode trials used a 256-token cap, top-p 0.95, top-k 20 and temperatures of 0.7 for code and bursts or 1.0 for single-client chat.

On a separate 16-seed repeat, the code changes reversed direction: DFlash2 fell 2.0% and MXFP8 rose 3.6%. Chat fell 2.9% and 0.5%, respectively. The paired 95% bootstrap intervals for the geometric mean speed changes all included zero. The five-request results alone do not establish a general decode speedup or slowdown.

### Strict JSON and tool calls

This new comparison ran both versions on the same GB10 with their respective single-lane MXFP8 cores. Each test used 16 matched, uncached inventory-extraction requests after warm-up, with thinking off, temperature 0.7, top-p 0.95, top-k 20 and a 320-token cap. Every answer had to reproduce ten fields with the right types and values. No generated tool call was executed.

| Task | Previous decode, tok/s | 0.7.5 decode, tok/s | Previous request time | 0.7.5 request time | Exact, each version |
|---|---:|---:|---:|---:|---:|
| Strict JSON schema | 40.53 | 148.35 | 1.510 s | 0.567 s | 16/16 |
| Strict function call | 39.70 | 56.89 | 3.803 s | 2.734 s | 16/16 |

Medians include the full request for time and server-reported decode for throughput. JSON output lengths differed (57 vs 65.5 median tokens), so compare elapsed time as well as tokens/s. The maximum number of constrained steps in flight rose from one to two. These results apply to this constrained workload, not arbitrary coding tasks.

### Prompt processing and time to first token

Each cell shows **uncached input tokens/s / seconds to first token** on one lane. Higher throughput and shorter waits are better. The first four rows are medians of three fresh synthetic prompts each; the two longest prompts were measured once each.

| Input tokens | TensorFold MTP (historical) | `mtp` | `dflash2` | `dflash2-mxfp8` |
|---:|---:|---:|---:|---:|
| 6,322 | 3,726 / 1.70 | 5,979 / 1.07 | 5,771 / 1.10 | 5,762 / 1.11 |
| 12,618 | 3,692 / 3.42 | 6,267 / 2.03 | 6,640 / 1.91 | 6,405 / 1.98 |
| 25,182 | 3,626 / 6.95 | 6,331 / 4.01 | 6,779 / 3.75 | 6,461 / 3.92 |
| 50,315 | 3,572 / 14.11 | 6,362 / 7.97 | 6,702 / 7.57 | 6,466 / 7.83 |
| 117,876 | 3,377 / 34.95 | 6,191 / 19.16 | 5,867 / 20.22 | 6,205 / 19.14 |
| 219,980 | 3,044 / 72.34 | 5,864 / 37.77 | 6,147 / 36.05 | 5,913 / 37.48 |

At 219,980 tokens all three profiles were within 0.7% of their previous prefill rates. DFlash2 lost 8.9% at 6,322 tokens and 9.3% at 117,876 tokens. The comparison used [bench.py](tools/bench.py) and [bench_streams.py](tools/bench_streams.py) with extra long prompts. The default `bench.py` command alone does not reproduce the full comparison.

With `CONTEXT=1048576`, DFlash2 processed a **979,868-token** prompt containing text, a PDF and an image at 3,973 tokens/s. Time to first token was 247.90 s cold (previously 248.29 s) and 1.24 s on immediate replay (previously 1.29 s). All eight distinct inputs and their eight replays returned all five requested facts. This tests [specific retrieval tasks](BENCHMARKS.md#long-single-requests), not general reasoning over a million tokens.

### Eight-lane throughput

**Aggregate output tokens/s across clients** on the one-vision-slot cores, not individual stream speed. Each result is the median of three bursts with a 160-token cap per client. The code and prose tests repeat a prompt and seed across clients. The mixed test uses distinct coding and prose tasks in equal numbers.

| Clients | DFlash2 code | MXFP8 code | DFlash2 prose | MXFP8 prose | DFlash2 mixed | MXFP8 mixed |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 88.6 | 98.6 | 67.3 | 74.6 | — | — |
| 2 | 154.6 | 154.1 | 115.9 | 116.4 | — | — |
| 4 | 247.8 | 258.2 | 183.2 | 202.8 | 135.57 | 136.43 |
| 8 | 390.8 | 379.7 | 289.9 | 312.7 | 199.20 | 223.66 |

At eight clients, repeated-code throughput rose 2.3% on DFlash2 but fell 5.0% on MXFP8. Distinct mixed-prompt throughput rose 1.8% and 5.0%, respectively. At four clients MXFP8 mixed throughput fell 5.9%.

**Two-vision-slot MXFP8:** at eight clients, repeated code rose from 381.1 to 391.7 tokens/s and repeated prose from 286.9 to 299.8. In a separate workload with eight distinct text prompts, throughput rose from 203.96 to 205.00 tokens/s. These comparisons use the same slot count on each version, not a controlled estimate of the effect of the second slot.

To reproduce the repeated-prompt test, run this against a fresh eight-lane server for each profile:

```bash
python3 tools/bench_streams.py http://127.0.0.1:8888 --streams 1,2,4,8 --sizes 8000,32000 --tokens 160 --reps 3 --seed 9001
```

### Cold startup

Read-ahead reduced median time to readiness by **44.8%**, from 39.46 to 21.76 seconds (previously 39.49 to 22.66). Full weight verification took 30.95 seconds without read-ahead and 12.10 seconds with it. The four launches used the same signed DFlash2 core in off/on/on/off order, with 0% of the embedding table resident in the page cache before each launch.

### Quality and retrieval checks

Each eight-lane profile with one vision slot returned 16/16 short labels and 8/8 distinct labels from concurrent long prompts totaling 157,742 input tokens, without returning another request's label. In the separate [eight-document history test](BENCHMARKS.md#long-document-histories-and-shared-kv), single-lane DFlash2 with `CONTEXT=1048576` answered 24/24 correctly. Median time to first token on follow-ups was 127 ms, previously 130 ms.

| Cases passed out of 22 | Previous | 0.7.5 |
|---|---:|---:|
| DFlash2, one lane | 15 | 13 |
| MXFP8, one lane | 14 | 14 |
| DFlash2, eight lanes | 15 | 14 |
| MXFP8, eight lanes | 14 | 14 |

The [local quality cases](tools/quality_cases.py) and [applied tasks](tools/applied_cases.py) fell from 58/88 to 55/88. All four configurations missed the 16K ledger, both rainfall tasks, OCR and the route diagram. The separate [public text subsets](BENCHMARKS.md#how-to-interpret-these-trials) totaled 91/108 in both runs. These small samples do not establish quality equivalence.

### Image, video and PDF results

The first three rows use [generated fixtures](tools/bench_media.py). Each single-lane profile answered 96 questions. The mixed workload used 504 requests, of which 360 had graded answers.

| Workload | Previous | 0.7.5 |
|---|---:|---:|
| Single-lane media, all three profiles | 288/288 | 288/288 |
| Four-client video, two-slot MXFP8 | 96/96 | 96/96 |
| Four-client PDF, two-slot MXFP8 | 31/32 | 32/32 |
| Mixed traffic, two-slot MXFP8 | 360/360 | 359/360 |
| Chart titles, DFlash2 | 88/131 | 85/131 |
| Maximum bar labels, DFlash2 | 15/16 | 15/16 |
| Video questions, DFlash2 | 179/258 | 178/258 |
| Historical scan facts, DFlash2 | 138/404 | 136/404 |

With four clients, scene sampling processed 3.81 video requests/s versus 2.01 for uniform sampling. Automatic PDF handling processed 2.03 requests/s versus 0.71 for visual-only rendering. Both comparisons include local conversion. The mixed workload missed one PDF table answer. The synthetic PDFs included simple text, so the speed difference may not carry over to scans.

**Separate checks:** The five matched vision smoke tests passed, up from four. Seeded MXFP8 shape checks fell from 216/216 to 213/216, mostly on reused image prefixes. A DFlash2 video-order check also failed during initial qualification. On 24 seeds with that clip, scene sampling passed 24/24 on both versions; uniform sampling fell from 24/24 to 17/24 with seven replies hitting the 96-token limit. A subsequent repeat passed all 24 uniform cases. These probes are not part of the generated-fixture totals.

The [public media checks](BENCHMARKS.md#public-media-checked-on-the-upgrade) use subsets of NVIDIA Synthetic Charts, CLEVRER and olmOCR-bench, not official benchmark scores. **Verify critical text against the original scans.** Automatic mode matched only 136 of 404 exact text and reading-order checks.

## Configuration

Flags override exported variables, which override literal `.env` entries. Paths should be absolute. Use `./start.sh --help` for flags.

| Setting | Default and meaning |
|---|---|
| `HOST`, `PORT` | `127.0.0.1`, `8888`. The only other bind is `0.0.0.0` with a key file. mDNS advertising is off. |
| `FLARE_API_KEY_FILE` | Optional owner-only regular file (`chmod 600`) containing one printable bearer key. Use this setting rather than a separate `server.api_key` in Flare's config so the probe has the same credential. |
| `SERVED_NAME` | `Qwen4-35B-A3B-Unbound-NVFP4`. Override when intentionally using another Qwen4 core. |
| `PARALLEL`, `--parallel` | 8 on `dflash2-mxfp8`, 1 otherwise. Range 1–8. To increase beyond the prepared capacity, stop and re-export with the larger value. |
| `DFLASH_IMAGE_SLOTS` | 2 on MXFP8 DFlash2 batches, 1 on other batches. Range 1 through `PARALLEL`. Selects an export, not a runtime override. |
| `CONTEXT`, `--context` | 262144 **shared** KV tokens (`--kv-cache-limit`), not a per-request allocation. Actual capacity depends on the prepared core and free memory. |
| `FLARE_CORE`, `--core` | Explicit primary `.safetensors` path instead of the local export record. |
| `FLARE_PUBLISHER_KEYS` | Optional public publisher profile for `flare inspect` and `flare run`. |
| `FLARE_TRUST_STORE` | Defaults to `$STATE_DIR/trust.toml` for the managed runtime, Flare's account default for a custom `FLARE_BIN`. Does not grant new approvals. |
| `FLARE_PROFILE` | `dflash2-mxfp8` (default, all eligible target projections), `mtp` (lower memory), `dflash2` (original target precision), `dflash2-head` (MXFP8 target head only), or `tether-mxfp8` (experimental Tether). |
| `DFLASH_ALPHA` | Runtime only. `1:1.5,2:1.5,4:1.0,8:0.8` on MXFP8 DFlash2 batches, `1.5` otherwise. Positive scalar or increasing `max_batch:alpha` pairs. First covering limit wins; larger batches use the last exponent. Apply with `./start.sh restart`. |
| `DFLASH_DRAFTER` | `dari` for `dflash2-mxfp8` with FP8 KV, `radixark` otherwise. Alternatives: `agent-v1`, `quant-mind`, `blackwellboy` or `incoai`. Changing drafters requires another download and export. |
| `PREFILL_CHUNK_SIZE` | DFlash2 export: `4096` (default) or `8192`. This is the prompt work per step, not the context budget. |
| `B12X_DYNAMIC_DETERMINISTIC_OUTPUT` | DFlash2 export: `0` (default) or `1` for deterministic dynamic MoE reductions. Not a guarantee of repeatable text. |
| `PACKED_PREFILL` | On for `dflash2-mxfp8` batches with pinned kernels and FP8 KV, off otherwise. `1` explicitly requires batch preparation; `0` disables it. Packs short text up to 128 tokens per request. Long and image prompts use the normal path. |
| `KV_CACHE_FORMAT` | `fp8` (default). `nvfp4_4o6kv` changes target K/V precision. Experimental RadixArk DFlash2 only; cannot be combined with packed prefill. |
| `B12X_PROFILE` | `pinned` (default), `qsa`, `gb10`, `gb10-tc` or `gb10-pipeline`. Experimental variants require managed preparation (`IGNITION_BIN` unset), DFlash2, standard prefill and FP8 KV. Each uses its own exporter, kernel cache and core record. |
| `PREFIX_COALESCE_MS` | `0` (off). A positive maximum wait up to 15000 requires a coalescing-capable custom `FLARE_BIN` and at least two lanes. Not supported by stock 0.7.5. |
| `SCHEDULER_COST_CACHE` | `1`. Set to `0` for independent benchmark runs: skip persistent graph timing reads and writes. GPU prompt reuse is unaffected. |
| `FLARE_BIN`, `IGNITION_BIN` | Unset: use pinned project-local tools. Set an absolute path or a command name to use your own executable instead. A custom exporter needs `hf` beside it or on `PATH` for downloads. |
| `STATE_DIR`, `HF_CACHE` | Private `${XDG_STATE_HOME:-$HOME/.local/state}/qwen4-hyperflare` and Hub home `${HF_HOME:-$HOME/.cache/huggingface}`. A custom exporter uses its own Flare configuration for cores and signing. |
| `CUDA_HOME`, `HF_HUB_OFFLINE` | Toolkit root (normally `/usr/local/cuda`); `HF_HUB_OFFLINE=1` prevents tool and model downloads. |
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
tools=work/spark-0.7.5/exporter
CUDA_VISIBLE_DEVICES=0 FLARE_RUN_CUDA_TESTS=1 "$tools/venv/bin/python" -m pytest -q \
  "$tools/recipes/tests/components/test_sm121_fp8_sparse_attn_cuda.py" \
  "$tools/recipes/tests/recipes/test_qwen38_gdn_recovery_cuda.py" \
  "$tools/recipes/tests/components/test_grammar_delivery_wiring.py"
```

Before promoting a change to the exporter/server commit, recipe commit, lock or patch, keep the previous checkout, tools and both signed cores (including companions and public profiles) intact. Record the candidate and previous source pins, lock and patch digests, and GB10 driver/CUDA versions. Compare the package selections from the frozen lock in two fresh tool checkouts on the same platform before qualifying the candidate.

On an idle GB10, use a separate checkout and a fresh private `STATE_DIR` so managed export cannot reuse previous cores. For a manual installation, also configure an empty Ignition `paths.core_cache`. Use the candidate's matching Ignition and Flare and leave `FLARE_CORE` unset in both the shell and `.env`. Run these steps first with `FLARE_PROFILE=mtp`, then with `FLARE_PROFILE=dflash2`, with `PARALLEL=1` for both:

1. Run `scripts/prepare.sh` and confirm a new signed core was exported. Inspect the primary file and confirm the expected checkpoint, publisher and profile before approving trust.
2. Start with `PREPARE=0 ./start.sh --foreground` and wait for readiness. Check the model list and a known text completion (including streaming), then run `python3 tools/visioncheck.py` and confirm that the colors match their shapes. Stop the server before switching profiles.
3. Promote only after both profiles pass export, readiness, text and vision checks, and the device tests above pass. Record the results with the candidate pins; CPU CI and benchmark timings alone are not qualification.

If qualification fails, keep the previous pins. To roll back after deployment, stop the candidate, restore the previous checkout, recipe patch and frozen lock as a set, and start with the previous Flare binary and the corresponding previous signed core (`FLARE_CORE`, or the previous profile's state directory). Set `PREPARE=0` to prevent an unintended re-export. Do not reuse candidate state or cores for rollback.

Hyperflare is a research runtime. TensorFold's Docker build, patch stack, qualification scripts, DFlash2 presets and benchmark results do not carry over. Use the [Hyperflare DFlash2 profile](#single-lane-gb10-performance-profile) described above. Specialist tools that depend on TensorFold-only endpoints or counters may not work. For supported requests see [Hyperflare's API](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/api.md).

The MIT license covers this project's own code. Hyperflare, its dependencies and model weights have separate terms. Hosted services, APIs and products must credit [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) wherever the model is listed or described.
