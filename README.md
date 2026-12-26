# Qwen4 on DGX Spark with NVIDIA Hyperflare

Serve [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) on **one GB10** at `http://127.0.0.1:8888/v1`. [Other checkpoints](#alternative-checkpoints-and-prefill) are opt-in. This variant of Actu4l-Human/Qwen4 replaces its TensorFold Docker build with [Hyperflare](https://github.com/NVIDIA/hyperflare-inference). No Docker, Zig, TensorFold or TensorFlow installation is needed.

**Ignition prepares; Flare serves.** A Hub checkpoint, a TensorFold view and a Hyperflare core are different things. `scripts/prepare.sh` verifies the source files and exports a signed, GPU-specific core with the [official Qwen4 recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/92d9f7f3f32347698bef4111c2bcd6d4d7fba1f9/docs/models/qwen38.md) and the [compatibility patches](#prepare-from-the-pinned-checkpoint). `./start.sh` launches the native Rust server, not a Python inference server. Keep the primary core file, its companions and the signing profile together in their respective locations.

[Benchmarks: Hyperflare vs. TensorFold](#benchmarks-hyperflare-vs-tensorfold) · [DFlash2 setup](#single-lane-gb10-performance-profile) · [Images, video and PDFs](#images-video-and-pdfs) · [Experiment results](BENCHMARKS.md)

## Quick start

On an **idle DGX Spark** with Ubuntu arm64, a working NVIDIA driver, Bash, Git and Python 3.12 or later, open a terminal as your normal user. The exporter runs on a pinned CPython 3.12.16 that the launcher installs with uv, so Ubuntu releases without Python 3.12 work too. Allow **at least 120 GiB free** for the 43.66 GiB source checkpoint, one compiled core, build dependencies, staging and caches. Leave extra room if needed for the native Flare build, additional profiles or older cores kept for rollback. The first run needs internet access and can take over an hour.

```bash
git clone https://github.com/Actu4l-Human/Qwen4-hyperflare.git
cd Qwen4-hyperflare
install -m 600 .env.example .env
# Optional: edit .env to change the profile, port or storage locations.
./start.sh
```

The default serves **eight concurrent requests, including up to two image-bearing requests at once**, on `127.0.0.1:8888`. The 393,216-token KV budget is shared by all requests. It leaves room to resume a 256K prompt after its reasoning budget closes, which halved that request's time in [five paired runs](BENCHMARKS.md#shared-kv-capacity). The managed Ignition exporter and Flare runtime both use Hyperflare 0.7.11. The signed core uses Unbound `dflash2-mxfp8`, the pinned [Dari Agent drafter](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/tree/3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9) and packed short-text prefill. Use a private cache session to reuse [up to eight image embeddings](#reuse-images-in-a-private-session). [Why two vision slots?](#concurrent-media)

Flare can reuse earlier turns when a client omits prior reasoning. In [an earlier GB10 comparison](BENCHMARKS.md#hyperflare-079-on-gb10), the 0.7.9 setup processed 26,255 prefill tokens instead of 46,097 on 0.7.7. Three cold runs per configuration showed no clear throughput gain. [Upgrading an existing core?](#already-have-a-signed-qwen4-core)

`./start.sh --dry-run` previews the plan without installing, downloading or starting anything. A managed plan and every managed start begin with the selected release, for example `Hyperflare 0.7.11: exporter and runtime (FLARE_VERSION unset)`. The default converts eligible target projections to MXFP8 during preparation; this can change answers. Set `FLARE_PROFILE=dflash2` to preserve dense target projections, or `FLARE_PROFILE=mtp` and `PARALLEL=1` for the previous lower-memory Unbound default. Both of those profiles export and serve on Hyperflare 0.7.5. The [`FLARE_VERSION` row](#configuration) explains how the launcher chooses the release. Shell variables override `.env`, which overrides the built-in defaults.

**What to expect on first use:**

1. The launcher builds `exporter-0.7.11-multi-vision` and `runtime-0.7.11-vision` from the same [Hyperflare 0.7.11 revision, `bf94837`](https://github.com/NVIDIA/hyperflare-inference/tree/bf94837e48acaba844eea1718be6f32c2115d4c2). It applies the [nine runtime patches in the order shown below](#experimental-native-builds) and installs the patched binary at `work/spark-0.7.5/flare-0.7.11-vision/flare`. A stock 0.7.11 binary is not a substitute. The host page size patch lets cores exported on a 4 KiB-page host load on a 64 KiB-page kernel such as `7.3.0-*-nvidia-64k`. The [required tool call patch](BENCHMARKS.md#required-qwen-tool-calls-start-at-the-call) makes a reply to `tool_choice: "required"` or a named tool start with the call rather than spend its output budget on prose. If Ubuntu build packages or the CUDA 13 toolkit are missing, the launcher shows the exact APT command. **Nothing runs with sudo unless you say yes in the terminal.** You can decline and have an administrator install the listed packages instead. It uses existing repositories and indexes, not a driver installer. For a nonstandard toolkit, set `CUDA_HOME` in `.env`.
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

### Reasoning controls

Both clients accept `--effort off|low|high|xhigh`. The plain client's `--max-tokens` is a **total** ceiling. With `--thinking-budget`, leave at least two more tokens for the reasoning close and the start of the answer. Allow more for a complete reply. A cap does not force the model to think that long.

On Helios, the smart client adds one slot for the reasoning close to `--thinking-budget` plus `--answer-tokens` when thinking is enabled. Leave `--reserve` at zero. For example, a cap of 32 and an answer allowance of 8 give a total of 41. The answer allowance includes end-of-turn tokens.

```bash
python3 tools/client.py --stream --effort high --thinking-budget 512 --max-tokens 1024 'Explain why the tests fail.'
python3 tools/smart_client.py --stream --effort low --escalate 1 --answer-tokens 512 'Check the arithmetic twice: 231 times 745.'
```

`--stream` measures first visible text separately from reasoning; the clients buffer output. Non-reasoning tokens include control tokens. Escalation is opt-in: the smart client may make up to two additional higher-effort requests if it gets no answer, or a Python caller's `check(reply)` rejects a completed answer. It does not retry a tool call, a partial visible answer stopped at the limit, or a transport error. An explicit cap holds on each attempt. Use `smart_client.spent(reply)` for the cost of the **whole** chain.

Use `python3 tools/thinkcheck.py --budget-only --budgets 8,32` to check reasoning limits in JSON and streaming replies without requiring identical sampled text. A cap too large to test against the uncapped reply is reported as `UNCHECKED` without skipping smaller caps. This checks token counts and a visible answer, not arithmetic accuracy.

### Check the sampler before timing or grading

The clients request `temperature=0` by default. That **does not imply greedy decoding** on a signed core. With normal model discovery, both CLIs warn if the advertised range would clamp a sent value. Explicit `MODEL` overrides skip discovery unless you set sampler options or ask for a strict check. Use `--strict-sampling` to reject known clamps and unknown bounds *before* generation. It does not change the request to make it pass.

```bash
python3 tools/client.py --strict-sampling --temperature 0.7 --top-k 20 --top-p 0.95 'Reply only OK.'
python3 tools/smart_client.py --strict-sampling --temperature 0.7 --effort off 'What is 24 times 5?'
```

In Python, `client.model_sampling(client.model_id(), lookup=True)` returns the selected card's defaults and ranges. `client.sampling_summary(request, metadata=card)` records requested and **implied** settings, not the sampler state of a particular reply. On a dedicated server, compare `flare_sampling_parameter_clamped_total` around each run. It is a process counter; do not attribute someone else's requests to yours.

### Opt-in agent runtime

The `agent` preset selects balanced scheduling and disables persistent scheduler timings. It does not select a Hyperflare release, an exporter or a core. Every managed 0.7.11 launch already uses both settings, with or without the attachment cache, so the preset adds nothing on the default profile. The preset needs Hyperflare 0.7.11, or a custom `FLARE_BIN` from 0.7.7 or later. The launcher rejects it when the release is 0.7.5, which happens with `FLARE_VERSION=0.7.5` or on a profile that only the 0.7.5 exporters build. Remove the `0.7.5` pin or choose a profile that 0.7.11 builds. GPU prefix reuse and publisher checks stay on.

```bash
./start.sh --preset agent --dry-run
./start.sh restart --preset agent
# Return to normal settings:
./start.sh restart --preset default
```

Use `FLARE_PRESET=agent` in `.env` to persist the choice. A command-line preset applies to that invocation only. Leave `FLARE_VERSION` and `DFLASH_ALPHA` unset when switching. A `0.7.5` pin or a `DFLASH_ALPHA` value selects Hyperflare 0.7.5, and `agent` is rejected there. Explicit scheduler policy and timing cache settings override the automatic defaults. `--preset default` ignores the preset in `.env`, not explicit low-level overrides. The previous uncached agent setup paired stock Flare 0.7.9 with a core from the 0.7.5 exporters, and the launcher no longer builds that pair. `VISION_EMBEDDING_CACHE_ENTRIES=0` with `--preset agent` now selects the uncached 0.7.11 export and the managed 0.7.11 runtime, which have not been measured. Install any needed runtime and prepare the corresponding core before going offline.

### Reuse a private prefix across restarts

Disk caching is **off by default**. For a trusted, single-user loopback service, set `PREFIX_CACHE_DISK_GIB=16` and `PREFIX_CACHE_MAX_AGE_SECONDS=3600` in `.env`, then restart. These are a retention budget in GiB and an idle age in seconds, not a memory guarantee or a secure erase. Keep `STATE_DIR` on private local storage. Do not use this for sensitive or multi-tenant traffic.

```bash
# Use a new private directory. Never share this file or put it in source control.
mkdir -m 700 work/private-session
python3 tools/smart_client.py --cache-session work/private-session/project-a \
  --source example.py 'What is the purpose of this file?'
```

Both clients accept `--cache-session FILE`. In Python, use `Session().conversation(cache_session=path)`. The private file holds a random seed, not a transcript, API key or server state. The namespace depends on the endpoint, model and credential. Re-send the same prefix or history. A different question, expired entry, cache pressure, incompatible core or missed checkpoint can still cause prefill. The client file alone doesn't enable persistence. Flare's cache under `STATE_DIR/prefix-cache-<version>` can contain sensitive model state and prepared inputs; setting the limit back to `0` doesn't delete those files. Stop the service before removing its cache. Never use a salt as access control.

### Alternative checkpoints and prefill

**What to try first:** keep Unbound + Dari and the two image slots for concurrent images. The [earlier agent preset comparison](BENCHMARKS.md#agent-preset-versus-default) used uncached stock Flare 0.7.7 on a core from the 0.7.5 exporters. The launcher no longer builds that pair, and the comparison does not describe the 0.7.11 runtime with or without the attachment cache. On 0.7.7 it cut replay time by 4.7% on average and solved 36/36 high-effort repairs, but one replay was slower, it lost two repairs with thinking off, and the mixed workload took 2.2% longer. For tool-heavy work on 0.7.5 try `agent-v3` separately. [The gains did not stack](BENCHMARKS.md#do-077-and-v3-work-better-together). [Chiseled](BENCHMARKS.md#chiseled-versus-unbound) gave shorter answers on a public subset but cost more per solved repair. [Full media results](BENCHMARKS.md#full-media-and-long-context-confirmation) favor keeping Unbound.

**Agent and edit-heavy work on the default profile:** `DFLASH_DRAFTER=prexon` swaps Dari for the [Prexon drafter](BENCHMARKS.md#drafters-hugepages-and-three-upstream-changes). Over six passes it decoded tool calls 3–6% and edit replays 13–19% faster, and its one export prefilled uncached prompts of 12,606 tokens and more 3–5% slower. It needs its own download and export. It is available only on Hyperflare 0.7.11 with `dflash2-mxfp8`, with or without the attachment cache. `FLARE_VERSION=0.7.5`, the older profiles and `TARGET_HEAD_QUANTIZATION=bf12` refuse it. The uncached and single-lane Prexon exports have not been measured.

Keep the existing `STATE_DIR` for rollback, stop serving, and remove explicit core, model-name and executable overrides. Preview one change at a time; omit `--dry-run` to actually prepare and serve. Runtime-only switches reuse the signed core if the cache mode is unchanged. A different target, embedding precision, drafter or kernel profile gets a separate record.

```bash
FLARE_SCHEDULER_POLICY=interactive ./start.sh --dry-run
DFLASH_DRAFTER=agent-v3 ./start.sh --dry-run
DFLASH_DRAFTER=prexon ./start.sh --dry-run
PREFILL_KERNELS=accurate-hc ./start.sh --dry-run
QWEN4_TARGET=chiseled ./start.sh --dry-run
QWEN4_TARGET=swift PLE_DTYPE=fp8 ./start.sh --dry-run
QWEN4_TARGET=mako-pro PLE_DTYPE=fp8 ./start.sh --dry-run
QWEN4_TARGET=omp PLE_DTYPE=fp8 ./start.sh --dry-run
QWEN4_TARGET=pi PLE_DTYPE=fp8 ./start.sh --dry-run
QWEN4_TARGET=nvidia ./start.sh --dry-run
QWEN4_TARGET=eidonix ./start.sh --dry-run
DFLASH_DRAFTER=agent-merge ./start.sh --dry-run
B12X_PROFILE=gb10-dec19 ./start.sh --dry-run
```

- `unbound-v2` selects [Unbound v2.0 NVFP4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/95721525dade08e7b8de950ffc2bbf4525b99715). Its configuration, index and embedding table match v1.4. Shards 6–10 hold new routed-expert and vision weights, so answers and draft acceptance can differ. It exports to its own core record. In the [GB10 comparison](BENCHMARKS.md#unbound-v20-against-v14) it reasoned longer with thinking on and hit the 1,024-token public cap more often. Its lower public score in that run is within the spread of repeated v1.4 passes. v1.4 remains the default.
- [Chiseled NVFP4](https://huggingface.co/WarCollarIndustries/Qwen4-35B-A3B-Chiseled-NVFP4/tree/ade21818ea2487f9bd35a4e44319e41ca0474487) retains the original expert weights. The converter splits its single BF16 n-gram table into 128 planes without changing the elements. The default MXFP8 serving profile still converts eligible dense projections; select `FLARE_PROFILE=dflash2` to avoid that conversion.
- [Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/tree/1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f) ships BF16 weights. Ignition quantizes its fused routed experts to NVFP4 **W4A16** at export. This is neither a BF16 inference run nor a calibrated W4A4 model.
- `mako-pro` and `mako-speed` select the [Pro](https://huggingface.co/SharkQuant/Mako-Pro-Qwen4-35B-A3B-BF16) and [Speed](https://huggingface.co/SharkQuant/Mako-Speed-Qwen4-35B-A3B-BF16) derivatives of Swift. `qwen` selects [official Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B); `omp` merges the [OMP xhigh preview](https://huggingface.co/harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview) into that base, **not Unbound**. It changes 40 attention projections, not the template or the client's reasoning policy. These targets use the same expert conversion as Swift. Compare `omp` against `qwen` at matching effort and precision.
- `pi`, `kaio` and `super` merge the [multi-effort Pi adapter](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted), [Kaio tool adapter](https://huggingface.co/kaio-compute/qwen4-35b-a3b-tool-calling-lora) or [five-harness adapter, r32 only](https://huggingface.co/pragmaticcs/Qwen4-35B-A3B-Pi-Hermes-OpenCode-Codex-OMP-Merged-SuperAdapter) into the official BF16 Qwen source, not into Unbound. Kaio also changes 90 linear-attention projections. This transfers a GGUF-trained adapter to a different base precision; it does not reproduce the author's serving stack. Set reasoning effort on requests, not through the adapter name.
- `unbound-bf16` starts from [Unbound v1.4 BF16](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/tree/51d1db697eb4613ba5aa478d485f0df0feb06190). Compare it with `qwen` at identical table precision and DFlash2 settings to study draft acceptance with the same W4A16 expert conversion. It is **not** the default `unbound` ModelOpt export or a BF16 inference run.
- The preceding alternatives use BF16 embeddings by default (38.1 GiB in RAM). Opting into `PLE_DTYPE=fp8` halves that table but can change answers. The source snapshot stays intact; allow space for **source + normalized copy + signed core** per variant, plus caches. Budget at least 250 GiB free for Chiseled or 350 GiB for each new BF16 model. Do not place the cache on an untrusted shared volume.
- `nvidia` is the [NVIDIA ModelOpt NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22), with its native FP8 embedding table. It has its own four pinned shards; no rewriting or adapter is involved. The normal `dflash2-mxfp8` profile still converts eligible dense projections.
- `eidonix` keeps the [hybrid checkpoint](https://huggingface.co/eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid)'s 12 MXFP8 and 28 NVFP4 routed layers and its native NVFP4 embedding table. Leave `PLE_DTYPE` unset. The exporter uses a corrected quantization sidecar in the verified view; the original files are unchanged.
- `agent-merge` converts only the [pinned BF16 GGUF](https://huggingface.co/ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge) into the native DFlash2 layout. The 32 FP32 tensors round to BF16; both generated files are hash-checked. This isn't a generic GGUF importer. Choose one experimental recipe at a time. Eidonix and Agent-Merge require stock prefill kernels.
- `gb10-dec19` is a separate [FlashInfer kernel revision](https://github.com/local-inference-lab/flashinfer/commit/b0e67f2f8c58be337a13abf65f81694fd95370a9), not a runtime upgrade. It supports packed Unbound + Dari without the automatic attachment cache. Leave `IGNITION_BIN` unset and re-export.
- New targets, [agent-v2](https://huggingface.co/omkardamame/Qwen4-35B-A3B-DFlash2-v2) and [agent-v3](https://huggingface.co/omkardamame/Qwen4-35B-A3B-DFlash2-v3), and the prefill variants require `dflash2`, `dflash2-head` or `dflash2-mxfp8` with `B12X_PROFILE=pinned` and `KV_CACHE_FORMAT=fp8`. Leave `IGNITION_BIN` unset for automatic selection. Accurate prefill avoids [SM121 FP8 query rounding](https://github.com/local-inference-lab/hyperflare-recipes/commit/ba5776820a0dca643d7e05670f39bd5b9db4b3a6) and limits the affected [direct QSA autotuner](https://github.com/local-inference-lab/flashinfer/pull/575) to four KV warps. `hc` separately enables [cooperative hyperconnection prefill](https://github.com/local-inference-lab/hyperflare-recipes/pull/417) where occupancy permits.
- [Flare 0.7.7](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.7) and later releases, including the managed 0.7.11 runtime, use their own speculative verification policy. `DFLASH_ALPHA` applies only to Hyperflare 0.7.5. Stock 0.7.7 and 0.7.9 are no longer managed runtimes. To serve with one, supply it as a custom `FLARE_BIN` and set `FLARE_VERSION` to its release. The 0.7.7 [HTTP Responses store](https://github.com/NVIDIA/hyperflare-inference/blob/v0.7.7/docs/api.md#responses-storage-chaining-and-websocket-mode) is disabled by default. `store: true` retains conversation data in a bounded, process-local store; `previous_response_id` can branch or continue the conversation. This does not reserve GPU KV pages. Avoid retention for sensitive requests. A restart clears stored IDs.

For alternate targets, the helper verifies the original snapshot and publishes a separate directory under `HF_CACHE/hyperflare-qwen4`. The normalized manifest itself is pinned in the checkout. After an interrupted conversion, rerun preparation with the same target and precision; it only reclaims its own incomplete staging data. If a **published** view fails verification, move the entire reported view directory aside, not just one plane, and leave the source snapshot intact. Rebuilding never authorizes a different signing key.

### Experimental native builds

These are independent experiments. Keep Unbound, `dflash2-mxfp8`, Dari, stock prefill, FP8 KV and pinned B12X. Stop serving before preparing another core. Unset `FLARE_CORE` and `IGNITION_BIN` for an automatic export. Keep your original core and trust store.

See the [GB10 comparisons and reproduction commands](BENCHMARKS.md#hyperflare-079-on-gb10) before re-exporting. The managed default includes the eight-entry attachment cache and turn retention. Pair packing, temporal input, draft scales, cutoffs, PDL and the BF12 target head remain experiments. In the Runtime column, Stock means the managed stock Flare 0.7.5 runtime. Except for the BF12 target head, only the 0.7.5 exporters build the export experiments in the table. Their exporter and managed runtime are therefore Hyperflare 0.7.5, and `FLARE_VERSION=0.7.11` is rejected for them.

| Setting | What changes | Runtime |
|---|---|---|
| `SHARED_PREFIX_CHECKPOINTS=1` | Learns where prompts diverge. A second branch may create a checkpoint for later requests. No new core. | `shared-cuts` |
| `VISION_EMBEDDING_CACHE_ENTRIES=16` | Exports 16 GPU rows (16 MiB each). Use the same count at startup. | `vision-embeddings` |
| `FLARE_QWEN4_GDN_REPLAY=1` | Exports a graph with deferred FP32 recurrent updates. | No runtime patch |
| `DFLASH_HYBRID=copy` | Exports request-local copying with full target verification. | Use `hybrid-draft` for separate copy counters |
| `FLARE_QWEN4_DRAFT_TRACE=train-01` | Exports and logs draft confidence for calibration, **not timing**. | `hybrid-draft` |
| `DFLASH_HYBRID=learned` or `both` | Exports a fitted cutoff alone or with copying. Set `DFLASH_CUTOFF_MODEL` to the fitted `v1:` or `v2:` string. | Use a matching patch for counters |
| `DFLASH_DRAFT_SCALE=1.15` | Changes only the corrected draft logits. Explicit scales and lane-aware `v2:` fits select a separate adaptive exporter. | Stock for timing; `hybrid-draft` then `adaptive-draft` for tracing |
| `QWEN4_EXPERIMENT=mse-head`, `sorted-head` or `compact-verify` | Respectively fit NVFP4 draft scales at export, sort the dynamic support by vocabulary ID, or compare a compact full-vocabulary verifier to the stock sparse verifier. | Stock |
| `QWEN4_EXPERIMENT=grouped-qsa`, `parallel-topk` or `grouped-topk` | Use request-aligned compressed-key scoring, parallel selection, or both for eligible small-row first chunks. Subsequent chunks use the normal carry merge. | Stock |
| `QWEN4_EXPERIMENT=pdl` | Enable Triton programmatic dependencies in compiled Qwen4 forwards, with a separate static launcher. | A custom `FLARE_BIN` from 0.7.7 or later for dependency readback, declared with `FLARE_VERSION=0.7.7` or `0.7.9`. No managed runtime serves this export. |
| `FLARE_VISION_PACK_PAIRS=1` | Opt into packing eligible pairs within a prompt on the per-attachment core. Runtime only. | Managed cached 0.7.11 build, or the matching custom build below |
| `TARGET_HEAD_QUANTIZATION=bf12` | Export the target vocabulary projection with BF12+CSR via `exporter-0.7.11-bf12`. In the earlier test on the cached 0.7.9 profile, median throughput was lower than MXFP8 on `dflash2-mxfp8`. The 0.7.11 export has not been measured. We have not compared it with BF16 on `dflash2`. | Managed 0.7.11 runtime, the same release as the exporter, with or without the attachment cache. Rejected with `FLARE_VERSION=0.7.5`. |

For custom builds, use a **clean source directory per runtime variant**. Install Rust and the upstream native build prerequisites first. The managed runtime applies the nine patches below to [Hyperflare 0.7.11](https://github.com/NVIDIA/hyperflare-inference/tree/bf94837e48acaba844eea1718be6f32c2115d4c2). The 0.7.9 versions of the original patches are in Git history before the [0.7.10 comparison](BENCHMARKS.md#hyperflare-0710-runtime). Older unported lab patches (`shared-cuts`, `restore`, `temporal`, `hybrid-draft` and `adaptive-draft`) target [0.7.7](https://github.com/NVIDIA/hyperflare-inference/tree/7af47681272586bf3d106b432e8cfc7f54444a2a). Do not reuse a cache, calibration or core from an incompatible experiment.

```bash
src="$PWD/work/flare-0711-custom"
git clone --no-checkout https://github.com/NVIDIA/hyperflare-inference.git "$src"
git -C "$src" checkout --detach bf94837e48acaba844eea1718be6f32c2115d4c2
applied=1
for p in vision-embeddings multi-vision retention pr1266-shared-snapshot-pages \
    pr1288-speculative-occupancy-costs pr1320-vision-slot-release pr1270-divergence-checkpoints \
    pr1377-host-page-size qwen-required-tool-entry; do
  git -C "$src" apply "$PWD/patches/hyperflare-$p.patch" || { applied=0; break; }
done
[[ $applied == 1 ]] &&
  cargo build --locked --release --manifest-path "$src/flare-cli/Cargo.toml" --bin flare &&
  export FLARE_BIN="$src/flare-cli/target/release/flare" FLARE_VERSION=0.7.11 FLARE_PRESET=agent \
    VISION_MULTI_IMAGE=1 VISION_EMBEDDING_CACHE_ENTRIES=8
```

For a legacy experiment, use a separate shell without the vision overrides:

```bash
variant=shared-cuts   # or restore, temporal, hybrid-draft
src="$PWD/work/flare-$variant"
git clone --no-checkout https://github.com/NVIDIA/hyperflare-inference.git "$src"
git -C "$src" checkout --detach 7af47681272586bf3d106b432e8cfc7f54444a2a
git -C "$src" apply "$PWD/patches/hyperflare-$variant.patch"
# For lane-aware traces, apply hyperflare-adaptive-draft.patch after hybrid-draft.
cargo build --locked --release --manifest-path "$src/flare-cli/Cargo.toml" --bin flare
export FLARE_BIN="$src/flare-cli/target/release/flare" FLARE_VERSION=0.7.7 FLARE_PRESET=agent
```

Use the same trust store and **public** publisher profile as your installation. With a managed installation, point `FLARE_TRUST_STORE` at the existing `trust.toml` in your private state directory. Leave `DFLASH_ALPHA` unset. Untagged source builds report `0.0.0`. Set `FLARE_VERSION` to the release used for your custom `FLARE_BIN`: `0.7.11` for the attachment stack or `0.7.7` for the legacy example. A custom binary may declare `0.7.5`, `0.7.7`, `0.7.9` or `0.7.11`. The launcher accepts `0.7.7` and `0.7.9` only with a custom `FLARE_BIN`, and it prepares their cores with the 0.7.5 exporters. With `FLARE_BIN` set and `FLARE_VERSION` unset, the launcher selects 0.7.5. Set `FLARE_PRESET=agent` as shown. Set the option from the table before `./start.sh --dry-run`, then launch normally. The launcher does not replace a manually selected binary with a managed one. To revert, stop, unset the overrides and start with the original profile.

[Original vision reuse](BENCHMARKS.md#reusing-vision-embeddings) requires a single image. An explicit positive entry count without `VISION_MULTI_IMAGE=1` still selects that original mode and needs a matching custom binary. `tools/bench_reuse.py --mode images --require-hits` checks the original single-image contract; `--mode branches` checks forks. Use the [attachment probes](#reuse-images-in-a-private-session) instead for per-attachment cache results.

For native temporal input, start the `temporal` runtime on loopback and run `work/media/bin/python tools/temporal_input.py --video clip.mp4 --frames 8 'What changed?'`. The sandboxed client samples 2–16 ordered JPEGs. The runtime packs two genuine temporal planes per vision patch, with midpoint timestamps and video tokens. Each pair is its own attention segment, not a whole-clip encoder pass. This experimental wire format is not `video_url` and does not require a native demuxer or new server dependencies. The regular video client still uses labelled stills.

To trace active lanes, set **both** `DFLASH_DRAFT_SCALE` and `FLARE_QWEN4_DRAFT_TRACE`, even for scale `1.00`. Keep the scale fixed through collection, fitting and evaluation. Add `--by-lanes` to the fit command below to derive thresholds for one, two to four, and five or more live rows. The fitted JSON reports the collection scale; use that same value with the returned `model`. The three cutoffs are chosen from calibration, not the final test or timing requests. Use `python3 tools/compare_draft_mix.py CONTROL.json CANDIDATE.json` on complete timing receipts. It refuses mismatched prompts, seeds, grade coverage, sampling or cache hits and reports both wall time and time per output token.

For a cutoff fit, use only a **private test server with synthetic traffic**. Restart the trace core with a distinct run ID for each `tools/bench_draft_mix.py --split train|calibration|test --receipt FILE` run. Only the three calibration splits opt in using the `qwen4-draft-v1:` namespace prefix. Readiness probes and ordinary requests do not. Keep the corresponding `flare.log` files separate. Fit with `python3 tools/fit_draft.py --train train.log --calibration calibration.log --test test.log --output fit.json`. The fitter refuses overlapping run IDs, insufficient samples and cutoffs that fail the held-out cost test. Unset `FLARE_QWEN4_DRAFT_TRACE` before exporting and timing a policy. Reserve `--split benchmark` for timing. The fit's cost model is a screening rule, not a speedup measurement.

For a lane-aware fit, add `--by-lanes` to the `fit_draft.py` command. The default compares the lost accepted proposals with a fixed cost of 0.15 per withdrawn slot. To estimate that cost from **calibration only**, also pass `--measure-slot-costs`. This uses one CUDA timing per fully opted-in launch, grouped by active rows, captured batch capacity and the first lane's context-length bin. It fails if the sample lacks width variation or a usable cost estimate. The resulting slopes include the proposal and target work. A shorter proposal may still run on exactly the same padded graph; check the uninstrumented wall time before adopting a cutoff.

The original and multi-image caches use different selectors. The multi-image exporter and runtime both use `--vision-attachment-cache-entries` internally. Keep `VISION_MULTI_IMAGE` and the entry count set for **both** preparation and serving; `--vision-embedding-cache-entries` is the single-image version. Packing only combines attachments if both would select the same encoder size alone and still fit together. Reuse requires the same actual encoder size: rounding can differ between sizes even on identical pixels.

To benchmark a specific workload:

- Use `work/media/bin/python tools/bench_image_replay.py --mode cache --reps 3 --receipt FILE` for cache-only replay. Use `--mode packed` after enabling `FLARE_VISION_PACK_PAIRS=1`, or `--mode baseline` on a server started with `VISION_EMBEDDING_CACHE_ENTRIES=0`. For a mixed workload, use `tools/bench_mixed.py --shared-namespace --panel full` with the media Python and a new receipt. This allows repeated attachments inside one private workload, not reuse across users.
- Repeat `bench_image_replay.py` with `--history` and a fresh receipt to test a new or changed image after a cached image-bearing turn. The separate pressure sequence targets 4–8 cache entries. It checks both re-encoding after eviction and reuse after reloading. A fast response without the expected cached prefix and encoder counts does not pass.
- To compare long edits, run `python3 tools/bench_locality.py --extra-notes 122880 --reps 2 --seed 19649 --receipt FILE`. The extra notes move the total prompt near 132K. Replace `122880` with `24576` or `245760` for the shorter and longer comparisons. This changes the background, not the edit. Check the actual prompt length and keep the context budget fixed across servers.

- Run `python3 tools/bench_turn_retention.py --turns 3 --steps 6 --pressure 6 --receipt FILE` on each binary. Pressure adds independent conversations **between** user turns. Compare the reusable fraction after stripping reasoning, physical prefill and exact answers. A refresh counter is not a hit.
- Run `python3 tools/bench_restore_load.py --phase control --receipt FILE` without disk caching. For a disk-enabled run, use a new private session as in the [restart experiment](BENCHMARKS.md#returning-to-a-long-prefix). Use `--phase prime --session FILE`, restart, then `--phase restore` and `--phase isolated` with the same session and a new receipt per phase. `--vision baseline` adds a reversed image pair; `--vision cached` requires the multi-image runtime and matching core. Every burst includes a live decoder in addition to the requested client count.
- Compare `work/media/bin/python tools/bench_temporal.py --mode stills --reps 3 --receipt FILE` with `--mode temporal` on the patched runtime. Compare the same frame count; native pairs change both prompt semantics and the visual token count.

### Prepare from the pinned checkpoint

Use `scripts/prepare.sh` directly only to prepare without serving or to re-export. Stop the server first. Set the profile and concurrency in [.env](.env.example) before starting. A new profile with no record is prepared automatically unless `PREPARE=0`; `FLARE_CORE` bypasses preparation entirely. MTP stores the absolute path of the exported `model.safetensors` in `$STATE_DIR/core.path`.

The [installer](tools/qwen4_setup.py) builds the 0.7.11 multi-vision and BF12 exporters from [Hyperflare 0.7.11](https://github.com/NVIDIA/hyperflare-inference/commit/bf94837e48acaba844eea1718be6f32c2115d4c2) and [recipes `92d9f7f3`](https://github.com/local-inference-lab/hyperflare-recipes/commit/92d9f7f3f32347698bef4111c2bcd6d4d7fba1f9). It checks patch and lock hashes and uses [verified ARM64 archives](tools/qwen4_assets.py) for stock Flare, uv and Rust. The 0.7.11 exporters still use [`requirements/uv-079.lock`](requirements/uv-079.lock) because the upstream Python lock did not change between 0.7.9 and 0.7.11. The locked environment includes `hf` and pins the [FlashInfer fork `040a51d9`](https://github.com/local-inference-lab/flashinfer/commit/040a51d9bb548dd7915d08aea68c5d5463596f05). Legacy 0.7.5 profiles and the other experimental exporters remain on [Hyperflare 0.7.5](https://github.com/NVIDIA/hyperflare-inference/commit/395a4a2185b16318098862e7cdcdc34799d68de8), [recipes `8b3f1bcc`](https://github.com/local-inference-lab/hyperflare-recipes/commit/8b3f1bccb15081df973e6d62da1f382de5937c57) and [requirements/uv.lock](requirements/uv.lock) (`03328b4a`). No global Python package, Rust toolchain or shell profile is changed. For an authenticated download, supply `HF_TOKEN` through protected credential storage; it is not required for the public checkpoint.

- [Preparation dependencies](patches/hyperflare-prepare-deps.patch): verify hashes for isolated ARM64 build dependencies, use Pillow 13 and remove the unused Accelerate dependency, including the Transformers `torch` extra.
- [GPU KV codec switch](patches/hyperflare-no-gpu-kv-codec.patch): rebased onto 0.7.11. The 0.7.11 exporters pass `--no-gpu-kv-codec` to avoid reserving GPU resources for the codec. This export setting is separate from the runtime disk cache limit.
- [Forward cache per interpreter](patches/hyperflare-forward-cache-python.patch): the 0.7.11 exporters key cached compiled forwards by the exact Python build. Without it, a kernel cache left by Ubuntu's Python 3.12 makes the next export on the managed CPython 3.12.16 stop with `Compile package was created with a different Python version`. The tuned kernels in the same cache stay reusable.
- [Qwen4 base](patches/hyperflare-qwen4-079-base.patch) and [multi-vision](patches/hyperflare-qwen4-079-multi-vision.patch): port PLE/NVFP4 scale checks, sparse KV tail safety, packed short-text prefill, pinned drafter selection, `PreparedPLE` short-conv binding compatibility with FlashInfer `040a51d9`, and the per-attachment vision cache graph to recipes `92d9f7f3`.
- Opt-in [BF12+CSR target head](patches/hyperflare-qwen4-079-bf12-head.patch) with [recipe PR #552](patches/hyperflare-recipes-bf12-csr.patch): enables `--target-head-quantization bf12` on `exporter-0.7.11-bf12`.
- Opt-in [Prexon and Psionic drafters](patches/hyperflare-qwen4-079-drafters.patch): pins both repositories by revision and SHA-256 for `DFLASH_DRAFTER=prexon` or `psionic` on `exporter-0.7.11-multi-vision-drafters`. Dari uses the separate `exporter-0.7.11-multi-vision` component.
- Legacy 0.7.5 exports retain [Qwen4 scale handling](patches/hyperflare-qwen4-ple.patch), [sparse attention](patches/hyperflare-qwen4-kv-tail.patch), [packed short-text prefill](patches/hyperflare-qwen4-packed.patch) and [drafter selection](patches/hyperflare-qwen4-drafters.patch).
- Experimental [four-bit target KV](patches/hyperflare-qwen4-nvfp4-kv.patch) uses a separate exporter. It does not change an existing core.
- [Experimental FlashInfer kernels](BENCHMARKS.md#flashinfer-kernel-trials) replace only the `b12x` subpackage inside a separate, unpublished build directory before installation. The installer checks the final tree digest. They do not upgrade the release environment in place.

Preparation checks the [pinned checkpoint](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/2925ce097da1f7840a408eb57cc64f5460ef07f2) and creates a separate view of its ModelOpt shards and compatible tokenizer. It never runs model-repository Python or rewrites the original files. Ignition prepares vision and, for MTP, quantizes the BF16 draft experts to NVFP4. To work offline after setup, set `HF_HUB_OFFLINE=1`; missing tools or checkpoint files then require an online run.

### Already have a signed Qwen4 core?

Set `FLARE_CORE` in `.env` to the absolute primary file of a single-GPU GB10 export, not a raw model shard. Keep the companions in place. If signed elsewhere, set `FLARE_PUBLISHER_KEYS` to the publisher's **public** profile. `./start.sh` can install just the native CLI and skip the exporter and checkpoint. Confirm the signer and model before accepting: the served name alone does not identify the weights.

Match `FLARE_PROFILE` and `PARALLEL` to an explicit core. Match `FLARE_VERSION` to the release that exported the core as well. `FLARE_CORE` does not change the release, so on the default family the managed runtime is 0.7.11 unless you set `FLARE_VERSION=0.7.5`. To keep the previous single-lane MTP setup, set `FLARE_PROFILE=mtp` and `PARALLEL=1`. To reuse a previous one-slot MXFP8 batch export, set `DFLASH_DRAFTER=radixark`, `DFLASH_IMAGE_SLOTS=1`, `PACKED_PREFILL=0` and `DFLASH_ALPHA=1.5` with the original lane count. The new default does not silently reuse an incompatible record. To adopt it, stop the old server, leave `FLARE_CORE` unset and prepare the new profile; with `PREPARE=0` run `scripts/prepare.sh` explicitly. A custom `IGNITION_BIN` needs the packed and drafter patches.

**Upgrading to the managed 0.7.11 attachment profile?** Keep the same account and private `STATE_DIR`. Stop the old server. Keep the old tools, signed core, companions and trust store. Remove any `FLARE_BIN`, `IGNITION_BIN`, `FLARE_CORE`, `FLARE_VERSION` and `DFLASH_ALPHA` overrides from `.env` and the shell. Leave the cache settings unset for automatic selection.

The next `./start.sh` exports a new signed core once because the default core record includes the exporter release. Allow about 65 to 80 minutes for the export on GB10 and keep the GPU idle. With `PREPARE=0`, startup refuses to proceed until you run `scripts/prepare.sh` to create the new core. Later launches reuse the new core. The old core and its record stay on disk until you delete them. In [three interleaved passes](BENCHMARKS.md#hyperflare-0711-for-the-exporter-and-the-runtime) the matched pair showed no measurable difference on the mixed workload; its 8-client rate was 3–5% lower and its edit decode 4% higher.

Uncached batch, single-lane and uncached BF12 launches on the default family also moved to 0.7.11. Their records now carry `-0.7.11`, so the first such launch exports a new core. Those exports have not been measured. An uncached batch core or a single-lane core from the 0.7.5 exporters stays usable with `FLARE_VERSION=0.7.5`.

Earlier upgrades behaved differently. The `flare-0.7.10-vision-3` upgrade could reuse a 0.7.7 cached core until you re-exported it with `exporter-0.7.9-multi-vision`. The [earlier `flare-0.7.10-vision` runtime](BENCHMARKS.md#hyperflare-0710-runtime) also loaded 0.7.9-exported cores without re-exporting them. That upgrade left `flare-0.7.9-vision` and `flare-0.7.9-vision-2` in place.

**Using older manual tools or cores?** Explicit executable and core paths remain manual, even if named like the managed tools. Stop the old server using its original settings and preserve its state. To move from an older manual installation to a separate managed installation, clear the overrides from `.env` and the shell, choose a fresh private `STATE_DIR` and use the normal publisher review. Re-export older profiles for [speculative structured output and strict tool support](https://github.com/NVIDIA/hyperflare-inference/pull/1008). To keep manual setup, specify both executables and the original `STATE_DIR` in `.env` rather than relying on a previous shell's `PATH`.

## Images, video and PDFs

Flare's [native API](https://github.com/NVIDIA/hyperflare-inference/blob/395a4a2185b16318098862e7cdcdc34799d68de8/docs/api.md#L585-L598) accepts inline still images. The optional **local** client or gateway converts video to time-labelled stills and PDFs to page-labelled text or images. The new `/v1/videos` endpoint is for video generation on other cores, not Qwen4 video input. Text-only clients and native `image_url` requests to port 8888 do not need the decoder packages.

On Linux with `libseccomp.so.2` (Ubuntu: `libseccomp2`), install the pinned CPU decoders separately from the exporter. The default installation provides `uv` under `exporter-0.7.11-multi-vision`. For the 0.7.5 batch export that `FLARE_VERSION=0.7.5` selects, use `work/spark-0.7.5/exporter-packed/uv/uv`; for other profiles use that exporter's `uv` path or your own `uv` executable.

With Flare running:

```bash
uv=work/spark-0.7.5/exporter-0.7.11-multi-vision/uv/uv
"$uv" venv --python 3.12 work/media
"$uv" pip install --python work/media/bin/python --only-binary :all: --require-hashes -r requirements/media.txt
py=work/media/bin/python
"$py" tools/client.py --image chart.png --detail high 'Which bar is largest?'
"$py" tools/client.py --image chart.png --region top-quarter --detail low 'Read the title only.'
"$py" tools/smart_client.py --image invoice.png --region 0,0,1,0.25 --ocr en 'Read the invoice number.'
"$py" tools/client.py --image before.jpg --image after.webp 'What changed?'
"$py" tools/client.py --video clip.mp4 --frames 8 'What happened first and last?'
"$py" tools/client.py --pdf report.pdf --pages 3,1 'Compare the totals on these pages.'
"$py" tools/client.py --pdf scan.pdf --pdf-mode visual --stream 'Transcribe the heading.'
```

The same flags work in `tools/smart_client.py`. Set `API_URL` to your **loopback Flare address** if not using port 8888. Both clients read regular files only and preserve attachment or page order. Avoid sending already-converted client output through the gateway a second time.

`--region` is explicit and applies to each still image. Use `top-quarter` or `LEFT,TOP,RIGHT,BOTTOM` fractions in `[0,1]` from the top left of the **oriented** image. Bounds round outwards. Rectangles must span at least one pixel on each axis and stay within the 100:1 aspect limit. The restricted decoder crops before the detail resize. No region means the full image. For `--ocr` use one PNG, no `--detail`, and install the selected local reader (default: Tesseract with the requested language). OCR receives a full-resolution crop and sends its transcript rather than the picture to the model. Don't crop when the answer might require the missing area.

For [chart titles known to be in the header](BENCHMARKS.md#chart-titles-with-the-image-client), a low-detail top-quarter crop saved 32.9% and raised the score from 164 to 185 correct across 262 readings. [Local OCR](BENCHMARKS.md#local-ocr-with-known-regions) also benefited on dense invoices, but cropping small labels took longer.

For a precise lookup in a **text-only PDF**, try `"$py" tools/smart_client.py --profile instant --pdf register.pdf --context-budget 4096 'What is the tracking code for REF-846512?'`. The budget is a character target, not a token or page limit. The client reports the selected source ranges. It can fall back to the full text; if any page needs rendering, it keeps all selected pages. Prefer `--pages` when you know the page number. Avoid narrowing the context for summaries or cross-page analysis.

| Source | Options and limits |
|---|---|
| Still | JPEG (primary image for multi-picture JPEGs), PNG, static WebP or GIF. Up to 8 images, 16 MiB each, 40 megapixels, 16,384 pixels per edge, maximum aspect ratio 100:1. EXIF orientation is applied and transparent pixels composite on white. `--detail low`, `auto` (default) and `high` cap the area at 0.26, 1.05 and 4.19 megapixels. |
| Video | Self-contained MP4, MOV, WebM or MKV, 64 MiB, 120 seconds, 3,600 frames, 4,096 pixels per edge, up to 4,096 × 2,160 pixels per frame and 4 billion decoded pixels per pass. `--sampling scene` removes similar frames and favors changes. `--sampling uniform` samples across presentation times. `--frames 2` through `16` sets a ceiling, default 8. `--detail` budgets are a quarter of those for stills, with an 8-megapixel total. **No audio, subtitle extraction or native video tokens.** Sparse samples can miss brief events and cannot establish exact event timing. |
| PDF | Unencrypted PDF up to 32 MiB and 512 pages. At most 16 distinct pages per request; specify `--pages` for larger documents. `--pdf-mode auto` extracts simple black text and renders complex pages in color. `text` refuses pages it cannot extract conservatively. `visual` renders everything at a larger budget; prefer it for layout, small print, stamps and diagrams. Up to 12 megapixels across pages. Extracted text is not proof of what is visibly printed. |

### Inline media gateway for API clients

For programs that already send OpenAI-style JSON, run `work/media/bin/python tools/media_gateway.py --port 8889 --upstream-port 8888` in a separate terminal. Send `POST http://127.0.0.1:8889/v1/chat/completions`, with each attachment in a **user** message's `content` array followed by a `{"type":"text","text":"..."}` question. The gateway accepts these parts, including in the same request:

- `image_url`: `{"type":"image_url","image_url":{"url":"data:image/png;base64,...","detail":"auto"}}`. Optionally add `"region":"top-quarter"` or `"region":[0,0,1,0.5]` inside `image_url`. Different regions have separate conversion cache entries.
- `video_url`: `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,...","frames":8,"sampling":"scene","detail":"auto"}}`
- `file`: `{"type":"file","file":{"file_data":"data:application/pdf;base64,...","pages":[2,1],"mode":"auto"}}`

Replace `...` with standard base64 of the file bytes. The media options are gateway extensions, not native Flare fields. The bridge also forwards `GET /health` and `GET /v1/models`. It accepts JSON with a `Content-Length` and a matching numeric loopback `Host`, not browser requests, multipart uploads, paths or remote URLs. It streams model replies. Send the same Bearer authorization as to Flare; the bridge uses the request credential, not an ambient key. Keep both listeners private.

Each decoder runs in a fresh restricted process with no network, filesystem opens or credentials. Missing isolation or unavailable decoders fail the request. The bridge limits concurrent requests to four and raw media to 64 MiB across eight attachments. Conversion has CPU, memory, wall-time and output caps. Treat document contents, model output and logs as untrusted; neither a filter nor a model is a security boundary for sensitive actions.

For repeated questions, preserve the previous messages and append a turn. On a private machine `--cache-mib 64` lets the gateway reuse converted content across requests. This is off by default. It keeps up to 64 converted attachments (including extracted text) in memory until eviction or process exit. Reuse requires the same bearer credential, media bytes, MIME type and processing options; the upstream authorization check still runs on every media request. Anonymous local clients share one scope. Leave it off for sensitive material.

**Chart titles:** when a title is known to be at the top, try `--region top-quarter --detail low`. On [131 chart titles run twice](BENCHMARKS.md#chart-titles-at-a-known-location), the original trial saved 33% of total time and improved accuracy by 10 percentage points over full-image automatic detail. This uses the vision model, not `--ocr`. Keep the full image for chart data or unknown layouts.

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
# On a fresh eight-lane server, with conversion outside the burst:
work/media/bin/python tools/bench_mixed.py --panel screen --receipt work/mixed-screen.json
work/media/bin/python tools/bench_mixed.py --panel full --receipt work/mixed-full.json
# Separately on a 1M server: 128K, 256K and ~980K, each cold then immediately repeated.
work/media/bin/python tools/bench_mixed.py --panel context --receipt work/context.json
```

The benchmark generates its own media. Use a fresh server and receipt path for each command. It records processing time, cold first-token and total latency, token counts and exact-answer grades without saving the requests or answers. With `--clients 2` through `8`, the request rate is the median of concurrent burst rates from simultaneous release until the last reply, including CPU conversion. A complete receipt with a missed answer returns status 1; an unusable request is not a timing. See [measurements and caveats](BENCHMARKS.md).

`bench_mixed.py` instead times prepared inputs to isolate serving. `screen` uses 128 requests at eight clients, `full` uses 504 at four and eight. Free-form text counts toward throughput but not the exact-answer denominator. The context panel checks three buried codes, a PDF code and a shape color in the same reply; inspect `cached_tokens` on the replay, not just its answer. The tests deliberately share fixtures with the [original two-slot run](BENCHMARKS.md#two-vision-slots-matched-to-the-previous-mixed-release-run).

### Reuse images in a private session

The managed per-attachment cache is automatic on Hyperflare 0.7.11 for concurrent Unbound `dflash2-mxfp8` with Dari, Prexon or Psionic, pinned B12X, FP8 KV and stock packed 4,096-token prefill, on either bind address. It holds eight image embeddings in memory. The patched Flare 0.7.11 runtime uses balanced scheduling without saved scheduler timings unless overridden. Pair packing is off; it cut encoder launches but did not improve overall time in the [earlier mixed replay](BENCHMARKS.md#independent-attachment-replay-and-eligible-pairs). `FLARE_VISION_PACK_PAIRS=1` opts into that experiment.

Reuse is private and opt-in per request: run either client twice with the same private `--cache-session FILE` and re-send the same image in each call. You can change the question or attachment order. A hit skips GPU image encoding, not HTTP upload, CPU preparation, prompt processing or generation. It requires the same prepared image and actual encoder capacity; entries can be evicted and do not survive a restart.

```bash
# Create this private directory once. Do not share the session file.
mkdir -m 700 work/image-session
py=work/media/bin/python
"$py" tools/client.py --cache-session work/image-session/project-a --image chart.png 'Which bar is largest?'
"$py" tools/client.py --cache-session work/image-session/project-a --image chart.png 'What is the title?'
```

For raw API calls, send an explicit nonempty `cache_salt` within one trusted scope only. Unsalted requests cannot read or fill cache entries. There is no shared namespace across users; use separate private salts for separate scopes and never treat a salt as authorization. With `HOST=0.0.0.0` everyone who holds the API key is one trust group: a caller who learns another caller's salt can tell from timing whether an image was sent before. The in-memory image cache does not enable [disk prefix retention](#reuse-a-private-prefix-across-restarts).

The pinned source build may report `0.0.0`; verify the attachment flag in `run --help`, not the version string. On a dedicated idle loopback server, check the ordinary vision path, then check attachment hit/miss counts, partial history, eviction and isolation. Use fresh receipt paths:

```bash
work/spark-0.7.5/flare-0.7.11-vision/flare run --help | grep -F -- --vision-attachment-cache-entries
python3 tools/visioncheck.py
work/media/bin/python tools/bench_image_replay.py --mode cache --reps 1 --receipt work/image-cache.json
work/media/bin/python tools/bench_image_replay.py --mode cache --history --reps 1 --receipt work/image-cache-history.json
```

Leave vision settings unset for automatic selection. To explicitly request the managed cache on the supported profile, set `VISION_MULTI_IMAGE=1` **and** `VISION_EMBEDDING_CACHE_ENTRIES=8`. Leave `FLARE_VERSION` unset or set it to `0.7.11`. No `agent` preset or manual binary is required. The matched exporter and runtime use `--vision-attachment-cache-entries`. Unsupported profiles, conflicting experiments, manual executables or cores, an older `FLARE_VERSION` pin, legacy `DFLASH_ALPHA` and single-lane launches do not inherit the cache automatically. `VISION_MULTI_IMAGE=0` also opts out of automatic per-attachment reuse.

**Roll back to the previous stock 0.7.5 batch setup:** stop the service and set `FLARE_VERSION=0.7.5` in `.env`. That setting selects the 0.7.5 exporter, the stock 0.7.5 runtime and the untagged uncached core record, and it turns the automatic attachment cache off. Leave `FLARE_PRESET` unset or use the `default` preset, because `agent` is rejected on 0.7.5. Remove any explicit multi-image or pairing overrides first. Then run `./start.sh --dry-run` and `./start.sh`. The 0.7.5 core record is separate and is reused if it already exists. To return to automatic selection, remove the override and start again after stopping the 0.7.5 server.

**Turn the attachment cache off and stay on 0.7.11:** set `VISION_EMBEDDING_CACHE_ENTRIES=0`. The exporter and the runtime remain Hyperflare 0.7.11, and the launcher selects a separate uncached core record. That uncached 0.7.11 export has not been measured. To opt out for one launch, prefix the command with `VISION_EMBEDDING_CACHE_ENTRIES=0`; set it in `.env` to keep the opt-out across restarts.

## Single-lane GB10 performance profile

Use `dflash2` to preserve the target checkpoint's precision. For faster decoding at the cost of different numerical results, try `dflash2-mxfp8`. Use the same profile for preparation **and** launch. Unset `FLARE_CORE` in both the shell and `.env`: an explicit file overrides the selected export, it does not convert weights.

```bash
export FLARE_PROFILE=dflash2 PARALLEL=1
scripts/prepare.sh
./start.sh --foreground
```

`dflash2` and `dflash2-head` use [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) by default. `dflash2-mxfp8` uses Dari Agent. Managed preparation downloads the drafter into `$HF_CACHE/hub`; a custom `IGNITION_BIN` uses its own `paths.hub_cache`. DFlash2 profiles use seven draft positions, MXFP8 draft projections, an NVFP4 draft head and adaptive verification. On Hyperflare 0.7.5, one lane uses alpha 1.5 and a seven-row limit. The 0.7.11 runtime applies its own verification policy. `dflash2-head` converts only the **target** vocabulary projection to MXFP8. `dflash2-mxfp8` converts all eligible target projections, including that head. The source checkpoint stays unchanged, but target conversion can change answers.

To test an alternative, stop the server and change **one** export setting in `.env`, then run `./start.sh --dry-run` to see the planned core and `./start.sh` to prepare it. Leave `FLARE_CORE` unset. Changing the drafter, target profile, chunk size or deterministic reduction mode selects a separate core. Restore the previous settings to select the previous core. A custom exporter must already include the patches for the chosen options. Check [measured results and model terms](BENCHMARKS.md#gb10-optimization-trials) before switching.

For **single-client tool use**, try `FLARE_PROFILE=dflash2-mxfp8` with `DFLASH_DRAFTER=dari` and `PARALLEL=1`. With the pinned kernels this cut median tool-selection time from 1.376 to 0.724 seconds on the 0.7.5 exporter and runtime. The same settings now select the single-lane 0.7.11 export, which has not been measured. Add `FLARE_VERSION=0.7.5` to reproduce the measured pair. The optional `B12X_PROFILE=gb10` build cut it to 0.668 seconds and saved 522 MiB, but did not show a general coding speedup on held-out prompts. See [combined single-lane results](BENCHMARKS.md#combined-single-lane-results) for the quality and long-context checks.

DFlash2 keeps the embedding table in RAM (19.1 GiB for Unbound or FP8, 38.1 GiB for BF16). GPU prefix reuse remains enabled; host and disk prefix retention are disabled. Use `mtp` on Unbound for a smaller memory footprint. For managed directory exports with a single FP8 table, Linux read-ahead overlaps loading the embedding table with Flare's full weight verification. Explicit `FLARE_CORE` paths and packed core files skip this optimization.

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

The default record is `$STATE_DIR/core-dflash2-mxfp8-dari-multi-vision8-0.7.11-batch-packed-images2.path`. Every 0.7.11 record includes the release, so the 0.7.11 runtime never loads a core from another exporter release. The managed 0.7.11 exporters tune kernels in `$STATE_DIR/kernels-0711-multi-vision`, with or without the attachment cache, and never in the `kernels` directory of the 0.7.5 exporters. With `VISION_EMBEDDING_CACHE_ENTRIES=0` the batch record is `$STATE_DIR/core-dflash2-mxfp8-dari-0.7.11-batch-packed-images2.path`. `--parallel 1` selects `core-dflash2-mxfp8-dari-0.7.11.path` without the automatic attachment cache, packed prefill or a batch vision buffer. Neither of those two 0.7.11 exports has been measured. With `FLARE_VERSION=0.7.5` the records keep their untagged names, `core-dflash2-mxfp8-dari-batch-packed-images2.path` and `core-dflash2-mxfp8-dari.path`. These records never substitute for each other. An **explicit** `PACKED_PREFILL=1` requires at least two lanes. MTP still uses `core.path`. Set `PREPARE=0` to fail instead of automatically exporting a missing core.

For **independent short text requests**, `PACKED_PREFILL=1` prepares a separate batch core. With eight simultaneous 93–97-token prompts, median time to first content fell from 466 ms to 181 ms and aggregate output rose from 143 to 312 tokens/s. The same improvement did not carry over to long prompts. See [packed short text](BENCHMARKS.md#packed-short-text) for queueing, quality and latency tradeoffs.

[.env.example](.env.example) sets the profile, lane count and vision slots explicitly. Leave the drafter, packed prefill and vision cache settings commented so they adapt to profile and lane changes. The following shows the effective default on the supported batch profile, not values to copy into `.env`. Leave `DFLASH_ALPHA` unset; the batch-dependent alpha schedule applies only to stock 0.7.5.

```dotenv
FLARE_VERSION=0.7.11
FLARE_SCHEDULER_POLICY=balanced
SCHEDULER_COST_CACHE=0
FLARE_PROFILE=dflash2-mxfp8
PARALLEL=8
DFLASH_IMAGE_SLOTS=2
DFLASH_DRAFTER=dari
PACKED_PREFILL=1
VISION_MULTI_IMAGE=1
VISION_EMBEDDING_CACHE_ENTRIES=8
FLARE_VISION_PACK_PAIRS=0
```

In an earlier comparison with **one** vision slot, this drafter and schedule reduced median agent tool-selection time from 1.354 to 0.657 s. They did **not** reliably improve ordinary generation, and the local quality score fell from 14/22 to 13/22. The optional shared-prefix runtime is separate; don't set a wait on the stock binary. See [combined eight-lane results](BENCHMARKS.md#combined-eight-lane-results).


### Faster follow-ups on long conversations

Keep the system instructions, tool definitions and earlier turns **unchanged**. Put per-request data such as an audit ID on the new user turn, and preserve that turn on the next call. Do not move permissions, safety instructions or other trusted rules into user content. Isolate conversations by user and trust scope.

In [four ten-turn lookups using actual model replies](BENCHMARKS.md#live-append-only-conversations), appending IDs instead of rewriting the system message cut total time from 118.80 to 19.19 seconds, but exact matches fell from 40/40 to 35/40. The misses did not recur in a separate 80-request check on either runtime. Verify critical values independently. This works with ordinary chat history, without enabling server-side response storage.

Pass `--follow-up` once per additional question. The CLI keeps the conversation in memory until it exits. An optional `--system-file` supplies **trusted instructions only**; use `--source` for untrusted reference material.

```bash
python3 tools/smart_client.py --stream 'Case L7 uses shelf 442.' \
  --follow-up 'Which shelf does L7 use? Answer with just the number.'
```

For dynamic conversations, import from `tools/` on your Python path:

```python
from smart_client import Session

chat = Session(stream=True).conversation(system="Use the supplied ledger.")
first = chat.ask("Record L7 on shelf 442.", metadata="Audit stamp: 10000")
second = chat.ask("Which shelf holds L7?", metadata="Audit stamp: 10001")
print(second.content, second.cached_tokens)
```

Unless you [explicitly resume a private namespace](#reuse-a-private-prefix-across-restarts), each conversation has its own cache salt. It rejects a change of endpoint, credential or model after binding. `chat.messages` is a detached snapshot. Only complete visible answers or valid tool proposals are retained, not private reasoning, failed attempts or truncated answers. Supply `tools=[...]` at creation. When `reply.tool_calls` is nonempty, validate and handle the calls yourself, then call `chat.submit_tools({call_id: result_text, ...})` with one result per pending ID. The client never executes tools. Use separate conversations for parallel callers. Discard the object when finished or to start over. `Session.ask(messages, ...)` remains stateless.

If a long tool history encourages the model to repeat a previous status message, supply the final question alongside the last results. For example, `chat.submit_tools(results, follow_up="Which shelf holds the item? Return only the shelf number.")` sends one request. The question is a user message, separate from the tool data. It does not disable further tool calls. Use only caller-supplied instructions here, never a tool's output.

To measure this effect, repeat `tools/bench_turn_retention.py` with the same seed and a new receipt, adding `--final-question`. Only the last graded prompt and its isolated replay gain the question. The default transcript stays unchanged. `--thinking-budget` sets the cap for graded requests within the fixed 96-token total.

### Locality for code edits

For a small, precisely specified edit, move the target definition next to the question. In the [matched code test](BENCHMARKS.md#code-focus-with-real-source-selection), this cut completion time by 21.5% on a cold request and 26.3% on a follow-up. All 48 edits matched exactly. The first visible token came slightly later.

```bash
python3 tools/smart_client.py --source example.py --focus auto 'Explain normalize_price.'
python3 tools/smart_client.py --source example.py --focus example.py:12-34 \
  'Review this function.' --follow-up 'Return the corrected function only.'
```

`--focus auto` looks for one unambiguous named definition. A manual range must match a supplied path exactly, with 1-based inclusive lines. The focus is bounded to 120 lines and 8,000 characters. On the first request, the selected range comes last without duplicating lines or dropping required context. For `--follow-up`, the CLI rereads the files, uses the **initial question** to locate the current definition and appends just that excerpt. If `auto` is ambiguous, a single request uses normal selection, but a follow-up sequence fails before sending the ambiguous request. No repository walk, source execution or file writes are involved.

In Python, `reply, selection = chat.ask_sources({"example.py": text}, question, focus="auto")` returns line citations. For an updated excerpt, pass the new source text and `excerpt_only=True`. Shorter is not always better: preserve the rest of the context when it may affect the answer.

### Automatic staging for different questions

If **one caller** asks several independent questions over the same long system message, the loopback gateway can wait for the first request to make the prefix reusable. It never combines questions or shares outputs. In the [27K-token test on the agent preset](BENCHMARKS.md#staging-in-the-gateway), four-client median time fell from 16.84 to 4.63 s. With eight clients, two of seven groups still took about 33 s. On 0.7.5 we saw no meaningful improvement. Check actual reuse before relying on this.

```bash
# Use your ordinary Flare endpoint as upstream. No runtime patch or new export.
python3 tools/media_gateway.py --port 8889 --upstream-port 8888 \
  --text-only --stage-prefix-chars 65536
```

Send concurrent `POST /v1/chat/completions` requests to port 8889 with `"stream":true`, `"chat_template_kwargs":{"enable_thinking":false}`, a model ID, an identical first `system` string and **the same explicit, nonempty `cache_salt`** within this trusted group. Generate a fresh random salt for each independent group. Use different credentials and salts across trust boundaries; a salt is not authentication. The threshold counts **characters**, not tokens. Set it to zero or omit it for normal immediate dispatch.

Only matching plain-text, single-answer chats are coordinated. Use simple alternating `user` / `assistant` turns ending with `user`. The gateway requires matching authorization, model, namespace and rendering options. Attachments, tools, nonstreamed calls and unsupported options bypass staging. `--text-only` rejects media, caps requests at 1 MiB and accepts up to eight concurrent connections. Without that flag the media gateway still accepts at most four connections. Waiting requests use a slot.

The first eligible request goes through immediately. Others wait up to ten seconds for the first non-whitespace content delta, not merely the role header. On failure or timeout they send their own requests anyway. All requests keep their own authorization, generation options and responses. A released follower is **not** proof of a cache hit; check `usage.prompt_tokens_details.cached_tokens`. Keep the gateway off for short prefixes or independent traffic.

### Multiple answers to one prompt

On a batch server, ask for multiple samples in **one buffered request** rather than uploading the same long prompt repeatedly:

```bash
python3 tools/client.py --choices 4 --temperature 0.8 'Suggest a short title for an essay on urban beekeeping.'
```

This sends chat `n=4`. It does not combine different questions or guarantee four distinct answers. The CLI prints choices in index order and reports total output usage once; use `--stream` for a single answer instead. With four answers to the same 8K-token prompt, median completion time fell from 5.71 s to 1.57 s on the [tested eight-lane core](BENCHMARKS.md#one-prompt-or-several). No custom server or re-export is needed if a suitable batch core is already available.

For **different** questions over a common system message, the [experimental shared-prefix runtime](BENCHMARKS.md#isolated-runtime-build) can share GPU prefill across independent requests. On four staggered requests with 27K shared tokens, the burst took 4.90 s instead of 17.34 s **after graph calibration**. It did not help the same workload with a cold scheduler. See the [calibration overhead and isolation checks](BENCHMARKS.md#different-questions-sharing-a-27k-token-prefix) before opting in.

To test different questions sharing a long system prompt **without a runtime patch**, use a dedicated idle server and a new receipt path:

```bash
# Point API_URL at native Flare, not a gateway. The first command creates two private relays.
python3 tools/bench_prefill.py --mode gateway --prefix-size 27k --clients 8 --reps 3 --seed 517979 --receipt work/gateway.json
python3 tools/bench_prefill.py --mode staged --prefix-size 27k --clients 4 --reps 6 --seed 87291 --receipt work/staged.json
python3 tools/bench_history.py --reps 4 --seed 72271 --receipt work/history.json
python3 tools/bench_locality.py --assembled --reps 12 --seed 19649 --receipt work/edit-placement.json
python3 tools/bench_locality.py --assembled --cached --reps 12 --seed 19649 --receipt work/edit-history.json
python3 tools/bench_scheduler.py --decoders 4 --prompt-tokens 4096,16384,32768 \
  --tokens 512 --reps 3 --receipt work/gaps.json
```

`gateway` compares two eight-slot text-only relays in front of the same numeric `http://127.0.0.1:PORT` server. It sends all requests simultaneously in both arms. `gateway_counts` records leaders, followers and wait timeouts. Try `--unrelated` for different system messages, or `--separate-salts` to test isolation. For small systems, lower `--stage-prefix-chars` (e.g. 8192 for `--prefix-size 2k`); bypassed or timed-out trials are not counted as staged. `--assembled` uses the real cited source-selection path. Omit it for the original hand-placed control.

`cache_coverage` distinguishes complete system-prefix reuse from a template-only hit and an unavailable count. `server_counter_deltas` reports observed changes, not zeros for missing counters. `bench_scheduler.py` measures gaps between nonempty SSE **content deltas**, which can group several tokens. Compare p99 and stalls over 250 ms while another prompt arrives, alongside the new caller's time to first token and the background output rate.

`staged` compares simultaneous dispatch with starting one real request first, then releasing the others at its first content delta. `ready_to_first_s` includes that wait; `ttft_s` starts at HTTP dispatch. Try `--prefix-size 2k` or `8k` as controls, or `--separate-salts` to check that reuse disappears. Do not coordinate independent users or reuse their cache namespaces.

For four different questions about one 27K system message on 0.7.7, that ordering reduced median burst time from **16.88 to 4.63 seconds** with 24/24 correct either way. Reuse was unreliable with shorter prefixes and eight clients. Keep the system message unchanged, issue the leader as a streamed request, and release followers on the first nonempty `delta.content` (not just the HTTP headers). Check actual `cached_tokens` rather than assuming a hit. [Results and isolation control](BENCHMARKS.md#shared-system-message-confirmation)

**Try staging without raising the checkpoint allowance first.** On three fresh eight-client groups it cut median time from 33.76 to 4.95 seconds, with all 24 answers correct. If `cached_tokens` repeatedly shows only a few tokens of reuse, test the [native checkpoint allowance](BENCHMARKS.md#how-much-extra-work-is-a-checkpoint-worth) separately. Raising it rescued two earlier misses but added little on the fresh groups. It is a Flare 0.7.7 `[server]` setting, not a `.env` variable.

For edits that reproduce most of a block, put the **current source excerpt** close to the requested change. If earlier turns are cached, leave them intact and append just that excerpt. In [12 paired follow-ups](BENCHMARKS.md#keeping-the-current-edit-close-to-the-question), both layouts got every edit right and the added excerpt cut total edit time by 28.5%. This was a short dictionary edit, not a test of rewriting whole files. `bench_locality.py --cached` reports initial history cost separately.

### Concurrent media

A vision slot is one **request** containing images, not one frame or page. The default reserves two slots, so additional image-bearing requests queue. In the [slot comparison](BENCHMARKS.md#replication-and-capacity-choice), two slots improved rotating-media throughput by 10.6% over one and had the lowest p95 first-token latency. More slots did not reliably improve mixed workloads. In the [historical two-slot comparison](BENCHMARKS.md#two-vision-slots-matched-to-the-previous-mixed-release-run), the stock two-slot core answered 359/360 graded questions and reduced total burst time from 340.56 to 330.91 s versus the retested release. Those measurements predate the automatic attachment cache.

For mostly text traffic, set `DFLASH_IMAGE_SLOTS=1`. Changing slots requires a different batch export; use the same settings for preparation and launch. The slot count does not speed up a single request with multiple pictures.

## Benchmarks: Hyperflare vs TensorFold

### December 24 benchmarks on 0.7.10

The December 24 [full suite after the host update](BENCHMARKS.md#full-suite-after-the-host-update) measured the installed default on Ubuntu 26.04 with driver 620.73.04 and the 64 KiB-page kernel: the managed patched 0.7.10 runtime, the signed Unbound v1.4 + Dari `dflash2-mxfp8` core, eight lanes, two image slots and 393,216 KV tokens. Each benchmark used a fresh server, and no request failed in any panel. The right column is the [same suite](BENCHMARKS.md#full-suite-on-the-shipped-0710-default) on the previous host earlier that day. The two runs were not paired and the host changed several things at once, so the differences are not attributed to any one change.

| Measurement | Updated host | Previous host |
|---|---|---|
| Single-request code / chat decode (`bench.py`, three servers) | 116.6 / 76.4 tok/s | 109.7 / 71.4 tok/s |
| Uncached prefill and first token at 50,320 tokens | 6,574 tok/s, 7.67 s | 6,561 tok/s, 7.68 s |
| Cold first token at 128K / 256K / 980K tokens (1M server) | 20.46 / 44.50 / 256.08 s, 30/30 facts | 20.54 / 44.68 / 257.77 s, 30/30 facts |
| Cold mixed coding and prose, 1 / 8 clients | 108.2 / 352.5 tok/s | 102.2 / 337.6 tok/s |
| 504-request mixed media panel | 357/360 and 359/360 exact | 359/360 and 357/360 exact |
| 8-client media burst | 1,526/1,536 graded, 24.90 req/s | 1,531/1,536 graded, 24.49 req/s |
| AA AgentPerf 168-turn replay | 321.59 s, 168/168 turns | 320.16 s, 168/168 turns |

Decode rates rose by 4–8% and moved outside the previous ranges. Prefill and the long-context first-token times did not change. On the shipped core, repeated AA replays on this host ranged from 286.69 to 337.45 s, so the single AA row cannot show a change under about 15%.

The five recipe PRs merged upstream since the pinned `92d9f7f3` (#662, #671, #673, #674 and #683: L2 cache hints and a vocabulary-sampling reduction) [tied a same-pins re-export](BENCHMARKS.md#upstream-recipe-prs-on-the-new-host) on every panel. The 0.7.10 setup kept its recipe pin and existing core at the time. The matched 0.7.11 exporter and runtime were [compared with that pair](BENCHMARKS.md#hyperflare-0711-for-the-exporter-and-the-runtime) afterwards, in three interleaved passes.

The tables below come from the December 16 profile comparison on single-lane cores and the 0.7.5 runtime. They are not directly comparable with the December 24 results.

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
| `HOST`, `PORT` | `127.0.0.1`, `8888`. The only other bind is `0.0.0.0` with a key file. The bind address does not change the profile, core or runtime. Only disk prefix retention and draft tracing require loopback. mDNS advertising is off. |
| `FLARE_API_KEY_FILE` | Optional owner-only regular file (`chmod 600`) containing one printable bearer key. Use this setting rather than a separate `server.api_key` in Flare's config so the probe has the same credential. |
| `SERVED_NAME` | Defaults to the selected checkpoint's name. Override only when intentionally using a different API alias. |
| `QWEN4_TARGET`, `PLE_DTYPE` | `unbound`, `unbound-v2` and `nvidia` (FP8 only), `eidonix` (native NVFP4 only), or `chiseled`, `swift`, `mako-pro`, `mako-speed`, `qwen`, `unbound-bf16`, `omp`, `pi`, `kaio`, `super` (BF16 table by default, optional `fp8`). See [target and conversion notes](#alternative-checkpoints-and-prefill). |
| `QWEN4_EXPERIMENT` | `stock` (default) or one [experimental export](#experimental-native-builds). Kernel-only variants require their own managed exporter and core record. Unset `IGNITION_BIN` and `FLARE_CORE`. |
| `DFLASH_DRAFT_SCALE` | Unset by default. Set `1.00`, `1.05`, `1.10`, `1.15` or `1.20` to compile a specific proposal scale without changing target sampling. |
| `FLARE_PRESET`, `--preset` | `default` or `agent`. The [agent preset](#opt-in-agent-runtime) defaults to balanced scheduling and `SCHEDULER_COST_CACHE=0`, which every managed 0.7.11 launch already uses. It does not select a release. It needs Hyperflare 0.7.11 or a custom `FLARE_BIN` from 0.7.7 or later, and it is rejected on 0.7.5. Runtime only. |
| `FLARE_VERSION` | The one Hyperflare release that builds the exporter, the runtime and the core record of a managed launch. Those three always share that release. Leave it unset to select the newest release that builds the profile. That release is `0.7.11` for Unbound `dflash2-mxfp8` with Dari, Prexon or Psionic at the default FP8 KV, pinned B12X, stock prefill, 4,096-token chunks and nondeterministic reductions, and for `TARGET_HEAD_QUANTIZATION=bf12`. It is `0.7.5` for the older profiles, the experiments, a `DFLASH_ALPHA` setting, the single-image vision cache, and a custom `FLARE_BIN` or `IGNITION_BIN`. `PARALLEL`, `PACKED_PREFILL`, `DFLASH_IMAGE_SLOTS`, `FLARE_CORE` and the preset do not change the release. `FLARE_VERSION=0.7.5` restores the previous 0.7.5 exporter, stock runtime and untagged record on the default family, and it turns the automatic attachment cache off. `0.7.7` and `0.7.9` are accepted only with a custom `FLARE_BIN`. They declare the release of that binary, and its cores still come from the 0.7.5 exporters. The launcher rejects a setting that the selected release cannot build. It rejects `0.7.11` on a profile that only the 0.7.5 exporters build, and `0.7.11` with `IGNITION_BIN`. It rejects `bf12`, `VISION_MULTI_IMAGE=1`, Prexon and Psionic on any other release. The uncached and single-lane 0.7.11 exports and the 0.7.11 `bf12` export have not been measured. Managed versions share `work/spark-0.7.5`. |
| `FLARE_SCHEDULER_POLICY` | `balanced` on a managed 0.7.11 launch, with the attachment cache, or with the `agent` preset. Otherwise Flare's settings. Explicit `balanced`, `interactive` or `throughput` overrides the default. Runtime only. |
| `TARGET_HEAD_QUANTIZATION` | Unset by default. Set `bf12` to export the target vocabulary projection with BF12+CSR via `exporter-0.7.11-bf12` (Unbound with `dflash2` or `dflash2-mxfp8`, FP8 KV, pinned b12x and stock prefill). The managed 0.7.11 runtime serves it, and `FLARE_VERSION=0.7.5` is rejected. |
| `PREFILL_KERNELS` | `stock` (default), `hc`, `accurate` or `accurate-hc`. Managed export only for the three alternatives. |
| `PARALLEL`, `--parallel` | 8 on `dflash2-mxfp8`, 1 otherwise. Range 1–8. To increase beyond the prepared capacity, stop and re-export with the larger value. |
| `DFLASH_IMAGE_SLOTS` | 2 on MXFP8 DFlash2 batches, 1 on other batches. Range 1 through `PARALLEL`. Selects an export, not a runtime override. |
| `CONTEXT`, `--context` | 393216 **shared** KV tokens (`--kv-cache-limit`), not a per-request allocation. Actual capacity depends on the prepared core and free memory. Set 262144 to free about 1.3 GiB; see the [capacity trade-off](BENCHMARKS.md#shared-kv-capacity). |
| `FLARE_CORE`, `--core` | Explicit primary `.safetensors` path instead of the local export record. |
| `FLARE_PUBLISHER_KEYS` | Optional public publisher profile for `flare inspect` and `flare run`. |
| `FLARE_TRUST_STORE` | Defaults to `$STATE_DIR/trust.toml` for the managed runtime, Flare's account default for a custom `FLARE_BIN`. Does not grant new approvals. |
| `FLARE_PROFILE` | `dflash2-mxfp8` (default, all eligible target projections), `mtp` (lower memory), `dflash2` (original target precision), `dflash2-head` (MXFP8 target head only), or `tether-mxfp8` (experimental Tether). |
| `DFLASH_ALPHA` | Flare 0.7.5 only. With `FLARE_VERSION` unset, setting it on the default family selects 0.7.5. `1:1.5,2:1.5,4:1.0,8:0.8` on MXFP8 DFlash2 batches, `1.5` otherwise. Positive scalar or increasing `max_batch:alpha` pairs. First covering limit wins; larger batches use the last exponent. Apply with `./start.sh restart`. |
| `DFLASH_DRAFTER` | `dari` for `dflash2-mxfp8` with FP8 KV, `radixark` otherwise. Alternatives: `agent-v1`, `agent-v2`, `agent-v3`, `agent-merge`, `quant-mind`, `blackwellboy` or `incoai`. `prexon` and `psionic` need Hyperflare 0.7.11 on `dflash2-mxfp8`, with or without the attachment cache, and cannot be combined with `TARGET_HEAD_QUANTIZATION=bf12`. Changing drafters requires another download and export. |
| `DFLASH_HYBRID`, `DFLASH_CUTOFF_MODEL` | `off`, `copy`, `learned` or `both`. The last two require calibrated numeric coefficients. Each fit and mode selects its own signed export. |
| `FLARE_QWEN4_DRAFT_TRACE` | Unset by default. Use a unique 1–64 character run ID (letters, digits, `.`, `-`, `_`) on a private calibration process. Requires the [hybrid runtime](#experimental-native-builds) and a dedicated trace export. |
| `FLARE_QWEN4_GDN_REPLAY` | `0` by default. `1` selects the [experimental deferred-update graph](BENCHMARKS.md#recurrent-state-isolated-gpu-comparison). |
| `VISION_EMBEDDING_CACHE_ENTRIES` | Eight GPU entries on the [eligible managed batch profile](#reuse-images-in-a-private-session), otherwise `0` by default. `0` opts out and, on the default family, selects the uncached 0.7.11 export. An explicit positive count (1–32) alone requests the original single-image cache and needs a matching custom runtime. |
| `VISION_MULTI_IMAGE`, `FLARE_VISION_PACK_PAIRS` | Leave unset for automatic per-attachment caching, or set `VISION_MULTI_IMAGE=1` with a positive entry count to request it explicitly. The attachment cache requires Flare 0.7.11. `VISION_MULTI_IMAGE=0` opts out of automatic per-attachment caching. Pair packing is off for the managed default; use `FLARE_VISION_PACK_PAIRS=1` to opt in. |
| `PREFILL_CHUNK_SIZE` | DFlash2 export: `4096` (default) or `8192`. `512` is a numerical reference for `dflash2` with one lane, pinned kernels and FP8 KV. This is the prompt work per step, not the context budget. |
| `B12X_DYNAMIC_DETERMINISTIC_OUTPUT` | DFlash2 export: `0` (default) or `1` for deterministic dynamic MoE reductions. Not a guarantee of repeatable text. |
| `PACKED_PREFILL` | On for `dflash2-mxfp8` batches with pinned or `gb10-dec19` kernels and FP8 KV, off otherwise. `1` requires batch preparation; `0` disables it. Packs short text up to 128 tokens per request. Long and image prompts use the normal path. |
| `KV_CACHE_FORMAT` | `fp8` (default). `nvfp4_4o6kv` changes target K/V precision. Experimental RadixArk DFlash2 only; cannot be combined with packed prefill. |
| `B12X_PROFILE` | `pinned` (default), `qsa`, `gb10`, `gb10-tc`, `gb10-pipeline` or `gb10-dec19`. Alternatives require managed preparation (`IGNITION_BIN` unset), DFlash2 and FP8 KV; only `gb10-dec19` supports packing among the alternatives. Each uses its own exporter, kernel cache and core record. |
| `PREFIX_CACHE_DISK_GIB`, `PREFIX_CACHE_MAX_AGE_SECONDS` | Disk disabled at `0`; 1–1024 GiB on trusted loopback. Age 1–604800 seconds, default 3600. [Privacy and session lifetime](#reuse-a-private-prefix-across-restarts). |
| `SHARED_PREFIX_CHECKPOINTS` | `0` by default. `1` requires the [shared-cuts runtime](#experimental-native-builds) and a nonzero work allowance to create new cuts. |
| `PREFIX_COALESCE_MS` | `0` (off). A positive maximum wait up to 15000 requires a coalescing-capable custom `FLARE_BIN` and at least two lanes. Not supported by stock 0.7.5. |
| `SCHEDULER_COST_CACHE` | `0` on a managed 0.7.11 launch, with the attachment cache, or with the `agent` preset. `1` otherwise by default. An explicit value overrides this. `0` skips persistent graph timing reads and writes. GPU prompt reuse is unaffected. |
| `FLARE_BIN`, `IGNITION_BIN` | Unset: use pinned project-local tools. Set an absolute path or a command name to use your own executable instead. A custom exporter needs `hf` beside it or on `PATH` for downloads. |
| `STATE_DIR`, `HF_CACHE` | Private `${XDG_STATE_HOME:-$HOME/.local/state}/qwen4-hyperflare` and Hub home `${HF_HOME:-$HOME/.cache/huggingface}`. A custom exporter uses its own Flare configuration for cores and signing. |
| `CUDA_HOME`, `HF_HUB_OFFLINE` | Toolkit root (normally `/usr/local/cuda`); `HF_HUB_OFFLINE=1` prevents tool and model downloads. |
| `PREPARE`, `FOREGROUND`, `DRY_RUN` | `auto` or `0` (never auto-export); foreground and dry run are each `0` or `1`. |
| `INSPECT_TIMEOUT`, `WAIT_TIMEOUT`, `STOP_TIMEOUT` | 60 seconds for core inspection (1–3600), 600 seconds for readiness and 30 seconds for graceful shutdown. The inspection limit does not apply to export. |

Stop the managed server with `./stop.sh` before preparing a new core. Neither automatic nor standalone preparation starts an export while the server is active. If a replacement core already exists, `./start.sh restart` inspects it before stopping the current service.

Keep loopback for personal use. For remote use prefer an SSH tunnel; a wildcard bind provides **no TLS**, and Hyperflare's health, metrics and worker endpoints remain public even with authentication. The Python client reads `API_URL` and `API_KEY` from its environment, not `.env`; it will not send a key over non-loopback HTTP.

## Verification and compatibility

For the [eight-lane experiments](BENCHMARKS.md#new-experiments-on-the-eight-lane-control) and [earlier runtime, quality and model comparisons](BENCHMARKS.md#follow-up-runtime-reasoning-and-checkpoint-comparisons), use an idle dedicated loopback server. Use `SCHEDULER_COST_CACHE=0` for independent starts and give each trial a new output path. The task and fidelity harnesses intentionally send **no API key**; do not point them at a public or shared service.

```bash
# Fetch only the eight pinned AA trace files. Later runs use the local cache.
python3 tools/bench_agentperf.py --prepare
python3 tools/bench_agentperf.py --port 8888 --smoke
python3 tools/bench_agentperf.py --port 8888 > work/replay.json

# Synthetic tool selection and replayed edits. Never executes the requested tools.
python3 tools/bench_agents.py --url http://127.0.0.1:8888 --metrics --receipt work/agent.json
# Same requested calls and exact grader, but do not require or grammar-constrain the initial calls.
python3 tools/bench_agents.py --url http://127.0.0.1:8888 --metrics --auto-tools --receipt work/agent-auto.json
# Timed semantic edits, instruction following and reasoning with natural stops.
python3 tools/bench_tasks.py --url http://127.0.0.1:8888 --receipt work/tasks.json \
  --max-tokens 1536 --low-budget 64 --high-budget 256 --xhigh-budget 768
# 12 functional edits, each over multiple hidden input combinations.
python3 tools/bench_tasks.py --url http://127.0.0.1:8888 --receipt work/repairs.json \
  --suite repairs --tiers off,high --max-tokens 1536 --high-budget 1024 --reps 3 --seed 61937
# Adaptive read-only fixture calls until a final expression or the turn limit.
python3 tools/bench_repair_loop.py --url http://127.0.0.1:8888 --receipt work/repair-loop.json \
  --seed 61937 --effort xhigh --thinking-budget 2048 --max-tokens 3072
# Optional: compare the same tiers on the 36-case pinned public subsets.
python3 tools/academic_cases.py download work/academic
python3 tools/bench_tasks.py --url http://127.0.0.1:8888 --receipt work/public.json \
  --public work/academic --tiers off,high --max-tokens 4096 --high-budget 3072
# One busy decoder with short arrivals; requires two or more lanes.
python3 tools/bench_scheduler.py --receipt work/scheduler.json
# Compare stateless and stored history on Flare with Responses storage. On 0.7.5 use --mode stateless.
python3 tools/bench_responses.py --receipt work/responses.json
```

[AA AgentPerf Local](https://github.com/ArtificialAnalysis/aa-agentperf-local/tree/f1530bbdfdc16dba58de0abe0ef8cba95b1a840d) replay measures fixed-output serving performance, not a canonical score. It sends the public recorded conversation and tool definitions, never executes tools and never uploads results. Use the same `--cache-namespace` (32 digits) on **separate fresh servers** for identical prompt tokens. The task harness instead counts the time spent on wrong answers, refusals and failures in seconds per correct answer. It grades restricted expressions over hidden inputs without executing generated Python. Use the exporter's Python and add `--tokenizer /path/to/tokenizer.json` for separately labeled, locally re-encoded visible-text counts.

`bench_repair_loop.py` uses the same 12 functional repairs, but lets the model decide when to read an in-memory spec, source or example diagnostic. The limit is six turns and eight served calls. Compare matched case/seed pairs and count failed attempts. The time and tool calls per success include work on misses. It does not run generated code, access a repository or reproduce SWE-bench, Terminal-Bench or a live OMP session.

`bench_agents.py` stops on a failed request by default. `--continue-on-error` keeps going **without retrying** and still exits 2 on failure. To finish an interrupted replay, keep the seed and case count, pass `--skip-turns N` where `N` is the number of rows already attempted (including failures), and choose a fresh receipt. Count each attempted turn once. Do not compare latency as if the interrupted run were continuous.

For a [numerical control](BENCHMARKS.md#numerical-controls), start a dedicated Unbound server with the settings below. Use the same `FLARE_PROFILE`, drafter, lane count, deterministic reductions and KV format for the 4,096-row comparison; change only the chunk size and kernel option being tested. Each export gets a different core record.

```bash
FLARE_PROFILE=dflash2 DFLASH_DRAFTER=dari PARALLEL=1 DFLASH_IMAGE_SLOTS=1 \
  PACKED_PREFILL=0 B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1 PREFILL_CHUNK_SIZE=512 \
  PREFILL_KERNELS=stock ./start.sh --dry-run
```

Use `python3 tools/bench_fidelity.py capture --help` to capture cold raw prefixes on one server at a time. `--panel prefill` selects 96 prompts over 512 tokens. Run `python3 tools/bench_fidelity.py compare reference.json candidate.json` on the resulting files. Captures record the checkpoint and tokenizer you supply; the comparison checks those identifiers and the actual prompt token IDs. Shared-token-plus-other KL is a lower bound, **not** full-vocabulary KL or absolute task accuracy.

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

The MIT license covers this project's own code. Hyperflare, its dependencies and model weights have separate terms. When serving Unbound, hosted services, APIs and products must credit [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) wherever the model is listed or described. Review the terms of the selected target and drafter before use or distribution.
