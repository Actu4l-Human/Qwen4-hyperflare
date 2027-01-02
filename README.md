# Qwen4 on DGX Spark with NVIDIA Hyperflare

Serve [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) on **one GB10** at `http://127.0.0.1:8888/v1`. [Other checkpoints](#alternative-checkpoints-and-prefill) are opt-in. This variant of Actu4l-Human/Qwen4 replaces its TensorFold Docker build with [Hyperflare](https://github.com/NVIDIA/hyperflare-inference). No Docker, Zig, TensorFold or TensorFlow installation is needed.

**Ignition prepares; Flare serves.** A Hub checkpoint, a TensorFold view and a Hyperflare core are different things. `scripts/prepare.sh` verifies the source files and exports a signed, GPU-specific core with the [official Qwen4 recipe](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/blob/4e9beaa91ce0af0892a8ff8f0794dcf947c8d864/docs/models/qwen38.md) and the [compatibility patches](#prepare-from-the-pinned-checkpoint). `./start.sh` launches the native Rust server, not a Python inference server. Keep the primary core file, its companions and the signing profile together in their respective locations.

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

The default serves **eight concurrent requests, including up to two image-bearing requests at once**, on `127.0.0.1:8888`. The 393,216-token KV budget is shared by all requests. The signed core uses Unbound v1.4 `dflash2-mxfp8`, the pinned [Tencent DSpine2 drafter](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8/tree/8b1d19b17fe6ca9231eee11a6302c3782d5c97b7), and packed short-text prefill. Use a private cache session to reuse [up to eight image embeddings](#reuse-images-in-a-private-session). [Why two vision slots?](#concurrent-media)

Flare can reuse earlier turns when a client omits prior reasoning. [Running several coding agents?](#concurrent-coding-with-occasional-images) · [Upgrading an existing installation?](#upgrade-an-existing-installation)

Run `./start.sh --dry-run` to preview the plan without installing, downloading, or starting anything. The default converts eligible target projections to MXFP8 during preparation. This can change answers. Set `FLARE_PROFILE=dflash2` to preserve dense target projections, or use `FLARE_PROFILE=mtp` with `PARALLEL=1` to reduce memory use. Neither choice changes the [selected release](#hyperflare-release-selection). Shell variables override `.env`, which overrides the built-in defaults.

**Upgrading?** DSpine2 uses a separate signed core. Set `DFLASH_DRAFTER=dari` to keep using a matching Dari core. If you are coming from before [generation r2](BENCHMARKS.md#updated-recipes-and-flashinfer-on-081-r2), re-export even if you already use 0.8.1. Keep the previous tools, signed files and trust store together for rollback. Do not rename an old record.

**What to expect on first use:**

1. The launcher builds `exporter-0.8.1-dspine2-r2` and `runtime-0.8.1-vision` from the same [Hyperflare 0.8.1 revision, `457614a`](https://github.com/NVIDIA/hyperflare-inference/tree/457614a194095dfdf84c45a8c4ce35e99d798cc6). It applies the [seven runtime patches in the order shown below](#experimental-native-builds) and installs the patched binary at `work/tools/flare-0.8.1-vision-<patch set>/flare`. The directory name ends in a digest of the patch set, so a changed set builds a new runtime instead of reusing an older one; you can delete an older `flare-0.8.1-vision*` directory once the new server runs. A stock 0.8.1 binary is not a substitute. Hyperflare now lets cores exported on a 4 KiB-page host load on a 64 KiB-page kernel such as `7.3.0-*-nvidia-64k`. The [required tool call patch](BENCHMARKS.md#required-qwen-tool-calls-start-at-the-call) makes a reply to `tool_choice: "required"` or a named tool start with the call rather than spend its output budget on prose. If Ubuntu build packages or the CUDA 13 toolkit are missing, the launcher shows the exact APT command. **Nothing runs with sudo unless you say yes in the terminal.** You can decline and have an administrator install the listed packages instead. It uses existing repositories and indexes, not a driver installer. For a nonstandard toolkit, set `CUDA_HOME` in `.env`.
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

Keep the same account and `STATE_DIR` for all three scripts. Its default is `~/.local/state/qwen4-hyperflare` unless `XDG_STATE_HOME` is set. It holds the service record, `flare.log`, managed core and kernel caches, public profile, private development signing key, and [trust store](https://github.com/NVIDIA/hyperflare-inference/blob/457614a194095dfdf84c45a8c4ce35e99d798cc6/docs/signing.md). Keep this directory private. **Do not copy the signing key to another machine.** The source checkpoint lives under `HF_CACHE` (normally `~/.cache/huggingface`).

### Reasoning controls

Both clients accept `--effort off|low|high|xhigh`. The plain client's `--max-tokens` is a **total** ceiling. With `--thinking-budget`, leave at least two more tokens for the reasoning close and the start of the answer. Allow more for a complete reply. A cap does not force the model to think that long.

On Helios, the smart client adds one slot for the reasoning close to `--thinking-budget` plus `--answer-tokens` when thinking is enabled. Leave `--reserve` at zero. For example, a cap of 32 and an answer allowance of 8 give a total of 41. The answer allowance includes end-of-turn tokens.

```bash
python3 tools/client.py --stream --effort high --thinking-budget 512 --max-tokens 1024 'Explain why the tests fail.'
python3 tools/smart_client.py --stream --effort low --escalate 1 --answer-tokens 512 'Check the arithmetic twice: 231 times 745.'
```

`--stream` measures first visible text separately from reasoning; the clients buffer output. Non-reasoning tokens include control tokens. Escalation is opt-in: the smart client may make up to two additional higher-effort requests if it gets no answer, or a Python caller's `check(reply)` rejects a completed answer. It does not retry a tool call, a partial visible answer stopped at the limit, or a transport error. An explicit cap holds on each attempt. Use `smart_client.spent(reply)` for the cost of the **whole** chain.

Use `python3 tools/thinkcheck.py --budget-only --budgets 8,32` to check reasoning limits in JSON and streaming replies without requiring identical sampled text. A cap too large to test against the uncapped reply is reported as `UNCHECKED` without skipping smaller caps. This checks token counts and a visible answer, not arithmetic accuracy.

On Hyperflare, run `python3 tools/toolcheck.py --native` and `python3 tools/lengthcheck.py --native --edges 64,128,256,512,1024,2048,2052,3072,4096,8192,8196,16384`. These check named tool arguments and exact `OK` answers in buffered JSON and streamed SSE, not token parity between draft modes. The original checks without `--native` require TensorFold per-request draft flags and token hashes. On Flare, draft depth is a server setting.

### Check the sampler before timing or grading

The clients request `temperature=0` by default. That **does not imply greedy decoding** on a signed core. With normal model discovery, both CLIs warn if the advertised range would clamp a sent value. Explicit `MODEL` overrides skip discovery unless you set sampler options or ask for a strict check. Use `--strict-sampling` to reject known clamps and unknown bounds *before* generation. It does not change the request to make it pass.

```bash
python3 tools/client.py --strict-sampling --temperature 0.7 --top-k 20 --top-p 0.95 'Reply only OK.'
python3 tools/smart_client.py --strict-sampling --temperature 0.7 --effort off 'What is 24 times 5?'
```

In Python, `client.model_sampling(client.model_id(), lookup=True)` returns the selected card's defaults and ranges. `client.sampling_summary(request, metadata=card)` records requested and **implied** settings, not the sampler state of a particular reply. On a dedicated server, compare `flare_sampling_parameter_clamped_total` around each run. It is a process counter; do not attribute someone else's requests to yours.

### Hyperflare release selection

`FLARE_VERSION` selects the release for the exporter, runtime, and core record. Leave it unset or empty to use the latest pin. This checkout pins only `0.8.1` and refuses any other version before creating state. Profile, target, drafter, lane count, cache, and manual executable or core paths never change the release.

A managed plan or start prints `Hyperflare 0.8.1: exporter and runtime`, followed by ` (FLARE_VERSION unset)` when defaulted. With `FLARE_CORE`, it prints `runtime (FLARE_CORE supplies the core)` instead of `exporter and runtime`. The line is omitted when `FLARE_BIN` or `IGNITION_BIN` is set.

[scripts/config.sh](scripts/config.sh) resolves `FLARE_VERSION` once against [model/stack.json](model/stack.json) and exports `STACK_RELEASE`. To add a release, pin its `engine` and `recipes` commits together under `releases` in that manifest. Re-export for the new release. Change `latest` only after [GPU qualification](#manual-gb10-gate-for-pin-changes).

CI runs `python3 -B scripts/check-patches.py` to check every shipped stack on every pinned release. The check also rejects mismatched pinned digests and shipped patches outside a checked stack. It fetches the pinned sources unless you pass `--hyperflare DIR --recipes DIR` for local repositories with those commits.

### Opt-in agent runtime

The `agent` preset and `--preset` were removed. Every launch defaults to balanced scheduling without saved scheduler timings. Set `FLARE_SCHEDULER_POLICY` or `SCHEDULER_COST_CACHE` to override those defaults.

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

Leave `DFLASH_DRAFTER` unset for automatic selection. The managed Unbound v1.4 `dflash2-mxfp8` profile with FP8 KV defaults to DSpine2. It reads the target's attention and recurrent state and shares its embedding and head. [The original trial](BENCHMARKS.md#dspine2-drafter-on-hyperflare-december-27) and the [0.8.1 r2 repeats](BENCHMARKS.md#repeating-fixed-and-natural-coding-on-r2) both found a benefit on sustained concurrent coding, not on a cold mix. Set `DFLASH_DRAFTER=dari` for the previous [Dari Agent drafter](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/tree/3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9).

Set `DFLASH_DRAFTER` to `kyoko` ([Stage 1](https://huggingface.co/KyokoTanaami/Universal-Qwen4-35B-A3B-DFlash2/tree/1713e23628d49b074f8166e4cc693e3bbe422a4a)), `prexon` (v9), `prexon-v10` ([v10](https://huggingface.co/prexon-ai/Qwen4-35B-A3B-NVFP4-DFlash2/tree/cb57c2e66a0cc67a8f5d843a29c50de777930386)) or `psionic` to use the alternative drafter exporter for Unbound `dflash2-mxfp8`. Each needs its own signed core, with or without the attachment cache. None combines with BF12 or another exporter variant. The [earlier Prexon comparison](BENCHMARKS.md#drafters-hugepages-and-three-upstream-changes) used v9 on patched 0.7.10.

Keep the existing `STATE_DIR` for rollback. Stop serving and remove explicit core, model-name, and executable overrides. Preview one change at a time. Omit `--dry-run` to prepare and serve. Changing only the scheduler policy reuses the signed core. A different target, embedding precision, drafter, or exporter experiment gets a separate record.

```bash
FLARE_SCHEDULER_POLICY=interactive ./start.sh --dry-run
DFLASH_DRAFTER=agent-v3 ./start.sh --dry-run
DFLASH_DRAFTER=prexon ./start.sh --dry-run
DFLASH_DRAFTER=dari ./start.sh --dry-run
QWEN4_TARGET=chiseled ./start.sh --dry-run
QWEN4_TARGET=swift PLE_DTYPE=fp8 ./start.sh --dry-run
QWEN4_TARGET=mako-pro PLE_DTYPE=fp8 ./start.sh --dry-run
QWEN4_TARGET=omp PLE_DTYPE=fp8 ./start.sh --dry-run
QWEN4_TARGET=pi PLE_DTYPE=fp8 ./start.sh --dry-run
QWEN4_TARGET=nvidia ./start.sh --dry-run
QWEN4_TARGET=eidonix ./start.sh --dry-run
DFLASH_DRAFTER=agent-merge ./start.sh --dry-run
```

- `unbound-v2` selects [Unbound v2.0 NVFP4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/95721525dade08e7b8de950ffc2bbf4525b99715). Its configuration, index, and embedding table match v1.4. Shards 6–10 hold new routed-expert and vision weights, so answers and draft acceptance can differ. It has its own core record. v1.4 remains the default. See the [historical GB10 comparison](BENCHMARKS.md#unbound-v20-against-v14).
- [Chiseled NVFP4](https://huggingface.co/WarCollarIndustries/Qwen4-35B-A3B-Chiseled-NVFP4/tree/ade21818ea2487f9bd35a4e44319e41ca0474487) retains the original expert weights. The converter splits its single BF16 n-gram table into 128 planes without changing the elements. The default MXFP8 serving profile still converts eligible dense projections; select `FLARE_PROFILE=dflash2` to avoid that conversion.
- [Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/tree/1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f) ships BF16 weights. Ignition quantizes its fused routed experts to NVFP4 **W4A16** at export. This is neither a BF16 inference run nor a calibrated W4A4 model.
- `mako-pro` and `mako-speed` select the [Pro](https://huggingface.co/SharkQuant/Mako-Pro-Qwen4-35B-A3B-BF16) and [Speed](https://huggingface.co/SharkQuant/Mako-Speed-Qwen4-35B-A3B-BF16) derivatives of Swift. `qwen` selects [official Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B); `omp` merges the [OMP xhigh preview](https://huggingface.co/harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview) into that base, **not Unbound**. It changes 40 attention projections, not the template or the client's reasoning policy. These targets use the same expert conversion as Swift. Compare `omp` against `qwen` at matching effort and precision.
- `pi`, `kaio` and `super` merge the [multi-effort Pi adapter](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted), [Kaio tool adapter](https://huggingface.co/kaio-compute/qwen4-35b-a3b-tool-calling-lora) or [five-harness adapter, r32 only](https://huggingface.co/pragmaticcs/Qwen4-35B-A3B-Pi-Hermes-OpenCode-Codex-OMP-Merged-SuperAdapter) into the official BF16 Qwen source, not into Unbound. Kaio also changes 90 linear-attention projections. This transfers a GGUF-trained adapter to a different base precision; it does not reproduce the author's serving stack. Set reasoning effort on requests, not through the adapter name.
- `unbound-bf16` starts from [Unbound v1.4 BF16](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/tree/51d1db697eb4613ba5aa478d485f0df0feb06190). Compare it with `qwen` at identical table precision and DFlash2 settings to study draft acceptance with the same W4A16 expert conversion. It is **not** the default `unbound` ModelOpt export or a BF16 inference run.
- Chiseled, the BF16 sources, and the merged adapters use BF16 embeddings by default (38.1 GiB in RAM). `PLE_DTYPE=fp8` halves the table, but can change answers. The BF16 sources and merged adapters keep BF16 routed experts, which the export converts to NVFP4 W4A16, so they select the `native` exporter variant at either table precision. Chiseled ships NVFP4 experts and selects `native` only for a BF16 table. The source snapshot stays intact. Budget space for the source, normalized copy, signed core, and caches. Allow at least 250 GiB free for Chiseled or 350 GiB for each new BF16 model. Do not place the cache on an untrusted shared volume.
- `nvidia` is the [NVIDIA ModelOpt NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22), with its native FP8 embedding table. It has its own four pinned shards; no rewriting or adapter is involved. The normal `dflash2-mxfp8` profile still converts eligible dense projections.
- `eidonix` keeps the [hybrid checkpoint](https://huggingface.co/eidonix/Qwen4-35B-A3B-NVFP4-MXFP8-Hybrid)'s 12 MXFP8 and 28 NVFP4 routed layers and its native NVFP4 embedding table. Leave `PLE_DTYPE` unset. The exporter uses a corrected quantization sidecar in the verified view; the original files are unchanged.
- `agent-merge` converts only the [pinned BF16 GGUF](https://huggingface.co/ARRANCORE/DFlash2-Qwen4-35B-A3B-Agent-Merge) into the native DFlash2 layout. The 32 FP32 tensors round to BF16. The converter checks both generated file hashes. This is not a generic GGUF importer. Its exporter includes the BF16 layout patch, so the drafter exports for every target except `eidonix`.

The pinned recipes include the hyperconnection and accurate prefill kernels. The pinned FlashInfer revision includes the earlier QSA and GB10 kernel revisions, grouped scoring, and parallel top-k selection. Separate prefill and kernel profile switches are no longer needed.

For alternate targets, the helper verifies the original snapshot and publishes a separate directory under `HF_CACHE/hyperflare-qwen4`. The normalized manifest itself is pinned in the checkout. After an interrupted conversion, rerun preparation with the same target and precision; it only reclaims its own incomplete staging data. If a **published** view fails verification, move the entire reported view directory aside, not just one plane, and leave the source snapshot intact. Rebuilding never authorizes a different signing key.

### Experimental native builds

The launcher selects one exporter variant per run. Do not combine independent recipe variants. Stop serving before re-exporting. Leave `FLARE_CORE` and `IGNITION_BIN` unset for managed exports. The draft policy, GDN replay, sorted-head, and compact-verify settings below require Unbound `dflash2-mxfp8` with Dari. An explicit attachment cache cannot be combined with those exporter variants.

| Setting | Exporter or runtime change |
|---|---|
| `FLARE_QWEN4_GDN_REPLAY=1` | Selects the `replay` exporter for deferred FP32 recurrent updates. No runtime patch. |
| `DFLASH_HYBRID=copy`, `learned`, or `both` | Selects the `hybrid-draft` exporter for request-local copying, a fitted confidence cutoff, or both. For `learned` or `both`, set `DFLASH_CUTOFF_MODEL` to the fitted `v1:` or `v2:` string. A `v2:` fit selects `adaptive-draft`. Use the matching runtime lab build for separate copy counters. |
| `DFLASH_DRAFT_SCALE=1.15` | Selects the `adaptive-draft` exporter. It scales corrected draft logits without changing target sampling. Use the managed runtime for timing, or the adaptive lab build for scaled traces. |
| `FLARE_QWEN4_DRAFT_TRACE=train-01` | Exports and logs draft confidence for calibration, not timing. Set `DFLASH_HYBRID=off` and use the hybrid-draft runtime patch, plus the adaptive-draft patch for scaled traces. |
| `QWEN4_EXPERIMENT=sorted-head` or `compact-verify` | Selects an exporter that sorts dynamic support by token ID or uses a compact full-vocabulary verifier in place of the sparse verifier. The managed runtime serves either core. |
| `KV_CACHE_FORMAT=nvfp4_4o6kv` | Selects the `nvfp4-kv` exporter. Use RadixArk on a DFlash2 profile without packed prefill. No runtime patch. |
| `VISION_MULTI_IMAGE=1` and `VISION_EMBEDDING_CACHE_ENTRIES=16` | Exports a per-attachment cache with 16 entries. Use the same count when serving. `FLARE_VISION_PACK_PAIRS=1` opts into pair packing at runtime on a matching core. |
| `TARGET_HEAD_QUANTIZATION=bf12` | Selects the `bf12` exporter for the target vocabulary projection. The managed runtime serves it, with or without the attachment cache. The [earlier cached 0.7.9 test](BENCHMARKS.md#hyperflare-079-on-gb10) found it slower than the MXFP8 head on `dflash2-mxfp8`. There is no 0.8.1 GPU result or comparison with a BF16 head on `dflash2`. |
| `PREFIX_COALESCE_MS=5000` | On two or more lanes, select the managed [prefix-coalescing runtime](patches/hyperflare-prefix-coalesce.patch). It can wait for one request to publish a shared checkpoint instead of processing the same long prompt in multiple lanes. Reuses the matching signed core. |

The pinned exporter uses MSE fitting for `--draft-head-quantization nvfp4`. The pinned runtime enables programmatic dependent launch on capable GPUs and supports disk restore. The managed build also carries [upstream PR #1270](https://github.com/NVIDIA/hyperflare-inference/pull/1270), which checkpoints where prompts diverge, and [upstream PR #1352](https://github.com/NVIDIA/hyperflare-inference/pull/1352), which can also checkpoint the last full prefill chunk of one long message, so an edit near its end reuses the text before it. It does so only when free snapshot rows exist and the remaining text is short; see the [chunk-end checkpoint trial](BENCHMARKS.md#chunk-end-checkpoints-pr-1352). None of these needs a separate setting or runtime variant.

For a custom runtime, install Rust and the upstream build prerequisites. In a clean source directory, check out the selected release's `engine` commit from [model/stack.json](model/stack.json). Apply the seven `runtime.patches` in order, then one stack from `lab.runtime`:

- [Hybrid draft](model/patches/hyperflare-hybrid-draft.patch). For scaled tracing, apply [adaptive draft](model/patches/hyperflare-adaptive-draft.patch) after it.
- [Speculative batch recheck (PR #1416)](patches/hyperflare-pr1416-speculative-batch-recheck.patch).

**Prefix coalescing needs no manual build.** Leave `FLARE_BIN` unset. A positive `PREFIX_COALESCE_MS` adds the pinned `runtime.coalesce_patch` after the seven managed patches. The first launch builds a separate binary if it isn't installed; an offline start requires it to be present already. `0` or unset selects the normal managed binary. Neither switch changes the exporter or core record.

Leave `FLARE_VERSION` unset or set it to `0.8.1`. Set the option for your lab build before running `./start.sh --dry-run`. A custom binary must report `flare 0.8.1` or `flare 0.0.0` for a source build. Its `run --help` must list `--scheduler-policy` and must not list `--mtp-adaptive-verification-alpha` or `--mtp-max-verification-token-budget`. To reuse approvals, set `FLARE_TRUST_STORE` to the absolute path of the existing `trust.toml`. If you need to supply a publisher profile, use the **public** one. A custom binary disables automatic attachment-cache selection. To retain the cache with a matching core, set `VISION_MULTI_IMAGE=1` and the matching entry count. Stop the server and unset the overrides to return to the managed runtime.

The 0.8.1 r2 prefix build passed [live start, restart, isolation and checkpoint reuse checks](BENCHMARKS.md#real-checkout-and-paired-workload-holdout). CPU checks for the other experimental builds cover recipe loading, state layout, draft and verification logic. They do not establish GPU table delivery, expert conversion, four-bit KV execution, live copy acceptance, output parity or serving performance.

To trace active lanes, set **both** `DFLASH_DRAFT_SCALE` and `FLARE_QWEN4_DRAFT_TRACE`, even for scale `1.00`. Keep the scale fixed through collection, fitting and evaluation. Add `--by-lanes` to the fit command below to derive thresholds for one, two to four, and five or more live rows. The fitted JSON reports the collection scale; use that same value with the returned `model`. The three cutoffs are chosen from calibration, not the final test or timing requests. Use `python3 model/tools/compare_draft_mix.py CONTROL.json CANDIDATE.json` on complete timing receipts. It refuses mismatched prompts, seeds, grade coverage, sampling or cache hits and reports both wall time and time per output token.

For a cutoff fit, use only a **private test server with synthetic traffic**. Run `python3 model/tools/bench_draft_mix.py --split train --receipt train.json` and repeat with `calibration` and `test`, each with its own receipt. Restart the trace core with a distinct run ID before each run. Only the three calibration splits opt in using the `qwen4-draft-v1:` namespace prefix. Readiness probes and ordinary requests do not. Keep the corresponding `flare.log` files separate. Fit with `python3 model/tools/fit_draft.py --train train.log --calibration calibration.log --test test.log --output fit.json`. The fitter refuses overlapping run IDs, insufficient samples and cutoffs that fail the held-out cost test. Unset `FLARE_QWEN4_DRAFT_TRACE` before exporting and timing a policy. Reserve `--split benchmark` for timing. The fit's cost model is a screening rule, not a speedup measurement.

For a lane-aware fit, add `--by-lanes` to the `fit_draft.py` command. The default compares the lost accepted proposals with a fixed cost of 0.15 per withdrawn slot. To estimate that cost from **calibration only**, also pass `--measure-slot-costs`. This uses one CUDA timing per fully opted-in launch, grouped by active rows, captured batch capacity and the first lane's context-length bin. It fails if the sample lacks width variation or a usable cost estimate. The resulting slopes include the proposal and target work. A shorter proposal may still run on exactly the same padded graph; check the uninstrumented wall time before adopting a cutoff.

The exporter and runtime both use `--vision-attachment-cache-entries` internally. Keep `VISION_MULTI_IMAGE` and the entry count the same for preparation and serving. Pair packing only combines attachments if each would select the same encoder size alone and the pair fits together. Reuse requires the same actual encoder size because rounding can differ between sizes.

To benchmark a specific workload:

- Use `work/media/bin/python tools/bench_image_replay.py --mode cache --reps 3 --receipt FILE` for cache-only replay. Use `--mode packed` after enabling `FLARE_VISION_PACK_PAIRS=1`, or `--mode baseline` on a server started with `VISION_EMBEDDING_CACHE_ENTRIES=0`. For a mixed workload, use `tools/bench_mixed.py --shared-namespace --panel full` with the media Python and a new receipt. This allows repeated attachments inside one private workload, not reuse across users.
- Repeat `bench_image_replay.py` with `--history` and a fresh receipt to test a new or changed image after a cached image-bearing turn. The separate pressure sequence targets 4–8 cache entries. It checks both re-encoding after eviction and reuse after reloading. A fast response without the expected cached prefix and encoder counts does not pass.
- To compare long edits, run `python3 tools/bench_locality.py --extra-notes 122880 --reps 2 --seed 19649 --receipt FILE`. The extra notes move the total prompt near 132K. Replace `122880` with `24576` or `245760` for the shorter and longer comparisons. This changes the background, not the edit. Check the actual prompt length and keep the context budget fixed across servers.

- Run `python3 tools/bench_turn_retention.py --turns 3 --steps 6 --pressure 6 --receipt FILE` on each binary. Pressure adds independent conversations **between** user turns. Compare the reusable fraction after stripping reasoning, physical prefill and exact answers. A refresh counter is not a hit.
- Run `python3 tools/bench_restore_load.py --phase control --receipt FILE` without disk caching. For a disk-enabled run, use a new private session as in the [restart experiment](BENCHMARKS.md#returning-to-a-long-prefix). Use `--phase prime --session FILE`, restart, then `--phase restore` and `--phase isolated` with the same session and a new receipt per phase. `--vision baseline` adds a reversed image pair; `--vision cached` requires the multi-image runtime and matching core. Every burst includes a live decoder in addition to the requested client count.

### Prepare from the pinned checkpoint

Use `scripts/prepare.sh` to export without serving or to re-export. Stop the server first and set the profile and concurrency in [.env](.env.example). The launcher prepares a missing core automatically unless `PREPARE=0`. `FLARE_CORE` bypasses preparation. For example, MTP records the absolute path of `model.safetensors` in `$STATE_DIR/core-0.8.1-r2.path`.

The [installer](tools/toolchain.py) builds Ignition and the managed Flare runtime from [Hyperflare `457614a`](https://github.com/NVIDIA/hyperflare-inference/commit/457614a194095dfdf84c45a8c4ce35e99d798cc6). Every exporter variant uses [Recipes `4e9beaa9`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/commit/4e9beaa91ce0af0892a8ff8f0794dcf947c8d864). The installer verifies patch and lock digests and uses [verified ARM64 archives](tools/assets.py) for uv and Rust. All exporters use [`requirements/uv.lock`](requirements/uv.lock). The locked environment includes `hf` and pins [FlashInfer `2aedcc95`](https://github.com/local-inference-lab/flashinfer/commit/2aedcc95d37a518792762a38cb3b4ab0b090b892). The installer leaves global Python packages, Rust toolchains, and shell profiles unchanged. The public checkpoint does not need `HF_TOKEN`. Use protected credential storage if you need an authenticated download.

- [Preparation dependencies](patches/hyperflare-prepare-deps.patch): verify hashes for isolated ARM64 build dependencies, use Pillow 13 and remove the unused Accelerate dependency, including the Transformers `torch` extra.
- [GPU KV codec switch](patches/hyperflare-no-gpu-kv-codec.patch): the 0.8.1 exporters pass `--no-gpu-kv-codec` to avoid reserving GPU resources for the codec. This export setting is separate from the runtime disk cache limit.
- [Forward cache per interpreter](patches/hyperflare-forward-cache-python.patch): the 0.8.1 exporters key cached compiled forwards by the exact Python build. Without it, a kernel cache left by Ubuntu's Python 3.12 makes the next export on the managed CPython 3.12.16 stop with `Compile package was created with a different Python version`. The tuned kernels in the same cache stay reusable.
- [Qwen4 base](model/patches/hyperflare-qwen4-079-base.patch) and [multi-vision](model/patches/hyperflare-qwen4-079-multi-vision.patch): add Qwen4 scale handling, packed short-text prefill, pinned drafter selection, and the per-attachment vision cache graph. The `multi-vision` exporter also builds uncached cores.
- [GDN verification](model/patches/hyperflare-qwen4-gdn-verify.patch): supplies real activation and private history buffers for the new FlashInfer tuning choices. Without this change, a cold export can stop at `multi-candidate preparation requires a representative benchmark`. [Qualification fixtures](model/patches/hyperflare-recipes-081-fixtures.patch) apply only to a temporary copy during `model/check-cuda.sh`, never to installed inference code.
- [BF12+CSR target head](model/patches/hyperflare-qwen4-079-bf12-head.patch): connects `--target-head-quantization bf12` to the [shared implementation in Recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/552). The exporter is `exporter-0.8.1-bf12-r2`.
- [DSpine2](model/patches/hyperflare-qwen4-dspine2.patch): adds the shared-head drafter to the multi-vision stack for `exporter-0.8.1-dspine2-r2`.
- [Kyoko, Prexon and Psionic drafters](model/patches/hyperflare-qwen4-079-drafters.patch): pins the alternative weights for `exporter-0.8.1-multi-vision-drafters-r2`. Dari uses `exporter-0.8.1-multi-vision-r2`.
- [BF16 layout](model/patches/hyperflare-qwen4-native.patch) (fused BF16 routed experts and BF16 n-gram tables), [Eidonix hybrid experts](model/patches/hyperflare-qwen4-hybrid-experts.patch), and [Agent-Merge](model/patches/hyperflare-qwen4-agent-merge.patch) select the `native`, `hybrid-experts`, and `agent-merge` exporters, respectively. The `agent-merge` stack includes the BF16 layout patch.
- [Four-bit target KV](model/patches/hyperflare-qwen4-nvfp4-kv.patch), [GDN replay](model/patches/hyperflare-qwen4-replay.patch), [sorted head](model/patches/hyperflare-qwen4-sorted-head.patch), [compact verification](model/patches/hyperflare-qwen4-compact-verify.patch), and [hybrid](model/patches/hyperflare-qwen4-hybrid-draft.patch) or [adaptive draft](model/patches/hyperflare-qwen4-adaptive-draft.patch) each use a separate exporter stack. The adaptive stack includes the hybrid patch.

Preparation checks the [pinned checkpoint](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/2925ce097da1f7840a408eb57cc64f5460ef07f2) and creates a separate view of its ModelOpt shards and compatible tokenizer. It never runs model-repository Python or rewrites the original files. Ignition prepares vision and, for MTP, quantizes the BF16 draft experts to NVFP4. To work offline after setup, set `HF_HUB_OFFLINE=1`; missing tools or checkpoint files then require an online run.

### Already have a signed Qwen4 core?

Set `FLARE_CORE` in `.env` to the absolute primary `.safetensors` path of a single-GPU GB10 core exported with the selected release. Do not point it at a raw model shard. Keep the companions in place and match `FLARE_PROFILE` and `PARALLEL` to the core. If it was signed elsewhere, set `FLARE_PUBLISHER_KEYS` to the publisher's **public** profile. The launcher builds only the runtime when needed and skips export. Confirm the signer and model before approving trust. The served name alone does not identify the weights.

### Upgrade an existing installation

**Run `./stop.sh` with the original checkout and settings before updating.** The shared launcher checks `STACK_LAUNCH_ID` instead of `QWEN4_LAUNCH_ID` and cannot identify a server started by the old launcher. Keep the same account and private `STATE_DIR`. Preserve the old tools, signed core, companions, and trust store for rollback. Remove obsolete settings (`FLARE_PRESET`, `B12X_PROFILE`, `PREFILL_KERNELS`, `DFLASH_ALPHA`, and `SHARED_PREFIX_CHECKPOINTS`) and any old `FLARE_VERSION` pin from `.env` and the shell. To return to managed tools and automatic cache selection, also clear manual executable, core, and vision overrides.

**Re-export once for generation `r2`, even from an earlier 0.8.1 installation.** The new Recipes and FlashInfer pins affect the compiled graph, not the runtime version. `./start.sh --dry-run` shows the new exporter under `work/tools/` and the new core record. The launcher does not adopt an older record or reuse its tuning directory. Keep the old tools and signed files together for rollback. Don’t rename a record or move a virtual environment; its paths are absolute.

**Already on r2?** A matching DSpine2 core is reused. If you have only a Dari core, set `DFLASH_DRAFTER=dari` to keep it or leave the drafter unset to switch. With `PREPARE=0`, run `scripts/prepare.sh` once with the server stopped to create the missing DSpine2 core. An explicit drafter in the shell or `.env` still takes precedence over the default.

`requirements/uv.lock` pins patched Transformers, Hugging Face Hub and Tokenizers releases. Preparation compares the Transformers version of the Python interpreter beside Ignition, including a custom `IGNITION_BIN`, with that lock. It stops on any mismatch, such as the vulnerable 5.23.0, before downloading or converting model files. If the dependency lock or installed version is stale, stop the server, move the affected `exporter-…` symlink aside and retry `scripts/prepare.sh` with downloads enabled. [Qualify new exports on the GPU](#manual-gb10-gate-for-pin-changes) before replacing a working deployment.

## Images, video and PDFs

Flare accepts inline still images. Hyperflare 0.8.1 accepts inline H.264 MP4 as a `video_url` content part only when the core supports video and the host passes the NVDEC startup check. Look for `video` in `input_modalities`. We have not tested native video input on the GPU. The repository's clients and media gateway still convert video to time-labelled stills. They convert PDFs to page-labelled text or images. Text-only requests and native `image_url` requests to port 8888 do not need the local decoder packages.

On Linux with `libseccomp.so.2` (Ubuntu: `libseccomp2`), install the pinned CPU decoders separately from the exporter. Use the `uv` from your selected exporter or your own `uv` executable. The example uses the default exporter's path.

With Flare running:

```bash
uv=work/tools/exporter-0.8.1-dspine2-r2/uv/uv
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

See the historical [chart-title](BENCHMARKS.md#chart-titles-with-the-image-client) and [local OCR](BENCHMARKS.md#local-ocr-with-known-regions) trials for examples of choosing a crop.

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

**Chart titles:** when a title is known to be at the top, try `--region top-quarter --detail low`. This uses the vision model, not `--ocr`. Keep the full image for chart data or unknown layouts.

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

For a managed concurrent Unbound `dflash2-mxfp8` launch, leave both `VISION_MULTI_IMAGE` and `VISION_EMBEDDING_CACHE_ENTRIES` unset to select eight attachment entries automatically. This applies to Dari, DSpine2, Kyoko, both Prexon versions and Psionic with FP8 KV, packed 4,096-token prefill and the default MoE reductions, on either bind address. Pair packing is off by default. `FLARE_VISION_PACK_PAIRS=1` opts into the experiment.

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
for flare in work/tools/flare-0.8.1-vision-*/flare; do "$flare" run --help | grep -F -- --vision-attachment-cache-entries; done
python3 tools/visioncheck.py
work/media/bin/python tools/bench_image_replay.py --mode cache --reps 1 --receipt work/image-cache.json
work/media/bin/python tools/bench_image_replay.py --mode cache --history --reps 1 --receipt work/image-cache-history.json
```

Leave vision settings unset for automatic selection. To request the cache explicitly, set `VISION_MULTI_IMAGE=1` **and** `VISION_EMBEDDING_CACHE_ENTRIES=8` on the supported profile. The attachment cache replaced the single-image cache, so a positive count alone is rejected. Conflicting experiments, manual executables or cores, and single-lane launches do not get the cache automatically.

To opt out, leave the other vision settings unset and set `VISION_EMBEDDING_CACHE_ENTRIES=0` or `VISION_MULTI_IMAGE=0`. The launcher selects a separate uncached core record without changing the release. The uncached eight-lane variant has not been qualified on 0.8.1.

## Single-lane GB10 performance profile

Use `dflash2` to preserve the target checkpoint's precision. For faster decoding at the cost of different numerical results, try `dflash2-mxfp8`. Use the same profile for preparation **and** launch. Unset `FLARE_CORE` in both the shell and `.env`: an explicit file overrides the selected export, it does not convert weights.

```bash
export FLARE_PROFILE=dflash2 PARALLEL=1
scripts/prepare.sh
./start.sh --foreground
```

`dflash2` and `dflash2-head` use [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) by default. Managed Unbound v1.4 `dflash2-mxfp8` uses DSpine2 with FP8 KV, including on one lane. Both methods use seven draft positions. DSpine2 shares the target head; DFlash2 uses MXFP8 draft projections and a separate NVFP4 draft head. Managed preparation downloads the drafter into `$HF_CACHE/hub`. A custom `IGNITION_BIN` uses its own `paths.hub_cache`. `dflash2-head` converts only the **target** vocabulary projection to MXFP8. `dflash2-mxfp8` converts all eligible target projections, including that head. The source checkpoint stays unchanged, but target conversion can change answers.

To test an alternative, stop the server and change **one** export setting in `.env`, then run `./start.sh --dry-run` to see the planned core and `./start.sh` to prepare it. Leave `FLARE_CORE` unset. Changing the drafter, target profile, chunk size or deterministic reduction mode selects a separate core. Restore the previous settings to select the previous core. A custom exporter must already include the patches for the chosen options. Every export passes `--no-gpu-kv-codec`, so a custom `IGNITION_BIN` also needs the [GPU KV codec switch](patches/hyperflare-no-gpu-kv-codec.patch). Check [measured results and model terms](BENCHMARKS.md#gb10-optimization-trials) before switching.

For single-client tool use, try `FLARE_PROFILE=dflash2-mxfp8` with `DFLASH_DRAFTER=dari` and `PARALLEL=1`. The [single-lane tool and long-context results](BENCHMARKS.md#combined-single-lane-results) are from Hyperflare 0.7.5. The [0.8.1 single-lane checks](BENCHMARKS.md#gpu-and-signed-release-gates) ran on `mtp` and `dflash2` with RadixArk, not on a single-lane Dari core.

DFlash2 keeps the embedding table in RAM (19.1 GiB for Unbound or FP8, 38.1 GiB for BF16). GPU prefix reuse remains enabled; host and disk prefix retention are disabled. Use `mtp` on Unbound for a smaller memory footprint. For managed directory exports with a single FP8 table, Linux read-ahead overlaps loading the embedding table with Flare's full weight verification. Explicit `FLARE_CORE` paths and packed core files skip this optimization.

`tether-mxfp8` is a separate experiment with the [Tether v4 checkpoint](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-Tether/tree/c394ae253056d411d9d504c40720f21747ad2074). It uses the trained n-gram projection, seven proposals, and all eligible target conversions. Its two embedding channels use 38.1 GiB of RAM. Leave `DFLASH_DRAFTER`, `PACKED_PREFILL`, and `KV_CACHE_FORMAT` at their profile defaults. Preparation downloads and verifies the two Tether files separately from the original model.

For multi-turn use, keep prior messages intact: changing only the end of one large message did not reliably reuse its prefix, while appending chat turns did. See [quality and retrieval checks](#quality-and-retrieval-checks) for the limits of the tested profiles.

If you often revisit several long documents on an otherwise idle GB10, try `./start.sh --context 1048576` after stopping the previous server. This raises the shared KV limit, not the per-request allocation. Keep the smaller default if capacity is tight. See the [historical long-history measurements](BENCHMARKS.md#long-document-histories-and-shared-kv).

For lower KV memory use, `KV_CACHE_FORMAT=nvfp4_4o6kv` with RadixArk and unpacked prefill needs a separate core. In the [0.7.5 comparison](BENCHMARKS.md#four-bit-kv-cache), four-bit KV reduced the reported full-context cache from 10.7 to 6.3 GiB but was slower on first reads. The 0.8.1 port has no GPU memory or latency measurements.

## Concurrent requests on one GB10

The default batch core has eight lanes. Choose `PARALLEL=1` for a dedicated single-request core or `2`–`8` to reduce queueing under load. More lanes can slow individual streams. They share the KV token budget. Stop the server before preparing a different core. For example, to keep the target's original precision with eight lanes:

```bash
export FLARE_PROFILE=dflash2 PARALLEL=8
scripts/prepare.sh
./start.sh --foreground
```

You can serve fewer active lanes than the prepared batch capacity, for example `./start.sh --parallel 4`. To increase capacity beyond that export, stop and prepare again with the larger `PARALLEL` value.

The default record is `$STATE_DIR/core-dflash2-mxfp8-dspine2-multi-vision8-0.8.1-r2-batch-packed-images2.path`. With `VISION_EMBEDDING_CACHE_ENTRIES=0` the batch record is `$STATE_DIR/core-dflash2-mxfp8-dspine2-0.8.1-r2-batch-packed-images2.path`. `--parallel 1` selects `$STATE_DIR/core-dflash2-mxfp8-dspine2-0.8.1-r2.path` without the automatic attachment cache, packed prefill, or a batch vision buffer. Every record includes the release and exporter generation. The default exporter tunes kernels in `$STATE_DIR/kernels-081-multi-vision-r2`, with or without the attachment cache. Set `PREPARE=0` to fail rather than export a missing core automatically.

For independent short text requests, set `PACKED_PREFILL=1` when preparing a batch core. The [0.7.5 packed-prefill trials](BENCHMARKS.md#packed-short-text) cover the queueing, quality, and latency tradeoffs. An explicit `PACKED_PREFILL=1` requires at least two lanes.

[.env.example](.env.example) sets the profile, lane count, and vision slots explicitly. Leave the drafter, packed prefill, and vision cache settings commented so they follow the profile and lane count. The following shows the effective batch defaults, not values to copy into `.env`.

```dotenv
FLARE_VERSION=0.8.1
FLARE_SCHEDULER_POLICY=balanced
SCHEDULER_COST_CACHE=0
FLARE_PROFILE=dflash2-mxfp8
PARALLEL=8
DFLASH_IMAGE_SLOTS=2
DFLASH_DRAFTER=dspine2
PACKED_PREFILL=1
VISION_MULTI_IMAGE=1
VISION_EMBEDDING_CACHE_ENTRIES=8
FLARE_VISION_PACK_PAIRS=0
```

The [combined eight-lane results](BENCHMARKS.md#combined-eight-lane-results) used Hyperflare 0.7.5. For the current profile, see the [r2 signed exports and concurrent coding trials](BENCHMARKS.md#fresh-r2-signed-cores). The [earlier 0.8.1 controls](BENCHMARKS.md#hyperflare-081-concurrent-coding-with-vision) used different kernel and recipe pins.

### Concurrent coding with occasional images

The default is **DSpine2, eight lanes and two vision slots**. The [fixed-work replay](BENCHMARKS.md#fixed-agentperf-coding-traces-with-intermittent-vision-r2) ran fastest with DSpine2 for both seven coding clients plus one image client and six plus two. With one image client, Dari answered the image pairs sooner at p95. For short, unrelated requests, compare `dari` and `prexon-v10`.

If simultaneous requests start with the same long message in [one private cache scope](#multiple-answers-to-one-prompt), try prefix waiting. Preview it with the server stopped:

```bash
PREFIX_COALESCE_MS=5000 ./start.sh --dry-run
```

Remove `--dry-run` to start. The wait setting changes only the runtime. **Leave waiting off for independent clients.** Never combine users' or projects' scopes to get more hits.

For [small, automatically checked repairs](BENCHMARKS.md#shorter-thinking-budget-in-a-shared-workspace), try `--effort high --thinking-budget 64 --max-tokens 1089` on the plain client. This sets a per-turn reasoning cap, not a recommendation to squeeze general coding work into 64 tokens. Compare 128 with `--max-tokens 1153` to keep the answer allowance unchanged. [Longer answers need more room](BENCHMARKS.md#serial-task-quality-and-answer-headroom-r2).

Keep `FLARE_SCHEDULER_POLICY=balanced` for multiple active agents. `interactive` can get the first token to a new caller sooner, but [the other streams paused more often](BENCHMARKS.md#cold-requests-arriving-while-four-clients-stream). Use the 4,096-token prefill chunk unless long reads dominate. At [8,192](BENCHMARKS.md#4096-versus-8192-prefill-matched-eight-lanes), explicitly set `VISION_MULTI_IMAGE=1 VISION_EMBEDDING_CACHE_ENTRIES=8` for both export and serving to retain the scoped cache.


### Faster follow-ups on long conversations

Keep the system instructions, tool definitions and earlier turns **unchanged**. Put per-request data such as an audit ID on the new user turn, and preserve that turn on the next call. Do not move permissions, safety instructions or other trusted rules into user content. Isolate conversations by user and trust scope.

The [historical append-only conversation test](BENCHMARKS.md#live-append-only-conversations) found that faster reuse did not guarantee more correct answers. Verify critical values independently. This method works with ordinary chat history without server-side response storage.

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

The clients move the definition a question names next to the question by default. On December 26, this layout cut the time for six cold dictionary edits from about 20.0 s to 16.0 s and for six cached follow-ups from about 12.8 s to 8.9 s. All 24 focused edits were exact; the original order missed one of its 24. See the [matched code test](BENCHMARKS.md#code-focus-with-real-source-selection).

```bash
python3 tools/smart_client.py --source example.py 'Explain normalize_price.'
python3 tools/smart_client.py --source example.py --focus example.py:12-34 \
  'Review this function.' --follow-up 'Return the corrected function only.'
python3 tools/smart_client.py --source example.py --focus none 'Summarize this file.'
```

With `--source`, `--focus` defaults to `auto`, which looks for one unambiguous named definition. When there is none, the request uses normal selection in the original order. `--focus none` always keeps the original order. A manual range must match a supplied path exactly, with 1-based inclusive lines. The focus is bounded to 120 lines and 8,000 characters. On the first request, the selected range comes last without duplicating lines or dropping required context. For `--follow-up`, the CLI rereads the files, uses the **initial question** to locate the current definition and appends just that excerpt. If the default finds no definition, follow-ups send the plain question. An explicit `--focus auto` instead fails before sending an ambiguous follow-up sequence. No repository walk, source execution or file writes are involved.

In Python, `chat.ask_sources({"example.py": text}, question)` and `Session.append_sources` also default to `focus="auto"` and return line citations. Pass `focus=None` to keep the original order. For an updated excerpt, pass the new source text and `excerpt_only=True`. Shorter is not always better: preserve the rest of the context when it may affect the answer.

### Automatic staging for different questions

If **one caller** asks several independent questions over the same long system message, the loopback gateway can wait for the first request to make the prefix reusable. It never combines questions or shares outputs. The [historical gateway trials](BENCHMARKS.md#staging-in-the-gateway) showed inconsistent reuse under load. Check actual reuse before relying on staging.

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

This sends chat `n=4`. It does not combine different questions or guarantee four distinct answers. The CLI prints choices in index order and reports total output usage once. Use `--stream` for a single answer instead. No custom server or re-export is needed if a suitable batch core is already available. The [eight-lane comparison](BENCHMARKS.md#one-prompt-or-several) ran on Hyperflare 0.7.5.

For **different** simultaneous questions over a long, identical system message, try bounded checkpoint waiting. Use a common private `--cache-session FILE` **only for agents authorized to share that context**. Keep different users and projects isolated. The [0.8.1 r2 controls](BENCHMARKS.md#real-checkout-and-paired-workload-holdout) found no comparable gain with separate salts. Disk caching is not required.

With an existing signed batch core, preview the dedicated runtime:

```bash
HOST=127.0.0.1 PREPARE=0 PREFIX_COALESCE_MS=5000 ./start.sh --dry-run
```

Check the `vision-coalesce` binary, core record, loopback bind and `--scheduler-prefix-coalesce-max-wait-ms 5000`. Remove `--dry-run` to serve. Five seconds is a ceiling, not a fixed delay. To go back, run `./stop.sh` and start with `PREFIX_COALESCE_MS=0`.

For a **same-binary benchmark**, set `FLARE_BIN` to the absolute `vision-coalesce` executable shown in the preview for **both** arms. Point `FLARE_TRUST_STORE` at the existing `trust.toml`, set `VISION_MULTI_IMAGE=1 VISION_EMBEDDING_CACHE_ENTRIES=8` for this core, and keep `SCHEDULER_COST_CACHE=0`. Compare `PREFIX_COALESCE_MS=0` with `5000` on fresh servers. Without the explicit override, changing the setting also changes the managed executable.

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


For edits that reproduce most of a block, put the **current source excerpt** close to the requested change. If earlier turns are cached, leave them intact and append just that excerpt. The [historical follow-up trial](BENCHMARKS.md#keeping-the-current-edit-close-to-the-question) measured a short dictionary edit, not whole-file rewrites. `bench_locality.py --cached` reports initial history cost separately.

### Concurrent media

A vision slot is one **request** containing images, not one frame or page. The default reserves two slots, so additional image-bearing requests queue. The [0.7.5 two-slot comparison](BENCHMARKS.md#two-vision-slots-matched-to-the-previous-mixed-release-run) predates the automatic attachment cache. The [slot trials](BENCHMARKS.md#replication-and-capacity-choice) found that more slots did not reliably improve mixed workloads.

If only one image request should run at a time, set `DFLASH_IMAGE_SLOTS=1`. Changing slots requires a different batch export; use the same settings for preparation and launch. More slots do not speed up a single request with multiple pictures. The [concurrent coding tests](#concurrent-coding-with-occasional-images) kept two slots even when only one client sent images.

## Benchmarks: Hyperflare vs TensorFold

### December 26 benchmarks on 0.7.11

On December 26 we ran the [full suite](BENCHMARKS.md#full-suite-on-the-0711-default) twice on the installed default: the managed 0.7.11 exporter and patched 0.7.11 runtime, the signed Unbound v1.4 + Dari `dflash2-mxfp8` core, eight lanes, two image slots and 393,216 KV tokens. The [rerun](BENCHMARKS.md#full-suite-with-chunk-end-checkpoints-and-code-focus) added [chunk-end checkpoints (PR #1352)](BENCHMARKS.md#chunk-end-checkpoints-pr-1352) to the runtime and made `--focus auto` the client default. The host ran Ubuntu 26.04 with driver 620.73.04 and the 64 KiB-page kernel. Each benchmark used a fresh server, and no request failed in any panel of either run. The right column is the [same suite on December 24](BENCHMARKS.md#full-suite-after-the-host-update), which served a 0.7.9 export on the patched 0.7.10 runtime on the same host. The runs were not paired.

| Measurement | December 26 rerun, 0.7.11 with #1352 | December 26, 0.7.11 | December 24, 0.7.10 |
|---|---|---|---|
| Single-request code / chat decode (`bench.py`, three servers) | 113.5 / 77.6 tok/s | 120.5 / 78.9 tok/s | 116.6 / 76.4 tok/s |
| Uncached prefill and first token at 50,320 tokens | 6,833 tok/s, 7.38 s | 6,630 tok/s, 7.60 s | 6,574 tok/s, 7.67 s |
| Cold first token at 128K / 256K / 980K tokens (1M server) | 19.87 / 43.42 / 250.84 s, 30/30 facts | 19.83 / 43.38 / 250.96 s, 30/30 facts | 20.46 / 44.50 / 256.08 s, 30/30 facts |
| Cold mixed coding and prose, 1 / 8 clients | 113.2 / 355.5 tok/s | 113.0 / 353.8 tok/s | 108.2 / 352.5 tok/s |
| 504-request mixed media panel | 359/360 and 359/360 exact | 360/360 and 358/360 exact | 357/360 and 359/360 exact |
| 8-client media burst | 1,530/1,536 graded, 25.51 req/s | 1,524/1,536 graded, 25.40 req/s | 1,526/1,536 graded, 24.90 req/s |
| AA AgentPerf 168-turn replay | 301.83 s, 168/168 turns | 278.14 s, 168/168 turns | 321.59 s, 168/168 turns |

The rerun matched the first December 26 run. Its 1- and 8-client rates, media burst and long-context first tokens changed by 0.5% or less, and its cold-mix wall rose by 1.8% with overlapping ranges. Three rows looked worse: `bench.py` code decode (−5.8%), the cold-mix exact score (45–48 of 60, all from the edit task, against 49 in every pass of the first run) and the scheduler's newcomer first token (+6.2%). Eight more servers then ran the [two runtimes in alternation](BENCHMARKS.md#alternating-checks-of-the-runtime). The code-decode and scheduler drops did not reproduce: code decode was 2.0% higher with #1352 and the newcomer first token was identical. The edit task scored 10/60 with #1352 against 14/60 without it. That gap is not significant at four servers per arm (Fisher p = 0.49), but so few servers cannot rule out a small drop. The AA row (+8.6%) is one replay of identical work.

Against December 24, most rates are 2–5% higher. The same 0.7.11 build, measured on December 25, differs from the first December 26 run by 2–6% on several rows. The differences are therefore within the drift between sessions and are not attributed to the release. On this host, one AA replay cannot show a change under about 15%, so neither the 278.14 s nor the 301.83 s row establishes a change.

With reasoning off, a first [paired check](BENCHMARKS.md#repair-loop-with-reasoning-off) of the repair loop solved 70.0% on 0.7.11 against 77.1% for the 0.7.9 export on the 0.7.10 runtime. A [crossover of both runtimes with both cores](BENCHMARKS.md#runtime-and-core-crossover) did not reproduce the drop: the 0.7.11 pair solved 73.3% and the previous pair 69.4%, over 180 attempts each. Neither the runtime nor the core lowered the solve rate. We read the first check as run-to-run variation in two cases, not as a regression.

The five recipe PRs merged upstream since the previous pin `92d9f7f3` (#662, #671, #673, #674 and #683: L2 cache hints and a vocabulary-sampling reduction) [tied a same-pins re-export](BENCHMARKS.md#upstream-recipe-prs-on-the-new-host) on every panel. The 0.7.10 setup kept its recipe pin and existing core at the time. The matched 0.7.11 exporter and runtime were [compared with that pair](BENCHMARKS.md#hyperflare-0711-for-the-exporter-and-the-runtime) afterwards, in three interleaved passes.

The remaining tables cover historical comparisons on Hyperflare 0.7.5, including the December 16 single-lane profiles and separate batch trials. They are not results for 0.7.11 and are not directly comparable with the December 26 results.

### Choosing a profile on DGX Spark

- **Structured output:** The largest 0.7.5 gain was [strict JSON on MXFP8](#strict-json-and-tool-calls). Median request time fell from 1.51 s to 0.57 s. Ordinary code and chat results varied by seed.
- **Long prompts:** `dflash2` led at four of six input lengths. At 219,980 tokens, the first token arrived in 36.05 s, versus 35.82 s in the previous Hyperflare run and 72.34 s on TensorFold.
- **Single-client generation:** `dflash2-mxfp8` led on both code and chat in the five-request 0.7.5 test. It generated code 16.8% faster and chat 12.4% faster than historical TensorFold.

The December 16 run used [Hyperflare 0.7.5](https://github.com/NVIDIA/hyperflare-inference/tree/395a4a2185b16318098862e7cdcdc34799d68de8) and [recipe `8b3f1bcc`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/tree/8b3f1bccb15081df973e6d62da1f382de5937c57) with both Qwen4 patches. All six signed cores were freshly exported on one GB10 (driver 580.196.07) with the same Unbound checkpoint, 4,096-token prefill chunks and vision enabled. Thinking was off; shared KV was 262,144 tokens unless noted. For matched benchmarks only, we added `--no-scheduler-cost-cache` to prevent 0.7.5 from restoring graph timings across launches. This does not disable prompt caching.

**Previous** means the full [Qwen4 run at `529366a`](https://github.com/Actu4l-Human/Qwen4-hyperflare/commit/529366aa6ad6cb959b492bfcbf774060a2275596) using [Hyperflare `15547d84`](https://github.com/NVIDIA/hyperflare-inference/tree/15547d84c9c1b04e965df2614c223a0ed7325a37) and [recipe `5a1ca6be`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/tree/5a1ca6bee48c90defa069d3fa1f6174e891640fc). The comparison measures the runtime and export together. **TensorFold v1.4.2 (build `74b1eb92f852`) was not rerun.**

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

This comparison ran 0.7.5 and the previous pin on the same GB10 with their respective single-lane MXFP8 cores. Each test used 16 matched, uncached inventory-extraction requests after warm-up, with thinking off, temperature 0.7, top-p 0.95, top-k 20, and a 320-token cap. Every answer had to reproduce ten fields with the right types and values. No generated tool call was executed.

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

To run the same repeated-prompt workload on another release, run this against a fresh eight-lane server for each profile:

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
| `QWEN4_TARGET`, `PLE_DTYPE` | `unbound` (default), `unbound-v2`, and `nvidia` use FP8 tables. `eidonix` uses its native NVFP4 table. `chiseled`, `swift`, `mako-pro`, `mako-speed`, `qwen`, `unbound-bf16`, `omp`, `pi`, `kaio`, and `super` default to BF16 tables and select the `native` exporter. Set `PLE_DTYPE=fp8` on one of those targets to select `multi-vision` instead, unless another recipe variant applies. See [target and conversion notes](#alternative-checkpoints-and-prefill). |
| `QWEN4_EXPERIMENT` | `stock` (default), `sorted-head`, or `compact-verify`. Each [nondefault experiment](#experimental-native-builds) needs its own managed exporter and core record. Unset `IGNITION_BIN` and `FLARE_CORE`. |
| `DFLASH_DRAFT_SCALE` | Unset by default. Set `1.00`, `1.05`, `1.10`, `1.15`, or `1.20` to select the adaptive-draft exporter and compile a proposal scale without changing target sampling. |
| `FLARE_VERSION` | Unset or empty selects the latest pin. This checkout accepts only `0.8.1`. The exporter, runtime, and core record use the same [selected release](#hyperflare-release-selection). |
| `FLARE_SCHEDULER_POLICY` | `balanced` (default), `interactive`, or `throughput`. Runtime only. |
| `TARGET_HEAD_QUANTIZATION` | Unset by default. `bf12` selects `exporter-0.8.1-bf12-r2` for the target vocabulary projection on Unbound with `dflash2` or `dflash2-mxfp8` and FP8 KV. With the attachment cache it requires `dflash2-mxfp8` and Dari. Unset `IGNITION_BIN`. |
| `PARALLEL`, `--parallel` | 8 on `dflash2-mxfp8`, 1 otherwise. Range 1–8. To increase beyond the prepared capacity, stop and re-export with the larger value. |
| `DFLASH_IMAGE_SLOTS` | 2 on MXFP8 DFlash2 batches, 1 on other batches. Range 1 through `PARALLEL`. Selects an export, not a runtime override. |
| `CONTEXT`, `--context` | 393216 **shared** KV tokens (`--kv-cache-limit`), not a per-request allocation. Actual capacity depends on the prepared core and free memory. A lower limit such as 262144 uses less KV memory. |
| `FLARE_CORE`, `--core` | Absolute path to a primary `.safetensors` file exported with the selected release. Bypasses the local export record and disables automatic attachment-cache selection. |
| `FLARE_PUBLISHER_KEYS` | Optional public publisher profile for `flare inspect` and `flare run`. |
| `FLARE_TRUST_STORE` | Defaults to `$STATE_DIR/trust.toml` for the managed runtime, Flare's account default for a custom `FLARE_BIN`. Does not grant new approvals. |
| `FLARE_PROFILE` | `dflash2-mxfp8` (default, all eligible target projections), `mtp` (lower memory), `dflash2` (original target precision), `dflash2-head` (MXFP8 target head only), or `tether-mxfp8` (experimental Tether). |
| `DFLASH_DRAFTER` | `dspine2` for standard managed Unbound v1.4 `dflash2-mxfp8` with FP8 KV. Other targets and incompatible exporter variants keep `dari` on that profile with FP8 KV. Other DFlash2 profiles and four-bit KV default to `radixark`. Alternatives: `agent-v1`, `agent-v2`, `agent-v3`, `agent-merge`, `quant-mind`, `blackwellboy`, and `incoai`. `kyoko`, `prexon`, `prexon-v10` and `psionic` require Unbound `dflash2-mxfp8` and their own exporter variant. They support the attachment cache but not BF12. Changing drafters requires a separate export. |
| `DFLASH_HYBRID`, `DFLASH_CUTOFF_MODEL` | `off`, `copy`, `learned` or `both`. The last two require calibrated numeric coefficients. Each fit and mode selects its own signed export. |
| `FLARE_QWEN4_DRAFT_TRACE` | Unset by default. Use a unique 1–64 character run ID (letters, digits, `.`, `-`, `_`) on a private calibration process. Requires the [hybrid runtime](#experimental-native-builds) and a dedicated trace export. |
| `FLARE_QWEN4_GDN_REPLAY` | `0` by default. `1` selects the [experimental deferred-update graph](BENCHMARKS.md#recurrent-state-isolated-gpu-comparison). |
| `VISION_EMBEDDING_CACHE_ENTRIES` | Eight GPU entries on the [eligible managed batch profile](#reuse-images-in-a-private-session), otherwise `0`. `0` opts out. An explicit positive count (1–32) requires `VISION_MULTI_IMAGE=1`. |
| `VISION_MULTI_IMAGE`, `FLARE_VISION_PACK_PAIRS` | Leave unset for automatic per-attachment caching. To request it explicitly, set `VISION_MULTI_IMAGE=1` with a positive entry count. `VISION_MULTI_IMAGE=0` opts out. `FLARE_VISION_PACK_PAIRS=1` enables experimental pair packing on a matching attachment-cache core. |
| `PREFILL_CHUNK_SIZE` | DFlash2 export: `4096` (default) or `8192`. `512` is a numerical reference for `dflash2` with one lane and FP8 KV. This is the prompt work per step, not the context budget. |
| `B12X_DYNAMIC_DETERMINISTIC_OUTPUT` | DFlash2 export: `0` (default) or `1` for deterministic dynamic MoE reductions. Not a guarantee of repeatable text. |
| `PACKED_PREFILL` | On for `dflash2-mxfp8` batches with FP8 KV, off otherwise. `1` requires batch preparation. `0` disables it. Packs short text up to 128 tokens per request. Long and image prompts use the normal path. |
| `KV_CACHE_FORMAT` | `fp8` (default). `nvfp4_4o6kv` uses the experimental `nvfp4-kv` exporter and a separate core. Requires a DFlash2 profile with RadixArk and no packed prefill. |
| `PREFIX_CACHE_DISK_GIB`, `PREFIX_CACHE_MAX_AGE_SECONDS` | Disk disabled at `0`; 1–1024 GiB on trusted loopback. Age 1–604800 seconds, default 3600. [Privacy and session lifetime](#reuse-a-private-prefix-across-restarts). |
| `PREFIX_COALESCE_MS` | `0` (off). `1`–`15000` ms selects the [managed coalescing build](#experimental-native-builds) on at least two lanes. A custom `FLARE_BIN` must support the corresponding wait flag. |
| `SCHEDULER_COST_CACHE` | `0` (default) skips saved scheduler timing reads and writes. Set `1` to enable them. GPU prompt reuse is unaffected. |
| `FLARE_BIN`, `IGNITION_BIN` | Unset uses the pinned project-local tools. An override must be a build of the selected release and disables automatic attachment-cache selection. A custom exporter needs `hf` beside it or on `PATH` for downloads. BF12, the attachment cache, sorted-head, and compact-verify require the managed exporter. |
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

# Eight lanes: one image session per burst, seven tool-using repair sessions.
python3 model/tools/bench_parallel_repair.py --images 1 --seed 61937 --receipt work/parallel-repair.json
# Compare high effort at 64 and 128 thinking tokens per repair turn, same image work.
for cap in 64 128; do
  python3 model/tools/bench_parallel_repair.py --images 1 --seed 61937 --effort high \
    --thinking-budget "$cap" --receipt "work/parallel-high-$cap.json"
done
# A common synthetic file list, private to each burst. Compare with --workspace isolated.
python3 model/tools/bench_parallel_repair.py --workspace shared --calibrate \
  --images 1 --effort high --thinking-budget 64 --seed 61945 --receipt work/parallel-workspace.json
# Two fixed waves: required calls and history-based edits alongside two questions per image.
python3 model/tools/bench_coding_vision.py --url http://127.0.0.1:8888 \
  --images 1 --reps 4 --seed 61937 --receipt work/coding-vision.json
# Run the same eight downloaded traces concurrently instead of serially.
python3 model/tools/bench_concurrent_traces.py --seed 4321 --receipt work/parallel-traces.json
# Preserve all 168 turns and the same output quota, with one or two image clients.
python3 model/tools/bench_trace_vision.py --images 1 --seed 4321 --receipt work/trace-vision1.json
python3 model/tools/bench_trace_vision.py --images 2 --seed 4321 --receipt work/trace-vision2.json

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
# Compare stateless and stored history on Flare with Responses storage.
python3 tools/bench_responses.py --receipt work/responses.json
```

[AA AgentPerf Local](https://github.com/ArtificialAnalysis/aa-agentperf-local/tree/f1530bbdfdc16dba58de0abe0ef8cba95b1a840d) replay measures fixed-output serving performance, not a canonical score. It sends the public recorded conversation and tool definitions, never executes tools and never uploads results. Use the same `--cache-namespace` (32 digits) on **separate fresh servers** for identical prompt tokens. The task harness instead counts the time spent on wrong answers, refusals and failures in seconds per correct answer. It grades restricted expressions over hidden inputs without executing generated Python. Use the exporter's Python and add `--tokenizer /path/to/tokenizer.json` for separately labeled, locally re-encoded visible-text counts.

`bench_trace_vision.py` needs a dedicated, unauthenticated eight-lane loopback server with image caching. It schedules 12 pairs per image client at fixed coding turns. It reports 30,883 coding tokens divided by the elapsed time of **all** clients, not the number of solved tasks. Check `usable`, `image_correct`, `pair_p95_s` and `all_active_s` together. An image can be graded wrong even when the timing is valid. See [the mixed trace method](BENCHMARKS.md#fixed-output-coding-traffic-with-image-arrivals).

`bench_repair_loop.py` uses the same 12 functional repairs, but lets the model decide when to read an in-memory spec, source or example diagnostic. The limit is six turns and eight served calls. Compare matched case/seed pairs and count failed attempts. The time and tool calls per success include work on misses. It does not run generated code, access a repository or reproduce SWE-bench, Terminal-Bench or a live OMP session.

For concurrent coding, compare `summary.repairs_per_minute`, total successes and p95 repair latency from `bench_parallel_repair.py`. Check `summary.usable` and the exact image grades before ranking results. `--images 0`, `1` or `2` replaces that many repair clients in each burst. Each image client asks about the same attachment twice. With one image client, 12 cases rotate through seven repair lanes: 84 attempts, not 84 distinct problems.

- Repairs default to `--effort off` and a 1,024-token limit per turn. `low`, `high` and `xhigh` add a reasoning allowance (default 2,048 tokens) and one token to close reasoning. The image questions always run without reasoning.
- `--workspace isolated` and `--workspace shared` prepend the same 512-entry synthetic manifest without accessing your files. Only `shared` lets repair clients reuse the prefix within one burst. Images, other bursts and calibration always use independent scopes. `--calibrate` warms graph timings on unrelated prompts outside the measured bursts. Compare the physical prefill counters in `bursts[].server_counter_deltas` as well as wall time. Do not share a cache namespace across trust boundaries.

`bench_coding_vision.py` uses prerecorded follow-up histories instead of an adaptive repair loop. Its exit code 1 means at least one wrong answer, 2 means the timing is unusable or the test could not run. `bench_concurrent_traces.py` reports the time all eight clients overlapped and their average concurrency; a client that finishes early is not replaced.

`bench_agents.py` stops on a failed request by default. `--continue-on-error` keeps going **without retrying** and still exits 2 on failure. To finish an interrupted replay, keep the seed and case count, pass `--skip-turns N` where `N` is the number of rows already attempted (including failures), and choose a fresh receipt. Count each attempted turn once. Do not compare latency as if the interrupted run were continuous.

For a [numerical control](BENCHMARKS.md#numerical-controls), start a dedicated Unbound server with the settings below. For the 4,096-row comparison, change only `PREFILL_CHUNK_SIZE`. Each export gets a different core record.

```bash
FLARE_PROFILE=dflash2 DFLASH_DRAFTER=dari PARALLEL=1 DFLASH_IMAGE_SLOTS=1 \
  PACKED_PREFILL=0 B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1 PREFILL_CHUNK_SIZE=512 \
  ./start.sh --dry-run
```

Use `python3 tools/bench_fidelity.py capture --help` to capture cold raw prefixes on one server at a time. `--panel prefill` selects 96 prompts over 512 tokens. Run `python3 tools/bench_fidelity.py compare reference.json candidate.json` on the resulting files. Captures record the checkpoint and tokenizer you supply; the comparison checks those identifiers and the actual prompt token IDs. Shared-token-plus-other KL is a lower bound, **not** full-vocabulary KL or absolute task accuracy.

For a running server, `python3 tools/bench.py` reads Hyperflare's final streaming `timings` and OpenAI `usage` fields. Use `DECODE_ONLY=1 python3 tools/bench.py` to skip the large prefill prompts. Use a Flare build with request timings; older builds may omit them.

For matched sampling, use `python3 tools/bench.py --seed 8321` or `python3 tools/bench_streams.py http://127.0.0.1:8888 --seed 8321`. Both disable thinking and report the requested settings separately from the server's advertised sampling limits. A successful response does not prove the server used the requested temperature. TTFT starts at the request and ends at the first streamed content or reasoning text. Prefill throughput is based on uncached tokens; the streams tool reports the median of individual rates, not the ratio of two medians.

### Maintain the launcher and Qwen4 files

This repository owns [model/](model/), `README.md`, `BENCHMARKS.md`, `AGENTS.md` and `.env.example`. [template.json](template.json) lists the shared files from `Actu4l-Human/hyperflare-template`. Change those files in the template, then sync them here. Do not edit the shared files or [template.lock](template.lock) by hand.

- [scripts/config.sh](scripts/config.sh) reads `.env` as literal data and accepts extra keys from [model/env-keys.txt](model/env-keys.txt). [model/config.sh](model/config.sh) selects the target, drafter, profile, exporter variant and core records.
- [scripts/prepare.sh](scripts/prepare.sh) runs the export. [model/prepare.sh](model/prepare.sh) supplies Qwen4 checkpoint checks, export options and kernel cache selection.
- `start.sh` and `stop.sh` call [tools/service.py](tools/service.py). [model/launch.py](model/launch.py) supplies Qwen4 runtime flags and compatibility checks.

To sync from a sibling template checkout, start with clean, committed shared files and `template.lock`:

```bash
python3 tools/template_sync.py verify
python3 tools/template_sync.py update --from ../hyperflare-template --ref main
git status --short
git diff
```

Review new files as well as the diff. Sync leaves `model/` and the four root documents alone. Update `inputs` in [model/stack.json](model/stack.json) for any reviewed patch or dependency lock changes. Put Qwen4 patches in `model/patches/`. If a published exporter patch stack changes, give it a new name in `exporter.variants` and select it in `model/config.sh`. The installer reuses existing variants with a matching dependency lock. Run the checks below and commit the shared changes and `template.lock` together.

### CPU checks

The [offline workflow](.github/workflows/offline.yml) runs three jobs:

- `verify` runs `scripts/check-offline.sh` for Bash syntax, Python tests in `tools/` and `model/tests/`, the standalone benchmark-statistics check, manifest digests and the template lock. It also installs the optional media dependencies and tests the isolated workers. The launcher tests exercise local HTTP processes, not CUDA inference.
- `patches` runs [the patch stack check](#hyperflare-release-selection) on every pinned release.
- `model` runs [model/ci.sh](model/ci.sh) to apply the base and multi-vision patches to a disposable checkout of the pinned recipes. [model/scripts/check-recipe.py](model/scripts/check-recipe.py) runs the embedded numerical regressions with CPU PyTorch without importing GPU-only recipe modules.

These jobs do not test checkpoint loading, CUDA graph capture, or GPU serving.

### Manual GB10 gate for pin changes

With the default managed exporter installed and the GB10 idle, run the preparation, draft-head and recurrent-state recovery tests. Install pytest outside the frozen environment. `model/check-cuda.sh` checks the CPU preparation interface in a temporary copy of Recipes, then builds a temporary `heliopause` extension with the `qualification` feature because the production extension does not expose the raw graph replay worker. It uses the managed Rust compiler and its populated Cargo cache.

```bash
python3 -m pip install --target work/test-deps --only-binary=:all: 'pytest==9.2.0'
PYTHONPATH="$PWD/work/test-deps" model/check-cuda.sh
```

For the DSpine2 tests, use the pinned `--draft-checkpoint` directory from `DRY_RUN=1 scripts/prepare.sh` with the default profile. Set `FLARE_DSPINE2_SNAPSHOT` for this test only. Without it, the three checkpoint tests skip. The interpreter exercises CPU tensors; the separate compiler test lowers the proposal and endpoint writes for SM121. Neither replaces serving the signed core.

```bash
dsp="$PWD/work/tools/exporter-0.8.1-dspine2-r2"
export PYTHONPATH="$PWD/work/test-deps"
(cd "$dsp/recipes" && CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 \
  FLARE_DSPINE2_SNAPSHOT=/path/to/pinned/snapshot \
  "$dsp/venv/bin/python" -B -m pytest -p no:cacheprovider -q tests/recipes/test_qwen4_dspine2_*.py)
```

Before promoting a change to the exporter/server commit, recipe commit, lock or patch, keep the previous checkout, tools and both signed cores (including companions and public profiles) intact. Record the candidate and previous source pins, lock and patch digests, and GB10 driver/CUDA versions. Compare the package selections from the frozen lock in two fresh tool checkouts on the same platform before qualifying the candidate.

On an idle GB10, use a separate checkout and a fresh private `STATE_DIR` so managed export cannot reuse previous cores. For a manual installation, also configure an empty Ignition `paths.core_cache`. Use the candidate's matching Ignition and Flare and leave `FLARE_CORE` unset in both the shell and `.env`. Run these steps first with `FLARE_PROFILE=mtp`, then with `FLARE_PROFILE=dflash2`, with `PARALLEL=1` for both:

1. Run `scripts/prepare.sh` and confirm a new signed core was exported. Inspect the primary file and confirm the expected checkpoint, publisher and profile before approving trust.
2. Start with `PREPARE=0 ./start.sh --foreground` and wait for readiness. Check the model list and a known text completion (including streaming), then run `python3 tools/visioncheck.py` and confirm that the colors match their shapes. Stop the server before switching profiles.
3. Promote only after both profiles pass export, readiness, text and vision checks, and the device tests above pass. Record the results with the candidate pins; CPU CI and benchmark timings alone are not qualification.

If qualification fails, keep the previous pins. To roll back after deployment, stop the candidate, restore the previous checkout, recipe patch and frozen lock as a set, and start with the previous Flare binary and the corresponding previous signed core (`FLARE_CORE`, or the previous profile's state directory). Set `PREPARE=0` to prevent an unintended re-export. Do not reuse candidate state or cores for rollback.

Hyperflare is a research runtime. TensorFold's Docker build, patch stack, qualification scripts, DFlash2 presets and benchmark results do not carry over. Use the [Hyperflare DFlash2 profile](#single-lane-gb10-performance-profile) described above. Specialist tools that depend on TensorFold-only endpoints or counters may not work. For supported requests see [Hyperflare's API](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/api.md).

The MIT license covers this project's own code. Hyperflare, its dependencies and model weights have separate terms. When serving Unbound, hosted services, APIs and products must credit [Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) wherever the model is listed or described. Review the terms of the selected target and drafter before use or distribution.
