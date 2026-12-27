# Qwen4 Hyperflare: media and serving experiments

Sections recorded on Hyperflare 0.7.5 through 0.7.10 keep their original commands and settings. Exporters, settings, patches and lab tools that have since been removed are linked at [the last commit that shipped them](https://github.com/Actu4l-Human/Qwen4-hyperflare/tree/b3be7d0e4719002b62db2ca06085880ae69a81cb); check out that commit to reproduce those sections.

## Draft, serving and model experiments on GB10

The managed default builds its Ignition exporter and its patched Flare runtime from one release, Hyperflare 0.7.11, and serves Unbound with Dari, eight lanes, two image slots, eight attachment cache entries and 393,216 shared KV tokens. Pair packing stays off. The December trials found different winners depending on what repeats:

- **Multi-turn reasoning:** the [0.7.9 default](#hyperflare-079-on-gb10) reused 99.96% of the prefix after removing prior reasoning, versus 0% on the 0.7.7 control. This was one run per configuration. Repeated cold requests showed no clear overall speedup.
- **Repeated screenshots or scans in one trusted session:** the [cache-only arm](#independent-attachment-replay-and-eligible-pairs) took 7.24% less time than the previous stock 0.7.5 default over 1,008 mixed requests; p95 first-token latency fell from 4.33 to 3.74 seconds. The [managed setup](README.md#reuse-images-in-a-private-session) builds the pinned patched 0.7.9 runtime and prepares a separate signed core. Requests without an explicit private scope do not read or fill this cache.
- **Coding-agent sessions:** on the previous uncached core, the [agent preset](README.md#opt-in-agent-runtime) saved 6.76% on the repository turns but was effectively tied across the full [fixed-output replay](#fixed-output-agent-replay). The separately calibrated 1.10 draft scale, PDL and BF12 target head remain opt-in or un-promoted.
- **Short videos:** [native temporal pairs](#temporal-frame-pairs-versus-labelled-stills) halved visual tokens on the tested clips. They use a different representation; this is not a transparent image-cache optimization.
- **One long message edited near its end:** the [upstream runtime fixes](#upstream-runtime-fixes-on-the-079-default) reused 99.7% of a ~29,850-token message on the third variant and answered in 0.11–0.15 s instead of 4.72–4.78 s. The second variant paid 1–4% more. Cold mixed traffic showed no established change. [Chunk-end checkpoints (PR #1352)](#chunk-end-checkpoints-pr-1352) let 6 of 18 first edits with a short tail reuse the message, answering in 0.08–0.17 s instead of 1.9–3.2 s, with no measurable cost elsewhere. They are in the managed runtime.
- **Long prompts with a reasoning budget:** [393,216 shared KV tokens](#shared-kv-capacity) halved one 256K request's time and finished five mixed rounds 19.8% sooner than 262,144, at the cost of 1.3 GiB and slower short replies inside heavy long-prompt bursts.
- **Long edits:** [placing the source close to the question](#does-the-faster-index-reduce-application-wait) influenced decode more than the new index kernels. The [retrieval experiments](#retrieving-distant-pages-for-dari), [event-driven prefill](#event-driven-prefill-with-a-second-arrival) and [training pilot](#can-we-adapt-dari-to-unbound) are separate experiments, **not** features of the signed server.
- **Shipped default:** the [full suite on the 0.7.11 default](#full-suite-on-the-0711-default) completed every panel without a failed request. Its speed differences from the December 24 suite on 0.7.10 are within the 2–6% that one build shows between sessions, and the lower 8-client rate of the matched pair did not recur. With reasoning off, a [paired check](#repair-loop-with-reasoning-off) of the repair loop solved 70.0% of 240 attempts against 77.1% on the previous pair, but a [runtime and core crossover](#runtime-and-core-crossover) did not reproduce the drop. The [rerun with #1352 and the code-focus default](#full-suite-with-chunk-end-checkpoints-and-code-focus) matched the first run. Its lower cold-mix edit score was not significant over eight alternating servers, which are too few to rule out a small drop.
- **Upstream recipe PRs on the new host:** [five recipe PRs](#upstream-recipe-prs-on-the-new-host) tied a same-pins re-export on every panel; the one-run AA gap did not survive eight alternating repeats. Not applied.
- **Drafter choice:** [Prexon](#drafters-hugepages-and-three-upstream-changes) decoded tool calls 3–6% and edit replays 13–19% faster than Dari over six passes, and its one export prefilled prompts of 12,606 tokens and more 3–5% slower. It is opt-in (`DFLASH_DRAFTER=prexon`); Dari stays the default. Psionic took 9–11% more time per output token.
- **Hugepages, a scheduler recheck, overlap schedules and newer kernels:** 2 MiB hugepages for the embedding table, upstream runtime PR #1416, recipes PR #713 and FlashInfer `4c58f170` each [tied their control](#drafters-hugepages-and-three-upstream-changes). None is applied.
- **Exporter and runtime on one release:** the [matched 0.7.11 pair](#hyperflare-0711-for-the-exporter-and-the-runtime) showed no measurable difference from the 0.7.9 export on the 0.7.10 runtime on the cold mix over three passes. Its 8-client rate was 3–5% lower and its edit decode 4% higher; we did not separate the release from that export's fresh kernel tuning. It is the default so that both halves come from one revision, not for speed.
- **Unbound v2.0:** [not a replacement for v1.4](#unbound-v20-against-v14). With thinking on it reasoned longer: 27% more completion tokens on the xhigh repair loops and more cap hits at the 1,024-token public budget. It solved fewer public cases in the paired run, but later v1.4 passes scored as low, so that gap is within run-to-run noise. It was not consistently faster.
- **Target choice:** [the checkpoint and adapter comparison](#checkpoints-and-coding-adapters-under-matched-workloads) found isolated improvements, not a consistent replacement. In particular, do not confuse faster generation with less time per successful repair.

Unless stated otherwise, the historical control is the signed uncached core from `971abc1` on stock Flare 0.7.5: Unbound v1.4 NVFP4, Dari Agent, seven proposals, MXFP8 projections, FP8 KV, packed 4,096-token prefill, eight lanes, two image slots and 262,144 tokens of total KV capacity. In earlier tables, “default” denotes the configuration at the time of the measurement, not the new cached deployment. We turned off saved scheduler timings on all arms. Runtime-only patches use Flare 0.7.7 and a separate unmodified 0.7.7 comparison. We measured startup separately, used one GPU exclusively, and did not combine the changes unless explicitly indicated.

The cold mixture is `model/tools/bench_draft_mix.py --split benchmark --receipt FILE`. It has 24 synchronized bursts at 1/2/4/8 clients, with 15 requests each for Python rewrites, configuration rewrites, tool calls, replayed edits, code and prose. Only the first four workloads have exact grades. Separate salts prevent prompt reuse. **A rate increase does not necessarily mean less waiting.** `model/tools/compare_draft_mix.py` checks matched prompts, token counts, ordering, seeds, sampling and cache use. Its interval for time per output token resamples paired bursts 2,000 times, not correlated requests within a burst. It cannot account for run-order drift. Lengths vary with sampled outputs, and the original dynamic MoE kernels are not a deterministic reference.

### Running a signed comparison

Use a private loopback server with [the launch settings for the selected experiment](README.md#experimental-native-builds), two image slots and `SCHEDULER_COST_CACHE=0`. Clear manual runtime, core, pairing and `DFLASH_ALPHA` overrides. For the uncached controls set `VISION_EMBEDDING_CACHE_ENTRIES=0` and run `FLARE_VERSION=0.7.5 ./start.sh --preset default` or `FLARE_VERSION=0.7.7 ./start.sh --preset agent`. Leave version and cache overrides unset for the managed default. Use a fresh server and receipt directory for each configuration. Keep the workload, case order and sampling seeds fixed. Timing excludes server startup and export.

```bash
run=$(mktemp -d work/comparison.XXXXXXXX)
url=http://127.0.0.1:8888
export API_URL=$url
python3 -B tools/bench_draft_mix.py --split benchmark --receipt "$run/mix.json"
for seed in 61937 71863; do
  python3 -B tools/bench_agents.py --url "$url" --metrics --seed "$seed" --cases 16 \
    --continue-on-error --receipt "$run/tools-$seed.json"
done
for seed in 61937 71863; do
  python3 -B tools/bench_repair_loop.py --url "$url" --effort xhigh --seed "$seed" \
    --receipt "$run/loop-$seed.json"
done
work/media/bin/python -B tools/bench_mixed.py --panel screen --shared-namespace --receipt "$run/screen.json"
```

For models, repeat the `bench_agents` loop with `--auto-tools` and new filenames just before the repairs. After xhigh, repeat the first repair seed at `high`, `low` and `off`; each non-off run uses a 2,048-token thinking cap and every turn has a 3,072-token total limit. Run one-shot `bench_tasks.py --suite repairs --tiers off,high --max-tokens 1536 --high-budget 1024` and `bench_locality.py --assembled --reps 6 --seed 19649` (then with `--cached`) before the screen. After the screen, run `bench_tasks.py --public work/academic --tiers off,high --max-tokens 1536 --high-budget 1024` on the [verified subsets](README.md#verification-and-compatibility). Use `--url "$url" --seed 61937 --reps 1` for both `bench_tasks.py` invocations, a new `--receipt FILE` for each command and the matching `--tokenizer` if re-encoding text. Do not execute any model-produced code. A grade miss is a measured outcome, not grounds for a retry. An incomplete panel is not used to estimate aggregate throughput.

### Hyperflare 0.7.9 on GB10

The December 22 and 23 comparison used one GB10, driver `580.196.07`, balanced scheduling and `SCHEDULER_COST_CACHE=0`. All five configurations used Unbound with Dari, `dflash2-mxfp8`, eight lanes, two image slots, packed prefill and a shared 262,144-token KV budget. All passed `visioncheck.py` and its `--tokens` check with 64 image tokens.

| Configuration | Change |
|---|---|
| Control | Flare 0.7.7 with the existing signed core |
| Runtime only | Patched Flare 0.7.9 with attachment caching and turn retention, same control core |
| **New default** | Patched runtime with a fresh [Ignition 0.7.9 export](README.md#prepare-from-the-pinned-checkpoint), `--no-gpu-kv-codec`, recipes `92d9f7f3` and FlashInfer `040a51d9` |
| Adaptive | New default plus recipes PR 641, FlashInfer PR 539, draft scale `1.10` and a `v2` cutoff fitted on 0.7.5 |
| BF12 | New default with `TARGET_HEAD_QUANTIZATION=bf12` instead of the MXFP8 target head |

#### Multi-turn reuse

Each configuration ran once with eight unrelated cold requests between user turns. Loop time and prefill exclude those requests and the final isolation probe. The p50 covers just two turns with prior reasoning removed. Physical prefill fell 43% with the new default. This sample cannot establish a repeatable latency improvement or equal answer quality.

**All five runs passed isolation but failed the full answer check.** The benchmark returns a failure after writing the receipt unless all three turn answers and the isolated replay are correct. The new default got two right and the control got three.

| Configuration | Prefix reused | Physical prefill tokens | Stripped turn p50, s | Loop, s | Exact / 4 |
|---|---:|---:|---:|---:|---:|
| Control | 0.00% | 46,097 | 2.080 | 9.42 | 3 |
| Runtime only | 99.96% | 26,254 | 0.610 | 6.54 | 3 |
| **New default** | 99.96% | 26,255 | 0.647 | 7.03 | 2 |
| Adaptive | 99.96% | 26,272 | 0.655 | 7.30 | 3 |
| BF12 | 99.96% | 26,254 | 0.648 | 6.80 | 2 |

The new default also confirmed all 42 waves in a separate three-repetition attachment replay. We did not repeat that check for BF12.

#### Cold requests and agent replay

Each cold run completed 90 requests with zero request failures. The control, new default and BF12 had two additional passes. Values are medians with observed ranges where shown. Client columns report aggregate output tokens per second at that concurrency, not per-client rates.

| Configuration | Runs | Wall time, s | Mix tok/s | 1 client, tok/s | 8 clients, tok/s | Exact per run / 60 |
|---|---:|---|---:|---|---|---|
| Control | 3 | 70.67 [70.60, 70.83] | 236.34 | 98.85 [98.44, 100.69] | 346.19 [329.39, 354.52] | 47, 48, 51 |
| Runtime only | 1 | 70.27 | 236.50 | 95.68 | 338.34 | 46 |
| **New default** | 3 | 69.82 [69.56, 70.93] | 237.87 | 103.35 [97.11, 113.80] | 336.09 [319.10, 336.12] | 47, 48, 49 |
| Adaptive | 1 | 69.76 | 237.43 | 100.86 | 339.22 | 46 |
| BF12 | 3 | 73.40 [69.60, 73.83] | 229.01 | 96.33 [89.80, 104.67] | 313.73 [311.55, 333.49] | 48, 49, 48 |

The new default's median eight-client throughput was 2.9% lower than the control's. The ranges overlap for both client counts and overall wall time. These runs do not isolate the scheduler, kernel or codec effects. The adaptive combination had only one run and showed no clear advantage. It is not the default.

| Configuration | Tool decode, tok/s | Tool exact by run | Edit decode, tok/s | Edit exact by run |
|---|---:|---|---:|---|
| Control | 194.52 | 16/16 each | 116.63 | 4/16, 4/16, 6/16 |
| Runtime only | 192.94 | 16/16 | 112.62 | 7/16 |
| **New default** | 191.87 | 16/16 each | 117.14 | 4/16, 5/16, 6/16 |
| Adaptive | 191.38 | 16/16 | 116.26 | 4/16 |
| BF12 | 184.09 | 11/12, 16/16, 16/16 | 112.02 | 3/11, 2/16, 4/16 |

Agent rates are medians of per-run median decode rates. The first BF12 replay stopped early on a required tool call. Its partial results are included. All other replays completed. BF12 stays opt-in because its median cold throughput was lower and it showed no clear quality benefit. This comparison did not test BF12 against the BF16 head on `dflash2`.

To repeat the probes, start a dedicated server for each configuration. For the new default, [prepare a fresh core](README.md#already-have-a-signed-qwen4-core) if you previously used the cached 0.7.7 profile. Run the following commands with a new receipt directory per pass. Run the image probe separately on the new default with the [media dependencies](README.md#images-video-and-pdfs).

```bash
run=$(mktemp -d work/gb10.XXXXXXXX)
export API_URL=http://127.0.0.1:8888
python3 -B tools/bench_draft_mix.py --split benchmark --receipt "$run/mix.json"
python3 -B tools/bench_turn_retention.py --pressure 8 --receipt "$run/retention.json"
python3 -B tools/bench_agents.py --url "$API_URL" --metrics --receipt "$run/agents.json"
work/media/bin/python -B tools/bench_image_replay.py --mode cache --reps 3 --receipt "$run/replay.json"
```

### Upstream runtime fixes on the 0.7.9 default

The managed cached runtime now also applies rebased ports of four open upstream PRs: [#1266](https://github.com/NVIDIA/hyperflare-inference/pull/1266) (count shared snapshot pages once during KV reclamation), [#1288](https://github.com/NVIDIA/hyperflare-inference/pull/1288) (speculative costs and clamping by occupancy), [#1320](https://github.com/NVIDIA/hyperflare-inference/pull/1320) (release image slots after feature consumption) and [#1270](https://github.com/NVIDIA/hyperflare-inference/pull/1270) (capture a checkpoint where a prompt stops matching an earlier prompt). The ports are `patches/hyperflare-pr*.patch`. Two upstream-only pieces were left out because the pin lacks the code they modify: #1270's branch eviction in `reset_prefix_cache`, and two tests that need the later GPU-only cache-write policy. All four changes are on by default; none adds a flag. Applying all seven patches to a fresh `1eb3ad4` checkout reproduced the benchmarked source tree exactly. The CPU suites passed `scheduler::` 699, `cache::` 175 and `server::` 671; one `server::` and five `frontend::` tests need `FLARE_TEST_TEMPLATE_DIR` and were not run.

Both arms were built from the same source tree and build environment and used the same December 22 signed core (`gb10-tp1-202612222355`). The server ran on one GB10 with driver `580.196.07`, eight lanes, 393,216 KV tokens, balanced scheduling, `--no-scheduler-cost-cache` and eight attachment-cache entries. Each pass used a fresh server. Arm order alternated across passes (ABBAAB).

| Three passes each, median [range] | Control | Four fixes |
|---|---|---|
| Cold mix wall, s | 70.50 [70.44, 72.43] | 69.15 [68.87, 71.49] |
| Cold mix exact / 60 | 49, 50, 50 | 48, 47, 48 |
| 1 / 8 clients, tok/s | 102.42 / 334.87 | 102.99 / 335.22 |
| Draft acceptance | 0.557, 0.568, 0.542 | 0.556, 0.568, 0.554 |
| Retention loop, s | 7.354 [7.080, 7.519] | 7.160 [6.842, 7.445] |
| Retention exact / 4 | 2, 2, 1 | 2, 2, 2 |
| Attachment replay correct | 48/48 each | 48/48 each |
| Tool / edit decode, tok/s | 192.26 / 115.89 | 195.33 / 116.85 |
| Tool exact; edit exact / 16 | 16/16 each; 4, 2, 3 | 16/16 each; 7, 4, 6 |

Paired with the control in the same position, seconds per output token changed by −1.32%, −2.11% and −2.10%. Each paired-burst 95% interval included zero: [−4.82, +2.43], [−7.60, +2.94] and [−5.11, +0.25]. The direction is consistent, but this sample does not establish a speedup. Cold exact answers were six lower across the three mixes and edit exact answers eight higher. Both fall within the earlier spread of repeated controls; neither is a measured quality change.

The targeted panel ran twice per arm. It sent three requests for each of three synthetic documents of about 29,850 tokens, all in one user message, and changed only the final question:

| Two passes each | Control | Four fixes |
|---|---:|---:|
| Third variant cached tokens | 13 | 29,760–29,888 |
| Third variant wall, s | 4.72–4.78 | 0.11–0.15 |
| Second variant wall, s | 4.72–4.76 | 4.79–4.92 |
| Shared-prefix captures per pass | n/a | 2 in each cold-panel run |

Answers matched the control on 8 of 9 requests in the paired second pass. The ninth was the same word with different capitalization and Markdown bold. The 8-client media burst (`bench_media.py --clients 8 --reps 2 --seed 8271`) graded 1,020/1,024 on both arms. Its summed per-mode request rates were 46.52 for the control and 48.32 for the fixes over both passes. Rates per mode moved in both directions, so this does not show a media throughput change.

The first table used `visioncheck.py` (with and without `--tokens`) and then the four commands [listed for the 0.7.9 comparison](#cold-requests-and-agent-replay), in that order. Draft acceptance comes from `compare_draft_mix.py`.

### Hyperflare 0.7.10 runtime

[Hyperflare 0.7.10](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.10) adds no single-host speedup. It bounds HTTP/1.1 header and idle time, HTTP/2 keepalive and image admission, rejects browser requests whose `Origin` does not match `Host` when no API key is set, and adds `flare plan` and `ignition rebuild`. Its automatic concurrency shedding (#1359) only applies when `--max-concurrency` is omitted; the launcher always passes it. We rebased all seven runtime patches onto [`94820e1`](https://github.com/NVIDIA/hyperflare-inference/tree/94820e10a32ce33f981276e3a321e67b62901800). The PR #1288 patch applied unchanged; the other six needed conflict resolution. The helios `scheduler::`, `cache::`, `server::` and `frontend::images` unit tests passed (701, 177, 693 and 75) except one test that needs `FLARE_TEST_TEMPLATE_DIR` and fails the same way on stock 0.7.10.

The 0.7.10 runtime loads the 0.7.9-exported attachment core unchanged; no re-export is needed. Neither stock release can serve that core: stock 0.7.9 and stock 0.7.10 both stop at `undeclared prepared graph kind or capacity: Vision, batch 1, tokens 1`, because the core declares the per-attachment graphs that only the patched runtime selects.

Both arms served the same December 23 signed v1.4 core (`gb10-tp1-202612231840`, managed `exporter-0.7.9-multi-vision`) with the default flags: eight lanes, 393,216 KV tokens, balanced scheduling, `--no-scheduler-cost-cache` and eight attachment-cache entries. The control was the managed `flare-0.7.9-vision-2` (sha256 `0e602b24…`); the candidate was the patched 0.7.10 source build (`59f2c54e…`). Each panel used a fresh server on one GB10 with driver `580.196.07`. Arm order alternated (ABBAAB). Each pass ran the panel from the [runtime-fix comparison](#upstream-runtime-fixes-on-the-079-default), then the 29,850-token divergence probe and the 8-client media burst.

| Three passes each, median [range] | 0.7.9 control | 0.7.10 |
|---|---|---|
| Cold mix wall, s | 70.02 [68.66, 70.24] | 69.83 [68.87, 70.22] |
| Cold mix exact / 60 | 49, 48, 50 | 49, 46, 49 |
| 1 / 8 clients, tok/s | 101.06 / 348.76 | 100.86 / 342.46 |
| Emitted tokens per verification step | 3.490 [3.453, 3.497] | 3.444 [3.403, 3.490] |
| Retention loop, s | 7.039 [6.701, 7.139] | 6.951 [6.926, 7.262] |
| Retention exact / 4 | 1, 2, 3 | 2, 2, 2 |
| Attachment replay correct | 48/48 each | 48/48 each |
| Tool / edit decode, tok/s | 193.26 / 116.38 | 189.03 / 113.87 |
| Tool exact; edit exact / 16 | 16/16 each; 5, 6, 6 | 16/16 each; 5, 6, 5 |
| Divergence third / second variant wall, s | 0.123 / 4.790 | 0.125 / 4.794 |
| 8-client media burst graded | 1,531/1,536 | 1,524/1,536 |
| 8-client media burst, summed req/s | 24.38 [24.32, 24.57] | 24.50 [24.45, 24.96] |

Paired with the control in the same position, seconds per output token changed by −0.10% [−3.01, +2.47] in pass 2 and +0.11% [−2.32, +2.33] in pass 3. Pass 1 has no paired figure: one control request with `tool_choice=required` ended without a completed tool call, which the comparison tool rejects as an incomplete receipt. Agent decode on 0.7.10 was 187.6–190.3 tok/s for tools and 113.7–114.1 for edits. The control fell from 197.4 and 118.4 in the first pass to 189.0 and 114.2 in the third, so we attribute the gap to drift between passes rather than to the runtime; three passes cannot settle it either way. The other exact counts differ by at most four per pass (media burst pass 2: 511 versus 507 of 512).

One run per arm of the long panels:

| One pass each | 0.7.9 control | 0.7.10 |
|---|---|---|
| 504-request panel exact; burst, s | 356/360; 330.45 | 359/360; 335.30 |
| 1M-token context facts / exact | 30/30; 6/6 | 30/30; 6/6 |
| Cold 128K / 256K / 979K first token, s | 20.57 / 44.71 / 257.50 | 20.42 / 44.49 / 255.47 |

The 979K request waited over four minutes for its first token on 0.7.10 without hitting any of the new HTTP timeouts. **0.7.10 is now the managed attachment runtime** (`flare-0.7.10-vision`): it matched the control on every panel and brings the upstream HTTP and image-admission hardening. It is not a measured speedup.

### Full suite on the shipped 0.7.10 default

On December 24 we ran every documented panel against the installed default: the managed `flare-0.7.10-vision` build from `tools/qwen4_setup.py` (sha256 `48a83d18…`; the comparison above used a separately built patched binary, `59f2c54e…`), the signed v1.4 core `gb10-tp1-202612231840` and the launcher defaults: eight lanes, 393,216 KV tokens, balanced scheduling, `--no-scheduler-cost-cache` and eight attachment-cache entries. One GB10, driver `580.196.07`. Every block started a fresh server. The order was core panel, model protocol and full panel, then that sequence again, then a third core panel, the 1M-token context panel, and the single-request and replay benchmarks. **No request failed in any panel**; every non-zero exit was a grade miss. The suite had no control arm. Earlier figures quoted here are unpaired references from other days and builds, not measured differences. No profiler ran, so these tables describe the default without explaining its limits. Each fresh server reported 77–96% GPU utilization at readiness, as in the earlier protocol. Raw receipts are in the ignored `work/bench-20261224/` directory.

The core panel is the one from the [runtime-fix comparison](#upstream-runtime-fixes-on-the-079-default) plus the 8-client media burst:

| Three passes, median [range] | Shipped 0.7.10 |
|---|---|
| Cold mix wall, s | 69.28 [69.11, 69.90] |
| Cold mix exact / 60 | 47, 50, 48 |
| 1 / 8 clients, tok/s | 102.21 [98.18, 102.34] / 337.57 [337.21, 346.89] |
| Emitted tokens per verification step | 3.431 [3.396, 3.442] |
| Draft acceptance | 0.561, 0.545, 0.547 |
| Retention loop, s | 6.73 [6.68, 7.20] |
| Retention exact / 4 | 1, 1, 1 |
| Prefix reuse after removing prior reasoning | 99.96% each |
| Attachment replay correct | 48/48 each |
| Tool / edit decode, tok/s | 191.16 [186.45, 195.67] / 113.79 [113.21, 120.31] |
| Tool exact; edit exact / 16 | 16/16 each; 2, 5, 4 |
| 8-client media burst graded | 1,531/1,536 |
| 8-client media burst, summed req/s | 24.49 [24.41, 24.51] |

Every row that has a range in the previous section overlaps the 0.7.10 candidate's three passes. The rows reported there only as medians or totals (1 / 8-client rates and media grades) are within 1.5%. The exception is retention exact answers: 1, 1, 1 here versus 2, 2, 2 for the candidate and 1–3 for the 0.7.9 controls.

The model protocol from [Running a signed comparison](#running-a-signed-comparison) ran twice, followed each time by the 504-request full panel on its own server. The right column repeats the v1.4 column of the [v2.0 comparison](#unbound-v20-against-v14), measured on December 23 on the 0.7.9 runtime:

| Two passes each | Dec 24, 0.7.10 | Dec 23, 0.7.9 (reference) |
|---|---|---|
| Cold mix wall, s | 69.82, 70.56 | 71.21, 69.99 |
| Cold mix exact / 60 | 49, 47 | 46, 49 |
| Cold mix draft acceptance | 0.566, 0.564 | 0.566, 0.561 |
| Tool calls exact / 64 per pass (plain and `--auto-tools`, two seeds) | 63, 64 | 64, 64 |
| Edit replay exact / 64 per pass | 15, 17 | 20, 18 |
| xhigh repair loop solved / 24 | 23, 24 | 24, 24 |
| xhigh repair loop completion tokens, both seeds | 6,057; 6,808 | 7,343; 7,674 |
| xhigh repair loop seconds per success | 2.57, 3.24; 3.50, 2.68 | 3.27, 3.23; 3.67, 3.16 |
| Repair loop high / low / off solved / 12 | 12, 12 / 11, 10 / 11, 10 | 11, 12 / 10, 11 / 10, 9 |
| One-shot repairs off / high / 12 | 11, 9 / 12, 12 | 8, 10 / 12, 11 |
| Public subsets off / 36 | 33, 32 | 30, 33 |
| Public subsets high / 36 (hit cap) | 26 (7), 28 (6) | 30 (4), 29 (6) |
| Public high median reasoning tokens | 107.5, 115.0 | 97.5, 141.5 |
| Media screen exact / 80; burst s | 80, 80; 68.90, 68.29 | 80, 79; 69.11, 67.95 |
| Full panel exact / 360; burst s | 359, 357; 333.30, 333.78 | 359, 359; 334.82, 330.32 |
| Context facts / 30 (one pass) | 30 | 30 |
| Cold 128K / 256K / 980K first token, s (one pass) | 20.54 / 44.68 / 257.77 | 21.17 / 49.49 / 283.54 |

High-budget public scores were lower in both passes than in both December 23 passes. With 36 cases per pass, a gap of one to four answers is within the noise of this sample, so this is not an established quality change. Edit-replay exact counts also moved in both directions across earlier repeats. The 980K first token matched the 0.7.10 and 0.7.9 arms of the previous section (255.47 and 257.50 s); the December 23 value of 283.54 s is the outlier among those v1.4 runs. Source locality kept its usual direction: with the source next to the question, median edit time fell from 3.57 to 2.86 s and from 3.53 to 2.81 s (5/6 to 6/6 exact). In the cached variant it fell from 2.31 to 1.64 s and from 2.33 to 1.61 s (6/6 each).

Single requests and replays, each on its own server:

| Measurement | Shipped 0.7.10 |
|---|---|
| `bench.py --seed 8321`, three fresh servers: code / chat decode, tok/s | 109.7 [109.6, 113.5] / 71.4 [69.7, 77.0] |
| Uncached prefill, tok/s / first token, s: 6,315 / 12,606 tokens | 5,828 / 1.09 · 6,360 / 1.99 |
| Uncached prefill, tok/s / first token, s: 25,178 / 50,320 tokens | 6,621 / 3.81 · 6,561 / 7.68 |
| AA AgentPerf 168-turn replay: wall; turns completed | 320.16 s; 168/168 |
| AA replay first token p50 / p95; prompt tokens cached | 0.142 / 0.668 s; 92.8% |
| Scheduler newcomer (one busy decoder): exact; first token p50 [range] | 12/12; 0.272 s [0.145, 0.551] |
| Responses, stateless versus chained: branches exact; median branch; request bytes | 16/16 each; 0.127 versus 0.124 s; 880,640 versus 5,880 |

The `bench.py` prefill rows are medians of the three runs; the first-token ranges were within 0.07 s. These rates use the eight-lane, two-slot default core, so they are not comparable to the single-lane cores in the [README profile tables](README.md#generation-speed). The AA replay used the exact output-token policy. Its earlier walls (336.53 s on 0.7.7, 353.96 s on 0.7.5) used uncached cores with 262,144 KV tokens, so the 320.16 s is a reference point, not a measured speedup. `visioncheck.py` and its `--tokens` check passed on each core pass; `videocheck.py`, `pdfcheck.py` and `thinkcheck.py --budget-only --budgets 8,32` passed at the end. The 29,850-token divergence probe from the earlier sections was not rerun; it used a temporary harness rather than a tracked tool.

To repeat the suite, run the [core panel commands](#cold-requests-and-agent-replay) with `bench_media.py --clients 8 --reps 2 --seed 8271`, the model protocol from [Running a signed comparison](#running-a-signed-comparison) and the [mixed panels](#reproducing-the-panels), then these, each on a fresh default server:

```bash
python3 -B tools/bench.py --seed 8321
python3 -B tools/bench_agentperf.py --prepare && python3 -B tools/bench_agentperf.py --port 8888 > work/aa.json
python3 -B tools/bench_scheduler.py --receipt work/scheduler.json
python3 -B tools/bench_responses.py --receipt work/responses.json
```

### Full suite after the host update

On December 24 the Spark moved to Ubuntu 26.04, NVIDIA driver `620.73.04`, CUDA 13.5, Docker 29.10 and the `7.3.0-1003-nvidia-64k` kernel, which uses 64 KiB memory pages. The December 24 core, exported on the previous 4 KiB-page host, did not map on the new kernel with the shipped runtime. Upstream PR #1377 fixes that mapping, so the managed runtime now also applies `hyperflare-pr1377-host-page-size.patch` and installs to `flare-0.7.10-vision-2` (sha256 `f932e2b7…`). We reran the [previous full suite](#full-suite-on-the-shipped-0710-default) unchanged on the same signed core `gb10-tp1-202612231840`, with the same launcher defaults and block order. **No request failed in any panel.** Every non-zero exit was a grade miss, and every smoke check passed. Raw receipts are in the ignored `work/bench-20261224-host/`; `table.py` there prints every row below from the receipts of both suites.

**This is an unpaired before-and-after comparison.** The driver, kernel, page size, CUDA toolkit and runtime patch all changed at once, and the two suites ran hours apart, so the table cannot attribute a difference to any one of them. No profiler ran. At readiness, servers reported 0–70% GPU utilization, against 76–96% before.

| Median [range] or per pass | Before (R580, 4 KiB pages) | After (R620, 64 KiB pages) |
|---|---|---|
| Cold mix wall, s (three core passes) | 69.28 [69.11, 69.90] | 67.00 [66.69, 67.16] |
| Cold mix exact / 60 | 47, 50, 48 | 49, 49, 49 |
| 1 / 8 clients, tok/s | 102.21 [98.18, 102.34] / 337.57 [337.21, 346.89] | 108.17 [107.04, 109.19] / 352.47 [348.36, 352.94] |
| Emitted tokens per verification step | 3.431 [3.396, 3.442] | 3.381 [3.338, 3.405] |
| Draft acceptance | 0.561, 0.545, 0.547 | 0.547, 0.578, 0.558 |
| Retention loop, s; exact / 4 | 6.73 [6.68, 7.20]; 1, 1, 1 | 6.69 [6.59, 7.00]; 2, 2, 2 |
| Attachment replay correct | 48/48 each | 48/48 each |
| Tool / edit decode, tok/s | 191.16 [186.45, 195.67] / 113.79 [113.21, 120.31] | 205.81 [201.52, 214.76] / 119.93 [116.51, 121.57] |
| Tool exact; edit exact / 16 | 16, 16, 16; 2, 5, 4 | 15, 16, 16; 5, 5, 4 |
| 8-client media burst graded; summed req/s | 1,531/1,536; 24.49 [24.41, 24.51] | 1,526/1,536; 24.90 [24.78, 25.01] |
| Model protocol: tool calls / edit replay exact / 64 | 63, 64 / 15, 17 | 64, 64 / 21, 18 |
| xhigh repair loop solved / 24; completion tokens | 23, 24; 6,057, 6,808 | 24, 24; 6,928, 6,796 |
| Repair loop high / low / off solved / 12 | 12, 12 / 11, 10 / 11, 10 | 11, 12 / 10, 12 / 10, 8 |
| One-shot repairs off / high / 12 | 11, 9 / 12, 12 | 8, 10 / 12, 12 |
| Public subsets off; high / 36 (hit cap) | 33, 32; 26 (7), 28 (6) | 33, 33; 28 (6), 29 (6) |
| Media screen exact / 80; burst s | 80, 80; 68.90, 68.29 | 80, 80; 65.69, 66.57 |
| Full panel exact / 360; burst s | 359, 357; 333.30, 333.78 | 357, 359; 320.24, 325.79 |
| Context facts / 30; cold 128K / 256K / 980K first token, s | 30; 20.54 / 44.68 / 257.77 | 30; 20.46 / 44.50 / 256.08 |
| `bench.py` code / chat decode, tok/s (three servers) | 109.7 [109.6, 113.5] / 71.4 [69.7, 77.0] | 116.6 [114.3, 119.8] / 76.4 [75.5, 77.6] |
| `bench.py` uncached prefill, tok/s: 6,315 / 12,606 / 25,178 / 50,320 tokens | 5,828 / 6,360 / 6,621 / 6,561 | 5,723 / 6,337 / 6,595 / 6,574 |
| AA AgentPerf 168-turn replay: wall; first token p50 / p95 | 320.16 s; 0.142 / 0.668 s | 321.59 s; 0.142 / 0.670 s |
| Scheduler newcomer exact; first token p50 [range] | 12/12; 0.272 s [0.145, 0.551] | 12/12; 0.261 s [0.138, 0.586] |
| Responses branches exact; median branch, stateless / chained | 16/16 each; 0.127 / 0.124 s | 16/16 each; 0.121 / 0.119 s |

**Decode got faster; prefill did not.** The single-client rate, tool decode, `bench.py` code decode and the cold mix wall moved outside the previous three-pass ranges, by +5.8%, +7.7%, +6.3% and −3.3%. The 8-client and media rates rose by 4.4% and 1.7%. Emitted tokens per verification step fell slightly, so each step itself got faster: about 33.6 ms per single-client step before and 31.3 ms after (−7%). Uncached prefill, the 1M-token first-token times and the AA replay stayed within 2% of the previous run; the scheduler and responses probes are sub-second medians whose ranges overlap. Prefill is compute-bound, so a change that only cut per-step overhead or address-translation cost would show up in decode alone. That fits either the 64 KiB pages or the new driver, but this is inferred: nothing here separates them. Grade counts moved in both directions, within the spread of earlier repeats, so no quality change is established.

### Upstream recipe PRs on the new host

On December 24, after the host update, we tested the recipe PRs merged since the default pin `92d9f7f3` that touch the Qwen4 recipe: #662, #671, #673, #674 (code only) and #683, as [`hyperflare-recipes-gb10-l2.patch`](model/patches/hyperflare-recipes-gb10-l2.patch). They add `evict_first` L2 cache hints to streaming loads in the gated norm, head norm and RoPE, and QSA output gate kernels, and split the raw log-sum-exp reduction in vocabulary sampling. Neither changes the weights or the numeric format.

Three signed cores of Unbound v1.4 + Dari `dflash2-mxfp8` ran on the managed `flare-0.7.10-vision-2` runtime with the launcher defaults:

- **OLD:** the shipped core `gb10-tp1-202612231840`, exported on the previous host.
- **CTRL:** the same exporter pins re-exported on the new host (`gb10-tp1-202612241107`).
- **L2:** CTRL plus the recipe patch (`gb10-tp1-202612241327`).

CTRL and L2 started from one copy of the shipped kernel cache and used separate state directories. Both exports ran with the [forward-cache patch](README.md#prepare-from-the-pinned-checkpoint); without it the first CTRL export stopped at `Compile model forwards`. Each pass started a fresh server with `--no-scheduler-cost-cache` and ran `visioncheck.py`, `bench.py --seed 8321`, the cold mix, turn retention, the agent replay, attachment replay and the 8-client media burst. The three passes rotated the arm order (OLD, CTRL, L2; L2, OLD, CTRL; CTRL, L2, OLD). One AA replay per arm followed, then eight more in the order L2, CTRL, OLD, L2, CTRL, CTRL, L2, OLD. Raw receipts and `ab_table.py`, which prints every row below, are in the ignored `work/l2-exp/`.

| Median [range] over three passes, or per pass | OLD | CTRL | L2 |
|---|---|---|---|
| Cold mix wall, s | 67.44 [67.28, 68.31] | 68.03 [67.27, 68.24] | 68.27 [66.62, 68.28] |
| Cold mix exact / 60; failed requests | 48, 47, 45; 0, 0, 1 | 49, 50, 48; 0, 0, 0 | 49, 49, 48; 0, 0, 0 |
| 1 / 8 clients, tok/s | 111.07 [111.03, 111.10] / 339.40 [337.80, 340.99] | 107.67 [107.34, 110.50] / 339.92 [334.65, 344.86] | 107.45 [106.26, 111.33] / 336.11 [329.57, 347.34] |
| Emitted tokens per verification step | 3.432 [3.411, 3.453] | 3.390 [3.381, 3.400] | 3.374 [3.368, 3.409] |
| Retention loop, s; exact / 4 | 6.80 [6.51, 7.33]; 2, 2, 1 | 7.26 [6.94, 7.31]; 3, 2, 3 | 7.01 [6.78, 7.14]; 2, 1, 2 |
| Prefix reuse after removing prior reasoning; attachment replay | 99.96%; 48/48 each | 99.96%; 48/48 each | 99.96%; 48/48 each |
| Tool / edit decode, tok/s | 204.90 [204.68, 208.62] / 124.65 [119.40, 127.73] | 215.67 [211.55, 218.14] / 124.83 [123.22, 126.71] | 212.46 [205.07, 219.85] / 125.14 [122.72, 127.56] (two passes) |
| Tool exact; edit exact / 16 | 16, 16, 16; 3, 2, 7 | 16, 16, 16; 3, 4, 5 | 16, –, 16; 6, –, 3 |
| 8-client media burst graded; summed req/s | 1,526/1,536; 24.50 [24.49, 24.74] | 1,530/1,536; 24.74 [24.70, 25.02] | 1,528/1,536; 24.86 [24.69, 24.90] |
| `bench.py` code / chat decode, tok/s | 121.7 [117.6, 126.4] / 76.1 [75.9, 77.9] | 121.1 [118.2, 123.3] / 73.6 [71.3, 78.0] | 118.7 [116.9, 123.2] / 77.9 [77.6, 78.5] |
| `bench.py` uncached prefill, tok/s: 6,315 / 12,606 / 25,178 / 50,320 tokens | 5,798 / 6,319 / 6,607 / 6,193 | 5,733 / 6,303 / 6,522 / 6,164 | 5,799 / 6,335 / 6,622 / 6,195 |
| AA replay wall, s, in run order | 337.45, 286.69, 317.67 | 325.35, 287.83, 296.51, 300.71 | 292.57, 304.44, 300.58, 303.00 |
| AA replay median [range], s | 317.67 [286.69, 337.45] | 298.61 [287.83, 325.35] | 301.79 [292.57, 304.44] |

**No measurable difference between CTRL and L2.** In each pass, `compare_draft_mix.py` put the change in time per output token at +0.40%, −1.03% and −0.01%, and every 95% paired-burst interval included zero ([−2.5, +3.7], [−2.8, +1.2] and [−3.3, +2.8]). The other rows overlap except uncached prefill at 25,178 and 50,320 tokens, where L2 sat above CTRL's range by 1.5% and 0.5%. OLD, which lacks the patch, matched L2 there, so this points to a slightly slow CTRL export rather than an L2 gain (inferred). In the first, sequential AA round L2 took 292.57 s against CTRL's 325.35 s (−10%). That did not survive the repeats: across four runs each the medians were 301.79 and 298.61 s. All 1,848 AA turns succeeded with identical 30,883-token outputs and a 92.8% cached-prompt fraction, so the spread is timing, not work. **On this host one AA replay cannot resolve differences under about 15%:** the shipped core alone ranged from 286.69 to 337.45 s. That includes the single-run AA row in the [host update](#full-suite-after-the-host-update) table. No profiler ran, so the source of the spread is not established.

**The re-export did not beat the shipped core.** CTRL's single-client rate was 3% below OLD's and outside OLD's narrow range, with 1.2% fewer emitted tokens per step, and its 25,178-token prefill was 1.3% slower. Its tool decode was 5% faster, also outside OLD's range. The remaining rows overlap. Neither core wins across the board, so the shipped core stays.

Two requests failed, with the same server error: `required tool choice was not satisfied: the model did not produce a completed tool call`. One was a 4-client tool request in OLD's third cold mix. The other stopped L2's second agent replay after 6 of 32 turns, because `bench_agents.py` stops at the first failed request without `--continue-on-error`; that pass has no agent row. The earlier suites on this core had no failed requests. One event per arm in over 2,000 requests does not separate the arms. [The next section](#required-qwen-tool-calls-start-at-the-call) traces the cause and fixes it.

### Required Qwen tool calls start at the call

With `tool_choice: "required"` or a named tool, Flare's grammar for Qwen's tool syntax forces the reply to end in a tool call but accepts any prose before it. Upstream's unit tests assert this: `"Checking. {call}"` is accepted when a call is required. In every captured failure, the model opened with text such as "The tool calls have been made. Here are the results:", invented the results and reached the 256-token limit without opening `<tool_call>`, so Flare rejected the reply when it ended. All six failing requests held only a system and a user message, so the model was not copying earlier calls. On the old runtime the pattern appeared 6 times in 2,900 cold required-tool requests at 4 clients (about 0.2%), on fresh and loaded servers alike. Replaying each of the two A/B failures 10 times did not reproduce them. Upstream #1281 already makes required Mistral calls start at the call.

The local [`hyperflare-qwen-required-tool-entry.patch`](model/patches/hyperflare-qwen-required-tool-entry.patch) does the same for Qwen and updates the two upstream unit tests that accepted prose first. Both updated tests fail on the old grammar and pass with the patch. The managed runtime now installs to `flare-0.7.10-vision-3` (sha256 `25d68cdb…`), and the shipped core loads without a re-export.

We compared the old runtime (`flare-0.7.10-vision-2`, `f932e2b7…`) with the patched one on the shipped core. There were 16 blocks in ABBA order, each on a fresh server with `--no-scheduler-cost-cache`. Each block sent 300 cold `tools` fixtures from `bench_draft_mix.py` (`tool_choice: "required"`, `max_tokens` 256) at 4 clients, with the same 300 seeds for both arms of a pair. Only the `flare` binary differed, and every launch checked its sha256.

| 2,400 requests per arm | Old | Patched |
|---|---|---|
| Failed: `required tool choice was not satisfied` | 2 | 0 |
| Replies with prose before the call | 265 | 0 |
| Graded correct | 2,395 | 2,397 |
| Replies with the expected number of calls | 2,396 | 2,398 |
| Completion tokens, median for one- / two-call fixtures | 61 / 111 | 52 / 106 |
| Completion tokens, total | 199,630 | 196,085 |
| Block wall, s, median [range] | 134.32 [132.54, 135.56] | 132.58 [131.64, 133.80] |

**The patch removes the mechanism; the failure count alone does not prove the fix.** The old runtime wrote prose before 11% of required calls and the patched runtime never did. Two failures against none is not significant by itself (one-sided Fisher exact p = 0.25), as expected at a base rate near 0.2%. The patched arm was faster in all 8 pairs, by a median 1.78 s per block (1.3%), in line with its 1.8% fewer tokens. The misses that did not fail were the same kind on both arms, 3 each: one call where two were expected, or wrong arguments.

On the patched runtime with the shipped core, single runs: `visioncheck.py` passed. `toolcheck.py` passed 7/8, the same as the old runtime; `named-draft` fails on both because the server reports no token hash. The agent replay completed all 32 turns with 16/16 exact tool calls, 6/16 exact edits, and 208.17 tool and 120.28 edit decode tok/s. The cold mix graded 48/60 with no failed requests. Each of these sits inside OLD's range in the table above.

### Drafters, hugepages and three upstream changes

On December 25 we measured seven candidates against the shipped loopback default on one GB10 (driver `620.73.04`, kernel `7.3.0-1003-nvidia-64k`). **Only the Prexon drafter improved anything, and it stays opt-in.** Every arm started from a launcher copy of `d55ad24` without `.env`, so each used the managed defaults: `flare-0.7.10-vision-3` (sha256 `25d68cdb…`), eight lanes, 393,216 KV tokens, balanced scheduling, `--no-scheduler-cost-cache` and eight attachment-cache entries. One thing differed per arm:

- **BASE:** the shipped core `gb10-tp1-202612231840`.
- **CTRL:** the same exporter pins re-exported that day (`gb10-tp1-202612250858`).
- **Prexon:** CTRL's recipe with [prexon-ai/Qwen4-35B-A3B-NVFP4-DFlash2](https://huggingface.co/prexon-ai/Qwen4-35B-A3B-NVFP4-DFlash2/tree/08d6f11888d73745805e8869942b3aa4be5a2c81) as the drafter (`DFLASH_DRAFTER=prexon`, `gb10-tp1-202612250607`).
- **Psionic:** the same with [OpenAgents/psionic-qwen4-dflash2](https://huggingface.co/OpenAgents/psionic-qwen4-dflash2/tree/5113d9cd09a25fcc1bf06bccd7ae8dd45d329231) (`DFLASH_DRAFTER=psionic`, `gb10-tp1-202612251001`). Both drafters have Dari's geometry, and their `config.json` is byte-identical to RadixArk's.
- **Hugepages:** BASE with the host's transparent-hugepage `defrag` set to `never` before the server starts. Under Ubuntu's `defrag=madvise` the pinned runtime marks the 19.07 GiB embedding table `MADV_NOHUGEPAGE`; with `never` it asks for hugepages.
- **#1416:** BASE's core on a runtime rebuilt with [a port](patches/hyperflare-pr1416-speculative-batch-recheck.patch) of upstream [#1416](https://github.com/NVIDIA/hyperflare-inference/pull/1416) (sha256 `9c910ffb…`). It reruns a slow first sample of a larger speculative batch once a smaller batch confirms a lower time per row.
- **#713:** CTRL plus recipes [#713](https://github.com/local-inference-lab/hyperflare-recipes/pull/713) and the post-trial cleanup from [#686](https://github.com/local-inference-lab/hyperflare-recipes/pull/686) that it needs, as [`hyperflare-recipes-pr713-overlap-schedules.patch`](model/patches/hyperflare-recipes-pr713-overlap-schedules.patch) (`gb10-tp1-202612251313`). The export races `serial`, `overlap_immediate` and `overlap_deferred` shared-expert schedules per row count, where the pin allows overlap only up to two tokens.
- **FlashInfer:** CTRL with `flashinfer/experimental/b12x` from [`4c58f170`](https://github.com/local-inference-lab/flashinfer/commit/4c58f17079fa300e4cf202cb35c41a263dc7efa2), 39 commits after the pin (tree digest `17781647…`, `gb10-tp1-202612251426`). Two of those commits take effect with the pinned recipes: #596 changes which GEMM configurations the export may race on SM121, and #728 changes the recurrent-state prefill kernel.

Each block started a fresh server and ran the [December 24 A/B panel](#upstream-recipe-prs-on-the-new-host) followed by `bench_scheduler.py`. Three sessions of four arms ran three passes each, and the arm order moved one position per pass. One request failed in the 36 blocks, on Prexon (below); every other non-zero exit was a grade miss. Every block reused 99.96% of the prefix after removing prior reasoning and graded 48/48 on the attachment replay. Raw receipts, the scripts and the decision log are in the ignored `work/bench-20261225/`; `table.py SESSION 3 ARM…` there prints every row below.

**Exports.** Prexon was exported first, from a copy of the shipped kernel cache (79 minutes; exporter and runtime builds ran on the CPU during its kernel tuning). The other four started from a copy of Prexon's cache and took 55–73 minutes. Ignition tunes kernel selections separately for each drafter revision: about 150 of 731 selections differed between any two of that day's Dari, Prexon and Psionic exports, and 176 between the shipped core and CTRL. The first #713 export stopped in `Tune shared-expert overlap` after 248 s with `CoreStorage.transient() exited with 2 pinned allocation(s)`. With the #686 cleanup the phase finished in 231 s and bound 31 schedule groups to `overlap_deferred`, 17 to `overlap_immediate` and 12 to `serial`.

#### Prexon and Psionic against Dari

| Median [range] over three passes, or per pass | CTRL (Dari) | BASE (Dari) | Prexon | Psionic |
|---|---|---|---|---|
| Cold mix wall, s | 66.78 [66.77, 67.88] | 66.78 [66.65, 68.28] | 66.38 [64.12, 66.51] | 74.06 [72.63, 76.01] |
| Cold mix exact / 60 | 49, 46, 50 | 49, 50, 47 | 48, 51, 51 | 49, 48, 46 |
| 1 / 8 clients, tok/s | 108.29 [108.25, 112.43] / 335.07 [333.43, 347.29] | 107.83 [107.75, 110.13] / 338.85 [334.54, 342.95] | 113.78 [110.58, 116.05] / 341.10 [340.30, 356.69] | 98.19 [97.05, 101.25] / 309.26 [297.30, 316.17] |
| Emitted tokens per verification step | 3.420 [3.356, 3.426] | 3.405 [3.310, 3.428] | 3.496 [3.443, 3.596] | 3.089 [3.037, 3.097] |
| Retention loop, s; exact / 4 | 7.03 [6.79, 7.42]; 3, 2, 2 | 6.79 [6.55, 7.26]; 2, 3, 2 | 7.04 [6.99, 7.10]; 1, 1, 3 | 6.75 [6.66, 6.86]; 1, 2, 2 |
| Tool / edit decode, tok/s | 217.39 [207.51, 218.47] / 123.12 [119.84, 124.83] | 209.58 [202.54, 219.81] / 121.08 [118.17, 121.52] | 224.65 [223.18, 226.10] / 146.55 [145.30, 154.16] | 62.67 [61.86, 63.21] / 117.41 [112.61, 127.15] |
| Tool exact; edit exact / 16 | 16, 16, 16; 4, 6, 2 | 16, 16, 16; 5, 3, 6 | 16, 15 of 15 completed, 16; 5, 3, 5 | 16, 16, 16; 5, 6, 2 |
| 8-client media burst graded; summed req/s | 1,528/1,536; 24.90 [24.71, 24.96] | 1,525/1,536; 24.67 [24.43, 25.05] | 1,532/1,536; 24.90 [24.38, 25.11] | 1,529/1,536; 24.51 [24.50, 25.12] |
| `bench.py` code / chat decode, tok/s | 117.1 [114.7, 126.7] / 79.4 [78.2, 80.9] | 112.4 [109.1, 124.6] / 75.7 [74.4, 77.8] | 124.8 [114.6, 129.2] / 80.8 [79.7, 85.7] | 113.8 [107.1, 119.0] / 73.5 [72.8, 77.8] |
| `bench.py` uncached prefill, tok/s: 6,315 / 12,606 / 25,178 / 50,320 tokens | 5,923 / 6,462 / 6,772 / 6,671 | 5,939 / 6,473 / 6,740 / 6,669 | 5,758 / 6,261 / 6,501 / 6,451 | 5,848 / 6,407 / 6,661 / 6,637 |
| Newcomer first token p50 / p95, s | 0.173 / 0.519 | 0.171 / 0.501 | 0.173 / 0.508 | 0.177 / 0.515 |

**The re-export matched the shipped core.** `compare_draft_mix.py` put BASE's time per output token at −0.1%, −1.8% and +2.3% of CTRL's, and every 95% paired-burst interval included zero. The drafter gaps are therefore not an effect of re-exporting on this host.

**Prexon decodes faster than Dari.** It emitted 2.2% more tokens per verification step than CTRL, and no Prexon pass fell inside CTRL's range. Tool decode was 3.3% higher and edit decode 19.0% higher, again with no overlap. Time per output token on the cold mix changed by −0.5% [−3.5, +2.4], −2.1% [−5.1, +0.8] and −4.0% [−6.7, −1.0]. The first session, against BASE, agreed: 4.8% more tokens per step, tool decode +6.4%, edit decode +12.6%, and time per output token −4.1% [−7.1, −0.7], −4.5% [−8.2, −2.0] and −0.5% [−4.1, +4.3]. Both drafters are verified exactly, so this is a speed difference, not a change in what the model samples. The graded rows moved in both directions and none separates the arms.

**Prexon's one export prefills slower.** Uncached prefill at 12,606 tokens and more was 3.1–4.6% below Dari's in all six Prexon passes, with no overlap, and a 50,320-token prompt waited 7.81 s for its first token instead of 7.56 s. We could not attribute this. Psionic sits between Prexon and Dari, each drafter gets its own kernel selections, and CPU builds ran while Prexon's were tuned. A second Prexon export would show whether the deficit is the drafter or that one export; we did not run it.

**Psionic is slower than Dari.** It took 10.6% [3.7, 21.6], 10.8% [3.0, 22.8] and 8.8% [2.1, 19.0] more time per output token than CTRL, emitted 3.089 tokens per step, and decoded required tool calls at 62.67 tok/s against 217.39. It stays selectable so that the result can be reproduced.

**The failed request did not recur.** In Prexon's second agent replay one required tool call ended with `required tool choice was not satisfied: the model did not produce a completed tool call`; that pass's decode rates cover the 31 completed turns. Afterwards we ran four alternating blocks per arm, each on a fresh server: 300 cold `tools` fixtures from `bench_draft_mix.py` at 4 clients, as in [the tool-call comparison](#required-qwen-tool-calls-start-at-the-call), then 15 replays of the default agent panel, which repeats the failed request each time.

| Four blocks per arm | CTRL | Prexon |
|---|---|---|
| Required tool calls sent; failed | 2,160; 0 | 2,160; 0 |
| Cold tool fixtures graded correct | 1,197/1,200 | 1,198/1,200 |
| Cold tool fixtures, block wall, s | 130.1 [128.5, 131.9] | 123.9 [121.4, 125.7] |
| Agent tool turns exact | 958/960 | 960/960 |
| Agent edit turns exact; per replay / 16 | 279/960; 5 [1, 7] | 245/960; 4 [1, 8] |
| Tool / edit decode over 60 replays, tok/s | 207.2 [195.9, 218.4] / 123.1 [111.4, 139.3] | 219.6 [209.3, 224.3] / 147.3 [132.8, 154.4] |

One failure in six Prexon passes and none in 2,160 further requests does not separate the arms. Exact edits were lower on Prexon here and in the six panel passes (23/96 against 69/240 on the Dari arms). Per case the stress went both ways, lower in seven of the sixteen cases and higher in four, and the cold mix graded 297/360 on Prexon against 721/900. We do not count this as a measured quality change.

**Prexon is available as an opt-in, not the default.** `DFLASH_DRAFTER=prexon` selects it on the attachment-cache profile through `exporter-0.7.9-multi-vision-drafters`, which adds [the two pins](model/patches/hyperflare-qwen4-079-drafters.patch) to the default recipe. The older exporters do not know either drafter, so a single lane and the legacy profiles refuse the setting. Every arm ran on a loopback bind; the bind address does not change the profile.

#### Hugepages and the scheduler recheck

| Median [range] over three passes, or per pass | BASE | Hugepages | #1416 | Prexon |
|---|---|---|---|---|
| Cold mix wall, s | 67.01 [64.72, 67.02] | 66.52 [65.86, 69.07] | 67.26 [66.64, 67.76] | 64.32 [64.21, 64.63] |
| Cold mix exact / 60 | 46, 48, 48 | 49, 47, 48 | 47, 50, 47 | 50, 46, 51 |
| 1 / 8 clients, tok/s | 107.90 [106.14, 111.59] / 348.89 [335.75, 366.61] | 109.94 [106.81, 111.10] / 335.78 [335.72, 352.38] | 107.80 [105.19, 112.77] / 343.53 [328.96, 345.06] | 114.21 [111.19, 115.54] / 355.68 [353.20, 360.95] |
| Emitted tokens per verification step | 3.419 [3.386, 3.448] | 3.420 [3.335, 3.426] | 3.357 [3.338, 3.368] | 3.584 [3.503, 3.602] |
| Retention loop, s; exact / 4 | 6.89 [6.76, 7.45]; 2, 2, 2 | 6.84 [6.55, 7.40]; 2, 2, 1 | 7.20 [6.47, 7.22]; 1, 1, 3 | 7.32 [6.65, 7.34]; 3, 2, 2 |
| Tool / edit decode, tok/s | 212.30 [210.66, 212.84] / 127.47 [127.16, 130.22] | 209.83 [209.75, 210.17] / 118.26 [116.99, 121.19] | 211.52 [208.18, 212.92] / 124.95 [122.10, 133.01] | 225.86 [225.21, 226.04] / 143.56 [143.01, 153.90] |
| Tool exact; edit exact / 16 | 16, 16, 16; 4, 7, 4 | 16, 16, 16; 5, 4, 6 | 15, 16, 16; 4, 6, 5 | 16, 16, 16; 4, 2, 4 |
| 8-client media burst graded; summed req/s | 1,526/1,536; 24.93 [24.76, 25.11] | 1,530/1,536; 25.09 [24.77, 25.40] | 1,528/1,536; 24.86 [24.76, 25.30] | 1,530/1,536; 25.16 [25.03, 25.36] |
| `bench.py` code / chat decode, tok/s | 119.6 [116.6, 123.3] / 80.5 [73.1, 81.5] | 115.8 [113.8, 119.3] / 76.1 [72.2, 76.5] | 119.5 [109.9, 126.2] / 78.1 [74.6, 83.5] | 128.0 [118.0, 131.0] / 84.7 [82.6, 88.7] |
| `bench.py` uncached prefill, tok/s: 6,315 / 12,606 / 25,178 / 50,320 tokens | 5,859 / 6,574 / 6,762 / 6,695 | 5,964 / 6,497 / 6,752 / 6,736 | 5,914 / 6,454 / 6,809 / 6,703 | 5,863 / 6,272 / 6,539 / 6,481 |
| Newcomer first token p50 / p95, s | 0.173 / 0.516 | 0.171 / 0.578 | 0.174 / 0.490 | 0.172 / 0.503 |

**Hugepages did not help.** With `defrag=never` the table's mapping carried the `hg` flag and the host gained 6,880, 9,935 and 9,971 two-mebibyte pages at the three starts; the table needs 9,765. Time per output token changed by −0.7% [−3.8, +2.4], +1.9% [−2.3, +6.8] and +2.0% [−1.3, +5.6], prefill did not move, and edit decode was 7.2% lower in all three passes. The host is back on `defrag=madvise`, and upstream's [#1434](https://github.com/NVIDIA/hyperflare-inference/pull/1434), which would populate hugepages without the host change, was not ported.

**The scheduler recheck did not help.** The shipped catalog has speculative graphs at 1, 2, 4, 6 and 8 lanes with one draft depth and proportional packed rows, so the rule can fire. Time per output token changed by +0.3% [−3.8, +3.9], +1.1% [−2.1, +4.4] and +3.1% [+0.1, +7.4], and tokens per step were 1.8% lower with no overlap. The port passes the helios `scheduler::` tests (705, against 701 without it). It is not applied.

#### Overlap schedules and newer kernels

| Median [range] over three passes, or per pass | CTRL | BASE | #713 | FlashInfer `4c58f170` |
|---|---|---|---|---|
| Cold mix wall, s | 67.35 [66.41, 68.02] | 68.07 [67.53, 68.43] | 66.78 [66.21, 67.60] | 67.66 [66.70, 68.83] |
| Cold mix exact / 60 | 48, 48, 48 | 48, 47, 49 | 48, 50, 46 | 51, 50, 48 |
| 1 / 8 clients, tok/s | 109.70 [104.11, 110.99] / 346.87 [334.56, 348.85] | 107.01 [102.56, 113.96] / 336.10 [334.37, 354.97] | 107.68 [104.75, 112.98] / 339.87 [336.71, 353.36] | 103.58 [101.30, 112.83] / 340.85 [332.56, 344.02] |
| Emitted tokens per verification step | 3.393 [3.383, 3.401] | 3.397 [3.385, 3.422] | 3.442 [3.395, 3.464] | 3.356 [3.328, 3.462] |
| Retention loop, s; exact / 4 | 7.19 [6.59, 7.64]; 1, 2, 2 | 7.51 [6.64, 7.88]; 3, 2, 2 | 6.97 [6.81, 7.82]; 2, 2, 1 | 6.66 [6.63, 6.75]; 2, 2, 3 |
| Tool / edit decode, tok/s | 209.49 [206.40, 212.87] / 121.96 [115.49, 127.18] | 207.14 [206.62, 214.80] / 124.42 [122.32, 127.75] | 210.42 [205.81, 212.16] / 119.37 [115.19, 121.35] | 207.34 [205.20, 210.07] / 123.92 [117.25, 127.37] |
| Tool exact; edit exact / 16 | 16, 16, 16; 3, 6, 4 | 16, 16, 16; 6, 6, 3 | 16, 16, 16; 7, 5, 6 | 16, 16, 16; 1, 4, 3 |
| 8-client media burst graded; summed req/s | 1,526/1,536; 24.82 [24.69, 24.90] | 1,526/1,536; 25.02 [24.59, 25.18] | 1,530/1,536; 24.81 [24.61, 24.98] | 1,528/1,536; 24.95 [24.77, 25.26] |
| `bench.py` code / chat decode, tok/s | 115.9 [115.6, 120.0] / 80.1 [74.3, 80.7] | 117.5 [116.6, 121.2] / 75.6 [74.4, 77.3] | 115.2 [114.6, 116.2] / 75.8 [75.0, 78.9] | 123.5 [119.5, 125.3] / 76.5 [74.1, 80.7] |
| `bench.py` uncached prefill, tok/s: 6,315 / 12,606 / 25,178 / 50,320 tokens | 5,944 / 6,540 / 6,739 / 6,675 | 5,901 / 6,443 / 6,753 / 6,687 | 5,864 / 6,488 / 6,766 / 6,629 | 5,855 / 6,473 / 6,742 / 6,651 |
| Newcomer first token p50 / p95, s | 0.173 / 0.530 | 0.169 / 0.516 | 0.174 / 0.451 | 0.170 / 0.493 |

**Neither export beat CTRL.** For #713 the time per output token changed by +1.9% [−1.3, +4.7], −1.8% [−4.9, +0.5] and −1.3% [−5.5, +2.9]; for the newer kernels by +0.7% [−3.0, +4.2], −0.6% [−5.1, +3.8] and +2.8% [−1.8, +6.7]. The kernels' `bench.py` code decode sat 6.6% above CTRL's while their single-client rate on the cold mix sat 5.6% below it, with overlapping ranges on both, so there is no consistent direction. Upstream qualified #713 on SM120 and claims correctness, not speed; its race times the MoE block alone on random inputs. Neither change is applied.

**Against December 24.** BASE is the OLD arm of the [December 24 comparison](#upstream-recipe-prs-on-the-new-host), now on `flare-0.7.10-vision-3` and after a reboot. This is an unpaired comparison, and no profiler ran. As session medians, its cold mix took 66.78–68.07 s (67.44 then), the single-client rate was 107.0–107.9 tok/s (111.07) and tokens per step were 3.397–3.419 (3.432). Tool decode was 207.1–212.3 tok/s (204.90), on a runtime whose required calls no longer start with prose. Uncached prefill at 50,320 tokens was 6,669–6,695 tok/s, and each of the nine passes was above 6,500, against 6,193 then; we did not find the cause.

### Hyperflare 0.7.11 for the exporter and the runtime

On December 25 and 26 the managed default moved to one release. The Ignition exporter and the Flare runtime are now both built from [Hyperflare 0.7.11](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.11) (`bf94837e…`), where a core exported by Ignition 0.7.9 had been served by a patched Flare 0.7.10. **Over three passes the matched pair showed no measurable difference on the cold mix. It is the default so that both halves come from one revision, not because it is faster.**

- **Release:** the 0.7.11 notes list nothing for one Spark: Ampere preparation, deferred tool loading for the Messages API, multi-rank grammar delivery, `flare models search`, a WDDM copy-engine fix and mDNS-only discovery.
- **Runtime:** the nine runtime patches apply to `bf94837e` unchanged and give the same tree as a rebase. The managed build is `flare-0.7.11-vision` (sha256 `770f88a5…`).
- **Exporter:** `hyperflare-no-gpu-kv-codec.patch` was rebased. Since 0.7.10, Ignition passes export options to peer hosts as a whole, so the patch no longer edits `host_ranks.py`. The other exporter patches, the recipes pin `92d9f7f3` and upstream's Python lock are unchanged.
- **Core:** `gb10-tp1-202612252329`, exported with the arguments of the shipped core into an empty kernel cache on an idle CPU. It took 4,790 s: 1,586 s of kernel tuning and 2,604 s compiling forwards. The 47 GB core cache did not grow; the export verified the existing weight payloads and stored only new executables and metadata.
- **Records:** this profile's core record now carries the exporter release (`…-multi-vision8-0.7.11-…`), so the 0.7.11 runtime is never paired with a core from another exporter.

**Upstream unit tests on the patched trees, CPU only.** `flare-cli`: 449 passed. `helios` library: 3,217 passed and 7 failed. Six of the seven need the template fixtures from `tests/frontend/prepare_templates.py`, which we did not prepare. The seventh, `cancelled_startup_leaves_pending_weight_chunks_untouched`, failed in three of three runs on the patched tree and on unpatched 0.7.11 on this 64 KiB-page host. Exporter, `tests/test_kv_codec.py` and `tests/preparation/test_host_ranks.py`: 66 passed, 2 skipped and 2 failed. Both failures assert something a local patch changes on purpose. One uses `embed_gpu_kv_codec`, the option the codec patch adds, as its example of an unknown export option. The other expects the SM count to be the last element of the forward-cache key, where `hyperflare-forward-cache-python.patch` appends the interpreter version.

**Comparison.** BASE is a launcher copy of `d55ad24` with `flare-0.7.10-vision-3` (sha256 `25d68cdb…`) and the shipped core `gb10-tp1-202612231840`. The matched arm is the new launcher with `flare-0.7.11-vision` and the new core. Both started without `.env`, so both used the managed defaults. One GB10, driver `620.73.04`, kernel `7.3.0-1003-nvidia-64k`. Each block started a fresh server and ran the [December 25 panel](#drafters-hugepages-and-three-upstream-changes); the arm order alternated over three passes. No request failed and every non-zero exit was a grade miss. Receipts are in the ignored `work/bench-20261225/results/m0711`; `table.py m0711 3 BASE M0711` prints every row.

| Median [range] over three passes, or per pass | 0.7.9 export, 0.7.10 runtime | 0.7.11 for both |
|---|---|---|
| Cold mix wall, s | 66.47 [65.01, 67.01] | 67.27 [66.29, 68.07] |
| Cold mix exact / 60 | 46, 47, 49 | 49, 47, 47 |
| 1 / 8 clients, tok/s | 110.71 [107.71, 111.54] / 350.60 [350.59, 356.27] | 111.09 [109.06, 114.42] / 333.53 [333.44, 344.57] |
| Emitted tokens per verification step | 3.421 [3.383, 3.445] | 3.397 [3.381, 3.448] |
| Retention loop, s; exact / 4 | 6.63 [6.32, 6.96]; 2, 1, 2 | 6.79 [6.59, 6.81]; 2, 2, 1 |
| Prefix reuse after removing prior reasoning | 99.96% in every pass | 99.96% in every pass |
| Tool / edit decode, tok/s | 204.38 [199.29, 206.99] / 120.18 [119.86, 123.19] | 210.17 [206.30, 216.02] / 125.37 [124.18, 126.42] |
| Tool exact; edit exact / 16 | 16, 16, 16; 4, 5, 3 | 16, 16, 16; 6, 5, 4 |
| Attachment replay correct | 48/48 in every pass | 48/48 in every pass |
| 8-client media burst graded; summed req/s | 1,523/1,536; 25.08 [24.85, 25.09] | 1,527/1,536; 24.83 [24.70, 24.83] |
| `bench.py` code / chat decode, tok/s | 119.4 [113.3, 122.5] / 75.1 [74.6, 76.5] | 118.4 [114.6, 121.7] / 75.7 [74.0, 77.9] |
| `bench.py` uncached prefill, tok/s: 6,315 / 12,606 / 25,178 / 50,320 tokens | 5,892 / 6,454 / 6,721 / 6,689 | 5,795 / 6,482 / 6,720 / 6,645 |
| Newcomer first token p50 / p95, s | 0.172 / 0.503 | 0.173 / 0.544 |

**No measurable difference on the cold mix.** `compare_draft_mix.py` put the matched pair's time per output token at +0.4%, +2.4% and +1.9% of BASE's, and every 95% paired-burst interval included zero (−2.5 to +4.2, −0.9 to +6.7 and −0.7 to +4.5). Uncached prefill stayed within 2% at every size; a reserved KV-codec partition would cost about a sixth of the SMs.

**Three rows moved outside the other arm's range, in both directions.** The 8-client rate was lower in every pass (−4.9%, −4.9% and −3.3%). The newcomer's p95 first token was higher in every pass (0.457 to 0.652 s, 0.511 to 0.544 s and 0.503 to 0.515 s). Edit decode was 4.3% higher. We did not find the cause. The new core tuned its kernels from an empty cache, and [same-pins re-exports](#drafters-hugepages-and-three-upstream-changes) already differ in 150 to 176 of their 731 kernel selections. No same-pins control was exported this time and no profiler ran, so three passes cannot separate the release from that export's tuning.

**On a network bind.** The operator's server binds `0.0.0.0` with an API key. Restarted on the matched pair, it rejected a request without the key, answered a streamed text request and `visioncheck.py`, ran eight requests on eight active lanes with 8/8 exact answers, and `bench_image_replay.py --mode cache --reps 1` graded 16/16 with 10 cache hits and no paired launches. These are single runs.

### Full suite on the 0.7.11 default

On December 26 we reran the [full suite](#full-suite-after-the-host-update) unchanged on the shipped default at `12f52ae`. The exporter and the runtime are both Hyperflare 0.7.11. `flare-0.7.11-vision` (sha256 `770f88a5…`) serves core `gb10-tp1-202612252329`. The panels, seeds, block order and commands are those of the December 24 suite. Each server started from a launcher copy of that commit without `.env`, so it used the managed loopback defaults. Its command matched the [December 25 matched arm](#hyperflare-0711-for-the-exporter-and-the-runtime) flag for flag. The host is the one from December 24: driver `620.73.04`, kernel `7.3.0-1003-nvidia-64k` and THP defrag `madvise`. **No request failed in any panel.** The suite ran 64 commands on 16 fresh servers. All 13 non-zero exits were grade misses, and every smoke check passed. Raw receipts are in the ignored `work/bench-20261226/`. There, `audit.py` counts failed and incomplete requests, `table.py` prints every row below, and `compare.py` prints the changes and the paired cold-mix intervals.

**This is an unpaired comparison.** The earlier column is the 0.7.9 export on the patched 0.7.10 runtime (`flare-0.7.10-vision-2`, core `gb10-tp1-202612231840`), measured two days before. No profiler ran.

| Median [range] or per pass | December 24, 0.7.9 export on 0.7.10 | December 26, 0.7.11 for both |
|---|---|---|
| Cold mix wall, s (three core passes) | 67.00 [66.69, 67.16] | 65.75 [65.38, 66.12] |
| Cold mix exact / 60 | 49, 49, 49 | 49, 49, 49 |
| 1 / 8 clients, tok/s | 108.17 [107.04, 109.19] / 352.47 [348.36, 352.94] | 113.00 [110.64, 117.72] / 353.79 [351.84, 361.44] |
| Emitted tokens per verification step | 3.381 [3.338, 3.405] | 3.410 [3.391, 3.436] |
| Draft acceptance | 0.547, 0.578, 0.558 | 0.563, 0.541, 0.583 |
| Retention loop, s; exact / 4 | 6.69 [6.59, 7.00]; 2, 2, 2 | 6.72 [6.52, 6.81]; 3, 2, 2 |
| Attachment replay correct | 48/48 each | 48/48 each |
| Tool / edit decode, tok/s | 205.81 [201.52, 214.76] / 119.93 [116.51, 121.57] | 214.29 [214.00, 222.29] / 126.51 [121.23, 131.35] |
| Tool exact; edit exact / 16 | 15, 16, 16; 5, 5, 4 | 16, 16, 16; 5, 3, 5 |
| 8-client media burst graded; summed req/s | 1,526/1,536; 24.90 [24.78, 25.01] | 1,524/1,536; 25.40 [25.24, 25.75] |
| Model protocol: tool calls / edit replay exact / 64 | 64, 64 / 21, 18 | 64, 64 / 16, 22 |
| xhigh repair loop solved / 24; completion tokens | 24, 24; 6,928, 6,796 | 22, 24; 10,419, 7,683 |
| Repair loop high / low / off solved / 12 | 11, 12 / 10, 12 / 10, 8 | 11, 12 / 12, 11 / 7, 6 |
| One-shot repairs off / high / 12 | 8, 10 / 12, 12 | 10, 9 / 12, 12 |
| Public subsets off; high / 36 (hit cap) | 33, 33; 28 (6), 29 (6) | 33, 32; 24 (9), 28 (7) |
| Media screen exact / 80; burst s | 80, 80; 65.69, 66.57 | 80, 80; 65.89, 65.78 |
| Full panel exact / 360; burst s | 357, 359; 320.24, 325.79 | 360, 358; 316.83, 312.72 |
| Context facts / 30; cold 128K / 256K / 980K first token, s | 30; 20.46 / 44.50 / 256.08 | 30; 19.83 / 43.38 / 250.96 |
| `bench.py` code / chat decode, tok/s (three servers) | 116.6 [114.3, 119.8] / 76.4 [75.5, 77.6] | 120.5 [116.8, 121.5] / 78.9 [78.4, 79.0] |
| `bench.py` uncached prefill, tok/s: 6,315 / 12,606 / 25,178 / 50,320 tokens | 5,723 / 6,337 / 6,595 / 6,574 | 5,924 / 6,614 / 6,891 / 6,630 |
| AA AgentPerf 168-turn replay: wall; first token p50 / p95 | 321.59 s; 0.142 / 0.670 s | 278.14 s; 0.140 / 0.639 s |
| Scheduler newcomer exact; first token p50 [range] | 12/12; 0.261 s [0.138, 0.586] | 12/12; 0.287 s [0.137, 0.554] |
| Responses branches exact; median branch, stateless / chained | 16/16 each; 0.121 / 0.119 s | 16/16 each; 0.124 / 0.117 s |

**The speed differences are within what one build shows between sessions.** Against December 24, the cold mix wall fell by 1.9%. The single-client rate rose by 4.5%, tool and edit decode by 4.1% and 5.5%, and uncached prefill by 3.5–4.5% up to 25,178 tokens. The single runs of the long-context first token fell by 2.0–3.1%. The 8-client rate (+0.4%) and the 50,320-token prefill (+0.9%) barely moved. Several of the three-pass ranges do not overlap. The same binary and core, measured on December 25 as the [matched arm](#hyperflare-0711-for-the-exporter-and-the-runtime), differ from this run by as much. The 8-client rate was 333.53 tok/s then and is 353.79 now (+6.1%). The cold mix wall went from 67.27 to 65.75 s (−2.3%), chat decode from 75.7 to 78.9 tok/s (+4.2%), and prefill up to 25,178 tokens rose by 2.0–2.5%. Three passes inside one session understate the drift between sessions on this host. A difference under about 6% against an earlier suite therefore cannot be attributed to the release. `compare_draft_mix.py` agrees for the cold mix. Against the December 24 pass in the same position, time per output token changed by −1.6%, −1.1%, −2.0%, +1.1% and −1.5%, and every 95% paired-burst interval included zero. The lower 8-client rate that the matched pair showed on December 25 did not recur.

**The AA replay is one run.** It took 278.14 s against 321.59 s (−13.5%) for identical work: 168/168 turns, 30,883 output tokens and a 92.8% cached-prompt fraction. The aggregate first-token p50 and p95 moved by under 5%, and two of the eight tasks account for 29.5 s of the 43.5 s saved. The run is 3.0% below the fastest earlier replay, 286.69 s on the previous core. [One AA replay cannot resolve differences under about 15%](#upstream-recipe-prs-on-the-new-host) on this host, so the row does not establish a gain.

**Grade counts moved in both directions.** Three rows had a pass below both December 24 suites: the xhigh repair loop (22/24 against 23–24), the public subsets at high reasoning (24/36 with nine answers at the token cap, against 26–29), and the repair loop with reasoning off (7 and 6 of 12 against 8–11). The media burst total of 1,524/1,536 is also the lowest of the three suites, but each pass graded 508/512, inside the earlier 507–511. Only the repair loop with reasoning off moved in both passes, so we retested it.

#### Repair loop with reasoning off

One attempt per case is too few to judge, so we ran a paired check. Eight fresh servers alternated the previous pair and the 0.7.11 pair in the order BASE, NEW, NEW, BASE, BASE, NEW, NEW, BASE. BASE is the December 25 control arm: launcher copy `d55ad24`, `flare-0.7.10-vision-3` (sha256 `25d68cdb…`) and core `gb10-tp1-202612231840`. NEW is the server of the suite. Each block ran the suite's command, `tools/bench_repair_loop.py --effort off --max-tokens 3072`, once for each of five seeds: 61937, 71863, 30011, 30013 and 30029. Both arms used the same five. That gives 240 attempts per arm over 12 cases. No receipt was incomplete. `loop_ab.py` in `work/bench-20261226/` prints every figure below.

| 240 attempts per arm | 0.7.9 export on 0.7.10 | 0.7.11 for both |
|---|---|---|
| Solved | 185 (77.1%) | 168 (70.0%) |
| Solved per block / 60 | 47, 46, 45, 47 | 44, 41, 42, 41 |
| `batches` solved / 20 | 18 | 11 |
| `round-away` solved / 20 | 16 | 9 |
| The other ten cases solved / 200 | 151 | 148 |
| Completion tokens per turn; tool calls per attempt | 27.9; 2.89 | 28.6; 2.84 |

**The 0.7.11 pair solved about 7 points fewer, and two cases account for it.** Paired over the 60 seed-and-case cells, the difference is −7.1 points with a 95% bootstrap interval of −13.3 to −1.2 and a sign-flip p of 0.036. Every 0.7.11 block scored below every 0.7.10 block. A Fisher exact test over attempts gives p = 0.098, but that test treats repeats of one case as independent. The suite's 7 and 6 of 12 overstated the gap. In the paired check, seed 61937 solved 8, 10, 8 and 10 of 12 on 0.7.11. The loop uses `tool_choice: "auto"`, so the [required-call grammar change](#required-qwen-tool-calls-start-at-the-call) does not apply, and turn lengths and call counts match. We did not separate the runtime from the re-exported core, which tuned its kernels from an empty cache. Loops with reasoning on and one-shot repairs did not move in the suite. This is evidence of a small drop in one setting, not of a general quality change.

#### Runtime and core crossover

To separate the runtime from the core, twelve fresh servers crossed both runtimes with both cores. Arm `RC` names the runtime and then the core: `0` is the BASE item above (`flare-0.7.10-vision-3` or core `gb10-tp1-202612231840`), `1` is the 0.7.11 item (`flare-0.7.11-vision`, sha256 `770f88a5…`, or core `gb10-tp1-202612252329`). The order was 00, 01, 11, 10, 11, 10, 00, 01, 10, 01, 00, 11. Each server listened on a private loopback port with the suite's flags and ran the same five seeds as the paired check, 60 attempts, plus six attempts at `batches` and `round-away` with three new seeds (41017, 41113 and 41357). That gives 180 attempts per arm on the main panel. All 792 repairs completed: 1,803 chat requests and no request error or timeout. Every first prompt was cold and identical across arms. `analyze.py` in `work/bench-20261226/trace-w43lzqb8/` checks the server identities and regrades each answer.

| 180 attempts per arm | 00 | 10 | 01 | 11 |
|---|---:|---:|---:|---:|
| Solved | 125 (69.4%) | 134 (74.4%) | 119 (66.1%) | 132 (73.3%) |
| Solved per server / 60 | 39, 45, 41 | 45, 41, 48 | 39, 39, 41 | 43, 41, 48 |
| `batches` + `round-away` solved / 30 | 19 | 16 | 12 | 19 |
| The same two cases, new seeds / 18 | 11 | 11 | 13 | 9 |

**The drop did not reproduce.** The 0.7.11 pair solved 3.9 points more than the previous pair, with a paired 95% bootstrap interval over the 60 seed-and-case cells of −2.8 to +10.6. Averaged over both cores, the 0.7.11 runtime solved 6.1 points more (+0.3 to +12.2). Averaged over both runtimes, the 0.7.11 core solved 2.2 points fewer (−7.5 to +3.1). The interaction was +2.2 (−8.3 to +12.2). Within a single arm, 18 to 27 of the 60 cells changed outcome between its three servers, and the two cases that carried the first gap scored 12 to 19 of 30 depending on the arm. The first check's gap is within that variation. Most failed attempts returned a wrong expression value, in every arm. We keep 0.7.11 for both the exporter and the runtime.

### Chunk-end checkpoints (PR #1352)

[Upstream PR #1352](https://github.com/NVIDIA/hyperflare-inference/pull/1352) (head `8598758f`) lets a prefill step also checkpoint the end of the last full chunk of one long message. It does so only when snapshot rows are free, the copy fits the request's extra-work allowance and the remaining text is short enough to end in a terminal prefill graph. Before it, an edit near the end of one long message reused nothing on its first try, because the only checkpoints inside one message were the prompt end and earlier message boundaries. We ported its three commits onto the nine runtime patches as [one patch](patches/hyperflare-pr1352-chunk-end-checkpoints.patch); it overlaps #1270 only in `checkpoints.rs`, and both behaviours are kept. The scheduler unit tests passed 709 with 5 ignored, against 694 with 5 ignored before the port.

Four fresh servers ran the shipped core `gb10-tp1-202612252329` with the default flags in the order A1, B1, B2, A2. A is `flare-0.7.11-vision` (sha256 `770f88a5…`); B is the same nine patches plus #1352 (sha256 `4a911314…`). The two launcher copies differed only in that binary, and their dry-run plans were identical. Each server first ran [`tools/bench_chunk_tail.py`](tools/bench_chunk_tail.py) with three trials and two untimed warm-up pairs, then the non-regression panels below. Each pair sends a cold single-message prompt with `max_tokens` 1 and then the same prompt with only its last ~30-token note changed, in a fresh private namespace. `work/bench-1352/compare.py` prints every row.

| Tokens after the last full 4,096-token chunk | Pairs per arm | Edits that reused the prefix, A / B | Edit first token when reused | Otherwise (medians) |
|---|---:|---:|---:|---:|
| 63, 128 and 240 (prompts of 12,352, 16,512 and 20,720) | 18 | 0 / 6 | 0.084–0.167 s | 1.93–3.23 s |
| 2,048 (14,336 and 22,528) | 12 | 0 / 0 | – | 2.26–3.47 s |
| 3,581 and 4,096 (15,872 and 24,576) | 12 | 0 / 0 | – | 2.50–3.73 s |

**When it fires, the first edit reaches its first token 20–33 times sooner, but it fired in a third of the short-tail pairs.** A reused edit restored every whole chunk before the change: 12,288, 16,384 or 20,480 tokens. The cold prompt that took the extra copy was at most 1.1% slower to its first token than on A. A code reading of the receipts' counters, not a trace, gives three reasons for the misses. Earlier pairs' checkpoints share the snapshot pool, and the new checkpoint never evicts one, so it is skipped when rows run out. One published chunk-end checkpoint lost its lookup key when the cache compacted it. A 2,048-token tail ran a chunk cover whose second-to-last step stops more than 3,072 tokens before the end, outside the only terminal graph of this core, which blocks the cut. A server whose snapshot rows are full will capture less often than this fresh one.

| Two servers per arm | A1, A2 | B1, B2 |
|---|---|---|
| Cold mix wall, s; exact / 60 | 66.31, 66.27; 49, 45 | 66.90, 67.51; 50, 48 |
| 1 / 8 clients, tok/s | 109.6 / 340.9, 112.6 / 337.8 | 107.3 / 349.6, 116.0 / 331.0 |
| Retention loop, s; reuse after removing reasoning | 6.84, 6.82; 99.96% | 6.86, 6.64; 99.96% |
| Tool / edit decode, tok/s | 225.1 / 131.5, 220.7 / 131.9 | 211.9 / 124.7, 214.4 / 127.1 |
| Code edits, definition last, cold / follow-up s | 16.02 / 8.82, 16.03 / 8.87 | 15.94 / 8.76, 16.06 / 8.99 |
| Scheduler probes exact; newcomer first token p50 | 12/12, 12/12; 0.169, 0.168 s | 12/12, 12/12; 0.167, 0.168 s |
| 504-request mixed panel exact / 360; burst s | 359, 358; 312.48, 309.31 | 359, 357; 312.89, 312.83 |

**No measurable difference elsewhere.** No request failed in any panel. Tool and edit decode were 3–6% lower on both B servers, but those prompts have about 500 tokens, far below the 8,193-token minimum for a chunk-end cut, and their accepted drafts matched (1,501–1,521 per server). The shipped build alone spread 214.0–222.3 / 121.2–131.4 tok/s over three servers of the December 26 suite. On the mixed panel both arms did the same checkpoint work: 913–938 snapshot publications and 2.01–2.04 s of extra checkpoint work per server. The managed runtime now includes #1352. The installed runtime is a fresh build of the same source and patches (sha256 `2b161f71…`); these builds are not byte-for-byte reproducible.

### Full suite with chunk-end checkpoints and code focus

On December 26, after the #1352 port and the `--focus auto` client default landed, we reran the [full suite](#full-suite-on-the-0711-default) at `16088d7`. The runtime is `flare-0.7.11-vision-6558b584f94c` (sha256 `2b161f71…`). The core is still `gb10-tp1-202612252329`. The panels, seeds, block order and commands are those of the first December 26 run, and each server again started from a launcher copy without `.env`. **No request failed in any panel.** The suite ran 64 commands on 16 fresh servers. All 13 non-zero exits were grade misses. Raw receipts are in the ignored `work/bench-20261226b/`. The `audit.py`, `table.py` and `compare.py` scripts in `work/bench-20261226/` take a suite directory, so `python3 -B compare.py ../bench-20261226 ../bench-20261226b` prints the comparison below.

**This is an unpaired comparison of two runs on one day.** The earlier column is the first December 26 run, on `flare-0.7.11-vision` (sha256 `770f88a5…`) without #1352. No profiler ran.

| Median [range] or per pass | First run, 0.7.11 | Rerun, 0.7.11 with #1352 |
|---|---|---|
| Cold mix wall, s (three core passes) | 65.75 [65.38, 66.12] | 66.91 [66.12, 67.10] |
| Cold mix exact / 60 | 49, 49, 49 | 45, 47, 48 |
| 1 / 8 clients, tok/s | 113.00 [110.64, 117.72] / 353.79 [351.84, 361.44] | 113.17 [100.79, 113.96] / 355.49 [348.72, 362.42] |
| Emitted tokens per verification step | 3.410 [3.391, 3.436] | 3.398 [3.368, 3.411] |
| Retention loop, s; exact / 4 | 6.72 [6.52, 6.81]; 3, 2, 2 | 6.60 [6.55, 6.73]; 2, 2, 2 |
| Attachment replay correct | 48/48 each | 48/48 each |
| Tool / edit decode, tok/s | 214.29 [214.00, 222.29] / 126.51 [121.23, 131.35] | 215.78 [214.61, 219.47] / 125.05 [120.28, 126.10] |
| Tool exact; edit exact / 16 | 16, 16, 16; 5, 3, 5 | 16, 16, 16; 3, 7, 4 |
| 8-client media burst graded; summed req/s | 1,524/1,536; 25.40 [25.24, 25.75] | 1,530/1,536; 25.51 [25.41, 25.71] |
| Model protocol: tool calls / edit replay exact / 64 | 64, 64 / 16, 22 | 64, 63 / 21, 18 |
| xhigh repair loop solved / 24; completion tokens | 22, 24; 10,419, 7,683 | 24, 24; 6,759, 5,994 |
| Repair loop high / low / off solved / 12 | 11, 12 / 12, 11 / 7, 6 | 10, 11 / 10, 11 / 7, 9 |
| One-shot repairs off / high / 12 | 10, 9 / 12, 12 | 10, 10 / 12, 12 |
| Public subsets off; high / 36 (hit cap) | 33, 32; 24 (9), 28 (7) | 32, 33; 29 (4), 30 (4) |
| Media screen exact / 80; burst s | 80, 80; 65.89, 65.78 | 80, 80; 64.61, 65.11 |
| Full panel exact / 360; burst s | 360, 358; 316.83, 312.72 | 359, 359; 317.48, 319.67 |
| Context facts / 30; cold 128K / 256K / 980K first token, s | 30; 19.83 / 43.38 / 250.96 | 30; 19.87 / 43.42 / 250.84 |
| `bench.py` code / chat decode, tok/s (three servers) | 120.5 [116.8, 121.5] / 78.9 [78.4, 79.0] | 113.5 [113.4, 114.7] / 77.6 [77.5, 82.4] |
| `bench.py` uncached prefill, tok/s: 6,315 / 12,606 / 25,178 / 50,320 tokens | 5,924 / 6,614 / 6,891 / 6,630 | 6,018 / 6,606 / 6,865 / 6,833 |
| AA AgentPerf 168-turn replay: wall; first token p50 / p95 | 278.14 s; 0.140 / 0.639 s | 301.83 s; 0.140 / 0.634 s |
| Scheduler newcomer exact; first token p50 [range] | 12/12; 0.287 s [0.137, 0.554] | 12/12; 0.304 s [0.137, 0.592] |
| Responses branches exact; median branch, stateless / chained | 16/16 each; 0.124 / 0.117 s | 16/16 each; 0.126 / 0.117 s |

**Most rows did not move.** The cold mix wall rose by 1.8% with overlapping ranges, and `compare_draft_mix.py` puts every pass's change in time per output token inside a 95% paired-burst interval that includes zero (+0.6%, +1.3%, +2.4%, −1.1% and +2.0%). The 1- and 8-client rates, tool and edit decode, the media burst and the long-context first tokens changed by 1.2% or less. Two three-pass ranges do not overlap: `bench.py` code decode fell by 5.8% and the 50,320-token prefill rose by 3.1%. The other three prefill sizes changed by 1.6% or less. In its own trial #1352 added a checkpoint copy that made a cold prompt up to 1.1% slower, so we do not credit it with the faster 50,320-token row.

**The AA replay is one run.** It took 301.83 s against 278.14 s (+8.6%) for identical work: 168/168 turns, 30,883 output tokens and a 92.8% cached-prompt fraction. Its first-token p50 and p95 moved by under 1%. One AA replay cannot resolve differences under about 15% on this host.

**Some counts were lower.** Cold-mix exact scores were 45, 47 and 48 of 60, where the first run scored 49 in every pass. The whole drop came from the edit task, at 0–4 of 15 per pass. The control servers of the [#1352 trial](#chunk-end-checkpoints-pr-1352), on the first run's runtime, had already scored 49 and 45. Single passes also scored lower on tool calls (63/64) and on the repair loop at high reasoning (10 and 11 of 12, against 11 and 12). Each of these rows rests on 12 to 64 attempts per pass, and we did not retest them. Fewer public answers at high reasoning hit the token cap (4 against 7–9), and the xhigh loops used 29.5% fewer completion tokens. Both rows measure how long the model reasons, not how fast the server runs.

#### Alternating checks of the runtime

We tested the cold-mix edit score, code decode and the scheduler with the two runtimes taking turns. Eight fresh servers ran each check in the order O, N, N, O, O, N, N, O. O is the first run's runtime (`770f88a5…`, launcher copy `12f52ae`). N is the #1352 runtime (`2b161f71…`, launcher copy `16088d7`). Both served the same core with the same flags. The first check ran `model/tools/bench_draft_mix.py --split benchmark` once per server; all 720 requests succeeded. The second ran `tools/bench.py --seed 8321` and then `tools/bench_scheduler.py`. `work/bench-20261226b/ab_report.py` prints every row; `mix_ab.sh` and `dec_ab.sh` in the same directory ran the checks.

| Four servers per arm | O, first run's runtime | N, #1352 runtime |
|---|---|---|
| Cold mix exact / 60 | 50, 49, 47, 48 | 46, 46, 48, 50 |
| Edit task exact / 15 | 5, 4, 2, 3 | 1, 1, 3, 5 |
| Config, Python and tool tasks exact / 45 | 45 each | 45 each |
| Cold mix wall, s | 67.79 [66.47, 68.76] | 68.31 [67.76, 68.97] |
| `bench.py` code / chat decode, tok/s | 116.3 [112.2, 120.7] / 81.15 [78.4, 82.8] | 118.6 [114.4, 134.3] / 77.45 [74.8, 81.0] |
| `bench.py` uncached prefill at 50,320 tokens, tok/s | 6,766 [6,517, 6,845] | 6,759 [6,495, 6,855] |
| Scheduler newcomer exact; first token p50 | 12/12 each; 0.237 s [0.235, 0.245] | 12/12 each; 0.237 s [0.182, 0.257] |

**The decode and scheduler differences did not reproduce, and the edit gap is not significant at this size.** The edit task scored 14/60 on O and 10/60 on N (Fisher p = 0.49), and the whole cold mix 194 and 190 of 240 (p = 0.73). Four servers per arm cannot rule out a small drop in the edit score; a clear verdict would need many more passes. #1352 acts only on one message of at least 8,193 tokens, and the longest cold-mix edit prompt has 450 tokens. The larger edit samples of the suite also did not move: edit replay scored 39/128 against 38/128 in the first run, and the tool-loop edits 14/48 against 13/48. Code decode was 2.0% higher on N with overlapping ranges, so the suite's −5.8% did not recur. Chat decode was 4.6% lower on N, but O alone spread from 78.4 to 82.8 tok/s. The scheduler newcomer p50 was identical. The managed default stays as shipped at `16088d7`.

### Unbound v2.0 against v1.4

[Unbound v2.0](README.md#alternative-checkpoints-and-prefill) (`QWEN4_TARGET=unbound-v2`) republishes shards 6–10, which hold the routed experts and vision weights. Its configuration, index and FP8 embedding table are byte-identical to v1.4. We exported both from the verified snapshots with the managed `exporter-0.7.9-multi-vision`, with identical export flags and one state directory. The v2.0 export reused the kernel tuning cached by the v1.4 export, since every shape matches. Both cores were served by the managed `flare-0.7.9-vision-2` runtime with the default settings: eight lanes, 393,216 KV tokens, balanced scheduling, `--no-scheduler-cost-cache` and eight attachment-cache entries. We used the model protocol in [Running a signed comparison](#running-a-signed-comparison) and added the 504-request `--panel full` on a fresh server. Pass 1 ran v1.4 and then v2.0, including a 1M-token `--panel context` server for each. Pass 2 repeated the main panel in reverse order.

| Two passes each | v1.4 | v2.0 |
|---|---|---|
| Cold mix wall, s | 71.21, 69.99 | 69.54, 70.64 |
| Cold mix exact / 60 | 46, 49 | 48, 49 |
| Cold mix draft acceptance | 0.566, 0.561 | 0.570, 0.549 |
| Tool calls exact / 64 per pass (plain and `--auto-tools`, two seeds) | 64, 64 | 63, 64 |
| Edit replay exact / 64 per pass | 20, 18 | 19, 15 |
| xhigh repair loop solved / 24 | 24, 24 | 24, 23 |
| xhigh repair loop completion tokens, both seeds | 7,343; 7,674 | 10,176; 8,968 |
| xhigh repair loop seconds per success | 3.27, 3.23; 3.67, 3.16 | 4.18, 4.11; 3.96, 4.07 |
| Repair loop high / low / off solved / 12 | 11, 12 / 10, 11 / 10, 9 | 10, 11 / 9, 12 / 8, 8 |
| One-shot repairs off / high / 12 | 8, 10 / 12, 11 | 8, 10 / 12, 12 |
| Public subsets off / 36 | 30, 33 | 30, 33 |
| **Public subsets high / 36 (hit cap)** | **30 (4), 29 (6)** | **26 (9), 24 (9)** |
| Public high median reasoning tokens | 97.5, 141.5 | 155.0, 148.5 |
| Media screen exact / 80; burst s | 80, 79; 69.11, 67.95 | 80, 80; 66.99, 67.25 |
| Full panel exact / 360; burst s | 359, 359; 334.82, 330.32 | 359, 358; 328.39, 328.84 |
| Context facts / 30 (pass 1) | 30 | 30 |
| Cold 128K / 256K / 980K first token, s (pass 1) | 21.17 / 49.49 / 283.54 | 20.45 / 44.30 / 254.72 |

**v2.0 does not replace v1.4 as the default.** With thinking off it matched v1.4 on public cases and one-shot repairs. With thinking on, it used 27% more completion tokens on the xhigh repair loops (19,144 versus 15,017 over both passes), and the mean time per success rose 22% (4.08 versus 3.33 s). On the public subsets at the 1,024-token high budget, it hit the cap 9 times in each pass versus 4 and 6 times. It solved 26 and 24 cases versus 30 and 29. Two later v1.4 passes on the 0.7.10 runtime solved 26 and 28 ([full suite](#full-suite-on-the-shipped-0710-default)), so the gap in solved cases is within run-to-run variation. The cap hits remain: 9 and 9 for v2.0 versus 4, 6, 7 and 6 across four v1.4 passes. So does the longer reasoning. A larger reasoning budget might recover those answers, but we did not test one. Paired time per output token on the cold mix changed by −2.52% [−6.75, +0.71] in pass 1 and +0.58% [−1.85, +2.69] in pass 2, so no decode speedup is established. The full panel finished 1.2% sooner (medians). The single context pass was faster at every length, but three later v1.4 runs took 255.47–257.77 s at 980K, close to v2.0's 254.72 s. The thinking-off repair loop solved 16 of 24 versus 19 of 24, and edit replays matched 34 versus 38 of 128. Every other exact count differed by at most one per pass. The non-zero exits are benchmark grade misses written after each receipt, not request failures.

### Shared KV capacity

The default `CONTEXT` is now 393,216 shared KV tokens instead of 262,144. With the smaller budget, a 256K prompt whose reasoning budget closed had no room for its checkpoint, so Flare read the whole prompt a second time.

We compared four capacities on December 23 with the signed 0.7.9 default core: Unbound with Dari, `dflash2-mxfp8`, eight lanes, two image slots, eight attachment cache entries, balanced scheduling and `SCHEDULER_COST_CACHE=0`. Each capacity started a fresh server for each of five rounds, and the capacity order rotated between rounds. A round sends ten cold waves with fresh cache salts: one 256K prompt, 32K + 4K, two 64K + two 4K, four 64K + four 8K, and eight 16K prompts. Each wave ran once with a 64-token reasoning budget and once without one. Every prompt asks for three six-digit shelf numbers placed at 5%, 50% and 95% of a synthetic inventory. Sampling was temperature 0.7, top-p 0.95, top-k 20.

| Shared KV tokens | 262,144 | 294,912 | 327,680 | **393,216** |
|---|---:|---:|---:|---:|
| KV cache, GiB | 3.2 | 3.5 | 3.9 | 4.5 |
| Snapshot slots | 36 | 40 | 45 | 54 |
| Round time, s, median [range] | 380.05 [370.70, 400.50] | 334.57 [323.47, 335.85] | 314.28 [309.54, 342.01] | **304.59 [299.87, 321.21]** |
| Paired change, rounds faster | | −12.2%, 5/5 | −15.5%, 5/5 | **−19.8%, 5/5** |
| One 256K prompt, budget closed, s | 92.83 [92.41, 93.04] | 47.15 [46.89, 47.27] | 46.95 [46.89, 47.02] | 46.95 [46.74, 47.20] |
| Four 64K + four 8K, budget closed, s | 82.41 [73.63, 95.48] | 83.67 [74.59, 85.65] | 64.18 [61.59, 90.13] | **54.45 [52.94, 71.81]** |
| Waves without a budget, s | 149.89 | 148.91 | 148.82 | 148.97 |
| Prompt tokens read again, five rounds | 2,418,692 | 1,020,747 | 698,003 | 330,211 |
| Ordered answers / 230 | 229 | 227 | 227 | 229 |
| Exact answers / 230 | 224 | 221 | 223 | 223 |

No run preempted KV pages or cancelled a request. The lowest `MemAvailable` fell from 65.62 to 64.25 GiB. Waves of one to four clients finished within 0.5% of the 262,144-token time; only the large prompts gained.

The larger budget has a cost when several long prompts arrive with short ones. At 262,144 tokens the four 64K + four 8K wave ran at most six or seven requests at once and queued the rest, so the 8K requests finished sooner. At 393,216 all eight ran together:

| Four 64K + four 8K, 8K requests | 262,144: p50 / p95, s | 393,216: p50 / p95, s |
|---|---|---|
| No reasoning budget | 10.38 / 12.44 | 12.99 / 16.18 |
| 64-token budget | 18.24 / 26.72 | 22.64 / 31.28 |

Set `CONTEXT=262144` if short replies during heavy long-prompt bursts matter more than finishing the burst, or if the 1.3 GiB is needed elsewhere. Exact-answer counts include sampled replies that added text after the correct numbers; the panel does not distinguish accuracy between capacities.

To repeat one round, start a fresh server for each capacity and use the same seed. Rounds above used seeds 86200 through 86600:

```bash
./start.sh --context 393216
python3 -B tools/bench_kv_capacity.py --seed 86200 --receipt work/kv-393216-86200.json
./stop.sh
```

### Sharpening the proposals

`DFLASH_DRAFT_SCALE` multiplies Dari's corrected scores, not the target logits. The probability used to verify a proposal is the one used to sample it. We signed one core per setting, with **no learned cutoff**. The first pass used the original default, 1.15, 1.00, 1.05, 1.10 and 1.20, with other experiments in between. The contiguous repeat used 1.20, 1.10, 1.05, 1.15, 1.00 and the default. In particular, 1.15 preceded 1.00 both times. The neutral **1.00** export runs the same experimental recipe as the sharpened variants. The existing default and the neutral export reported the same preparation options, but their captured graphs were not identical.

| Draft scale | 180 requests, s | Output tok/s | P95 first delta | Accepted / offered | Time/token vs default | Time/token vs neutral, paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Existing default | 151.78 | 218.55 | 1.563 s | 55.21% | — | +5.45% [+3.63, +7.12] |
| 1.00 | 143.95 | 230.46 | 1.498 s | 52.97% | −5.17% | — |
| 1.05 | 148.71 | 223.02 | 1.561 s | 52.44% | −2.00% | +3.34% [+1.37, +5.34] |
| 1.10 | 151.00 | 223.33 | 1.478 s | 52.45% | −2.14% | +3.19% [+0.78, +5.78] |
| 1.15 | 143.68 | 230.96 | 1.396 s | 54.30% | −5.37% | −0.22% [−2.06, +1.68] |
| 1.20 | 146.38 | 227.27 | 1.483 s | 52.11% | −3.83% | +1.41% [−0.81, +3.60] |

Each row pools two runs. The paired intervals keep both observations of a workload/concurrency together, resampling those 24 groups 4,000 times (seed 18355). The 1.15 vs 1.00 change was −0.82% in the first run and +0.39% in the second. **The older core is not a control for sharpening alone.** The 5.37% advantage over it almost disappears on the neutral comparison.

| Draft scale | Cold exact / 120 | Replay edits / 64 | Xhigh repairs / 48 | Seconds per solve | Mixed screen / 160 |
|---|---:|---:|---:|---:|---:|
| Existing default | 95 | 19 | 48 | 3.83 | 160 |
| 1.00 | 98 | 20 | 47 | 3.72 | 158 |
| 1.05 | 94 | 19 | 46 | 3.78 | 160 |
| 1.10 | 93 | 14 | 48 | 3.23 | 160 |
| 1.15 | 96 | 21 | 47 | 3.45 | 160 |
| 1.20 | 97 | 22 | 44 | 3.66 | 160 |

All six got 64/64 separate required tool selections and typed arguments right. These are repeated measurements of the same cases and seeds, **not** 48 unique repairs. At 1.10 the two runs used 13,286 total repair tokens against the default's 15,498; the model spent less time producing fewer tokens, despite slower cold time per token than 1.00. At 1.20 the best individual cold grade (50/60) coincided with the worst repair result (21/24). We would not select a scale by either peak alone.

### Calibrating proposal length for active lanes

A separate trace-only 1.15-scale core and [adaptive runtime](README.md#experimental-native-builds) ran 90 requests each in three fresh processes. Each run recorded **90 distinct opted-in streams**: 4,589 training rounds, 4,587 calibration rounds and 4,594 test rounds. Across these and the timing split, all 360 request fingerprints were distinct. The confidence model predicts rejection from selector peak bin, draft depth and their interaction. It does not train on undelivered positions. Grammar-constrained rows do not contribute training labels.

On 14,740 reached test positions the calibrated Brier score was **0.0974**, versus 0.1559 for a constant training-set rejection rate (lower is better). The active-lane policy uses observed live rows rather than the padded graph size. For the measured-price variant, within groups of equal live rows, captured batch and first-lane context bin, the fitted marginal cost of an extra packed row was 1.094 / 0.683 / 0.412 ms. In units of emitted tokens those prices were 0.110 / 0.156 / 0.171 for 1 / 2–4 / 5+ live rows. They came from 325 / 671 / 265 eligible calibration launches with width variation. The dataset is short-context. Neither the context bins nor the measured GPU timings indicate how expensive verification would be at 256K.

| Calibration policy | Survival thresholds | Test slots withdrawn | Accepted proposals lost | Estimated net benefit at common measured prices |
|---|---|---:|---:|---:|
| One threshold, fixed price 0.15 | 0.15 | 4,829 | 240 | 537 token equivalents |
| Three thresholds, fixed price 0.15 | 0.30 / 0.20 / 0.10 | 4,729 | 276 | 472 |
| Three thresholds, measured prices | 0.10 / 0.20 / 0.15 | 5,033 | 281 | 531 |

These estimates are **not measured throughput**. Withdrawing a proposal need not reduce the packed graph size. We priced all three policies with the same fitted costs in the last column; the fit tool itself reports benefit at its own selected price. To reproduce the policies, use `DFLASH_DRAFT_SCALE=1.15`, `DFLASH_HYBRID=learned` and the exact `DFLASH_CUTOFF_MODEL` string in table order:

```text
v1:4.644882589,-6.430165364,-0.178324253,-2.085993405,0.15
v2:4.644882589,-6.430165364,-0.178324253,-2.085993405,0.3,0.2,0.1
v2:4.644882589,-6.430165364,-0.178324253,-2.085993405,0.1,0.2,0.15
```

### Do the cutoffs save time?

We removed tracing, exported each policy separately and measured the reserved 90-request split, the two agent seeds and the 128-request media screen. The four rows below all use **scale 1.15** on Flare 0.7.5. The first row is the uncut 1.15 run from the scale sweep, not an additional trial. The fixed and measured prices come from calibration, not from these timings.

| Policy | Accepted / offered | Total cold wall | Output tok/s | P95 first delta | Grade / 60 | Edits / 32 | Repairs / 24 · s per solve | Time/token vs uncut, paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No cutoff | 11,802 / 21,838 | 71.36 s | 232.57 | 1.29 s | 49 | 10 | 23 · 3.32 | — |
| One fixed-price threshold | 11,803 / 17,060 | 70.41 s | 235.45 | 1.47 s | 48 | 14 | 23 · 3.41 | −1.23% [−4.56, +1.83] |
| By lane count, fixed price | 11,688 / 17,168 | 75.29 s | 220.49 | 2.34 s | 50 | 7 | 23 · 3.89 | +5.48% [+1.50, +11.27] |
| By lane count, measured prices | 11,703 / 16,894 | 71.79 s | 231.05 | 1.63 s | 49 | 12 | 22 · 3.72 | +0.66% [−1.87, +3.73] |

All four got 32/32 required calls and 80/80 graded media answers. The measured-price rule cut offers by 22.6% and raised acceptance from 54.0% to 69.3%, **but did not increase accepted work or reduce waiting** in this run. The single threshold had the lowest total time; its paired interval included no change.

### Refitting the lane policy at each draft scale

We repeated training, calibration and testing **separately at each scale**. Across all five scales that is 1,350 traced requests and 69,784 per-request round records. The same inputs appear at every scale; the four splits within a scale have 360 distinct request fingerprints. Each measured-price fit passed its held-out cost check. We checked that the compiled model string exactly matched that scale's fit and tracing was disabled before measuring throughput.

| Scale | Cutoffs: 1 / 2–4 / 5+ | Test Brier | Acceptance, uncut → cut | Cold wall | P95 first delta | Grade / 60 | Repairs / 24 · s per solve | Time/token vs same scale uncut, paired 95% interval |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | .08 / .12 / .15 | .0914 | 52.8 → 68.3% | 72.72 s | 1.56 s | 50 | 23 · 4.44 | +0.95% [−1.73, +3.87] |
| 1.05 | .04 / .12 / .15 | .0929 | 52.4 → 67.8% | 75.42 s | 2.35 s | 47 | 24 · 3.27 | +0.83% [−4.05, +8.22] |
| 1.10 | .12 / .20 / .15 | .0938 | 52.6 → 70.2% | 74.10 s | 1.85 s | 48 | 24 · 3.38 | +2.33% [−1.40, +6.95] |
| 1.15 | .10 / .20 / .15 | .0974 | 54.0 → 69.3% | 71.79 s | 1.64 s | 49 | 22 · 3.72 | +0.66% [−1.87, +3.73] |
| 1.20 | .12 / .12 / .20 | .0920 | 52.4 → 69.7% | 72.68 s | 1.50 s | 46 | 24 · 3.77 | −0.66% [−5.22, +4.92] |

The 1.15 row is the same measured-price run as above. Each comparison uses the first uncut run at that scale, not the faster of the two. For comparison the existing default took 76.63 s for 48/60 and 3.47 s per successful repair on its first run. All five fits got 32/32 required tool calls and 80/80 graded media answers. **No cutoff reliably saved time on the cold mix.** Conditioning on fewer, stronger proposals improved the acceptance ratio at every scale.

For exact reproduction, set `DFLASH_HYBRID=learned`, `DFLASH_DRAFT_SCALE` as above and the matching `DFLASH_CUTOFF_MODEL`. The 1.15 string is the third in [the calibration section](#calibrating-proposal-length-for-active-lanes); here are the others:

```text
1.00  v2:4.518844289,-6.612533486,0.050865226,-1.91589975,0.08,0.12,0.15
1.05  v2:4.504198269,-6.501252146,0.110388956,-2.006432093,0.04,0.12,0.15
1.10  v2:4.718278299,-6.667028203,0.068322656,-2.125434653,0.12,0.2,0.15
1.20  v2:4.921293014,-6.764762483,0.067221548,-2.112874568,0.12,0.12,0.2
```

### Fixed-output agent replay

We ran the [pinned AA AgentPerf Local traces](README.md#verification-and-compatibility) twice for each of 18 configurations, one active client at a time. Each pass started a new server, **not** a continuation from another arm. All 6,048 measured turns met their exact budgets: 2,538,856 prompt tokens and 30,883 completion tokens per pass. Prompt-token reuse ranged from 92.34% to 92.37%. We matched the eight per-task token counts, sampling, trace revision and explicit namespace. One interrupted pass produced no complete receipt and was restarted from turn one. No partial time is included.

Use the same verified local traces on every server. After `python3 tools/bench_agentperf.py --prepare`, run this on a fresh, idle endpoint for each pass:

```bash
python3 -B tools/bench_agentperf.py --port 8888 --seed 4321 --output-token-policy exact \
  --cache-namespace 78131648589523704131741985791406 > "$(mktemp work/agent-replay.XXXXXXXX)"
```

The table follows the first pass order; the second ran in reverse. Times are sums of request wall times, excluding startup. The repository column averages the 108 Django and Sphinx turns only. P95 is first streamed token including the role header, not first visible text. Sampling can change the generated content even with identical budgets. **This is a serving replay, not a task-quality score or a canonical AgentPerf result.** No tools were executed.

| Configuration | Pass A / B, s | Mean s | vs 0.7.5 control | Repository mean s | P95 first token A / B, ms |
|---|---:|---:|---:|---:|---:|
| Previous stock 0.7.5 default | 373.28 / 316.99 | 345.13 | — | 134.92 | 833 / 790 |
| Fresh uncached 0.7.5 recipe | 367.69 / 320.88 | 344.28 | −0.25% | 132.60 | 854 / 832 |
| NEXT, no changes | 366.39 / 327.25 | 346.82 | +0.49% | 136.94 | 842 / 836 |
| 1.00 | 360.58 / 361.98 | 361.28 | +4.68% | 136.76 | 881 / 820 |
| 1.00 + measured cutoff | 338.40 / 357.50 | 347.95 | +0.82% | 135.17 | 816 / 828 |
| 1.05 + measured cutoff | 346.70 / 334.57 | 340.63 | −1.30% | 134.00 | 863 / 812 |
| 1.05 | 363.72 / 342.97 | 353.35 | +2.38% | 131.27 | 856 / 817 |
| 1.10 | 365.13 / 352.37 | 358.75 | +3.94% | 136.70 | 841 / 819 |
| 1.10 + measured cutoff | 343.38 / 310.05 | 326.72 | −5.34% | 130.51 | 841 / 814 |
| 1.15 + measured cutoff | 324.65 / 340.89 | 332.77 | −3.58% | 135.23 | 828 / 814 |
| 1.15 | 354.98 / 314.76 | 334.87 | −2.97% | 137.90 | 865 / 812 |
| 1.15 + fixed global cutoff | 362.16 / 323.22 | 342.69 | −0.71% | 134.91 | 889 / 837 |
| 1.15 + fixed-price lane cutoffs | 335.52 / 340.94 | 338.23 | −2.00% | 132.92 | 861 / 828 |
| 1.20 | 352.46 / 345.47 | 348.96 | +1.11% | 134.01 | 875 / 815 |
| 1.20 + measured cutoff | 342.77 / 323.97 | 333.37 | −3.41% | 132.13 | 843 / 831 |
| Existing core, agent preset | 362.85 / 327.79 | 345.32 | +0.05% | 125.80 | 752 / 741 |
| NEXT, agent preset | 312.17 / 333.87 | 323.02 | −6.41% | 127.14 | 808 / 803 |
| NEXT + PDL, agent preset | 361.27 / 320.27 | 340.77 | −1.27% | 126.48 | 768 / 800 |

**1.10 with its own measured-price cutoff is an exploratory replay result.** It reduced total wait versus the stock 0.7.5 control by 8.01% and 2.19%, and versus uncut 1.10 by 5.95% and 12.01%. Its two-pass time/token change on the fixed budget was −5.34% [−8.23, −0.44] versus the control and −8.93% [−12.99, −3.92] versus uncut 1.10. Repository time improved 3.27% versus the control. First visible p95 did not consistently improve: 1.374 / 1.256 s versus 1.321 / 1.276 s, with 149–155 visible observations per pass across the study. On the [cold mixture](#refitting-the-lane-policy-at-each-draft-scale), the same cutoff took slightly longer per token than uncut 1.10.

The lowest mean across all eight traces was unmodified NEXT on 0.7.7. Its advantage over the stock 0.7.5 control was uncertain [−15.46%, +1.87%]. On that same runtime and recipe, [PDL](#programmatic-dependent-launch) added 5.49% to mean replay time [−4.39%, +17.89%]. For just the repository turns, the previous uncached core with `--preset agent` was quickest in the table, improving on the control by 7.56% and 5.89% in the two passes without a re-export.

Intervals resample just eight whole tasks with both passes kept together (4,000 draws, seed 9308). They do not adjust for comparing 18 configurations or eliminate substantial run-order drift: the stock 0.7.5 control alone varied by 56 seconds, and the apparent 1.15 cutoff benefit reversed from −8.54% to +8.30% versus the same scale uncut. The 1.10 result needs independent replication before it can justify a default change. None of these timings establishes fewer mistakes, successful tool use or a general throughput improvement.

### Which checkpoint survives reasoning removal?

We replayed the same three user turns, each with six tool results, starting from an 8K ledger. The next user turn removes the previous reasoning. We compared rendered token IDs to determine the **reachable** prefix, then checked the native cache count, physical prefill, eviction and fallback counters. This is a teacher-forced cache test: tool replies stay fixed after errors and no tool runs. It is not a model-driven completion rate.

Flare 0.7.7 considers the generation header prefix-invariant on this template. That does not imply the subsequently generated reasoning will survive. The [retention patch](patches/hyperflare-retention.patch) preserves the user-message boundary on tool-enabled turns, then refreshes one reachable ancestor for up to 16 cache epochs. It stops at a fork even after the other branch disappears. It neither pins snapshots nor reuses a different conversation's state. A first version that only looked for already-protected anchors recorded **zero** refreshes; it is excluded below.

| Prior traffic / total KV budget | Runtime | Stripped reuse | Physical prefill tokens | Whole loop | Actual refreshes |
|---|---|---:|---:|---:|---:|
| Matched prior traffic / 262K | Default 0.7.5 | 99.96% | 26,315 | 7.76 s | — |
| Same | 0.7.7 | 0% | 46,107 | 9.84 s | — |
| Same | Retention | 99.96% | 26,253 | 6.49 s | 16 |
| Fresh / 262K | 0.7.7 | 100% | 26,233 | 6.57 s | — |
| Same | Retention | 99.96% | 26,256 | 6.97 s | 17 |
| Six unrelated requests between turns / 65K | Default 0.7.5 | 0% | 46,188 | 10.40 s | — |
| Same | 0.7.7 | 0% | 46,107 | 9.89 s | — |
| Same | Retention | 0% | 46,108 | 9.70 s | 16 |

Prior traffic means the cold draft mixture, two sets of tools and replayed edits, attachment checks and labelled-still video panel, in that order. Only **two** stripped transitions were measured per run. The loaded comparison recovered 8,345 of 8,349 and 11,510 of 11,514 reachable tokens. The lighter fresh comparison was slower than stock, and heavy pressure erased the benefit. The loaded arms all scored 2/4 on the final-answer checks (including the isolated repeat); the 65K arms scored 1/4, 2/4 and 2/4 respectively. Isolated requests reused zero tokens. Do not infer an accuracy gain from cache survival.

### Independent attachment replay and eligible pairs

The [per-attachment cache](README.md#reuse-images-in-a-private-session) stores individual image embeddings, not answers. The signed eight-entry core has 107 graphs instead of 106 and adds 140 MiB to the reported device footprint. Both cache arms used the **same** core and patched runtime. Only the `FLARE_VISION_PACK_PAIRS=0` arm became the managed default. Each process first ran the attachment probes, then `tools/bench_mixed.py --panel screen --shared-namespace`, then `--panel full --shared-namespace`. Each panel used its own fresh, private salt and receipt.

| 1,008 requests / 168 bursts | First → reverse run | Summed wall | Time vs stock 0.7.5 | Exact / 720 | P95 first token | Embedding hits / 1,440 |
|---|---:|---:|---:|---:|---:|---:|
| Previous default, stock 0.7.5 | 357.03 → 346.77 s | 703.80 s | — | 715 | 4.33 s | Disabled |
| Unpatched agent 0.7.7 | 348.21 → 344.62 s | 692.83 s | −1.56% | 718 | 4.38 s | Disabled |
| Per-attachment cache (selected) | 324.20 → 328.63 s | 652.84 s | −7.24% | 716 | 3.74 s | 540 |
| Cache + eligible pairs | 324.76 → 330.92 s | 655.68 s | −6.84% | 713 | 3.86 s | 550 |

We repeated all four arms in reverse order. Each 504-request run had the same seeds, source hashes, 518,000 prompt tokens, 250,755 visual tokens and zero reported text-prefix reuse. Cache alone reduced total wait by **7.24% versus the stock 0.7.5 control** (paired 95% interval 5.74–8.86%) and **5.77% versus unmodified 0.7.7** (4.34–7.36%). Packing added 0.43% versus cache alone (−0.47% to +1.29%). Intervals resample 84 matched burst groups with their repeats together, 4,000 draws with seed 9308. The cache-only misses were three PDF tables and one OCR label; the packed misses were seven PDF tables. These are repeated fixtures, not proof of general accuracy equivalence or the same speedup for cold or unsalted requests.

The reverse pass also measured encoder calls. Cache alone ran 449 encodes for 449 misses. With packing, 441 misses took 279 launches, including 162 two-attachment launches. **Fewer launches did not reduce end-to-end time** compared with cache alone. CPU decoding, prompt processing and generation remain.

| Eight-client workload, sums in seconds | Stock 0.7.5 | Unpatched 0.7.7 | Cache | Cache + pairs |
|---|---:|---:|---:|---:|
| Still images | 36.59 | 35.37 | 27.98 | 28.19 |
| Scans | 47.13 | 45.62 | 37.60 | 37.60 |
| Labelled video frames | 29.40 | 27.53 | 26.66 | 24.48 |
| Alternating text and media | 71.02 | 70.55 | 66.57 | 66.02 |

**Why not pack every pair?** In a full 27-layer tower probe, encoding the same 256-patch input at a 1,024-patch capacity changed 76,906 of 131,072 BF16 values. The difference remained with the second image absent. We now require both images to fit together in **each one's original capacity**, and key stored bits by the actual graph capacity that ran. New real-weight tests compared independent encodes with both image orders bit for bit at capacities 256, 1,024, 4,096 and 16,384.

In `tools/bench_image_replay.py --reps 3`, all four configurations answered 48/48 correctly. For each cache mode all 42 waves had the expected counter deltas. There were 30 hits, 42 scoped misses and 12 unsalted attachments. Packing reduced encoder launches from 54 to 42, with 12 pairs. Every simultaneous shared-scope duplicate required **one** encode; each isolated pair required two. Unsalted inputs never published or read cached rows. Neither incompatible capacities nor a sum exceeding the common capacity was packed. The client barrier establishes overlapping requests, not parallel execution of two GPU encoders.

With `--history --reps 3`, each configuration answered 36/36 correctly, including all nine partial-prefix turns. Those turns reused 9,341–9,395 tokens including the first image. Each new or changed image in the suffix required exactly one encode. Repeating a known suffix image under a new question cost one embedding hit, not two: the old image was already covered by the prefix. After ten intervening attachments in other namespaces, both original entries missed. The next reordering hit both rows without a new encode. These counter checks were on the eight-entry cache; the stock binaries do not expose embedding counters.

### Concurrent restores under active decode

We used a fresh 32 GiB disk tier for each 0.7.7 binary, no in-memory host cache, a two-hour expiry and an ordinary restart. We did **not** flush the OS page cache. Each burst started a 1,024-token decoder, waited for eight visible content deltas, then dispatched independent 8,192-token lookups. The client counts below exclude the decoder. On eight lanes the largest burst necessarily queues work. Three seeds per client count; matching request hashes across prime, restore and isolated namespace repeats. [Commands and session handling](README.md#experimental-native-builds).

| Simultaneous lookups | Stock → patched median first text | Stock → patched p95 first text | Native decoder p99 bucket upper bound | Worst observed decoder SSE gap, stock → patched |
|---:|---:|---:|---:|---:|
| 1 | 124 → 114 ms | 191 → 191 ms | 50 → 50 ms | 50 → 52 ms |
| 4 | 172 → 172 ms | 440 → 423 ms | 75 → 75 ms | 163 → 147 ms |
| 8 | 368 → 370 ms | 796 → 790 ms | 150 → 150 ms | 173 → 244 ms |

These are **restores**, not fresh prefills. Each reader confirmed 39/39 host hits with actual inbound bytes, zero fetch failures, and 39 correct answers. All arrivals overlapped the active stream through their first visible token. The cold primes scored 39/39 and 37/39 respectively; the isolated reruns both scored 37/39 with no cached tokens. At eight arrivals, the isolated median was 8.95 s on stock and 8.08 s on the patch.

The [read scheduling backport](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/hyperflare-restore.patch) did not clearly outperform existing restoration. Native p99 pools the decoder's committing-step histogram across repetitions, not emitted tokens. Client gaps include network and buffering effects, and a maximum is not a percentile. In particular, the worst gap grew at eight lookups despite slightly faster p95 arrival times. Retaining eligible prefixes mattered much more than changing the reader.

### Both caches under load

`tools/bench_restore_load.py --vision baseline` adds a concurrent two-image request to the preceding protocol. `--vision cached` uses a private visual scope, primes both images outside timing **after** each restart and asks about them in reverse order during the burst. The image rows are **not persisted**. Text lookups use separate salts; only their prefixes come from the disk tier.

| Eight 8K lookups + one image pair + active decoder | Median text first visible | Median image first token | Median time to final first token | Worst decoder SSE gap |
|---|---:|---:|---:|---:|
| Default 0.7.5, no caches | 9,951 ms | 1,826 ms | 12,480 ms | 1,261 ms |
| Agent 0.7.7, no caches | 8,267 ms | 3,735 ms | 11,123 ms | 1,364 ms |
| Paired vision cache only | 6,828 ms | 3,801 ms | 10,631 ms | 1,210 ms |
| Stock 0.7.7 disk restore | 244 ms | 810 ms | 810 ms | 247 ms |
| Updated disk restore only | 250 ms | 629 ms | 710 ms | 218 ms |
| Updated restore + paired vision cache | 282 ms | 748 ms | 751 ms | 190 ms |

Medians cover three bursts; the final-first-token column includes the image. Across all nine combined restoration bursts we confirmed 39 host hits, all 319,488 text tokens restored, 18 visual hits, 39/39 exact text answers and 9/9 exact image answers. Independent namespaces had zero reused text tokens and zero visual hits. One single-lookup cold prime and one isolated repeat did not overlap both arrivals through first token; all nine measured restores did. With the patched reader the decoder-only native p99 bucket at eight lookups was ≤200 ms without vision caching versus ≤100 ms with it. These few bursts show a tradeoff rather than evidence that caching both always wins: the longest observed gap fell, but the image and text requests both waited longer than with the updated disk reader alone.

### Temporal frame pairs versus labelled stills

Using the same signed core, we compared the everyday video client with the optional [native temporal runtime and client](README.md#experimental-native-builds). The benchmark matched every clip hash, seed, duration and all eight sampled frame timestamps. It includes local decoding and preparation. Each video panel has three seeds for five checks: motion, a brief event, a held scene, a return to a previous scene and transition time.

| Video path | Exact / 15 | Median visual / prompt tokens | Median first token | Median elapsed | Slowest first token |
|---|---:|---:|---:|---:|---:|
| 0.7.5 labelled stills, default | 15 | 960 / 1,177 | 528 ms | 595 ms | 556 ms |
| 0.7.7 labelled stills | 15 | 960 / 1,177 | 528 ms | 601 ms | 563 ms |
| 0.7.7 native frame pairs | 15 | 480 / 586 | 344 ms | 416 ms | 369 ms |

All 15 video requests reached their first token sooner with pairs. All three arms also passed 12/12 ordinary images and 3/3 text controls. Native pairs changed the visual representation, timestamps and wire format. This checks short synthetic clips, not accuracy on arbitrary videos, GPU video decoding, or cross-request reuse of temporal features. The ordinary client still works with unmodified servers. See [how to run both panels](README.md#experimental-native-builds).

### Real draft activations and verification cost

The [Dari pilot](#can-we-adapt-dari-to-unbound) produced 56 synthetic post-normalization rows before training, using the MXFP8 teacher. We measured captured CUDA operations with fixed inputs. These are **microseconds per component**, medians of five blocks of 20 iterations. They are not time per output token. The selector and verifier each use the ordinary rounded head, so the interventions are independent.

| Lanes | Rounded / MSE projection | Usual / ID-sorted selector | Stock sparse verification | Expanded → compact direct verification |
|---:|---:|---:|---:|---:|
| 1 | 1,175 / 1,145 | 20.9 / 27.0 | 50 | 888 → 616 |
| 4 | 1,314 / 1,343 | 21.7 / 26.8 | 94 | 3,110 → 2,016 |
| 8 | 1,441 / 1,473 | 21.5 / 26.7 | 110 | 6,204 → 2,946 |

- Choosing NVFP4 scales by reconstruction error at export improved top-1 agreement with the BF16 projection from **52/56 to 56/56**, logit RMSE from 0.260 to 0.226 and mean KL from 0.0202 to 0.0137 nats. Packing took 3.55 s rather than 0.20 s. The one-lane KL went the other way (0.0182 → 0.0237 on just seven rows). The improvement was in projection fidelity, not a faster projection.
- Sorting the 16 candidate IDs before scoring preserved the fused walk's output, including support probabilities, but added work.
- Direct chain verification matched the expanded FlashInfer reference on emitted tokens, counts and RNG advancement, without mutating probabilities. It does not use the same draw sequence as the deployed sparse verifier. With 36 active rows of 64 the compact target probability array occupied 35,758,080 bytes instead of 63,569,920. The default sparse array used only **8,192 bytes**. Beating the expanded reference is not enough to replace sparse verification.

### Draft kernels on signed servers

We also measured the full server. Besides the existing default, we built its original packed recipe again, then built the expanded checkpoint-support recipe (`NEXT`) **without** experimental kernels. The three kernel variants below each use that latter recipe with just one change. Every core reported the same flags, 106 graphs and 26,981,957,632 device bytes. These are reported core allocations, not peak system memory. The new stock export and NEXT both recorded 37,052 programmatic dependencies versus 37,983 in the older core. Equal preparation flags do not guarantee identical binaries.

| One cold run | 90 requests | Output tok/s | P95 first delta | Grade / 60 | Required / 32 | Edits / 32 | Xhigh solved / 24 · s per solve | Time/token vs NEXT, paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Existing default | 76.63 s | 216.26 | 1.60 s | 48 | 32 | 9 | 24 · 3.47 | +4.40% [+0.31, +8.80] |
| Fresh default recipe | 76.56 s | 219.18 | 1.48 s | 48 | 32 | 6 | 24 · 3.68 | +3.01% [−1.41, +9.04] |
| NEXT, no changes | 73.40 s | 225.77 | 1.58 s | 50 | 31 | 12 | 23 · 3.43 | — |
| MSE draft head | 74.04 s | 224.52 | 1.88 s | 48 | 32 | 11 | 24 · 3.64 | +0.56% [−3.59, +4.54] |
| Compact verification | 75.33 s | 219.91 | 1.58 s | 47 | 32 | 11 | 24 · 3.96 | +2.67% [−1.05, +6.29] |
| ID-sorted scoring | 73.48 s | 226.10 | 1.58 s | 47 | 32 | 8 | 24 · 3.67 | −0.14% [−3.03, +2.71] |

Re-exporting the original recipe alone changed time/token by −1.33% [−6.58, +4.78] against the existing default. That does not establish a reproducible gain from rebuilding. The MSE, compact and sorted runs all scored 80/80 on the separate media screen, but **none** showed a clear speedup over its own recipe. Improved projection fidelity did not reduce total work on the repair loop.

The compact build initially failed because the compiled graph for eight lanes, width eight and 48 packed rows waited for grammar masks before publishing proposals. We ordered the wait after publication and recaptured all shapes with the normal validation checks enabled. The signed model contained 32 direct prefix and 64 residual kernel entries, and the independent automatic tool run also scored 32/32. The sorted core had five distinct compiled selectors, not the original selector binaries.

### Grouped QSA scoring and parallel selection

We compared the pinned B12X compressed-index kernels with [request-aligned scoring and parallel radix selection](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/flashinfer-grouped-qsa.patch). The scorer reads a tile of compressed BF16 keys for multiple rows of the **same** request. The selector parallelizes the histogram and scatter, preserving lower-ID ties and the canonical output order. It does not change downstream FP8 attention. The first 65,536 groups are eligible in a large plan, with later chunks using B12X's normal top-k carry.

All **108 CUDA comparisons** matched exactly: 1/4/8 lanes × 4/8 verification rows × four context sizes × ordinary, tied, short and ragged/padded inputs, plus 3/5/7 rows at one lane and 1M. We checked causal counts, merge lengths, scores, IDs and values, including four consecutive chunks at 1M. The table shows one full index pass for eight verification rows per lane, in microseconds (median of five blocks, alternating order).

| Context **per lane** | 1 lane, stock → both | 4 lanes, stock → both | 8 lanes, stock → both |
|---:|---:|---:|---:|
| 32,768 | 32.8 → 28.7 | 39.0 → 43.1 | 63.4 → 73.9 |
| 131,072 | 94.2 → 51.2 | 196.4 → 171.4 | 426.4 → 401.0 |
| 262,144 | 167.9 → 79.9 | 469.3 → 407.7 | 966.2 → 921.2 |
| 1,048,576 | 870.6 → 830.5 | 1,944.8 → 1,889.1 | 3,653.7 → 3,611.9 |

The improvement came mainly from selection. For example, at one lane and 262,144 tokens the scorer ratio was 1.00× and selection was 2.79×. At four lanes and 32,768 tokens both were slower (0.81× and 0.99×). These tests allocate only the index. Eight independent 256K contexts **do not** fit the default 256K aggregate KV pool, and a short live prompt inside a 1M-capable graph need not cost the same as a graph planned for a short context.

Separate GPU allocations hid an alignment problem in the first build. At 35 packed rows with 129 blocks per row, two arrays of counts leave the result addresses eight bytes off a 16-byte boundary. The compiler had assumed 16-byte alignment. The new kernels avoid that assumption for packed views. These measurements use the native scratch offsets. A [prepared-kernel regression](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/tools/test_bench_qsa_grouped.py) also replays the compile-only program on those live views, checking exact IDs and scores for empty, short and long rows together.

### Does the faster index reduce application wait?

We signed separate cores for grouped scoring, parallel selection and both. Reading the actual graph nodes confirmed **all 69 speculative graphs** used the requested kernel(s), and neither control did. The grouped build added 2 MiB to the reported core allocation. The parallel and combined builds each added 14 MiB. The remaining 37 graphs did not run the new kernels. The index changes do not accelerate bulk prompt ingestion.

`tools/bench_locality.py --reps 2 --seed 19649` used `--extra-notes` of 24,576, 122,880 and 245,760. Each length puts the same two definitions far from the question and then nearby, reversing order for the second seed. No prefix hits. Each arm answered **12/12** precisely, generating 1,146 tokens per length. Columns 2–4 are total seconds for four edits, including reading the prompt. The last two columns isolate median server decode at the longest length.

| Signed server | ~33K | ~132K | ~255K | Longest median first text | Distant tok/s | Nearby tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Existing default | 27.72 | 89.43 | 176.48 | 42.18 s | 120.0 | 189.1 |
| NEXT, stock index | 28.72 | 93.51 | 183.26 | 43.89 s | 127.3 | 183.3 |
| Grouped scores | 28.34 | 91.71 | 182.78 | 43.77 s | 124.5 | 187.7 |
| Parallel top-k | 28.07 | 90.11 | 177.95 | 42.62 s | 131.8 | 186.6 |
| Both | 27.65 | 89.38 | 177.64 | 42.52 s | 126.2 | 195.0 |

The combination took 294.67 seconds across all 12 edits, versus 305.48 for NEXT and 293.63 for the deployed core. At 254K the different source positions affected decode more than any kernel choice. The faster isolated selector did **not** make the cold edits faster overall than the default.

| Same server order | Cold mix, s | Cold grade / 60 | P95 first delta | 1-client follow-up | 2-client follow-up | 8-client follow-up · cached tokens |
|---|---:|---:|---:|---:|---:|---:|
| Existing default | 73.41 | 48 | 1.40 s | 1.69 s | 2.07 s | 20.74 s · 106,680 |
| NEXT, stock index | 74.15 | 49 | 1.44 s | 1.66 s | 2.22 s | 13.35 s · 160,038 |
| Grouped scores | 78.06 | 48 | 1.92 s | 1.78 s | 2.40 s | 21.48 s · 106,680 |
| Parallel top-k | 73.59 | 48 | 1.57 s | 1.61 s | 2.11 s | 21.17 s · 133,350 |
| Both | 74.99 | 49 | 1.81 s | 1.66 s | 2.04 s | 21.70 s · 133,362 |

We also primed independent salted histories with about 213K total tokens per burst, then issued simultaneous Python dictionary rewrites at 1/2/4/8 clients. Setup is excluded. All arms matched the same **15/15** outputs (857,935 input and 3,853 generated tokens), plus 80/80 on the media screen. At one and two clients, nearly all history was reused. Four-client time ranged from 11.54 to 20.79 seconds with two or three histories retained. At eight clients, there were **zero eight-lane speculative launches** in every run: some histories needed new prefill. Those times measure user wait, not eight-way kernel efficiency. Do not credit differences in cache survival to selection speed.

### Programmatic dependent launch

`QWEN4_EXPERIMENT=pdl` needs a newly compiled core, the [static launcher backport](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/hyperflare-pdl.patch) and `--preset agent`. The [recipe](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/hyperflare-qwen4-pdl.patch) sets `triton.enable_pdl` only on the experimental build. Reading the signed execution graphs found 43,464 programmatic edges versus 37,052 on the otherwise unmodified NEXT build. There were **6,412 additional edges** across all 91 computation graphs, 5,103 of them in speculative graphs. No extra core allocation was reported. These counts confirm activation, not actual hardware overlap.

We ran the following four arms top to bottom and then bottom to top, each on a fresh server. These are separate runs from the scale sweep. Totals cover 180 cold requests and 48 xhigh repair attempts per arm; first delta is the 95th percentile for the cold mix.

| Configuration | Cold wall | Output tok/s | First delta | Exact / 120 | Tools / 64 | Replay edits / 64 | Xhigh / 48 · s per solve |
|---|---:|---:|---:|---:|---:|---:|---:|
| Existing default, 0.7.5 | 150.10 s | 220.94 | 1.56 s | 99 | 64 | 20 | 47 · 3.39 |
| Same core, 0.7.7 | 157.90 s | 210.17 | 2.10 s | 99 | 63 | 21 | 47 · 4.00 |
| NEXT, 0.7.7 | 146.28 s | 226.61 | 1.56 s | 99 | 64 | 15 | 45 · 3.84 |
| NEXT + PDL, 0.7.7 | 143.02 s | 232.06 | 1.54 s | 95 | 64 | 20 | 48 · 3.50 |

PDL reduced time per token by 4.79% [2.10%, 7.53%] against the deployed configuration and **2.35% [0.15%, 4.69%] against NEXT on the same runtime**. The latter comparison was 4.46% faster on the way in and only 0.18% faster on the way back. Throughput at eight clients increased in both runs (325 → 343 and 335 → 341 tok/s); at one client it fell (98 → 93 and 97 → 93). Each arm scored 160/160 on the mixed screens. The cold grade losses were all replayed edits. Although the PDL arm completed all repairs, the default used fewer seconds per solve.

The original core on 0.7.7 took 85.55 and 72.35 seconds for the same cold panel. We kept both results. As with the scale sweep, paired workload intervals cannot account for all process variation.

### Retrieving distant pages for Dari

The [HiDraft experiment](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/tools/bench_hidraft.py) keeps the full target context intact and replaces part of the drafter's 2,048-token ring. It keeps 512 recent tokens plus 24 selected 64-token pages, in chronological order with the original rotary positions. We compared dense attention mass at target layer 19 (zero-based) with votes from that layer's actual QSA selections. Both need an extra FP8 archive: 10.16 MiB per request at 4K, 40.16 MiB at 16K with the 64-step output budget.

| Workload | Native ring | Dense retrieval | Reused QSA selections |
|---|---:|---:|---:|
| 4,096-token edit | 5.05 | 2.63 | 2.91 |
| 16,384-token edit | 5.49 | 3.84 | 3.84 |
| 4,096-token copy | 1.85 | 1.52 | 1.57 |
| 16,384-token copy | 1.83 | 1.55 | 1.52 |

Values are **verified output tokens per proposal round**, pooled across three matched seeds, including replacements and bonuses but not the initial target token. All 36 output prefixes matched their references and were identical across methods. These are prefixes, not full-file solves. The QSA variant found 95% of the source region on the 16K edit, with about 7.7 KiB of selector input per round instead of 8.0 MiB and 0.46 ms median selection/staging time instead of 0.79 ms. Yet both needed 50 proposal rounds versus 35 without retrieval. Useful source coverage alone did not improve Dari.

Increasing the recent region to 1,536 tokens (`--recent 1536`) left eight pages for retrieval. On the identical 16K edits it reduced dense and QSA rounds to 39 and 38, respectively, still above 35. Both copy variants needed 121 rounds versus 105 for local. All 18 additional greedy prefixes matched the original runs.

This is a **single-request eager verifier**, not the signed serving path. It consumes target tokens serially, commits no rejected proposals and checks every generated token. We used deterministic dynamic MoE reductions and rotated arm order. A lower proposal count here is desirable; serial wall time is not a projection of packed server throughput.

### Checkpoints and coding adapters under matched workloads

All seven [targets](README.md#alternative-checkpoints-and-prefill) used the 0.7.5 runtime, Dari, eight lanes, FP8 tables and the sampling settings above. `qwen`, `unbound-bf16` and the three adapters all start from BF16 checkpoints but use W4A16 routed experts at inference. Pi, Kaio and the merged r32 SuperAdapter use **official Qwen** as their base. No adapter is applied to Unbound. Kaio was trained on a GGUF base, so this tests transferring its update, not the original stack.

For the adapter conversions we independently checked the first four rows of each changed projection against `BF16(base + scale × B × A)` computed in FP64. All 2,211,840 sampled values matched (40 Pi, 130 Kaio and 40 SuperAdapter matrices) and the 128 embedding planes in each matched the base. We checked all four pinned NVIDIA shards and used that checkpoint's own NVFP4 experts and FP8 table.

| Target | 90 requests, s | Graded / 60 | Required tools / 32 | Exact replay edits / 32 | Media screen / 80 |
|---|---:|---:|---:|---:|---:|
| Default Unbound NVFP4 | 76.63 | 48 | 32 | 9 | 80 |
| Official Qwen | 80.96* | 45 | 29 | 7 | 79 |
| Unbound from BF16 | 71.95 | 48 | 32 | 5 | 80 |
| Qwen + Pi | 78.54 | 46 | 30 | 3 | 80 |
| Qwen + Kaio | 69.55 | 49 | 32 | 8 | 80 |
| Qwen + SuperAdapter | 74.20 | 47 | 30 | 5 | 80 |
| NVIDIA NVFP4 | 76.88 | 45 | 30 | 5 | 80 |

\* Official Qwen had one incomplete mandatory tool call in the mix. The time includes the attempt, the grade counts it as a miss, and we report **no aggregate throughput** for that run. In the separate two-seed required-tool runs, the server also rejected incomplete required calls once for Qwen and Pi, twice for SuperAdapter and NVIDIA, and never for the other three targets. There were no retries. Each model got 32/32 on the independent `--auto-tools` run without mandatory selection or a strict grammar. The fixture is too easy to rank them in that mode. Replay edits grade a specified expression and outputs after fixed tool results, not live task success.

**Multi-turn repair cost.** Each cell gives solves and total model seconds per solve, charging unsuccessful attempts too. There are 12 cases per tier and a second seed at xhigh (24 attempts). The last column counts all generated tokens, not just visible answers.

| Target | Off / 12 | Low / 12 | High / 12 | Xhigh / 24 | Xhigh output |
|---|---:|---:|---:|---:|---:|
| Default Unbound NVFP4 | 8 · 1.09 s | 10 · 1.82 s | 10 · 2.55 s | 24 · 3.47 s | 7,094 |
| Official Qwen | 9 · 1.54 s | 11 · 2.36 s | 11 · 3.32 s | 24 · 8.22 s | 18,547 |
| Unbound from BF16 | 8 · 1.20 s | 11 · 1.38 s | 12 · 2.60 s | 24 · 3.12 s | 6,527 |
| Qwen + Pi | 9 · 1.18 s | 11 · 2.05 s | 12 · 2.71 s | 24 · 7.00 s | 15,636 |
| Qwen + Kaio | 7 · 1.27 s | 10 · 1.36 s | 12 · 1.82 s | 21 · 4.54 s | 10,299 |
| Qwen + SuperAdapter | 10 · 2.08 s | 10 · 1.88 s | 11 · 3.05 s | 23 · 7.84 s | 16,727 |
| NVIDIA NVFP4 | 8 · 3.46 s | 10 · 2.54 s | 11 · 3.20 s | 24 · 9.09 s | 20,927 |

Pi saved 18.5%, 19.2% and 15.7% of output tokens versus **its own base** on their 10 low, 11 high and 24 xhigh common solves. At xhigh it still cost twice as much per solve as the default. Kaio did well at high, but missed three xhigh repairs and solved just 6/12 separate one-shot repairs with thinking off (default 10/12). SuperAdapter solved more off-mode loops, but took longer per solve. The converted Unbound target was promising on this small repair panel, not a general quality upgrade.

**Independent public questions.** We matched the same 36 verified cases at each effort: eight GSM8K, eight integer MATH-500 cases and 20 single-instruction IFEval cases. The 1,536-token cap includes up to 1,024 thinking tokens at high. Each score below includes its truncations as misses. The number after the separator is total time across all 36 attempts.

| Target | Off / 36 · seconds | High / 36 · seconds | Truncated off / high |
|---|---:|---:|---:|
| Default Unbound NVFP4 | 34 · 220.1 | 27 · 344.5 | 1 / 7 |
| Official Qwen | 30 · 245.5 | 27 · 379.5 | 3 / 7 |
| Unbound from BF16 | 32 · 204.6 | 28 · 338.8 | 0 / 6 |
| Qwen + Pi | 30 · 224.4 | 26 · 375.2 | 2 / 7 |
| Qwen + Kaio | 31 · 119.2 | 31 · 253.0 | 1 / 2 |
| Qwen + SuperAdapter | 29 · 229.2 | 28 · 359.5 | 2 / 6 |
| NVIDIA NVFP4 | 32 · 231.3 | 26 · 354.5 | 1 / 7 |

Every target scored 8/8 and 7/8 on the two math subsets at both efforts. The variation was in instruction following under the response cap. These results are neither official benchmark scores nor evidence that more reasoning generally hurts. No model won on all of latency, function calls, edit accuracy and independent answers.

### Does Dari lose acceptance specifically on Unbound?

We prepared [official Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) and [Unbound v1.4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/tree/51d1db697eb4613ba5aa478d485f0df0feb06190) **from BF16**, then applied the same FP8 table conversion, W4A16 expert conversion, online MXFP8 policy, seven Dari proposals and NVFP4 draft head. These are not BF16 inference runs. The existing `unbound` default starts from a different, already-quantized ModelOpt checkpoint, so it cannot by itself isolate a target mismatch.

Of 1,466 source tensors, 331 differed by content, including the vocabulary head. The normalized configuration, tokenizer and tensor header layouts matched. The two signed controls had matching export arguments apart from model identity, device bytes and graph geometry. We used 0.7.5 on both.

| Work shared by both models | Qwen accepted / offered | Unbound accepted / offered |
|---|---:|---:|
| 30 Python and config rewrites with identical output fingerprints | 6,001 / 6,246 (96.08%) | 5,987 / 6,210 (96.41%) |
| 29 exact required-tool selections | 1,995 / 2,473 (80.67%) | 1,882 / 2,084 (90.31%) |
| 32 exact automatic-tool selections | 2,379 / 3,174 (74.95%) | 2,067 / 2,230 (92.69%) |

The rewrites covered **all eight** corresponding bursts and 7,094 output tokens in each arm. We compared whole bursts, not a subset of lanes that shared the same counters. Completion lengths, answer and reasoning hashes, and truncation status matched. For tool rows, "exact" means the same names and typed arguments passed the grader; formatting, token sequences and reasoning can differ. The automatic cases used 4.69 versus 5.69 accepted proposals per speculative round. On free generation the difference was small and changed direction: code 42.85% versus 42.06%, prose 22.22% versus 23.35%. These are on-policy comparisons, not teacher forcing.

**No consistent Unbound-specific deficit emerged.** The source changes also change the hidden states, head and trajectories. In particular, the higher tool-call percentages do not prove that changing the target alone improves a fixed draft distribution. We would not commission a full drafter training run on this evidence.

### Can we adapt Dari to Unbound?

We ran an in-memory [distillation pilot](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/tools/bench_draft_training.py) using the frozen Unbound teacher. It captures mixed inputs from layers 19/23/27/31/35 and seven greedy next-token distributions per synthetic anchor. We updated 49,305,856 of 395,158,784 parameters (last Dari decoder layer and final norm), not the selector or shared BF16 vocabulary head. Three different examples supplied one AdamW step each at `1e-5`. Five other examples were held out. No trained weights were saved or served.

| Teacher projections | Training KL, nats | Held-out KL, nats | Held-out accepted prefix tokens / 35 |
|---|---:|---:|---:|
| Online MXFP8 as in the default | 2.4861 → 2.4637 | 2.2841 → 2.2847 | 20 → 20 |
| No online MXFP8 | 1.9729 → 1.9665 | 1.5472 → 1.5416 | 22 → 22 |

The two teachers can generate different continuations, so compare before/after **within** each row. The MXFP8 teacher took 35.9 s to prepare and 6.8 s to capture eight blocks. Peak PyTorch allocation was 22.97 GiB for the teacher and 3.54 GiB for the subsequent training phase. The steps took 108, 37 and 35 ms. These are not total system RAM readings. Storing a million positions of BF16 taps plus dense BF16 targets would take about **481 GiB**; taps and top-32 labels (int32 IDs, BF16 values) would take about **19 GiB**, but the latter cannot reproduce the dense loss exactly. The small update fits. We have no evidence that a full training run would improve deployment speed or quality.

### Reproducing the component tests

Stop the server first. Set `view` to the verified flattened Unbound checkpoint directory, `dari` to the pinned Dari Agent snapshot and `QWEN4_TOOLS` to the managed tool root. Use new output paths. These commands use local weights; the setup commands install the separate pinned preparation environments.

```bash
python3 -EBs tools/qwen4_setup.py exporter-next-layer-pacing
python3 -EBs tools/qwen4_setup.py exporter-next-hidraft
python3 -EBs tools/qwen4_setup.py exporter-next
export CUDA_VISIBLE_DEVICES=0
"$QWEN4_TOOLS/exporter-next-layer-pacing/venv/bin/python" -B tools/bench_draft_training.py \
  --snapshot "$view" --draft "$dari" --steps 3 --receipt work/pilot.json --probe-output work/probes.safetensors
"$QWEN4_TOOLS/exporter-next/venv/bin/python" -B tools/bench_draft_kernels.py \
  --model "$view" --draft "$dari" --hidden work/probes.safetensors --batch 8 --iters 20 --repeats 5
"$QWEN4_TOOLS/exporter-next-hidraft/venv/bin/python" -B tools/bench_hidraft.py \
  --snapshot "$view" --draft "$dari" --task edit --tokens 16384 --steps 64 --repeats 3 --vary-seed \
  --output work/edit-16k.json
"$QWEN4_TOOLS/exporter-next/venv/bin/python" -B tools/bench_qsa_grouped.py \
  --contexts 32768 131072 262144 1048576 --verify 4 8 --iterations 30 --repeats 5
```

For the second teacher omit `--probe-output` and add `--no-target-mxfp8`. For the retrieval matrix repeat with `--tokens 4096` and/or `--task copy`. The 1M selector check used 15 iterations per block. No external method's reported throughput is used as the denominator.

## Coherent memory mode on GB10 (December 27)

[NVIDIA forum thread 389131](https://forums.developer.nvidia.com/t/dgx-spark-gb10-cdmm-driver-mode-stalls-weight-loading-at-22-mb-s-nvreg-coherentgpumemorymode-numa-fixes-it/389131) reports that in the default coherent memory mode (`NVreg_CoherentGPUMemoryMode=driver`, called CDMM), copying memory-mapped weights into GPU tensors that are already allocated can stall indefinitely. The same thread reports that `numa` mode fixes the stall. This Spark was tested on driver 620.73.04 and kernel 7.3.0-1003-nvidia-64k, with `CmaTotal: 0 kB`. The mode was switched by reloading the NVIDIA modules with the option on the `modprobe` command line. Nothing was written to `/etc`, and the host is back in `driver` mode.

- **The host is affected.** The forum's reproducer copied 17,725 tensors (19.71 GiB) from five Unbound shards, with the server stopped. In `driver` mode no 100-tensor batch finished: one core ran at 98% inside libcuda, the GPU sat at 0% use, and we killed the run after 300 s. In `numa` mode all tensors finished in 13.0 s.
- **The managed server is not affected.** Flare loaded 23.6 GiB of weights in 4.0 s after the page cache was dropped, and it was ready in 21.6–21.7 s in both modes.
- **The new DSpine2 exporter was affected, and a code change fixed it.** Its first export stalled for more than 8 minutes while copying the 1.1 GB draft checkpoint to the GPU (`v.to(device)` from a memory-mapped `safetensors` load). Copying each tensor through page-locked host memory first, as the thread recommends, brought the load down to 0.9 s in `driver` mode. Ignition's own weight loader stages through a reused CPU buffer and finished in 16–18 s.
- **`numa` mode did not fix the SGLang stall.** SGLang 1.0.0 was used for the DSpine2 acceptance gate. Even in `numa` mode it stalled for more than 7 minutes in `VocabParallelEmbedding.weight_loader`, again with one core in libcuda and the GPU idle.

Serving speed did not measurably change. The table shows `tools/bench.py` with one fresh seed per run and the same core and settings in both modes. Decode is in tokens/s (median of 5), and prefill is in tokens/s at about 50K tokens.

| Seed | driver code | numa code | driver chat | numa chat | driver prefill | numa prefill |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 127.8 | 122.1 | 79.3 | 75.2 | 6727 | 6893 |
| 9 | 122.1 | 121.9 | 81.3 | 75.8 | 6726 | 6881 |
| 10 | 123.4 | 123.9 | 79.0 | 83.7 | 6871 | 6942 |
| 11 | 116.8 | 123.4 | 78.0 | 79.1 | 6845 | 6929 |
| 12 | 112.6 | 123.5 | 71.1 | 76.5 | 6849 | 6838 |
| 13 | 118.5 | 116.8 | 81.3 | 74.3 | 6865 | 6887 |
| Mean | 120.2 | 121.9 | 78.3 | 77.4 | 6814 | 6895 |

The differences are +1.4% for code, −1.1% for chat and +1.2% for prefill. Code decode alone varied from 112.6 to 127.8 within one mode, so all three differences are inside the run-to-run spread. Keep the default `driver` mode. New loaders should copy through pinned memory rather than depend on a host setting.

## DSpine2 drafter on Hyperflare (December 27)

[Tencent DSpine2](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8/tree/8b1d19b17fe6ca9231eee11a6302c3782d5c97b7) now runs inside a signed Hyperflare 0.7.11 core as the opt-in `DFLASH_DRAFTER=dspine2`. Its draft step is vendored from [Tencent/DSpine](https://github.com/Tencent/DSpine/tree/bf22f17d1d86766fe5c5d696a2ce0aa94d68d7d5) and reads the target's committed state: the five taps, final hidden, QSA selections over the FP8 KV pages, and the layer 34/38 recurrent state and boundary inputs. It shares the target's embedding and MXFP8 head. Verification is the stock sparse verifier, which receives the draft's sampled distribution. The patch is `model/patches/hyperflare-qwen4-dspine2.patch` on top of the default exporter stack. The first export took 3,498 s, including 1,212 s of fresh kernel tuning in a separate DSpine2 kernel cache. At eight lanes the draft holds 713 MB of weights and a 12 MB workspace (allocation sizes, not a measured peak).

The comparison used the same Unbound v1.4 target, launcher settings and graph catalog. Each server was fresh, in the order Dari, DSpine2, Dari, DSpine2, and the numbers below combine both visits per arm. The panels are the prompts from the earlier SGLang acceptance gate, at eight concurrent requests: 90 cold-mix prompts from `model/tools/bench_draft_mix.py` and 168 AA agent turns from `tools/bench_agentperf.py`, with thinking off. Tokens per step is completion tokens divided by (completion − accepted drafts).

| Panel | Dari tok/step | DSpine2 tok/step | Change | Dari tok/s | DSpine2 tok/s | Change |
|---|---:|---:|---:|---:|---:|---:|
| Cold mix, greedy | 3.512 | 4.027 | +14.7% | 318.2 | 306.7 | −3.6% |
| Cold mix, sampled | 3.519 | 3.987 | +13.3% | 301.1 | 294.1 | −2.3% |
| Agent turns, sampled | 4.156 | 5.684 | +36.8% | 133.7 | 148.9 | +11.4% |

The tok/s columns are completion tokens divided by panel wall time. In the earlier gate, DSpine2 ran on SGLang 1.0.0 with BF16 non-expert weights, and Dari ran on Hyperflare because SGLang could not load it. DSpine2's acceptance ratios over Dari there were 1.13, 1.14 and 1.42. The port reproduces them within a few points, so the gain carries over to Unbound and to Hyperflare's numerics.

A verification step costs more with DSpine2. On the greedy mix, steps took 11.0 ms with Dari and 13.1 ms with DSpine2 (+19%). The acceptance gain only pays back where acceptance is high:

- **Agent turns at eight lanes:** +11.4% throughput.
- **Cold mix at eight lanes:** −2% to −4%.
- **Single stream** (`tools/bench.py`, four seeds per arm): code decode 117.4 vs 108.9 tok/s (−7.2%), chat 77.2 vs 70.7 (−8.4%), and 50K prefill 6,883 vs 6,744 tok/s (−2.0%). Prefill is slower because the draft's endpoint state is captured on every chunk.

Quality used the 36 pinned public probes (GSM8K, MATH-500 and IFEval) with one greedy pass and four sampled seeds per server. Dari scored 31 and 31 greedy and 120 and 122 of 144 sampled. DSpine2 scored 29 and 29 greedy and 122 and 128 sampled, for 304 vs 308 of 360 overall. Greedy replies are not reproducible at eight lanes even on the same core: the two Dari visits gave identical replies on 36 of 90 prompts, and Dari vs DSpine2 agreed on 34–42 of 90. The two greedy misses are within that variation. A target-only control was not possible because these cores contain no non-speculative decode graphs.

The receipts for this first comparison are in the ignored `work/dspine2-port/ab-v8/` directory.

### Cutting the DSpine2 step cost

An Nsight Systems trace of single-stream decode, with CUDA graph nodes traced, showed where the extra time went. A DSpine2 round took 38.9 ms against Dari's 32.3 ms. The draft phase took about 8.7 ms, against about 2.8 ms for Dari:

- The full-vocabulary candidate pass over the MXFP8 head took 2.2 ms.
- FP8 matrix multiplies through `torch._scaled_mm` took 4.2 ms, at about 150 GB/s.
- BF16 matrix multiplies on an old cutlass path took 0.8 ms.
- The causal tail re-read its weights on all seven steps.

These changes are kept:

- **NVFP4 candidate pass.** The 1,024-candidate pass uses one NVFP4 copy of the shared head, read with the same kernel as Dari's draft head. Tail scoring, and therefore the sampled distribution, stays on the MXFP8 head. On real checkpoint weights the NVFP4 shortlist kept every MXFP8 top-16 token.
- **MXFP8 draft weights on Hyperflare's GEMV kernels.** These replace row-wise FP8 and BF16. Given the same predecessor tokens, top-1 agreement with a BF16 reference was 40 of 56, against 41 of 56 for the previous core.
- **Tail split.** The tail's hidden-state half is projected once per round rather than seven times, which saves 104 MB of weight reads per round.
- **Shared boundary weights.** The GDN boundary projections reuse prefixes of the draft's weights, which saves 40 MB of storage.

Two changes were tried and dropped:

- **NVFP4 for the whole draft body.** It cut the standalone step to 3.9 ms but halved agreement, to 21 of 56.
- **Flare's adaptive verification for DSpine2.** On the same core it lowered acceptance at eight lanes (cold mix 3.69 vs 4.02 tokens per step) and did not change wall time.

Per-round costs, now that the draft weights are read at close to memory bandwidth:

| Single stream, per round | Dari | DSpine2 before | DSpine2 now |
|---|---:|---:|---:|
| Draft phase | ≈2.8 ms | ≈8.7 ms | ≈5 ms |
| Round (fixed 3 × 512-token requests) | 32.4 ms | 38.9 ms | 34.9 ms |

About 612 MB of draft weights are read per step, so about 2.5 ms of the draft phase is the memory floor for these formats. DSpine2 also verifies all 8 tokens per row, while Dari's adaptive verification packs fewer, which costs about 1.3 ms more target time per round at one lane.

The final comparison ran three fresh servers per arm, alternating. The DSpine2 arm used the export just before the committed patch: it includes every optimization above, but was built with adaptive verification enabled, so it was served with Flare's `--no-mtp-adaptive-verification` to verify all 8 tokens per row as the committed patch does. Single stream means the same 90 cold-mix requests sent one at a time. The other rows use eight concurrent requests.

| Panel | Dari tok/step | DSpine2 tok/step | Dari tok/s | DSpine2 tok/s | Change |
|---|---:|---:|---:|---:|---:|
| Cold mix, single stream, greedy | 3.595 | 3.998 | 106.7 | 103.9 | −2.6% |
| Cold mix, single stream, sampled | 3.654 | 3.956 | 108.0 | 103.9 | −3.8% |
| Cold mix, 8 lanes, greedy | 3.520 | 3.931 | 320.6 | 308.7 | −3.7% |
| Cold mix, 8 lanes, sampled | 3.443 | 3.956 | 302.9 | 303.6 | +0.2% |
| Agent turns, 8 lanes, sampled | 4.174 | 5.737 | 138.0 | 150.6 | +9.1% |

`tools/bench.py` (six seeds per arm) gave code decode 116.8 vs 111.6 tok/s (−4.5%, previously −7.2%), chat 75.9 vs 75.6 (previously −8.4%), and 50K prefill 6,872 vs 6,745 tok/s (−1.8%).

The optimizations moved DSpine2 from clearly slower to roughly even on single stream and the cold mix, but it still does not beat Dari there. Keep Dari as the default, and use DSpine2 for concurrent agent work. Further gains need fewer draft weight bytes, which costs acceptance in the formats tried. The profile, every attempt and the micro-benchmark commands are in the ignored `work/dspine2-port/PERF.md`. The final receipts are in `work/dspine2-port/final/`, and `work/dspine2-port/compare_ab.py work/dspine2-port/final` reprints the table. The core exported from the committed patch was not run through this A/B. It was checked only through the launcher: 35.3 ms per single-stream round, and 16 concurrent cold-mix requests without errors.

### Two leads that failed their offline gates (December 27)

Neither lead reached an export or a served A/B. Each failed a gate that was set before measuring.

**Mixed NVFP4 weights for the DSpine2 draft.** A public NVFP4 conversion of this drafter for another engine reports acceptance within about 1% of unquantized weights. Its recipe puts the large projections in NVFP4, with least-squares scales and 16-bit activations, and keeps the small ones at 8 bits. We implemented that recipe on b12x's NVFP4 GEMV with BF16 activations and measured it on the real checkpoint. The quality gate was same-prefix top-1 agreement with the BF16 reference of at least 39/56 overall and at least 20/23 on positions where BF16 gives p > .5. The speed gate was a draft step of at most 4.0 ms in the standalone CUDA-graph benchmark at one lane. Each timing row below is five interleaved trials of 50 replays, with the fitted-global-scale run shown.

| Draft body | Weight reads per step | Draft step, 1 lane | Draft step, 8 lanes | Same-prefix top-1 | Top-16 overlap |
|---|---:|---:|---:|---:|---:|
| MXFP8 (current) | 612 MB | 4.92 ms | 7.09 ms | 40/56, 20/23 | 71.9% |
| NVFP4 MLP only | 524 MB | 4.50 ms | 6.66 ms | 38/56, 17/23 | not recorded |
| NVFP4 for all large projections | 367 MB | 3.83 ms | 5.59 ms | 26/56, 14/23 | 52.1% |

The all-large split met the speed gate, winning 5/5 pairs, but lost a third of same-prefix agreement. The MLP-only split failed both gates. The public card's acceptance claim did not hold on these weights. The MXFP8 body stays.

**Recipes PR #403 (normalizing probability rows in L2-sized strips).** The PR changes the four-pass full-vocabulary normalization, `_maxima`, `_filter`, `_totals` and `_apply`. Neither served path calls it. The Qwen recipe samples with top-k 20, and Dari and DSpine2 verify through a 32-slot top-k distribution instead. Our saved eight-lane traces had no launches of the four changed kernels. The sampling kernels that do run took about 0.08 ms per round. The port matched the PR byte for byte and passed the PR's tests and 156 existing CPU tests, but it has nothing to speed up here. Not applied.

The receipts are in the ignored `work/dspine2-port/PERF.md` (section "Mixed NVFP4 weights") and `work/l2strip/NOTES.md`.

## New experiments on the eight-lane control

All comparisons here use one DGX Spark (GB10), verified signed cores, 4,096-row prefill, two image slots, eight lanes and a 262,144-token FP8 KV pool unless stated otherwise. Unbound + Dari, `dflash2-mxfp8` and packed prefill remain the baseline. We disabled saved scheduler timings. **Server startup is separate from request latency.** Fresh-process comparisons are not cold-machine benchmarks.

In these earlier trials on the uncached eight-lane control, the most useful options depended on what repeated:

- Long prompts across restarts: [private NVMe storage](#returning-to-a-long-prefix). A new namespace stays cold. Account for start time and sensitive cached data.
- Repeated images within one trusted session: the [original 16-entry single-image experiment](#reusing-vision-embeddings) saved 6% across the mixed panel, with larger gains on stills and scans. It is not the [eight-entry per-attachment default](#independent-attachment-replay-and-eligible-pairs).
- Different suffixes on a long common message: [learned checkpoint locations](#learning-where-a-long-prompt-branches). Not every fork survived pressure.
- Long-form generation: [calibrated verification without copying](#copy-proposals-and-calibrated-verification). The measured gain on repository replays alone was negligible.
- Comparing checkpoints: use [cost per correct answer](#model-and-adapter-comparisons) and [tool-loop cost](#does-the-omp-adapter-reduce-work), not just tokens per second.

The native experiments used separate builds or exports. We did not stack them; the time savings are not additive.

### Returning to a long prefix

On the [agent preset](README.md#opt-in-agent-runtime), a 16 GiB disk tier retained about 6.47 GiB after the first six prompts and sampler checks. The second process verified the weights and loaded a 44-record disk catalog in a 40.6 s startup. Warm host-memory retention was disabled. We verified six host hits, six fetches, inbound bytes, reused-token counts and no fetch failures. We did not flush the OS page cache. A new namespace on the second process reused **zero** tokens on the same six prompts.

| Rendered tokens | First run | After restart | After restart, different namespace | Tokens reused per restore |
|---:|---:|---:|---:|---:|
| 8,192 | 1.467 s | 0.042 s | 1.224 s | 8,192 |
| 32,768 | 5.227 s | 0.074 s | 5.229 s | 32,768 |
| 128,392 | 20.110 s | 0.260 s | 19.774 s | 128,387 |

Medians of two lookups per length and condition, to first visible text. All **18/18** answered the seven-digit question exactly. Six complete request times summed to **54.47 → 1.59 s**; the isolated repeat took 53.31 s. These lookups are different from the [earlier multimodal retrieval test](#full-media-and-long-context-confirmation) and from live agent sessions. The result is useful when the service is already up and the same prefix recurs; a restart purely to restore one prompt can cost more than recomputing it.

To reproduce, [enable the private disk profile](README.md#reuse-a-private-prefix-across-restarts), use the same trusted loopback endpoint and model, and create a private directory for the session file. Use a new file and fresh server for the first command. No benchmark deletes an existing cache.

```bash
mkdir -m 700 work/prefix-test
python3 tools/bench_prefix_store.py --phase prime --session work/prefix-test/id --reps 2 --receipt work/prefix-test/prime.json
# Stop, then start again with the same core, preset, STATE_DIR and disk settings.
python3 tools/bench_prefix_store.py --phase restore --session work/prefix-test/id --reps 2 --receipt work/prefix-test/restore.json
python3 tools/bench_prefix_store.py --phase isolated --session work/prefix-test/id --reps 2 --receipt work/prefix-test/isolated.json
```

### Sampling validation on the same core

On 0.7.7 the model advertised a temperature range of approximately **0.7–1.0**. Both CLIs warned for implicit and explicit zero, rejected zero with `--strict-sampling` **without a chat request**, and accepted 0.7 in strict mode. The native chat and temperature-clamp counter deltas agreed on all eight checks. Across 12 pairs of cold, fixed-seed invoice lookups the server counted **12 clamps at zero and none at 0.7**. All 24 answers were correct and each pair had matching output text. Median first visible time was 71.1 vs 70.6 ms. A cached strict check took 9.5 μs (median of seven 1,000-call groups, no HTTP discovery). This is neither a guarantee of deterministic generation nor an explanation for earlier ledger errors.

### December 19 FlashInfer on the signed control

`B12X_PROFILE=gb10-dec19` uses only the [b12x tree at `b0e67f2`](https://github.com/local-inference-lab/flashinfer/commit/b0e67f2f8c58be337a13abf65f81694fd95370a9), including #614, #617, #618 and #620. This is a real build of the [changes previously examined from old tuning records](#checking-newer-spark-tuning-against-this-model). The targeted GPU checks passed (35 kernel cases, 106 compatibility cases). The signed candidate had the same 106 graphs and export arguments as the control. We used 0.7.5 for both.

For the draft QKV projection (N=2,560, K=2,048), the default changed from A16 to a quantized kernel at 32 rows. In a cold-L2 stock → new → new → stock comparison the two stock measurements were 35.68 and 35.13 μs vs 32.58 and 32.68 μs. At 48 rows both selected a quantized kernel: stock 32.22 and 39.33 μs, new 32.84 and 32.95 μs. The [older 48-row regression](#mxfp8-variants-on-the-same-gb10) did not recur. The 8- and 64-row comparisons each had a slow outlier; these are not model-wide estimates.

| Matched workload | Previous default | December 19 |
|---|---:|---:|
| 504 requests, summed burst time | 340.76 s | 339.48 s |
| Exact media answers / 360 | 357 | 360 |
| Eight-client subset, 336 requests | 208.37 s | 208.44 s |
| Eight-client alternating text/media p95 first token | 2.731 s | 2.929 s |
| Repair off: correct / 36 · seconds per correct | 29 · 0.472 | 28 · 0.456 |
| Repair high: correct / 36 · seconds per correct | 35 · 2.640 | 36 · 2.722 |
| 168-turn fixed-length replay | 349.65 / 368.19 s | 339.93 s |
| Exact tool selections / 32 | 32 | 32 |
| Tool median time | 623 ms | 648 ms |
| Exact replay edits / 32 | 5 | 7 |

The [previous default](#agent-preset-versus-default) and candidate matched all 84 burst schedules, lane-level source hashes, seeds, prompt and image-token counts. For summed burst time the difference was **−0.38%** (paired 95% bootstrap over bursts, −1.65% to +0.99%, 4,000 draws, seed 9308). All seven monitored sampling clamp counters stayed at zero. High-effort repairs used 7,869 reasoning tokens vs 7,444; with reasoning off the candidate gained four answers and lost five. No repair was truncated. Neither the high media score nor the kernel timings alone justify switching defaults.

The ungraded agent replay matched all eight tasks, 2,538,856 input tokens and 30,883 output tokens. It ran 2.8% and 7.7% faster than the two previous default runs. The paired 95% intervals over tasks both include zero. Tool calls and replayed edits followed the replay, matched on all 64 request hashes against the [previous two-seed test](#dflash2-v2-and-v3-on-unbound). They took 35.40 s vs 34.28 s, with tool draft acceptance 88.05% vs 88.95%. We excluded an interrupted replay before restarting it from turn one; no partial timings enter these numbers.

The 54 holdout bursts (nine per lane count and task, 160-token ceiling, seed 38419) were slower than the historical runs at higher concurrency. **The difference did not hold against a fresh [cache-matched control](#checking-the-holdout-baseline).** Median aggregate output at **eight clients** fell from 440.3 to 382.7 tok/s on repeated code, 326.8 to 306.5 on prose and 231.9 to 217.2 on distinct mixed prompts. Summed burst time rose 10.6%, 4.7% and 7.1% respectively; all three paired 95% intervals excluded zero. At four clients the intervals included zero. The completed holdout was run on a fresh process; an interrupted 14-burst fragment was excluded.

### Measuring the actual checkpoint hit

We repeated the [27K gateway comparison](#staging-in-the-gateway) with stock 0.7.7 and the same seeds, question hashes and token lengths. This run measures **the existing gateway**, not the experimental shared-cut patch. `tools/bench_prefill.py` now locates the system tokens inside the rendered prompt and checks the followers that really waited. A small template hit no longer looks like a system hit. No native clamp, missing coverage, wait timeout or cross-talk was observed in 192 requests.

| Clients · waves | Previous staged total | New direct → staged | Full follower reuse | Direct → staged exact |
|---|---:|---:|---:|---:|
| 4 · 6 | 27.75 s | 101.35 → 27.71 s | 18/18 | 24 → 24 / 24 |
| 8 · 7 | 90.37 s | 234.36 → 33.82 s | 49/49 | 56 → 54 / 56 |

The previous eight-client result had two template-only waves. This time all seven reused the full system, even though the server counted 20 skipped checkpoint opportunities for work budget in those staged waves. Median physical prefill fell from 217,369 to 27,746 tokens; p95 time to first content including the wait fell from 33.33 to 4.58 s. A skipped checkpoint is not proof of a miss, nor is successful reuse proof of a correct answer. **This variability occurred with no runtime upgrade.** Equal prompts with different salts and different systems with the same salt were all correct (32/32 across both controls and both arms), with zero gated followers and zero cached tokens.

### Learning where a long prompt branches

We applied [the shared-cuts patch](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/hyperflare-shared-cuts.patch) to [0.7.7](https://github.com/NVIDIA/hyperflare-inference/tree/7af47681272586bf3d106b432e8cfc7f54444a2a) and compared the **same binary** disabled and enabled, with the standard 5% extra-work allowance. This is not the gateway test above. Each of four groups included a roughly 31K-token stem inside one user message, an initial question, another that exposed a fork, two new branches and three more branches each preceded by unrelated 24K traffic. A final identical question used a different salt. Timings include those unrelated and isolated controls. Pairing checked the question hash, generation seed and rendered length for all 44 requests in each configuration.

| Shared KV / snapshot slots | Off → on total | Exact off → on | Immediate restores | After pressure | Promotions | Storage refusals |
|---|---:|---:|---:|---:|---:|---:|
| 65,536 / 9 | 202.87 → 175.67 s | 42 → 44 / 44 | 6/8 | 0/12 | 3 | 10 |
| 262,144 / 36 | 202.46 → 155.44 s | 43 → 44 / 44 | 3/8 | 7/12 | 2 | 6 |

A restore required a successful native shared-fork restore counter and ≥90% cached prompt tokens. All eight different-salt probes with the feature enabled were cold. With normal capacity the 12 post-pressure calls took **57.87 → 25.44 s**; their median first content dropped from 4.747 s to 99 ms. With the smaller pool, promotion did **not** guarantee survival. The policy does not reserve pages against required work. Neither pool met the stricter `--require-hits` test on *every* eligible request. Do not plan latency around a guaranteed hit.

In the initial implementation no post-pressure request restored under either budget. Short suffixes could not qualify as separate branches, and optional captures could discard a useful recurrent checkpoint. The revised policy compares equal-length witnesses, charges the actual loss of the branch boundary, and protects a proven fork from optional captures for at most eight demand epochs. Admission, preemption, required captures, pinning and fences still take precedence. We also corrected a speculative planning split when the cache cannot accommodate its intended snapshot.

We also ran the earlier gateway workload on this build. It already had a system-message boundary: **zero adaptive captures and zero adaptive restores** in 160 requests. The staged arm reused the full system for 60/67 followers, with 79/80 exact vs 78/80 for direct dispatch. There was no cross-talk. The gateway and the new fork policy solve different cases; do not add their speedups.

To reproduce, build the [experimental runtime](README.md#experimental-native-builds), keep the same signed control and run `python3 tools/bench_reuse.py --mode branches --reps 4 --seed 48921 --receipt work/forks.json`. Use different receipt names for fresh processes with `SHARED_PREFIX_CHECKPOINTS=0` and `1`; use `--context 65536` or `--context 262144` at launch.

### Reusing vision embeddings

For repeated screenshots and single-page scans, **cache the output of the vision encoder rather than shrinking the image**. We prepared one signed core with a 16-entry BF16 cache (256 MiB of rows, 107 graphs) and ran the [patched 0.7.7 runtime](README.md#experimental-native-builds) off → on → on → off. Each fresh process used the same 504-request schedule, with a new private namespace shared only inside that run. The prior 0.7.7 run took 348.24 s with 358/360 media answers correct; the 0.7.5 default took 340.76 s with 357/360. Those earlier runs did not require an explicit namespace.

| Workload | Mean burst sum, off → on | Change | Pooled p95 first token, off → on |
|---|---:|---:|---:|
| All 504 requests | 349.06 → 328.03 s | −6.02% | 3.885 → 3.736 s |
| Four clients | 135.14 → 129.51 s | −4.17% | 2.234 → 2.207 s |
| Eight clients | 213.92 → 198.52 s | −7.20% | 4.510 → 4.513 s |
| Eight, stills | 17.65 → 13.44 s | −23.85% | 2.822 → 2.133 s |
| Eight, scans | 22.70 → 17.69 s | −22.08% | 3.685 → 2.890 s |
| Eight, alternating text/media | 35.42 → 32.35 s | −8.66% | 2.812 → 2.474 s |
| Eight, clips | 14.24 → 14.23 s | −0.09% | 2.296 → 2.349 s |

The individual pairs were 348.04 → 327.03 s and 350.08 → 329.03 s (second pair run in reverse). The paired 95% interval for the mean time change was −8.10% to −4.29%, resampling whole bursts with their repeats. Both off runs scored 358/360, both on runs 359/360; all misses were PDF tables. The eight-client median first token improved from 1.226 to 1.117 s, but the overall eight-client p95 was flat.

Each enabled run recorded **198 GPU replays, 42 encoder misses and 26 evictions** across 240 single-image requests with 42 distinct sources. The other 120 media requests had multiple images. All four runs had zero ordinary prefix hits and zero reported sampling clamps. This workload deliberately reuses sources; expect less on unrelated uploads.

The separate position-shift test changed the text *before* the same image. All 24 eligible lookups hit with zero cached prompt tokens. Median first token fell from 408 to 320 ms. New namespaces and replacement images always missed; unsalted inputs and image pairs bypassed the cache. Cold primes took 417 → 433 ms. Both arms gave all 64 correct answers; only 41 raw answer hashes matched. “Exact” refers to the cached feature bytes, **not** identical sampled replies. The [CUDA graph test](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/hyperflare-qwen4-vision-embeddings.patch) compared the BF16 bits across request slots, generations and feature rows.

To reproduce, build the signed `VISION_EMBEDDING_CACHE_ENTRIES=16` variant. Keep that explicit `FLARE_CORE` and binary while switching the runtime count between 0 and 16. Run `work/media/bin/python tools/bench_mixed.py --panel full --shared-namespace --receipt work/vision-full.json`, then `work/media/bin/python tools/bench_reuse.py --mode images --reps 4 --receipt work/vision-probes.json`. Add `--require-hits` to the second command only with replay enabled. Use new receipt names and a fresh process per arm.

### Decoder interruptions on the stock agent runtime

The [original scheduler workload](#scheduler-under-an-active-decoder) matched on 24 short arrivals (129, 343 and 1,483 rendered tokens, seeds 14123 and 71922, one 512-token decoder). Again all 24 were correct and received text before the decoder finished. Median / p95 first content went from 181.6 / 490.6 ms to **183.7 / 537.3 ms** and median background throughput from 207.6 to 196.5 tok/s. This measures the current stock 0.7.7 server, not a new scheduler.

For the longer arrivals we waited for eight nonempty SSE content deltas from **every** active decoder. Three runs per cell, seed 14123. Each decoder generated 512 tokens. All 18 newcomers gave the exact answer. TTFT is to first content. Gap p99 is the median of per-run nearest-rank p99s, pooling streams within each run. Stalls count individual stream gaps strictly over 250 ms across all three runs. A delta can contain several model tokens.

| Decoders | New prompt | New TTFT | Background tok/s | Gap p99 | Worst gap | Stalls / gaps |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 1.207 s | 156.5 | 43 ms | 380 ms | 4 / 1,533 |
| 1 | 16,384 | 5.382 s | 98.4 | 229 ms | 508 ms | 6 / 1,533 |
| 1 | 32,768 | 7.710 s | 110.4 | 225 ms | 503 ms | 5 / 1,533 |
| 4 | 4,096 | 3.648 s | 547.0 | 53 ms | 677 ms | 2 / 6,132 |
| 4 | 16,384 | 5.513 s | 603.6 | 53 ms | 514 ms | 1 / 6,132 |
| 4 | 32,768 | 7.946 s | 651.2 | 50 ms | 525 ms | 1 / 6,132 |

All 19 stalls overlapped the interval from newcomer dispatch to first content. With four decoders, **none** had further visible output by the newcomer's first content in any of the nine runs. A low p99 can mean the newcomer waited; it does not show that prefill and decode overlapped efficiently. See [the command and event definitions](README.md#multiple-answers-to-one-prompt).

### Layer slicing: an independent full-target test

`tools/bench_layers.py` actually suspends prefill between groups of decoder layers, services a decode round on separate request state, then continues the same prefill. It does **not** divide the prompt into token chunks or replay earlier layers. The stock serving scheduler launches whole signed graphs, so this test uses the prepared **eager** Unbound text target. It is not a stock Flare flag. Do not compare its absolute rates with DFlash2 serving.

With the [layer-pacing recipe](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/hyperflare-qwen4-layer-pacing.patch), one ordered CUDA stream, deterministic dynamic MoE reductions, FP8 KV and MXFP8 target projections, we alternated whole/sliced execution order. Three background streams each ran 48 greedy steps after 128-token prompts. Each 4,096-token arrival was followed by four more decode steps to check continuation state. The first, unsliced 512-token qualification with ordinary dynamic reductions had a token mismatch across schedules. We did not accept that comparison. The deterministic 512-token check and all three 4,096-token pairs matched both their own warmup outputs and each other, for the arrival and background streams.

| 4,096-token arrival | Whole prefill | Four-layer slices |
|---|---:|---:|
| Median worst overlapping decode gap | 1,045 ms | 229 ms |
| Gaps over 250 ms / overlapping gaps | 3 / 3 | 0 / 30 |
| Median arrival first token | 964 ms | 1,702 ms |
| Median background output tok/s | 30.81 | 30.73 |

The ten slices executed layers 0–39 exactly once, interleaving nine background rounds. Timings include host dispatch, local embedding delivery and synchronization. Slicing made existing streams smoother, but the new request waited an additional 738 ms. The 250 ms counts use **whole overlapping gaps**; there are too few observations here to infer a production tail percentile.

To reproduce, stop the server and use one idle SM121 GPU. Set `view` to the verified Unbound checkout view printed during preparation (not the signed core). Install a separate experiment environment in this checkout:

```bash
export QWEN4_TOOLS="$PWD/work/spark-0.7.5"
python3 -EBs tools/qwen4_setup.py exporter-next-layer-pacing
CUDA_VISIBLE_DEVICES=0 "$QWEN4_TOOLS/exporter-next-layer-pacing/venv/bin/python" -B \
  tools/bench_layers.py --snapshot "$view" --layers-per-slice 4 --prefill-tokens 4096 \
  --decode-streams 3 --decode-steps 48 --rounds 3
```

### Event-driven prefill with a second arrival

We added a short, 128-token request **320 ms after** the 4,096-token arrival. The three background decoders stayed live for 48 greedy steps. On the same eager MXFP8 target, we rotated three schedules over three rounds. All nine trials matched the unsliced token sequences for both arrivals and every background decoder. Timings include synchronization. The event variant checks for the short request at each layer boundary and estimates when one more layer plus pending work and a decode round would exceed 250 ms.

| Median across three runs, except miss counts | Whole prefill | Every four layers | Event-driven |
|---|---:|---:|---:|
| Worst overlapping decode gap | 1,049 ms | 273 ms | 255 ms |
| Gaps over 250 ms / total | 3/3 | 3/30 | 2/21 |
| Long arrival first token | 974 ms | 1,751 ms | 1,486 ms |
| Short arrival first token from release | 838 ms | 182 ms | 190 ms |
| Aggregate background tok/s | 32.12 | 31.98 | 32.35 |

The short request waited 648 ms less than under whole prefill, but the long request waited 512 ms more. Pacing reduced the longest stall; it did **not** guarantee the deadline. This is a latency tradeoff, not a production throughput result. To reproduce, add `--event-gap-ms 250 --request-at-ms 320` to the preceding `bench_layers.py` command. The short request uses its own live state even though it has the same one-row tuning layout as the long request.

### Recurrent state: isolated GPU comparison

The [replay recipe](model/patches/hyperflare-qwen4-replay.patch) buffers accepted FP32 state corrections for live rows, folds when needed and materializes the selected state before checkpointing. This is a different path from the existing CuTe fused verification and eager commit. It is also different from eliminating rollback altogether. The device checks exercised cancelled, partial and full acceptance, width transitions, stale slots and snapshot/restore. The tiny numerical oracle checks against eager Triton; matching it does not establish identical full-model choices against CuTe.

| Eight lanes, 30 GDN layers | Normal round | Deferred round | Ratio |
|---|---:|---:|---:|
| Width 8, 1 accepted input | 8.025 ms | 6.414 ms | 1.25× |
| Width 8, 3 accepted | 8.157 ms | 6.601 ms | 1.24× |
| Width 8, 8 accepted | 8.475 ms | 6.832 ms | 1.24× |
| Width 4, 3 accepted | 7.752 ms | 4.942 ms | 1.57× |

`tools/bench_gdn.py --batch 8 --width 8 --accepted 3` in the replay exporter environment measures 15 timed CUDA graph replays of 12 rounds each, reporting median time per round. At width 8, a nonempty previous prefix folds every round. These timings include convolution, recurrence, gated normalization and commit, **not** projections, attention, expert dispatch, sampling or scheduling. They cannot be applied to whole-server tok/s.

#### Deferred updates in the full server

The isolated kernel gain **did not carry through at the same scale**. Some workloads improved modestly against a fresh [cache-matched control](#checking-the-holdout-baseline), but the media workload was slower. `FLARE_QWEN4_GDN_REPLAY=1` produced a signed 106-graph core with 86 MiB more reported device storage. We kept Flare 0.7.5 and the other default export arguments fixed. The reference is the prior 0.7.5 run for each workload except the new cold mixture and numerical probes, which use a fresh run of the original core.

| Matched workload | Default | Deferred |
|---|---:|---:|
| 504 requests, summed burst time · exact / 360 | 340.76 s · 357 | 346.32 s · 356 |
| Fixed 168-turn replay | 349.65 / 368.19 s | 358.57 s |
| Two seeds of tools + edit replays, total | 34.28 s | 38.01 s |
| Exact tools / 32 · edits / 32 | 32 · 5 | 32 · 6 |
| Repairs, off: correct / 36 · s/correct | 29 · 0.472 | 29 · 0.464 |
| Repairs, high: correct / 36 · s/correct | 35 · 2.640 | 36 · 2.557 |
| Cold 90-request mixture · exact / 60 | 74.52 s · 50 | 75.38 s · 47 |
| Four-client holdout code / prose / mixed, tok/s | 280.6 / 198.4 / 147.8 | 245.7 / 200.3 / 140.7 |
| Eight-client holdout code / prose / mixed, tok/s | 440.3 / 326.8 / 231.9 | 394.6 / 316.5 / 221.2 |

Holdout rates are median aggregate throughput over nine bursts per cell, matching all 54 schedules and per-lane prompt hashes and seeds. At eight clients, total time increased 10.50% on repeated code (paired 95% interval +6.60% to +15.23%) and 5.01% on mixed prompts (+2.31% to +7.79%). Four media errors were PDF tables. The high-effort change in cost per correct repair was −3.12%, with an interval spanning −18.91% to +10.16%.

The [numerical probes](#numerical-controls) did not establish equivalence. One of 25 sampled token sequences matched between cores, and 19/25 first-token winners matched. Neither core repeated a full sampled sequence in its own 20 comparisons to the first attempt. Reconstructing the highest-scoring path one token at a time matched 0/16 across cores; within-core repeats matched 0/12 on the default and 2/12 with deferred updates. The inputs matched, but ordinary dynamic reductions are not a bitwise reference. Keep this experiment off for concurrent serving.

### Copy proposals and calibrated verification

We used the [hybrid runtime and exporter](README.md#experimental-native-builds) with the 0.7.7 agent settings, Unbound and seven Dari proposals. These experiments change what reaches verification, not the number of model layers. **Dari still runs.** A copy replaces the proposal distribution with a point mass and still requires target verification. The search covers up to 2,048 committed tokens from the same request, matches 8–24 text tokens and requires at least two continuation tokens. It cannot import another request's history. Grammar-constrained rows bypass both policies.

For calibration, three separate processes handled 90 synthetic requests each. We discarded an initial run that also included the launcher's readiness check. The rebuilt runtime recorded only the explicitly marked streams: 4,727 training, 4,664 calibration and 4,616 test rounds across 90 distinct streams in each split. The traces contain confidence bins and acceptance counts, not token IDs or prompts. Only positions actually reached in verification contribute labels; a clipped last token is not a rejection.

The fit predicts rejection from the peak probability bin, depth and their interaction. A separate calibration pass adjusts probabilities and chooses a survival threshold. The slot cost was fixed at 0.15 before collection. The selected threshold was **0.12**. On 14,675 reached test positions the Brier score fell from 0.1544 (constant training rate) to 0.0909. Simulating the cutoff on unclipped test rounds withdrew 4,459 slots but lost 224 accepted proposals. This is a cost estimate: shortening a prefix on a fixed CUDA graph does not necessarily save proportional time. The score is not a measure of answer quality.

To reproduce the **same fit**, use `DFLASH_CUTOFF_MODEL=v1:4.698272825,-6.767930601,0.011697556,-1.996436559,0.12` with `DFLASH_HYBRID=learned` or `both`. To refit, use the [three-split procedure](README.md#experimental-native-builds) instead. For timing, use separate uninstrumented cores with tracing unset. Run `python3 tools/bench_draft_mix.py --split benchmark --receipt work/draft-timing.json` with a new receipt per arm. The fourth split uses a different seed and request hashes; exact grading covers the two rewrite and two agent workloads, not free-form code and prose. A failed request keeps its slot and elapsed time and is not retried. In that case the timing panel exits 2, counts any missed grade and leaves aggregate output rate unknown. The three data-collection splits instead stop on a failed stream.

Each timing arm had fresh processes for the 168-turn fixed-length agent replay (followed by two seeds of graded tools and independent replay edits), the 90-request cold mixture (followed by [edit locality](#code-focus-with-real-source-selection) tests), and the 504-request mixed panel. The 90 requests ran in 24 bursts at one, two, four and eight clients. A preliminary control stopped on an incomplete required tool call. We retained that error, corrected failure accounting and restarted that panel from the beginning. No partial timings entered the comparisons.

| Draft mode | Replay, s | Tools · edits exact / 32 each | Cold mixture, s · exact / 60 | 30 rewrites, s · exact | 504 requests, s · media exact / 360 |
|---|---:|---:|---:|---:|---:|
| Dari only | 367.16 | 32 · 5 | 73.94 · 49 | 17.64 · 30 | 339.15 · 358 |
| Copy | 331.46 | 32 · 10 | 74.77 · 49 | 18.63 · 30 | 350.96 · 360 |
| Cutoff | 315.79 | 32 · 7 | 72.53 · 50 | 17.62 · 30 | 337.78 · 359 |
| Both | 348.33 | 32 · 13 | 73.48 · 48 | 18.11 · 30 | 339.63 · 358 |

The copy path was active: the target accepted **5,544/5,775 copied drafts** on Python and configuration rewrites. But Dari already accepted 6,030/6,247 neural drafts there. Both arms emitted 7,094 tokens on those tasks; copying increased time per token by 5.64% (paired 95% bootstrap over bursts +1.13% to +10.80%). The replay took 9.72% less time, but its interval over eight tasks spans −20.58% to +1.60%, and the [earlier 0.7.7 runs](#agent-preset-versus-default) took 361.95 and 322.00 s. Focused edits were essentially unchanged cold (35.36 → 35.41 s) and warm (20.67 → 20.34 s, excluding setup), all 12 correct in each arm. Mixed time increased 3.48% (+2.49% to +4.48%). A high copy acceptance rate alone is not evidence for enabling this path.

The cutoff **without copying** changed the cold mixture from 20,720 proposed / 11,736 accepted to 17,100 / 11,785. Wall time per output token fell 2.35% (paired interval −5.25% to +0.76%). Free-form code and prose accounted for most of the reduction: 7,680 tokens in 45.62 → 43.86 s. These completions are not graded. At eight clients overall, time per output token rose 1.04% (−3.23% to +10.03%). Media burst time changed by −0.40% (−1.40% to +0.54%) with one missed PDF table. The first replay was 13.99% faster than the new baseline by elapsed time, but only 1.93% faster than the earlier 322.00 s result.

**Both policies together** produced 16,593 tokens in the cold mixture, with 5,643 of 5,986 copy proposals accepted. Wall time per token changed by −0.61% (−2.27% to +1.59%). The two-seed tool and replay-edit sequence took 40.37 s vs 37.79 s despite the higher exact edit count. A replayed edit is graded on the requested expression, not on hidden functional cases. Media time was within 0.15% of baseline, with two missed PDF tables. These runs do not reproduce a double-digit reduction in time per token.

**Reversing the run order.** We re-exported the same coefficients, checked the recorded options and ran the cutoff first, then the original core, on fresh processes with the same patched runtime. Both requests and prescribed output budgets matched the first pair. Replay numbers include generation but do not score the generated content.

| Replay time | Original | Cutoff |
|---|---:|---:|
| First pair, original first | 367.16 s | 315.79 s |
| Second pair, cutoff first | 389.23 s | 312.55 s |
| Mean of both runs | 378.20 s | 314.17 s |
| Three meeting tasks, mean subtotal | 218.56 s | 161.12 s |
| Kubernetes debugging and skill search, mean subtotal | 27.16 s | 20.86 s |
| Two Django tasks and one Sphinx task, mean subtotal | 132.48 s | 132.19 s |

The mean saving was **16.93%** (paired 95% interval 5.70–25.29%, resampling whole tasks with both repeats together). Prompt reuse was 92.36–92.37% throughout. The meeting tasks accounted for 57.44 of 64.03 seconds saved. **The three repository tasks were essentially unchanged.** The two new controls were slower than the previous 0.7.7 pair; this is not a universal speedup estimate.

In the second comparison we also ran the cold mixture and 72 functional repairs after the replay on each server. The mixture went 73.35 → 70.72 s, 50 → 51 exact out of 60. Pooling both pairs, seconds per output token fell 2.90% (1.22–4.63%, resampling the 24 matched bursts with both repeats). With thinking off, repairs went 28/36 → 27/36 at 0.496 → 0.460 s per correct answer. At high effort both solved 36/36 at 2.658 → 2.516 s per correct. Both repair cost intervals include zero change. Prefer testing the cutoff alone for similar long-form traffic, not enabling it globally for code or media.

### Checking the holdout baseline

Historical prompt identity was not enough to isolate a kernel or weight change. All runs had the same 54 bursts, 324 request hashes and sampling seeds, 12,252 input tokens, 160-token output ceilings and eight-lane 0.7.5 serving. **The historical run reused 6,352 input tokens.** The fresh process with the original core and no preceding workload reused 8,464, matching the December 19, deferred-update and Agent-Merge runs on **all 324 individual requests**. Another control after tool tests reused 7,040. We cannot attribute the entire old-to-new difference to caching.

| Eight clients, median aggregate tok/s | Code | Prose | Distinct mixed prompts |
|---|---:|---:|---:|
| Historical Dari | 440.3 | 326.8 | 231.9 |
| Fresh Dari after tool tests | 381.8 | 309.1 | 213.1 |
| Fresh Dari, dedicated process | 376.4 | 304.9 | 210.4 |
| December 19 kernels | 382.7 | 306.5 | 217.2 |
| Deferred recurrent updates | 394.6 | 316.5 | 221.2 |
| Agent-Merge | 401.4 | 306.0 | 213.9 |

Against dedicated Dari, the paired 95% intervals for **total burst time** included zero change for all three December 19 and Agent-Merge cells. Deferred updates cut total time by 4.31% on mixed prompts (2.77–5.84%) and 3.25% on prose (0.98–5.44%). The 1.89% saving on code was inconclusive. Each cell has nine paired bursts; there is no useful support here for applying the 1.24× isolated speedup to whole sessions. These controls also don't remove run-order, tuning or clock variation.

### Agent-Merge versus Dari

`DFLASH_DRAFTER=agent-merge` swaps only the drafter on Unbound 0.7.5. Both signed cores had 106 graphs and otherwise identical export options. Reported device storage rose by 14 MiB. The [converter](model/scripts/qwen4_merge.py) checks the GGUF layer references 20, 24, 28, 32 and 36. We verified that both native configs use zero-based taps 19, 23, 27, 31 and 35 and the Qwen4 decoder captures the **next layer's mixed input**, not the average of the residual streams. The pinned mixed-input capture test passed.

| Two seeds, 32 calls + 32 replay edits | Prior Dari | Fresh Dari | Agent-Merge |
|---|---:|---:|---:|
| Exact tool calls / 32 | 32 | 32 | 32 |
| Exact edits / 32 | 5 | 8 | 7 |
| Accepted / offered drafts | 3,079 / 4,377 | 3,199 / 4,488 | 3,087 / 4,289 |
| Speculative rounds | 697 | 770 | 733 |
| Accepted drafts per round | 4.418 | 4.155 | 4.211 |
| Total request time | 34.28 s | 38.67 s | 37.43 s |

The same 64 request hashes were measured in each arm. The small gain over fresh Dari (+1.37% accepted per round) is smaller than the difference between the two Dari runs. The [holdout](#checking-the-holdout-baseline) also depended on the reference run.

One of 168 turns failed in the first fixed-output replay: the server rejected an incomplete tool function in the searchable-index task. It reported 27,817 completed tokens, so **we excluded that run from speed comparisons, not from the failure count**. A separate fresh replay completed all 168 turns and 30,883 tokens in 348.06 s versus the prior 349.65 and 368.19 s; both paired intervals include zero. The cold 90-request panel took 77.37 vs 74.52 s (49 vs 50 exact of 60). The full media panel took 347.12 vs 340.76 s (+1.87%, paired interval +0.60% to +3.32%), with 359 vs 357 exact of 360.

| Functional repairs | Dari, correct · s/correct | Agent-Merge, correct · s/correct |
|---|---:|---:|
| Original 36, off | 29 · 0.472 | 33 · 0.387 |
| Original 36, high | 35 · 2.640 | 36 · 2.376 |
| New 72, off | 60 · 0.430 | 62 · 0.431 |
| New 72, high | 71 · 2.754 | 70 · 2.609 |

The initial 18.0% off-effort cost reduction **did not repeat**. The confirmation used the same [12 functions and budgets](#functional-edits-and-time-to-a-correct-answer), with `--seed 82448 --reps 6` on fresh servers and no repeated case/seed pairs from the first test. Cost per correct changed by +0.22% off (−11.40% to +13.13%) and −5.26% high (−15.50% to +7.40%). Keep Dari for the default.

### Model and adapter comparisons

We kept the eight-lane 0.7.5 setup, Dari and the two vision slots. Each new target ran on its own signed core. The BF16-source candidates use FP8 embeddings, online MXFP8 for eligible target projections and NVFP4 W4A16 routed experts, as in the earlier [Swift comparison](#swift-versus-unbound). They are not BF16 inference runs. We matched 36 [public cases](#chiseled-versus-unbound) at each effort (4,096 total tokens, up to 3,072 reasoning), 12 [functional repairs](#functional-edits-and-time-to-a-correct-answer) × three seeds at each effort (1,536 total, up to 1,024 reasoning), and two seeds of 16 tool requests plus 16 independent edit replays. All attempts count toward time per correct answer, including failures. The Unbound row uses the most recent matched run per workload; it is not a single uninterrupted session.

| Target | Public off / 36 · s/correct | Public high / 36 · s/correct | Repairs off / 36 · s/correct | Repairs high / 36 · s/correct | Exact tools / 32 | Exact replay edits / 32 |
|---|---:|---:|---:|---:|---:|---:|
| Unbound | 33 · 8.140 | 34 · 12.956 | 29 · 0.472 | 35 · 2.640 | 32 | 5 |
| Swift | 30 · 6.858 | 33 · 12.824 | 30 · 0.423 | 36 · 3.156 | 31 | 6 |
| Mako Pro | 31 · 6.372 | 33 · 12.205 | 28 · 0.507 | 36 · 3.614 | 32 | 7 |
| Mako Speed | 31 · 6.867 | 34 · 11.090 | 28 · 0.500 | 35 · 2.924 | 32 | 3 |
| Official Qwen4 | 31 · 8.021 | 31 · 17.959 | 29 · 0.486 | 36 · 3.666 | 32 | 4 |
| Official + OMP | 31 · 7.108 | 31 · 16.100 | 32 · 0.439 | 35 · 3.065 | 32 | 6 |
| Eidonix hybrid | 32 · 6.856 | 30 · 17.989 | 28 · 0.451 | 35 · 3.635 | 28 | 3 |

For visual quality we matched the [504-request schedule](#concurrent-image-and-text-control), not just the 128-request screen. Separately, we ran the same [three multimodal prompts](#retrieval-at-the-actual-prompt-lengths) and immediate repeats in a fresh 1,048,576-token process. The three cold times are first-token latency, **not** whole-response times. A perfect score on six lookups does not establish general long-context reasoning quality.

| Target | 504 requests | Media exact / 360 | Facts / 30 | 128,392 cold | 256,244 cold | 979,868 cold | 979,868 replay |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unbound | 340.76 s | 357 | 30 | 18.85 s | 41.15 s | 239.54 s | 272 ms |
| Swift | 340.01 s | 354 | 30 | 21.66 s | 45.93 s | 258.02 s | 280 ms |
| Mako Pro | 350.15 s | 353 | 30 | 22.13 s | 48.56 s | 270.04 s | 259 ms |
| Mako Speed | 344.16 s | 356 | 30 | 22.34 s | 48.78 s | 273.16 s | 257 ms |
| Official Qwen4 | 351.31 s | 351 | 30 | 22.27 s | 49.02 s | 276.08 s | 259 ms |
| Official + OMP | 342.31 s | 355 | 30 | 22.64 s | 49.14 s | 269.65 s | 270 ms |
| Eidonix hybrid | 322.75 s | 357 | 30 | 21.12 s | 48.01 s | 259.11 s | 271 ms |

**Mako Pro** used 12,977 reasoning tokens on the high-effort public panel versus Swift's 13,143, trading one gain for one loss at the same score. One high-effort answer hit the cap. On repairs it spent 11,153 reasoning tokens versus 9,928 for Swift and 7,444 for Unbound. Its high-effort cost per success rose 14.5% vs Swift at equal accuracy and 36.9% vs Unbound for one extra success (paired 95% interval vs Unbound +2.3% to +79.2%, resampling whole functions). It missed one image label and six PDF tables. Mixed time rose 2.75% vs Unbound (paired interval +1.16% to +4.49%). Shorter public answers did not translate into a general improvement.

**Mako Speed** solved the same 34 high-effort public cases as Unbound at 14.4% less time per correct answer (paired interval −30.1% to +2.4%). Relative to Swift, it gained one public answer and used 12,742 vs 13,143 reasoning tokens. With thinking off, it missed two public cases that Unbound solved and hit the limit once. On high-effort repairs it used 8,514 reasoning tokens and lost one solution against Swift. At the same score as Unbound, repairs cost 10.8% more per success (−22.1% to +48.6%). Four PDF tables were wrong. All six long requests matched the Swift prompts, but the longest cold request took 33.62 s longer than Unbound's. Neither Mako variant consistently improved both speed and quality.

**Eidonix hybrid** retained 12 MXFP8 and 28 NVFP4 routed layers. We used `QWEN4_TARGET=eidonix` with its native NVFP4 embeddings and the recipe's A16 decode override for NVFP4 experts. Its embedding payload **including scales** was 10.73 GiB vs 19.07 GiB, but reported device storage grew from 25.13 to 28.32 GiB. These are different storage categories, not a peak-memory measurement.

The hybrid completed the mixed panel 5.28% sooner than the earlier Unbound run (paired interval 3.68–6.81%) with the same exact count, trading two gains for two losses. It generated 28,577 vs 29,300 tokens; this is not a fixed-length decode comparison. All three misses were PDF tables. Eight-client long prompts benefited, but alternating text and media p95 first token rose from 2.731 to 2.853 s. High-effort public answers used 20,360 reasoning tokens and hit the limit three times. High-effort repairs cost 37.7% more per success (4.5–71.0%). One of 32 required tool calls failed at the stream boundary; it counts as a miss, not a timed turn. This is not a general quality-preserving replacement.

**Closing control.** We repeated the original 0.7.5 Unbound + Dari setup after the candidate runs. It took 341.76 s for 504 requests (+0.29% vs the earlier baseline), with 359/360 correct. Cached tokens matched lane by lane for all 504 requests across the original and final controls, both Makos, official, OMP, Eidonix, Agent-Merge, December 19 and deferred updates. Eidonix was still 5.56% quicker than this control, but missed two more answers. The final Unbound run retrieved all 30 facts, with cold TTFT of 21.21, 44.19 and 253.75 s and a 270 ms longest replay. The variation between 239.54 and 253.75 s on the unchanged core is why the single longest-context timings should not be read as precise rankings.

### Does the OMP adapter reduce work?

**Yes against its own base on this fixture, not against Unbound.** We merged the [dedicated adapter](https://huggingface.co/harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview/tree/ecaef21bad89d58f2bd0f063fbf004355f2c9336) into official Qwen4 before export. All 40 attention projections changed, all 128 embedding planes matched the base, and a separate FP64 calculation rounded to the same BF16 values at 409,600 sampled positions. Each signed core reported 106 graphs, identical device bytes and matching export options except for the target. This is not an adapter on Unbound.

The [bounded repair loop](tools/bench_repair_loop.py) gives the model read-only tools for the spec, buggy source and one failing example. It chooses the calls and submits a final expression for hidden tests. We used the same twelve functions at two seeds (61937 and 71863), up to six turns and eight served calls, `xhigh` with 2,048 reasoning tokens inside 3,072 per turn. Cost per solve divides total chat time, including failed attempts but excluding local grading, by the number solved. No generated code or shell command ran. These are **not** live OMP sessions or SWE-bench scores.

| 24 attempts | Solved | Turns | Tool calls proposed / served | Output tokens | All tokens | Chat time | s/solve |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unbound | 24 | 57 | 56 / 56 | 8,150 | 35,039 | 93.62 s | 3.901 |
| Official | 23 | 76 | 72 / 71 | 16,857 | 54,157 | 190.81 s | 8.296 |
| Official + OMP | 24 | 70 | 69 / 69 | 14,841 | 49,051 | 160.28 s | 6.678 |

The base made one invalid tool call. There were no transport failures. The adapter cut cost per solution by 19.50% (paired 95% interval 2.82–34.44%, resampling whole functions). On the 23 successes in common it saved 17.88%. It was **71.20% more expensive than Unbound** on the same 24 tasks (24.73–114.39%).

For comparison, with the entire repair prompt supplied up front, all three solved 24/24 at `xhigh` (two repetitions, root seed 61937, 3,072 reasoning tokens within 4,096). Unbound, official and adapted cost 6.447, 12.648 and 10.514 s per success. At **high** effort the adapter lost one of the base's 36 correct repairs while using 8,817 vs 11,122 reasoning tokens. Public scores were unchanged at each effort, but each exchanged one gain and one loss. Media improved by four answers against the base, still two short of Unbound.

To reproduce the loop, use the [verification command](README.md#verification-and-compatibility) twice per target with the two seeds and distinct receipt files. Compare `QWEN4_TARGET=qwen` and `QWEN4_TARGET=omp` with `PLE_DTYPE=fp8` for both.

## Implemented workflow checks

We measured the optional [agent preset](README.md#opt-in-agent-runtime), [append-only conversations](README.md#faster-follow-ups-on-long-conversations), [automatic prefix staging](README.md#automatic-staging-for-different-questions), [source placement](README.md#locality-for-code-edits) and [image regions](README.md#images-video-and-pdfs) against their original experiments below. Comparisons use one GB10, the same signed 106-graph Unbound + Dari MXFP8 core, eight lanes, two image slots, FP8 KV, 4,096-row prefill and a 262,144-token shared pool. No model changes. We used fresh loopback processes, offline verification, and separate namespaces for the two sides of input-layout comparisons. Times exclude server startup.

### Agent preset versus default

We ran the then-default stock 0.7.5 launcher and uncached agent preset in default → agent → agent → default order. The `agent` preset selected Flare 0.7.7, balanced scheduling and no persistent scheduler timings. To match the previous runs the 0.7.5 control also used `SCHEDULER_COST_CACHE=0`; normal 0.7.5 launches still save timings. We verified the executable, core and other launch options, checked reuse, rejected a conflicting alpha before restarting, and returned to the original runtime. The previous column is the [earlier direct version comparison](#runtime-on-the-same-signed-core), not a second speedup to add.

| 168-turn agent replay | Previous wall | New wall | Median first token | Median first visible | Prompt reuse |
|---|---:|---:|---:|---:|---:|
| Default A | 353.96 s | 349.65 s | 231 ms | 389 ms | 92.34% |
| Agent A | 336.53 s | 361.95 s | 158 ms | 322 ms | 92.37% |
| Agent B | 328.84 s | 322.00 s | 149 ms | 248 ms | 92.37% |
| Default B | 345.60 s | 368.19 s | 238 ms | 408 ms | 92.34% |

All 672 requests completed. Each run matched the same eight tasks, 2,538,856 input tokens and 30,883 output tokens. First visible excludes turns with no visible text (151, 150, 153 and 152 observations respectively). Total request time averaged **358.92 → 341.98 s**, 4.7% less, versus 4.9% in the earlier pair of runs. The first pair was **3.5% slower** and the reverse pair 12.5% faster. The council-votes task alone added 25.45 s in the first pair. A paired bootstrap over whole tasks, retaining both runs, gave −15.9% to +4.6% for the change in wall time (4,000 draws, seed 9308). This is not a guaranteed speedup or a solution-quality score.


The [full media control](#concurrent-image-and-text-control) matched all 84 bursts on source, seed, lane, task, repetition, rendered length and visual token count. Exact grades cover the 360 requests with a known answer; the other 144 are throughput probes. The last three rows are specifically for eight clients.

| Mixed panel | Prior 0.7.5 | Prior 0.7.7 | Stock 0.7.5 retest | Uncached agent retest |
|---|---:|---:|---:|---:|
| All 504 requests | 332.91 s | 325.07 s | 340.76 s | 348.24 s |
| Exact / 360 | 358 | 359 | 357 | 358 |
| Alternating text/media, median output tok/s | 138.54 | 143.01 | 141.42 | 138.19 |
| Alternating text/media, p95 first token | 2.862 s | 2.660 s | 2.731 s | 2.753 s |
| Rotating media, median requests/s | 2.84 | 2.89 | 2.79 | 2.74 |

This time the uncached agent preset took **2.2% longer** (paired 95% bootstrap over bursts: +0.8% to +3.5%). Both runs missed an image label and a PDF table; the stock 0.7.5 control missed one additional PDF table. With eight clients alone the score went from 239/240 to 240/240, but time grew from 208.37 s to 214.27 s. The earlier 2.35% speedup did not repeat. This comparison did not test the [later per-attachment cache](#independent-attachment-replay-and-eligible-pairs).

For [functional repairs](#functional-edits-and-time-to-a-correct-answer) we matched all 12 functions × three seeds × two effort levels by prompt hash, token count, seed and budget. Each cell shows **correct out of 36, then seconds per correct** including the cost of misses. There were no transport errors, cache hits or truncated answers.

| Reasoning | Prior 0.7.5 | Prior 0.7.7 | Stock 0.7.5 retest | Uncached agent retest |
|---|---:|---:|---:|---:|
| Off | 30 · 0.419 s | 31 · 0.409 s | 29 · 0.472 s | 27 · 0.475 s |
| High, 1,024-token allowance | 34 · 2.781 s | 35 · 2.383 s | 35 · 2.640 s | 36 · 2.485 s |

With reasoning enabled the preset recovered one miss and reduced cost per success by 5.9%. With reasoning off it fixed two and lost four. The same model and seeds did not always give the same answers across runs. Compare on your tasks rather than relying on the replay or a single perfect panel.

### Staging in the gateway

The [earlier experiment](#shared-system-message-confirmation) dispatched one request before the others **in the benchmark client**. This time every client started together. The [gateway test](tools/bench_prefill.py) used two private loopback relays to the same server: one sent every request straight through and the other recognized eligible waves. All 27K trials used the normal checkpoint allowance, 65,536-character threshold, separate namespaces per arm, and matching prompt hashes, seeds and token counts. Timings include gateway waits. We counted full reuse only if **every follower** reported at least the independently tokenized system length as cached.

| Agent, 27K common system | Previous simultaneous → manual, median | Gateway off → on, median | New correct off → on | Full reuse with staging | Staged p95 to first content |
|---|---:|---:|---:|---:|---:|
| 4 clients, seed 87291 | 16.88 → 4.63 s | 16.84 → 4.63 s | 24 → 24 / 24 | 6/6 | 4.46 s |
| 8 clients, seed 71251 | 33.37 → 18.92 s | 33.33 → 19.00 s | 31 → 32 / 32 | 2/4 | 33.18 s |
| 8 clients, seed 517979 | 33.76 → 4.95 s | 33.39 → 4.72 s | 23 → 23 / 24 | 3/3 | 4.50 s |

Four-client total time fell from **100.78 to 27.75 s**, and median physical prefill fell from 108,051 to 27,258 tokens. Across the seven eight-client waves, total time fell from **233.87 to 90.37 s** (54/56 → 55/56 exact). Five waves reused the full prefix, as before. In the other two the gateway released all seven followers on time but each reused **only 13 tokens**. They took 33.47 and 33.25 s, leaving the pooled p95 to first content at 33.06 s. Do not plan capacity from the fast bursts alone. No incorrect answer contained another lane's code.

**Controls on 0.7.7:** Each of the two 27K isolation tests used four clients, two waves per arm, seed 87291. Distinct salts with the same system took 16.67 → 16.95 s median, compared with 16.83 → 16.99 s previously. Different systems under the same salt took 16.84 → 16.97 s. Both were 8/8 per arm, with **zero followers and zero cached tokens**. For 2K, we lowered the threshold to 8,192 characters to actually stage all six waves. Only one reused the system; both arms scored 24/24 and median time **rose** from 1.66 to 1.68 s (previously 1.60 → 1.64 s). Across the 46 bursts the gateway recorded 85 followers and no wait timeouts. Leave short and unrelated requests alone.

**0.7.5 check:** On the same six four-client 27K systems, the gateway elected six leaders and held 18 followers without timing out, but **none** of the waves reused the full system. Median time barely changed (16.75 → 16.66 s, 24/24 both). The earlier manual policy reused four of six and took 16.80 → 4.68 s. On this hardware use the agent preset for staging and measure actual reuse, not just how many requests waited.

### Live append-only conversations

[The previous study](#changing-metadata-in-a-long-conversation) supplied the known answer as history on every turn. [`bench_history.py`](tools/bench_history.py) instead preserves **the actual reply** in each arm. Four ten-turn ledgers matched on fact and question hashes and sampling seeds (72271, temperature 0.7). Each arm had its own namespace. The rewrite arm changed the system instructions' leading audit stamp; `Conversation.ask(..., metadata=...)` kept that stamp on the corresponding user turn.

| History | Prior total and exact | Live total and exact | Follow-up token reuse | First visible p50 / p95 |
|---|---:|---:|---:|---:|
| Rewrite system | 119.10 s · 40/40 | 118.80 s · 40/40 | 0% | 2,840 / 2,861 ms |
| Append and retain | 21.76 s · 40/40 | 19.19 s · 35/40 | 99.81% | 70 / 79 ms |

The 83.8% time saving **did not preserve the earlier perfect score**. All five misses occurred in the first ledger. From the turn after the first miss, seven input lengths differed from the reference replay. A cache hit is not proof of a correct answer. The totals include all four cold starts; reuse and latency use the 36 follow-ups. End-to-end Python timings were 118.81 and 19.19 s.

**Quality check:** On a fresh process for each runtime, we interleaved four variants: real history, reference history, putting the stamp before rather than after the question, and real history at temperature zero. Each ran the original ledgers and four unseen ledgers (seed 183219), rotating order and keeping namespaces separate. All four variants scored **80/80 on each runtime**. The ordinary live variant took 43.13 s on 0.7.7 and 38.00 s on 0.7.5 for 80 requests. These different interleavings are diagnostic, not replacements for the original comparison.

Finally, we repeated only the first ledger on 0.7.7 in the **original two-arm order**. Both scored 10/10 (29.49 → 4.63 s). All 20 submitted histories matched the reference message hashes. We could not isolate the original five misses to a particular cause, so the main result includes them.

### Code focus with real source selection

We reran the [dictionary edit](#keeping-the-current-edit-close-to-the-question) with `bench_locality.py --assembled` using the real source selector, file citations and `--focus auto`. The two cold prompts had the same length (8,864–8,869 tokens across seeds). For the follow-up both arms retained the same history; only one appended the current excerpt. Seeds and expected output hashes matched the earlier hand-arranged prompts, not the literal prompt bytes.

| Placement | Previous edit time | New edit time | New exact | Median first visible | Draft acceptance |
|---|---:|---:|---:|---:|---:|
| Cold, original order | 42.97 s | 43.89 s | 12/12 | 1,375 ms | 59.2% |
| Cold, definition last | 33.86 s | 34.46 s | 12/12 | 1,393 ms | 97.1% |
| History, no excerpt | 28.13 s | 28.20 s | 12/12 | 105 ms | 61.3% |
| History, current excerpt | 20.11 s | 20.79 s | 12/12 | 134 ms | 90.5% |

Each arm produced 3,451 output tokens. Cold requests saved **21.5%** and follow-up requests saved **26.3%** versus 21.2% and 28.5% previously. The earlier cold control scored 11/12; all other prior arms scored 12/12. All 24 history setups returned `OK`. Both follow-up arms reused 8,784–8,789 tokens. Including setup and selection, total time fell from **45.14 to 37.75 s** (16.4%); selection alone took under 2 ms per 12-request arm. The gain is in completing the edit, not getting the first token sooner. This is a small localized edit, not a whole-repository benchmark.

**December 26 rerun on 0.7.11.** Both model-protocol passes of the [full suite](#full-suite-on-the-0711-default) ran the same two commands with seed 19649, six edits per arm. This result made `--focus auto` the client default.

| Six edits per arm, two passes | Edit time | Exact | Median first visible | Draft acceptance |
|---|---:|---:|---:|---:|
| Cold, original order | 20.11, 19.99 s | 6, 6 | 1,396, 1,379 ms | 58.1%, 58.2% |
| Cold, definition last | 15.99, 16.02 s | 6, 6 | 1,409, 1,384 ms | 97.0%, 96.5% |
| History, no excerpt | 12.57, 12.94 s | 5, 6 | 79, 99 ms | 56.6%, 56.4% |
| History, current excerpt | 8.83, 9.01 s | 6, 6 | 127, 129 ms | 90.8%, 88.6% |

Every arm produced 1,725 output tokens per pass. Cold edits took 20.2% less time and follow-ups 30.1% less, averaged over the two passes.

### Chart titles with the image client

We retested [the 131 held-out chart titles](#chart-titles-at-a-known-location) with the production image worker. Every source hash, processed image digest, seed, prompt length and visual token count matched the earlier prototype. Each request started uncached, with view order rotated. Times include preparing the image. The two seeds use the **same** charts, not 262 different images.

| Seed and view | Prior correct / 131 | Now correct / 131 | Prior total | New total | Median visual tokens |
|---|---:|---:|---:|---:|---:|
| 12406, full auto | 82 | 82 | 69.57 s | 69.60 s | 700 |
| 12406, full low | 77 | 73 | 50.88 s | 51.52 s | 252 |
| 12406, `top-quarter`, low | 94 | 95 | 47.72 s | 47.80 s | 175 |
| 48217, full auto | 78 | 82 | 69.28 s | 70.01 s | 700 |
| 48217, `0,0,1,0.25`, low | 93 | 90 | 45.29 s | 45.91 s | 175 |

The two region forms produced identical images. Together the crops took **93.71 s instead of 139.61 s** and improved the normalized exact grade from **164 to 185 out of 262**. They recovered 33 answers and lost 12. Resampling whole images with both seeds kept together gave 95% intervals of 31.2–34.6% time saved and +1.9 to +14.1 percentage points in accuracy. Lowering whole-image detail alone lost nine on the first seed. Use a crop for a known title area, not for bar heights, legends or unknown layouts.

**Case-sensitive output:** Three of ten application probes failed a strict `ALPHA` check on one synthetic banner. On a controlled replay we compared both region forms with a manual 896 × 192 crop. The pixels and bytes sent upstream were identical. The model returned `alpha` for all three under the same seed; asking explicitly for uppercase returned `ALPHA`. The chart score, as before, normalizes case. Do not treat it as an exact OCR score.

### Local OCR with known regions

These timings are for **local English Tesseract only**, before the transcript goes to Qwen. We alternated order within each set and used the same PNGs in both arms. Reported times include starting the restricted crop worker and keeping the region at original resolution. No GPU work ran concurrently. These are additional controls, not reruns of the chart test.

| Synthetic PNGs and field | Region | Whole | Crop | Correct in each arm |
|---|---|---:|---:|---:|
| 1,024 × 576 labels, primary code | Top half | 3.81 s | 6.46 s | 40/40 |
| 1,920 × 2,560 invoices with 34 line items, invoice number | Top quarter | 25.86 s | 8.40 s | 24/24 |

The crop saved 67.5% on dense pages, including 3.13 s preparing the regions. On small labels it **added** 69.6% because OCR was already cheap. The score checks the requested field only, not the complete transcript. Use `--ocr en --region top-quarter` only when that field really is in the header.

## Follow-up: runtime, reasoning and checkpoint comparisons

The starting point here is [4716d0e](https://github.com/Actu4l-Human/Qwen4-hyperflare/commit/4716d0e05eb11dcb636bf06471507827b762e09d), **not** the earlier RadixArk release. The fresh control used the same signed Unbound v1.4 two-slot core as the [previous scheduled Dari + packed run](#two-vision-slots-matched-to-the-previous-mixed-release-run): one GB10 (SM121), driver 580.196.07, eight lanes, two vision slots, FP8 KV, 4,096-row prefill, seven proposals, MXFP8 target projections, RAM embeddings. We disabled persistent scheduler cost history, not GPU prefix reuse. Each arm used a private loopback endpoint with verified signatures and weights. Unless indicated, rates exclude export and cold launch. Workloads measure different things; in particular, a fast forced-length replay is not a correct code change.

**Practical choices on this Spark:**

- For alternating images and text, retain Unbound, two image slots and the existing Dari draft. Compare [the full 504-request run](#full-media-and-long-context-confirmation) rather than picking the fastest repeating-code row.
- For sequential agents, try 0.7.7 first. For many short tool calls on 0.7.5, [try v3 separately](#dflash2-v2-and-v3-on-unbound). The [same-core comparison](#do-077-and-v3-work-better-together) did not show a reliable extra benefit from combining them.
- Before re-exporting, [move the active code next to the question](#keeping-the-current-edit-close-to-the-question), [reuse long shared instructions](#shared-system-message-confirmation) or [send only a known title region](#chart-titles-at-a-known-location) when appropriate. These address different costs; **do not add the percentages together**.
- [Time per correct repair](#functional-edits-and-time-to-a-correct-answer), [quality on unfamiliar functions](#can-cheap-attempts-decide-when-to-think), [long retrieval](#retrieval-at-the-actual-prompt-lengths) and [numerical error](#numerical-controls) answer different quality questions. No candidate won all of them.

### Runtime on the same signed core

We installed the official [0.7.7 ARM64 release](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.7.7) alongside 0.7.5. The model, draft, image capacity, 262,144-token shared KV budget and compiled graphs did not change. The runtime's verification policy did: the older version used the released batch-dependent alpha schedule; 0.7.7 retired those tuning flags. This is a **runtime** comparison, not attribution to an individual PR.

The [AA AgentPerf Local](https://github.com/ArtificialAnalysis/aa-agentperf-local/tree/f1530bbdfdc16dba58de0abe0ef8cba95b1a840d) order was 0.7.5 → 0.7.7 → 0.7.7 → 0.7.5. Each pass began on a fresh server with the same explicit cache namespace (`13498654449370165091647231204487`) and seed 4321. All **672/672** requests completed at their exact budgets. Each pass matched on eight tasks, 168 turns, 2,538,856 input and 30,883 output tokens. The reported rate divides output by cumulative HTTP request wall time. First-token timing uses the first streamed choice; it is not necessarily visible answer text.

| Pass | Wall s | Output tok/s | Median first token | p95 first token | Prompt-token reuse |
|---|---:|---:|---:|---:|---:|
| 0.7.5 A | 353.955 | 87.25 | 196 ms | 775 ms | 92.34% |
| 0.7.7 A | 336.529 | 91.77 | 143 ms | 736 ms | 92.37% |
| 0.7.7 B | 328.840 | 93.91 | 149 ms | 732 ms | 92.36% |
| 0.7.5 B | 345.603 | 89.36 | 195 ms | 773 ms | 92.34% |

The two new-runtime runs took **4.92% and 4.85% less time**, with median first token down 27.2% and 23.8%. Cache reuse was already high. Five of the eight tasks got faster on average; one council-budget task took 19% longer. The replay fixes output lengths and reuses recorded histories; it neither executes tools nor measures whether the model solved the tasks. These figures are not an official AgentPerf score.

The [held-out concurrency workload](#held-out-batch-verification) followed the second replay on each version. It matched all 324 input texts, lengths and seeds across 54 bursts. Each cell is the median of nine aggregate output rates, in tok/s.

| Runtime | Code 4 | Prose 4 | Mixed 4 | Code 8 | Prose 8 | Mixed 8 |
|---|---:|---:|---:|---:|---:|---:|
| 0.7.5 | 280.65 | 198.41 | 147.84 | 440.26 | 326.79 | 231.92 |
| 0.7.7 | 266.52 | 204.27 | 151.41 | 401.85 | 319.55 | 231.32 |

All six paired 95% burst bootstrap intervals included zero. For eight-client code the matched geometric mean change was −5.19% (−10.34% to +1.13%), and for mixed text it was −1.09% (−3.68% to +1.47%). The serialized replay gain did **not** establish a general concurrency gain.

### Concurrent image and text control

We reused the [two-slot workload](#two-vision-slots-matched-to-the-previous-mixed-release-run) on fresh servers. All 84 burst signatures matched on task, repetition, lane count, per-lane source hash, seed, prompt length and visual token count. Total time covers all 504 requests with four or eight clients. The eight-client workload rates below are medians, and p95 is over the individual requests. Inputs were prepared before timing. The repeated prompts use the separate three-burst control, not the nine-burst holdout.

| Metric | Previous published | Fresh 0.7.5 | Same core, 0.7.7 |
|---|---:|---:|---:|
| 504 requests, seconds | 330.91 | 332.91 | 325.07 |
| Exact / 360 | 359 | 358 | 359 |
| Distinct text, tok/s | 233.88 | 235.72 | 242.98 |
| Text p95 first token, s | 0.235 | 0.177 | 0.477 |
| Alternating text/media, tok/s | 140.48 | 138.54 | 143.01 |
| Alternating p95 first token, s | 2.728 | 2.862 | 2.660 |
| Rotating media, requests/s | 2.75 | 2.84 | 2.89 |
| Repeated code, tok/s | 411.2 | 428.0 | 400.8 |
| Repeated prose, tok/s | 309.8 | 319.7 | 322.2 |

Versus the fresh control, 0.7.7 reduced total burst wall time 2.35%. The geometric mean per-burst change was −2.22% (95% paired bootstrap −3.32% to −1.23%). It missed one PDF table answer; 0.7.5 additionally missed one image label. Both recovered 16/16 short and 8/8 long independent labels without cross-talk. On 96 separate short requests, throughput rose from 289.69 to 340.57 tok/s with all 96 correct on each. The 22-case local panel went from 13 to 15 passes, recovering the agenda and bar-chart cases, but not either ledger. The text-tail regression and slower repeated code make this a workload choice, not an across-the-board upgrade.

The tail increase was uneven. All **three** 0.7.7 text requests exceeding 300 ms came from the first eight-client text burst. Removing one burst at a time gives p95 values from 258 to 477 ms, versus 169–177 ms for 0.7.5. A separate 0.7.5 run on a freshly started server took 333.08 s, scored 358/360 and had text p95 of 184 ms. We keep the slow requests in the headline numbers.

### Scheduler under an active decoder

`tools/bench_scheduler.py` submits a cold prompt after eight visible decoder chunks. We used 512 background tokens, exact rendered lengths of 129, 343 and 1,483, four repetitions per size and seeds 14123 and 71922. The short prompts all produced the expected ID and a first token before the incumbent finished: **24/24 per arm**. The p95 is nearest-rank over the combined 24 requests. A separate screen with 72 prepared text, media and alternating requests per arm graded 36/36 correctly on all seven.

| Build | Policy | Short p50 / p95, ms | Background tok/s | 72-request screen, s |
|---|---|---:|---:|---:|
| 0.7.7 official | balanced | 181.6 / 490.6 | 207.6 | 44.71 |
| 0.7.7 official | interactive | 182.0 / 379.3 | 207.4 | 44.30 |
| 0.7.7 official | throughput | 181.1 / 388.3 | 205.2 | 44.51 |
| 0.7.7 source | throughput | 181.1 / 422.1 | 205.7 | 44.25 |
| #1113 source | throughput | 181.4 / 428.4 | 206.0 | 43.64 |
| 0.7.7 source | balanced | 181.8 / 490.6 | 206.0 | 45.33 |
| #1113 source | balanced | 180.1 / 489.4 | 207.0 | 43.19 |

To isolate [#1113](https://github.com/NVIDIA/hyperflare-inference/pull/1113), we built both [the parent](https://github.com/NVIDIA/hyperflare-inference/commit/7af47681272586bf3d106b432e8cfc7f54444a2a) and [the merge](https://github.com/NVIDIA/hyperflare-inference/commit/95002af7b3008bd79131e7bd4f08275e859d6158) with Rust 1.100.1 and `cargo build --locked --offline --release --manifest-path flare-cli/Cargo.toml --bin flare` after fetching the locked dependencies. Set `FLARE_BIN` to the resulting binary and `FLARE_VERSION=0.7.7` for these untagged `0.0.0` builds. We did **not** reproduce a short-request starvation problem or a clear fairness improvement on this 4,096-row core. The upstream simulator uses different shape catalogs. The managed release does not include that later source change.

### Reasoning limits and session storage

We sent a fixed arithmetic prompt with the old `thinking_budget` spelling, then the native `thinking_token_budget`, with an independent total limit of 900. The old field did **not** bind. Both JSON and SSE replies using the corrected field produced visible, naturally finished answers. A small cap did not guarantee a good answer.

| Runtime | Old field: requested 8 / 32, actual reasoning tokens | Corrected JSON | Corrected SSE | Correct at 8 / 32 / 128 |
|---|---:|---:|---:|---:|
| 0.7.5 | 193 / 108 | 8 / 32 | 8 / 32 | No / No / Yes |
| 0.7.7 | 96 / 87 | 8 / 32 | 8 / 32 | No / No / Yes |

The smart client also honored 32 on both runtimes. An uncapped run used 111 and 109 reasoning tokens respectively. These are single samples on one problem, not a universal reasoning policy. A forced reasoning close can add one count at the boundary. Total generated tokens include control tokens; subtracting reasoning from total is **not** an exact visible-text count.

`tools/bench_responses.py` measured four separate 9.5K-token roots, each with four sibling questions. It checked retrieval, branching, `store: false` for the children, deletion, a missing parent on GET and rejection of a subsequent continuation. Only the generation POSTs are timed. Default retention remains off.

| Runtime / request form | Exact branches | Branch POST body bytes | Input cache reuse | Median branch wall |
|---|---:|---:|---:|---:|
| 0.7.5 full history | 16/16 | 880,640 | 99.70% | 131.1 ms |
| 0.7.7 full history | 16/16 | 880,640 | 99.70% | 129.2 ms |
| 0.7.7 `previous_response_id` | 16/16 | 5,672 | 99.71% | 124.8 ms |

The two 0.7.7 arms matched rendered token counts. The main win was **99.36% less branch request data**, not a proportional speedup on loopback. The POST byte counts exclude HTTP headers and the initial prompt.

### Functional edits and time to a correct answer

For the original `bench_agents.py` replay, a different expression tree can fail even if it computes the right result. The additional [repair suite](tools/bench_tasks.py) asks for a one-expression fix to each of 12 small functions, then checks the proposed expression on hidden combinations of inputs. The restricted interpreter supports integer arithmetic, comparisons, conditionals and a few numeric functions. It does **not** execute generated Python. This tests actual boundary behavior, not large multi-file maintenance or a sandboxed repository benchmark.

```bash
python3 tools/bench_tasks.py --url http://127.0.0.1:8888 --suite repairs \
  --tiers off,high --high-budget 1024 --max-tokens 1536 --reps 3 --seed 61937 \
  --receipt work/repairs.json
```

The table below holds target, prefill and runtime fixed and changes only the drafter. Scores are 12 functions × three seeds. The cost divides **all** request time, including wrong responses, by successes. Each arm solved a slightly different mix of cases. A single extra pass is weak evidence.

| Unbound drafter | Off correct / 36 | Off s/correct | High correct / 36 | High s/correct | High reasoning tokens |
|---|---:|---:|---:|---:|---:|
| Dari | 30 | 0.419 | 34 | 2.781 | 7,666 |
| v2 | 28 | 0.431 | 36 | 2.473 | 7,145 |
| v3 | 29 | 0.414 | 36 | 2.531 | 7,749 |

At high effort, v2 and v3 recovered the same two failures. The observed cost reductions (11.1% and 9.0%) were not decisive: paired 95% intervals over the twelve functions were −26.8% to +8.8% and −21.9% to +7.4%, respectively. With thinking disabled, neither matched Dari's grade. These results use actual multi-line function prompts. All comparisons use matched request hashes; the earlier screen with escaped line breaks in ten prompts is excluded.

The six-case core panel uses different prompts and budgets: two code edits, two reasoning problems and two formatting instructions, each run with three root seeds (61937, 71863, 82448), 1,536 total tokens and reasoning limits 0 (disabled), 64, 256 and 768. All requests were cold. On the released Dari core:

| Effort | 0.7.5 correct / 18 | 0.7.5 s/correct | 0.7.7 correct / 18 | 0.7.7 s/correct |
|---|---:|---:|---:|---:|
| Off | 13 | 0.448 | 12 | 0.456 |
| Low | 10 | 1.663 | 11 | 1.260 |
| High | 13 | 2.643 | 11 | 3.000 |
| Xhigh | 14 | 4.326 | 14 | 4.655 |

A separate check started off and allowed up to two higher-effort calls only when a semantic checker rejected the answer. It solved 5/6 on each version, spending 11 calls / 38.80 s on 0.7.5 and 10 calls / 36.47 s on 0.7.7. This used a known-answer checker, not general automatic detection of a wrong answer. In ordinary use the built-in trigger is an empty or reasoning-only reply. There is no free quality gain from blanket escalation.

#### Can cheap attempts decide when to think?

We tested whether two fast answers agreeing is enough to skip a high-effort attempt, a small [DART](https://arxiv.org/abs/2606.23181)-inspired test, not a reproduction. On the first 12 functions and two seeds, agreement used 1.54 s per success versus 2.57 s for always-high, but accepted one wrong answer. We then froze the rules and used **12 new functions × four seeds** on 0.7.7. We resolved each attempt before running the hidden grader.

- **Agreement:** two no-thinking completions in one request; require the same integer results on 40–64 probes. These probes compare the two expressions, not their values against an answer key.
- **Examples:** require one fast attempt to pass three explicit example tests per task. All 36 examples were disjoint from the hidden grading inputs.
- **Confidence:** require a valid expression and a mean negative log probability no greater than 0.20 over the least likely tenth of output tokens. The threshold was chosen on the pilot.
- Any rejected fast path made **one** high-effort call. All arms paid all their request time, including fallbacks. The high-effort budget was 1,024 reasoning tokens within 1,536 total.

| Policy | Correct / 48 | Early exits | Wrong early exits | Requests | Reasoning tokens | s/correct | Correct within 3 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Thinking off | 28 | — | — | 48 | 0 | 0.681 | 28 |
| High | 40 | — | — | 48 | 14,599 | 4.238 | 19 |
| Agreement | 39 | 26 | 3 | 70 | 8,775 | 3.110 | 25 |
| Examples | 37 | 32 | 6 | 64 | 6,954 | 2.530 | 28 |
| Confidence | 35 | 8 | 1 | 88 | 12,481 | 4.649 | 20 |
| Examples and confidence | 40 | 6 | 1 | 90 | 14,744 | 4.598 | 19 |

The two checks together tied high effort by count, but exchanged two correct answers for two misses and took 8.5% more time per success. The faster policies lost correct answers. No rule passed a general quality-preservation test. Use checks that actually establish correctness for the operation, not model agreement or a few examples alone.

### What changed in prefill

[SM121 attention](https://github.com/local-inference-lab/hyperflare-recipes/commit/ba5776820a0dca643d7e05670f39bd5b9db4b3a6) had quantized queries and softmax weights even with FP8 **KV** selected. `PREFILL_KERNELS=accurate` keeps the normal BF16 query path and applies the [four-warp tuning correction](https://github.com/local-inference-lab/flashinfer/pull/575) to direct SM121 prefill. This is a focused backport: the independent GDN L2-ring path and the unused-KV-tail fix are retained. The original two-slot autotuning database had selected two warps in four of 24 eligible larger shapes. That is a planning observation, not proof the live fast path executed those plans.

On this Spark, [the isolated probe](model/tools/bench_prefill_kernels.py) used Qwen4 geometry, identical FP8 keys/values, 2,048 BF16 query rows, 16 query and two KV heads of width 256, and 512 selected groups. It compares 128 evenly spaced rows to dense FP32 attention on exactly those selected keys, including the elementwise sigmoid gate. The second input multiplies one query coordinate by 12. Lower relative L2 is better. Times are medians of 21 CUDA graph replays and exclude selection, output projection, loading and JIT.

| Attention + gate | Normal relative L2 | Outlier relative L2 | Normal ms | Outlier ms |
|---|---:|---:|---:|---:|
| Release FP8 query | 0.035958 | 0.032543 | 3.525 | 3.526 |
| Direct, two KV warps | 0.003278 | 0.003151 | 7.273 | 7.269 |
| Direct, four KV warps | 0.003282 | 0.003151 | 5.338 | 5.323 |

Here **keeping the query in BF16** reduced error by about an order of magnitude. Four warps cut direct-kernel time by 27% but did **not** improve the synthetic accuracy versus two. It remained about 51% slower than the release specialization. Neither figure is an end-to-end throughput ratio.

[Hyperconnection #417](https://github.com/local-inference-lab/hyperflare-recipes/pull/417) is independently selectable with `PREFILL_KERNELS=hc`. We checked out only the [pinned component](https://github.com/local-inference-lab/hyperflare-recipes/blob/12bc3ae234af855eca6aba58ba7d6a4379c72c00/hyperflare_recipes/components/hyperconnection_combine.py). All four cases selected the cooperative kernel. Hashes of **all** the output tensors matched the release byte-for-byte at hidden size 2,048, rank 256, four residual streams.

| Rows | Fused MLP | Release ms | Cooperative ms | Time saved |
|---:|:---:|---:|---:|---:|
| 4,096 | No | 1.284 | 0.950 | 26.0% |
| 4,096 | Yes | 1.346 | 1.022 | 24.1% |
| 8,192 | No | 2.508 | 1.846 | 26.4% |
| 8,192 | Yes | 2.693 | 2.015 | 25.2% |

To reproduce on an idle GB10, run `tools/bench_prefill_kernels.py --component attention` with the pinned exporter Python, and `--component hc` separately with the release and `exporter-next-hc` Python interpreters. Standalone kernel gains cannot be added to model-level percentages.

**Does the cooperative microbenchmark gain carry over?** Only partly. `flare inspect --graphs --json` showed the 4,096-token prefill graph changing from 2,302 nodes and no minimum SM reservation to 2,379 nodes and 48 required compute SMs. The 256–3,072 token graph counts and SM reservations did not change. Both exports used 106 signed graphs and 26,981,957,632 device bytes in the Flare rank manifest. End-to-end 25K prefill went from 7,023 to 7,208 input tok/s (+2.6%), but 6.3K prefill fell from 6,756 to 6,592. The 128-request screen passed 80/80 on both, with wall time **70.33 → 72.57 s**. That is a much smaller and less consistent effect than timing the hyperconnection operation alone.

We then ran the same sequence on five eight-lane, two-slot exports: repeated prompts and prefill, two agent seeds, local quality, three effort sweeps and the 128-request media screen. All five had identical manifest arguments, 106 graphs, FP8 KV and the Dari drafter. Here the **matched-order control** matters: the same release core ranged from 70.33 to 73.64 s on the screen depending on startup and prior workload.

| Kernel choice | 6.3K input tok/s | 25K input tok/s | Eight-client code / prose tok/s | Tools / 32 | Local / 22 | Media / 80 | Screen wall, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock, matched order | 6,451 | 6,856 | 446.5 / 318.5 | 32 | 14 | 80 | 73.64 |
| `hc` | 6,592 | 7,208 | 425.6 / 305.0 | 32 | 12 | 80 | 72.57 |
| BF16 query only | 5,371 | 5,939 | 408.1 / 293.2 | 31 | 13 | 79 | 75.56 |
| `accurate` | 5,656 | 6,274 | 416.1 / 304.5 | 32 | 12 | 80 | 75.59 |
| `accurate-hc` | 5,888 | 6,494 | 412.7 / 308.8 | 32 | 13 | 80 | 75.76 |

The four-warp policy recovered 5.7% in 25K prefill versus the BF16-query-only build and `hc` recovered another 3.5% relative to `accurate`. Together they were still **5.3% slower** than matched stock. The standalone `hc` result was faster for that prefill and slightly faster for the screen against this control, but slower for both repeated code and prose. None of these measurements justifies a general speed claim.

#### Checking newer Spark tuning against this model

[FlashInfer #614](https://github.com/local-inference-lab/flashinfer/pull/614) changes MXFP8 defaults. Rather than applying a different model's percentage to this one, we compared exact shape and tactic entries in the recorded stock export. At K=2,048 and N=12,288, the proposed four-way split with eight warps was already in the search. At M=8 it took 130.75 μs versus the selected 109.54 μs, and at M=16 it took 146.02 μs versus 112.05 μs. At M=32 the search already chose a quantized kernel. These are **old-build tuning samples**, not timings from running the new commit.

The [new wide NVFP4 head default](https://github.com/local-inference-lab/flashinfer/pull/617) needs K≥3,072. Our 35B draft head is 248,320 × **2,048**. The new BF16 head policy doesn't describe our MXFP8 target head either. The [packed W4A8-MX proposal](https://github.com/local-inference-lab/flashinfer/pull/618) concerns another format: the recorded 34 routed-expert shapes here use NVFP4. None of those upstream headline gains is counted below.

We checked the [subsequent MXFP8 mid-batch policy](https://github.com/local-inference-lab/flashinfer/pull/620) as well. For the 256-row, 2,048-wide projections at output widths 640, 1,024 and 2,560, the best recorded 128×64×128 tile times were 24.99, 27.97 and 41.56 μs. The existing tuning winners were 22.36, 27.97 and 41.35 μs. The proposed tile was already tested on all three. The Stream-K default in that change is restricted to `gemm.mm`, not the block-scaled calls. A new default can help an untuned deployment without improving a tuned core.

### Numerical controls

We measured the next-token distribution after 96 fixed, cold prefixes of 1,149–10,436 tokens (54 over 4,096). They combine code or record histories with twelve continuations at eight depths. Each request provides the exact token IDs and asks for one token, so an early sampling difference cannot change later inputs. We matched the checkpoint, tokenizer, prompt IDs, output vocabulary and 20-alternative width before comparing.

Restart variability matters here. On two independent starts of the **same** released eight-lane core, only 86/96 top choices matched. On the original-precision single-lane 512-row core with the usual dynamic MoE reductions, 84/96 matched. Using [deterministic MoE reductions](README.md#verification-and-compatibility) on the 512-row core gave **96/96** top choices and zero mean absolute change in shared log probabilities on restart.

The 512-row reference avoids the larger-query specialization without dequantizing Unbound's NVFP4 experts or its FP8 KV cache. The larger-chunk comparison also changes chunk boundaries and potentially expert dispatch, not just the attention arithmetic. `KL` here is the mean reference-to-candidate divergence in nats after grouping every token outside the shared top sets into one bin. It is a **lower bound**, not full-vocabulary KL against a BF16 model. For attention alone, the FP32 comparison above is the independent numerical reference.

With deterministic MoE, one lane, original dense projections and Dari, we exported three 4,096-row variants. The BF16-query-only build is a diagnostic control, not a separate launcher setting. The unguarded tuning ledger selected two warps for five of eleven eligible shapes. The guarded ledger offered only four for all eleven. Each row below uses the same 512-row reference.

| 4,096-row path | Top choice matches / 96 | Matches over 4,096 / 54 | Mean KL | Median KL | Identical top-20 scores on restart / 96 |
|---|---:|---:|---:|---:|---:|
| Stock | 84 | 46 | 0.04500 | 0.01381 | 96 |
| BF16 query only | 82 | 46 | 0.05858 | 0.01178 | 96 |
| BF16 query + four warps | 85 | 47 | 0.05555 / 0.05799 | 0.01178 | 87 |

All 96 top choices repeated on each core. The nine non-identical score lists were all in prompts longer than 8,192 tokens. We kept both readings. Restricting the comparison to the **same bins on all captures** retained 97.5% of the reference mass on average. The guarded build's mean KL change versus stock was +0.0105 nats (95% interval −0.0064 to +0.0321) and +0.0129 on restart (−0.0078 to +0.0402). We resampled the twelve continuations 4,000 times, keeping each one's eight prompt depths together. The isolated attention improvement did **not** establish lower model-level error on this panel.

As a sensitivity check, we also rebuilt the 512-row reference with the four-warp restriction. Its full top-20 scores were identical on restart, but only **87/96** first choices matched the original 512-row reference. Against this alternative, stock matched 87/96 (mean KL 0.06578), BF16 query alone 85/96 (0.06720), and BF16 + four warps 86/96 (0.06824 and 0.07176). The one-position advantage for the four-warp candidate became a one-position disadvantage. The difference between the two reference builds is larger than that margin.

### Locality and repeated work

[FrontierReplay](https://arxiv.org/abs/2611.26020) studies exact recurrent checkpoints at branch boundaries. It requires a different engine implementation; our test instead uses [Helios's existing checkpoint selection](https://github.com/NVIDIA/hyperflare-inference/blob/v0.7.7/docs/gpu-prefix-cache.md). With several questions ready at once, send the first question normally. When the first **content** delta arrives, send the remaining questions concurrently with the same immutable system message. No extra generation, warm-up or runtime patch is required. Only share a prefix within a single trust boundary.

In a four-client 0.7.7 pilot with two independent 27K systems, this reduced median burst time from 16.96 to 4.60 seconds (8/8 exact in both arms). Waiting until the lead answer finished took 4.71 s. Neither waiting policy helped with the two 8K systems. A checkpoint may cost more to capture than the scheduler's current allowance; a visible response is not a cache guarantee. We count every client's wait **from the common release time**, not just its HTTP service time.

#### Changing metadata in a long conversation

On stock 0.7.7 with Unbound and Dari, we replayed four synthetic ten-turn warehouse ledgers (18,395–18,771 prompt tokens). Every turn introduced a changing audit stamp, irrelevant to the requested fact. We matched facts, questions, seeds and reference answers, rotated arm order and isolated namespaces. Each strategy scored **40/40**, without returning another bay's value. Time is summed over all 40 requests including the four cold starts. Reuse and first visible latency cover the other 36.

| Where the stamp went | Total wall | Follow-up token reuse | Median first visible | p95 first visible |
|---|---:|---:|---:|---:|
| Rewrite start of system message | 119.10 s | 0% | 2,844 ms | 2,863 ms |
| Rewrite end of system message | 119.04 s | 0% | 2,837 ms | 2,882 ms |
| Add only to latest question, removing prior stamps | 28.22 s | 90.98% | 87 ms | 2,785 ms |
| Append to each new question and preserve earlier turns | 21.76 s | 97.04% | 71 ms | 82 ms |

Appending without rewriting saved **81.7%** of time on this trace. Moving the volatile field to the *end* of the system message did not help: it still changed that complete message. These were ordinary chat requests, not a shared server-side conversation store. Use the approach only for non-authoritative metadata. Never demote system instructions, mix credentials or keep data you must remove for privacy.

#### Shared system message: confirmation

We used [the staged benchmark](tools/bench_prefill.py) on fresh stock servers. Six different synthetic systems per length, four distinct questions each, two matching dispatch orders per system, rotating which order runs first. The two releases matched on all prompt hashes, sizes and generation seeds. A new namespace isolates each burst. Each arm was **24/24** at every size with no code from another question. “Reused” counts bursts in which all three followers actually reused the shared system, not just a few template tokens.

| Runtime | System | Simultaneous median | Staged median | Staged p95 to first content, including wait | Reused | Change in total time |
|---|---|---:|---:|---:|---:|---:|
| 0.7.5 | 2K | 1.68 s | 1.69 s | 1.75 s | 0/6 | +4.4% |
| 0.7.7 | 2K | 1.60 s | 1.64 s | 1.47 s | 1/6 | −6.1% |
| 0.7.5 | 8K | 5.31 s | 5.34 s | 5.56 s | 2/6 | −20.0% |
| 0.7.7 | 8K | 5.31 s | 3.53 s | 5.24 s | 3/6 | −32.5% |
| 0.7.5 | 27K | 16.80 s | 4.68 s | 16.43 s | 4/6 | −48.5% |
| 0.7.7 | 27K | 16.88 s | 4.63 s | 4.49 s | 6/6 | −72.4% |

At 27K on 0.7.7 the median number of tokens actually processed by prefill dropped from 108,051 to 27,258. Median follower dispatch came after 4.20 s, followed by 196 ms to first content. In a **separate** two-system control with distinct salts per client (`--separate-salts`), neither order reused any tokens. Both got 8/8 correct, in 16.83 versus 16.99 s. The paired comparisons are within each run: changing `--reps` changes the input set even with the same seed.

With eight clients, four new 27K systems and seed 71251, both modes passed 32/32. Simultaneous bursts took a median 33.37 s. Staged bursts took **4.75, 33.09, 33.31 and 4.75 s**. The middle two had only 13 cached tokens per follower, despite the leader answering in about 4.13 s. Their inclusion matters: the staged p95 was 32.95 s. Measure real reuse and tail latency before relying on the four-client result.

#### How much extra work is a checkpoint worth?

Flare 0.7.7 has a [native setting for the predicted cost of splitting prefill](https://github.com/NVIDIA/hyperflare-inference/blob/v0.7.7/docs/gpu-prefix-cache.md#exact-endpoint-capture). We tested the following value in an **isolated** `flare run … --config PATH` file. It raises the *allowance*, not a guaranteed spend or hit rate. The normal default is `0.05`.

```toml
[server]
scheduler_checkpoint_extra_work_fraction = 0.25
```

We matched the same four eight-client 27K groups above. No other launch argument changed. All four conditions answered 32/32 per condition without cross-talk.

| Allowance | Dispatch | Median burst | p95 to first content | Median actual prefill tokens | Full system reused |
|---|---|---:|---:|---:|---:|
| 5% | Together | 33.37 s | 33.29 s | 217,075 | 0/4 |
| 5% | After first content | 18.92 s | 32.95 s | 122,477 | 2/4 |
| 25% | Together | 33.49 s | 33.45 s | 217,075 | 0/4 |
| 25% | After first content | 4.92 s | 4.63 s | 27,711 | 4/4 |

Staging plus the larger allowance cut **total time by 85.4%** versus simultaneous dispatch at the same allowance. Changing the allowance alone did not help. The staged 5% median averages two very different outcomes. With 25%, staged bursts all took 4.74–5.06 s. The sample is small and selected after seeing misses; this setting is not a general serving recommendation.

**Independent repeat:** three new 27K systems, eight clients, seed 517979, with the 25% server run **first**. Both allowances reused the full system in all three staged bursts and got **24/24** correct. At the normal 5%, median wall fell from **33.76 to 4.95 s**. At 25%, it fell from 33.38 to 4.88 s; simultaneous requests scored 23/24 and staged requests 24/24. Across the original and new sets, stock staging reused the full system in 5/7 groups and 25% in 7/7. The independent repeat supports **staging**, not a consistent additional speedup from increasing the allowance.

To repeat the independent test, start a fresh 0.7.7 server per configuration and run `python3 tools/bench_prefill.py --mode staged --prefix-size 27k --clients 8 --reps 3 --seed 517979 --receipt work/holdout.json` with a new receipt path each time.

**Unrelated traffic:** the same 0.7.7 launches on a fresh 128-request media screen each graded 80/80 correctly. Raising the allowance increased total time from 73.27 to 75.05 s (+2.43%). Only three of 16 bursts got faster. The paired geometric mean burst time increased 3.51% (95% interval +1.07% to +5.64%). These results argue against changing the setting for a general-purpose server.

We tested the mechanism on fresh inputs. Each group had four rendered lengths: `B−16`, `B−1`, `B+1`, `B+16`. Only the order changed. We ran six groups at each boundary, balancing all six orders of the three strategies. Token counts came from the server, not the system text alone. Median burst wall time:

| Boundary B | Allowance | Together | B−1 request first | B+1 request first | Useful hits, minus / plus |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 5% | 1.75 s | 1.87 s | 1.85 s | 0/6 · 0/6 |
| 2,048 | 25% | 1.93 s | 2.07 s | 0.93 s | 0/6 · 6/6 |
| 8,192 | 5% | 5.46 s | 5.45 s | 5.41 s | 0/6 · 0/6 |
| 8,192 | 25% | 5.48 s | 1.89 s | 1.90 s | 6/6 · 6/6 |

Useful hits required all followers to reuse at least `B−200` tokens. Reusing 13 template tokens doesn't qualify. The 5% and 25% arms scored 143/144 and 144/144 respectively; the one miss was in a simultaneous burst. At 2K the larger allowance sometimes added cost with **no** gain. Do not pad real prompts to a guessed boundary. Test your actual template, timing and unrelated traffic before opting in.

#### Keeping the current edit close to the question

The [DFlash2 selector](https://inco.ai/blog/dflash2/) can use nearby text to propose several tokens at a time. [DSparse](https://arxiv.org/abs/2612.19852) and [AgSpec](https://arxiv.org/abs/2610.01108) approach distant history with different drafters. We tested a cheaper question: can the application improve locality without changing a token budget or the model?

With the same four generated dictionaries and an equal-length context of 8,816–8,824 tokens per pair, moving the source changed observed draft acceptance substantially. Distances below count tokens **after the block** in the rendered prompt. The block itself and the growing answer also occupy space in a 2,048-token drafter window.

| Distance | Drafts accepted | Median decode tok/s | Median request wall |
|---:|---:|---:|---:|
| 114 | 97.0% | 200.3 | 2.804 s |
| 1,004 | 97.9% | 201.6 | 2.806 s |
| 1,864 | 61.6% | 130.9 | 3.578 s |
| 2,204 | 59.1% | 129.8 | 3.581 s |
| 3,074 | 63.4% | 133.7 | 3.536 s |
| 8,174 | 59.5% | 128.6 | 3.597 s |

All 24 copies matched exactly and all eight separate lookups were correct. The seventh proposal's acceptance was 91.6% at the nearest position versus 26.4% at the farthest, counting accepted tokens at that depth over proposals offered at that depth. The change is consistent with a window effect, not proof of the sole cause. This pilot measures verbatim text, not the correctness of an edit.

We then used [an actual edit](tools/bench_locality.py): change one value in a short Python dictionary and return the entire block, leaving all other characters intact except for an optional final line ending. Twelve matched seeds per comparison, alternating order, Unbound + Dari on 0.7.7. The cold pair moves the **same** text within 8,829–8,834 tokens. The warm pair preserves the earlier turn and appends a current excerpt in one arm, using roughly 295 extra tokens. All 24 history setups returned the requested acknowledgment. Every arm generated 3,451 tokens across its 12 replies.

| Placement | Correct | Median first visible | Median edit wall | Median decode tok/s | Drafts accepted | Total edit time |
|---|---:|---:|---:|---:|---:|---:|
| Cold, source first | 11/12 | 1.369 s | 3.608 s | 130.1 | 61.2% | 42.97 s |
| Cold, source last | 12/12 | 1.368 s | 2.811 s | 200.1 | 97.3% | 33.86 s |
| Prior turn, no excerpt | 12/12 | 103 ms | 2.338 s | 129.6 | 60.3% | 28.13 s |
| Prior turn, repeat excerpt | 12/12 | 133 ms | 1.667 s | 191.0 | 92.7% | 20.11 s |

Overall edit time fell **21.2% cold** (paired 95% bootstrap interval 19.5–22.9% saved) and **28.5% on the follow-up** (25.8–30.9%). Including the 16.95 s of history setup per arm still saved 17.8% overall. Both follow-up arms reused 8,784–8,789 tokens per request. The excerpt made the first visible token slightly **later**, but the complete edit arrived sooner. This is useful for copying and localized edits, not evidence for repeating a whole file or duplicating stale code.

**Control without a drafter.** The normal eight-lane core rejected `--mtp-draft-tokens 0` at startup: it contains no ordinary decode graphs. No samples were recorded from that attempt. We exported a separate one-lane Unbound MXFP8 + Dari control with [`--include-no-mtp`](https://github.com/NVIDIA/hyperflare-inference/blob/v0.7.7/docs/cli-design.md) and verified its 43 signed graphs. The two 0.7.7 launches used that **same core** and differed only by the zero-draft flag. They replayed the first six cold pairs with matching hashes, seeds and token counts (1,725 generated tokens per arm).

| Decode | Far → near median tok/s | Far → near draft acceptance | Far → near exact / 6 | Change in total edit time |
|---|---:|---:|---:|---:|
| Seven proposals | 131.7 → 196.6 | 61.2% → 95.7% | 6 → 6 | −20.0% |
| Ordinary | 41.2 → 41.2 | Not reported | 5 → 6 | +0.2% |

With ordinary decoding, total time went from 49.95 to 50.04 s (paired change −0.18% to +0.51%). With proposals it went from 21.32 to 17.05 s (−21.65% to −18.24%). The near/far speed difference essentially disappeared without speculation. This supports a drafting benefit for these edits, not a guarantee for arbitrary prompts.

We keep instructions and tool definitions intact. [Shared-prompt eviction research](https://arxiv.org/abs/2612.00909) found that dropping them could hurt tool recall on other models. An ordinary prefix-cache miss with the full prompt supplied just means recomputing it. Neither [intent-based eviction](https://arxiv.org/abs/2611.09715) nor [distributed prefill/decode reallocation](https://arxiv.org/abs/2611.12304) was part of our single-device comparison.

#### Is there enough repetition in agent work?

We tokenized the recorded assistant text and tool names/arguments from the eight public AA traces with the Unbound tokenizer. The last request in each trace contains no recorded answer, leaving **160** replies. Each search used only that reply's earlier messages, never another task, a later turn, rendered role delimiters or the hidden test answers. Six-token spans could overlap, but each covered token counted once. The simpler causal predictor looked at the previous four output tokens and took the continuation of the most recent match in those earlier messages. No match counted as a miss; no lookup crossed a message boundary.

| Recorded replies | Tokens | Inside a six-token copy | Copy found only beyond 2,048 tokens | Next token matched by lookup | Next seven all matched |
|---|---:|---:|---:|---:|---:|
| Coding, 105 turns | 11,847 | 50.1% | 9.1% | 33.8% | 13.9% |
| General, 55 turns | 14,383 | 16.6% | 7.8% | 11.5% | 5.7% |

The percentages use **all recorded reply tokens** as denominator, including positions where the predictor could not propose. This supports testing locality specifically for coding, not replacing the current draft model with a lookup table. It is an offline diagnostic inspired by [SuffixDecoding](https://arxiv.org/abs/2411.04975), not an acceptance rate or a server speedup.

#### Smaller proposal head

We also measured a fixed candidate subset, **not** a quantization of the target. The prototype scores IDs 0–98,303 and 246,272–248,319, masks the final 243 padding rows and maps the top 16 back to original IDs before selection. It leaves the target vocabulary intact. We checked ties, padding, tail IDs, the remap and the unchanged BF16 source weights. NVFP4 storage for this projection fell from 286,064,644 to 115,605,508 bytes. Each median below covers 42 alternating, cold-L2 CUDA graph replays on the same random BF16 hidden states and actual Unbound projection weights, including the shortlist and remap.

| Proposal rows | Full head, ms | Smaller head, ms | Median paired saving, ms |
|---:|---:|---:|---:|
| 7 | 1.213 | 0.537 | 0.675 |
| 28 | 1.368 | 0.586 | 0.781 |
| 56 | 1.523 | 0.654 | 0.871 |

The fixed subset covered every recorded coding payload token and 99.41% of general ones, but only 88 of 96 first choices on the separate numerical panel. The savings are less than a millisecond per invocation. Lost proposals can easily cost more than that. [NanoSpec](https://arxiv.org/abs/2605.26444) instead selects a context-dependent subset at each generation step without training.

#### Chart titles at a known location

We compared whole-chart detail with a targeted crop, motivated by [zoom decomposition](https://arxiv.org/abs/2611.26904) and the [cost of pruning visual tokens in hybrid models](https://arxiv.org/abs/2612.08134). The first 24 [NVIDIA Synthetic Charts V1](https://huggingface.co/datasets/nvidia/Synthetic-Charts-V1/tree/9f1db4f54d230fbc19ca3da178692bad15a3dcf9) title examples were used to choose a policy. The next 131 had disjoint source hashes. We rotated all three treatments, keeping each source, question and sampling seed identical, with zero cached prompt tokens, on Unbound + Dari / 0.7.7. The score compares the complete title after Unicode NFKC, case and whitespace normalization and trimming surrounding punctuation.

| View | Titles / 131 | Median visual tokens | First visible, median | Total incl. preparation | Seconds per correct title |
|---|---:|---:|---:|---:|---:|
| Full, auto | 82 | 700 | 387 ms | 69.57 s | 0.848 |
| Full, low | 77 | 252 | 246 ms | 50.88 s | 0.661 |
| Top quarter, low | 94 | 175 | 236 ms | 47.72 s | 0.508 |

For the crop, the isolated worker applied EXIF orientation, kept the top `ceil(height/4)` rows at full width, then used the normal low-detail resize and 256-token limit. Total time fell **31.4%** (paired 95% interval 29.4–33.5% saved). Compared with full auto it recovered 20 titles but **lost eight** (net gain 12, paired interval +2 to +23). Just reducing whole-image resolution lost five by count. The location was supplied, not predicted. The earlier single-lane, original-precision auto result of 86/131 is context, not a matched runtime control. Do not use this crop for questions about values, axes or charts with titles elsewhere.

**Second seed:** we reran the same 131 images with the two candidate views, reversing the initial order. Source and processed-image digests were identical to the first trial. Full auto scored 78/131 in 69.28 s; the top quarter scored 93/131 in 45.29 s. Pooling both seeds, the crop saved 33.0% of total time (95% interval 31.4–34.6%) and improved accuracy by 10.3 percentage points (+4.2 to +16.8). We resampled images, keeping both seeds together. Eleven images improved on both seeds; two regressed on both.

#### One document with several questions

Using the same model, we generated eight fresh sets of four labels and eight sets of eight. Every label contained two different codes. We asked for the primary codes in shuffled order, using either independent questions with all labels, independent questions with just the referenced label, or one ordered question with all labels. The single-question option had the same aggregate output budget. All images were prepared outside the timing window. No approach reused any prompt tokens on this workload.

| Strategy | Four labels, median wall | Exact / 32 | Eight labels, median wall | Exact / 64 | All labels correct / 16 sets |
|---|---:|---:|---:|---:|---:|
| All pages per request | 3.38 s | 32 | 12.30 s | 61 | 14 |
| Referenced page only | 1.29 s | 31 | 2.60 s | 59 | 11 |
| One ordered question | 1.04 s | 31 | 2.10 s | 57 | 12 |

Across all sets, selecting pages reduced total time from 125.44 to 31.30 s but dropped from 93 to 90 correct answers out of 96. Combining questions took 24.93 s but dropped to 88/96. In the eight-label sets, four specific codes were wrong under **both** shortcuts. Neither method preserved the original grade. This is a same-document, same-operator experiment, not a reason to combine unrelated clients' data.

#### Duplicate media conversion

The optional in-process gateway cache can miss simultaneously for several callers. A prototype shared a pending conversion only for the same authorization scope, bytes, type and options. Across 12 paired four-way bursts per condition, **432/432** per-request media digests matched. Separate authorization scopes, different options, a one-byte cache, distinct media and hot-cache hits were controls. On cold duplicates of the same image, OCR image, PDF or clip, aggregate conversion subprocess CPU time fell 75.7% and aggregate burst wall time fell 10.5%. The distinct-image and separate-scope timings were inconclusive. This is **preparation only**, not inference, and is not enabled by the launcher.

On a less artificial mix, we replayed the actual 360 attachment occurrences from the 504-request panel, in the same order with four converter workers. They contained 66 distinct sources. Each policy started with an empty cache, retained it across the sequence and ran three times, rotating policy order. All **3,240** results matched the uncached conversion digests.

| Conversion policy | Median sum of burst times | Median subprocess CPU time |
|---|---:|---:|
| Cache off | 11.06 s | 36.72 s |
| Existing `--cache-mib 64` | 2.86 s | 7.37 s |
| Same cache + shared in-flight work | 2.85 s | 6.63 s |

The existing cache saved **74.4%** of conversion wall time across all three runs. Sharing in-flight work saved another 9.3% of subprocess CPU time but just 0.75% of wall time. We didn't add this coordination to the gateway. These tests exclude HTTP and inference; they cannot be added directly to the mixed-panel speedups. Only opt into caching where retaining converted media in RAM is acceptable.

### Reproducing the panels

Use the [dedicated loopback commands](README.md#verification-and-compatibility) and [mixed workload commands](README.md#check-a-running-deployment). `bench_mixed.py --panel full` uses seed 9308, alternating work, long mixed prompts, text, stills, scans, clips and rotating media, with six repetitions per client count. `--panel screen` uses the same seed and four repetitions of four workload types at eight clients. We checked both schedules against the private test harness on all 504 and 128 request identities, respectively. Same case IDs, source hashes and generation seeds; no stored client conversations. `--panel context` uses the exact three cold prompt hashes from the long run. The context seed is 72295. Use separate fresh servers; run `--context 1048576` for the large lookup panel.

The activation check used a clean local clone of the release with the candidate files overlaid. Automatic setup installed both verified ARM64 binaries side by side and built `exporter-packed` and `exporter-next-accurate-hc` from the pinned sources. All 91 package names and versions matched. With an existing authorized publisher and signed two-slot core, the managed 0.7.5 launch, service reuse, offline 0.7.7 restart, model discovery, streamed and buffered replies and 64-token image-floor probe succeeded. An invalid explicit alpha was rejected without stopping the active process. No first-use publisher consent was automated. Device checks passed: 106 stock tests (including KV-tail, GDN recovery and grammar), 94 recovery/grammar tests with corrected kernels, and four [upstream 4K/8K HC reference cases](https://github.com/local-inference-lab/hyperflare-recipes/blob/12bc3ae234af855eca6aba58ba7d6a4379c72c00/tests/recipes/test_qwen38_hc_factored_mxfp8_cuda.py) with and without the fused MLP.

### DFlash2-v2 and v3 on Unbound

The two new [draft pins](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/hyperflare-qwen4-next.patch) are [v2](https://huggingface.co/omkardamame/Qwen4-35B-A3B-DFlash2-v2/tree/902d3d6dde868ccff08da134b47889a023ed1ce6) and [v3](https://huggingface.co/omkardamame/Qwen4-35B-A3B-DFlash2-v3/tree/4c7e1c7a86dfa934d8f7b74081807740d4adf964), both listed as Apache-2.0. We verified all three configs and weights, including finite BF16 values, the same 81 tensor names and shapes, and 395,158,784 parameters each. These are **eight-lane, two-vision-slot, packed, stock 0.7.5** measurements, not the earlier single-lane screen or the publishers' Basalt numbers. Each core had 106 verified graphs.

| Drafter | 168-turn AA wall | AA median first token | Tool accepted | Tool time | Tool tok/s | Exact replay edits / 32 | All 64 turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dari | 353.96 s | 196 ms | 88.95% | 623 ms | 187.2 | 5 | 34.28 s |
| v2 | 339.64 s | 197 ms | 91.16% | 610 ms | 196.7 | 13 | 33.15 s |
| v3 | 344.48 s | 237 ms | 94.66% | 566 ms | 201.9 | 9 | 32.76 s |

All selected the right tools **32/32** after the AA run, using seeds 61937 and 71863. The [existing edit test](#agent-drafters-and-terms) checks exact expression structure plus example outputs, not functional equivalence. On paired tool turns, v3's geometric mean wall time was 6.55% lower than Dari's (95% bootstrap −10.61% to −2.85%). Its AA time was within 1.2 seconds of Dari’s 345.60 s repeat; v2's lower AA wall time did not establish a consistent win across tasks.

A second start for each core ran **holdout → local quality → short media panel**, in that order. The media screen uses 16 bursts of eight simultaneous requests (four repetitions of text, stills, rotating media and alternating traffic). Its 80 gradeable questions are a subset of a different burst schedule; do not compare the scores as fractions of 360.

| Drafter | Code 8 tok/s | Prose 8 tok/s | Distinct mixed text 8 tok/s | Local / 22 | Media / 80 | 128-request wall |
|---|---:|---:|---:|---:|---:|---:|
| Dari | 420.41 | 312.99 | 221.89 | 14 | 80 | 70.33 s |
| v2 | 426.51 | 312.25 | 226.74 | 13 | 78 | 69.59 s |
| v3 | 420.82 | 312.48 | 234.56 | 16 | 80 | 70.04 s |

V2 missed a still-image label and a raster PDF code. V3's matched mixed-text rate improved 4.14% (95% interval +0.41% to +7.17%) but the earlier post-AA control had already reached 231.92 tok/s. This is evidence for **trying v3 on tool-heavy traffic**, not a reason to force a new drafter download on existing installations.

#### Do 0.7.7 and v3 work better together?

No clear gain. We crossed both runtimes with both drafters using the same AA revision, task lengths, namespace and sampling policy. **First visible** excludes turns without any visible answer text; counts are shown because some turns contain only reasoning, structured fragments or control tokens. The tool panel followed the replay and all four configurations chose 32/32 tools correctly.

| Runtime / draft | AA wall, s | First visible p50 / p95, s | Visible / 168 | Tool median | Draft acceptance on tools |
|---|---:|---:|---:|---:|---:|
| 0.7.5 Dari | 353.96 | 0.287 / 1.272 | 150 | 623 ms | 88.95% |
| 0.7.7 Dari | 336.53 | 0.236 / 1.161 | 152 | 619 ms | 89.63% |
| 0.7.5 v3 | 344.48 | 0.351 / 1.139 | 151 | 566 ms | 94.66% |
| 0.7.7 v3 | 343.87 | 0.264 / 1.178 | 152 | 655 ms | 88.77% |

On v3 the new runtime improved median time to first visible output but reduced total replay wall by just **0.18%** (95% interval −4.09% to +4.36%). Against Dari on 0.7.7, v3 was 2.18% slower in the first run (−4.43% to +9.39%, resampling all eight tasks with replacement, 4,000 draws, seed 6638). The paired tool-turn wall difference on 0.7.7 was +4.61% (−0.40% to +10.80%). Do not multiply the separate wins from the earlier comparisons.

High-effort **functional** repairs were an exception. The combination got 36/36 with 7,428 reasoning tokens in 83.14 s, or **2.31 s per success**. That was 17.0% less time per success than 0.7.5 Dari (95% interval −25.0% to −9.9%), and 8.8% less than 0.7.5 v3 (−18.8% to +0.7%). It did not transfer reliably: thinking off gave 26/36 versus 30/36 with stock, and the public bank lost one instruction-following answer at each effort (32/36 off, 33/36 high). On the high-effort public bank the median first visible answer came after 1.034 s rather than 1.220 s, but the cost per correct answer was nearly unchanged (12.88 vs 12.96 s).

Most of that high-effort improvement was also present **without changing the draft**. On 0.7.7, Dari got 31/36 off and 35/36 high. High effort used 6,982 reasoning tokens and 83.39 s, with a median 1.673 s to visible text. Cost per success fell from 2.78 to **2.38 s** relative to 0.7.5 Dari (−14.3%, 95% interval −26.0% to −1.8%). Changing Dari to v3 on 0.7.7 lowered that cost by a further 3.1%, but the interval spanned −14.3% to +6.9%.

On the [12 harder functions](#can-cheap-attempts-decide-when-to-think) at 0.7.7, both drafts managed only 28/48 without thinking. At high effort, v3 solved 41/48 in 165.74 s, versus 40/48 in 169.52 s with Dari. V3 gained two and lost one, spent 15,233 instead of 14,599 reasoning tokens and reduced cost per success by 4.6% (−18.9% to +14.9%). These measurements don't establish a reliable extra gain from replacing the draft.

### Checkpoint controls

The [Chiseled NVFP4](https://huggingface.co/WarCollarIndustries/Qwen4-35B-A3B-Chiseled-NVFP4/tree/ade21818ea2487f9bd35a4e44319e41ca0474487) and [Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/tree/1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f) snapshots contain 4 and 34 weight files respectively. We verified their source pins, normalized both embedding precisions independently, and ran the installed recipe's index and geometry checks. Chiseled's ten `indexed_attention` blocks occupy the same positions as the recipe's `full_attention` blocks. Its expert payloads stay NVFP4. Swift's fused BF16 experts are **converted at export to W4A16 NVFP4**, not assigned guessed A4 calibration scales.

- The two independent BF16 tables matched their sources and each other across **40,960,917,504 payload bytes** (SHA-256 `e777baa9cd999d82c13ff4abefdf3ba2fe50be385ede6b959313bf99526536bd`).
- Both FP8 conversions produced identical files for all 128 planes. The 20,480,458,752 FP8 payload bytes also matched Unbound in logical row order (SHA-256 `6f37d85ef9fa8ca0adbb03b0920c3ffa53a1d039cfb56b1924b280285803d337`, global scale `0.005126953125`). This controls one difference between checkpoints; the expert weights and inference precisions can still differ.

### Chiseled versus Unbound

These are local measurements against **Unbound**, not WarCollar's comparison against NVIDIA stock weights. Both targets used the same 0.7.5 runtime, MXFP8 dense conversion, calibrated NVFP4 routed experts, Dari, two vision slots and eight lanes. “BF16” and “FP8” describe **the embedding table only**. The BF16 table is the checkpoint's lossless layout; the FP8 table is our conversion. Both Chiseled variants exported 106 signed graphs. Their embedding payloads occupied 38.1 and 19.1 GiB respectively.

The [public-subset command](README.md#verification-and-compatibility) uses one matched seed per question (root seed 61937), 8 GSM8K, 8 MATH-500 and 20 IFEval prompts. All 36 cases were run with thinking off and again at high effort with a 3,072-token reasoning limit and a 4,096-token total limit. Natural stop, unique cache namespace per attempt, same input token counts, no empty, truncated or failed requests. These are **small pinned subsets**, not the publishers' full benchmarks. Time per success includes the cost of wrong answers. First visible text excludes thinking, role headers and control tokens.

| Target / table | Effort | Math / 16 | IFEval / 20 | Total / 36 | All output tokens | Reasoning tokens | Median visible, s | Wall, s | s/correct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unbound FP8 | Off | 15 | 18 | 33 | 20,359 | 0 | 0.079 | 268.62 | 8.14 |
| Chiseled BF16 | Off | 16 | 16 | 32 | 14,583 | 0 | 0.083 | 186.00 | 5.81 |
| Chiseled FP8 | Off | 16 | 17 | 33 | 15,631 | 0 | 0.085 | 205.71 | 6.23 |
| Unbound FP8 | High | 16 | 18 | 34 | 33,729 | 12,035 | 1.220 | 440.49 | 12.96 |
| Chiseled BF16 | High | 16 | 18 | 34 | 29,346 | 11,354 | 1.264 | 367.68 | 10.81 |
| Chiseled FP8 | High | 16 | 18 | 34 | 27,869 | 10,880 | 1.155 | 362.25 | 10.65 |

At high effort both Chiseled runs passed the **same 34** questions. The reductions in wall time were 16.53% (BF16) and 17.76% (FP8). The savings came almost entirely from **shorter instruction-following replies**: those 20 requests took 385.40 s on Unbound, 312.56 s with native Chiseled and 304.01 s with FP8. Math time was 55.08, 55.13 and 58.24 s. At most two requests per high arm reached the reasoning cap. With thinking off, FP8 Chiseled traded one lost instruction for one gained math answer.

The grading direction changed for code and tools:

| Target / table | Repairs off / 36 | Off s/correct | Repairs high / 36 | High s/correct | High reasoning tokens | Tools / 32 | Median tool ms | Media screen / 80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unbound FP8 | 30 | 0.419 | 34 | 2.781 | 7,666 | 32 | 623 | 80 |
| Chiseled BF16 | 27 | 0.572 | 36 | 3.330 | 10,153 | 30 | 592 | 78 |
| Chiseled FP8 | 28 | 0.453 | 36 | 3.448 | 11,032 | 30 | 655 | 74 |

Both Chiseled variants completed all high-effort repairs correctly, but spent 19.7% and 24.0% more time per success than Unbound. A paired bootstrap of 4,000 draws (seed 9308; resample whole case IDs within each family, keeping repetitions together) put FP8 Chiseled's high-effort change in cost per success at **−28.8% to −4.0%** for public questions but **+0.9% to +57.5%** for repairs. These intervals describe the sampled cases, not other repositories. Chiseled made valid but incorrect tool selections. Its FP8 media misses were two positions, three OCR labels and a PDF table. The three 128-request screens took 70.33, 70.23 and 70.77 s respectively. Independent exports, tuning and non-deterministic reductions can also affect grades.

#### Does v3 close the gap on Chiseled?

The FP8 Chiseled exports each had 106 verified graphs. Their recorded preparation arguments differed only in drafter. Swapping Dari for v3 raised eight-client repeated code from 384.8 to 427.9 tok/s. Median tool time fell from 655 to 572 ms, with 31/32 correct instead of 30/32. The geometric mean tool-turn difference was −6.75% (95% interval −17.56% to +3.35%). The media screen scored 79/80 rather than 74/80, but took 71.55 instead of 70.77 s.

It didn't solve the task-quality problem. On the public questions, v3 dropped one net answer at each effort (32/36 off, 33/36 high). One off response used all 4,096 tokens; both drafters failed that case. At high effort wall time was essentially unchanged (361.90 vs 362.25 s), but v3 spent **18.8% more reasoning tokens** and time to first visible text rose from 1.155 to 1.914 s. It got 26/36 functional repairs off and 36/36 high. The high-effort cost was still 3.41 s/correct, 22.5% above Unbound + Dari. The faster repeated code does not imply faster repairs.

### Swift versus Unbound

The [Swift model card](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) compares against base Qwen4 and emphasizes `xhigh`. Here we used the same **off and high** settings, questions, request seeds, sampling and limits as in the Chiseled comparison, with Unbound as the control. Both Swift exports had 106 verified graphs. All 34 MoE tuning entries in each export used W4A16. Neither is an unmodified BF16 run.

| Target / table | Effort | Math / 16 | IFEval / 20 | Total / 36 | Output tokens | Reasoning tokens | Median visible, s | Wall, s | s/correct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Swift BF16 | Off | 15 | 17 | 32 | 15,296 | 0 | 0.082 | 214.01 | 6.69 |
| Swift FP8 | Off | 16 | 14 | 30 | 14,745 | 0 | 0.085 | 205.75 | 6.86 |
| Swift BF16 | High | 16 | 18 | 34 | 35,914 | 14,761 | 1.452 | 485.15 | 14.27 |
| Swift FP8 | High | 16 | 17 | 33 | 30,998 | 13,143 | 1.942 | 423.20 | 12.82 |

With thinking off, shorter outputs saved time but lost one or three correct answers. At high effort Swift BF16 took **10.1% longer** at the same grade as Unbound. Swift FP8's time per success was 1.0% lower, with a paired 95% interval of −15.8% to +14.2%. It lost one answer and spent **9.2% more reasoning tokens**. These data do not show a reliable reasoning-efficiency win on our workload.

A different picture emerged on repeated code generation. Eight clients reached 456.3 and 468.8 tok/s with Swift BF16 and FP8, versus 428.0 on the fresh Unbound control. Corresponding prose rates were 327.4, 319.2 and 319.7 tok/s. Uncached 25K prefill fell to 6,125 and 6,098 versus 7,023 tok/s. The short media screens scored 79/80 in 73.44 s and 80/80 in 72.25 s, respectively.

Swift completed **30/32** required tool calls exactly with BF16 embeddings and **31/32** with FP8, versus 32/32 for Unbound. In all three misses, the runtime reported that the model had not finished a required tool call. Neither profile received a replacement sample. After the first interrupted BF16 run, we resumed at the next unsent request and checked all 64 request hashes against the control. The restart changes cache conditions, so we do not report a continuous 64-turn time for that run. Both Swift profiles matched 6/32 replay edits exactly.

On the separate functional repairs, both Swift variants scored **30/36 off** and **36/36 high**. At high effort the BF16-table variant used 9,146 reasoning tokens and 2.978 s/correct, and FP8 used 9,928 and 3.156 s/correct. That is 7.1% and 13.5% more time per solved repair than Unbound + Dari. The result is sensitive to the task, the effort and the cost of an incorrect answer. For example, counting only correct high-effort repairs delivered in three seconds, Dari managed 22/36, v2 27/36, v3 26/36, Chiseled BF16 and FP8 21/36 and 22/36, and Swift 24/36 and 23/36. The three-second cutoff is illustrative, not an SLA.

### Full media and long-context confirmation

We repeated the 504-request panel rather than promoting a checkpoint from repeated code or the shorter screen. **All** includes four- and eight-client bursts. The **eight-client** columns cover 336 of those requests (42 bursts); 240 have exact grades. Each row matched every source hash, lane, seed, prompt length and image-token count. All targets here have FP8 embedding tables. Unless specified, the runtime is 0.7.5, draft is Dari and kernels are stock.

| Configuration | All seconds | All / 360 | Eight-client seconds | Eight / 240 | Text tok/s | Mixed tok/s | Media req/s | Mixed p95 first, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fresh Unbound | 332.91 | 358 | 203.09 | 238 | 235.72 | 138.54 | 2.845 | 2.862 |
| Unbound repeat | 333.08 | 358 | 205.27 | 239 | 225.92 | 141.76 | 2.836 | 2.680 |
| Unbound, 0.7.7 | 325.07 | 359 | 199.32 | 239 | 242.98 | 143.01 | 2.894 | 2.660 |
| Unbound, v3 | 337.67 | 359 | 206.19 | 240 | 233.70 | 134.20 | 2.880 | 2.925 |
| Unbound, v3, 0.7.7 | 331.53 | 359 | 203.89 | 240 | 235.19 | 143.21 | 2.809 | 2.622 |
| Unbound, `accurate-hc` | 351.24 | 358 | 214.58 | 239 | 239.28 | 135.79 | 2.657 | 3.106 |
| Chiseled | 330.20 | 354 | 203.08 | 236 | 237.01 | 151.37 | 2.718 | 2.951 |
| Swift | 340.01 | 354 | 209.67 | 238 | 240.03 | 143.34 | 2.675 | 2.909 |

Chiseled had the highest median alternating rate but virtually identical eight-client wall time to fresh Unbound. Its six misses included three bar charts. Swift missed four PDF tables and two image labels. Even two runs of the same signed stock core exchanged two correct for two incorrect answers. A one-answer difference here does not demonstrate a quality advantage. The combination of corrected attention and cooperative hyperconnections took **5.5% more total time** than fresh stock without a higher grade.

The new runtime's gain with Dari did not depend on generating fewer tokens. The 42 eight-client bursts produced **19,593 → 19,596** tokens. Restricting the comparison to the 34 bursts with identical per-lane output counts still gave a −1.81% geometric mean wall change (paired 95% interval −2.95% to −0.54%). In the 24 eight-client bursts made entirely of media, the new runtime completed 191/192 correctly in 68.01 s versus 190/192 in 69.02 s on fresh stock and 191/192 in 68.96 s on the stock repeat. V3 got 192/192 in 69.37 s (0.7.5) and 70.11 s (0.7.7). These are subsets, not additional independent runs.

#### Retrieval at the actual prompt lengths

Each fresh 1,048,576-token server saw three prompts containing three text codes, a PDF code near the start and a shape color near the end. Every prompt was immediately repeated. All rows recovered **30/30 facts** and gave six exactly correct answers. Cold requests reused at most 13 tokens; repeats reused the entire measured prompt. The table reports **time to first streamed token**, not time to finish the reply.

| Configuration | 128,392 cold | 256,244 cold | 979,868 cold | 979,868 replay |
|---|---:|---:|---:|---:|
| Fresh Unbound | 18.85 s | 41.15 s | 239.54 s | 272 ms |
| Unbound, 0.7.7 | 19.61 s | 41.47 s | 239.03 s | 69 ms |
| Unbound, v3 | 19.15 s | 41.00 s | 238.71 s | 268 ms |
| Unbound, v3, 0.7.7 | 20.06 s | 41.67 s | 239.16 s | 49 ms |
| Unbound, `accurate-hc` | 20.78 s | 45.13 s | 259.01 s | 258 ms |
| Chiseled | 19.30 s | 41.22 s | 238.72 s | 253 ms |
| Swift | 21.66 s | 45.93 s | 258.02 s | 280 ms |

On the **same signed Dari core**, 0.7.7 reduced first-token latency on all three replays. Complete reply time improved only at 979,868 tokens (803 → 490 ms); at 128,392 and 256,244 it rose from 390 to 433 ms and 407 to 446 ms. On the v3 core the 49 ms first token still meant **559 ms to complete**, versus 765 ms on 0.7.5.

The historical single-lane MXFP8 Dari run used the same request hashes at 128,392 (19.46 s) and 979,868 (236.76 s cold, 1.20 s replay). The earlier middle prompt had **250,248** tokens, not 256,244, so it isn't a matched comparison. The historical original-precision 979,868-token result was 247.90 s. These are single retrieval probes, not long-form reasoning scores or evidence of a one-million-token speedup across applications.

### ThinkingCap experiment

[The model card](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B/blob/debbacbf319359d7ba2ec924da7dce4d4ffe44cf/README.md) reports a 29% macro-average reduction in output tokens versus the original Qwen model on other benchmarks, at `xhigh` on vLLM with H200/B300 hardware and MTP. Our comparison is against **Unbound** on one GB10. We verified the 33 BF16 shards and made a local W4A16 expert / FP8 table conversion using the Swift path. This was **not** the publisher's compressed-tensors NVFP4 checkpoint. The 106-graph core used the same export options, Dari drafter, two image slots and 0.7.5 runtime as the other FP8-table targets. This is a research build, not a new launcher target.

| Task | Effort | Correct / 36 | Output tokens | Reasoning tokens | First visible, median | Seconds per success | Change vs Unbound |
|---|---|---:|---:|---:|---:|---:|---:|
| Public | Off | 33 | 17,102 | 0 | 0.085 s | 7.215 | −11.4% |
| Public | High | 31 | 37,010 | 13,968 | 1.456 s | 16.119 | +24.4% |
| Functional repairs | Off | 31 | 870 | 0 | 0.098 s | 0.410 | −2.2% |
| Functional repairs | High | 36 | 10,483 | 9,559 | 2.505 s | 3.117 | +12.1% |

At high effort ThinkingCap gained one public answer and lost four. It generated 9.7% more tokens overall and 16.1% more reasoning tokens. One instruction-following answer reached 4,096 tokens. Removing that pair from both targets still leaves 432.07 s for 31 successes versus 385.31 s for 33. The full-sample cost-per-success change was +7.1% to +49.3% in the paired 95% interval. It solved all high-effort repairs, but spent more time to do so.

ThinkingCap passed 32/32 tool selections and 80/80 on the 128-request media screen (71.10 s). The 22-case local score was 11, versus 14 in the repeated stock test. Eight-client repeated code and prose reached 458.5 and 309.1 tok/s. At 25K, prefill was 6,069 input tok/s. Faster repeated code again did not translate to fewer reasoning tokens or a cheaper high-effort solution.

#### Extra-high reasoning on new math questions

We repeated the model card's `xhigh` effort, temperature 1.0, top-p 0.95, top-k 20 and min-p 0 on all four FP8-table targets. The local test used six level-4 and six level-5 integer-answer MATH-500 questions outside the earlier public subset. We used seed 148923, with 6,144 reasoning tokens and 8,192 total available per request. No response was truncated or hit the reasoning cap. This is a small one-seed sensitivity check, **not** the publisher's evaluation.

| Target | Correct / 12 | Output tokens | Reasoning tokens | First visible, median | Total wall | s/correct |
|---|---:|---:|---:|---:|---:|---:|
| Unbound | 12 | 7,212 | 3,873 | 1.376 s | 58.53 s | 4.877 |
| Swift | 12 | 7,395 | 4,044 | 1.402 s | 60.28 s | 5.023 |
| Chiseled | 11 | 5,990 | 2,864 | 0.918 s | 47.21 s | 4.291 |
| ThinkingCap | 12 | 8,532 | 4,414 | 1.285 s | 68.42 s | 5.702 |

The intermediate-algebra question that Chiseled missed took 26.76 s on Unbound alone. On the 11 questions all four solved, Chiseled took 30.81 s and Unbound 31.77 s. Neither Swift nor ThinkingCap improved overall time at the same score as Unbound. The direction of the result is specific to these prompts, checkpoint conversions and decoding policy.

### Candidate screening beyond the baseline

- [ThinkingCap NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4) uses `compressed-tensors` W4A16 and per-shard FP8 embedding scales, not the ModelOpt tensors consumed by this launcher. The [BF16 version](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B/tree/debbacbf319359d7ba2ec924da7dce4d4ffe44cf) instead has the same 1,466 tensor names, configuration, tokenizer and chat template as Swift. Matching geometry does not imply matching weights.
- [Lean NVFP4](https://huggingface.co/sojufx/Qwen4-35B-A3B-Lean-NVFP4/tree/7f0279e5abc9ad331d02258f3122598e7d78458d) has 251 additional tensor names, including inverse scales for the head and dense layers. The [SGLang benchmark](https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe) uses warm, temperature-zero decoding, not our sampled end-to-end timings. We did not treat either format as a drop-in target or substitute an upstream rate.
- We verified the pinned configurations and every weight byte of the new [scoltzero v2](https://huggingface.co/scoltzero/Qwen4-35B-A3B-DFlash2-v2/tree/da38f189c036ad910aaf7c72aa839a61e1f79abd), [tokspur](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2/tree/69f72e3b8c53f33814eb983f0ac8224a588702b7) and [Avran](https://huggingface.co/avran-ai/Qwen4-35B-A3B-abliterated-DFlash2/tree/b0f0fefc71c1d2f4c6fc4d4d9a6419765e70a4c2) drafts. All have 81 tensors with the same names, dimensions and finite BF16 format as Dari. Their training targets differ. A compatible artifact alone is not evidence of better acceptance.
- [Arbora](https://arxiv.org/abs/2611.38735) and [Zero Entropy Speculation](https://arxiv.org/abs/2612.25280) rely on tree verification. They cannot be activated by increasing the proposal count on these linear-path graphs. [Recent selected-attention results](https://github.com/local-inference-lab/hyperflare-recipes/pull/551) measured a different attention component with one KV head. [Hyperflare's tiered transfer changes](https://github.com/NVIDIA/hyperflare-inference/pull/1117) concern host-backed extensions; our normal server keeps that tier disabled.
- The [newer tokspur revision](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2/tree/c9118e7472c2244978cc94454fe1b7e1288ed63f) changed the README, not the BF16 tensor or configuration. Its 98K-head measurements use Metal and Q4_K. [Lumnus W4A8](https://huggingface.co/Lumnus/Qwen4-35B-A3B-W4A8-AutoRound/tree/cc38bf640a15190fb1cb2735becbf886d73d7ac3) uses an INT8 row-scaled table and compressed-tensors, not the current loader. The [host memory accounting fix](https://github.com/NVIDIA/hyperflare-inference/pull/1207) targets host KV extensions on discrete GPUs; it isn't a general decode optimization for this integrated device.

## GB10 optimization trials

The comparison point is the [December 16 Hyperflare 0.7.5 release run](README.md#benchmarks-hyperflare-vs-tensorfold), not the December 15 experiments below. Same single GB10 (SM121, driver 580.196.07, CUDA 13.0.88), [Unbound 1.4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/2925ce097da1f7840a408eb57cc64f5460ef07f2), vision enabled, RAM embedding table, host/disk prefix tiers off, full weight verification, one rank. The CPU and GPU share memory. No clock locking. Core signatures, publisher, checkpoint revision, context limit, graph widths, lanes and export flags were checked. Each run used a dedicated loopback server with `--no-scheduler-cost-cache`. Rates are local measurements, not extrapolations from other engines. The original signed cores and serving defaults were kept.

### Which settings to use

We verified 27 new signed cores (23 single-lane, four batch) in addition to the previous installation. The [two-slot scheduled Dari + packed profile](#two-vision-slots-matched-to-the-previous-mixed-release-run) became the default on stock Flare 0.7.5 at the time. It remains available as the uncached control. The clearest wins depend on **what the caller is waiting for**:

- [Tool calls](#combined-single-lane-results): use Dari Agent. It also works [without converting the target](#is-target-conversion-necessary-to-speed-up-tool-calls). The gain was much greater for structured function arguments than for free-form edits.
- [Short independent text](#packed-short-text): pack prefill on a batch core. [For identical prompts](#one-prompt-or-several), use `--choices` on stock Flare. For **different questions sharing a large prefix**, the separate runtime patch needed useful scheduler timing data.
- [General conversation and documents](#four-bit-kv-cache): keep the pinned kernels, 4,096-token chunk and FP8 KV unless memory is the constraint. Keep scene-based video input.

The following compares the **previous best published settings for each row** with one selected configuration per use case, not the maximum observed in a sweep. Single-stream and prefill results are for MXFP8 Dari + `gb10`; eight-client results are for scheduled MXFP8 Dari + packed prefill with the waiting patch. The fresh controls in the sections below matter: differences from an earlier release run include machine and autotuning variability.

| Throughput, tok/s | Previous | Candidate | Experimental target |
|---|---:|---:|---:|
| Code, one client | 100.47 | 114.87 | 115 |
| Chat, one client | 71.17 | 70.93 | 80 |
| 25K prefill | 6,779 | 7,097 | 7,500 |
| 220K prefill | 6,147 | 6,567 | 6,700 |
| Eight clients, mixed text | 223.66 | 233.75 | 250 |
| Eight clients, repeated code | 390.8 | 425.5 | 430 |

None of the six goals was consistently met. An earlier RadixArk schedule screen reached 452.5 on repeated code, but the same schedule produced 420.36 on a different nine-burst block. The largest reproducible wins were in task latency and duplicate prefill work, not unrestricted decoding.

### Control and workload

Before changing weights, the 52 individual release requests were matched by prompt SHA-256, token count, requested seed, phase and output budget. They include the five-seed code and chat medians below (8321–8325, 256 output tokens) and the constituent requests of twelve one- and two-client bursts. Prefill is `(prompt_tokens − cached_tokens) / prompt_seconds`. The 25K measurement combines three fresh prompts of 25,207, 25,147 and 25,182 tokens. The 219,980-token trial uses `bench.prose(280000, 334613)` and the same summarization suffix as `tools/bench.py`, with 16 output tokens. TTFT includes request transmission. Measurements on other hardware or another target are not baselines.

| MXFP8, one lane | Code tok/s | Chat tok/s | 25K input tok/s | 220K input tok/s | 220K TTFT |
|---|---:|---:|---:|---:|---:|
| Published 0.7.5 | 100.47 | 71.17 | 6,461 | 5,913 | 37.48 s |
| Fresh RadixArk control | 108.08 | 76.48 | 7,046 | 6,526 | 33.99 s |

The fresh control was exported with a new kernel and core cache. Even unchanged settings produced a different result. On a second block of 16 seeds (14561–14576) the control measured 103.33 code and 71.37 chat tok/s, versus 104.31 and 68.13 previously. Compare candidates to the **fresh control** before attributing any speedup to a change. The earlier inventory tests measured 148.35 and 56.89 tok/s; the fresh control measured 173.92 and 61.72 tok/s for schema and tool output respectively. All 16 responses of each type matched the expected fields and types in both runs.

### Agent drafters and terms

The [drafter patch](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/hyperflare-qwen4-drafters.patch) pins revisions and SHA-256 digests. All five alternatives match RadixArk's 81 tensor names, shapes and dtypes, with 395,158,784 finite BF16 values each. They are not the same weights. The target, draft head (NVFP4), draft projections (MXFP8), seven proposals, single-lane seven-row limit and adaptive exponent 1.5 stay fixed. No model weights are distributed here.

| `DFLASH_DRAFTER` | Source | Terms declared on the pinned Hub revision |
|---|---|---|
| `radixark` | [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) | Existing default; consult the upstream terms |
| `dari` | [Dari Agent](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/tree/3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9) | Apache-2.0 |
| `agent-v1` | [DFlash2-v1](https://huggingface.co/omkardamame/Qwen4-35B-A3B-DFlash2-v1/tree/ea628ae40ed0dc61395d3eff04c3fd308a0fc282) | `other`; check the derivative's terms |
| `quant-mind` | [Quant-Mind Uncensored Agent](https://huggingface.co/quant-mind/Qwen4-35B-A3B-Dflash2-Uncensored-Agent/tree/f262c6699cda57acbd9230e90fd079b458ce2e50) | Apache-2.0 |
| `blackwellboy` | [BE-DFlash2](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2/tree/14b71c5b52cdb86c9b292becf24962f246e67927) | No license listed; verify rights before use |
| `incoai` | [IncoAI](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe) | Apache-2.0 |

```bash
python3 tools/bench_agents.py --url http://127.0.0.1:8888 --cases 16 --seed 61937 --metrics --receipt agent.json
```

Use an otherwise idle server and a new receipt for each run. Each synthetic case offers three tools. Eight cases request one tool and eight request two. A second turn replays the **expected** calls and fixture results, even when the first turn was wrong. This holds the input constant for the edit test. Tool grading checks typed arguments; edit grading requires a JSON response containing a Python **expression** with the expected syntax tree and exact regression outputs. A full assignment instead of an expression, invalid JSON, or a different but equivalent expression can fail. This is not a functional code evaluation. No generated calls or code are executed. A complete run can have low grades; compare timings and grades separately.

#### Agent results

Two blocks of 16 cases, seeds 61937 and 71863. All 32 tool-selection turns per drafter were exact, including all 16 two-call turns. “Time” is the median end-to-end request time for the tool-selection turn; “64 turns” sums all tool and edit request times, not server startup or external tool execution. Acceptance is total accepted proposals divided by total offered proposals on the tool turns. Rates are median server decode tokens/s, not accepted drafts per second.

| Drafter | Tool tok/s | Time | Two-call tok/s | Two-call time | Accepted | Edit exact / 32 | 64 turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| RadixArk | 64.32 | 1.376 s | 64.11 | 1.765 s | 34.3% | 6 | 60.66 s |
| Dari Agent | 168.39 | 0.724 s | 174.20 | 0.764 s | 89.3% | 8 | 38.07 s |
| DFlash2-v1 | 177.01 | 0.717 s | 177.51 | 0.762 s | 92.4% | 7 | 35.93 s |
| Quant-Mind | 176.77 | 0.722 s | 179.87 | 0.737 s | 86.1% | 6 | 37.61 s |
| BlackwellBoy | 61.94 | 1.405 s | 60.31 | 1.817 s | 33.9% | 13 | 62.40 s |

DFlash2-v1 reduced the sum of measured request times by 40.8%. **That is not a 40.8% improvement in successful edits.** The large gain was in predictable function arguments. On paired requests, the geometric mean reduction in tool-selection time was 52.6% for v1, 51.1% for Dari and 49.9% for Quant-Mind. Paired 95% bootstrap intervals were 49.4–55.2%, 47.9–54.0% and 41.8–55.0% respectively. Resampling these synthetic requests does not measure generalization to new repositories.

The prior release's separate inventory task also showed a gain, without trading away exact matches. Each cell is median decode tok/s / request time; same 16 prompts of each type after warm-up, all 16/16 correct for every cell. Each tool response had a median of 146 tokens for the fresh control and Dari. Distinguish tool generation from a plain constrained JSON response.

| Drafter | Inventory function | Strict JSON |
|---|---:|---:|
| Published 0.7.5 RadixArk | 56.89 / 2.734 s | 148.35 / 0.567 s |
| Fresh RadixArk | 61.72 / 2.512 s | 173.92 / 0.525 s |
| Dari Agent | 182.56 / 0.965 s | 177.05 / 0.544 s |
| DFlash2-v1 | 180.28 / 0.963 s | 179.01 / 0.541 s |
| Quant-Mind | 182.63 / 0.959 s | 178.53 / 0.545 s |
| BlackwellBoy | 58.92 / 2.618 s | 174.09 / 0.540 s |

#### Ordinary prompts and quality

The five-seed and 16-seed columns show code / chat tokens per second. The varied column uses eight distinct requests per category, each with a 512-token budget, not the two repeated 256-token prompts. The local grade is the [22-case release subset](README.md#quality-and-retrieval-checks). All five fresh cores answered 32/32 generated still, video and PDF questions in the one-repetition screen (seed 6131). This screen is smaller than the 96-case release gate.

| Drafter | Five seeds | 16 seeds | Varied code / prose | 25K / 220K prefill tok/s | Local / 22 |
|---|---:|---:|---:|---:|---:|
| RadixArk | 108.08 / 76.48 | 103.33 / 71.37 | 113.11 / 61.26 | 7,046 / 6,526 | 16 |
| Dari Agent | 112.60 / 72.51 | 105.69 / 71.50 | 111.21 / 57.82 | 7,060 / 6,553 | 16 |
| DFlash2-v1 | 100.97 / 67.59 | 102.45 / 68.39 | 116.50 / 61.02 | 7,082 / 6,554 | 14 |
| Quant-Mind | 103.80 / 73.06 | 100.84 / 73.35 | 119.81 / 59.82 | 7,058 / 6,548 | 14 |
| BlackwellBoy | 112.93 / 75.38 | 105.40 / 70.29 | 117.59 / 60.51 | 7,042 / 6,524 | 15 |

All four paired 16-seed code change intervals included zero. v1's paired chat change was −3.8% (95% interval −7.0% to −0.5%). Equal totals do not imply identical answers: Dari lost a 64K ledger and bar chart that the control got right, but gained an invoice and a 32K key lookup. Keep the drafter choice workload-specific.

#### Long context and Tether

We also tested IncoAI's longer-context DFlash2 and [Tether v4](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-Tether/tree/c394ae253056d411d9d504c40720f21747ad2074) on the same MXFP8 target. Tether (`tether-mxfp8`) is a different speculation method, not a DFlash2 weight file. It reads target state and uses `--tether-ple`, seven proposals, MXFP8 projections and an NVFP4 draft head. Flare reported **two embedding channels and 38.1 GiB in RAM** versus one and 19.1 GiB for DFlash2. Its reported per-GPU loaded allocation was 64.65 GiB versus 44.93 GiB. Both Tether files are pinned by digest; the Hub revision lists Apache-2.0.

| Drafter | 128K decode tok/s | 256K decode tok/s | Code / chat, 16 seeds | Agent tools, median seconds | Inventory call, median seconds | Local / 22 |
|---|---:|---:|---:|---:|---:|---:|
| RadixArk | 83.81 | 79.95 | 103.33 / 71.37 | 1.376 | 2.512 | 16 |
| Dari Agent | 78.10 | 78.46 | 105.69 / 71.50 | 0.724 | 0.965 | 16 |
| DFlash2-v1 | 89.55 | 65.91 | 102.45 / 68.39 | 0.717 | 0.963 | 14 |
| Quant-Mind | 88.03 | 84.57 | 100.84 / 73.35 | 0.722 | 0.959 | 14 |
| BlackwellBoy | 80.02 | 85.64 | 105.40 / 70.29 | 1.405 | 2.618 | 15 |
| IncoAI | 88.48 | 77.02 | 102.46 / 74.31 | 1.097 | 1.896 | 14 |
| Tether | 83.56 | 69.03 | 92.38 / 63.10 | 1.065 | 1.171 | 16 |

Each long decode median covers four matched 384-token coding and prose responses. Prompts contained 127,872–127,877 or 255,819–255,824 tokens. At most 13 tokens were cached. All seven passed the 32-case media screen and 32 agent tool selections. The 128K gains for v1 and IncoAI did not hold at 256K. Quant-Mind was above RadixArk at both lengths, but four requests per length are not enough to establish a winner. On the same tasks Dari + `gb10` reached 84.07 / 77.08 tok/s. Tether improved inventory calls but cost more memory and was slower than RadixArk by 10.3% for code and 11.0% for chat on the paired 16-seed test.

### Target vocabulary conversion

These single-lane controls use RadixArk, with identical draft precision (MXFP8 projections, NVFP4 vocabulary). Only the **target** conversion differs. Device allocations are the signed core's `flare inspect` `device_bytes`, not total machine memory, the 19.1 GiB RAM table or the separately allocated KV pool.

| Profile | Device MiB | Code / chat, 5 seeds | Code / chat, 16 seeds | 25K / 220K input tok/s | 220K TTFT | Local / 22 |
|---|---:|---:|---:|---:|---:|---:|
| Published `dflash2` | 26,214 | 96.97 / 63.10 | 90.17 / 61.96 | 6,779 / 6,147 | 36.05 s | 13 |
| Fresh `dflash2` | 26,200 | 96.54 / 65.78 | 97.66 / 66.04 | 6,954 / 6,463 | 34.30 s | 14 |
| `dflash2-head` | 25,760 | 99.61 / 70.03 | 102.87 / 68.32 | 7,020 / 6,465 | 34.29 s | 13 |
| Fresh `dflash2-mxfp8` | 25,620 | 108.08 / 76.48 | 103.33 / 71.37 | 7,046 / 6,526 | 33.99 s | 16 |

The head-only core saved **440 MiB** against the fresh original target. Across the 16 matched seeds its paired geometric mean speed changes were +7.8% for code (95% interval +2.1% to +13.8%) and +4.7% for chat (+2.5% to +6.8%). Both fresh original and head-only passed the 32-case media screen, both inventory tasks and six chunk-boundary retrieval cases. Neither these grades nor a throughput improvement implies numerical equivalence.

On 256 synthetic cold inputs (64 each for code, prose, arithmetic and JSON), we compared the highest raw first-token log probability, not the sampled response. Against the original run, head-only agreed on 141/256, all eligible projections on 139/256, but **even restarting the same original core** agreed on just 159/256. Against that second control, head-only agreed on 158/256. These uncontrolled numerical differences prevent attributing the disagreement rate to the head conversion alone. This probe is not comparable with a different engine's teacher-forced accuracy benchmark.

#### Is target conversion necessary to speed up tool calls?

**No.** We also prepared `dflash2` and `dflash2-head` with `DFLASH_DRAFTER=dari` through `scripts/prepare.sh`. These runs used the pinned kernels, an explicitly configured patched Ignition, a local cache and a separate state directory per variant. The exported marker matched the signed core on both runs. This exercised actual preparation and serving, not a new installation from scratch.

| Target | Drafter | Code / chat, 16 seeds | Agent tool turn | Inventory call | Exact edits / 32 | Local / 22 |
|---|---|---:|---:|---:|---:|---:|
| Original | RadixArk | 97.66 / 66.04 | 1.564 s | 2.925 s | 6 | 14 |
| Original | Dari | 95.68 / 62.04 | 0.765 s | 1.035 s | 9 | 12 |
| Head only | RadixArk | 102.87 / 68.32 | 1.425 s | 2.637 s | 11 | 13 |
| Head only | Dari | 108.04 / 69.50 | 0.682 s | 0.962 s | 9 | 16 |

Dari reduced the paired geometric mean tool-turn time by 54.4% on the original target and 54.7% on the head-only target. All four arms returned 32/32 tool selections, 16/16 inventory calls, 16/16 schema responses and 32/32 media answers. On the original target, chat decode lost 5.8% (95% interval −8.1% to −3.3%). On the head-only target, both ordinary decode intervals included zero. For the **original target precision** and predominantly tool traffic, change the drafter rather than converting the target solely for that workload.

Both new variants also passed 96/96 on the full generated media set. They and all seven MXFP8 drafter/method comparisons above recovered 40/40 facts on the same 16K–250K multimodal inputs and replays. That check is narrower than the [million-token run](#combined-single-lane-results).

On 16 additional coding assignments, medians with RadixArk → Dari were 87.40 → 91.45 tok/s at original precision and 94.70 → 96.46 with head-only conversion. The paired geometric mean changes were +0.1% (−5.9% to +7.1%) and +5.8% (+0.1% to +12.3%), respectively. The latter interval only narrowly excluded zero; this was one of several comparisons. Neither showed a clear gain on the 16 held-out prose topics.

### Chunk size and retrieval

Only the exported **prefill chunk** changed on original-precision DFlash2. Both cores retained vision, seven proposals and the 262,144-token shared KV limit. The 8,192-token core added two graphs and 330 MiB of signed device allocations. Six exact-length canaries (4,095, 4,096, 4,097, 8,191, 8,192 and 8,193 chat tokens) all returned their own key on both cores.

| Uncached input | 4,096 tok/s | 8,192 tok/s | 4,096 TTFT | 8,192 TTFT |
|---|---:|---:|---:|---:|
| 6,322 | 6,710 | 6,714 | 0.95 s | 0.95 s |
| 12,618 | 6,835 | 6,577 | 1.86 s | 1.93 s |
| 25,182 | 6,954 | 7,030 | 3.64 s | 3.61 s |
| 50,315 | 6,941 | 7,022 | 7.29 s | 7.22 s |
| 117,876 | 6,706 | 6,868 | 17.71 s | 17.29 s |
| 219,980 | 6,463 | 6,286 | 34.30 s | 35.26 s |

The gain did not persist across lengths. The two cores each scored 14/22 locally, 32/32 on the media screen and 40/40 individual facts on four long multimodal inputs and their replays. On the 250,248-token replay, 4,096 reused 250,243 tokens (0.36 s TTFT) while 8,192 reused just 13 (41.16 s). This was one matched observation near capacity, not proof that a larger chunk always prevents reuse. Keep 4,096 as the default.

### Four-bit KV cache

**Use FP8 for speed on this GB10.** We ported [recipe #278](https://github.com/local-inference-lab/hyperflare-recipes/pull/278) for an opt-in `KV_CACHE_FORMAT=nvfp4_4o6kv` export. Both controls used the same patched recipe, original-precision `dflash2` target, RadixArk, one lane, 4,096-token chunks and the KV-tail fix. The signed cores each had 27 graphs and 26,200 MiB of device allocations before the live cache. Three native cache replay checks passed.

The signed page size fell from **680 to 400 KiB per 64 tokens** (−41.2%), including scales and the unchanged selector. This is 70% more tokens per byte of pages, not a 70% increase in the model limit. At 1,048,576 tokens the pages alone cost 10.625 versus 6.25 GiB. Flare reported 10.7 versus 6.3 GiB for the cache and 144 versus 72 shared snapshot slots. Both formats already fit the full context.

| KV | Code / chat, 16 seeds | 25K / 220K input tok/s | 980K input tok/s | 980K first token, cold / replay | Local / 22 |
|---|---:|---:|---:|---:|---:|
| Published FP8 | 90.17 / 61.96 | 6,779 / 6,147 | 3,973 | 247.90 / 1.24 s | 13 |
| Matched FP8 | 99.14 / 66.00 | 7,008 / 6,498 | 4,131 | 238.45 / 1.25 s | 14 |
| NVFP4 | 99.37 / 65.52 | 5,905 / 5,423 | 3,662 | 268.89 / 1.30 s | 15 |

Neither paired 16-seed decode interval excluded zero. Both new cores passed 16/16 schema responses, 16/16 inventory calls, 32/32 agent tool selections, 32/32 media questions and 6/6 chunk boundaries. At the default 262,144-token limit, the 250,248-token replay reused 250,243 tokens on FP8 and **zero** on NVFP4. Both reused the entire prompt with the larger pool. At `CONTEXT=1048576`, both recovered **80/80 facts** on eight cold text/PDF/image prompts and their immediate replays, including the 979,868-token case. Across the eight first reads, NVFP4 took 743.54 s versus 648.10 s (+14.7%).

For a memory-constrained deployment we also repeated the [eight-document test](#long-document-histories-and-shared-kv). The first eight reads totaled 518,380 tokens; the next 16 questions revisited the same histories in forward then reverse order. All six runs answered 24/24. Reuse is the fraction of follow-up prompt tokens served from cache. Times are sums of request wall times except for the median first token.

| KV | Token limit | Cache GiB | Snapshot slots | First reads | Follow-ups | Follow-up first token | Reuse |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP8 | 327,680 | 3.4 | 45 | 76.92 s | 117.94 s | 9.604 s | 25.01% |
| NVFP4 | 557,056 | 3.4 | 38 | 90.07 s | 104.38 s | 11.234 s | 43.74% |
| FP8 | 557,056 | 5.7 | 77 | 77.26 s | 80.43 s | 4.909 s | 49.99% |
| NVFP4 | 327,680 | 2.0 | 22 | 90.42 s | 149.28 s | 11.288 s | 18.76% |
| FP8 | 1,048,576 | 10.7 | 144 | 77.66 s | 3.65 s | 0.127 s | 99.96% |
| NVFP4 | 1,048,576 | 6.3 | 72 | 90.32 s | 3.55 s | 0.124 s | 99.96% |

At equal page bytes (first two rows), better reuse offset slower ingestion: 194.86 versus 194.45 seconds overall. That single trace does not establish a speedup. The useful trade is retaining all eight histories with a smaller full-size pool.

### Numerical repeatability

The MXFP8 control and candidate used separate kernel caches. The preparation ledgers showed `deterministic_output` switching from false to true for **all 14 dynamic NVFP4 MoE shapes**, not just the environment variable changing. With `B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1`, 25K prefill fell from 7,046 to 4,992 input tok/s and 220K from 6,526 to 4,694. The first token at 220K took 47.13 s instead of 33.99 s. The 16-seed code medians were 103.33 versus 104.62 tok/s and chat 71.37 versus 69.54. The local grade changed from 16/22 to 13/22. Both passed 32/32 inventory and 32/32 media checks.

The serving contract fixes top-k at 20 and bounds temperature to 0.7–1.0, so setting `temperature=0` is **not** a reliable greedy test. We used raw completion log probabilities to select the highest-scoring token ourselves and append it to the prompt for 32 steps, breaking ties by lower token ID. Four inputs were run four times each with fresh cache namespaces. For sampled comparisons we used five cold inputs, each with a fixed seed and a 128-token cap, repeated five times. These are repeat comparisons to the first trajectory for that input.

| Evidence | Normal reductions | Deterministic dynamic reductions |
|---|---:|---:|
| Identical 32-step greedy token sequences | 0/12 | 12/12 |
| Identical score paths on those sequences | 0/12 | 12/12 |
| Same first-token winner on sampled prompts | 15/20 | 20/20 |
| Identical sampled token sequences | 1/20 | 0/20 |

Repeated first-token scoring after restarting the deterministic MXFP8 core matched 256/256 top choices. On a separate pass that ran the score workload **before** replay, the deterministic original and MXFP8 cores each repeated 11/12 greedy paths. Both differed on the third run of the 3,277-token input. Sampled MXFP8 text repeated 2/20 times in that pass. This option is useful for numerical comparisons, **not a promise of deterministic responses**. A custom Ignition installation should use a separate `paths.kernel_cache` for this comparison. The managed exporter already does.

We therefore repeated the precision comparison with deterministic reductions on **all three** exports. The reference was a freshly exported original-precision core. The 256 score requests matched by input hash and prompt token count, and every request started cold. Each run used the same target checkpoint and the same draft. The preparation ledgers confirmed all 14 dynamic MoE queries requested deterministic outputs in each arm.

| Compared with deterministic original precision | Same first-token winner | Median absolute difference in top log probability |
|---|---:|---:|
| Same signed core, restarted | 256/256 (100%) | 0 |
| Head-only MXFP8 | 236/256 (92.2%) | 0.0231 |
| All eligible target projections MXFP8 | 156/256 (60.9%) | 0.2129 |

The head-only changes included 16 prose prompts, three arithmetic questions and one coding prompt. Four were tied in the original result. This measures agreement on the first **token**, not the percentage of correct answers. It is not evidence that either conversion is lossless.

```bash
python3 tools/bench_numerics.py --mode greedy --receipt greedy.json
python3 tools/bench_numerics.py --mode sampled --receipt sampled.json
python3 tools/bench_numerics.py --mode scores --receipt control.json
# After switching cores:
python3 tools/bench_numerics.py --mode scores --reference control.json --receipt comparison.json
```

### FlashInfer kernel trials

These are **opt-in experiments**, not a new release pin. `B12X_PROFILE` selects only the FlashInfer consumer-Blackwell kernel package. The rest of FlashInfer, the PyTorch 2.14.1+cu132, Triton 3.8.0 and CUTLASS DSL 4.8.1 environment, the recipe's scale and KV-tail patches, target, and serving parameters are held fixed. The benchmark used separate import roots and compiler caches. [Managed setup](tools/toolchain.py) verifies the same kernel sources before installing them into separate exporter environments. Never mix the timing cache of a new kernel build with a baseline.

| `B12X_PROFILE` | Based on | Change |
|---|---|---|
| `pinned` | [03328b4](https://github.com/local-inference-lab/flashinfer/commit/03328b4a663864ef233962fa633f28043ef5acdd) | Release control |
| `qsa` | [6ef5eec](https://github.com/local-inference-lab/flashinfer/commit/6ef5eec05c32efae57d29138401d9c89e6d78ccb) | Intermediate revision, including [QSA workspace](https://github.com/local-inference-lab/flashinfer/pull/174) and [GDN decode](https://github.com/local-inference-lab/flashinfer/pull/266) changes |
| `gb10` | [2a609f3](https://github.com/local-inference-lab/flashinfer/commit/2a609f33da9d1704204503b8eb5a30cceb9d9133) | Later bundle including [256-bit NVFP4/BF16 GEMV and short-convolution work](https://github.com/local-inference-lab/flashinfer/pull/551) and follow-on ABI fixes |
| `gb10-tc` | `gb10` + [#538](https://github.com/local-inference-lab/flashinfer/pull/538) | [Rebased tuning delta](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/flashinfer-gb10-tc.patch) from `ef81af9a`, with its own tuning contract version |
| `gb10-pipeline` | `gb10` + [#547](https://github.com/local-inference-lab/flashinfer/pull/547) | MXFP8 kernel delta only, `c3cd65bd` to `2b9fc91e` |
| `gb10-dec19` | [b0e67f2](https://github.com/local-inference-lab/flashinfer/commit/b0e67f2f8c58be337a13abf65f81694fd95370a9) | [Separate packed Dari experiment](#december-19-flashinfer-on-the-signed-control), not in the earlier five-arm comparison |

The [upstream 2a609f3 CPU preparation run failed](https://github.com/local-inference-lab/flashinfer/actions/runs/49895342210). Our focused run had one failure, 284 passes and 20 skips. A synthetic W4A8 plan lacked the `quant_modes` field supplied by actual plans; the failing case passed with that fixture corrected. The #538 port also needed an updated test expectation for two shapes for which it deliberately removes TMA A16 candidates. Neither test edit modifies shipped kernels. All five configurations passed the same 106 focused GPU checks and eight inactive-KV padding comparisons on this GB10. These checks are not a full upstream CI pass.

| Original target, RadixArk | Core MiB | Code / chat, 16 seeds | 25K / 220K prefill tok/s | Local / 22 | Media / 32 |
|---|---:|---:|---:|---:|---:|
| `pinned` | 26,200 | 97.66 / 66.04 | 6,954 / 6,463 | 14 | 32 |
| `qsa` | 25,678 | 99.30 / 64.50 | 6,982 / 6,486 | 14 | 31 |
| `gb10` | 25,664 | 99.06 / 63.75 | 7,009 / 6,487 | 13 | 32 |

The repeatable benefit here is **memory**. Signed device allocations were 522 and 536 MiB smaller. The 220K speed changes were under 0.4%, and all four paired 16-seed generation intervals included zero. All three configurations retrieved 40/40 facts from the long multimodal cases and replays. `qsa` missed the visual-mode PDF page code in the short media screen. A separate `--kind pdf --seed 6131 --reps 8` comparison matched input hashes, modes, token counts and zero cached tokens: all three scored 64/64. The first miss is retained above.

#### MXFP8 variants on the same GB10

For the two open changes, compare against `gb10`, **not the release alone**. We measured the cold-cache RadixArk draft QKV projection (N=2,560, K=2,048) at four row counts, with three balanced rounds of eight samples per plan, interleaved alternatives and a 64 MiB eviction pass outside timing. BF16-input and quantized-input results were checked against the corresponding numerical reference. Times below are microseconds for the default plan, not whole-model latency.

| Default kernel | 8 rows | 32 rows | 48 rows | 64 rows |
|---|---:|---:|---:|---:|
| `gb10` | 27.92 | 36.72 | 31.49 | 32.23 |
| `gb10-tc` | 27.38 | 36.04 | 47.40 | 31.88 |
| `gb10-pipeline` | 27.84 | 36.18 | 32.52 | 31.83 |

At 48 rows, #538 changed the default from a quantized plan to A16 TC-GEMV and took **50.5% longer**. It did not have that penalty at eight rows. Actual exports select plans by autotuning: the number of small MXFP8 plans using TC-GEMV was 35/45 for `gb10`, 42/45 for `gb10-tc` and 41/45 for `gb10-pipeline`. The one-client results below do not exercise a six-client, 48-row draft block.

| MXFP8 target, RadixArk | Core MiB | Code / chat, 16 seeds | Varied code / prose | 25K / 220K input tok/s | Local / 22 | Media / 32 |
|---|---:|---:|---:|---:|---:|---:|
| `pinned` | 25,620 | 103.33 / 71.37 | 113.11 / 61.26 | 7,046 / 6,526 | 16 | 32 |
| `gb10` | 25,084 | 101.66 / 70.62 | 117.54 / 62.15 | 7,041 / 6,534 | 16 | 32 |
| `gb10-tc` | 25,098 | 104.61 / 72.30 | 112.84 / 58.66 | 6,927 / 6,543 | 16 | 31 |
| `gb10-pipeline` | 25,098 | 104.27 / 72.92 | 112.14 / 61.84 | 7,067 / 6,532 | 14 | 32 |

Both patches' paired 16-seed code and chat intervals included zero. In the eight varied code cases the pipeline lost 7.4% by paired geometric mean (95% interval −13.8% to −0.8%). `gb10-tc` also missed the visual page-code case once. The expanded PDF comparison passed 64/64 for each of these four profiles too, for **448/448** over all seven kernel/precision arms. Every input hash, mode, seed and token count matched and no prompt tokens were cached. These data favor the pinned default for general use; the memory reduction is available separately.

The separate [recipe #455](https://github.com/local-inference-lab/hyperflare-recipes/pull/455) and [kernel #554](https://github.com/local-inference-lab/flashinfer/pull/554) fusion changes have **no new active path here**. The shared expert has BF16 or MXFP8 down weights, not the required NVFP4. Routed experts use a different operation. The draft already uses gated MXFP8 SwiGLU; the new ungated ReLU² path does not apply. The new KV writer requires a different position layout. We did not force an unsupported dispatch or claim a throughput measurement for dead code.

### Combined single-lane results

**Dari Agent is most useful for tool calls.** The experimental `B12X_PROFILE=gb10` kernel bundle with `DFLASH_DRAFTER=dari` produced the fastest five-seed code median below and saved 522 MiB compared with this run's pinned kernels. It was not consistently faster on other code. All three new runs used the same `dflash2-mxfp8` target, one lane, alpha 1.5, a seven-row budget, a 4,096-token chunk and FP8 KV. All results in this section use stock Flare 0.7.5.

| Metric | Published MXFP8 | Fresh RadixArk | Dari | Dari + `gb10` |
|---|---:|---:|---:|---:|
| Code, 5 seeds, tok/s | 100.47 | 108.08 | 112.60 | 114.87 |
| Chat, 5 seeds, tok/s | 71.17 | 76.48 | 72.51 | 70.93 |
| Code, 16 seeds, tok/s | 104.31 | 103.33 | 105.69 | 111.58 |
| Chat, 16 seeds, tok/s | 68.13 | 71.37 | 71.50 | 71.43 |
| New code assignments, tok/s | — | 94.71 | 95.32 | 96.25 |
| New prose assignments, tok/s | — | 60.60 | 60.59 | 59.86 |
| 25K / 220K input tok/s | 6,461 / 5,913 | 7,046 / 6,526 | 7,060 / 6,553 | 7,097 / 6,567 |
| First token at 220K | 37.48 s | 33.99 s | 33.84 s | 33.78 s |
| Strict inventory call | 2.734 s | 2.512 s | 0.965 s | 0.947 s |
| Agent tool turn | — | 1.376 s | 0.724 s | 0.668 s |
| Total for 64 agent turns | — | 60.66 s | 38.07 s | 35.97 s |
| Exact edits / 32 | — | 6 | 8 | 7 |
| Local tasks / 22 | 14 | 16 | 16 | 17 |
| Public text probes / 36 | 30 | 30 | 29 | 32 |
| Generated media / 96 | 96 | 96 | 95 | 96 |

All three new profiles returned 32/32 exact tool selections, 16/16 inventory calls and 16/16 strict schema responses. The combined profile's median inventory rate was 185.24 tok/s versus 56.89 published and 61.72 on the fresh control. All produced a median 146 output tokens. Paired tool-selection times fell 53.3% versus fresh RadixArk (95% bootstrap interval −56.0% to −49.9%). The tool-turn gain did not translate into reliable edit correctness.

The 16-seed code improvement for Dari + `gb10` was +8.1% versus fresh RadixArk (+3.3% to +13.5%), but **only +5.2% versus Dari alone** (−0.6% to +11.6%). On a different eight-seed block (4321–4328) the combined profile lost 1.1% on code (−6.5% to +4.5%) and 7.6% on chat (−10.0% to −4.7%) versus fresh RadixArk. To test generalization, we also ran 16 distinct programming tasks in multiple languages and 16 prose topics, alternating order, seeds 71653–71668, 384 output tokens each. On those held-out prompts, the paired changes were **−0.8% on code** (−5.9% to +4.2%) and **−1.5% on prose** (−5.8% to +2.5%). Throughput tests did not grade or execute generated programs.

The public text probes are the [same small subsets](#matched-serving-controls), not full benchmark scores. Dari + `gb10` passed 8/8 arithmetic, 8/8 competition math and 16/20 instruction-following cases. Dari alone missed one visual-only PDF page-code answer that it had passed on the first screen. Default paths remained 36/36 on every run. The expanded eight-seed follow-up passed **64/64 PDFs on each of the three fresh cores**, with hashes, input lengths and modes matched and zero cached tokens. This does not erase the original miss.

At `CONTEXT=1048576`, all three recovered 80/80 facts and 24/24 document-history answers. The published 980K comparison is **original precision**, not MXFP8. On the same 979,868-token input:

| Core | Cold input tok/s | Cold first token | Replay first token | Median follow-up, eight documents |
|---|---:|---:|---:|---:|
| Published original | 3,973 | 247.90 s | 1.24 s | 127 ms |
| Fresh MXFP8 RadixArk | 4,187 | 235.33 s | 1.28 s | 119 ms |
| MXFP8 Dari | 4,161 | 236.76 s | 1.20 s | 123 ms |
| MXFP8 Dari + `gb10` | 4,151 | 237.36 s | 1.26 s | 123 ms |

The [public-media subsets](#public-media-checked-on-the-upgrade) gave a more mixed picture than the generated smoke tests. The same 491 requests used automatic detail, scene sampling and automatic PDFs. We matched case IDs, prompts by token count, visual token counts and source or processed-frame hashes. No request reused prompt tokens or hit the output limit. Each cell is exact matches / median first token including local preparation. The 404 scan checks cover 86 pages.

| Subset | Previous original DFlash2 | Fresh MXFP8 RadixArk | MXFP8 Dari + `gb10` |
|---|---:|---:|---:|
| Titles, 131 | 85 / 395 ms | 88 / 390 ms | 83 / 382 ms |
| Maximum bar, 16 | 15 / 423 ms | 15 / 388 ms | 14 / 413 ms |
| Motion, 258 | 178 / 647 ms | 177 / 637 ms | 184 / 634 ms |
| Scan facts and order, 404 | 136 / 643 ms | 138 / 619 ms | 138 / 614 ms |

The combined profile lost five chart titles and one maximum label by count against fresh RadixArk, gained seven motion answers and tied on the scan total. These are small, reused subsets; they do not show a general accuracy improvement. Check OCR against the page.

### Native H.264 video input

**Keep scene sampling.** We ported the [#1145 prototype](https://github.com/NVIDIA/hyperflare-inference/issues/1145) ([runtime](https://github.com/pfn/hyperflare-inference/commit/8a95c4956050101735cf7b411e10a05b8783ded8), [tinyMP4](https://github.com/pfn/tinymp4/commit/c049699175b0d02557390fc4fe00a1fdea0d51c3)) to a private 0.7.5 build. It decoded H.264 through the GB10's NVDEC and passed pairs of frames to the existing vision graphs. The normal and experimental binaries loaded the **same signed** one-lane RadixArk MXFP8 core. No export or new trust decision was needed. The native path is not part of the installed runtime or the default client.

The hardware round trip encoded and decoded 16 frames at 640×360, checking luma, motion, frame count and timestamps. Both runtimes passed the PNG shape and 64-token small-image probes. Then each path answered the same 24 distinct generated H.264 clips from [media_cases.py](tools/media_cases.py) (seeds 6131–6136, 480×272 at 8 fps, 24 or 28 frames). The four tasks tested first/last colors, a brief event, a return to the first scene and direction of motion. Inputs and prompts matched by source hash, seed and case, with a fresh cache salt on every request. Modes rotated after warm-up.

| Runtime / input | Exact | Visual tokens | Server prefill | First token | End to end |
|---|---:|---:|---:|---:|---:|
| Release / scene | 24/24 | 360 | 186 ms | 295 ms | 355 ms |
| Release / uniform | 24/24 | 960 | 405 ms | 515 ms | 572 ms |
| Prototype / scene | 24/24 | 360 | 183 ms | 296 ms | 355 ms |
| Prototype / uniform | 24/24 | 960 | 402 ms | 515 ms | 574 ms |
| Prototype / native | 24/24 | 420 | 227 ms | 512 ms | 569 ms |

Medians include local preparation for first token and end to end. Native input eliminated about 105 ms of client conversion, but moved decoding and preprocessing to the server, outside the reported prefill time. It tied uniform sampling on this workload and took **60% longer than scene sampling**. These are different visual representations (fixed 2 fps frame pairs versus up to eight JPEGs), not a pure decoder microbenchmark.

A separate forward/reverse test used two 2 fps clips and required a precise JSON description of four shapes. Both the native and eight-frame paths on the prototype passed only 7/12, and the release frame path passed 2/12. Invalid JSON counted as incorrect; even the text-only negative control failed once in each pair. These results do not establish general video accuracy. We used only synthetic local inputs. The prototype's whole-clip demux, limited codec and color support, and unqualified variable-rate behavior rule out replacing the isolated media worker.

### One prompt or several

Four answers to one question can share prompt preparation and prefill on **stock 0.7.5**. Four different questions with an identical system message are a different workload. Measured on `dflash2-mxfp8`, eight lanes, one vision slot, alpha 1.5. Three paired cold bursts per arm, same prompts and per-choice sampling seeds; each burst generated 80 tokens in total. Both arms were buffered, so there is no streaming first-token comparison.

| Four answers to the same prompt | Median burst time | Median prefill tokens processed | Median prefill launches | Exact |
|---|---:|---:|---:|---:|
| Four separate requests | 5.710 s | 32,796 | 16 | 12/12 |
| One request with `n=4` | 1.566 s | 8,199 | 4 | 12/12 |

This is **3.65× faster for the whole burst**, not 3.65× faster decode. The work counts are deltas of the server's counters, not the API's `usage.prompt_tokens`, which counts the input once for `n>1`. Actual prompts ranged from 8,087 to 8,230 tokens. Run the following against an otherwise idle native server, with a new receipt name per run. Each arm gets a fresh cache salt. The benchmark uses `/tokenize` to check actual lengths, counts wrong answers independently of timing, and flags foreign markers.

```bash
python3 tools/bench_prefill.py --mode choices --clients 4 --reps 3 --seed 14123 --receipt choices.json
python3 tools/bench_prefill.py --mode shared --clients 4 --reps 3 --seed 14123 --receipt shared.json
python3 tools/bench_prefill.py --mode short --clients 8 --reps 12 --seed 14123 --receipt short.json
```

#### Different questions sharing a 27K-token prefix

[The optional runtime port](#isolated-runtime-build) lets requests wait for another request's planned GPU checkpoint. `PREFIX_COALESCE_MS=5000` sets a **maximum**, not a fixed delay. It cannot reuse a checkpoint the scheduler doesn't plan to produce. With no prior graph-cost measurements, a common system message was often skipped: turning waiting on changed the staggered burst from 16.895 to 16.843 s, with identical median prefill work. Four independent requests for an **identical** 8K prompt did improve, from the stock runtime's 5.710 s to 1.700 s. Use `n=4` for the latter if the caller owns all the requests.

After an unrelated calibration workload, the scheduler could price the system-message split. Use `--calibrate` on **both** arms, each on a fresh instance of the same patched binary. It runs 11 cold requests totaling 38,509 tokens in private cache namespaces; the four calibration passes took **7.03–7.06 s each**, separate from the following burst measurements. No measured prefix was preloaded. The server retained the native 5% checkpoint-work budget. We tested off then on at seed 14123, then on then off at seed 23171. Each arm had six bursts of four requests per traffic pattern. Staggered arrivals were 200 ms apart.

| Traffic | Median wall, off → on | Median TTFT, off → on | Median prefill tokens, off → on | Exact, off → on |
|---|---:|---:|---:|---:|
| Same system, simultaneous | 17.442 → 4.881 s | 16.985 → 4.362 s | 108,435 → 27,355 | 23/24 → 24/24 |
| Same system, staggered | 17.337 → 4.904 s | 16.475 → 4.016 s | 108,435 → 27,355 | 24/24 → 24/24 |
| Unrelated, staggered | 17.387 → 17.497 s | 16.566 → 16.673 s | 108,387 → 108,407 | 24/24 → 24/24 |

There were no foreign labels. In a separate check with different salts for each request, the patched server reused **zero** tokens across eight requests and returned all eight labels. Expanding the checkpoint-work budget to 25% did not improve staggered shared latency (4.961 s on, 17.351 s off). On a newly started server, calibration itself may outweigh savings for small workloads. Do not extrapolate this result to unrelated or single-client traffic.

```bash
python3 tools/bench_prefill.py --mode shared --clients 4 --reps 3 --seed 14123 --calibrate --receipt shared-warm.json
```

### Packed short text

The [packed-prefill port](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/hyperflare-qwen4-packed.patch) is based on [recipes #349](https://github.com/local-inference-lab/hyperflare-recipes/pull/349) at `3f03e4ca5611609329c05bac18df44df8ba281a3`. Both signed cores used that same recipe, `dflash2-mxfp8`, RadixArk, seven proposals, eight lanes, one image slot and the release kernels. Only `--packed-prefill` changed. It added two terminal graphs (4 × 128 and 8 × 128 tokens), taking the catalog from 104 to 106 graphs and adding 4 MiB to the device allocation. The ordinary 4,096-token prefill path remains available.

We reversed the order in the second seed block (14123 and 23171). Each row compares 192 different prompts per arm, 92–97 tokens **including** the template, 20 output tokens per answer. These are individual requests, not multiple answers to a shared prompt. More than eight clients means some requests queue. All **576/576 per arm** were exact, with no foreign labels. Each row processed the same number of tokens on both sides.

| Clients | Prefill launches, total | Median burst wall | Median TTFT | p95 TTFT | Median aggregate output tok/s |
|---:|---:|---:|---:|---:|---:|
| 8 | 192 → 26 | 1.121 → 0.512 s | 466 → 181 ms | 982 → 194 ms | 142.67 → 312.34 |
| 12 | 192 → 32 | 1.527 → 0.792 s | 728 → 183 ms | 1,493 → 655 ms | 157.13 → 303.19 |
| 32 | 192 → 46 | 4.135 → 2.478 s | 2,079 → 988 ms | 4,054 → 2,376 ms | 154.79 → 259.87 |

The **2.19×** eight-client improvement applies to short, independent prompts. With a much longer in-flight request and three staggered short arrivals, median short TTFT instead went from 717 to 775 ms (18 samples), with 24/24 correct overall in both arms. Eight-client mixed coding/prose throughput was 219.37 → 223.89 tok/s, not a doubling. Each core returned 16/16 short and 8/8 long distinct labels without cross-talk. The 22-case local grade went from 14 to 13; both media screens passed 32/32. All six chunk-boundary canaries passed without device errors. The one-image/seven-text waves scored 24/24 off and 23/24 on. The missed 88-token prompt was also missed on the unmodified release.

For a fresh pair of cores, keep `PARALLEL=8` and change `PACKED_PREFILL` from `0` to `1`. The experiment's strict single-flag control used the patched recipe in **both** arms. Use fresh servers and receipt names, and repeat with the second seed:

```bash
python3 tools/bench_prefill.py --mode short --clients 8 --reps 12 --seed 14123 --receipt wave8.json
python3 tools/bench_prefill.py --mode short --clients 12 --allow-queue --reps 8 --seed 14123 --receipt wave12.json
python3 tools/bench_prefill.py --mode short --clients 32 --allow-queue --reps 3 --seed 14123 --receipt wave32.json
```

### Adaptive verification by batch size

No new export. The same signed eight-lane cores served each schedule. Repeated prompts use the [release burst command](README.md#eight-lane-throughput) with a 160-token budget and seed 9001. Mixed prompts alternate distinct code and prose tasks; the inputs, token counts and requested seeds match the prior mixed receipts. Each cell is the median of three bursts in aggregate output tokens/s, including queueing and prefill.

| Target / `DFLASH_ALPHA` | Code, 4 clients | Code, 8 | Prose, 8 | Mixed, 8 |
|---|---:|---:|---:|---:|
| MXFP8, prior `1.5` | 258.2 | 379.7 | 312.7 | 223.66 |
| MXFP8, fresh `1.5` | 276.1 | 438.3 | 323.7 | 231.71 |
| MXFP8, `1:1.5,2:1.5,4:1.0,8:0.8` | 281.5 | 452.5 | 321.2 | 237.19 |
| MXFP8, `2:1.5,4:2,8:2.5` | 270.7 | 415.2 | 281.7 | 211.10 |
| MXFP8, `2:1.5,4:0.8,8:0.5` | 276.6 | 441.7 | 311.4 | 223.13 |
| Original, prior `1.5` | 247.8 | 390.8 | 289.9 | 199.20 |
| Original, fresh `1.5` | 267.1 | 405.6 | 327.6 | 220.30 |
| Original, `1:1.5,2:1.5,4:1.0,8:0.8` | 237.9 | 424.7 | 306.3 | 217.60 |
| Original, `2:1.5,4:2,8:2.5` | 254.9 | 393.9 | 306.5 | 210.33 |
| Original, `2:1.5,4:0.8,8:0.5` | 261.1 | 425.5 | 307.5 | 212.61 |

The proposed schedule raised eight-client MXFP8 code by **3.2% against the fresh control**, not the full difference from the prior run. It lost 0.8% on prose and improved mixed by 2.4%. Original target results moved in opposite directions by workload. All eight configurations returned 16/16 short labels and 8/8 distinct long labels (157,742 total prompt tokens) with no foreign labels. These are small, variable trials.

#### Held-out batch verification

After screening, we kept only scalar `1.5` and the proposed schedule (`1:1.5,2:1.5,4:1.0,8:0.8`). We alternated the order: scalar then scheduled on the release MXFP8 core, scheduled then scalar on the new **Dari + packed prefill** core. Both were signed eight-lane, one-vision-slot exports. Each run used 54 shuffled bursts, 324 requests, base seed 38419, nine bursts per cell. Code and prose repeat a prompt within a burst. Mixed uses distinct, previously untested coding and writing assignments. All four runs matched on prompt hashes, input lengths and seeds. These are throughput tests, not correctness grades.

| Core / verification | Code 4 | Prose 4 | Mixed 4 | Code 8 | Prose 8 | Mixed 8 |
|---|---:|---:|---:|---:|---:|---:|
| Release, scalar | 261.73 | 202.88 | 143.07 | 402.61 | 309.13 | 210.46 |
| Release, scheduled | 271.48 | 210.69 | 150.83 | 420.36 | 332.26 | 213.27 |
| Dari + packed, scalar | 260.08 | 201.29 | 146.93 | 406.25 | 316.78 | 229.20 |
| Dari + packed, scheduled | 268.51 | 201.56 | 147.27 | 427.07 | 323.93 | 228.18 |

Values are median aggregate output tokens/s. Against the release scalar control, the scheduled combination gained **9.2% on code** (95% paired bootstrap interval +3.6% to +17.2%) and **9.7% on mixed** (+7.3% to +12.2%) at eight clients, by geometric mean of matched burst ratios. The schedule **alone on the combined core** gained 6.2% on code (+3.8% to +9.1%) and 0.4% on mixed (−1.9% to +2.7%). Each of its four-client intervals included zero. Tune for traffic, not for an assumed gain at every lane count.

### Combined eight-lane results

The candidate was `FLARE_PROFILE=dflash2-mxfp8`, `DFLASH_DRAFTER=dari`, `PARALLEL=8`, `PACKED_PREFILL=1`, one vision slot, 4,096-token chunks, FP8 KV and the pinned kernels. Flare verified 106 graphs, including the four- and eight-request terminal prefill graphs. “Scheduled” uses the [held-out schedule](#held-out-batch-verification). “With waiting” also uses the separate [runtime build](#isolated-runtime-build) and `PREFIX_COALESCE_MS=5000`. Stock 0.7.5 supports all the other rows.

| Configuration | Repeated code | Repeated prose | Distinct mixed text | Agent tool turn | Inventory call |
|---|---:|---:|---:|---:|---:|
| Published MXFP8 | 379.7 | 312.7 | 223.66 | — | — |
| Release core, fresh control | 438.3 | 323.7 | 231.71 | 1.354 s | 2.621 s |
| Dari + packed, scalar | 396.6 | 310.3 | 238.18 | — | — |
| Dari + packed, scheduled | 422.0 | 332.1 | 229.40 | 0.657 s | 0.906 s |
| Scheduled with waiting | 425.5 | 315.8 | 233.75 | 0.629 s | 0.920 s |

The first three columns are aggregate tok/s on the original three-burst benchmark at eight clients. **The faster code rate versus the published run did not beat the fresh release control.** The last two columns are serial request medians on the eight-lane cores, not eight concurrent tools. All three tested configurations made 32/32 correct tool selections, 16/16 inventory calls and 16/16 strict JSON extractions. The strict JSON median was essentially unchanged (0.512–0.517 s). In row order for these three runs, the 64 agent turns took 63.17, 34.94 and 35.37 s, with only 7, 6 and 11 exact edits out of 32. A fast function call does not imply a correct edit.

- **Short bursts:** At eight simultaneous requests the release processed 143.82 tok/s with 452 ms median first token. Dari + packed at scalar 1.5 processed 339.32 tok/s at 177 ms. Scheduled with waiting processed 320.05 tok/s at 181 ms. Each scored 96/96. The scalar candidate also passed 96/96 at 12 clients and 96/96 at 32 queued clients (292.94 and 268.42 tok/s). A short request sharing the GPU with a long prefill is different: p95 first token was 1.083 s on the scalar candidate versus 0.954 s on the unpacked control.
- **Shared 27K system message:** Holding the candidate, schedule and patched binary fixed, enabling waiting cut staggered burst time from **16.410 to 4.411 s** and simultaneous time from 16.401 to 4.444 s. Median physical prefill fell from 108,435 to 27,355 tokens. Unrelated staggered traffic went from 16.445 to 16.569 s. Each arm scored 72/72; the isolated-salt check recovered 8/8 labels and reused zero tokens. Each server first spent 6.72–6.75 s on the unrelated calibration requests. With waiting enabled, four *identical* independent prompts took 1.453 s, versus 1.633 s for `n=4`: the two ways to eliminate duplicated work do not multiply.
- **Quality:** Every candidate returned 16/16 short and 8/8 long labels with zero foreign labels. The combined run passed all six exact chunk lengths and 23/24 mixed picture/text canaries. The same 88-token item also failed on the release. The three candidate configurations each passed **13/22** local tasks versus 14/22 published. All missed the agenda and 64K ledger cases the release had passed. Do not infer quality equivalence.
- **Media:** Scheduled with waiting passed 96/96 generated image, video and PDF tests. Two fresh one-slot runs served the same 504 requests (four or eight simultaneous clients). Both answered 359/360 graded questions correctly, missing the same PDF table. Total burst time fell from 349.50 to 337.78 s. At eight clients the distinct text workload improved from 210.23 to 240.16 tok/s, with p95 first token down from 911 to 323 ms. Mixed text/media rose from 135.50 to 145.72 tok/s; its p95 rose from 3.309 to 3.435 s. Rotating media alone barely changed (2.67 to 2.64 requests/s). These are preconverted inputs. The prior 359/360 release panel used **two** vision slots.

#### Two vision slots, matched to the previous mixed release run

We also exported the scheduled Dari + packed profile with `DFLASH_IMAGE_SLOTS=2` through `scripts/prepare.sh`. Both new runs used the **stock runtime**, not the waiting patch. All three panels matched on burst type, client count, repetition, lane, source hashes, seeds, prompt lengths and visual token counts. Rates and p95 first-token times are for eight clients. Total burst time and grades include both four- and eight-client bursts, 504 requests per configuration.

| Workload | Published two-slot MXFP8 | Same release core, retested | Scheduled Dari + packed |
|---|---:|---:|---:|
| Repeated code, tok/s | 391.7 | 415.0 | 411.2 |
| Repeated prose, tok/s | 299.8 | 307.4 | 309.8 |
| Distinct text, tok/s | 205.00 | 213.41 | 233.88 |
| Distinct text p95 first token | 1.018 s | 0.905 s | 0.235 s |
| Alternating text and media, tok/s | 128.31 | 135.91 | 140.48 |
| Alternating text and media p95 first token | 2.625 s | 2.491 s | 2.728 s |
| Rotating media, requests/s | 2.72 | 2.83 | 2.75 |
| Total burst time | 355.54 s | 340.56 s | 330.91 s |
| Exact / 360 | 359 | 358 | 359 |

The candidate missed one image label. Both misses on the fresh release control were PDF table answers. The candidate passed 32/32 single-request media cases, 30/30 boundary and mixed-image cases, 16/16 short labels and 8/8 long labels without foreign labels. Benefits were strongest for distinct text, not media throughput or every latency percentile.

### Isolated runtime build

The [optional coalescing patch](patches/hyperflare-prefix-coalesce.patch) ports [Hyperflare #884](https://github.com/NVIDIA/hyperflare-inference/pull/884) (`bfff847b535553d5639a0ca821bcee585cfb046f`) to the 0.7.5 source tree. It preserves 0.7.5's separate handling for siblings in one chat request and cache salts, and includes the [ARM64 test-only correction](https://github.com/NVIDIA/hyperflare-inference/pull/1155). This is **not** part of the released binary. To reproduce with Rust 1.100.1, the native build dependencies and an unused working directory:

```bash
git clone --no-checkout https://github.com/NVIDIA/hyperflare-inference.git work/prefix-runtime
git -C work/prefix-runtime checkout --detach 395a4a2185b16318098862e7cdcdc34799d68de8
git -C work/prefix-runtime apply "$PWD/patches/hyperflare-prefix-coalesce.patch"
cargo build --locked --release --manifest-path work/prefix-runtime/flare-cli/Cargo.toml --bin flare
export FLARE_BIN="$PWD/work/prefix-runtime/flare-cli/target/release/flare"
```

Source builds report `flare 0.0.0`; record the source and patch, not just that version. The patch SHA-256 is `a628c7cf2dbac86fe8c8db886cdc6f42565b59fb477d10e0c09701d84a4ad216`. One CLI test and 39 filtered Rust tests passed, including cancellation, deadlines, distinct cache salts, headroom and existing intra-request fan-out. To serve an existing batch core, preserve its publisher and trust store, set `PARALLEL` to the tested lane count and use `PREFIX_COALESCE_MS=0` for the control. A custom runtime has a different default trust-store location; for a managed installation set `FLARE_TRUST_STORE` explicitly to the existing `trust.toml` in your private state directory. Do not copy keys or bypass approval.

## December 15 experiments
## December 15 experiments

**Window:** 2026-12-15 09:56–21:56 UTC. Baseline: [6aad447](https://github.com/Actu4l-Human/Qwen4-hyperflare/commit/6aad447bec518ffc7fceef65f13259f2e76c5258), NVIDIA DGX Spark GB10 (SM121), driver 580.196.07, 123 GiB host memory, one GPU. Tests use generated or explicitly public inputs, loopback requests, existing signed cores and separately exported signed candidates. Raw receipts were kept in the ignored `work/media-20261215/` directory, which was deleted on 2026-12-23. Rates from other machines are not compared as local measurements.

## Recipe upgrade results

The December 15 upgrade trials used the [SM121 recipe](https://github.com/local-inference-lab/hyperflare-recipes/commit/5a1ca6bee48c90defa069d3fa1f6174e891640fc) with **both** repository patches. The [current setup](README.md#prepare-from-the-pinned-checkpoint) uses a newer recipe for Hyperflare 0.7.5. Existing signed cores continue to use their captured kernels. All earlier tuning panels below used [the previous recipe](https://github.com/local-inference-lab/hyperflare-recipes/commit/58c86ad8f931b2b603a00323cc8a009b7f67c981) unless marked otherwise.

**19:06–20:07 UTC.** Fresh signed MTP, DFlash2 and MXFP8 DFlash2 exports, no prior core-cache reuse. Same GB10, same pinned Unbound and DFlash2 snapshots, 4,096-token chunks, 262,144 KV tokens, original runtime and identical 80-request [serving panel](#matched-serving-controls). DFlash2 used seven proposals and a seven-row serving cap. The original-precision DFlash2 control is the fresh export from the corrected draft comparison. The two percentages below compare medians of the same six uncached prefill lengths, not peak rates.

| Profile | Median prefill, tok/s | At 188,590 tokens, tok/s | Code decode, tok/s | Chat decode, tok/s | Public text passes / 36 |
|---|---:|---:|---:|---:|---:|
| Original DFlash2, before | 5,953 | 5,639 | 97.14 | 60.79 | 31 |
| Original DFlash2, after | **6,579 (+10.5%)** | 6,279 | 91.18 | 66.08 | 31 |
| MXFP8 DFlash2, before | 5,716 | 5,466 | 98.90 | 67.34 | 30 |
| MXFP8 DFlash2, after | **6,302 (+10.3%)** | 6,000 | 99.43 | 65.92 | 30 |
| MTP, after | 6,196 | 5,908 | 77.54 | 62.36 | 30 |

Both DFlash2 targets improved prefill at all six lengths. On original target weights, repeated-code decode **fell 6.1%** while chat rose 8.7%. Varied code/prose were 103.67/51.73 vs 101.31/51.88 tok/s before. On MXFP8, varied code/prose were 109.62/55.12 vs 106.30/56.96 before. No general decode speedup is established. This is not a new TensorFold run.

Each new profile passed all five release checks: text including a stream, still image, PDF, WebM and selective PDF lookup. `tools/bench_media.py --seed 6131 --reps 3` graded 96/96 on MTP, 96/96 on DFlash2 and 95/96 on MXFP8. The last exited 1 for a visual-mode page code, not an HTTP error. All three passed 36/36 default-path cases (automatic still, scene video and automatic PDF). Inspect the [padding regression and qualifications](#assessing-the-new-recipe-on-gb10) before changing the pin. `candidate-{mtp,dflash,mx}.jsonl`, `candidate-*-acceptance.json`, `candidate-*-media.json`.

**21:40–21:45 UTC, second seed block.** Repeated the two standard decode prompts with 16 different seeds starting at 14561. With the same 1.5 exponent and seven-row cap, original-target code was 93.51 → 92.98 tok/s (−0.6%) and chat 60.98 → 64.23 (+5.3%). MXFP8 code was 102.25 → 99.16 (−3.0%) and chat 69.19 → 69.87 (+1.0%). Both paired code intervals included zero. The first panel's 6.1% drop did not repeat at that magnitude. `orig-a15.jsonl`, `mx-a15.jsonl`, `release-{orig,mx}-repeat.jsonl`.

### Public media checked on the upgrade

**20:07–20:24 UTC.** Repeated the default automatic detail and scene-sampling arms with the same prompts, ordering tags, sources and seeds on original-target DFlash2. Matched visual and input counts and measured zero cached tokens. These are the same holdouts used below, **not** new independent datasets. Latency includes local preprocessing.

| Task | Correct, earlier → updated | Median first token, earlier → updated |
|---|---:|---:|
| Chart title | 86 → 86 / 131 | 417 → 400 ms |
| Maximum bar label | 15 → 15 / 16 | 421 → 404 ms |
| Moving objects | 183 → 183 / 258 | 699 → 646 ms |
| Historical scan facts | 136 → 135 / 404 | 677 → 646 ms |

Equal totals do not mean identical answers: eight title grades and 22 video grades changed. Scan scores changed on 12 pages; the paired 95% interval for the difference was −2.1 to +1.6 percentage points. The new scan run had no truncations. Exact transcription remains unreliable. `next-titles.jsonl`, `next-bars.jsonl`, `next-motion.jsonl`, `next-scans.jsonl`.

**20:24–20:37 UTC, long inputs and integration.** Replayed all eight [long mixed prompts](#long-single-requests) and their immediate repeats on the new DFlash2 core. The request hashes matched, all 16 replies returned all five fields correctly, and all eight repeats reused the full prefix. Cold prefill improved by 8.8–13.2% across the eight lengths. At 979,868 tokens, prefill rose from 3,643 to 3,965 tok/s and time to first token fell from 270.23 to 248.40 s (21.83 s saved); immediate replay took 1.23 s. Lowest sampled MemAvailable: 48.11 GiB. All 23 direct, smart client and gateway probes passed on the release core. `next-long.jsonl`, `release-smoke.jsonl`.

### Production batch on the upgrade

**20:37–21:33 UTC.** Rebuilt with `scripts/prepare.sh` and `FLARE_PROFILE=dflash2-mxfp8 PARALLEL=8 DFLASH_IMAGE_SLOTS=2`. The distinct marker selected the signed 104-graph core. Preparation took about 45 minutes including a cold forward compile. The combined export/test job hit its wall-time limit during the first measurement; discarded those partial timings, restarted cleanly and ran all six repetitions. Compared 504 matched requests (four and eight clients) with the previous recipe's two-slot control. Both had 26,973,569,024 bytes of declared device storage before the runtime KV pool.

| Eight-client workload | Previous recipe | Updated recipe |
|---|---:|---:|
| Rotating media, req/s | 2.66 | 2.74 |
| Rotating media, p95 first token | 3.076 s | 2.891 s |
| Longer prompts plus media, output tok/s | 68.68 | 71.88 |
| Longer prompts plus media, p95 first token | 6.548 s | 5.708 s |
| Text only, output tok/s | 207.14 | 198.59 |

The small eight-client rate changes were within paired uncertainty. The earlier recipe passed 360/360 graded questions, the updated one 358/360; both misses were the same PDF table input, with completed replies. Lowest sampled MemAvailable fell from 56.58 to 52.45 GiB. `slot2-alt.jsonl`, `batch-clean.jsonl`.

On the same updated batch core, the documented `--clients 4 --kind video --reps 3` benchmark passed all **96/96** answers with no cache hits. Including CPU conversion, scene sampling achieved 3.86 vs 2.05 requests/s for uniform sampling; median first token was 738 vs 1,297 ms on these generated clips. `release-video.json`.

**21:45–21:48 UTC, release follow-ups.** Repeated the eight long document histories with `CONTEXT=1048576` on the new original-target core: 24/24 correct and 125 ms median follow-up first token. Repeated the authenticated bridge comparison: 54/54 correct with absent or invalid keys rejected. The optional 64 MiB cache reduced median follow-up first token from 150 to 71 ms for images, 177 to 73 ms for PDFs and 164 to 71 ms for clips. `release-revisit.jsonl`, `release-cached.jsonl`.

### Standard command verification

**21:48–21:53 UTC.** Ran `work/media/bin/python tools/bench.py --seed 8321` against each newly exported single-lane profile, restarting between profiles. Rates in tokens/s. Each prefill cell is one fresh prompt (zero cached tokens), decode is a median of five generations. This is a separate seed block and prompt-length schedule, not the six-length comparison above.

| Profile | 6,315 input | 12,606 input | 25,178 input | 50,320 input | Code decode | Chat decode |
|---|---:|---:|---:|---:|---:|---:|
| MTP | 5,831 | 6,214 | 6,382 | 6,340 | 80.0 | 63.4 |
| DFlash2 | 6,098 | 6,490 | 6,689 | 6,720 | 96.9 | 63.0 |
| DFlash2 MXFP8 | 5,976 | 6,298 | 6,396 | 6,387 | 105.9 | 70.2 |

Use original-target DFlash2 when prefill dominates, and test the MXFP8 target for generation-heavy requests. Changing the target can change answers. The five-request figures are sensitive to random variation. `standard-next-{mtp,dflash,mx}.log`.

**21:53–21:54 UTC.** Ran `tools/bench_streams.py http://127.0.0.1:18892 --streams 1,2,4,8 --sizes 8000,32000 --tokens 160 --reps 3 --seed 9001` on the updated eight-lane, two-vision-slot MXFP8 core. Each burst repeats a prompt and requested seed across clients. These median aggregate output rates include queueing and prefill; do not compare them to distinct-prompt results as if the workloads were the same.

| Clients | Repeated code tok/s | Repeated prose tok/s |
|---:|---:|---:|
| 1 | 107.4 | 75.8 |
| 2 | 163.1 | 120.6 |
| 4 | 241.7 | 206.4 |
| 8 | 411.0 | 289.3 |

At eight clients, code ran at 55.4 tok/s per request and prose at 38.2. Fresh 6,321- and 25,167-token prompts had median prefill rates of 6,085 and 6,447 tok/s. `standard-release-batch.log`.

**21:55–21:56 UTC.** Final fresh two-slot batch launch, `tools/bench_media.py --clients 4 --kind pdf --reps 1 --seed 10489`: 32/32 answers correct, no cache reuse. Automatic vs visual-only handling: 927 vs 4,246 ms median first token, 1,008 vs 3,136 median visual tokens and 2.09 vs 0.70 requests/s. These synthetic documents include simple text, so do not extrapolate this gap to scanned pages. `release-pdf.json`.

## What counts as a result

Measure end-to-end time including preprocessing, model prefill, first streamed text, actual tokens reported by the server, and exact-answer pass rates. Compare against matched requests with vision and verification enabled. Report hot reuse separately from first-pass work. Samples on other model variants are hypotheses, not local results. The [Qwen vision utilities](https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-utils/src/qwen_vl_utils/vision_process.py) illustrate aspect-preserving patch alignment, but this runtime uses [16×16 patches merged 2×2](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/helios/src/frontend/images/mod.rs#L38-L39), **not** the 28-pixel factor in older examples.

### Excluded comparisons

The 10:13 and 10:32–10:54 experimental DFlash2 exports inherited `DRAFTS=1` in a private harness. The signature and compatibility probes succeeded, but the recorded draft width was wrong for a seven-proposal comparison. `flare inspect` showed widths `[1,2]` rather than `[1,2,3,4,5,6,7,8]`; the first clue was 21 graphs loaded instead of 26 at the serving cap. Do **not** attribute the 56.1 vs 95.0 code tokens/s difference to the MXFP8 head. Exclude `orig-mxfp8` and `mx-mxfp8` from matched results. The repository's production export always requests seven proposals; the managed DFlash2, MXFP8 and eight-lane MXFP8 core metadata matched. From 11:17 onward require the prepared depth, width catalog, conversion scope, head, image slots and lane capacity to match the intended configuration in addition to the signature check.

## How to interpret these trials

- The [pinned renderer](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/helios/src/frontend/images/patches.rs#L33-L65) rounds both axes independently. The local 16-pixel patches, merged in pairs per axis, give graph boundaries at 64, 256, 1,024 and 4,096 **visual tokens**. A small change in dimensions can cost much more than the pixel count alone predicts.
- [vLLM's cache design](https://docs.vllm.ai/en/stable/design/prefix_caching/) distinguishes media content from the textual prefix and isolates cache namespaces. The local bridge stores only prepared attachments when explicitly enabled. This is separate from Flare's GPU prefix checkpoints, not a shared KV implementation.
- [MiaAI-Lab's GB10 project](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark) reports different scaling for code and prose at higher concurrency. It uses FP8 weights with TensorFold, not this checkpoint or runtime. It motivates testing both mixed content and multiple lanes, not assuming its figures apply. Likewise [the Spark serving guides](https://forums.developer.nvidia.com/t/nvidia-spark-local-inference-serving-guides-for-single-and-dual-dgx-spark/387486) discuss different models.
- The public text subsets come from [GSM8K](https://github.com/openai/grade-school-math), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) and [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval). [Selection, hashes and scoring](tools/academic_cases.py) are deterministic. There are 8/8/20 prompts respectively. Score only finished outputs; a truncation counts as a miss. These are smoke tests, not official benchmark scores.

## Matched serving controls

**10:56–11:35 UTC.** Eight streamed generations per row: repeated quicksort/sky prompts (256-token cap) then eight more varied algorithms/languages and explanatory or narrative prompts (512-token cap). `tools/bench.py` request settings, seed 4321 plus trial number, another 100 for varied prompts. Then six prompts from `bench.prose` (seeds 4821–4826; actual lengths 6,319–188,590 tokens) both cold and replayed, and the 36 public text probes (temperature 0.7, top-p 0.95, top-k 20, seeds 4521–4556). Single lane, native timings, thinking disabled. All 80 request IDs, seeds, input token counts and budgets matched across managed controls. This is a new panel, not a replacement for the historical five-run TensorFold comparison.

| Metric | DFlash2, original target | DFlash2, MXFP8 target |
|---|---:|---:|
| Code, median tok/s | 94.95 | 98.90 |
| Chat, median tok/s | 61.27 | 67.34 |
| Varied code, median tok/s | 103.33 | 106.30 |
| Varied prose, median tok/s | 53.82 | 56.96 |
| 188,590-token cold prefill, tok/s | 5,683 | 5,466 |
| First token, cold / exact replay | 33.409 / 0.227 s | 34.721 / 0.236 s |
| GSM8K / MATH-500 / IFEval passes | 8 / 8 / 17 | 8 / 7 / 15 |
| Truncated public answers | 1 | 4 |
| Lowest sampled host MemAvailable after a request | 58.04 GiB | 58.57 GiB |

Both long cold prompts reused 13 template tokens, replays reused all 188,590. Under a paired bootstrap of eight log speed ratios (2,000 resamples, seed 71), the 95% interval for MXFP8's varied-code improvement spanned −4.5% to +4.6%; varied prose was +3.8% to +8.8%. Do not infer a universal speedup or quality equivalence from this sample. `orig-nvfp4.jsonl`, `mx-nvfp4.jsonl`.

### Draft head, controlled rerun

**11:38–12:37 UTC.** Fresh exports with seven proposals and signed widths 1–8 confirmed for every candidate. Same 80-request protocol, verification cap seven rows and exponent 1.5. Original target: both arms freshly exported. Converted target: managed NVFP4 draft control vs freshly exported MXFP8 head. These are median decode tok/s; the last column is the sum of public passes, with truncations counted as misses.

| Target projections | Proposal head | Code | Chat | Varied code | Varied prose | 188,590-token prefill tok/s | Passes / 36 |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | NVFP4 | 97.14 | 60.79 | 101.31 | 51.88 | 5,639 | 31 |
| Original | MXFP8 | 90.57 | 61.27 | 98.35 | 50.76 | 5,570 | 29 |
| MXFP8 | NVFP4 | 98.90 | 67.34 | 106.30 | 56.96 | 5,466 | 30 |
| MXFP8 | MXFP8 | 98.43 | 68.27 | 107.05 | 58.36 | 5,370 | 31 |

**Keep the NVFP4 draft head.** No consistent win; the 95% paired interval for varied prose on the original target was −8.3% to −0.6% for MXFP8. On the converted target, all four decode intervals included zero. The original NVFP4 control itself scored 31 vs 33 in the previous run, illustrating sampling variability. `orig-nvfp4-7.jsonl`, `orig-mxfp8-7.jsonl`, `mx-nvfp4.jsonl`, `mx-mxfp8-7.jsonl`.

### Adaptive verification

**15:34–15:59 UTC.** With seven verification rows, lowering Flare's exponent from 1.5 to 0.5 increased median varied-code decode by 4.8% on the original target and 5.4% on the converted one. It **decreased** varied prose by 3.3% on the original target and repeated chat by 2.8% on MXFP8. This was a screening panel: 16 seeds starting at 14561 in each of four groups per setting. The metrics client initially negotiated JSON rather than Prometheus, so this panel supports timing comparisons, not acceptance estimates.

**16:40–17:03 UTC.** Retested on 16 different programming prompts spanning several languages and 16 new prose prompts. All arms generated 384 tokens per request; these are speed tests, not claims about correctness of generated programs. One active lane, same signed cores, same sampling per prompt and reverse order on the converted target. Read [Flare's Prometheus counters](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/docs/api.md#health-and-metrics) explicitly between requests.

| Target | Exponent / max rows | Code tok/s | Prose tok/s | Accepted / proposed, code | Accepted / proposed, prose |
|---|---|---:|---:|---:|---:|
| Original | 1.5 / 7 | 82.70 | 54.04 | 47.2% | 33.4% |
| Original | 0.5 / 7 | 84.16 | 52.02 | 39.4% | 18.5% |
| Original | 0.5 / 8 | 88.84 | 49.40 | 39.5% | 16.3% |
| MXFP8 | 1.5 / 7 | 95.01 | 59.56 | 49.2% | 28.2% |
| MXFP8 | 0.5 / 7 | 91.97 | 56.38 | 42.3% | 19.4% |
| MXFP8 | 0.5 / 8 | 92.07 | 55.05 | 36.7% | 17.8% |

Keep **1.5 / 7**. With more aggressive speculation the original target generated 3.67 rather than 3.19 code tokens per verification round, but rounds slowed from 26.48 to 24.83/s. On prose the extra proposals rarely paid for themselves, and on the faster MXFP8 control neither alternative won. `orig-a*.jsonl`, `mx-a*.jsonl`, `orig-new*.jsonl`, `mx-new*.jsonl`.

### Activation precision and scale storage

**17:16–18:07 UTC.** Two additional signed exports, one option changed per target. Checked the recorded flags and matched all 80 control inputs per option.

- **`--native-dense-activations`** on MXFP8: varied code improved from 106.30 to 114.19 tok/s in the initial sample but the paired interval included zero. On 16 independent programming prompts it was 94.97 vs 95.01 tok/s; independent prose regressed from 59.56 to 56.18 tok/s. At 188,590 prompt tokens, prefill fell from 5,466 to 5,410 tok/s. Public text checks: 31/36 vs 30/36. Prefer automatic selection. `dense-activation.jsonl`, `native-independent.jsonl`.
- **`--expert-scale-compression csf`** on original precision: signed device allocation fell by exactly 902 MiB (3.4%), from 27,487,371,264 to 26,541,555,712 bytes. Cold median prefill across six lengths dropped from 5,953 to 5,732 tok/s; all four paired decode speed intervals included zero. Public checks: 32/36 vs 31/36. A memory trade-off, not a speed default. `compressed-scales.jsonl`.

## Multi-turn media

**11:35 UTC.** A fresh authenticated gateway on each arm, same DFlash2 server, one initial turn and eight follow-ups per medium, previous messages retained. Both arms answered all 27 questions correctly. Measured median follow-up time to first token from the caller, **including** upstream credential checking on every request. Both arms returned 401 to missing and incorrect credentials. Only the record tag differed between arms to keep their GPU prefixes distinct.

| Repeated attachment | No conversion cache | `--cache-mib 64` | GPU tokens reused / sent across follow-ups, both arms |
|---|---:|---:|---:|
| PNG | 147 ms | 70 ms | 2,120 / 2,336 |
| Two-page text PDF | 168 ms | 74 ms | 1,764 / 2,012 |
| WebM | 158 ms | 71 ms | 3,440 / 3,656 |

Prepared-attachment reuse saves local conversion time, not generation work. It is optional and retains content, so it is off by default. No first-turn gain is assumed. `auth-paired.jsonl`.

## Page and frame preprocessing

**11:36–11:38 UTC.** Reran the original 12 `old_scans` documents in the same mode order, matching source hashes and request settings. Grid-aware sizing avoided nine jumps to the largest graph; automatic mode used a median 999 rather than 1,036 visual tokens. Median end-to-end first token improved from 921 to 647 ms (−29.8%), including a preparation change from 203 to 162 ms. The automatic score moved from 35 to 36 of 52. The high-detail reference moved from 36 to 34 despite an unchanged 3,072-token median, so a one-question change is not evidence of better recognition. Neither arm truncated or reused tokens. `olm-pdf-cal.jsonl`, `olm-pdf-grid.jsonl`.

Separately tested reusing a PyAV `VideoReformatter` across a clip instead of calling `frame.to_image` for each preview. All thumbnail bytes matched, but over eight alternating pairs per clip, CPU time ratios were 0.995–1.006 across static 720p, cuts at 1080p, motion, variable timing and 4K. No extra scaler state was added. `swscale-pairs.jsonl`.

**11:48 UTC, codec checks.** All seven generated 2 s clips preserved the red → green → blue sequence in the isolated converter: H.264/MP4, HEVC/MOV, VP8/WebM, VP9/WebM, AV1/MP4, MPEG-4 Part 2/MKV and MJPEG/MOV. Verified the 12 source frames per clip before scoring. Discarded an initial AV1 fixture whose fast encoder had itself replaced the four green frames with red; both full decoding and the bridge saw only two colors. The corrected all-intra AV1 input had all three. This tests those encodings, not every possible codec profile, brand, bitrate or duration. `codec-matrix-2.jsonl`.

### Motion sampling

**12:37–12:45 UTC.** Calibrated on the 110 descriptive questions from CLEVRER validation scenes 10000–10009. Exact one-word or integer answers, case-insensitive, optionally ending in a period. Include the valid response vocabulary for the question type, not its answer. Matched seeds, rotated order, 24-token cap, no cached tokens, no truncation. Eight change-ranked frames gave 80/110 (690 ms median end-to-end first token); eight uniform samples 86/110 (705 ms); four change-ranked frames 74/110 (477 ms); eight low-detail change-ranked frames 80/110 (541 ms). Lowering the frame count is not a free optimization.

The strongest changes sometimes clustered into a short interval. Across ten calibration clips, the median **largest gap** between samples was 2,180 ms, and the worst gap was 3,440 ms. When the cut list is saturated, distribute samples over presentation time, retaining pronounced transitions in each interval. Both gaps became 760 ms. Sparse changes still keep brief events and returning scenes. Also avoid keeping an unusable prefix for uniform sampling of long inputs. Rechecked seven codec sequences and 37 focused tests, including a one-frame cut during continuous motion. `clevrer-cal.jsonl`, `scene-profiles.jsonl`, `codec-matrix-motion.jsonl`.

**12:59 UTC, idle host.** Six alternating pairs on one CPU (core 7), measured in fresh restricted processes with no inference or GPU export running. Scene conversion of five 1080p cuts took 324 vs 491 ms, and five 4K cuts 392 vs 594 ms, with byte-identical timestamps and pixels. The output changed intentionally for the two continuous-motion clips. Summing per-clip medians across seven clips, scene sampling took 1.751 vs 2.304 s; uniform took 2.304 vs 2.299 s. The initial attempt cached a useless prefix of long uniform clips, costing up to 7.6%; the final code skips that cache when the decoder's size hint makes it unhelpful. `paired-idle.jsonl`, `paired-motion-idle.jsonl`.

**13:19–13:32 UTC, held-out motion.** The other 24 scenes (10010–10033), 258 questions per arm. Rotated order, zero cached tokens, all replies finished. Time includes conversion. The old arm is the original two-pass sampler with the same event-driven worker interface as the revision.

| Sampling policy, up to eight frames | Correct / 258 | Median visual tokens | Median preparation | Median first token |
|---|---:|---:|---:|---:|
| Original change ranking | 178 | 1,200 | 287 ms | 783 ms |
| Revised scene sampling | 183 | 1,200 | 202 ms | 699 ms |
| Uniform | 182 | 1,200 | 199 ms | 700 ms |
| Revised scene, low detail | 168 | 560 | 203 ms | 549 ms |

For 20 of the 24 continuously moving clips, scene and uniform sampling supplied identical inputs. The 95% interval for the accuracy difference between revised and original sampling was −3.2 to +7.6 percentage points (3,000 paired resamples of **whole scenes**, seed 1731). The corresponding low-detail penalty was 1.9–9.7 points. Keep the eight-frame automatic detail setting. The revision was faster than the earlier implementation, not demonstrably more accurate than uniform. This is a subset of short synthetic video QA, not evidence of robust real-world tracking. `clevrer-blind.jsonl`.

## Held-out images and PDFs

**13:32–13:57 UTC.** Original-precision DFlash2 single lane. All comparisons used new leading tags, rotating detail order, and zero reused input tokens. [Hugging Face's Qwen4 overview](https://huggingface.co/blog/qwen4) describes a model with native paired video frames; the [Flare Qwen image frontend](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/helios/src/frontend/images/qwen.rs#L81-L97) rejects video placeholders. None of these results use native video tokens.

**Charts.** 131 remaining non-overlapping titles from NVIDIA shard 00000 plus 16 maximum-category questions from shard 00001. The latter use the first 2,300 entries of the first 96 MiB (prefix SHA-256 `0fcba0f1e471a484a26ac3de3234f050ed20f0ca90eae3dc7bdb3a4e038a8e01`), single-series bar charts with 3–20 distinct short Latin-script labels, nonnegative decimal values and a winning margin over 10% of the maximum. Exact answers after Unicode NFKC, case and whitespace normalization and trimming surrounding punctuation. No truncated replies. `title-blind.jsonl`, `bars-blind.jsonl`.

| Image detail | Correct titles / 131 | Correct maxima / 16 | Median visual tokens | Median first token | Total time, 147 requests |
|---|---:|---:|---:|---:|---:|
| Low | 78 | 10 | 252 | 248 ms | 59.3 s |
| Auto | 86 | 15 | 713 | 417 ms | 82.8 s |
| High | 86 | 16 | 713 | 415 ms | 92.9 s |

Higher limits only affect larger inputs; equal medians do not imply the same overall cost. Automatic detail is a good starting point. Use high for fine labels, and verify the answer against the original.

**Historical scans.** All 86 remaining files in `old_scans`, pages 13–99 except 66, which is absent from the dataset. Prompt: “Transcribe every word of this page in reading order as plain text. Do not summarize. Do not add comments.” Each question checks presence of a normalized source string or relative order of two strings; count only what was actually returned. 3,072 output tokens allowed.

| PDF mode | Checks passed / 404 | Median visual tokens | Median first token | Median total | Truncated / 86 |
|---|---:|---:|---:|---:|---:|
| Auto | 136 | 1,010 | 677 ms | 3.75 s | 1 |
| Visual | 161 | 3,200 | 1,764 ms | 5.07 s | 0 |

**Do not rely on either mode for unattended exact transcription.** Visual gained 6.2 percentage points (95% paired document bootstrap 2.4–10.2 points, 4,000 resamples, seed 345). It improved 22 pages, tied 59 and regressed on five. The one truncated auto response contained its one checked fact. These numbers omit fuzzy matching, absent-text checks and other official tests, and cannot be compared directly with the [published benchmark](https://github.com/allenai/olmocr/blob/main/olmocr/bench/README.md). `olm-blind.jsonl`.

### Text PDF lookup

**18:07–18:10 UTC.** Generated 32 distinct 16-page registers, 40 rows per page, one or two reference IDs per query. Matched source hashes and questions, alternating arm order, one DFlash2 lane. Compare full simple-text extraction, the smart client's lexical selector with a 4,096-character target, and explicit `--pages` using a known page index. The selective arm included local citation verification. All requested identifiers were present in every input; the model still missed some answers.

| Method | Correct / 32 | Median prompt tokens | Median first token including preparation |
|---|---:|---:|---:|
| All pages | 28 | 19,119.5 | 3.381 s |
| Select excerpts | 29 | 1,854 | 0.487 s |
| Known pages only | 31 | 1,267.5 | 0.457 s |

The selector did not fall back on this exact-ID workload. Do not assume these savings on scans, summaries or vague questions. A separate regression found history-dependent resolution in the PDF page cache: a page first seen in a 16-page batch stayed at 761×985 when requested alone. The cache now distinguishes render budgets. Both modes returned byte-identical results to a fresh session across 12 overlapping selections, including a subsequent 1582×2048 visual render. `record-retrieval.jsonl`.

## Concurrent image slots

**12:43–13:19 UTC.** The [Qwen4 recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/58c86ad8f931b2b603a00323cc8a009b7f67c981/docs/models/qwen38.md) reserves 80 MiB per vision slot. Compare one vs four such slots on eight-lane MXFP8 DFlash2, 262,144 shared KV tokens. One slot limits how many **requests** containing images can run, not the number of pictures in one request. Six repetitions at 1/2/4/8 clients, randomized burst order (base seed 7912), 630 requests per core. All input hashes, seeds, prompt, visual and cached token counts matched per lane; never over 13 cached tokens. Both arms passed 450/450 graded synthetic media questions. Text streams are load generators, not graded answers.

Eight clients, server-ready inputs, median burst throughput and pooled p95 first-token time. Media rates count completed requests per second; rates with text count output tokens per second. These isolate the serving engine and **exclude** local conversion.

| Workload | 1 slot | 4 slots | p95 TTFT, 1 → 4 slots |
|---|---:|---:|---:|
| Stills, req/s | 2.54 | 2.69 | 3.10 → 2.85 s |
| Sampled clips, req/s | 3.15 | 3.42 | 2.49 → 2.28 s |
| Rendered PDF pages, req/s | 1.81 | 2.01 | 4.37 → 3.85 s |
| Rotating media, req/s | 2.45 | 2.62 | 3.41 → 3.12 s |
| Text plus media, tok/s | 124.55 | 132.23 | 3.29 → 2.56 s |
| Longer prompts plus media, tok/s | 67.47 | 68.73 | 7.05 → 6.37 s |
| Text only, tok/s | 207.76 | 212.06 | 1.19 → 1.46 s |

Four slots improved eight-client media throughput by 5.8–11.1%. Paired 95% bootstrap intervals for the four media-only rates excluded zero; text-only and both mixed token-rate intervals did not. At four clients the mixed median actually fell 6.6%. Minimum sampled MemAvailable was 56.90 vs 56.35 GiB. Neither the small sample nor this run order establishes a text-only benefit. `slot1-bursts.jsonl`, `slot4-bursts.jsonl`.

### Replication and capacity choice

**14:32–14:59 UTC.** Four signed eight-lane MXFP8 cores run in reverse slot order (8, 4, 2, 1) on a new seed block starting at 9308. Per core: six bursts per workload at four and eight clients, 504 requests, 360 graded. Verified matching input hashes, counts and seeds. The table reports eight-client medians except for the grade totals.

| Vision slots | Stills req/s | Clips req/s | Rendered PDFs req/s | Rotating media req/s | Rotating media p95 first token | Text tok/s | Graded passes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.441 | 3.206 | 1.821 | 2.409 | 3.551 s | 208.46 | 360/360 |
| 2 | 2.645 | 3.326 | 2.048 | 2.664 | 3.076 s | 207.14 | 360/360 |
| 4 | 2.638 | 3.379 | 2.022 | 2.717 | 3.208 s | 199.44 | 357/360 |
| 8 | 2.662 | 3.456 | 2.079 | 2.702 | 3.138 s | 200.04 | 356/360 |

**Start with two slots for mixed deployments.** It raised rotating-media throughput by 10.6% with one extra buffer, and improved all four media-only rates. The 95% paired interval for text-only throughput included zero (−2.5% to +2.3%). Four slots had the highest rotating-media rate but also reduced text throughput 4.3% in this run. The seven graded misses at larger capacities were OCR codes and PDF table fields, not request failures. Stochastic generation prevents attributing all differences to slot count. The one-slot export remains selectable with `DFLASH_IMAGE_SLOTS=1`. `slot{1,2,4,8}-alt.jsonl`.

**14:59–15:02 UTC.** On the 12 calibration scans in visual mode, an instruction to copy literal columns and formatting scored 26/52, a paragraph/block instruction scored 35/52 and the base plain-text request scored 33/52. No truncations. The small difference for the block variant is within the observed variation of the base prompt. The client does not rewrite a user's question. `ocr-phrasing.jsonl`.

### Real launcher, end-to-end client bursts

**15:02–15:34 UTC.** The production `scripts/prepare.sh` path exported an original-target DFlash2 batch core with four slots in a separate state directory. Verified the signed profile, widths 1–8, NVFP4 draft head and the distinct `core-dflash2-batch-images4.path` record. The launcher used the record without `FLARE_CORE`. Forty-one preparation and lifecycle tests passed. Serving this eight-lane core with only two active lanes also passed 48/48 client probes.

Unlike the earlier server-only tests, this includes concurrent CPU conversions and full replies. Both original-target cores completed 512 requests each. Per arm, **509/512 exact answers** passed. Both benchmark commands returned quality status 1: three missed OCR values each, no transport or truncation errors. All input hashes, seeds, prompt and image counts matched, and all cached token counts were zero.

| Per-request default | 1 slot, req/s | 4 slots, req/s | Throughput change | Median first token, 1 → 4 slots |
|---|---:|---:|---:|---:|
| Automatic image | 2.571 | 3.001 | +16.7% | 1.828 → 1.628 s |
| Scene-sampled video | 3.584 | 4.299 | +19.9% | 1.344 → 1.223 s |
| Automatic PDF | 1.801 | 2.008 | +11.5% | 1.687 → 1.666 s |

Higher throughput can still increase per-request latency: visual-only PDF rendering improved from 0.654 to 0.688 requests/s but median first token rose from 8.085 to 8.578 s. For each `DFLASH_IMAGE_SLOTS=1` or `4`, prepare and start a fresh `FLARE_PROFILE=dflash2 PARALLEL=8` server as in the README, then run:

```bash
work/media/bin/python tools/bench_media.py --clients 8 --reps 2 --seed 8271 --receipt work/managed-slots4.json
```

Change the receipt name per arm. The tool generates distinct inputs per lane and reports median burst rates, not the reciprocal of median latency. `managed-slots1.json`, `managed-slots4.json`, `managed-two-lanes.json`.

### Requests arriving during generation

**17:03–17:15 UTC.** On the two-vision-slot MXFP8 batch core, alternated eight 1,536-token streams running alone and eight with six short arrivals per stream. Short requests started after at least 0.8 s of stream progress and after the preceding short request finished. Identical seeds, prompts and category order per arm; the short media inputs were preconverted. The long streams exercised code, JSON and prose. Each arm served **48/48 correct replies before the active stream ended**. This does not exclude rarer stalls.

| Scheduler | Text median TTFT | Still median | Clip median | PDF median | Short-request p95 | Long stream tok/s with probes | Largest streamed-text gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced | 140 ms | 483 ms | 302 ms | 719 ms | 768 ms | 70.43 | 349 ms |
| Throughput | 164 ms | 386 ms | 264 ms | 512 ms | 527 ms | 70.27 | 500 ms |

Throughput scheduling improved visual first-token latency in this test but hurt short text and increased the worst interruption to the active stream. Leave the balanced scheduler in place. The longest gaps without short arrivals were 48 and 47 ms, respectively. `arrival-balanced.jsonl`, `arrival-throughput.jsonl`.

## Long document histories and shared KV

**15:59–16:13 UTC.** Eight independent chat histories on one original-target DFlash2 lane. Each first turn contained a generated three-page document, synthetic prose with a folder number in the middle, and a picture. The eight initial requests totaled 518,380 tokens. Asked for the folder number, page-two code and leftmost color on successive turns, preserving each original message and the same reference answers. The second round followed the original order and the third reversed it. Verified source hashes and prompt counts across all 96 replies; **24/24 exact answers per configuration**. No disk prefix cache. Prepared attachments are not part of these timings.

| Shared KV limit | Extra host prefix cache | GPU KV allocation | Initial 8 requests | Tokens reused on 16 follow-ups / 1,037,465 | Median follow-up TTFT | Total follow-up time | Min sampled MemAvailable |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 262,144 | 0 | 2.7 GiB | 88.40 s | 194,656 | 11.043 s | 145.99 s | 57.90 GiB |
| 262,144 | 8 GiB | 2.7 GiB | 88.46 s | 972,171 | 0.223 s | 16.11 s | 50.78 GiB |
| 524,288 | 0 | 5.4 GiB | 88.84 s | 453,804 | 11.098 s | 103.07 s | 55.18 GiB |
| 1,048,576 | 0 | 10.7 GiB | 88.49 s | 1,037,097 | 0.125 s | 3.60 s | 49.66 GiB |

A larger KV pool did not speed up cold inference. It kept **this working set** hot. A limit just above the nominal token total was insufficient. Even the 8 GiB host retention arm had a worst-case 11.19 s first token. For long-lived repeated histories, prefer a larger `CONTEXT` if the memory budget allows it. This setting is not a guarantee that all prefixes survive or that million-token questions will be answered correctly. `revisit-{stock,host8,halfm,1m}.jsonl`.

### Long single requests

**16:13–16:40 UTC.** Same `CONTEXT=1048576` on both DFlash2 targets. Each synthetic request combined a three-page document at the start, codes at approximately 5%, 51% and 94.5% of random prose, a picture at the end, and a question requiring all three codes in a different order, the second page's identifier and the leftmost shape's color. Requested 96 output tokens, temperature 0.7, top-p 0.95, top-k 20, seed 72295 plus row index. Matched request hashes and token counts. Each measurement is a single observation; first-token times start at HTTP dispatch.

| Actual prompt tokens | Original prefill tok/s | MXFP8 prefill tok/s | Original first token | MXFP8 first token |
|---:|---:|---:|---:|---:|
| 16,471 | 5,865 | 5,673 | 2.83 s | 2.93 s |
| 64,406 | 5,982 | 5,720 | 10.83 s | 11.34 s |
| 128,392 | 5,696 | 5,484 | 22.67 s | 23.54 s |
| 250,248 | 5,313 | 5,202 | 47.40 s | 48.43 s |
| 400,079 | 4,864 | 4,736 | 82.70 s | 84.98 s |
| 512,182 | 4,607 | 4,453 | 111.82 s | 115.66 s |
| 767,942 | 4,021 | 3,909 | 191.92 s | 197.45 s |
| 979,868 | 3,643 | 3,546 | 270.23 s | 277.62 s |

All 16 cold responses and 16 immediate replays returned all five fields correctly. Cold reuse never exceeded 13 tokens. Every replay reused the full prefix; the largest replay took 1.27 s vs 1.21 s to first token. Minimum observed available host memory was 49.57 vs 50.20 GiB. Both targets reached a sampled GPU temperature of 80 °C. This is a retrieval check on eight distinct synthetic inputs, not a claim of general million-token reasoning. `long-mixed-original.jsonl`, `long-mixed-mx.jsonl`.

## Upstream watch

**12:04 UTC.** New or updated proposals, not changes pulled into this deployment:

- [Helios issue 1112](https://github.com/NVIDIA/hyperflare-inference/issues/1112) and [PR 1113](https://github.com/NVIDIA/hyperflare-inference/pull/1113) describe short prefill waiting behind fast decode. Simultaneous bursts cannot identify that failure mode. Test staggered arrivals, recording whether short replies begin before the active decode ends.
- [GB10 Engram reader sleep, PR 1129](https://github.com/NVIDIA/hyperflare-inference/pull/1129) reports energy savings on a three-node DeepSeek configuration with disk-backed tables. That is not a throughput measurement for this single Spark with resident tables. Do not apply an unmerged waiting primitive or infer system energy from a GPU-only sensor.
- [Recipe PR 214](https://github.com/local-inference-lab/hyperflare-recipes/pull/214) proposes SM121 L2-ring prefill and grouped sparse attention. Its published export uses 8,192-token chunks without speculative decoding. Not a drop-in speed estimate for DFlash2. [Recipe PR 165](https://github.com/local-inference-lab/hyperflare-recipes/pull/165) concerns other Spark checkpoint formats. Neither was in the baseline; the later update to PR 214 is recorded below.

**18:03 UTC update.** [Recipe PR 214 merged](https://github.com/local-inference-lab/hyperflare-recipes/commit/5a1ca6bee48c90defa069d3fa1f6174e891640fc) at 17:59 UTC. The verified merge covers [34 commits since the baseline](https://github.com/local-inference-lab/hyperflare-recipes/compare/58c86ad8f931b2b603a00323cc8a009b7f67c981...5a1ca6bee48c90defa069d3fa1f6174e891640fc), including changes to GDN state recovery, draft sampling and an optional [Tether drafter](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-Tether/tree/c394ae253056d411d9d504c40720f21747ad2074). Any measured change belongs to the whole recipe revision, not necessarily to one kernel. [H2D batching](https://github.com/NVIDIA/hyperflare-inference/pull/1124) targets offload, and [new FlashInfer chunk groups](https://github.com/local-inference-lab/flashinfer/pull/527) concern other execution bands. Leave Flare, Ignition, FlashInfer, the model, existing DFlash2 revision and the lock unchanged to isolate the recipe.

**18:04–18:08 UTC qualification.** Matched the published recipe tree (`a7d698842b8ad0719584750c8311713c1ef84289`), applied the existing patch, reproduced the frozen exporter in a separate environment and compared all 91 package names and versions with the original. The installed candidate's 480 Python modules matched its patched source. `scripts/check-recipe.py` passed both numeric tests. Six SM121 CPU checks passed; six device checks were explicitly skipped in that CPU run. `uv pip check` reports the **same pre-existing** `nvidia-cusparselt-cu13` 0.8.1 `manylinux2014_sbsa` platform-tag incompatibility on both exporter environments. The separate media environment passed `uv pip check`. These are independent from core verification.

### Assessing the new recipe on GB10

Reproduction environment: driver 580.196.07, `nvcc` build 13.0.88-series toolkit (compiler build 36424714), Python 3.12.16, PyTorch 2.14.1+cu132, Triton 3.8.0. The [benchmark lock](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/529366aa6ad6cb959b492bfcbf774060a2275596/requirements/uv.lock) had SHA-256 `40c81a4880d5e8f0678c33981cfa10759872d42c4c674f7e76639418c30880c9`. The [current installer](tools/toolchain.py) adds hashes for isolated build dependencies without changing the locked runtime packages.

**18:10–19:02 UTC, previous-pin MTP control.** Exported an eight-lane, four-image-slot MTP core. Against four-slot MXFP8 DFlash2 with the same 504 inputs, both scored 357/360. At eight clients, MTP vs DFlash2 gave 181.44 vs 199.44 text tok/s, 114.97 vs 128.70 mixed tok/s, 2.59 vs 2.72 rotating-media requests/s and 70.28 vs 56.44 GiB minimum sampled MemAvailable. This compares deployments, not just the draft algorithm: MTP uses disk-backed embedding delivery. The separate MTP staggered test's job limit expired during its last long control. Excluded that partial run and released the managed test service. The complete rerun at 21:33–21:40 finished all 16 long streams and all 48 short responses were correct and started before the active stream ended. Median short first token: 253 ms; maximum: 808 ms. Aggregate long decoding was 68.33 tok/s alone and 63.79 with probes. `mtp8-bursts.jsonl`, `mtp8-arrivals-retest.jsonl`.

**19:02–19:06 UTC, attention padding.** The merged recipe passed 91 existing attention and GDN recovery cases. A separate device check supplied the same live keys/values and changed only **unused** FP8 V-cache entries from zero to NaN. The last four query rows changed to non-finite values for all eight cases (BF16 and MXFP8 outputs × starting positions 2200–2203). The four-row sparse attention step masked scores but still loaded values beyond the last live query; zero times NaN is NaN. No claim that a real user's cache contained such values.

The [local tail-mask patch](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/b3be7d0e4719002b62db2ca06085880ae69a81cb/patches/hyperflare-qwen4-kv-tail.patch) bounds the actual loads. Extended the upstream 2,048-row reference test with NaN padding and confirmed it failed on the unmodified kernel at `torch.isfinite`. With the fix, all 91 checks passed including the extended regression, and all eight independent comparisons were identical with zero non-finite elements. Checks: `tests/components/test_sm121_fp8_sparse_attn_cuda.py`, `tests/recipes/test_qwen38_gdn_recovery_cuda.py` with `FLARE_RUN_CUDA_TESTS=1 CUDA_VISIBLE_DEVICES=0` on the GB10. `first-gpu214.log`, `tail-without-fix.log`, `fixed-gpu214.log`, `fixed-gpu214-tail.log`.

### Checks and remaining limits

- `scripts/check-offline.sh` with the media Python on `PATH`: exit 0, 830 tests, seven skips (three optional dataset cases, two requiring trusted sandbox images, a pinned embedding model and frozen qualification inputs). The standalone benchmark-statistics checks passed. No generated answers were executed.
- `python -B -m unittest test_document_input test_pdf_worker test_media_input test_video_worker test_smart_client test_policy_workflows test_pdfcheck test_media_cases test_media_gateway test_bench_media` from `tools/` in the media environment: 91 passed, no skips. `uv pip check --python work/media/bin/python` passed.
- Applied both patches to a clean, independent checkout of the selected recipe, compared its 480 Python sources against the installed candidate and ran `python -B scripts/check-recipe.py <recipe-checkout>`: two passed. Parsed the workflow YAML and checked all five shell steps with `bash -n`; hosted CI was not triggered.
- The [Tether v4 model](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-Tether/tree/c394ae253056d411d9d504c40720f21747ad2074) is an alternative that reads the target's own attention and recurrent state. Verified the published safetensors hash, 143 tensors and 520,429,600 parameters. Its published target differs from Unbound. It was not used for inference or added to the deployment. There is no Tether speed claim.

## Experiment log (UTC)

- **09:57 — inventory.** Native [Hyperflare API](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/docs/api.md#L500-L510) documents inline PNG, JPEG, static WebP and still GIF. The [Unbound checkpoint](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/2925ce097da1f7840a408eb57cc64f5460ef07f2) is tagged image-text-to-text. The signed core reports one vision slot, 256/1,024/4,096/16,384-patch graphs and a 16,384-token image feature window. A video token in the tokenizer is not proof of an HTTP video decoder. The legacy PDF worker requires a TensorFold Docker image; that is not a working native Hyperflare installation path.
- **09:58 — version check.** The [one upstream runtime change since the pin](https://github.com/NVIDIA/hyperflare-inference/compare/15547d84c9c1b04e965df2614c223a0ed7325a37...c9c0c36410adef787062a47f178e0089035dab3e) affects interactive inspection, not inference. The public [recipes](https://github.com/local-inference-lab/hyperflare-recipes/tree/58c86ad8f931b2b603a00323cc8a009b7f67c981) and [FlashInfer fork](https://github.com/local-inference-lab/flashinfer/tree/03328b4a663864ef233962fa633f28043ef5acdd) were still at the installed revisions. Keep the deployed pins for controlled comparisons.
- **10:00 — native probe, DFlash2, one lane.** A 480×240 fixture was correctly described as a red circle and blue square from PNG, JPEG, WebP and nonanimated GIF (120 image tokens). Two images preserved their order (240 image tokens). The GIF had a full prefix hit, so its latency is not an independent decoder result. Identical API route and model, valid inline PDF and WebM: both HTTP 400, “Unexpected item type in content.” Use page/frame conversion before inference, not a fabricated server capability. Receipt: `native.jsonl`.
- **10:03 — research decisions.** The [pinned RadixArk model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) specifies seven proposals and an anchor. Its GB300 acceptance numbers are not GB10 throughput. [GB10 issue #288](https://github.com/NVIDIA/hyperflare-inference/issues/288) suggests separating warm and cold workloads and testing a different draft head and verification exponent. That run uses Qwen3.8, not this Qwen4 checkpoint. [Hybrid Spark](https://github.com/MhaWay/Qwen4-Hybrid-Spark) uses a different vLLM stack; do not transplant its kernels or claim its results. The [pinned FlashInfer fork](https://github.com/local-inference-lab/flashinfer/commit/3146cbb8e2db534cc88c4ec80b97bbc8c5d6bef4) already incorporates SM121 prefill tuning.
- **10:04 — media design.** [Hugging Face multimodal templates](https://huggingface.co/docs/transformers/en/chat_templating_multimodal) distinguish raw videos from lists of decoded frames. [ViKey](https://openaccess.thecvf.com/content/CVPR2026/papers/Lee_ViKey_Enhancing_Temporal_Understanding_in_Videos_via_Visual_Prompting_CVPR_2026_paper.pdf) motivates checking temporal order and redundancy; compare scene sampling against uniform sampling, including brief events. Use [olmOCR-Bench's fact-checking idea](https://github.com/allenai/olmocr/blob/main/olmocr/bench/README.md) for synthetic PDFs, not a claim of performance on that dataset. Choose [PyAV](https://pyav.basswood-io.com/docs/stable/) and [PDFium](https://pypdfium2.readthedocs.io/en/stable/) for in-memory decoding. Official PyPI release metadata listed Linux ARM64 wheels and no known Python advisories for the three pinned releases at the time of review; this is not a guarantee about bundled codec libraries.
- **10:07–10:25 — clean exports.** The first isolated configuration produced a different development signer and was correctly rejected, never approved or run. Ignition keeps its development identity [beside its configuration](https://github.com/NVIDIA/hyperflare-inference/blob/15547d84c9c1b04e965df2614c223a0ed7325a37/docs/cli-design.md#signing-and-local-development). With the existing local signer and separate empty caches, both MTP and DFlash2 exported from verified Unbound shards in the Pillow 13 environment without Accelerate. Both passed signature and weight verification, arithmetic, streamed text, image and converted WebM order checks. No trust-store edits. `mtp-smoke.json`, `dflash-smoke.json`.
- **10:24–10:25 — chart calibration.** Source: NVIDIA [Synthetic Charts V1](https://huggingface.co/datasets/nvidia/Synthetic-Charts-V1/tree/9f1db4f54d230fbc19ca3da178692bad15a3dcf9), CC BY 4.0, training split. Streamed the first 24 MiB of shard 00000, read the first 520 tar entries as data only. Used the first 24 eligible non-overlapping short Latin-script titles and 13 simple single-series bar charts with a unique positive maximum separated from the runner-up by more than 10% of the maximum. Match normalized title or category, not numeric tolerance. `auto` got 29/37, `low` 26/37, `high` 28/37. Low detail cut maximum-category median time to first token from 554 to 281 ms but lost five of 13 labels. Do not default to low detail. `chart-calibration.jsonl`.
- **10:26–10:28 — integration.** All 23 local CLI, smart client, bridge and mixed-request probes passed on one DFlash2 lane. This includes inline page and video conversion in a streaming request. Native still handling, document conversion and frame sampling are distinct paths. No audio was sent. `e2e-1.jsonl`.
- **10:28 — initial matched synthetic run.** Three seeds starting at 6131, four fixtures per medium, max 96 output tokens, requested temperature 0.7/top-p 0.95/top-k 20. Leading sample IDs discourage full-prefix hits. DFlash2 single lane. Scene samples: 12/12 correct vs uniform 12/12, median visual tokens 360 vs 960 and end-to-end first token 309 vs 593 ms. Automatic PDF routing: 12/12 vs visual 12/12, 1,008 vs 3,136 visual tokens, 597 vs 1,590 ms. Three-page simple-text case: 234 vs 4,173 ms. Native, low and automatic stills scored 12/12; high scored 11/12 (one strict OCR failure). Auto reduced the 2560×1440 shape task from 1,580 to 641 ms but added overhead to smaller images. The quality gate reported the miss rather than suppressing it. `media-base.json`.
- **10:29–10:31 — public scans.** [Allen Institute for AI, olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench/tree/54a96a6fb6a2bd3b297e59869491db4d3625b711), ODC-By: `old_scans/1.pdf` through `12.pdf`, Library of Congress pages. Scored 28 verified presence and 24 ordering annotations by exact normalized substring/in-order matching, excluding absence checks and fuzzy matching. This is a custom subset, **not** the official score. Auto: 35/52, 1,036 median visual tokens, 921 ms median to first token. Visual: 36/52, 3,072 tokens, 1,698 ms. No truncated replies or reused tokens. Keep a high-detail override for scans. `olm-pdf-cal.jsonl`.
- **10:30–10:37 — local conversion.** Paired eight-run medians for pipe/polling vs anonymous buffers and a pidfd: small PNG 115/96 ms; 1440p PNG 165/157 ms; motion MP4 166/125 ms; simple PDF 165/118 ms; raster PDF 166/136 ms. Decoder output hashes matched for every pair. The video worker can now retain up to 64 MiB of candidate frames in addition to the active decoder, avoiding a second pass for sparse cuts or short clips. Seven clips × two samplers × six alternating pairs returned byte-identical outputs. Timing while exporting on the same unified-memory system was noisy, including regressions. Do not treat these as isolated GPU speedups. `spawn-1.jsonl`, `paired-decode.jsonl`.
- **10:39–10:47 — independent data.** [CLEVRER](https://clevrer.csail.mit.edu/) synthetic moving objects: [Hugging Face packaging](https://huggingface.co/datasets/ghomasHudson/clevrer/tree/324af9c45880f1d6f69757c6eb93535dc3d881f8), first descriptive validation shard, SHA-256 `1eaeacde2418bc8ed80f8afbd2382470031ca15f32fccca47d5b00132ebf5b02`. Read 368 questions on 34 five-second scenes. Separation of question type from motion matters: count, existence, shape, color and material are not general long-video reasoning. Also verified all 98 public `old_scans` PDF hashes; exclude the first 12 from subsequent holdout scores. No dataset code or media is bundled. [FastVID](https://openreview.net/forum?id=2xS4VtpApy) prunes visual representations inside a model. This bridge can reduce input frames but does **not** implement that technique.
- **10:44–10:48 — input compatibility.** Generated clips with MP4/AAC, MOV/PCM, WebM/Opus and MKV/Opus each yielded two ordered visual samples and no audio. A multi-picture JPEG failed in the first decoder. Explicitly handle its primary photograph as a still and keep animation rejection for GIF, WebP and PNG. Correct orientation in place before reducing large photos; detach an unchanged source before saving because Pillow otherwise queries the working directory, which the worker disallows.
- **10:54 — export and access checks.** Exported separate MXFP8 draft-head candidates at original target precision and with full eligible target conversion. Both signatures verified. On a disposable keyed Flare instance, absent and incorrect credentials each returned HTTP 401 for model listing and invalid media before conversion. With the correct key, 27/27 answers matched in three nine-turn histories. Even with substantial GPU prefix reuse, median follow-up first tokens took 153/163/157 ms for still, PDF and clip. `auth-uncached.jsonl`.
- **10:55–10:56 — graph boundaries.** Direct native images, five cold trials per dimension in alternating order, 75/75 numeric labels. Median first token: 512×512 (256 visual tokens) 152 ms vs 544×512 (272) 209 ms. A 896×1152 input (1,008 tokens) took 457 ms vs 896×1184 (1,036) 710 ms. This motivates sizing **before** page rendering and frame conversion, accounting for nearest-grid rounding rather than area alone. `image-cost-model.jsonl`.
- **10:58–11:04 — decoder checks.** 47,538 generated sizes satisfied both pixel and grid ceilings. Verified that direct conversion of grayscale PNG samples 999, 1,000 and 32,768 with Pillow 13 could turn them all white. The worker now scales 16-bit grayscale, including exact transparency keys. Also verified that a 720×480 clip with 32:27 sample aspect must display at 16:9; correct before rotating. All 88 focused media and client tests passed, including a revoked key on a cached follow-up.
- **December 22 — default selection.** Adopted the [eight-entry per-attachment cache without pair packing](#independent-attachment-replay-and-eligible-pairs) for the managed loopback batch profile. The previous uncached stock 0.7.5 control remains selectable. No draft-scale, cutoff or PDL experiment was promoted.
- **December 23.** Adopted [Hyperflare 0.7.9](#hyperflare-079-on-gb10) for cached serving and export. Kept the MXFP8 target head and stock draft policy.
