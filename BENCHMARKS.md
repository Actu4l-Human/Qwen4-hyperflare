# Qwen4 Hyperflare: media and serving experiments

## GB10 optimization trials

The comparison point is the [December 16 Hyperflare 0.7.5 release run](README.md#benchmarks-hyperflare-vs-tensorfold), not the December 15 experiments below. Same single GB10 (SM121, driver 580.196.07, CUDA 13.0.88), [Unbound 1.4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/2925ce097da1f7840a408eb57cc64f5460ef07f2), vision enabled, RAM embedding table, host/disk prefix tiers off, full weight verification, one rank. The CPU and GPU share memory. No clock locking. Core signatures, publisher, checkpoint revision, context limit, graph widths, lanes and export flags were checked. Each run used a dedicated loopback server with `--no-scheduler-cost-cache`. Rates are local measurements, not extrapolations from other engines. The original signed cores and serving defaults were kept.

### Which settings to use

We verified 27 new signed cores (23 single-lane, four batch) in addition to the previous installation. The [two-slot scheduled Dari + packed profile](#two-vision-slots-matched-to-the-previous-mixed-release-run) is now the default on stock Flare. The other experiments remain selectable. The clearest wins depend on **what the caller is waiting for**:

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

The [drafter patch](patches/hyperflare-qwen4-drafters.patch) pins revisions and SHA-256 digests. All five alternatives match RadixArk's 81 tensor names, shapes and dtypes, with 395,158,784 finite BF16 values each. They are not the same weights. The target, draft head (NVFP4), draft projections (MXFP8), seven proposals, single-lane seven-row limit and adaptive exponent 1.5 stay fixed. No model weights are distributed here.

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

These are **opt-in experiments**, not a new release pin. `B12X_PROFILE` selects only the FlashInfer consumer-Blackwell kernel package. The rest of FlashInfer, the PyTorch 2.14.1+cu132, Triton 3.8.0 and CUTLASS DSL 4.8.1 environment, the recipe's scale and KV-tail patches, target, and serving parameters are held fixed. The benchmark used separate import roots and compiler caches. [Managed setup](tools/qwen4_setup.py) verifies the same kernel sources before installing them into separate exporter environments. Never mix the timing cache of a new kernel build with a baseline.

| `B12X_PROFILE` | Based on | Change |
|---|---|---|
| `pinned` | [03328b4](https://github.com/local-inference-lab/flashinfer/commit/03328b4a663864ef233962fa633f28043ef5acdd) | Release control |
| `qsa` | [6ef5eec](https://github.com/local-inference-lab/flashinfer/commit/6ef5eec05c32efae57d29138401d9c89e6d78ccb) | Intermediate revision, including [QSA workspace](https://github.com/local-inference-lab/flashinfer/pull/174) and [GDN decode](https://github.com/local-inference-lab/flashinfer/pull/266) changes |
| `gb10` | [2a609f3](https://github.com/local-inference-lab/flashinfer/commit/2a609f33da9d1704204503b8eb5a30cceb9d9133) | Later bundle including [256-bit NVFP4/BF16 GEMV and short-convolution work](https://github.com/local-inference-lab/flashinfer/pull/551) and follow-on ABI fixes |
| `gb10-tc` | `gb10` + [#538](https://github.com/local-inference-lab/flashinfer/pull/538) | [Rebased tuning delta](patches/flashinfer-gb10-tc.patch) from `ef81af9a`, with its own tuning contract version |
| `gb10-pipeline` | `gb10` + [#547](https://github.com/local-inference-lab/flashinfer/pull/547) | MXFP8 kernel delta only, `c3cd65bd` to `2b9fc91e` |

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

The [packed-prefill port](patches/hyperflare-qwen4-packed.patch) is based on [recipes #349](https://github.com/local-inference-lab/hyperflare-recipes/pull/349) at `3f03e4ca5611609329c05bac18df44df8ba281a3`. Both signed cores used that same recipe, `dflash2-mxfp8`, RadixArk, seven proposals, eight lanes, one image slot and the release kernels. Only `--packed-prefill` changed. It added two terminal graphs (4 × 128 and 8 × 128 tokens), taking the catalog from 104 to 106 graphs and adding 4 MiB to the device allocation. The ordinary 4,096-token prefill path remains available.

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

**Window:** 2026-12-15 09:56–21:56 UTC. Baseline: [6aad447](https://github.com/Actu4l-Human/Qwen4-hyperflare/commit/6aad447bec518ffc7fceef65f13259f2e76c5258), NVIDIA DGX Spark GB10 (SM121), driver 580.196.07, 123 GiB host memory, one GPU. Tests use generated or explicitly public inputs, loopback requests, existing signed cores and separately exported signed candidates. Raw receipts stay in the ignored `work/media-20261215/` directory. Rates from other machines are not compared as local measurements.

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

Reproduction environment: driver 580.196.07, `nvcc` build 13.0.88-series toolkit (compiler build 36424714), Python 3.12.16, PyTorch 2.14.1+cu132, Triton 3.8.0. The [benchmark lock](https://github.com/Actu4l-Human/Qwen4-hyperflare/blob/529366aa6ad6cb959b492bfcbf774060a2275596/requirements/uv.lock) had SHA-256 `40c81a4880d5e8f0678c33981cfa10759872d42c4c674f7e76639418c30880c9`. The [current installer](tools/qwen4_setup.py) adds hashes for isolated build dependencies without changing the locked runtime packages.

**18:10–19:02 UTC, previous-pin MTP control.** Exported an eight-lane, four-image-slot MTP core. Against four-slot MXFP8 DFlash2 with the same 504 inputs, both scored 357/360. At eight clients, MTP vs DFlash2 gave 181.44 vs 199.44 text tok/s, 114.97 vs 128.70 mixed tok/s, 2.59 vs 2.72 rotating-media requests/s and 70.28 vs 56.44 GiB minimum sampled MemAvailable. This compares deployments, not just the draft algorithm: MTP uses disk-backed embedding delivery. The separate MTP staggered test's job limit expired during its last long control. Excluded that partial run and released the managed test service. The complete rerun at 21:33–21:40 finished all 16 long streams and all 48 short responses were correct and started before the active stream ended. Median short first token: 253 ms; maximum: 808 ms. Aggregate long decoding was 68.33 tok/s alone and 63.79 with probes. `mtp8-bursts.jsonl`, `mtp8-arrivals-retest.jsonl`.

**19:02–19:06 UTC, attention padding.** The merged recipe passed 91 existing attention and GDN recovery cases. A separate device check supplied the same live keys/values and changed only **unused** FP8 V-cache entries from zero to NaN. The last four query rows changed to non-finite values for all eight cases (BF16 and MXFP8 outputs × starting positions 2200–2203). The four-row sparse attention step masked scores but still loaded values beyond the last live query; zero times NaN is NaN. No claim that a real user's cache contained such values.

The [local tail-mask patch](patches/hyperflare-qwen4-kv-tail.patch) bounds the actual loads. Extended the upstream 2,048-row reference test with NaN padding and confirmed it failed on the unmodified kernel at `torch.isfinite`. With the fix, all 91 checks passed including the extended regression, and all eight independent comparisons were identical with zero non-finite elements. Checks: `tests/components/test_sm121_fp8_sparse_attn_cuda.py`, `tests/recipes/test_qwen38_gdn_recovery_cuda.py` with `FLARE_RUN_CUDA_TESTS=1 CUDA_VISIBLE_DEVICES=0` on the GB10. `first-gpu214.log`, `tail-without-fix.log`, `fixed-gpu214.log`, `fixed-gpu214-tail.log`.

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
