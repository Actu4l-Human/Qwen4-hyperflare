# Qwen4 Hyperflare: media and serving experiments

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

**Start with two slots for mixed deployments.** It raised rotating-media throughput by 10.6% with one extra buffer, and improved all four media-only rates. The 95% paired interval for text-only throughput included zero (−2.5% to +2.3%). Four slots had the highest rotating-media rate but also reduced text throughput 4.3% in this run. The seven graded misses at larger capacities were OCR codes and PDF table fields, not request failures. Stochastic generation prevents attributing all differences to slot count. The deployment setting is opt-in; preserve the one-slot default and previous export. `slot{1,2,4,8}-alt.jsonl`.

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
