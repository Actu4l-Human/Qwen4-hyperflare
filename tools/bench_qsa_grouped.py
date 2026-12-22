"""Benchmark the pinned B12X QSA selector and candidate on identical CUDA data.

Run with the Ignition Python. No patch installation or model weights needed.
This isolates the BF16 compressed index (not the downstream FP8 KV attention).
At 1M, score/topk time the first stripe; combined includes all four chunks
with the pinned implementation's carry merge. Sizes are per request.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
from types import SimpleNamespace


def load_candidate():
    root = Path(__file__).resolve().parents[1]
    patch = root / 'patches/flashinfer-grouped-qsa.patch'
    path = 'b12x/attention/qsa/_grouped.py'
    # Extract only the new leaf module; never rewrite the installed baseline.
    with tempfile.TemporaryDirectory(dir=root) as temp:
        subprocess.run(['git', 'apply', '--include=' + path, str(patch)], cwd=temp,
                       env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(root)), check=True)
        spec = importlib.util.spec_from_file_location('qsa_candidate', Path(temp) / path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def workspace(t, scores):
    rows, width = scores.shape

    # Match the packed B12X stable-top-k workspace, including the offsets of
    # the views when both the row capacity and the block count are odd.
    blocks = (width + 511) // 512
    sizes = [rows * n for n in (blocks, blocks, 512, 512, 1, 1)]
    storage = t.empty(sum(sizes), device=scores.device, dtype=t.int32)
    ties, greater, values, ids, prefix, rank = storage.split(sizes)
    return dict(hist_a=t.empty((rows, 512), device=scores.device, dtype=t.int32),
                prefix=prefix.view(t.float32), rank=rank, greater=greater.view(rows, blocks),
                ties=ties.view(rows, blocks), stable_values=values.view(t.float32).view(rows, 512),
                stable_ids=ids.view(rows, 512))


def capture(t, fn):
    for _ in range(3):
        fn()
    t.cuda.synchronize()
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph, stream=t.cuda.current_stream()):
        fn()
    return graph


def compare(t, baseline, candidate, repeats, iterations):
    times = {'production': [], 'candidate': []}
    for repeat in range(repeats):
        order = [('production', baseline), ('candidate', candidate)]
        if repeat % 2:
            order.reverse()
        for name, graph in order:
            graph.replay()
            start, end = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iterations):
                graph.replay()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) * 1000 / iterations)
    old, new = (statistics.median(times[k]) for k in ('production', 'candidate'))
    return dict(samples_us=times, production_us=old, candidate_us=new, speedup=old / new)


def run_case(t, kernels, ops, lanes, context, verify, args):
    rows = lanes * verify
    groups = context // 4
    chunk = min(groups, 65536)
    width = chunk + (512 if groups > chunk else 0)
    page = 16
    pages = groups // page
    caps = SimpleNamespace(max_groups=groups, group_budget=512, index_heads=4, index_head_dim=128,
                           compress_ratio=4, compressed_page_size=page)
    device = 'cuda'
    q = t.randn((rows, 4, 128), device=device, dtype=t.bfloat16)
    cache = t.randn((lanes * pages, page, 128), device=device, dtype=t.bfloat16)
    table = t.randperm(lanes * pages, device=device, dtype=t.int32).view(lanes, pages)
    starts = t.arange(lanes + 1, device=device, dtype=t.int32) * verify
    req = t.arange(lanes, device=device).repeat_interleave(verify)
    lengths = context - t.arange(lanes, device=device, dtype=t.int32) * 113
    positions = lengths[req].long() - verify + t.arange(rows, device=device) % verify
    scores = t.empty((rows, width), device=device)
    counts = t.empty(rows, device=device, dtype=t.int32)
    merge = t.empty_like(counts)
    scratch = workspace(t, scores)
    values = t.empty_like(scratch['stable_values'])
    ids = t.empty_like(scratch['stable_ids'])
    radix = t.empty_like(values)
    sm = t.cuda.get_device_properties(device).multi_processor_count
    copy = dict(stable_values=scratch['stable_values'], stable_ids=scratch['stable_ids'],
                topk_values=values, topk_group_ids=ids, merge_lengths=merge,
                group_budget=512, sm_count=sm)

    def score(offset=0):
        kernels.launch_score_representatives_tiled(
            prepared_query=q, query_positions=positions, request_ids=req, sequence_lengths=lengths,
            compressed_cache=cache, compressed_block_table=table, scores=scores,
            eligible_counts=counts, merge_lengths=merge, group_offset=offset, group_count=chunk,
            reuse_eligible=bool(offset), skip_empty_merge=bool(offset), caps=caps, sm_count=sm)

    def grouped():
        ops.grouped_score(kernels._launch_triton, q, positions, lengths, starts, cache,
                          table, scores, counts, merge, chunk, page)

    def select(offset=0):
        kernels.launch_topk_groups(scores=scores, eligible_counts=merge, topk_values=radix,
                                   topk_group_ids=scratch['hist_a'], group_budget=512, sm_count=sm,
                                   skip_negative_lengths=bool(offset))
        kernels.launch_stabilize_topk(scores=scores, prior_ids=ids, eligible_counts=counts,
                                      radix_topk_values=radix, tie_counts=scratch['ties'],
                                      greater_counts=scratch['greater'], thresholds=scratch['prefix'],
                                      greater_totals=scratch['rank'], group_offset=offset, **copy)

    def parallel():
        ops.parallel_topk(kernels._launch_triton, scores, merge, **scratch)
        kernels.launch_copy_stable_topk(**copy)

    def combined(first, choose):
        first()
        choose()
        for offset in range(chunk, groups, chunk):
            kernels.launch_stage_topk_carry(prior_values=values, eligible_counts=counts,
                                             scores=scores, group_offset=offset, group_budget=512,
                                             skip_empty_merge=True, sm_count=sm)
            score(offset)
            select(offset)

    graphs = [capture(t, f) for f in (score, grouped, select, parallel,
                                      lambda: combined(score, select), lambda: combined(grouped, parallel))]
    # Poison scratch between runs. Replay all cases with the same captured addresses.
    original_lengths, original_positions = lengths.clone(), positions.clone()
    original_q = q.clone()
    for scenario in ('ties', 'short', 'ragged', 'normal'):
        lengths.copy_(original_lengths)
        positions.copy_(original_positions)
        q.copy_(original_q)
        if scenario == 'ties':
            q.zero_()
        elif scenario == 'short':
            lengths.fill_(verify)
            positions.copy_(t.arange(rows, device=device) % verify)
        elif scenario == 'ragged':
            # Change request boundaries without changing the captured grid.
            starts[1:] -= 1
            req.copy_(t.bucketize(t.arange(rows, device=device), starts[1:], right=True))
            req[-1] = -1
            positions.copy_(lengths[req].long() - starts[req + 1] + t.arange(rows, device=device))
            positions[-1] = -1
        else:
            starts[1:] += 1
            req.copy_(t.arange(lanes, device=device).repeat_interleave(verify))
        scores.fill_(-1.)
        graphs[4].replay()
        expected_scores, expected_counts, expected_merge = scores.clone(), counts.clone(), merge.clone()
        expected_values, expected_ids = values.clone(), ids.clone()
        scores.fill_(-1.)
        counts.fill_(-1)
        merge.fill_(-1)
        ids.fill_(-2)
        values.fill_(-2.)
        graphs[5].replay()
        causal = t.minimum((positions + 1) // 4, lengths[req] // 4).int()
        for actual, expected in ((counts, causal), (counts, expected_counts), (merge, expected_merge),
                                 (scores, expected_scores), (ids, expected_ids), (values, expected_values)):
            t.testing.assert_close(actual, expected, rtol=0, atol=0, msg=lambda m: scenario + ': ' + m)
        if scenario == 'ties':
            t.testing.assert_close(ids, t.arange(512, device=device, dtype=t.int32).expand_as(ids))
    result = dict(lanes=lanes, context_per_lane=context, verify_rows=verify, total_rows=rows, chunks=groups // chunk,
                  parity=['ties', 'short', 'ragged', 'normal'])
    for name, i in [('score', 0), ('topk', 2), ('combined', 4)]:
        result[name] = compare(t, graphs[i], graphs[i + 1], args.repeats, args.iterations)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lanes', type=int, nargs='+', default=[1, 4, 8], choices=[1, 4, 8])
    parser.add_argument('--contexts', type=int, nargs='+', default=[32768, 131072, 262144],
                        choices=[32768, 131072, 262144, 1048576])
    parser.add_argument('--verify', type=int, nargs='+', default=[8], choices=range(1, 9))
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=30)
    args = parser.parse_args()
    if min(args.repeats, args.iterations) < 1:
        parser.error('repeats and iterations must be positive')
    import torch
    from b12x.attention.qsa import _kernels
    ops = load_candidate()
    torch.manual_seed(173)
    print(json.dumps(dict(device=torch.cuda.get_device_name(), kernel_file=_kernels.__file__,
                          benchmark='QSA BF16 compressed index only; isolated per-lane context')), flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for verify in args.verify:
            for lanes in args.lanes:
                for context in args.contexts:
                    print(json.dumps(run_case(torch, _kernels, ops, lanes, context, verify, args)), flush=True)


if __name__ == '__main__':
    main()
