#!/usr/bin/env python3
"""Probe Qwen4 SM121 kernels on an idle Spark with the corresponding exporter Python.

No checkpoint required. Compare --component hc outputs across stock and HC
builds: the same seed must produce identical SHA-256s. The attention probe
uses the original and direct kernels on identical FP8 K/V and BF16 queries;
it measures gated attention only, not selection, projection or model quality.
"""
import argparse
import hashlib
import json
import statistics


def timed(torch, call, repetitions):
    # Capture once off the default stream. Use input/output storage retained
    # by the graph and measure only replays, excluding dispatch and JIT.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = call()
    timings = []
    for _ in range(repetitions):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        timings.append(start.elapsed_time(stop))
    return output, statistics.median(timings)


def hyperconnection(torch, rows, fused, repetitions):
    from hyperflare_recipes.components import hyperconnection_combine as hc

    def random(width):
        return torch.randn((rows, width), device='cuda', dtype=torch.bfloat16)

    hidden, rank = 2048, 256
    state, block, inject = random(hidden * 4) * 0.5, random(hidden) * 0.5, random(4) * 0.25
    gain = torch.randn(hidden * 4, dtype=torch.float32, device='cuda') * 0.2 + 1
    down = torch.randn((rank + 4, hidden * 4), dtype=torch.bfloat16, device='cuda') * 0.05
    inputs = state, block, inject, gain, down
    proj = random(hidden) * 0.5 if fused else None
    gate = random(272)[:, 256:257] if fused else None
    spec = hc.warmup_tiled_combine_down_no_norm(
        *inputs, torch.empty_like(state), torch.empty((rows, rank), dtype=torch.bfloat16, device='cuda'),
        eps=1e-6, has_next_injection=True, fuse_mlp=fused)

    def launch():
        return hc.launch_tiled_combine_down_no_norm(*inputs, spec=spec, shared_projected=proj, shared_gate=gate)

    outputs, ms = timed(torch, launch, repetitions)
    digest = hashlib.sha256()
    for value in outputs:
        if not torch.isfinite(value).all():
            raise RuntimeError('non-finite hyperconnection output')
        digest.update(memoryview(value.contiguous().view(torch.uint8).cpu().numpy()))
    return dict(rows=rows, fused=fused, cooperative='N_PROD' in spec[1], median_ms=ms, sha256=digest.hexdigest())


def attention(torch, rows, outlier, repetitions):
    from b12x.attention.qsa._sparse_gqa import launch_sparse_paged_gqa
    from hyperflare_recipes.components.sm121_fp8_sparse_attention import PreparedFp8SparseAttention
    from hyperflare_recipes.components.qsa_output_gate import qsa_gate_mask

    # Every row sees the same selected 512 groups of four logical tokens at
    # the end of a 4096-token context. No unselected or causal tail tokens.
    query = torch.randn((rows, 16, 256), dtype=torch.bfloat16, device='cuda')
    gate = torch.randn_like(query) * 0.5
    k, v = [torch.randn((64, 64, 2, 256), device='cuda').to(torch.float8_e4m3fn) for _ in range(2)]
    if outlier:
        query[:, :, 0] *= 12
    blocks = torch.arange(64, dtype=torch.int32, device='cuda').view(1, 64)
    requests = torch.zeros(rows, device='cuda', dtype=torch.int64)
    positions = torch.full_like(requests, 4095)
    groups = torch.arange(0, 1024, 2, dtype=torch.int32, device='cuda').repeat(rows, 1)
    positions_in_group = torch.arange(4, device='cuda', dtype=torch.int32)
    selected = (groups[:, :, None] * 4 + positions_in_group).reshape(rows, 2048)
    selected = torch.nn.functional.pad(selected, (0, 3), value=-1)
    scale = torch.ones(1, dtype=torch.float32, device='cuda')
    output = torch.empty_like(query)
    original = PreparedFp8SparseAttention(query, k, v, groups, blocks, requests, positions, output,
                                          gate=gate, k_descale=scale, v_descale=scale)
    if not original.use_bq4:
        raise RuntimeError('expected the grouped BQ4 kernel')

    # Direct GQA's optional gate is one scalar per head, whereas Qwen4
    # uses a separate per-element gate interleaved with its projected queries.
    projected = torch.cat((query, gate), dim=2).flatten(1)

    def native(warps):
        attended = launch_sparse_paged_gqa(
            query=query, key_cache=k, value_cache=v, k_descale=scale, v_descale=scale,
            block_table=blocks, request_ids=requests, selected_positions=selected,
            query_positions=positions, output=output, partial_output=None, partial_lse=None,
            softmax_scale=1 / 16, block_n=16, splits=1, direct_kv_warps=warps)
        return qsa_gate_mask(attended, projected, requests, q_heads=16).view_as(query)

    # Independent dense FP32 reference on a strided sample spread across the
    # same query batch. Index *after* dequantization to avoid indexing float8.
    sample = slice(None, None, rows // 128)
    q = query[sample].float().reshape(-1, 2, 8, 256).transpose(0, 1).reshape(2, -1, 256)
    keys, values = [x.float().view(-1, 2, 256)[selected[0, :2048].long()].transpose(0, 1) for x in (k, v)]
    probs = torch.softmax((q @ keys.transpose(1, 2)) / 16, dim=-1)
    ref = (probs @ values).reshape(2, -1, 8, 256).transpose(0, 1).reshape(-1, 16, 256)
    ref *= torch.sigmoid(gate[sample].float())
    scores = {}
    for name, call in [('fp8_query', lambda: original(k, v)), ('direct2', lambda: native(2)),
                       ('direct4', lambda: native(4))]:
        got, ms = timed(torch, call, repetitions)
        if not torch.isfinite(got).all():
            raise RuntimeError('non-finite attention output')
        error = torch.linalg.vector_norm(got[sample].float() - ref) / torch.linalg.vector_norm(ref)
        scores[name] = dict(relative_l2=error.item(), median_ms=ms)
    return dict(rows=rows, reference_rows=ref.size(0), outlier=outlier, scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--component', required=True, choices=('attention', 'hc'))
    parser.add_argument('--repetitions', type=int, default=21)
    args = parser.parse_args()
    if not 1 <= args.repetitions <= 200:
        parser.error('use 1–200 repetitions')
    import torch
    if torch.cuda.get_device_capability(0) != (12, 1):
        parser.error('requires GB10 / SM121')
    torch.set_float32_matmul_precision('highest')
    fn = hyperconnection if args.component == 'hc' else attention
    with torch.no_grad():
        for rows in ((4096, 8192) if args.component == 'hc' else (2048,)):
            for variant in (False, True):
                torch.manual_seed(14123 + rows)
                print(json.dumps(fn(torch, rows, variant, args.repetitions), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
