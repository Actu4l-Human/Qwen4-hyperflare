"""Measure three independent Qwen4 draft experiments using pinned recipes and local safetensors.

Use the managed exporter interpreter:
    python model/tools/bench_draft_kernels.py --model MODEL_DIR --draft DARI_DIR

These are component timings, not decoding throughput. By default the projection probes
are normalized checkpoint rows, not a captured conversation. --hidden accepts a
safetensors file with post-norm `hidden` rows; no pickle or Hub downloads are used.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch


def variant(directory, name, component):
    """Load one patched component beside the pristine module; never edit the installation."""
    import hyperflare_recipes

    relative = Path('hyperflare_recipes/components') / (component + '.py')
    path = Path(directory) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(hyperflare_recipes.__file__).parent / 'components' / relative.name, path)
    patch = Path(__file__).resolve().parents[1] / 'patches' / f'hyperflare-qwen4-{name}.patch'
    subprocess.run(['git', 'apply', '--include', str(relative), str(patch)], cwd=directory, check=True)
    module = 'hyperflare_recipes.components.bench_' + component
    spec = importlib.util.spec_from_file_location(module, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[module] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def tensor(snapshot, key):
    from safetensors import safe_open
    files = [snapshot] if snapshot.is_file() else sorted(snapshot.glob('*.safetensors'))
    for file in files:
        with safe_open(file, framework='pt', device='cpu') as weights:
            if key in weights.keys():
                return weights.get_tensor(key).cuda()
    raise ValueError(f'{key!r} not found in {snapshot}')


def timings(torch, ops, args):
    """Alternate run order, measuring GPU time after warmup, including the whole captured component."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    samples = {name: [] for name in ops}
    with torch.cuda.stream(stream):
        calls = {}
        for name, op in ops.items():
            for _ in range(3):
                op()
            if args.eager:
                calls[name] = op
            else:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    op()
                calls[name] = graph.replay
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for i in range(args.repeats):
            for name in (reversed(calls) if i % 2 else calls):
                start.record()
                for _ in range(args.iters):
                    calls[name]()
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end) * 1000 / args.iters)
    return {name: {'median_us': statistics.median(values), 'samples_us': values}
            for name, values in samples.items()}


def rtn_head(weight):
    from hyperflare_recipes.components import vocabulary

    # The native search starts with RTN (amax / 6). Restrict only the control to that scale.
    with patch.object(vocabulary, '_NVFP4_SCALE_MULTIPLIERS', (1.0,)):
        return vocabulary.nvfp4_draft_head(weight)


def measure_head(torch, args, weight, hidden):
    from b12x.gemm.blockscaled import mm
    from hyperflare_recipes.components.vocabulary import nvfp4_draft_head
    reference = torch.nn.functional.linear(hidden, weight)
    ref = reference.float()
    p = ref.softmax(-1)
    heads, outputs, stats = {}, {}, {}
    for name, pack in [('rtn', rtn_head), ('mse', nvfp4_draft_head)]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        heads[name] = pack(weight)
        torch.cuda.synchronize()
        pack_s = time.perf_counter() - start
        out = outputs[name] = torch.empty_like(reference)
        mm(hidden, heads[name], out=out)
        logits = out.float()
        torch._assert(torch.isfinite(logits).all(), 'nonfinite NVFP4 projection')
        stats[name] = dict(pack_s=pack_s, rmse=(logits - ref).square().mean().sqrt().item(),
                           kl=(p * (ref.log_softmax(-1) - logits.log_softmax(-1))).sum(-1).mean().item(),
                           top1_agreement=(ref.argmax(-1) == logits.argmax(-1)).float().mean().item())
    stats['projection'] = timings(torch, {k: (lambda k=k: mm(hidden, heads[k], out=outputs[k]))
                                          for k in heads}, args)
    return stats, outputs['rtn'], reference


def requests(torch, batch, vocab):
    from ignition.components.sampling import RUNNING
    slots = torch.arange(batch, dtype=torch.int32, device='cuda')
    generations = torch.ones(batch, dtype=torch.int64, device='cuda')
    state = SimpleNamespace(
        capacity=batch, vocab_size=vocab, generation=generations.clone(),
        status=torch.full_like(slots, RUNNING), seed=slots.long() + 112151,
        histogram=torch.zeros(batch, vocab, dtype=torch.int32, device='cuda'),
        parameters=torch.tensor([[1., .95, 0., 1., 0., 0.]], device='cuda').repeat(batch, 1),
        top_k=torch.full_like(slots, 20), grammar_enabled=torch.zeros_like(slots),
        grammar_mask=torch.full((batch, (vocab + 31) // 32), -1, dtype=torch.int32, device='cuda'),
        grammar_delivery=None,
    )
    return state, slots, generations, torch.tensor([batch], dtype=torch.int32, device='cuda')


def measure_walk(torch, args, tmp, logits, hidden, metadata, limits):
    from hyperflare_recipes.components import draft_sampling
    from hyperflare_recipes.components.shortlist_topk import shortlist_topk
    sorted_head = variant(tmp, 'sorted-head', 'draft_sampling')
    weights = {k: tensor(args.draft, 'candidate_selector.' + key).bfloat16() for k, key in (
        ('projection', 'hidden_projection.weight'), ('predecessor', 'predecessor_codebook'),
        ('successor', 'successor_codebook'))}
    b, d = args.batch, 7
    vocab = logits.shape[-1]
    unary, ids = shortlist_topk(logits, torch.zeros((), device='cuda', dtype=torch.int32),
                               top_k=16, vocabulary_size=vocab, multiplier=1., softcap=None, padded=False)
    features = torch.nn.functional.linear(hidden, weights['projection']).view(b, d, -1)
    state, slots, generations, live = metadata
    initial = ids[::d, 0].contiguous()
    operands = (weights, features, unary.view(b, d, -1), ids.view(b, d, -1), initial,
                state, slots, generations, live, state.seed, torch.zeros_like(state.seed))
    options = dict(active=limits > 0, limits=limits, compact=True, valid_vocabulary=vocab)
    layout = draft_sampling.PreparedDraftBlockBroadcast.broadcast_layout(b, d, support_width=16, compact=True)
    def allocate():
        return {k: torch.empty(shape, device='cuda', dtype=dtype) for k, (shape, dtype) in layout.items()}
    a, z = allocate(), allocate()
    ops = dict(default=lambda: draft_sampling.fused_selector_draft_walk(*operands, a, **options),
               sorted=lambda: sorted_head.fused_selector_draft_walk(*operands, z, **options))
    for call in ops.values():
        call()
    torch.testing.assert_close(a, z, atol=0, rtol=0)
    return timings(torch, ops, args), a


def measure_verify(torch, args, tmp, target, proposals, metadata, limits):
    from hyperflare_recipes.components import speculation as dense, vocabulary_topk
    compact = variant(tmp, 'compact-verify', 'speculation')
    b, w, v = target.shape
    rng = dense.SpeculativeRngState.allocate(target.device, capacity=b)
    starts = torch.cat((limits.new_zeros(1), limits.cumsum(0, dtype=torch.int32)))
    rows = torch.arange(b, device='cuda').repeat_interleave(limits)
    cols = torch.arange(w, device='cuda')
    used = cols < limits[:, None]
    packed = target[used]
    indices = (starts[:-1, None] + cols).clamp_max(len(packed) - 1).flatten()
    drafts = proposals['sampled']
    q_ids, q_values = proposals['support_ids'], proposals['support_probabilities']
    q = torch.zeros((b, w - 1, v), device='cuda').scatter_add_(2, q_ids, q_values)
    orig_q = q.clone()
    common = dict(draft_valid=proposals['valid'], token_limits=limits, rng=rng)
    sparse_target = vocabulary_topk.PreparedVocabularyTopKDistributions(
        target, *metadata, drafts, start=0, runtime=None, session=None, coordinator=None,
        name='bench', token_limits=limits)
    sparse_target.prepare()
    sparse_target()
    sparse = vocabulary_topk.PreparedSparseChainVerification(q_ids, q_values, drafts,
        sparse_target.ids, sparse_target.probabilities, *metadata, target_valid=sparse_target.valid, **common)
    sparse.prepare()
    def pair(module, **mapping):
        dist = module.PreparedSpeculativeDistributions(packed, *metadata, drafts, sample_indices=indices,
            token_limits=limits, batch=b, width=w, **mapping)
        dist.prepare()
        kwargs = dict(sample_indices=indices, sample_limits=limits) if mapping else {}
        verify = module.PreparedStochasticVerification(q, drafts, dist.probabilities, *metadata,
            target_valid=dist.valid, **common, **kwargs)
        verify.prepare()
        return dist, verify
    expanded, baseline = pair(dense)
    active, direct = pair(compact, packed_requests=rows, packed_starts=starts)
    torch.testing.assert_close(active.probabilities, expanded.probabilities[used], rtol=1e-5, atol=1e-6)
    before = active.probabilities.clone()
    a, z, default = baseline(), direct(), sparse()
    torch.testing.assert_close((q, active.probabilities), (orig_q, before), rtol=0, atol=0)
    for key in ('valid', 'accepted_drafts', 'offered_drafts', 'proposed_count', 'rng_increment', 'survival'):
        torch.testing.assert_close(getattr(a, key), getattr(z, key))
    emitted = cols < z.proposed_count[:, None]
    torch.testing.assert_close(a.token_ids[emitted], z.token_ids[emitted])
    if not z.valid.all() or not default.valid.all():
        raise ValueError('invalid chain verification result')
    ops = {'default_sparse': lambda: (sparse_target(), sparse()),
           'expanded_flashinfer': lambda: (expanded(), baseline()),
           'compact_direct': lambda: (active(), direct())}
    return dict(active_rows=len(packed), full_rows=b*w, compact_probability_bytes=active.probabilities.nbytes,
                expanded_probability_bytes=expanded.probabilities.nbytes,
                sparse_probability_bytes=sparse_target.probabilities.nbytes,
                default_accepted=default.accepted_drafts.tolist(), direct_accepted=z.accepted_drafts.tolist(),
                filter_and_verify=timings(torch, ops, args))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--draft', type=Path, required=True)
    parser.add_argument('--hidden', type=Path)
    parser.add_argument('--batch', type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--eager', action='store_true')
    args = parser.parse_args()
    if min(args.iters, args.repeats) < 1:
        parser.error('iters and repeats must be positive')
    import torch
    with torch.inference_mode(), tempfile.TemporaryDirectory() as tmp:
        weight = tensor(args.model, 'lm_head.weight')
        b, rows = args.batch, args.batch * 7
        if args.hidden:
            hidden = tensor(args.hidden, 'hidden').flatten(0, -2)[:rows].bfloat16().contiguous()
        else:
            source = weight[torch.linspace(1, len(weight) - 1, rows, device='cuda').long()].float()
            hidden = torch.nn.functional.rms_norm(source, (source.shape[1],)).bfloat16()
        if hidden.shape != (rows, weight.shape[1]):
            raise ValueError('expected at least 7 x batch post-norm hidden vectors of the head input width')
        result = dict(device=torch.cuda.get_device_name(), batch=b, depth=7, shape=list(weight.shape),
                      probes='hidden' if args.hidden else 'normalized_head_rows', eager=args.eager,
                      iterations=args.iters, repeats=args.repeats)
        result['head'], logits, ref = measure_head(torch, args, weight, hidden)
        metadata = requests(torch, b, weight.shape[0])
        limits = 8 - torch.arange(b, dtype=torch.int32, device='cuda')
        result['walk'], proposals = measure_walk(torch, args, tmp, logits, hidden, metadata, limits)
        # Bonus rows use the first probe from the next sequence, cyclically.
        target = torch.cat((ref.view(b, 7, -1), ref[::7].roll(-1, 0)[:, None]), dim=1)
        result['verify'] = measure_verify(torch, args, tmp, target, proposals, metadata, limits)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
