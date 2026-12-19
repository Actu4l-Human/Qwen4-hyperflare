#!/usr/bin/env python3
"""Measure the Qwen4 GDN recurrence and commit on SM121, without model weights.

Use the replay-patched exporter Python. This compares the active CuTe fused
verification plus eager commit against the experimental replay path, including
convolution and gated norm but not projections, sampling or scheduling.
"""

import argparse
import json
from types import SimpleNamespace

from bench_prefill_kernels import timed


def benchmark(torch, args):
    from b12x.preparation import PreparationSession, PreparedCall
    from b12x.sequence import gdn_decode, short_conv
    from hyperflare_recipes.components.gated_norm import PreparedGatedRMSNorm
    from hyperflare_recipes.components.gdn_recovery import (
        GDNLayerRecords, PreparedGDNCommit, PreparedGDNReplay, PreparedRecoveredRecurrence,
    )
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY as geometry
    from ignition.components.state import StateLayout, StateStorage

    key_heads, heads, channels = geometry.linear_num_key_heads, geometry.linear_num_value_heads, geometry.gdn_conv_dim
    batch, width = args.batch, args.width
    tokens = batch * width
    device = torch.device('cuda', torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (12, 1):
        raise SystemExit('bench_gdn.py requires an assigned SM121 device')
    rng = torch.Generator(device=device).manual_seed(241)

    def random(shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=rng, device=device) * .1).to(dtype)

    qkvz = random((tokens, channels + heads * 128))
    projected = qkvz[:, :channels]
    z = qkvz[:, channels:].view(tokens, heads, 128)
    b, a = random((tokens, heads * 2)).chunk(2, dim=1)
    a_log, bias = (random((heads,), torch.float32) for _ in range(2))
    conv_weight = random((channels, 4))
    norm_weight = torch.ones(128, dtype=torch.bfloat16, device=device)
    layers = tuple(range(args.layers))
    layout = StateLayout.from_specs(tuple(spec for layer in layers for spec in (
        (f'conv{layer}', (channels, 10), torch.bfloat16),
        (f'state{layer}', (heads, 128, 128), torch.float32),
    )))
    store = StateStorage.allocate(layout, batch + 1, device)
    states = {layer: store.region(f'state{layer}') for layer in layers}
    m = DeltaMetadata.allocate(batch, device, verification_columns=width)
    slots = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    m.convolution_slots.copy_(slots)
    m.state_indices[:, 0].copy_(slots)
    m.query_start_loc.copy_(torch.arange(0, tokens + 1, width, dtype=torch.int32, device=device))
    m.num_seqs.fill_(batch)
    m.num_tokens.fill_(tokens)
    m.accepted_tokens.fill_(args.accepted)
    counts = m.accepted_tokens
    decisions = dict(query_start_loc=m.query_start_loc, num_accepted_tokens=counts,
                     num_seqs=m.num_seqs, num_tokens=m.num_tokens)
    out = torch.empty((tokens, heads, 128), dtype=torch.bfloat16, device=device)
    mixed = torch.empty((tokens, channels), dtype=torch.bfloat16, device=device)
    recurrence = torch.empty((tokens, heads * 128), dtype=torch.bfloat16, device=device)
    norm = PreparedGatedRMSNorm(recurrence.view_as(out), z, norm_weight, out, m.num_tokens,
        eps=1e-6, round_normalized=True)

    def conv(layer):
        return dict(x=projected, conv_weight=conv_weight, state_slot_ids=m.convolution_slots,
                    state_is_fresh=m.fresh, conv_state=store.region(f'conv{layer}'), **decisions)

    replay = PreparedGDNReplay(store.backing, states, capacity=batch, key_heads=key_heads, value_heads=heads)
    replay.prepare()
    verify = tuple(PreparedRecoveredRecurrence(mixed_qkv=mixed, a=a, b=b, A_log=a_log,
        dt_bias=bias, state=states[layer], metadata=m, output=recurrence, records=replay.records[layer],
        key_heads=key_heads, value_heads=heads, convolution={**conv(layer), 'out': mixed}, replay_cursor=replay.cursor)
        for layer in layers)

    def delayed():
        for rec in verify:
            rec()
            norm()
        replay.advance(slots, m.query_start_loc, counts, m.num_seqs)

    recs = GDNLayerRecords.allocate(layers, batch, device, key_heads=key_heads, value_heads=heads, width=width)
    commit = PreparedGDNCommit(store.backing, states, recs, m, counts, key_heads=key_heads, value_heads=heads)
    caps = short_conv.Caps(device=device, mode='decode', channels=channels, kernel_size=4,
        max_tokens=tokens, max_seqs=batch, max_state_slots=batch + 1, max_speculative_tokens=7)
    conv_plan = short_conv.plan(caps, invocation=short_conv.invocation_from_tensors(**conv(0), out=mixed))
    query = gdn_decode.GdnQuery(gate_activation='sigmoid', qk_l2norm=True, state_dtype='float32',
        key_heads=key_heads, value_heads=heads, max_seqs=batch, max_tokens=tokens, state_index_columns=width,
        max_state_slots=batch + 1, null_state_index=0, a_log_dtype='float32', dt_bias_dtype='float32',
        norm_weight_dtype='bfloat16', state_indices_dtype='int64')
    plan = gdn_decode.plan_kda_fused_verify(query, conv_plan, conv_weight=conv_weight,
        norm_weight=norm_weight, conv_state=store.region('conv0'), decay_mode='scalar_gdn',
        round_normalized=True, record_width=width)
    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare((plan.request(name='gdn_verify', prepare_call=lambda _: PreparedCall(run=lambda: None)),))
        session.freeze()
        scratch = {spec.name: torch.empty(spec.shape, dtype=spec.dtype, device=device) for spec in plan.scratch_specs()}
        bindings = []
        for layer in layers:
            records = recs[layer]
            operands = SimpleNamespace(a=a, b=b, A_log=a_log, dt_bias=bias, norm_weight=norm_weight,
                z=z, output=out, recurrent_state=states[layer], state_indices=m.state_indices,
                delta_cache=records.delta, keys_cache=records.keys, decay_cache=records.decay,
                q_norm_scratch=scratch.get('q_norm_scratch'), **decisions)
            bindings.append((operands, SimpleNamespace(**conv(layer))))
        fused = gdn_decode.prepare_kda_fused_verify(*bindings[0], retain_examples=False, plan=plan,
            decay_mode='scalar_gdn', round_normalized=True)

        def eager():
            for binding, convolution in bindings:
                fused.run_dynamic(binding, convolution, scale=128 ** -0.5, eps=1e-6)
            commit()

        # Time several successive rounds in each graph so results include periodic folds.
        def window(call):
            def run():
                for _ in range(12):
                    call()
            return run

        _, eager_ms = timed(torch, window(eager), args.repetitions)
        store.backing.zero_()
        _, replay_ms = timed(torch, window(delayed), args.repetitions)
    return dict(batch=batch, width=width, accepted=args.accepted, layers=args.layers,
                eager_us=eager_ms * (1000 / 12), replay_us=replay_ms * (1000 / 12),
                speedup=eager_ms / replay_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument('--width', type=int, choices=range(2, 9), default=8)
    parser.add_argument('--accepted', type=int, default=3)
    parser.add_argument('--layers', type=int, choices=range(1, 31), default=30)
    parser.add_argument('--repetitions', type=int, default=15)
    args = parser.parse_args()
    if not 1 <= args.accepted <= args.width or args.repetitions < 1:
        parser.error('require 1 ≤ accepted ≤ width and positive repetitions')
    import torch

    print(json.dumps(benchmark(torch, args), indent=2))


if __name__ == '__main__':
    main()
