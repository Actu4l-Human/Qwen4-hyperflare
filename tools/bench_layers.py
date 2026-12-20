#!/usr/bin/env python3
"""Compare whole and layer-sliced prefill on the pinned local Qwen4 target.

This standalone eager experiment does not load, modify, or serve a Flare core.
Use the verified export-ready checkpoint view and managed Ignition 0.7.5 Python
with hyperflare-qwen4-layer-pacing.patch applied to a private recipe checkout.
Both schedules use the same full target and eager operators, without speculation.
Decode gaps and TTFT are host-observed after device completion; elapsed stream
slices also include CPU submission and local PLE delivery stalls.
"""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import hashlib
from inspect import signature
import json
import mmap
import os
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter


QWEN4_LAYERS = 40


@dataclass(frozen=True)
class LayerPacing:
    """Run ready decode work at explicit, one-based decoder layer boundaries.

    `forward(after_layer)` owns the prompt and invokes the hook after each layer.
    `decode()` completes one round on independent request state. The caller owns
    device ordering and transaction failure; a failed forward cannot be resumed.
    Returned ranges partition the executed stack, using zero-based [start, end).
    """

    layers: int
    layers_per_slice: int

    def __post_init__(self):
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError('the decoder stack must contain layers')
        if type(self.layers_per_slice) is not int or not 0 <= self.layers_per_slice < self.layers:
            raise ValueError('slice size must be zero (off) or smaller than the layer stack')

    def prefill(self, forward, *, ready, decode, boundary=None):
        if not self.layers_per_slice or not ready():
            return forward(None), ((0, self.layers),)
        ranges = []
        previous = layer = 0

        def after_layer(completed):
            nonlocal layer, previous
            if completed != layer + 1 or completed > self.layers:
                raise RuntimeError('prefill did not execute layers in order')
            layer = completed
            if layer < self.layers and layer - previous >= self.layers_per_slice and ready():
                ranges.append((previous, layer))
                if boundary is not None:
                    boundary()
                decode()
                if boundary is not None:
                    boundary()
                previous = layer

        result = forward(after_layer)
        if layer != self.layers:
            raise RuntimeError('prefill did not execute the full layer stack')
        ranges.append((previous, self.layers))
        return result, tuple(ranges)


def overlap_gaps(emissions, arrival, finished):
    """Token gaps overlapping the arrival, including the first token after it."""
    return [right - left for left, right in zip(emissions, emissions[1:])
            if right > arrival and left < finished]


def pack_ple_rows(ids, mappings, sources, *, row_bytes):
    """Read checkpoint rows in the exact order requested by the recipe's GPU hash."""
    rows_per_part, remainder = divmod(sources[0].nbytes, row_bytes)
    if not rows_per_part or remainder or any(s.nbytes != sources[0].nbytes for s in sources):
        raise ValueError('uneven PLE checkpoint planes')
    packed = bytearray(len(ids) * row_bytes)
    for index, row in enumerate(ids):
        if row == -1:
            continue
        if not 0 <= row < len(sources) * rows_per_part:
            raise ValueError('PLE requested a row outside the checkpoint table')
        part, local = divmod(row, rows_per_part)
        source = sources[part]
        offset = source.offset + local * row_bytes
        payload = mappings[source.path][offset:offset + row_bytes]
        if len(payload) != row_bytes:
            raise ValueError('truncated PLE checkpoint row')
        start = index * row_bytes
        packed[start:start + row_bytes] = payload
    return packed


class LocalPLE:
    """Deliver FP8 table rows without a native engram daemon or whole-table copy."""

    def __init__(self, torch, table, owners, mappings):
        self.torch, self.table, self.mappings = torch, table, mappings
        for source in table.sources[0]:
            if source.path not in mappings:
                with source.path.open('rb') as file:
                    mappings[source.path] = owners.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))
            if source.offset < 0 or source.offset + source.nbytes > len(mappings[source.path]):
                raise ValueError('invalid PLE checkpoint byte extent')

    def __call__(self, lookup):
        torch, table = self.torch, self.table
        ids = lookup.ids.flatten().tolist()  # Synchronizes with GPU publication on this stream.
        packed = pack_ple_rows(ids, self.mappings, table.sources[0], row_bytes=table.weights.shape[1])
        lookup.weights.copy_(torch.frombuffer(packed, dtype=torch.uint8).view_as(lookup.weights))
        table.ready.record()


class TextRole:
    """Private continuation and I/O for one prompt or batch of decoding requests."""

    def __init__(self, torch, *, device, context, prefill_tokens, rows, weights, rotary, table, deliver,
                 session, workspace, name):
        from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
        from hyperflare_recipes.recipes.qwen38.attention import QSAState
        from hyperflare_recipes.recipes.qwen38.decoder import DecoderScratch, PreparedDecoder
        from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs, PreparedDecoderState
        from hyperflare_recipes.recipes.qwen38.sampling import DeviceRequestState
        from hyperflare_recipes.recipes.qwen38.state import HybridStatePool
        from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD

        g = weights.geometry
        self.torch, self.device, self.deliver = torch, device, deliver
        self.rows, self.context, self.prefill_tokens = rows, context, prefill_tokens
        self.pages_per_row = context // 64
        self.pool = pool = HybridStatePool.allocate(rows + 1, device, geometry=g)
        register_benchmark_state(session, next(iter(pool.gdn.values())).recurrent,
                                 storage=pool.backing, restore=pool.reset_for_preparation)
        self.requests = requests = DeviceRequestState.allocate(device, capacity=rows)
        pages = rows * self.pages_per_row
        pool.memory_capacity[1] = pages
        self.cache = cache = {layer: QSAState.allocate(pages=pages, slots=rows + 1, device=device,
                                                     kv_heads=g.num_key_value_heads)
                              for layer in g.qsa_layers}
        self.completion = completion = CompletionOutputs.allocate((2, rows, VECTOR_TOKENS_FIELD + 1), device=device)
        self.sequence = table.sequence
        self.generation = 0
        self.decoders = {}
        for mode, tokens, graph_rows in (('prefill', prefill_tokens, 1), ('decode', rows, rows)):
            # The two shapes share this role's continuation, not mutable submission inputs.
            inputs = DecoderInputs.allocate(device, context=context, tokens=tokens, capacity=rows, vision=False)
            metadata = PreparedDecoderState(inputs, requests, pool, tokens=tokens, rows=graph_rows,
                                            mode=mode, maintain_draft_state=False)
            scratch = DecoderScratch.allocate(tokens, device, sample_rows=graph_rows, geometry=g,
                pack_gdn_ba=any('in_proj_qkvzba' in layer.attention for layer in weights.layers),
                pack_router_and_gate=any(layer.moe.router_and_gate is not None for layer in weights.layers))
            decoder = PreparedDecoder(weights, scratch, metadata, cache, rotary, table, workspace, completion,
                                      table.timings.frame, table.sequence, session=session, name=f'{name}.{mode}',
                                      max_cache_pages=pages, grammar_delivery=False)
            decoder.functional(session=session)
            decoder.release_outputs()
            self.decoders[mode] = decoder
            inputs.request_state_rows[:, 0].copy_(torch.arange(1, rows + 1, device=device))
            inputs.page_tables.copy_(torch.arange(pages, dtype=torch.int32, device=device).view(rows, -1))
            inputs.sample_enabled.fill_(1)
            if mode == 'decode':
                inputs.row_slot_ids.copy_(torch.arange(rows, dtype=torch.int32, device=device))

    def reset(self, prompts, *, decode_steps):
        from hyperflare_recipes.recipes.qwen38.sampling import RequestAdmission

        if not 1 <= len(prompts) <= self.rows or any(
            not 1 <= len(prompt) <= self.prefill_tokens or len(prompt) + decode_steps > self.context
            for prompt in prompts
        ):
            raise ValueError('prompt and decode run exceed the private role shape')
        self.generation += 1
        self.pool.reset_for_preparation()
        for state in self.cache.values():
            state.main_k_cache.zero_()
            state.main_v_cache.zero_()
            state.compressed_k_cache.zero_()
            state.raw_k_ring.zero_()
            state.raw_logical_positions.fill_(-1)
            state.raw_rope_positions.fill_(-1)
            state.raw_interval_start_positions.fill_(-1)
        self.completion.records.zero_()
        self.requests.status.zero_()
        # No EOS stop: keep the run shape constant even when natural EOS is sampled.
        admission = RequestAdmission(self.generation, seed=0, top_k=1, top_p=1.0,
                                     eos_token_ids=(), max_new_tokens=1 + decode_steps)
        for slot, prompt in enumerate(prompts):
            self.requests.admit(slot, admission, prompt)
        inputs = self.decoders['decode'].state.inputs
        inputs.row_generations.fill_(self.generation)
        inputs.live_rows.fill_(len(prompts))

    def _run(self, mode, *, after_layer=None):
        self.sequence.add_(1)
        decoder = self.decoders[mode]
        runtime = decoder.state.begin_runtime()
        decoder(runtime, deliver_ple=self.deliver, after_layer=after_layer)

    def prefill(self, slot, prompt, *, after_layer=None):
        inputs = self.decoders['prefill'].state.inputs
        inputs.row_slot_ids[0] = slot
        inputs.row_generations[0] = self.generation
        inputs.live_rows.fill_(1)
        inputs.query_lengths[0] = len(prompt)
        inputs.token_ids[:len(prompt)].copy_(self.torch.as_tensor(prompt, dtype=self.torch.int64))
        self._run('prefill', after_layer=after_layer)

    def decode(self):
        self._run('decode')

    def outputs(self, slots, *, generated, consumed):
        from ignition.components.completion import EMITTED_COUNT_FIELD, TOKEN_FIELD

        # One D2H sync and one record per live slot; check freshness, count and consumption.
        records = self.completion.records[0, slots, :VECTOR_FIELDS_READ].tolist()
        result = []
        for record in records:
            if (record[0] != self.generation or record[2] != consumed or record[3] != generated
                    or record[EMITTED_COUNT_FIELD] != 1 or record[TOKEN_FIELD] < 0 or record[6] != 0):
                raise RuntimeError('standalone Qwen4 request did not emit exactly one valid token')
            result.append(record[TOKEN_FIELD])
        return tuple(result)


VECTOR_FIELDS_READ = 9


@contextmanager
def prepared_roles(torch, args):
    from b12x.preparation import autotune_effort
    from hyperflare_recipes.recipes.qwen38.attention import RotaryTables
    from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
    from hyperflare_recipes.recipes.qwen38.decoder import ModelWeights, PreparedDecoder
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
    from hyperflare_recipes.recipes.qwen38.ple import PLETable
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session
    from ignition.components.readiness import ReadinessTimings
    from ignition.preparation.host_memory import release_page_cache
    from ignition.preparation.scratch import ScratchArena
    from ignition.progress import StartupProgress, phase

    if not {'deliver_ple', 'after_layer'}.issubset(signature(PreparedDecoder.__call__).parameters):
        raise RuntimeError('use the private recipe source with hyperflare-qwen4-layer-pacing.patch applied')
    g = QWEN4_35B_GEOMETRY
    # Take a locally verified export-ready view, not a Hub ID, raw core or
    # arbitrary quantization variant. The separate pinned view check verifies
    # payload SHA-256s; do not reread every weight shard for each timed run.
    scripts = Path(__file__).resolve().parent.parent / 'scripts'
    sys.path.insert(0, str(scripts))
    try:
        from qwen4_view import MANIFESTS, require_pinned_set
    finally:
        sys.path.pop(0)
    pins = MANIFESTS['unbound']
    for name, (digest, size) in pins.assets.items():
        path = args.snapshot / Path(name).name  # Export views flatten tokenizer-compat.
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError('expected pinned Unbound export-ready checkpoint metadata')
        with path.open('rb') as file:
            if hashlib.file_digest(file, 'sha256').hexdigest() != digest:
                raise ValueError('Unbound checkpoint metadata does not match its pin')
    manifest = inspect_qwen38_checkpoint(args.snapshot)
    if manifest.geometry is not g or g.num_hidden_layers != QWEN4_LAYERS:
        raise ValueError('layer pacing requires the pinned Unbound Qwen4-35B target')
    named_shards = {path.name: path for path in manifest.shard_paths}
    require_pinned_set(manifest.snapshot, named_shards, pins.shards)
    if any(not path.is_file() or path.stat().st_size != pins.shards[name][1]
           for name, path in named_shards.items()):
        raise ValueError('Unbound checkpoint shard size mismatch')

    device = torch.device('cuda', 0)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(device) != (12, 1):
        raise ValueError('expose exactly one SM121 GPU (e.g. CUDA_VISIBLE_DEVICES=0)')
    torch.cuda.set_device(device)
    progress = StartupProgress()
    role_rows = 1 << (args.decode_streams - 1).bit_length()
    arrival_context = (args.prefill_tokens + args.arrival_decode_steps + 63) // 64 * 64
    decode_context = (args.decode_prompt_tokens + args.decode_steps + 63) // 64 * 64
    namespace = {'config': manifest.metadata_sha256['config.json'], 'headers': manifest.headers_sha256,
                 'world_size': 1, 'language_model_only': True, 'standalone_layer_pacing': 1,
                 'online_mxfp8': args.target_mxfp8}
    with ExitStack() as owners, torch.no_grad(), autotune_effort(args.autotune):
        session = owners.enter_context(preparation_session(device=device, checkpoint=g.name, namespace=namespace,
            autotune_effort=args.autotune, headroom_bytes=2 << 30))
        with phase(progress, 'Load Qwen4 target weights'):
            weights = ModelWeights.load(manifest, device, language_model_only=True,
                                        include_replicated_row_shard=False, online_mxfp8=args.target_mxfp8,
                                        progress=progress)
            if args.target_mxfp8 and weights.lm_head is None and weights.target_lm_head.dtype == torch.bfloat16:
                from hyperflare_recipes.components.vocabulary import mxfp8_draft_head

                weights = replace(weights, lm_head=mxfp8_draft_head(weights.target_lm_head))
                weights.tree.lm_head.weight = torch.nn.Parameter(
                    torch.empty(0, dtype=torch.bfloat16, device='meta'), requires_grad=False)
            release_page_cache(manifest.shard_paths)
        with phase(progress, 'Allocate private eager request roles'):
            # Only read-only weights/rotary data and the declaration scratch arena
            # are shared. Functional conversion releases the latter before use.
            rotary = RotaryTables.allocate(weights.tree.config.text_config, max(arrival_context, decode_context), device)
            workspace = ScratchArena(device, overlap=False)
            mapped = {}

            def role(name, context, prefill_tokens, rows):
                table = PLETable.load(manifest, device, tokens=max(prefill_tokens, rows), progress=progress)
                owners.callback(table.close)
                owners.callback(torch.cuda.synchronize, device)
                if table.scales is not None or len(table.sources) != 1:
                    raise ValueError('standalone PLE delivery requires the pinned FP8 table')
                frame = torch.zeros(1, dtype=torch.int32, device=device)
                table.sequence = torch.zeros(1, dtype=torch.int64, device=device)
                table.timings = ReadinessTimings.allocate(frame, 1)
                return TextRole(torch, device=device, context=context, prefill_tokens=prefill_tokens, rows=rows,
                                weights=weights, rotary=rotary, table=table, deliver=LocalPLE(torch, table, owners, mapped),
                                session=session, workspace=workspace, name=name)

            arrival = role('arrival', arrival_context, args.prefill_tokens, 1)
            background = role('background', decode_context, args.decode_prompt_tokens, role_rows)
            session.register_scratch(workspace)
        with phase(progress, 'Prepare kernels') as stage:
            session.tune(show_progress=True, console=stage.console)
        workspace.release_preparation()
        yield arrival, background, g, session


def statistics_ms(values):
    if not values:
        raise RuntimeError('no decode token gap overlaps the arrival prefill')
    ordered = sorted(values)
    return {'count': len(values), 'median': median(values),
            'p95': ordered[(95 * len(values) + 99) // 100 - 1],
            'p99': ordered[(99 * len(values) + 99) // 100 - 1], 'max': ordered[-1]}


def trial(torch, arrival, background, args, scheduler, long_prompt, background_prompts):
    """Replay identical requests through off/on schedules; keep all tokens private."""
    arrival.reset((long_prompt,), decode_steps=args.arrival_decode_steps)
    background.reset(background_prompts, decode_steps=args.decode_steps)
    active = len(background_prompts)
    short_tokens = len(background_prompts[0])
    background_output = []
    for slot, prompt in enumerate(background_prompts):
        background.prefill(slot, prompt)
        background_output.extend(background.outputs(slice(slot, slot + 1), generated=1, consumed=short_tokens))

    emissions = []
    decode_steps = 0

    def decode():
        nonlocal decode_steps
        background.decode()
        decode_steps += 1
        background_output.extend(background.outputs(slice(active), generated=1 + decode_steps,
                                                     consumed=short_tokens + decode_steps))
        emissions.append(perf_counter())

    decode()  # Steady decode before submitting the new prompt.
    events = []

    def boundary():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append(event)

    boundary()
    start = perf_counter()
    _, slices = scheduler.prefill(lambda after_layer: arrival.prefill(0, long_prompt, after_layer=after_layer),
                                 ready=lambda: decode_steps < args.decode_steps, decode=decode, boundary=boundary)
    boundary()
    arrival_output = list(arrival.outputs(slice(1), generated=1, consumed=len(long_prompt)))
    finish = perf_counter()
    for _ in range(decode_steps, args.decode_steps):
        decode()
    for step in range(1, args.arrival_decode_steps + 1):
        arrival.decode()
        arrival_output.extend(arrival.outputs(slice(1), generated=1 + step, consumed=len(long_prompt) + step))

    gaps = [1000 * gap for gap in overlap_gaps(emissions, start, finish)]
    metrics = {'arrival_ttft_ms': 1000 * (finish - start),
               'overlap_decode_gap_ms': statistics_ms(gaps),
               'overlap_decode_gaps_ms': gaps,
               'overlap_decode_gap_excess_250ms': sum(max(0, gap - 250) for gap in gaps),
               'background_decode_toks_s': (args.decode_steps - 1) * active / (emissions[-1] - emissions[0]),
               'interleaved_decode_rounds': len(slices) - 1,
               'prefill_slices': [{'layer_start': lo, 'layer_end_exclusive': hi,
                                   'stream_elapsed_ms': events[2*i].elapsed_time(events[2*i + 1])}
                                  for i, (lo, hi) in enumerate(slices)]}
    return metrics, arrival_output, background_output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True, help='verified Unbound export-ready checkpoint view')
    parser.add_argument('--prefill-tokens', type=int, default=4096, help='arrival prompt tokens in one forward')
    parser.add_argument('--decode-streams', type=int, choices=range(2, 9), default=3)
    parser.add_argument('--decode-prompt-tokens', type=int, default=128, help='initial prompt tokens for each background stream')
    parser.add_argument('--decode-steps', type=int, default=48, help='background decode rounds per trial')
    parser.add_argument('--arrival-decode-steps', type=int, default=4, help='post-prefill rounds to check continuation parity')
    parser.add_argument('--layers-per-slice', type=int, default=0, help='0 disables slicing; positive values compare against off')
    parser.add_argument('--rounds', type=int, default=3, help='number of measured trials per schedule after warmup')
    parser.add_argument('--autotune', choices=('off', 'default'), default='off')
    parser.add_argument('--target-mxfp8', action=argparse.BooleanOptionalAction, default=True,
                        help='convert eligible target projections as in the default serving profile')
    args = parser.parse_args(argv)
    for name in ('prefill_tokens', 'decode_prompt_tokens'):
        value = getattr(args, name)
        if not 64 <= value <= 4096 or value % 64:
            parser.error(f'{name.replace("_", "-")} must be a multiple of 64 in [64,4096]')
    if not 0 <= args.layers_per_slice < QWEN4_LAYERS:
        parser.error(f'layers-per-slice must be in [0,{QWEN4_LAYERS - 1}]')
    # Keep a live decode request at each boundary and at least one emitted token
    # after the full prefill, even with one-layer slices.
    interleaved = (QWEN4_LAYERS - 1) // args.layers_per_slice if args.layers_per_slice else 0
    minimum = 2 + interleaved
    if not minimum <= args.decode_steps <= 128:
        parser.error(f'decode-steps must be in [{minimum},128] for this slice size')
    if not 1 <= args.arrival_decode_steps <= 16 or not 1 <= args.rounds <= 10:
        parser.error('arrival-decode-steps must be in [1,16] and rounds in [1,10]')

    # Dynamic atomic MoE reductions can change even unsliced argmax paths.
    # Fix the reduction policy before importing the kernel registry, in this
    # standalone process only. This is not a release-core performance claim.
    os.environ['B12X_DYNAMIC_DETERMINISTIC_OUTPUT'] = '1'
    import torch

    with prepared_roles(torch, args) as (arrival, background, g, session):
        trials = {'whole': []}
        whole = LayerPacing(g.num_hidden_layers, 0)
        sliced = LayerPacing(g.num_hidden_layers, args.layers_per_slice)
        if args.layers_per_slice:
            trials['sliced'] = []
        schedulers = {'whole': whole, 'sliced': sliced}
        rng = Random(23504)
        # A shared synthetic fixture gives exact token counts and never emits user data.
        long_prompt = tuple(rng.randrange(256, 12000) for _ in range(args.prefill_tokens))
        background_prompts = [tuple(rng.randrange(256, 12000) for _ in range(args.decode_prompt_tokens))
                              for _ in range(args.decode_streams)]
        # Warm every actual prompt/decode shape once, outside measurement.
        reference = {}
        for name in trials:
            _, arrived, decoded = trial(torch, arrival, background, args, schedulers[name], long_prompt, background_prompts)
            reference[name] = (arrived, decoded)
        # SM121 PDL combines specialize on the first real decode. Freeze
        # only after warmup so timed trials cannot compile another kernel.
        session.freeze()
        for round_index in range(args.rounds):
            pair = {}
            for name in (trials if round_index % 2 == 0 else reversed(trials)):
                measured, arrival_tokens, background_tokens = trial(
                    torch, arrival, background, args, schedulers[name], long_prompt, background_prompts)
                trials[name].append(measured)
                pair[name] = (arrival_tokens, background_tokens)
                if pair[name] != reference[name]:
                    raise RuntimeError(f'{name} run is not repeatable; cannot attribute differences to layer slicing')
            if args.layers_per_slice:
                if trials['sliced'][-1]['interleaved_decode_rounds'] != interleaved:
                    raise RuntimeError('scheduled decode did not interleave at every requested layer boundary')
                if pair['sliced'][0] != pair['whole'][0]:
                    raise RuntimeError('arrival output differs between whole and sliced prefill')
                if pair['sliced'][1] != pair['whole'][1]:
                    raise RuntimeError('background output differs between whole and sliced prefill')

    payload = {'engine': 'standalone_qwen4_prepared_eager', 'target': 'Unbound',
               'target_mxfp8': args.target_mxfp8, 'kv': 'fp8', 'sampling': 'greedy_no_eos',
               'speculation': False, 'vision': False, 'gpu_concurrency': 'one_ordered_stream',
               'autotune': args.autotune, 'deterministic_dynamic_moe': True,
               'prefill_tokens': args.prefill_tokens, 'decode_streams': args.decode_streams,
               'decode_prompt_tokens': args.decode_prompt_tokens, 'decode_steps': args.decode_steps,
               'arrival_decode_steps': args.arrival_decode_steps, 'layers_per_slice': args.layers_per_slice,
               'token_parity': {'arrival': True, 'background': True} if args.layers_per_slice else None,
               'trials': trials}
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
