#!/usr/bin/env python3
"""Compare whole and layer-sliced prefill on the pinned local Qwen4 target.

This standalone eager experiment does not load, modify, or serve a Flare core.
Use the verified export-ready checkpoint view and managed Ignition 0.7.5 Python
with hyperflare-qwen4-layer-pacing.patch applied to a private recipe checkout.
All schedules use the same full target and eager operators, without speculation.
With --event-gap-ms, compare whole, fixed and deadline-driven execution under
the same additional short request released during the long prompt.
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
from time import perf_counter, sleep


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

    def prefill(self, forward, *, ready, decode, boundary=None, deadline=None,
                request_ready=None, request=None):
        if not self.layers_per_slice:
            return forward(None), ((0, self.layers),)
        ranges = []
        previous = layer = 0

        def after_layer(completed):
            nonlocal layer, previous
            if completed != layer + 1 or completed > self.layers:
                raise RuntimeError('prefill did not execute layers in order')
            layer = completed
            if layer == self.layers or layer - previous < self.layers_per_slice:
                return
            # The event clock observes GPU progress, including when only the
            # short request is pending. Never split simply to poll.
            due = deadline is None or deadline()
            run_decode = due and ready()
            if not run_decode and not (request_ready and request_ready()):
                return
            ranges.append((previous, layer))
            if boundary is not None:
                boundary()
            if run_decode:
                decode()
            if request_ready and request_ready():  # May have arrived during decode.
                request()
            if boundary is not None:
                boundary()
            previous = layer

        result = forward(after_layer)
        if layer != self.layers:
            raise RuntimeError('prefill did not execute the full layer stack')
        ranges.append((previous, self.layers))
        return result, tuple(ranges)


def decode_due(gap_ms, *, elapsed_ms, decode_ms, layer_ms, request_ms=0):
    """Would serving pending work and another layer risk a late next token?"""
    return elapsed_ms + request_ms + decode_ms + layer_ms >= gap_ms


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
                 session, workspace, name, lend_state=True):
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
        if lend_state:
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
def prepared_roles(torch, args, *, keep_bf16_head=False):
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
                if not keep_bf16_head:
                    weights.tree.lm_head.weight = torch.nn.Parameter(
                        torch.empty(0, dtype=torch.bfloat16, device='meta'), requires_grad=False)
            release_page_cache(manifest.shard_paths)
        with phase(progress, 'Allocate private eager request roles'):
            # Only read-only weights/rotary data and the declaration scratch arena
            # are shared. Functional conversion releases the latter before use.
            rotary = RotaryTables.allocate(weights.tree.config.text_config, max(arrival_context, decode_context), device)
            workspace = ScratchArena(device, overlap=False)
            mapped = {}
            tuning_rows = set()

            def role(name, context, prefill_tokens, rows):
                table = PLETable.load(manifest, device, tokens=max(prefill_tokens, rows), progress=progress)
                owners.callback(table.close)
                owners.callback(torch.cuda.synchronize, device)
                if table.scales is not None or len(table.sources) != 1:
                    raise ValueError('standalone PLE delivery requires the pinned FP8 table')
                frame = torch.zeros(1, dtype=torch.int32, device=device)
                table.sequence = torch.zeros(1, dtype=torch.int64, device=device)
                table.timings = ReadinessTimings.allocate(frame, 1)
                # One borrowed tuning arena per recurrent layout (device and
                # geometry are fixed). Live states remain private even when
                # both arrivals use the same single-request layout.
                lend = rows not in tuning_rows
                tuning_rows.add(rows)
                return TextRole(torch, device=device, context=context, prefill_tokens=prefill_tokens, rows=rows,
                                weights=weights, rotary=rotary, table=table, deliver=LocalPLE(torch, table, owners, mapped),
                                session=session, workspace=workspace, name=name, lend_state=lend)

            arrival = role('arrival', arrival_context, args.prefill_tokens, 1)
            background = role('background', decode_context, args.decode_prompt_tokens, role_rows)
            request = (role('request', decode_context, args.decode_prompt_tokens, 1)
                       if args.event_gap_ms else None)
            session.register_scratch(workspace)
        with phase(progress, 'Prepare kernels') as stage:
            session.tune(show_progress=True, console=stage.console)
        workspace.release_preparation()
        yield arrival, background, request, g, session


def statistics_ms(values):
    if not values:
        raise RuntimeError('no decode token gap overlaps the arrival prefill')
    ordered = sorted(values)
    return {'count': len(values), 'median': median(values),
            'p95': ordered[(95 * len(values) + 99) // 100 - 1],
            'p99': ordered[(99 * len(values) + 99) // 100 - 1], 'max': ordered[-1]}


def compare_trials(event, control):
    """Descriptive Pareto grade on median paired latency/cost deltas, not significance."""
    metrics = {'worst_gap': lambda t: t['all_decode_gap_ms']['max'],
               'arrival_ttft': lambda t: t['arrival_ttft_ms'],
               'request_ttft': lambda t: t['request_ttft_ms'],
               'workload': lambda t: t['workload_ms']}
    delta = {key: median(get(a) - get(b) for a, b in zip(event, control, strict=True))
             for key, get in metrics.items()}
    wins = any(value < 0 for value in delta.values())
    losses = any(value > 0 for value in delta.values())
    grade = ('tradeoff' if losses else 'better') if wins else ('worse' if losses else 'tie')
    return {'median_paired_delta_ms': delta, 'grade': grade}


def trial(torch, arrival, background, args, scheduler, long_prompt, background_prompts,
          *, request, request_prompt, adaptive):
    """Replay identical requests under each schedule; keep all tokens private."""
    if request is not None:
        request.reset((request_prompt,), decode_steps=0)
    arrival.reset((long_prompt,), decode_steps=args.arrival_decode_steps)
    background.reset(background_prompts, decode_steps=args.decode_steps)
    active = len(background_prompts)
    short_tokens = len(background_prompts[0])
    background_output = []
    for slot, prompt in enumerate(background_prompts):
        submitted = perf_counter()
        background.prefill(slot, prompt)
        background_output.extend(background.outputs(slice(slot, slot + 1), generated=1, consumed=short_tokens))
    # The last background prompt has the same prefill length as the short
    # request. Its first token has already synchronized this stream.
    short_ms = 1000 * (perf_counter() - submitted)

    emissions = []
    decode_steps = 0
    decode_ms = 0

    def decode():
        nonlocal decode_steps, decode_ms
        submitted = perf_counter()
        background.decode()
        decode_steps += 1
        background_output.extend(background.outputs(slice(active), generated=1 + decode_steps,
                                                     consumed=short_tokens + decode_steps))
        emissions.append(perf_counter())
        decode_ms = 1000 * (emissions[-1] - submitted)

    decode()  # Steady decode before submitting the new prompt.
    events = []

    def boundary():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append(event)

    request_output = None
    request_start = request_finish = None
    progress = torch.cuda.Event() if adaptive else None

    def request_ready():
        return request_output is None and perf_counter() >= release

    def serve_request():
        nonlocal request_output, request_start, request_finish
        request_start = perf_counter()
        request.prefill(0, request_prompt)
        request_output = request.outputs(slice(1), generated=1, consumed=short_tokens)
        request_finish = perf_counter()

    def deadline():
        nonlocal last_layer
        # Host enqueue time can run many layers ahead of the GPU. Charge
        # synchronization to this arm, and exclude time spent on other roles
        # from the latest layer estimate.
        progress.record()
        progress.synchronize()
        now = perf_counter()
        layer_ms = 1000 * (now - max(last_layer, emissions[-1], request_finish or start))
        last_layer = now
        return decode_due(args.event_gap_ms, elapsed_ms=1000 * (now - emissions[-1]),
                          decode_ms=decode_ms, layer_ms=layer_ms,
                          request_ms=short_ms if request_ready() else 0)

    boundary()
    start = last_layer = perf_counter()
    release = start + args.request_at_ms / 1000
    # Reserve a post-prefill emission so a scheduler can't hide the tail gap.
    _, slices = scheduler.prefill(
        lambda after_layer: arrival.prefill(0, long_prompt, after_layer=after_layer),
        ready=lambda: decode_steps < args.decode_steps - 1, decode=decode, boundary=boundary,
        deadline=deadline if adaptive else None,
        request_ready=request_ready if request is not None else None, request=serve_request)
    boundary()
    arrival_output = list(arrival.outputs(slice(1), generated=1, consumed=len(long_prompt)))
    finish = perf_counter()
    interleaved = decode_steps - 1
    for _ in range(decode_steps, args.decode_steps):
        decode()
        if request is not None and request_ready():
            serve_request()
    for step in range(1, args.arrival_decode_steps + 1):
        if request is not None and request_ready():
            serve_request()
        arrival.decode()
        arrival_output.extend(arrival.outputs(slice(1), generated=1 + step, consumed=len(long_prompt) + step))
    if request is not None and request_output is None:
        sleep(max(0, release - perf_counter()))
        serve_request()
    end = perf_counter()

    gaps = [1000 * gap for gap in overlap_gaps(emissions, start, finish)]
    metrics = {'arrival_ttft_ms': 1000 * (finish - start),
               'overlap_decode_gap_ms': statistics_ms(gaps),
               'overlap_decode_gaps_ms': gaps,
               'overlap_decode_gap_excess_250ms': sum(max(0, gap - 250) for gap in gaps),
               'background_decode_toks_s': (args.decode_steps - 1) * active / (emissions[-1] - emissions[0]),
               'interleaved_decode_rounds': interleaved,
               'workload_ms': 1000 * (end - start),
               'all_decode_gap_ms': statistics_ms([1000 * (b - a) for a, b in zip(emissions, emissions[1:])]),
               'prefill_slices': [{'layer_start': lo, 'layer_end_exclusive': hi,
                                   'stream_elapsed_ms': events[2*i].elapsed_time(events[2*i + 1])}
                                  for i, (lo, hi) in enumerate(slices)]}
    if request is not None:
        metrics.update(request_ttft_ms=1000 * (request_finish - release),
                       request_queue_ms=1000 * (request_start - release),
                       request_during_prefill=request_finish < finish,
                       overlap_deadline_misses=sum(gap > args.event_gap_ms for gap in gaps),
                       overlap_deadline_excess_ms=sum(max(0, gap - args.event_gap_ms) for gap in gaps))
    return metrics, (arrival_output, background_output, request_output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True, help='verified Unbound export-ready checkpoint view')
    parser.add_argument('--prefill-tokens', type=int, default=4096, help='arrival prompt tokens in one forward')
    parser.add_argument('--decode-streams', type=int, choices=range(2, 9), default=3)
    parser.add_argument('--decode-prompt-tokens', type=int, default=128, help='initial prompt tokens for each background stream')
    parser.add_argument('--decode-steps', type=int, default=48, help='background decode rounds per trial')
    parser.add_argument('--arrival-decode-steps', type=int, default=4, help='post-prefill rounds to check continuation parity')
    parser.add_argument('--layers-per-slice', type=int, default=0, help='0 disables slicing; positive values compare against off')
    parser.add_argument('--event-gap-ms', type=float, default=0,
                        help='positive decode gap budget adds event pacing and a short prompt to all arms')
    parser.add_argument('--request-at-ms', type=float, default=320,
                        help='short prompt release offset from long prompt submission, in event comparison')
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
    if not 0 <= args.event_gap_ms <= 10000 or not 0 <= args.request_at_ms <= 10000:
        parser.error('event-gap-ms and request-at-ms must be in [0,10000]')
    if args.event_gap_ms and not args.layers_per_slice:
        parser.error('event comparison requires a positive --layers-per-slice for the fixed control')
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

    with prepared_roles(torch, args) as (arrival, background, request, g, session):
        schedulers = {'whole': LayerPacing(g.num_hidden_layers, 0)}
        if args.layers_per_slice:
            schedulers['sliced'] = LayerPacing(g.num_hidden_layers, args.layers_per_slice)
        if args.event_gap_ms:
            schedulers['event'] = LayerPacing(g.num_hidden_layers, 1)
        trials = {name: [] for name in schedulers}
        rng = Random(23504)
        # A shared synthetic fixture gives exact token counts and never emits user data.
        long_prompt = tuple(rng.randrange(256, 12000) for _ in range(args.prefill_tokens))
        background_prompts = [tuple(rng.randrange(256, 12000) for _ in range(args.decode_prompt_tokens))
                              for _ in range(args.decode_streams)]
        request_prompt = tuple(rng.randrange(256, 12000) for _ in range(args.decode_prompt_tokens)) if request else None

        def run(name):
            return trial(torch, arrival, background, args, schedulers[name], long_prompt, background_prompts,
                         request=request, request_prompt=request_prompt, adaptive=name == 'event')

        # Warm every actual prompt/decode shape once, outside measurement.
        reference = {}
        for name in trials:
            _, reference[name] = run(name)
        # SM121 PDL combines specialize on the first real decode. Freeze
        # only after warmup so timed trials cannot compile another kernel.
        session.freeze()
        for round_index in range(args.rounds):
            order = list(trials)
            offset = round_index % len(order)
            for name in order[offset:] + order[:offset]:
                measured, outputs = run(name)
                trials[name].append(measured)
                if outputs != reference[name]:
                    raise RuntimeError(f'{name} run is not repeatable; cannot attribute differences to layer slicing')
                if outputs != reference['whole']:
                    raise RuntimeError(f'{name} token output differs from whole prefill')
                if name == 'sliced' and measured['interleaved_decode_rounds'] != interleaved:
                    raise RuntimeError('scheduled decode did not interleave at every requested layer boundary')

    payload = {'engine': 'standalone_qwen4_prepared_eager', 'target': 'Unbound',
               'target_mxfp8': args.target_mxfp8, 'kv': 'fp8', 'sampling': 'greedy_no_eos',
               'speculation': False, 'vision': False, 'gpu_concurrency': 'one_ordered_stream',
               'autotune': args.autotune, 'deterministic_dynamic_moe': True,
               'prefill_tokens': args.prefill_tokens, 'decode_streams': args.decode_streams,
               'decode_prompt_tokens': args.decode_prompt_tokens, 'decode_steps': args.decode_steps,
               'arrival_decode_steps': args.arrival_decode_steps, 'layers_per_slice': args.layers_per_slice,
               'token_parity': {'arrival': True, 'background': True} if args.layers_per_slice else None,
               'trials': trials}
    if args.event_gap_ms:
        payload['token_parity']['request'] = True
        payload.update(event_gap_ms=args.event_gap_ms, request_at_ms=args.request_at_ms,
                       request_tokens=args.decode_prompt_tokens, request_generated_tokens=1,
                       event_vs={name: compare_trials(trials['event'], trials[name])
                                 for name in ('whole', 'sliced')})
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
