#!/usr/bin/env python3
"""HiDraft selection ablation on the real Unbound target and Dari DFlash2.

Use the managed Ignition Python and a private recipe tree patched with
hyperflare-qwen4-hidraft.patch. No exported core or server is opened. This is
an eager single-request greedy verifier, NOT a serving throughput benchmark:
target tokens are evaluated serially until the first rejection, or through a
bonus token. No rejected inputs ever enter target state. Every arm uses the
same native draft ring, RoPE, projections, causal block and selector. Guided
arms retain an additional exact FP8 archive in device memory (not a host tier).
Reference: https://github.com/sgl-project/sglang/issues/57142
"""

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

from bench_layers import LocalPLE, TextRole


PAGE = 64
WINDOW = 2048
TAP = 19  # middle QSA layer (zero-based); also one of Dari's feature taps
ARMS = ('local', 'dense', 'qsa')


def advance(proposals, target, output, limit):
    """Commit the matching prefix and one target replacement/bonus, up to limit."""
    accepted = 0
    for proposal in proposals:
        actual = target()
        output.append(actual)
        if actual != proposal:
            return accepted, accepted + 1
        accepted += 1
        if len(output) == limit:
            return accepted, accepted
    output.append(target())
    return accepted, accepted


def dense_mass(torch, query, keys, descale, n):
    """Mean across query heads of normalized target attention mass per page.

    TextRole's one private row has an identity block table. Do GQA in groups
    rather than expanding the paged KV tensor to the number of query heads.
    """
    _, page, heads, dim = keys.shape
    k = keys.view(-1, heads, dim)[:n].float().permute(1, 2, 0)
    q = query.float().reshape(heads, -1, dim)
    scores = torch.bmm(q, k) * (descale.reshape(()) / dim**0.5)
    probs = scores.softmax(-1).mean((0, 1))
    return torch.nn.functional.pad(probs, (0, -n % page)).view(-1, page).sum(-1)


def qsa_mass(torch, selected, groups, n):
    """Vote with the actual selected token IDs, or four tokens per BQ4 group."""
    width = 4 if groups else 1
    ids = selected.long()
    valid = (ids >= 0) & (ids < n // width)
    pages = (ids * width // PAGE).masked_fill(~valid, 0)
    votes = torch.zeros((n + PAGE - 1) // PAGE, device=ids.device, dtype=torch.int32)
    return votes.scatter_add_(0, pages, valid.int() * width)


def select_positions(torch, mass, n, window, recent):
    """Keep complete old pages disjoint from the contiguous newest suffix."""
    count = (window - recent) // PAGE
    far = mass[:(n - recent) // PAGE]
    # Favor newer pages on ties; retain original chronological order in attention.
    ranked = far.flip(0).argsort(descending=True, stable=True)[:count]
    pages = (far.numel() - 1 - ranked).sort().values
    offsets = torch.arange(PAGE, device=mass.device)
    return torch.cat(((pages[:, None] * PAGE + offsets).flatten(),
                      torch.arange(n - recent, n, device=mass.device)))


def stage(torch, ring, archive, positions, n):
    # Staging reads (start - window + i) % window. Rotate the small index
    # vector, not the KV payload. Bytes include the original RoPE rotation.
    physical = positions.roll(n % ring.shape[1])
    torch.index_select(archive, 1, physical, out=ring)


class DraftRing:
    """A private, one-slot pool compatible with the native FP8 writer and reader."""

    def __init__(self, torch, config, shard, device):
        from hyperflare_recipes.components.dflash2_geometry import draft_context_specs

        specs = list(draft_context_specs(config, shard))
        shape = specs[0][1]
        if shape[0] != WINDOW or any(s != shape or t != torch.float8_e4m3fn for _, s, t in specs):
            raise ValueError('expected equal FP8 K/V regions in a 2048-token Dari ring')
        self.data = torch.empty((len(specs), *shape), dtype=torch.uint8, device=device)
        self.views = {name: self.data[i:i + 1].view(dtype) for i, (name, _, dtype) in enumerate(specs)}

    def reserved_region(self, name):
        return self.views[name]


class Dari:
    def __init__(self, torch, device, session, workspace, role, weights, draft, head):
        from hyperflare_recipes.components.dflash2 import DraftScratch, PreparedContext, PreparedDraft
        from hyperflare_recipes.components.paged_batch import Metadata
        from hyperflare_recipes.recipes.qwen38.dflash import draft_embedding

        config, g = weights.hidraft_config, weights.geometry
        self.torch, self.device, self.config = torch, device, config
        self.ring = DraftRing(torch, config, weights.shard, device)
        self.inputs = role.decoders['decode'].state.inputs
        self.slot = torch.zeros(1, dtype=torch.int64, device=device)
        self.lengths = torch.full((1,), config.block_size, dtype=torch.int32, device=device)
        self.starts = torch.zeros_like(self.slot)
        self.tokens = torch.full((1, config.block_size), config.noise_token, dtype=torch.int64, device=device)
        facade = SimpleNamespace(config=SimpleNamespace(draft=config, text={
            'hidden_size': g.hidden_size, 'vocab_size': g.vocab_size}), draft=draft, shard=weights.shard)
        self.context = {}
        self.counts = {}
        for count in (WINDOW, 1):
            self.counts[count] = torch.full((1,), count, dtype=torch.int32, device=device)
            example = torch.empty((count, g.hidden_size * len(config.target_layers)), device=device,
                                  dtype=torch.bfloat16)
            self.context[count] = PreparedContext(facade, example, None, self.ring,
                session=session, name=f'hidraft.context{count}', workspace=workspace,
                runtime=None, coordinator=None).functional()
        block = config.block_size
        scratch = DraftScratch.allocate(config, weights.shard, block, device)
        meta = Metadata.allocate(block, 1, role.pages_per_row, device, samples=block)
        embedding = draft_embedding(weights.tree.model.language_model.embed_tokens.weight, weights.shard)
        self.propose = PreparedDraft(facade, scratch, meta, self.ring,
            runtime=None, vocabulary_runtime=None, embedding_runtime=None, coordinator=None,
            session=session, name='hidraft.draft', workspace=workspace, embedding=embedding,
            head=head, output_multiplier=1., final_logit_softcapping=None,
            valid_vocabulary=getattr(g, 'valid_vocab_size', g.vocab_size), logit_slice=(1, block))

    def __call__(self, n, seed):
        from hyperflare_recipes.components.paged_batch import Metadata

        self.tokens[0, 0] = seed
        self.starts.fill_(n)
        block = self.config.block_size
        meta = Metadata.pack(self.starts, self.lengths, self.slot, self.inputs.page_tables,
            self.tokens, self.inputs.live_rows, token_capacity=block, sample_count=block)
        logits, features, _ = self.propose(meta)
        selector = self.propose.selector
        unary, ids = selector.prepare_shortlists(logits.unsqueeze(0), features=features)
        previous = self.tokens[:, 0]
        proposals = []
        for i in range(block - 1):
            scores = selector.score_shortlist(previous, i, features, unary, ids)
            previous = ids[:, i].gather(1, scores.argmax(-1, keepdim=True)).flatten()
            proposals.append(previous)
        return self.torch.cat(proposals).tolist()


class Request:
    """Own this generation's selector evidence, KV archive and target cursor."""

    def __init__(self, role, dari, arm, recent, tokens, steps, source_end):
        self.role, self.dari, self.arm, self.recent = role, dari, arm, recent
        self.torch = role.torch
        self.n = self.generated = self.staged = self.distant = self.score_bytes = 0
        self.ring = ring = dari.ring.data
        ring.zero_()
        self.archive = None if arm == 'local' else ring.new_empty((len(ring), len(tokens) + steps, *ring.shape[2:]))
        self.evidence = None
        self.group_rows = self.token_rows = 0
        self.guided_mass = 0
        self.source_end, self.source_hits = source_end, 0
        role.reset((tokens,), decode_steps=steps)
        self.events = []

    def capture(self, query, selected, groups):
        if self.arm == 'dense':
            self.evidence = query[-1].clone()
        else:
            self.evidence = selected[-1].clone(), groups
            self.group_rows += int(groups)
            self.token_rows += int(not groups)

    def consume(self, mode):
        role = self.role
        decoder = role.decoders[mode]
        size = decoder.tokens
        role.sequence.add_(1)
        runtime = decoder.state.begin_runtime()
        tap = decoder.layers[TAP][1]
        self.evidence = None
        tap.hidraft_sink = self.capture if self.archive is not None and self.n + size > WINDOW else None
        try:
            _, _, auxiliary, _ = decoder(runtime, deliver_ple=role.deliver)
        finally:
            tap.hidraft_sink = None
        # One target prefill launch may be twice the ring size. Archive each
        # complete window before the next scatter, and never commit padding.
        for i, part in enumerate(auxiliary.draft_features.split(WINDOW)):
            count = len(part)
            if self.archive is None and (i + 1) * WINDOW < size:
                # Match compact local prefill: only project the suffix which
                # survives this launch. Guided arms must pay for every page.
                self.n += count
                continue
            rows = slice(i * WINDOW, i * WINDOW + count)
            positions = runtime.qsa.query_positions[rows]
            meta = SimpleNamespace(positions=positions, starts=positions[:1],
                rotary_positions=runtime.qsa.rope_positions[rows],
                requests=runtime.qsa.request_ids[rows], state_rows=self.dari.slot)
            self.dari.context[count](part, self.dari.counts[count], meta)
            if self.archive is not None:
                offset = self.n % WINDOW
                self.archive[:, self.n:self.n + count].copy_(self.ring[:, offset:offset + count])
            self.n += count
        if mode == 'decode' or self.n == self.prompt_size:
            self.generated += 1
            return role.outputs(slice(1), generated=self.generated, consumed=self.n)[0]

    def prefill(self, tokens):
        decoder = self.role.decoders['prefill']
        inputs = decoder.state.inputs
        self.prompt_size = len(tokens)
        inputs.row_slot_ids[0] = 0
        inputs.row_generations[0] = self.role.generation
        inputs.live_rows.fill_(1)
        inputs.query_lengths[0] = decoder.tokens
        for begin in range(0, len(tokens), decoder.tokens):
            chunk = tokens[begin:begin + decoder.tokens]
            inputs.sample_enabled.fill_(int(begin + len(chunk) == len(tokens)))
            inputs.token_ids[:len(chunk)].copy_(self.torch.as_tensor(chunk, dtype=self.torch.int64))
            seed = self.consume('prefill')
        return seed

    def retrieve(self):
        if self.archive is None or self.n <= WINDOW:
            return
        torch, n = self.torch, self.n
        if self.evidence is None:
            raise RuntimeError('the HiDraft recipe did not publish target attention evidence')
        if self.arm == 'dense':
            keys = self.role.cache[TAP].main_k_cache
            scale = self.role.decoders['decode'].layers[TAP][1].constants['k_descale']
            mass = dense_mass(torch, self.evidence, keys, scale, n)
            self.score_bytes += n * keys[0, 0].nbytes
        else:
            selected, groups = self.evidence
            # BQ4 does not materialize group scratch for fully dense rows.
            if groups and n // 4 <= selected.numel():
                selected = torch.arange(n // 4, device=selected.device)
            mass = qsa_mass(torch, selected, groups, n)
            self.score_bytes += selected.nbytes
        positions = select_positions(torch, mass, n, WINDOW, self.recent)
        self.guided_mass += mass[positions[:-self.recent:PAGE] // PAGE].sum()
        stage(torch, self.ring, self.archive, positions, n)
        self.staged += 1
        self.distant += (positions < n - WINDOW).sum()
        self.source_hits += (positions < self.source_end).sum()

    def trial(self, tokens, steps):
        torch = self.torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        output = [self.prefill(tokens)]
        prefill_end = perf_counter()
        accepted = compared = 0
        while len(output) <= steps:
            events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(4))
            events[0].record()
            self.retrieve()
            events[1].record()
            proposals = self.dari(self.n, output[-1])
            events[2].record()
            hits, checked = advance(proposals, lambda: self.consume('decode'), output, steps + 1)
            events[3].record()
            self.events.append(events)
            accepted += hits
            compared += checked
        torch.cuda.synchronize()
        end = perf_counter()
        latency = {key: [e[i].elapsed_time(e[i + 1]) for e in self.events]
                   for i, key in enumerate(('select_stage', 'draft', 'verify_absorb'))}
        if self.arm == 'qsa' and self.staged and not int(self.guided_mass):
            raise RuntimeError('no target QSA votes on any selected far page')
        rounds = len(self.events)
        return output, dict(arm=self.arm, rounds=rounds, accepted=accepted, compared=compared,
            proposed=rounds * 7, accepted_per_round=accepted / rounds,
            accepted_per_proposed=accepted / (rounds * 7), accepted_per_compared=accepted / compared,
            tokens_per_round=steps / rounds, prefill_ms=(prefill_end - start) * 1000,
            serial_decode_ms=(end - prefill_end) * 1000, round_ms=latency,
            median_ms={k: median(v) for k, v in latency.items()},
            total_ms={k: sum(v) for k, v in latency.items()},
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), ring_bytes=self.ring.nbytes,
            archive_bytes=self.archive.nbytes if self.archive is not None else 0,
            staged_bytes=self.staged * self.ring.nbytes, selector_input_bytes=self.score_bytes,
            outside_native_window_tokens=int(self.distant), guided_rounds=self.staged,
            mean_source_coverage=int(self.source_hits) / (self.staged * self.source_end) if self.staged else None,
            mean_far_mass_or_votes=float(self.guided_mass) / self.staged if self.staged else None,
            qsa_group_rows=self.group_rows, qsa_token_rows=self.token_rows)


def pinned_manifest(snapshot):
    """As in bench_layers: accept a locally verified, flattened Unbound view only."""
    from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    try:
        from qwen4_view import MANIFESTS, require_pinned_set
    finally:
        sys.path.pop(0)
    pins = MANIFESTS['unbound']
    for name, (digest, size) in pins.assets.items():
        path = snapshot / Path(name).name
        with path.open('rb') as stream:
            if path.stat().st_size != size or hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError(f'not the pinned Unbound export view: {path.name}')
    manifest = inspect_qwen38_checkpoint(snapshot)
    shards = {p.name: p for p in manifest.shard_paths}
    require_pinned_set(snapshot, shards, pins.shards)
    if manifest.geometry is not QWEN4_35B_GEOMETRY or any(
            p.stat().st_size != pins.shards[name][1] for name, p in shards.items()):
        raise ValueError('expected a verified Unbound Qwen4-35B export view')
    return manifest


@contextmanager
def prepared(torch, args, manifest):
    from b12x.preparation import autotune_effort
    from hyperflare_recipes.components.dflash2_weights import DraftWeights
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
    from hyperflare_recipes.recipes.qwen38.attention import RotaryTables
    from hyperflare_recipes.recipes.qwen38.decoder import ModelWeights
    from hyperflare_recipes.recipes.qwen38.draft_config import draft_spec, load
    from hyperflare_recipes.recipes.qwen38.ple import PLETable
    from hyperflare_recipes.recipes.qwen38.tuning import preparation_session
    from ignition.components.readiness import ReadinessTimings
    from ignition.preparation.host_memory import release_page_cache
    from ignition.preparation.scratch import ScratchArena
    from ignition.progress import StartupProgress, phase

    if 'hidraft_config' not in ModelWeights.__dataclass_fields__:
        raise RuntimeError('apply hyperflare-qwen4-hidraft.patch to a private recipe checkout')
    device = torch.device('cuda', 0)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(device) != (12, 1):
        raise ValueError('expose exactly one SM121 GPU')
    torch.cuda.set_device(device)
    g = manifest.geometry
    spec = draft_spec(g, 'dari')
    spec.verify(args.draft)
    config = load(args.draft, geometry=g)
    capacity = (args.tokens + args.steps + config.block_size + PAGE - 1) // PAGE * PAGE
    config.validate_context(capacity)
    chunk = 4096 if args.tokens % 4096 == 0 else WINDOW
    namespace = dict(config=manifest.metadata_sha256['config.json'], headers=manifest.headers_sha256,
                     world_size=1, online_mxfp8=True, standalone_hidraft=1, draft=spec.revision)
    progress = StartupProgress()
    with ExitStack() as owners, torch.no_grad(), autotune_effort(args.autotune):
        session = owners.enter_context(preparation_session(device=device, checkpoint=g.name,
            namespace=namespace, autotune_effort=args.autotune, headroom_bytes=2 << 30))
        with phase(progress, 'Load Unbound MXFP8 and Dari'):
            weights = ModelWeights.load(manifest, device, language_model_only=True,
                include_replicated_row_shard=False, online_mxfp8=True, progress=progress)
            draft_head = nvfp4_draft_head(weights.target_lm_head)
            weights = replace(weights, lm_head=mxfp8_draft_head(weights.target_lm_head), hidraft_config=config)
            weights.tree.lm_head.weight = torch.nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device='meta'), requires_grad=False)
            release_page_cache(manifest.shard_paths)
            draft = DraftWeights.load(args.draft, config, device, weights.shard,
                                      progress=progress, online_mxfp8=True)
        with phase(progress, 'Prepare single-request target and draft'):
            workspace = ScratchArena(device, overlap=False)
            table = PLETable.load(manifest, device, tokens=chunk, progress=progress)
            owners.callback(table.close)
            owners.callback(torch.cuda.synchronize, device)
            if table.scales is not None or len(table.sources) != 1:
                raise ValueError('expected the pinned FP8 PLE table')
            frame = torch.zeros(1, dtype=torch.int32, device=device)
            table.sequence = torch.zeros(1, dtype=torch.int64, device=device)
            table.timings = ReadinessTimings.allocate(frame, 1)
            role = TextRole(torch, device=device, context=capacity, prefill_tokens=chunk, rows=1,
                weights=weights, rotary=RotaryTables.allocate(weights.tree.config.text_config, capacity, device),
                table=table, deliver=LocalPLE(torch, table, owners, {}), session=session,
                workspace=workspace, name='hidraft.target')
            # Admission covers the full prompt. Request.prefill submits only
            # decoder.tokens per launch and retains the same continuation.
            role.prefill_tokens = args.tokens
            dari = Dari(torch, device, session, workspace, role, weights, draft, draft_head)
            session.register_scratch(workspace)
        with phase(progress, 'Prepare kernels') as phase_state:
            session.tune(show_progress=True, console=phase_state.console)
        workspace.release_preparation()
        yield role, dari, spec.revision


def benchmark_prompt(tokenizer, size, seed, task):
    """Place the record (or source file) up front, outside the native local window."""
    rng = Random(seed)
    words = 'red blue tan pink gold green black white orange brown gray purple yellow'.split()

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    if task == 'edit':
        from bench_locality import fixture
        _, _, source, replacement, expected = fixture(seed)
        prefix = encode('<|im_start|>user\nOriginal file registry.py:\n' + source + '\nEnd of file.\n')
        instruction = ('Ignore the other records. Replace only the matching line of registry.py with:\n'
                       + replacement + '\nReturn the entire updated REGISTRY dictionary exactly. Preserve all '
                       'other characters including indentation and line breaks. No comments or Markdown.')
    else:
        expected = ' '.join(rng.choice(words) for _ in range(256))
        prefix = encode('<|im_start|>user\nHere is the record to copy.\nKEY: ' + expected + '\nEND KEY\n')
        instruction = ('Copy all words in the KEY record from the beginning, in order and exactly as written.'
                       ' Respond only with the space-separated words after KEY: without the label.')
    suffix = encode('\n' + instruction + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    padding = size - len(prefix) - len(suffix)
    if padding < 0:
        raise ValueError('prompt does not fit')
    filler = []
    while len(filler) < padding:
        filler.extend(encode('Other record: ' + ' '.join(rng.choice(words) for _ in range(24)) + '\n'))
    return tuple(prefix + filler[:padding] + suffix), expected, len(prefix)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path, help='verified Unbound export view')
    parser.add_argument('--draft', required=True, type=Path, help='pinned local Dari snapshot')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tokens', type=int, default=4096, help='prompt length; multiple of 2048')
    parser.add_argument('--steps', type=int, default=64, help='target tokens after the prompt seed')
    parser.add_argument('--recent', type=int, default=512)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=57142)
    parser.add_argument('--task', choices=('copy', 'edit'), default='copy')
    parser.add_argument('--vary-seed', action='store_true', help='use a new matched source for each rotation')
    parser.add_argument('--autotune', choices=('off', 'default'), default='off')
    args = parser.parse_args(argv)
    if args.tokens < WINDOW or args.tokens % WINDOW or args.tokens + args.steps + 8 > 262144:
        parser.error('tokens must be a positive multiple of 2048 fitting the context with steps + 8')
    if not 1 <= args.steps <= 192 or not 1 <= args.repeats <= 20:
        parser.error('steps must be in [1,192] and repeats in [1,20]')
    if not 0 < args.recent < WINDOW or args.recent % PAGE:
        parser.error('recent must be a positive multiple of 64 below 2048')
    if args.output.exists() or args.output.is_symlink():
        parser.error('choose a new output path')
    os.environ['B12X_DYNAMIC_DETERMINISTIC_OUTPUT'] = '1'
    import torch
    from tokenizers import Tokenizer

    manifest = pinned_manifest(args.snapshot)
    tokenizer = Tokenizer.from_file(str(args.snapshot / 'tokenizer.json'))
    tokens, expected, source_end = benchmark_prompt(tokenizer, args.tokens, args.seed, args.task)
    results = []
    with prepared(torch, args, manifest) as (role, dari, revision):
        # Warm every target/draft shape, selection and non-aligned ring wrap.
        for arm in ARMS:
            Request(role, dari, arm, args.recent, tokens, min(args.steps, 9), source_end).trial(tokens, min(args.steps, 9))
        reference = None
        for repeat in range(args.repeats):
            seed = args.seed + repeat if args.vary_seed else args.seed
            if repeat and args.vary_seed:
                tokens, expected, source_end = benchmark_prompt(tokenizer, args.tokens, seed, args.task)
                reference = None
            prompt_sha = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
            order = ARMS[repeat % len(ARMS):] + ARMS[:repeat % len(ARMS)]
            for arm in order:
                output, row = Request(role, dari, arm, args.recent, tokens, args.steps, source_end).trial(tokens, args.steps)
                if reference is None:
                    reference = output
                text = tokenizer.decode(output, skip_special_tokens=False)
                row.update(repeat=repeat, seed=seed, exact_target_parity=output == reference,
                           prefix_correct=bool(text) and expected.startswith(text),
                           prompt_sha256=prompt_sha, source_tokens=source_end,
                           output_sha256=hashlib.sha256(json.dumps(output).encode()).hexdigest())
                results.append(row)
                print(json.dumps({k: v for k, v in row.items() if k != 'round_ms'}), flush=True)
    report = dict(experiment='eager_serial_greedy_hidraft', target='unbound', draft_revision=revision,
                  task=args.task, prompt_tokens=args.tokens, steps=args.steps, seed=args.seed, vary_seed=args.vary_seed,
                  window=WINDOW, recent=args.recent, page_tokens=PAGE, target_layer=TAP,
                  prefill_chunk=role.decoders['prefill'].tokens, results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as file:
        print(json.dumps(report, indent=2, allow_nan=False), file=file)
    if not all(row['exact_target_parity'] for row in results):
        raise RuntimeError('target output divergence; do not compare timings')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
