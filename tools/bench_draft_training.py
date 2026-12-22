#!/usr/bin/env python3
"""Probe adapting pinned Dari Agent to Unbound; no server, downloads or saved model.

Use the managed Ignition Python, the private layer-pacing recipe from bench_layers
and an already verified Unbound FP8 PLE view. Only the final Dari decoder layer
and output RMSNorm are updated. The quantized eager teacher uses the same
MXFP8 projection policy as serving by default. Training uses the frozen BF16
head with BF16 draft activations, not the serving NVFP4 draft projection.
This is a one-block pilot, NOT a reproduction of the full Dari training run.
"""

import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace


# Synthetic continuations only. The first three are training prompts.
FIXTURES = (
    ('code', 'Write Python to sum even numbers in a list.', 'def sum_even(numbers):\n    return sum('),
    ('edit', 'Patch the missing timeout in fetch.py.', '```diff\n-    requests.get(url)\n+    requests.get('),
    ('agent', 'Find definitions of parse_date with ripgrep. Return tool JSON.', '{"name":"shell","arguments":{"command":"rg'),
    ('code', 'Write a JavaScript function to double an array.', 'function double(values) {\n  return values.'),
    ('edit', 'Fix the fencepost error in read.c.', '```diff\n-  for (int i = 0; i <= n; i++) {\n+  for ('),
    ('agent', 'Read the first ten lines of settings.toml. Return tool JSON.', '{"name":"read","arguments":{"path":"settings'),
    ('code', 'Write Rust code to count nonempty lines.', 'fn count(text: &str) -> usize {\n    text.lines()'),
    ('edit', 'Change the service port to 8010 in config.toml.', '```diff\n [service]\n-port = 8000\n+port = '),
)


def split_prompts(prompts):
    if len({tuple(ids) for _, ids in prompts}) != len(prompts):
        raise ValueError('duplicate synthetic prompt after tokenization')
    return prompts[:3], prompts[3:]


def accepted_prefix(proposed, expected):
    if len(proposed) != len(expected):
        raise ValueError('proposal and teacher widths differ')
    return next((i for i, pair in enumerate(zip(proposed, expected)) if pair[0] != pair[1]), len(expected))


def project_bytes(*, parameters, updated, features, vocabulary):
    """Parameter-only budgets; exclude teacher, activations, workspaces and allocator."""
    return {
        'draft_with_adamw': (parameters - updated) * 2 + updated * 16,  # FP32 W, grad, m, v
        'all_draft_with_adamw': parameters * 16,
        'million_token_bf16_taps_and_logits': 1_000_000 * (features + vocabulary) * 2,
        'million_token_bf16_taps_top32_int32_bf16': 1_000_000 * (features * 2 + 32 * 6),
    }


class Taps:
    """Receive native DFlash mixed inputs before attention, not the 4-stream residual."""

    def __init__(self, layers, tokens):
        self.layers, self.tokens = layers, tokens
        self.features = {}

    def __call__(self, capture, layer, mixed):
        self.features[layer] = mixed[:self.tokens]

    def ordered(self):
        if tuple(self.features) != self.layers:
            raise ValueError('incomplete or out-of-order teacher features')
        return list(self.features.values())


def capture_block(torch, role, config, kind, prompt):
    """Only prefill sees the feature sink. Greedy decode supplies seven aligned labels."""
    prefill, decode = role.decoders['prefill'], role.decoders['decode']
    n = len(prompt)
    width = config.block_size - 1
    role.reset((prompt,), decode_steps=width)
    taps = Taps(config.target_layers, n)
    # The eager recipe dispatches this hook for tap i at the input of layer i+1.
    # No speculative pool or compiled capture graph is needed for one short prompt.
    prefill.context_layers = config.target_layers
    prefill.capture_mixed_input = True
    prefill._capture_context_layer = taps
    try:
        role.prefill(0, prompt)
    finally:
        del prefill._capture_context_layer
        prefill.context_layers = ()
        prefill.capture_mixed_input = False
    features = torch.cat(taps.ordered(), dim=-1)
    if features.shape != (n, len(config.target_layers) * prefill.geometry.hidden_size):
        raise ValueError('expected full-width mixed-input features')
    anchor, = role.outputs(slice(1), generated=1, consumed=n)
    vocabulary = prefill.geometry.valid_vocab_size
    logits = torch.empty((width, vocabulary), device=role.device, dtype=torch.float32)
    labels = []
    for position in range(width):
        # Same submission as TextRole.decode, retaining the returned vocabulary scores.
        role.sequence.add_(1)
        _, scores, _, _ = decode(decode.state.begin_runtime(), deliver_ple=role.deliver)
        logits[position].copy_(scores[0, :vocabulary])
        labels.extend(role.outputs(slice(1), generated=position + 2, consumed=n + position + 1))
    if logits.argmax(-1).tolist() != labels:
        raise ValueError('teacher greedy stream and captured logits disagree')
    block = [anchor] + [config.text['dflash_config']['mask_token_id']] * width
    return SimpleNamespace(kind=kind, features=features, logits=logits,
                           inputs=torch.tensor(block, device=role.device),
                           labels=torch.tensor(labels, device=role.device))


def draft_rows(torch, config, weights, embedding, example):
    """Differentiable Dari block: causal GQA over prefix + block, dynamic two-tap conv."""
    f = torch.nn.functional
    c = config.text
    group = config.conv_group_size
    dim = c['head_dim']
    block = config.block_size
    n = example.features.shape[0]
    if n + block > c['sliding_window']:
        raise ValueError('pilot requires the entire prefix and block to fit in the draft window')

    def linear(x, name):
        return f.linear(x, weights[name + '.weight'].to(x.dtype))

    def norm(x, name):
        unit = f.rms_norm(x.float(), (x.shape[-1],), eps=c['rms_norm_eps'])
        return unit.to(x.dtype) * weights[name + '.weight'].to(x.dtype)

    def convolved(x, name, transform):
        delta = linear(x, name + '.kernel_projection').view(block, 2, 2, -1)
        base = weights[name + '.base_kernel'].to(x.dtype)
        kernel = base + delta.repeat_interleave(group, dim=-1)

        def side(rows, k):
            previous = f.pad(rows[:-1], (0, 0, 1, 0))
            return rows * kernel[:, k, 0] + previous * kernel[:, k, 1]

        return side(transform(side(x, 0)), 1)

    context = norm(linear(example.features, 'fc'), 'hidden_norm')
    positions = torch.arange(n + block, device=context.device)
    inverse = c['rope_parameters']['rope_theta'] ** (-torch.arange(0, dim, 2, device=context.device).float() / dim)
    angles = torch.outer(positions.float(), inverse).repeat(1, 2)[:, None]
    cos, sin = angles.cos().to(context.dtype), angles.sin().to(context.dtype)
    visible = positions[None, :] <= positions[-block:, None]

    def rotary(x):
        left, right = x.chunk(2, dim=-1)
        return x * cos[-len(x):] + torch.cat((-right, left), dim=-1) * sin[-len(x):]

    def attention(x):
        both = torch.cat((context, x))
        q = linear(x, layer + 'self_attn.q_proj').view(block, -1, dim)
        k = linear(both, layer + 'self_attn.k_proj').view(n + block, -1, dim)
        v = linear(both, layer + 'self_attn.v_proj').view(n + block, -1, dim)
        q = rotary(norm(q, layer + 'self_attn.q_norm'))
        k = rotary(norm(k, layer + 'self_attn.k_norm'))
        y = f.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                                           attn_mask=visible, enable_gqa=True)
        return linear(y.transpose(0, 1).flatten(1), layer + 'self_attn.o_proj')

    def mlp(x):
        up = f.silu(linear(x, layer + 'mlp.gate_proj')) * linear(x, layer + 'mlp.up_proj')
        return linear(up, layer + 'mlp.down_proj')

    x = embedding[example.inputs]
    for index in range(config.layers):
        layer = f'layers.{index}.'
        x = x + convolved(norm(x, layer + 'input_layernorm'), layer + 'attention_conv', attention)
        x = x + convolved(norm(x, layer + 'post_attention_layernorm'), layer + 'mlp_conv', mlp)
    return norm(x[1:], 'norm')  # Row zero is the already emitted anchor.


def evaluate_block(torch, config, weights, embedding, head, example):
    f = torch.nn.functional
    rows = draft_rows(torch, config, weights, embedding, example)
    logits = f.linear(rows, head).float()
    # Dense forward KL, not just the loss of the sampled token or a top-k proxy.
    loss = f.kl_div(logits.log_softmax(-1), example.logits.softmax(-1), reduction='batchmean')
    if torch.is_grad_enabled():
        return loss
    # True predecessors and proposed predecessors coincide up to the first
    # rejection. Later matches never count, so we can score all rows at once.
    unary, ids = logits.topk(config.text['dflash_config']['selector_top_k'])
    previous = torch.cat((example.inputs[:1], example.labels[:-1]))
    features = f.linear(rows, weights['candidate_selector.hidden_projection.weight'])
    coded = features * weights['candidate_selector.predecessor_codebook'][previous]
    successors = weights['candidate_selector.successor_codebook'][ids]
    correction = torch.bmm(successors, coded.unsqueeze(-1)).squeeze(-1)
    chosen = ids.gather(1, (unary + correction.float()).argmax(-1, keepdim=True))
    return {'kind': example.kind, 'kl_nats': loss.item(),
            'accepted_prefix': accepted_prefix(chosen.flatten().tolist(), example.labels.tolist())}


def run(args):
    os.environ['B12X_DYNAMIC_DETERMINISTIC_OUTPUT'] = '1'
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from hyperflare_recipes.recipes.qwen38 import draft_config
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
    from bench_layers import prepared_roles

    spec = draft_config.draft_spec(QWEN4_35B_GEOMETRY, 'dari')
    spec.verify(args.draft)
    config = draft_config.load(args.draft, geometry=QWEN4_35B_GEOMETRY)
    options = SimpleNamespace(snapshot=args.snapshot, prefill_tokens=128, arrival_decode_steps=7,
                              decode_prompt_tokens=64, decode_steps=7, decode_streams=2,
                              target_mxfp8=args.target_mxfp8, autotune='off', event_gap_ms=0)
    start = perf_counter()
    with prepared_roles(torch, options, keep_bf16_head=True) as (role, background, request, geometry, session):
        tokenizer = Tokenizer.from_file(str(args.snapshot / 'tokenizer.json'))
        prompts = [(kind, tokenizer.encode(f'<|im_start|>user\n{task}<|im_end|>\n<|im_start|>assistant\n{prefix}',
                                          add_special_tokens=False).ids) for kind, task, prefix in FIXTURES]
        train, held = split_prompts(prompts)
        decoder = role.decoders['prefill']
        for layer in config.target_layers:
            gate = getattr(decoder.layers[layer + 1][0], 'gate', None)
            if hasattr(gate, 'enable_bf16_output'):
                gate.enable_bf16_output()
        head = decoder.weights.tree.lm_head.weight[:geometry.valid_vocab_size].detach()
        embedding = decoder.weights.tree.model.language_model.embed_tokens.weight.detach()
        torch.cuda.synchronize()
        capture_start = perf_counter()
        training = [capture_block(torch, role, config, *p) for p in train]
        heldout = [capture_block(torch, role, config, *p) for p in held]
        torch.cuda.synchronize()
        capture_seconds = perf_counter() - capture_start
        teacher_peak = torch.cuda.max_memory_allocated()
    # Keep only the shared tensors and captured blocks, not the teacher's
    # decoder, preparation session, PLE mappings or persistent KV state.
    del decoder, role, background, request, session, gate
    gc.collect()

    weights = load_file(str(args.draft / 'model.safetensors'), device='cuda:0')
    updated = []
    for name in weights:
        if name.startswith(f'layers.{config.layers - 1}.') or name == 'norm.weight':
            weights[name] = weights[name].float().requires_grad_()
            updated.append(weights[name])
    parameters = sum(t.numel() for t in weights.values())
    trainable = sum(t.numel() for t in updated)
    optimizer = torch.optim.AdamW(updated, lr=args.lr, weight_decay=0.0, foreach=False)

    def score():
        with torch.no_grad():
            return {split: [evaluate_block(torch, config, weights, embedding, head, row) for row in rows]
                    for split, rows in [('train', training), ('heldout', heldout)]}

    if args.probe_output:
        from safetensors.torch import save
        with torch.no_grad():
            probes = torch.cat([draft_rows(torch, config, weights, embedding, row) for row in training + heldout])
        with args.probe_output.open('xb') as output:
            output.write(save({'hidden': probes.cpu()}))
        del probes
    before = score()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial_bytes = torch.cuda.memory_allocated()
    steps = []
    for step in range(args.steps):
        example = training[step % len(training)]
        tick = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = evaluate_block(torch, config, weights, embedding, head, example)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(updated, 1.0, error_if_nonfinite=True)
        if not grad.item() > 0:
            raise ValueError('zero gradient')
        optimizer.step()
        torch.cuda.synchronize()
        steps.append({'kind': example.kind, 'seconds': perf_counter() - tick,
                      'kl_nats': loss.item(), 'gradient_l2_before_clip': grad.item()})
    peak_bytes = torch.cuda.max_memory_allocated()
    after = score()
    return {
        'teacher': 'Unbound native eager, FP8 PLE, ' + ('online MXFP8' if args.target_mxfp8 else 'no online MXFP8'),
        'draft_head': 'frozen BF16 checkpoint head',
        'draft': f'{spec.repository}@{spec.revision}', 'torch': torch.__version__,
        'device': torch.cuda.get_device_name(), 'tap_layers': config.target_layers,
        'objective': 'mean teacher-to-draft dense unary KL; selector frozen, evaluated on greedy prefix',
        'sample': 'synthetic, one anchor per prompt, seven proposals; not served acceptance',
        'trainable': 'last decoder layer and output norm, FP32 AdamW, BF16 forward',
        'parameters': parameters, 'trainable_parameters': trainable, 'learning_rate': args.lr,
        'teacher_setup_seconds': capture_start - start, 'teacher_capture_seconds': capture_seconds,
        'teacher_prompt_tokens': sum(len(ids) for _, ids in prompts),
        'teacher_peak_allocated_bytes': teacher_peak, 'training_initial_allocated_bytes': initial_bytes,
        'training_peak_allocated_bytes': peak_bytes, 'elapsed_seconds': perf_counter() - start,
        'projected_bytes_excluding_teacher_and_workspace': project_bytes(
            parameters=parameters, updated=trainable, features=training[0].features.shape[-1],
            vocabulary=head.shape[0]),
        'before': before, 'steps': steps, 'after': after,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--draft', required=True, type=Path)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--probe-output', type=Path,
                        help='save pre-update synthetic post-norm rows for bench_draft_kernels.py --hidden')
    parser.add_argument('--target-mxfp8', action=argparse.BooleanOptionalAction, default=True,
                        help='use the default serving projection precision for the frozen teacher')
    parser.add_argument('--steps', default=3, type=int)
    parser.add_argument('--lr', default=1e-5, type=float)
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= 100 or not 0 < args.lr <= 0.01:
        parser.error('use 1–100 steps and a learning rate in (0, 0.01]')
    if args.receipt.exists() or args.receipt.is_symlink():
        parser.error('choose a new receipt path')
    if args.probe_output and (args.probe_output.exists() or args.probe_output.is_symlink()
                              or args.probe_output.resolve() == args.receipt.resolve()):
        parser.error('choose a new, distinct probe path')
    result = json.dumps(run(args), allow_nan=False, indent=2)
    with args.receipt.open('x') as output:
        print(result, file=output)
    print(result)


if __name__ == '__main__':
    main()
