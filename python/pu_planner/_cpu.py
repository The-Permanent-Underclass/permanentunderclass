"""Local opset 1: one client, one supervisor and two workers on one CPU host."""

from dataclasses import dataclass
from math import prod

from ._decoder import physical_dtype
from ._inputs import Infeasible, InputError, InsufficientEvidence

_STATE_CAP = 256 << 20
_WORKER_CAP = 4 << 30
_CUT_PREFIX = 42 + 33 + 2 * 48  # PU01 metadata, flags + anchor, two descriptors


@dataclass(frozen=True)
class CpuLayout:
    context: int
    heads: int
    vocab: int
    kv_elements: int
    supervisor_row_bytes: int
    layer_bytes: tuple[int, ...]
    client_bytes: int
    layer_mapping_bytes: tuple[int, ...]
    client_mapping_bytes: int


def _positive(value):
    return type(value) in (float, int) and 0 < value <= 3.4028234663852886e38


def _default_rope(raw):
    theta = raw.get('rope_theta')
    for key in ('rope_parameters', 'rope_scaling'):
        rope = raw.get(key)
        if rope is None or rope == {}:
            continue
        if not isinstance(rope, dict) or rope.keys() - {'rope_type', 'type', 'rope_theta'}:
            return False
        if ('type' in rope and 'rope_type' in rope) or rope.get('rope_type', rope.get('type', 'default')) != 'default':
            return False
        base = rope.get('rope_theta', raw.get('rope_theta', 10000))
        if not _positive(base) or (theta is not None and base != theta):
            return False
        theta = base
    return ('rope_theta' not in raw or _positive(raw['rope_theta'])) and (
        theta is None or (_positive(theta) and theta >= 2 ** -126))


def cpu_layout(raw, config, dims, descriptors, sizes, count, active):
    """Return no execution evidence unless every weight matches the closed kernel."""
    context = raw.get('max_position_embeddings')
    quant = config.get('quantization_config', {})
    if (len(descriptors) != count or active or config.get('pu_planner')
            or (quant and quant.get('quant_method') not in ('mxfp4', 'mxfp8'))
            or raw.get('model_type') not in ('llama', 'qwen2') or raw.get('text_config') is not None
            or raw.get('hidden_size') != dims.d or not dims.ffn or not dims.head_dim or dims.head_dim % 2
            or type(context) is not int or not 0 < context < 1 << 32
            or not _positive(raw.get('rms_norm_eps')) or not _default_rope(raw)
            or raw.get('hidden_act', 'silu') != 'silu' or raw.get('is_causal', True) is not True
            or raw.get('use_sliding_window', False) is not False
            or config.get('mhc_expansion_rate', 1) != 1 or config.get('attn_output_gate')
            or any(config.get(key) for key in ('kv_lora_rank', 'attn_res_blocks', 'csa_window_size',
                                              'recurrent_state_bytes_per_layer', 'engram_vocab_size'))
            or any(t not in ('full_attention', 'attention', 'gqa', 'mha') for t in config.get('layer_types', ()))
            or (dims.experts and dims.shared_width)):
        return None

    # Only the routed inventory below consumes a router. The worker needs
    # both its pool and fan-out; sampling top_k supplies neither.
    if bool(dims.experts) != bool(dims.top_k):
        return None

    # Match take_weight, not the configured storage rate. Every descriptor must
    # be consumed exactly once. Bound expert enumeration by the actual index.
    if dims.experts * (dims.layers - dims.prefix) * 3 > count:
        return None
    shared = {'model.embed_tokens.weight': (dims.vocab, dims.d), 'model.norm.weight': (dims.d,)}
    if not config.get('tie_word_embeddings') or 'lm_head.weight' in descriptors:
        shared['lm_head.weight'] = (dims.vocab, dims.d)

    consumed = 0

    def mapping_bytes(name, shape):
        # Original non-F32 mappings can coexist with expanded weights at load.
        nonlocal consumed
        dtype, physical = descriptors.get(name, (None, None))
        scale = name + '_scale'
        consumed += 1
        if scale not in descriptors:
            if physical != shape:
                return None
            if dtype == 'F32':
                return 0
            # Native F16 conversion is verified on the client, not at sandboxed LoadStage.
            if dtype == 'BF16' or (dtype == 'F16' and name in shared):
                return sizes[name]
            return None
        consumed += 1
        scale_dtype, scale_shape = descriptors[scale]
        width = shape[-1]
        if scale_dtype not in ('U8', 'F8_E8M0') or scale_shape != (*shape[:-1], (width + 31) // 32):
            return None
        packed = (*shape[:-1], (width + 1) // 2)
        if (dtype, physical) not in (('U8', packed), ('F8_E4M3', shape)):
            return None
        return sizes[name] + sizes[scale]

    client_mapping = 0
    for name, shape in shared.items():
        mapped = mapping_bytes(name, shape)
        if mapped is None:
            return None
        client_mapping += mapped
    layers, mappings = [], []
    for i in range(dims.layers):
        prefix = f'model.layers.{i}.'
        tensors = ['input_layernorm.weight', 'post_attention_layernorm.weight']
        tensors.extend(f'self_attn.{p}_proj.weight' for p in 'qkvo')
        for p in 'qkv':
            bias = f'self_attn.{p}_proj.bias'
            if prefix + bias in descriptors:
                tensors.append(bias)
        if dims.experts and i >= dims.prefix:
            tensors.append('mlp.gate.weight')
            groups = (f'mlp.experts.{e}' for e in range(dims.experts))
        else:
            groups = ('mlp',)
        tensors.extend(f'{group}.{p}_proj.weight' for group in groups for p in ('gate', 'up', 'down'))
        size = extra = 0
        for suffix in tensors:
            shape = dims.shape(i, suffix)
            mapped = mapping_bytes(prefix + suffix, shape)
            if mapped is None:
                return None
            size += 4 * prod(shape)
            extra += mapped
        layers.append(size)
        mappings.append(extra)
    if consumed != count:
        return None
    # splitter::resolved_dtype uses the original HF field, never an offline
    # weight/cache override. Its fallback is the first physical tensor, and
    # every descriptor accepted above is at most FP32 wide. Only these V1
    # aliases can raise Stage::bytes_per_row above the FP32 floor.
    wide = physical_dtype(config.get('torch_dtype', '')) in ('F64', 'I64', 'U64')
    supervisor_row = dims.kv_elements * (8 if wide else 4)
    return CpuLayout(context, dims.heads, dims.vocab, dims.kv_elements, supervisor_row,
                     tuple(layers), 4 * sum(map(prod, shared.values())), tuple(mappings), client_mapping)


def cpu_plan(model, fleet, summary, split, remote, forbidden):
    """Check the supplied cut, not hypothetical aggregate remote placement."""
    layout = model.cpu_layout
    if remote or layout is None or split is None:
        raise InsufficientEvidence('local CPU requires supported local weights, client boundaries and a split')
    layers = len(layout.layer_bytes)
    if type(split) is not int or not 0 < split < layers or split in forbidden:
        raise InputError('invalid local split')
    batch, tokens = summary['batch_size'], summary['ctx_len']
    # One-token decode at the longest prefix. A larger prefill chunk must
    # independently pass the client's frame, attention and logits guards.
    payload = _CUT_PREFIX + 4 * batch * (model.hidden_size + 1)
    logits = 4 * batch * layout.vocab
    if (tokens > min(layout.context, (1 << 31) - 1) or payload > 1 << 26
            or batch * layout.heads * tokens > 1 << 25 or logits > 256 << 20):
        raise Infeasible('local CPU context or decode limit exceeded')
    anchor = 32 * (tokens + 1)
    history = 2 * anchor
    stages = []
    for i, (start, end) in enumerate(((0, split), (split, layers))):
        weights = sum(layout.layer_bytes[start:end])
        storage = sum(model.layer_weight_bytes[start:end])
        rows = (end - start) * batch * tokens
        kv = rows * layout.kv_elements * 4
        # Stage::fits bounds both chains and the larger row. This subsumes
        # the worker's FP32 KV + one chain, not a second resident KV copy.
        supervisor_state = rows * layout.supervisor_row_bytes + history
        if supervisor_state > _STATE_CAP:
            raise Infeasible('local CPU state cap exceeded')
        resident = weights + kv + anchor + 2 * payload
        load_peak = weights + sum(layout.layer_mapping_bytes[start:end])
        required = max(resident, load_peak)
        if required > _WORKER_CAP:
            raise Infeasible('local CPU worker memory cap exceeded')
        stages.append(dict(stage_index=i, layer_start=start, layer_end=end, weight_bytes=weights,
                           storage_bytes=storage, kv_bytes=kv, anchor_bytes=anchor,
                           supervisor_state_bytes=supervisor_state,
                           boundary_bytes=2 * payload, load_peak_bytes=load_peak, total_required_bytes=required))
    client = layout.client_bytes + max(layout.client_mapping_bytes, anchor + logits + 2 * payload)
    supervisor = history + 2 * payload
    total = client + supervisor + sum(stage['total_required_bytes'] for stage in stages)
    slot = max(fleet, key=lambda s: s.available)
    if total > slot.available:
        raise Infeasible('local CPU host capacity exceeded')
    row = layout.kv_elements * 4
    cache = row * batch * tokens
    execution = dict(summary, kv_dtype='fp32', kv_bytes_per_layer_tok=row,
                     layer_kv_bytes_per_tok=[row] * layers, kv_bytes_per_layer=cache,
                     layer_kv_bytes=[cache] * layers, total_kv_bytes=layers * cache,
                     layer_active_weight_bytes=layout.layer_bytes,
                     total_active_weight_bytes=sum(layout.layer_bytes) + layout.client_bytes,
                     boundary_bytes_per_token=(4 * model.hidden_size,) * (layers + 1))
    return dict(profile='local-cpu', evidence='cpu_preflight', admitted=False, split=split,
                model_summary=execution, client_anchor_bytes=anchor,
                client_local_boundary=True, client_weight_bytes=layout.client_bytes,
                client_required_bytes=client, supervisor_required_bytes=supervisor,
                supervisor_history_bytes=history, logits_bytes=logits, cut_payload_bytes=payload,
                execution_dtype='fp32', stages=stages, stage_count=2, class_name=slot.class_name,
                available_bytes=slot.available, total_required_bytes=total, headroom_bytes=slot.available - total)
