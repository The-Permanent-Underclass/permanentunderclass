"""Resolve HF decoder fields against the pu-shards HfModelConfig contract."""

from ._inputs import InputError, integer, mapping

# Exact identifiers only. Never inherit defaults via a model-name prefix.
# model_type, architecture stem, queries, KV (None = MHA), fixed dimension
_DEFAULTS = (
    ('llama', 'Llama', 32, None, None),
    ('qwen2', 'Qwen2', 32, 32, None),
    ('qwen3', 'Qwen3', 32, 32, 128),
    ('qwen2_moe', 'Qwen2Moe', 16, 16, None),
    ('qwen3_moe', 'Qwen3Moe', 32, 4, None),
    ('mistral', 'Mistral', 32, 8, None),
    ('mixtral', 'Mixtral', 32, 8, None),
    ('gpt_neox', 'GPTNeoX', 64, None, None),
)
_ALIASES = {
    'n_layer': 'num_hidden_layers', 'n_embd': 'hidden_size', 'n_head': 'num_attention_heads',
    'dtype': 'torch_dtype', 'num_experts': 'num_routed_experts',
    'moe_top_k': 'num_experts_per_tok', 'router_top_k': 'num_experts_per_tok',
    'hyper_connection_streams': 'mhc_expansion_rate', 'state_width_multiplier': 'mhc_expansion_rate',
}
_POOLS = ('num_routed_experts', 'n_routed_experts', 'num_local_experts')
_NUMERIC = {*_POOLS, 'num_hidden_layers', 'hidden_size', 'vocab_size', 'num_attention_heads',
            'num_key_value_heads', 'head_dim', 'num_experts_per_tok', 'first_k_dense_replace',
            'kv_lora_rank', 'qk_rope_head_dim', 'mhc_expansion_rate', 'attn_res_blocks',
            'csa_window_size', 'engram_embed_dim'}
_SHARED = _NUMERIC | {'torch_dtype', 'tie_word_embeddings', 'layer_types', 'engram_vocab_size',
                      'recurrent_state_bytes_per_layer', 'intermediate_size', 'moe_intermediate_size'}


def _fields(raw):
    result = {}
    for key, value in raw.items():
        name = _ALIASES.get(key, key)
        if name in result:
            raise InputError('duplicate decoder alias')
        if value is not None:
            if name in _NUMERIC and integer(value, name) >= 1 << 32:
                raise InputError('decoder dimension exceeds u32')
            if name in ('recurrent_state_bytes_per_layer', 'engram_vocab_size') and integer(value, name) >= 1 << 64:
                raise InputError('decoder byte count exceeds u64')
            if name == 'tie_word_embeddings' and type(value) is not bool:
                raise InputError('tie_word_embeddings must be boolean')
            if name in ('model_type', 'torch_dtype') and not isinstance(value, str):
                raise InputError('invalid decoder identifier')
            if name == 'architectures' and not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
                raise InputError('invalid architectures')
            if name == 'torch_dtype':
                dtype = value.strip().lower().removeprefix('torch.')
                value = {'bfloat16': 'bf16', 'float16': 'fp16', 'f16': 'fp16',
                         'float32': 'fp32', 'f32': 'fp32'}.get(dtype, dtype)
        result[name] = value
    return {k: v for k, v in result.items() if v is not None or k == 'num_key_value_heads'}


def resolve_decoder(raw):
    outer = _fields(mapping(raw, 'config'))
    inner = _fields(mapping(outer.pop('text_config', {}), 'text_config'))
    if 'text_config' in inner:
        raise InputError('nested text_config')
    for name in _SHARED & outer.keys() & inner.keys():
        if outer[name] != inner[name]:
            raise InputError('conflicting text_config field')
    config = outer | inner
    pools = {config[k] for k in _POOLS if k in config}
    if len(pools) > 1:
        raise InputError('conflicting routed expert counts')
    config['num_routed_experts'] = next(iter(pools), 0)
    if config.get('num_hidden_layers', 0) > 65534:
        raise InputError('too many layers')
    if config.get('csa_window_size') == 0:
        raise InputError('invalid CSA window')
    # An explicit null means MHA, not the architecture's omitted-field default.
    identity = inner if 'model_type' in inner or 'architectures' in inner else outer
    kind = identity.get('model_type')
    names = identity.get('architectures', [])
    if (kind is not None or names) and not config.get('kv_lora_rank'):
        for model, stem, heads, kv, dim in _DEFAULTS:
            if kind is not None and kind != model:
                continue
            if names and names[0] not in (stem + 'Model', stem + 'ForCausalLM'):
                continue
            omitted = 'num_attention_heads' not in config and 'head_dim' not in config
            config.setdefault('num_attention_heads', heads)
            if dim is not None:
                config.setdefault('head_dim', dim)
            if 'num_key_value_heads' in config and config['num_key_value_heads'] is None:
                config['num_key_value_heads'] = config['num_attention_heads']
            elif kv is not None or omitted:
                config.setdefault('num_key_value_heads', kv or config['num_attention_heads'])
            break
    if config.get('num_key_value_heads') is None:
        config.pop('num_key_value_heads', None)
    return config


def reconcile_projections(config, descriptors):
    """Resolve standard native K/V axes as pu-shards KvLayout does. No packed guesses."""
    hidden = config.get('hidden_size')
    heads = config.get('num_attention_heads')
    rank = config.get('kv_lora_rank', 0)
    for name, (dtype, shape) in descriptors.items():
        if dtype not in ('BF16', 'F16', 'F32', 'F64', 'F8_E4M3', 'F8_E5M2'):
            continue
        if name.endswith('.kv_a_layernorm.weight'):
            if shape != (rank,):
                raise InputError('inconsistent MLA norm width')
        elif name.endswith('.kv_a_proj_with_mqa.weight'):
            if not rank or len(shape) != 2 or shape[1] != hidden or shape[0] < rank:
                raise InputError('invalid MLA projection')
            rope = shape[0] - rank
            if config.setdefault('qk_rope_head_dim', rope) != rope:
                raise InputError('conflicting MLA rotary width')
        elif name.endswith(('.k_proj.weight', '.v_proj.weight')):
            module = name.rsplit('.', 2)[0]
            if not module.endswith(('.self_attn', '.attn', '.attention')):
                continue
            if rank or len(shape) != 2 or shape[1] != hidden:
                raise InputError('invalid K/V projection')
            dim = config.get('head_dim')
            if dim is None and heads and hidden % heads == 0:
                dim = hidden // heads
            if not dim or shape[0] % dim:
                raise InputError('invalid K/V head dimension')
            kv_heads = shape[0] // dim
            if config.setdefault('num_key_value_heads', kv_heads) != kv_heads:
                raise InputError('conflicting K/V projection width')
