"""Size the named tensors in an HF index. Never divide total_size by layer count."""

import math
import re
from dataclasses import dataclass

from ._cpu import CpuLayout, cpu_layout
from ._decoder import physical_dtype, reconcile_projections, resolve_decoder
from ._inputs import InputError, InsufficientEvidence, integer, mapping, read_json, tensor_metadata

# Effective bytes per 64 parameters, including group metadata. Round each
# inferred tensor up to a whole byte without converting counts to floats.
RATES = {"int4_g128": 33, "int8": 68, "fp8": 64, "fp16": 128, "bf16": 128, "fp32": 256,
         "mxfp4": 34, "mxfp8": 66}
KV_BYTES = {"fp8": 1, "bf16": 2}
_LAYER = re.compile(r"(?:model\.)?layers\.(\d+)\.(.+)")
_EXPERT = re.compile(r"mlp\.experts\.(\d+)")
_SHARED = {"embed_tokens.weight": "embed", "norm.weight": "norm", "lm_head.weight": "lm_head"}


def _dtype(config, requested):
    quant = mapping(config.get("quantization_config", {}), "quantization_config")
    if requested != "auto":
        dtype = requested
    elif quant:
        method = str(quant.get("quant_method", "")).lower()
        bits = integer(quant["bits"], "bits", 1) if "bits" in quant else None
        if method in ("mxfp4", "mxfp8"):
            dtype = method
        elif method in ("fp8", "fbgemm_fp8"):
            dtype = "fp8"
        elif method in ("int4", "int4_g128") or bits == 4 or quant.get("load_in_4bit") is True:
            if quant.get("group_size", 128) != 128:
                raise InputError("expected int4 group_size 128")
            dtype = "int4_g128"
        elif method == "int8" or bits == 8 or quant.get("load_in_8bit") is True:
            dtype = "int8"
        else:
            raise InputError("unsupported quantization_config; specify --weight-dtype")
    else:
        # Apply planner shorthand only after resolving the raw HF declarations.
        # Explicit MX rates include scales even when the element format is FP8.
        dtype = config.get("torch_dtype", "bf16").strip().lower().removeprefix("torch.")
        if dtype not in RATES:
            dtype = {"BF16": "bf16", "F16": "fp16", "F32": "fp32",
                     "F8_E4M3": "fp8", "F8_E5M2": "fp8"}.get(physical_dtype(dtype))
    if dtype not in RATES:
        raise InputError("unsupported weight dtype")
    return dtype


class _Dimensions:
    """HF projection layouts. Matrix dimensions are (out_features, in_features)."""

    def __init__(self, config, options):
        def dim(name, default=None, minimum=1):
            return integer(config.get(name, default), name, minimum)

        self.layers = dim("num_hidden_layers")
        self.d = d = dim("hidden_size")
        self.vocab = dim("vocab_size")
        self.heads = heads = dim("num_attention_heads")
        self.head_dim = None
        kv_heads = dim("num_key_value_heads", heads)
        if heads % kv_heads:
            raise InputError("KV heads must divide attention heads")
        self.experts = dim("num_routed_experts", 0, 0)
        shared_count = dim("n_shared_experts", 0, 0)
        self.prefix = dim("first_k_dense_replace", 0, 0)
        if self.prefix > self.layers or (self.experts and self.prefix == self.layers):
            raise InputError("invalid dense prefix")
        # Bare top_k belongs to sampling, even on a routed decoder.
        self.top_k = config.get("num_experts_per_tok")
        if self.top_k is not None and integer(self.top_k, "num_experts_per_tok", 1) > min(32, self.experts or 32):
            raise InputError("router top_k exceeds expert count or 32")
        self.ffn = dim("intermediate_size") if "intermediate_size" in config else None
        self.moe_ffn = dim("moe_intermediate_size") if "moe_intermediate_size" in config else self.ffn
        # HF exports either one shared FFN with an independent width or a
        # concatenation of shared experts with the routed expert width.
        self.shared_width = dim("shared_expert_intermediate_size", shared_count * (self.moe_ffn or 0), 0)
        self.norms = {"input_layernorm": d, "post_attention_layernorm": d}
        self.attention = {}
        if config.get("kv_lora_rank") or "qk_rope_head_dim" in config:
            rank, rope = dim("kv_lora_rank"), dim("qk_rope_head_dim", minimum=0)
            self.kv_elements = rank + rope
            self.attention["kv_a_proj_with_mqa"] = (rank + rope, d)
            nope = dim("qk_nope_head_dim", minimum=0) if "qk_nope_head_dim" in config else None
            if nope is not None:
                self.attention["q_proj"] = (heads * (nope + rope), d)
            if "v_head_dim" in config:
                v = dim("v_head_dim")
                self.attention["o_proj"] = (d, heads * v)
                if nope is not None:
                    self.attention["kv_b_proj"] = (heads * (nope + v), rank)
            self.norms["self_attn.kv_a_layernorm"] = rank
            if config.get("q_lora_rank") is not None:
                q = dim("q_lora_rank")
                self.attention["q_a_proj"] = (q, d)
                if nope is not None:
                    self.attention["q_b_proj"] = (heads * (nope + rope), q)
                self.norms["self_attn.q_a_layernorm"] = q
        else:
            if "head_dim" not in config and d % heads:
                if "layer_states" in options:
                    self.kv_elements = None  # Each layer supplies its own layout.
                    return
                raise InputError("cannot derive head_dim")
            self.head_dim = head = dim("head_dim", d // heads)
            self.kv_elements = 2 * kv_heads * head
            # Some GQA layers fuse a same-width output gate into Q. It
            # changes projection storage, not the cached key/value width.
            gated = config.get("attn_output_gate", False)
            if type(gated) is not bool:
                raise InputError("attn_output_gate must be boolean")
            q_width = heads * head * (2 if gated else 1)
            self.attention.update(q_proj=(q_width, d), k_proj=(kv_heads * head, d),
                                  v_proj=(kv_heads * head, d), o_proj=(d, heads * head))
            self.norms.update({"self_attn.q_norm": head, "self_attn.k_norm": head})

    def shape(self, layer, name):
        moe = self.experts > 0 and layer >= self.prefix
        stem, _, part = name.rpartition(".")
        if name in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
            stem, part = name, "weight"
        if part not in ("weight", "bias"):
            if moe and name == "mlp.gate.e_score_correction_bias":
                return (self.experts,)
            raise InputError("unsupported tensor suffix; supply tensor_bytes or tensor_shapes")
        if stem in self.norms:
            return (self.norms[stem],)
        if stem.startswith("self_attn."):
            dims = self.attention.get(stem.removeprefix("self_attn."))
        elif moe and stem == "mlp.gate":
            dims = (self.experts, self.d)
        elif moe and self.shared_width and stem == "mlp.shared_expert_gate":
            dims = (1, self.d)
        else:
            group, _, proj = stem.rpartition(".")
            width = self.ffn
            packed = 1
            if match := _EXPERT.fullmatch(group):
                if not moe or int(match[1]) >= self.experts:
                    raise InputError("expert outside configured MoE range")
                width = self.moe_ffn
            elif moe and group in ("mlp.shared_expert", "mlp.shared_experts"):
                width = self.shared_width
            elif moe and group == "mlp.experts":
                width, packed = self.moe_ffn, self.experts
            elif group != "mlp":
                width = None
            if not width:
                raise InputError("cannot infer projection width; supply dimensions or tensor_bytes")
            dims = {"gate_proj": (width, self.d), "up_proj": (width, self.d),
                    "down_proj": (self.d, width), "gate_up_proj": (2 * width, self.d)}.get(proj)
            if dims and packed > 1:
                dims = (packed, *dims)
        if not dims:
            raise InputError("cannot infer tensor shape; supply tensor_bytes or tensor_shapes")
        return dims[:-1] if part == "bias" else dims


@dataclass(frozen=True)
class _State:
    kv_bytes_per_token: int
    recurrent_bytes_per_sequence: int = 0
    window_tokens: int | None = None


def _states(config, dims, kv_dtype):
    options = config.get("pu_planner", {})
    if "layer_states" not in options:
        # V1 stage_state_bytes charges both buffers on every layer. A
        # schedule label alone cannot prove a window or a missing buffer.
        fixed = config.get('recurrent_state_bytes_per_layer', 0)
        default = _State(dims.kv_elements * KV_BYTES[kv_dtype], fixed)
        if "layer_types" not in config:
            return (default,) * dims.layers
        kinds = config["layer_types"]
        if not isinstance(kinds, list) or len(kinds) != dims.layers:
            raise InputError("expected one layer type per layer")
        states = []
        for kind in kinds:
            if kind == 'sliding_attention':
                # Preserve the explicit HF sliding_window offline layout.
                window = integer(config.get('sliding_window'), 'sliding_window', 1)
                states.append(_State(default.kv_bytes_per_token, fixed, window))
            elif kind in ('full_attention', 'attention', 'mla', 'mla_attention', 'gqa', 'mha',
                          'csa', 'csa2', 'csa_attention', 'csa2_attention'):
                states.append(default)
            elif fixed and kind in ('kda', 'kda_attention', 'kda_recurrent', 'linear_attention',
                                    'gated_delta_net', 'gated_deltanet', 'delta_net', 'recurrent',
                                    'ssm', 'mamba', 'hybrid', 'hybrid_attention'):
                states.append(default)
            else:
                # A recurrent state has no universal dtype or layout. Never
                # substitute a full-context KV cache for a different operator.
                raise InputError("unknown cache layout; supply pu_planner.layer_states")
        return tuple(states)
    rows = options["layer_states"]
    if not isinstance(rows, list) or len(rows) != dims.layers:
        raise InputError("expected one state layout per layer")
    states = []
    fields = {"kv_elements_per_token", "recurrent_bytes_per_sequence", "window_tokens"}
    for row in rows:
        if mapping(row, "layer state").keys() - fields:
            raise InputError("unknown layer state field")
        elements = integer(row.get("kv_elements_per_token"), "kv_elements_per_token")
        recurrent = integer(row.get("recurrent_bytes_per_sequence", 0), "recurrent_bytes_per_sequence")
        window = integer(row["window_tokens"], "window_tokens", 1) if "window_tokens" in row else None
        states.append(_State(elements * KV_BYTES[kv_dtype], recurrent, window))
    return tuple(states)


def _uniform(values):
    return values[0] if all(v == values[0] for v in values) else None


@dataclass(frozen=True)
class Model:
    hidden_size: int
    weight_dtype: str
    kv_dtype: str
    layer_weight_bytes: tuple[int, ...]
    kv_bytes_per_layer_tok: int | None
    shared_boundary_bytes: dict[str, int]
    layer_active_weight_bytes: tuple[int, ...] = ()
    layer_states: tuple[_State, ...] = ()
    boundary_bytes_per_token: tuple[int, ...] = ()
    top_k: int | None = None
    tied_embeddings: bool = False
    cpu_layout: CpuLayout | None = None

    @property
    def head_alias_bytes(self):
        shared = self.shared_boundary_bytes
        return shared['embed'] if self.tied_embeddings and not shared['lm_head'] else 0

    def summary(self, ctx_len=4096, batch_size=1):
        integer(ctx_len, "ctx_len", 1)
        integer(batch_size, "batch_size", 1)
        layers = len(self.layer_weight_bytes)
        active = self.layer_active_weight_bytes or self.layer_weight_bytes
        states = self.layer_states or (_State(self.kv_bytes_per_layer_tok),) * layers
        cache = [s.kv_bytes_per_token * batch_size * min(ctx_len, s.window_tokens or ctx_len) for s in states]
        recurrent = [s.recurrent_bytes_per_sequence * batch_size for s in states]
        boundaries = self.boundary_bytes_per_token or (2 * self.hidden_size,) * (layers + 1)
        shared = sum(self.shared_boundary_bytes.values())
        return {
            'evidence': 'offline_estimate', 'admitted': False,
            "model_summary": {
                'tied_embeddings': self.tied_embeddings,
                "num_hidden_layers": layers, "hidden_size": self.hidden_size,
                "weight_dtype": self.weight_dtype, "kv_dtype": self.kv_dtype,
                "layer_weight_bytes": self.layer_weight_bytes,
                "total_weight_bytes": sum(self.layer_weight_bytes) + shared,
                "layer_active_weight_bytes": active, "total_active_weight_bytes": sum(active) + shared,
                "boundary_bytes_per_token": boundaries, "top_k": self.top_k,
                "ctx_len": ctx_len, "batch_size": batch_size,
                "kv_bytes_per_layer_tok": self.kv_bytes_per_layer_tok,
                "layer_kv_bytes_per_tok": [s.kv_bytes_per_token for s in states],
                "kv_bytes_per_layer": _uniform(cache), "layer_kv_bytes": cache,
                "total_kv_bytes": sum(cache), "layer_recurrent_bytes": recurrent,
                "total_recurrent_bytes": sum(recurrent),
            },
            "shared_boundary_bytes": self.shared_boundary_bytes,
        }


def _linear_shape(config, name):
    """Gated delta projections, including fused and separate gate layouts."""
    key_heads = integer(config.get("linear_num_key_heads"), "linear_num_key_heads", 1)
    value_heads = integer(config.get("linear_num_value_heads"), "linear_num_value_heads", 1)
    key_dim = integer(config.get("linear_key_head_dim"), "linear_key_head_dim", 1)
    value_dim = integer(config.get("linear_value_head_dim"), "linear_value_head_dim", 1)
    d = config["hidden_size"]
    values = value_heads * value_dim
    qkv = 2 * key_heads * key_dim + values
    if name == "conv1d.weight":
        kernel = integer(config.get("linear_conv_kernel_dim"), "linear_conv_kernel_dim", 1)
        return qkv, 1, kernel
    shapes = {
        "in_proj_qkv.weight": (qkv, d), "in_proj_z.weight": (values, d),
        "in_proj_qkvz.weight": (qkv + values, d),
        "in_proj_a.weight": (value_heads, d), "in_proj_b.weight": (value_heads, d),
        "in_proj_ba.weight": (2 * value_heads, d), "out_proj.weight": (d, values),
        "A_log": (value_heads,), "dt_bias": (value_heads,), "norm.weight": (value_dim,),
    }
    if name not in shapes:
        raise InputError("unknown linear projection; supply tensor_bytes or tensor_shapes")
    return shapes[name]


def _shape(dims, layer, suffix, config):
    if layer is None:
        return (dims.d,) if suffix == "norm" else (dims.vocab, dims.d)
    scale = suffix.endswith(".weight_scale_inv")
    name = suffix.removesuffix("_scale_inv") if scale else suffix
    if name.startswith("linear_attn."):
        shape = _linear_shape(config, name.removeprefix("linear_attn."))
    else:
        shape = dims.shape(layer, name)
    if not scale:
        return shape
    # DeepSeek block FP8 stores a separate FP32 inverse scale per tile.
    block = config.get("quantization_config", {}).get("weight_block_size")
    if not isinstance(block, list) or len(block) != len(shape):
        raise InputError("invalid weight_block_size")
    return tuple((n - 1) // integer(b, "block size", 1) + 1 for n, b in zip(shape, block))


def _tensor_bytes(shape, dtype):
    if dtype in ("mxfp4", "mxfp8"):
        # MX groups along the innermost axis: 32 packed values + one E8M0 scale.
        width = shape[-1] if shape else 1
        blocks = math.prod(shape[:-1]) * ((width + 31) // 32)
        return blocks * (RATES[dtype] // 2)
    return (math.prod(shape) * RATES[dtype] + 63) // 64


def load_model(config_path, index_path, *, weight_dtype="auto", kv_dtype="bf16"):
    """Read a local model; explicit byte counts take precedence over inferred shapes."""
    raw = read_json(config_path)
    config = resolve_decoder(raw)
    options = mapping(config.get("pu_planner", {}), "pu_planner")
    if options.keys() - {"layer_states", "boundary_bytes_per_token"}:
        raise InputError("unknown pu_planner field")
    dtype = _dtype(config, weight_dtype)
    if kv_dtype not in KV_BYTES:
        raise InputError("unsupported KV dtype")
    weights, sizes, shapes, active, dtypes, descriptors = tensor_metadata(index_path)
    reconcile_projections(config, descriptors)
    dims = _Dimensions(config, options)
    if len(weights) < dims.layers:
        raise InputError("index missing layers")
    if any(value not in RATES for value in dtypes.values()):
        raise InputError("unsupported tensor dtype")
    states = _states(config, dims, kv_dtype)
    streams = integer(config.get('mhc_expansion_rate', 1), 'mhc_expansion_rate', 1)
    if 'attn_res_blocks' in config:
        integer(config['attn_res_blocks'], 'attn_res_blocks', 1)
        if 'boundary_bytes_per_token' not in options and streams == 1:
            raise InsufficientEvidence('AttnRes requires explicit boundary bytes')
    boundaries = options.get("boundary_bytes_per_token", 2 * dims.d * streams)
    if isinstance(boundaries, list):
        if len(boundaries) != dims.layers + 1:
            raise InputError("expected one payload size per boundary")
        boundaries = tuple(integer(b, "boundary_bytes_per_token", 1) for b in boundaries)
    else:
        boundaries = (integer(boundaries, "boundary_bytes_per_token", 1),) * (dims.layers + 1)
    layers = [0] * dims.layers
    resident = [0] * dims.layers
    shared = dict.fromkeys(_SHARED.values(), 0)
    for name in weights:
        key = name.removeprefix("model.language_model.")
        match = _LAYER.fullmatch(key)
        if match:
            layer, suffix = int(match[1]), match[2]
            if layer >= dims.layers:
                raise InputError("layer outside configured range")
            if (suffix.startswith("linear_attn.") and "layer_states" not in options
                    and not states[layer].recurrent_bytes_per_sequence):
                raise InputError("linear attention requires pu_planner.layer_states")
        else:
            layer = None
            boundary = key.removeprefix("model.")
            if name.endswith('.weight_scale') and name in descriptors and name.removesuffix('_scale') in weights:
                boundary = boundary.removesuffix('_scale')
            suffix = _SHARED.get(boundary)
            if not suffix:
                raise InputError("unknown model boundary tensor")

        if name in sizes:
            size = sizes[name]
        else:
            shape = shapes[name] if name in shapes else _shape(dims, layer, suffix, config)
            default = "fp32" if name.endswith(".weight_scale_inv") else dtype
            size = _tensor_bytes(shape, dtypes.get(name, default))
        if layer is not None:
            if active.get(name, size) > size:
                raise InputError("active bytes exceed tensor storage")
            layers[layer] += size
            resident[layer] += active.get(name, size)
        else:
            if name in active:
                raise InputError("shared tensors must be fully resident")
            shared[suffix] += size
    if not all(layers):
        raise InputError("index missing layers")
    if config.get('tie_word_embeddings') and not shared['embed']:
        raise InputError('missing tied embedding')
    per_token = _uniform([s.kv_bytes_per_token for s in states])
    return Model(dims.d, dtype, kv_dtype, tuple(layers), per_token, shared,
                 layer_active_weight_bytes=tuple(resident), layer_states=states,
                 boundary_bytes_per_token=boundaries, top_k=dims.top_k,
                 tied_embeddings=config.get('tie_word_embeddings', False),
                 cpu_layout=cpu_layout(raw, config, dims, descriptors, sizes, len(weights), active))
