"""Size the named tensors in an HF index. Never divide total_size by layer count."""

import math
import re
from dataclasses import dataclass

from ._inputs import integer, mapping, read_json, tensor_metadata

# Effective bytes per 64 parameters, including group metadata. Round each
# inferred tensor up to a whole byte without converting counts to floats.
RATES = {"int4_g128": 33, "int8": 68, "fp8": 64, "fp16": 128, "bf16": 128, "fp32": 256}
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
        if method in ("fp8", "fbgemm_fp8"):
            dtype = "fp8"
        elif method in ("int4", "int4_g128") or bits == 4 or quant.get("load_in_4bit") is True:
            if quant.get("group_size", 128) != 128:
                raise ValueError("expected int4 group_size 128")
            dtype = "int4_g128"
        elif method == "int8" or bits == 8 or quant.get("load_in_8bit") is True:
            dtype = "int8"
        else:
            raise ValueError("unsupported quantization_config; specify --weight-dtype")
    else:
        name = str(config.get("torch_dtype", config.get("dtype", "bf16"))).lower()
        dtype = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
                 "float8_e4m3fn": "fp8", "float8_e5m2": "fp8"}.get(name, name)
    if dtype not in RATES:
        raise ValueError("unsupported weight dtype")
    return dtype


class _Dimensions:
    """HF projection layouts. Matrix dimensions are (out_features, in_features)."""

    def __init__(self, config):
        def dim(name, default=None, minimum=1):
            return integer(config.get(name, default), name, minimum)

        self.layers = dim("num_hidden_layers")
        self.d = d = dim("hidden_size")
        self.vocab = dim("vocab_size")
        heads = dim("num_attention_heads")
        kv_heads = dim("num_key_value_heads", heads)
        if heads % kv_heads:
            raise ValueError("KV heads must divide attention heads")
        self.experts = dim("n_routed_experts", config.get("num_local_experts", 0), 0)
        self.shared = dim("n_shared_experts", 0, 0)
        self.prefix = dim("first_k_dense_replace", 0, 0)
        if self.prefix > self.layers:
            raise ValueError("invalid dense prefix")
        if self.experts and dim("num_experts_per_tok", 1) > self.experts:
            raise ValueError("more active than routed experts")
        self.ffn = dim("intermediate_size") if "intermediate_size" in config else None
        self.moe_ffn = dim("moe_intermediate_size") if "moe_intermediate_size" in config else self.ffn
        self.norms = {"input_layernorm": d, "post_attention_layernorm": d}
        self.attention = {}
        if "kv_lora_rank" in config or "qk_rope_head_dim" in config:
            rank, rope = dim("kv_lora_rank"), dim("qk_rope_head_dim")
            nope, v = dim("qk_nope_head_dim", 128), dim("v_head_dim", 128)
            self.kv_elements = rank + rope
            self.attention.update(kv_a_proj_with_mqa=(rank + rope, d),
                                  kv_b_proj=(heads * (nope + v), rank),
                                  q_proj=(heads * (nope + rope), d), o_proj=(d, heads * v))
            self.norms["self_attn.kv_a_layernorm"] = rank
            if config.get("q_lora_rank") is not None:
                q = dim("q_lora_rank")
                self.attention.update(q_a_proj=(q, d), q_b_proj=(heads * (nope + rope), q))
                self.norms["self_attn.q_a_layernorm"] = q
        else:
            if "head_dim" not in config and d % heads:
                raise ValueError("cannot derive head_dim")
            head = dim("head_dim", d // heads)
            self.kv_elements = 2 * kv_heads * head
            self.attention.update(q_proj=(heads * head, d), k_proj=(kv_heads * head, d),
                                  v_proj=(kv_heads * head, d), o_proj=(d, heads * head))
            self.norms.update({"self_attn.q_norm": head, "self_attn.k_norm": head})

    def shape(self, layer, name):
        stem, _, part = name.rpartition(".")
        if name in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
            stem, part = name, "weight"
        if part not in ("weight", "bias"):
            if name == "mlp.gate.e_score_correction_bias" and self.experts and layer >= self.prefix:
                return (self.experts,)
            raise ValueError(f"unsupported tensor {name}; supply tensor_bytes or tensor_shapes")
        if stem in self.norms:
            return (self.norms[stem],)
        if stem.startswith("self_attn."):
            dims = self.attention.get(stem.removeprefix("self_attn."))
        elif stem == "mlp.gate" and self.experts and layer >= self.prefix:
            dims = (self.experts, self.d)
        else:
            group, _, proj = stem.rpartition(".")
            width = self.ffn
            packed = 1
            if match := _EXPERT.fullmatch(group):
                if layer < self.prefix or int(match[1]) >= self.experts:
                    raise ValueError("expert outside configured MoE range")
                width = self.moe_ffn
            elif group == "mlp.shared_experts" and self.shared and self.experts and layer >= self.prefix:
                width = (self.moe_ffn or 0) * self.shared
            elif group == "mlp.experts" and self.experts and layer >= self.prefix:
                width, packed = self.moe_ffn, self.experts
            elif group != "mlp":
                width = None
            if not width:
                raise ValueError(f"cannot infer {name}; supply dimensions or tensor_bytes")
            dims = {"gate_proj": (width, self.d), "up_proj": (width, self.d),
                    "down_proj": (self.d, width), "gate_up_proj": (2 * width, self.d)}.get(proj)
            if dims and packed > 1:
                dims = (packed, *dims)
        if not dims:
            raise ValueError(f"cannot infer {name}; supply tensor_bytes or tensor_shapes")
        return dims[:-1] if part == "bias" else dims


@dataclass(frozen=True)
class Model:
    hidden_size: int
    weight_dtype: str
    kv_dtype: str
    layer_weight_bytes: tuple[int, ...]
    kv_bytes_per_layer_tok: int
    shared_boundary_bytes: dict[str, int]

    def summary(self, ctx_len=4096, batch_size=1):
        tokens = integer(ctx_len, "ctx_len", 1) * integer(batch_size, "batch_size", 1)
        layers = len(self.layer_weight_bytes)
        return {
            "model_summary": {
                "num_hidden_layers": layers, "hidden_size": self.hidden_size,
                "weight_dtype": self.weight_dtype, "kv_dtype": self.kv_dtype,
                "layer_weight_bytes": self.layer_weight_bytes,
                "total_weight_bytes": sum(self.layer_weight_bytes) + sum(self.shared_boundary_bytes.values()),
                "ctx_len": ctx_len, "batch_size": batch_size,
                "kv_bytes_per_layer_tok": self.kv_bytes_per_layer_tok,
                "kv_bytes_per_layer": tokens * self.kv_bytes_per_layer_tok,
                "total_kv_bytes": layers * tokens * self.kv_bytes_per_layer_tok,
            },
            "shared_boundary_bytes": self.shared_boundary_bytes,
        }


def load_model(config_path, index_path, *, weight_dtype="auto", kv_dtype="bf16"):
    """Read a local model; explicit byte counts take precedence over inferred shapes."""
    config = mapping(read_json(config_path), "config")
    # HF exports unset optional fields as null. Required dimensions still
    # go through the same validation as missing keys.
    config = {name: value for name, value in config.items() if value is not None}
    dims = _Dimensions(config)
    dtype = _dtype(config, weight_dtype)
    if kv_dtype not in KV_BYTES:
        raise ValueError("unsupported KV dtype")
    weights, sizes, shapes = tensor_metadata(index_path)
    if len(weights) < dims.layers:
        raise ValueError("index missing layers")
    layers = [0] * dims.layers
    shared = dict.fromkeys(_SHARED.values(), 0)
    for name in weights:
        match = _LAYER.fullmatch(name)
        if match:
            layer, suffix = int(match[1]), match[2]
            if layer >= dims.layers:
                raise ValueError("layer outside configured range")
        else:
            boundary = _SHARED.get(name.removeprefix("model."))
            if not boundary:
                raise ValueError(f"unknown model boundary: {name}")

        if name in sizes:
            size = sizes[name]
        else:
            inverse_scale = name.endswith(".weight_scale_inv")
            rate = RATES["fp32" if inverse_scale else dtype]
            if name in shapes:
                count = shapes[name]
            elif not match:
                count = dims.d if boundary == "norm" else dims.d * dims.vocab
            elif inverse_scale:
                # DeepSeek block FP8 stores a separate FP32 inverse scale per tile.
                shape = dims.shape(layer, suffix.removesuffix("_scale_inv"))
                block = config.get("quantization_config", {}).get("weight_block_size", [128, 128])
                if not isinstance(block, list) or len(block) != len(shape):
                    raise ValueError("invalid weight_block_size")
                count = math.prod((n - 1) // integer(b, "block size", 1) + 1 for n, b in zip(shape, block))
            else:
                count = math.prod(dims.shape(layer, suffix))
            size = (count * rate + 63) // 64
        if match:
            layers[layer] += size
        else:
            shared[boundary] += size
    if not all(layers):
        raise ValueError("index missing layers")
    return Model(dims.d, dtype, kv_dtype, tuple(layers), dims.kv_elements * KV_BYTES[kv_dtype], shared)
