"""Closed CPU decoder kernels. No HF code, tokenizer or client weights in a stage."""

from dataclasses import dataclass
import math
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn import functional as F


def read_weights(paths):
    result = {}
    for path in paths:
        if Path(path).suffix != '.safetensors':
            raise ValueError
        with safe_open(path, framework='pt', device='cpu') as archive:
            for name in archive.keys():
                if name in result:
                    raise ValueError
                result[name] = archive.get_tensor(name)
    return result


def rms(x, weight, eps):
    return weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))


def rotate(x, cos, sin):
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


@dataclass(frozen=True)
class StateLayout:
    """One layer's growing cache and/or fixed-size recurrent component."""
    kv_shape: tuple[int, ...] = ()
    recurrent_bytes: int = 0

    @classmethod
    def from_plan(cls, plan):
        # The verified stage slice describes the execution layout, independent
        # of on-disk weight dtype and active VRAM placement.
        shape = tuple(plan['kv_shape'])
        fixed = plan['recurrent_bytes']
        if any(d <= 0 for d in shape) or fixed < 0 or not (shape or fixed):
            raise ValueError
        return cls(shape, fixed)

    def size(self, batch, tokens):
        row_bytes = 4 * math.prod(self.kv_shape) if self.kv_shape else 0
        return batch * (tokens * row_bytes + self.recurrent_bytes)

    def allocate(self, batch, tokens):
        kv = torch.empty((batch, tokens, *self.kv_shape), dtype=torch.float32) if self.kv_shape else None
        fixed = torch.zeros((batch, self.recurrent_bytes), dtype=torch.uint8) if self.recurrent_bytes else None
        return LayerState(kv, fixed)


@dataclass
class LayerState:
    # The session owns a single logical cursor across layers. Only the prefix
    # through that cursor can be read; a draft tail is overwritten on append.
    kv: torch.Tensor | None
    recurrent: torch.Tensor | None

    def append(self, pos, k, v):
        end = pos + k.size(1)
        self.kv[:, pos:end, 0].copy_(k)
        self.kv[:, pos:end, 1].copy_(v)
        return self.kv[:, :end].unbind(2)


def expand_mx(data, scales, width):
    """Decode row-major MXFP4 E2M1 (low nibble first) or MXFP8 E4M3, E8M0/32."""
    if data.dtype in (torch.uint8, getattr(torch, 'float4_e2m1fn_x2', None)):
        data = data.view(torch.uint8)
        if data.size(-1) != (width + 1) // 2:
            raise ValueError
        codes = torch.stack((data & 15, data >> 4), -1).flatten(-2)[..., :width]
        lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
        values = lut[(codes & 7).long()] * torch.where(codes < 8, 1., -1.)
    elif data.dtype == torch.float8_e4m3fn and data.size(-1) == width:
        values = data.float()
    else:
        raise ValueError
    if (scales.shape != (*values.shape[:-1], (width + 31) // 32)
            or scales.dtype not in (torch.uint8, getattr(torch, 'float8_e8m0fnu', None))):
        raise ValueError
    raw = scales.view(torch.uint8)
    if (raw == 255).any():
        raise ValueError
    factors = torch.exp2(raw.float() - 127).repeat_interleave(32, -1)
    return values * factors[..., :width]


def take_weight(weights, key, *shape):
    t = weights.pop(key)
    if key + '_scale' in weights:
        if t.shape[:-1] != shape[:-1]:
            raise ValueError
        t = expand_mx(t, weights.pop(key + '_scale'), shape[-1])
    if t.shape != shape or t.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError
    return t.float()


class SwiGLU:
    def __init__(self, take, prefix, width, inner):
        self.gate = take(prefix + 'gate_proj.weight', inner, width)
        self.up = take(prefix + 'up_proj.weight', inner, width)
        self.down = take(prefix + 'down_proj.weight', width, inner)

    def __call__(self, x):
        return F.linear(F.silu(F.linear(x, self.gate)) * F.linear(x, self.up), self.down)


class RoutedMLP:
    """Separate SwiGLU experts with normalized softmax routing."""

    def __init__(self, take, width, inner, count, top_k):
        if not 1 <= top_k <= min(count, 32):
            raise ValueError
        self.top_k = top_k
        self.router = take('mlp.gate.weight', count, width)
        self.experts = [SwiGLU(take, f'mlp.experts.{i}.', width, inner) for i in range(count)]

    def __call__(self, x):
        rows = x.flatten(0, 1)
        scores, ids = F.linear(rows, self.router).topk(self.top_k, dim=-1)
        weights = scores.softmax(-1)
        out = torch.zeros_like(rows)
        for i, expert in enumerate(self.experts):
            tokens, slots = torch.where(ids == i)
            if tokens.numel():
                out.index_add_(0, tokens, expert(rows[tokens]) * weights[tokens, slots, None])
        return out.view_as(x)


class DecoderLayer:
    def __init__(self, weights, prefix, plan):
        cfg = plan['config']
        heads, kv_heads, dim = plan['heads'], plan['kv_heads'], plan['head_dim']
        self.heads, self.kv_heads, self.dim = heads, kv_heads, dim
        self.layout = StateLayout.from_plan(plan)
        if self.layout != StateLayout((2, kv_heads, dim)):
            raise ValueError
        self.eps = cfg['rms_norm_eps']
        width, inner = cfg['hidden_size'], cfg['intermediate_size']

        def take(name, *shape):
            return take_weight(weights, prefix + name, *shape)

        self.pre = take('input_layernorm.weight', width)
        self.post = take('post_attention_layernorm.weight', width)
        self.projections = []
        for letter, count in zip('qkv', (heads, kv_heads, kv_heads)):
            name = f'self_attn.{letter}_proj.'
            weight = take(name + 'weight', count * dim, width)
            bias = take(name + 'bias', count * dim) if prefix + name + 'bias' in weights else None
            self.projections.append((weight, bias))
        self.out = take('self_attn.o_proj.weight', width, heads * dim)
        if prefix + 'mlp.gate.weight' in weights:
            self.mlp = RoutedMLP(take, width, cfg.get('moe_intermediate_size', inner),
                                 plan['experts'], plan['top_k'])
        else:
            self.mlp = SwiGLU(take, 'mlp.', width, inner)

    def __call__(self, x, state, pos, cos, sin, mask):
        normalized = rms(x, self.pre, self.eps)
        q, k, v = (F.linear(normalized, weight, bias).unflatten(-1, (-1, self.dim))
                   for weight, bias in self.projections)
        q = rotate(q, cos, sin).transpose(1, 2)
        k, v = state.append(pos, rotate(k, cos, sin), v)
        attn = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2),
                                              attn_mask=mask, enable_gqa=self.heads != self.kv_heads)
        x = x + F.linear(attn.transpose(1, 2).flatten(2), self.out)
        return x + self.mlp(rms(x, self.post, self.eps))


class DecoderStage:
    def __init__(self, root, plan):
        self.id = plan['stage_id']
        self.start, self.end = plan['layer_start'], plan['layer_end']
        self.width, self.max_bytes = plan['boundary_width'], plan['state_cap']
        cfg = plan['config']
        self.context = cfg['max_position_embeddings']
        heads, kv_heads, dim = plan['heads'], plan['kv_heads'], plan['head_dim']
        self.heads = heads
        # The supervisor resolves HF aliases before launch. Only default RoPE
        # with one explicit frequency base is valid in a stage snapshot.
        theta = cfg['rope_theta']
        # Never treat a new state transition or residual mixer as vanilla GQA.
        types = plan['layer_types'] or ()
        if (cfg.get('is_causal', True) is not True
                or cfg['model_type'] not in ('llama', 'qwen2') or self.width != cfg['hidden_size']
                or any(t not in ('full_attention', 'attention', 'gqa', 'mha') for t in types)
                or plan['recurrent_bytes'] or plan['has_mla'] or plan['attn_res_blocks']
                or plan['csa_window_size'] or plan['engram_bytes']
                or cfg.get('hidden_act', 'silu') != 'silu' or cfg.get('use_sliding_window')
                or 'rope_parameters' in cfg or 'rope_scaling' in cfg
                or not 0 < theta < math.inf or not 0 < cfg['rms_norm_eps'] < math.inf
                or not dim or dim % 2 or not heads or not kv_heads or heads % kv_heads):
            raise ValueError
        weights = read_weights(root / name for name in plan['ro_shard_paths'])
        if (sum(t.nbytes for t in weights.values()) != plan['storage_bytes']
                or not 0 <= plan['active_vram_bytes'] <= plan['storage_bytes']):
            raise ValueError
        self.layers = [DecoderLayer(weights, f'model.layers.{i}.', plan)
                       for i in range(self.start, self.end)]
        if weights or not self.layers:
            raise ValueError
        self.freq = 1. / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.free()

    @property
    def anchor(self):
        return bytes(self.anchors[self.pos * 32:(self.pos + 1) * 32])

    def advance(self, digest):
        self.pos += 1
        self.anchors[self.pos * 32:(self.pos + 1) * 32] = digest

    def free(self):
        self.pos = self.capacity = self.batch = 0
        self.states = []
        self.anchors = bytearray()

    def reserve(self, batch, tokens):
        size = sum(layer.layout.size(batch, tokens) for layer in self.layers)
        if not batch or not 0 < tokens <= self.context or size + 32 * (tokens + 1) > self.max_bytes:
            return False
        self.states = [layer.layout.allocate(batch, tokens) for layer in self.layers]
        self.anchors = bytearray(32 * (tokens + 1))
        self.batch, self.capacity = batch, tokens
        return True

    def forward(self, x, positions):
        end = self.pos + x.size(1)
        angles = positions.float().unsqueeze(-1) * self.freq
        angles = torch.cat((angles, angles), -1).unsqueeze(2)
        cos, sin = angles.cos(), angles.sin()
        mask = None
        if x.size(1) > 1:
            mask = torch.arange(end) <= positions[0, :, None]
        for layer, state in zip(self.layers, self.states, strict=True):
            x = layer(x, state, self.pos, cos, sin, mask)
        return x
