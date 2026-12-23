"""Closed CPU/CUDA kernels. No HF code, tokenizer or client weights in a stage."""

from dataclasses import dataclass
import math
from pathlib import Path
import resource

import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F

if __package__:
    from .execution import Execution
else:
    from execution import Execution


def host_memory_limit():
    # The sandbox installs both soft limits before exec. A standalone worker
    # without either limit still gets the default CPU sandbox ceiling.
    limits = (resource.getrlimit(key)[0] for key in (resource.RLIMIT_AS, resource.RLIMIT_DATA))
    return min((n for n in limits if n != resource.RLIM_INFINITY), default=4 << 30)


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


def cast(x, dtype):
    # PyTorch's CPU half<->float copy kernel probes /proc/cpuinfo and sysfs.
    # Keep both outside Landlock; NumPy performs the same IEEE conversion.
    if x.dtype == dtype:
        return x
    if x.device.type == 'cpu' and {x.dtype, dtype} == {torch.float16, torch.float32}:
        target = np.float16 if dtype == torch.float16 else np.float32
        return torch.from_numpy(x.detach().numpy().astype(target))
    return x.to(dtype)


def rms(x, weight, eps):
    x = cast(x, torch.float32)
    variance = x.square().mean(-1, keepdim=True) + eps
    # rsqrt(+inf) is zero and would hide an overflowing FP32 reduction.
    if not torch.isfinite(variance).all():
        raise ValueError('ERR_NONFINITE_RMS')
    return cast(weight, torch.float32) * (x * torch.rsqrt(variance))


def rotate(x, cos, sin):
    x = cast(x, torch.float32)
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

    def size(self, batch, tokens, dtype=torch.float32):
        row_bytes = dtype.itemsize * math.prod(self.kv_shape) if self.kv_shape else 0
        return batch * (tokens * row_bytes + self.recurrent_bytes)

    def allocate(self, batch, tokens, *, device='cpu', dtype=torch.float32):
        kv = (torch.empty((batch, tokens, *self.kv_shape), dtype=dtype, device=device)
              if self.kv_shape else None)
        fixed = (torch.zeros((batch, self.recurrent_bytes), dtype=torch.uint8, device=device)
                 if self.recurrent_bytes else None)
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


class PagedCache:
    """Reserve the full quota up front; back rows in independently releasable pages."""
    PAGE = 128

    def __init__(self, layout, batch, capacity, execution):
        # Fixed recurrent state is per layer, never per page.
        if not layout.kv_shape or layout.recurrent_bytes:
            raise ValueError
        self.layout, self.batch, self.capacity = layout, batch, capacity
        self.execution = execution
        self.pages = []

    def rewind(self, pos):
        # No prefix copy. The last partial page is overwritten on append.
        del self.pages[(pos + self.PAGE - 1) // self.PAGE:]

    def append(self, pos, k, v):
        end = pos + k.size(1)
        if not 0 <= pos < end <= self.capacity:
            raise ValueError
        for page in range(pos // self.PAGE, (end - 1) // self.PAGE + 1):
            start = page * self.PAGE
            if page == len(self.pages):
                self.pages.append(self.layout.allocate(
                    self.batch, min(self.PAGE, self.capacity - start),
                    device=self.execution.device, dtype=self.execution.torch_dtype))
            offset = max(0, pos - start)
            rows = slice(max(start - pos, 0), start + self.PAGE - pos)
            self.pages[page].append(offset, k[:, rows], v[:, rows])
        if len(self.pages) == 1:
            return self.pages[0].kv[:, :end].unbind(2)
        prefix = [p.kv for p in self.pages[:-1]]
        prefix.append(self.pages[-1].kv[:, :(end - 1) % self.PAGE + 1])
        return torch.cat(prefix, dim=1).unbind(2)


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
    return cast(t, torch.float32)


class SwiGLU:
    def __init__(self, take, prefix, width, inner):
        self.gate = take(prefix + 'gate_proj.weight', inner, width)
        self.up = take(prefix + 'up_proj.weight', inner, width)
        self.down = take(prefix + 'down_proj.weight', width, inner)

    def __call__(self, x):
        x = cast(x, self.gate.dtype)
        return F.linear(F.silu(F.linear(x, self.gate)) * F.linear(x, self.up), self.down)


class RoutedMLP:
    """Separate SwiGLU experts with normalized softmax routing."""

    def __init__(self, take, width, inner, count, top_k):
        if not 1 <= top_k <= min(count, 32):
            raise ValueError
        self.top_k = top_k
        self.router = cast(take('mlp.gate.weight', count, width), torch.float32)
        self.experts = [SwiGLU(take, f'mlp.experts.{i}.', width, inner) for i in range(count)]

    def route(self, rows):
        with torch.autocast(rows.device.type, enabled=False):
            logits = F.linear(cast(rows, torch.float32), self.router)
            if not torch.isfinite(logits).all():
                raise ValueError
            scores, ids = logits.topk(self.top_k, dim=-1)
            return scores.softmax(-1), ids

    def __call__(self, x):
        rows = cast(x.flatten(0, 1), torch.float32)
        weights, ids = self.route(rows)
        out = torch.zeros_like(rows)
        for i, expert in enumerate(self.experts):
            tokens, slots = torch.where(ids == i)
            if tokens.numel():
                values = cast(expert(rows[tokens]), torch.float32)
                out.index_add_(0, tokens, values * weights[tokens, slots, None])
        return out.view_as(x)


def grouped_attention(q, k, v, mask):
    """Two bounded matmuls. Fold query groups into rows, never expand cached KV."""
    batch, heads, length, dim = q.shape
    end, kv_heads = k.shape[1:3]
    groups = batch * kv_heads
    # Explicit contiguous operands avoid hidden broadcast copies in matmul.
    # Scale out of place: a contiguous view may alias the only cache page.
    scale = dim ** -0.25
    query = q.contiguous().view(groups, -1, dim) * scale
    key = k.transpose(1, 2).contiguous().view(groups, end, dim) * scale
    scores = torch.bmm(query, key.transpose(1, 2)).float()
    # Check before introducing intentional -inf entries. Softmax otherwise
    # turns negative overflow into an apparently valid zero probability.
    if not torch.isfinite(scores).all():
        raise ValueError('ERR_NONFINITE_ATTENTION')
    if mask is not None:
        scores.view(batch, heads, length, end).masked_fill_(~mask, -math.inf)
    probabilities = scores.softmax(-1).to(q.dtype)
    value = v.transpose(1, 2).contiguous().view(groups, end, dim)
    return torch.bmm(probabilities, value).view(batch, heads, length, dim)


class DecoderLayer:
    def __init__(self, weights, prefix, plan, execution, remaining):
        cfg = plan['config']
        heads, kv_heads, dim = plan['heads'], plan['kv_heads'], plan['head_dim']
        self.heads, self.kv_heads, self.dim = heads, kv_heads, dim
        self.layout = StateLayout.from_plan(plan)
        if self.layout != StateLayout((2, kv_heads, dim)):
            raise ValueError
        self.eps = cfg['rms_norm_eps']
        width, inner = cfg['hidden_size'], cfg['intermediate_size']

        self.weight_bytes = 0
        self.mapped_bytes = 0
        self.dtype = execution.torch_dtype

        def take(name, *shape):
            dtype = (torch.float32 if name.endswith('layernorm.weight') or name == 'mlp.gate.weight'
                     else self.dtype)
            self.weight_bytes += math.prod(shape) * dtype.itemsize
            if remaining is not None and self.weight_bytes > remaining:
                raise ValueError('ERR_VRAM_LIMIT')
            source = weights[prefix + name]
            weight = take_weight(weights, prefix + name, *shape)
            # A synchronous cross-device dtype conversion may run the copy
            # kernel on the host. Cast first, then transfer exactly the charge.
            result = cast(weight, dtype).to(device=execution.device)
            if result is source:
                self.mapped_bytes += result.nbytes
            return result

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
        normalized = cast(rms(x, self.pre, self.eps), self.dtype)
        q, k, v = (F.linear(normalized, weight, bias).unflatten(-1, (-1, self.dim))
                   for weight, bias in self.projections)
        q = cast(rotate(q, cos, sin), self.dtype).transpose(1, 2)
        k = cast(rotate(k, cos, sin), self.dtype)
        # Fused SDPA can return finite output for nonfinite inputs. Validate
        # only the new rows, after the last narrowing cast and before append.
        # Combine device scalars so CUDA needs one host check, not three.
        if q.is_cuda:
            valid = torch.isfinite(q).all() & torch.isfinite(k).all()
        else:
            # CPU SDPA does not expose scores. Bound the unscaled FP32 dot
            # product by dim * max_abs**2, allowing headroom for rounding.
            # Cached keys already passed this same check on insertion.
            limit = min(torch.finfo(self.dtype).max,
                        math.sqrt(torch.finfo(torch.float32).max / (2 * self.dim)))
            valid = (q.abs().amax() <= limit) & (k.abs().amax() <= limit)
        if not (valid & torch.isfinite(v).all()):
            raise ValueError('ERR_NONFINITE_ATTENTION')
        k, v = state.append(pos, k, v)
        if q.is_cuda:
            # No SDPA backend selection or implicit FP32/GQA fallback on CUDA.
            attn = grouped_attention(q, k, v, mask)
        else:
            attn = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2),
                                                  attn_mask=mask, enable_gqa=self.heads != self.kv_heads)
        x = x + cast(F.linear(attn.transpose(1, 2).flatten(2), self.out), torch.float32)
        return x + cast(self.mlp(rms(x, self.post, self.eps)), torch.float32)


@dataclass
class _SpanBudget:
    """Reservations shared by all layer views of one single-flight worker."""
    kv_bytes: int = 0
    anchor_bytes: int = 0
    pages: int = 0

    @property
    def state_bytes(self):
        return self.kv_bytes + self.anchor_bytes


class DecoderStage:
    def __init__(self, root, plan, execution=Execution()):
        self.execution = execution
        self.device, self.dtype = execution.device, execution.torch_dtype
        self.max_vram_bytes = execution.vram_limit_bytes
        self.cuda = self.device != 'cpu'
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
        if not self.cuda:
            # Snapshot before loading this stage. Linux reports peak RSS in KiB;
            # keep at least 1 GiB for Python, shared mappings and native scratch
            # since unfaulted virtual mappings are not reflected in RSS.
            self.runtime_bytes = max(1 << 30, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss << 10)
        paths = [root / name for name in plan['ro_shard_paths']]
        weights = read_weights(paths)
        self.storage_bytes = plan['storage_bytes']
        self.active_vram_bytes = plan['active_vram_bytes']
        if (sum(t.nbytes for t in weights.values()) != self.storage_bytes
                or not 0 <= self.active_vram_bytes <= self.storage_bytes):
            raise ValueError
        # Charge the expanded execution tensors, not MX storage bytes or a
        # placement estimate that might exclude CPU-resident tables.
        self.layers = []
        self.weight_bytes = dim // 2 * 4  # FP32 inverse frequencies
        for i in range(self.start, self.end):
            remaining = self.max_vram_bytes - self.weight_bytes if self.cuda else None
            layer = DecoderLayer(weights, f'model.layers.{i}.', plan, execution, remaining)
            self.layers.append(layer)
            self.weight_bytes += layer.weight_bytes
        if weights or not self.layers:
            raise ValueError
        self.freq = 1. / (theta ** (torch.arange(0, dim, 2, device=self.device).float() / dim))
        self.projected = heads * dim
        self.kv_projected = kv_heads * dim
        # Include allocator rounding for all resident model tensors.
        self.resident_bytes = (max(self.weight_bytes, torch.cuda.memory_allocated(self.device))
                               if self.cuda else self.weight_bytes)
        if not self.cuda:
            # Even one unconverted norm can retain a whole safetensors mmap.
            # Charge host-only mapping overhead separately from tensor storage.
            mapped = sum(layer.mapped_bytes for layer in self.layers)
            self.mapping_overhead = 0
            if mapped:
                page = resource.getpagesize()
                files = sum((path.stat().st_size + page - 1) // page * page for path in paths)
                self.mapping_overhead = files - mapped
        self.inner = max(cfg['intermediate_size'], cfg.get('moe_intermediate_size', 0))
        self.experts = plan['experts']
        self.top_k = plan['top_k']
        self._budget = _SpanBudget()
        self._reset_session()
        if self.cuda:
            torch.cuda.empty_cache()

    def __copy__(self):
        # A span adapter splits a loaded stage into independently addressed
        # layers. Share weights and budget, never a live session or its refund.
        if self.states:
            raise ValueError('ERR_ACTIVE_SESSION')
        view = object.__new__(type(self))
        view.__dict__.update(self.__dict__)
        view._reset_session()
        return view

    @property
    def anchor(self):
        return bytes(self.anchors[self.pos * 32:(self.pos + 1) * 32])

    @property
    def pos(self):
        return self._pos

    @pos.setter
    def pos(self, new_pos):
        if not 0 <= new_pos <= self._pos:
            raise ValueError
        for state in self.states:
            state.rewind(new_pos)
        self._pos = new_pos
        if self.cuda:
            torch.cuda.empty_cache()

    @property
    def active_kv_bytes(self):
        return sum(layer.layout.size(self.batch, self.pos, self.dtype) for layer in self.layers)

    def advance(self, digest):
        self._pos += 1
        self.anchors[self.pos * 32:(self.pos + 1) * 32] = digest

    def _reset_session(self):
        self._pos = self.capacity = self.batch = 0
        self.reserved_kv_bytes = self._reserved_pages = 0
        self.states = []
        self.anchors = bytearray()

    def free(self):
        self._budget.kv_bytes -= self.reserved_kv_bytes
        self._budget.anchor_bytes -= len(self.anchors)
        self._budget.pages -= self._reserved_pages
        self._reset_session()
        if self.cuda:
            torch.cuda.empty_cache()

    def reserve(self, batch, tokens):
        if self.states or batch <= 0 or not 0 < tokens <= self.context:
            return False
        size = sum(layer.layout.size(batch, tokens, self.dtype) for layer in self.layers)
        history = 32 * (tokens + 1)
        pages = ((tokens + PagedCache.PAGE - 1) // PagedCache.PAGE) * len(self.layers)
        if (self._budget.state_bytes + size + history > self.max_bytes
                or self.cuda and self.resident_bytes + self._budget.kv_bytes + size > self.max_vram_bytes):
            return False
        # Construct both before publishing a reservation. A failed allocation
        # must not leave a partial charge or refund another layer on release.
        states = [PagedCache(layer.layout, batch, tokens, self.execution) for layer in self.layers]
        anchors = bytearray(history)
        self.states, self.anchors = states, anchors
        self.batch, self.capacity = batch, tokens
        self.reserved_kv_bytes, self._reserved_pages = size, pages
        self._budget.kv_bytes += size
        self._budget.anchor_bytes += history
        self._budget.pages += pages
        return True

    def fits_forward(self, batch, length, width):
        end = self.pos + length
        if batch != self.batch or width != self.width or not 0 < length or end > self.capacity:
            return False
        limit = self.max_vram_bytes if self.cuda else host_memory_limit()
        return self.forward_bytes(batch, length) <= limit

    def _cpu_workspace(self, batch, length, end):
        rows = batch * length
        size = self.dtype.itemsize
        # PU01 stays FP32/int32. The request backing array and output coexist
        # with the per-array bytes and joined frame during response encoding.
        buffers = 4 * rows * (self.width + 1) * 4
        # Layers and experts run serially. A single expert can receive every
        # row. Charge gate, SiLU, up and product at the actual projection dtype.
        projections = size * rows * (3 * self.width + 3 * self.projected
                                     + 2 * self.kv_projected + 4 * self.inner)
        # FP32 residuals, RMSNorm, RoPE, casts, gathered rows and accumulation;
        # router logits, top-k scratch, scores, int64 IDs and selection indices.
        fp32 = 4 * rows * (12 * self.width + 16 * self.projected)
        routing = rows * (24 * self.experts + 64 * self.top_k)
        # PagedCache may concatenate K/V. CPU SDPA's math path can then widen
        # both to FP32 and repeat/pack them at query-head width for GQA.
        prefix = batch * end * (2 * (size + 4) * self.kv_projected + 4 * 4 * self.projected)
        # Scores, scaled/masked scores, softmax, masks and int64 key positions.
        attention = 20 * rows * self.heads * end + 8 * end
        return buffers + projections + fp32 + routing + prefix + attention

    def forward_bytes(self, batch, length):
        """Charge live storage before reading a cut's tensor bytes."""
        rows = batch * length
        end = self.pos + length
        if not self.cuda:
            return (self.runtime_bytes + self.resident_bytes + self.mapping_overhead
                    + self._budget.state_bytes + self._cpu_workspace(batch, length, end))
        # One default stream: :4096:8 cuBLAS plus 4096 KiB cuBLASLt.
        # Allow 512-byte allocator rounding for each KV page and temporary.
        workspace = (36 << 20) + 512 * (self._budget.pages + 256)
        # Residuals, norms, RoPE, QKV and output projections, SwiGLU, routing.
        workspace += rows * (4 * (12 * self.width + 16 * self.projected + 4 * self.inner
                                   + 2 * self.experts) + 64 * self.top_k)
        # In addition to the reserved pages: concatenated K+V, contiguous
        # K+V and scaled K. Charge all five at FP32 even for half precision.
        workspace += 5 * 4 * batch * end * self.kv_projected
        # Scores, FP32 softmax, cast probabilities and both boolean masks.
        workspace += 16 * rows * self.heads * end + 8 * end
        return self.resident_bytes + self._budget.kv_bytes + workspace

    def forward(self, x, positions):
        if not self.fits_forward(*x.shape):
            raise ValueError('ERR_CAP')
        x = x.to(device=self.device, dtype=torch.float32)
        positions = positions.to(self.device)
        end = self.pos + x.size(1)
        angles = positions.float().unsqueeze(-1) * self.freq
        angles = torch.cat((angles, angles), -1).unsqueeze(2)
        cos, sin = angles.cos(), angles.sin()
        mask = None
        if x.size(1) > 1:
            mask = torch.arange(end, device=self.device) <= positions[0, :, None]
        for layer, state in zip(self.layers, self.states, strict=True):
            x = layer(x, state, self.pos, cos, sin, mask)
        return x.to(device='cpu', dtype=torch.float32)
