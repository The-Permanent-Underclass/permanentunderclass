"""Real PyTorch causal Transformer LM (TinyCausalLM) for pu-diloco training."""

from __future__ import annotations

import ctypes
import math
import os
import time
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from pu_diloco.spec import (
    BYTE_VOCAB_SIZE,
    DEFAULT_EXECUTION_LIMITS,
    AuditConfigurationError,
    ExecutionLimits,
    ResourceLimitError,
    RoundSpec,
    ShardBudget,
    ValidationError,
    WeightRows,
    estimate_model_parameter_bytes,
    preflight_training_shard,
    snapshot_flat_bytes,
    validate_batch_limits,
    validate_eval_limits,
    validate_model_limits,
)


@lru_cache(maxsize=1)
def _cpu_thread_controls() -> ctypes.CDLL:
    """Bind only the task/thread-local C APIs of PyTorch's own OpenMP and MKL runtimes."""
    try:
        runtime = ctypes.CDLL(torch._C.__file__, mode=getattr(os, "RTLD_NOLOAD", 0))
        runtime.omp_get_max_threads.argtypes = []
        runtime.omp_get_max_threads.restype = ctypes.c_int
        runtime.omp_set_num_threads.argtypes = [ctypes.c_int]
        runtime.omp_set_num_threads.restype = None
        if torch.backends.mkl.is_available():
            # The mixed-case symbol is the C ABI; the lowercase Fortran ABI takes a pointer.
            runtime.MKL_Set_Num_Threads_Local.argtypes = [ctypes.c_int]
            runtime.MKL_Set_Num_Threads_Local.restype = ctypes.c_int
            runtime.MKL_Get_Max_Threads.argtypes = []
            runtime.MKL_Get_Max_Threads.restype = ctypes.c_int
        return runtime
    except (AttributeError, OSError) as exc:
        raise AuditConfigurationError("PyTorch lacks local CPU thread controls") from exc


def _pin_cpu_reductions(stack: ExitStack) -> None:
    """Use one reduction order without torch.set_num_threads or any process-wide writes."""
    try:
        precision = torch.get_float32_matmul_precision()
    except RuntimeError as exc:
        raise AuditConfigurationError("Conflicting FP32 matmul precision settings") from exc
    if precision != "highest":
        raise AuditConfigurationError("CPU replay requires full FP32 matmul precision")

    # Initialize ATen's lazy per-thread defaults before overriding them.
    threads = torch.get_num_threads()
    if not torch.backends.openmp.is_available():
        if threads != 1:
            raise AuditConfigurationError("CPU replay requires a single-threaded process or OpenMP")
        return

    runtime = _cpu_thread_controls()
    # OpenMP's nthreads-var belongs to the calling task. MKL has a separate
    # per-thread override, where 0 means inherit the process default.
    if threads != 1:
        stack.callback(runtime.omp_set_num_threads, runtime.omp_get_max_threads())
        runtime.omp_set_num_threads(1)
    if torch.backends.mkl.is_available() and runtime.MKL_Get_Max_Threads() != 1:
        previous = runtime.MKL_Set_Num_Threads_Local(1)
        stack.callback(runtime.MKL_Set_Num_Threads_Local, previous)
        if runtime.MKL_Get_Max_Threads() != 1:
            raise AuditConfigurationError("Cannot pin MKL replay parallelism")
    if torch.get_num_threads() != 1:
        raise AuditConfigurationError("Cannot pin ATen replay parallelism")


@contextmanager
def fp32_arithmetic(device: str | torch.device = "cpu") -> Iterator[None]:
    """Scope CPU reduction order and disable caller AMP for training and verification."""
    with ExitStack() as stack:
        _pin_cpu_reductions(stack)
        for kind in {"cpu", "cuda", torch.device(device).type}:
            stack.enter_context(torch.autocast(device_type=kind, enabled=False))
        yield


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters for TinyCausalLM."""

    vocab_size: int = BYTE_VOCAB_SIZE
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 176
    max_seq_len: int = 128
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self) -> None:
        for fname, val, min_v in (
            ("vocab_size", self.vocab_size, BYTE_VOCAB_SIZE),
            ("d_model", self.d_model, 8),
            ("n_heads", self.n_heads, 1),
            ("n_layers", self.n_layers, 1),
            ("d_ff", self.d_ff, 8),
            ("max_seq_len", self.max_seq_len, 4),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < min_v:
                raise ValidationError(f"{fname} must be an integer >= {min_v}, got {val!r}")
        if self.d_model % self.n_heads != 0:
            raise ValidationError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValidationError("head_dim (d_model // n_heads) must be even for RoPE")
        for fname, val in (("rope_theta", self.rope_theta), ("rms_norm_eps", self.rms_norm_eps)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValidationError(f"{fname} must be a finite float > 0, got {val!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelConfig:
        """Load a complete manifest; constructor defaults are only for new models."""
        if not isinstance(data, Mapping) or data.keys() != {f.name for f in fields(cls)}:
            raise ValidationError("Expected the exact TinyCausalLM model_config fields")
        return cls(**data)

    def expected_parameter_count(self) -> int:
        """Return exact total scalar parameter count in O(1) without expanding shape tables."""
        return (
            2 * self.vocab_size * self.d_model
            + self.d_model
            + self.n_layers * (2 * self.d_model + 4 * self.d_model * self.d_model + 3 * self.d_model * self.d_ff)
        )

    def expected_parameter_bytes(self, dtype_bytes: int = 4) -> int:
        """Return exact total parameter byte size in O(1) without allocating tensors."""
        return estimate_model_parameter_bytes(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            d_ff=self.d_ff,
            dtype_bytes=dtype_bytes,
        )

    def training_shard_budget(
        self, spec: RoundSpec, *, limits: ExecutionLimits, max_storage_bytes: int,
    ) -> ShardBudget:
        """TinyCausalLM trains one fully resident FP32 group without cached state."""
        return preflight_training_shard(
            spec,
            weights=(WeightRows(
                "FP32", rows=1, width=self.expected_parameter_count(), resident_rows=1, trainable=True,
            ),),
            boundary_shape=(self.d_model,),
            boundary_dtype="FP32",
            max_storage_bytes=max_storage_bytes,
            max_active_bytes=limits.max_parameter_bytes + limits.max_activation_bytes,
            limits=limits,
        )

    def expected_tensor_count(self) -> int:
        """Return exact parameter tensor count in O(1)."""
        return 3 + 7 * self.n_layers

    def validate_limits(
        self,
        *,
        limits: ExecutionLimits | None = None,
        max_parameter_bytes: int | None = None,
        dtype_bytes: int = 4,
    ) -> int:
        """Enforce local architecture and total parameter-byte limits in O(1) before allocation."""
        return validate_model_limits(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            d_ff=self.d_ff,
            dtype_bytes=dtype_bytes,
            limits=limits,
            max_parameter_bytes=max_parameter_bytes,
        )

    def expected_parameter_shapes(
        self,
        *,
        limits: ExecutionLimits | None = None,
        max_parameter_bytes: int | None = None,
    ) -> dict[str, tuple[int, ...]]:
        """Return the exact canonical parameter name -> shape mapping after enforcing limits."""
        self.validate_limits(limits=limits, max_parameter_bytes=max_parameter_bytes)
        shapes: dict[str, tuple[int, ...]] = {
            "token_emb.weight": (self.vocab_size, self.d_model),
            "final_norm.weight": (self.d_model,),
            "lm_head.weight": (self.vocab_size, self.d_model),
        }
        for i in range(self.n_layers):
            shapes[f"blocks.{i}.attn_norm.weight"] = (self.d_model,)
            shapes[f"blocks.{i}.attn.qkv.weight"] = (3 * self.d_model, self.d_model)
            shapes[f"blocks.{i}.attn.out_proj.weight"] = (self.d_model, self.d_model)
            shapes[f"blocks.{i}.mlp_norm.weight"] = (self.d_model,)
            shapes[f"blocks.{i}.mlp.w_gate.weight"] = (self.d_ff, self.d_model)
            shapes[f"blocks.{i}.mlp.w_up.weight"] = (self.d_ff, self.d_model)
            shapes[f"blocks.{i}.mlp.w_down.weight"] = (self.d_model, self.d_ff)
        return dict(sorted(shapes.items()))

    def validate_parameter_state(
        self,
        state: Mapping[str, torch.Tensor],
        *,
        label: str = "weights",
        allow_empty: bool = False,
        require_finite: bool = False,
        error_cls: type[Exception] = ValidationError,
        limits: ExecutionLimits | None = None,
        max_parameter_bytes: int | None = None,
    ) -> dict[str, tuple[int, ...]]:
        """Validate a tensor mapping strictly against bounded expected parameter shapes."""
        if not isinstance(state, Mapping):
            raise error_cls(f"{label} must be a mapping of parameter tensors")
        self.validate_limits(limits=limits, max_parameter_bytes=max_parameter_bytes)
        if allow_empty and len(state) == 0:
            return {}
        expected = self.expected_parameter_shapes(
            limits=limits, max_parameter_bytes=max_parameter_bytes
        )
        if set(state.keys()) != set(expected.keys()):
            missing = sorted(set(expected.keys()) - set(state.keys()))
            extra = sorted(set(state.keys()) - set(expected.keys()))
            raise error_cls(
                f"{label} tensor schema mismatch against ModelConfig: "
                f"missing={missing}, extra={extra}"
            )
        for name, exp_shape in expected.items():
            tensor = state[name]
            if not isinstance(tensor, torch.Tensor):
                raise error_cls(
                    f"{label} entry {name!r} must be a torch.Tensor, got {type(tensor).__name__}"
                )
            if not tensor.dtype.is_floating_point:
                raise error_cls(
                    f"{label} tensor {name!r} must have floating-point dtype, got {tensor.dtype}"
                )
            actual_shape = tuple(int(d) for d in tensor.shape)
            if actual_shape != exp_shape:
                raise error_cls(
                    f"{label} shape mismatch for {name!r}: expected {exp_shape}, got {actual_shape}"
                )
            if require_finite and not bool(torch.isfinite(tensor).all().item()):
                raise error_cls(f"{label} tensor {name!r} contains non-finite values")
        return expected


class ModelStateDict(dict[str, torch.Tensor]):
    """Parameter state dict carrying the verified immutable ModelConfig that produced it."""

    def __init__(
        self,
        items: dict[str, torch.Tensor] | list[tuple[str, torch.Tensor]] = (),
        *,
        model_config: ModelConfig,
    ) -> None:
        super().__init__(items)
        if not isinstance(model_config, ModelConfig):
            raise ValidationError("model_config must be a ModelConfig instance")
        self._model_config = model_config

    @property
    def model_config(self) -> ModelConfig:
        return self._model_config

    def copy(self) -> ModelStateDict:
        return ModelStateDict(super().copy(), model_config=self._model_config)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half_dim, device=device, dtype=torch.float32) / half_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # [T, head_dim // 2]
    cos = freqs.cos()[None, None, :, :]  # [1, 1, T, half_dim]
    sin = freqs.sin()[None, None, :, :]
    return cos, sin


def _apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # x: [B, H, T, D]
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat((out1, out2), dim=-1)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with Rotary Positional Embeddings (RoPE)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False, dtype=torch.float32)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False, dtype=torch.float32)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=-1)
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_proj(out)


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward network matching modern frontier LLM blocks."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False, dtype=torch.float32)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False, dtype=torch.float32)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Pre-norm causal Transformer block (RMSNorm + RoPE MHA + RMSNorm + SwiGLU)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, causal_mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class TinyCausalLM(nn.Module):
    """Byte-level causal Transformer LM with RoPE, RMSNorm, and SwiGLU blocks."""

    def __init__(
        self, config: ModelConfig | None = None, *, generator: torch.Generator | None = None
    ) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        # Embedding and Linear constructors cannot take a generator. Build only
        # their metadata for seeded starts so they never advance the shared RNG.
        with torch.device("meta") if generator is not None else nullcontext():
            self.token_emb = nn.Embedding(self.config.vocab_size, self.config.d_model, dtype=torch.float32)
            self.blocks = nn.ModuleList(
                [TransformerBlock(self.config) for _ in range(self.config.n_layers)]
            )
            self.final_norm = RMSNorm(self.config.d_model, eps=self.config.rms_norm_eps)
            self.lm_head = nn.Linear(
                self.config.d_model, self.config.vocab_size, bias=False, dtype=torch.float32
            )
        if generator is not None:
            self.to_empty(device=generator.device)
            # Preserve the original serial seed -> genesis mapping. The default
            # constructor draws preceded the LM's normal initialization in v1.
            nn.init.normal_(self.token_emb.weight, generator=generator)
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5), generator=generator)
        self._init_weights(generator)

    def _init_weights(self, generator: torch.Generator | None) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02, generator=generator)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValidationError(
                f"Input sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )
        x = self.token_emb(input_ids)
        head_dim = self.config.d_model // self.config.n_heads
        cos, sin = _build_rope_cache(
            seq_len,
            head_dim,
            self.config.rope_theta,
            x.device,
        )
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )[None, None, :, :]

        for block in self.blocks:
            x = block(x, cos, sin, causal_mask)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1),
            )
        return logits, loss

    def parameter_state_dict(self) -> ModelStateDict:
        """Return a canonical sorted dictionary of detached FP32 CPU parameter tensors."""
        return ModelStateDict(
            {
                name: param.detach().cpu().to(torch.float32).contiguous().clone()
                for name, param in sorted(self.named_parameters(), key=lambda kv: kv[0])
            },
            model_config=self.config,
        )


def create_model(
    config: ModelConfig | None = None,
    *,
    seed: int = 0,
    device: str | torch.device = "cpu",
    execution_limits: ExecutionLimits | None = None,
) -> TinyCausalLM:
    """Deterministically instantiate TinyCausalLM from ``seed`` after enforcing local limits."""
    cfg = config or ModelConfig()
    cfg.validate_limits(limits=execution_limits)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return TinyCausalLM(cfg, generator=generator).to(device)


def load_parameter_state(
    model: TinyCausalLM,
    state: dict[str, torch.Tensor],
    *,
    device: str | torch.device = "cpu",
) -> None:
    """Strictly load parameter tensors into ``model`` with exact key & shape checks."""
    expected = dict(model.named_parameters())
    if set(state.keys()) != set(expected.keys()):
        missing = sorted(set(expected.keys()) - set(state.keys()))
        extra = sorted(set(state.keys()) - set(expected.keys()))
        raise ValidationError(f"State dict key mismatch: missing={missing}, extra={extra}")
    with torch.no_grad():
        for name, param in expected.items():
            tensor = state[name]
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValidationError(
                    f"Shape mismatch for {name!r}: expected {tuple(param.shape)}, "
                    f"got {tuple(tensor.shape)}"
                )
            param.copy_(tensor.to(device=device, dtype=param.dtype))


def iter_eval_batches(
    eval_bytes: bytes,
    seq_len: int,
    batch_size: int,
    *,
    execution_limits: ExecutionLimits | None = None,
    deadline_monotonic: float | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Lazily yield non-overlapping ``(x, y)`` eval batches one batch at a time in bounded RAM.

    Enforces raw shard size, batch/token caps, and optional monotonic deadline before
    indexing and on every batch iteration without materializing full-shard int64 tensors.
    """
    limits = execution_limits if execution_limits is not None else DEFAULT_EXECUTION_LIMITS
    if deadline_monotonic is None:
        deadline_monotonic = time.monotonic() + limits.max_wall_time_s
    if time.monotonic() > deadline_monotonic:
        raise ResourceLimitError(
            f"Evaluation exceeded max_wall_time_s ({limits.max_wall_time_s:.3f}s) before preparation"
        )
    validate_batch_limits(batch_size=batch_size, seq_len=seq_len, limits=limits)
    eval_snap = snapshot_flat_bytes(
        eval_bytes,
        label="eval_bytes",
        max_bytes=limits.max_shard_bytes,
        min_bytes=seq_len + 1,
    )

    num_windows = (len(eval_snap) - 1) // seq_len
    total_batches = (num_windows + batch_size - 1) // batch_size
    for batch_idx, start in enumerate(range(0, num_windows, batch_size)):
        if time.monotonic() > deadline_monotonic:
            raise ResourceLimitError(
                f"Evaluation exceeded max_wall_time_s ({limits.max_wall_time_s:.3f}s) "
                f"while preparing batch {batch_idx}/{total_batches}"
            )
        count = min(batch_size, num_windows - start)
        byte_start = start * seq_len
        byte_end = (start + count) * seq_len + 1
        # Copy only this single batch's contiguous byte span (count * seq_len + 1 bytes).
        buf = bytearray(memoryview(eval_snap)[byte_start:byte_end])
        u8 = torch.frombuffer(buf, dtype=torch.uint8)
        span = count * seq_len
        bx = u8[:span].view(count, seq_len).to(torch.long)
        by = u8[1 : span + 1].view(count, seq_len).to(torch.long)
        yield bx, by
        del bx, by, u8, buf


def make_eval_batches(
    eval_bytes: bytes,
    seq_len: int,
    batch_size: int,
    *,
    execution_limits: ExecutionLimits | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Materialize non-overlapping ``(x, y)`` eval batches if total int64 buffers fit in cap."""
    limits = execution_limits if execution_limits is not None else DEFAULT_EXECUTION_LIMITS
    validate_batch_limits(batch_size=batch_size, seq_len=seq_len, limits=limits)
    eval_snap = snapshot_flat_bytes(
        eval_bytes,
        label="eval_bytes",
        max_bytes=limits.max_shard_bytes,
        min_bytes=seq_len + 1,
    )
    num_windows = (len(eval_snap) - 1) // seq_len
    batch_count = (num_windows + batch_size - 1) // batch_size
    # Include Python list/tuple and tensor wrappers plus the live uint8 batch.
    materialized_bytes = num_windows * 2 * seq_len * 8 + batch_count * 512 + batch_size * seq_len + 1
    if materialized_bytes > limits.max_activation_bytes:
        raise ResourceLimitError(
            f"Materializing all {batch_count} eval batches ({materialized_bytes} bytes) "
            f"exceeds local max_activation_bytes ({limits.max_activation_bytes}); "
            "use iter_eval_batches() for lazy streaming"
        )
    return list(
        iter_eval_batches(
            eval_snap,
            seq_len=seq_len,
            batch_size=batch_size,
            execution_limits=limits,
        )
    )


@torch.no_grad()
def evaluate_loss(
    model: TinyCausalLM,
    eval_bytes: bytes,
    *,
    seq_len: int = 64,
    batch_size: int = 8,
    device: str | torch.device = "cpu",
    execution_limits: ExecutionLimits | None = None,
) -> float:
    """Compute deterministic mean cross-entropy loss on held-out ``eval_bytes`` lazily."""
    limits = execution_limits if execution_limits is not None else DEFAULT_EXECUTION_LIMITS
    if not isinstance(limits, ExecutionLimits):
        raise ValidationError("execution_limits must be an ExecutionLimits instance")
    t_start = time.monotonic()
    deadline = t_start + limits.max_wall_time_s
    eval_snap = snapshot_flat_bytes(
        eval_bytes,
        label="eval_bytes",
        max_bytes=limits.max_shard_bytes,
    )
    first_param = next(model.parameters(), None)
    dtype_bytes = first_param.element_size() if first_param is not None else 4
    validate_eval_limits(
        seq_len=seq_len,
        batch_size=batch_size,
        d_model=model.config.d_model,
        d_ff=model.config.d_ff,
        n_heads=model.config.n_heads,
        vocab_size=model.config.vocab_size,
        max_model_seq_len=model.config.max_seq_len,
        n_layers=model.config.n_layers,
        dtype_bytes=dtype_bytes,
        training=False,
        eval_len_bytes=len(eval_snap),
        limits=limits,
    )
    was_training = model.training
    model.eval()
    try:
        num_windows = (len(eval_snap) - 1) // seq_len
        total_batches = (num_windows + batch_size - 1) // batch_size
        total_loss = 0.0
        total_tokens = 0
        batches = iter_eval_batches(
            eval_snap,
            seq_len=seq_len,
            batch_size=batch_size,
            execution_limits=limits,
            deadline_monotonic=deadline,
        )
        with fp32_arithmetic(device):
            for batch_idx, (bx, by) in enumerate(batches):
                elapsed = time.monotonic() - t_start
                if elapsed > limits.max_wall_time_s:
                    raise ResourceLimitError(
                        f"Evaluation exceeded max_wall_time_s ({elapsed:.3f}s > "
                        f"{limits.max_wall_time_s:.3f}s) at batch {batch_idx}/{total_batches}"
                    )
                bx = bx.to(device)
                by = by.to(device)
                # Do not retain the previous batch's logits during the next forward.
                loss = model(bx, by)[1]
                assert loss is not None
                n_tokens = int(by.numel())
                total_loss += float(loss.item()) * n_tokens
                total_tokens += n_tokens
                if time.monotonic() > deadline:
                    raise ResourceLimitError("Evaluation exceeded max_wall_time_s")
        return total_loss / max(total_tokens, 1)
    finally:
        if was_training:
            model.train()
