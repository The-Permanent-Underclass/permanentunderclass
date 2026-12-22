"""Reject arithmetic overflow even when attention returns finite activations."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from python.pu_worker import AttemptFailed, SplitModel, wire as w
from python.pu_worker.execution import Execution
from python.pu_worker.model import grouped_attention
from python.pu_worker.tests.test_redteam_issue_18 import bins, build_llama
from python.pu_worker.tests.test_redteam_issue_26 import (
    load_worker, make_stage, request, reserve,
)


@torch.inference_mode()
def test_verified_fp16_overflow_aborts_split_without_committing(bins, tmp_path):
    def overflow(weights):
        weights['model.embed_tokens.weight'][1].fill_(0.001)
        weights['model.layers.0.self_attn.k_proj.weight'].fill_(2048.)
        assert all(torch.isfinite(t.half()).all() for t in weights.values())

    ref, paths = build_llama(bins, tmp_path, mutate=overflow)
    overflow(ref.state_dict())
    ids = torch.tensor([[1]])
    expected = ref(ids, use_cache=False).logits
    with SplitModel(**paths) as client:
        client.reserve(1)
        torch.testing.assert_close(client.forward(ids), expected, rtol=0, atol=1e-4)
        client.free()

    # Only the FP16 projection overflows. CPU SDPA can turn a poisoned
    # single-key row into finite output; a finite wire cut is not sufficient.
    with SplitModel(**paths, dtype='fp16') as client:
        client.reserve(1)
        with pytest.raises(AttemptFailed) as error:
            client.forward(ids)
        assert error.value.code == w.ERR_ATTEMPT
        assert client.pos == 0 and client.session is None
        assert client.last_receipt == bytes([0, 2, 0])  # B alone acknowledged Free.
        assert all(not Path(f'/proc/{pid}').exists() for pid in client.pids)


@pytest.mark.parametrize('projection', 'qkv')
@torch.inference_mode()
def test_overflow_after_prefix_never_appends_and_releases(tmp_path, monkeypatch, projection):
    make_stage(tmp_path)
    worker = load_worker(tmp_path, Execution(dtype='fp16'))
    stage = worker.stage
    weight, _ = stage.layers[0].projections['qkv'.index(projection)]
    weight.fill_(16384.)
    meta = reserve(worker)
    x = torch.zeros(1, 1, stage.width)
    first = worker.dispatch(1, w.FORWARD, request(meta, x))
    assert first.kind == w.RESPONSE and stage.active_kv_bytes > 0

    def unexpected_append(*args):
        pytest.fail('nonfinite projection reached the cache')

    monkeypatch.setattr(stage.states[0], 'append', unexpected_append)
    step = request(replace(meta, seq_pos=1), torch.ones_like(x), anchor=first.anchor)
    result = worker.dispatch(1, w.FORWARD, step)
    assert result.kind == w.ERROR and result.value == w.ERR_ATTEMPT and result.hidden is None
    assert not stage.states and worker.session is None
    assert stage.active_kv_bytes == stage.reserved_kv_bytes == stage.pos == 0


@pytest.mark.parametrize('dtype', ['fp32', 'bf16'])
@pytest.mark.parametrize('fault', ['rms', 'scores'])
@torch.inference_mode()
def test_finite_operands_cannot_hide_fp32_overflow(tmp_path, dtype, fault):
    make_stage(tmp_path)
    worker = load_worker(tmp_path, Execution(dtype=dtype))
    stage = worker.stage
    meta = reserve(worker)
    x = torch.zeros(1, 1, stage.width)
    first = worker.dispatch(1, w.FORWARD, request(meta, x))
    assert first.kind == w.RESPONSE
    if fault == 'scores':
        # Q and K are finite but the second dot product becomes -inf.
        # With a zero prefix key, fused SDPA can return a finite vector.
        q, k, _ = stage.layers[0].projections
        q[0].fill_(1e25)
        k[0].fill_(-1e25)
        x.fill_(1.)
    else:
        # An infinite mean square gives a finite zero inverse RMS.
        x.fill_(1e25)
    step = request(replace(meta, seq_pos=1), x, anchor=first.anchor)
    result = worker.dispatch(1, w.FORWARD, step)
    assert result.kind == w.ERROR and result.value == w.ERR_ATTEMPT and result.hidden is None
    assert worker.session is None and not stage.states
    assert stage.active_kv_bytes == stage.reserved_kv_bytes == 0


def test_grouped_attention_rejects_negative_score_overflow_before_softmax():
    # Softmax([-inf, 0]) is finite. The -inf here is not a causal mask.
    q = torch.full((1, 1, 1, 2), 512., dtype=torch.float16)
    k = torch.tensor([[[[-512., -512.]], [[0., 0.]]]], dtype=q.dtype)
    with pytest.raises(ValueError):
        grouped_attention(q, k, torch.ones_like(k), None)
