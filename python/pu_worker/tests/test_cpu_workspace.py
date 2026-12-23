"""CPU descriptor admission must budget the full forward, not just the cache."""

from dataclasses import replace
from io import BytesIO
import json
import resource

import pytest
import torch

from python.pu_worker import wire as w
from python.pu_worker.execution import Execution
from python.pu_worker.tests.test_gpu_and_dtype import load_worker, reserve, stage_dir
from python.pu_worker.tests.test_redteam_issue_26 import make_stage
from python.pu_worker.tests.test_split import binaries, store


def limit_host(monkeypatch, which, cap):
    # A tighter soft limit must win over both the hard limit and the other resource.
    monkeypatch.setattr(resource, 'getrlimit', lambda key: (
        (cap, cap * 2) if key == which else (resource.RLIM_INFINITY,) * 2))


def assert_rejected_before_payload(worker, encoded, monkeypatch):
    source = BytesIO(encoded)
    monkeypatch.setattr(torch, 'frombuffer', lambda *a, **kw: pytest.fail('materialized cut'))
    with pytest.raises(w.InvalidFrame):
        w.receive(source, admit_cut=worker.admit_cut)
    assert source.tell() == w.HEADER.size + w.CUT_PREFIX
    assert worker.stage.pos == 0 and not worker.stage.states[0].pages


@pytest.mark.parametrize('which', [resource.RLIMIT_AS, resource.RLIMIT_DATA])
@pytest.mark.parametrize('dtype', ['bf16', 'fp16', 'fp32'])
def test_cpu_one_projection_does_not_fit(stage_dir, monkeypatch, dtype, which):
    worker = load_worker(stage_dir, Execution(dtype=dtype))
    request = reserve(worker)
    stage = worker.stage
    encoded = w.encode(request)
    need = stage.forward_bytes(*request.positions.shape)
    limit_host(monkeypatch, which, need)
    assert w.receive(BytesIO(encoded), admit_cut=worker.admit_cut).kind == w.REQUEST
    rows = request.positions.numel()
    gate = stage.layers[0].mlp.gate
    projection = rows * gate.size(0) * gate.element_size()
    # The fixture stores FP32 norms. Their zero-copy tensors pin the entire
    # original mapped shard even when the projections are converted to half.
    mapped = (stage_dir / 'stage.safetensors').stat().st_size
    converted = 0 if dtype == 'fp32' else stage.weight_bytes - stage.freq.nbytes - 2 * stage.width * 4
    model_bytes = stage.resident_bytes + stage.mapping_overhead
    assert model_bytes >= mapped + converted + stage.freq.nbytes
    resident = stage.runtime_bytes + model_bytes + stage.reserved_kv_bytes + len(stage.anchors)
    assert need >= resident + 2 * (request.hidden.nbytes + request.positions.nbytes) + 3 * projection
    for cap in (resident + projection - 1, need - 1):
        limit_host(monkeypatch, which, cap)
        assert_rejected_before_payload(worker, encoded, monkeypatch)


def test_large_bf16_projection_rejected_from_descriptors_alone(tmp_path, monkeypatch):
    # Review case: one gate result would fill the entire sandbox. Build only
    # the verified-shape weights and 183-byte prefix, never the input or result.
    batch, width, inner = 131072, 64, 16384
    plan = make_stage(tmp_path, width=width, heads=4, kv_heads=2, dim=16, inner=inner)
    plan['state_cap'] = 256 << 20
    (tmp_path / 'stage.json').write_text(json.dumps(plan))
    worker = load_worker(tmp_path, Execution(dtype='bf16'))
    meta = w.Meta(bytes(16), 1, 0, 0, batch, w.now_ms() + 10000)
    assert worker.dispatch(1, w.RESERVE, w.Frame(w.KV, meta, 1)).kind == w.KV
    assert worker.stage.reserved_kv_bytes == 16 << 20
    assert batch * inner * worker.stage.dtype.itemsize == 4 << 30
    limit_host(monkeypatch, resource.RLIMIT_AS, 4 << 30)
    size = w.CUT_PREFIX + batch * (width + 1) * 4
    assert size <= w.MAX_PAYLOAD and batch * plan['heads'] <= w.MAX_SCORES
    prefix = (w.HEADER.pack(b'PU01', 1, w.REQUEST, size) + replace(meta, seq_pos=0).encode()
              + bytes(33) + w.descriptor(2, (batch, 1, width)) + w.descriptor(3, (batch, 1)))
    assert_rejected_before_payload(worker, prefix, monkeypatch)


@pytest.mark.parametrize('dtype', ['bf16', 'fp16', 'fp32'])
def test_swiglu_charge_tracks_manifest_width_and_execution_dtype(tmp_path, dtype):
    rows = 4
    charges = []
    for inner in (32, 512):
        make_stage(tmp_path, inner=inner)
        worker = load_worker(tmp_path, Execution(dtype=dtype))
        reserve(worker)
        stage = worker.stage
        model_bytes = stage.resident_bytes + stage.mapping_overhead
        charges.append(stage.forward_bytes(1, rows) - stage.runtime_bytes - model_bytes)
        worker.release()
        del worker, stage
    # Gate, SiLU, up and product scale with the selected execution dtype.
    size = Execution(dtype=dtype).torch_dtype.itemsize
    assert charges[1] - charges[0] == 4 * rows * (512 - 32) * size


def test_routed_workspace_charges_fp32_scores_and_int64_picks(tmp_path, monkeypatch):
    count = 32
    router = torch.randn(count, 8)
    costs = []
    for top_k in (1, count):
        make_stage(tmp_path, experts=count, top_k=top_k, router=router)
        worker = load_worker(tmp_path, Execution(dtype='bf16'))
        request = reserve(worker)
        stage = worker.stage
        costs.append(stage.forward_bytes(*request.positions.shape) - stage.runtime_bytes)
        if top_k == count:
            assert costs[1] - costs[0] >= request.positions.numel() * (count - 1) * (4 + 8)
            limit_host(monkeypatch, resource.RLIMIT_DATA, stage.runtime_bytes + costs[0])
            assert_rejected_before_payload(worker, w.encode(request), monkeypatch)
        worker.release()
        del worker, stage


@torch.inference_mode()
def test_cached_gqa_prefix_needs_more_space_before_payload(stage_dir, monkeypatch):
    worker = load_worker(stage_dir, Execution(dtype='fp16'))
    request = reserve(worker)
    stage = worker.stage
    first = stage.forward_bytes(1, 1)
    reply = worker.dispatch(1, w.FORWARD, request)
    assert reply.kind == w.RESPONSE
    cached = stage.forward_bytes(1, 1)
    # Even a single new query can require full-width, widened GQA K and V.
    assert cached - first >= 2 * 4 * stage.projected * stage.pos
    token = replace(request, meta=replace(request.meta, seq_pos=stage.pos), anchor=reply.anchor,
                    hidden=request.hidden[:, :1], positions=torch.tensor([[stage.pos]], dtype=torch.int32))
    encoded = w.encode(token)
    limit_host(monkeypatch, resource.RLIMIT_AS, cached)
    assert w.receive(BytesIO(encoded), admit_cut=worker.admit_cut).kind == w.REQUEST
    limit_host(monkeypatch, resource.RLIMIT_AS, first)
    source = BytesIO(encoded)
    with pytest.raises(w.InvalidFrame):
        w.receive(source, admit_cut=worker.admit_cut)
    assert source.tell() == w.HEADER.size + w.CUT_PREFIX
    assert stage.pos == 4 and stage.anchor == reply.anchor
