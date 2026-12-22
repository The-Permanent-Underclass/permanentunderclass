"""A single worker can serve multiple layer cursors out of one loaded span."""

from copy import copy
from dataclasses import replace
from io import BytesIO
import json
import resource
import shutil

import pytest
import torch

from python.pu_worker import model, wire as w
from python.pu_worker.execution import Execution
from python.pu_worker.tests.test_cpu_workspace import limit_host
from python.pu_worker.tests.test_gpu_and_dtype import load_worker, reserve, stage_dir
from python.pu_worker.tests.test_split import binaries, store


@pytest.fixture
def rows(stage_dir, store):
    # Use two distinct layers of the shared HF fixture. Like the span adapter,
    # fork the loaded stage before reserving either per-layer session.
    _, args = store
    manifest = json.loads(args['manifest'].read_bytes())
    shard, = (s for s in manifest['shards']
              if s['layer_range'] == {'start': 0, 'end': args['split']})
    shutil.copyfile(args['manifest'].parent / shard['relative_path'], stage_dir / 'stage.safetensors')
    path = stage_dir / 'stage.json'
    plan = json.loads(path.read_bytes())
    stats = manifest['per_layer_stats'][:args['split']]
    plan.update(layer_end=args['split'], storage_bytes=sum(s['total_bytes'] for s in stats),
                active_vram_bytes=sum(s['active_vram_bytes'] for s in stats))
    path.write_text(json.dumps(plan))
    worker = load_worker(stage_dir, Execution())
    views = []
    for i, layer in enumerate(worker.stage.layers):
        row = copy(worker)
        row.retired = {}
        row.stage = copy(worker.stage)
        row.stage.layers = [layer]
        row.stage.id = row.stage.start = i
        row.stage.end = i + 1
        views.append(row)
    return views


def reserve_second(second, req, tokens=16):
    meta = replace(req.meta, stage_id=second.stage.id, seq_pos=1)
    return second.dispatch(1, w.RESERVE, w.Frame(w.KV, meta, tokens))


@torch.inference_mode()
def test_sibling_reservation_rejects_cut_before_payload_until_free(rows, monkeypatch):
    first, second = rows
    req = reserve(first)
    encoded = w.encode(req)
    alone = first.stage.forward_bytes(1, 4)
    assert reserve_second(second, req).kind == w.KV
    extra = second.stage.reserved_kv_bytes + len(second.stage.anchors)
    limit_host(monkeypatch, resource.RLIMIT_AS, alone + extra - 1)
    source = BytesIO(encoded)
    with pytest.raises(w.InvalidFrame):
        w.receive(source, admit_cut=first.admit_cut)
    assert source.tell() == w.HEADER.size + w.CUT_PREFIX
    assert first.stage.pos == 0 and not first.stage.states[0].pages
    assert first.stage.forward_bytes(1, 4) == alone + extra
    cancel = w.Frame(w.CANCEL, replace(req.meta, stage_id=second.stage.id))
    assert second.dispatch(1, w.FREE, cancel).kind == w.CANCEL
    second.release()  # EOF after Free cannot refund twice.
    assert first.stage.forward_bytes(1, 4) == alone
    admitted = w.receive(BytesIO(encoded), admit_cut=first.admit_cut)
    assert first.dispatch(1, w.FORWARD, admitted).kind == w.RESPONSE


@torch.inference_mode()
def test_serial_layer_cuts_match_whole_span_without_charging_weights_twice(rows, stage_dir):
    first, second = rows
    whole = load_worker(stage_dir, Execution())
    req = reserve(first)
    assert reserve_second(second, req).kind == w.KV
    reserve(whole)
    # Independent anchors cost one extra chain; the same loaded weights and
    # one single-flight workspace serve both layers.
    def cost(worker):
        stage = worker.stage
        return stage.forward_bytes(1, 4) - stage.runtime_bytes

    assert cost(first) == cost(second) == cost(whole) + len(second.stage.anchors)
    for pos in (0, 4):
        def forward(worker, hidden):
            stage = worker.stage
            meta = replace(req.meta, stage_id=stage.id, seq_pos=pos)
            cut = replace(req, meta=meta, anchor=stage.anchor, hidden=hidden, positions=req.positions + pos)
            frame = w.receive(BytesIO(w.encode(cut)), admit_cut=worker.admit_cut)
            reply = worker.dispatch(1, w.FORWARD, frame)
            assert reply.kind == w.RESPONSE
            return reply.hidden

        expected = forward(whole, req.hidden)
        actual = forward(second, forward(first, req.hidden))
        assert torch.equal(actual, expected)
        assert first.stage.anchor != second.stage.anchor


def test_state_cap_accounts_for_each_anchor_chain_and_rewind(rows):
    first, second = rows
    req = reserve(first)
    stage = first.stage
    one = stage.reserved_kv_bytes + len(stage.anchors)
    second.stage.max_bytes = 2 * one - 1
    with pytest.raises(ValueError, match='ERR_ACTIVE_SESSION'):
        copy(stage)
    # Rewind drops physical pages, not the reservation for future appends.
    assert first.dispatch(1, w.FORWARD, req).kind == w.RESPONSE
    rewind = w.Frame(w.KV, replace(req.meta, seq_pos=4), 0)
    assert first.dispatch(1, w.REWIND, rewind).kind == w.KV
    assert stage.active_kv_bytes == 0 and not stage.states[0].pages
    denied = reserve_second(second, req)
    assert denied.kind == w.ERROR and denied.value == w.ERR_CAP
    assert second.session is None and not second.stage.states and not second.stage.anchors
    second.stage.max_bytes += 1
    assert reserve_second(second, req).kind == w.KV
    before = second.stage.forward_bytes(1, 4)
    first.release()
    first.release()
    assert second.stage.forward_bytes(1, 4) == before - one


def test_cuda_estimate_sums_separate_page_rounding_not_host_anchors(rows, monkeypatch):
    # Exercise the arithmetic on CPU. No CUDA allocations or driver calls.
    first, second = rows
    req = reserve(first)
    for row in rows:
        monkeypatch.setattr(row.stage, 'cuda', True)
    one = first.stage.reserved_kv_bytes
    alone = first.stage.forward_bytes(1, 4)
    second.stage.max_vram_bytes = second.stage.resident_bytes + 2 * one - 1
    denied = reserve_second(second, req)
    assert denied.kind == w.ERROR and denied.value == w.ERR_CAP
    second.stage.max_vram_bytes += 1
    assert reserve_second(second, req).kind == w.KV
    peak = alone + one + 512
    assert first.stage.forward_bytes(1, 4) == peak
    first.stage.max_vram_bytes = peak - 1
    source = BytesIO(w.encode(req))
    with pytest.raises(w.InvalidFrame):
        w.receive(source, admit_cut=first.admit_cut)
    assert source.tell() == w.HEADER.size + w.CUT_PREFIX
    first.stage.max_vram_bytes = peak
    assert w.receive(BytesIO(w.encode(req)), admit_cut=first.admit_cut).kind == w.REQUEST


def test_failed_anchor_allocation_cannot_refund_sibling(rows, monkeypatch):
    first, second = rows
    req = reserve(first)
    alone = first.stage.forward_bytes(1, 4)

    def allocate(size=0):
        if size:
            raise MemoryError
        return bytearray()

    with monkeypatch.context() as patch:
        patch.setattr(model, 'bytearray', allocate, raising=False)
        denied = reserve_second(second, req)
        assert denied.kind == w.ERROR and denied.value == w.ERR_ATTEMPT
    assert first.stage.forward_bytes(1, 4) == alone
    assert reserve_second(second, req).kind == w.KV
    second.stage.layers[0].mlp.down.fill_(float('nan'))
    failed = second.dispatch(1, w.FORWARD, replace(req, meta=replace(req.meta, stage_id=1)))
    assert failed.kind == w.ERROR and failed.value == w.ERR_ATTEMPT
    assert first.stage.forward_bytes(1, 4) == alone
    assert first.dispatch(1, w.FORWARD, req).kind == w.RESPONSE
