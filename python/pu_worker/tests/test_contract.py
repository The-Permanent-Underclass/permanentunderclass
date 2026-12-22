from dataclasses import replace
from io import BytesIO

import pytest
import torch

from python.pu_worker import Rejected, SplitModel, wire as w
from python.pu_worker.model import RoutedMLP, StateLayout, expand_mx
from python.pu_worker.worker import Worker


@pytest.mark.parametrize('split', ['2', 2.0, True, None, -1, 0, 2**32])
def test_invalid_split_rejected_before_spawn(split, monkeypatch):
    def unexpected_launch(*args, **kwargs):
        pytest.fail('launched supervisor for invalid split')

    monkeypatch.setattr('subprocess.Popen', unexpected_launch)
    with pytest.raises(Rejected) as err:
        SplitModel('manifest.json', 'config.json', split)
    assert err.value.code == w.ERR_INVALID


def cut():
    hidden = torch.randn(2, 5, 3 * 96)
    positions = torch.arange(5, dtype=torch.int32).expand(2, -1)
    meta = w.Meta(b'c' * 16, 7, 1, 0, 0, w.now_ms() + 10000)
    return w.Frame(w.REQUEST, meta, hidden=hidden, positions=positions)


def test_multistream_cut_roundtrip_and_descriptor_rejection_before_tensor_read():
    frame = cut()
    buf = w.encode(frame)
    decoded = w.receive(BytesIO(buf))
    assert decoded.meta == frame.meta
    assert torch.equal(decoded.hidden, frame.hidden)
    assert torch.equal(decoded.positions, frame.positions)
    for offset in (0, 4, 6, 8, 12 + w.META.size, 12 + w.CUT_PREFIX - 1):
        bad = bytearray(buf)
        bad[offset] ^= 1
        source = BytesIO(bad)
        with pytest.raises(w.InvalidFrame):
            w.receive(source)
        assert source.tell() <= 12 + w.CUT_PREFIX
    source = BytesIO(w.HEADER.pack(b'PU01', 1, w.REQUEST, w.MAX_PAYLOAD + 1))
    with pytest.raises(w.InvalidFrame):
        w.receive(source)
    with pytest.raises(EOFError):
        w.receive(BytesIO(buf[:-1]))


def test_response_must_match_inflight_request_before_reading_payload():
    request = cut()
    response = replace(request, kind=w.RESPONSE)
    assert w.receive(BytesIO(w.encode(response)), expected=request).meta == request.meta
    for wrong in (replace(response, meta=replace(request.meta, generation=0)),
                  replace(response, hidden=request.hidden[:, :, :-1]), request):
        stream = BytesIO(w.encode(wrong))
        with pytest.raises(w.InvalidFrame):
            w.receive(stream, expected=request)
        assert stream.tell() == w.HEADER.size + w.CUT_PREFIX
    last = (w.MAX_PAYLOAD - w.CUT_PREFIX) // (4 * (request.hidden.size(-1) + 1))
    assert w.fits_cut(1, last, request.hidden.size(-1))
    assert not w.fits_cut(1, last + 1, request.hidden.size(-1))
    assert not w.fits_cut(1 << 31, 1 << 31, 1 << 31)


def test_worker_closed_dispatch_no_partial_output(tmp_path):
    worker = Worker(tmp_path)
    for version, op in [(2, w.FORWARD), (1, 65535), (1, w.RESERVE), (1, w.LOAD)]:
        reply = worker.dispatch(version, op, cut())
        assert w.encode(reply) == w.HEADER.pack(b'PU01', 1, w.ERROR, 2) + b'\x01\x00'
        assert worker.session is worker.stage is None


def test_fixed_recurrent_compressed_and_hybrid_state_storage():
    for spec in [StateLayout(recurrent_bytes=128), StateLayout((64 + 16,)),
                 StateLayout((2, 3, 12), 192)]:
        state = spec.allocate(2, 7)
        tensors = [t for t in (state.kv, state.recurrent) if t is not None]
        assert sum(t.nbytes for t in tensors) == spec.size(2, 7)
        if state.recurrent is not None:
            assert not state.recurrent.any()
            assert state.recurrent.nbytes == spec.allocate(2, 1).recurrent.nbytes
    k, v = torch.randn(2, 2, 2, 3, 12).unbind(0)
    state.append(0, k, v)
    keys, values = state.append(1, v, k)
    assert keys.size(1) == 3
    assert torch.equal(keys[:, 1:], v) and torch.equal(values[:, 1:], k)


def test_manifest_layout_preserves_compressed_and_fixed_components():
    plan = {'kv_shape': [96 + 24], 'recurrent_bytes': 512}
    layout = StateLayout.from_plan(plan)
    state = layout.allocate(3, 5)
    assert state.kv.shape == (3, 5, 120)
    assert state.recurrent.shape == (3, 512)
    assert layout.size(3, 5) == state.kv.nbytes + state.recurrent.nbytes
    for shape, fixed in [([], 0), ([0, 3], 32), ([4], -1)]:
        with pytest.raises(ValueError):
            StateLayout.from_plan(dict(kv_shape=shape, recurrent_bytes=fixed))


def test_mx_scales_are_per_row_per_block_with_odd_width():
    scales = torch.tensor([[127, 128], [126, 127]], dtype=torch.uint8)
    packed = torch.full((2, 17), 0xFA, dtype=torch.uint8)
    expanded = expand_mx(packed, scales, 33)
    torch.testing.assert_close(expanded[:, [0, 1, 32]],
                               torch.tensor([[-1., -6., -2.], [-.5, -3., -1.]]))
    fp8 = torch.ones(2, 33).to(torch.float8_e4m3fn)
    torch.testing.assert_close(expand_mx(fp8, scales, 33)[:, [0, 32]],
                               torch.tensor([[1., 2.], [.5, 1.]]))
    with pytest.raises(ValueError):
        expand_mx(fp8, scales[:, :1], 33)
    with pytest.raises(ValueError):
        expand_mx(fp8, scales.to(torch.int8), 33)
    scales[0, 1] = 255
    with pytest.raises(ValueError):
        expand_mx(fp8, scales, 33)


def test_exact_top_32_routing_matches_explicit_expert_sum():
    def take(_, *shape):
        return torch.randn(*shape) / 4

    torch.manual_seed(45)
    mlp = RoutedMLP(take, 12, 24, 35, 32)
    x = torch.randn(2, 3, 12)
    actual = mlp(x)
    scores = x @ mlp.router.T
    threshold = scores.sort(descending=True).values[..., 31:32]
    weights = scores.masked_fill(scores < threshold, -torch.inf).softmax(-1)
    expected = sum(weights[..., i:i+1] * expert(x) for i, expert in enumerate(mlp.experts))
    torch.testing.assert_close(actual, expected)
    for count, top_k in [(35, 33), (35, 0), (3, 4)]:
        with pytest.raises(ValueError):
            RoutedMLP(take, 12, 24, count, top_k)
