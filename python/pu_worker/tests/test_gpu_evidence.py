"""Exercise the actual stage, duplex worker endpoint and offline verifier."""

from dataclasses import replace
import json
import socket
import struct
import subprocess
import sys
import sysconfig

from blake3 import blake3
import pytest
import torch

from python.pu_worker import wire as w
from python.pu_worker.execution import Execution
from python.pu_worker.tests.precision import MeasuredSplit, evidence, run_verifier
from python.pu_worker.tests.test_redteam_issue_26 import (
    PROMPT, ROOT, bins, load_worker, make_stage, moe_router, precision_bin, request,
    reserve, tiny_store,
)


@torch.inference_mode()
def test_split_evidence_rejects_nonfinite_tensor_data(tiny_store, precision_bin):
    _, paths = tiny_store
    with MeasuredSplit(**paths, dtype='fp16') as split:
        split.reserve(PROMPT.size(1))
        logits = split.forward(PROMPT)
        hidden = split.boundary
        split.free()
    good = evidence(0, hidden, logits)
    pair = ('cpu-fp16', 'cpu-fp32')
    control = run_verifier(precision_bin, 'fit', pair, [good + good])
    assert control.returncode == 0, control.stderr
    # Evidence has three descriptors, not the two in the worker IPC. Locate
    # the arrays from the tail and verify the original payload before mutation.
    positions = torch.arange(PROMPT.size(1), dtype=torch.int32)
    scores_start = len(good) - logits.nbytes
    hidden_start = scores_start - positions.nbytes - hidden.nbytes
    assert good[hidden_start:] == (hidden.numpy().tobytes() + positions.numpy().tobytes()
                                   + logits.numpy().tobytes())
    for offset in (hidden_start, scores_start):
        for poison in (float('nan'), float('inf'), -float('inf')):
            bad = bytearray(good)
            struct.pack_into('<f', bad, offset, poison)
            result = run_verifier(precision_bin, 'fit', pair, [bytes(bad) + good])
            assert result.returncode != 0
            assert result.stderr.strip() == b'Error: NonFinite'


class RouterTrace(torch.overrides.TorchFunctionMode):
    """Observe the staged top-k without replacing or rerunning it."""

    def __init__(self):
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is torch.Tensor.topk:
            self.calls.append((args[0], result.indices))
        return result


@pytest.mark.parametrize('dtype', ['fp32', 'bf16', 'fp16'])
@torch.inference_mode()
def test_staged_router_ids_and_wrong_expert_rejection(tmp_path, tiny_store, precision_bin, dtype):
    ref, _ = tiny_store
    width = ref.config.hidden_size
    router = torch.nn.functional.pad(moe_router(), (0, width - moe_router().size(1)))
    plan = make_stage(tmp_path, dtype_name=dtype, experts=len(router), top_k=1, width=width,
                      router=router, expert_masks=[False, True, False])
    worker = load_worker(tmp_path, Execution(dtype=dtype))
    layer, = worker.stage.layers
    # Remove attention's residual contribution. The post-attention norm now
    # sees exactly x. Only expert 1 can change the residual in this fixture.
    layer.out.zero_()
    x = torch.ones(1, 2, width)
    x[0, 0, 1] = 0
    x[0, 1, 1] = 2
    normalized = x / (x.square().mean(-1, keepdim=True) + plan['config']['rms_norm_eps']).sqrt()
    expected_scores = (normalized.unsqueeze(2) * router).sum(-1)
    expected = expected_scores.argmax(-1, keepdim=True).int()
    assert expected.tolist() == [[[1], [2]]]
    assert router[0, 0] < router[1, 0]
    for half in (torch.bfloat16, torch.float16):
        assert router[0, 0].to(half) == router[1, 0].to(half)

    meta = reserve(worker)
    with RouterTrace() as trace:
        reply = worker.dispatch(1, w.FORWARD, request(meta, x))
    assert reply.kind == w.RESPONSE and torch.isfinite(reply.hidden).all()
    (scores, picks), = trace.calls
    assert scores.dtype == torch.float32
    torch.testing.assert_close(scores, expected_scores[0], atol=1e-6, rtol=0)
    ids = picks[None].int()
    assert torch.equal(ids, expected)
    assert not torch.equal(reply.hidden[:, 0], x[:, 0])
    assert torch.equal(reply.hidden[:, 1], x[:, 1])

    # Keep every floating-point byte and greedy token fixed. Only one expert
    # ID changes; the real verifier must reject it even under a fitted pin.
    logits = ref.lm_head(ref.model.norm(reply.hidden))
    pair = (worker.arith_class_id, 'cpu-fp32')
    actual = evidence(0, reply.hidden, logits, expert_ids=ids)
    reference = evidence(0, reply.hidden, logits, expert_ids=expected)
    samples = [actual + reference]
    fit = run_verifier(precision_bin, 'fit', pair, samples)
    assert fit.returncode == 0, fit.stderr
    pin = json.loads(fit.stdout)
    assert run_verifier(precision_bin, 'verify', pair, samples, pin).returncode == 0
    wrong = ids.clone()
    wrong[0, 0, 0] = 0
    corrupted = evidence(0, reply.hidden, logits, expert_ids=wrong)
    result = run_verifier(precision_bin, 'verify', pair, [corrupted + reference], pin)
    assert result.returncode != 0 and b'ExpertRoutingMismatch' in result.stderr


@pytest.mark.parametrize('fault', ['oversize', 'undersize', 'wrong_version', 'stale', 'bad_crc'])
def test_worker_rejects_header_without_payload_or_partial_duplex_reply(tmp_path, fault):
    plan = make_stage(tmp_path)
    cmd = [sys.executable, '-IBS', ROOT / 'python/pu_worker/worker.py',
           sysconfig.get_path('purelib'), tmp_path, '--device', 'cpu', '--dtype', 'bf16']
    parent, child = socket.socketpair()
    with parent, child, subprocess.Popen(cmd, stdin=child, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE) as process:
        child.close()
        parent.settimeout(30)
        try:
            with parent.makefile('rb') as replies:
                # Prove the channel works in both directions before the fault.
                digest = blake3((tmp_path / 'stage.json').read_bytes()).digest(16)
                parent.sendall(w.OP.pack(1, w.LOAD) + w.encode(w.Frame(w.HELLO, value=digest)))
                ack = blake3(digest + b'cpu-bf16').digest(16)
                assert w.receive(replies) == w.Frame(w.HELLO, value=ack)
                m = w.Meta(b'R' * 16, 1, 0, plan['stage_id'], 1, w.now_ms() + 10000)
                reservation = w.Frame(w.KV, m, 4)
                parent.sendall(w.OP.pack(1, w.RESERVE) + w.encode(reservation))
                assert w.receive(replies) == reservation

                m = replace(m, seq_pos=0, generation=int(fault == 'stale'))
                frame = request(m, torch.ones(1, 1, plan['boundary_width']))
                header = bytearray(w.encode(frame)[:w.HEADER.size + w.CUT_PREFIX])
                if fault in ('oversize', 'undersize'):
                    size = 0xffffffff if fault == 'oversize' else 0
                    header = w.HEADER.pack(b'PU01', 1, w.REQUEST, size)
                elif fault == 'bad_crc':
                    header[-1] ^= 1
                version = 2 if fault == 'wrong_version' else 1
                parent.sendall(w.OP.pack(version, w.FORWARD) + header)
                # Leave the write half open. Waiting for tensor bytes would
                # time out, and even a single reply byte would fail here.
                assert replies.read(1) == b''
            stdout, stderr = process.communicate(timeout=10)
            assert process.returncode == 1 and stderr == b'ERR_WORKER\n' and not stdout
        finally:
            if process.poll() is None:
                process.kill()
