"""Local HF calibration corpus and offline pu-verify bridge. No network or donor pins."""

import json
import subprocess

import torch

from python.pu_worker import SplitModel, wire as w


class MeasuredSplit(SplitModel):
    """Capture the real FP32 boundary before local RMSNorm and lm_head."""

    def _rpc(self, op, frame):
        reply = super()._rpc(op, frame)
        if op == w.FORWARD:
            self.boundary = reply.hidden
            self.returned_anchor = reply.anchor
        return reply

    def snapshot(self, logits):
        # Copy now: a rewind overwrites cursor history. Compare bytes rather
        # than float values so a change in the sign of zero is visible too.
        assert self.boundary.dtype == logits.dtype == torch.float32
        return self.boundary.numpy().tobytes(), logits.numpy().tobytes(), self.returned_anchor


def evidence(position, hidden, logits, *, expert_ids=None):
    # Add local logits and optional discrete picks for offline verification only.
    # The stage IPC itself still rejects all optional tensors.
    assert hidden.shape[:2] == logits.shape[:2] and hidden.size(0) == 1
    assert hidden.dtype == logits.dtype == torch.float32
    assert torch.isfinite(hidden).all() and torch.isfinite(logits).all()
    meta = w.Meta(b'pu-precision-v01', 1, 0, 1, position, 2**64 - 1)
    positions = torch.arange(position, position + hidden.size(1), dtype=torch.int32)[None]
    tensors = [(2, hidden), (3, positions)]
    flags = 0x08  # dense logits
    if expert_ids is not None:
        assert expert_ids.dtype == torch.int32 and expert_ids.ndim == 3
        assert expert_ids.shape[:2] == hidden.shape[:2] and 1 <= expert_ids.size(2) <= 32
        flags |= 0x01
        tensors.append((3, expert_ids))
    tensors.append((2, logits))
    body = (meta.encode() + bytes([flags]) + bytes(32)
            + b''.join(w.descriptor(tag, t.shape) for tag, t in tensors)
            + b''.join(t.numpy().tobytes() for _, t in tensors))
    return w.HEADER.pack(b'PU01', 1, w.RESPONSE, len(body)) + body


def measure(client, ref, prefix, ids):
    captured = []
    hook = ref.model.norm.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0]))
    try:
        expected = ref(prefix.to(ref.device), use_cache=False).logits[:, -ids.size(1):].cpu()
    finally:
        hook.remove()
    position = client.pos
    actual = client.forward(ids)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))
    pair = (evidence(position, client.boundary, actual)
            + evidence(position, captured[0][:, -ids.size(1):].cpu(), expected))
    return actual, pair


def run_verifier(binary, mode, pair, samples, pin=None):
    args = [binary, mode, *pair, str(len(samples))]
    if pin is not None:
        args.append(json.dumps(pin))
    return subprocess.run(args, input=b''.join(samples), capture_output=True, timeout=15)


@torch.inference_mode()
def calibrate(binary, client, ref):
    """Four independent six-token prefills and eight teacher-forced steps each."""
    generator = torch.Generator().manual_seed(2601)
    samples = []
    for sequence in torch.randint(0, ref.config.vocab_size, (4, 14), generator=generator):
        client.reserve(len(sequence))
        for end in range(6, len(sequence) + 1):
            prefix = sequence[None, :end]
            _, sample = measure(client, ref, prefix, prefix[:, client.pos:])
            samples.append(sample)
        client.free()
    pair = (client.arith_class_id, reference_class(ref))
    result = run_verifier(binary, 'fit', pair, samples)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def reference_class(ref):
    assert ref.dtype == torch.float32
    if ref.device.type == 'cpu':
        return 'cpu-fp32'
    major, minor = torch.cuda.get_device_capability(ref.device)
    return f'cuda-sm{major}{minor}-fp32'
