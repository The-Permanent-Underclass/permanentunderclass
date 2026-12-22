"""Sandbox entry point. fd 0 is the only duplex channel; no socket APIs."""

import json
import os
from pathlib import Path
import sys
from struct import pack

if __name__ == '__main__':
    # The launcher uses -IBS. Never put cwd, scratch or weights on sys.path.
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    sys.path.extend((str(Path(__file__).parent), sys.argv[1]))
    import wire as w
    from model import DecoderStage
else:
    from . import wire as w
    from .model import DecoderStage

from blake3 import blake3
import torch


def reject(code):
    return w.Frame(w.ERROR, value=code)


class Worker:
    def __init__(self, root):
        self.root = root
        self.stage = None
        self.session = None
        self.retired = {}

    def dispatch(self, version, op, req):
        if version != w.OPSET_VERSION or w.REQUEST_TYPES.get(op) != req.kind:
            return reject(w.ERR_UNSUPPORTED_OP)
        if op == w.LOAD:
            if self.stage is not None:
                return reject(w.ERR_INVALID)
            data = (self.root / 'stage.json').read_bytes()
            if blake3(data).digest(16) != req.value:
                return reject(w.ERR_INVALID)
            self.stage = DecoderStage(self.root, json.loads(data))
            return req
        m = req.meta
        stage = self.stage
        if stage is None or m.stage_id != stage.id or m.deadline_ms <= w.now_ms():
            return reject(w.ERR_STALE)
        identity = (m.nonce, m.attempt_id, m.generation)
        if op == w.RESERVE:
            # Reserve has no current position: seq_pos carries batch_size.
            previous = self.retired.get(m.nonce)
            if self.session is not None or (previous is not None and
                                            (m.generation, m.attempt_id) <= previous):
                return reject(w.ERR_STALE)
            if previous is None and len(self.retired) >= w.MAX_NONCES:
                return reject(w.ERR_CAP)
            if not stage.reserve(m.seq_pos, req.value):
                return reject(w.ERR_CAP)
            self.session = identity
            return req
        if self.session != identity or m.seq_pos != stage.pos:
            return reject(w.ERR_STALE)
        if op == w.FREE:
            stage.free()
            self.retired[m.nonce] = (m.generation, m.attempt_id)
            self.session = None
            return req
        if op == w.REWIND:
            if req.value > stage.pos:
                return reject(w.ERR_INVALID)
            if m.generation == w.MAX_GENERATION:
                return reject(w.ERR_CAP)
            stage.pos = req.value
            self.session = (m.nonce, m.attempt_id, m.generation + 1)
            return req
        if req.anchor != stage.anchor:
            return reject(w.ERR_STALE)
        batch, length, width = req.hidden.shape
        if batch * stage.heads * length * (stage.pos + length) > w.MAX_SCORES:
            return reject(w.ERR_CAP)
        if (batch != stage.batch or width != stage.width or stage.pos + length > stage.capacity
                or not torch.equal(req.positions, torch.arange(stage.pos, stage.pos + length,
                                                               dtype=torch.int32).expand(batch, -1))
                or not torch.isfinite(req.hidden).all()):
            return reject(w.ERR_INVALID)
        out = stage.forward(req.hidden, req.positions)
        for _ in range(length):
            record = pack('<III', stage.pos, stage.start, stage.end)
            stage.advance(blake3(stage.anchor + record).digest())
        return w.Frame(w.RESPONSE, m, hidden=out, positions=req.positions, anchor=stage.anchor)


@torch.inference_mode()
def serve(root):
    worker = Worker(root)
    reader = sys.stdin.buffer
    with open(0, 'wb', closefd=False) as writer:
        while True:
            try:
                version, op = w.OP.unpack(w.read_exact(reader, w.OP.size))
                request = w.receive(reader)
                reply = worker.dispatch(version, op, request)
                writer.write(w.encode(reply))
                writer.flush()
                del request, reply
            except EOFError:
                return
            except (ValueError, RuntimeError, KeyError, TypeError, OSError):
                writer.write(w.encode(reject(w.ERR_INVALID)))
                writer.flush()
                return


if __name__ == '__main__':
    serve(Path(sys.argv[2]))
