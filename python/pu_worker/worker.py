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
    from execution import Execution
else:
    from . import wire as w
    from .model import DecoderStage
    from .execution import Execution

from blake3 import blake3
import torch


def reject(code):
    return w.Frame(w.ERROR, value=code)


class Worker:
    def __init__(self, root, execution=Execution()):
        self.root = root
        self.execution = execution
        self.arith_class_id = execution.initialize()
        self.stage = None
        self.session = None
        self.retired = {}

    def admit_cut(self, kind, meta, anchor, batch, length, width):
        stage = self.stage
        return (kind == w.REQUEST and stage is not None and meta.stage_id == stage.id
                and self.session == (meta.nonce, meta.attempt_id, meta.generation)
                and meta.deadline_ms > w.now_ms() and meta.seq_pos == stage.pos
                and anchor == stage.anchor and stage.fits_forward(batch, length, width)
                and batch * stage.heads * length * (stage.pos + length) <= w.MAX_SCORES)

    def release(self):
        if self.session is not None:
            nonce, attempt, generation = self.session
            self.retired[nonce] = (generation, attempt)
            self.session = None
        if self.stage is not None:
            self.stage.free()

    def dispatch(self, version, op, req):
        try:
            return self._dispatch(version, op, req)
        except (ValueError, RuntimeError, KeyError, TypeError, OSError, MemoryError):
            # Leave the handler before flushing CUDA: exception tracebacks
            # can retain all the temporaries of a failed kernel.
            pass
        self.release()
        return reject(w.ERR_ATTEMPT)

    def _dispatch(self, version, op, req):
        if version != w.OPSET_VERSION or w.REQUEST_TYPES.get(op) != req.kind:
            return reject(w.ERR_UNSUPPORTED_OP)
        if op == w.LOAD:
            if self.stage is not None:
                return reject(w.ERR_INVALID)
            data = (self.root / 'stage.json').read_bytes()
            if blake3(data).digest(16) != req.value:
                return reject(w.ERR_INVALID)
            self.stage = DecoderStage(self.root, json.loads(data), self.execution)
            if self.arith_class_id == 'cpu-fp32':
                return req
            ack = blake3(req.value + self.arith_class_id.encode('ascii')).digest(16)
            return w.Frame(w.HELLO, value=ack)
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
            self.release()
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
        if (req.hidden.ndim != 3 or req.hidden.dtype != torch.float32
                or req.positions.dtype != torch.int32 or req.positions.shape != req.hidden.shape[:2]
                or req.hidden.device.type != 'cpu' or req.positions.device.type != 'cpu'
                or not w.fits_cut(*req.hidden.shape)):
            return reject(w.ERR_INVALID)
        batch, length, width = req.hidden.shape
        if batch * stage.heads * length * (stage.pos + length) > w.MAX_SCORES:
            return reject(w.ERR_CAP)
        if (batch != stage.batch or width != stage.width or stage.pos + length > stage.capacity
                or not torch.equal(req.positions, torch.arange(stage.pos, stage.pos + length,
                                                               dtype=torch.int32).expand(batch, -1))
                or not torch.isfinite(req.hidden).all()):
            return reject(w.ERR_INVALID)
        with torch.autocast(self.execution.device.split(':')[0], enabled=False):
            out = stage.forward(req.hidden, req.positions)
        if (out.dtype != torch.float32 or out.shape != req.hidden.shape
                or out.device.type != 'cpu' or not torch.isfinite(out).all()):
            self.release()
            return reject(w.ERR_ATTEMPT)
        for _ in range(length):
            record = pack('<III', stage.pos, stage.start, stage.end)
            stage.advance(blake3(stage.anchor + record).digest())
        return w.Frame(w.RESPONSE, m, hidden=out, positions=req.positions, anchor=stage.anchor)


@torch.inference_mode()
def serve(root, execution):
    worker = Worker(root, execution)
    reader = sys.stdin.buffer
    try:
        with open(0, 'wb', closefd=False) as writer:
            while True:
                version, op = w.OP.unpack(w.read_exact(reader, w.OP.size))
                request = w.receive(reader, admit_cut=lambda *cut: (
                    version == w.OPSET_VERSION and op == w.FORWARD and worker.admit_cut(*cut)))
                reply = worker.dispatch(version, op, request)
                writer.write(w.encode(reply))
                writer.flush()
                if reply.kind == w.ERROR:
                    return
                del request, reply
    except EOFError:
        return
    finally:
        worker.release()


def parse_execution(args):
    values = {}
    for i in range(0, len(args), 2):
        flag = args[i]
        if flag not in ('--device', '--dtype', '--vram-limit-bytes') or i + 1 == len(args):
            raise ValueError
        key = flag[2:].replace('-', '_')
        value = args[i + 1]
        if key in values:
            raise ValueError
        if key == 'vram_limit_bytes':
            if not value.isascii() or not value.isdecimal():
                raise ValueError
            value = int(value)
        values[key] = value
    return Execution(**values)


if __name__ == '__main__':
    try:
        serve(Path(sys.argv[2]), parse_execution(sys.argv[3:]))
    except (ValueError, RuntimeError, OSError, IndexError, MemoryError):
        sys.exit('ERR_WORKER')
