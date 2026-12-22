"""One isolated interpreter per span. Use the opset-1 cursor for each layer."""
import copy
import errno
import os
from pathlib import Path
import socket
import sys

sys.path.extend((str(Path(__file__).parent), sys.argv[1]))
root = Path(sys.argv[2])

# Fail startup if an actual network or write syscall escapes the sandbox.
for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
    try:
        socket.socket(socket.AF_INET, kind)
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EACCES):
            raise
    else:
        raise RuntimeError
try:
    os.open(root / 'stage.json', os.O_WRONLY)
except OSError as exc:
    if exc.errno not in (errno.EPERM, errno.EACCES, errno.EROFS):
        raise
else:
    raise RuntimeError

from pu_worker.cpu import profile
from pu_worker import worker, wire, model
import torch


class Routing(torch.overrides.TorchFunctionMode):
    """Observe the actual discrete picks; never rerun a potentially tied router."""
    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is torch.Tensor.topk:
            self.scores, self.ids = result
        return result


class Span(worker.Worker):
    def dispatch(self, version, op, request):
        # Local Opcode::Hello is distinct from the LoadStage commitment echo.
        if op == 1:
            if (version != wire.OPSET_VERSION or request.kind != wire.HELLO
                    or request.value != bytes(16) or self.stage is None):
                return worker.reject(wire.ERR_INVALID)
            return wire.Frame(wire.HELLO, value=profile())
        if op == wire.LOAD:
            reply = super().dispatch(version, op, request)
            if reply.kind == wire.HELLO:
                self.rows = {}
                for i, layer in enumerate(self.stage.layers, self.stage.start):
                    row = copy.copy(self)
                    row.stage = copy.copy(self.stage)
                    row.stage.layers = [layer]
                    row.stage.id = row.stage.start = i
                    row.stage.end = i + 1
                    row.retired = {}
                    self.rows[i] = row
            return reply
        row = self.rows[request.meta.stage_id]
        forward = super(Span, row).dispatch
        if op != wire.FORWARD or not isinstance(row.stage.layers[0].mlp, model.RoutedMLP):
            return forward(version, op, request)
        with Routing() as picks:
            reply = forward(version, op, request)
        if reply.kind == wire.RESPONSE:
            # Local-only trailing columns. Rust restores the int32/FP32 PU01
            # descriptors, checking top_k against the pinned manifest.
            ids = picks.ids.to(torch.int32).view(torch.float32)
            weights = picks.scores.softmax(-1)
            reply.hidden = torch.cat((reply.hidden, ids[None], weights[None]), dim=-1)
        return reply


worker.Worker = Span
worker.serve(root)
