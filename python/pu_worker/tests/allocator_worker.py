"""Test-only sandbox entry point. Check allocator state before each Free ACK."""

import os
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
sys.path.extend((str(Path(__file__).parent), sys.argv[1]))

from pu_worker import worker, wire as w
import torch


class MeasuredWorker(worker.Worker):
    baseline = None

    def dispatch(self, version, op, req):
        if op == w.FREE:
            assert self.stage.active_kv_bytes > 0 and self.stage.states
            if self.stage.cuda:
                live = torch.cuda.memory_allocated()
                assert live <= torch.cuda.max_memory_allocated() <= self.execution.vram_limit_bytes
        reply = super().dispatch(version, op, req)
        if op == w.FREE:
            assert reply.kind == w.CANCEL and self.session is None
            assert not self.stage.states
            assert self.stage.active_kv_bytes == self.stage.reserved_kv_bytes == 0
            if self.stage.cuda:
                after = torch.cuda.memory_allocated()
                assert after < live
                # The first forward initializes persistent library workspaces.
                if self.baseline is None:
                    self.baseline = after
                    try:
                        torch.empty(self.execution.vram_limit_bytes + 1, device=self.stage.device,
                                    dtype=torch.uint8)
                    except torch.cuda.OutOfMemoryError:
                        pass
                    else:
                        raise AssertionError('allocator exceeded the per-worker ceiling')
                assert after == self.baseline
        return reply


worker.Worker = MeasuredWorker
worker.serve(Path(sys.argv[2]), worker.parse_execution(sys.argv[3:], sandboxed=True))
