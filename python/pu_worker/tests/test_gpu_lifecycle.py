"""Measure release in the two live Rust-supervised workers, including abort."""

import os
from pathlib import Path
import shutil
import signal

import pytest
import torch

from python.pu_worker import AttemptFailed, SplitModel, client, wire as w
from python.pu_worker.tests.test_gpu_and_dtype import CUDA, visible_uuid
from python.pu_worker.tests.test_split import PROMPT, ROOT, binaries, store


@pytest.fixture
def measured_package(tmp_path, monkeypatch):
    # Only the trusted local entry point changes. The real supervisor still
    # controls both processes, IPC, device policy, probe and verified shards.
    source = ROOT / 'python/pu_worker'
    package = tmp_path / 'pu_worker'
    package.mkdir()
    (package / '__init__.py').touch()
    for name in ('execution.py', 'model.py', 'wire.py', 'worker.py'):
        shutil.copyfile(source / name, package / name)
    for name in ('execution.py', 'wire.py', 'probe.py'):
        shutil.copyfile(source / name, tmp_path / name)
    shutil.copyfile(source / 'tests/allocator_worker.py', tmp_path / 'worker.py')
    monkeypatch.setattr(client, '__file__', str(tmp_path / 'client.py'))


def check_release(store, **policy):
    with SplitModel(**store[1], **policy) as split:
        assert len(set(split.pids)) == 2
        for _ in range(2):  # warm, then measure both workers
            split.reserve(16)
            assert torch.isfinite(split.forward(PROMPT)).all()
            split.free()
            assert split.last_receipt == bytes([0, 3, 2])
        split.reserve(16)
        split.forward(PROMPT)
        os.kill(split.pids[0], signal.SIGKILL)
        with pytest.raises(AttemptFailed) as failure:
            split.forward(PROMPT[:, :1])
        assert failure.value.code == w.ERR_ATTEMPT
        # The survivor can ACK the supervisor's Cancel only after the same
        # allocator checks as on Free. Both groups must then be reclaimed.
        assert split.last_receipt == bytes([0, 2, 0])
        assert split.process.returncode == 0
        assert all(not Path(f'/proc/{pid}').exists() for pid in split.pids)


def test_sandboxed_free_and_abort_receipts(store, measured_package):
    check_release(store, device='cpu', dtype='bf16')


@CUDA
@pytest.mark.parametrize('dtype', ['bf16', 'fp16'])
def test_sandboxed_cuda_allocator_on_free_and_abort(store, measured_package, dtype):
    cards = []
    for path in Path('/proc/driver/nvidia/gpus').glob('*/information'):
        fields = dict(line.split(':', 1) for line in path.read_text().splitlines() if ':' in line)
        if fields['GPU UUID'].strip().lower() == visible_uuid().lower():
            cards.append(int(fields['Device Minor']))
    minor, = cards
    check_release(store, device=f'cuda:{minor}', dtype=dtype, vram_limit_bytes=512 << 20)
