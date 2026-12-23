"""Exact replay includes the sign bit of zero and the pre-logit boundary."""

import pytest
import torch

from python.pu_worker.tests.precision import MeasuredSplit
from python.pu_worker.tests.test_split import PROMPT, binaries, store


@pytest.mark.parametrize('dtype', ['fp32', 'bf16', 'fp16'])
@torch.inference_mode()
def test_byte_exact_prefill_and_cached_replay(store, dtype):
    with MeasuredSplit(**store[1], dtype=dtype) as split:
        split.reserve(PROMPT.size(1) + 8)

        def step(ids):
            logits = split.forward(ids)
            return (split.boundary.numpy().tobytes(), logits.numpy().tobytes(),
                    split.anchors[split.pos]), logits[:, -1].argmax(-1, keepdim=True)

        history = []
        ids = PROMPT
        for _ in range(9):
            snapshot, next_ids = step(ids)
            history.append((ids, snapshot))
            ids = next_ids

        # First keep the cached prefix; then discard every page and rebuild.
        for position, calls in [(PROMPT.size(1), history[1:]), (0, history)]:
            split.rewind(position)
            for ids, expected in calls:
                actual, _ = step(ids)
                assert actual == expected
        split.free()
        assert split.last_receipt == bytes([0, 3, 2])
