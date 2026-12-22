"""Real HF reference, pu-shards store, Rust daemon and two sandboxed workers."""

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast,
                          Qwen2Config, Qwen2ForCausalLM)

from python.pu_worker import AttemptFailed, Rejected, SplitModel, wire as w

ROOT = Path(__file__).resolve().parents[3]
PROMPT = torch.tensor([[1, 103, 29, 87, 2, 61]])


@pytest.fixture(scope='module')
def store(tmp_path_factory):
    subprocess.run(['cargo', 'build', '-p', 'pu-shards', '-p', 'pu-supervisor'], cwd=ROOT, check=True)
    metadata = subprocess.check_output(['cargo', 'metadata', '--format-version=1', '--no-deps'], cwd=ROOT)
    bins = Path(json.loads(metadata)['target_directory']) / 'debug'
    work = tmp_path_factory.mktemp('hf')
    src, store = work / 'hf', work / 'split'
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
                      max_position_embeddings=128, rms_norm_eps=1e-6, tie_word_embeddings=False)
    ref = LlamaForCausalLM(cfg).eval()
    ref.save_pretrained(src)
    manifest = store / 'manifest.json'
    subprocess.run([bins / 'pu-shards', 'split', '--input', src, '--output', store,
                    '--ranges', '0-2,2-4'], check=True)
    subprocess.run([bins / 'pu-shards', 'verify', '--manifest', manifest], check=True)
    assert len(json.loads(manifest.read_bytes())['shards']) == 5
    return ref, dict(manifest=manifest, config=src / 'config.json', split=2,
                     supervisor=bins / 'pu-supervisor')


@pytest.fixture
def client(store):
    with SplitModel(**store[1]) as client:
        yield client


@torch.inference_mode()
def test_prefill_and_eight_cached_decode_steps(client, store):
    ref, _ = store
    assert len(set((*client.pids, os.getpid(), client.process.pid))) == 4
    for pid in client.pids:
        status = Path(f'/proc/{pid}/status').read_text()
        assert 'Seccomp:\t2' in status and 'NoNewPrivs:\t1' in status
        assert f'PPid:\t{client.process.pid}\n' in status
    client.reserve(14)
    ids, prefix = PROMPT, PROMPT
    for _ in range(9):
        # Recompute the entire prefix independently of the workers' KV policy.
        output = ref(prefix, use_cache=False)
        actual = client.forward(ids)
        torch.testing.assert_close(actual, output.logits[:, -ids.size(1):], rtol=0, atol=1e-4)
        ids = actual[:, -1].argmax(-1, keepdim=True)
        assert torch.equal(ids, output.logits[:, -1].argmax(-1, keepdim=True))
        prefix = torch.cat((prefix, ids), 1)
    assert client.pos == 14
    with pytest.raises(Rejected) as err:
        client.forward(ids)
    assert err.value.code == w.ERR_CAP
    client.free()
    assert (client.active_sessions, client.free_acks) == (0, 3)


def test_batch_rewind_mid_chunk_matches_no_speculation_bit_exact(client):
    prompt = torch.cat((PROMPT, PROMPT.flip(1)))
    next_ids = torch.tensor([[97], [13]])
    client.reserve(16, batch_size=2)
    client.forward(prompt)
    expected = client.forward(next_ids)
    expected_anchor = client.anchors[7]
    client.free()
    client.reserve(16, batch_size=2)
    client.forward(prompt)
    client.forward(torch.tensor([[2, 3, 4], [5, 6, 7]]))
    client.rewind(7)
    client.rewind(6)
    assert torch.equal(client.forward(next_ids), expected)
    assert client.anchors[7] == expected_anchor
    client.rewind(0)
    client.forward(prompt)
    assert torch.equal(client.forward(next_ids), expected)


@torch.inference_mode()
def test_rejections_do_not_mutate_cache(client, store):
    for n, batch in ((0, 1), (129, 1), (16, 0), (128, 2**32-1)):
        with pytest.raises(Rejected) as err:
            client.reserve(n, batch)
        assert err.value.code == w.ERR_CAP and client.active_sessions == 0
    client.reserve(16, attempt_id=42, generation=3)
    client.forward(PROMPT)
    m = client._meta()
    req = w.Frame(w.REQUEST, m, hidden=client.embed[torch.tensor([[2]])],
                  positions=torch.tensor([[6]], dtype=torch.int32), anchor=client.anchors[6])
    for field in [dict(attempt_id=41), dict(generation=2), dict(generation=4),
                  dict(stage_id=1), dict(deadline_ms=w.now_ms()), dict(nonce=bytes(16)),
                  dict(seq_pos=0)]:
        with pytest.raises(Rejected) as err:
            client._rpc(w.FORWARD, replace(req, meta=replace(m, **field)))
        assert err.value.code == w.ERR_STALE
    for op, frame, code in [(65535, req, w.ERR_UNSUPPORTED_OP),
                           (w.FORWARD, replace(req, anchor=bytes(32)), w.ERR_STALE),
                           (w.REWIND, w.Frame(w.KV, m, 7), w.ERR_INVALID),
                           (w.FORWARD, replace(req, hidden=req.hidden[..., :-1]), w.ERR_INVALID),
                           (w.FORWARD, replace(req, positions=req.positions + 1), w.ERR_INVALID)]:
        with pytest.raises(Rejected) as err:
            client._rpc(op, frame)
        assert err.value.code == code and client.active_sessions == 1
    expected = store[0](torch.cat((PROMPT, torch.tensor([[2]])), 1)).logits[:, -1:]
    torch.testing.assert_close(client.forward(torch.tensor([[2]])), expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize('fault', [signal.SIGKILL, signal.SIGSTOP])
def test_worker_b_failure_releases_both_workers(client, fault, capfd):
    client.reserve(32, nonce=b'CANARY-NO-LOGS!!')
    client.forward(PROMPT)
    assert (client.active_sessions, client.reservations) == (1, 2)
    client.timeout_ms = 500
    os.kill(client.pids[1], fault)
    started = time.monotonic()
    with pytest.raises(AttemptFailed) as err:
        client.forward(torch.tensor([[12]]))
    assert time.monotonic() - started < 4
    assert err.value.code == w.ERR_ATTEMPT
    assert client.active_sessions == client.reservations == 0
    assert client.last_receipt == bytes([0, 1, 0])  # A acknowledged dropping its buffers before reap.
    assert client.process.returncode == 0
    for pid in client.pids:
        assert not Path(f'/proc/{pid}').exists()
    assert 'CANARY' not in capfd.readouterr().err


@torch.inference_mode()
def test_qwen_mha_tied_weights_asymmetric_split_and_local_sampling(store, tmp_path):
    bins = store[1]['supervisor'].parent
    src, dest = tmp_path / 'qwen', tmp_path / 'store'
    config = Qwen2Config(vocab_size=96, hidden_size=36, intermediate_size=72,
                         num_attention_heads=3, num_key_value_heads=3, num_hidden_layers=3,
                         max_position_embeddings=64, tie_word_embeddings=True)
    ref = Qwen2ForCausalLM(config).eval()
    ref.save_pretrained(src)
    subprocess.run([bins / 'pu-shards', 'split', '--input', src, '--output', dest,
                    '--ranges', '0-1,1-3'], check=True)
    backend = Tokenizer(models.WordLevel({str(i): i for i in range(96)}))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    with SplitModel(dest / 'manifest.json', src / 'config.json', 1,
                    supervisor=bins / 'pu-supervisor') as client:
        ids = torch.tensor([[4, 22, 51]])
        client.reserve(12)
        logits = client.forward(ids)
        torch.testing.assert_close(logits, ref(ids).logits, rtol=0, atol=1e-4)
        client.free()
        assert client.generate('4 22 51', tokenizer, 1) == str(logits[0, -1].argmax().item())
        first = client.generate('4 22 51', tokenizer, 4, seed=123)
        assert first == client.generate('4 22 51', tokenizer, 4, seed=123)
        assert len(first.split()) == 4


def test_no_shard_or_config_substitution(store, tmp_path):
    _, args = store
    root = tmp_path / 'bad'
    shutil.copytree(args['manifest'].parent, root)
    bad = dict(args, manifest=root / 'manifest.json')
    with pytest.raises(AttemptFailed):
        SplitModel(**dict(bad, split=1))
    cfg = tmp_path / 'config.json'
    cfg.write_bytes(args['config'].read_bytes() + b' ')
    with pytest.raises(AttemptFailed):
        SplitModel(**dict(bad, config=cfg))
    path = next((root / 'shards').glob('layers_*.safetensors'))
    contents = path.read_bytes()
    path.chmod(0o600)  # pu-shards publishes immutable files; corrupt only the copy.
    path.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
    with pytest.raises(AttemptFailed):
        SplitModel(**bad)
    path.unlink()
    path.symlink_to(args['manifest'].parent / 'shards' / path.name)
    with pytest.raises(AttemptFailed):
        SplitModel(**bad)
