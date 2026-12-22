"""Real HF reference, pu-shards store, Rust daemon and two sandboxed workers."""

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import sysconfig
import time

import pytest
from safetensors.torch import save_file
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast,
                          Qwen2Config, Qwen2ForCausalLM)

from python.pu_worker import AttemptFailed, Rejected, SplitModel, wire as w

ROOT = Path(__file__).resolve().parents[3]
PROMPT = torch.tensor([[1, 103, 29, 87, 2, 61]])


@pytest.fixture(scope='module')
def binaries():
    subprocess.run(['cargo', 'build', '-p', 'pu-shards', '-p', 'pu-supervisor'], cwd=ROOT, check=True)
    metadata = subprocess.check_output(['cargo', 'metadata', '--format-version=1', '--no-deps'], cwd=ROOT)
    return Path(json.loads(metadata)['target_directory']) / 'debug'


def llama_store(bins, work, *, is_causal, rope_fields=None):
    src, store = work / 'hf', work / 'split'
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
                      max_position_embeddings=128, rms_norm_eps=1e-6, tie_word_embeddings=False,
                      is_causal=is_causal)
    ref = LlamaForCausalLM(cfg).eval()
    ref.save_pretrained(src)
    config = src / 'config.json'
    saved = json.loads(config.read_bytes())
    assert saved['is_causal'] is is_causal
    if rope_fields:
        # Bind the modified HF document into the manifest, not a post-split edit.
        config.write_text(json.dumps(saved | rope_fields))
    manifest = store / 'manifest.json'
    subprocess.run([bins / 'pu-shards', 'split', '--input', src, '--output', store,
                    '--ranges', '0-2,2-4'], check=True)
    subprocess.run([bins / 'pu-shards', 'verify', '--manifest', manifest], check=True)
    assert len(json.loads(manifest.read_bytes())['shards']) == 5
    return ref, dict(manifest=manifest, config=config, split=2,
                     supervisor=bins / 'pu-supervisor')


@pytest.fixture(scope='module')
def store(binaries, tmp_path_factory):
    return llama_store(binaries, tmp_path_factory.mktemp('hf'), is_causal=True)


def assert_not_ready(args):
    result = subprocess.run(
        [args['supervisor'], args['manifest'], args['config'], str(args['split']),
         sys.executable, ROOT / 'python/pu_worker', sysconfig.get_path('purelib')],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    assert result.returncode == 1
    assert result.stdout == b''  # No readiness line, even for a valid verified store.
    assert result.stderr == b'ERR_SUPERVISOR\n'


def test_verified_noncausal_checkpoint_never_becomes_ready(binaries, tmp_path):
    _, args = llama_store(binaries, tmp_path, is_causal=False)
    assert_not_ready(args)


@pytest.mark.parametrize('scaling', [
    {'rope_type': 'default', 'rope_theta': 1_000_000.0},
    {'rope_type': 'linear', 'factor': 8.0},
])
def test_verified_conflicting_rope_never_becomes_ready(binaries, tmp_path, scaling):
    fields = {'rope_parameters': {'rope_type': 'default', 'rope_theta': 10_000.0},
              'rope_scaling': scaling}
    _, args = llama_store(binaries, tmp_path, is_causal=True, rope_fields=fields)
    assert_not_ready(args)


@torch.inference_mode()
def test_verified_nondefault_theta_matches_reloaded_hf(binaries, tmp_path):
    fields = {'rope_parameters': {'rope_type': 'default', 'rope_theta': 1_000_000.0}}
    _, args = llama_store(binaries, tmp_path, is_causal=True, rope_fields=fields)
    ref = LlamaForCausalLM.from_pretrained(args['config'].parent, local_files_only=True).eval()
    assert ref.config.rope_parameters == fields['rope_parameters']
    # This second prompt changes greedy ID if the stage falls back to theta 10,000.
    ids = prefix = torch.cat((PROMPT, torch.tensor([[98, 36, 17, 220, 62, 205]])))
    with SplitModel(**args) as client:
        client.reserve(14, batch_size=2)
        for _ in range(9):
            expected = ref(prefix, use_cache=False).logits[:, -ids.size(1):]
            actual = client.forward(ids)
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)
            assert torch.equal(actual.argmax(-1), expected.argmax(-1))
            ids = actual[:, -1].argmax(-1, keepdim=True)
            prefix = torch.cat((prefix, ids), 1)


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


@torch.inference_mode()
def test_client_projection_stays_fp32_under_cpu_autocast(client, store):
    expected = store[0](PROMPT, use_cache=False).logits
    client.reserve(12)
    baseline = client.forward(PROMPT)
    client.rewind(0)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual = client.forward(PROMPT)
        assert torch.is_autocast_enabled('cpu')
    assert actual.dtype == torch.float32
    assert torch.equal(actual, baseline)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)
    client.free()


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


@torch.inference_mode()
def test_replay_after_rewind_and_free_cannot_resurrect_an_attempt(client, monkeypatch):
    sent = []
    rpc = client._rpc

    def record(op, frame):
        sent.append((op, frame))
        return rpc(op, frame)

    def stale(request):
        with pytest.raises(Rejected) as error:
            rpc(*request)
        assert error.value.code == w.ERR_STALE

    monkeypatch.setattr(client, '_rpc', record)
    nonce = b'R' * 16
    client.reserve(16, nonce=nonce, generation=7, attempt_id=5)
    reservation = sent[-1]
    client.forward(PROMPT)
    expected = client.forward(torch.tensor([[13]]))
    draft = sent[-1]
    client.rewind(6)
    rewind = sent[-1]
    assert client._meta().generation == 8
    stale(draft)  # Same cursor, same anchor, still within the deadline.
    assert torch.equal(client.forward(torch.tensor([[13]])), expected)
    stale(rewind)
    client.free()
    client.reserve(2)
    client.free()
    stale(reservation)
    assert client.active_sessions == 0
    with pytest.raises(Rejected) as error:
        client.reserve(16, nonce=nonce, generation=8, attempt_id=5)
    assert error.value.code == w.ERR_STALE
    client.reserve(16, nonce=nonce, generation=8, attempt_id=6)
    client.forward(PROMPT)
    assert torch.equal(client.forward(torch.tensor([[13]])), expected)
    client.free()
    client.reserve(16, generation=w.MAX_GENERATION)
    client.forward(PROMPT)
    with pytest.raises(Rejected) as error:
        client.rewind(0)
    assert error.value.code == w.ERR_CAP
    assert torch.equal(client.forward(torch.tensor([[13]])), expected)


@torch.inference_mode()
def test_prefill_limits_are_checked_before_embedding_or_dispatch(client, monkeypatch):
    client.reserve(16)
    with monkeypatch.context() as patch:
        patch.setattr(torch.nn.functional, 'embedding', lambda *_: pytest.fail('gathered rows'))
        patch.setattr(client, '_rpc', lambda *_: pytest.fail('sent invalid request'))
        for invalid in [PROMPT.float(), PROMPT.flatten(), PROMPT - 10, PROMPT + 256]:
            with pytest.raises(Rejected) as error:
                client.forward(invalid)
            assert error.value.code == w.ERR_INVALID
        for name, cap in [('MAX_PAYLOAD', w.CUT_PREFIX + 6 * (client.width + 1) * 4 - 1),
                          ('MAX_SCORES', client.heads * 6 * 6 - 1)]:
            with monkeypatch.context() as limit:
                limit.setattr(w, name, cap)
                with pytest.raises(Rejected) as error:
                    client.forward(PROMPT)
                assert error.value.code == w.ERR_CAP
        patch.setattr('python.pu_worker.client.MAX_LOGITS_BYTES', 6 * 256 * 4 - 1)
        with pytest.raises(Rejected) as error:
            client.forward(PROMPT)
        assert error.value.code == w.ERR_CAP
    assert client.pos == 0
    client.forward(PROMPT)
    assert client.pos == 6


def assert_assignment_closed(client):
    assert client.session is None and not client.anchors
    assert client.active_sessions == client.reservations == 0
    assert client.process.returncode == 0
    assert all(not Path(f'/proc/{pid}').exists() for pid in client.pids)
    with pytest.raises(AttemptFailed):
        client.reserve(16)


@pytest.mark.parametrize('operation', [w.RESERVE, w.REWIND, w.FREE])
def test_control_ack_failure_closes_assignment(client, monkeypatch, operation):
    if operation != w.RESERVE:
        client.reserve(16)
        client.forward(PROMPT)
    rpc = client._rpc
    acknowledgements = []

    def fail_after_ack(op, frame):
        rpc(op, frame)
        acknowledgements.append((op, client.last_receipt))
        raise MemoryError

    monkeypatch.setattr(client, '_rpc', fail_after_ack)
    with pytest.raises(AttemptFailed) as err:
        if operation == w.RESERVE:
            client.reserve(16)
        elif operation == w.REWIND:
            client.rewind(2)
        else:
            client.free()
    receipt = bytes([0, 3, 2]) if operation == w.FREE else bytes([1, 0, 2])
    assert acknowledgements == [(operation, receipt)]
    assert err.value.code == w.ERR_ATTEMPT
    assert_assignment_closed(client)


@pytest.mark.parametrize('target', ['python.pu_worker.client.pack', 'torch.nn.functional.linear'])
def test_local_failure_after_forward_ack_reaps_assignment(client, monkeypatch, target):
    client.reserve(16)
    client.forward(PROMPT)
    client.last_receipt = None
    reached = []

    def fail(*args):
        reached.append(client.last_receipt)
        raise RuntimeError('local computation failed')

    monkeypatch.setattr(target, fail)
    with pytest.raises(AttemptFailed) as err:
        client.forward(torch.tensor([[13]]))
    assert reached == [bytes([1, 0, 2])]  # Rust had acknowledged the append.
    assert err.value.code == w.ERR_ATTEMPT
    assert_assignment_closed(client)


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


@torch.inference_mode()
def test_verified_mixed_mx_stages_match_explicit_fp32_weights(store, tmp_path):
    bins = store[1]['supervisor'].parent
    src, dest = tmp_path / 'mx', tmp_path / 'split'
    ref = LlamaForCausalLM(store[0].config).eval()
    ref.config.save_pretrained(src)
    tensors = ref.state_dict()
    # Stage A: low nibble +0.5, high nibble -1.5. Scale each 32-column block.
    key = 'model.layers.0.mlp.up_proj.weight'
    scales = torch.tensor([[122, 121]], dtype=torch.uint8).repeat(128, 1)
    values = torch.tensor([.5, -1.5]).repeat(128, 32)
    tensors[key].copy_(values * torch.tensor([1 / 32, 1 / 64]).repeat_interleave(32))
    tensors[key] = torch.full((128, 32), 0xB1, dtype=torch.uint8)
    tensors[key + '_scale'] = scales
    # Stage B: E4M3 with one E8M0 scale per block.
    key = 'model.layers.3.mlp.gate_proj.weight'
    fp8 = (tensors[key] * 32).to(torch.float8_e4m3fn)
    tensors[key].copy_(fp8.float() / 32)
    tensors[key] = fp8
    tensors[key + '_scale'] = torch.full((128, 2), 122, dtype=torch.uint8)
    save_file(tensors, src / 'model.safetensors')
    subprocess.run([bins / 'pu-shards', 'split', '--input', src, '--output', dest,
                    '--ranges', '0-2,2-4'], check=True)
    with SplitModel(dest / 'manifest.json', src / 'config.json', 2,
                    supervisor=bins / 'pu-supervisor') as client:
        client.reserve(12)
        torch.testing.assert_close(client.forward(PROMPT), ref(PROMPT).logits, rtol=0, atol=1e-4)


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
