"""Adversarial Issue #18 tests: wire bombs, path/symlink escapes, stale replay,
worker kills/stops, poisoned tensors, nonce fences and canary-free logs."""

from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import sysconfig
import time

import pytest
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from python.pu_worker import AttemptFailed, Rejected, SplitModel, wire as w
from python.pu_worker.worker import Worker

ROOT = Path(__file__).resolve().parents[3]
PROMPT = torch.tensor([[1, 103, 29, 87, 2, 61]])
CANARY = b'CANARY-ROUTE-18!'
assert len(CANARY) == 16


@pytest.fixture(scope='module')
def bins():
    subprocess.run(['cargo', 'build', '-p', 'pu-shards', '-p', 'pu-supervisor'],
                   cwd=ROOT, check=True)
    meta = subprocess.check_output(
        ['cargo', 'metadata', '--format-version=1', '--no-deps'], cwd=ROOT)
    return Path(json.loads(meta)['target_directory']) / 'debug'


def build_llama(bins, work, *, layers=4, hidden=64, heads=4, kv_heads=2,
                inner=128, vocab=256, max_pos=128, split=None,
                config_fields=None, mutate=None):
    src, dest = work / 'hf', work / 'split'
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    cfg = LlamaConfig(
        hidden_size=hidden, intermediate_size=inner, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=kv_heads, vocab_size=vocab,
        max_position_embeddings=max_pos, rms_norm_eps=1e-6,
        tie_word_embeddings=False, is_causal=True)
    ref = LlamaForCausalLM(cfg).eval()
    ref.save_pretrained(src)
    config = src / 'config.json'
    if config_fields:
        saved = json.loads(config.read_text())
        config.write_text(json.dumps(saved | config_fields))
    if mutate:
        path = src / 'model.safetensors'
        tensors = load_file(path)
        mutate(tensors)
        save_file(tensors, path)
    split = split or (f'0-{layers // 2},{layers // 2}-{layers}')
    manifest = dest / 'manifest.json'
    subprocess.run([bins / 'pu-shards', 'split', '--input', src, '--output', dest,
                    '--ranges', split], check=True)
    subprocess.run([bins / 'pu-shards', 'verify', '--manifest', manifest], check=True)
    return ref, dict(manifest=manifest, config=config, split=layers // 2,
                     supervisor=bins / 'pu-supervisor')


@pytest.fixture(scope='module')
def store(bins, tmp_path_factory):
    return build_llama(bins, tmp_path_factory.mktemp('rt18'))


def supervisor_args(args):
    return [args['supervisor'], args['manifest'], args['config'], str(args['split']),
            sys.executable, ROOT / 'python/pu_worker', sysconfig.get_path('purelib')]


def assert_not_ready(args):
    result = subprocess.run(supervisor_args(args), stdin=subprocess.DEVNULL,
                            capture_output=True, timeout=30)
    assert result.returncode == 1
    assert result.stdout == b''
    assert result.stderr == b'ERR_SUPERVISOR\n'


# --- S2 wire framing: OOM bombs, truncation, bit flips, layout fuzz ---------

def sample_request():
    hidden = torch.linspace(-1, 1, 2 * 3 * 5).reshape(2, 3, 5)
    positions = torch.arange(3, dtype=torch.int32).expand(2, -1)
    meta = w.Meta(b'c' * 16, 7, 1, 0, 4, w.now_ms() + 10_000)
    return w.Frame(w.REQUEST, meta, hidden=hidden, positions=positions, anchor=b'a' * 32)


def test_raw_wire_header_layout_and_every_prefix_are_bounded():
    req = sample_request()
    buf = w.encode(req)
    # Header-only bombs never read a payload or allocate.
    for size in (w.MAX_PAYLOAD + 1, 0xFFFFFFFF, (1 << 31) + 7):
        src = BytesIO(w.HEADER.pack(b'PU01', 1, w.REQUEST, size))
        with pytest.raises(w.InvalidFrame):
            w.receive(src)
        assert src.tell() == w.HEADER.size
    # Fixed-size kinds must hit exact length; unknown kinds are closed.
    for kind, bad in [(w.ERROR, 1), (w.ERROR, 3), (w.HELLO, 15), (w.HELLO, 17),
                      (w.KV, 45), (w.KV, 47), (w.CANCEL, 41), (w.CANCEL, 43),
                      (9, 0), (0, 0), (65535, 48)]:
        src = BytesIO(w.HEADER.pack(b'PU01', 1, kind, bad) + bytes(max(bad, 0)))
        with pytest.raises(w.InvalidFrame):
            w.receive(src)
        assert src.tell() == w.HEADER.size
    # Bad magic/version rejected at header before body.
    for magic, version in [(b'PU02', 1), (b'PU01', 0), (b'PU01', 2)]:
        src = BytesIO(w.HEADER.pack(magic, version, w.REQUEST, 0) + bytes(200))
        with pytest.raises(w.InvalidFrame):
            w.receive(src)
        assert src.tell() == w.HEADER.size
    # Every proper truncation of a valid frame is EOFError, never a partial accept.
    for end in range(len(buf)):
        with pytest.raises(EOFError):
            w.receive(BytesIO(buf[:end]))
    # Header/meta/anchor/descriptor bit flips reject before reading tensor data.
    structural_end = w.HEADER.size + w.CUT_PREFIX
    for offset in range(structural_end):
        for bit in (0, 7) if offset < 12 else (0,):
            bad = bytearray(buf)
            bad[offset] ^= 1 << bit
            src = BytesIO(bad)
            with pytest.raises(w.InvalidFrame):
                w.receive(src, expected=req)
            assert src.tell() <= structural_end
    # Descriptor layout with huge/zero dims is rejected at layout boundary.
    for b, n, width in [(0, 1, 1), (1, 0, 1), (1, 1, 0), (0xFFFFFFFF, 1, 1),
                        (1, 1, 0xFFFFFFFF), (1 << 20, 1 << 20, 1)]:
        layout = bytearray(96)
        struct.pack_into('<3I', layout, 4, b, n, width)
        body = req.meta.encode() + b'\0' + b'a' * 32 + bytes(layout)
        src = BytesIO(w.HEADER.pack(b'PU01', 1, w.REQUEST, len(body)) + body)
        with pytest.raises(w.InvalidFrame):
            w.receive(src)
        assert src.tell() == structural_end
    # Wrong nonce length and non-finite meta deadline pass through encode precheck.
    with pytest.raises(w.InvalidFrame):
        w.Meta(b'short', 1, 0, 0, 0, 1).encode()


def test_supervisor_raw_bomb_exits_without_writing_reply_or_canary(store):
    p = subprocess.Popen(supervisor_args(store[1]), stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ready = json.loads(p.stdout.readline())
    pids = ready['pids']
    # Oversize declared length: rejected from the 12-byte header alone.
    p.stdin.write(w.OP.pack(1, w.FORWARD))
    p.stdin.write(w.HEADER.pack(b'PU01', 1, w.REQUEST, 0xFFFFFFFF))
    p.stdin.write(b'\x00' * 5 + CANARY)
    p.stdin.flush()
    p.stdin.close()
    rc = p.wait(timeout=10)
    assert rc == 1
    rest = p.stdout.read()
    err = p.stderr.read()
    assert err == b'ERR_SUPERVISOR\n'
    assert b'PU01' not in rest
    assert CANARY not in err and CANARY not in rest
    for pid in pids:
        assert not Path(f'/proc/{pid}').exists()


# --- S2 shard/config admission: traversal, symlink, FIFO, bit flips ---------

def clone_store(store_args, dst):
    shutil.copytree(store_args['manifest'].parent, dst)
    for path in dst.rglob('*'):
        if path.is_file() and not path.is_symlink():
            path.chmod(0o600)
    return dict(store_args, manifest=dst / 'manifest.json')


def rewrite_manifest(root, fn):
    path = root / 'manifest.json'
    path.chmod(0o600)
    doc = json.loads(path.read_text())
    fn(doc)
    path.write_text(json.dumps(doc))


@pytest.mark.parametrize('attack', [
    'traversal', 'absolute', 'shards_dir_symlink', 'shard_symlink',
    'chunks_symlink', 'fifo_shard', 'missing_shard', 'truncate_shard',
    'bitflip_shard', 'bitflip_chunks', 'config_symlink', 'config_digest'])
def test_manifest_and_shard_escape_attempts_never_become_ready(store, tmp_path, attack):
    args = clone_store(store[1], tmp_path / 'store')
    root = args['manifest'].parent
    shards = root / 'shards'
    layer = next(shards.glob('layers_*.safetensors'))
    idx = next(shards.glob('layers_*.chunks.idx'))
    if attack == 'traversal':
        rewrite_manifest(root, lambda d: d['shards'][0].__setitem__(
            'relative_path', '../escape.safetensors'))
    elif attack == 'absolute':
        rewrite_manifest(root, lambda d: d['shards'][0].__setitem__(
            'chunks_index_path', '/etc/passwd'))
    elif attack == 'shards_dir_symlink':
        shutil.rmtree(shards)
        shards.symlink_to(store[1]['manifest'].parent / 'shards')
    elif attack == 'shard_symlink':
        layer.unlink()
        layer.symlink_to(store[1]['manifest'].parent / 'shards' / layer.name)
    elif attack == 'chunks_symlink':
        idx.unlink()
        idx.symlink_to(store[1]['manifest'].parent / 'shards' / idx.name)
    elif attack == 'fifo_shard':
        layer.unlink()
        os.mkfifo(layer)
    elif attack == 'missing_shard':
        layer.unlink()
    elif attack == 'truncate_shard':
        layer.write_bytes(layer.read_bytes()[:-1])
    elif attack == 'bitflip_shard':
        data = bytearray(layer.read_bytes())
        data[len(data) // 2] ^= 1
        layer.write_bytes(data)
    elif attack == 'bitflip_chunks':
        data = bytearray(idx.read_bytes())
        data[-1] ^= 1
        idx.write_bytes(data)
    elif attack == 'config_symlink':
        link = tmp_path / 'config-link.json'
        link.symlink_to(args['config'])
        args = dict(args, config=link)
    elif attack == 'config_digest':
        bad = tmp_path / 'config-spaced.json'
        bad.write_bytes(args['config'].read_bytes() + b' ')
        args = dict(args, config=bad)
    assert_not_ready(args)


def test_nested_noncausal_and_bad_rope_configs_never_ready(bins, tmp_path):
    cases = [
        {'is_causal': False},
        {'text_config': {'is_causal': False}},
        {'rope_theta': None},
        {'rope_theta': 0.0},
        {'rope_theta': -1.0},
        {'rope_theta': 1e100},
        {'rope_parameters': {'rope_type': 'default', 'rope_theta': 10_000.0},
         'rope_scaling': {'rope_type': 'default', 'rope_theta': 1_000_000.0}},
    ]
    for i, fields in enumerate(cases):
        _, args = build_llama(
            bins, tmp_path / f'case{i}', layers=2, hidden=32, heads=2, kv_heads=1,
            inner=64, vocab=64, max_pos=64, config_fields=fields)
        assert_not_ready(args)


# --- worker state machine, replay fences, 4096 nonce cap, poisoned input ----

class FakeStage:
    id = 0
    start = 0
    end = 2
    heads = 1
    width = 4

    def __init__(self):
        self.forward_calls = 0
        self.free()

    def free(self):
        self.freed = True
        self.pos = self.capacity = self.batch = 0
        self.anchors = bytearray()

    def reserve(self, batch, tokens):
        if not batch or not tokens:
            return False
        self.batch, self.capacity, self.pos = batch, tokens, 0
        self.anchors = bytearray(32 * (tokens + 1))
        self.freed = False
        return True

    @property
    def anchor(self):
        return bytes(self.anchors[self.pos * 32:(self.pos + 1) * 32])

    def advance(self, digest):
        self.pos += 1
        self.anchors[self.pos * 32:(self.pos + 1) * 32] = digest

    def forward(self, x, positions):
        self.forward_calls += 1
        return x.clone()


def mkmeta(nonce=b'N' * 16, attempt=1, generation=0, stage=0, pos=0, ttl=10_000):
    return w.Meta(nonce, attempt, generation, stage, pos, w.now_ms() + ttl)


def test_worker_dispatch_fences_poison_replay_and_nonce_cap(tmp_path):
    stage = FakeStage()
    worker = Worker(tmp_path)
    worker.stage = stage
    def call(version, op, frame):
        return worker.dispatch(version, op, frame)

    # Closed op / wrong version / wrong msg pair.
    for version, op, frame in [(2, w.FORWARD, sample_request()),
                               (1, 65535, sample_request()),
                               (1, w.FORWARD, w.Frame(w.CANCEL, mkmeta()))]:
        assert call(version, op, frame).value == w.ERR_UNSUPPORTED_OP
    assert worker.session is None and stage.forward_calls == 0

    m = mkmeta(nonce=CANARY, pos=1)
    assert call(1, w.RESERVE, w.Frame(w.KV, m, 4)).kind == w.KV
    assert worker.session == (CANARY, 1, 0)
    # Duplicate reserve while active is stale; cap/zero batch fails cleanly.
    assert call(1, w.RESERVE, w.Frame(w.KV, m, 4)).value == w.ERR_STALE
    assert call(1, w.RESERVE, w.Frame(w.KV, mkmeta(pos=0), 4)).value == w.ERR_STALE
    # Poisoned finite/shape/anchor frames do not call forward or move cursor.
    fwd_meta = mkmeta(nonce=CANARY)
    nan = torch.zeros(1, 2, 4)
    nan[0, 0, 0] = float('nan')
    pos = torch.tensor([[0, 1]], dtype=torch.int32)
    poison = [
        (w.Frame(w.REQUEST, fwd_meta, hidden=nan, positions=pos, anchor=stage.anchor),
         w.ERR_INVALID),
        (w.Frame(w.REQUEST, fwd_meta, hidden=torch.zeros(1, 2, 4), positions=pos + 1,
                 anchor=stage.anchor), w.ERR_INVALID),
        (w.Frame(w.REQUEST, replace(fwd_meta, deadline_ms=w.now_ms()),
                 hidden=torch.zeros(1, 2, 4), positions=pos, anchor=stage.anchor),
         w.ERR_STALE),
        (w.Frame(w.REQUEST, fwd_meta, hidden=torch.zeros(1, 2, 4), positions=pos,
                 anchor=b'X' * 32), w.ERR_STALE),
        (w.Frame(w.REQUEST, replace(fwd_meta, generation=9), hidden=torch.zeros(1, 2, 4),
                 positions=pos, anchor=stage.anchor), w.ERR_STALE),
    ]
    for frame, code in poison:
        assert call(1, w.FORWARD, frame).value == code
    assert stage.forward_calls == 0 and stage.pos == 0 and stage.anchor == bytes(32)
    # Valid chunk advances cursor + anchor; rewind replays bit-exact on returned branch.
    good = w.Frame(w.REQUEST, fwd_meta, hidden=torch.arange(8.).reshape(1, 2, 4),
                   positions=pos, anchor=stage.anchor)
    reply = call(1, w.FORWARD, good)
    assert reply.kind == w.RESPONSE and stage.pos == 2 and stage.forward_calls == 1
    assert torch.equal(reply.hidden, good.hidden)
    # Rewind to 1 bumps generation; old-generation frame at same cursor is stale.
    r_meta = mkmeta(nonce=CANARY, generation=0, pos=2)
    assert call(1, w.REWIND, w.Frame(w.KV, r_meta, 1)).kind == w.KV
    assert stage.pos == 1 and worker.session == (CANARY, 1, 1)
    replay = w.Frame(w.REQUEST, mkmeta(nonce=CANARY, generation=0, pos=1),
                     hidden=torch.zeros(1, 1, 4),
                     positions=torch.tensor([[1]], dtype=torch.int32),
                     anchor=stage.anchor)
    assert call(1, w.FORWARD, replay).value == w.ERR_STALE
    # Free and retire tuple; reuse needs strictly greater lexicographic pair.
    free_meta = mkmeta(nonce=CANARY, generation=1, pos=1)
    assert call(1, w.FREE, w.Frame(w.CANCEL, free_meta)).kind == w.CANCEL
    assert stage.freed and worker.session is None
    assert call(1, w.RESERVE, w.Frame(w.KV, mkmeta(nonce=CANARY, generation=1, pos=1), 4)
                ).value == w.ERR_STALE

    # CANARY is retired; add 4095 more distinct nonces to hit the 4096 cap.
    for i in range(4095):
        nonce = struct.pack('<I', i) + b'Z' * 12
        assert call(1, w.RESERVE, w.Frame(w.KV, mkmeta(nonce=nonce, pos=1), 1)
                    ).kind == w.KV
        assert call(1, w.FREE, w.Frame(w.CANCEL, mkmeta(nonce=nonce, pos=0))
                    ).kind == w.CANCEL
    assert len(worker.retired) == 4096
    assert call(1, w.RESERVE, w.Frame(w.KV, mkmeta(nonce=struct.pack('<I', 9999) + b'Q' * 12,
                                                   pos=1), 1)).value == w.ERR_CAP
    # Reuse an existing retired nonce (CANARY) with greater generation still allowed.
    reused = mkmeta(nonce=CANARY, attempt=0, generation=2, pos=1)
    assert call(1, w.RESERVE, w.Frame(w.KV, reused, 1)).kind == w.KV
    assert call(1, w.FREE, w.Frame(w.CANCEL, mkmeta(nonce=CANARY, attempt=0,
                                                    generation=2, pos=0))).kind == w.CANCEL


# --- real split: rewind/replay, kill/stop cleanup, client prechecks, poison --

@torch.inference_mode()
def test_real_rewind_replay_is_rejected_and_matches_unspeculated(store):
    ref, _ = store
    with SplitModel(**store[1]) as client:
        client.reserve(16)
        client.forward(PROMPT)
        draft = torch.tensor([[4, 9, 17]])
        old_meta = client._meta()
        old_anchor = client.anchors[6]
        old_frame = w.Frame(w.REQUEST, old_meta, hidden=client.embed[draft],
                            positions=torch.tensor([[6, 7, 8]], dtype=torch.int32),
                            anchor=old_anchor)
        client.forward(draft)
        assert client.pos == 9
        expected = ref(torch.cat((PROMPT, torch.tensor([[13]])), 1)).logits[:, -1:]
        client.rewind(6)
        # Same cursor/anchor, stale generation: must not resurrect discarded branch.
        with pytest.raises(Rejected) as err:
            client._rpc(w.FORWARD, old_frame)
        assert err.value.code == w.ERR_STALE
        actual = client.forward(torch.tensor([[13]]))
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-4)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))
        from blake3 import blake3
        assert client.anchors[7] == blake3(
            client.anchors[6] + struct.pack('<III', 6, 2, 4)).digest()
        client.free()


def test_kill_either_worker_and_sigstop_during_control_reaps_everything(store, capfd):
    for victim, survivor_bit in [(0, 2), (1, 1)]:
        with SplitModel(**store[1]) as client:
            client.reserve(32, nonce=CANARY)
            client.forward(PROMPT)
            assert client.active_sessions == 1 and client.reservations == 2
            client.timeout_ms = 500
            os.kill(client.pids[victim], signal.SIGKILL)
            started = time.monotonic()
            with pytest.raises(AttemptFailed) as err:
                client.forward(torch.tensor([[12]]))
            assert time.monotonic() - started < 4
            assert err.value.code == w.ERR_ATTEMPT
            assert client.active_sessions == client.reservations == 0
            assert client.last_receipt == bytes([0, survivor_bit, 0])
            assert client.process.returncode == 0
            for pid in client.pids:
                assert not Path(f'/proc/{pid}').exists()
    # SIGSTOP worker B during RESERVE and during REWIND: partial mutation cleaned.
    for operation in ('reserve', 'rewind'):
        with SplitModel(**store[1]) as client:
            if operation == 'rewind':
                client.reserve(32)
                client.forward(PROMPT)
            client.timeout_ms = 500
            os.kill(client.pids[1], signal.SIGSTOP)
            started = time.monotonic()
            with pytest.raises(AttemptFailed) as err:
                client.reserve(16) if operation == 'reserve' else client.rewind(3)
            assert time.monotonic() - started < 4
            assert err.value.code == w.ERR_ATTEMPT
            assert client.last_receipt == bytes([0, 1, 0])
            assert client.active_sessions == client.reservations == 0
            assert client.process.returncode == 0
            for pid in client.pids:
                assert not Path(f'/proc/{pid}').exists()
    captured = capfd.readouterr()
    assert 'CANARY' not in captured.err + captured.out


@torch.inference_mode()
def test_client_rejects_malformed_tokens_before_embedding_and_accepts_strided(
        store, monkeypatch):
    ref, _ = store
    with SplitModel(**store[1]) as client:
        client.reserve(16)
        with monkeypatch.context() as patch:
            patch.setattr(F, 'embedding', lambda *_: pytest.fail('embedded invalid input'))
            huge = torch.tensor([[1]], dtype=torch.int32).expand(1, 200_000)
            huge_batch = torch.tensor([[1]], dtype=torch.int32).expand(1 << 30, 1)
            cases = [
                (huge, w.ERR_CAP), (huge_batch, w.ERR_INVALID),
                (PROMPT.float(), w.ERR_INVALID), (PROMPT.bool(), w.ERR_INVALID),
                (PROMPT.to(torch.uint8), w.ERR_INVALID), (PROMPT.flatten(), w.ERR_INVALID),
                (torch.empty(1, 0, dtype=torch.long), w.ERR_INVALID),
                (PROMPT - 10, w.ERR_INVALID), (PROMPT + 256, w.ERR_INVALID),
            ]
            for tokens, code in cases:
                with pytest.raises(Rejected) as err:
                    client.forward(tokens)
                assert err.value.code == code
        assert client.pos == 0 and client.active_sessions == 1
        # Strided view (non-contiguous storage) is legal and matches dense input.
        dense = torch.arange(12, dtype=torch.long).reshape(1, 12)
        strided = dense[:, ::2]
        assert not strided.is_contiguous()
        torch.testing.assert_close(client.forward(strided), ref(strided).logits,
                                   rtol=0, atol=1e-4)
        client.rewind(0)
        client.forward(PROMPT.to(torch.int32))
        torch.testing.assert_close(client.forward(torch.tensor([[13]])),
                                   ref(torch.cat((PROMPT, torch.tensor([[13]])), 1)
                                       ).logits[:, -1:], rtol=0, atol=1e-4)
        client.free()
    # Invalid reserve/rewind parameters never launch or mutate.
    with SplitModel(**store[1]) as client:
        for n, b in [(True, 1), (1, True), (1.0, 1), (0, 1), (1, 0), (-1, 1),
                     (129, 1), (1 << 32, 1)]:
            with pytest.raises(Rejected) as err:
                client.reserve(n, b)
            assert err.value.code in (w.ERR_CAP, w.ERR_INVALID)
        for pos in [True, -1, 2 ** 32, 1.0]:
            with pytest.raises(Rejected) as err:
                client.rewind(pos)
            assert err.value.code == w.ERR_INVALID
        assert client.session is None and client.active_sessions == 0


@torch.inference_mode()
def test_real_poisoned_b_stage_and_client_projection_fail_closed(bins, tmp_path, store):
    # NaN in stage B's down_proj: supervisor must reject nonfinite output and reap.
    def poison(t):
        t['model.layers.1.mlp.down_proj.weight'][0, 0] = float('nan')
    _, args = build_llama(bins, tmp_path / 'poison', layers=2, hidden=32, heads=2,
                          kv_heads=1, inner=64, vocab=64, max_pos=64, mutate=poison)
    with SplitModel(**args) as client:
        client.reserve(8)
        with pytest.raises(AttemptFailed) as err:
            client.forward(torch.tensor([[1, 2, 3]]))
        assert err.value.code == w.ERR_ATTEMPT
        # A advanced to pos 3 and acked free; B's rejected output left B cursor out
        # of sync so its FreeSession is stale and only A's bit is set.
        assert client.last_receipt == bytes([0, 1, 0])
        assert client.active_sessions == client.reservations == 0
        assert client.process.returncode == 0
        for pid in client.pids:
            assert not Path(f'/proc/{pid}').exists()
    # Nonfinite local lm_head/norm projection fails after remote ACK and closes.
    with SplitModel(**store[1]) as client:
        client.reserve(16)
        client.norm.fill_(float('nan'))
        with pytest.raises(AttemptFailed) as err:
            client.forward(PROMPT)
        assert err.value.code == w.ERR_ATTEMPT
        assert client.last_receipt == bytes([1, 0, 2])
        assert client.active_sessions == client.reservations == 0
        assert client.process.returncode == 0
        for pid in client.pids:
            assert not Path(f'/proc/{pid}').exists()
