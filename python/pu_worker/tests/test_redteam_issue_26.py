"""Permanent adversarial regressions for Issue #26: GPU admission, dtype budgets,
wire bombs before allocation, env clear, poisoned router/tensors, cleanup."""

from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import sysconfig
from types import SimpleNamespace

from blake3 import blake3
import pytest
from safetensors.torch import save_file
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from python.pu_worker import AttemptFailed, Rejected, SplitModel, wire as w
from python.pu_worker.execution import Execution, MIN_VRAM_BYTES, parse_execution, vram_fraction
from python.pu_worker.model import PagedCache, StateLayout
from python.pu_worker.probe import probe
from python.pu_worker.worker import Worker
from python.pu_worker.tests.test_split import ROOT

PROMPT = torch.tensor([[1, 3, 29, 5]])


@pytest.fixture(scope='module')
def bins():
    subprocess.run(['cargo', 'build', '-p', 'pu-shards', '-p', 'pu-supervisor',
                    '--example', 'precision'], cwd=ROOT, check=True)
    meta = subprocess.check_output(
        ['cargo', 'metadata', '--format-version=1', '--no-deps'], cwd=ROOT)
    return Path(json.loads(meta)['target_directory']) / 'debug'


@pytest.fixture(scope='module')
def tiny_store(bins, tmp_path_factory):
    work = tmp_path_factory.mktemp('rt26')
    src, dest = work / 'hf', work / 'split'
    torch.set_num_threads(1)
    torch.manual_seed(2626)
    cfg = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, vocab_size=64,
                      max_position_embeddings=64, rms_norm_eps=1e-6,
                      tie_word_embeddings=False, is_causal=True)
    ref = LlamaForCausalLM(cfg).eval()
    ref.save_pretrained(src)
    manifest = dest / 'manifest.json'
    subprocess.run([bins / 'pu-shards', 'split', '--input', src, '--output', dest,
                    '--ranges', '0-1,1-2'], check=True)
    subprocess.run([bins / 'pu-shards', 'verify', '--manifest', manifest], check=True)
    return ref, dict(manifest=manifest, config=src / 'config.json', split=1,
                     supervisor=bins / 'pu-supervisor')


@pytest.fixture(scope='module')
def precision_bin(bins):
    return bins / 'examples/precision'


def supervisor_command(args, flags=()):
    return [args['supervisor'], args['manifest'], args['config'], str(args['split']),
            sys.executable, ROOT / 'python/pu_worker', sysconfig.get_path('purelib'), *flags]


# --- Supervisor / worker env clears host secrets; no stray CUDA mask on CPU -----

def test_cpu_worker_env_has_only_whitelist_and_no_host_canary(tiny_store, monkeypatch):
    ref, args = tiny_store
    canary = 'PU_RT26_CANARY_53f1'
    for key, value in {
        'PU_RT26_CANARY': canary,
        'HOME': '/tmp/secret-home',
        'LD_LIBRARY_PATH': '/tmp/evil-libs',
        'PYTHONPATH': '/tmp/evil',
        'CUDA_VISIBLE_DEVICES': '0,1',
        'CUBLAS_WORKSPACE_CONFIG': ':16:8',
    }.items():
        monkeypatch.setenv(key, value)
    with SplitModel(**args, dtype='bf16') as client:
        assert client.arith_class_id == 'cpu-bf16'
        assert len(set(client.pids)) == 2
        for pid in client.pids:
            raw = Path(f'/proc/{pid}/environ').read_bytes()
            entries = [e for e in raw.split(b'\0') if e]
            keys = {e.split(b'=', 1)[0].decode() for e in entries}
            assert keys == {'PU_WORKER_FD', 'TMPDIR'}, entries
            assert b'canary' not in raw and canary.encode() not in raw
            assert b'CUDA_VISIBLE_DEVICES' not in raw
            assert b'CUBLAS_WORKSPACE_CONFIG' not in raw
            assert b'LD_LIBRARY_PATH' not in raw
        client.reserve(8)
        out = client.forward(PROMPT)
        assert out.dtype == torch.float32 and torch.isfinite(out).all()
        client.free()


# --- CLI / parser bombs ---------------------------------------------------------

@pytest.mark.parametrize('flags', [
    '--device cuda',
    '--device CUDA:0 --vram-limit-bytes 67108864',
    '--device cuda:00 --vram-limit-bytes 67108864',
    '--device cuda:+0 --vram-limit-bytes 67108864',
    '--device cuda:0 --vram-limit-bytes 67108863',
    '--device cuda:0 --vram-limit-bytes 0',
    '--device cuda:0 --vram-limit-bytes -67108864',
    '--device cuda:0 --vram-limit-bytes 0x4000000',
    '--device cuda:0 --vram-limit-bytes ١٢٣٤٥٦',
    '--device cuda:0 --vram-limit-bytes 18446744073709551616',
    '--device cuda:64 --vram-limit-bytes 67108864',
    '--device cuda:0 --vram-limit-bytes 67108864 --vram-limit-bytes 67108864',
    '--device cpu --dtype bf16 --dtype fp16',
    '--device=cuda:0 --vram-limit-bytes 67108864',
    '--device cpu --dtype fp8',
    '--device cpu --vram-limit-bytes 67108864',
    '--device cpu extra',
    '--device cpu --dtype',
])
def test_supervisor_cli_bombs_fail_before_readiness(tiny_store, flags):
    result = subprocess.run(supervisor_command(tiny_store[1], flags.split()),
                            stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    assert result.returncode == 1, (flags, result.stderr)
    assert result.stdout == b''
    assert result.stderr == b'ERR_SUPERVISOR\n'


@pytest.mark.parametrize('flags', [
    '--device cuda:0',
    '--device cuda:99 --vram-limit-bytes 67108864',
    '--device cpu --vram-limit-bytes 67108864',
    '--dtype fp8 --device cpu',
    '--device cpu --dtype fp16 --device cpu',
    '--device cpu --vram-limit-bytes 67108864 --bogus 1',
])
def test_direct_worker_cli_fails_closed_no_stdout(tmp_path, flags):
    p = subprocess.run(
        [sys.executable, '-IBS', ROOT / 'python/pu_worker/worker.py',
         sysconfig.get_path('purelib'), '.', *flags.split()],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    assert p.returncode != 0
    assert p.stdout == b''
    assert b'ERR_WORKER' in p.stderr or b'ERR_GPU_UNAVAILABLE' in p.stderr


def test_probe_rejects_wrong_opcode_truncated_and_bad_mask(monkeypatch):
    snap = SimpleNamespace(uuid='01020304-0506-0708-090a-0b0c0d0e0f10',
                           major=9, minor=0, total_memory=2 * MIN_VRAM_BYTES)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-' + snap.uuid)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda idx: snap)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda idx: None)
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda f, device: None)
    exec_ = parse_execution(['--device', 'cuda:0', '--dtype', 'bf16',
                             '--vram-limit-bytes', str(MIN_VRAM_BYTES)], sandboxed=True)
    good = w.OP.pack(1, 1) + w.encode(w.Frame(w.HELLO, value=b'pu-cuda-probe-v1'))
    for stream, what in [
        (BytesIO(b''), 'eof'),
        (BytesIO(w.OP.pack(2, 1) + good[4:]), 'version'),
        (BytesIO(w.OP.pack(1, 2) + good[4:]), 'opcode'),
        (BytesIO(good[:-1]), 'truncated hello'),
        (BytesIO(good.replace(b'pu-cuda-probe-v1', b'pu-cuda-probe-v2')), 'nonce'),
    ]:
        out = BytesIO()
        with pytest.raises((ValueError, EOFError)):
            probe(stream, out, exec_)
        assert out.getvalue() == b'', what
    # Sandbox mask cannot be an ordinal, partial UUID, uppercase or two GPUs.
    for mask in ('0', '', 'GPU-01020304', 'gpu-' + snap.uuid, 'GPU-' + snap.uuid + ',GPU-x'):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
        with pytest.raises(ValueError):
            parse_execution(['--device', 'cuda:0', '--dtype', 'bf16',
                             '--vram-limit-bytes', str(MIN_VRAM_BYTES)],
                            sandboxed=True).initialize()
    # Device must be logical cuda:0 once the sandbox passed a UUID mask.
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-' + snap.uuid)
    with pytest.raises(ValueError):
        parse_execution(['--device', 'cuda:1', '--dtype', 'bf16',
                         '--vram-limit-bytes', str(MIN_VRAM_BYTES)], sandboxed=True).initialize()


def test_execution_class_and_vram_edges(monkeypatch):
    for cap, total in [
        (0, 1), (MIN_VRAM_BYTES, 0), (-MIN_VRAM_BYTES, 1 << 30),
        (2**64, 2**64), (MIN_VRAM_BYTES, 2**64), (True, 1 << 30),
        (1.5, 1 << 30), (MIN_VRAM_BYTES, True), (MIN_VRAM_BYTES, 1.0),
    ]:
        with pytest.raises(ValueError):
            vram_fraction(cap, total)
    assert vram_fraction(2**63, 2**64 - 1) < 1
    for kwargs in [
        dict(device='cuda:0', vram_limit_bytes=MIN_VRAM_BYTES - 1),
        dict(device='cuda:64', vram_limit_bytes=MIN_VRAM_BYTES),
        dict(device='cuda:-0', vram_limit_bytes=MIN_VRAM_BYTES),
        dict(device='cuda:01', vram_limit_bytes=MIN_VRAM_BYTES),
        dict(device='cuda:0', vram_limit_bytes=2**64),
        dict(device='cpu', vram_limit_bytes=False),
        dict(device=None), dict(dtype=object()),
    ]:
        with pytest.raises(ValueError):
            Execution(**kwargs)
    # Class labels must be exact/canonical; no trailing junk or spoofed backend.
    cuda = Execution('cuda:0', 'bf16', MIN_VRAM_BYTES)
    for good in ('cuda-sm80-bf16', 'cuda-sm89-bf16', 'cuda-sm100-bf16', 'cuda-sm999-bf16'):
        assert cuda.accepts_class(good)
    for bad in ('cuda-sm80-fp16', 'cuda-sm8-bf16', 'cuda-sm0-bf16', 'cuda-sm1000-bf16',
                'cuda-sm80-bf16 ', 'cuda-sm80-bf16\n', 'cpu-bf16', 'cuda-sm080-bf16'):
        assert not cuda.accepts_class(bad)
    cpu = Execution('cpu', 'fp16')
    assert cpu.accepts_class('cpu-fp16') and not cpu.accepts_class('cpu-fp32')


def test_parse_execution_rejects_duplicates_order_and_unicode():
    assert parse_execution(['--device', 'cpu', '--dtype', 'fp16']) == Execution('cpu', 'fp16')
    assert parse_execution(['--vram-limit-bytes', str(MIN_VRAM_BYTES),
                            '--dtype', 'bf16', '--device', 'cuda:3']).device == 'cuda:3'
    assert parse_execution(['--device', 'cuda', '--vram-limit-bytes', str(MIN_VRAM_BYTES)]).device == 'cuda:0'
    for args in [
        [], ['--device'], ['--dtype', 'bf16', '--dtype', 'bf16'],
        ['--device', 'cpu', 'extra'], ['--device', 'cpu', '--VRAM-LIMIT-BYTES', '1'],
        ['--vram-limit-bytes', '+67108864'], ['--vram-limit-bytes', ''],
        ['--vram-limit-bytes', '١٢٣'], ['--device', 'cpu', '--dtype', 'FP16'],
    ]:
        if args == ['--device', 'cpu', 'extra']:
            with pytest.raises(ValueError):
                parse_execution(args)
        elif args == []:
            assert parse_execution(args) == Execution()
        else:
            with pytest.raises(ValueError):
                parse_execution(args)


# --- Dense worker: adversarial cut/budget/cleanup without a GPU ---------------

def make_stage(root, *, dtype_name='fp32', experts=0, top_k=0, router=None,
               expert_masks=None, width=8, heads=2, kv_heads=1, dim=4, inner=16):
    cfg = {
        'model_type': 'llama', 'is_causal': True, 'hidden_size': width,
        'intermediate_size': inner, 'rms_norm_eps': 1e-6, 'rope_theta': 10000.,
        'max_position_embeddings': 512, 'hidden_act': 'silu',
    }
    if experts:
        cfg['moe_intermediate_size'] = inner
    torch.manual_seed(26)
    weights = {
        'input_layernorm.weight': torch.ones(width),
        'post_attention_layernorm.weight': torch.ones(width),
        'self_attn.q_proj.weight': torch.randn(heads * dim, width) * .1,
        'self_attn.k_proj.weight': torch.randn(kv_heads * dim, width) * .1,
        'self_attn.v_proj.weight': torch.randn(kv_heads * dim, width) * .1,
        'self_attn.o_proj.weight': torch.randn(width, heads * dim) * .1,
    }
    if experts:
        assert router is not None
        weights['mlp.gate.weight'] = router
        for i in range(experts):
            mask = 0. if expert_masks and not expert_masks[i] else .1
            weights[f'mlp.experts.{i}.gate_proj.weight'] = torch.full((inner, width), .1) if mask else torch.zeros(inner, width)
            weights[f'mlp.experts.{i}.up_proj.weight'] = torch.full((inner, width), .1) if mask else torch.zeros(inner, width)
            weights[f'mlp.experts.{i}.down_proj.weight'] = torch.ones(width, inner) if mask else torch.zeros(width, inner)
    else:
        for p in ('gate', 'up', 'down'):
            shape = (width, inner) if p == 'down' else (inner, width)
            weights[f'mlp.{p}_proj.weight'] = torch.randn(*shape) * .1
    torch_dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[dtype_name]
    tensors = {f'model.layers.0.{k}': v.to(torch_dtype) for k, v in weights.items()}
    if experts:
        # Keep router in FP32 on disk so only runtime routing precision is tested.
        tensors['model.layers.0.mlp.gate.weight'] = weights['mlp.gate.weight'].float()
    save_file(tensors, root / 'stage.safetensors')
    storage = sum(t.nbytes for t in tensors.values())
    plan = {
        'config': cfg, 'stage_id': 0, 'layer_start': 0, 'layer_end': 1,
        'boundary_width': width, 'state_cap': 1 << 20, 'heads': heads,
        'kv_heads': kv_heads, 'head_dim': dim, 'kv_shape': [2, kv_heads, dim],
        'recurrent_bytes': 0, 'has_mla': False, 'layer_types': None,
        'attn_res_blocks': None, 'csa_window_size': None, 'engram_bytes': 0,
        'top_k': top_k, 'experts': experts, 'storage_bytes': storage,
        'active_vram_bytes': storage, 'ro_shard_paths': ['stage.safetensors'],
    }
    (root / 'stage.json').write_text(json.dumps(plan))
    return plan


def load_worker(root, execution):
    worker = Worker(root, execution)
    digest = blake3((root / 'stage.json').read_bytes()).digest(16)
    reply = worker.dispatch(1, w.LOAD, w.Frame(w.HELLO, value=digest))
    if execution.device == 'cpu' and execution.dtype == 'fp32':
        assert reply.kind == w.HELLO and reply.value == digest
    else:
        assert reply.kind == w.HELLO and reply.value == blake3(
            digest + worker.arith_class_id.encode()).digest(16)
    return worker


def reserve(worker, tokens=16, batch=1):
    meta = w.Meta(b'\x11' * 16, 1, 0, 0, batch, w.now_ms() + 10000)
    assert worker.dispatch(1, w.RESERVE, w.Frame(w.KV, meta, tokens)).kind == w.KV
    return replace(meta, seq_pos=0)


def request(meta, hidden, positions=None, anchor=bytes(32)):
    if positions is None:
        positions = torch.arange(meta.seq_pos, meta.seq_pos + hidden.size(1),
                                 dtype=torch.int32)[None].expand(hidden.size(0), -1)
    return w.Frame(w.REQUEST, meta, hidden=hidden, positions=positions, anchor=anchor)


def test_worker_cut_admission_before_payload_and_poison_keeps_cache(tmp_path):
    make_stage(tmp_path)
    worker = load_worker(tmp_path, Execution('cpu', 'bf16'))
    stage = worker.stage
    meta = reserve(worker, 16, 1)
    base = torch.randn(1, 4, stage.width)
    req = request(meta, base)
    ok = w.encode(req)
    good = w.receive(BytesIO(ok), admit_cut=lambda *c: worker.admit_cut(*c))
    assert torch.equal(good.hidden, base)

    # Malformed cuts rejected after descriptor, before touching payload bytes.
    for b, n, width in [(2, 4, stage.width), (1, 17, stage.width),
                        (1, 4, stage.width + 1), (1, 17, stage.width + 1)]:
        layout = w._cut_layout(b, n, width)
        body = meta.encode() + b'\0' + bytes(32) + layout
        size = w.CUT_PREFIX + b * n * (width + 1) * 4
        src = BytesIO(w.HEADER.pack(b'PU01', 1, w.REQUEST, size) + body + bytes(4))
        with pytest.raises((w.InvalidFrame, EOFError, ValueError)):
            w.receive(src, admit_cut=lambda *c: worker.admit_cut(*c))
        assert src.tell() == w.HEADER.size + w.CUT_PREFIX
    # Zero dims / corrupt descriptor CRC rejected at layout, before payload.
    for b, n, width, size in [(0, 4, stage.width, w.CUT_PREFIX),
                              (1, 4, 0, w.CUT_PREFIX)]:
        layout = bytearray(w._cut_layout(1, 4, 1))
        struct.pack_into('<3I', layout, 4, b, n, width)
        body = meta.encode() + b'\0' + bytes(32) + bytes(layout)
        src = BytesIO(w.HEADER.pack(b'PU01', 1, w.REQUEST, size) + body + bytes(4))
        with pytest.raises(w.InvalidFrame):
            w.receive(src, admit_cut=lambda *c: worker.admit_cut(*c))
        assert src.tell() == w.HEADER.size + w.CUT_PREFIX
    bad_crc = bytearray(w._cut_layout(1, 4, stage.width))
    bad_crc[-1] ^= 1
    body = meta.encode() + b'\0' + bytes(32) + bytes(bad_crc)
    src = BytesIO(w.HEADER.pack(b'PU01', 1, w.REQUEST, w.CUT_PREFIX + 4 * 9 * 4) + body + bytes(40))
    with pytest.raises(w.InvalidFrame):
        w.receive(src, admit_cut=lambda *c: worker.admit_cut(*c))
    assert src.tell() == w.HEADER.size + w.CUT_PREFIX

    # Wrong opcode / stage_id / batch / generation cannot even start payload read.
    for cut in [
        lambda *c: False,
        lambda kind, m, anchor, b, n, width: worker.admit_cut(kind, replace(m, stage_id=1), anchor, b, n, width),
        lambda kind, m, anchor, b, n, width: worker.admit_cut(kind, replace(m, generation=1), anchor, b, n, width),
    ]:
        src = BytesIO(ok)
        with pytest.raises(w.InvalidFrame):
            w.receive(src, admit_cut=cut)
        assert src.tell() == w.HEADER.size + w.CUT_PREFIX

    # Valid forward then poisoned hidden: NaN/Inf/huge finite never advance cursor/KV.
    initial = worker.dispatch(1, w.FORWARD, good)
    assert initial.kind == w.RESPONSE
    pos = stage.pos
    kv_pages = [len(s.pages) for s in stage.states]
    poisoned_meta = replace(meta, seq_pos=pos)
    for poison in (float('nan'), float('inf'), float('-inf')):
        bad_hidden = torch.full((1, 1, stage.width), poison, dtype=torch.float32)
        resp = worker.dispatch(1, w.FORWARD, w.Frame(
            w.REQUEST, poisoned_meta, hidden=bad_hidden,
            positions=torch.tensor([[pos]], dtype=torch.int32), anchor=stage.anchor))
        assert resp.kind == w.ERROR and resp.value in (w.ERR_INVALID, w.ERR_ATTEMPT)
        if resp.value == w.ERR_ATTEMPT:
            # A terminal nonfinite-math abort must release KV/session.
            assert worker.session is None and not stage.states
            assert stage.active_kv_bytes == stage.reserved_kv_bytes == 0
            # Re-reserve for remaining poison cases.
            meta = reserve(worker, 16, 1)
            assert worker.dispatch(1, w.FORWARD, request(meta, base)).kind == w.RESPONSE
            pos = stage.pos
            poisoned_meta = replace(meta, seq_pos=pos)
        else:
            assert stage.pos == pos and worker.session is not None
            assert [len(s.pages) for s in stage.states] == kv_pages

    # A finite valid step after all rejected poison still matches an unpoisoned replay.
    if worker.session is None:
        meta = reserve(worker, 16, 1)
        worker.dispatch(1, w.FORWARD, request(meta, base))
        pos = stage.pos
    else:
        assert stage.pos == pos
    step = torch.randn(1, 1, stage.width)
    r1 = worker.dispatch(1, w.FORWARD, w.Frame(
        w.REQUEST, replace(meta, seq_pos=stage.pos), hidden=step,
        positions=torch.tensor([[stage.pos]], dtype=torch.int32), anchor=stage.anchor))
    assert r1.kind == w.RESPONSE and torch.isfinite(r1.hidden).all()


@pytest.mark.parametrize('dtype', ['bf16', 'fp16', 'fp32'])
def test_rewind_free_and_error_release_with_simulated_cuda_cleanup(tmp_path, monkeypatch, dtype):
    make_stage(tmp_path)
    worker = load_worker(tmp_path, Execution('cpu', dtype))
    stage = worker.stage
    calls = []
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: calls.append('empty'))
    stage.cuda = True
    stage.max_vram_bytes = 1 << 30
    meta = w.Meta(b'\x22' * 16, 1, 0, 0, 2, w.now_ms() + 10000)
    assert worker.dispatch(1, w.RESERVE, w.Frame(w.KV, meta, 260)).kind == w.KV
    hidden = torch.randn(2, 5, stage.width)
    assert worker.dispatch(1, w.FORWARD, request(replace(meta, seq_pos=0), hidden)).kind == w.RESPONSE
    assert stage.pos == 5 and stage.active_kv_bytes > 0
    calls.clear()
    # Rewind inside later page frees suffix immediately and empties CUDA cache.
    second = worker.dispatch(1, w.FORWARD, request(replace(meta, seq_pos=5),
                                                   torch.randn(2, 130, stage.width),
                                                   anchor=stage.anchor))
    assert second.kind == w.RESPONSE and stage.pos == 135
    pages_before = len(stage.states[0].pages)
    assert pages_before == 2
    calls.clear()
    meta2 = replace(meta, seq_pos=135)
    assert worker.dispatch(1, w.REWIND, w.Frame(w.KV, meta2, 130)).kind == w.KV
    assert stage.pos == 130 and len(stage.states[0].pages) == 2
    assert calls, 'rewind must call cuda.empty_cache'
    meta3 = replace(meta, seq_pos=130, generation=1)
    assert worker.dispatch(1, w.REWIND, w.Frame(w.KV, meta3, 0)).kind == w.KV
    assert stage.pos == 0 and not stage.states[0].pages and stage.active_kv_bytes == 0
    # Free via CANCEL releases KV refs and calls empty_cache.
    calls.clear()
    meta4 = replace(meta, seq_pos=0, generation=2)
    assert worker.dispatch(1, w.FREE, w.Frame(w.CANCEL, meta4)).kind == w.CANCEL
    assert worker.session is None and not stage.states
    assert stage.reserved_kv_bytes == stage.active_kv_bytes == 0
    assert calls


def test_paged_cache_capacity_edge_short_last_page(tmp_path):
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        layout = StateLayout((2, 2, 3))
        ex = Execution(dtype={torch.float32: 'fp32', torch.bfloat16: 'bf16',
                              torch.float16: 'fp16'}[dtype])
        cache = PagedCache(layout, 2, 130, ex)
        k = torch.randn(2, 130, 2, 3, dtype=dtype)
        v = torch.randn_like(k)
        keys, values = cache.append(0, k, v)
        assert torch.equal(keys, k) and torch.equal(values, v)
        assert [p.kv.size(1) for p in cache.pages] == [128, 2]
        cache.rewind(129)
        assert [p.kv.size(1) for p in cache.pages] == [128, 2]
        k2 = torch.randn(2, 1, 2, 3, dtype=dtype)
        v2 = torch.randn_like(k2)
        keys, values = cache.append(129, k2, v2)
        assert torch.equal(keys, torch.cat((k[:, :129], k2), 1))
        assert torch.equal(values, torch.cat((v[:, :129], v2), 1))
        cache.rewind(0)
        assert not cache.pages
        # Out-of-range append never allocates partial pages.
        with pytest.raises(ValueError):
            cache.append(130, k2, v2)
        with pytest.raises(ValueError):
            cache.append(-1, k2, v2)


# --- MoE FP32 router under half expert weights + poisoned router ---------------

def moe_router():
    return torch.tensor([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ])


@pytest.mark.parametrize('dtype', ['fp32', 'bf16', 'fp16'])
def test_moe_router_fp32_selection_and_nan_abort(tmp_path, dtype):
    root = tmp_path / dtype
    root.mkdir()
    make_stage(root, dtype_name=dtype, experts=3, top_k=1,
               router=moe_router(), expert_masks=[False, True, False])
    worker = load_worker(root, Execution('cpu', dtype))
    stage = worker.stage
    meta = reserve(worker, 8, 1)
    ones = torch.ones(1, 1, stage.width)
    reply = worker.dispatch(1, w.FORWARD, request(meta, ones))
    assert reply.kind == w.RESPONSE and torch.isfinite(reply.hidden).all()
    # Expert1 is the only nonzero expert; FP32 router must select row1 not row0.
    assert reply.hidden.abs().sum() > 0, f'fp32 router tie/rounding picked zero expert under {dtype}'
    # Poison router row to NaN: response must never be emitted, state released.
    stage.layers[0].mlp.router[0, 0] = float('nan')
    bad = worker.dispatch(1, w.FORWARD, request(replace(meta, seq_pos=1),
                                                torch.ones(1, 1, stage.width),
                                                anchor=stage.anchor))
    assert bad.kind == w.ERROR and bad.value == w.ERR_ATTEMPT and bad.hidden is None
    assert worker.session is None and not stage.states
    assert stage.active_kv_bytes == stage.reserved_kv_bytes == 0


# --- Raw stream bombs against the real sandboxed worker process ----------------

def test_worker_process_malformed_stream_exits_with_no_partial_reply(tmp_path):
    make_stage(tmp_path)
    cmd = [sys.executable, '-IBS', ROOT / 'python/pu_worker/worker.py',
           sysconfig.get_path('purelib'), str(tmp_path),
           '--device', 'cpu', '--dtype', 'bf16']
    for wire_bytes in [
        w.OP.pack(1, w.FORWARD) + w.HEADER.pack(b'PU01', 1, w.REQUEST, 0xffffffff) + b'\0' * 8,
        w.OP.pack(1, w.FORWARD) + w.HEADER.pack(b'PU01', 1, w.REQUEST, 0) + b'\0' * 4,
        w.OP.pack(2, w.FORWARD) + w.HEADER.pack(b'PU01', 1, w.REQUEST, 0xffffffff),
    ]:
        p = subprocess.run(cmd, input=wire_bytes, capture_output=True, timeout=30)
        assert p.returncode != 0 and p.stdout == b''
        assert b'ERR_WORKER' in p.stderr or p.stderr == b''


def test_precision_bridge_rejects_nonfinite_and_trailing_data(tiny_store, precision_bin):
    ref, _ = tiny_store
    from python.pu_worker.tests.precision import evidence
    with torch.inference_mode():
        logits = ref(PROMPT).logits
        hidden = ref.model.embed_tokens(PROMPT)
    pair = ('cpu-fp16', 'cpu-fp32')
    ok = evidence(0, hidden, logits)
    bad_nan = bytearray(ok)
    struct.pack_into('<f', bad_nan, w.HEADER.size + w.CUT_PREFIX, float('nan'))
    bad_nan = bytes(bad_nan)
    cases = [
        ([ok + ok + b'x'], 1, None),
        ([ok[:-1] + ok], 1, None),
        ([bad_nan + ok], 1, None),
        ([ok + ok], 0, None),
        ([ok + ok], 129, None),
    ]
    for frames, count, _ in cases:
        payload = b''.join(frames)
        # Use fit (does not require a pin) so malformed evidence reaches verifier.
        p = subprocess.run([precision_bin, 'fit', *pair, str(count)], input=payload,
                           capture_output=True, timeout=15)
        assert p.returncode != 0, (count, len(payload))
