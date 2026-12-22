"""Issue 26: real split workers, mixed precision and bounded CUDA admission."""

from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys
import sysconfig
from types import SimpleNamespace

from blake3 import blake3
import pytest
from safetensors.torch import save_file
import torch

from python.pu_worker import AttemptFailed, Rejected, SplitModel, wire as w
from python.pu_worker.execution import Execution, MIN_VRAM_BYTES, vram_fraction
from python.pu_worker.model import PagedCache, RoutedMLP, StateLayout, grouped_attention
from python.pu_worker.probe import probe
from python.pu_worker.tests.precision import (MeasuredSplit, calibrate, evidence, measure,
                                              reference_class, run_verifier)
from python.pu_worker.tests.test_split import ROOT, PROMPT, binaries, store
from python.pu_worker.worker import Worker, parse_execution

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires an NVIDIA CUDA device')
CPU_PINS = json.loads(Path(__file__).with_name('precision_pins.json').read_bytes())


@pytest.fixture(scope='module')
def verifier(binaries):
    subprocess.run(['cargo', 'build', '-p', 'pu-supervisor', '--example', 'precision'],
                   cwd=ROOT, check=True)
    return binaries / 'examples/precision'


def test_verifier_requires_pinned_pair_and_rejects_unchanged_greedy(verifier, store):
    ref, _ = store
    with torch.inference_mode():
        logits = ref(PROMPT).logits
        hidden = ref.model.embed_tokens(PROMPT)
    honest = evidence(0, hidden, logits)
    pair = ('cpu-bf16', 'cpu-fp32')
    pin = CPU_PINS['/'.join(pair)]
    samples = [honest + honest]
    assert run_verifier(verifier, 'verify', pair, samples, pin).returncode == 0
    for wrong in [None, CPU_PINS['cpu-fp16/cpu-fp32'], pin | {'limits': [1, 1, 1, 0, 1]}]:
        result = run_verifier(verifier, 'verify', pair, samples, wrong)
        assert result.returncode != 0 and b'calibration' in result.stderr
    for wrong in [('cuda-sm89-bf16', 'cuda-sm89-fp32'), ('cpu-bf16', 'cuda-sm90-fp32')]:
        result = run_verifier(verifier, 'verify', wrong, samples, pin)
        assert result.returncode != 0 and b'calibration mismatch' in result.stderr
    altered = logits.clone()
    altered[0, 0, logits[0, 0].argmin()] -= 2 * pin['limits'][0]
    assert torch.equal(logits.argmax(-1), altered.argmax(-1))
    result = run_verifier(verifier, 'verify', pair, [evidence(0, hidden, altered) + honest], pin)
    assert result.returncode != 0 and b'AbsoluteError' in result.stderr


@torch.inference_mode()
def check_split(store, verifier, dtype, device, profile, **options):
    ref, args = store
    worker_groups = []
    if device != 'cpu':
        # The HF reference uses the first visible CUDA ordinal. The supervisor
        # takes a Linux device minor, which need not be that ordinal.
        ref = deepcopy(ref).to('cuda:0')
    pair = (profile, reference_class(ref))
    # Freeze the local pin before starting either held-out worker. Never use
    # CUDA results from a different SM, CPU limits, or the acceptance prompt.
    with MeasuredSplit(**args, device=device, dtype=dtype, **options) as local:
        assert local.arith_class_id == profile
        fitted = calibrate(verifier, local, ref)
    pins = [fitted]
    if device == 'cpu':
        # A regression cannot widen its own CPU acceptance bounds by also
        # affecting the calibration run. Both independent gates must pass.
        pins.append(CPU_PINS['/'.join(pair)])
    with MeasuredSplit(**args, device=device, dtype=dtype, **options) as client:
        assert len(set(client.pids)) == 2
        assert client.arith_class_id == profile
        for pid in client.pids:
            assert resource.prlimit(pid, resource.RLIMIT_DATA) == (4 << 30,) * 2
            if device == 'cpu':
                assert resource.prlimit(pid, resource.RLIMIT_AS) == (4 << 30,) * 2
            else:
                assert resource.prlimit(pid, resource.RLIMIT_AS) == (64 << 40,) * 2
                membership = Path(f'/proc/{pid}/cgroup').read_text().splitlines()
                group = next(line[4:] for line in membership if line.startswith('0::/'))
                path = Path('/sys/fs/cgroup', group)
                worker_groups.append(path)
                assert 0 < int((path / 'memory.max').read_text()) <= 4 << 30
                assert str(pid) in (path / 'cgroup.procs').read_text().splitlines()
                mask = b'CUDA_VISIBLE_DEVICES=' + visible_uuid().encode('ascii')
                assert mask in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
        client.reserve(14)
        prefix = ids = PROMPT
        replay, samples = [], []
        for _ in range(9):
            actual, sample = measure(client, ref, prefix, ids)
            samples.append(sample)
            replay.append((ids, actual, client.snapshot(actual)))
            ids = actual[:, -1].argmax(-1, keepdim=True)
            prefix = torch.cat((prefix, ids), 1)
        for pin in pins:
            result = run_verifier(verifier, 'verify', pair, samples, pin)
            assert result.returncode == 0, result.stderr
        # Replay the cached suffix, then rebuild from the same prefill and
        # all eight original inputs. Compare every measured FP32 bit and anchor.
        for position, calls in [(PROMPT.size(1), replay[1:]), (0, replay)]:
            client.rewind(position)
            for ids, logits, snapshot in calls:
                actual = client.forward(ids)
                assert torch.equal(actual, logits)
                assert client.anchors[client.pos] == snapshot[2]
                assert client.snapshot(actual) == snapshot
        client.free()
        assert (client.active_sessions, client.free_acks) == (0, 3)
    assert all(not Path(f'/proc/{pid}').exists() for pid in client.pids)
    if device != 'cpu':
        assert len(set(worker_groups)) == 2 and all(not path.exists() for path in worker_groups)


@pytest.mark.parametrize('dtype', ['bf16', 'fp16', 'fp32'])
def test_cpu_split_precision_and_exact_replay(store, verifier, dtype):
    check_split(store, verifier, dtype, 'cpu', f'cpu-{dtype}')


def visible_uuid():
    return 'GPU-' + str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-').lower()


@CUDA
@pytest.mark.parametrize('dtype', ['bf16', 'fp16'])
def test_cuda_split_precision_and_exact_replay(store, verifier, dtype):
    major, minor = torch.cuda.get_device_capability(0)
    cards = []
    for record in Path('/proc/driver/nvidia/gpus').glob('*/information'):
        fields = dict(line.split(':', 1) for line in record.read_text().splitlines() if ':' in line)
        if fields['GPU UUID'].strip().lower() == visible_uuid().lower():
            cards.append(int(fields['Device Minor']))
    assert len(cards) == 1
    check_split(store, verifier, dtype, f'cuda:{cards[0]}', f'cuda-sm{major}{minor}-{dtype}',
                vram_limit_bytes=512 << 20)


def test_router_selection_and_softmax_keep_fp32_under_bf16():
    # Rounding the first two logits to BF16 would make the picks ambiguous.
    router = torch.tensor([[1., 0.], [1.001, 0.], [.75, 0.]])

    def take(key, *shape):
        return router if key == 'mlp.gate.weight' else torch.ones(shape, dtype=torch.bfloat16)

    mlp = RoutedMLP(take, 2, 5, 3, 2)
    rows = torch.tensor([[1., 2.]], dtype=torch.bfloat16)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        weights, ids = mlp.route(rows)
        assert weights.dtype == torch.float32
        assert ids.tolist() == [[1, 0]]
        assert torch.equal(weights, torch.tensor([[1.001, 1.]]).softmax(-1))
        assert torch.isfinite(mlp(rows.unsqueeze(0))).all()
    router[0, 0] = float('nan')
    with pytest.raises(ValueError):
        mlp.route(rows)


@pytest.mark.parametrize('cap,total', [(0, 1 << 30), (-1, 1 << 30), (1, 1 << 30),
                                      (MIN_VRAM_BYTES - 1, 1 << 30), (1 << 31, 1 << 30),
                                      (MIN_VRAM_BYTES, 0), (True, 1 << 30), (1.0, 1 << 30)])
def test_invalid_fraction(cap, total):
    with pytest.raises(ValueError):
        vram_fraction(cap, total)


def test_fraction_and_index_admission(monkeypatch):
    assert vram_fraction(MIN_VRAM_BYTES, MIN_VRAM_BYTES) == 1.0
    assert vram_fraction(MIN_VRAM_BYTES, 2 * MIN_VRAM_BYTES) == .5
    policy = Execution('cuda', 'bf16', MIN_VRAM_BYTES)
    assert parse_execution(policy.arguments()) == policy
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='ERR_GPU_UNAVAILABLE'):
        policy.initialize()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    with pytest.raises(RuntimeError, match='ERR_GPU_UNAVAILABLE'):
        replace(policy, device='cuda:1').initialize()


def test_probe_and_stage_verify_single_masked_uuid_before_allocating(monkeypatch, tmp_path):
    expected = 'GPU-01020304-0506-0708-090a-0b0c0d0e0f10'
    args = Execution('cuda:0', 'fp16', MIN_VRAM_BYTES).arguments()
    for mask in ('', '7', 'GPU-0102', expected + ',0'):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
        with pytest.raises(ValueError, match='ERR_GPU_UNAVAILABLE'):
            parse_execution(args, sandboxed=True).initialize()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', expected)
    policy = parse_execution(args, sandboxed=True)
    props = SimpleNamespace(uuid=expected[4:], major=9, minor=0, total_memory=2 * MIN_VRAM_BYTES)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda idx: props)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda idx: pytest.fail('selected wrong card'))
    request = w.OP.pack(1, 1) + w.encode(w.Frame(w.HELLO, value=b'pu-cuda-probe-v1'))
    for count, uuid in [(2, expected), (1, 'GPU-ffffffff-0506-0708-090a-0b0c0d0e0f10'), (1, None)]:
        props.uuid = uuid
        monkeypatch.setattr(torch.cuda, 'device_count', lambda: count)
        with pytest.raises(RuntimeError, match='ERR_GPU_UNAVAILABLE'):
            Worker(tmp_path, policy)
        output = BytesIO()
        with pytest.raises(RuntimeError, match='ERR_GPU_UNAVAILABLE'):
            probe(BytesIO(request), output, policy)
        assert not output.getvalue()


def test_probe_process_with_no_visible_runtime_is_reaped():
    request = w.OP.pack(1, 1) + w.encode(w.Frame(w.HELLO, value=b'pu-cuda-probe-v1'))
    cmd = [sys.executable, '-IBS', ROOT / 'python/pu_worker/probe.py', sysconfig.get_path('purelib'),
           *Execution('cuda:0', 'bf16', MIN_VRAM_BYTES).arguments()]
    parent, child = socket.socketpair()
    with parent, child, subprocess.Popen(cmd, env={'CUDA_VISIBLE_DEVICES': ''}, stdin=child,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        child.close()
        parent.sendall(request)
        stdout, stderr = process.communicate(timeout=30)
        assert process.returncode != 0 and not stdout and b'ERR_GPU_UNAVAILABLE' in stderr
        parent.settimeout(1)
        assert parent.recv(1) == b''
        assert not Path(f'/proc/{process.pid}').exists()


def test_probe_rejects_enumerable_device_with_unusable_kernel(monkeypatch):
    request = w.OP.pack(1, 1) + w.encode(w.Frame(w.HELLO, value=b'pu-cuda-probe-v1'))
    output = BytesIO()
    monkeypatch.setattr(Execution, 'initialize', lambda self: 'cuda-sm90-fp16')

    def unusable(shape, *, device, dtype):
        assert device == 'cuda:0' and dtype == torch.float16
        raise RuntimeError('device access denied')

    monkeypatch.setattr(torch, 'ones', unusable)
    with pytest.raises(RuntimeError, match='device access denied'):
        probe(BytesIO(request), output, Execution('cuda:0', 'fp16', MIN_VRAM_BYTES))
    assert not output.getvalue()


def test_cuda_configuration_precedes_allocation(monkeypatch):
    calls = []
    props = SimpleNamespace(total_memory=4 * MIN_VRAM_BYTES, major=10, minor=0)
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2,
                           get_device_properties=lambda idx: props,
                           set_device=lambda idx: calls.append(idx),
                           set_per_process_memory_fraction=lambda ratio, device: calls.append((ratio, device)))
    matmul, cudnn = SimpleNamespace(), SimpleNamespace()
    backends = SimpleNamespace(cuda=SimpleNamespace(matmul=matmul), cudnn=cudnn)
    runtime = SimpleNamespace(cuda=cuda, backends=backends,
                              use_deterministic_algorithms=lambda on, warn_only: calls.append((on, warn_only)))
    monkeypatch.setattr('python.pu_worker.execution.torch', runtime)
    with pytest.raises(ValueError):
        Execution('cuda:1', 'bf16', props.total_memory + 1).initialize()
    assert not calls
    assert Execution('cuda:1', 'bf16', MIN_VRAM_BYTES).initialize() == 'cuda-sm100-bf16'
    assert calls == [1, (.25, 1), (True, False)]
    assert not matmul.allow_tf32 and not cudnn.allow_tf32
    assert cudnn.deterministic and not cudnn.benchmark
    props.uuid = '01020304-0506-0708-090a-0b0c0d0e0f10'
    cuda.device_count = lambda: 1
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-' + props.uuid)
    masked = parse_execution(Execution('cuda:0', 'fp16', MIN_VRAM_BYTES).arguments(), sandboxed=True)
    assert masked.initialize() == 'cuda-sm100-fp16'
    assert calls[-3:] == [0, (.25, 0), (True, False)]


@pytest.mark.parametrize('kwargs', [dict(device='cuda:0'), dict(device='cuda:64', vram_limit_bytes=1 << 30),
                                    dict(device='cuda:-1'), dict(device='cpu', vram_limit_bytes=0),
                                    dict(dtype='fp8'), dict(device='cuda:0', vram_limit_bytes=True)])
def test_invalid_client_policy_never_spawns(monkeypatch, kwargs):
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('unexpected child'))
    with pytest.raises(Rejected) as error:
        SplitModel('manifest', 'config', 1, **kwargs)
    assert error.value.code == w.ERR_INVALID


def test_cli_fail_closed_on_verified_store(store):
    _, args = store
    command = [args['supervisor'], args['manifest'], args['config'], '2', sys.executable,
               ROOT / 'python/pu_worker', sysconfig.get_path('purelib')]
    invalid = ['--device cuda:0', '--device cuda:99 --vram-limit-bytes 67108864', '--dtype fp8',
               '--device cuda:0 --vram-limit-bytes 0', '--device cuda:0 --vram-limit-bytes -1',
               '--device cpu --vram-limit-bytes 67108864']
    if not torch.cuda.is_available():
        invalid.append('--device cuda:0 --vram-limit-bytes 67108864')
        with pytest.raises(AttemptFailed):
            SplitModel(**args, device='cuda:0', vram_limit_bytes=MIN_VRAM_BYTES)
        p = subprocess.run([sys.executable, '-IBS', ROOT / 'python/pu_worker/worker.py',
                            sysconfig.get_path('purelib'), '.', *invalid[-1].split()],
                           stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
        assert p.returncode != 0 and p.stdout == b'' and b'ERR_WORKER' in p.stderr
    for flags in invalid:
        p = subprocess.run(command + flags.split(), stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=30)
        assert p.returncode == 1 and p.stdout == b'' and p.stderr == b'ERR_SUPERVISOR\n'


def test_paged_cache_releases_suffix_and_overwrites_partial_page():
    layout = StateLayout((2, 3, 4))
    cache = PagedCache(layout, 2, 300, Execution(dtype='bf16'))
    k, v = torch.randn(2, 2, 270, 3, 4, dtype=torch.bfloat16).unbind()
    cache.append(0, k[:, :100], v[:, :100])
    keys, values = cache.append(100, k[:, 100:], v[:, 100:])
    assert torch.equal(keys, k) and torch.equal(values, v)
    assert len(cache.pages) == 3
    cache.rewind(125)
    assert len(cache.pages) == 1
    keys, values = cache.append(125, v[:, 125:], k[:, 125:])
    assert torch.equal(keys[:, :125], k[:, :125]) and torch.equal(values[:, 125:], k[:, 125:])
    cache.rewind(0)
    assert not cache.pages


@pytest.fixture
def stage_dir(store, tmp_path):
    ref, _ = store
    tensors = {k: v for k, v in ref.state_dict().items() if k.startswith('model.layers.0.')}
    save_file(tensors, tmp_path / 'stage.safetensors')
    cfg = ref.config
    storage = sum(t.nbytes for t in tensors.values())
    plan = dict(config=cfg.to_dict() | {'rope_theta': 10000.}, stage_id=0, layer_start=0,
                layer_end=1, boundary_width=cfg.hidden_size, state_cap=256 << 20,
                heads=cfg.num_attention_heads, kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim, kv_shape=[2, cfg.num_key_value_heads, cfg.head_dim],
                recurrent_bytes=0, has_mla=False, layer_types=None, attn_res_blocks=None,
                csa_window_size=None, engram_bytes=0, top_k=0, experts=0,
                storage_bytes=storage, active_vram_bytes=storage, ro_shard_paths=['stage.safetensors'])
    for name in ['rope_scaling', 'rope_parameters']:
        plan['config'].pop(name, None)
    (tmp_path / 'stage.json').write_text(json.dumps(plan))
    return tmp_path


def load_worker(root, execution):
    worker = Worker(root, execution)
    digest = blake3((root / 'stage.json').read_bytes()).digest(16)
    assert worker.dispatch(1, w.LOAD, w.Frame(w.HELLO, value=digest)).kind == w.HELLO
    return worker


def reserve(worker, nonce=1):
    meta = w.Meta(bytes([nonce]) * 16, 1, 0, 0, 1, w.now_ms() + 10000)
    assert worker.dispatch(1, w.RESERVE, w.Frame(w.KV, meta, 16)).kind == w.KV
    return w.Frame(w.REQUEST, replace(meta, seq_pos=0), hidden=torch.ones(1, 4, worker.stage.width),
                   positions=torch.arange(4, dtype=torch.int32).view(1, 4))


@pytest.mark.parametrize('poison', [float('inf'), float('-inf'), float('nan')])
@torch.inference_mode()
def test_nonfinite_response_aborts_and_releases(stage_dir, poison):
    worker = load_worker(stage_dir, Execution(dtype='bf16'))
    req = reserve(worker)
    stage = worker.stage
    assert stage.reserved_kv_bytes > 0 and stage.active_kv_bytes == 0
    assert worker.dispatch(1, w.FORWARD, req).kind == w.RESPONSE
    assert stage.active_kv_bytes == stage.reserved_kv_bytes // 4
    m = replace(req.meta, seq_pos=4)
    assert worker.dispatch(1, w.REWIND, w.Frame(w.KV, m, 0)).kind == w.KV
    assert stage.active_kv_bytes == 0 and not stage.states[0].pages
    stage.layers[0].mlp.down.fill_(poison)
    result = worker.dispatch(1, w.FORWARD, replace(req, meta=replace(req.meta, generation=1)))
    assert result.kind == w.ERROR and result.value == w.ERR_ATTEMPT and result.hidden is None
    assert not stage.states and worker.session is None
    assert stage.active_kv_bytes == stage.reserved_kv_bytes == 0


@pytest.mark.parametrize('kv_heads', [1, 2, 4])
@pytest.mark.parametrize('length', [1, 5])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_grouped_attention_matches_sdpa_without_expanding_or_mutating_kv(kv_heads, length, dtype):
    rng = torch.Generator().manual_seed(26)
    q = torch.randn(2, length, 4, 18, generator=rng, dtype=dtype).transpose(1, 2)
    cache = torch.randn(2, 137, 2, kv_heads, 18, generator=rng, dtype=dtype)
    before = cache.clone()
    k, v = cache.unbind(2)
    mask = None if length == 1 else torch.arange(137) <= torch.arange(137-length, 137)[:, None]
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float().transpose(1, 2), v.float().transpose(1, 2),
        attn_mask=mask, enable_gqa=kv_heads != 4)
    actual = grouped_attention(q, k, v, mask)
    assert actual.dtype == dtype and torch.equal(cache, before)
    torch.testing.assert_close(actual.float(), expected, atol=4 * torch.finfo(dtype).eps, rtol=0)


@pytest.fixture
def long_stage(stage_dir):
    # Non-tile-aligned head width, 96 KV pages, one query. This shape exposed
    # the original SDPA math fallback's four live FP32 prefix temporaries.
    d, inner, end = 510, 1024, 12288
    plan = json.loads((stage_dir / 'stage.json').read_text())
    plan['config'].update(hidden_size=d, intermediate_size=inner, max_position_embeddings=end)
    weights = {f'self_attn.{p}_proj.weight': torch.eye(d) for p in 'qkvo'}
    for p in ['gate', 'up', 'down']:
        weights[f'mlp.{p}_proj.weight'] = torch.zeros((d, inner) if p == 'down' else (inner, d))
    weights['input_layernorm.weight'] = torch.ones(d)
    weights['post_attention_layernorm.weight'] = torch.ones(d)
    size = sum(t.nbytes for t in weights.values())
    plan.update(heads=1, kv_heads=1, head_dim=d, kv_shape=[2, 1, d], boundary_width=d,
                storage_bytes=size, active_vram_bytes=size)
    save_file({'model.layers.0.' + k: v for k, v in weights.items()}, stage_dir / 'stage.safetensors')
    (stage_dir / 'stage.json').write_text(json.dumps(plan))
    return stage_dir


def long_decode(worker):
    stage = worker.stage
    end = stage.context
    meta = w.Meta(bytes(16), 1, 0, 0, 1, w.now_ms() + 30000)
    assert worker.dispatch(1, w.RESERVE, w.Frame(w.KV, meta, end)).kind == w.KV
    rows = torch.ones(1, end-1, 1, stage.width, dtype=stage.dtype, device=stage.device)
    stage.states[0].append(0, rows, rows)
    for _ in range(end-1):
        stage.advance(bytes(32))
    return w.Frame(w.REQUEST, replace(meta, seq_pos=end-1), hidden=torch.ones(1, 1, stage.width),
                   positions=torch.tensor([[end-1]], dtype=torch.int32))


@torch.inference_mode()
def test_long_decode_rejected_with_nonzero_headroom_before_payload(long_stage, monkeypatch):
    worker = load_worker(long_stage, Execution(dtype='fp16'))
    req = long_decode(worker)
    stage = worker.stage
    monkeypatch.setattr(stage, 'cuda', True)
    encoded = w.encode(req)
    need = stage.forward_bytes(1, 1)
    # The same descriptor is valid at the calculated bound, not stale or malformed.
    stage.max_vram_bytes = need
    assert w.receive(BytesIO(encoded), admit_cut=worker.admit_cut).kind == w.REQUEST
    monkeypatch.setattr(torch, 'frombuffer', lambda *a, **kw: pytest.fail('materialized cut'))
    for cap in [80 << 20, 120 << 20, need-1]:
        stage.max_vram_bytes = cap
        assert cap - stage.weight_bytes - stage.reserved_kv_bytes > 50_323_344
        source = BytesIO(encoded)
        with pytest.raises(w.InvalidFrame):
            w.receive(source, admit_cut=worker.admit_cut)
        assert source.tell() == w.HEADER.size + w.CUT_PREFIX


@torch.inference_mode()
def cuda_peak(root):
    worker = load_worker(root, Execution('cuda:0', 'fp16', 256 << 20))
    request = long_decode(worker)
    bound = worker.stage.forward_bytes(1, 1)
    assert worker.stage.fits_forward(*request.hidden.shape)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    reply = worker.dispatch(1, w.FORWARD, request)
    assert reply.kind == w.RESPONSE and torch.isfinite(reply.hidden).all()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    assert before < peak <= bound <= worker.stage.max_vram_bytes
    worker.release()


@CUDA
def test_cuda_long_prefix_peak_within_preflight(long_stage):
    script = ('from python.pu_worker.tests.test_gpu_and_dtype import cuda_peak, Path, sys; '
              'cuda_peak(Path(sys.argv[1]))')
    subprocess.run([sys.executable, '-c', script, long_stage], cwd=ROOT, check=True, timeout=60,
                   env=os.environ | {'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'CUBLASLT_WORKSPACE_SIZE': '4096',
                                     'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})


def test_cuda_budget_includes_weights_kv_and_workspace(stage_dir, monkeypatch):
    worker = load_worker(stage_dir, Execution(dtype='bf16'))
    stage = worker.stage
    assert stage.weight_bytes < stage.storage_bytes == stage.active_vram_bytes
    size = stage.layers[0].layout.size(1, 16, torch.bfloat16)
    monkeypatch.setattr(stage, 'cuda', True)
    stage.max_vram_bytes = stage.weight_bytes + size - 1
    assert not stage.reserve(1, 16)
    stage.max_vram_bytes += 1
    request = reserve(worker)
    source = BytesIO(w.encode(request))
    with pytest.raises(w.InvalidFrame):
        w.receive(source, admit_cut=worker.admit_cut)
    assert source.tell() == w.HEADER.size + w.CUT_PREFIX
    assert stage.active_kv_bytes == 0 and not stage.states[0].pages


def test_descriptor_and_budget_rejected_before_tensor_creation(stage_dir, monkeypatch):
    worker = load_worker(stage_dir, Execution())
    worker.stage.max_bytes = 1
    monkeypatch.setattr(torch, 'empty', lambda *a, **kw: pytest.fail('allocated KV'))
    assert not worker.stage.reserve(1, 16)
    worker.stage.max_bytes = 256 << 20
    request = reserve(worker)
    encoded = w.encode(request)
    monkeypatch.setattr(torch, 'frombuffer', lambda *a, **kw: pytest.fail('materialized cut'))
    with pytest.raises(EOFError):
        w.receive(BytesIO(encoded[:-1]), admit_cut=worker.admit_cut)
    worker.stage.capacity = 3
    source = BytesIO(encoded)
    with pytest.raises(w.InvalidFrame):
        w.receive(source, admit_cut=worker.admit_cut)
    assert source.tell() == w.HEADER.size + w.CUT_PREFIX


@torch.inference_mode()
def cuda_lifetime(root):
    # Run in a private process: the CUDA allocator fraction and deterministic
    # algorithm flags belong to one worker, not the pytest process.
    worker = load_worker(root, Execution('cuda:0', 'fp16', 256 << 20))
    assert not torch.backends.cuda.matmul.allow_tf32
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert torch.are_deterministic_algorithms_enabled()
    for nonce in (1, 2, 3):
        baseline = torch.cuda.memory_allocated()
        request = reserve(worker, nonce)
        assert worker.dispatch(1, w.FORWARD, request).kind == w.RESPONSE
        assert baseline < torch.cuda.memory_allocated() <= 256 << 20
        if nonce == 3:
            worker.release()  # EOF / cancellation
        else:
            cancel = w.Frame(w.CANCEL, replace(request.meta, seq_pos=4))
            assert worker.dispatch(1, w.FREE, cancel).kind == w.CANCEL
        if nonce > 1:  # first forward initializes the persistent cuBLAS workspace
            assert torch.cuda.memory_allocated() == baseline
        assert worker.stage.active_kv_bytes == worker.stage.reserved_kv_bytes == 0
    with pytest.raises(torch.cuda.OutOfMemoryError):
        torch.empty(257 << 20, dtype=torch.uint8, device='cuda:0')


@CUDA
def test_cuda_real_allocator_and_kv_release(stage_dir):
    script = ('from python.pu_worker.tests.test_gpu_and_dtype import cuda_lifetime, Path, sys; '
              'cuda_lifetime(Path(sys.argv[1]))')
    subprocess.run([sys.executable, '-c', script, stage_dir], cwd=ROOT, check=True, timeout=60,
                   env=os.environ | {'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                                     'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
