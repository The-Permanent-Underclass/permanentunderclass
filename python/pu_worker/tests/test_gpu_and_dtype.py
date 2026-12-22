"""Issue 26: real split workers, mixed precision and bounded CUDA admission."""

from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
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
from python.pu_worker.model import PagedCache, RoutedMLP, StateLayout
from python.pu_worker.tests.test_split import ROOT, PROMPT, binaries, store
from python.pu_worker.worker import Worker, parse_execution

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires an NVIDIA CUDA device')
# Local class-pair pins for the seeded FP32 checkpoint. Measure the same
# full-vector and per-row rank residuals as pu-verify, not only the argmax.
LIMITS = {'fp32': (1e-4, 1e-5, 1e-8, 32),
          'bf16': (0.006, 0.009, 4e-5, 16),
          'fp16': (0.001, 0.0015, 1.2e-6, 26)}


def check_logits(actual, reference, dtype):
    assert actual.dtype == torch.float32 and torch.isfinite(actual).all()
    assert torch.equal(actual.argmax(-1), reference.argmax(-1))
    a, b = actual.double(), reference.double()
    absolute, relative, cosine, ranks = LIMITS[dtype]
    assert (a - b).abs().max() <= absolute
    assert (a - b).norm() <= relative * b.norm()
    assert 1 - torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0) <= cosine
    left, right = (x.argsort(dim=-1, descending=True, stable=True)[..., :32] for x in (a, b))
    assert (left == right).sum(-1).min() >= ranks


@torch.inference_mode()
def check_split(store, dtype, device, profile, **options):
    ref, args = store
    if device != 'cpu':
        ref = deepcopy(ref).to(device)
    with SplitModel(**args, device=device, dtype=dtype, **options) as client:
        assert len(set(client.pids)) == 2
        assert client.arith_class_id == profile
        client.reserve(14)
        prefix = ids = PROMPT
        replay = []
        for _ in range(9):
            expected = ref(prefix.to(device), use_cache=False).logits[:, -ids.size(1):].cpu()
            actual = client.forward(ids)
            check_logits(actual, expected, dtype)
            replay.append((ids, actual, client.anchors[client.pos]))
            ids = actual[:, -1].argmax(-1, keepdim=True)
            prefix = torch.cat((prefix, ids), 1)
        client.rewind(PROMPT.size(1))
        for ids, logits, anchor in replay[1:]:
            assert torch.equal(client.forward(ids), logits)
            assert client.anchors[client.pos] == anchor
        client.rewind(0)
        assert torch.equal(client.forward(PROMPT), replay[0][1])
        client.free()
        assert (client.active_sessions, client.free_acks) == (0, 3)
    assert all(not Path(f'/proc/{pid}').exists() for pid in client.pids)


@pytest.mark.parametrize('dtype', ['bf16', 'fp16', 'fp32'])
def test_cpu_split_precision_and_exact_replay(store, dtype):
    check_split(store, dtype, 'cpu', f'cpu-{dtype}')


@CUDA
@pytest.mark.parametrize('dtype', ['bf16', 'fp16'])
def test_cuda_split_precision_and_exact_replay(store, dtype):
    major, minor = torch.cuda.get_device_capability(0)
    check_split(store, dtype, 'cuda:0', f'cuda-sm{major}{minor}-{dtype}', vram_limit_bytes=512 << 20)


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
