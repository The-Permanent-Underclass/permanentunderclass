"""Compare the offline preflight to the real two-worker opset 1 reservation."""

import json
import platform
import subprocess
import sys

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

from python.pu_planner import Infeasible, InsufficientEvidence, load_fleet, load_model, plan
from python.pu_worker import Rejected, SplitModel, wire
from python.pu_worker.tests.test_split import binaries, llama_store, store


pytestmark = pytest.mark.skipif(
    sys.platform != 'linux' or sys.byteorder != 'little' or
    platform.machine() not in ('x86_64', 'aarch64', 'riscv64'),
    reason='requires the Linux pu-supervisor sandbox')


def planner_inputs(config, tmp_path, **options):
    shard = config.with_name('model.safetensors')
    with safe_open(shard, framework='pt') as archive:
        weights = dict.fromkeys(archive.keys(), shard.name)
    index = config.with_name('model.safetensors.index.json')
    index.write_text(json.dumps({'weight_map': weights}))
    fleet = tmp_path / 'fleet.json'
    fleet.write_text(json.dumps([dict(class_name='CPU', count=1, memory_bytes=8 << 30)]))
    return load_model(config, index, **options), load_fleet(fleet)


def split_variant(binaries, tmp_path, store, fields, *, routed=False):
    ref, original = store
    src, dest = tmp_path / 'variant', tmp_path / 'store'
    src.mkdir()
    config = src / 'config.json'
    saved = json.loads(original['config'].read_bytes())
    for alias in ('dtype', 'torch_dtype'):
        saved.pop(alias, None)
    config.write_text(json.dumps(saved | fields))
    tensors = ref.state_dict()
    if routed:
        for i in range(ref.config.num_hidden_layers):
            prefix = f'model.layers.{i}.mlp.'
            tensors[prefix + 'gate.weight'] = tensors[prefix + 'gate_proj.weight'][:2].clone()
            for p in ('gate', 'up', 'down'):
                suffix = f'{p}_proj.weight'
                weight = tensors.pop(prefix + suffix)
                tensors[prefix + 'experts.0.' + suffix] = weight
                tensors[prefix + 'experts.1.' + suffix] = weight.flip(0)
    save_file(tensors, src / 'model.safetensors')
    ranges = f"0-{original['split']},{original['split']}-{ref.config.num_hidden_layers}"
    run = subprocess.run([binaries / 'pu-shards', 'split', '--input', src, '--output', dest,
                          '--ranges', ranges], capture_output=True, text=True)
    args = dict(original, manifest=dest / 'manifest.json', config=config)
    return run, args


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_supervisor_cap_uses_manifest_even_with_storage_override(binaries, tmp_path, store, dtype):
    tokens = 300_000
    run, args = split_variant(binaries, tmp_path, store,
                              dict(torch_dtype=dtype, max_position_embeddings=tokens))
    run.check_returncode()
    manifest = json.loads(args['manifest'].read_bytes())
    row = manifest['kv_bytes_per_token_per_layer']
    assert row == (256 if dtype == 'float32' else 512)
    model, slots = planner_inputs(args['config'], tmp_path, weight_dtype='fp32', kv_dtype='fp8')
    kwargs = dict(profile='local-cpu', split=args['split'])
    with SplitModel(**args) as client:
        assert len(client.pids) == 2
        if dtype == 'float64':
            with pytest.raises(Rejected) as error:
                client.reserve(tokens)
            assert error.value.code == wire.ERR_CAP
            with pytest.raises(Infeasible, match='state cap'):
                plan(model, slots, ctx_len=tokens, **kwargs)
        # The same wider manifest still fits up to the two-chain boundary.
        limit = min(tokens, ((256 << 20) - 64) // (args['split'] * row + 64))
        client.reserve(limit)
        result = plan(model, slots, ctx_len=limit, **kwargs)
        assert result['evidence'] == 'cpu_preflight'
        for stage in result['stages']:
            assert stage['kv_bytes'] == args['split'] * limit * 256
            assert stage['supervisor_state_bytes'] == args['split'] * limit * row + 64 * (limit + 1)
        client.free()
        if limit < tokens:
            with pytest.raises(Rejected) as error:
                client.reserve(limit + 1)
            assert error.value.code == wire.ERR_CAP
            with pytest.raises(Infeasible, match='state cap'):
                plan(model, slots, ctx_len=limit + 1, **kwargs)


@pytest.mark.parametrize('variant', ['sampling', 'dense_router', 'routed'])
def test_router_must_match_inventory(binaries, tmp_path, store, variant):
    fields = dict(top_k=50)
    if variant != 'sampling':
        fields['router_top_k'] = 2
    if variant == 'routed':
        fields['num_routed_experts'] = 2
    run, args = split_variant(binaries, tmp_path, store, fields, routed=variant == 'routed')
    model, slots = planner_inputs(args['config'], tmp_path)
    kwargs = dict(profile='local-cpu', split=args['split'], ctx_len=8)
    assert model.top_k == fields.get('router_top_k')
    if variant == 'dense_router':
        assert run.returncode == 1 and 'invalid model config' in run.stderr
        assert not args['manifest'].exists()
        with pytest.raises(InsufficientEvidence):
            plan(model, slots, **kwargs)
        return
    run.check_returncode()
    result = plan(model, slots, **kwargs)
    assert result['evidence'] == 'cpu_preflight'
    with SplitModel(**args) as client:
        client.reserve(8)
        assert client.forward(torch.ones((1, 1), dtype=torch.long)).nbytes == result['logits_bytes']
        client.free()


@pytest.mark.parametrize('stage_dtype,client_dtype,half_bias', [
    pytest.param(torch.float16, torch.float32, False, id='stages-f16'),
    pytest.param(torch.float16, torch.float16, False, id='all-f16'),
    pytest.param(torch.float32, torch.float32, True, id='one-stage-bias-f16'),
    pytest.param(torch.bfloat16, torch.float16, False, id='stages-bf16'),
    pytest.param(torch.float32, torch.float16, False, id='client-f16'),
    pytest.param(torch.float32, torch.float32, False, id='all-f32'),
])
def test_native_storage_by_role(binaries, tmp_path, stage_dtype, client_dtype, half_bias):
    # Keep the same tied HF config and change the physical safetensors only.
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    src, dest = tmp_path / 'hf', tmp_path / 'store'
    cfg = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
                      max_position_embeddings=80, tie_word_embeddings=True)
    Qwen2ForCausalLM(cfg).half().save_pretrained(src)
    shard = src / 'model.safetensors'
    tensors = {name: t.to(stage_dtype if name.startswith('model.layers.') else client_dtype)
               for name, t in load_file(shard).items()}
    if half_bias:
        name = 'model.layers.2.self_attn.v_proj.bias'
        tensors[name] = tensors[name].half()
    save_file(tensors, shard, metadata={'format': 'pt'})
    manifest = dest / 'manifest.json'
    subprocess.run([binaries / 'pu-shards', 'split', '--input', src, '--output', dest,
                    '--ranges', '0-1,1-3'], check=True)
    subprocess.run([binaries / 'pu-shards', 'verify', '--manifest', manifest], check=True)

    config = src / 'config.json'
    model, slots = planner_inputs(config, tmp_path, weight_dtype='fp32')
    tokens, batch = cfg.max_position_embeddings, 2
    offline = plan(model, slots, ctx_len=tokens, batch_size=batch)
    assert offline['evidence'] == 'offline_estimate' and not offline['admitted']
    assert offline['model_summary']['total_weight_bytes'] == sum(t.nbytes for t in tensors.values())
    kwargs = dict(profile='local-cpu', split=1, ctx_len=tokens, batch_size=batch)
    if stage_dtype == torch.float16 or half_bias:
        with pytest.raises(InsufficientEvidence) as error:
            plan(model, slots, **kwargs)
        assert error.value.reason == 'insufficient_evidence'
        return

    result = plan(model, slots, **kwargs)
    assert result['evidence'] == 'cpu_preflight' and not result['admitted']
    with SplitModel(manifest, config, 1, supervisor=binaries / 'pu-supervisor') as client:
        assert len(set(client.pids)) == 2 and client.embed is client.head
        assert result['client_weight_bytes'] == client.embed.nbytes + client.norm.nbytes
        client.reserve(tokens, batch)
        logits = client.forward(torch.ones((batch, 1), dtype=torch.long))
        assert logits.dtype == torch.float32 and logits.nbytes == result['logits_bytes']
        client.free()
        assert (client.active_sessions, client.free_acks) == (0, 3)


@pytest.mark.parametrize('mixed', [False, True])
def test_cpu_preflight_matches_verified_split(binaries, tmp_path, mixed):
    ref, args = llama_store(binaries, tmp_path, is_causal=True)
    if mixed:
        src, dest = tmp_path / 'mixed', tmp_path / 'store'
        ref.config.save_pretrained(src)
        tensors = ref.bfloat16().state_dict()
        for i in (0, args['split']):
            name = f'model.layers.{i}.mlp.up_proj.weight'
            rows, cols = tensors[name].shape
            data = (torch.full((rows, cols // 2), 0xB1, dtype=torch.uint8) if i == 0
                    else tensors[name].to(torch.float8_e4m3fn))
            tensors[name] = data
            tensors[name + '_scale'] = torch.full((rows, cols // 32), 122, dtype=torch.uint8)
        save_file(tensors, src / 'model.safetensors')
        ranges = f"0-{args['split']},{args['split']}-{ref.config.num_hidden_layers}"
        subprocess.run([binaries / 'pu-shards', 'split', '--input', src, '--output', dest,
                        '--ranges', ranges], check=True)
        args.update(config=src / 'config.json', manifest=dest / 'manifest.json')
    model, slots = planner_inputs(args['config'], tmp_path, kv_dtype='fp8')
    tokens, batch = ref.config.max_position_embeddings, 2
    kwargs = dict(profile='local-cpu', split=args['split'], batch_size=batch)
    result = plan(model, slots, ctx_len=tokens, **kwargs)
    assert not result['admitted']
    assert result['cut_payload_bytes'] == wire.CUT_PREFIX + batch * (ref.config.hidden_size + 1) * 4
    assert result['supervisor_history_bytes'] == 64 * (tokens + 1)
    for stage in result['stages']:
        length = stage['layer_end'] - stage['layer_start']
        assert stage['kv_bytes'] == length * batch * tokens * 2 * ref.config.num_key_value_heads * ref.config.head_dim * 4
        assert stage['anchor_bytes'] == 32 * (tokens + 1)
        if mixed:
            assert stage['weight_bytes'] > 2 * stage['storage_bytes']
    with pytest.raises(Infeasible):
        plan(model, slots, ctx_len=tokens + 1, **kwargs)
    with SplitModel(**args) as client:
        assert result['client_weight_bytes'] == sum(t.nbytes for t in (client.embed, client.norm, client.head))
        with pytest.raises(Rejected):
            client.reserve(tokens + 1, batch)
        client.reserve(tokens, batch)
        logits = client.forward(torch.ones((batch, 1), dtype=torch.long))
        assert logits.nbytes == result['logits_bytes']
        client.free()
