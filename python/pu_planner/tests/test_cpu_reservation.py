"""Compare the offline preflight to the real two-worker opset 1 reservation."""

import json
import platform
import subprocess
import sys

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from python.pu_planner import Infeasible, load_fleet, load_model, plan
from python.pu_worker import Rejected, SplitModel, wire
from python.pu_worker.tests.test_split import binaries, llama_store


@pytest.mark.skipif(sys.platform != 'linux' or sys.byteorder != 'little' or
                    platform.machine() not in ('x86_64', 'aarch64', 'riscv64'),
                    reason='requires the Linux pu-supervisor sandbox')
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
    config = args['config']
    shard = config.with_name('model.safetensors')
    with safe_open(shard, framework='pt') as archive:
        weights = dict.fromkeys(archive.keys(), shard.name)
    index = config.with_name('model.safetensors.index.json')
    index.write_text(json.dumps({'weight_map': weights}))
    fleet = tmp_path / 'fleet.json'
    fleet.write_text(json.dumps([dict(class_name='CPU', count=1, memory_bytes=8 << 30)]))
    model = load_model(config, index, kv_dtype='fp8')
    slots = load_fleet(fleet)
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
