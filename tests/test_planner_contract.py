"""Cross-language decoder defaults and aggregate capacity contracts (stdlib only)."""

import json
import math
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from python.pu_planner import Infeasible, InsufficientEvidence, Model, SearchExhausted, load_fleet, load_model, plan

CORPUS = Path(__file__).resolve().parents[1] / 'contracts/fixtures/planner-v1.json'
STRATEGIES = ('dp', 'largest-remainder')


class PlannerContract(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        contract = json.loads(CORPUS.read_text())
        self.assertEqual(contract['version'], 1)
        self.cases = contract['cases']
        self.state = contract['state']
        self.nested_dtypes = contract['nested_dtypes']

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def model(self, config, names, **metadata):
        index = dict(weight_map=dict.fromkeys(names, 'model.safetensors'), **metadata)
        return load_model(self.write('config.json', config), self.write('index.json', index))

    def fleet(self, *capacities):
        return load_fleet(self.write('fleet.json', [dict(class_name='slot', memory_bytes=max(capacities),
                          usable_memory_bytes=max(capacities), count=len(capacities),
                          pending_bytes=[max(capacities) - c for c in capacities])]))

    def test_tied_boundary_copies_follow_hosts_not_class_names(self):
        config = dict(hidden_size=4, num_attention_heads=2, num_hidden_layers=2,
                      vocab_size=16, tie_word_embeddings=True)
        # BF16: each layer 32 stored + 16 KV. Embed 128, norm 8.
        names = ['model.embed_tokens.weight', 'model.norm.weight',
                 'model.layers.0.self_attn.q_proj.weight', 'model.layers.1.self_attn.q_proj.weight']
        for strategy in STRATEGIES:
            def place(model, *slots, remote=True, **kwargs):
                return plan(model, self.fleet(*slots), ctx_len=1, strategy=strategy,
                            remote_boundary=remote, **kwargs)

            model = self.model(config, names)
            with self.subTest(strategy=strategy), self.assertRaises(Infeasible):
                place(model, 176, 183)
            distinct = place(model, 176, 184)
            self.assertEqual([s['total_required_bytes'] for s in distinct['stages']], [176, 184])
            self.assertEqual(distinct['model_summary']['total_weight_bytes'], 200)
            for forbidden in ((), (1,)):
                joined = place(model, 232, forbidden_cuts=forbidden)
                self.assertEqual(joined['stages'][0]['headroom_bytes'], 0)
                with self.assertRaises(Infeasible):
                    place(model, 231, forbidden_cuts=forbidden)
            local = place(model, 104, remote=False)
            self.assertEqual(local['client_weight_bytes'], 128)
            self.assertEqual(local['stages'][0]['headroom_bytes'], 0)
            self.assertEqual(local['evidence'], 'offline_estimate')
            self.assertFalse(local['admitted'])
            for tied in (False, True):
                # An explicitly stored head is independent even if tying is enabled.
                separate = self.model(dict(config, tie_word_embeddings=tied), names + ['lm_head.weight'])
                with self.assertRaises(Infeasible):
                    place(separate, 359)
                self.assertEqual(place(separate, 360)['stages'][0]['headroom_bytes'], 0)
                self.assertEqual(place(separate, 104, remote=False)['client_weight_bytes'], 256)

    def test_pruned_search_is_not_a_capacity_proof(self):
        model = Model(1, 'bf16', 'bf16', (8, 6, 7, 11, 10, 2, 10, 4, 4), 0,
                      dict(embed=0, norm=0, lm_head=0))
        fleet = self.fleet(20, 9, 20, 21)
        for strategy in STRATEGIES:
            with patch('python.pu_planner.planner._TRANSITION_LIMIT', 0):
                with patch('python.pu_planner.planner._CAPACITY_WIDTH', 1):
                    with self.assertRaises(SearchExhausted):
                        plan(model, fleet, strategy=strategy)
                    with self.assertRaises(Infeasible):
                        plan(model, self.fleet(10), strategy=strategy)
                # A wider search recovers a real witness for the same input.
                stages = plan(model, fleet, strategy=strategy)['stages']
                self.assertEqual([s['layer_end'] for s in stages], [1, 3, 5, 9])

    def test_native_kv_axes_resolve_omissions_but_never_replace_defaults(self):
        cfg = dict(hidden_size=32, num_attention_heads=4, num_hidden_layers=1, vocab_size=16)
        key = 'model.layers.0.self_attn.k_proj.weight'
        header = {key: dict(dtype='BF16', shape=[16, 32], data_offsets=[0, 1024])}
        self.shard(header, 1024)
        model = self.model(dict(cfg, model_type='llama'), header)
        self.assertEqual(model.kv_bytes_per_layer_tok, 64)
        for fields in (dict(num_key_value_heads=1), dict(model_type='qwen3', num_key_value_heads=2),
                       dict(kv_lora_rank=16, qk_rope_head_dim=8)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.model(cfg | fields, header)

    def test_rank_limit_on_headers_and_sidecars(self):
        cfg = dict(hidden_size=4, num_attention_heads=1, num_hidden_layers=1, vocab_size=8)
        name = 'model.layers.0.mlp.up_proj.weight'
        for rank in (16, 17):
            shape = [1] * rank
            for source in ('sidecar', 'header'):
                with self.subTest(rank=rank, source=source):
                    metadata = {}
                    if source == 'header':
                        self.shard({name: dict(dtype='BF16', shape=shape, data_offsets=[0, 2])}, 2)
                    else:
                        (self.root / 'model.safetensors').unlink(missing_ok=True)
                        metadata['tensor_shapes'] = {name: shape}
                    if rank == 16:
                        self.assertEqual(self.model(cfg, [name], **metadata).layer_weight_bytes, (2,))
                    else:
                        with self.assertRaisesRegex(ValueError, 'rank'):
                            self.model(cfg, [name], **metadata)

    def test_descriptor_budget_spans_safetensors_files(self):
        config = self.write('config.json', dict(hidden_size=4, num_attention_heads=1,
                                                 num_hidden_layers=1, vocab_size=8))
        weights = {}
        for proj in ('up', 'down'):
            name = f'model.layers.0.mlp.{proj}_proj.weight'
            weights[name] = f'{proj}.safetensors'
            self.shard({name: dict(dtype='BF16', shape=[1] * 16, data_offsets=[0, 2])}, 2)
            (self.root / 'model.safetensors').rename(self.root / weights[name])
        index = self.write('index.json', dict(weight_map=weights))
        self.assertEqual(load_model(config, index).layer_weight_bytes, (4,))
        with patch('python.pu_planner._inputs._MAX_DESCRIPTOR_BYTES', 512):
            for name, file in weights.items():
                single = self.write('single.json', dict(weight_map={name: file}))
                self.assertEqual(load_model(config, single).layer_weight_bytes, (2,))
            with self.assertRaisesRegex(ValueError, 'descriptor budget'):
                load_model(config, index)

    def test_v1_schedule_needs_separate_evidence_for_discounts(self):
        state = self.state
        names = [f'model.layers.0.self_attn.{p}_proj.weight' for p in 'qkvo']
        width = state['config']['hidden_size']
        size = 2 * width * width
        self.shard({name: dict(dtype='BF16', shape=[width, width], data_offsets=[size * i, size * (i + 1)])
                    for i, name in enumerate(names)}, state['layer_bytes'])
        for case in state['cases']:
            cfg = state['config'] | case['fields']
            for strategy in STRATEGIES:
                with self.subTest(fields=case['fields'], strategy=strategy):
                    kwargs = dict(strategy=strategy, ctx_len=state['context'])
                    model = self.model(cfg, names)
                    total = state['layer_bytes'] + case['v1_bytes']
                    discounted = state['layer_bytes'] + case['override_bytes']
                    with self.assertRaises(Infeasible):
                        plan(model, self.fleet(discounted), **kwargs)
                    with self.assertRaises(Infeasible):
                        plan(model, self.fleet(total - 1), **kwargs)
                    stage, = plan(model, self.fleet(total), **kwargs)['stages']
                    self.assertEqual(stage['headroom_bytes'], 0)
                    self.assertEqual(stage['recurrent_bytes'], cfg.get('recurrent_state_bytes_per_layer', 0))
                    custom = self.model(dict(cfg, pu_planner={'layer_states': [case['override']]}), names)
                    result = plan(custom, self.fleet(discounted), **kwargs)
                    self.assertEqual(result['evidence'], 'offline_estimate')
                    self.assertEqual(result['stages'][0]['headroom_bytes'], 0)
                    with self.assertRaises(Infeasible):
                        plan(custom, self.fleet(discounted - 1), **kwargs)

    def shard(self, header, size):
        raw = json.dumps(header).encode()
        raw += b' ' * (-len(raw) % 8)
        (self.root / 'model.safetensors').write_bytes(struct.pack('<Q', len(raw)) + raw + bytes(size))

    def test_wide_and_hybrid_evidence(self):
        cfg = dict(hidden_size=16, num_attention_heads=2, num_hidden_layers=2, vocab_size=32,
                   hyper_connection_streams=4, recurrent_state_bytes_per_layer=512,
                   layer_types=['kda', 'hybrid'], kv_lora_rank=12, qk_rope_head_dim=4)
        sizes = {f'model.layers.{i}.engram.table.weight': 2048 for i in range(2)}
        metadata = dict(tensor_bytes=sizes, tensor_active_bytes=dict.fromkeys(sizes, 16))
        default = self.model(cfg, sizes, **metadata).summary(ctx_len=8, batch_size=2)['model_summary']
        self.assertEqual(default['layer_kv_bytes'], [512, 512])
        self.assertEqual(default['layer_recurrent_bytes'], [1024, 1024])
        cfg['pu_planner'] = {'layer_states': [
            dict(kv_elements_per_token=0, recurrent_bytes_per_sequence=512),
            dict(kv_elements_per_token=16, recurrent_bytes_per_sequence=512),
        ]}
        model = self.model(cfg, sizes, **metadata)
        info = model.summary(ctx_len=8, batch_size=2)['model_summary']
        self.assertEqual(info['layer_kv_bytes'], [0, 512])
        self.assertEqual(info['layer_recurrent_bytes'], [1024, 1024])
        self.assertEqual(info['boundary_bytes_per_token'], (128, 128, 128))
        self.assertEqual(info['total_active_weight_bytes'], 32)
        self.assertEqual(info['total_weight_bytes'], 4096)

    def test_cpu_requires_header_evidence_and_accounts_for_local_boundary(self):
        config = dict(model_type='llama', hidden_size=8, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, intermediate_size=16, vocab_size=16, rms_norm_eps=1e-6,
                      max_position_embeddings=4_000_000, tie_word_embeddings=True)
        shapes = {'model.embed_tokens.weight': [16, 8], 'model.norm.weight': [8]}
        for layer in range(2):
            prefix = f'model.layers.{layer}.'
            for name in ('input_layernorm', 'post_attention_layernorm'):
                shapes[prefix + name + '.weight'] = [8]
            for name in 'qkvo':
                shapes[prefix + f'self_attn.{name}_proj.weight'] = [8 if name in 'qo' else 4, 8]
            for name in ('gate', 'up', 'down'):
                shapes[prefix + f'mlp.{name}_proj.weight'] = [8, 16] if name == 'down' else [16, 8]

        def cpu(cfg, capacity=1 << 31, context=10, **kwargs):
            return plan(self.model(cfg, shapes), self.fleet(capacity), profile='local-cpu',
                        split=1, ctx_len=context, batch_size=2, **kwargs)

        with self.assertRaises(InsufficientEvidence):
            cpu(config)
        header, end = {}, 0
        for name, shape in shapes.items():
            start = end
            end += 2 * math.prod(shape)
            header[name] = dict(dtype='BF16', shape=shape, data_offsets=[start, end])
        self.shard(header, end)
        for invalid in (dict(model_type='qwen3', head_dim=4), dict(is_causal=False), dict(state_width_multiplier=2),
                        dict(attn_res_blocks=4), dict(tie_word_embeddings=False), dict(rope_scaling={'type':'yarn'})):
            with self.subTest(invalid=invalid), self.assertRaises(InsufficientEvidence):
                cpu(config | invalid)
        with self.assertRaises(InsufficientEvidence):
            cpu(config, remote_boundary=True)
        result = cpu(config)
        self.assertEqual(result['evidence'], 'cpu_preflight')
        self.assertFalse(result['admitted'])
        self.assertEqual(result['client_weight_bytes'], 4 * (128 + 8))
        self.assertEqual(result['model_summary']['kv_dtype'], 'fp32')
        self.assertEqual(result['model_summary']['total_kv_bytes'], 1280)
        for stage in result['stages']:
            self.assertEqual(stage['weight_bytes'], 4 * (16 + 192 + 384))
            self.assertEqual(stage['storage_bytes'] * 2, stage['weight_bytes'])
            self.assertEqual(stage['kv_bytes'], 2 * 10 * 2 * 4 * 4)
            self.assertEqual(stage['anchor_bytes'], 32 * 11)
            self.assertGreaterEqual(stage['boundary_bytes'], 2 * 2 * 8 * 4)
        total = result['total_required_bytes']
        self.assertEqual(cpu(config, total)['headroom_bytes'], 0)
        with self.assertRaises(Infeasible):
            cpu(config, total - 1)
        cpu(config, context=2_097_151)
        with self.assertRaises(Infeasible):
            cpu(config, context=2_097_152)  # two-chain history crosses 256 MiB by 64 bytes
        with self.assertRaises(Infeasible):
            cpu(config | {'max_position_embeddings': 9})

        # Physical MX data and scale tensors expand into the same logical FP32 matrices.
        for i, (dtype, width) in enumerate((('U8', 4), ('F8_E4M3', 8))):
            name = f'model.layers.{i}.mlp.up_proj.weight'
            header[name].update(dtype=dtype, shape=[16, width])
            header[name + '_scale'] = dict(dtype='U8', shape=[16, 1])
            shapes[name + '_scale'] = [16, 1]
        end = 0
        for tensor in header.values():
            size = math.prod(tensor['shape']) * (2 if tensor['dtype'] == 'BF16' else 1)
            tensor['data_offsets'] = [end, end + size]
            end += size
        self.shard(header, end)
        mixed = cpu(config)
        self.assertEqual(mixed['model_summary']['total_weight_bytes'], end)
        for stage in mixed['stages']:
            self.assertEqual(stage['weight_bytes'], 4 * (16 + 192 + 384))
        header[name + '_scale']['shape'] = [1, 16]
        self.shard(header, end)
        with self.assertRaises(InsufficientEvidence):
            cpu(config)

    def test_cli_distinguishes_unproven_cpu_and_impossible_storage(self):
        case = self.cases[0]
        sizes = {'model.layers.0.attention.weight': case['placement']['layer_bytes']}
        self.model(case['config'], sizes, tensor_bytes=sizes)
        self.fleet(case['placement']['reject_bytes'])
        args = [sys.executable, '-m', 'pu_planner', 'plan', '--config', self.root / 'config.json',
                '--index', self.root / 'index.json', '--fleet', self.root / 'fleet.json']
        for profile, reason in [('offline', 'infeasible'), ('local-cpu', 'insufficient_evidence')]:
            run = subprocess.run([*args, '--profile', profile], cwd=CORPUS.parents[2], text=True,
                                 capture_output=True, timeout=5)
            self.assertEqual(run.returncode, 1)
            self.assertEqual(run.stdout, '')
            self.assertTrue(run.stderr.startswith(reason + ':'), run.stderr)
            self.assertNotIn(str(self.root), run.stderr)

    def test_fixed_storage_cannot_mask_undersized_kv(self):
        cases = [case for case in self.cases if 'placement' in case]
        self.assertEqual(len(cases), 2)
        for case in cases:
            p = case['placement']
            sizes = {'model.layers.0.attention.weight': p['layer_bytes']}
            model = self.model(case['config'], sizes, tensor_bytes=sizes)
            for strategy in STRATEGIES:
                with self.subTest(case=case['id'], strategy=strategy), self.assertRaises(Infeasible):
                    plan(model, self.fleet(p['reject_bytes']), ctx_len=p['context'], strategy=strategy)

    def test_nested_dtype_contract(self):
        text = self.nested_dtypes['text_config']
        d = text['hidden_size']
        q = text['num_attention_heads'] * text['head_dim']
        kv = text['num_key_value_heads'] * text['head_dim']
        shapes = {'q': [q, d], 'k': [kv, d], 'v': [kv, d], 'o': [d, q]}
        names = {p: f'model.layers.0.self_attn.{p}_proj.weight' for p in shapes}
        index = self.write('model.safetensors.index.json', {
            'weight_map': dict.fromkeys(names.values(), 'model.safetensors')})
        for case in self.nested_dtypes['cases']:
            with self.subTest(outer=case['outer'], inner=case['inner']):
                config = self.write('config.json', dict(model_type='wrapper', dtype=case['outer'],
                                    text_config=dict(text, torch_dtype=case['inner'])))
                if case.get('reject'):
                    # A storage override must not hide conflicting decoder declarations.
                    with self.assertRaisesRegex(ValueError, 'conflicting text_config'):
                        load_model(config, index, weight_dtype='bf16')
                    continue
                physical = case['physical']
                width = {'BF16': 2, 'F8_E4M3': 1, 'F8_E5M2': 1}[physical]
                header, end = {}, 0
                for p, shape in shapes.items():
                    start = end
                    end += width * math.prod(shape)
                    header[names[p]] = dict(dtype=physical, shape=shape, data_offsets=[start, end])
                self.shard(header, end)
                model = load_model(config, index, kv_dtype=case['kv_dtype'],
                                   weight_dtype=case.get('override', 'auto'))
                self.assertEqual(model.weight_dtype, case.get('weight_dtype', case['kv_dtype']))
                self.assertEqual(model.layer_weight_bytes, (end,))
                self.assertEqual(model.kv_bytes_per_layer_tok, case['kv_bytes'])

    def test_decoder_contract(self):
        for case in self.cases:
            with self.subTest(case=case['id']):
                names = [f'model.layers.0.self_attn.{letter}_proj.weight' for letter in 'qkvo']
                if case.get('reject'):
                    with self.assertRaises(ValueError):
                        self.model(case['config'], names)
                    continue
                expected = case['expected']
                if 'placement' in case:
                    names += [f'model.layers.0.mlp.{proj}_proj.weight' for proj in ('gate', 'up', 'down')]
                if expected['experts']:
                    names.append('model.layers.0.mlp.gate.weight')
                model = self.model(case['config'], names)
                self.assertEqual(model.kv_bytes_per_layer_tok, expected['bf16_kv'])
                self.assertEqual(model.top_k, expected['router'])
                p = case.get('placement', {})
                attention = 2 * (expected['heads'] + expected['kv_heads']) * expected['head_dim']
                size = p.get('layer_bytes', 2 * model.hidden_size * (attention + expected['experts']))
                self.assertEqual(model.layer_weight_bytes, (size,))
                context = p.get('context', 7)
                total = size + context * expected['bf16_kv']
                for strategy in STRATEGIES:
                    result = plan(model, self.fleet(total), ctx_len=context, strategy=strategy)
                    self.assertEqual(result['stages'][0]['headroom_bytes'], 0)
                    with self.assertRaises(Infeasible):
                        plan(model, self.fleet(total - 1), ctx_len=context, strategy=strategy)
