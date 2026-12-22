"""Issue #28 regression: fixture parity, tied placement, CPU caps and reason split."""

import io
import json
import math
import struct
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from python.pu_planner import (
    Infeasible,
    InsufficientEvidence,
    load_fleet,
    load_model,
    plan,
)
from python.pu_planner.__main__ import main as planner_main

CORPUS = Path(__file__).resolve().parents[1] / "contracts/fixtures/planner-v1.json"
STRATEGIES = ("dp", "largest-remainder")


class Issue28PlannerRegressions(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.contract = json.loads(CORPUS.read_text())

    def write(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value))
        return path

    def shard(self, header, payload_bytes, name="model.safetensors"):
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        (self.root / name).write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(payload_bytes))

    def model(self, config, names, **metadata):
        index = dict(weight_map=dict.fromkeys(names, "model.safetensors"), **metadata)
        return load_model(self.write("config.json", config), self.write("index.json", index))

    def fleet(self, *capacities):
        top = max(capacities)
        return load_fleet(self.write("fleet.json", [dict(
            class_name="slot", memory_bytes=top, usable_memory_bytes=top,
            count=len(capacities), pending_bytes=[top - c for c in capacities],
        )]))

    def dense_header(self, config, q, kv, *, hidden=None, ffn=None):
        d = hidden if hidden is not None else config["hidden_size"]
        width = ffn if ffn is not None else config.get("intermediate_size")
        shapes = {
            "self_attn.q_proj": [q, d], "self_attn.k_proj": [kv, d],
            "self_attn.v_proj": [kv, d], "self_attn.o_proj": [d, q],
        }
        if width is not None:
            shapes.update({"mlp.gate_proj": [width, d], "mlp.up_proj": [width, d],
                           "mlp.down_proj": [d, width]})
        header, end = {}, 0
        for projection, shape in shapes.items():
            start = end
            end += 2 * math.prod(shape)
            header[f"model.layers.0.{projection}.weight"] = dict(
                dtype="BF16", shape=shape, data_offsets=[start, end])
        self.shard(header, end)
        return list(header), end

    def test_fixture_dense_qwen3_implicit_explicit_reject_3m_both_strategies(self):
        self.assertEqual(self.contract["version"], 1)
        cases = [c for c in self.contract["cases"] if c["id"] in ("qwen3-implicit", "qwen3-explicit")]
        self.assertEqual({c["id"] for c in cases}, {"qwen3-implicit", "qwen3-explicit"})
        for case in cases:
            with self.subTest(case=case["id"]):
                axes = case["expected"]
                self.assertEqual(case["config"]["hidden_size"], 128)
                self.assertEqual((axes["heads"], axes["kv_heads"], axes["head_dim"]), (4, 2, 128))
                self.assertEqual(axes["bf16_kv"], 1024)
                names, size = self.dense_header(case["config"], 4 * 128, 2 * 128)
                self.assertEqual(size, case["placement"]["layer_bytes"])
                index = self.write("index.json", {"weight_map": dict.fromkeys(names, "model.safetensors")})
                model = load_model(self.write("config.json", case["config"]), index)
                self.assertEqual(model.layer_weight_bytes, (786432,))
                self.assertEqual(model.kv_bytes_per_layer_tok, 1024)
                total = 786432 + 4096 * 1024
                self.assertEqual(total, 4_980_736)
                for strategy in STRATEGIES:
                    with self.subTest(case=case["id"], strategy=strategy):
                        stage, = plan(model, self.fleet(total), ctx_len=4096,
                                      strategy=strategy)["stages"]
                        self.assertEqual(stage["headroom_bytes"], 0)
                        for capacity in (total - 1, case["placement"]["reject_bytes"]):
                            with self.assertRaises(Infeasible):
                                plan(model, self.fleet(capacity), ctx_len=4096, strategy=strategy)

    def test_runtime_uses_header_projection_width_not_fixture_id(self):
        case = next(c for c in self.contract["cases"] if c["id"] == "qwen3-implicit")
        config = dict(case["config"], num_key_value_heads=4)
        names, size = self.dense_header(config, 4 * 128, 4 * 128)
        index = self.write("index.json", {"weight_map": dict.fromkeys(names, "model.safetensors")})
        model = load_model(self.write("config.json", config), index)
        self.assertEqual(model.kv_bytes_per_layer_tok, 2048)
        # Two extra KV heads double the K/V BF16 projection storage by 131072 bytes.
        self.assertEqual(model.layer_weight_bytes, (786432 + 131072,))
        self.assertEqual(size, 786432 + 131072)

    def test_tied_placement_local_distinct_colocated_and_untied_controls(self):
        config = dict(hidden_size=4, num_attention_heads=2, num_hidden_layers=3,
                      vocab_size=16, tie_word_embeddings=True)
        layer_names = [f"model.layers.{i}.self_attn.q_proj.weight" for i in range(3)]
        # BF16 at ctx=1: each layer 32 B stored + 2*2*2*2 = 16 B KV; embed 128 B; norm 8 B.
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                model = self.model(config, ["model.embed_tokens.weight", "model.norm.weight", *layer_names])
                # Local multi-stage: embed/head client, norm on final stage only.
                local = plan(model, self.fleet(48, 48, 56), ctx_len=1, strategy=strategy,
                             remote_boundary=False)
                self.assertEqual([(s["weight_bytes"], s["kv_bytes"]) for s in local["stages"]],
                                 [(32, 16), (32, 16), (40, 16)])
                self.assertEqual(local["client_weight_bytes"], 128)
                with self.assertRaises(Infeasible):
                    plan(model, self.fleet(48, 48, 55), ctx_len=1, strategy=strategy)
                # Remote distinct hosts both need the tied embedding bytes.
                distinct = plan(model, self.fleet(176, 232), ctx_len=1, strategy=strategy,
                                remote_boundary=True)
                self.assertEqual([s["weight_bytes"] for s in distinct["stages"]], [160, 200])
                with self.assertRaises(Infeasible):
                    plan(model, self.fleet(175, 232), ctx_len=1, strategy=strategy,
                         remote_boundary=True)
                # Co-located full span charges the tied embedding once.
                joined = plan(model, self.fleet(280), ctx_len=1, strategy=strategy,
                              remote_boundary=True)
                stage, = joined["stages"]
                self.assertEqual((stage["weight_bytes"], stage["kv_bytes"]), (232, 48))
                with self.assertRaises(Infeasible):
                    plan(model, self.fleet(279), ctx_len=1, strategy=strategy,
                         remote_boundary=True)
                # Explicit stored lm_head is independent even with tying enabled.
                for tied in (False, True):
                    separate = self.model(dict(config, tie_word_embeddings=tied),
                                          ["model.embed_tokens.weight", "model.norm.weight",
                                           "lm_head.weight", *layer_names])
                    local_sep = plan(separate, self.fleet(152), ctx_len=1, strategy=strategy)
                    self.assertEqual(local_sep["client_weight_bytes"], 256)
                    self.assertEqual(local_sep["stages"][0]["headroom_bytes"], 0)
                    joined_sep = plan(separate, self.fleet(408), ctx_len=1, strategy=strategy,
                                      remote_boundary=True)
                    self.assertEqual(joined_sep["stages"][0]["headroom_bytes"], 0)

    def cpu_model(self, config, require_layout=True):
        shapes = {"model.embed_tokens.weight": [16, 8], "model.norm.weight": [8]}
        for layer in range(2):
            prefix = f"model.layers.{layer}."
            for norm in ("input_layernorm", "post_attention_layernorm"):
                shapes[prefix + norm + ".weight"] = [8]
            for p in "qkvo":
                shapes[prefix + f"self_attn.{p}_proj.weight"] = [8 if p in "qo" else 4, 8]
            for p in ("gate", "up", "down"):
                shapes[prefix + f"mlp.{p}_proj.weight"] = [8, 16] if p == "down" else [16, 8]
        header, end = {}, 0
        for name, shape in shapes.items():
            start = end
            end += 2 * math.prod(shape)
            header[name] = dict(dtype="BF16", shape=shape, data_offsets=[start, end])
        self.shard(header, end)
        index = self.write("index.json", {"weight_map": dict.fromkeys(shapes, "model.safetensors")})
        model = load_model(self.write("config.json", config), index)
        if require_layout:
            self.assertIsNotNone(model.cpu_layout)
        return model

    def test_cpu_preflight_boundaries_reasons_and_invalid_inputs(self):
        config = dict(model_type="llama", hidden_size=8, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, intermediate_size=16,
                      vocab_size=16, rms_norm_eps=1e-6, max_position_embeddings=4_000_000,
                      tie_word_embeddings=True)
        model = self.cpu_model(config)
        kwargs = dict(profile="local-cpu", split=1, ctx_len=10, batch_size=2)
        result = plan(model, self.fleet(1 << 40), **kwargs)
        self.assertEqual(result["evidence"], "cpu_preflight")
        self.assertFalse(result["admitted"])
        self.assertEqual(result["client_weight_bytes"], 4 * (128 + 8))
        total = result["total_required_bytes"]
        self.assertEqual(plan(model, self.fleet(total), **kwargs)["headroom_bytes"], 0)
        with self.assertRaisesRegex(Infeasible, "host capacity"):
            plan(model, self.fleet(total - 1), **kwargs)
        offline = plan(model, self.fleet(1 << 40), ctx_len=10, batch_size=2)
        self.assertEqual(offline["evidence"], "offline_estimate")
        self.assertFalse(offline["admitted"])
        offline_total = sum(stage["total_required_bytes"] for stage in offline["stages"])
        self.assertEqual(plan(model, self.fleet(offline_total), ctx_len=10,
                              batch_size=2)["stages"][0]["headroom_bytes"], 0)

        # Unsupported CPU layouts are insufficient evidence, never infeasible.
        for cfg in (dict(config, model_type="qwen3", head_dim=4),
                    dict(config, is_causal=False), dict(config, mhc_expansion_rate=2),
                    dict(config, text_config={})):
            with self.subTest(cfg=cfg), self.assertRaises(InsufficientEvidence):
                plan(self.cpu_model(cfg, require_layout=False), self.fleet(1 << 40), **kwargs)
        with self.assertRaises(InsufficientEvidence):
            plan(model, self.fleet(1 << 40), profile="local-cpu", split=1, ctx_len=10,
                 remote_boundary=True)
        with self.assertRaises(InsufficientEvidence):
            plan(model, self.fleet(1 << 40), profile="local-cpu", ctx_len=10)
        for bad in (0, 2, True, -1):
            with self.subTest(split=bad), self.assertRaises(ValueError):
                plan(model, self.fleet(1 << 40), **dict(kwargs, split=bad))
        with self.assertRaises(ValueError):
            plan(model, self.fleet(1 << 40), **dict(kwargs, forbidden_cuts={1}))
        with self.assertRaises(ValueError):
            plan(model, self.fleet(1 << 40), **dict(kwargs, profile="gpu"))
        # Offline impossible differs from malformed profile/split.
        with self.assertRaises(Infeasible):
            plan(model, self.fleet(offline_total - 1), ctx_len=10, batch_size=2)
        with self.assertRaises(Infeasible):
            plan(model, self.fleet(1 << 40), **dict(kwargs, ctx_len=2_097_152))

        # Exact logits guard (batch=2): 4*2*33554432 = 256 MiB.
        exact_vocab = (256 << 20) // (4 * 2)
        layout = model.cpu_layout
        at_limit = replace(model, cpu_layout=replace(layout, vocab=exact_vocab))
        limited = plan(at_limit, self.fleet(1 << 40), **kwargs)
        self.assertEqual(limited["logits_bytes"], 256 << 20)
        over = replace(model, cpu_layout=replace(layout, vocab=exact_vocab + 1))
        with self.assertRaisesRegex(Infeasible, "limit exceeded"):
            plan(over, self.fleet(1 << 40), **kwargs)

        # Exact 4 GiB worker resident cap: weights + FP32 KV + anchor + 2 payloads.
        payload = result["cut_payload_bytes"]
        anchor = 32 * 11
        row = layout.kv_elements * 4
        fixed = 2 * 10 * row + anchor + 2 * payload
        exact = replace(model, cpu_layout=replace(
            layout, layer_bytes=((4 << 30) - fixed, layout.layer_bytes[1]),
            layer_mapping_bytes=(0, layout.layer_mapping_bytes[1])))
        worker_ok = plan(exact, self.fleet(1 << 40), **kwargs)
        self.assertEqual(worker_ok["stages"][0]["total_required_bytes"], 4 << 30)
        over = replace(model, cpu_layout=replace(
            layout, layer_bytes=((4 << 30) - fixed + 1, layout.layer_bytes[1]),
            layer_mapping_bytes=(0, layout.layer_mapping_bytes[1])))
        with self.assertRaisesRegex(Infeasible, "worker memory cap"):
            plan(over, self.fleet(1 << 40), **kwargs)

    def test_cli_exit1_distinguishes_search_exhausted_from_infeasible(self):
        weights = (8, 6, 7, 11, 10, 2, 10, 4, 4)
        config = dict(num_hidden_layers=len(weights), hidden_size=2, vocab_size=4,
                      num_attention_heads=1, intermediate_size=4,
                      pu_planner={"layer_states": [
                          {"kv_elements_per_token": 0, "recurrent_bytes_per_sequence": 0}
                      ] * len(weights)})
        names = [f"model.layers.{i}.mlp.up_proj.weight" for i in range(len(weights))]
        self.model(config, names, tensor_bytes=dict(zip(names, weights)))
        self.fleet(20, 9, 20, 21)
        args = ["plan", "--config", str(self.root / "config.json"),
                "--index", str(self.root / "index.json"),
                "--fleet", str(self.root / "fleet.json"), "--json"]
        stderr = io.StringIO()
        with patch("python.pu_planner.planner._TRANSITION_LIMIT", 0), \
             patch("python.pu_planner.planner._CAPACITY_WIDTH", 1), \
             redirect_stderr(stderr):
            self.assertEqual(planner_main(args), 1)
        self.assertEqual(stderr.getvalue().split(":", 1)[0], "search_exhausted")

        self.fleet(10)
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(planner_main(args), 1)
        self.assertEqual(stderr.getvalue().split(":", 1)[0], "infeasible")
        # Malformed CLI values stay exit 2.
        with redirect_stderr(io.StringIO()):
            self.assertEqual(planner_main(args + ["--split", "0"]), 2)

    def test_nested_unknown_dtype_requires_supported_rate_or_override(self):
        text = self.contract["nested_dtypes"]["text_config"]
        config = self.write("config.json", dict(model_type="wrapper", dtype="future",
                            text_config=dict(text, torch_dtype="future")))
        names = [f"model.layers.0.self_attn.{p}_proj.weight" for p in "qkvo"]
        index = self.write("index.json", {"weight_map": dict.fromkeys(names, "model.safetensors"),
                                          "tensor_bytes": {n: 4 for n in names}})
        with self.assertRaisesRegex(ValueError, "unsupported weight dtype"):
            load_model(config, index)
        model = load_model(config, index, weight_dtype="bf16")
        self.assertEqual(model.weight_dtype, "bf16")
        self.assertEqual(model.layer_weight_bytes, (16,))


if __name__ == "__main__":
    unittest.main()
