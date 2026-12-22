"""Offline frontier tensor indexes, real safetensors headers and CLI contracts."""

import json
import os
import struct
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pu_planner import Infeasible, load_fleet, load_model, plan

ROOT = Path(__file__).resolve().parents[1]
GPU = {"class_name": "24GB_GPU", "memory_bytes": 24_000_000_000, "count": 21}
APPLE = {"class_name": "M4Max_128GiB", "memory_bytes": 128 << 30, "count": 4,
         "unified_memory": True, "mem_bw_gbps": 546, "compute_tflops": 38}
LLAMA = {
    "model_type": "llama", "num_hidden_layers": 80, "hidden_size": 8192,
    "intermediate_size": 28672, "num_attention_heads": 64, "num_key_value_heads": 8,
    "head_dim": 128, "vocab_size": 128256, "torch_dtype": "bfloat16",
}
DEEPSEEK = {
    "model_type": "deepseek_v3", "num_hidden_layers": 61, "hidden_size": 7168,
    "intermediate_size": 18432, "num_attention_heads": 128, "num_key_value_heads": 128,
    "first_k_dense_replace": 3, "moe_intermediate_size": 2048, "n_routed_experts": 256,
    "n_shared_experts": 1, "num_experts_per_tok": 8, "kv_lora_rank": 512,
    "q_lora_rank": 1536, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
    "v_head_dim": 128, "vocab_size": 262144, "torch_dtype": "bfloat16",
    "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
}


def frontier_index(config):
    """Build a full HF index, including each routed expert's projections."""
    weights = {}
    layers = config["num_hidden_layers"]
    shards = 2 * layers + 2
    experts = config.get("n_routed_experts", 0)

    def add(name, shard):
        weights[name] = f"model-{shard:05d}-of-{shards:05d}.safetensors"

    add("model.embed_tokens.weight", 1)
    add("model.norm.weight", shards)
    add("lm_head.weight", shards)
    attention = ("q_proj", "k_proj", "v_proj", "o_proj")
    if config.get("kv_lora_rank") is not None:
        attention = ("q_a_proj", "q_a_layernorm", "q_b_proj", "kv_a_proj_with_mqa",
                     "kv_a_layernorm", "kv_b_proj", "o_proj")
    for i in range(layers):
        prefix = f"model.layers.{i}."
        shard = 2 * i + 2
        for module in ("input_layernorm", "post_attention_layernorm"):
            add(prefix + module + ".weight", shard)
        for module in attention:
            add(prefix + "self_attn." + module + ".weight", shard)
        groups = ["mlp"]
        if experts and i >= config.get("first_k_dense_replace", 0):
            add(prefix + "mlp.gate.weight", shard)
            add(prefix + "mlp.gate.e_score_correction_bias", shard)
            groups = [f"mlp.experts.{e}" for e in range(experts)]
            if config.get("n_shared_experts"):
                groups.append("mlp.shared_experts")
        for group in groups:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                add(f"{prefix}{group}.{proj}.weight", shard + 1)
    return {"weight_map": weights}


class PlannerTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / "config.json"
        self.index = self.root / "model.safetensors.index.json"
        self.fleet = self.root / "fleet.json"

    def manifest(self, config, index):
        self.config.write_text(json.dumps(config))
        self.index.write_text(json.dumps(index))

    def hardware(self, *classes):
        self.fleet.write_text(json.dumps({"classes": classes}))

    def cli(self, *flags, command="plan", code=0, timeout=15):
        args = [sys.executable, "-m", "pu_planner", command, "--config", self.config,
                "--index", self.index, "--json", *flags]
        if command == "plan":
            args.extend(["--fleet", self.fleet])
        run = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        self.assertEqual(run.returncode, code, run.stderr)
        self.assertNotIn("Traceback", run.stderr)
        if code:
            self.assertEqual(run.stdout, "")
            self.assertTrue(run.stderr)
            self.assertNotIn("canary", run.stderr)
        else:
            self.assertFalse(run.stderr)
            return json.loads(run.stdout)

    def assert_plan(self, output):
        summary = output["model_summary"]
        shared = output["shared_boundary_bytes"]
        local = output["client_local_boundary"]
        n = summary["num_hidden_layers"]
        self.assertEqual(output["stage_count"], len(output["stages"]))
        start = 0
        for i, stage in enumerate(output["stages"]):
            self.assertEqual(stage["stage_index"], i)
            self.assertEqual(stage["layer_start"], start)
            end = stage["layer_end"]
            self.assertGreater(end, start)
            weights = sum(summary["layer_weight_bytes"][start:end])
            if start == 0 and not local:
                weights += shared["embed"]
            if end == n:
                weights += shared["norm"] + (0 if local else shared["lm_head"])
            kv = (end - start) * summary["kv_bytes_per_layer_tok"] * summary["ctx_len"] * summary["batch_size"]
            self.assertEqual(stage["weight_bytes"], weights)
            self.assertEqual(stage["kv_bytes"], kv)
            self.assertEqual(stage["total_required_bytes"], weights + kv)
            self.assertEqual(stage["headroom_bytes"], stage["available_bytes"] - weights - kv)
            self.assertGreaterEqual(stage["headroom_bytes"], 0)
            start = end
        self.assertEqual(start, n)
        self.assertNotRegex(json.dumps(output), r'"(peer_id|node_id|ip|onion|host|address)"')

    def test_llama_70b_gqa_full_context(self):
        self.manifest(LLAMA, frontier_index(LLAMA))
        self.hardware(dict(GPU, count=1000))
        output = self.cli("--ctx-len", "4096", "--batch-size", "32")
        summary = output["model_summary"]
        d = 8192
        expected = 2 * (2 * d * d + 2 * d * 1024 + 3 * d * 28672 + 2 * d)
        self.assertEqual(summary["layer_weight_bytes"], [expected] * 80)
        self.assertEqual(summary["kv_bytes_per_layer_tok"], 4096)
        self.assertEqual(summary["total_kv_bytes"], 80 * 512 * (1 << 20))
        self.assertEqual(output["shared_boundary_bytes"], {
            "embed": 2 * 128256 * d, "lm_head": 2 * 128256 * d, "norm": 2 * d})
        self.assertTrue(output["client_local_boundary"])
        self.assert_plan(output)
        for stage in output["stages"]:
            self.assertEqual(stage["workspace_bytes"], 1_000_000_000)
            self.assertEqual(stage["available_bytes"], 24_000_000_000 - 2_500_000_000 - (128 << 20))
        remote = self.cli("--remote-boundary", "--weight-dtype", "int8")
        self.assertFalse(remote["client_local_boundary"])
        self.assertEqual(remote["model_summary"]["layer_weight_bytes"], [expected * 17 // 32] * 80)
        self.assert_plan(remote)

    def test_deepseek_671b_mla_dense_prefix_and_mixed_fleet(self):
        self.manifest(DEEPSEEK, frontier_index(DEEPSEEK))
        flags = ("--ctx-len", "4096", "--batch-size", "32", "--kv-dtype", "fp8",
                 "--weight-dtype", "int4_g128", "--forbidden-cuts", "1,2")
        self.hardware(GPU)
        output = self.cli(*flags, "--strategy", "largest-remainder")
        self.assert_plan(output)
        self.assertEqual(output["stage_count"], 21)
        self.assertEqual([s["layer_end"] for s in output["stages"][:19]], list(range(3, 58, 3)))
        summary = output["model_summary"]
        self.assertEqual(summary["kv_bytes_per_layer_tok"], 576)
        self.assertEqual(summary["layer_weight_bytes"], [300_858_624] * 3 + [5_933_444_484] * 58)
        self.assertEqual(output["shared_boundary_bytes"]["embed"], 262144 * 7168 * 33 // 64)
        self.hardware(GPU, APPLE)
        mixed = self.cli(*flags)
        self.assert_plan(mixed)
        self.assertEqual(mixed["stage_count"], 4)
        for stage in mixed["stages"]:
            self.assertEqual(stage["class_name"], APPLE["class_name"])
            self.assertEqual(stage["available_bytes"], (96 << 30) - 2_500_000_000)
        self.hardware(GPU, dict(APPLE, count=3))
        hybrid = self.cli(*flags)
        self.assert_plan(hybrid)
        self.assertEqual(hybrid["stage_count"], 7)
        self.assertEqual(sum(s["class_name"] == APPLE["class_name"] for s in hybrid["stages"]), 3)
        auto = self.cli(command="size")["model_summary"]
        self.assertEqual(auto["kv_bytes_per_layer_tok"], 1152)
        self.assertEqual(auto["weight_dtype"], "fp8")
        self.assertEqual(auto["layer_weight_bytes"][3], 11_507_286_272)

    def test_mla_projection_sizes_follow_manifest_not_model_type(self):
        config = dict(num_hidden_layers=4, hidden_size=3072, num_attention_heads=32,
                      vocab_size=65536, first_k_dense_replace=1, intermediate_size=8192,
                      n_routed_experts=64, n_shared_experts=2, num_experts_per_tok=32,
                      moe_intermediate_size=768, q_lora_rank=1024, kv_lora_rank=384,
                      qk_rope_head_dim=48, qk_nope_head_dim=96, v_head_dim=80)
        self.manifest(config, frontier_index(config))
        model = load_model(self.config, self.index, kv_dtype="fp8")
        self.assertEqual(model.kv_bytes_per_layer_tok, 432)
        # BF16: two attention paths, output projection, and four norms.
        common = (3072 * 1024 + 1024 * 32 * 144 + 3072 * 432 + 384 * 32 * 176
                  + 32 * 80 * 3072 + 2 * 3072 + 1024 + 384)
        dense = common + 3 * 8192 * 3072
        sparse = common + 64 * (3072 + 1) + 66 * 3 * 768 * 3072
        self.assertEqual(model.layer_weight_bytes, (2 * dense,) + (2 * sparse,) * 3)

    def test_explicit_sizes_shapes_and_quantization(self):
        a, b = (f"model.layers.{i}.custom.weight" for i in range(2))
        config = dict(LLAMA, num_hidden_layers=2, quantization_config={"bits": 4, "group_size": 128})
        self.manifest(config, {"metadata": {"total_size": 1000, "tensor_shapes": {a: [1, 129]}},
                               "weight_map": {a: "w.safetensors", b: "w.safetensors"}})
        (self.root / "tensor_bytes.json").write_text(json.dumps({b: 933}))
        model = load_model(self.config, self.index)
        self.assertEqual(model.layer_weight_bytes, (67, 933))
        self.assertEqual(model.weight_dtype, "int4_g128")

    def test_qwen_bias_and_mha_default(self):
        config = dict(LLAMA, num_hidden_layers=1, torch_dtype="float16")
        del config["num_key_value_heads"], config["head_dim"]
        weights = {"model.layers.0.self_attn." + s: "w.safetensors"
                   for s in ("q_proj.bias", "k_proj.bias", "q_norm.weight")}
        self.manifest(config, {"weight_map": weights})
        model = load_model(self.config, self.index)
        self.assertEqual(model.layer_weight_bytes, (2 * (8192 * 2 + 128),))
        self.assertEqual(model.kv_bytes_per_layer_tok, 32768)

    def test_shared_expert_with_independent_width_and_scalar_gate(self):
        text = dict(num_hidden_layers=1, hidden_size=1024, num_attention_heads=16,
                    vocab_size=65536, num_experts=96, num_experts_per_tok=32,
                    moe_intermediate_size=384, shared_expert_intermediate_size=1536)
        names = ("gate.weight", "experts.gate_up_proj", "experts.down_proj",
                 "shared_expert_gate.weight", "shared_expert.up_proj.weight",
                 "shared_expert.gate_proj.weight", "shared_expert.down_proj.weight")
        weights = {"model.language_model.layers.0.mlp." + k: "w.safetensors" for k in names}
        self.manifest({"text_config": text}, {"weight_map": weights})
        summary = self.cli(command="size")["model_summary"]
        # Both routers and all experts are stored, not just the top 32.
        expected = 2 * 1024 * (96 + 1 + 3 * (96 * 384 + 1536))
        self.assertEqual(summary["layer_weight_bytes"], [expected])
        self.assertEqual(summary["top_k"], 32)
        del text["shared_expert_intermediate_size"]
        self.manifest({"text_config": text}, {"weight_map": weights})
        self.cli(command="size", code=2)

    def test_null_hf_defaults_do_not_mask_missing_dimensions(self):
        config = dict(LLAMA, num_hidden_layers=1, head_dim=None, num_key_value_heads=None,
                      kv_lora_rank=None, qk_rope_head_dim=None, quantization_config=None)
        self.manifest(config, frontier_index(config))
        model = load_model(self.config, self.index)
        self.assertEqual(model.kv_bytes_per_layer_tok, 2 * 64 * 128 * 2)
        self.assertEqual(model.weight_dtype, "bf16")
        for bad in (dict(config, hidden_size=None), dict(config, kv_lora_rank=512),
                    dict(config, head_dim=0), dict(config, quantization_config=False)):
            self.config.write_text(json.dumps(bad))
            with self.subTest(config=bad), self.assertRaises(ValueError):
                load_model(self.config, self.index)

    def test_fp8_inverse_scales_and_packed_experts(self):
        config = dict(DEEPSEEK, num_hidden_layers=1, first_k_dense_replace=0, num_local_experts=256)
        del config["n_routed_experts"]
        tensors = ["self_attn.q_a_proj.weight", "self_attn.q_a_proj.weight_scale_inv",
                   "mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
        self.manifest(config, {"weight_map": {"model.layers.0." + k: "w.safetensors" for k in tensors}})
        model = load_model(self.config, self.index)
        expected = 7168 * 1536 + 56 * 12 * 4 + 3 * 256 * 7168 * 2048
        self.assertEqual(model.layer_weight_bytes, (expected,))
        config["quantization_config"]["weight_block_size"] = [0, 128]
        self.config.write_text(json.dumps(config))
        self.cli(command="size", code=2)

    def test_safetensors_header_and_corruption(self):
        path = self.root / "w.safetensors"
        names = ["model.layers.0.self_attn.q_proj.weight", "model.norm.weight"]
        self.manifest(dict(LLAMA, num_hidden_layers=1), {"weight_map": dict.fromkeys(names, path.name)})
        header = json.dumps({names[0]: {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]},
                             names[1]: {"dtype": "BF16", "shape": [2], "data_offsets": [24, 28]}}).encode()
        header += b" " * (-len(header) % 8)
        data = struct.pack("<Q", len(header)) + header + struct.pack("<6f2H", *range(8))
        path.write_bytes(data)
        model = load_model(self.config, self.index, weight_dtype="int4_g128")
        self.assertEqual(model.layer_weight_bytes, (24,))
        self.assertEqual(model.shared_boundary_bytes["norm"], 4)
        for invalid in (data[:-1], data.replace(b"[2, 3]", b"[3, 3]"), struct.pack("<Q", 2**63)):
            path.write_bytes(invalid)
            self.cli(command="size", code=2)
        path.unlink()
        path.symlink_to(self.config)
        self.cli(command="size", code=2)

    def small(self, weights=(40, 40, 40, 40)):
        # MHA: one head of width 2, BF16 KV = 8 bytes per layer at context 1.
        config = dict(num_hidden_layers=len(weights), hidden_size=2, vocab_size=4,
                      num_attention_heads=1, intermediate_size=4)
        sizes = {f"model.layers.{i}.mlp.up_proj.weight": w for i, w in enumerate(weights)}
        self.manifest(config, {"weight_map": dict.fromkeys(sizes, "m.safetensors"), "tensor_bytes": sizes})
        self.hardware(dict(GPU, count=2, usable_memory_bytes=96))

    def test_json_size_limit_before_decode(self):
        for path in (self.config, self.index, self.fleet, self.root / "tensor_bytes.json",
                     self.root / "tensor_shapes.json"):
            with self.subTest(path=path.name):
                self.small()
                index = json.loads(self.index.read_text())
                del index["tensor_bytes"]
                self.index.write_text(json.dumps(index))
                with path.open("wb") as stream:
                    stream.truncate(100_000_001)
                with self.assertRaisesRegex(ValueError, "metadata size limit"):
                    if path == self.fleet:
                        load_fleet(path)
                    else:
                        load_model(self.config, self.index)
                self.cli(code=2)
                path.unlink()

    def test_single_stage_boundary_charge_and_custom_reserve(self):
        self.small((40,))
        index = json.loads(self.index.read_text())
        for name in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
            index["weight_map"][name] = "m.safetensors"
        self.index.write_text(json.dumps(index))
        bucket = dict(GPU, count=1, memory_bytes=100, workspace_bytes=8, runtime_overhead_bytes=4,
                      safety_reserve_bytes=4)
        self.hardware(bucket)
        local = self.cli("--ctx-len", "1")
        remote = self.cli("--ctx-len", "1", "--remote-boundary")
        for result in (local, remote):
            self.assert_plan(result)
        self.assertEqual(local["stages"][0]["headroom_bytes"], 32)
        self.assertEqual(remote["stages"][0]["headroom_bytes"], 0)
        self.hardware(dict(bucket, pending_bytes=1))
        self.cli("--ctx-len", "1", "--remote-boundary", code=1)

    def test_pending_exact_fit_and_exhaustion(self):
        self.small()
        for strategy in ("dp", "largest-remainder"):
            flags = ("--ctx-len", "1", "--strategy", strategy)
            self.hardware(dict(GPU, count=2, usable_memory_bytes=97, pending_bytes=0))
            self.assert_plan(self.cli(*flags))
            self.hardware(dict(GPU, count=2, usable_memory_bytes=97, pending_bytes=[1, 0]))
            out = self.cli(*flags)
            self.assert_plan(out)
            self.assertEqual(sorted(s["headroom_bytes"] for s in out["stages"]), [0, 1])
            for pending in ([0, 2], 2):
                self.hardware(dict(GPU, count=2, usable_memory_bytes=97, pending_bytes=pending))
                self.cli(*flags, code=1)

    def test_fully_offloaded_layers_still_need_an_available_slot(self):
        state = {"kv_elements_per_token": 0, "recurrent_bytes_per_sequence": 0}
        config = dict(LLAMA, num_hidden_layers=2, pu_planner={"layer_states": [state, state]})
        sizes = {f"model.layers.{i}.engram.table.weight": 100 for i in range(2)}
        self.manifest(config, {"weight_map": dict.fromkeys(sizes, "m.safetensors"),
                               "tensor_bytes": sizes, "tensor_active_bytes": dict.fromkeys(sizes, 0)})
        model = load_model(self.config, self.index)
        tiny = dict(GPU, count=1, memory_bytes=100)
        for strategy in ("dp", "largest-remainder"):
            for bucket in (tiny, dict(tiny, usable_memory_bytes=0),
                           dict(tiny, usable_memory_bytes=50, pending_bytes=50)):
                self.hardware(bucket)
                with self.subTest(strategy=strategy, bucket=bucket, interface="api"):
                    with self.assertRaises(Infeasible):
                        plan(model, load_fleet(self.fleet), strategy=strategy)
                with self.subTest(strategy=strategy, bucket=bucket, interface="cli"):
                    self.cli("--strategy", strategy, code=1)

            # One byte of remaining capacity makes exactly one slot eligible.
            self.hardware(dict(tiny, count=2, usable_memory_bytes=50, pending_bytes=[50, 49]))
            stage, = self.cli("--strategy", strategy)["stages"]
            self.assertEqual(stage["storage_bytes"], 200)
            self.assertEqual(stage["total_required_bytes"], 0)
            self.assertEqual(stage["headroom_bytes"], 1)
            slot = next(s for s in load_fleet(self.fleet) if s.available > 0)
            for count in (0, -1):
                with self.subTest(strategy=strategy, count=count), self.assertRaises(Infeasible):
                    plan(model, {slot: count}, strategy=strategy)

    def test_illegal_cuts_and_insufficient_memory(self):
        self.small()
        for strategy in ("dp", "largest-remainder"):
            self.cli("--ctx-len", "1", "--strategy", strategy, "--forbidden-cuts", "2", code=1)
        self.hardware(dict(GPU, memory_bytes=1_000_000_000))
        self.cli(code=1)

    def test_proportional_remainders_and_cut_repair(self):
        self.small((40,) * 7)
        self.hardware(dict(GPU, count=1, usable_memory_bytes=600),
                      dict(APPLE, count=1, usable_memory_bytes=300))
        args = ("--ctx-len", "1", "--strategy", "largest-remainder")
        self.assertEqual(self.cli(*args)["stages"][0]["layer_end"], 5)
        fixed = self.cli(*args, "--forbidden-cuts", "5")
        self.assert_plan(fixed)
        self.assertIn(fixed["stages"][0]["layer_end"], (4, 6))

    def test_remainders_use_all_capacity_but_only_top_slots(self):
        # Four layers, ten slots. 600/1500 wins two layers, not the three
        # it would win with the denominator truncated to the top four slots.
        self.small()
        self.hardware(dict(GPU, class_name="first", count=1, usable_memory_bytes=101, pending_bytes=1),
                      dict(GPU, class_name="second", count=8, usable_memory_bytes=100),
                      dict(GPU, class_name="largest", count=1, usable_memory_bytes=600))
        out = self.cli("--ctx-len", "1", "--strategy", "largest-remainder")
        self.assert_plan(out)
        self.assertEqual([(s["class_name"], s["layer_end"]) for s in out["stages"]],
                         [("largest", 2), ("first", 3), ("second", 4)])

    def test_hybrid_state_offload_and_wide_boundaries(self):
        options = {"boundary_bytes_per_token": [512, 2048, 3072, 512], "layer_states": [
            {"kv_elements_per_token": 0, "recurrent_bytes_per_sequence": 1024},
            {"kv_elements_per_token": 96},
            {"kv_elements_per_token": 32, "window_tokens": 8, "recurrent_bytes_per_sequence": 512},
        ]}
        config = {"text_config": dict(num_hidden_layers=3, hidden_size=256, num_attention_heads=4,
                                      vocab_size=65536, num_experts=96, num_experts_per_tok=32),
                  "pu_planner": options}
        prefix = "model.language_model.layers."
        table = prefix + "0.engram.table.weight"
        sizes = {table: 1 << 40, prefix + "0.kda.weight": 4096,
                 prefix + "1.mla.weight": 4096, prefix + "2.csa.weight": 10240}
        self.manifest(config, {"weight_map": dict.fromkeys(sizes, "w.safetensors"),
                               "tensor_bytes": sizes, "tensor_active_bytes": {table: 4096}})
        flags = ("--ctx-len", "32", "--batch-size", "3", "--kv-dtype", "fp8")
        summary = self.cli(*flags, command="size")["model_summary"]
        self.assertEqual(summary["top_k"], 32)
        self.assertEqual(summary["total_weight_bytes"], sum(sizes.values()))
        self.assertEqual(summary["layer_active_weight_bytes"], [8192, 4096, 10240])
        self.assertEqual(summary["layer_kv_bytes"], [0, 9216, 768])
        self.assertIsNone(summary["kv_bytes_per_layer_tok"])
        self.assertEqual(summary["layer_recurrent_bytes"], [3072, 0, 1536])
        bucket = dict(GPU, count=3, usable_memory_bytes=13312)
        for strategy in ("dp", "largest-remainder"):
            self.hardware(bucket)
            out = self.cli(*flags, "--strategy", strategy)
            stages = out["stages"]
            self.assertEqual([s["total_required_bytes"] for s in stages], [11264, 13312, 12544])
            self.assertEqual([s["output_bytes"] for s in stages], [6144, 9216, 1536])
            self.assertEqual(stages[0]["storage_bytes"], (1 << 40) + 4096)
            self.assertEqual([s["headroom_bytes"] for s in stages], [2048, 0, 768])
            self.hardware(dict(bucket, pending_bytes=1))
            self.cli(*flags, "--strategy", strategy, code=1)

    def test_hf_sliding_cache_respects_context_and_pending_memory(self):
        self.small((40, 40))
        config = dict(json.loads(self.config.read_text()), sliding_window=3,
                      layer_types=["sliding_attention", "full_attention"])
        self.config.write_text(json.dumps(config))
        model = load_model(self.config, self.index)
        self.assertEqual(model.summary(2, 2)["model_summary"]["layer_kv_bytes"], [32, 32])
        self.assertEqual(model.summary(10, 2)["model_summary"]["layer_kv_bytes"], [48, 160])
        self.hardware(dict(GPU, count=1, usable_memory_bytes=288))
        flags = ("--batch-size", "2", "--ctx-len", "10")
        stage, = self.cli(*flags)["stages"]
        self.assertEqual(stage["kv_bytes"], 208)
        self.assertEqual(stage["headroom_bytes"], 0)
        self.hardware(dict(GPU, count=1, usable_memory_bytes=288, pending_bytes=1))
        self.cli(*flags, code=1)
        for invalid in (dict(config, sliding_window=0), dict(config, layer_types=["full_attention"]),
                        dict(config, layer_types=["canary", "full_attention"])):
            self.config.write_text(json.dumps(invalid))
            self.cli(command="size", code=2)

    def test_hybrid_gated_projections_and_recurrent_reservations(self):
        text = dict(num_hidden_layers=2, hidden_size=512, vocab_size=65536,
                    num_attention_heads=8, num_key_value_heads=2, head_dim=64,
                    attn_output_gate=True, layer_types=["linear_attention", "full_attention"],
                    linear_num_key_heads=3, linear_key_head_dim=32,
                    linear_num_value_heads=6, linear_value_head_dim=48, linear_conv_kernel_dim=5)
        layouts = [{"kv_elements_per_token": 0, "recurrent_bytes_per_sequence": 49152},
                   {"kv_elements_per_token": 256}]
        config = {"text_config": text, "pu_planner": {"layer_states": layouts}}
        prefix = "model.language_model.layers."
        values = 6 * 48
        qkv = 2 * 3 * 32 + values
        # The fused and unfused layouts store the same number of BF16 elements.
        linear = 512 * (qkv + 2 * values + 2 * 6) + qkv * 5 + 2 * 6 + 48
        gated = 512 * (2 * 8 * 64 + 2 * 2 * 64 + 8 * 64)
        for projections in (("qkvz", "ba"), ("qkv", "z", "a", "b")):
            names = ["in_proj_" + p + ".weight" for p in projections]
            names.extend(("conv1d.weight", "out_proj.weight", "norm.weight", "A_log", "dt_bias"))
            tensors = [prefix + "0.linear_attn." + name for name in names]
            tensors.extend(prefix + "1.self_attn." + p + "_proj.weight" for p in "qkvo")
            index = {"weight_map": dict.fromkeys(tensors, "w.safetensors")}
            self.manifest(config, index)
            self.hardware(GPU)
            result = self.cli("--batch-size", "3", "--ctx-len", "17")
            summary = result["model_summary"]
            self.assertEqual(summary["layer_weight_bytes"], [2 * linear, 2 * gated])
            self.assertEqual(summary["layer_recurrent_bytes"], [3 * 49152, 0])
            self.assertEqual(summary["layer_kv_bytes"], [0, 3 * 17 * 256 * 2])
            self.assertEqual(result["stages"][0]["total_required_bytes"],
                             2 * (linear + gated) + 3 * (49152 + 17 * 256 * 2))

        # Neither a layer type nor projection names determine the state dtype.
        for types in (text["layer_types"], None):
            self.manifest(dict(text, layer_types=types), index)
            self.cli(command="size", code=2)
        for invalid in (dict(text, attn_output_gate="canary"), dict(text, linear_key_head_dim=-1)):
            self.manifest(dict(config, text_config=invalid), index)
            self.cli(command="size", code=2)
        index["weight_map"][prefix + "0.linear_attn.canary.weight"] = "w.safetensors"
        self.manifest(config, index)
        self.cli(command="size", code=2)

    def test_dp_ranks_equal_work_by_actual_cut_payload(self):
        self.small((40,) * 3)
        config = json.loads(self.config.read_text())
        for expected, widths in ((1, [4, 4, 4096, 4]), (2, [4, 4096, 4, 4])):
            config["pu_planner"] = {"boundary_bytes_per_token": widths}
            self.config.write_text(json.dumps(config))
            out = self.cli("--ctx-len", "1")
            self.assert_plan(out)
            self.assertEqual(out["stages"][0]["layer_end"], expected)
            self.assertAlmostEqual(out["t_ring_ms"], 1000 * (0.3 + 12 / 1245000 + 144 / 500e9))

    def test_mx_blocks_and_mixed_precision(self):
        config = dict(LLAMA, num_hidden_layers=1, quantization_config={"quant_method": "mxfp4", "bits": 4})
        a, b, c = ("model.layers.0." + k for k in ("mlp.up_proj.weight", "custom.weight", "input_layernorm.weight"))
        self.manifest(config, {"weight_map": dict.fromkeys([a, b, c], "m.safetensors"),
                               "tensor_shapes": {b: [3, 33]}, "tensor_dtypes": {b: "mxfp8", c: "bf16"}})
        for dtype, block in (("auto", 17), ("mxfp4", 17), ("mxfp8", 33)):
            summary = self.cli("--weight-dtype", dtype, command="size")["model_summary"]
            self.assertEqual(summary["layer_weight_bytes"], [28672 * (8192 // 32) * block + 6 * 33 + 8192 * 2])

    def test_reject_inconsistent_manifest_layouts(self):
        self.small((40,))
        config = dict(json.loads(self.config.read_text()), num_experts=64)
        index = json.loads(self.index.read_text())
        name = next(iter(index["weight_map"]))
        for k in (0, 33, True):
            self.manifest(dict(config, num_experts_per_tok=k), index)
            self.cli(command="size", code=2)
        for layout in ([], [{}], [{"kv_elements_per_token": -1}],
                       [{"kv_elements_per_token": 1, "window_tokens": 0}],
                       [{"kv_elements_per_token": 0, "recurrent_bytes_per_sequence": -1}]):
            self.manifest(dict(config, pu_planner={"layer_states": layout}), index)
            with self.assertRaises(ValueError):
                load_model(self.config, self.index)
        for width in ([4], [4, -1], False):
            self.manifest(dict(config, pu_planner={"boundary_bytes_per_token": width}), index)
            self.cli(command="size", code=2)
        for active in ({name: 41}, {name: -1}, {"unknown": 0}):
            self.manifest(config, dict(index, tensor_active_bytes=active))
            self.cli(command="size", code=2)

    def test_dp_inventory_order_and_cost(self):
        self.small((40, 120, 40))
        self.hardware(dict(GPU, count=1, usable_memory_bytes=128),
                      dict(APPLE, count=2, usable_memory_bytes=48))
        model = load_model(self.config, self.index)
        result = plan(model, load_fleet(self.fleet), ctx_len=1)
        self.assertEqual([s["class_name"] for s in result["stages"]],
                         [APPLE["class_name"], GPU["class_name"], APPLE["class_name"]])
        self.hardware(dict(GPU, count=1, usable_memory_bytes=128),
                      dict(APPLE, count=1, usable_memory_bytes=48))
        with self.assertRaises(Infeasible):
            plan(model, load_fleet(self.fleet), ctx_len=1)
        self.hardware(dict(GPU, count=1, uplink_mbps=0.00001), APPLE)
        fast = plan(model, load_fleet(self.fleet), ctx_len=1)
        self.assertEqual(fast["stages"][0]["class_name"], APPLE["class_name"])

    def test_dp_sendme_and_heterogeneous_pending_histogram(self):
        self.small((40,) * 80)
        self.hardware(dict(GPU, count=1000, usable_memory_bytes=4800,
                           pending_bytes=list(range(1000)), uplink_mbps=40))
        result = self.cli("--ctx-len", "1")
        self.assert_plan(result)
        self.assertEqual(result["stage_count"], 1)
        stage = result["stages"][0]
        self.assertEqual(stage["available_bytes"], 4800 - stage["pending_bytes"])
        # 4 B per hidden state, two hops, RTT 200 ms, 500-cell stream credit.
        hop = 0.1 + 4 / (500 * 498 / 0.2)
        self.assertAlmostEqual(result["t_ring_ms"], 1000 * (2 * hop + 80 * 48 / 500e9))

    def test_many_binding_inventories_do_not_reuse_the_fastest_class(self):
        self.small((40,) * 14)
        buckets = [dict(GPU, count=1, class_name=f"GPU_{bw}GBs", usable_memory_bytes=48,
                        mem_bw_gbps=bw) for bw in range(200, 214)]
        self.hardware(*buckets)
        output = self.cli("--ctx-len", "1")
        self.assert_plan(output)
        self.assertCountEqual([s["class_name"] for s in output["stages"]],
                              [s["class_name"] for s in buckets])

    def test_repartition_after_timing_shortlist_exhaustion(self):
        # Remote ends need 64 B each, every other layer 48 B. Only a large
        # slot can host either end or the indivisible [15, 17) block. The
        # relaxed timing path uses 17 large slots, but only 14 exist.
        self.small((40,) * 32)
        index = json.loads(self.index.read_text())
        for name in ("model.embed_tokens.weight", "lm_head.weight"):
            index["weight_map"][name] = "m.safetensors"
        self.index.write_text(json.dumps(index))
        large = [dict(GPU, count=1, class_name=f"large_{i}", usable_memory_bytes=96,
                      mem_bw_gbps=1000 + i) for i in range(14)]
        small = dict(GPU, count=6, class_name="small", usable_memory_bytes=50,
                     pending_bytes=[2] * 6)
        for strategy in ("dp", "largest-remainder"):
            args = ("--ctx-len", "1", "--strategy", strategy, "--remote-boundary",
                    "--forbidden-cuts", "16")
            self.hardware(*large, small)
            output = self.cli(*args)
            self.assert_plan(output)
            stages = output["stages"]
            self.assertEqual(len(stages), 20)
            self.assertCountEqual([s["class_name"] for s in stages],
                                  [s["class_name"] for s in large] + ["small"] * 6)
            self.assertIn((15, 17), [(s["layer_start"], s["layer_end"]) for s in stages])
            # Aggregate bytes still suffice. Losing a single small slot leaves
            # only 29 interior layer positions after charging both boundaries.
            self.hardware(*large, dict(small, pending_bytes=[2] * 5 + [3]))
            self.cli(*args, code=1)

    def test_capacity_shortfall_at_spikes_and_remote_boundaries(self):
        # Aggregate bytes suffice, but two blocks compete for one eligible slot.
        weights = [350 + i * 47 % 180 for i in range(118)]
        fast = [dict(GPU, class_name=f"fast_{i}", count=1, usable_memory_bytes=3600,
                     mem_bw_gbps=5000 + i) for i in range(13)]
        medium = [dict(GPU, class_name=f"medium_{i}", count=1, usable_memory_bytes=400 + i * 160,
                       mem_bw_gbps=100 + i) for i in range(30)]
        for remote in (False, True):
            self.small(weights if remote else weights + [8000, 8000])
            flags = ["--ctx-len", "1"]
            if remote:
                index = json.loads(self.index.read_text())
                for name in ("model.embed_tokens.weight", "lm_head.weight"):
                    index["weight_map"][name] = "m.safetensors"
                    index["tensor_bytes"][name] = 7500
                self.index.write_text(json.dumps(index))
                flags.append("--remote-boundary")
            large = dict(GPU, class_name="big", count=1, mem_bw_gbps=50,
                         usable_memory_bytes=8200 if remote else 8008)
            self.hardware(large, *fast, *medium)
            for strategy in ("dp", "largest-remainder"):
                with self.subTest(remote=remote, strategy=strategy):
                    self.cli(*flags, "--strategy", strategy, code=1, timeout=0.8)
            # Restore the second eligible slot. Even after timing refinement
            # exhausts its budget, both heavy blocks must be placed exactly once.
            self.hardware(dict(large, count=2), *fast, *medium)
            output = self.cli(*flags, timeout=3)
            self.assert_plan(output)
            self.assertEqual(sum(s["class_name"] == "big" for s in output["stages"]), 2)

    def test_bounded_capacity_frontier_without_spikes(self):
        # Slot k fits at most k layers: even 25 * 1030 < 26 * 1000.
        # Every capacity is a real span. The byte and maximum-block bounds
        # pass, but no ordering can fit the 326th layer on these 25 slots.
        fleet = [dict(GPU, class_name=f"GPU_{k}", count=1, usable_memory_bytes=1030 * k,
                      mem_bw_gbps=100 + k) for k in range(1, 26)]
        self.small([1022] * 25 + [992] * 301)
        self.hardware(*fleet)
        self.cli("--ctx-len", "1", code=1, timeout=1)
        self.hardware(*fleet, dict(GPU, count=1, usable_memory_bytes=1000))
        self.assert_plan(self.cli("--ctx-len", "1"))

    def test_thousand_performance_buckets_reserve_interior_capacity(self):
        self.small((40,) * 39 + (80,) + (40,) * 40)
        self.hardware(dict(GPU, count=1, class_name="large", usable_memory_bytes=88),
                      *(dict(GPU, count=1, class_name=f"small_{i}", usable_memory_bytes=80,
                             pending_bytes=i % 32, mem_bw_gbps=1000 + i) for i in range(999)))
        output = self.cli("--ctx-len", "1")
        self.assert_plan(output)
        stages = output["stages"]
        self.assertEqual(stages[39]["class_name"], "large")
        self.assertEqual(len({s["class_name"] for s in stages}), 80)
        for stage in stages:
            if stage["class_name"] != "large":
                pending = int(stage["class_name"].split("_")[1]) % 32
                self.assertEqual(stage["pending_bytes"], pending)
                self.assertEqual(stage["available_bytes"], 80 - pending)

    def test_bandwidth_order_only_for_read_bound_classes(self):
        self.small()
        model = load_model(self.config, self.index)
        for flops, expected in ((50, "fast_memory"), (0.01, "balanced")):
            self.hardware(dict(GPU, class_name="balanced", count=1, usable_memory_bytes=192),
                          dict(GPU, class_name="fast_memory", count=1, usable_memory_bytes=192,
                               mem_bw_gbps=1000, compute_tflops=flops))
            output = plan(model, load_fleet(self.fleet), ctx_len=1)
            self.assertEqual([s["class_name"] for s in output["stages"]], [expected])

    def test_dp_chooses_more_stages_if_one_slow_hop_costs_more(self):
        self.small()
        self.hardware(dict(GPU, count=1, usable_memory_bytes=192, uplink_mbps=0.00001),
                      dict(APPLE, count=2, usable_memory_bytes=96))
        result = self.cli("--ctx-len", "1")
        self.assert_plan(result)
        self.assertEqual([s["class_name"] for s in result["stages"]], [APPLE["class_name"]] * 2)

    def test_extreme_rates_rejected_by_loader_api_and_cli(self):
        self.small((40,))
        model = load_model(self.config, self.index)
        slot = next(iter(load_fleet(self.fleet)))
        for field in ("uplink_mbps", "mem_bw_gbps", "compute_tflops"):
            for value in (1e-320, 1e308):
                with self.subTest(field=field, value=value):
                    rates = {field: value}
                    self.hardware(dict(GPU, **rates))
                    with self.assertRaises(ValueError):
                        load_fleet(self.fleet)
                    with self.assertRaises(ValueError):
                        plan(model, {replace(slot, **rates): 1}, ctx_len=1)
                    self.cli("--ctx-len", "1", code=2)

    def test_normal_rate_overflow_in_stage_or_final_milliseconds(self):
        for weight in (6_000_000_000, 40_000_000):
            self.small((weight,))
            self.hardware(dict(GPU, count=1, mem_bw_gbps=3e-308))
            model, fleet = load_model(self.config, self.index), load_fleet(self.fleet)
            for strategy in ("dp", "largest-remainder"):
                with self.subTest(weight=weight, strategy=strategy):
                    with self.assertRaisesRegex(ValueError, "timing"):
                        plan(model, fleet, ctx_len=1, strategy=strategy)
                    self.cli("--ctx-len", "1", "--strategy", strategy, code=2)

    def test_malformed_fleet_and_identity_rejected(self):
        self.small()
        for key in ("peer_id", "node_id", "ip", "host", "address", "onion", "PEER_ID"):
            self.hardware(dict(GPU, **{key: "canary"}))
            self.cli(code=2)
        for invalid in ({"classes": [GPU], "node_id": "canary"}, [dict(GPU, class_name="canary.onion")],
                        [dict(GPU, class_name="192.0.2.1")], [dict(GPU, pending_bytes=[{"ip": "canary"}])],
                        [dict(GPU, pending_bytes=-1)], [dict(GPU, count=True)], [dict(GPU, count=0)],
                        [dict(GPU, uplink_mbps=-1)], [dict(GPU, usable_memory_bytes=10**15)], [{}], []):
            self.fleet.write_text(json.dumps(invalid))
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                load_fleet(self.fleet)

    def test_tensor_validation_errors_do_not_include_manifest_names(self):
        self.small((40,))
        for name, hint in (
            ("model.layers.0.canary.weight", "projection width"),
            ("model.layers.0.self_attn.canary.weight", "tensor shape"),
            ("model.layers.0.canary", "tensor suffix"),
            ("model.canary.weight", "boundary tensor"),
        ):
            with self.subTest(hint=hint):
                self.index.write_text(json.dumps({"weight_map": {name: "m.safetensors"}}))
                with self.assertRaisesRegex(ValueError, hint) as caught:
                    load_model(self.config, self.index)
                self.assertNotIn("canary", str(caught.exception))
                self.cli(code=2)

    def test_cli_does_not_echo_paths_or_rejected_arguments(self):
        self.small((40,))
        # The CLI helper checks empty stdout, no traceback and no canary in stderr.
        for flags in (("--canary",), ("--weight-dtype", "canary"), ("--ctx-len", "canary"),
                      ("--forbidden-cuts", "canary"), ("--index", self.root / "canary.json")):
            with self.subTest(flags=flags):
                self.cli(*flags, code=2)
        index = json.loads(self.index.read_text())
        index["tensor_bytes"] = "missing-canary.json"
        self.index.write_text(json.dumps(index))
        for command in ("size", "plan"):
            with self.subTest(command=command):
                self.cli(command=command, code=2)

    def test_custom_tensor_names_stay_private_on_success_and_header_mismatch(self):
        self.small((40,))
        name = "model.layers.0.canary.weight"
        shard = self.root / "canary.safetensors"
        self.index.write_text(json.dumps({"weight_map": {name: shard.name}, "tensor_bytes": {name: 40}}))
        for command in ("size", "plan"):
            result = self.cli("--ctx-len", "1", command=command)
            self.assertEqual(result["model_summary"]["layer_weight_bytes"], [40])
            self.assertNotIn("canary", json.dumps(result))
        header = json.dumps({name: {"dtype": "U8", "shape": [39], "data_offsets": [0, 39]}}).encode()
        shard.write_bytes(struct.pack("<Q", len(header)) + header + bytes(39))
        for command in ("size", "plan"):
            self.cli("--ctx-len", "1", command=command, code=2)

    def test_unindexed_shard_tensors_and_invalid_metadata_stay_private(self):
        self.small((40,))
        name = "model.layers.0.mlp.up_proj.weight"
        shard = self.root / "m.safetensors"
        descriptor = {"dtype": "U8", "shape": [40], "data_offsets": [0, 40]}
        header = {name: descriptor, "__metadata__": {"format": "pt", "source": "canary"}}

        def write_header(entries, size):
            raw = json.dumps(entries).encode()
            shard.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(size))

        write_header(header, 40)
        self.assertNotIn("canary", json.dumps(self.cli(command="size")))
        unlisted = {"dtype": "U8", "shape": [1], "data_offsets": [40, 41]}
        for entries, size in (({**header, "model.layers.0.canary.weight": unlisted}, 41),
                              ({**header, "__metadata__": {"canary": [1]}}, 40)):
            write_header(entries, size)
            with self.assertRaises(ValueError) as caught:
                load_model(self.config, self.index)
            self.assertNotIn("canary", str(caught.exception))
            for command in ("size", "plan"):
                self.cli(command=command, code=2)

    def test_tensor_element_count_is_bounded_before_sizing(self):
        self.small((40,))
        name = "model.layers.0.canary.weight"
        shape = [1 << 32, 1 << 32]
        self.index.write_text(json.dumps({"weight_map": {name: "w.safetensors"},
                                          "tensor_shapes": {name: shape}}))
        with self.assertRaisesRegex(ValueError, "element count"):
            load_model(self.config, self.index)
        self.cli(command="size", code=2)

    def test_library_and_cli_omit_rejected_manifest_filenames(self):
        self.small((40,))
        name = "model.layers.0.mlp.up_proj.weight"
        for index in ({"weight_map": {name: "w.safetensors"}, "tensor_shapes": "canary.json"},
                      {"weight_map": {name: "canary" * 64 + ".safetensors"}}):
            with self.subTest(sidecar="tensor_shapes" in index):
                self.index.write_text(json.dumps(index))
                with self.assertRaises(ValueError) as caught:
                    load_model(self.config, self.index)
                self.assertNotIn("canary", str(caught.exception))
                self.cli(command="size", code=2)

    @unittest.skipUnless(hasattr(os, "O_NOFOLLOW"), "requires no-follow file opens")
    def test_sidecar_symlink_swap_after_validation(self):
        self.small((40,))
        sidecar = self.root / "canary.json"
        sidecar.write_text("{}")
        index = json.loads(self.index.read_text())
        index["tensor_shapes"] = sidecar.name
        self.index.write_text(json.dumps(index))
        target = self.root / "outside.json"
        target.write_text("{}")
        real_open = os.open

        def swap_then_open(path, flags):
            if Path(path) == sidecar:
                sidecar.unlink()
                sidecar.symlink_to(target)
            return real_open(path, flags)

        with patch.object(os, "open", swap_then_open), self.assertRaises(ValueError) as caught:
            load_model(self.config, self.index)
        self.assertTrue(sidecar.is_symlink())
        self.assertNotIn("canary", str(caught.exception))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires named pipes")
    def test_nonregular_json_inputs_do_not_wait_for_writers(self):
        for path in (self.config, self.index, self.fleet):
            with self.subTest(path=path.name):
                self.small()
                path.unlink()
                os.mkfifo(path)
                self.cli(code=2, timeout=3)
                path.unlink()

    def test_bad_args_and_malformed_or_incomplete_manifests(self):
        self.small()
        for flag, value in (("--ctx-len", "-1"), ("--batch-size", "0"), ("--forbidden-cuts", "4"),
                            ("--kv-dtype", "int4"), ("--weight-dtype", "float")):
            self.cli(flag, value, code=2)
        for path in (self.index, self.config, self.fleet):
            for text in ("{", "{}", '{"a":1,"a":2}', '[NaN]'):
                self.small()
                path.write_text(text)
                self.cli(code=2)
        self.small()
        index = json.loads(self.index.read_text())
        index["weight_map"][next(iter(index["weight_map"]))] = "../weights.safetensors"
        self.index.write_text(json.dumps(index))
        self.cli(code=2)
        self.small()
        config = json.loads(self.config.read_text())
        config["num_hidden_layers"] += 1
        self.config.write_text(json.dumps(config))
        self.cli(code=2)
