"""Issue #28 regression: complete MoE inventories share Python/Rust byte rulers."""

import json
import math
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from python.pu_planner import Infeasible, load_fleet, load_model, plan

CORPUS = Path(__file__).resolve().parents[1] / "contracts/fixtures/planner-v1.json"
STRATEGIES = ("dp", "largest-remainder")
# Complete gate + every routed expert projection, not just metadata/evidence.
EXPECTED = {
    "qwen3-moe-sampling-only": (2_408_448, 256, None),
    "router-and-sampling": (4_030_464, 1024, 32),
    "matching-expert-pools": (525_312, 768, 3),
}


class CompleteMoEInventory(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.contract = json.loads(CORPUS.read_text())
        self.cases = {c["id"]: c for c in self.contract["cases"]}

    def write(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value))
        return path

    def shard(self, header, total):
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        (self.root / "model.safetensors").write_bytes(
            struct.pack("<Q", len(raw)) + raw + bytes(total))

    def build(self, case_id, width=8):
        case = self.cases[case_id]
        expected = case["expected"]
        config = case["config"]
        hidden = config["hidden_size"]
        heads = expected["heads"]
        kv_heads = expected["kv_heads"]
        head_dim = expected["head_dim"]
        experts = expected["experts"]
        q = heads * head_dim
        kv = kv_heads * head_dim
        shapes = {
            "self_attn.q_proj": [q, hidden],
            "self_attn.k_proj": [kv, hidden],
            "self_attn.v_proj": [kv, hidden],
            "self_attn.o_proj": [hidden, q],
            "mlp.gate": [experts, hidden],
        }
        for expert in range(experts):
            shapes[f"mlp.experts.{expert}.gate_proj"] = [width, hidden]
            shapes[f"mlp.experts.{expert}.up_proj"] = [width, hidden]
            shapes[f"mlp.experts.{expert}.down_proj"] = [hidden, width]
        header, end = {}, 0
        for suffix, shape in shapes.items():
            size = 2 * math.prod(shape)
            header[f"model.layers.0.{suffix}.weight"] = dict(
                dtype="BF16", shape=shape, data_offsets=[end, end + size])
            end += size
        self.shard(header, end)
        index = self.write("index.json", {
            "weight_map": dict.fromkeys(header, "model.safetensors")})
        model = load_model(self.write("config.json", config), index)
        return model, end

    def fleet(self, capacity):
        return load_fleet(self.write("fleet.json", [dict(
            class_name="slot", memory_bytes=capacity,
            usable_memory_bytes=capacity, count=1)]))

    def test_complete_expert_inventories_match_expected_bytes_and_both_strategies(self):
        self.assertEqual(set(EXPECTED), set(EXPECTED) & set(self.cases))
        for case_id, (stored, kv, router) in EXPECTED.items():
            with self.subTest(case=case_id):
                case = self.cases[case_id]
                self.assertEqual(case["expected"]["bf16_kv"], kv)
                self.assertEqual(case["expected"]["router"], router)
                model, size = self.build(case_id)
                self.assertEqual(size, stored)
                self.assertEqual(model.layer_weight_bytes, (stored,))
                self.assertEqual(model.kv_bytes_per_layer_tok, kv)
                self.assertEqual(model.top_k, router)
                ctx = 11
                total = stored + ctx * kv
                for strategy in STRATEGIES:
                    with self.subTest(case=case_id, strategy=strategy):
                        stage, = plan(model, self.fleet(total), ctx_len=ctx,
                                      strategy=strategy)["stages"]
                        self.assertEqual(stage["total_required_bytes"], total)
                        self.assertEqual(stage["headroom_bytes"], 0)
                        with self.assertRaises(Infeasible):
                            plan(model, self.fleet(total - 1), ctx_len=ctx,
                                 strategy=strategy)

    def test_expert_width_comes_from_header_not_fixture_label(self):
        case_id = "matching-expert-pools"
        base, base_size = self.build(case_id)
        wider, wider_size = self.build(case_id, width=9)
        self.assertEqual(wider_size - base_size, 24 * 3 * (9 - 8) * 192 * 2)
        self.assertGreater(wider.layer_weight_bytes[0], base.layer_weight_bytes[0])
        # KV and router fan-out stay unchanged while stored bytes follow the header.
        self.assertEqual(wider.kv_bytes_per_layer_tok, base.kv_bytes_per_layer_tok)
        self.assertEqual(wider.top_k, 3)


if __name__ == "__main__":
    unittest.main()
