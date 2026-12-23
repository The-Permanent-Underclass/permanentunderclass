"""Issue #28 regression: CPU preflight evidence boundaries and CLI exits."""

import io
import json
import math
import struct
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

from python.pu_planner import InsufficientEvidence, load_fleet, load_model, plan
from python.pu_planner.__main__ import main as planner_main



class CpuEvidenceBoundaries(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value))
        return path

    def shard(self, header, end):
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        (self.root / "model.safetensors").write_bytes(
            struct.pack("<Q", len(raw)) + raw + bytes(end))

    def cpu_shapes(self):
        shapes = {"model.embed_tokens.weight": [16, 8], "model.norm.weight": [8]}
        for layer in range(2):
            prefix = f"model.layers.{layer}."
            for norm in ("input_layernorm", "post_attention_layernorm"):
                shapes[prefix + norm + ".weight"] = [8]
            for p in "qkvo":
                shapes[prefix + f"self_attn.{p}_proj.weight"] = [8 if p in "qo" else 4, 8]
            for p in ("gate", "up", "down"):
                shapes[prefix + f"mlp.{p}_proj.weight"] = [8, 16] if p == "down" else [16, 8]
        return shapes

    def cpu_model(self, config, *, mutate=None, metadata=None):
        shapes = self.cpu_shapes()
        if mutate:
            mutate(shapes)
        header, end = {}, 0
        for name, shape in shapes.items():
            size = 2 * math.prod(shape)
            header[name] = dict(dtype="BF16", shape=shape, data_offsets=[end, end + size])
            end += size
        self.shard(header, end)
        index = self.write("index.json", dict(
            weight_map=dict.fromkeys(shapes, "model.safetensors"), **(metadata or {})))
        return load_model(self.write("config.json", config), index)

    def base_config(self):
        return dict(model_type="llama", hidden_size=8, num_hidden_layers=2,
                    num_attention_heads=2, num_key_value_heads=1, intermediate_size=16,
                    vocab_size=16, rms_norm_eps=1e-6, max_position_embeddings=4_000_000,
                    tie_word_embeddings=True)

    def fleet(self, capacity):
        return load_fleet(self.write("fleet.json", [dict(
            class_name="CPU", memory_bytes=capacity,
            usable_memory_bytes=capacity, count=1)]))

    def test_unconsumed_or_non_stage_tensors_are_insufficient_not_infeasible(self):
        config = self.base_config()
        # A header tensor the closed opset-1 inventory never consumes must not
        # yield CPU admission evidence; explicit bytes let load_model succeed.
        extra = "model.layers.0.mlp.extra.weight"
        model = self.cpu_model(
            config,
            mutate=lambda shapes: shapes.__setitem__(extra, [4, 4]),
            metadata={"tensor_bytes": {extra: 32}},
        )
        self.assertIsNone(model.cpu_layout)
        with self.assertRaises(InsufficientEvidence):
            plan(model, self.fleet(1 << 30), profile="local-cpu", split=1, ctx_len=10)

        # Physical F16 stage weights remain unproven even with a valid header.
        shapes = self.cpu_shapes()
        header, end = {}, 0
        for name, shape in shapes.items():
            dtype = "F16" if name == "model.layers.0.mlp.up_proj.weight" else "BF16"
            width = 2 if dtype in ("BF16", "F16") else 1
            size = width * math.prod(shape)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[end, end + size])
            end += size
        self.shard(header, end)
        index = self.write("index.json", {
            "weight_map": dict.fromkeys(shapes, "model.safetensors")})
        half = load_model(self.write("config.json", config), index)
        self.assertIsNone(half.cpu_layout)
        with self.assertRaises(InsufficientEvidence):
            plan(half, self.fleet(1 << 30), profile="local-cpu", split=1, ctx_len=10)

        # Declaration of routed fan-out without gate+expert inventory is also
        # insufficient evidence, never a capacity or malformed-input error.
        router_cfg = dict(config, num_routed_experts=2, router_top_k=2)
        model = self.cpu_model(router_cfg)
        self.assertIsNone(model.cpu_layout)
        with self.assertRaises(InsufficientEvidence):
            plan(model, self.fleet(1 << 30), profile="local-cpu", split=1, ctx_len=10)

    def test_physical_f16_client_boundary_can_still_preflight(self):
        shapes = self.cpu_shapes()
        header, end = {}, 0
        for name, shape in shapes.items():
            dtype = "F16" if not name.startswith("model.layers.") else "BF16"
            size = 2 * math.prod(shape)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[end, end + size])
            end += size
        self.shard(header, end)
        index = self.write("index.json", {
            "weight_map": dict.fromkeys(shapes, "model.safetensors")})
        model = load_model(self.write("config.json", self.base_config()), index)
        result = plan(model, self.fleet(1 << 30), profile="local-cpu", split=1, ctx_len=10)
        self.assertEqual(result["evidence"], "cpu_preflight")
        self.assertFalse(result["admitted"])
        # F16 client mapping (272 B) is smaller than anchor+logits+2 payloads
        # (830 B), so the client pays FP32 logical weights (544 B) + 830 B.
        self.assertEqual(result["client_weight_bytes"], 4 * (128 + 8))
        self.assertEqual(result["client_required_bytes"], 1374)

    def test_cli_local_cpu_exact_one_below_and_malformed_split(self):
        config = self.base_config()
        model = self.cpu_model(config)
        result = plan(model, self.fleet(1 << 30), profile="local-cpu", split=1, ctx_len=10)
        total = result["total_required_bytes"]
        self.fleet(total)
        args = ["plan", "--config", str(self.root / "config.json"),
                "--index", str(self.root / "index.json"),
                "--fleet", str(self.root / "fleet.json"),
                "--profile", "local-cpu", "--split", "1",
                "--ctx-len", "10", "--json"]
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(planner_main(args), 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["evidence"], "cpu_preflight")
        self.assertFalse(payload["admitted"])
        self.assertEqual(payload["headroom_bytes"], 0)
        self.assertEqual(stderr.getvalue(), "")

        self.fleet(total - 1)
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            self.assertEqual(planner_main(args), 1)
        self.assertEqual(stdout.getvalue(), "")
        self.assertTrue(stderr.getvalue().startswith("infeasible:"))

        # Missing/invalid split or remote local-cpu boundary: invalid input vs insufficient proof.
        base = ["plan", "--config", str(self.root / "config.json"),
                "--index", str(self.root / "index.json"),
                "--fleet", str(self.root / "fleet.json"),
                "--profile", "local-cpu", "--ctx-len", "10"]
        for extra, code, prefix in [
            (["--split", "0"], 2, "invalid input:"),
            (["--split", "2"], 2, "invalid input:"),
            (["--split", "1", "--remote-boundary"], 1, "insufficient_evidence:"),
            ([], 1, "insufficient_evidence:"),
        ]:
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()) as err:
                self.assertEqual(planner_main(base + extra), code)
                self.assertTrue(err.getvalue().startswith(prefix))


if __name__ == "__main__":
    unittest.main()
