"""Adversarial regression tests for pu_planner (Issue #19): wire/header bombs,
manifest path escapes, identity/canary leakage, inventory accounting and DP repair.
"""

import json
import os
import socket
import struct
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from pu_planner import Infeasible, load_fleet, load_model, plan

ROOT = Path(__file__).resolve().parents[1]

# One layer MHA: BF16 KV = 2 * 1 * 2 * 2 = 8 B/layer/token.
CFG1 = {
    "num_hidden_layers": 1, "hidden_size": 2, "vocab_size": 4,
    "num_attention_heads": 1, "intermediate_size": 4, "torch_dtype": "bfloat16",
}
TENSOR1 = "model.layers.0.mlp.up_proj.weight"
GPU = {"class_name": "24GB_GPU", "memory_bytes": 24_000_000_000,
       "usable_memory_bytes": 1_000_000_000, "count": 1}


def st_bytes(entries, payload_len):
    """Build a safetensors file. entries: name -> (dtype, shape, start, end)."""
    header = {name: {"dtype": dt, "shape": sh, "data_offsets": [a, b]}
              for name, (dt, sh, a, b) in entries.items()}
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + b"\0" * payload_len


class RedTeamTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "config.json"
        self.index = self.root / "model.safetensors.index.json"
        self.fleet = self.root / "fleet.json"

    def write(self, config=None, index=None, fleet=None):
        self.config.write_text(json.dumps(CFG1 if config is None else config))
        self.index.write_text(json.dumps(
            {"weight_map": {TENSOR1: "m.safetensors"}} if index is None else index))
        self.fleet.write_text(json.dumps(
            {"classes": [GPU]} if fleet is None else fleet))

    def run_cli(self, *extra, command="plan", timeout=8):
        args = [sys.executable, "-m", "pu_planner", command,
                "--config", str(self.config), "--index", str(self.index), "--json", *extra]
        if command == "plan":
            args += ["--fleet", str(self.fleet)]
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)

    def assert_exit2(self, *extra, command="plan", timeout=8):
        run = self.run_cli(*extra, command=command, timeout=timeout)
        self.assertEqual(run.returncode, 2, (run.stdout, run.stderr))
        self.assertEqual(run.stdout, "")
        self.assertNotIn("Traceback", run.stderr)
        return run

    # --- S2: length-prefix OOM bombs, truncation/corruption, header integrity ---
    def test_safetensors_prefix_bombs_rejected_bounded(self):
        self.write()
        shard = self.root / "m.safetensors"
        # Sparse huge file: header length over cap must be rejected without reading body.
        with shard.open("wb") as f:
            f.write(struct.pack("<Q", 100_000_001))
            f.truncate(2_000_000_000)
        run = self.run_cli(command="size", timeout=5)
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertNotIn("Traceback", run.stderr)
        for prefix in (struct.pack("<Q", 2**64 - 1), struct.pack("<Q", 2**63)):
            shard.write_bytes(prefix)
            self.assert_exit2(command="size")
        # Truncated prefix and length pointing past EOF (truncated wire frame).
        for data in (b"", b"\x01\x02\x03", struct.pack("<Q", 64) + b"{}"):
            shard.write_bytes(data)
            self.assert_exit2(command="size")

    def test_safetensors_corrupt_frames_and_duplicate_header(self):
        self.write()
        shard = self.root / "m.safetensors"
        good = st_bytes({TENSOR1: ("F32", [2, 3], 0, 24)}, 24)
        shard.write_bytes(good)
        self.assertEqual(self.run_cli(command="size").returncode, 0)
        bad_frames = [
            good[:-1],                                             # truncated payload
            st_bytes({TENSOR1: ("F32", [3, 3], 0, 24)}, 24),       # shape/offset mismatch
            st_bytes({TENSOR1: ("F7", [2, 3], 0, 24)}, 24),        # unknown dtype
            st_bytes({TENSOR1: ("F32", [2, 3], 4, 24)}, 32),       # hole at offset 0
            st_bytes({"a": ("F32", [1, 2], 0, 8), "b": ("F32", [1, 2], 4, 12)}, 12),
            struct.pack("<Q", 2**32) + b"\0" * 16,
            # Duplicate JSON key inside header must not silently overwrite.
            struct.pack("<Q", len(b'{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
                                  b'"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}'))
            + b'{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},'
              b'"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}',
            # Non-finite and boolean offsets.
            b'{"a":{"dtype":"F32","shape":[2],"data_offsets":[NaN,8]}}',
        ]
        for frame in bad_frames:
            with self.subTest(prefix=frame[:24]):
                shard.write_bytes(frame)
                self.assert_exit2(command="size")

    # --- S2: manifest path traversal / symlink / FIFO / clearnet URL names ---
    def test_manifest_path_escapes_and_urls_rejected(self):
        outside = self.root.parent / "outside.safetensors"
        (self.root / "real.json").write_text("{}")
        for name in ("../outside.safetensors", "..", ".", "/etc/passwd",
                     "sub/dir.safetensors", "http://127.0.0.1/x.safetensors",
                     "https:evil.safetensors", "//host/share.safetensors",
                     "\\\\host\\share.safetensors", "file:x.safetensors", "a\x00b.safetensors"):
            with self.subTest(name=name):
                self.write(index={"weight_map": {TENSOR1: name}})
                self.assert_exit2(command="size")
        # Final component symlinks (existing + dangling), directory, and FIFO.
        for setup in ("file_symlink", "dangling_symlink", "dir", "fifo"):
            shard = self.root / "m.safetensors"
            if shard.exists() or shard.is_symlink():
                shard.unlink()
            if setup == "file_symlink":
                shard.symlink_to(self.config)
            elif setup == "dangling_symlink":
                shard.symlink_to(self.root / "missing")
            elif setup == "dir":
                shard.mkdir()
            else:
                os.mkfifo(shard)
            with self.subTest(setup=setup):
                self.write()
                self.assert_exit2(command="size", timeout=5)
            if shard.is_dir():
                shard.rmdir()
            elif shard.exists() or shard.is_symlink():
                shard.unlink()
        # Sidecar string escape and symlinked sidecar must not be opened.
        for sidecar_name in ("../tensor_bytes.json", "https://example.invalid/b.json",
                             "tensor_bytes.json"):
            with self.subTest(sidecar=sidecar_name):
                link = self.root / "tensor_bytes.json"
                if link.exists() or link.is_symlink():
                    link.unlink()
                link.symlink_to(self.config)
                self.write(index={"weight_map": {TENSOR1: "m.safetensors"},
                                  "tensor_bytes": sidecar_name})
                self.assert_exit2(command="size")
        if outside.exists():
            outside.unlink()

    def test_no_sockets_or_dns_touched_offline(self):
        self.write()
        with mock.patch.object(socket, "socket", side_effect=AssertionError("socket")), \
             mock.patch.object(socket, "create_connection", side_effect=AssertionError("connect")), \
             mock.patch.object(socket, "getaddrinfo", side_effect=AssertionError("dns")), \
             mock.patch.object(socket, "gethostbyname", side_effect=AssertionError("dns")):
            model = load_model(self.config, self.index)
            self.assertEqual(model.summary(1, 1)["model_summary"]["total_weight_bytes"], 16)
            self.write(index={"weight_map": {TENSOR1: "https://example.invalid/m.safetensors"}})
            with self.assertRaises(ValueError):
                load_model(self.config, self.index)

    # --- malformed JSON / schema / numeric edge cases ---
    def test_duplicate_keys_nonfinite_and_wrong_types_exit2(self):
        self.write()
        self.fleet.write_text('{"classes":[{"class_name":"GPU","count":1,"memory_bytes":100}],'
                              '"classes":[]}')
        self.assert_exit2()
        for raw in ('{"classes":[{"class_name":"G","count":1,"memory_bytes":NaN}]}',
                    '{"classes":[{"class_name":"G","count":1,"memory_bytes":Infinity}]}',
                    '{"classes":[{"class_name":"G","count":1,"memory_bytes":1e9999}]}',
                    '{"classes":[{"class_name":"G","count":true,"memory_bytes":100}]}',
                    '{"classes":[{"class_name":"G","count":1.0,"memory_bytes":100}]}',
                    '{"classes":[{"class_name":"G","count":1,"memory_bytes":-1}]}',
                    '{"classes":[{"class_name":"G","count":1,"memory_bytes":100,'
                    '"pending_bytes":[0,0]}]}',
                    '{"classes":[{"class_name":"G","count":1,"memory_bytes":100,'
                    '"pending_bytes":{"peer":"x"}}]}',
                    '{"classes":[{"class_name":"G","count":1,"memory_bytes":100,'
                    '"usable_memory_bytes":101}]}'):
            with self.subTest(raw=raw):
                self.write()
                self.fleet.write_text(raw)
                self.assert_exit2()
        # Duplicate config keys, NaN config number, negative dims.
        self.write()
        self.config.write_text('{"num_hidden_layers":1,"num_hidden_layers":2}')
        self.assert_exit2(command="size")
        self.write(index={"weight_map": {TENSOR1: "m.safetensors"}})
        for config_bad in (
            dict(CFG1, num_hidden_layers=0), dict(CFG1, hidden_size=-2),
            dict(CFG1, num_attention_heads=0),
            dict(CFG1, quantization_config={"quant_method": "mystery"}),
            dict(CFG1, quantization_config={"quant_method": "int4", "group_size": 64}),
        ):
            with self.subTest(config_bad=config_bad):
                self.write(config=config_bad)
                self.assert_exit2(command="size")

    # --- S4/inv-3: peer identity closed schema + zero IDs + no canary echo ---
    def test_identity_keys_rejected_without_canary_echo(self):
        self.write()
        for key in ("peer_id", "node_id", "onion", "ip", "host", "address",
                    "PEER_ID", "peer_ids"):
            self.fleet.write_text(json.dumps(
                {"classes": [dict(GPU, **{key: "canary-route-secret"})]}))
            run = self.assert_exit2()
            self.assertNotIn("canary-route-secret", run.stderr)
        for fleet in (
            {"classes": [GPU], "node_id": "canary-route-secret"},
            {"classes": [dict(GPU, class_name="canary.onion")]},
            {"classes": [dict(GPU, class_name="192.0.2.1")]},
            {"classes": [dict(GPU, pending_bytes=[{"ip": "canary-route-secret"}])]},
        ):
            with self.subTest(fleet=fleet):
                self.write(fleet=fleet)
                run = self.assert_exit2()
                self.assertNotIn("canary-route-secret", run.stderr)
        self.write()
        run = self.run_cli("--ctx-len", "1")
        self.assertEqual(run.returncode, 0, run.stderr)
        output = json.loads(run.stdout)
        text = json.dumps(output).lower()
        for key in ('"peer_id"', '"node_id"', '"onion"', '"ip"', '"host"', '"address"'):
            self.assertNotIn(key, text)

    # --- pending reservations / forbidden cuts / exact-fit accounting ---
    def test_pending_and_forbidden_cuts_numeric_edges(self):
        weights = [40, 40, 40, 40]
        config = dict(num_hidden_layers=4, hidden_size=2, vocab_size=4,
                      num_attention_heads=1, intermediate_size=4)
        sizes = {f"model.layers.{i}.mlp.up_proj.weight": 40 for i in range(4)}
        self.write(config=config,
                   index={"weight_map": dict.fromkeys(sizes, "m.safetensors"),
                          "tensor_bytes": sizes})
        budget = dict(GPU, usable_memory_bytes=97, pending_bytes=[1, 0], count=2)
        self.fleet.write_text(json.dumps({"classes": [budget]}))
        for strategy in ("dp", "largest-remainder"):
            run = self.run_cli("--ctx-len", "1", "--strategy", strategy)
            self.assertEqual(run.returncode, 0, run.stderr)
            stages = json.loads(run.stdout)["stages"]
            # Every stage fits its own reported reservation and slots are not reused.
            self.assertEqual(sorted(s["pending_bytes"] for s in stages), [0, 1])
            self.assertTrue(all(s["headroom_bytes"] >= 0 for s in stages))
        # Pending allocations turn a zero-pending feasible fleet infeasible.
        self.write(config=config,
                   index={"weight_map": dict.fromkeys(sizes, "m.safetensors"),
                          "tensor_bytes": sizes},
                   fleet={"classes": [dict(GPU, usable_memory_bytes=96, pending_bytes=0, count=2)]})
        rule = self.run_cli("--ctx-len", "1")
        self.assertEqual(rule.returncode, 0, rule.stderr)
        cuts = json.loads(rule.stdout)["stages"]
        # Forbid every boundary the zero-pending plan needs -> infeasible exit 1.
        boundary = sorted({s["layer_end"] for s in cuts if s["layer_end"] < 4})
        if boundary:
            run = self.run_cli("--ctx-len", "1", "--forbidden-cuts",
                               ",".join(str(c) for c in boundary))
            self.assertEqual(run.returncode, 1, run.stderr)
        # Out-of-range forbidden cuts are malformed input, exit 2.
        for bad in ("0", "4", "-1", ""):
            self.assert_exit2("--ctx-len", "1", "--forbidden-cuts", bad)

    # --- planner repair bug: >4096 inventory states falls into monotone-capacity greedy ---
    def test_inventory_over_limit_still_finds_nonseparable_feasible_split(self):
        # 15 single-layer stages: layer 7 needs 71B (weight63+KV8), others 61B.
        # Fleet: 2x 100B LARGE + 13x 65B fast donors. Feasible witness:
        # LARGE for layer 7 and one small layer, 13 small donors for the rest.
        # But 13 tracked donors * LARGE pushes inventory states past 4096, and the
        # descending/ascending-capacity fallback cannot put LARGE in the middle.
        weights = [53] * 15
        weights[7] = 63
        config = dict(num_hidden_layers=15, hidden_size=2, vocab_size=4,
                      num_attention_heads=1, intermediate_size=4, torch_dtype="bfloat16")
        names = {f"model.layers.{i}.mlp.up_proj.weight": weights[i] for i in range(15)}
        index = {"weight_map": dict.fromkeys(names, "m.safetensors"), "tensor_bytes": names}
        classes = [dict(class_name="LARGE", count=2, memory_bytes=100,
                        usable_memory_bytes=100, mem_bw_gbps=2000.0)]
        for i in range(13):
            classes.append(dict(class_name=f"SMALL_{i}", count=1, memory_bytes=65,
                                usable_memory_bytes=65, mem_bw_gbps=1000.0 + i))
        self.write(config=config, index=index, fleet={"classes": classes})

        # Sanity: the witness plan is byte-feasible on every stage.
        slot_caps = [100, 100] + [65] * 13
        reqs = [w + 8 for w in weights]
        witness_pairs = [(0, 100), (7, 100)] + [(i, 65) for i in range(15) if i not in (0, 7)]
        for (layer, cap), req in zip(witness_pairs, [reqs[layer] for layer, _ in witness_pairs]):
            self.assertLessEqual(req, cap)

        run = self.run_cli("--ctx-len", "1", timeout=10)
        if run.returncode == 1:
            self.fail("planner reported infeasible despite byte-feasible witness plan: "
                      + run.stderr.strip())
        self.assertEqual(run.returncode, 0, run.stderr)
        out = json.loads(run.stdout)
        self.assertEqual(out["stage_count"], 15)
        self.assertTrue(all(s["headroom_bytes"] >= 0 for s in out["stages"]))

    # --- N=1000 histogram x count >= L must stay bounded for BOTH strategies ---
    def test_thousand_class_inflated_histogram_bounded_time(self):
        layers = 80
        config = {"num_hidden_layers": layers, "hidden_size": 2, "vocab_size": 4,
                  "num_attention_heads": 1, "intermediate_size": 4,
                  "torch_dtype": "bfloat16"}
        weights = {f"model.layers.{i}.mlp.up_proj.weight": "m.safetensors"
                   for i in range(layers)}
        # 1000 distinct classes x 80 copies each (~130 KB JSON). Largest-remainder
        # expands min(L,count) per class into 80,000 slots and runs the prefix DP
        # over all of them; spec requires N=1000 histograms in milliseconds.
        classes = [{"class_name": f"GPU_{i}", "count": layers, "memory_bytes": 10**12,
                    "usable_memory_bytes": 100_000 + i, "mem_bw_gbps": 100 + i,
                    "compute_tflops": 50} for i in range(1000)]
        self.write(config=config, index={"weight_map": weights},
                   fleet={"classes": classes})
        for strategy in ("dp", "largest-remainder"):
            with self.subTest(strategy=strategy):
                started = time.monotonic()
                try:
                    run = self.run_cli("--ctx-len", "1", "--strategy", strategy, timeout=4)
                except subprocess.TimeoutExpired:
                    self.fail(f"{strategy} exceeded 4s on a 1000-class histogram")
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertLess(time.monotonic() - started, 4)
                out = json.loads(run.stdout)
                self.assertEqual(out["stages"][0]["layer_start"], 0)
                self.assertEqual(out["stages"][-1]["layer_end"], layers)
                self.assertTrue(all(stage["headroom_bytes"] >= 0 for stage in out["stages"]))
                self.assertLessEqual(out["stage_count"], layers)

    # --- S6: rejected manifest names must not echo canary markers to stderr ---
    def test_manifest_rejection_never_echoes_canary_tensor_names(self):
        canary = "canary-route-secret"
        names = (
            f"model.layers.0.{canary}.weight",            # unknown mlp projection
            f"model.layers.0.self_attn.{canary}.weight",  # unknown attention projection
            f"model.layers.0.{canary}",                   # unsupported suffix token
            f"model.{canary}.weight",                     # unknown shared boundary
        )
        for name in names:
            with self.subTest(name=name):
                self.write(config=CFG1, index={"weight_map": {name: "m.safetensors"}})
                run = self.assert_exit2(command="size")
                self.assertNotIn(canary, run.stderr)

    # --- zero active + zero KV + pending-exhausted fleet is infeasible exit 1 ---
    def test_zero_active_pending_exhausted_is_infeasible_not_invalid(self):
        state = {"kv_elements_per_token": 0, "recurrent_bytes_per_sequence": 0}
        config = dict(CFG1, num_hidden_layers=2, pu_planner={"layer_states": [state, state]})
        sizes = {f"model.layers.{i}.x.weight": 100 for i in range(2)}
        index = {"weight_map": dict.fromkeys(sizes, "m.safetensors"),
                 "tensor_bytes": sizes, "tensor_active_bytes": dict.fromkeys(sizes, 0)}
        no_override = {k: v for k, v in GPU.items() if k != "usable_memory_bytes"}
        exhausted = (dict(no_override, memory_bytes=100),
                     dict(GPU, usable_memory_bytes=0),
                     dict(GPU, usable_memory_bytes=50, pending_bytes=[50, 50], count=2),
                     dict(GPU, usable_memory_bytes=50, pending_bytes=50))
        for strategy in ("dp", "largest-remainder"):
            for bucket in exhausted:
                with self.subTest(strategy=strategy, bucket=bucket):
                    self.write(config=config, index=index, fleet={"classes": [bucket]})
                    model, fleet = load_model(self.config, self.index), load_fleet(self.fleet)
                    with self.assertRaises(Infeasible):
                        plan(model, fleet, strategy=strategy)
                    run = self.run_cli("--strategy", strategy)
                    self.assertEqual(run.returncode, 1, run.stderr)
                    self.assertEqual(run.stdout, "")
                    self.assertNotIn("Traceback", run.stderr)
            # One remaining byte is enough for a single zero-demand stage.
            self.write(config=config, index=index, fleet={"classes": [dict(
                GPU, usable_memory_bytes=50, pending_bytes=[50, 49], count=2)]})
            run = self.run_cli("--strategy", strategy)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["stages"][0]["headroom_bytes"], 1)

    # --- S2: deeply nested/oversized metadata and truncated UTF-8 frames ---
    def test_deep_nesting_and_invalid_utf8_frames_reject_cleanly(self):
        self.write()
        for path, payload in (
            (self.config, b"[" * 5000 + b"0" + b"]" * 5000),
            (self.index, b'{"weight_map":' + b'{"a":' * 3000 + b"1" + b"}" * 3000 + b"}"),
            (self.fleet, b'{"classes":' + b'[' * 5000 + b']' * 5000 + b"}"),
        ):
            with self.subTest(path=path.name):
                self.write()
                path.write_bytes(payload)
                self.assert_exit2(command="plan" if path == self.fleet else "size")
        # Invalid UTF-8 in each JSON input and safetensors header.
        for path, cmd in ((self.config, "size"), (self.index, "size"),
                          (self.fleet, "plan")):
            with self.subTest(invalid_utf8=path.name):
                self.write()
                path.write_bytes(b'{"x":"\xff\xfe"}')
                self.assert_exit2(command=cmd)
        self.write()
        shard = self.root / "m.safetensors"
        header = b'{"aname":"\xff"}'
        shard.write_bytes(struct.pack("<Q", len(header)) + header)
        self.assert_exit2(command="size")

    # --- S2: header length exactly at cap, deep JSON header, huge offsets ---
    def test_safetensors_boundary_header_length_and_deep_json(self):
        self.write()
        shard = self.root / "m.safetensors"
        # Exactly at 100 MB cap with sparse payload: bounded read, JSON error.
        with shard.open("wb") as f:
            f.write(struct.pack("<Q", 100_000_000))
            f.truncate(2_000_000_000)
        run = self.run_cli(command="size", timeout=8)
        self.assertEqual(run.returncode, 2, run.stderr)
        self.assertNotIn("Traceback", run.stderr)
        # Deeply nested header JSON must not crash; duplicate keys/desc types.
        for raw in (
            b"[" * 5000 + b"]" * 5000,
            b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
            b'"__metadata__":{"k":1}}',
            b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
            b'"__metadata__":{"k":"v"},"__metadata__":{"k":"w"}}',
        ):
            shard.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 4)
            with self.subTest(prefix=raw[:24]):
                run = self.assert_exit2(command="size")
                self.assertNotIn("Traceback", run.stderr)

    def test_tensor_shape_count_boundary_and_sidecar_ambiguity(self):
        # 64-bit element boundary: 2**64-1 accepted exactly, 2**64 rejected
        # before bigint growth.
        dim = (1 << 64) - 1
        self.write(index={"weight_map": {TENSOR1: "m.safetensors"},
                          "tensor_shapes": {TENSOR1: [dim]}})
        run = self.run_cli(command="size")
        self.assertEqual(run.returncode, 0, run.stderr)
        out = json.loads(run.stdout)
        # BF16 = 128 bytes per 64 elements, rounded up per tensor.
        self.assertEqual(out["model_summary"]["layer_weight_bytes"], [(dim * 128 + 63) // 64])
        self.write(index={"weight_map": {TENSOR1: "m.safetensors"},
                          "tensor_shapes": {TENSOR1: [1 << 64]}})
        run = self.assert_exit2(command="size")
        self.assertNotIn("Traceback", run.stderr)

    # --- S2: shard swap race (symlink/FIFO after lstat) never escapes/hangs ---
    def test_shard_swap_race_symlink_and_fifo_rejected(self):
        shard_name = "canary.safetensors"
        shard = self.root / shard_name
        for mode in ("symlink", "fifo"):
            with self.subTest(mode=mode):
                shard.unlink(missing_ok=True)
                self.write(index={"weight_map": {TENSOR1: shard_name}})
                shard.write_bytes(b"\0" * 16)
                real_open = os.open

                def swap(path, flags):
                    if Path(path) == shard:
                        shard.unlink()
                        if mode == "symlink":
                            shard.symlink_to(self.config)
                        else:
                            os.mkfifo(shard)
                    return real_open(path, flags)

                with mock.patch.object(os, "open", swap), self.assertRaises(ValueError) as caught:
                    load_model(self.config, self.index)
                self.assertNotIn("canary", str(caught.exception))
                self.assertNotIn("Traceback", repr(caught.exception))
                if shard.is_dir():
                    shard.rmdir()
                else:
                    shard.unlink(missing_ok=True)

    # --- S2: shard header missing an indexed tensor or unindexed extra ---
    def test_shard_header_set_must_match_index_both_directions(self):
        self.write()
        shard = self.root / "m.safetensors"
        other = "model.layers.0.input_layernorm.weight"
        idx = {"weight_map": {TENSOR1: "m.safetensors", other: "m.safetensors"}}
        self.write(index=idx)
        # Header lists only TENSOR1 while index maps two tensors to shard.
        shard.write_bytes(st_bytes({TENSOR1: ("F32", [2], 0, 8)}, 8))
        self.assert_exit2(command="size")
        # Header bakes in extra unindexed tensor with canary route marker.
        canary = "model.layers.0.canary.weight"
        shard.write_bytes(st_bytes({TENSOR1: ("F32", [2], 0, 8),
                                    other: ("F32", [2], 8, 16),
                                    canary: ("F32", [1], 16, 20)}, 20))
        run = self.assert_exit2(command="size")
        self.assertNotIn("canary", run.stderr)
        # Sidecar tensor_bytes conflicts with header size.
        self.write(index={"weight_map": {TENSOR1: "m.safetensors"},
                          "tensor_bytes": {TENSOR1: 16}})
        shard.write_bytes(st_bytes({TENSOR1: ("F32", [2], 0, 8)}, 8))
        self.assert_exit2(command="size")

    # --- fleet alias, top-level forbidden key echo suppression, pending multiset ---
    def test_fleet_alias_top_level_identity_and_pending_multiset(self):
        self.write()
        self.fleet.write_text(json.dumps(
            {"hardware_classes": [GPU], "node_id": "canary-route-secret"}))
        run = self.assert_exit2()
        self.assertNotIn("canary-route-secret", run.stderr)
        # hardware_classes wrapper is accepted and yields zero IDs.
        self.write()
        self.fleet.write_text(json.dumps({"hardware_classes": [GPU]}))
        run = self.run_cli("--ctx-len", "1")
        self.assertEqual(run.returncode, 0, run.stderr)
        out = json.loads(run.stdout)
        for key in ('"peer_id"', '"node_id"', '"onion"', '"ip"', '"host"', '"address"'):
            self.assertNotIn(key, json.dumps(out).lower())

        # Three layers, three slots with distinct pending reservations; both
        # strategies must use each reservation at most once and exact headroom.
        config = dict(num_hidden_layers=3, hidden_size=2, vocab_size=4,
                      num_attention_heads=1, intermediate_size=4)
        sizes = {f"model.layers.{i}.mlp.up_proj.weight": 40 for i in range(3)}
        idx = {"weight_map": dict.fromkeys(sizes, "m.safetensors"), "tensor_bytes": sizes}
        bucket = dict(GPU, count=3, usable_memory_bytes=60, pending_bytes=[0, 5, 10])
        self.write(config=config, index=idx, fleet={"classes": [bucket]})
        for strategy in ("dp", "largest-remainder"):
            run = self.run_cli("--ctx-len", "1", "--strategy", strategy)
            self.assertEqual(run.returncode, 0, run.stderr)
            stages = json.loads(run.stdout)["stages"]
            self.assertEqual(sorted(s["pending_bytes"] for s in stages), [0, 5, 10])
            for s in stages:
                self.assertEqual(s["available_bytes"], 60 - s["pending_bytes"])
                self.assertEqual(s["headroom_bytes"], s["available_bytes"] - 48)
                self.assertGreaterEqual(s["headroom_bytes"], 0)

    # --- planner purity/determinism + strategy fallback + full forbidden block ---
    def test_planner_purity_determinism_and_forbidden_fallback(self):
        weights = [40, 40, 40, 40]
        config = dict(num_hidden_layers=4, hidden_size=2, vocab_size=4,
                      num_attention_heads=1, intermediate_size=4)
        sizes = {f"model.layers.{i}.mlp.up_proj.weight": w for i, w in enumerate(weights)}
        idx = {"weight_map": dict.fromkeys(sizes, "m.safetensors"), "tensor_bytes": sizes}
        self.write(config=config, index=idx)
        self.fleet.write_text(json.dumps({"classes": [
            dict(GPU, class_name="A", count=1, usable_memory_bytes=97, pending_bytes=1),
            dict(GPU, class_name="B", count=1, usable_memory_bytes=97, pending_bytes=0),
        ]}))
        model = load_model(self.config, self.index)
        fleet = load_fleet(self.fleet)
        before = dict(fleet)
        for strategy in ("dp", "largest-remainder"):
            first = plan(model, fleet, ctx_len=1, strategy=strategy)
            second = plan(model, fleet, ctx_len=1, strategy=strategy)
            self.assertEqual(first, second)
            self.assertEqual(dict(fleet), before)
        # Forbid every internal boundary -> clean Infeasible on both strategies.
        for strategy in ("dp", "largest-remainder"):
            with self.assertRaises(Infeasible):
                plan(model, fleet, ctx_len=1, strategy=strategy, forbidden_cuts={1, 2, 3})
            run = self.run_cli("--ctx-len", "1", "--strategy", strategy,
                               "--forbidden-cuts", "1,2,3")
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertEqual(run.stdout, "")


if __name__ == "__main__":
    unittest.main()
