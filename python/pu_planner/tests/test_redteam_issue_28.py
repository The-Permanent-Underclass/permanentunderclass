"""Issue #28 regression: tied/untied Qwen2 CPU preflight vs real reservation."""

import json
import platform
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from transformers import Qwen2Config, Qwen2ForCausalLM

from python.pu_planner import Infeasible, load_fleet, load_model, plan
from python.pu_worker import SplitModel

ROOT = Path(__file__).resolve().parents[3]

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or sys.byteorder != "little"
    or platform.machine() not in ("x86_64", "aarch64", "riscv64"),
    reason="requires the Linux pu-supervisor sandbox",
)


@pytest.fixture(scope="module")
def binaries():
    subprocess.run(["cargo", "build", "-p", "pu-shards", "-p", "pu-supervisor"],
                   cwd=ROOT, check=True)
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--format-version=1", "--no-deps"], cwd=ROOT)
    return Path(json.loads(metadata)["target_directory"]) / "debug"


def planner_inputs(config, tmp_path, usable):
    shard = config.with_name("model.safetensors")
    with safe_open(shard, framework="pt") as archive:
        weights = dict.fromkeys(archive.keys(), shard.name)
    index = config.with_name("model.safetensors.index.json")
    index.write_text(json.dumps({"weight_map": weights}))
    fleet = tmp_path / "fleet.json"
    fleet.write_text(json.dumps([dict(class_name="CPU", count=1,
                                       memory_bytes=usable, usable_memory_bytes=usable)]))
    return load_model(config, index), load_fleet(fleet)


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_local_cpu_preflight_matches_split_reserve_and_host_boundary(binaries, tmp_path, tied):
    torch.set_num_threads(1)
    torch.manual_seed(2801)
    src, dest = tmp_path / "hf", tmp_path / "store"
    cfg = Qwen2Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
        max_position_embeddings=16, rms_norm_eps=1e-6, tie_word_embeddings=tied,
    )
    Qwen2ForCausalLM(cfg).eval().save_pretrained(src)
    config = src / "config.json"
    manifest = dest / "manifest.json"
    subprocess.run([binaries / "pu-shards", "split", "--input", src, "--output", dest,
                    "--ranges", "0-1,1-3"], check=True)
    subprocess.run([binaries / "pu-shards", "verify", "--manifest", manifest], check=True)

    model, _ = planner_inputs(config, tmp_path, 1 << 20)
    tokens, batch = cfg.max_position_embeddings, 2
    offline = plan(model, load_fleet(tmp_path / "fleet.json"), ctx_len=tokens, batch_size=batch)
    assert offline["evidence"] == "offline_estimate" and not offline["admitted"]
    # Local offline keeps embedding/head on client and charges norm to the last stage.
    assert offline["client_weight_bytes"] == (
        model.shared_boundary_bytes["embed"] + model.shared_boundary_bytes["lm_head"])
    if not tied:
        assert offline["client_weight_bytes"] > model.shared_boundary_bytes["embed"]
    assert sum(s["weight_bytes"] for s in offline["stages"]) == (
        sum(model.layer_weight_bytes) + model.shared_boundary_bytes["norm"])

    preview, _ = planner_inputs(config, tmp_path, 1 << 20)
    preview_result = plan(preview, load_fleet(tmp_path / "fleet.json"),
                          profile="local-cpu", split=1, ctx_len=tokens, batch_size=batch)
    total = preview_result["total_required_bytes"]
    assert preview_result["evidence"] == "cpu_preflight" and not preview_result["admitted"]

    exact, _ = planner_inputs(config, tmp_path, total)
    result = plan(exact, load_fleet(tmp_path / "fleet.json"),
                  profile="local-cpu", split=1, ctx_len=tokens, batch_size=batch)
    assert result["headroom_bytes"] == 0
    assert [s["layer_start"] for s in result["stages"]] == [0, 1]
    assert [s["layer_end"] for s in result["stages"]] == [1, 3]
    short, _ = planner_inputs(config, tmp_path, total - 1)
    with pytest.raises(Infeasible, match="host capacity"):
        plan(short, load_fleet(tmp_path / "fleet.json"),
             profile="local-cpu", split=1, ctx_len=tokens, batch_size=batch)

    # Malformed cuts are input errors, not insufficient evidence or infeasible.
    with pytest.raises(ValueError):
        plan(exact, load_fleet(tmp_path / "fleet.json"),
             profile="local-cpu", split=0, ctx_len=tokens, batch_size=batch)
    with pytest.raises(ValueError):
        plan(exact, load_fleet(tmp_path / "fleet.json"),
             profile="local-cpu", split=1, ctx_len=tokens, batch_size=batch,
             forbidden_cuts={1})

    with SplitModel(manifest, config, 1, supervisor=binaries / "pu-supervisor") as client:
        assert len(set(client.pids)) == 2
        expected_client = (client.embed.nbytes + client.norm.nbytes
                           + (0 if client.head is client.embed else client.head.nbytes))
        assert result["client_weight_bytes"] == expected_client
        client.reserve(tokens, batch)
        logits = client.forward(torch.ones((batch, 1), dtype=torch.long))
        assert logits.dtype == torch.float32
        assert logits.nbytes == result["logits_bytes"]
        client.free()
        assert (client.active_sessions, client.free_acks) == (0, 3)
