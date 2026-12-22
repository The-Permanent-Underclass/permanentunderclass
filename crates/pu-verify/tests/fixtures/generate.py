"""Regenerate the offline safetensors cut fixture. No weights or text are saved."""
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import Linear, ModuleList, Sequential, SiLU
from torch.nn.functional import rms_norm, scaled_dot_product_attention


WIDTH, VOCAB, HEADS = 32, 97, 4
EXPERTS, ROUTED = 48, 32


def mlp():
    return Sequential(Linear(WIDTH, 2 * WIDTH), SiLU(), Linear(2 * WIDTH, WIDTH))


@torch.inference_mode()
def forward(sparse):
    embed = torch.nn.Embedding(VOCAB, WIDTH)
    qkv = Linear(WIDTH, 3 * WIDTH)
    out, head = Linear(WIDTH, WIDTH), Linear(WIDTH, VOCAB)
    router = Linear(WIDTH, EXPERTS)
    experts = ModuleList(mlp() for _ in range(EXPERTS))
    dense = mlp()
    keys, values, rows = [], [], []
    tokens = torch.tensor([7, 42, 3, 19])
    for step in range(9):  # four-token prefill, then eight cached decode steps
        x = embed(tokens)
        q, k, v = qkv(rms_norm(x, (WIDTH,))).view(len(x), 3, HEADS, -1).permute(1, 2, 0, 3)
        keys.append(k)
        values.append(v)
        attn = scaled_dot_product_attention(
            q, torch.cat(keys, 1), torch.cat(values, 1), is_causal=(step == 0)
        )
        residual = x + out(attn.transpose(0, 1).reshape(len(x), WIDTH))
        h = rms_norm(residual, (WIDTH,))
        if sparse:
            scores, ids = router(h).topk(ROUTED)
            weights = scores.softmax(-1)
            routed = torch.stack([
                torch.stack([experts[i](row) for i in picked.tolist()])
                for row, picked in zip(h, ids)
            ])
            y = residual + (weights.unsqueeze(-1) * routed).sum(1)
        else:
            y = residual + dense(h)
        logits = head(rms_norm(y, (WIDTH,)))
        tokens = logits[-1:].argmax(-1)
        if sparse:
            scores, indices = logits.topk(16)
            rows.append(dict(hidden=torch.cat([residual, y], -1), ids=ids.int(),
                             weights=weights, logits=scores, indices=indices.int()))
        else:
            rows.append(dict(hidden=y, logits=logits))
    prefix = 'moe' if sparse else 'dense'
    return {f'{prefix}.{k}': torch.cat([row[k] for row in rows]) for k in rows[0]}


if __name__ == '__main__':
    torch.manual_seed(2401)
    torch.set_num_threads(1)
    save_file(forward(False) | forward(True), Path(__file__).with_name('cuts.fixture'))
