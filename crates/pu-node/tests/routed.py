"""Make one mixed-MX decoder layer and independently evaluate its first row."""
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file
from torch.nn import functional as F


torch.set_num_threads(1)
torch.manual_seed(605)
root = Path(sys.argv[1])
width, inner, pool, k = 32, 16, 40, 32
eps = 1e-5
config = dict(model_type='llama', num_hidden_layers=1, hidden_size=width,
              num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
              intermediate_size=inner, max_position_embeddings=16, rms_norm_eps=eps,
              dtype='float32', num_experts=pool, num_experts_per_tok=k)
(root / 'config.json').write_text(json.dumps(config))


def matrix(*shape):
    return torch.randn(*shape) / 8


# Use only positive E2M1 codes and their exact E8M0 block scale in this oracle.
codes = torch.randint(8, (width, width), dtype=torch.uint8)
out = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])[codes.long()] / 32
value = matrix(width // 2, width).to(torch.float8_e4m3fn)
gate = matrix(pool, width)
weights = {
    'input_layernorm.weight': torch.ones(width),
    'post_attention_layernorm.weight': torch.ones(width),
    'self_attn.q_proj.weight': matrix(width, width),
    'self_attn.k_proj.weight': matrix(width // 2, width),
    'self_attn.v_proj.weight': value,
    'self_attn.v_proj.weight_scale': torch.full((width // 2, 1), 126, dtype=torch.uint8),
    'self_attn.o_proj.weight': codes[:, ::2] | (codes[:, 1::2] << 4),
    'self_attn.o_proj.weight_scale': torch.full((width, 1), 122, dtype=torch.uint8),
    'mlp.gate.weight': gate,
}
up, switch = (matrix(pool, inner, width) for _ in range(2))
down = matrix(pool, width, inner)
for i in range(pool):
    for kind, tensor in [('up', up), ('gate', switch), ('down', down)]:
        weights[f'mlp.experts.{i}.{kind}_proj.weight'] = tensor[i].clone()
save_file({'model.layers.0.' + name: t for name, t in weights.items()},
          root / 'model.safetensors')

# At the first causal position, each GQA head has exactly one visible value.
x = torch.randn(width)
v = (value.float() / 2) @ F.rms_norm(x, (width,), eps=eps)
x1 = x + out @ v.view(2, -1).repeat_interleave(2, 0).flatten()
r = F.rms_norm(x1, (width,), eps=eps)
scores, ids = (gate @ r).topk(k)
probs = scores.softmax(0)
hidden = F.silu(switch[ids] @ r) * (up[ids] @ r)
experts = torch.bmm(down[ids], hidden.unsqueeze(-1)).squeeze(-1)
y = x1 + probs @ experts
print(json.dumps(dict(x=x.tolist(), y=y.tolist(), ids=ids.tolist(), weights=probs.tolist())))
