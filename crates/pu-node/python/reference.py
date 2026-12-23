"""A public, seeded HF model and an independent full-prefix CPU oracle."""
import json
import os
import sys
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import torch
from transformers import LlamaConfig, LlamaForCausalLM

torch.manual_seed(1729)
torch.set_num_threads(1)
config = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                     num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
                     max_position_embeddings=128, rms_norm_eps=1e-6,
                     tie_word_embeddings=False, is_causal=True)
model = LlamaForCausalLM(config).eval()
model.save_pretrained(Path(sys.argv[1]))
ids = json.loads(sys.argv[2])
rows, generated = [], []
with torch.inference_mode():
    for _ in range(int(sys.argv[3])):
        logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
        rows.append(logits.tolist())
        generated.append(int(logits.argmax()))
        ids.append(generated[-1])
print(json.dumps(dict(tokens=generated, logits=rows), allow_nan=False))
