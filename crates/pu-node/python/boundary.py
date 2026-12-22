"""Private client pipes only. No HF imports, external models or network I/O."""
import json
import os
import struct
import sys
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
sys.path.insert(0, sys.argv[1])
from pu_worker.model import read_weights, take_weight, rms
import torch


@torch.inference_mode()
def run(src, dst):
    cfg = json.loads(src.readline())
    shape = cfg['vocab'], cfg['width']
    tensors = read_weights(cfg['paths'])
    embed = take_weight(tensors, 'model.embed_tokens.weight', *shape)
    norm = take_weight(tensors, 'model.norm.weight', shape[1])
    head = (embed if cfg['tied'] and 'lm_head.weight' not in tensors
            else take_weight(tensors, 'lm_head.weight', *shape))
    if tensors:
        raise ValueError
    if cfg['tokenizer']:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(cfg['tokenizer'])
        tokenizer.no_padding()
        tokenizer.no_truncation()
    dst.write(b'R')
    dst.flush()
    while op := src.read(1):
        if op == b'T' and cfg['tokenizer']:
            size, = struct.unpack('<I', src.read(4))
            if size > 1 << 20:
                raise ValueError
            ids = tokenizer.encode(src.read(size).decode('utf-8')).ids
            if not 0 < len(ids) <= min(cfg['max_tokens'], 1 << 24):
                raise ValueError
            dst.write(struct.pack('<I', len(ids)) + struct.pack(f'<{len(ids)}I', *ids))
        elif op == b'E':
            token, = struct.unpack('<I', src.read(4))
            dst.write(embed[token].numpy().tobytes())
        else:
            x = torch.frombuffer(bytearray(src.read(4 * shape[1])), dtype=torch.float32)
            if op == b'H':
                logits = torch.mv(head, rms(x, norm, cfg['eps']))
                if not torch.isfinite(logits).all():
                    raise ValueError
                dst.write(logits.numpy().tobytes())
            elif op == b'N':
                # Bounded nearest-neighbour search over the public table.
                distance, best = float('inf'), None
                for start in range(0, len(embed), 512):
                    d, i = (embed[start:start+512] - x).square().sum(-1).min(0)
                    if d.item() < distance:
                        distance, best = d.item(), start + i.item()
                dst.write(struct.pack('<I', best))
            else:
                raise ValueError
        dst.flush()


run(sys.stdin.buffer, sys.stdout.buffer)
