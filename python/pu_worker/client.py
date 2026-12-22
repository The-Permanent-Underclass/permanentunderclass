"""Local client boundary. Only embeddings, positions and anchors leave this process."""

from contextlib import AbstractContextManager, contextmanager, suppress
import json
from pathlib import Path
import secrets
from struct import pack
import subprocess
import sys
import sysconfig

from blake3 import blake3
import torch
from torch.nn import functional as F

from . import wire as w
from .execution import Execution
from .model import read_weights, rms, take_weight

MAX_LOGITS_BYTES = 256 << 20


class Rejected(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class AttemptFailed(Rejected):
    """Terminal. Both stage assignments must be discarded."""


class SplitModel(AbstractContextManager):
    """Single-flight API for a local, trusted caller. Use as a context manager."""

    def __init__(self, manifest, config, split, *, supervisor='pu-supervisor', timeout_ms=10000,
                 device='cpu', dtype='fp32', vram_limit_bytes=None):
        try:
            self.execution = Execution(device, dtype, vram_limit_bytes)
        except ValueError:
            raise Rejected(w.ERR_INVALID) from None
        if type(split) is not int or not 0 < split < 2**32:
            raise Rejected(w.ERR_INVALID)
        self.timeout_ms = timeout_ms
        self.active_sessions = self.free_acks = self.reservations = 0
        self.session = None
        self.split = split
        self.process = subprocess.Popen(
            [supervisor, Path(manifest).absolute(), Path(config).absolute(), str(self.split),
             sys.executable, Path(__file__).parent.resolve(), sysconfig.get_path('purelib'),
             *self.execution.arguments()],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            ready = json.loads(self.process.stdout.readline(1 << 20))
            self.arith_class_id = ready['arith_class_id']
            if not self.execution.accepts_class(self.arith_class_id):
                raise ValueError
            self.pids = tuple(ready['pids'])
            self.layers = ready['layers']
            self.eps = ready['eps']
            self.heads = ready['heads']
            self.width = ready['width']
            weights = read_weights(ready['shared'])
            shape = (ready['vocab'], ready['hidden_size'])
            self.embed = take_weight(weights, 'model.embed_tokens.weight', *shape)
            self.norm = take_weight(weights, 'model.norm.weight', shape[1])
            self.head = (self.embed if ready['tied'] and 'lm_head.weight' not in weights
                         else take_weight(weights, 'lm_head.weight', *shape))
            if weights or self.width != shape[1]:
                raise ValueError
        except Exception:
            self.close()
            raise AttemptFailed(w.ERR_ATTEMPT) from None

    @contextmanager
    def _transition(self, op, frame):
        """Keep dispatch and the local cursor update in one failure boundary."""
        acknowledged = False
        try:
            reply = self._rpc(op, frame)
            acknowledged = True
            yield reply
        except BaseException as error:
            # Only an explicit nonterminal rejection guarantees no remote mutation.
            if not acknowledged and type(error) is Rejected:
                raise
            self.close()
            if not isinstance(error, Exception):
                raise  # Preserve process exits and interrupts after cleanup.
            raise AttemptFailed(w.ERR_ATTEMPT) from None

    def _rpc(self, op, frame):
        if self.process.stdin.closed:
            raise AttemptFailed(w.ERR_ATTEMPT)
        request = w.OP.pack(w.OPSET_VERSION, op) + w.encode(frame)
        self.process.stdin.write(request)
        self.process.stdin.flush()
        reply = w.receive(self.process.stdout, expected=frame)
        self.last_receipt = w.read_exact(self.process.stdout, 3)
        self.active_sessions, self.free_acks, self.reservations = self.last_receipt
        if reply.kind == w.ERROR:
            if reply.value in (w.ERR_UNSUPPORTED_OP, w.ERR_INVALID, w.ERR_STALE, w.ERR_CAP):
                raise Rejected(reply.value)
            raise AttemptFailed(w.ERR_ATTEMPT)
        if (reply.kind != (w.RESPONSE if op == w.FORWARD else frame.kind)
                or reply.meta != frame.meta or reply.value != frame.value
                or w.now_ms() >= frame.meta.deadline_ms):
            raise w.InvalidFrame
        return reply

    def _meta(self):
        if self.session is None:
            raise Rejected(w.ERR_STALE)
        return w.Meta(*self.session, 0, self.pos, w.now_ms() + self.timeout_ms)

    def reserve(self, max_tokens, batch_size=1, *, nonce=None, attempt_id=1, generation=0):
        if (type(max_tokens) is not int or type(batch_size) is not int
                or not 0 < max_tokens < 2**32 or not 0 < batch_size < 2**32):
            raise Rejected(w.ERR_CAP)
        if (nonce is not None and (not isinstance(nonce, bytes) or len(nonce) != 16)
                or type(attempt_id) is not int or not 0 <= attempt_id < 2**64
                or type(generation) is not int or not 0 <= generation <= w.MAX_GENERATION):
            raise Rejected(w.ERR_INVALID)
        identity = (secrets.token_bytes(16) if nonce is None else nonce, attempt_id, generation)
        meta = w.Meta(*identity, 0, batch_size, w.now_ms() + self.timeout_ms)
        with self._transition(w.RESERVE, w.Frame(w.KV, meta, max_tokens)):
            self.anchors = [bytes(32)] * (max_tokens + 1)
            self.session, self.pos, self.batch = identity, 0, batch_size

    def rewind(self, new_pos):
        if type(new_pos) is not int or not 0 <= new_pos < 2**32:
            raise Rejected(w.ERR_INVALID)
        meta = self._meta()
        with self._transition(w.REWIND, w.Frame(w.KV, meta, new_pos)):
            self.session = (meta.nonce, meta.attempt_id, meta.generation + 1)
            self.pos = new_pos

    def free(self):
        with self._transition(w.FREE, w.Frame(w.CANCEL, self._meta())):
            self.session, self.anchors = None, []

    @torch.inference_mode()
    def forward(self, token_ids):
        """Return per-position local logits. token_ids are CPU [batch, tokens]."""
        meta = self._meta()
        if (not isinstance(token_ids, torch.Tensor) or token_ids.ndim != 2
                or token_ids.device.type != 'cpu' or token_ids.layout != torch.strided
                or token_ids.dtype not in (torch.int32, torch.int64)):
            raise Rejected(w.ERR_INVALID)
        batch, length = token_ids.shape
        end = self.pos + length
        if batch != self.batch or not length:
            raise Rejected(w.ERR_INVALID)
        # Expanded views can describe huge prefills without owning any storage.
        # Check both the wire cut and local outputs before gathering a single row.
        if (end >= len(self.anchors) or not w.fits_cut(batch, length, self.width)
                or batch * self.heads * length * end > w.MAX_SCORES
                or batch * length * self.head.size(0) * 4 > MAX_LOGITS_BYTES):
            raise Rejected(w.ERR_CAP)
        if token_ids.min() < 0 or token_ids.max() >= self.embed.size(0):
            raise Rejected(w.ERR_INVALID)
        hidden = F.embedding(token_ids, self.embed)
        positions = torch.arange(self.pos, end, dtype=torch.int32).expand(batch, -1)
        anchor = self.anchors[self.pos]
        frame = w.Frame(w.REQUEST, meta, hidden=hidden, positions=positions, anchor=anchor)
        with self._transition(w.FORWARD, frame) as reply:
            for pos in range(self.pos, end):
                anchor = blake3(anchor + pack('<III', pos, self.split, self.layers)).digest()
                self.anchors[pos + 1] = anchor
            if (reply.anchor != anchor or not torch.equal(positions, reply.positions)
                    or reply.hidden.shape != hidden.shape):
                raise w.InvalidFrame
            with torch.autocast('cpu', enabled=False):
                logits = F.linear(rms(reply.hidden, self.norm, self.eps), self.head)
            if not torch.isfinite(logits).all():
                raise w.InvalidFrame
            self.pos = end
            return logits

    def generate(self, text, tokenizer, count, *, seed=None):
        """Use a local tokenizer. Greedy by default, categorical if seeded."""
        if count < 0:
            raise ValueError('negative token count')
        ids = torch.tensor([tokenizer.encode(text)], dtype=torch.long)
        rng = None if seed is None else torch.Generator().manual_seed(seed)
        self.reserve(ids.size(1) + count)
        tokens = []
        try:
            for _ in range(count):
                logits = self.forward(ids)[:, -1]
                ids = (logits.argmax(-1, keepdim=True) if rng is None else
                       torch.multinomial(logits.softmax(-1), 1, generator=rng))
                tokens.append(ids.item())
        finally:
            if self.session is not None:
                self.free()
        return tokenizer.decode(tokens)

    def close(self):
        self.session, self.anchors = None, []
        with suppress(BrokenPipeError):
            self.process.stdin.close()
        self.process.stdout.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.active_sessions = self.reservations = 0

    def __exit__(self, *exc):
        self.close()
