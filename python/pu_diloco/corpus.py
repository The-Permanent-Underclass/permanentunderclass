"""Built-in public-domain text corpus with BLAKE3 manifests and disjoint worker sharding.

Zero network access is required. Training chunks and the held-out evaluation
shard are strictly disjoint and content-addressed with BLAKE3-256 digests.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from pu_diloco.hash_utils import (
    DATASET_MANIFEST_DOMAIN,
    SHARD_ASSIGN_DOMAIN,
    WORKER_SEED_DOMAIN,
    blake3_digest,
    blake3_hex,
    canonical_json_bytes,
    validate_hex_digest,
)
from pu_diloco.spec import RoundSpec, ValidationError

# Public-domain prose passages (classical 18th/19th-century literature & essays,
# zero copyright restrictions, zero network fetch).
_PUBLIC_DOMAIN_TRAINING_PASSAGES: tuple[str, ...] = (
    (
        "You will rejoice to hear that no disaster has accompanied the commencement of an "
        "enterprise which you have regarded with such evil forebodings. I arrived here "
        "yesterday, and my first task is to assure my dear sister of my welfare and "
        "increasing confidence in the success of my undertaking. I am already far north "
        "of London, and as I walk in the streets of Petersburgh, I feel a cold northern "
        "breeze play upon my cheeks, which braces my nerves and fills me with delight. "
        "Do you understand this feeling? This breeze, which has travelled from the regions "
        "towards which I am advancing, gives me a foretaste of those icy climes.\n\n"
    ),
    (
        "Inspirited by this wind of promise, my daydreams become more fervent and vivid. "
        "I try in vain to be persuaded that the pole is the seat of frost and desolation; "
        "it ever presents itself to my imagination as the region of beauty and delight. "
        "There, Margaret, the sun is for ever visible, its broad disk just skirting the "
        "horizon and diffusing a perpetual splendour. There, for with your leave, my sister, "
        "I will put some trust in preceding navigators, there snow and frost are banished; "
        "and, sailing over a calm sea, we may be wafted to a land surpassing in wonders "
        "and in beauty every region hitherto discovered on the habitable globe.\n\n"
    ),
    (
        "What may not be expected in a country of eternal light? I may there discover the "
        "wondrous power which attracts the needle and may regulate a thousand celestial "
        "observations that require only this voyage to render their seeming eccentricities "
        "consistent for ever. I shall satiate my ardent curiosity with the sight of a part "
        "of the world never before visited, and may tread a land never before imprinted by "
        "the foot of man. These are my enticements, and they are sufficient to conquer all "
        "fear of danger or death and to induce me to commence this laborious voyage with "
        "the joy a child feels when he embarks in a little boat, with his holiday mates.\n\n"
    ),
    (
        "Six years have passed since I resolved on my present undertaking. I can, even now, "
        "remember the hour from which I dedicated myself to this great enterprise. I "
        "commenced by inuring my body to hardship. I accompanied the whale-fishers on "
        "several expeditions to the North Sea; I voluntarily endured cold, famine, thirst, "
        "and want of sleep; I often worked harder than the common sailors during the day "
        "and devoted my nights to the study of mathematics, the theory of medicine, and "
        "those branches of physical science from which a naval adventurer might derive the "
        "greatest practical advantage in distant and uncharted waters.\n\n"
    ),
    (
        "Call me Ishmael. Some years ago, never mind how long precisely, having little or "
        "no money in my purse, and nothing particular to interest me on shore, I thought I "
        "would sail about a little and see the watery part of the world. It is a way I have "
        "of driving off the spleen and regulating the circulation. Whenever I find myself "
        "growing grim about the mouth; whenever it is a damp, drizzly November in my soul; "
        "whenever I find myself involuntarily pausing before quiet warehouses, and bringing "
        "up the rear of every long procession I meet; then, I account it high time to get "
        "to sea as soon as I can with clear skies and open horizons.\n\n"
    ),
    (
        "There now is your insular city of the Manhattoes, belted round by wharves as "
        "Indian isles by coral reefs; commerce surrounds it with her surf. Right and left, "
        "the streets take you waterward. Its extreme downtown is the battery, where that "
        "noble mole is washed by waves, and cooled by breezes, which a few hours previous "
        "were out of sight of land. Look at the crowds of water-gazers there. Circumambulate "
        "the city of a dreamy Sabbath afternoon. Go from Corlears Hook to Coenties Slip, "
        "and from thence, by Whitehall, northward. What do you see? Posted like silent "
        "sentinels all around the town, stand thousands upon thousands of mortal men.\n\n"
    ),
    (
        "In the great design of human society, knowledge is preserved not by solitary "
        "monuments alone, but by the shared labour of many hands working in concert across "
        "distant towns and quiet studies. When an artisan records a careful measurement, "
        "another tests the same principle in a different season and climate, correcting "
        "errors and refining the craft until the rule stands clear against every storm. "
        "So it is with navigation, astronomy, and printing: small instruments in humble "
        "workshops combine to map the oceans, chart the planets, and carry books into every "
        "harbour where readers gather by lamplight to study the world.\n\n"
    ),
    (
        "It is a truth universally acknowledged, that a single person in possession of a "
        "good library must be in want of quiet hours to read through the winter evenings. "
        "However little known the feelings or views of such a reader may be on first "
        "entering a neighbourhood, this truth is so well fixed in the minds of the "
        "surrounding families, that every conversation turns sooner or later to the news "
        "of the county, the arrival of the post, the state of the roads after heavy rain, "
        "and the character of the visitors expected at the next assembly in the town hall.\n\n"
    ),
    (
        "The evening grew calm as the vessel cleared the outer headland, and the lanterns "
        "along the pier dwindled into faint yellow points against the dark hills. On deck, "
        "the watch measured the line, checked the compass card, and noted the steady turn "
        "of the wind toward the northwest. Below in the cabin, charts lay spread across the "
        "oak table beside a brass divider, a leather logbook, and two inkwells wedged "
        "firmly into wooden racks so that no sudden roll of the ship could scatter the "
        "notes written through the long hours of the passage across the open sea.\n\n"
    ),
    (
        "Every winter the river froze from bank to bank, turning the broad valley into a "
        "plain of pale grey ice striped with drifted snow. Travellers wrapped in heavy "
        "wool coats crossed before dawn with sledges loaded with timber, grain, and salted "
        "provisions for the northern villages. When the wind fell silent at dusk, the frost "
        "cracked sharply beneath the stars, and smoke rose straight from the chimneys along "
        "the ridge like slender pillars marking the shelter of warm hearths and steady lamps "
        "kept burning until the morning bell sounded across the quiet square.\n\n"
    ),
    (
        "Natural philosophy begins with patient observation of ordinary things: the fall "
        "of rain into a stone basin, the bend of a reed in a swift current, the slow "
        "passage of shadows across a sunlit wall, and the regular pulse of the tide along "
        "a rocky shore. From these simple appearances, careful experiment extracts exact "
        "proportions that hold equally true for the smallest pendulum in a clockmaker's "
        "room and for the great arcs traced by moons revolving around distant worlds "
        "through the silence of the night sky.\n\n"
    ),
    (
        "By the second week of April the roads dried sufficiently for the stagecoach to "
        "resume its regular timetable between the market towns. Merchants checked their "
        "ledgers, letters sealed with red wax were sorted into leather pouches, and "
        "travellers gathered beneath the arched courtyard of the inn while fresh horses "
        "were harnessed in the crisp morning air. Along the hedgerows, green shoots pushed "
        "through the dark earth, and the sound of bells drifted over the pastures as the "
        "coach rolled briskly down the turnpike toward the eastern coast.\n\n"
    ),
    (
        "In the workshop beside the millrace, gear wheels of seasoned oak and forged iron "
        "turned with a deep, even cadence that could be heard across the meadow whenever "
        "the sluice gates stood open. The miller inspected each sack of flour for fineness "
        "and kept an exact tally on a slate hung near the doorway. Neighbours paused on "
        "the stone bridge to exchange reports of the harvest, compare the height of the "
        "stream after the spring thaw, and plan repairs to the timber footbridge before "
        "the autumn rains returned to swell the channel.\n\n"
    ),
    (
        "A faithful chronicle does not embellish the deeds it records, nor does it conceal "
        "the doubts and setbacks that accompany every serious endeavour. When plans fail "
        "for want of foresight, the honest observer examines the cause without vanity, "
        "marks the flaw in the instrument or the reasoning, and prepares a sounder method "
        "for the next trial. In this steady discipline lies the real progress of the arts "
        "and sciences, which advance less by sudden fortune than by patient verification "
        "and the open exchange of clear evidence among independent minds.\n\n"
    ),
    (
        "At daybreak the harbour awoke with the rattle of anchor chains, the creak of "
        "cordage, and the calls of boatmen ferrying crates of fruit, salt, and woven cloth "
        "between the anchored brigs and the granite quay. Gulls wheeled above the masts in "
        "wide circles while mist lifted slowly from the water, revealing the white "
        "lighthouse perched upon the outer reef. Clerks stood by the customs shed with "
        "manifests in hand, verifying every cask and bale before the wagons set out along "
        "the cobbled lane toward the warehouses of the upper town.\n\n"
    ),
    (
        "Throughout the long summer afternoons the observatory remained cool behind its "
        "thick stone walls. Inside the dome, the brass telescope rested on a heavy pier "
        "isolated from the floorboards so that passing footsteps would not disturb the "
        "fine crosshair of the eyepiece. Assistants transcribed transit timings in neat "
        "columns, checked the pendulum regulator against the meridian mark, and compared "
        "their tables with letters received from corresponding stations in distant cities "
        "so that small discrepancies could be traced and corrected with precision.\n\n"
    ),
)

# Strictly disjoint held-out validation prose (never appears in training chunks).
_PUBLIC_DOMAIN_EVAL_TEXT: str = (
    "When the autumn equinox arrived, the masters of the coastal vessels assembled at "
    "the guildhall to review the soundings taken along the northern shoals during the "
    "summer months. Each captain brought a clean transcript of his logbook, noting the "
    "depth of the channel at low water, the set of the currents around the granite "
    "headlands, and the bearing of every beacon visible in clear weather. By comparing "
    "independent measurements taken under different winds and tides, the committee "
    "produced a single reliable chart that reduced the hazard of the winter passage "
    "for every crew sailing between the northern ports.\n\n"
    "In the quiet library above the square, scholars arranged the newly printed "
    "volumes by subject and compiled an index of maps, letters, and astronomical "
    "tables. Candles burned steadily in brass sconces as the rain tapped against the "
    "tall leaded windows. Before closing the shutters for the night, the librarian "
    "checked each shelf against the handwritten catalogue, verified that the borrowed "
    "ledgers had been returned intact, and recorded the date of every new acquisition "
    "so that future readers could trace the exact provenance of each manuscript.\n\n"
    "Early the next morning a brisk western breeze cleared the clouds from the valley "
    "and carried the scent of pine timber down from the hills. Along the stone quay, "
    "carpenters caulked the seams of a fresh launch while apprentices sorted coils of "
    "hemp rope and stacked iron ballast in neat rows beneath the timber awning. From "
    "the hill above the harbour, one could see the winding river, the bright roofs of "
    "the market town, and the distant sails moving steadily across the sunlit sea "
    "toward the open horizon beyond the lighthouse.\n\n"
    "Careful records preserved across generations remind every traveller that steady "
    "preparation outlasts sudden haste. Whether tending a furnace, guiding a ship "
    "through narrow straits, or checking the balance of an intricate timepiece, the "
    "craftsman relies on verified measurements, disciplined observation, and honest "
    "comparison with independent witnesses. When these habits are upheld together, "
    "even modest workshops scattered across distant provinces accomplish work that "
    "endures cleanly through storm, winter, and the slow passage of years.\n\n"
)


def compute_merkle_root(digests: list[bytes]) -> bytes:
    """Compute a deterministic BLAKE3 binary Merkle root over 32-byte chunk digests.

    Uses distinct domain tags for leaves (0x00), two-child parents (0x01), and
    unpaired odd-width promoted nodes (0x02) so duplicating a trailing chunk
    can never produce a Merkle-root collision across different chunk counts.
    """
    if not digests:
        return blake3_digest(b"pu-merkle-empty-v1")
    level = [blake3_digest(b"\x00" + d) for d in digests]
    while len(level) > 1:
        next_level: list[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            if i + 1 < len(level):
                next_level.append(blake3_digest(b"\x01" + left + level[i + 1]))
            else:
                next_level.append(blake3_digest(b"\x02" + left))
        level = next_level
    return level[0]


@dataclass(frozen=True)
class DatasetManifest:
    """Versioned canonical dataset manifest binding exact chunk count, geometry, and Merkle root."""

    format_version: int
    chunk_count: int
    chunk_size: int
    total_chunk_bytes: int
    chunk_lengths_digest: str
    chunks_merkle_root: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def digest(self) -> str:
        return blake3_hex(DATASET_MANIFEST_DOMAIN + self.to_canonical_bytes())


@dataclass(frozen=True)
class DatasetChunk:
    """Single immutable content-addressed training chunk."""

    chunk_id: int
    data: bytes
    digest: str


@dataclass(frozen=True)
class WorkerAssignment:
    """Verified deterministic training slice and RNG seed pinned to a worker for a round."""

    worker_id: str
    round_id: int
    chunk_ids: tuple[int, ...]
    slice_bytes: bytes
    slice_digest: str
    worker_seed: int


_DISJOINT_WINDOW_BYTES = 64


def _has_chunk_join_overlap(
    chunks: tuple[DatasetChunk, ...],
    windows: list[bytes],
    window_len: int,
) -> bool:
    """Return True if any ``window_len``-byte window occurs across any distinct chunk join (a != b)."""
    if window_len < 2 or not windows or len(chunks) < 2:
        return False

    # Half-split search using O(1) extra memory and C-level bytes.find:
    # Any 2-chunk join w == c_a.data[-s:] + c_b.data[:L-s] (1 <= s <= L-1, a != b)
    # has either s >= half (so w[:half] occurs inside c_a's trailing window)
    # or L - s >= half (so w[-half:] occurs inside c_b's leading window).
    half = max(1, window_len // 2)
    chunk_tails = [
        (ch.chunk_id, ch.data, ch.data[-min(len(ch.data), window_len - 1) :])
        for ch in chunks
    ]
    chunk_heads = [
        (ch.chunk_id, ch.data, ch.data[: min(len(ch.data), window_len - 1)])
        for ch in chunks
    ]

    for w in windows:
        if len(w) != window_len:
            continue
        left_half = w[:half]
        right_half = w[-half:]

        # Case A: split s >= half
        for cid_a, data_a, tail_a in chunk_tails:
            tail_len = len(tail_a)
            if tail_len < half:
                continue
            pos = tail_a.find(left_half)
            while pos != -1:
                s = tail_len - pos
                if half <= s < window_len and data_a.endswith(w[:s]):
                    rem = w[s:]
                    for cid_b, data_b, _ in chunk_heads:
                        if cid_b != cid_a and data_b.startswith(rem):
                            return True
                pos = tail_a.find(left_half, pos + 1)

        # Case B: split 1 <= s < half  (so r = window_len - s > window_len - half >= half)
        for cid_b, data_b, head_b in chunk_heads:
            head_len = len(head_b)
            if head_len < half:
                continue
            pos = head_b.find(right_half)
            while pos != -1:
                r = pos + half
                s = window_len - r
                if 1 <= s < half and data_b.startswith(w[s:]):
                    pref = w[:s]
                    for cid_a, data_a, _ in chunk_tails:
                        if cid_a != cid_b and data_a.endswith(pref):
                            return True
                pos = head_b.find(right_half, pos + 1)

    return False


def _validate_train_eval_disjoint(
    chunks: tuple[DatasetChunk, ...],
    raw_train: bytes,
    eval_bytes: bytes,
    eval_digest: str,
) -> None:
    """Enforce strict stride-1 and cross-chunk-join disjointness between train and eval shards."""
    chunk_digests = {c.digest for c in chunks}
    if eval_digest in chunk_digests:
        raise ValidationError("Held-out eval shard digest matches a training chunk")

    train_joined = b"".join(c.data for c in chunks)
    if eval_bytes in raw_train or eval_bytes in train_joined:
        raise ValidationError("Held-out eval shard appears inside training corpus")

    for chunk in chunks:
        if chunk.data in eval_bytes:
            raise ValidationError(
                f"Training chunk {chunk.chunk_id} appears inside held-out eval shard"
            )

    window = min(_DISJOINT_WINDOW_BYTES, len(eval_bytes))
    if window >= _DISJOINT_WINDOW_BYTES and len(raw_train) >= window:
        # Index every training offset (stride 1) so no non-stride-aligned overlap can slip through.
        train_windows = {
            raw_train[i : i + window]
            for i in range(0, len(raw_train) - window + 1)
        }
        eval_windows = [
            eval_bytes[offset : offset + window]
            for offset in range(0, len(eval_bytes) - window + 1)
        ]
        for ew in eval_windows:
            if ew in train_windows:
                raise ValidationError(
                    "Held-out eval shard shares verbatim byte overlap with training corpus"
                )
        if _has_chunk_join_overlap(chunks, eval_windows, window):
            raise ValidationError(
                "Held-out eval shard shares verbatim byte overlap across shuffled training chunk joins"
            )


class PublicCorpus:
    """Built-in public-domain corpus partitioned into BLAKE3-pinned train chunks & eval shard."""

    def __init__(
        self,
        *,
        train_text: str | None = None,
        eval_text: str | None = None,
        chunk_size: int = 512,
    ) -> None:
        if chunk_size < 128:
            raise ValidationError(f"chunk_size must be >= 128, got {chunk_size}")
        self.chunk_size = chunk_size
        raw_train = (
            train_text.encode("utf-8")
            if train_text is not None
            else "".join(_PUBLIC_DOMAIN_TRAINING_PASSAGES).encode("utf-8")
        )
        raw_eval = (
            eval_text.encode("utf-8")
            if eval_text is not None
            else _PUBLIC_DOMAIN_EVAL_TEXT.encode("utf-8")
        )
        if len(raw_train) < chunk_size * 5:
            raise ValidationError("Training corpus must contain at least 5 chunks")
        if len(raw_eval) < 256:
            raise ValidationError("Eval shard must contain at least 256 bytes")

        chunks: list[DatasetChunk] = []
        num_full = len(raw_train) // chunk_size
        for cid in range(num_full):
            segment = raw_train[cid * chunk_size : (cid + 1) * chunk_size]
            chunks.append(DatasetChunk(chunk_id=cid, data=segment, digest=blake3_hex(segment)))

        chunks_tuple = tuple(chunks)
        eval_digest = blake3_hex(raw_eval)
        _validate_train_eval_disjoint(chunks_tuple, raw_train, raw_eval, eval_digest)

        self._raw_train: bytes = raw_train
        self._chunks: tuple[DatasetChunk, ...] = chunks_tuple
        self._eval_bytes: bytes = raw_eval
        self._eval_shard_digest: str = eval_digest

        manifest_leaf_digests = [bytes.fromhex(c.digest) for c in self._chunks]
        chunks_merkle_root = compute_merkle_root(manifest_leaf_digests).hex()
        chunk_lengths_payload = b"".join(
            struct.pack("<QQ", c.chunk_id, len(c.data)) for c in self._chunks
        )
        self._dataset_manifest = DatasetManifest(
            format_version=1,
            chunk_count=len(self._chunks),
            chunk_size=self.chunk_size,
            total_chunk_bytes=sum(len(c.data) for c in self._chunks),
            chunk_lengths_digest=blake3_hex(chunk_lengths_payload),
            chunks_merkle_root=chunks_merkle_root,
        )
        self._dataset_manifest_digest: str = self._dataset_manifest.digest()

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    @property
    def dataset_manifest(self) -> DatasetManifest:
        return self._dataset_manifest

    @property
    def chunks_merkle_root(self) -> str:
        return self._dataset_manifest.chunks_merkle_root

    @property
    def dataset_manifest_digest(self) -> str:
        return self._dataset_manifest_digest

    @property
    def eval_shard_digest(self) -> str:
        return self._eval_shard_digest

    @property
    def eval_bytes(self) -> bytes:
        return self._eval_bytes

    @property
    def chunks(self) -> tuple[DatasetChunk, ...]:
        return self._chunks

    def assign_disjoint_slices(
        self,
        *,
        round_id: int,
        shard_assignment_seed: bytes,
        worker_ids: list[str] | tuple[str, ...],
    ) -> dict[str, bytes]:
        """Deterministically partition training chunks into strictly disjoint slices per worker.

        Uses BLAKE3 keyed chunk permutation (R13) over
        ``(dataset_manifest_digest, shard_assignment_seed, round_id, chunk_id)``.
        """
        chunk_map = self.assign_disjoint_chunk_ids(
            round_id=round_id,
            shard_assignment_seed=shard_assignment_seed,
            worker_ids=worker_ids,
        )
        return {
            wid: b"".join(self._chunks[cid].data for cid in cids)
            for wid, cids in chunk_map.items()
        }

    def assign_disjoint_chunk_ids(
        self,
        *,
        round_id: int,
        shard_assignment_seed: bytes,
        worker_ids: list[str] | tuple[str, ...],
    ) -> dict[str, tuple[int, ...]]:
        """Return deterministic, strictly disjoint chunk_id tuples for each worker."""
        if not isinstance(round_id, int) or isinstance(round_id, bool) or round_id < 1:
            raise ValidationError(f"round_id must be >= 1, got {round_id!r}")
        if not isinstance(shard_assignment_seed, (bytes, bytearray)) or len(shard_assignment_seed) != 32:
            raise ValidationError("shard_assignment_seed must be 32 bytes")
        if not worker_ids:
            raise ValidationError("worker_ids must be non-empty")
        unique_workers = sorted(set(worker_ids))
        if len(unique_workers) != len(worker_ids):
            raise ValidationError("worker_ids must be unique")
        if len(unique_workers) > len(self._chunks):
            raise ValidationError(
                f"Cannot assign disjoint chunks to {len(unique_workers)} workers "
                f"with only {len(self._chunks)} chunks"
            )

        manifest_bytes = bytes.fromhex(self._dataset_manifest_digest)
        seed_bytes = bytes(shard_assignment_seed)
        round_le = struct.pack("<Q", round_id)

        keyed_chunks = [
            (
                blake3_digest(
                    SHARD_ASSIGN_DOMAIN
                    + manifest_bytes
                    + seed_bytes
                    + round_le
                    + struct.pack("<Q", c.chunk_id)
                ),
                c.chunk_id,
            )
            for c in self._chunks
        ]
        keyed_chunks.sort(key=lambda item: item[0])
        ordered_ids = [cid for _, cid in keyed_chunks]

        buckets: dict[str, list[int]] = {wid: [] for wid in unique_workers}
        for idx, cid in enumerate(ordered_ids):
            wid = unique_workers[idx % len(unique_workers)]
            buckets[wid].append(cid)

        return {wid: tuple(cids) for wid, cids in buckets.items()}

    def derive_worker_seed(
        self,
        *,
        round_id: int,
        shard_assignment_seed: bytes,
        worker_id: str,
    ) -> int:
        """Derive a deterministic 63-bit integer RNG seed for a worker in a round."""
        if not isinstance(round_id, int) or isinstance(round_id, bool) or round_id < 1:
            raise ValidationError(f"round_id must be >= 1, got {round_id!r}")
        if not isinstance(shard_assignment_seed, (bytes, bytearray)) or len(shard_assignment_seed) != 32:
            raise ValidationError("shard_assignment_seed must be 32 bytes")
        if not isinstance(worker_id, str) or not worker_id:
            raise ValidationError("worker_id must be a non-empty string")
        manifest_bytes = validate_hex_digest(self._dataset_manifest_digest, "dataset_manifest_digest")
        digest = blake3_digest(
            WORKER_SEED_DOMAIN
            + manifest_bytes
            + bytes(shard_assignment_seed)
            + struct.pack("<Q", round_id)
            + worker_id.encode("utf-8")
        )
        # Positive 63-bit seed compatible with torch.Generator.manual_seed
        return int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF

    def validate_round_disjoint(
        self,
        round_spec: RoundSpec,
        *,
        extra_slices: Iterable[bytes] = (),
    ) -> None:
        """Reject any complete next-token eval example overlapping training offsets or shuffled joins."""
        if self._dataset_manifest_digest != round_spec.dataset_manifest_digest:
            raise ValidationError(
                f"Corpus dataset_manifest_digest mismatch: "
                f"{self._dataset_manifest_digest} != {round_spec.dataset_manifest_digest}"
            )
        if self._eval_shard_digest != round_spec.eval_shard_digest:
            raise ValidationError(
                f"Corpus eval_shard_digest mismatch: "
                f"{self._eval_shard_digest} != {round_spec.eval_shard_digest}"
            )
        seq_len = int(round_spec.inner_optimizer_config["seq_len"])
        example_len = seq_len + 1
        num_windows = (len(self._eval_bytes) - 1) // seq_len
        if num_windows < 1:
            raise ValidationError(
                f"Eval shard length ({len(self._eval_bytes)}) is too short for seq_len={seq_len}"
            )
        eval_examples = [
            self._eval_bytes[i * seq_len : (i + 1) * seq_len + 1]
            for i in range(num_windows)
        ]

        # 1. Check every training byte offset in the raw corpus
        for ex in eval_examples:
            if ex in self._raw_train:
                raise ValidationError(
                    f"Held-out eval shard next-token example (len={example_len}) overlaps training corpus"
                )

        # 2. Check across any distinct chunk join (a != b)
        if _has_chunk_join_overlap(self._chunks, eval_examples, example_len):
            raise ValidationError(
                f"Held-out eval shard next-token example (len={example_len}) overlaps shuffled chunk join"
            )

        # 3. Check every worker's actual concatenated shuffled slice for this round
        if round_spec.worker_roster:
            worker_slices = self.assign_disjoint_slices(
                round_id=round_spec.round_id,
                shard_assignment_seed=round_spec.shard_assignment_seed,
                worker_ids=round_spec.worker_roster,
            )
            for wid, sl in worker_slices.items():
                for ex in eval_examples:
                    if ex in sl:
                        raise ValidationError(
                            f"Held-out eval shard next-token example (len={example_len}) overlaps "
                            f"worker {wid!r} assigned training slice"
                        )

        # 4. Check any caller-supplied slices
        for sl in extra_slices:
            for ex in eval_examples:
                if ex in sl:
                    raise ValidationError(
                        f"Held-out eval shard next-token example (len={example_len}) overlaps supplied slice"
                    )

    def derive_worker_assignment(
        self,
        round_spec: RoundSpec,
        worker_id: str,
    ) -> WorkerAssignment:
        """Derive the exact verified training slice and RNG seed pinned to ``worker_id``."""
        if self._dataset_manifest_digest != round_spec.dataset_manifest_digest:
            raise ValidationError(
                f"Corpus dataset_manifest_digest mismatch: "
                f"{self._dataset_manifest_digest} != {round_spec.dataset_manifest_digest}"
            )
        if self._eval_shard_digest != round_spec.eval_shard_digest:
            raise ValidationError(
                f"Corpus eval_shard_digest mismatch: "
                f"{self._eval_shard_digest} != {round_spec.eval_shard_digest}"
            )
        if not round_spec.worker_roster:
            raise ValidationError(
                "RoundSpec must pin a non-empty worker_roster to derive verified worker assignments"
            )
        if worker_id not in round_spec.worker_roster:
            raise ValidationError(
                f"Worker {worker_id!r} is not in pinned RoundSpec.worker_roster"
            )
        self.validate_round_disjoint(round_spec)

        chunk_map = self.assign_disjoint_chunk_ids(
            round_id=round_spec.round_id,
            shard_assignment_seed=round_spec.shard_assignment_seed,
            worker_ids=round_spec.worker_roster,
        )
        chunk_ids = chunk_map[worker_id]
        for cid in chunk_ids:
            chunk = self._chunks[cid]
            if chunk.digest == self._eval_shard_digest or chunk.data in self._eval_bytes:
                raise ValidationError(
                    f"Assigned training chunk {cid} overlaps with held-out eval shard"
                )
        slice_bytes = b"".join(self._chunks[cid].data for cid in chunk_ids)
        slice_digest = blake3_hex(slice_bytes)
        if (
            slice_digest == self._eval_shard_digest
            or slice_bytes == self._eval_bytes
            or self._eval_bytes in slice_bytes
            or slice_bytes in self._eval_bytes
        ):
            raise ValidationError("Derived training slice overlaps with held-out eval shard")

        seed = self.derive_worker_seed(
            round_id=round_spec.round_id,
            shard_assignment_seed=round_spec.shard_assignment_seed,
            worker_id=worker_id,
        )
        return WorkerAssignment(
            worker_id=worker_id,
            round_id=round_spec.round_id,
            chunk_ids=chunk_ids,
            slice_bytes=slice_bytes,
            slice_digest=slice_digest,
            worker_seed=seed,
        )

    def verify_worker_assignment(
        self,
        round_spec: RoundSpec,
        worker_id: str,
        assigned_slice: bytes | None = None,
        *,
        worker_seed: int | None = None,
    ) -> WorkerAssignment:
        """Verify caller-supplied slice and seed against the pinned round assignment."""
        assignment = self.derive_worker_assignment(round_spec, worker_id)
        if assigned_slice is not None:
            if not isinstance(assigned_slice, (bytes, bytearray)):
                raise ValidationError("assigned_slice must be bytes")
            provided = bytes(assigned_slice)
            self.validate_round_disjoint(round_spec, extra_slices=(provided,))
            provided_digest = blake3_hex(provided)
            if (
                provided_digest == round_spec.eval_shard_digest
                or provided == self._eval_bytes
                or self._eval_bytes in provided
                or provided in self._eval_bytes
            ):
                raise ValidationError(
                    f"Worker {worker_id!r} was given held-out eval shard data inside training slice"
                )
            if provided_digest != assignment.slice_digest or provided != assignment.slice_bytes:
                raise ValidationError(
                    f"Worker {worker_id!r} assigned_slice digest mismatch: "
                    f"{provided_digest} != expected {assignment.slice_digest}"
                )
        if worker_seed is not None:
            if isinstance(worker_seed, bool) or not isinstance(worker_seed, int):
                raise ValidationError(f"worker_seed must be an integer, got {worker_seed!r}")
            if worker_seed != assignment.worker_seed:
                raise ValidationError(
                    f"Worker {worker_id!r} seed mismatch: {worker_seed} != expected {assignment.worker_seed}"
                )
        return assignment
