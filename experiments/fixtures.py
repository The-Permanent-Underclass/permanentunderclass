"""Read a small, local JSON control. Each experiment checks its own schema."""

import json

MAX_BYTES = 128 * 1024


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def _invalid_number(value):
    raise ValueError("nonstandard JSON number")


def load_fixture(path):
    with path.open("rb") as source:
        raw = source.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("input exceeds 128 KiB")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys,
                      parse_constant=_invalid_number)
