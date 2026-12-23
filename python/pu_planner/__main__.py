"""Size local Hugging Face tensors or plan aggregate, contiguous pipeline stages."""

import argparse
import json
import sys
from pathlib import Path

from . import PlanningError, load_fleet, load_model, plan
from ._inputs import InputError
from .model import KV_BYTES, RATES


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse includes rejected values and unknown flags in its message.
        super().error("invalid arguments; see --help for supported options")


def _cuts(text):
    return {int(c) for c in text.split(",")}


def main(argv=None):
    parser = _Parser(prog="pu_planner", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    size = commands.add_parser("size", help="report weight, boundary and KV bytes")
    split = commands.add_parser("plan", help="choose contiguous cuts on an aggregate fleet")
    for command in (size, split):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--index", type=Path, required=True)
        command.add_argument("--ctx-len", type=int, default=4096)
        command.add_argument("--batch-size", type=int, default=1)
        command.add_argument("--kv-dtype", choices=KV_BYTES, default="bf16")
        command.add_argument("--weight-dtype", choices=["auto", *RATES], default="auto")
        command.add_argument("--json", action="store_true", help="compact JSON instead of indented JSON")
    split.add_argument("--fleet", type=Path, required=True)
    split.add_argument("--strategy", choices=["dp", "largest-remainder"], default="dp")
    split.add_argument("--forbidden-cuts", type=_cuts, default=(), metavar="1,2,...")
    split.add_argument('--profile', choices=('offline', 'local-cpu'), default='offline')
    split.add_argument('--split', type=int, help='published internal cut for the local CPU profile')
    split.add_argument("--remote-boundary", action="store_true",
                       help="place embedding and LM head on donors instead of the client")
    args = parser.parse_args(argv)
    try:
        model = load_model(args.config, args.index, kv_dtype=args.kv_dtype, weight_dtype=args.weight_dtype)
        if args.command == "size":
            result = model.summary(args.ctx_len, args.batch_size)
        else:
            result = plan(model, load_fleet(args.fleet), ctx_len=args.ctx_len, batch_size=args.batch_size,
                          strategy=args.strategy, forbidden_cuts=args.forbidden_cuts,
                          remote_boundary=args.remote_boundary, profile=args.profile, split=args.split)
        print(json.dumps(result, indent=None if args.json else 2, allow_nan=False))
    except PlanningError as error:
        print(f"{error.reason}: {error}", file=sys.stderr)
        return 1
    except InputError as error:
        print(f"invalid input: {error}", file=sys.stderr)
    # Standard exceptions can include filenames or fragments of untrusted input.
    except OSError:
        print("invalid input: cannot access local file", file=sys.stderr)
    except json.JSONDecodeError as error:
        print(f"invalid input: malformed JSON at line {error.lineno}, column {error.colno}", file=sys.stderr)
    except (ValueError, OverflowError, RecursionError):
        print("invalid input: check encoding, numeric range and nesting depth", file=sys.stderr)
    else:
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
