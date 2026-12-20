"""Audit, relabel or verify TABX HDF5 v2 from the MAICC repository root."""

import argparse
import json
from pathlib import Path

from src.tabx_reward.spec import POSITIVE_ALIVE, reward_identity
from .publish import publish
from .reader import discover, load_bank
from .relabel import process
from .verify import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "relabel", "verify"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--input", type=Path, required=True)
        cmd.add_argument("--task-bank", type=Path, required=name == "relabel")
        cmd.add_argument("--mode", choices=(POSITIVE_ALIVE,), default=POSITIVE_ALIVE)
        if name == "audit":
            cmd.add_argument("--task")
        else:
            cmd.add_argument("--output", type=Path, required=True)
            cmd.add_argument("--reference-run", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            bank_hash, tasks = load_bank(args.task_bank)
            sources = discover(args.input, bank_hash, task=args.task)
            summary, _ = process(sources, tasks)
            result = dict(reward_relabel=reward_identity(args.mode), summary=summary)
        else:
            run = publish if args.command == "relabel" else verify
            result = run(args.input, args.output, args.task_bank, args.reference_run)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f"TABX {args.command} failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
