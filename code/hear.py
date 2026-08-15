#!/usr/bin/env python3
"""Simple public HEAR entry point: ``python hear.py BATCH``."""

from __future__ import annotations

import argparse
import sys

from scripts.hear import main as advanced_main


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one batch from data/audio/BATCH with matching text in "
            "data/target_text/BATCH. Completed intermediate files are reused."
        )
    )
    parser.add_argument("batch", help="Batch directory name, for example: my_batch")
    parser.add_argument("--workers", type=int, default=1, help="Files per Stage-1 tool (default: 1)")
    parser.add_argument(
        "--tool-parallelism",
        type=int,
        default=1,
        help="Independent Stage-1 branches to run together (default: 1)",
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        choices=(1, 2, 3),
        default=3,
        help="Stop after this stage (default: 3, the complete evaluation)",
    )
    args = parser.parse_args()

    sys.argv = [
        sys.argv[0],
        "evaluate",
        "--batch",
        args.batch,
        "--skip-existing",
        "--workers",
        str(args.workers),
        "--tool-parallelism",
        str(args.tool_parallelism),
        "--stop-after",
        str(args.stop_after),
    ]
    return advanced_main()


if __name__ == "__main__":
    raise SystemExit(main())
