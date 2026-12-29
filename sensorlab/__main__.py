"""Run with python -m sensorlab."""

import argparse
import json
from pathlib import Path

from .core import MAX_BYTES, demo, detect, irregular, read_csv
from .evaluation import evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline sensor anomaly detection")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("demo", help="Write labeled synthetic CSV")
    generate.add_argument("output", type=Path)
    for name in ("scan", "evaluate"):
        cmd = commands.add_parser(name, help="Score readings" if name == "scan"
                                  else "Evaluate labeled synthetic holdout")
        cmd.add_argument("input", type=Path)
        cmd.add_argument("output", type=Path)
        cmd.add_argument("--rate", type=float, default=.02, help="Fit fraction (default 0.02)")
        cmd.add_argument("--window", type=int, default=12, help="Prior readings for median")
        cmd.add_argument("--max-gap", type=int, default=0, help="Forward fill up to N rows")
        cmd.add_argument("--baseline", type=int, required=name == "evaluate",
                         help="Number of initial rows to fit on")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = demo()
        else:
            with args.input.open("rb") as source:
                frame = read_csv(source.read(MAX_BYTES + 1), args.max_gap)
            if irregular(frame):
                print("Warning: irregular intervals. Features count rows, not elapsed time.")
            print(f"{frame.imputed.ne('').sum()} rows forward filled")
            result = detect(frame, args.rate, window=args.window, baseline=args.baseline)
            if args.command == "evaluate":
                summary, events = evaluate(result)
        result.to_csv(args.output, index=False, mode="x", compression=None)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    source = "Synthetic | " if "synthetic_event" in result else ""
    print(f"{source}{len(result)} readings written to {args.output}")
    if args.command == "evaluate":
        print("Synthetic holdout", json.dumps(summary))
        print(events.to_string(index=False))
    elif args.command == "scan":
        review = result[result.phase != "fit"]
        print(f"{review.flag.sum()} flagged for review in {len(review)} scored rows")


if __name__ == "__main__":
    main()
