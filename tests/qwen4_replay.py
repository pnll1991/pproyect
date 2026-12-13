"""Replay the native Qwen4 regression sequence using qwen4_prefix_cases.py IDs.

With just the fixture directory, write the input for --mode serve to stdout.
With --check LOG, validate the combined stdout and stderr of the engine.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re


REPORT = Path(__file__).resolve().parents[1] / "docs" / "qwen4-3090-kernels.json"
METRICS = re.compile(
    r"^\[SERVE\] prompt=(\d+) out=(\d+) .*?avg_accept=([0-9.]+) .*?cached=(\d+) evaluated=(\d+)"
)


def digest(ids):
    return hashlib.sha256(ids.encode("ascii")).hexdigest()


def prompt(directory, case):
    if case["source"] == "reset":
        ids = "1,2,3,4"
    else:
        ids = (directory / (case["source"] + ".ids")).read_text(encoding="ascii").strip()
        if "edit_at" in case or ids.count(",") + 1 != case["tokens"]:
            parts = ids.split(",", case["tokens"])[:case["tokens"]]
            if "edit_at" in case:
                parts[case["edit_at"]] = "205"
            ids = ",".join(parts)
    if ids.count(",") + 1 != case["tokens"] or digest(ids) != case["input_sha256"]:
        raise ValueError(f"Unexpected input IDs for {case['source']} at length {case['tokens']}")
    return ids


def responses(path):
    pending = None
    with path.open() as log:
        for line in log:
            if line.startswith("ERR "):
                raise ValueError(line.strip())
            if line.startswith("[SERVE]"):
                match = METRICS.match(line)
                if pending or not match:
                    raise ValueError(f"Unexpected frame {line.strip()}")
                pending = match.groups()
            elif line.startswith("OUT "):
                if not pending:
                    raise ValueError("Output without counters")
                yield pending, line[4:].strip()
                pending = None
    if pending:
        raise ValueError("Missing final output")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", type=Path, metavar="LOG")
    args = parser.parse_args()
    replay = json.loads(REPORT.read_text())["replay"]
    cases = replay["cases"]
    sequence = replay["sequence"]
    if not args.check:
        for name, _ in sequence:
            case = cases[name]
            print("REQ", case["limit"], prompt(args.directory, case))
        print("QUIT")
        return

    total = 0
    for index, ((name, hit), (metrics, output)) in enumerate(
            zip(sequence, responses(args.check), strict=True), start=1):
        case = cases[name]
        prompt(args.directory, case)
        tokens, count, accept, cached, evaluated = metrics
        actual = int(tokens), int(count), float(accept), int(cached), int(evaluated)
        expected = case["tokens"], case["output"], case["accept"], hit, case["tokens"] - hit
        if actual != expected:
            raise ValueError(f"Request {index} ({name}) returned {actual}, expected {expected}")
        if output.count(",") + 1 != int(count) or digest(output) != case["output_sha256"]:
            raise ValueError(f"Output IDs changed in request {index} ({name})")
        total += int(count)
    print(f"{len(sequence)} requests matched, including cache counters and {total} output IDs")


if __name__ == "__main__":
    main()
