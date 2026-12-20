"""Reproduce the routing experiments in a new directory, using local data only."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def compare(ref, actual, context, tol):
    if isinstance(ref, dict):
        if ref.keys() != actual.keys():
            raise ValueError(f"Fields differ in {context}")
        for key in ref:
            compare(ref[key], actual[key], f"{context}.{key}", tol)
    elif isinstance(ref, list):
        if len(ref) != len(actual):
            raise ValueError(f"Row count differs in {context}")
        for i, (x, y) in enumerate(zip(ref, actual)):
            compare(x, y, f"{context}[{i}]", tol)
    elif ref != actual:
        try:
            same = math.isclose(float(ref), float(actual), abs_tol=tol, rel_tol=1e-9)
        except (TypeError, ValueError):
            same = False
        if not same:
            raise ValueError(f"{context}: expected {ref}, obtained {actual}")


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp)) if path.suffix == ".csv" else json.load(fp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--core", action="store_true", help="NumPy only, no neural networks or PDF")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced")
    args = parser.parse_args()
    out = args.output.resolve()
    if out in (ROOT, ROOT / "data", ROOT / "results", ROOT / "code"):
        parser.error("Select a separate output folder.")
    start = time.perf_counter()

    def step(filename, *extra):
        subprocess.run([sys.executable, "-B", str(ROOT / "code" / filename), *map(str,extra)],
                       cwd=ROOT, check=True)
    step("reproduce.py", "--output", out)
    if not args.core:
        step("mlp.py", "--output", out)
    checked = 0
    for ref in sorted((ROOT / "results").iterdir()):
        if ref.suffix not in (".csv", ".json") or (args.core and ref.name == "mlp.csv"):
            continue
        compare(load(ref), load(out/ref.name), ref.name, 1e-5 if ref.name == "mlp.csv" else 1e-7)
        checked += 1
    print(f"Compared {checked} output files with the bundled reference values.", flush=True)
    print(f"Done in {time.perf_counter()-start:.2f} s. Output directory: {out}")


if __name__ == "__main__":
    main()
