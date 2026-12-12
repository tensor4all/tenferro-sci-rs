#!/usr/bin/env python3
"""Import the published static Gauss-Kronrod rules used for parity checks.

Run from the repository root:

    python3 scripts/gen_integrate_kronrod_static_reference.py
    python3 scripts/gen_integrate_kronrod_static_reference.py --check

The fixture is extracted from pinned QUADPACK tables shipped by SciPy and the
static rules in tensor4all-rs. The runtime tests use only the committed CSV;
this script needs network access to reproduce it.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "crates/tsci-integrate/tests/data/kronrod/static_rules.csv"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
TENSOR4ALL_COMMIT = "71801837667463165ba2b75a11953414be0d9cd3"
SCIPY_URL = (
    "https://raw.githubusercontent.com/scipy/scipy/"
    f"{SCIPY_COMMIT}/scipy/integrate/__quadpack.c"
)
TENSOR4ALL_URL = (
    "https://raw.githubusercontent.com/tensor4all/tensor4all-rs/"
    f"{TENSOR4ALL_COMMIT}/crates/tensor4all-tensorci/src/integration.rs"
)
QUADPACK_POINTS = (15, 21, 31, 41, 51, 61)
TENSOR4ALL_POINTS = (15, 31, 41, 51, 61)


def fetch(url: str) -> str:
    with urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def numbers(text: str) -> list[float]:
    return [float(token.replace("_", "")) for token in re.findall(
        r"[-+]?(?:\d+(?:_?\d)*(?:\.\d*(?:_?\d)*)?|\.\d+(?:_?\d)*)(?:[eE][-+]?\d+(?:_?\d)*)?",
        text,
    )]


def quadpack_rule(source: str, points: int) -> tuple[list[float], list[float]]:
    match = re.search(
        rf"(?m)^void\s*\n\s*dqk{points}\s*\(", source
    )
    if match is None:
        raise ValueError(f"cannot find QUADPACK dqk{points}")
    body_start = source.find("{", match.end())
    next_function = re.search(r"(?m)^void\s*$", source[body_start + 1 :])
    end = body_start + 1 + next_function.start() if next_function else len(source)
    body = source[body_start:end]
    arrays = {
        name: numbers(values)
        for name, values in re.findall(
            r"static const double\s+(wg|xgk|wgk)\[\d+\]\s*=\s*\{([^}]*)\}",
            body,
        )
    }
    n = (points - 1) // 2
    nodes = arrays["xgk"]
    weights = arrays["wgk"]
    if len(nodes) != n + 1 or len(weights) != n + 1:
        raise ValueError(f"unexpected QUADPACK dqk{points} array sizes")
    return [-x for x in nodes[:-1]] + [0.0], weights


def tensor4all_rule(source: str, points: int) -> tuple[list[float], list[float]]:
    def array(name: str) -> list[float]:
        match = re.search(rf"const {name}: \[f64; \d+\] = \[(.*?)\];", source, re.S)
        if match is None:
            raise ValueError(f"cannot find tensor4all {name}")
        return numbers(match.group(1))

    nodes = array(f"GK{points}_NODES")
    weights = array(f"GK{points}_WEIGHTS")
    n = (points - 1) // 2
    if len(nodes) != points or len(weights) != points:
        raise ValueError(f"unexpected tensor4all GK{points} array sizes")
    return nodes[: n + 1], weights[: n + 1]


def render() -> str:
    scipy_source = fetch(SCIPY_URL)
    tensor4all_source = fetch(TENSOR4ALL_URL)
    rows: list[tuple[str, int, int, str, str]] = []
    for source_name, orders, parser, source in (
        ("quadpack", QUADPACK_POINTS, quadpack_rule, scipy_source),
        ("tensor4all-rs", TENSOR4ALL_POINTS, tensor4all_rule, tensor4all_source),
    ):
        for points in orders:
            nodes, weights = parser(source, points)
            for index, (node, weight) in enumerate(zip(nodes, weights, strict=True)):
                rows.append((source_name, (points - 1) // 2, index, repr(node), repr(weight)))

    output = io.StringIO(newline="")
    output.write(
        f"# QUADPACK tables: SciPy commit {SCIPY_COMMIT}, scipy/integrate/__quadpack.c\n"
    )
    output.write(
        f"# tensor4all-rs commit {TENSOR4ALL_COMMIT}, crates/tensor4all-tensorci/src/integration.rs\n"
    )
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["source", "n", "index", "node", "weight"])
    writer.writerows(rows)
    return output.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare generated data to the committed file")
    args = parser.parse_args()
    generated = render()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != generated:
            print(f"reference data differs: {OUTPUT}", file=sys.stderr)
            return 1
        print(f"OK: {OUTPUT}")
        return 0
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(generated)
    print(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
