#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.12.16"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Import the published static Gauss-Kronrod rules and check them against mpmath.

Run from the repository root:

    uv run scripts/gen_integrate_kronrod_static_reference.py            # fetch and write the CSV
    uv run scripts/gen_integrate_kronrod_static_reference.py --check    # offline check
    uv run scripts/gen_integrate_kronrod_static_reference.py --check --refetch

Writing fetches two pinned source files: the QUADPACK tables in SciPy's
`scipy/integrate/__quadpack.c` (`dqk15` .. `dqk61`: the Kronrod nodes `xgk` and
weights `wgk`, and the embedded Gauss weights `wg`, whose nodes are the
odd-indexed `xgk`) and the static rules of tensor4all-rs
(`crates/tensor4all-tensorci/src/integration.rs`, Kronrod only).

`--check` needs no network. It compares every committed row with the 50-digit
mpmath rules of `tests/data/kronrod/cases.csv` (orders 7 to 30, written and
checked by `scripts/gen_integrate_kronrod_reference.py`): nodes to `NODE_ATOL`
absolute, weights to the source's `WEIGHT_RTOL` relative. Both sides are thereby checked: a
wrong digit in a published table or in the mpmath data fails here. `--refetch`
also downloads the pinned sources again and requires the CSV text to match.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from pathlib import Path
from urllib.request import urlopen

import mpmath as mp


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "crates/tsci-integrate/tests/data/kronrod/static_rules.csv"
MPMATH = ROOT / "crates/tsci-integrate/tests/data/kronrod/cases.csv"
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
# Measured on the committed tables against 50-digit mpmath: QUADPACK's 33-digit
# constants, read as binary64, are within 1.0e-16 absolute (nodes) and 1.8e-16
# relative (weights); tensor4all-rs' binary64 constants within 1.5e-16 and
# 1.8e-15. The tolerances are those, rounded up.
NODE_ATOL = 2e-16
WEIGHT_RTOL = {"quadpack": 3e-16, "tensor4all-rs": 2e-15}


def fetch(url: str) -> str:
    with urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def numbers(text: str) -> list[float]:
    return [float(token.replace("_", "")) for token in re.findall(
        r"[-+]?(?:\d+(?:_?\d)*(?:\.\d*(?:_?\d)*)?|\.\d+(?:_?\d)*)(?:[eE][-+]?\d+(?:_?\d)*)?",
        text,
    )]


Half = tuple[list[float], list[float]]


def quadpack_rule(source: str, points: int) -> tuple[Half, Half]:
    """Non-positive halves of QUADPACK's Kronrod rule and embedded Gauss rule."""
    match = re.search(rf"(?m)^void\s*\n\s*dqk{points}\s*\(", source)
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
    # QUADPACK stores the positive half from the largest node down to zero.
    xgk, wgk, wg = arrays["xgk"], arrays["wgk"], arrays["wg"]
    if len(xgk) != n + 1 or len(wgk) != n + 1 or len(wg) != (n + 1) // 2:
        raise ValueError(f"unexpected QUADPACK dqk{points} array sizes")
    kronrod = ([-x for x in xgk[:-1]] + [0.0], wgk)
    gauss_nodes = [-xgk[2 * i + 1] if xgk[2 * i + 1] != 0 else 0.0 for i in range(len(wg))]
    return kronrod, (gauss_nodes, wg)


def tensor4all_rule(source: str, points: int) -> Half:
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
    rows: list[tuple[str, int, str, int, str, str]] = []
    for points in QUADPACK_POINTS:
        n = (points - 1) // 2
        for kind, (nodes, weights) in zip(("kronrod", "gauss"), quadpack_rule(scipy_source, points)):
            for index, (node, weight) in enumerate(zip(nodes, weights, strict=True)):
                rows.append(("quadpack", n, kind, index, repr(node), repr(weight)))
    for points in TENSOR4ALL_POINTS:
        nodes, weights = tensor4all_rule(tensor4all_source, points)
        for index, (node, weight) in enumerate(zip(nodes, weights, strict=True)):
            rows.append(("tensor4all-rs", (points - 1) // 2, "kronrod", index, repr(node), repr(weight)))

    output = io.StringIO(newline="")
    output.write(f"# QUADPACK tables: SciPy commit {SCIPY_COMMIT}, scipy/integrate/__quadpack.c\n")
    output.write(
        f"# tensor4all-rs commit {TENSOR4ALL_COMMIT}, crates/tensor4all-tensorci/src/integration.rs\n"
    )
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["source", "n", "rule", "index", "node", "weight"])
    writer.writerows(rows)
    return output.getvalue()


def table_rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))


def check_against_mpmath(committed: str) -> None:
    with mp.workdps(50):
        reference = {
            (int(row["n"]), row["rule"], int(row["index"])): (mp.mpf(row["node"]), mp.mpf(row["weight"]))
            for row in table_rows(MPMATH.read_text())
        }
        worst_node = mp.mpf(0)
        worst_weight = mp.mpf(0)
        counts: dict[tuple[str, str], int] = {}
        for row in table_rows(committed):
            key = (int(row["n"]), row["rule"], int(row["index"]))
            if key not in reference:
                raise AssertionError(f"{row['source']} {key}: no mpmath reference")
            node, weight = reference[key]
            node_error = abs(mp.mpf(row["node"]) - node)
            weight_error = abs(mp.mpf(row["weight"]) - weight) / weight
            worst_node = max(worst_node, node_error)
            worst_weight = max(worst_weight, weight_error)
            if node_error > NODE_ATOL or weight_error > WEIGHT_RTOL[row["source"]]:
                raise AssertionError(
                    f"{row['source']} n={key[0]} {key[1]} {key[2]}: node error "
                    f"{mp.nstr(node_error, 3)}, weight relative error {mp.nstr(weight_error, 3)}"
                )
            counts[(row["source"], row["rule"])] = counts.get((row["source"], row["rule"]), 0) + 1
    for (source, rule), count in sorted(counts.items()):
        print(f"OK: {count} {source} {rule} rows")
    print(
        f"largest node error {mp.nstr(worst_node, 3)} (tolerance {NODE_ATOL:g}), largest weight "
        f"relative error {mp.nstr(worst_weight, 3)} (tolerances {WEIGHT_RTOL}) against 50-digit mpmath"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="check the committed CSV; write nothing")
    parser.add_argument("--refetch", action="store_true", help="with --check: also fetch the sources again")
    args = parser.parse_args()
    if not args.check:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(render())
        print(f"wrote {OUTPUT}")
        return 0
    committed = OUTPUT.read_text()
    if args.refetch and render() != committed:
        print(f"reference data differs from the pinned sources: {OUTPUT}", file=sys.stderr)
        return 1
    check_against_mpmath(committed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
