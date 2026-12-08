#!/usr/bin/env python3
"""Compare binary64 Gauss-Kronrod outputs captured on two CI hosts."""

from __future__ import annotations

import csv
import math
import struct
import sys
from pathlib import Path


NODE_ATOL = 5e-14
WEIGHT_RTOL = 2e-12


def read(path: Path) -> dict[tuple[int, int], tuple[float, float]]:
    values = {}
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            if len(row) != 4:
                raise ValueError(f"{path}: expected four columns, got {row!r}")
            n, index, node_bits, weight_bits = row
            key = (int(n), int(index))
            if key in values:
                raise ValueError(f"{path}: duplicate row {key}")
            values[key] = (
                struct.unpack(">d", int(node_bits, 16).to_bytes(8, "big"))[0],
                struct.unpack(">d", int(weight_bits, 16).to_bytes(8, "big"))[0],
            )
    return values


def main() -> int:
    if len(sys.argv) != 5:
        print(
            f"usage: {Path(sys.argv[0]).name} HOST_A.csv HOST_B.csv HOST_A.txt HOST_B.txt",
            file=sys.stderr,
        )
        return 2
    left = read(Path(sys.argv[1]))
    right = read(Path(sys.argv[2]))
    if not left or left.keys() != right.keys():
        print("host snapshots have different orders or row counts", file=sys.stderr)
        return 1

    max_node_abs = 0.0
    max_weight_rel = 0.0
    worst_node = None
    worst_weight = None
    for key in left:
        left_node, left_weight = left[key]
        right_node, right_weight = right[key]
        if not all(map(math.isfinite, (left_node, left_weight, right_node, right_weight))):
            print(f"non-finite host output at {key}", file=sys.stderr)
            return 1
        if left_weight <= 0.0 or right_weight <= 0.0:
            print(f"non-positive host weight at {key}", file=sys.stderr)
            return 1
        node_delta = abs(left_node - right_node)
        weight_delta = abs(left_weight - right_weight) / max(abs(left_weight), abs(right_weight))
        if node_delta > max_node_abs:
            max_node_abs, worst_node = node_delta, key
        if weight_delta > max_weight_rel:
            max_weight_rel, worst_weight = weight_delta, key

    print(f"host A ({sys.argv[3]}):")
    print(Path(sys.argv[3]).read_text().rstrip())
    print(f"host B ({sys.argv[4]}):")
    print(Path(sys.argv[4]).read_text().rstrip())
    print(f"rows compared: {len(left)}")
    print(f"maximum node absolute spread: {max_node_abs:.17e} at {worst_node}")
    print(f"maximum weight relative spread: {max_weight_rel:.17e} at {worst_weight}")
    print(f"limits: node <= {NODE_ATOL:.1e}; relative weight <= {WEIGHT_RTOL:.1e}")
    if max_node_abs > NODE_ATOL or max_weight_rel > WEIGHT_RTOL:
        print("cross-host spread exceeds the stated limits", file=sys.stderr)
        return 1
    print("OK: both hosts agree within the stated limits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
