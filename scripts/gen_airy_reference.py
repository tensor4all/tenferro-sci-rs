# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References for the real-argument `airy` and `airye` of `tsci-specials`.

    uv run scripts/gen_airy_reference.py           # write the CSV file
    uv run scripts/gen_airy_reference.py --check   # verify the committed file

Output: crates/tsci-specials/tests/data/airy_real.csv. Every finite value is
computed by mpmath at two working precisions that must agree to 2^-150 (DLMF
9.2, 9.7). SciPy's values are recorded separately, for parity only, at the
arguments whose low word is zero. The non-finite arguments have no
mathematical reference here: their expected values are SciPy's.

`--check` recomputes every row from the arguments committed in the file, so
that it does not depend on how the host's Python and libm produce the argument
list: mpmath cells must match exactly, SciPy cells to rounding.
"""

from __future__ import annotations

import argparse
import math
import platform
import random
import sys
from pathlib import Path

import mpmath as mp
import scipy
from scipy.special import airy, airye

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates/tsci-specials/tests/data/airy_real.csv"

NAMES = ["ai", "aip", "bi", "bip", "eai", "eaip", "ebi", "ebip"]
COLUMNS = (
    ["x_hi", "x_lo"]
    + [f"{n}_{w}" for n in NAMES for w in ("hi", "lo")]
    + ["mod_value", "mod_derivative"]
    + [f"scipy_{n}" for n in NAMES]
)


def dd(v) -> tuple[float, float]:
    if mp.isnan(v):
        return math.nan, 0.0
    hi = float(v)
    if not math.isfinite(hi) or hi == 0.0:
        # keep the sign of a value that rounds to zero
        return (math.copysign(hi, -1.0) if v < 0 else hi), 0.0
    lo = float(v - mp.mpf(hi))
    # float(v) and float(v - hi) can leave a tie un-normalized
    hi2 = hi + lo
    return hi2, (hi - hi2) + lo


def values(hi: float, lo: float, prec: int):
    """The eight values and the two moduli at `prec` bits."""
    with mp.workprec(prec):
        x = mp.mpf(hi) + mp.mpf(lo)
        u = [mp.airyai(x), mp.airyai(x, 1), mp.airybi(x), mp.airybi(x, 1)]
        if x >= 0:
            z = 2 * x * mp.sqrt(x) / 3
            up, down = mp.exp(z), mp.exp(-z)
            e = [u[0] * up, u[1] * up, u[2] * down, u[3] * down]
        else:
            e = [mp.nan, mp.nan, u[2], u[3]]
        m = mp.sqrt(u[0] ** 2 + u[2] ** 2)
        n = mp.sqrt(u[1] ** 2 + u[3] ** 2)
        return u + e, [m, n]


def reference(hi: float, lo: float):
    # the argument of the exponential and of the phase has about 1.5 log2|x| bits
    extra = max(0, math.frexp(hi)[1]) * 3 // 2
    a, moda = values(hi, lo, 300 + extra)
    b, modb = values(hi, lo, 700 + extra)
    with mp.workprec(700 + extra):
        x = mp.mpf(hi) + mp.mpf(lo)
        for i, (p, q) in enumerate(zip(a, b)):
            if mp.isnan(q):
                assert mp.isnan(p)
                continue
            # next to a zero, relative to the modulus
            size = abs(q) if x >= 0 else modb[i % 2]
            assert abs(p - q) <= size * mp.mpf(2) ** -150, (hi, lo, NAMES[i])
        return b, modb


def scipy_values(x: float) -> list[float]:
    return [float(v) for v in airy(x)] + [float(v) for v in airye(x)]


def row(hi: float, lo: float) -> list[str]:
    if math.isfinite(hi):
        v, mod = reference(hi, lo)
        with mp.workprec(700 + max(0, math.frexp(hi)[1]) * 3 // 2):
            cells = [c for u in v for c in dd(u)]
            cells += [float(m) for m in mod]
    else:
        cells = [c for u in scipy_values(hi) for c in (u, 0.0)]
        cells += [math.nan, math.nan]
    parity = [repr(s) for s in scipy_values(hi)] if lo == 0.0 else [""] * 8
    return [repr(hi), repr(lo)] + [repr(float(c)) for c in cells] + parity


def arguments() -> list[tuple[float, float]]:
    """The requested arguments `(hi, lo)`; used only to write the file."""
    xs: list[float] = []

    def near(v: float) -> None:
        xs.extend([math.nextafter(v, -math.inf), v, math.nextafter(v, math.inf)])

    # zeros, tiny and subnormal
    xs += [0.0, -0.0]
    for t in (5e-324, 2.5e-320, 1e-310, 2.2250738585072014e-308, 1e-300, 1e-100, 1e-30, 1e-16, 1e-8):
        xs += [t, -t]
    # ordinary arguments, with SciPy's hand-written ones (0.99, 0.41, -0.36, 0.01)
    for t in (0.01, 0.1, 0.36, 0.41, 0.5, 0.99, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 9.5, 12.0, 15.0, 20.0, 25.0, 29.0):
        xs += [t, -t]
    # every algorithm switch: Cephes (2.09, 8.3203353, 10), Df64 (30), and
    # half way between two Taylor nodes
    for t in (-30.0, -10.0, -2.09, 2.09, 8.3203353, 10.0, 30.0):
        near(t)
    for t in (-29.875, -0.125, 0.125, 29.875):
        near(t)
    # next to zeros of each component
    for k in (1, 2, 3, 5, 10, 20, 35, 36, 37, 100, 1000, 100000):
        with mp.workprec(200):
            zeros = [mp.airyaizero(k), mp.airyaizero(k, derivative=1), mp.airybizero(k), mp.airybizero(k, derivative=1)]
        for z in zeros:
            near(float(z))
    # large arguments: range limits of Ai and Bi, AMOS's and xsf's limits
    for t in (31.0, 40.0, 60.0, 90.0, 100.0, 102.0, 103.0, 103.892, 104.0, 104.2, 104.5, 105.0, 106.0,
              107.0, 107.5, 108.0, 110.0, 150.0, 199.0, 201.0, 1e3, 1e5, 1e6, 1048576.0, 1048577.0, 1e7,
              1e10, 1e22, 1e100, 1e300, sys.float_info.max):
        xs += [t, -t]
    xs += [-100000.0, -10000000.0, -1e24]
    near(-17179869184.0)
    near(17179869184.0)
    # fixed-seed sweeps
    rng = random.Random(20261224)
    xs += [rng.uniform(-30.0, 30.0) for _ in range(120)]
    xs += [rng.uniform(30.0, 108.0) for _ in range(20)]
    xs += [-math.exp(rng.uniform(math.log(30.0), math.log(1e6))) for _ in range(40)]
    xs += [-math.exp(rng.uniform(math.log(1e6), math.log(1e15))) for _ in range(10)]

    pairs = [(x, 0.0) for x in xs] + [(math.inf, 0.0), (-math.inf, 0.0), (math.nan, 0.0)]
    # Df64 arguments with a non-zero low word
    for x in xs:
        if x != 0.0 and abs(x) >= 1e-250 and rng.random() < 0.2:
            pairs.append((x, rng.choice((-1.0, 1.0)) * rng.uniform(0.05, 0.45) * math.ulp(x)))
    # pairs for which only the low word crosses a Df64 switch
    for t in (-30.0, -29.875, -0.125, 0.125, 29.875, 30.0):
        pairs += [(t, -1e-30), (t, 1e-30)]
    pairs += [(0.0, 0.0), (1.0, 1e-20), (-1.0, -1e-20)]
    seen: set[tuple[str, str]] = set()
    out = []
    for hi, lo in pairs:
        key = (repr(hi), repr(lo))
        if key not in seen:
            assert not math.isfinite(hi) or hi + lo == hi, (hi, lo)
            seen.add(key)
            out.append((hi, lo))
    return out


HEADER = [
    "# scripts/gen_airy_reference.py; mpmath: two agreeing precisions; SciPy values: parity only",
    f"# mpmath {mp.__version__}, scipy {scipy.__version__}",
    "# columns: " + ",".join(COLUMNS),
]


def close(a: str, b: str, floor: float) -> bool:
    if a == b:
        return True
    if a == "" or b == "":
        return False
    x, y = float(a), float(b)
    if not (math.isfinite(x) and math.isfinite(y)):
        return repr(x) == repr(y)
    return abs(x - y) <= 1e-12 * max(abs(x), abs(y), floor) + 4 * 5e-324


def check(shard: tuple[int, int]) -> None:
    lines = OUT.read_text().splitlines()
    head = [line for line in lines if line.startswith("#")]
    assert [h for h in head if not h.startswith("# generated")] == HEADER
    rows = [line.split(",") for line in lines if not line.startswith("#")]
    keys = [(r[0], r[1]) for r in rows]
    assert len(set(keys)) == len(keys), "duplicate argument"
    n_ref = len(COLUMNS) - 8
    part, parts = shard
    for i, old in enumerate(rows):
        if i % parts != part:
            continue
        assert len(old) == len(COLUMNS), i
        new = row(float(old[0]), float(old[1]))
        assert old[:n_ref] == new[:n_ref], (old[:2], [c for c, a, b in zip(COLUMNS, old, new) if a != b])
        negative = float(old[0]) < 0
        for j in range(8):
            floor = float(old[n_ref - 2 + j % 2]) if negative and math.isfinite(float(old[n_ref - 2 + j % 2])) else 0.0
            assert close(old[n_ref + j], new[n_ref + j], floor), (old[:2], NAMES[j], old[n_ref + j], new[n_ref + j])
    print(f"checked {len(rows[part::parts])} of {len(rows)} rows (python {platform.python_version()})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--shard", default="0/1", help="check rows i with i %% n == k, as k/n")
    args = parser.parse_args()
    if args.check:
        part, parts = args.shard.split("/")
        check((int(part), int(parts)))
        return
    head = [f"# generated by scripts/gen_airy_reference.py on {__import__('datetime').date.today()}"]
    rows = [",".join(row(hi, lo)) for hi, lo in arguments()]
    OUT.write_text("\n".join(head + HEADER + rows) + "\n")
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
