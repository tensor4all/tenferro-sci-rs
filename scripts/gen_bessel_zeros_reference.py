# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References of the zeros of J_n, J_n', Y_n and Y_n' (mathematical) and SciPy 1.16.3 parity.

uv run scripts/gen_bessel_zeros_reference.py [--check | --self-test]

The oracle gets the index of a zero by counting sign changes of the function on a grid of step
1/4 from x = n (all positive zeros are larger than n, DLMF 10.21.3, and more than 3 apart). It
refines the zero with mpmath (orders 0 and 1, then the recurrence) by Newton's iteration, and confirms it by a sign change of the
function within 2^-100 relative on both sides. It uses no asymptotic start, unlike the port.

`--self-test` compares the oracle with mpmath's own besseljzero and besselyzero.

SciPy supplies parity values, never mathematical truth.
"""

import argparse
import math
import platform
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import special as sp

from reference_data import header, parse_csv, write_csv

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
KINDS = ("jn", "jnp", "yn", "ynp")
GENERATOR = "scripts/gen_bessel_zeros_reference.py"
PREC = 160
GRID = {"jn": sp.jv, "jnp": sp.jvp, "yn": sp.yv, "ynp": sp.yvp}


def brackets(kind, n, count):
    """The grid cells of the first `count` positive zeros."""
    length = 4 * int(n + 3.3 * count + 6 * (n + 1) ** (1 / 3) * (count + 1) ** (2 / 3) + 20)
    x = max(n, 0.125) + np.arange(length) / 4
    positive = GRID[kind](n, x) > 0
    cells = np.nonzero(positive[1:] != positive[:-1])[0]
    assert len(cells) >= count
    return x[cells[:count]]


def values(kind, n, x):
    """(f, f') of J_n or Y_n, by the recurrence in n from mpmath's orders 0 and 1.

    For x > n both functions oscillate with the order and the recurrence is stable upwards.
    """
    with mp.extraprec(60):
        x = mp.mpf(x)
        f = mp.besselj if kind[0] == "j" else mp.bessely
        low, v = f(0, x), f(1, x)
        if n == 0:
            return low, -v
        for j in range(1, n):
            low, v = v, 2 * j / x * v - low
        return v, low - n * v / x


def with_slope(kind, n, x):
    """The function whose zero is wanted, and its derivative (Bessel's equation)."""
    v, d = values(kind, n, x)
    return (d, -d / x - (1 - (mp.mpf(n) / x) ** 2) * v) if kind.endswith("p") else (v, d)


def refine(kind, n, left):
    with mp.workprec(PREC):
        x = mp.mpf(left) + mp.mpf(1) / 8
        for _ in range(12):
            g, slope = with_slope(kind, n, x)
            step = g / slope
            x -= step
            if abs(step) < mp.ldexp(x, -60):
                break
        delta = mp.ldexp(x, -100)
        low, high = (with_slope(kind, n, x + s * delta)[0] for s in (-1, 1))
        if not (left <= x <= left + 0.25 and low * high < 0):
            raise SystemExit(f"{kind} {n} at {left}: not confirmed ({x})")
        return x


def cases():
    """(order, serial numbers)"""
    yield from ((n, [*range(1, 11), 20, 50, 100]) for n in (0, 1, 2, 3, 5, 10, 30))
    yield from ((n, [1, 2, 3, 10, 100]) for n in (4, 7, 15, 20, 50, 100, 300))
    yield from ((n, [1, 2, 30]) for n in (999, 1000, 1001, 3000, 16383))
    yield from ((n, [1000, 20000]) for n in (0, 1, 2, 40))


def mathematical():
    rows = []
    for n, ks in cases():
        cells = {kind: brackets(kind, n, max(ks)) for kind in KINDS}
        rows += [[n, k] + [float(refine(kind, n, cells[kind][k - 1])) for kind in KINDS] for k in ks]
    return write_csv(None, ["n", "k", *KINDS], rows, preamble=header(GENERATOR, mpmath=mp.__version__, python=platform.python_version()))


def function_values():
    """Y_0' at the zeros of Y_0, Y_1' at those of Y_1, Y_1 at those of Y_1'."""
    ks = [*range(1, 11), 30, 100, 1000]
    cells = [(kind, n, brackets(kind, n, max(ks))) for kind, n in (("yn", 0), ("yn", 1), ("ynp", 1))]
    rows = []
    for k in ks:
        row = [k]
        for kind, n, left in cells:
            with mp.workprec(PREC):
                v, d = values(kind, n, refine(kind, n, left[k - 1]))
            row.append(float(v if kind == "ynp" else d))
        rows.append(row)
    return write_csv(None, ["k", "y0p", "y1p", "y1"], rows, preamble=header(GENERATOR, mpmath=mp.__version__, python=platform.python_version()))


def parity():
    rows = []
    for n in (0, 1, -2, 5, 20, 100, 500):
        rows += [[n, k + 1, *map(float, z)] for k, z in enumerate(zip(*sp.jnyn_zeros(n, 20)))]
    return write_csv(None, ["n", "k", *KINDS], rows, preamble=header(GENERATOR, scipy=scipy.__version__, python=platform.python_version()))


def mode_parity():
    zo, n, m, t = sp.jnjnp_zeros(400)
    rows = [[float(a), int(b), int(c), int(d)] for a, b, c, d in zip(zo, n, m, t)]
    return write_csv(None, ["zo", "n", "m", "t"], rows, preamble=header(GENERATOR, scipy=scipy.__version__, python=platform.python_version()))


FILES = {
    "bessel_zeros.csv": mathematical,
    "bessel_zeros_values.csv": function_values,
    "bessel_zeros_scipy.csv": parity,
    "bessel_zeros_modes_scipy.csv": mode_parity,
}


def check(name, text):
    """References: identical. SciPy: 1e-10 relative (libm and compiler differ between hosts)."""
    old, new = parse_csv((DATA / name).read_text()), parse_csv(text)
    if old[0] != new[0] or len(old[1]) != len(new[1]):
        raise SystemExit(f"{name}: columns or row count differ")
    for a, b in zip(old[1], new[1]):
        for c in old[0]:
            u, v = float(a[c]), float(b[c])
            tol = 1e-10 if name.endswith("scipy.csv") and c in (*KINDS, "zo") else 0.0
            if not abs(u - v) <= tol * max(abs(u), abs(v)):
                raise SystemExit(f"{name}: {c} at {a}: committed {u!r}, now {v!r}")
    print(f"{name}: {len(old[1])} rows agree")


def self_test():
    worst = mp.mpf(0)
    functions = {"jn": (mp.besseljzero, 0), "jnp": (mp.besseljzero, 1), "yn": (mp.besselyzero, 0), "ynp": (mp.besselyzero, 1)}
    for n, ks in ((0, (1, 2, 7)), (1, (1, 2, 30)), (4, (1, 5)), (25, (1, 3)), (60, (2,))):
        for kind, (f, derivative) in functions.items():
            cells = brackets(kind, n, max(ks))
            for k in ks:
                # mpmath counts the zero of J_0' at the origin (DLMF 10.21(i)).
                index = k + (kind == "jnp" and n == 0)
                with mp.workprec(PREC):
                    worst = max(worst, abs(f(n, index, derivative) / refine(kind, n, cells[k - 1]) - 1))
    print(f"self-test: oracle against besseljzero and besselyzero, worst relative difference {mp.nstr(worst, 3)}")
    if worst > mp.ldexp(1, -100) or not math.isfinite(worst):
        raise SystemExit("the oracle disagrees with mpmath's zeros")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    for name, make in FILES.items():
        text = make()
        if args.check:
            check(name, text)
        else:
            (DATA / name).write_text(text)
            print(name, len(text), "bytes")


if __name__ == "__main__":
    main()
