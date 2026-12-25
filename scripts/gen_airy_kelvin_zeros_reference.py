# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References of the zeros of the Airy and Kelvin functions (mathematical) and SciPy 1.16.3 parity.

uv run scripts/gen_airy_kelvin_zeros_reference.py [--check | --self-test | --constants]

The oracle gets the index of a zero by counting sign changes on a grid that has at least 12
points between two zeros. It refines the zero with mpmath by Newton's iteration, and confirms it
by a sign change of the function within 2^-100 relative on both sides. It uses no asymptotic
start, unlike the port.

`--self-test` compares the Airy oracle with mpmath's airyaizero and airybizero, and the Kelvin
functions, computed here as I_n and K_n of x exp(i pi/4), with mpmath's ber, bei, ker and kei.
`--constants` prints the first eight Airy zeros and values for `src/airy_zeros.rs`; `--check`
compares them with that file.

SciPy supplies parity values, never mathematical truth.
"""

import argparse
import math
import platform
import re
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import special as sp

from reference_data import header, parse_csv, write_csv

CRATE = Path(__file__).resolve().parents[1] / "crates/tsci-specials"
DATA = CRATE / "tests/data"
GENERATOR = "scripts/gen_airy_kelvin_zeros_reference.py"
AIRY = ("ai", "aip", "bi", "bip")
KELVIN = ("ber", "bei", "ker", "kei", "berp", "beip", "kerp", "keip")
PREC = 160


def airy_grid(count):
    """Cells of the first `count` zeros, in xi = (2/3) (-x)^(3/2), where the zeros are about pi apart."""
    xi = np.arange(4 * int(3.2 * count + 8)) / 4
    values = sp.airy(-((1.5 * xi) ** (2 / 3)))
    return {name: cells(xi, v, count) for name, v in zip(AIRY, values)}


def kelvin_grid(count):
    """Cells of the first `count` zeros; the functions are scaled by exp(-+x/sqrt(2)), which keeps the signs."""
    x = np.arange(1, 4 * int(4.5 * count + 12)) / 4
    z, back = x * np.exp(0.25j * np.pi), np.exp(-1j * x / math.sqrt(2))
    r = np.exp(0.25j * np.pi)
    pairs = (sp.ive(0, z), sp.kve(0, z) * back, r * sp.ive(1, z), -r * sp.kve(1, z) * back)
    return {name: cells(x, v, count) for name, v in zip(KELVIN, (part for p in pairs for part in (p.real, p.imag)))}


def cells(x, values, count):
    positive = values > 0
    i = np.nonzero(positive[1:] != positive[:-1])[0]
    assert len(i) >= count and np.diff(i).min() >= 9
    return [(float(x[j]), float(x[j + 1])) for j in i[:count]]


def airy(name, x):
    """(g, g') for the function g with the wanted zero, x < 0."""
    f = mp.airyai if name[0] == "a" else mp.airybi
    v, d = f(x), f(x, derivative=1)
    return (d, x * v) if name.endswith("p") else (v, d)


def k0_k1(z):
    """K_0(z) and K_1(z). mpmath's besselk takes up to 0.3 s at medium z, so there K_0 is the power
    series DLMF 10.31.2, with guard bits for its cancellation, and K_1 comes from the Wronskian
    I_0 K_1 + I_1 K_0 = 1/z (10.28.2)."""
    size = float(abs(z))
    if size > 90:
        return mp.besselk(0, z), mp.besselk(1, z)
    prec = mp.mp.prec
    with mp.workprec(prec + 40 + int(3 * size)):
        term, h, total, m = mp.mpf(1), mp.mpf(0), mp.mpf(0), 0
        while m < size or abs(term) > mp.ldexp(1, -mp.mp.prec):
            m += 1
            term *= z * z / (4 * m * m)
            h += mp.mpf(1) / m
            total += h * term
        i0, i1 = mp.besseli(0, z), mp.besseli(1, z)
        k0 = -(mp.log(z / 2) + mp.euler) * i0 + total
        return k0, (1 / z - i1 * k0) / i0


def kelvin_pair(name, x):
    """(f, f') of ber + i bei or ker + i kei."""
    r = mp.expjpi(mp.mpf(1) / 4)
    if name[0] == "b":
        return mp.besseli(0, r * x), r * mp.besseli(1, r * x)
    k0, k1 = k0_k1(r * x)
    return k0, -r * k1


def kelvin(name, x):
    v, d = kelvin_pair(name, x)
    if name.endswith("p"):
        v, d = d, 1j * v - d / x  # the equation x^2 w'' + x w' - i x^2 w = 0 (DLMF 10.61.3)
    return (v.imag, d.imag) if name[1:3] == "ei" else (v.real, d.real)


def refine(f, name, low, high):
    """The zero between low and high, at PREC bits."""
    x = (low + high) / 2
    for _ in range(14):
        g, slope = f(name, x)
        step = g / slope
        x -= step
        if abs(step) < mp.ldexp(abs(x), -60):
            break
    delta = mp.ldexp(x, -100)
    if not (min(low, high) <= x <= max(low, high) and f(name, x - delta)[0] * f(name, x + delta)[0] < 0):
        raise SystemExit(f"{name} in [{low}, {high}]: not confirmed ({x})")
    return x


def airy_zero(name, cell):
    return refine(airy, name, *(-mp.cbrt((mp.mpf(1.5) * mp.mpf(v)) ** 2) for v in cell))


def airy_row(cells_, k):
    """a, a', Ai(a'), Ai'(a), b, b', Bi(b'), Bi'(b): SciPy's order."""
    row = []
    with mp.workprec(PREC):
        for f, name in ((mp.airyai, "ai"), (mp.airybi, "bi")):
            z, zp = (airy_zero(n, cells_[n][k - 1]) for n in (name, name + "p"))
            row += [float(v) for v in (z, zp, f(zp), f(z, derivative=1))]
    return row


AIRY_COLUMNS = ["a", "ap", "ai_ap", "aip_a", "b", "bp", "bi_bp", "bip_b"]


def airy_reference():
    ks = [*range(1, 21), 30, 50, 100, 300, 1000, 20000]
    g = airy_grid(max(ks))
    return table(["k", *AIRY_COLUMNS], [[k, *airy_row(g, k)] for k in ks], mpmath=mp.__version__)


def kelvin_reference():
    ks = [*range(1, 21), 30, 50, 100, 200, 250, 1000, 5000]
    g = kelvin_grid(max(ks))
    rows = []
    for k in ks:
        with mp.workprec(PREC):
            rows.append([k] + [float(refine(kelvin, n, *map(mp.mpf, g[n][k - 1]))) for n in KELVIN])
    return table(["k", *KELVIN], rows, mpmath=mp.__version__)


def airy_parity():
    rows = zip(*sp.ai_zeros(50), *sp.bi_zeros(50))
    return table(["k", *AIRY_COLUMNS], [[k + 1, *map(float, r)] for k, r in enumerate(rows)], scipy=scipy.__version__)


def kelvin_parity():
    rows = zip(*sp.kelvin_zeros(50))
    return table(["k", *KELVIN], [[k + 1, *map(float, r)] for k, r in enumerate(rows)], scipy=scipy.__version__)


def table(columns, rows, **versions):
    return write_csv(None, columns, rows, preamble=header(GENERATOR, python=platform.python_version(), **versions))


FILES = {
    "airy_zeros.csv": airy_reference,
    "kelvin_zeros.csv": kelvin_reference,
    "airy_zeros_scipy.csv": airy_parity,
    "kelvin_zeros_scipy.csv": kelvin_parity,
}


def constants():
    g = airy_grid(8)
    return [airy_row(g, k) for k in range(1, 9)]


def check(name, text):
    """References: identical. SciPy: 1e-8 relative (libm and compiler differ between hosts)."""
    old, new = parse_csv((DATA / name).read_text()), parse_csv(text)
    if old[0] != new[0] or len(old[1]) != len(new[1]):
        raise SystemExit(f"{name}: columns or row count differ")
    for a, b in zip(old[1], new[1]):
        for c in old[0]:
            u, v = float(a[c]), float(b[c])
            tol = 1e-8 if name.endswith("scipy.csv") else 0.0
            if not abs(u - v) <= tol * max(abs(u), abs(v)):
                raise SystemExit(f"{name}: {c} at {a}: committed {u!r}, now {v!r}")
    print(f"{name}: {len(old[1])} rows agree")


def check_constants():
    body = re.search(r"const FIRST: .*?= \[(.*?)\n\];", (CRATE / "src/airy_zeros.rs").read_text(), re.S).group(1)
    got = [float(v.replace("_", "")) for v in re.findall(r"-?\d[\d_]*\.[\d_]+", re.sub(r"//.*", "", body))]
    if got != [v for row in constants() for v in row]:
        raise SystemExit("src/airy_zeros.rs: FIRST differs from the oracle")
    print("src/airy_zeros.rs: 64 constants agree")


def self_test():
    worst = mp.mpf(0)
    g = airy_grid(40)
    with mp.workprec(PREC):
        for name in AIRY:
            f = mp.airyaizero if name[0] == "a" else mp.airybizero
            for k in (1, 2, 9, 40):
                worst = max(worst, abs(f(k, int(name.endswith("p"))) / airy_zero(name, g[name][k - 1]) - 1))
        for x in (0.7, 6.0, 31.0, 89.0, 95.0):
            for name, f in (("ber", mp.ber), ("bei", mp.bei), ("ker", mp.ker), ("kei", mp.kei)):
                worst = max(worst, abs(kelvin(name, mp.mpf(x))[0] / f(0, x) - 1))
                slope = mp.diff(lambda t: f(0, t), x)
                if abs(kelvin(name + "p", mp.mpf(x))[0] / slope - 1) > mp.mpf(10) ** -15:
                    raise SystemExit(f"{name}p({x}) disagrees with numerical differentiation")
    print(f"self-test: worst relative difference to mpmath's own functions {mp.nstr(worst, 3)}")
    if not worst < mp.ldexp(1, -100):
        raise SystemExit("the oracle disagrees with mpmath")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    for flag in ("--check", "--self-test", "--constants"):
        g.add_argument(flag, action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if args.constants:
        for row in constants():
            print("    [" + ", ".join(map(repr, row)) + "],")
        return None
    for name, make in FILES.items():
        text = make()
        if args.check:
            check(name, text)
        else:
            (DATA / name).write_text(text)
            print(name, len(text), "bytes")
    if args.check:
        check_constants()
    return None


if __name__ == "__main__":
    main()
