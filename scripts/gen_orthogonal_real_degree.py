# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate and check `crates/tsci-specials/tests/data/orthogonal_real_degree.csv`:
the orthogonal polynomials of a degree that is not an integer, and of an
integer-valued degree through the same functions (tensor4all/tenferro-sci-rs#349).

    uv run scripts/gen_orthogonal_real_degree.py          # write the table
    uv run scripts/gen_orthogonal_real_degree.py --check  # compare with the committed one

The references are the hypergeometric forms (DLMF 18.5) with the working
precision doubled until two of them agree to 1e-39, relative to the exact
binary64 arguments. The Chebyshev values are checked against the trigonometric
form. The others are checked against the recurrence in the degree (DLMF 18.9),
which the hypergeometric form does not use.

Tolerance, stated in the documentation of the functions: an error of at most
`64 eps (|f| + kappa)`, `kappa = sum |p df/dp|` over the arguments `p` (the
effect of rounding them), `eps` = 2^-52 for f64 and 2^-104 for Df64. An
integer-valued degree has no derivative in the degree here and takes the
integer-degree functions, whose f64 kernels are less accurate: 1e-12 times
`|f| + kappa` is allowed in f64.

Columns: function, a0, a1, a2, a3 (unused empty), ref_hi, ref_lo, tol_f64,
tol_df64 (relative to the reference).
"""
import argparse
import datetime
import math
import platform
import random
from multiprocessing import Pool
from pathlib import Path

import mpmath
from mpmath import mp, mpf

DEST = Path(__file__).resolve().parent.parent / "crates/tsci-specials/tests/data/orthogonal_real_degree.csv"
HALF = mpf(1) / 2


def jacobi(n, a, b, z):
    return mp.binomial(n + a, n) * mp.hyp2f1(-n, n + a + b + 1, a + 1, z)


def gegenbauer(n, a, z):
    return mp.gammaprod([n + 2 * a], [n + 1, 2 * a]) * mp.hyp2f1(-n, n + 2 * a, a + HALF, z)


def chebyt(n, z):
    return mp.hyp2f1(-n, n, HALF, z)


def chebyu(n, z):
    return (n + 1) * mp.hyp2f1(-n, n + 2, 3 * HALF, z)


def legendre(n, z):
    return mp.hyp2f1(-n, n + 1, 1, z)


def genlaguerre(n, a, x):
    return mp.binomial(n + a, n) * mp.hyp1f1(-n, a + 1, x)


FUNCTIONS = {
    "eval_jacobi": lambda n, a, b, x: jacobi(n, a, b, (1 - x) / 2),
    "eval_sh_jacobi": lambda n, p, q, x: jacobi(n, p - q, q - 1, 1 - x) / mp.binomial(2 * n + p - 1, n),
    "eval_gegenbauer": lambda n, a, x: gegenbauer(n, a, (1 - x) / 2),
    "eval_chebyt": lambda n, x: chebyt(n, (1 - x) / 2),
    "eval_chebyu": lambda n, x: chebyu(n, (1 - x) / 2),
    "eval_chebyc": lambda n, x: 2 * chebyt(n, (1 - x / 2) / 2),
    "eval_chebys": lambda n, x: chebyu(n, (1 - x / 2) / 2),
    "eval_sh_chebyt": lambda n, x: chebyt(n, 1 - x),
    "eval_sh_chebyu": lambda n, x: chebyu(n, 1 - x),
    "eval_legendre": lambda n, x: legendre(n, (1 - x) / 2),
    "eval_sh_legendre": lambda n, x: legendre(n, 1 - x),
    "eval_laguerre": lambda n, x: genlaguerre(n, 0, x),
    "eval_genlaguerre": genlaguerre,
}

# Argument of the base polynomial.
BASE_X = {
    "eval_chebyc": lambda x: x / 2,
    "eval_chebys": lambda x: x / 2,
    "eval_sh_jacobi": lambda x: 2 * x - 1,
    "eval_sh_chebyt": lambda x: 2 * x - 1,
    "eval_sh_chebyu": lambda x: 2 * x - 1,
    "eval_sh_legendre": lambda x: 2 * x - 1,
}


def value(name, args):
    """The value to 1e-39, from two working precisions that agree."""
    last = None
    for bits in (300, 600, 1200, 2400, 4800, 9600):
        with mp.workprec(bits):
            try:
                v = mp.re(FUNCTIONS[name](*[mpf(a) for a in args]))
            except (mp.NoConvergence, ZeroDivisionError):
                continue
            if last is not None and abs(v - last) <= mpf(10) ** -39 * abs(v):
                return v
            last = v
    raise SystemExit(f"no reference for {name}{args}")


def second_form(name, args, v):
    """|v - (another formula)| relative to the size of its terms."""
    n, x = mpf(args[0]), BASE_X.get(name, lambda x: x)(mpf(args[-1]))
    if "cheby" in name or name == "eval_chebyt":
        t = mp.acos(x)  # imaginary for x > 1
        c = 2 if name == "eval_chebyc" else 1
        if name[-1] in "tc":
            w = c * mp.re(mp.cos(n * t))
        elif x == 1:
            w = n + 1
        else:
            w = mp.re(mp.sin((n + 1) * t) / mp.sin(t))
        return abs(w - v) / max(abs(v), mpf(10) ** -10)
    if name in ("eval_laguerre", "eval_genlaguerre"):
        a = mpf(args[1]) if len(args) == 3 else mpf(0)
        f = lambda m: genlaguerre(m, a, x)
        terms = [(n + 1) * f(n + 1), -(2 * n + a + 1 - x) * f(n), (n + a) * f(n - 1)]
    else:
        z = (1 - x) / 2
        if "legendre" in name:
            a = b = mpf(0)
        elif name == "eval_gegenbauer":
            a = b = mpf(args[1]) - HALF
        elif name == "eval_sh_jacobi":
            a, b = mpf(args[1]) - mpf(args[2]), mpf(args[2]) - 1
        else:
            a, b = mpf(args[1]), mpf(args[2])
        # DLMF 18.9.2 at n: with t = 2n + a + b
        t = 2 * n + a + b
        f = lambda m: jacobi(m, a, b, z)
        terms = [
            2 * (n + 1) * (n + a + b + 1) * t * f(n + 1),
            -(t + 1) * ((t + 2) * t * x + a * a - b * b) * f(n),
            2 * (n + a) * (n + b) * (t + 2) * f(n - 1),
        ]
        # The recurrence is for the Jacobi normalization: compare its middle term with v.
        scale = {"eval_gegenbauer": lambda: mp.gammaprod([2 * mpf(args[1]) + n, a + 1], [2 * mpf(args[1]), a + 1 + n]),
                 "eval_sh_jacobi": lambda: 1 / mp.binomial(2 * n + mpf(args[1]) - 1, n)}.get(name, lambda: mpf(1))()
        if abs(f(n) * scale - v) > abs(v) * mpf(10) ** -30:
            return mpf(1)
    return abs(sum(terms)) / max(abs(u) for u in terms)


def row(case):
    name, args = case
    v = value(name, args)
    with mp.workprec(2400 + 6 * int(min(abs(args[0]), 2000))):
        if second_form(name, args, v) > mpf(10) ** -30:
            raise SystemExit(f"the second formula disagrees for {name}{args}")
        integral = args[0] == math.floor(args[0]) and args[0] >= 0
        h, kappa = mpf(2) ** -300, mpf(0)
        for i in range(1 if integral else 0, len(args)):
            moved = [mpf(a) for a in args]
            moved[i] *= 1 + h
            kappa += abs(mp.re(FUNCTIONS[name](*moved)) - v) / h
        size = 1 + kappa / abs(v)
        tol64 = float(size * (mpf("1e-12") if integral else 64 * mpf(2) ** -52))
        toldd = float(size * 64 * mpf(2) ** -104)
        hi = float(v)
        lo = float(v - mpf(hi))
    cells = [repr(float(a)) for a in args] + [""] * (4 - len(args))
    return ",".join([name, *cells, repr(hi), repr(lo), f"{tol64:.3e}", f"{toldd:.3e}"])


ISSUE = [
    ("eval_chebyt", (13.75, -0.9)),
    ("eval_chebyu", (13.75, -0.9)),
    ("eval_legendre", (19.75, -0.75)),
    ("eval_gegenbauer", (19.75, 0.75, -0.75)),
    ("eval_jacobi", (13.75, 0.25, 0.75, -0.9)),
    ("eval_laguerre", (49.75, 38.5)),
    ("eval_genlaguerre", (86.25, 0.5, 30.25)),
    ("eval_legendre", (171.75, 14.125)),
    ("eval_jacobi", (127.25, 4.0, 1.0, 85.5)),
    # the other six functions
    ("eval_chebyc", (13.75, -1.8)),
    ("eval_chebys", (13.75, -1.8)),
    ("eval_sh_chebyt", (13.75, 0.05)),
    ("eval_sh_chebyu", (13.75, 0.05)),
    ("eval_sh_legendre", (19.75, 0.125)),
    ("eval_sh_jacobi", (13.75, 1.75, 1.25, 0.05)),
    # an integer-valued degree
    ("eval_laguerre", (60.0, 30.0)),
    ("eval_genlaguerre", (86.0, 0.5, 30.25)),
]


def cases():
    out = list(ISSUE)
    rng = random.Random(349)
    # Next to a degree of 0 and next to integers, where the singular part has a small factor.
    out += [("eval_sh_jacobi", (3.591592175712077e-11, 5.641856825932091, 3.6418568259320914, 0.00015648236508686297))]
    for n in (1e-12, 5.0 - 2.0**-50, 5.0 + 2.0**-50, 60.0 - 2.0**-47):
        out += [("eval_jacobi", (n, 0.5, 2.5, -0.99)), ("eval_legendre", (n, -0.7)), ("eval_laguerre", (n, 20.0)),
                ("eval_chebyu", (n, -0.999))]
    # The ends of (-1, 1), the middle, and both sides of 1.
    near = [-1 + 2.0**-53, -1 + 1e-9, -2.0**-60, 2.0**-60, 1 - 2.0**-53, 1 + 2.0**-52, 1 + 1e-9]
    for x in near:
        out += [("eval_legendre", (7.3, x)), ("eval_gegenbauer", (7.3, 0.75, x)), ("eval_chebyt", (7.3, x)),
                ("eval_chebyu", (7.3, x)), ("eval_jacobi", (40.7, -0.5, 1.5, x))]
    for x in (2.0**-70, 1e-9, 0.5, 1 - 2.0**-53, 1 + 2.0**-52):
        out += [("eval_sh_legendre", (7.3, x)), ("eval_sh_chebyt", (7.3, x)), ("eval_sh_chebyu", (7.3, x))]
    for name in ("eval_legendre", "eval_chebyt", "eval_chebyu"):
        out.append((name, (7.3, 1.0)))
    # Both sides of the first switch, z = 2 (1 + c) / |a b| (at most 0.3).
    for n, z in ((0.7, 0.3), (12.5, 4 / (12.5 * 13.5)), (150.5, 4 / (150.5 * 151.5))):
        for f in (0.999, 1.001):
            out += [("eval_legendre", (n, 1 - 2 * z * f)), ("eval_legendre", (n, 1 + 2 * z * f))]
    # Laguerre: small, negative, and beyond the turning point 4 n + 2 a + 2.
    for x in (1e-10, -1e-10, -0.5, -40.0, -700.0, 45.0, 90.0, 300.0, 700.0):
        out += [("eval_laguerre", (11.3, x)), ("eval_genlaguerre", (154.3, 2.5, x))]
    # Large degree, small and negative parameters.
    out += [("eval_legendre", (499.5, -0.95)), ("eval_laguerre", (450.25, 700.0)),
            ("eval_gegenbauer", (30.5, 1e-9, -0.4)), ("eval_gegenbauer", (30.5, -0.45, -0.4)),
            ("eval_jacobi", (30.5, -0.999, -0.75, -0.8)), ("eval_jacobi", (30.5, 45.0, 60.0, -0.8)),
            ("eval_genlaguerre", (30.5, -0.9999, 12.0)), ("eval_genlaguerre", (30.5, 80.0, 12.0))]
    # Both sides of the switch at degree 1024 of the normalization, and a large degree.
    for n in (1023.5, 1024.5, 1025.5, 20000.5, 1000000.5):
        for a in (-0.999999, 2.5, 40.0):
            out.append(("eval_genlaguerre", (n, a, 0.3)))
    for n in (1024.5, 1025.5, 5000.5):
        out += [("eval_sh_jacobi", (n, 2.5, 1.25, 0.999)), ("eval_gegenbauer", (n, 1e-9, 0.999)),
                ("eval_jacobi", (n, 30.0, 0.5, 0.999))]
    # Fixed-seed sample over the classical domain, degrees -5 to 200.
    for name in FUNCTIONS:
        for _ in range(12):
            n = rng.uniform(-5, 200) if rng.random() < 0.6 else rng.uniform(0, 20)
            x = rng.uniform(-1, 1) if rng.random() < 0.75 else 1 + 10 ** rng.uniform(-3, 1)
            par = lambda: rng.uniform(-0.95, 5)
            if name == "eval_jacobi":
                args = (n, par(), par(), x)
            elif name == "eval_sh_jacobi":
                q = par() + 1
                args = (n, par() + q, q, (x + 1) / 2)
            elif name == "eval_gegenbauer":
                args = (n, rng.uniform(-0.45, 5), x)
            elif name == "eval_laguerre":
                args = (n, 10 ** rng.uniform(-1, 2.5))
            elif name == "eval_genlaguerre":
                args = (n, par(), 10 ** rng.uniform(-1, 2.5))
            elif name in ("eval_chebyc", "eval_chebys"):
                args = (n, 2 * x)
            elif name.startswith("eval_sh_"):
                args = (n, (x + 1) / 2)
            else:
                args = (n, x)
            out.append((name, args))
    return out


def generate():
    with Pool(4) as pool:
        rows = pool.map(row, cases(), chunksize=4)
    head = [
        "# Generated by scripts/gen_orthogonal_real_degree.py; do not edit.",
        f"# Python {platform.python_version()}, mpmath {mpmath.__version__}, {datetime.date.today().isoformat()}.",
        "# function,a0,a1,a2,a3,ref_hi,ref_lo,tol_f64,tol_df64",
    ]
    return "\n".join(head + rows) + "\n", len(rows)


def body(text):
    return [line for line in text.splitlines() if not line.startswith("#")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    text, count = generate()
    if check:
        if body(text) != body(DEST.read_text()):
            raise SystemExit(f"{DEST} differs from the generated table")
        print(f"{DEST.name}: {count} rows match")
    else:
        DEST.write_text(text)
        print(f"wrote {count} rows")


if __name__ == "__main__":
    main()
