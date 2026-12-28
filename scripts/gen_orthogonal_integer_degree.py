# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate and check `crates/tsci-specials/tests/data/orthogonal_integer_degree.csv`:
Jacobi, Gegenbauer and generalized Laguerre polynomials of integer degree where
the normalization leaves the range of binary64, next to `alpha = -1`, at a tiny
Gegenbauer `alpha`, and at parameters below -1 (tensor4all/tenferro-sci-rs#350).

    uv run scripts/gen_orthogonal_integer_degree.py          # write the table
    uv run scripts/gen_orthogonal_integer_degree.py --check  # compare with the committed one

The references are the explicit sums, which have no division that depends on the
parameters: DLMF 18.5.8 (Jacobi), 18.5.10 (Gegenbauer), 18.5.12 (Laguerre), in
enough precision for their cancellation, for the exact binary64 arguments. They
are checked against the forward recurrence of DLMF 18.9 in the same precision
where that does not divide by zero.

Tolerance: an error of at most `C eps (|f| + kappa)` with `eps` = 2^-52 for f64
and 2^-104 for Df64, and `C = 64 + n`: the recurrences accumulate the rounding
errors of `n` steps. `kappa = sum size(p) |df/dp|` over the parameters and the
argument `p` is the effect of rounding them. The size of `p` is `|p|`, or less
where the implementation has a distance exactly:

- `x`: its distance from the nearer end of the interval, if smaller;
- a Jacobi or Laguerre parameter: its distance from -1, if smaller; 0 for a
  negative integer;
- a Gegenbauer `alpha <= -1/2`: the distance of `2 alpha` from an integer;
- the shifted Jacobi polynomial: the parameters are `p - q` and `q - 1`, whose
  own rounding is `eps max(|p|, |q|)`.

Columns: function, n, a1, a2, a3 (unused empty), ref_hi, ref_lo, tol_f64,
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

DEST = Path(__file__).resolve().parent.parent / "crates/tsci-specials/tests/data/orthogonal_integer_degree.csv"


def binoms(t, n):
    out = [mpf(1)]
    for j in range(n):
        out.append(out[-1] * (t - j) / (j + 1))
    return out


def powers(x, n):
    out = [mpf(1)]
    for _ in range(n):
        out.append(out[-1] * x)
    return out


def jacobi(n, a, b, x):
    u, w = powers((x - 1) / 2, n), powers((x + 1) / 2, n)
    ca, cb = binoms(n + a, n), binoms(n + b, n)
    return mp.fsum(ca[m] * cb[n - m] * u[n - m] * w[m] for m in range(n + 1))


def gegenbauer(n, a, x):
    # (a)_(n-m) / (m! (n - 2m)!) (-1)^m (2x)^(n-2m)
    total, x2 = mpf(0), powers(2 * x, n)
    t = mp.rf(a, n) / mp.factorial(n)
    for m in range(n // 2 + 1):
        total += t * x2[n - 2 * m]
        if 2 * m + 2 <= n:
            f = a + n - m - 1
            if f == 0:
                t = (-1) ** (m + 1) * mp.rf(a, n - m - 1) / mp.factorial(m + 1) / mp.factorial(n - 2 * m - 2)
            else:
                t = -t * (n - 2 * m) * (n - 2 * m - 1) / ((m + 1) * f)
    return total


def genlaguerre(n, a, x):
    c, total, t = binoms(n + a, n), mpf(0), mpf(1)
    for m in range(n + 1):
        total += c[n - m] * t
        t = -t * x / (m + 1)
    return total


FUNCTIONS = {
    "eval_jacobi_int": jacobi,
    "eval_sh_jacobi_int": lambda n, p, q, x: jacobi(n, p - q, q - 1, 2 * x - 1) / binoms(2 * n + p - 1, n)[n],
    "eval_gegenbauer_int": gegenbauer,
    "eval_genlaguerre_int": genlaguerre,
}


def recurrence(name, n, args):
    if name == "eval_genlaguerre_int":
        a, x = args
        step = lambda j, p, q: ((2 * j + 1 + a - x) * p - (j + a) * q) / (j + 1)
        p1 = 1 + a - x
    elif name == "eval_gegenbauer_int":
        a, x = args
        step = lambda j, p, q: (2 * (j + a) * x * p - (j + 2 * a - 1) * q) / (j + 1)
        p1 = 2 * a * x
    else:
        a, b, x = args if name == "eval_jacobi_int" else (args[0] - args[1], args[1] - 1, 2 * args[2] - 1)
        s = a + b

        def step(j, p, q):
            t = 2 * j + s
            up = (t + 1) * ((t + 2) * t * x + (a - b) * s) * p - 2 * (j + a) * (j + b) * (t + 2) * q
            return up / (2 * (j + 1) * (j + s + 1) * t)

        p1 = (a + 1) + (s + 2) * (x - 1) / 2
    q, p = mpf(1), p1
    if n == 0:
        return q
    for j in range(1, n):
        q, p = p, step(j, p, q)
    return p if name != "eval_sh_jacobi_int" else p / binoms(2 * n + args[0] - 1, n)[n]


def reference(name, n, args):
    """(value, tolerance over eps)."""
    # Sums of a tiny parameter and an integer are exact.
    tiny = max([0] + [-math.frexp(a)[1] for a in args if a != 0])
    with mp.workprec(500 + 8 * n + 2 * tiny):
        f = lambda *a: FUNCTIONS[name](n, *a)
        x = [mpf(a) for a in args]
        v = f(*x)
        try:
            w = recurrence(name, n, x)
            if abs(w - v) > abs(v) * mpf(10) ** -35:
                raise ValueError(f"the two forms disagree for {name} {n} {args}: {v} {w}")
        except ZeroDivisionError:
            pass
        if v == 0:
            return v, mpf(0)  # no relative error: the caller leaves the row out
        h, kappa = mpf(2) ** -200, mpf(0)
        size = [abs(a) for a in x]
        if name != "eval_genlaguerre_int":
            size[-1] = min(size[-1], abs(1 - size[-1]))
        if name in ("eval_jacobi_int", "eval_genlaguerre_int"):
            size[:-1] = [0 if a < 0 and a == mp.floor(a) else min(abs(a), abs(a + 1)) for a in x[:-1]]
        if name == "eval_gegenbauer_int" and 2 * x[0] <= -1:
            size[0] = abs(2 * x[0] - mp.nint(2 * x[0]))
        if name == "eval_sh_jacobi_int":
            size[0] = size[1] = max(size[0], size[1], 1)
        for i in range(len(x)):
            moved = list(x)
            moved[i] += h * size[i]
            kappa += abs(f(*moved) - v) / h
        tol = (64 + n) * (1 + kappa / abs(v))
        if not tol * mpf(2) ** -52 < 0.01:
            raise ValueError(f"the tolerance of {name} {n} {args} accepts a wrong value")
        return v, tol


def row(case):
    name, n, args = case
    v, tol = reference(name, n, args)
    with mp.workprec(500):
        if not mpf(2) ** -1022 < abs(v) < mpf(2) ** 1024:
            return None
        hi = float(v)
        lo = float(v - mpf(hi))
        # The low word of a tiny value has fewer digits: it is a multiple of 2^-1074.
        toldd = f"{float(max(tol * mpf(2) ** -104, mpf(2) ** -1073 / abs(v))):.3e}"
        cells = [repr(float(a)) for a in args] + [""] * (3 - len(args))
        return ",".join([name, str(n), *cells, repr(hi), repr(lo), f"{float(tol * mpf(2) ** -52):.3e}", toldd])


ISSUE = [
    ("eval_gegenbauer_int", 813, (385.5, -0.396)),
    ("eval_sh_jacobi_int", 312, (908.5, 426.0, 0.5167)),
    ("eval_sh_jacobi_int", 377, (1031.0, 175.75, 0.033)),
    ("eval_gegenbauer_int", 28, (2.2107873011110538e-7, 0.18718393251556087)),
    ("eval_jacobi_int", 5, (-0.9999999999999999, 1.0, 0.25)),
    ("eval_jacobi_int", 16, (-7.99, 1.99, -0.74)),
]


def cases():
    out = list(ISSUE)
    rng = random.Random(350)
    pick = rng.choice
    # The normalization overflows, or the normalized value underflows.
    out += [("eval_genlaguerre_int", 1000, (1000.0, 1000.0)), ("eval_jacobi_int", 1000, (1000.0, 0.0, -1.0)),
            ("eval_genlaguerre_int", 900, (700.5, 300.0)), ("eval_gegenbauer_int", 900, (200.25, 0.01)),
            ("eval_gegenbauer_int", 700, (500.0, 1e-6)), ("eval_gegenbauer_int", 701, (300.0, 1.5e-5))]
    for _ in range(24):
        n = rng.randint(200, 900)
        out.append(("eval_jacobi_int", n, (rng.uniform(-0.9, 900), rng.uniform(-0.9, 900), rng.uniform(-1, 1))))
        q = rng.uniform(0.1, 600)
        out.append(("eval_sh_jacobi_int", n // 2, (q + rng.uniform(-0.9, 600), q, rng.random())))
        out.append(("eval_gegenbauer_int", n, (rng.uniform(-0.45, 400), rng.uniform(-1, 1))))
    # Next to -1, on both sides, and at -1.
    for a in (-1.0, -1.0 + 2.0**-53, -1.0 - 2.0**-52, -1.0 + 1e-9, -1.0 - 1e-9, -0.999, -1.001):
        for n in (1, 2, 5, 40):
            out += [("eval_jacobi_int", n, (a, 1.0, 0.25)), ("eval_jacobi_int", n, (0.5, a, 0.25)),
                    ("eval_jacobi_int", n, (a, a, -0.7))]
    # Gegenbauer: tiny alpha, both sides of the former switch alpha / n = 1e-8, and of -1/2.
    for a in (1e-300, 1e-12, -1e-9, 2.7e-7, 2.9e-7, 1e-5, -0.5, -0.5 + 1e-10, -0.5 - 1e-10, -0.75, -3.3, -7.25, -4.0, -25.5):
        for n in (2, 13, 28, 121):
            out.append(("eval_gegenbauer_int", n, (a, pick([0.187, -0.6, 0.97, 1.3, 1e-7]))))
    # Gegenbauer below -1/2: the four forms (from 0, from 1, from infinity, the plain recurrence) on both
    # sides of the degrees -alpha and -2 alpha where they change, for a general, an integer and a
    # half-integer alpha, and next to a half-integer.
    for a in (-0.5, -3.5, -9.8, -9.0, -9.5, -9.5 + 2.0**-40, -25.5, -60.25):
        top = math.floor(-2 * a)
        for n in sorted({max(2, math.floor(-a) - 1), max(2, math.ceil(-a) + 1), top, top + 1, top + 2, top + 61}):
            for x in (pick([1e-9, 0.3, -0.55]), pick([0.97, -1 + 2.0**-40, 1.0]), pick([1 + 1e-9, -1.7, 40.0])):
                out.append(("eval_gegenbauer_int", n, (a, x)))
    # Jacobi: both sides of the condition 2 n + alpha + beta < 0 for the plain recurrence.
    for a, b in ((-40.25, -45.75), (-90.5, 3.25), (2.5, -90.75)):
        edge = math.floor(-(a + b) / 2)
        for n in (edge - 1, edge, edge + 1, math.floor(max(-a, -b)) + 5):
            for x in (0.35, -0.8, 1.6):
                out.append(("eval_jacobi_int", n, (a, b, x)))
    # Parameters below -1: random, integers, next to integers, alpha + beta an integer.
    for _ in range(90):
        n = rng.randint(1, 20) if rng.random() < 0.6 else rng.randint(21, 300)
        a = rng.uniform(-10, -1)
        r = rng.random()
        if r < 0.2:
            a = float(round(a))
        elif r < 0.4:
            a = round(a) + pick([-1, 1]) * 10 ** rng.uniform(-9, -2)
        b = pick([rng.uniform(-10, -1), rng.uniform(-1, 4), float(rng.randint(-10, 3)), -a - rng.randint(1, 12)])
        if rng.random() < 0.5:
            a, b = b, a
        x = pick([rng.uniform(-1, 1), rng.uniform(-1, 1), 1 - 10 ** rng.uniform(-6, 0), 10 ** rng.uniform(-6, 0) - 1,
                  1 + 10 ** rng.uniform(-3, 1), -1 - 10 ** rng.uniform(-3, 1)])
        out.append(("eval_jacobi_int", n, (a, b, x)))
    # Next to x = 0 with parameters next to 0 or of opposite sign to the last bit, where 1 - x rounds x.
    for a, b in ((0.0, 0.0), (1e-300, -5e-324), (-1e-30, 1e-160), (1e-10, 0.0), (-1.0 + 2.0**-53, -1.0 + 2.0**-52)):
        for n in (1, 3, 10, 21):
            for x in pick([(1e-300, -1e-30), (-1e-160, 1e-10), (2.0**-1022, -1e-5)]):
                out.append(("eval_jacobi_int", n, (a, b, x)))
    out += [("eval_sh_jacobi_int", 3, (992.0, 1001.5, 1e-300)), ("eval_sh_jacobi_int", 21, (1.5, -1.5, -1e-300)),
            ("eval_gegenbauer_int", 21, (1e8, 1e-300)), ("eval_gegenbauer_int", 9, (1e15, -5e-324)),
            ("eval_gegenbauer_int", 9, (0.3, 2.0**-301)), ("eval_gegenbauer_int", 9, (0.3, 2.0**-299))]
    # Both sides of abs(x) = 1/4 and 1e-5, where the form of the recurrence changes.
    for x in (0.25, 0.25 - 2.0**-54, -0.25, -0.25 + 2.0**-54, 1e-5, 9.99e-6, -1.1e-5):
        for n in (7, 150):
            out += [("eval_jacobi_int", n, (0.7, -0.4, x)), ("eval_jacobi_int", n, (120.5, 3.0, x)),
                    ("eval_gegenbauer_int", n, (0.7, x)), ("eval_gegenbauer_int", n, (-0.4, x))]
    # Large negative parameters, and the endpoints.
    out += [("eval_jacobi_int", 30, (-1000.0, 2.5, -0.3)), ("eval_jacobi_int", 30, (-250.5, -300.25, 0.4)),
            ("eval_jacobi_int", 12, (-3.5, 0.5, 1.0)), ("eval_jacobi_int", 12, (-3.5, -2.5, -1.0)),
            ("eval_sh_jacobi_int", 9, (-3.3, 1.7, 0.4)), ("eval_sh_jacobi_int", 14, (2.5, -4.75, 0.8))]
    return out


def generate():
    with Pool(4) as pool:
        rows = [r for r in pool.map(row, cases(), chunksize=4) if r]
    head = [
        "# Generated by scripts/gen_orthogonal_integer_degree.py; do not edit.",
        f"# Python {platform.python_version()}, mpmath {mpmath.__version__}, {datetime.date.today().isoformat()}.",
        "# function,n,a1,a2,a3,ref_hi,ref_lo,tol_f64,tol_df64",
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
