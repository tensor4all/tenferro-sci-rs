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

Next to negative integers the Jacobi polynomials are evaluated with a bound of the error, however small
the distance is. The references of `exact_rows` are rational numbers, the arguments
are taken as exact (`kappa = 0`), and an argument with a low word is written `hi:lo` (`Df64` only).

Columns: function, n, a1, a2, a3 (unused empty), ref_hi, ref_lo, tol_f64,
tol_df64 (relative to the reference). An exact zero has the tolerances 0. Every
requested case is a row: one whose value is not a normal number is an error.
"""
import argparse
import datetime
import math
import platform
import random
from fractions import Fraction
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
    # The terms of the sums reach the power n of a huge argument.
    huge = max(0, max(math.frexp(a)[1] for a in args) - 64, max(math.frexp(-a)[1] for a in args) - 64)
    with mp.workprec(500 + 8 * n + 2 * tiny + (2 * n + 6) * huge):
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
            return v, mpf(0)
        # Small enough for the term of second order in a huge parameter.
        h, kappa = mpf(2) ** (-200 - 2 * huge), mpf(0)
        size = [abs(a) for a in x]
        if name != "eval_genlaguerre_int":
            size[-1] = min(size[-1], abs(1 - size[-1]))
        if name in ("eval_jacobi_int", "eval_genlaguerre_int"):
            size[:-1] = [0 if a < 0 and a == mp.floor(a) else min(abs(a), abs(a + 1)) for a in x[:-1]]
        if name == "eval_gegenbauer_int" and 2 * x[0] <= -1:
            size[0] = abs(2 * x[0] - mp.nint(2 * x[0]))
        if name == "eval_sh_jacobi_int":
            size[0] = size[1] = max(size[0], size[1], 1)
        moves = [(i,) for i in range(len(x))]
        if name == "eval_jacobi_int" and x[0] == x[1] and (x[0] < -1 or 0 < abs(x[2]) < 1e-250):
            # Equal parameters move together: the polynomial stays even or odd, as in the code.
            moves = [(0, 1), (2,)]
        for move in moves:
            moved = list(x)
            for i in move:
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
        if v == 0:
            cells = [repr(float(a)) for a in args] + [""] * (3 - len(args))
            return ",".join([name, str(n), *cells, "0.0", "0.0", "0", "0"])
        if not mpf(2) ** -1022 < abs(v) < mpf(2) ** 1024:
            raise ValueError(f"{name} {n} {args} = {mp.nstr(v, 5)} is not a normal number")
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
    # Finite values where a coefficient, a product of two parameters or the normalized polynomial overflows,
    # and the last arguments before that.
    near = -1 + 2.0**-53
    out += [("eval_genlaguerre_int", 1, (near, x)) for x in (1e292, 1e293, 1e300, -1e300)]
    out += [("eval_genlaguerre_int", n, a) for n, a in ((2, (near, 1e153)), (2, (1e150, 1.5e150)), (3, (1e100, -1e97)), (1, (1e300, 1e299)))]
    out += [("eval_jacobi_int", n, a) for n, a in (
        (2, (1e153, 1e153, 0.0)), (2, (1e155, 1e155, 0.0)), (2, (1e160, 1e160, 0.0)), (4, (1e150, 1e150, 1e-151)),
        (2, (1e160, 1e160, 1e-160)), (2, (1e150, -1e150, 0.3)), (2, (-1e150, 2.5, 0.35)), (2, (-1e152, 1e149, -0.6)),
        (2, (near, 1e150, 1e3)), (1, (near, 1.5, 1e293)), (2, (near, 0.5, 1e153)))]
    out += [("eval_sh_jacobi_int", n, a) for n, a in (
        (1, (0.5, 1.75e100, 1e250)), (1, (0.5, 1e8, 3.0)), (3, (2.25, 1e12, 0.4)), (1, (1e250, 1e-160, 1e160)),
        (2, (1.75e300, 1e-160, 1e150)), (3, (-1e300, 1e-300, 1e30)), (10, (1.75e300, -1.0, 1e15)))]
    out += [("eval_gegenbauer_int", n, a) for n, a in (
        (2, (1.75e200, 1.25e-125)), (3, (1.75e160, -7e-109)), (2, (1e300, 1e-160)), (3, (-1e100, 1e-30)), (2, (-1e100, -0.7)),
        (4, (-3e6, 0.3)), (2, (-5e5 - 0.75, 1.0)), (5, (-5e5 + 0.25, 0.6)), (1, (1e-160, -1e250)), (3, (1e-160, 1e150)))]
    # Equal parameters below -1: an odd degree is proportional to x, which 1 - x does not resolve.
    out += [("eval_jacobi_int", n, (a, a, x)) for n, a, x in (
        (3, -1.5, 1e-20), (5, -20.5, -1e-30), (5, -1e50, -1e-30), (21, -20.5, 1e-8), (21, -20.5, 1e-200), (41, -20.5, 1e-20),
        (40, -9.5, 1e-3), (65, -1.0000000001, 1e-20), (101, -7.99, -0.02), (301, -60.25, 0.02), (301, -30.75, -0.7),
        (41, -60.25, 0.99), (21, -1e6, 0.3))]
    # Next to -1 the polynomial is small at x = 1 only.
    out += [("eval_jacobi_int", n, (a, a, x)) for n, a, x in (
        (2, -1 - 2.0**-52, 1 - 2.0**-53), (3, -1 - 2.0**-40, 1 - 2.0**-45), (2, -1 - 2.0**-52, 0.5), (8, -1 - 2.0**-30, -0.999))]
    # The sum of the parameters, or twice a parameter, is above the largest number.
    out += [("eval_jacobi_int", n, a) for n, a in ((1, (1.2e308, 1.2e308, 0.125)), (2, (1.2e308, 1.2e308, 0.0)), (1, (-1.2e308, -1.5e308, 0.75)))]
    out += [("eval_sh_jacobi_int", n, a) for n, a in ((2, (1.2e308, -1.2e308, 0.3)), (3, (-1.7e308, 1.7e308, 0.3)), (2, (1.7e308, -3.3, 0.3)), (1, (1.2e308, 1.2e308, 1.5e308)))]
    # Two different parameters next to -1, an alpha + 1 of 5e-324, and a small x where the recurrence is stable.
    out += [("eval_jacobi_int", n, a) for n, a in (
        (13, (-9.5, -1 - 2.0**-44, -1 + 2.0**-47)), (5, (-1 + 2.0**-50, -1 - 2.0**-49, 5e-18)), (70, (-1 + 2.0**-50, -1 + 2.0**-51, 0.59)),
        (20, (-1 - 2.0**-32, -1 + 2.0**-32, -1 + 2.0**-33)), (20, (-12.7, -12.6, 1e-160)))]
    out += [("eval_jacobi_int", n, (a, a, x)) for n, a, x in ((21, 40.5, 1e-300), (3, 1e160, 1e-300), (21, 1e15, 1e-290))]
    out += [("eval_sh_jacobi_int", 2, (5e-324, 5e-324, 0.3)), ("eval_sh_jacobi_int", 4, (-9 + 2.0**-49, 5e-324, 0.3))]
    out += [("eval_gegenbauer_int", 1, (1.2e308, 0.125)), ("eval_gegenbauer_int", 2, (1.2e308, 0.0))]
    return out


def exact_jacobi(n, a, b, x):
    """`P_n` in rational arithmetic: `(n!)^2 P_n` has integer coefficients."""
    z, w = (x - 1) / 2, (x + 1) / 2
    p = t = Fraction(1)
    for m in range(1, n + 1):
        t *= (n - m + 1) * (a + n - m + 1) * w
        p = p * m * (b + m) * z + t
    return p / math.factorial(n) ** 2


def exact_gegenbauer(n, a, x):
    """`C_n` in rational arithmetic: `(j+1) C_(j+1) = 2 (j+a) x C_j - (j+2a-1) C_(j-1)`."""
    before, c = Fraction(0), Fraction(1)
    for j in range(n):
        before, c = c, (2 * (j + a) * x * c - (j + 2 * a - 1) * before) / (j + 1)
    return c


def exact_row(name, n, args):
    """A row for the exact `args`, pairs `(hi, lo)`."""
    exact = [Fraction(hi) + Fraction(lo) for hi, lo in args]
    if name == "eval_jacobi_int":
        v = exact_jacobi(n, *exact)
    elif name == "eval_gegenbauer_int":
        v = exact_gegenbauer(n, *exact)
    else:
        p, q, x = exact
        v = exact_jacobi(n, p - q, q - 1, 2 * x - 1)
        for i in range(n):
            v = v * (i + 1) / (2 * n + p - 1 - i)
    words = any(lo != 0 for _, lo in args)
    cells = [f"{hi!r}:{lo!r}" if words else repr(hi) for hi, lo in args]
    cells += [""] * (3 - len(cells))
    if v == 0:
        return ",".join([name, str(n), *cells, "0.0", "0.0", "" if words else "0", "0"])
    if not Fraction(2) ** -1022 < abs(v) < Fraction(2) ** 1024:
        raise ValueError(f"{name} {n} {args} is not a normal number")
    hi = float(v)
    lo = float(v - Fraction(hi))
    tol = 64 + n
    toldd = f"{float(max(Fraction(tol, 2**104), Fraction(1, 2**1073) / abs(v))):.3e}"
    return ",".join([name, str(n), *cells, repr(hi), repr(lo), "" if words else f"{tol * 2.0**-52:.3e}", toldd])


def exact_rows():
    """Parameters next to negative integers, by distances from 2^-10 to 2^-1074."""
    d, e, t = 2.0**-301, 2.0**-900, 2.0**-1074
    pairs = [
        # Zero at the integers: the value has the order d^2 or d.
        (2, (-2.0, d), (-2.0, -d), (0.0, 0.0)), (2, (-2.0, 2.0**-300), (-2.0, -(2.0**-300)), (0.0, 0.0)), (2, (-1.0, d), (5.0, 0.0), (0.5, 0.0)),
        (2, (-2.0, d), (-2.0, d), (0.0, 0.0)), (2, (-2.0, e), (-2.0, 0.0), (0.0, 0.0)), (3, (3.0, 0.0), (-3.0, -d), (0.0, 0.0)),
        (4, (-4.0, -(2.0**-297)), (-1.0, 0.0), (3.0, 0.0)), (5, (-5.0, 2.0**-60), (-6.0, -(2.0**-60)), (0.75, 0.0)), (5, (-4.0, 2.0**-57), (-5.0, -d), (0.25, 2.0**-300)),
        (6, (-4.0, -(2.0**-110)), (1.0, 2.0**-305), (0.0, 0.0)), (4, (-2.0, 2.0**-240), (-4.0, -(2.0**-240)), (0.5, 2.0**-172)),
        # The ends, a value below d^3, low words of x, a parameter without a special value, huge arguments.
        (6, (-3.0, d), (-2.0, 0.0), (1.0, 0.0)), (6, (-3.0, d), (-2.0, 0.0), (1.0, 2.0**-200)), (3, (-2.0, 0.0), (-3.0, e), (-1.0, 0.0)),
        (7, (-3.0, d), (0.3, 0.0), (0.7, 0.0)), (11, (-7.0, e), (-60.302, 0.0), (3.0, 0.0)), (10, (-2.27e235, 0.0), (-1.0, -d), (-1.0, 0.0)),
        (3, (-3.0, -(2.0**-95)), (-2.0, 2.0**-95), (-9e29, 0.0)), (28, (-2.0**900, 0.0), (-1.0, 2.0**-63), (-1.0, -(2.0**-1060))),
        # Larger degrees.
        (33, (-7.0, d), (-7.0, -d), (0.0, 0.0)), (63, (-20.0, 2.0**-80), (-20.0, -(2.0**-80)), (0.0, 0.0)), (64, (-33.0, 2.0**-60), (-31.0, d), (0.5, 0.0)),
        (64, (-64.0, e), (2.5, 0.0), (-0.375, 0.0)), (128, (-3.0, d), (-3.0, -d), (0.0, 0.0)), (40, (-3.0, -d), (-3.0, -d), (0.9, 0.0)),
        # The smallest low words, which no power of 2 may round away, in each argument; the value is normal.
        *((32, (-31.0, i * t), (-65.0, j * t), (3.0, l * t)) for i, j, l in ((0, 1, 1), (0, 1, -1), (0, 1, 4), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 3, 2))),
        *((32, (-65.0, j * t), (-31.0, i * t), (-3.0, l * t)) for i, j, l in ((0, 1, 1), (1, 0, 0), (0, 0, -1))),
        (128, (-126.0, t), (-254.0, 0.0), (3.0, 0.0)), (127, (-126.0, 0.0), (-256.0, -t), (3.0, 3 * t)),
        # High degrees: the offset decides the value, or it is identically zero.
        (130, (-1.0, 0.0), (1.0, 2.0**-201), (0.0, 0.0)), (129, (-100.0, 0.0), (-100.0, 0.0), (0.5, 2.0**-201)), (129, (-100.0, d), (-100.0, -d), (0.5, 0.0)),
        (138, (-135.0, 2.0**-900), (-134.0, 2.0**-560), (-3.0, 0.0)), (300, (-150.0, t), (-150.0, -t), (2.0**-201, 0.0)), (1000, (-3.0, d), (2.5, 0.0), (0.3, 0.0)),
        (165, (164.0, 0.0), (-164.0, -(2.0**-454)), (0.0, 0.0)), (257, (-200.0, d), (-3.0, 0.0), (0.0, 0.0)),
        # Without low words, for f64.
        *((n, (a, 0.0), (b, 0.0), (x, 0.0)) for n, a, b, x in (
            (2, -2 + 2.0**-51, -2 - 2.0**-51, 0.0), (2, -1 + 2.0**-52, 5.0, 0.5), (34, -33 + 2.0**-36, -33 - 2.0**-36, 0.0),
            (5, -3 + 2.0**-11, -3 - 2.0**-11, 0.0), (17, -4 + 2.0**-30, 6.0, 0.25), (8, -2 - 2.0**-50, -2.0, -0.5))),
    ]
    rows = [exact_row("eval_jacobi_int", n, a) for n, *a in pairs]
    rows += [exact_row("eval_sh_jacobi_int", n, a) for n, *a in (
        (2, (-3.5, 0.0), (-1.0, -d), (0.0, 0.0)), (2, (5.0, d), (6.0, 0.0), (0.75, 0.0)), (5, (-2.0, 2.0**-60), (3.0, 0.0), (0.25, 0.0)),
        (6, (-3.5, 0.0), (-1.0, 2.0**-310), (1.0, 0.0)), (9, (1.0, 2.0**-200), (4.0, 2.0**-200), (0.5, 0.0)), (12, (0.5, 0.0), (-3.0, e), (0.0, 0.0)))]
    # Arguments near the ends of the range, without low words.
    rows += [exact_row(name, n, [(a, 0.0) for a in args]) for name, n, *args in extreme_cases()]
    return rows


def extreme_cases():
    """Values in the normal range, of terms outside it, and of one parameter much larger than the degree."""
    jacobi, shifted, gegenbauer = "eval_jacobi_int", "eval_sh_jacobi_int", "eval_gegenbauer_int"
    out = [(shifted, n, p, q, x) for n, p, q, x in (
        (2, 1e308, -1.5e308, 1.0), (100, 1e308, -1.5e308, 1.0), (2, 1.5e308, 0.0, -1.0), (3, -1e300, -2.0, 0.9),
        (60, 2175.3625802883744, -0.5090524780495365, 0.19068114854424167), (33, -278.4240381816842, -1.4736982802382004, -1.5441144397732471),
        (13, 3337871597900.072, -6246.794687672925, -1.408643368343887e-09), (100, -18896.510080095624, -114.97908831586241, 2.9401169226243086e-08),
        (1, 1e300, 0.0, 0.9), (1, -1.5e308, 0.0, -0.25), (100, 1.5e308, -0.5, 0.9), (10, 1e300, -3.0, -0.25), (100, 1e16, -0.5, -0.25))]
    out += [(jacobi, n, a, b, x) for n, a, b, x in (
        (1, -1.0, -1.5e308, 1e-5), (1, 1.5e308, -1.0, -1 + 2.0**-53), (1, 1e300, -1.0, 1e-300), (140, -57.4, -57.9, -0.11),
        (6, -1.6932819748345566e16, 1.6932819748345566e16, 2.4556056150571146e-269), (13, 9544152224530530.0, -9544152224530530.0, -4e-284),
        (60, -1.0281333677849696, 1058.5212882339574, 3.306360189843479e-05), (60, 46576.80915021787, -7.62001427373875, -0.9747397282740591),
        (60, -6.592096703498243, 520.1261531898534, -2.1949276446741345e-17), (33, -9.511551959203421, 209.78001918789974, 1.116732011065667e-06), (100, -4530.527458720699, -110.71157260906722, -1.0019766824370713),
        (250, -2001.1448809927979, -904.3650247932278, -0.43288616698067794), (60, -12.043836279451625, -3.0, -0.0010332793341014809),
        (1, -1.3777058465932637, -1.3777058465932637, -2.1359734870401084e-14), (1, -1.5, 0.75, 1e-9), (3, -4.5, -4.5, 1e-12),
        (20, -1e16, 1e16, 621545023108390.2), (13, 6.653213614976394e20, -6.653213614976394e20, -1.0378963562821496e20))]
    large = 2.0**520 * (1 + 2.0**-30)
    out += [(gegenbauer, n, a, x) for n, a, x in (
        (2, -1.0, 2.0**538), (2, -1.0, large), (4, -2.0, 2.0**520), (100, -50.0, -(2.0**520)), (10, -3.0, 2.0**514), (5, -2.0, 2.0**500),
        (2, 5e-324, 1e308), (2, -1e-310, 1e308), (3, -1e300, -1e-300), (3, 1.5e308, 5e-324), (33, 275851622821.5426, 4.915152315868956e-06))]
    return out


def generate():
    with Pool(4) as pool:
        rows = pool.map(row, cases(), chunksize=4) + exact_rows()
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
