# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""References of struve (H_v) and modstruve (L_v) for real order, at double-double inputs.

uv run scripts/gen_struve_reference.py [--check | --self-test]

The oracle up to x = 50,000 is the power series of DLMF 11.2.1-2, summed in integer fixed point
from the exact rational inputs, with a running bound of the rounding error; the number of bits
grows until the bound is below 2^-170 of the sum. Its Gamma factors are mpmath's. Above that it
is 11.2.5-6, the algebraic expansion 11.6.1-2 plus mpmath's Y_v and I_(-v). Every value is
computed at two precisions, which must agree to 2^-150 relative.

`--self-test` compares the two oracles with each other at 400 <= x <= 1500, and the series with
numerical quadrature of the integral representations 11.5.1 and 11.5.4.
"""

import argparse
import math
import platform
import random
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import mpmath as mp

from reference_data import header, parse_csv, write_csv

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data/struve.csv"
COLUMNS = ("v_hi", "v_lo", "x_hi", "x_lo", "h_hi", "h_lo", "l_hi", "l_lo")
SERIES_MAX = 50_000


def rational(q):
    return mp.mpf(q.numerator) / q.denominator


def series(sign, v, x):
    """H_v(x) (sign = -1) or L_v(x) (sign = 1) for exact rationals v and x > 0."""
    g = v + Fraction(3, 2)
    # Where v + 3/2 is a non-positive integer, the terms before `first` vanish.
    first = int(1 - g) if g <= 0 and g.denominator == 1 else 0
    # term[k + 1] / term[k] = sign (x/2)^2 / ((k + g) (k + 3/2)) = num / ((a + k c) (2k + 3))
    square = sign * x * x / 2
    num, c = square.numerator * g.denominator, square.denominator * g.denominator
    a = square.denominator * g.numerator
    prec = mp.mp.prec
    bits = prec + 64 + int(1.5 * x) * (sign < 0)
    while True:
        k, term, total, error, total_error = first, 1 << bits, 1 << bits, 0, 0
        while True:
            den = (a + k * c) * (2 * k + 3)
            term = term * num // den
            error = error * abs(num) // abs(den) + 2
            total += term
            total_error += error
            k += 1
            if a + k * c > 0 and (a + k * c) * (2 * k + 3) > 2 * abs(num) and abs(term) <= error:
                break
        total_error += 2 * abs(term) + 4 * error
        if abs(total) >> (prec - 32) > total_error:
            break
        bits *= 2
    # The denominator of g: a g next to a pole must not round to it.
    with mp.workprec(prec + 64 + g.denominator.bit_length()):
        power = (rational(x) / 2) ** (2 * first + rational(v) + 1)
        gammas = mp.rgamma(rational(g) + first) * mp.rgamma(first + mp.mpf(3) / 2)
        return sign**first * mp.ldexp(mp.mpf(total), -bits) * power * gammas


def expansion(sign, v, x):
    """DLMF 11.2.5-6 with 11.6.1-2."""
    prec = mp.mp.prec
    with mp.workprec(prec + 64 + int(mp.log(abs(rational(v)) + rational(x), 2))):
        v, x = rational(v), rational(x)
        term = total = mp.mpf(1)
        k = 0
        while abs(term) > mp.ldexp(1, -prec - 20):
            term *= -sign * (k + mp.mpf(0.5)) * (v - mp.mpf(0.5) - k) * 4 / x**2
            total += term
            k += 1
            if k > x / 4:
                raise SystemExit(f"the expansion does not converge at {v}, {x}")
        a = (x / 2) ** (v - 1) * mp.rgamma(v + mp.mpf(0.5)) / mp.sqrt(mp.pi) * total
        return a + mp.bessely(v, x) if sign < 0 else mp.besseli(-v, x) - a


def reference(sign, v, x):
    if x < 0:
        value = reference(sign, v, -x)
        return value if v % 2 == 1 else -value
    return (series if x <= SERIES_MAX else expansion)(sign, v, x)


def dd(v):
    with mp.workprec(700):
        if abs(v) >= mp.ldexp(1, 1024) * (1 - mp.ldexp(1, -54)):
            return (math.copysign(math.inf, v), 0.0)
        if abs(v) < mp.ldexp(1, -960):
            # To the spacing of the subnormal numbers first: float() rounds to 53 bits before it.
            v = mp.ldexp(mp.nint(mp.ldexp(v, 1074)), -1074)
        hi = float(v)
        return (hi, float(v - mp.mpf(hi))) if hi else (hi, 0.0)


def row(point):
    v, x = (Fraction(point[i]) + Fraction(point[i + 1]) for i in (0, 2))
    out = list(point)
    for sign in (-1, 1):
        values = []
        for prec in (230, 330):
            with mp.workprec(prec):
                values.append(reference(sign, v, x))
        with mp.workprec(330):
            if abs(values[0] - values[1]) > mp.ldexp(abs(values[1]), -150):
                raise SystemExit(f"unstable reference {sign} {point}: {values}")
            out += dd(values[1])
    return out


def points():
    rng = random.Random(20270101)
    pts = {}

    def add(v, x, vl=0.0, xl=0.0):
        # Normalized pairs only.
        if v + vl == v and x + xl == x and x != 0.0:
            pts[(float(v), float(vl), float(x), float(xl))] = None

    def low(t):
        return t * rng.uniform(-1, 1) * 2.0**-54

    def near(t):
        return (math.nextafter(t, -math.inf), t, math.nextafter(t, math.inf))

    # Half-integer orders, their neighbours in both words, and orders with simple closed forms.
    for v in (-0.5, -1.5, -2.5, -7.5, -40.5):
        for x in (0.01, 3.0, 30.0, 90.0):
            add(v, x)
            add(math.nextafter(v, 0), x)
            add(v, x, vl=1e-25)
            add(v, x, vl=-1e-200)
    for v in (-3.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 13.0):
        for x in (1e-300, 1e-20, 1e-3, 1.0, 12.5, 41.0, 300.0):
            add(v, x)
        if v == math.floor(v):
            add(v, -7.25)
            add(v, -150.0, xl=1e-15)
    # Switches: x = 70, v = -3/2, v = x, the use of I_v alone (x/2 (x/(v + sqrt(v^2 + x^2))) = 100).
    for v in (-60.25, -3.2, -1.25, 0.3, 5.75, 50.5, 69.0):
        for x in near(70.0):
            add(v, x)
    for v in (-1.25, 0.0, 20.0, 300.0, 1000.0):
        x = 2 * math.sqrt(100.0 * (100.0 + v)) if v > 0 else 200.0
        for t in (*near(x), 0.99 * x, 1.01 * x):
            add(v, t)
    for x in (71.0, 90.0, 130.0, 250.0, 700.0, 1400.0):
        for v in near(x):
            add(v, x)
        add(x, x, vl=math.ulp(x) * 2.0**-50)
        add(x, x, vl=-math.ulp(x) * 2.0**-50)
        for ratio in (-1.45, -1.3, -1.0, -0.5, 0.5, 0.9, 1.1, 1.25, 1.35, 1.4):
            add(ratio * x + 0.1, x)
    # Large arguments.
    for v, x in ((0.0, 3001.0), (0.25, 1e5), (-4.3, 1e6), (3.7, 1e10), (2.0, 1e22), (0.0, 1e300), (5000.3, 5001.0),
                 (20000.7, 30000.0), (-20000.7, 30000.0), (13000.0, 10000.0),
                 (-30000.25, 20000.0), (-29000.7, 24000.0)):
        add(v, x)
    # The smallest arguments: subnormal, and next to the smallest normal number.
    for x in (5e-324, 1.5e-323, 1e-310, *near(2.0**-1022), 1e-305):
        for v in (-1.9, -1.25, -1.0, -0.75, 0.0):
            add(v, x)
    # Random: moderate, small x, negative orders, zeros in between.
    for count, v0, v1, e0, e1 in ((90, -3, 25, -2, 5), (50, -30, 0, -1, 5), (50, -160, 300, 4, 8), (20, -12, 30, -40, -3)):
        for _ in range(count):
            v, x = rng.uniform(v0, v1), math.ldexp(1.0 + rng.random(), rng.randint(e0, e1))
            add(v, x)
            add(v, x, low(v), low(x))
    return list(pts)


def self_test():
    with mp.workprec(230):
        for v, x in ((0, 400), (7.3, 1500), (-20.6, 800), (350.2, 700)):
            v, x = Fraction(v), Fraction(x)
            for sign in (-1, 1):
                a, b = series(sign, v, x), expansion(sign, v, x)
                assert abs(a - b) <= mp.ldexp(abs(a), -150), (sign, v, x, a, b)
    with mp.workprec(200):
        for v, x in ((0, 3), (2.5, 7.5), (0.25, 20)):
            f = 2 * (mp.mpf(x) / 2) ** v * mp.rgamma(v + mp.mpf(0.5)) / mp.sqrt(mp.pi)
            for sign, kernel in ((-1, mp.sin), (1, mp.sinh)):
                want = f * mp.quad(lambda t: kernel(x * mp.cos(t)) * mp.sin(t) ** (2 * mp.mpf(v)), mp.linspace(0, mp.pi / 2, 9))
                got = series(sign, Fraction(v), Fraction(x))
                assert abs(got - want) <= 1e-12 * abs(want), (sign, v, x, got, want)
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the committed file")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(row, points(), chunksize=4))
    if args.check:
        committed = [[float(r[c]) for c in COLUMNS] for r in parse_csv(DATA.read_text())[1]]
        if committed != [[float(c) for c in r] for r in rows]:
            raise SystemExit("struve.csv differs from the generated rows")
        print(f"{len(rows)} rows agree")
        return
    head = header("scripts/gen_struve_reference.py", mpmath=mp.__version__, python=platform.python_version())
    write_csv(DATA, COLUMNS, rows, preamble=head)
    print(f"{len(rows)} rows written")


if __name__ == "__main__":
    main()
