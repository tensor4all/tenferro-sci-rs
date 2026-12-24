# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "scipy==1.16.3", "pyarrow==22.0.0", "python-flint==0.9.0"]
# ///
"""References for the real-argument `yv` and `yve` of `tsci-specials` (#13).

Run from the repository root:

    uv run scripts/gen_yv_reference.py --import /path/to/xsref   # once
    uv run scripts/gen_yv_reference.py --check                   # CI

The xsref tables are scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d,
`scipy_special_tests/cyl_bessel_y` and `cyl_bessel_ye`, `d_d-d`, all rows
(BSD-3-Clause-xsref).

Oracle
------
For a positive order `a` and `x > 0`, `J_a` and `Y_a` are Arb balls
(python-flint) refined until they are certified to more than 220 bits.
A negative order is the reflection DLMF 10.4.7,
`Y_(-a) = sin(pi a) J_a + cos(pi a) Y_a`, and is checked against Arb
evaluated directly at the negative order. Every row with `abs(v) <= 40` and
`1e-8 <= x <= 100` is also checked against `mpmath.bessely` at two working
precisions, to 150 bits of the envelope. Where `a > x` and Debye's exponent
`a acosh(a/x) - sqrt(a^2 - x^2)` exceeds 1000, `Y_a` overflows and `J_a`
underflows in every type. Orders above 1e6 with `x >= 1.2 a` use Debye's
expansion DLMF 10.19.6 (six terms, relative error below 1e-36), and orders
above 1e9 with `x` next to `a` the transition expansion DLMF 10.19.8;
`--check` compares both with Arb at moderate parameters. Orders above 1e30 use
Debye's expansion from `x = 1.001 a`.

Special values (the contract, not an oracle): NaN for a NaN input, `x < 0`,
`x = +inf`, and an infinite `v` at `x > 0`; at `x = +-0` the limit from the
right for `yv` (`(-1)^n 0` for `v = -n - 1/2`), and NaN for `yve`, as SciPy.

Tolerances (fixed before the first Rust run; do not adjust to results)
----------------------------------------------------------------------
`a = abs(v)`. The envelope `M` is the size of the terms of the value: with
`Mod(a, x) = sqrt(J_a^2 + Y_a^2)` for `x >= a`, `Y* = Mod` there and
`abs(Y_a)` for `x < a`, `J* = Mod` there and `abs(J_a)` for `x < a`:
`M = Y*` for `v >= 0` and integer `v`, and
`M = abs(cos pi a) Y* + abs(sin pi a) J*` for other negative `v`.

`f64` (against this oracle): `abs(error) <= 64 2^-52 K M + 4 2^-1074`, with
`K = 1 + a + x + abs(ln M)`: a binary64 evaluation of the phase loses `eps x`
and `eps a` of the modulus. Where `64 2^-52 K >= 1/2` (no digit of the phase is
promised) the result must be finite with `abs(result) <= 4 M`. An infinity of
the reference's sign passes only where `abs(reference) + 64 2^-52 K M`
overflows. NaN never passes for a finite reference.

(Tightened after the first results, when the range of AMOS stopped being used:
the earlier rule also allowed infinities above 1e300, a floor of 1e-300 for
`v < 0`, NaN or infinity where no digit is promised, and NaN from `yve` above
`a` or `x` of 1e9.)

`Df64` (against this oracle): `abs(error) <= 128 2^-106 K M + 8 2^-1074`,
`K = 1 + min(a, 16384) + abs(ln M)` (the convention of `jv`). For
`abs(reference) > 1e307` the infinity of its sign also passes.

SciPy parity (`f64`): `abs(result - scipy) <= 16 2^-52 K M + 4 2^-1074` with
the `f64` `K`; NaN must match NaN and an infinity the same infinity. The inputs
where SciPy fails the `f64` assertion above and this crate passes it are listed
in `tests/data/yv/scipy_differences.csv` (decided after the first results).

xsref rows (`f64`): xsf's criterion `extended_relative_error(result, desired)
<= 4 max(2^-52, tol)` with the `gcc-linux-x86_64` column; rows with xsref's
`fallback` flag or an infinite tolerance must also meet the `f64` bound above.

Consistency (Rust tests): the Wronskian
`J_(v+1) Y_v - J_v Y_(v+1) = 2/(pi x)` within
`256 eps (1 + abs(v) + x) (abs(J_(v+1) Y_v) + abs(J_v Y_(v+1)))`; `yv(n, x)`
against `yn(n, x)` and against `Re complex::yv` within `64 eps K M`
(`eps = 2^-52`; `M = abs(yn)` for `x < n`, else `max(abs(yn), sqrt(2/(pi x)))`).
"""

import argparse
import csv
import datetime
import io
import math
import multiprocessing
import platform
import random
import subprocess
import sys
from pathlib import Path

import flint
import mpmath as mp
import scipy
from scipy.special import yv as sc_yv, yve as sc_yve

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates/tsci-specials/tests/data/yv"
XSREF = "c5fde949accb98bcad515b19af1cd64bed8cb19d"
PREC = 700
mp.mp.prec = PREC
INF, NAN = math.inf, math.nan


def pair(x):
    return x if isinstance(x, tuple) else (float(x), 0.0)


def exact(x):
    with mp.workprec(2200):
        return mp.mpf(pair(x)[0]) + mp.mpf(pair(x)[1])


def dd(v):
    h = float(v)
    if not h or not math.isfinite(h):
        return h, 0.0
    lo = float(v - mp.mpf(h))
    s = h + lo
    return s, (h - s) + lo


# ---------------------------------------------------------------------------
# Oracle.
# ---------------------------------------------------------------------------


def to_arb(z):
    sign, mantissa, exponent, _ = z._mpf_
    a = flint.arb(int(mantissa)) * flint.arb(2) ** int(exponent)
    return -a if sign else a


def arb_eval(kind, v, x):
    """Certified J_v(x) or Y_v(x) for finite mpf v and x > 0."""
    for bits in (640, 2048, 8192, 32768, 131072, 524288, 2097152, 4194304):
        with flint.ctx.workprec(bits):
            f = to_arb(x).bessel_j if kind == "j" else to_arb(x).bessel_y
            value = f(to_arb(v))
            if value.is_finite() and value.rel_accuracy_bits() > 220:
                mid = value.mid().str(220, radius=False)
                return mp.mpf(mid)
            if value.is_finite() and value == 0:
                return mp.mpf(0)
    raise RuntimeError(("Arb failed to certify", kind, v, x))


def debye_u(count):
    """U_0..U_count of DLMF 10.41.9 as coefficient lists in p."""
    polys = [[mp.mpf(1)]]
    for _ in range(count):
        u = polys[-1]
        out = [mp.mpf(0)] * (len(u) + 3)
        for i, c in enumerate(u):
            # p^2 (1 - p^2) u'(p) / 2
            if i:
                out[i + 1] += c * i / 2
                out[i + 3] -= c * i / 2
            # (1/8) int_0^p (1 - 5 t^2) u(t) dt
            out[i + 1] += c / (8 * (i + 1))
            out[i + 3] -= 5 * c / (8 * (i + 3))
        polys.append(out)
    return polys


def debye_oscillatory(a, x):
    """(J_a, Y_a) for x >= 1.2 a and a >= 1e6 (DLMF 10.19.6)."""
    w = mp.sqrt((x - a) * (x + a))
    phase = w - a * mp.atan(w / a) - mp.pi / 4
    cot = a / w
    p = q = mp.mpf(0)
    for k, u in enumerate(debye_u(6)):
        value = mp.polyval(u[::-1], mp.mpc(0, cot)) / a**k
        if k % 2 == 0:
            p += mp.re(value)
        else:
            q += -mp.re(value * mp.mpc(0, 1))
    amp = mp.sqrt(2 / (mp.pi * w))
    return (
        amp * (mp.cos(phase) * p + mp.sin(phase) * q),
        amp * (mp.sin(phase) * p - mp.cos(phase) * q),
    )


def airy_transition(a, x):
    """(J_a, Y_a) next to the turning point (DLMF 10.19.8 with P_0..P_4 and
    Q_0..Q_3 of 10.19.10-11): relative error of order a^(-10/3)."""
    c = mp.root(a, 3)
    z = (x - a) / c
    q = mp.mpf
    p_terms = (
        q(1),
        -z / 5,
        -9 * z**5 / 100 + 3 * z**2 / 35,
        957 * z**6 / 7000 - 173 * z**3 / 3150 - q(1) / 225,
        27 * z**10 / 20000 - 23573 * z**7 / 147000 + 5903 * z**4 / 138600
        + 947 * z / 346500,
    )
    q_terms = (
        3 * z**2 / 10,
        -17 * z**3 / 70 + q(1) / 70,
        -9 * z**7 / 1000 + 611 * z**4 / 3150 - 37 * z / 3150,
        549 * z**8 / 28000 - 110767 * z**5 / 693000 + 79 * z**2 / 12375,
    )
    ps = sum(t / c ** (2 * k) for k, t in enumerate(p_terms))
    qs = sum(t / c ** (2 * k) for k, t in enumerate(q_terms))
    w = -mp.root(2, 3) * z
    j = mp.root(2, 3) / c * mp.airyai(w) * ps
    j += mp.root(4, 3) / a * mp.airyai(w, 1) * qs
    y = mp.root(2, 3) / c * mp.airybi(w) * ps
    y += mp.root(4, 3) / a * mp.airybi(w, 1) * qs
    return j, -y


def overflows(a, x):
    if a <= x:
        return False
    alpha = mp.acosh(a / x)
    return a * alpha - mp.sqrt((a - x) * (a + x)) > 1000


def positive(a, x, need_j):
    """(J_a, Y_a) of a positive order; J_a is None if not needed."""
    reach = 10 if a > mp.mpf("1e30") else 1
    if a >= 10**9 and abs(x - a) <= reach * mp.root(a, 3):
        with mp.workprec(2200):
            return airy_transition(a, x)
    # For huge orders Debye's expansion holds much closer to the turning point.
    if a >= 10**6 and (x >= mp.mpf("1.2") * a or (a >= mp.mpf("1e30") and x > 1.001 * a)):
        with mp.workprec(2200):
            return debye_oscillatory(a, x)
    y = arb_eval("y", a, x)
    j = arb_eval("j", a, x) if need_j else None
    return j, y


def oracle(v, x):
    """(value, envelope) of Y_v(x) for exact mpf inputs; contract values."""
    if mp.isnan(v) or mp.isnan(x) or x < 0 or mp.isinf(x):
        return mp.nan, mp.nan
    if x == 0:
        if v >= 0 or mp.isinf(v):
            return -mp.inf, mp.inf
        c = mp.cospi(-v)
        if c == 0:
            return (mp.mpf(0) if mp.sinpi(-v) > 0 else "-0"), mp.mpf(0)
        return (-mp.inf if c > 0 else mp.inf), mp.inf
    if mp.isinf(v):
        return mp.nan, mp.nan
    a = abs(v)
    negative = v < 0
    integer = v == mp.floor(v)
    c = mp.cospi(a) if negative else mp.mpf(1)
    s = mp.sinpi(a) if negative and not integer else mp.mpf(0)
    if overflows(a, x):
        if c == 0:
            return (mp.mpf(0) if s > 0 else "-0"), mp.mpf(0)
        return (-mp.inf if c > 0 else mp.inf), mp.inf
    j, y = positive(a, x, True)
    if x >= a:
        mod_y = mod_j = mp.sqrt(j * j + y * y)
    else:
        mod_y, mod_j = abs(y), abs(j)
    if not negative or integer:
        return c * y, mod_y
    value = s * j + (c * y if c != 0 else 0)
    envelope = abs(c) * mod_y + abs(s) * mod_j
    # An independent formula at negative order: Arb evaluated there directly.
    if a < 10**5 and x < 10**7:
        direct = arb_eval("y", v, x)
        assert abs(direct - value) <= envelope * mp.mpf(2) ** -150, ("direct", v, x)
    return value, envelope


def cross_check(v, x, value, envelope):
    """mpmath at two precisions, for moderate parameters."""
    if not (mp.isfinite(v) and mp.isfinite(x) and x > 0 and abs(v) <= 40 and mp.mpf('1e-8') <= x <= 100):
        return
    if isinstance(value, str) or not mp.isfinite(value):
        return
    results = []
    for bits in (PREC + 100, PREC + 400):
        with mp.workprec(bits):
            results.append(mp.bessely(v, x, maxterms=10**6, maxprec=10**5))
    for other in results:
        assert abs(other - value) <= envelope * mp.mpf(2) ** -150, ("mpmath", v, x)


def evaluate(arg):
    """(reference_hi, reference_lo, envelope) of one (v, x) argument."""
    mp.mp.prec = PREC
    v, x = map(exact, arg)
    value, envelope = oracle(v, x)
    cross_check(v, x, value, envelope)
    if isinstance(value, str):
        return -0.0, 0.0, 0.0
    h, lo = dd(value)
    return h, lo, float(envelope)


# ---------------------------------------------------------------------------
# Arguments.
# ---------------------------------------------------------------------------

ORDERS = (
    0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.25, 2.5, 5.0, 10.25, 30.5,
    64.5, 100.0, 100.25, 171.5, 500.5, 1000.25,
)  # fmt: skip
ARGS = (
    5e-324, 1e-310, 2.2e-305, 1e-300, 1e-100, 1e-8, 0.1, 0.5, 1.0, 2.0,
    8.0, 40.0, 64.0, 100.0, 1000.0, 1e5,
)  # fmt: skip


def near(x):
    return (math.nextafter(x, -INF), x, math.nextafter(x, INF))


def yv_zero(v, guess):
    """The first zero of Y_v at or above `guess - 0.3`: bracket, then solve."""
    with mp.workprec(400):
        f = lambda t: arb_eval("y", v, t)
        lo = mp.mpf(guess) - mp.mpf("0.3")
        value = f(lo)
        while True:
            hi = lo + mp.mpf("0.05")
            other = f(hi)
            if mp.sign(value) != mp.sign(other):
                break
            lo, value = hi, other
        return mp.findroot(f, (lo, hi), solver="anderson", tol=mp.mpf("1e-90"), verify=False)


def growth(v, x):
    """The exponent of `Y_v(x)` below the turning point (`bessel_y_range.rs`)."""
    a = abs(v)
    if a <= x:
        return 0.0
    r = math.sqrt((a - x) * (a + x))
    return a * (math.log(a + r) - math.log(x)) - r


def range_switches(add):
    """Both sides of every switch of the `f64` range, `src/bessel_y_range.rs`."""
    tiny = 1000 * sys.float_info.min
    for v in (0.0, 0.3, -0.3, 0.5, -0.5, 0.9, -0.9, 10.25):
        for x in near(tiny):
            add(v, x, "range-tiny")
    for v in (0.0, 0.3, -2.5, 40.0, 1000.5, -1000.5, 20000.25):
        for x in near(32767.0):
            add(v, x, "range-x")
    for v in (32766.5, *near(32767.0), 32767.5, 32768.0):
        for sign in (1.0, -1.0):
            for x in (31000.0, 32767.0, 32768.0, 1e5, 1e8):
                add(sign * v, x, "range-order")
    for v in (1.5, 2.5, -2.5, 10.25, -10.25, 30.0, 100.5, -171.5, 400.0, -400.5,
              -700.5, 1000.5, -1000.5, 5000.5, -5000.5, 20000.25, 32000.0,
              -32000.5):  # fmt: skip
        limit = 650 if v < 0 else 690
        lo, hi = tiny, abs(v)
        for _ in range(1200):
            mid = lo + (hi - lo) / 2
            if growth(v, mid) > limit:
                lo = mid
            else:
                hi = mid
        # Rounded so that the last digits of the host's `log` do not move them.
        at = float("%.8e" % hi)
        for x in (at * (1 - 1e-6), at * (1 + 1e-6)):
            add(v, x, "range-exponent")


LARGEST = (1e300, 9e307, 1.2e308, 1.27e308, 1.28e308, 1.5e308, sys.float_info.max)


def largest_arguments(add):
    """Sizes up to `f64::MAX`, where `v^2 + x^2`, `x + x` and `v ln x` overflow."""
    for x in LARGEST:
        for v in (0.0, 0.5, -0.5, 1.0, -1.0, 2.5, -2.5, 10.25, -10.25, 1000.5, -1000.5):
            add(v, x, "largest-x")
    for v in LARGEST:
        for x in (0.5, 1e4, 1e154, *LARGEST):
            add(v, x, "largest")
            add(-v, x, "largest")


def cases():
    """The committed argument list: (v, x) with floats or (hi, lo) pairs."""
    out = []

    def add(v, x, tag):
        out.append((v, x, tag))

    for v in ORDERS:
        for sign in (1.0, -1.0):
            if sign < 0 and v == 0.0:
                continue
            for x in ARGS:
                add(sign * v, x, "grid")
    # Orders next to integers and half-integers, where the reflection cancels.
    for n in (0, 1, 2, 7, 30):
        for base in (float(n), n + 0.5):
            for d in (-1e-12, -(2.0**-40), 2.0**-40, 1e-12):
                v = base + d
                for x in (1e-8, 0.5, 3.0, 30.0):
                    add(-v, x, "near-reflection")
                    add(v, x, "near-reflection")
            for d in (-1e-20, 1e-20):
                if base:
                    for x in (1e-8, 3.0, 30.0):
                        add((-base, d), x, "dd-near-reflection")
    # Both sides of every switch of the Df64 engine (x = 1, 2, 64) and of the
    # AMOS range.
    for v in (0.0, 0.3, -0.3, 2.5, -2.5, 10.25, -10.25):
        for s in (1.0, 2.0, 64.0):
            for x in near(s):
                add(v, x, "switch-x")
            for lo in (-1e-30, 1e-30):
                add(v, (s, lo), "switch-x-dd")
    range_switches(add)
    largest_arguments(add)
    for x in (1e9, 1.07e9, 1.08e9, 3e9, 1e10, 1e15, 1e300):
        for v in (0.0, 0.3, -0.3, 2.0, -2.5, 10.25, 100.5):
            add(v, x, "large-x")
    for v, x in (
        (150000.5, 1.1e9),
        (150000.5, 1.2e9),
        (-150000.5, 1.1e9),
        (2.0**31 + 0.5, 1.3 * 2.0**31),
        (2.0**31 + 0.5, 2.0**31 + 0.5),
        (2.0**31 + 0.5, 1e4),
        (2.0**31, 1e4),
        (-(2.0**31) - 0.5, 1e4),
    ):
        add(v, x, "huge-order")
    # Large orders: the Debye and Airy switch at 16384 and beyond.
    for v in (1000.25, 16383.5, 16384.0, 16384.5, 1e5 + 0.25):
        for offset in (-30.0, -1.0, 0.0, 1.0, 30.0):
            add(v, v + offset * v ** (1 / 3), "turning")
        add(-v, v + v ** (1 / 3), "turning")
    for v in (16383.5, 16384.5):
        for f in (0.05, 0.5, 0.99, 1.01, 2.0):
            add(v, f * 16384.0, "switch-v")
            add(-v, f * 16384.0, "switch-v")
    for v, x in ((1e6 + 0.5, 1e6 + 0.5), (-(1e6 + 0.5), 1e6 + 100.5)):
        add(v, x, "large-order")
    add(1e6 + 0.5, 3e6, "large-order")
    add(1e6 + 0.5, 5e5, "large-order")
    add((1e6, 1e-12), (2e6, 1e-11), "large-order-dd")
    # Overflow limits.
    for v, x in (
        (1.0, 3.6e-309),
        (1.0, 3.5e-309),
        (1.0, 1e-307),
        (1.0, 6.4e-301),
        (2.0, 6.0e-154),
        (2.0, 8.7e-155),
        (10.25, 4.3e-30),
        (10.25, 1.2e-29),
        (-10.25, 4.3e-30),
        (100.0, 0.5),
        (171.5, 1.0),
        (150.0, 1.0),
        (-150.5, 1.0),
        (0.5, 1e-320),
        (-0.5, 1e-310),
        (-1.5, 1e-205),
        (-0.75, 5e-324),
        (0.999, 5e-324),
    ):
        for w in near(x):
            add(v, w, "overflow")
    # Next to zeros of Y.
    for v, guesses in (
        (0.0, (0.89, 3.96, 7.09, 40.8)),
        (1.0, (2.2, 5.43, 66.7)),
        (2.25, (3.7,)),
        (10.5, (13.0, 70.0)),
        (100.0, (105.0, 112.0)),
        (-0.3, (0.42, 3.5)),
        (-2.5, (5.76,)),
        (-10.25, (11.0,)),
    ):
        for g in guesses:
            h, lo = dd(yv_zero(mp.mpf(v), g))
            add(v, h, "zero")
            add(v, (h, lo), "zero-dd")
    # Low words in both arguments.
    rng = random.Random(1304)
    for _ in range(60):
        v = rng.uniform(-60, 60)
        x = 10 ** rng.uniform(-3, 3)
        add(
            (v, math.ldexp(v, -60) * rng.random()),
            (x, -math.ldexp(x, -60) * rng.random()),
            "random-dd",
        )
    for _ in range(60):
        add(rng.uniform(-200, 200), 10 ** rng.uniform(-3, 4), "random")
    # xsf tests/xsf_tests/test_bessel.cpp and SciPy 1.16.3
    # scipy/special/tests/test_basic.py (real arguments).
    add(10.25, 1e-100, "xsf-regression")
    add(-200.5, 1.0, "xsf-regression")
    add(86.0, 2e15, "xsf-regression")
    for v, x in ((1, 0.2), (3, 2), (-3, 2), (-1, 1), (-2, 1), (-0.5, 1), (500, 1)):
        add(float(v), float(x), "scipy-test_basic")
    # SciPy's cephes-against-AMOS grid of the same file.
    for v in (-120, -100.3, -20, -10, -1, -0.5, 0, 1, 12.49, 120, 301):
        for x in (1, 10, 200.5, 401, 600.5, 700.6, 1300, 10003):
            add(float(v), float(x), "scipy-test_basic")
    for k in range(-60, 60, 7):
        add(0.5 + k, 3.5, "scipy-test_basic")
    # Special values.
    for v in (0.0, -0.0, 0.3, -0.3, 0.5, -0.5, 1.0, -1.0, -1.5, 2.0, -2.0,
              -2.5, -0.7, INF, -INF, NAN):  # fmt: skip
        for x in (0.0, -0.0, -1.0, INF, -INF, NAN, 1.0):
            add(v, x, "special")
    return out


# ---------------------------------------------------------------------------
# Files.
# ---------------------------------------------------------------------------


def pool_map(args):
    with multiprocessing.get_context("fork").Pool(4) as pool:
        return pool.map(evaluate, args, chunksize=1)


def header(extra):
    return (
        f"# generated {datetime.date.today()}; scripts/gen_yv_reference.py\n"
        f"# mpmath {mp.__version__}, scipy {scipy.__version__}, "
        f"python {platform.python_version()}, python-flint {flint.__version__}\n"
        + extra
    )


def scipy_pair(v, x):
    return float(sc_yv(v, x)), float(sc_yve(v, x))


def cases_file():
    args = cases()
    refs = pool_map([(v, x) for v, x, _ in args])
    rows = [header("# v_hi,v_lo,x_hi,x_lo,ref_hi,ref_lo,envelope,scipy_yv,scipy_yve,tag\n")]
    for (v, x, tag), (h, lo, m) in zip(args, refs):
        words = [*pair(v), *pair(x)]
        low = words[1] != 0 or words[3] != 0
        parity = ("", "") if low else map(repr, scipy_pair(words[0], words[2]))
        rows.append(",".join([*map(repr, words + [h, lo, m]), *parity, tag]) + "\n")
    return "".join(rows)


def import_table(root, name):
    import pyarrow.parquet as pq

    head = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True)
    assert head.strip() == XSREF
    p = Path(root) / "src/xsref/tables/scipy_special_tests" / name
    parts = [("In", ""), ("Out", ""), ("Err", "_gcc-linux-x86_64")]
    arrays = [pq.read_table(p / f"{n}_d_d-d{s}.parquet").to_pylist() for n, s in parts]
    assert len({len(a) for a in arrays}) == 1
    return [
        (a["in0"], a["in1"], o["out0"], int(o["fallback"]), e["err0"])
        for a, o, e in zip(*arrays)
    ]


def xsref_file(name, source):
    assert len(source) == {"cyl_bessel_y": 7780, "cyl_bessel_ye": 20}[name]
    refs = pool_map([(r[0], r[1]) for r in source])
    function = sc_yv if name == "cyl_bessel_y" else sc_yve
    rows = [
        header(
            f"# xsref {XSREF} {name} d_d-d; BSD-3-Clause-xsref\n"
            "# v,x,desired,fallback,tol_gcc,ref_hi,ref_lo,envelope,scipy\n"
        )
    ]
    for (v, x, desired, fallback, tol), (h, lo, m) in zip(source, refs):
        values = [v, x, desired, fallback, tol, h, lo, m, float(function(v, x))]
        rows.append(",".join(map(repr, values)) + "\n")
    return "".join(rows)


def rows_of(text):
    return [l.split(",") for l in text.splitlines() if not l.startswith("#")]


def committed_source(name):
    return [
        (float(f[0]), float(f[1]), float(f[2]), int(f[3]), float(f[4]))
        for f in rows_of((DATA / f"xsref_{name}.csv").read_text())
    ]


def same_scipy(a, b, f):
    """SciPy's value, to rounding, on another host."""
    if a == b:
        return True
    if not a or not b:
        return False
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    v, x, m = f
    k = 1 + abs(v) + x + (abs(math.log(m)) if 0 < m < INF else 0)
    return abs(a - b) <= 16 * 2.0**-52 * k * m + 4 * 5e-324


def check(path, text, columns, layout):
    old, new = rows_of(path.read_text()), rows_of(text)
    assert len(old) == len(new), (path, len(old), len(new))
    xi, mi = layout
    for i, (u, v) in enumerate(zip(old, new)):
        for c, (p, q) in enumerate(zip(u, v)):
            if c in columns:
                f = (float(u[0]), float(u[xi]), float(u[mi]))
                assert same_scipy(p, q, f), (path, i, c, p, q)
            else:
                assert p == q, (path, i, c, p, q)


def oracle_selftest():
    mp.mp.prec = PREC
    # Debye's expansion and the leading Airy term against Arb.
    for a, x in ((mp.mpf(1000000), mp.mpf(1300000)), (mp.mpf("1000000.5"), mp.mpf(3000000))):
        j, y = debye_oscillatory(a, x)
        aj, ay = arb_eval("j", a, x), arb_eval("y", a, x)
        assert abs(j - aj) + abs(y - ay) < (abs(aj) + abs(ay)) * mp.mpf("1e-34")
    a = mp.mpf("100000.5")
    for x in (a - 40, a + 3, a + 40):
        j, y = airy_transition(a, x)
        aj, ay = arb_eval("j", a, x), arb_eval("y", a, x)
        assert abs(j - aj) + abs(y - ay) < (abs(aj) + abs(ay)) * mp.mpf("1e-15")
    # A half-integer closed form.
    value, _ = oracle(mp.mpf("-0.5"), mp.mpf(1))
    assert abs(value - mp.sqrt(2 / mp.pi) * mp.sin(1)) < mp.mpf(2) ** -600


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--import", dest="root")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--part", choices=("all", "xsref", "cases"), default="all")
    options = parser.parse_args()
    oracle_selftest()
    DATA.mkdir(parents=True, exist_ok=True)
    names = ("cyl_bessel_y", "cyl_bessel_ye")
    for name in names if options.part != "cases" else ():
        source = import_table(options.root, name) if options.root else committed_source(name)
        text = xsref_file(name, source)
        path = DATA / f"xsref_{name}.csv"
        if options.check:
            # Columns 8 (SciPy) may differ by rounding; all others exactly.
            check(path, text, {8}, (1, 7))
        else:
            path.write_text(text)
        print(name, len(source), "rows", flush=True)
    if options.part != "xsref":
        text = cases_file()
        path = DATA / "cases.csv"
        if options.check:
            check(path, text, {7, 8}, (2, 6))
        else:
            path.write_text(text)
        state = "checked" if options.check else "written"
        print("cases", len(rows_of(text)), "rows", state)
