# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "gmpy2==2.2.2", "numpy==2.3.5", "scipy==1.16.3", "python-flint==0.9.0"]
# ///
"""Bessel-derivative references for #99: jvp, yvp, ivp, kvp, h1vp, h2vp.

uv run scripts/gen_bessel_derivative_reference.py [--check] [--part first|real] [--jobs N]

The rows are independent and are computed by `N` processes (default: up to 4);
the files do not depend on `N`.

Ground truth is mpmath. Each row evaluates the finite sum of DLMF 10.6.7 /
10.29.5 at two precisions, 50 and 90 digits plus 0.9 (|Re z| + |Im z|) digits
for the cancellation inside Y, K and the Hankel functions (agreement to 2^-120
of the sum of the absolute terms). The identity itself is confirmed, without
using it, by numerical differentiation of the mpmath function (agreement to
1e-20 of the same scale) on every row with a non-integer order, and on the
integer-order rows with |z| <= 2 (mpmath's integer-order Y and K are too slow
to differentiate everywhere).

Every row carries its tolerance, derived from the accuracy contract of the
function each term comes from and fixed before the Rust results are seen:

    bound = sum_i w_i (128 eps C_i E_i + 4 * 2^-1074) + (n + 3) eps sum_i w_i |L_i|

with w_i = C(n, i) / 2^n and L_i = L_{v - n + 2i}(z). The first part is the
propagated error of the terms, the second the rounding of the weighted sum.

* jvp with real x: C_i and E_i are those of the documented contract of
  `tsci_specials::jv`: C_i = 1 + min(|v_i|, 16384) + |ln|L_i||; E_i = |L_i|,
  replaced for a negative non-integer order by the sum of the absolute
  reflection terms (DLMF 10.4.7), and in the oscillatory region |x| >= |v_i|
  raised to at least (1 + |v_i|)^(-1/3) next to the turning point and
  1/sqrt(|x|) beyond it. eps is 2^-52 (column `bound`), or 2^-106 for Df64
  (column `bound_dd`).
* complex argument (AMOS, f64): C_i = 1 + |v_i| + |z| + |ln|L_i||, and E_i as
  above with the envelope exp(|Im z|)/sqrt(|z|) for J and Y (exp(|Re z|)/sqrt(|z|)
  for I) where |z| >= |v_i|; E_i = |L_i| for K and the Hankel functions, plus
  the reflection terms of negative non-integer orders for J, Y and I.

On the branch cut, an imaginary part of -0 takes the side the underlying
function takes in SciPy (checked here: the upper side, as for +0).

SciPy 1.16.3 supplies parity only: `scipy_ok` records whether SciPy itself is
within `bound` of mpmath.

Real-argument `yvp`, `ivp`, `kvp` (`bessel_derivatives_real.csv`)
-----------------------------------------------------------------
Orders and arguments are two words each (the low words are for `Df64`). The
terms `L_i`, of the exact orders `v - n + 2i`, come from the oracles of the
references of `yv` (`gen_yv_reference.py`: Arb, certified) and of `iv`, `kv`
(`bessel_ik_oracle.py`: Arb at two precisions, Debye's expansions for large
orders). The sum is confirmed by numerical differentiation of the mpmath
function on the rows with a non-integer order, `abs(v) <= 30`,
`0.1 <= x <= 30`, `n <= 3`. The bounds are the documented bounds of the terms,
weighted:

    bound = sum_i w_i (b_i + floor) + (n + 3) eps sum_i w_i |L_i|

* `ivp`, `kvp`: `b_i = 256 eps (|L_i| + |x dL_i/dx| + |v_i dL_i/dv|)`,
  `floor = 4 * 2^-1074`, `eps` = `2^-52` (`bound`) or `2^-104` (`bound_dd`).
* `yvp`: `b_i = C eps K_i M_i` with the envelope `M_i` of `gen_yv_reference.py`;
  `C = 64`, `eps = 2^-52`, `K_i = 1 + |v_i| + x + |ln M_i|`,
  `floor = 4 * 2^-1074` (`bound`); `C = 128`, `eps = 2^-106`,
  `K_i = 1 + min(|v_i|, 16384) + |ln M_i|`, `floor = 8 * 2^-1074` (`bound_dd`).

A reference beyond the range of binary64 is an infinity. `complex_bound` is the
bound of the complex function on the real axis (the formula for complex
arguments above), `nan` where the two are not compared.
"""

import argparse
import datetime
import functools
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys

import gmpy2
import mpmath as mp
import flint
import numpy as np
import scipy
from scipy import special as sc

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
OUT = DATA / "bessel_derivatives.csv"
EPS = mp.mpf(2) ** -52
EPS_DD = mp.mpf(2) ** -106
TINY = mp.mpf(2) ** -1074
MP = {"jvp": mp.besselj, "yvp": mp.bessely, "ivp": mp.besseli, "kvp": mp.besselk,
      "h1vp": mp.hankel1, "h2vp": mp.hankel2}
SCIPY = {"jvp": sc.jvp, "yvp": sc.yvp, "ivp": sc.ivp, "kvp": sc.kvp,
         "h1vp": sc.h1vp, "h2vp": sc.h2vp}

# Real argument (jvp only).
REAL_V = [0.0, 1.0, 2.0, 5.0, -1.0, -3.0, 0.5, 2.5, -0.5, -2.5, 1e-17, 10.25, 100.0, 100.5]
REAL_X = [1e-8, 0.1, 1.0, 2.404825557695773, 3.8317059702075125, 5.0, 10.0, 30.0, 100.0, 1e4]
REAL_N = [0, 1, 2, 3, 6]
# Negative x is defined for integer orders only.
REAL_NEGATIVE = [(v, x) for v in [0.0, 1.0, -3.0, 5.0] for x in [-1.5, -30.0]]
# Turning point x ~ v, where the sum cancels most, and higher n.
REAL_EXTRA = [(v, x, n) for v in [30.0, 100.0, 1000.0] for x in [v, v * 1.01] for n in [1, 2, 6, 10]]
REAL_EXTRA += [(v, x, n) for v in [0.0, 0.5, -2.5] for x in [0.1, 10.0] for n in [10, 20]]
# Next to the first zeros of J0' (= zeros of J1) and of J1'.
REAL_EXTRA += [(0.0, 3.831705970207512, 1), (0.0, 7.015586669815619, 1), (1.0, 1.8411837813406593, 1)]

COMPLEX_V = [0.0, 1.0, -3.0, 2.5, -1.3, 30.25]
COMPLEX_N = [0, 1, 2, 3, 6]
COMPLEX_Z = [(1e-3, 1e-3), (1.0, 1.0), (-3.0, 2.0), (-2.0, -5.0), (4.0, -4.0), (30.0, 10.0),
             (0.1, 25.0), (-5.0, 0.0), (-5.0, -0.0), (2.0, 0.0), (2.404825557695773, 0.0),
             (100.0, 1.0)]
COMPLEX_EXTRA = [(200.5, (100.0, 1.0), 2), (30.25, (30.0, 0.0), 6), (0.0, (0.0, 2.404825557695773), 1),
                 (2.0, (-30.0, -0.5), 10)]


def orders(v, n):
    """The orders of the terms, exactly."""
    return [mp.mpf(v) - n + 2 * i for i in range(n + 1)]


def weights(name, n):
    """Signed weights of the terms (DLMF 10.6.7, and 10.29.5 for I and K)."""
    phase = 1 if name in ("ivp", "kvp") else -1
    overall = (-1) ** n if name == "kvp" else 1
    return [overall * phase ** i * mp.binomial(n, i) / mp.mpf(2) ** n for i in range(n + 1)]


@functools.lru_cache(maxsize=None)
def cylinder(name, order, z, dps):
    """The mpmath function of each term; the Hankel functions are J +- i Y."""
    with mp.workdps(dps):
        if name in ("h1vp", "h2vp"):
            i = mp.mpc(0, 1 if name == "h1vp" else -1)
            return cylinder("jvp", order, z, dps) + i * cylinder("yvp", order, z, dps)
        return MP[name](order, z)


def evaluate(name, v, z, n, dps):
    with mp.workdps(dps):
        terms = [cylinder(name, o, z, dps) for o in orders(v, n)]
        ws = weights(name, n)
        return mp.fsum(w * t for w, t in zip(ws, terms)), terms, ws


@functools.lru_cache(maxsize=None)
def envelope(name, o, z, term, real):
    """E_i of the module docstring (without the order-independent |ln|)."""
    e = abs(term)
    if name in ("jvp", "yvp", "ivp") and o < 0 and o != mp.floor(o):
        a = -o
        s, c = abs(mp.sinpi(a)), abs(mp.cospi(a))
        if name == "jvp":
            e = max(e, c * abs(cylinder("jvp", a, z, 30)) + s * abs(cylinder("yvp", a, z, 30)))
        elif name == "yvp":
            e = max(e, s * abs(cylinder("jvp", a, z, 30)) + c * abs(cylinder("yvp", a, z, 30)))
        else:
            e = max(e, abs(cylinder("ivp", a, z, 30)) + 2 / mp.pi * s * abs(cylinder("kvp", a, z, 30)))
    x, a = abs(z), abs(o)
    if x >= a:
        if real:
            turning = x - a <= mp.cbrt(a) + 1
            e = max(e, mp.cbrt(1 + a) ** -1 if turning else 1 / mp.sqrt(x))
        elif name in ("jvp", "yvp"):
            e = max(e, mp.exp(abs(mp.im(z))) / mp.sqrt(x))
        elif name == "ivp":
            e = max(e, mp.exp(abs(mp.re(z))) / mp.sqrt(x))
    return e


def bound(name, v, z, n, terms, ws, eps, real):
    with mp.workdps(30):
        total = mp.mpf(0)
        for o, t, w in zip(orders(v, n), terms, ws):
            ln = abs(mp.log(abs(t))) if t else 0
            if real:
                c = 1 + min(abs(o), 16384) + ln
            else:
                c = 1 + abs(o) + abs(z) + ln
            total += abs(w) * (128 * eps * c * envelope(name, o, z, t, real) + 4 * TINY)
            total += (n + 3) * eps * abs(w * t)
        return total


def reference(name, v, z, n):
    extra = int(0.9 * float(abs(mp.re(z)) + abs(mp.im(z))))
    if name == "jvp" and mp.im(z) == 0:
        extra = 0
    lo, _, _ = evaluate(name, v, z, n, 50 + extra)
    hi, terms, ws = evaluate(name, v, z, n, 90 + extra)
    with mp.workdps(90 + extra):
        scale = mp.fsum(abs(w * t) for w, t in zip(ws, terms))
        assert abs(lo - hi) <= scale * mp.mpf(2) ** -120, (name, v, z, n, lo, hi)
        if n and (v != math.floor(v) or abs(z) <= 2):
            f = MP[name]
            d = mp.diff(lambda t: f(mp.mpf(v), t), z, n)
            assert abs(d - hi) <= scale * mp.mpf(10) ** -20, (name, v, z, n, d, hi)
    return hi, terms, ws


def real_cases():
    cases = [(v, x, n) for v in REAL_V for x in REAL_X for n in REAL_N]
    cases += [(v, x, n) for v, x in REAL_NEGATIVE for n in REAL_N]
    return cases + REAL_EXTRA


def complex_cases():
    cases = [(v, z, n) for v in COMPLEX_V for z in COMPLEX_Z for n in COMPLEX_N]
    return cases + [(v, z, n) for v, z, n in COMPLEX_EXTRA]


def lower_side(z):
    return z[1] == 0.0 and math.copysign(1.0, z[1]) < 0 and z[0] < 0


def check_cut_convention():
    """SciPy (AMOS) takes the upper side for -0, which is also what mpmath does."""
    for f in (sc.jv, sc.yv, sc.iv, sc.kv, sc.hankel1, sc.hankel2):
        a, b = f(0.35, complex(-2.0, 0.0)), f(0.35, complex(-2.0, -0.0))
        assert a == b, (f, a, b)
    for f in MP.values():
        with mp.workdps(60):
            on = f(mp.mpf("0.35"), mp.mpc(-2, 0))
            above = f(mp.mpf("0.35"), mp.mpc(-2, mp.mpf("1e-40")))
            assert abs(on - above) <= abs(on) * mp.mpf("1e-30"), (f, on, above)


def f(x):
    return repr(float(x))


def dd(x):
    hi = float(x)
    with mp.workdps(90):
        lo = float(x - mp.mpf(hi)) if math.isfinite(hi) else 0.0
    return f(hi), f(lo)


def pool_map(function, tasks, jobs):
    """`[function(t) for t in tasks]`, in `jobs` processes."""
    if jobs <= 1:
        return [function(t) for t in tasks]
    with multiprocessing.get_context("fork").Pool(jobs) as pool:
        return pool.map(function, tasks, chunksize=4)


def first_row(task):
    name, v, zz, n = task
    if name == "real":
        x = zz
        with mp.workdps(90):
            z = mp.mpf(x)
        ref, terms, ws = reference("jvp", v, z, n)
        b = bound("jvp", v, z, n, terms, ws, EPS, True)
        bdd = bound("jvp", v, z, n, terms, ws, EPS_DD, True)
        s = float(sc.jvp(v, x, n))
        ok = math.isfinite(s) and abs(mp.mpf(s) - ref) <= b
        hi, lo = dd(ref)
        return ["real", f(v), f(x), "0.0", str(n), hi, lo, f(b), f(bdd), f(s), "0.0", str(int(ok))]
    with mp.workdps(90):
        z = mp.mpc(zz[0], zz[1])
    ref, terms, ws = reference(name, v, z, n)
    b = bound(name, v, z, n, terms, ws, EPS, False)
    s = complex(SCIPY[name](v, complex(*zz), n))
    ok = np.isfinite(s) and abs(mp.mpc(s.real, s.imag) - ref) <= b
    return [name, f(v), f(zz[0]), f(zz[1]), str(n), f(ref.real), f(ref.imag),
            f(b), "0.0", f(s.real), f(s.imag), str(int(ok))]


def rows(jobs):
    check_cut_convention()
    tasks = [("real", v, x, n) for v, x, n in real_cases()]
    tasks += [(name, v, zz, n) for name in MP for v, zz, n in complex_cases()]
    return pool_map(first_row, tasks, jobs)


# ---------------------------------------------------------------------------
# Real-argument yvp, ivp, kvp (a file of their own).
# ---------------------------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bessel_ik_oracle  # noqa: E402
import gen_yv_reference  # noqa: E402

# Its import sets the working precision; the rows above keep mpmath's default.
mp.mp.prec = 53
# The two oracles call a value an infinity far beyond binary64. A term of a
# derivative sum can be far larger than the type and cancel, so move that out.
gen_yv_reference.overflows = lambda a, x: a > x and (
    a * mp.acosh(a / x) - mp.sqrt((a - x) * (a + x)) > 1000000
)
bessel_ik_oracle.OUT_OF_RANGE = 1000000

OUT_REAL = DATA / "bessel_derivatives_real.csv"
EPS_IK_DD = mp.mpf(2) ** -104
# Bits for the sum of the terms; the orders and arguments are exact in it.
PREC = 2300
SCIPY_REAL = {"yvp": sc.yvp, "ivp": sc.ivp, "kvp": sc.kvp}


def up(x, steps=1):
    for _ in range(abs(steps)):
        x = math.nextafter(x, math.inf if steps > 0 else -math.inf)
    return x


@functools.lru_cache(maxsize=None)
def y_term(v, x):
    with mp.workprec(gen_yv_reference.PREC):
        value, m = gen_yv_reference.oracle(v, x)
    assert not isinstance(value, str)
    return value, m


@functools.lru_cache(maxsize=None)
def ik_term(kind, v, x):
    value = bessel_ik_oracle.value(v, x, kind)
    return value, bessel_ik_oracle.conditioning(v, x, kind, value)


def real_reference(name, v, x, n):
    """(value, bound, bound_dd, magnitude of the terms) at exact mpf v, x."""
    with mp.workprec(PREC):
        os_ = [v - n + 2 * i for i in range(n + 1)]
    with mp.workprec(PREC):
        ws = weights(name, n)  # exact also for large n
    values, parts, parts_dd = [], [], []
    for o in os_:
        if name == "yvp":
            value, m = y_term(o, x)
            with mp.workprec(100):
                ln = abs(mp.log(m)) if m and mp.isfinite(m) else 0
                a = abs(o)
                parts.append(64 * EPS * (1 + a + x + ln) * m + 4 * TINY)
                parts_dd.append(128 * EPS_DD * (1 + min(a, 16384) + ln) * m + 8 * TINY)
        else:
            value, scale = ik_term(name[0] + "v", o, x)
            with mp.workprec(100):
                parts.append(256 * EPS * scale + 4 * TINY)
                parts_dd.append(256 * EPS_IK_DD * scale + 4 * TINY)
        values.append(value)
    with mp.workprec(PREC):
        total = mp.fsum(w * t for w, t in zip(ws, values))
    if mp.isnan(total):
        raise RuntimeError(("terms overflow the oracle", name, v, x, n))
    with mp.workprec(100):
        size = mp.fsum(abs(w * t) for w, t in zip(ws, values))
        b = mp.fsum(abs(w) * p for w, p in zip(ws, parts)) + (n + 3) * EPS * size
        bdd_eps = EPS_DD if name == "yvp" else EPS_IK_DD
        bdd = mp.fsum(abs(w) * p for w, p in zip(ws, parts_dd)) + (n + 3) * bdd_eps * size
    return total, b, bdd, size


def confirm(name, v, x, n, total, size):
    """The finite sum against numerical differentiation of the mpmath function."""
    if not (n and n <= 3 and v != mp.floor(v) and abs(v) <= 30 and 0.1 <= x <= 30):
        return False
    with mp.workdps(60):
        if name == "kvp":
            d = mp.diff(lambda t: mp.besselk(abs(v), t), x, n)
        else:
            f = MP[name]
            d = mp.diff(lambda t: f(v, t), x, n)
        d = mp.re(d)
        assert abs(d - total) <= size * mp.mpf(10) ** -20, (name, v, x, n, d, total)
    return True


def words(f):
    if mp.isinf(f) or abs(f) >= mp.mpf(2) ** 1024 - mp.mpf(2) ** 970:
        return (math.inf if f > 0 else -math.inf), 0.0
    hi = float(f)
    if hi == 0.0:
        return (-0.0 if f < 0 else 0.0), 0.0
    with mp.workprec(PREC):
        lo = float(f - mp.mpf(hi))
    total = hi + lo  # normalize: float() need not round to nearest
    return total, (hi - total) + lo


def overflow_x(name, v, n, target):
    """The x at which the leading small-x term of abs(d^n) is `target` (v > 0)."""
    log = math.lgamma(v + n) + v * math.log(2.0) - math.log(math.pi)
    if name == "kvp":
        log = math.lgamma(v + n) + (v - 1) * math.log(2.0)
    return float("%.6e" % math.exp((log - target * math.log(10.0)) / (v + n)))


def real_derivative_cases():
    """(function, v_hi, v_lo, x_hi, x_lo, n)."""
    orders = [0.0, 1.0, 5.0, -1.0, -3.0, 0.5, 2.5, -0.5, -2.5, 1e-17, -1e-17,
              up(1.0), up(-2.0), 10.25, -10.25, 100.5]
    arguments = [1e-300, 1e-8, 0.1, 1.0, 10.0, 100.0]
    grid = [(v, x, n) for v in orders for x in arguments for n in [0, 1, 2, 3, 6, 10]]
    # Large x, large and negative large orders, the turning point.
    grid += [(v, x, n) for v in [0.0, 2.5, -10.25] for x in [700.0, 1e4] for n in [1, 3, 10]]
    grid += [(v, x, n) for v in [1000.5, -100.5] for x in [10.0, 1000.0] for n in [1, 2, 6]]
    grid += [(v, x, n) for v in [30.0, 100.0, 1000.0] for x in [v, v * 1.01] for n in [1, 2, 6, 10]]
    # High derivative orders.
    grid += [(0.0, 1.0, 20), (0.5, 10.0, 20), (-2.5, 0.1, 20), (0.0, 30.0, 50), (10.25, 100.0, 50),
             (0.0, 100.0, 200), (0.0, 500.0, 1023)]
    out = [(name, v, x, n) for name in SCIPY_REAL for v, x, n in grid]

    # Where the terms cancel: next to zeros of Y_0' = -Y_1, of Y_1' and of I_-1.5.
    for x in [2.197141326031017, 5.429681040794135]:
        out += [("yvp", 0.0, x, 1), ("yvp", 0.0, up(x, 3), 1)]
    out += [("yvp", 1.0, 3.683022856585178, 1), ("yvp", 0.0, 2.197141326031017, 2)]
    out += [("ivp", -1.5, x, n) for x in [1.1996786402577337, 1.5, 2.0] for n in [1, 2, 3]]
    # Next to a half-integer: the order of a shifted term rounds (yvp).
    for v in [up(0.5), up(-0.5, -1), 0.5 + 2.0**-20, up(2.5)]:
        out += [("yvp", v, x, n) for x in [1e-12, 1e-8, 1e-3, 0.5] for n in [1, 3, 6]]
    # Next to an integer: the order of a shifted term rounds (ivp, yvp, kvp).
    for v in [1e-17, -1e-17, 3e-18, up(1.0), up(-1.0), up(2.0, -1)]:
        out += [(name, v, x, n) for name in SCIPY_REAL for x in [1e-12, 3e-8, 1e-3] for n in [1, 3]]
    out += [("ivp", 1e-300, 1e-310, 1), ("ivp", 1e-17, 1e-310, 1)]
    # A term leaves binary64 and the derivative does not (5e307), or both do.
    for name in SCIPY_REAL:
        for v in [0.5, 5.0, 10.25, 200.5]:
            for n in [1, 3, 10]:
                for target in [305.0, 307.7, 310.0]:
                    out += [(name, v, overflow_x(name, v, n, target), n)]
        # Negative orders of the same sizes.
        for v in [-5.0, -10.25, -200.5]:
            for n in [1, 3]:
                out += [(name, v, overflow_x(name, -v, n, 307.7), n)]
    # Terms of opposite infinite signs.
    out += [(name, v, 1e-200, n) for name in SCIPY_REAL for v in [0.0, 1.0, -1.0, 0.3] for n in [2, 3, 6]]
    out += [(name, 0.0, 3e-309, n) for name in SCIPY_REAL for n in [1, 2]]
    # ivp at large x: around the overflow of I.
    for v in [0.0, 2.5, -2.5, 30.0]:
        out += [("ivp", v, x, n) for x in [713.0, 713.9, 714.1, 714.7, 716.0] for n in [1, 3, 10]]
    out += [("ivp", 0.0, 1e300, 1), ("ivp", -0.5, 800.0, 2)]
    # kvp next to the underflow of K.
    out += [("kvp", v, x, n) for v in [0.0, 30.0] for x in [700.0, 740.0, 760.0] for n in [1, 2, 10]]
    # Negative x (ivp of integer order).
    out += [("ivp", v, x, n) for v in [0.0, 1.0, -3.0, 5.0] for x in [-1.5, -30.0] for n in [0, 1, 2, 3, 6]]
    out += [("ivp", v, x, n) for v in [0.0, 1.0] for x in [-714.1, -716.0] for n in [1, 3]]
    cases = [(name, v, 0.0, x, 0.0, n) for name, v, x, n in dict.fromkeys(out)]
    # Non-zero low words (Df64).
    for name in SCIPY_REAL:
        for n in [1, 3]:
            cases += [
                (name, 0.5, 2.0**-60, 1e-8, 0.0, n),
                (name, -0.5, -2.0**-70, 1e-8, 0.0, n),
                (name, 1.0, 1e-20, 1e-8, 0.0, n),
                (name, -1.0, 1e-24, 3e-8, 1e-24, n),
                (name, 2.5, 2.0**-58, 3.0, 2.0**-55, n),
                (name, 1e-40, 0.0, 1e-8, 0.0, n),
                (name, 10.25, 2.0**-55, 30.0, 2.0**-50, n),
            ]
    return cases


def near_cases():
    """Orders next to integers (`ivp`, `kvp`) and half-integers (`yvp`), where
    a shifted order formed with two roundings loses a term."""
    # Sampled points at which such a sum was wrong.
    out = [
        ("ivp", -1.0000000000000004, 7.14999405350693e-05, 3),
        ("ivp", -0.9999999999999989, 7.304663948335187e-06, 2),
        ("ivp", -5.000000000000008, 0.015322253019691109, 5),
        ("ivp", -4.000000000000745, 1.8096715604726195, 12),
        ("yvp", -3.4999999999999862, 0.00034448484462069824, 2),
        ("yvp", -1.4999999999998925, 7.720478895470247e-05, 7),
    ]

    def orders(offset):
        for m in range(-6, 4):
            base = m + offset
            # One unit of `base` (of 1 at zero).
            unit = math.ulp(base or 1.0)
            for d in [unit, 4 * unit, 1e-14, 1e-10]:
                yield base + d
                yield base - d

    combos = [(x, n) for x in [1e-5, 1e-3, 0.1, 1.0] for n in [2, 3, 5, 7]]
    # Three of the 16 combinations of (x, n) for each order (one for `kvp`).
    for name, offset in [("ivp", 0.0), ("yvp", 0.5)]:
        for j, v in enumerate(orders(offset)):
            out += [(name, v, *combos[(3 * j + t * 5) % 16]) for t in range(3)]
    out += [("kvp", v, *combos[(5 * j) % 16]) for j, v in enumerate(orders(0.0)) if j % 4 == 0]
    return [(name, v, 0.0, x, 0.0, n) for name, v, x, n in out]


def real_row(task):
    case, on_axis = task
    name, v_hi, v_lo, x_hi, x_lo, n = case
    with mp.workprec(PREC):
        v = mp.mpf(v_hi) + mp.mpf(v_lo)
        x = mp.mpf(x_hi) + mp.mpf(x_lo)
    total, b, bdd, size = real_reference(name, v, x, n)
    confirmed = confirm(name, v, x, n, total, size)
    hi, lo = words(total)
    if math.isfinite(hi):
        assert math.isfinite(float(b)), (case, b)
    s, ok, cb = "", "0", "nan"
    # No parity next to the subnormals, where one unit is near the bound and the
    # hosts' libm differ.
    if v_lo == 0.0 and x_lo == 0.0 and not 0 < abs(total) < mp.mpf(2) ** -1022:
        with np.errstate(all="ignore"):
            value = float(SCIPY_REAL[name](v_hi, x_hi, n))
        if math.isfinite(hi):
            with mp.workprec(PREC):
                ok = str(int(math.isfinite(value) and abs(mp.mpf(value) - total) <= b))
        else:
            ok = str(int(value == hi))
        s = f(value)
        if on_axis and 0.1 <= x_hi <= 100 and abs(v_hi) <= 30 and n <= 6:
            with mp.workprec(PREC):
                terms = [y_term(o, x)[0] if name == "yvp" else ik_term(name[0] + "v", o, x)[0]
                         for o in [v - n + 2 * i for i in range(n + 1)]]
            with mp.workprec(PREC):
                ws = weights(name, n)
            cb = f(bound(name, v_hi, mp.mpc(x_hi, 0), n, terms, ws, EPS, False))
    return [name, f(v_hi), f(v_lo), f(x_hi), f(x_lo), str(n), f(hi), f(lo), f(b), f(bdd), cb, s, ok], confirmed


def real_rows(jobs):
    # The complex functions round the shifted order as SciPy does: they are not
    # compared next to integers and half-integers.
    tasks = [(case, True) for case in real_derivative_cases()]
    tasks += [(case, False) for case in near_cases()]
    done = pool_map(real_row, tasks, jobs)
    out = [row for row, _ in done]
    print(f"{len(out)} real rows, {sum(c for _, c in done)} confirmed by differentiation", file=sys.stderr)
    return out


def real_body(data):
    head = "# columns: function,v_hi,v_lo,x_hi,x_lo,n,ref_hi,ref_lo,bound,bound_dd,complex_bound,scipy,scipy_ok\n"
    return head + "".join(",".join(r) + "\n" for r in data)


def check_real(data):
    committed = [line for line in OUT_REAL.read_text().splitlines()
                 if not line.startswith("# generated") and not line.startswith("# mpmath")]
    fresh = real_body(data).splitlines()
    if len(committed) != len(fresh):
        raise SystemExit(f"row count differs: {len(committed)} committed, {len(fresh)} fresh")
    for a, b in zip(committed, fresh):
        if a.startswith("#"):
            assert a == b, (a, b)
            continue
        p, q = a.split(","), b.split(",")
        # Inputs, references and bounds are exact; SciPy's values may differ
        # between hosts by rounding, within the row's bound (or, where SciPy
        # is wrong anyway, a relative 1e-9).
        if p[:11] != q[:11] or p[12] != q[12]:
            raise SystemExit(f"reference differs:\n{a}\n{b}")
        if p[11] != q[11]:
            x, y = float(p[11]), float(q[11])
            same = (math.isnan(x) and math.isnan(y)) or x == y or abs(x - y) <= float(p[8])
            same = same or (p[12] == "0" and abs(x - y) <= 1e-9 * max(abs(x), abs(y)))
            if not same:
                raise SystemExit(f"SciPy value differs:\n{a}\n{b}")
    print(f"{OUT_REAL.name}: {len(data)} rows match")


def body(data):
    head = "# columns: function,v,x_re,x_im,n,ref_re(hi),ref_im(real: lo),bound,bound_dd,scipy_re,scipy_im,scipy_ok\n"
    return head + "".join(",".join(r) + "\n" for r in data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--part", choices=["first", "real"], help="one of the two files (default: both)")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.part != "first":
        real = real_rows(args.jobs)
        if args.check:
            check_real(real)
        else:
            stamp = (
                f"# generated by scripts/gen_bessel_derivative_reference.py on {datetime.date.today().isoformat()}\n"
                f"# mpmath {mp.__version__}, python-flint {flint.__version__}, scipy {scipy.__version__}, "
                f"numpy {np.__version__}, python {platform.python_version()}\n"
            )
            OUT_REAL.write_text(stamp + real_body(real))
            print(f"wrote {len(real)} rows; SciPy outside the bound on "
                  f"{sum(r[12] == '0' and r[11] != '' for r in real)}")
    if args.part == "real":
        return
    data = rows(args.jobs)
    if args.check:
        committed = OUT.read_text().splitlines()
        fresh = body(data).splitlines()
        committed = [line for line in committed if not line.startswith("# generated") and not line.startswith("# mpmath")]
        if len(committed) != len(fresh):
            raise SystemExit(f"row count differs: {len(committed)} committed, {len(fresh)} fresh")
        for a, b in zip(committed, fresh):
            if a.startswith("#"):
                assert a == b, (a, b)
                continue
            p, q = a.split(","), b.split(",")
            # Inputs, mpmath references and bounds are exact; SciPy values may
            # differ between hosts by rounding (libm), within the row's bound.
            tol = float(p[7])
            if p[:9] != q[:9] or p[11] != q[11]:
                raise SystemExit(f"reference differs:\n{a}\n{b}")
            for x, y in zip(p[9:11], q[9:11]):
                x, y = float(x), float(y)
                same = x == y or (math.isnan(x) and math.isnan(y))
                if not same and not abs(x - y) <= tol:
                    raise SystemExit(f"SciPy value differs:\n{a}\n{b}")
        print(f"{OUT.name}: {len(data)} rows match")
        return
    header = (
        f"# generated by scripts/gen_bessel_derivative_reference.py on {datetime.date.today().isoformat()}\n"
        f"# mpmath {mp.__version__}, scipy {scipy.__version__}, numpy {np.__version__}, "
        f"python {platform.python_version()}, gmpy2 {gmpy2.version()}; 50/90 digits + 0.9 (|Re z| + |Im z|)\n"
    )
    OUT.write_text(header + body(data))
    bad = [r for r in data if r[11] == "0"]
    print(f"wrote {len(data)} rows; SciPy outside the bound on {len(bad)}")
    for name in ["real", *MP]:
        print(name, sum(r[0] == name for r in bad), "of", sum(r[0] == name for r in data))
    for r in bad[:60]:
        print(",".join(r[:6]), "bound", r[7], "scipy", r[9], r[10])


if __name__ == "__main__":
    main()
