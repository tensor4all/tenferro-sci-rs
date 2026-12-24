# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "gmpy2==2.2.2", "numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Bessel-derivative references for #99: jvp, yvp, ivp, kvp, h1vp, h2vp.

uv run scripts/gen_bessel_derivative_reference.py [--check]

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
"""

import argparse
import datetime
import functools
import math
from pathlib import Path
import platform
import sys

import gmpy2
import mpmath as mp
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


def rows():
    check_cut_convention()
    out = []
    for v, x, n in real_cases():
        with mp.workdps(90):
            z = mp.mpf(x)
        ref, terms, ws = reference("jvp", v, z, n)
        b = bound("jvp", v, z, n, terms, ws, EPS, True)
        bdd = bound("jvp", v, z, n, terms, ws, EPS_DD, True)
        s = float(sc.jvp(v, x, n))
        ok = math.isfinite(s) and abs(mp.mpf(s) - ref) <= b
        hi, lo = dd(ref)
        out.append(["real", f(v), f(x), "0.0", str(n), hi, lo, f(b), f(bdd), f(s), "0.0", str(int(ok))])
    for name in MP:
        print(f"{name} ...", file=sys.stderr, flush=True)
        for v, zz, n in complex_cases():
            with mp.workdps(90):
                z = mp.mpc(zz[0], zz[1])
            ref, terms, ws = reference(name, v, z, n)
            b = bound(name, v, z, n, terms, ws, EPS, False)
            s = complex(SCIPY[name](v, complex(*zz), n))
            ok = np.isfinite(s) and abs(mp.mpc(s.real, s.imag) - ref) <= b
            out.append([name, f(v), f(zz[0]), f(zz[1]), str(n), f(ref.real), f(ref.imag),
                        f(b), "0.0", f(s.real), f(s.imag), str(int(ok))])
    return out


def body(data):
    head = "# columns: function,v,x_re,x_im,n,ref_re(hi),ref_im(real: lo),bound,bound_dd,scipy_re,scipy_im,scipy_ok\n"
    return head + "".join(",".join(r) + "\n" for r in data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = rows()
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
