# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Student's t references for #96: stdtr, stdtrit, stdtridf (SciPy 1.16.3 names).

uv run scripts/gen_student_t_reference.py [--check | --self-test]

The oracle is independent of the Rust kernels and of mpmath's betainc:
P(T <= -a) = I_x(v/2, 1/2)/2 with x = v/(v + a^2) (DLMF 8.17.1) is summed from
the positive series DLMF 8.17.8 where x <= 1/2, and as 1/2 - I_z(1/2, v/2)/2,
z = a^2/(v + a^2) <= 1/2, from the same series otherwise, with working bits
added until the difference keeps 160 of them. The inverses are bracketed
roots of the logarithm of that tail (Illinois). Each reference is computed at
two precisions (>= 300 and >= 700 bits, plus twice the binary exponents of the
inputs) and must agree to 2^-150 relative. --self-test checks the oracle
against closed forms at v = 1, 2 and 4. SciPy supplies parity only.
"""

import argparse
import datetime
import math
from pathlib import Path
import platform
import random

import mpmath as mp
import scipy
from scipy import special as sc

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
NAMES = ("stdtr", "stdtrit", "stdtridf")
HALF = mp.mpf(1) / 2
UNDERFLOW = mp.mpf(2) ** -1100


_LOG_A_BETA = {}


def log_a_beta(A, B):
    """ln(A B(A, B)) at the working precision, cached: the root searches of the inverses call
    beta_series thousands of times with the same A and B, and loggamma at 2,700 bits costs
    seconds."""
    key = (A, B, mp.mp.prec)
    if key not in _LOG_A_BETA:
        _LOG_A_BETA[key] = mp.log(A) + mp.loggamma(A) + mp.loggamma(B) - mp.loggamma(A + B)
    return _LOG_A_BETA[key]


def beta_series(A, B, x):
    """I_x(A, B) for 0 < x <= 1/2: DLMF 8.17.8, positive terms."""
    lead = A * mp.log(x) + B * mp.log1p(-x) - log_a_beta(A, B)
    term, total, n = mp.mpf(1), mp.mpf(0), 0
    eps = mp.mpf(2) ** (-mp.mp.prec - 8)
    while True:
        total += term
        term *= (A + B + n) / (A + 1 + n) * x
        n += 1
        # The term ratio r_n = (A + B + n) x / (A + 1 + n) tends to x <= 1/2, from above for
        # B > 1 and from below otherwise: with r = max(r_n, x) < 1 the rest is below
        # term r / (1 - r). (Requiring r_n < 1/2 took ~1/(1/2 - x) terms: 5e15 at
        # stdtr(4, -1.9999999999999998), where x is within 1e-16 of 1/2.)
        r = max((A + B + n) * x / (A + 1 + n), x)
        if r < 1 and term * r < eps * total * (1 - r):
            return mp.exp(lead) * total


def lower(v, a):
    """P(T <= -a) for a > 0, v > 0 (v may be +inf)."""
    if mp.isinf(v):
        return mp.ncdf(-a)
    if a * a >= v:
        return beta_series(v / 2, HALF, v / (v + a * a)) / 2
    if a * a > 3000:
        # a^2 < v: (1 + a^2/v)^(-(v+1)/2) <= exp(-a^2 ln(2)/2) < 2^-1500 bounds the
        # density beyond a, and the tail with it (times a polynomial factor).
        return mp.mpf(0)
    # loggamma(v/2 + 1/2) - loggamma(v/2) loses about log2(v ln v) bits.
    lost = int(mp.log(max(v * mp.log(v + 2), 1), 2)) + 1
    def complement(extra):
        with mp.workprec(mp.mp.prec + extra):
            return (1 - beta_series(HALF, v / 2, a * a / (v + a * a))) / 2

    for extra in (0, 1400, 3000):
        r = complement(extra)
        if r > mp.mpf(2) ** (-mp.mp.prec - extra + 160 + lost):
            # r is known to 160 bits; 1 - I cancels -log2(r) of them. Recompute with that many
            # more (and lost + 64), so that r keeps the working precision: the root searches of
            # the inverses converge only down to the accuracy of r.
            need = int(-mp.log(r, 2)) + lost + 64
            return +(r if need <= extra else complement(need))
    assert r < UNDERFLOW, (v, a, r)
    return mp.mpf(0)


def illinois(g, lo, hi):
    """Root of a decreasing g on [lo, hi] (g(lo) > 0 >= g(hi)): bisection to width 1, then
    regula falsi with the Illinois halving, to 2^-(prec-40) in the root."""
    while hi - lo > 1:
        mid = (lo + hi) / 2
        if g(mid) > 0:
            lo = mid
        else:
            hi = mid
    g_lo, g_hi, side = g(lo), g(hi), 0
    tol = mp.mpf(2) ** (-mp.mp.prec + 40) * max(1, abs(lo))
    for _ in range(1000):
        if hi - lo <= tol:
            return (lo + hi) / 2
        u = (lo * g_hi - hi * g_lo) / (g_hi - g_lo)
        if not lo < u < hi:
            u = (lo + hi) / 2
        gu = g(u)
        if gu == 0:
            return u
        if gu > 0:
            lo, g_lo = u, gu
            if side == 1:
                g_hi /= 2
            side = 1
        else:
            hi, g_hi = u, gu
            if side == -1:
                g_lo /= 2
            side = -1
    raise RuntimeError(f"illinois: no convergence on [{lo}, {hi}]")


def oracle(name, x, y):
    if mp.isnan(x) or mp.isnan(y):
        return mp.nan
    if name == "stdtr":
        v, t = x, y
        if v <= 0:
            return mp.nan
        if t == 0:
            return HALF
        if mp.isinf(t):
            return mp.mpf(int(t > 0))
        tail = lower(v, abs(t))
        return tail if t < 0 else 1 - tail
    if name == "stdtrit":
        v, p = x, y
        if v <= 0 or not 0 <= p <= 1:
            return mp.nan
        if p == 0 or p == 1:
            return mp.inf if p == 1 else -mp.inf
        if p == HALF:
            return mp.mpf(0)
        q = p if p < HALF else 1 - p
        lq = mp.log(q)

        def g(u):
            tail = lower(v, mp.exp(u))
            return (mp.log(tail) if tail > 0 else -mp.inf) - lq

        if g(mp.mpf(800)) > 0:
            t = mp.inf  # |t| > e^800: beyond binary64
        else:
            t = mp.exp(illinois(g, mp.mpf(-800), mp.mpf(800)))
        return -t if p < HALF else t
    # stdtridf(p, t): the v with P(T_v <= t) = p.
    p, t = x, y
    if not 0 <= p <= 1 or t == 0 or mp.isinf(t):
        return mp.nan
    q, a = (p, -t) if t < 0 else (1 - p, t)
    if q == HALF:
        return mp.mpf(0)
    if q > HALF or q <= mp.ncdf(-a):
        return mp.nan
    lq = mp.log(q)

    def g(u):
        return mp.log(lower(mp.exp(u), a)) - lq

    if g(mp.mpf(-800)) <= 0:
        return mp.mpf(0)
    if g(mp.mpf(800)) > 0:
        return mp.inf
    return mp.exp(illinois(g, mp.mpf(-800), mp.mpf(800)))


def stable(name, args):
    extra = max([0] + [int(abs(math.log2(abs(w)))) for w in args if w and math.isfinite(w)])
    prev = None
    for bits in (300 + 2 * extra, 700 + 2 * extra):
        with mp.workprec(bits):
            v = oracle(name, *[mp.mpf(w) for w in args])
        if prev is not None:
            if (mp.isnan(v) and mp.isnan(prev)) or v == prev:
                return v
            if abs(v) < UNDERFLOW and abs(prev) < UNDERFLOW:
                return mp.mpf(0)
            if mp.isfinite(v) and abs(v - prev) <= abs(v) * mp.mpf(2) ** -150:
                return v
            raise RuntimeError(f"unstable reference: {name}{args}: {prev} / {v}")
        prev = v


def dd(x):
    if not mp.isfinite(x):
        return (float(x), 0.0)
    h = float(x)
    return (h, float(x - h)) if math.isfinite(h) and h else (h, 0.0)


def cases():
    rng = random.Random(96)
    vs = [1e-300, 1e-20, 1e-5, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 1e3, 1e5, 1e8, 1e16, 1e100, 1e300]
    ts = [-1e300, -1e100, -1e10, -1e3, -30.0, -5.0, -2.0, -1.0, -0.1, -1e-10, -1e-300, 1e-300, 0.3, 2.0, 40.0, 1e8]
    fwd = [(v, t) for v in vs for t in ts]
    # Small-x switch of the Rust kernel (x = v/(v + t^2) = 2^-60) and the t^2 = v switch.
    fwd += [(4.0, -2.0), (4.0, -math.nextafter(2.0, 0.0)), (4.0, -math.nextafter(2.0, 3.0))]
    fwd += [(2.0, -math.sqrt(2.0 * 2.0**60)), (0.01, -math.sqrt(0.01 * 2.0**60)), (0.01, -math.sqrt(0.01 * 2.0**61))]
    fwd += [(10 ** rng.uniform(-3, 8), -(10 ** rng.uniform(-3, 3))) for _ in range(40)]
    ps = [1e-300, 1e-100, 1e-20, 1e-8, 1e-3, 0.05, 0.2, 0.25, math.nextafter(0.25, 0.0), 0.3, 0.4999999, 0.75, 0.975, 1 - 1e-12]
    qvs = [1e-20, 0.1, 0.5, 1.0, 2.0, 3.0, 10.0, 1e3, 1e8, 1e12, 1e100]
    inv = [(v, p) for v in qvs for p in ps]
    inv += [(10 ** rng.uniform(-2, 8), 10 ** rng.uniform(-30, -0.31)) for _ in range(30)]
    dfs = []
    for v in [1e-10, 0.05, 0.5, 1.0, 3.0, 10.0, 100.0, 1e4, 1e8]:
        for t in [-30.0, -3.0, -1.0, -0.1, 0.5, 2.0]:
            p = float(oracle_f64("stdtr", v, t))
            if 0 < p < 1 and p not in (0.5,):
                dfs.append((p, t))
    dfs += [(0.1, -2.0), (0.4, -2.0), (0.9, 2.0), (0.3, -1e-3)]
    return {"stdtr": fwd, "stdtrit": inv, "stdtridf": dfs}


def oracle_f64(name, x, y):
    with mp.workprec(300):
        return oracle(name, mp.mpf(x), mp.mpf(y))


SPECIAL = [
    ("stdtr", v, t)
    for v in [-1.0, -0.0, 0.0, 1.0, math.inf, math.nan]
    for t in [-math.inf, -1.0, -0.0, 0.0, 1.0, math.inf, math.nan]
] + [
    ("stdtrit", v, p)
    for v in [-1.0, 0.0, 1.0, math.inf, math.nan]
    for p in [-0.5, 0.0, 0.5, 1.0, 1.5, math.nan]
] + [
    ("stdtridf", p, t)
    for p in [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, math.nan]
    for t in [-math.inf, -1.0, -0.0, 0.0, 1.0, math.inf, math.nan]
]


def generate():
    header = (
        f"# scripts/gen_student_t_reference.py on {datetime.date.today()}\n"
        f"# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}; "
        "two precisions >= 300/700 bits\n"
    )
    out = {}
    for name, args in cases().items():
        rows = [header, "# columns: x_hi,x_lo,y_hi,y_lo,ref_hi,ref_lo,scipy\n"]
        for i, (x, y) in enumerate(args):
            if i % 20 == 0:
                print(name, i, "/", len(args), flush=True)
            v = stable(name, (x, y))
            parity = repr(float(getattr(sc, name)(x, y)))
            rows.append(",".join([repr(x), "0.0", repr(y), "0.0", *(repr(w) for w in dd(v)), parity]) + "\n")
        out[name + ".csv"] = "".join(rows)
    rows = [header, "# columns: function,x,y,scipy\n"]
    for name, x, y in SPECIAL:
        rows.append(f"{name},{x!r},{y!r},{float(getattr(sc, name)(x, y))!r}\n")
    out["student_t_special_values.csv"] = "".join(rows)
    return out


def check(path, text):
    old, new = path.read_text().splitlines(), text.splitlines()
    assert len(old) == len(new), (path, "row count")
    for i, (before, after) in enumerate(zip(old, new)):
        if before.startswith("# scripts/"):
            continue
        if before.startswith("# mpmath"):
            assert before.split(", python")[0] == after.split(", python")[0], (path, i + 1)
            continue
        if before == after:
            continue
        a, b = before.split(","), after.split(",")
        # Mathematics and its ties-to-even word rounding are platform independent;
        # SciPy's runtime parity may drift with the platform libm.
        assert not before.startswith("#") and a[:-1] == b[:-1], (path, i + 1, "inputs or mathematics")
        x, y = float(a[-1]), float(b[-1])
        assert (
            (math.isnan(x) and math.isnan(y))
            or x == y
            or abs(x - y) <= 1e-12 * max(abs(x), abs(y)) + 4 * math.ulp(0.0)
        ), (path, i + 1, "SciPy drift")


def self_test():
    for bits in (300, 700):
        with mp.workprec(bits):
            tol = mp.mpf(2) ** -200
            for t in [mp.mpf(-1e10), mp.mpf(-3), mp.mpf("-0.25"), mp.mpf(2)]:
                # Cauchy (v = 1), v = 2 and v = 4 in closed form (A&S 26.7.3, 26.7.4),
                # 400 more bits: 1/2 + (a negative term) cancels in the tail.
                with mp.workprec(bits + 400):
                    c1 = HALF + mp.atan(t) / mp.pi
                    c2 = HALF + t / (2 * mp.sqrt(2 + t * t))
                    th = mp.atan(t / 2)
                    c4 = HALF + (mp.sin(th) + mp.sin(th) * mp.cos(th) ** 2 / 2) / 2
                for v, c in [(1, c1), (2, c2), (4, c4)]:
                    got = oracle("stdtr", mp.mpf(v), t)
                    assert abs(got - c) <= tol * min(c, 1 - c), (v, t, got, c)
            for p in [mp.mpf("1e-100"), mp.mpf("0.1"), mp.mpf("0.7")]:
                t1 = -1 / mp.tan(mp.pi * p)  # tan(pi (p - 1/2)), without cancellation
                t2 = (2 * p - 1) / mp.sqrt(2 * p * (1 - p))
                assert abs(oracle("stdtrit", mp.mpf(1), p) / t1 - 1) <= tol, p
                assert abs(oracle("stdtrit", mp.mpf(2), p) / t2 - 1) <= tol, p
            for v in [mp.mpf("0.5"), mp.mpf(2), mp.mpf(7)]:
                t = mp.mpf(-2)
                assert abs(oracle("stdtridf", oracle("stdtr", v, t), t) / v - 1) <= mp.mpf(2) ** -150, v
    print("Closed forms at v = 1, 2, 4 and df round trips pass at 300/700 bits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        for name, text in generate().items():
            path = DATA / name
            check(path, text) if args.check else path.write_text(text)
