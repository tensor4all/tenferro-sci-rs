# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Kolmogorov/Smirnov mathematical references and separate SciPy 1.16.3 parity.

uv run scripts/gen_kolmogorov_reference.py [--check] [--jobs N] | --self-test

`--jobs N` evaluates independent rows in N processes (default 1). The output
does not depend on N.

Every reference is evaluated at two precisions (at least 256 and 640 bits) and
the two must agree to 2^-150 relative. The oracles are independent of the
Rust port (and of xsf's algorithm):
- Kolmogorov's limit distribution from its two theta series, chosen by x
  (both converge everywhere; DLMF 20.7.32 relates them):
      1 - K(x) = 2 sum_{k>=1} (-1)^(k-1) exp(-2 k^2 x^2),
      K(x) = sqrt(2 pi)/x sum_{k>=1} exp(-(2k-1)^2 pi^2/(8 x^2)),
  and their term-by-term derivatives.
- The one-sided Smirnov distribution from the Birnbaum-Tingey sum of positive
  terms (no cancellation), for 0 < d < 1,
      P(D_n^+ >= d) = d sum_{j=0}^{floor(n(1-d))} C(n, j)
                      (1 - d - j/n)^(n-j) (d + j/n)^(j-1),
  and its term-by-term derivative in d.
- Inverses by a bracketed Newton iteration on the logarithms of those functions; SciPy only
  supplies the starting point.
SciPy supplies seeds and parity, never mathematical truth.

`kolmogorov_df64.csv` holds double-double inputs (hi, lo). For n > 2*10^4 there
are two methods, both independent of the Rust port:
- n d <= 1000: Abel's complement of the Birnbaum-Tingey sum, an exact finite
  alternating sum of floor(n d)+1 terms, with enough extra bits for its
  cancellation,
      P(D_n^+ < d) = sum_{m < n d} (-1)^m d C(n, m) (d - m/n)^m
                     (1 + d - m/n)^(n-m-1);
- otherwise the sum of positive terms by the Euler-Maclaurin formula (Bernoulli
  numbers, `mp.diffs`, tanh-sinh quadrature of the term as a function of a real
  index).
`--self-test` compares both with the term-by-term sum and with each other, the
latter up to n = 2^63-1.
"""

import argparse
import csv
import datetime
import math
import multiprocessing
from pathlib import Path
import platform
import random
import time

import mpmath as mp
import scipy
from scipy.special import _ufuncs as su

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
ONE = ("kolmogorov", "kolmogc", "kolmogi", "kolmogci", "kolmogp")
TWO = ("smirnov", "smirnovc", "smirnovi", "smirnovci", "smirnovp")
SCIPY = {
    "kolmogorov": su.kolmogorov,
    "kolmogc": su._kolmogc,
    "kolmogi": su.kolmogi,
    "kolmogci": su._kolmogci,
    "kolmogp": su._kolmogp,
    "smirnov": su.smirnov,
    "smirnovc": su._smirnovc,
    "smirnovi": su.smirnovi,
    "smirnovci": su._smirnovci,
    "smirnovp": su._smirnovp,
}
mp.mp.prec = 256


def dd(x):
    h = float(x)
    return (h, float(x - h)) if math.isfinite(h) and h else (h, 0.0)


def tiny():
    return mp.mpf(2) ** -(mp.mp.prec + 32)


# ---------------------------------------------------------------- Kolmogorov


def kolmogorov3(x):
    """(sf, cdf, d sf/dx) of Kolmogorov's limit distribution at x > 0."""
    if x <= 1:
        w = mp.sqrt(2 * mp.pi) / x
        s = ds = mp.mpf(0)
        k = 1
        while True:
            c = (2 * k - 1) ** 2 * mp.pi**2 / 8
            e = mp.exp(-c / x**2)
            s += e
            # d/dx [w e] = e (-w/x + w 2c/x^3)
            ds += e * (-w / x + w * 2 * c / x**3)
            if e < tiny() * s:
                break
            k += 1
        cdf = w * s
        return 1 - cdf, cdf, -ds
    s = ds = mp.mpf(0)
    k = 1
    while True:
        e = mp.exp(-2 * k**2 * x**2)
        sign = 1 if k % 2 else -1
        s += sign * 2 * e
        ds += sign * 2 * e * (-4 * k**2 * x)
        if e < tiny() * abs(s):
            break
        k += 1
    return s, 1 - s, ds


def kolmog_inverse(p, upper):
    """The x with sf(x) = p (upper) or cdf(x) = p, for 0 < p < 1."""
    seed = float((su.kolmogi if upper else su._kolmogci)(float(p)))
    x = mp.mpf(seed) if math.isfinite(seed) and seed > 0 else mp.mpf(1)
    lo, hi = mp.mpf(0), mp.inf
    for _ in range(400):
        sf, cdf, dsf = kolmogorov3(x)
        # Newton on the logarithm (decreasing in x): fast deep in either tail.
        f = mp.log(sf / p) if upper else mp.log(p / cdf)
        dsf = dsf / (sf if upper else cdf)  # decreasing in x
        if f == 0:
            return x
        if f > 0:
            lo = x
        else:
            hi = x
        nx = x - f / dsf if dsf != 0 else x
        # Converged once the Newton step is below the working precision.
        if dsf != 0 and abs(nx - x) <= abs(x) * mp.mpf(2) ** -(mp.mp.prec - 8):
            return nx
        if not (lo < nx < hi):
            nx = (lo + hi) / 2 if hi != mp.inf else 2 * x
        x = nx
    raise RuntimeError(("kolmog inverse", p, upper))


# ------------------------------------------------------------------ Smirnov


def smirnov3(n, d, closed=True):
    """(sf, cdf, d sf/dd) of the one-sided Smirnov distribution, 0 < d < 1."""
    n = int(n)
    nm = mp.mpf(n)
    if closed and d * nm <= 1:
        # Only the j = 0 term of the complement is left: 1 - P = d (1 + d)^(n-1).
        cdf = d * (1 + d) ** (n - 1)
        return 1 - cdf, cdf, -((1 + d) ** (n - 1) + (n - 1) * d * (1 + d) ** (n - 2))
    if closed and (1 - d) * nm <= 1:
        # Only the j = 0 term of the sum is left: P = (1 - d)^n.
        sf = (1 - d) ** n
        return sf, 1 - sf, -n * (1 - d) ** (n - 1)
    top = int(mp.floor(nm * (1 - d)))
    s = ds = mp.mpf(0)
    c = mp.mpf(1)  # C(n, j)
    peak = mp.mpf(0)
    for j in range(0, top + 1):
        a = 1 - d - j / nm
        b = d + j / nm
        if j == 0:
            t = a**n
            dt = -n * a ** (n - 1)
        else:
            core = c * a ** (n - j) * b ** (j - 1)
            t = d * core
            # d/dd [d a^(n-j) b^(j-1)]
            da = -(n - j) * a ** (n - j - 1) * b ** (j - 1) if n - j >= 1 else 0
            db = (j - 1) * a ** (n - j) * b ** (j - 2) if j >= 2 else 0
            dt = c * (a ** (n - j) * b ** (j - 1) + d * (da + db))
        s += t
        ds += dt
        peak = max(peak, t)
        # The terms rise to one peak and then fall (log-concave in j):
        # stop once the tail cannot reach 2^-(prec+32) of the sum.
        if j > 2 and t < peak and t * (top - j + 1) < tiny() * s:
            break
        c = c * (n - j) / (j + 1)
    return s, 1 - s, ds


def smirnov_inverse(n, p, upper):
    seed = float((su.smirnovi if upper else su._smirnovci)(n, float(p)))
    x = mp.mpf(seed) if 0 < seed < 1 else mp.mpf("0.5")
    lo, hi = mp.mpf(0), mp.mpf(1)
    # Bisection steps (when Newton leaves the bracket) may have to reach
    # 1 - d ~ 2^-1074, so allow far more than Newton alone needs.
    for _ in range(4000):
        sf, cdf, dsf = smirnov3(n, x)
        # Newton on the logarithm (decreasing in x): fast deep in either tail.
        f = mp.log(sf / p) if upper else mp.log(p / cdf)
        dsf = dsf / (sf if upper else cdf)
        if f == 0:
            return x
        if f > 0:
            lo = x
        else:
            hi = x
        nx = x - f / dsf if dsf != 0 else x
        if dsf != 0 and abs(nx - x) <= abs(x) * mp.mpf(2) ** -(mp.mp.prec - 8):
            return nx
        if hi - lo <= hi * mp.mpf(2) ** -(mp.mp.prec - 8):
            return (lo + hi) / 2
        if not (lo < nx < hi):
            nx = (lo + hi) / 2
        x = nx
    raise RuntimeError(("smirnov inverse", n, p, upper))


# ------------------------------------------------------ Smirnov, large n

EM_ABOVE = 20000
EM_ENABLED = [False]  # switched on for the double-double rows only
EM_BLOCK = 500
EM_ORDER = 10
ABEL_MAX = 1000  # largest n d for which Abel's alternating sum is used


def smirnov_abel(n, d):
    """(sf, cdf, d sf/dd) from Abel's complement, for 1 < n d < n."""
    n = int(n)
    # The terms reach e^(2 n d) times the sum.
    with mp.extraprec(3 * int(n * d) + 128):
        nm = mp.mpf(n)
        t = nm * d
        cdf = pdf = mp.mpf(0)
        c = mp.mpf(1)  # C(n, m) / n^m
        m = 0
        while m < t and m < n:
            u = t - m
            term = (-1) ** m * t / nm * c * u**m * mp.exp((n - m - 1) * mp.log1p(u / nm))
            cdf += term
            pdf += term * nm * (1 / t + (m / u if m else 0) + (n - m - 1) / (nm + u))
            c = c * (n - m) / (m + 1) / nm
            m += 1
        sf = 1 - cdf
    return +sf, +cdf, -pdf


def smirnov_large(n, d):
    return smirnov_abel(n, d) if n * d <= ABEL_MAX else smirnov_em(n, d)


def smirnov_em(n, d, direct=4000):
    """(sf, cdf, d sf/dd) for large n and 0 < d < 1 with n d > 1."""
    nm = mp.mpf(n)
    with mp.extraprec(200):
        t = nm * d
        top = int(mp.floor(nm - t))
        if nm - top - t == 0:
            top -= 1
    cache = {}

    def term(j):
        key = (mp.mp.prec, j)
        if key not in cache:
            with mp.extraprec(100):
                x = mp.mpf(j)
                m = nm - x
                a = (m - t) / nm
                b = d + x / nm
                f = d * mp.exp(
                    mp.loggamma(nm + 1) - mp.loggamma(x + 1) - mp.loggamma(m + 1)
                    + m * mp.log(a) + (x - 1) * mp.log(b)
                )
                cache[key] = (f, f * (1 / d + (x - 1) / b - m / a))
        return cache[key]

    # The window of terms within e^-140 of the largest, found in f64.
    tf, nf = float(t), float(n)

    def level(j):
        m = nf - j
        if m <= tf:
            return -math.inf
        near = j * math.log1p(tf / j) - tf if j > 0 else -tf
        return near + m * math.log1p(-tf / m) + tf

    lo, hi = 0.0, float(top)
    for _ in range(200):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        lo, hi = (a, hi) if level(a) < level(b) else (lo, b)
    peak = lo
    floor = level(peak) - 140 - 2 * math.log(nf)

    def edge(inside, outside):
        if level(outside) >= floor:
            return outside
        for _ in range(200):
            mid = (inside + outside) / 2
            inside, outside = (mid, outside) if level(mid) >= floor else (inside, mid)
        return outside

    first = max(0, int(edge(peak, 0.0)))
    end = min(top, int(math.ceil(edge(peak, float(top)))))

    def block(i, j):
        values = [term(k) for k in range(i, j + 1)]
        return [mp.fsum(v[c] for v in values) for c in (0, 1)]

    a = max(first, EM_BLOCK)
    b = min(end, top - EM_BLOCK)
    if end - first <= direct or b - a <= 100:
        s = block(first, end)
        return s[0], 1 - s[0], s[1]
    s = [x + y for x, y in zip(block(first, a - 1) if a > first else (0, 0), block(b + 1, end) if end > b else (0, 0))]
    # Breakpoints: geometric from both ends (the singularities are at j = 0 and
    # m = t) and a uniform grid across the peak.
    points = {a, b}
    step = a
    while a + step < b:
        points.add(a + step)
        step *= 2
    step = max(int(top - b), 1)
    while b - step > a:
        points.add(b - step)
        step *= 2
    width = max(int(nf / (8 * max(1.0, tf / math.sqrt(nf)))), 1)
    for k in range(1, 40):
        for x in (int(peak) - k * width // 2, int(peak) + k * width // 2):
            if a < x < b:
                points.add(x)
    points = sorted(points)
    for c in (0, 1):
        s[c] += mp.quad(lambda x: term(x)[c], points, maxdegree=7)
        for end_point, sign in ((a, -1), (b, 1)):
            value = term(end_point)[c]
            # A negligible end needs no correction.
            if abs(value) < mp.mpf(2) ** -190 * abs(s[c]):
                continue
            s[c] += value / 2
            derivatives = list(mp.diffs(lambda x: term(x)[c], mp.mpf(end_point), 2 * EM_ORDER - 1))
            for k in range(1, EM_ORDER + 1):
                s[c] += sign * mp.bernoulli(2 * k) / mp.factorial(2 * k) * derivatives[2 * k - 1]
    return s[0], 1 - s[0], s[1]


# ------------------------------------------------------------------- oracle


def oracle(name, n, x):
    if mp.isnan(x):
        return mp.nan
    if name in ("kolmogorov", "kolmogc", "kolmogp"):
        if x <= 0:
            return {"kolmogorov": mp.mpf(1), "kolmogc": mp.mpf(0), "kolmogp": mp.mpf(0)}[name]
        if mp.isinf(x):
            return {"kolmogorov": mp.mpf(0), "kolmogc": mp.mpf(1), "kolmogp": mp.mpf(0)}[name]
        sf, cdf, dsf = kolmogorov3(x)
        return {"kolmogorov": sf, "kolmogc": cdf, "kolmogp": dsf}[name]
    if name in ("kolmogi", "kolmogci"):
        if not 0 <= x <= 1:
            return mp.nan
        upper = name == "kolmogi"
        if x == (0 if upper else 1):
            return mp.inf
        if x == (1 if upper else 0):
            return mp.mpf(0)
        return kolmog_inverse(x, upper)
    # Smirnov family.
    if n < 1 or not 0 <= x <= 1:
        return mp.nan
    if name in ("smirnovi", "smirnovci"):
        upper = name == "smirnovi"
        if x == (0 if upper else 1):
            return mp.mpf(1)
        if x == (1 if upper else 0):
            return mp.mpf(0)
        if n == 1:
            # P(D_1^+ >= d) = 1 - d.
            return 1 - x if upper else x
        return smirnov_inverse(n, x, upper)
    if name == "smirnovp":
        # One-sided limits at the ends; at the jump d = 1/n the mean of the
        # left limit (the d <= 1/n closed form) and the right one (+1).
        if n > 1 and x * n == 1:
            return -((1 + x) ** (n - 1) + (n - 1) * x * (1 + x) ** (n - 2)) + mp.mpf(1) / 2
        if n == 1:
            return mp.mpf(-1)
        if x == 0:
            return mp.mpf(-1)
        if x == 1:
            return mp.mpf(0)
    if x == 0:
        return {"smirnov": mp.mpf(1), "smirnovc": mp.mpf(0)}[name]
    if x == 1:
        return {"smirnov": mp.mpf(0), "smirnovc": mp.mpf(1)}[name]
    # Above EM_ABOVE the term-by-term sum needs up to n terms. Abel's sum
    # replaces it for small n d; the Euler-Maclaurin sum only for the
    # double-double rows.
    if n > EM_ABOVE and x * n > 1 and (EM_ENABLED[0] or x * n <= ABEL_MAX):
        sf, cdf, dsf = cached_large(n, x)
    else:
        sf, cdf, dsf = smirnov3(n, x)
    return {"smirnov": sf, "smirnovc": cdf, "smirnovp": dsf}[name]


EM_CACHE = {}


def cached_large(n, x):
    key = (mp.mp.prec, n, x)
    if key not in EM_CACHE:
        EM_CACHE[key] = smirnov_large(n, x)
    return EM_CACHE[key]


def stable(name, n, x):
    values = []
    for bits in (256, 640):
        with mp.workprec(bits):
            # `x` is a float or an exact mpf (a double-double sum).
            values.append(oracle(name, n, x if isinstance(x, mp.mpf) else mp.mpf(x)))
    a, b = values
    if (mp.isnan(a) and mp.isnan(b)) or a == b:
        return b
    assert mp.isfinite(a) and mp.isfinite(b), (name, n, x, a, b)
    assert abs(a - b) <= max(abs(a), abs(b), mp.mpf("1e-340")) * mp.mpf(2) ** -150, (name, n, x, a, b)
    return b


def kink(n, x):
    """Is x the one point where the Smirnov density jumps, d = 1/n (n >= 2)?

    There the (n-1)-th term (1 - d - (n-1)/n)^1 (d + (n-1)/n)^(n-2) enters the
    sum with a nonzero slope, a jump of exactly +1 in d smirnov/dd. Its
    reference is the mean of the one-sided limits (xsf's convention)."""
    return n > 1 and mp.mpf(x) * n == 1


# -------------------------------------------------------------------- cases


def neighbors(v):
    return [math.nextafter(v, -math.inf), v, math.nextafter(v, math.inf)]


def cases():
    cut = 0.82  # KOLMOG_CUTOVER
    low = math.pi / math.sqrt(746 * 8)  # below this kolmogorov is 1 in f64
    xs = [1e-300, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 27.0, 30.0]
    xs += neighbors(cut) + neighbors(low)
    rng = random.Random(20261213)
    xs += [rng.uniform(0.05, 4.0) for _ in range(16)]
    ps = [1e-300, 1e-100, 1e-20, 1e-10, 1e-5, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1 - 1e-5, 1 - 1e-10, 1 - 2**-52]
    ps += neighbors(0.5)
    ps += [rng.uniform(0.0, 1.0) for _ in range(16)]
    result = {
        "kolmogorov": [("", x) for x in xs],
        "kolmogc": [("", x) for x in xs],
        "kolmogp": [("", x) for x in xs],
        "kolmogi": [("", p) for p in ps],
        "kolmogci": [("", p) for p in ps],
    }
    fwd = []
    for n in (2, 3, 5, 9, 10, 11, 20, 50, 100, 150, 1000, 1024, 10**4):
        for d in (1e-300, 1e-10, 0.5 / n, 0.999 / n, 1.001 / n, 1.5 / n, 0.5 / math.sqrt(n), 0.1, 0.3, 0.5, 0.9, 1 - 1.5 / n, 1 - 0.5 / n, 1 - 1e-10):
            if 0 < d < 1:
                fwd.append((n, d))
    # Both sides of the upper-sum switch x <= 0.5/sqrt(n), the x >= 1 - 1/n
    # closed form and the n > 10^6 approximation.
    for n in (10, 100, 1000):
        fwd += [(n, d) for d in neighbors(0.5 / math.sqrt(n))]
    # n = 10^6 is the largest n summed exactly; above it xsf switches to an
    # approximation, which is checked for SciPy parity only (see `approximation`).
    fwd += [(10**6, d) for d in (0.5 / 10**6, 1.5 / 10**6, 1 - 0.5 / 10**6)]
    for _ in range(24):
        n = int(10 ** rng.uniform(0.3, 3.0))
        fwd.append((max(n, 2), rng.uniform(0.0, 1.0)))
    inv = []
    for n in (2, 3, 5, 10, 20, 100, 149, 150, 1000):
        inv += [(n, p) for p in (1e-300, 1e-20, 1e-5, 0.01, 0.1, 0.5, 0.9, 0.99, 1 - 1e-10)]
    for _ in range(16):
        n = int(10 ** rng.uniform(0.3, 3.0))
        inv.append((max(n, 2), rng.uniform(0.0, 1.0)))
    for name in TWO:
        result[name] = list(inv if name in ("smirnovi", "smirnovci") else fwd)
    for row in csv.reader(
        l for l in (DATA / "kolmogorov_xsref_inputs.csv").read_text().splitlines() if not l.startswith("#")
    ):
        n = int(row[2]) if row[2] else ""
        result[row[0]].append((n, float(row[3])))
    return result


# ------------------------------------------------------- double-double cases


def pair(value):
    """(hi, lo) of an exact or high-precision number."""
    with mp.workprec(400):
        hi = float(value)
        return hi, float(mp.mpf(value) - hi) if hi and math.isfinite(hi) else 0.0


def low_neighbors(v):
    """The pair of `v` and two pairs that differ only in the low word."""
    h, l = pair(v)
    delta = math.ulp(h) * 2.0**-50
    return [(h, l - delta), (h, l), (h, l + delta)]


def random_pair(rng, a, b):
    h = rng.uniform(a, b)
    return pair(mp.fadd(h, rng.uniform(-0.4, 0.4) * math.ulp(h), exact=True))


def df64_cases():
    rng = random.Random(20261224)
    result = {name: [] for name in ONE + TWO}

    def forward_one(points):
        for name in ("kolmogorov", "kolmogc", "kolmogp"):
            result[name] += [("", p) for p in points]

    def forward_two(n, points, names=("smirnov", "smirnovc", "smirnovp")):
        for name in names:
            result[name] += [(n, p) for p in points]

    with mp.workprec(400):
        # The switch between the theta series, with the low word alone and the
        # neighbouring high words; underflow and subnormal limits of both tails.
        xs = [(0.828, -(2.0**-60)), (0.828, 0.0), (0.828, 2.0**-60)]
        xs += [(x, 0.0) for x in neighbors(0.828)]
        xs += [(x, 0.0) for x in (1e-10, 0.039, 0.04, 0.0405, 0.0406, 0.0407, 0.041, 0.042, 0.0433, 0.05, 0.06)]
        xs += [(x, 0.0) for x in (13.0, 17.0, 18.0, 18.8, 19.0, 19.2, 19.3, 19.4, 25.0, 31.0, 1e200)]
        xs += [random_pair(rng, 0.05, 3.0) for _ in range(20)]
        xs += [random_pair(rng, 3.0, 12.0) for _ in range(4)]
        forward_one(xs)

        ps = [(0.5, -(2.0**-60)), (0.5, 0.0), (0.5, 2.0**-60), (1.0, -(2.0**-80)), (1.0, -1e-30)]
        ps += [(p, 0.0) for p in (5e-324, 1e-320, 1e-310, 1e-300, 1e-200, 1e-30, 2.0**-30)]
        ps += [random_pair(rng, 0.001, 0.999) for _ in range(12)]
        for name in ("kolmogi", "kolmogci"):
            result[name] += [("", p) for p in ps]

        # Next to d = k/n, where the number of terms changes (the density
        # jumps at d = 1/n).
        for n in (2, 3, 10, 57, 64, 1000):
            for k in sorted({1, 2, n // 2, n - 1}):
                if 0 < k < n:
                    forward_two(n, low_neighbors(mp.mpf(k) / n))
        # Both sides of the switch to the alternating complement, 2 n d^2 = 0.7.
        for n in (10, 1000):
            forward_two(n, low_neighbors(mp.sqrt(mp.mpf("0.35") / n)))
        # Both tails, subnormal and underflow limits.
        for n in (2, 7, 100):
            forward_two(n, [(d, 0.0) for d in (5e-324, 1e-320, 1e-300, 1e-100, 1e-30, 1e-15)])
            forward_two(n, [(1.0, -1e-20), (1.0, -1e-40), pair(1 - mp.mpf("1e-5"))])
        forward_two(5, [(1.0, -1e-60), (1.0, -1e-64), (1.0, -1e-65)])
        forward_two(1000, [(d, 0.0) for d in (0.55, 0.59, 0.6, 0.605, 0.61, 0.62)])
        # Random double-double arguments.
        for _ in range(24):
            n = max(int(10 ** rng.uniform(0.3, 3.0)), 2)
            forward_two(n, [random_pair(rng, 0.0, 1.0)])
        for _ in range(12):
            n = max(int(10 ** rng.uniform(1.0, 3.3)), 2)
            forward_two(n, [random_pair(rng, 0.0, 2.0 / math.sqrt(n))])
        # The longest term-by-term sum and the shortest quadrature (n = 3000).
        for n in (2999, 3000, 3001, 3002):
            forward_two(n, [pair(mp.mpf("1.3") / mp.sqrt(n))])
        forward_two(10000, [pair(mp.mpf(z) / 100) for z in ("0.05", "0.7", "3")])
        forward_two(10000, low_neighbors(mp.mpf("0.0001")))
        # Large n: the alternating complement up to n d = 200, both sides of
        # that switch, and the quadrature.
        forward_two(10**6, [pair(mp.mpf(k) / 10**6) for k in ("10.5", "1500", "4000")])
        forward_two(10**6, low_neighbors(mp.mpf(200) / 10**6))
        forward_two(10**6, [pair(mp.mpf("0.0003"))])
        forward_two(10**9, [pair(mp.mpf(z) / mp.sqrt(10**9)) for z in ("0.004", "0.3", "1.5")])
        forward_two(10**12, [pair(mp.mpf(z) / mp.sqrt(10**12)) for z in ("0.3", "2")])

        # Where n d > 200 and 2 n d^2 < 0.7 (n > 114285): both boundaries,
        # from both sides, up to the largest n.
        for n in CORNER_N:
            forward_two(n, low_neighbors(mp.mpf(200) / n))
            forward_two(n, low_neighbors(mp.sqrt(mp.mpf("0.35") / n)))

        inverse_p = [(0.5, -(2.0**-60)), (0.5, 0.0), (0.5, 2.0**-60), (1.0, -1e-25), (1e-300, 0.0), (1e-30, 0.0)]
        for n in (2, 3, 57):
            points = inverse_p + [random_pair(rng, 0.0, 1.0) for _ in range(3)]
            for name in ("smirnovi", "smirnovci"):
                result[name] += [(n, p) for p in points]
        for name in ("smirnovi", "smirnovci"):
            result[name] += [(1000, p) for p in [(1e-300, 0.0), (0.5, 0.0), (1e-6, 0.0), (0.999, 0.0)]]
            result[name] += [(10, (5e-324, 0.0)), (1000, (1e-310, 0.0))]
    return result


CORNER_N = (114286, 10**6, 10**9, 10**12, 10**15, 2**63 - 1)


def large_inverse_points():
    """(n, d) at which the inverses of large n are checked."""
    with mp.workprec(400):
        points = [
            (n, float(mp.mpf(z) / mp.sqrt(n)))
            for n, z in ((10000, "1.3"), (10**6, "0.05"), (10**6, "1.1"), (10**9, "0.9"), (10**9, "0.05"))
        ]
        # Just above n d = 200 and just below 2 n d^2 = 0.7.
        for n in CORNER_N:
            points.append((n, float(mp.mpf("200.0001") / n)))
            points.append((n, float(mp.sqrt(mp.mpf("0.3499999") / n))))
    return points


def large_inverse(n, d):
    """The rows (name, n, p, d') with p = f(d) rounded to a pair and d' from
    one Newton step at the rounded probability."""
    values = []
    for bits in (256, 640):
        with mp.workprec(bits):
            values.append(smirnov_large(n, mp.mpf(d)))
    rows = []
    for name, side, sign in (("smirnovi", 0, 1), ("smirnovci", 1, -1)):
        q, slope = values[1][side], sign * values[1][2]
        assert abs(values[0][side] - q) <= q * mp.mpf(2) ** -150, (name, n, d)
        with mp.workprec(640):
            p = pair(q)
            root = mp.mpf(d) + (mp.fadd(*p, exact=True) - q) / slope
        rows.append((name, n, p, pair(root)))
    return rows


def evaluate(job):
    """One independent piece of work: all the functions at one point, or the
    two inverses of one large-n point."""
    kind, names, n, x, em = job
    EM_ENABLED[0] = em
    mp.mp.prec = 256
    if kind == "large-inverse":
        return large_inverse(n, x)
    return [stable(name, n, x) for name in names]


def indexed_evaluate(task):
    i, job = task
    start = time.monotonic()
    value = evaluate(job)
    seconds = time.monotonic() - start
    if seconds > 30:
        print(f"slow: {seconds:.0f}s {job[0]} {job[1]} n={job[2]} x={float(job[3]):g}", flush=True)
    return i, value


def evaluate_all(points, large, workers):
    """`points` is a list of (name, n, x, em); returns the value of each and
    the rows of each large-n inverse point."""
    groups = {}
    for name, n, x, em in points:
        # The three forward functions at one point share the Smirnov sum.
        family = name if name in ("smirnovi", "smirnovci") else "forward-smirnov" if name in TWO else name
        key = (family, n, x._mpf_, em)
        groups.setdefault(key, ([], n, x, em))[0].append(name)
    jobs = [("value", tuple(dict.fromkeys(names)), n, x, em) for names, n, x, em in groups.values()]
    jobs += [("large-inverse", (), n, d, True) for n, d in large]
    # Expensive jobs first, so that no worker is left alone with one at the end.
    order = sorted(range(len(jobs)), key=lambda i: -cost(jobs[i]))
    results = [None] * len(jobs)
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            done = pool.imap_unordered(indexed_evaluate, [(i, jobs[i]) for i in order], chunksize=1)
            for count, (i, value) in enumerate(done):
                results[i] = value
                if count % 500 == 0:
                    print("jobs", count, "/", len(jobs), flush=True)
    else:
        for count, i in enumerate(order):
            results[i] = indexed_evaluate((i, jobs[i]))[1]
            if count % 500 == 0:
                print("jobs", count, "/", len(jobs), flush=True)
    values = {}
    for (kind, names, n, x, em), result in zip(jobs, results):
        if kind == "value":
            for name, value in zip(names, result):
                values[name, n, x._mpf_, em] = value
    return values, results[len(jobs) - len(large) :]


def cost(job):
    """A rough relative cost, for scheduling only."""
    kind, names, n, x, em = job
    inverse = kind == "value" and names[0] in ("smirnovi", "smirnovci")
    if n == "" or n <= EM_ABOVE:
        return 10 if inverse else 1
    if inverse or n * float(x) > ABEL_MAX:
        return 1000
    return 100


def df64_points():
    points = []
    for name, args in df64_cases().items():
        for n, (hi, lo) in args:
            points.append((name, n, mp.fadd(hi, lo, exact=True), hi, lo))
    return points


def scipy_value(name, n, x):
    f = SCIPY[name]
    return float(f(x) if name in ONE else f(n, x))


def table_cases():
    """The binary64 tables and the special values, as (file, name, n, x)."""
    tables = [(f"kolmogorov_{name}.csv", name, n, x) for name, args in cases().items() for n, x in args]
    xs = [-math.inf, -1.0, -0.0, 0.0, math.ulp(0.0), 0.5, 1.0, 2.0, math.inf, math.nan]
    special = [(name, "", x) for name in ONE for x in xs]
    special += [(name, n, x) for name in TWO for n in (-1, 0, 1, 2, 7) for x in xs]
    return tables, special


def generate(workers):
    header = (
        f"# scripts/gen_kolmogorov_reference.py; generated {datetime.date.today()}\n"
        f"# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}; two precisions >=256/640 bits\n"
    )
    tables, special = table_cases()
    wide = df64_points()
    large = large_inverse_points()
    points = [(name, n, mp.mpf(x), False) for _, name, n, x in tables]
    points += [(name, n, mp.mpf(x), False) for name, n, x in special]
    points += [(name, n, x, True) for name, n, x, _, _ in wide]
    values, inverses = evaluate_all(points, large, workers)

    def value_of(name, n, x, em=False):
        return values[name, n, (x if isinstance(x, mp.mpf) else mp.mpf(x))._mpf_, em]

    outputs = {}
    for file, name, n, x in tables:
        rows = outputs.setdefault(file, [header, "# n,x,reference_hi,reference_lo,kink,scipy\n"])
        is_kink = name == "smirnovp" and n != "" and kink(n, x)
        h, l = dd(value_of(name, n, x))
        rows.append(f"{n},{x!r},{h!r},{l!r},{int(is_kink)},{scipy_value(name, n, x)!r}\n")
    rows = [header, "# function,n,x,reference_hi,reference_lo,scipy\n"]
    for name, n, x in special:
        h, l = dd(value_of(name, n, x))
        rows.append(f"{name},{n},{x!r},{h!r},{l!r},{scipy_value(name, n, x)!r}\n")
    outputs["kolmogorov_special_values.csv"] = rows
    rows = [header, "# function,n,x_hi,x_lo,reference_hi,reference_lo\n"]
    for name, n, x, hi, lo in wide:
        h, l = pair(value_of(name, n, x, True))
        rows.append(f"{name},{n},{hi!r},{lo!r},{h!r},{l!r}\n")
    for pairs in inverses:
        for name, n, (hi, lo), (h, l) in pairs:
            rows.append(f"{name},{n},{hi!r},{lo!r},{h!r},{l!r}\n")
    outputs["kolmogorov_df64.csv"] = rows
    return {file: "".join(rows) for file, rows in outputs.items()}


def check(path, text):
    old, new = path.read_text().splitlines(), text.splitlines()
    assert len(old) == len(new), (path, "row count")
    for i, (before, after) in enumerate(zip(old, new)):
        if before.startswith("# scripts/"):
            continue
        if before.startswith("# mpmath"):
            assert before.split(", python")[0] == after.split(", python")[0]
            continue
        if before == after:
            continue
        # The double-double table has no SciPy column.
        assert path.name != "kolmogorov_df64.csv", (path, i + 1, "mathematics")
        a, b = before.split(","), after.split(",")
        # Arbitrary-precision mathematics is platform independent; SciPy
        # runtime parity may drift by a few ulp across platforms.
        assert a[:-1] == b[:-1], (path, i + 1, "inputs or mathematics")
        x, y = float(a[-1]), float(b[-1])
        assert (math.isnan(x) and math.isnan(y)) or abs(x - y) <= 2e-12 * max(abs(x), abs(y)) + 4 * math.ulp(0.0), (
            path,
            i + 1,
            "SciPy drift",
        )


def self_test():
    for bits in (256, 640):
        with mp.workprec(bits):
            eps = mp.mpf(2) ** -(bits - 40)
            # The two theta series agree (Jacobi's imaginary transformation).
            for x in (mp.mpf("0.6"), mp.mpf(1), mp.mpf("1.4")):
                w = mp.sqrt(2 * mp.pi) / x
                cdf = w * mp.nsum(lambda k: mp.exp(-(2 * k - 1) ** 2 * mp.pi**2 / (8 * x**2)), [1, mp.inf])
                sf = 2 * mp.nsum(lambda k: (-1) ** (k - 1) * mp.exp(-2 * k**2 * x**2), [1, mp.inf])
                assert abs(cdf + sf - 1) < eps, x
                got = kolmogorov3(x)
                assert abs(got[0] - sf) < eps and abs(got[1] - cdf) < eps
                assert abs(got[2] - mp.diff(lambda t: kolmogorov3(t)[0], x)) < mp.mpf(2) ** -(bits // 2)
            # Smirnov closed forms: d <= 1/n and d >= 1 - 1/n, n = 1.
            for n in (2, 7, 40):
                d = mp.mpf("0.7") / n
                assert abs(smirnov3(n, d, False)[1] - smirnov3(n, d)[1]) < eps
                assert abs(smirnov3(n, d, False)[2] - smirnov3(n, d)[2]) < eps
                d = 1 - mp.mpf("0.3") / n
                assert abs(smirnov3(n, d, False)[0] - smirnov3(n, d)[0]) < eps
                assert abs(smirnov3(n, d, False)[2] - smirnov3(n, d)[2]) < eps
                for d in (mp.mpf("0.1"), mp.mpf("0.37"), mp.mpf("0.8")):
                    want = mp.diff(lambda t: smirnov3(n, t)[0], d)
                    assert abs(smirnov3(n, d)[2] - want) < mp.mpf(2) ** -(bits // 2), (n, d)
            # The density jumps by exactly 1 at d = 1/n (n = 4, 8: d exact).
            for n in (4, 8):
                d, h = mp.mpf(1) / n, mp.mpf(2) ** -(bits // 2)
                left, right = smirnov3(n, d - h, False)[2], smirnov3(n, d + h, False)[2]
                assert abs(right - left - 1) < mp.mpf(2) ** -(bits // 2 - 16), (n, left, right)
                assert abs(oracle("smirnovp", n, d) - (left + right) / 2) < mp.mpf(2) ** -(bits // 2 - 16)
            # Truncation of the sum: the full sum agrees at n = 3000.
            n, d = 3000, mp.mpf("0.01")
            full = d * mp.fsum(
                mp.binomial(n, j) * (1 - d - mp.mpf(j) / n) ** (n - j) * (d + mp.mpf(j) / n) ** (j - 1)
                for j in range(0, int(n * (1 - d)) + 1)
            )
            assert abs(smirnov3(n, d)[0] - full) < eps * full
            # Smirnov tends to exp(-2 n d^2) (Smirnov 1944): a coarse check.
            assert abs(smirnov3(10**4, mp.mpf("0.01"))[0] / mp.exp(-2) - 1) < mp.mpf("0.02")
    # The Euler-Maclaurin sum against the term-by-term sum.
    for bits in (256, 640):
        with mp.workprec(bits):
            for n, d in ((8000, "0.0009"), (8000, "0.02"), (20000, "0.001")):
                d = mp.mpf(d)
                got, want = smirnov_em(n, d, direct=100), smirnov3(n, d)
                for g, w in ((got[0], want[0]), (got[2], want[2])):
                    assert abs(g - w) <= abs(w) * mp.mpf(2) ** -150, (bits, n, d, g / w - 1)
    # Abel's alternating sum against the term-by-term sum, and against the
    # Euler-Maclaurin sum where no term-by-term sum is possible.
    for bits in (256, 640):
        with mp.workprec(bits):
            for n, t in ((200, "7.5"), (8000, "201")):
                d = mp.mpf(t) / n
                for g, w in zip(smirnov_abel(n, d), smirnov3(n, d)):
                    assert abs(g - w) <= abs(w) * mp.mpf(2) ** -(bits - 80), (bits, n, t, g / w - 1)
    with mp.workprec(256):
        for n, t in ((10**6, 201), (10**6, 591), (10**12, 201), (2**63 - 1, 201)):
            d = mp.mpf(float(mp.mpf(t) / n))
            for g, w in zip(smirnov_em(n, d), smirnov_abel(n, d)):
                assert abs(g - w) <= abs(w) * mp.mpf(2) ** -150, (n, t, g / w - 1)
    print("Theta series, Smirnov closed forms, derivatives, the truncated, Abel and Euler-Maclaurin sums pass at 256/640 bits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        for name, text in generate(args.jobs).items():
            path = DATA / name
            check(path, text) if args.check else path.write_text(text)
