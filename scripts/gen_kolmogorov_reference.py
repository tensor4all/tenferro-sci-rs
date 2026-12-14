# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Kolmogorov/Smirnov mathematical references and separate SciPy 1.16.3 parity.

uv run scripts/gen_kolmogorov_reference.py [--check | --self-test]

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
"""

import argparse
import csv
import datetime
import math
from pathlib import Path
import platform
import random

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
    sf, cdf, dsf = smirnov3(n, x)
    return {"smirnov": sf, "smirnovc": cdf, "smirnovp": dsf}[name]


def stable(name, n, x):
    values = []
    for bits in (256, 640):
        with mp.workprec(bits):
            values.append(oracle(name, n, mp.mpf(x)))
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


def scipy_value(name, n, x):
    f = SCIPY[name]
    return float(f(x) if name in ONE else f(n, x))


def generate():
    header = (
        f"# scripts/gen_kolmogorov_reference.py; generated {datetime.date.today()}\n"
        f"# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}; two precisions >=256/640 bits\n"
    )
    outputs = {}
    for name, args in cases().items():
        rows = [header, "# n,x,reference_hi,reference_lo,kink,scipy\n"]
        for i, (n, x) in enumerate(args):
            if i % 100 == 0:
                print(name, i, "/", len(args), flush=True)
            is_kink = name == "smirnovp" and n != "" and kink(n, x)
            value = stable(name, n, x)
            h, l = dd(value)
            rows.append(f"{n},{x!r},{h!r},{l!r},{int(is_kink)},{scipy_value(name, n, x)!r}\n")
        outputs[f"kolmogorov_{name}.csv"] = "".join(rows)
    rows = [header, "# function,n,x,reference_hi,reference_lo,scipy\n"]
    xs = [-math.inf, -1.0, -0.0, 0.0, math.ulp(0.0), 0.5, 1.0, 2.0, math.inf, math.nan]
    for name in ONE:
        for x in xs:
            h, l = dd(stable(name, "", x))
            rows.append(f"{name},,{x!r},{h!r},{l!r},{scipy_value(name, '', x)!r}\n")
    for name in TWO:
        for n in (-1, 0, 1, 2, 7):
            for x in xs:
                h, l = dd(stable(name, n, x))
                rows.append(f"{name},{n},{x!r},{h!r},{l!r},{scipy_value(name, n, x)!r}\n")
    outputs["kolmogorov_special_values.csv"] = "".join(rows)
    return outputs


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
    print("Theta series, Smirnov closed forms, derivatives and the truncated sum pass at 256/640 bits.")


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
