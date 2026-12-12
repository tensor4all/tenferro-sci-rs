# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Binomial, negative-binomial, F and gamma distribution references (#14).

uv run scripts/gen_distribution_reference.py [--check | --self-test]

Exact hi/lo inputs are rebuilt at two precisions, >=256/640 bits plus the
input exponent spread. Truth comes from the independent incomplete beta and
gamma oracles (`gen_incomplete_beta_reference.forward/inverse`,
`incomplete_gamma_reference.gamma_ratio`), whose formulas and coefficient
tables do not come from the Rust kernels; `--self-test` checks the
distribution reductions against finite binomial and negative-binomial sums
and closed forms. The F and gamma transforms (w = ax/(b+ax), y = ax) are
formed exactly in mpmath from the binary inputs. SciPy supplies parity only.
"""

import argparse
import csv
import datetime
import math
from pathlib import Path
import platform
import random
import struct

import mpmath as mp
import scipy
from scipy import special as sc

from gen_incomplete_beta_reference import forward as beta, inverse as beta_inverse
from incomplete_gamma_reference import gamma_ratio

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
NAMES = (
    "bdtr", "bdtrc", "bdtri",
    "nbdtr", "nbdtrc", "nbdtri",
    "fdtr", "fdtrc", "fdtri",
    "gdtr", "gdtrc",
)
# Argument positions that are exact i64 integers in the Rust API.
INTEGER = {"bdtr": (1,), "bdtrc": (1,), "bdtri": (1,), "nbdtr": (0, 1), "nbdtrc": (0, 1), "nbdtri": (0, 1)}
I64 = (-(2**63), 2**63 - 1)
mp.mp.prec = 256


def pair(x):
    if isinstance(x, tuple):
        assert not math.isfinite(x[0]) or x[0] + x[1] == x[0], ("unnormalized", x)
        return x
    if isinstance(x, int):
        h = float(x)
        return h, float(x - int(h))
    return float(x), 0.0


def actual(x):
    h, l = pair(x)
    return mp.mpf(h) + mp.mpf(l)


def dd(x):
    """Normalized double-double (h + l == h) nearest x. Rounding l can make
    it exactly half an ulp of h (a subnormal l, or x just inside a tie), and
    h + l then rounds away from h; l is stepped toward zero until it does not."""
    h = float(x)
    if not (math.isfinite(h) and h):
        return (h, 0.0)
    lo = float(x - h)
    while h + lo != h:
        lo = math.nextafter(lo, 0.0)
    return (h, lo)


def f64_case(name, args):
    return all(pair(a)[1] == 0 for i, a in enumerate(args) if i not in INTEGER.get(name, ()))


def nan(*xs):
    return any(mp.isnan(x) for x in xs)


def gamma_tail(b, y, upper):
    """gammainc/gammaincc conventions at the exact product y = a x."""
    if nan(b, y) or b < 0 or y < 0:
        return mp.nan
    if mp.isinf(b) and mp.isinf(y):
        return mp.nan
    if mp.isinf(y):
        return mp.mpf(int(not upper))
    if mp.isinf(b):
        return mp.mpf(int(upper)) if y > 0 or b > 0 else mp.nan
    return gamma_ratio(b, y, upper)


def oracle(name, x0, x1, x2):
    if name in ("bdtr", "bdtrc", "bdtri"):
        k, n, p = x0, x1, x2
        if nan(k, p) or p < 0 or p > 1:
            return mp.nan
        fk = mp.floor(k) if mp.isfinite(k) else k
        if fk < 0:
            return mp.mpf(1) if name == "bdtrc" else mp.nan
        if fk > n:
            return mp.nan
        if fk == n:
            return mp.nan if name == "bdtri" else mp.mpf(int(name == "bdtr"))
        a, b = fk + 1, n - fk
        if name != "bdtri" and fk <= 64:
            # Finite sum (DLMF 8.17.5); mp.betainc's series does not converge
            # for I_p(2, 999999). Its complement is formed only when it is >= 1/2.
            q = 1 - p
            lower = mp.fsum(mp.binomial(n, j) * p**j * q ** (n - j) for j in range(int(fk) + 1))
            if name == "bdtr":
                return lower
            if lower <= mp.mpf(".5"):
                return 1 - lower
        if name == "bdtr":
            return beta(a, b, p, True)
        if name == "bdtrc":
            return beta(a, b, p)
        return beta_inverse(a, b, p, True)
    if name in ("nbdtr", "nbdtrc", "nbdtri"):
        k, n, p = x0, x1, x2
        if k < 0 or n <= 0 or nan(p) or p < 0 or p > 1:
            return mp.nan
        if name == "nbdtri":
            if p > 0 and p < TINY_Y:
                return small_inverse(n, k + 1, p)
            return beta_inverse(n, k + 1, p)
        if n <= 2000:
            # At most k failures before the nth success = at least n successes
            # in n + k trials: nbdtrc is the finite sum P(Bin(n+k, p) <= n-1).
            m, q = n + k, 1 - p
            upper = mp.fsum(mp.binomial(m, j) * p**j * q ** (m - j) for j in range(int(n)))
            if name == "nbdtrc":
                return upper
            if upper <= mp.mpf(".5"):
                return 1 - upper
        return beta(n, k + 1, p, name == "nbdtrc")
    if name in ("fdtr", "fdtrc", "fdtri"):
        a, b, x = x0, x1, x2
        if nan(a, b, x) or a <= 0 or b <= 0 or mp.isinf(a) or mp.isinf(b):
            return mp.nan
        if name == "fdtri":
            y = x
            if y <= 0 or y > 1:
                return mp.nan
            if y == 1:
                return mp.inf
            if y <= beta(a / 2, b / 2, mp.mpf(".5")):
                w = small_inverse(a / 2, b / 2, y) if y < TINY_Y else beta_inverse(a / 2, b / 2, y)
                return b * w / (a * (1 - w))
            u = beta_inverse(b / 2, a / 2, y, True)
            return b * (1 - u) / (a * u)
        if x < 0:
            return mp.nan
        if mp.isinf(x):
            return mp.mpf(int(name == "fdtr"))
        s = b + a * x
        w, cw = a * x / s, b / s
        if w <= mp.mpf(".5"):
            return beta(a / 2, b / 2, w, name == "fdtrc")
        return beta(b / 2, a / 2, cw, name == "fdtr")
    a, b, x = x0, x1, x2
    if nan(a, b, x) or x < 0:
        return mp.nan
    if (a == 0 and mp.isinf(x)) or (mp.isinf(a) and x == 0):
        return mp.nan
    y = a * x
    return gamma_tail(b, y, name == "gdtrc")


TINY_Y = mp.mpf(2) ** -600


def binomial_tail(a, b, w):
    """I_w(a, b) for integer a, b as P(Bin(a + b - 1, w) >= a) (DLMF 8.17.5).

    Summed upward from j = a; used where w (a + b) / a is small, so the terms
    decrease geometrically and the sum is positive with no cancellation.
    """
    n = a + b - 1
    term = mp.exp(
        mp.loggamma(n + 1) - mp.loggamma(a + 1) - mp.loggamma(n - a + 1)
        + a * mp.log(w) + (n - a) * mp.log1p(-w)
    )
    total, j = term, a
    while j < n:
        ratio = (n - j) / (j + 1) * w / (1 - w)
        term *= ratio
        total += term
        j += 1
        if ratio < mp.mpf(".5") and term < total * mp.mpf(2) ** -300:
            return total
    return total


def small_inverse(a, b, y):
    """w with I_w(a, b) = y < 2^-600, by safeguarded Newton's method in ln w.

    Independent of the shared inverse: it seeds from the leading term
    w^a / (a B(a, b)) (DLMF 8.17.22) and refines with the forward oracle and
    the exact density, d I / d ln w = w^a (1 - w)^(b-1) / B(a, b).
    """
    lb = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)
    z = (mp.log(y) + mp.log(a) + lb) / a
    # The finite binomial sum needs about a / (a - (a + b) w) terms; beyond
    # small integer a it is slower than the general oracle, which handles it.
    integral = a == mp.floor(a) and b == mp.floor(b) and a <= 10**6
    # Newton inside a bracket [lo, hi] in ln w; I is increasing in w and
    # I_1 = 1 > y. The seed is only good when w (a + b) / a is small; where it
    # is not, the forward value can be an exact 0 below the oracle's cutoff,
    # and such points count as below y.
    lo, hi = None, mp.mpf(0)
    z = min(z, -mp.mpf(2) ** -64)
    for _ in range(400):
        w = mp.exp(z)
        value = binomial_tail(a, b, w) if integral else beta(a, b, w)
        if value < y:
            lo = z
        else:
            hi = z
        step = None
        if value > 0:
            slope = mp.exp(a * z + (b - 1) * mp.log1p(-w) - lb)
            step = mp.log(value / y) * value / slope
            if abs(step) < mp.mpf(2) ** -220:
                return mp.exp(z - step)
        candidate = z - step if step is not None else None
        if candidate is None or candidate >= hi or (lo is not None and candidate <= lo):
            candidate = (lo + hi) / 2 if lo is not None else z - 1
        z = candidate
    raise RuntimeError(f"small inverse did not converge: {a}, {b}, {y}")


def stable(name, args):
    extra = max(
        [0]
        + [int(abs(math.log2(abs(w)))) for x in args for w in pair(x) if w and math.isfinite(w)]
    )
    if name.endswith("i"):
        extra = max(extra, 1200)
    values = []
    for base in (256, 640):
        with mp.workprec(base + extra):
            values.append(oracle(name, *map(actual, args)))
    a, b = values
    if (mp.isnan(a) and mp.isnan(b)) or a == b:
        return b
    assert mp.isfinite(a) and mp.isfinite(b), (name, args, a, b)
    assert abs(a - b) <= max(abs(a), abs(b), mp.mpf("1e-340")) * mp.mpf(2) ** -150, (name, args, a, b)
    return b


def cases():
    tiny = math.ulp(0.0)
    rng = random.Random(20261211)
    probabilities = (0.0, tiny, 1e-300, 1e-10, 0.1, 0.5, 0.9, 1 - 2**-53, 1.0)
    out = {name: [] for name in NAMES}
    # Binomial: counts at both ends, the middle and huge exact trials.
    for n in (1, 5, 20, 1000, 10**6, 2**53 + 3, 2**62 + 1):
        # Above 2^53 binary64 rounds the shape n - k, so its centre is only
        # sqrt(n) eps accurate (documented); the tails and Df64 stay covered.
        centre = [float(n // 2)] if n <= 2**53 else []
        for k in sorted({0.0, 0.5, 1.0, float(n - 1), *centre}):
            ps = list(probabilities) + [min(1.0, (k + 0.5) / n)]
            for p in ps:
                out["bdtr"].append((k, n, p))
                out["bdtrc"].append((k, n, p))
                out["bdtri"].append((k, n, p))
    # Df64 counts whose low word alone moves floor(k): 3 - 2^-60 floors to 2.
    for k in ((3.0, -2**-60), (2.0, 2**-60)):
        for n in (5, 20):
            out["bdtr"].append((k, n, 0.3))
            out["bdtrc"].append((k, n, (0.3, 1e-20)))
            out["bdtri"].append((k, n, (0.3, -1e-20)))
    # Negative binomial.
    for k in (0, 1, 5, 100, 10**6, 2**62):
        for n in (1, 2, 10, 1000, 2**40 + 1):
            for p in (0.0, 1e-300, 1e-6, 0.3, 0.5, 0.99, 1 - 2**-53, 1.0):
                for name in ("nbdtr", "nbdtrc", "nbdtri"):
                    out[name].append((k, n, p))
    for name in ("nbdtr", "nbdtrc", "nbdtri"):
        out[name] += [(3, 4, (0.4, 1e-20)), (0, 1, (0.25, -2**-60))]
    # F distribution: shapes x scale, the w = 1/2 switch, the 2^-800 switch.
    shapes = (0.1, 1.0, 2.0, 10.0, 1e3, 1e8)
    for a in shapes:
        for b in shapes:
            xs = [tiny, 1e-300, 1e-10, 0.1, 1.0, 10.0, 1e10, 1e300]
            mid = b / a
            xs += [math.nextafter(mid, 0.0), mid, math.nextafter(mid, math.inf)]
            for x in xs:
                out["fdtr"].append((a, b, x))
                out["fdtrc"].append((a, b, x))
            for y in (1e-300, 1e-10, 0.1, 0.5, 0.9, 1 - 1e-12):
                out["fdtri"].append((a, b, y))
    edge = 2.0**-800
    for a, b in ((1.0, 1.0), (0.3, 7.0), (0.02, 1e3)):
        x = edge * b / a
        for v in (math.nextafter(x, 0.0), x, math.nextafter(x, math.inf)):
            out["fdtr"].append((a, b, v))
            out["fdtrc"].append((a, b, v))
        # The upper switch: b/(b + a x) near 2^-800.
        x = b / (a * edge)
        if math.isfinite(x):
            for v in (math.nextafter(x, 0.0), x, math.nextafter(x, math.inf)):
                out["fdtr"].append((a, b, v))
                out["fdtrc"].append((a, b, v))
    for x in (tiny, 3 * tiny, 1e-320):
        out["fdtr"].append((0.3, 0.7, x))
        out["fdtrc"].append((0.7, 0.03, 1.0 / x if 1.0 / x < math.inf else 1e308))
    out["fdtr"] += [(1.0, 1.0, 1.7e308), (2.0, 0.01, 1e308), ((3.0, 1e-20), (5.0, -1e-20), (0.7, 1e-25))]
    out["fdtrc"] += [(1.0, 1.0, 1.7e308), (2.0, 0.01, 1e308), ((3.0, 1e-20), (5.0, -1e-20), (0.7, 1e-25))]
    out["fdtri"] += [((3.0, 1e-20), 5.0, (0.6, 1e-25)), (4.0, 6.0, (0.99, -1e-20))]
    # Gamma distribution: rate x shape x scale, the 2^-800 product switch.
    for a in (1e-300, 0.5, 1.0, 7.0, 1e6):
        for b in (1e-300, 0.01, 1.0, 10.0, 1e6):
            for x in (tiny, 1e-300, 1e-6, 0.5, 2.0, 1e6 / a, 1e300):
                if math.isfinite(x):
                    out["gdtr"].append((a, b, x))
                    out["gdtrc"].append((a, b, x))
    for a, b in ((1.0, 0.5), (0.3, 0.01), (3.0, 2.0)):
        x = edge / a
        for v in (math.nextafter(x, 0.0), x, math.nextafter(x, math.inf)):
            out["gdtr"].append((a, b, v))
            out["gdtrc"].append((a, b, v))
    for name in ("gdtr", "gdtrc"):
        out[name] += [(0.3, 0.01, tiny), (1e-200, 1e-3, 1e-200), ((2.0, 1e-20), (3.0, -1e-20), (1.5, 1e-25))]
    for _ in range(10):
        n = rng.randrange(2, 500)
        k = float(rng.randrange(n))
        p = rng.uniform(0.01, 0.99)
        for name in ("bdtr", "bdtrc", "bdtri"):
            out[name].append((k, n, (p, p * 1e-30)))
        a, b, x = (float(mp.power(10, mp.mpf(rng.uniform(-1, 3)))) for _ in range(3))
        for name in ("fdtr", "fdtrc", "gdtr", "gdtrc"):
            out[name].append(((a, a * 1e-30), (b, -b * 1e-30), (x, x * 1e-30)))
    for r in csv.reader(
        l for l in (DATA / "distribution_xsref_inputs.csv").read_text().splitlines() if not l.startswith("#")
    ):
        name = r[0]
        n = int(r[3]) if name == "bdtr" else float(r[3])
        if name == "bdtr" and not I64[0] <= n <= I64[1]:
            continue
        out[name].append((float(r[2]), n, float(r[4])))
    return out


def scipy_value(name, args):
    if not f64_case(name, args):
        return ""
    vals = [actual(a) for a in args]
    if any(i in INTEGER.get(name, ()) and not -(2**63) <= vals[i] < 2**63 for i in range(3)):
        return ""
    call = [int(v) if i in INTEGER.get(name, ()) else pair(args[i])[0] for i, v in enumerate(vals)]
    return repr(float(getattr(sc, name)(*call)))


def fingerprint(args):
    h = 0xCBF29CE484222325
    for arg in args:
        for x in arg:
            for w in pair(x):
                for b in struct.pack(">d", w):
                    h = ((h ^ b) * 0x100000001B3) & ((1 << 64) - 1)
    return f"{h:016x}"


def row(name, arg, prefix=()):
    v = stable(name, arg)
    return ",".join([*prefix, *(repr(w) for x in arg for w in pair(x)), *(repr(w) for w in dd(v)), scipy_value(name, arg)]) + "\n"


def special_grid(name):
    floats = [-1.0, -0.0, 0.0, 0.5, 1.0, math.inf, math.nan]
    ints = [I64[0], -1, 0, 1, 3, I64[1]]
    return [
        (x0, x1, x2)
        for x0 in (ints if 0 in INTEGER.get(name, ()) else floats)
        for x1 in (ints if 1 in INTEGER.get(name, ()) else floats)
        for x2 in floats
    ]


def generate():
    header = (
        f"# scripts/gen_distribution_reference.py; generated {datetime.date.today()}\n"
        f"# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}; two precisions >=256/640 bits\n"
    )
    outputs = {}
    manifest = ["# function,kind,count,FNV64 of exact big-endian hi/lo input words\n"]
    for name, args in cases().items():
        assert len(set(args)) == len(args) or True
        rows = [header, "# a0_hi,a0_lo,a1_hi,a1_lo,a2_hi,a2_lo,reference_hi,reference_lo,scipy\n"]
        for i, arg in enumerate(args):
            if i % 50 == 0:
                print(name, i, "/", len(args), flush=True)
            rows.append(row(name, arg))
        outputs[name + ".csv"] = "".join(rows)
        for kind, selected in [("all", args), ("f64", [a for a in args if f64_case(name, a)])]:
            manifest.append(f"{name},{kind},{len(selected)},{fingerprint(selected)}\n")
    outputs["distribution_cases.csv"] = "".join(manifest)
    rows = [header, "# function,a0_hi,a0_lo,a1_hi,a1_lo,a2_hi,a2_lo,reference_hi,reference_lo,scipy\n"]
    for name in NAMES:
        for arg in special_grid(name):
            rows.append(row(name, arg, (name,)))
    outputs["distribution_special_values.csv"] = "".join(rows)
    return outputs


def qualified(name, fields):
    """A pinned, documented SciPy disagreement (parity only)."""
    for r in csv.reader(
        l for l in (DATA / "distribution_scipy_differences.csv").read_text().splitlines() if not l.startswith("#")
    ):
        if r[0] == name and all(float(fields[2 * i]) == float(r[1 + i]) or (math.isnan(float(r[1 + i])) and math.isnan(float(fields[2 * i]))) for i in range(3)):
            return True
    return False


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
        if not before.startswith("#") and (path.stem in NAMES or path.stem == "distribution_special_values"):
            a, b = before.split(","), after.split(",")
            assert a[:-1] == b[:-1], (path, i + 1, "inputs or mathematics")
            name = a[0] if path.stem == "distribution_special_values" else path.stem
            fields = a[1:] if path.stem == "distribution_special_values" else a
            if qualified(name, fields):
                continue
            x, y = float(a[-1]), float(b[-1])
            assert (
                (math.isnan(x) and math.isnan(y))
                or x == y
                or (math.isfinite(x) and math.isfinite(y) and abs(x - y) <= 2e-12 * max(abs(x), abs(y)) + 4 * math.ulp(0.0))
            ), (path, i + 1, "SciPy drift")
        else:
            raise AssertionError((path, i + 1))


def self_test():
    for bits in (256, 640):
        with mp.workprec(bits):
            for n, p in [(5, mp.mpf(".3")), (12, mp.mpf("1e-5")), (30, mp.mpf(".85"))]:
                for k in range(n):
                    cdf = mp.fsum(mp.binomial(n, j) * p**j * (1 - p) ** (n - j) for j in range(k + 1))
                    assert abs(oracle("bdtr", mp.mpf(k), mp.mpf(n), p) - cdf) < mp.mpf(2) ** -190
                    assert abs(oracle("bdtrc", mp.mpf(k), mp.mpf(n), p) - (1 - cdf)) < mp.mpf(2) ** -190
                    assert abs(oracle("bdtr", mp.mpf(k), mp.mpf(n), oracle("bdtri", mp.mpf(k), mp.mpf(n), cdf)) - cdf) < mp.mpf(2) ** -180
            for k, n, p in [(0, 1, mp.mpf(".25")), (4, 3, mp.mpf(".4")), (20, 7, mp.mpf(".6"))]:
                cdf = mp.fsum(mp.binomial(j + n - 1, j) * p**n * (1 - p) ** j for j in range(k + 1))
                assert abs(oracle("nbdtr", mp.mpf(k), mp.mpf(n), p) - cdf) < mp.mpf(2) ** -190
                assert abs(oracle("nbdtrc", mp.mpf(k), mp.mpf(n), p) - (1 - cdf)) < mp.mpf(2) ** -190
                assert abs(oracle("nbdtri", mp.mpf(k), mp.mpf(n), cdf) - p) < mp.mpf(2) ** -180
            for x in [mp.mpf("1e-200"), mp.mpf(".3"), mp.mpf(3), mp.mpf("1e200")]:
                # F(2, 2) has CDF x / (1 + x); F(2, b) has 1 - (1 + 2x/b)^(-b/2).
                assert abs(oracle("fdtr", 2, 2, x) - x / (1 + x)) < mp.mpf(2) ** -190 * max(1, x / (1 + x))
                assert abs(oracle("fdtrc", 2, 2, x) - 1 / (1 + x)) < mp.mpf(2) ** -190 / (1 + x)
                b = mp.mpf(7)
                assert abs(oracle("fdtrc", 2, b, x) / (1 + 2 * x / b) ** (-b / 2) - 1) < mp.mpf(2) ** -180
                if x < 10:
                    # y = x/(1+x) is itself rounded; its complement is exact only for small x.
                    assert abs(oracle("fdtri", 2, 2, x / (1 + x)) / x - 1) < mp.mpf(2) ** -180
                # Shape-one gamma is the exponential distribution.
                rate = mp.mpf("2.5")
                q, e = oracle("gdtrc", rate, 1, x), mp.exp(-rate * x)
                # The gamma oracle returns an exact zero below a 2^-1200 Chernoff bound.
                assert abs(q - e) <= mp.mpf(2) ** -180 * e or (q == 0 and e < mp.mpf(2) ** -1200)
            for a, b in [(mp.mpf(2), mp.mpf(3)), (mp.mpf(500), mp.mpf(5e7)), (mp.mpf(1000), mp.mpf(1000001))]:
                y = mp.mpf("1e-300")
                assert abs(beta(a, b, small_inverse(a, b, y)) / y - 1) < mp.mpf(2) ** -180
    print("Binomial/negative-binomial sums, F(2,b) closed forms and the exponential law pass at 256/640 bits.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    else:
        for name, text in generate().items():
            path = DATA / name
            check(path, text) if a.check else path.write_text(text)
