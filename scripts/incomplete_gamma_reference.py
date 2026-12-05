"""Independent mpmath oracles for the incomplete-gamma slice of #14.

Used by gen_specials_reference.py and import_xsref.py. Inverses solve in log(x)
with a SciPy seed, but every accepted result is independently refined and
checked in mpmath; SciPy values are never used as reference values.
"""

from fractions import Fraction as F
from functools import lru_cache
import mpmath as mp
import scipy.special as sc


@lru_cache(maxsize=1)
def density_coefficients():
    """Independent saddle-density expansion of the defining integral.

    In t=a+sqrt(a)*u, expand exp[a(log1p(u/sqrt(a))-u/sqrt(a))
    -log1p(u/sqrt(a))-StirlingCorrection(a)] after removing exp(-u^2/2).
    E'=D'E gives exact polynomial coefficients. This does not use Temme's
    eta transformation, recurrence, or coefficient table.
    """
    nmax = 60
    ds = [{}]
    for n in range(1, nmax + 1):
        d = {n + 2: F((-1) ** (n + 1), n + 2), n: F((-1) ** n, n)}
        if n % 4 == 2:
            k = (n + 2) // 4
            b = mp.bernfrac(2 * k)
            d[0] = -F(int(b[0]), int(b[1])) / (2 * k * (2 * k - 1))
        ds.append(d)
    es = [{0: F(1)}]
    for n in range(1, nmax + 1):
        e = {}
        for k in range(1, n + 1):
            for i, di in ds[k].items():
                for j, ej in es[n - k].items():
                    e[i + j] = e.get(i + j, F(0)) + k * di * ej / n
        es.append({i: v for i, v in e.items() if v})
    return es


def density_integral(a, x, upper):
    z = (x - a) / mp.sqrt(a)
    # At a>=1e9 the 60-term density expansion also resolves the far tails
    # through |z|=40; checked against positive Poisson sums in gen_poisson_reference.py.
    if abs(z) > (40 if a >= 1e9 else 10):
        return None
    u = abs(z)
    moments = [mp.erfc(u / mp.sqrt(2)) / 2, mp.exp(-u * u / 2) / mp.sqrt(2 * mp.pi)]
    for n in range(2, 181):
        moments.append(u ** (n - 1) * moments[1] + (n - 1) * moments[n - 2])
    power = mp.mpf(1)
    total = mp.mpf(0)
    for n, row in enumerate(density_coefficients()):
        term = (
            mp.fsum(
                [
                    mp.mpf(v.numerator)
                    / v.denominator
                    * moments[i]
                    * (-1 if z < 0 and i % 2 else 1)
                    for i, v in row.items()
                ]
            )
            * power
        )
        total += term
        power /= mp.sqrt(a)
    return total if (z >= 0) == upper else 1 - total


def gamma_ratio(a, x, upper=False):
    if a < 0 or x < 0 or (a == 0 and x == 0):
        return mp.nan
    if a == 0:
        return mp.mpf(0 if upper else 1)
    if x == 0:
        return mp.mpf(1 if upper else 0)
    # Chernoff's bound exp[-a (x/a - 1 - log(x/a))] bounds the small
    # tail. Only return an exact floating zero when the bound is < 2^-1200.
    if x != a:
        exponent = a * (mp.log(x / a) + 1 - x / a)
        if exponent < -1200 * mp.log(2):
            return mp.mpf(int((x < a) == upper))
    if a >= 1e6:
        value = density_integral(a, x, upper)
        if value is not None:
            return value
    if a > 1e6:
        # Independent standardized integral (DLMF 8.2.1/8.2.2), with no
        # Temme coefficients shared with Rust. For huge shape use u=(t-a)/sqrt(a).
        # log1p expansion retains the Gaussian exponent at a=1e300.
        sa = mp.sqrt(a)
        z = (x - a) / sa
        correction = mp.fsum(
            [
                mp.bernoulli(2 * k) / (2 * k * (2 * k - 1) * a ** (2 * k - 1))
                for k in range(1, 15)
            ]
        )

        def log_density(u):
            s = u / sa
            lmx = (
                mp.fsum([(-1) ** (n + 1) * s**n / n for n in range(2, 20)])
                if abs(s) < mp.mpf("1e-10")
                else mp.log1p(s) - s
            )
            return a * lmx - mp.log1p(s) - mp.log(2 * mp.pi) / 2 - correction

        # Integrate the smaller tail after scaling its peak to one. An
        # unscaled integral below mp.eps can falsely appear stable at two
        # precisions because quadrature stops at its first degree.
        direction = 1 if z >= 0 else -1
        scale = max(mp.mpf(1), abs(z))
        base = log_density(z)
        bound = min(mp.mpf(256), (sa + z) * scale / 2) if direction < 0 else mp.mpf(256)
        points = (
            [mp.mpf(0)]
            + [mp.mpf(t) for t in (1, 2, 4, 8, 16, 32, 64, 128) if t < bound]
            + [bound]
        )
        value = (
            mp.exp(base)
            / scale
            * mp.quad(
                lambda v: mp.exp(log_density(z + direction * v / scale) - base), points
            )
        )
        return value if (z >= 0) == upper else 1 - value
    return (
        mp.gammainc(a, x, mp.inf, regularized=True)
        if upper
        else mp.gammainc(a, 0, x, regularized=True)
    )


def gamma_inverse(a, p, upper=False, *, target_bits=None):
    if a < 0 or not 0 <= p <= 1:
        return mp.nan
    if p == 0:
        return mp.inf if upper else mp.mpf(0)
    if p == 1:
        return mp.mpf(0) if upper else mp.inf
    if a == 0:
        return mp.nan
    if p > mp.mpf(".5"):
        return gamma_inverse(a, 1 - p, not upper, target_bits=target_bits)
    seed = float((sc.gammainccinv if upper else sc.gammaincinv)(float(a), float(p)))
    if not seed > 0 or not mp.isfinite(seed):
        # In a tiny lower tail x^a/Gamma(a+1) gives a logarithmic seed.
        z = (
            (mp.log1p(-p) + mp.loggamma(a + 1)) / a
            if upper and a < 1
            else (
                (mp.log(p) + mp.loggamma(a + 1)) / a
                if not upper
                else mp.log(max(a, -mp.log(p)))
            )
        )
    else:
        z = mp.log(seed)
    # For such small x, the O(x) correction to the leading inverse cannot
    # change its rounded zero; avoid asking mpmath to form exp(-1e300).
    if z < -800:
        return mp.mpf(0)
    for _ in range(80):
        x = mp.exp(z)
        value = gamma_ratio(a, x, upper)
        fac = mp.exp(a * z - x - mp.loggamma(a))
        step = mp.log(value / p) * value / fac if value > 0 else mp.mpf(-1)
        if upper:
            step = -step
        step = max(mp.mpf(-2), min(mp.mpf(2), step))
        z -= step
        if abs(step) < mp.mpf(2) ** (
            -min(target_bits or mp.mp.prec - 20, mp.mp.prec - 20)
        ):
            return mp.exp(z)
    raise RuntimeError(f"gamma inverse failed: {a}, {p}, {upper}")


def self_test():
    """Check large-shape Poisson sums and tiny-x defining-integral bounds.

    This independent identity has only positive terms and requires neither
    numerical quadrature nor a uniform asymptotic expansion.
    """
    for prec in (256, 640):
        with mp.workprec(prec):
            for n, x in ((1000000, 1000000), (1000000, 1003000), (8926258, 9019319)):
                x = mp.mpf(x)
                a = mp.mpf(n)
                term = total = mp.mpf(1)
                for j in range(1, n):
                    term *= (a - j) / x
                    total += term
                    if term < total * mp.mpf(2) ** -230:
                        break
                expected = mp.exp((a - 1) * mp.log(x) - x - mp.loggamma(a)) * total
                actual = gamma_ratio(a, x, True)
                assert abs(actual / expected - 1) < mp.mpf(2) ** -160, (
                    prec,
                    n,
                    x,
                    actual,
                    expected,
                )
    for prec in (256, 640):
        with mp.workprec(prec):
            for n, x in ((1000000, 995000), (100000000, 99900000)):
                x, a = mp.mpf(x), mp.mpf(n)
                term = total = mp.mpf(1)
                for j in range(1, 2000000):
                    ratio = x / (a + j)
                    term *= ratio
                    total += term
                    # The remaining positive tail is bounded by the geometric
                    # series with this decreasing ratio; no cancellation.
                    if term * ratio / (1 - ratio) < total * mp.mpf(2) ** -200:
                        break
                else:
                    raise RuntimeError("Poisson lower-tail oracle did not converge")
                expected = mp.exp(a * mp.log(x) - x - mp.loggamma(a + 1)) * total
                actual = gamma_ratio(a, x)
                assert abs(actual / expected - 1) < mp.mpf(2) ** -160, (
                    prec,
                    n,
                    x,
                    actual,
                    expected,
                )
    for prec in (256, 640):
        with mp.workprec(prec):
            for a, x in ((0.09, 1e-300), (0.05, 1e-100), (0.01, 1e-200)):
                a, x = mp.mpf(a), mp.mpf(x)
                leading = mp.exp(a * mp.log(x) - mp.loggamma(a + 1))
                # e^-x <= P / (x^a/Gamma(a+1)) <= 1 by the defining
                # integral. Here x is far below the comparison precision.
                assert abs(gamma_ratio(a, x) / leading - 1) < mp.mpf(2) ** -160
            for a, p in ((0.09, 1e-27), (0.05, 1e-5)):
                a, p = mp.mpf(a), mp.mpf(p)
                leading = mp.exp((mp.log(p) + mp.loggamma(a + 1)) / a)
                assert abs(gamma_inverse(a, p) / leading - 1) < mp.mpf(2) ** -160
    print(
        "incomplete-gamma oracle: Poisson sums and tiny-x integral bounds agree at 256/640 bits"
    )


def record_cases(source, name, cases):
    """Pin the requested input bits before any reference evaluation can skip one.

    FNV-1a is a portable case fingerprint, not a numerical-value checksum.
    Separate fingerprints cover every Df64 pair and the applicable f64 subset.
    """
    import math
    import struct
    from pathlib import Path

    def fingerprint(rows):
        value = 0xCBF29CE484222325
        for row in rows:
            for pair in row:
                for word in pair:
                    word = float("nan") if math.isnan(word) else word
                    for byte in struct.pack(">d", word):
                        value = ((value ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
        return f"{value:016x}"

    path = (
        Path(__file__).resolve().parents[1]
        / "crates/tsci-specials/tests/data/incomplete_gamma_cases.csv"
    )
    records = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            fields = line.split(",")
            records[(fields[0], fields[1])] = fields
    f64_cases = [row for row in cases if all(lo == 0 for hi, lo in row)]
    records[(source, name)] = [
        source,
        name,
        str(len(cases)),
        fingerprint(cases),
        str(len(f64_cases)),
        fingerprint(f64_cases),
    ]
    text = "# Requested case fingerprints from the generators, before oracle evaluation.\n# source,function,all_count,all_fnv64,f64_count,f64_fnv64 (big-endian input bits, hi then lo)\n"
    path.write_text(
        text + "".join(",".join(records[key]) + "\n" for key in sorted(records))
    )


if __name__ == "__main__":
    self_test()
