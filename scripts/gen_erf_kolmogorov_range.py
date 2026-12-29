# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "python-flint==0.9.0"]
# ///
"""Generate or check the reference values at the ends of the f64 range (#355): the complex error
functions where one component overflows or an exponential overflows before the result does, and
the densities of the Kolmogorov and Smirnov distributions where they are subnormal.

Run ``uv run scripts/gen_erf_kolmogorov_range.py`` to write
``crates/tsci-specials/tests/data/erf_kolmogorov_range.csv``, ``--check`` to compare it with
regenerated values.

- Error functions: Arb (python-flint) at 2700 bits, with its rigorous error bound below 2^-200
  relative in each component; for |z| > 1000 the asymptotic series in Arb arithmetic.
- Kolmogorov: the two series of the distribution (``exp(-2 k^2 x^2)`` and
  ``exp(-(2k-1)^2 pi^2 / (8 x^2))``) at 3000 bits, which must agree to 2^-200.
- Smirnov: the two Birnbaum-Tingey sums, over ``j <= n (1 - x)`` and over the other ``j``, and
  their derivatives at 6000 bits, which must agree to 2^-200.
"""

from __future__ import annotations

import argparse
import cmath
import datetime
import math
import platform
import random
import sys
from fractions import Fraction
from pathlib import Path

import flint
import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates/tsci-specials/tests/data/erf_kolmogorov_range.csv"
AGREE = mp.mpf(2) ** -200
ERRORS = ("erf", "erfc", "erfi", "erfcx", "wofz", "dawsn")
HEADER = 4


def round_f64(v) -> float:
    """The nearest f64, also where that is subnormal, a signed zero or infinite."""
    sign, man, exp, _ = v._mpf_
    try:
        x = float(Fraction(int(man)) * Fraction(2) ** int(exp))
    except OverflowError:
        x = math.inf
    return -x if sign else x


def to_dd(v) -> tuple[float, float]:
    hi = round_f64(v)
    if not math.isfinite(hi):
        return hi, 0.0
    lo = round_f64(v - mp.mpf(hi))
    # a subnormal low word can round up to half a unit of hi, which is not a normalized pair
    return hi, lo if hi + lo == hi else math.nextafter(lo, 0.0)


def from_arb(x: flint.arb):
    """The midpoint, after a check of the error bound."""
    mid, rad = x.mid(), x.rad()
    if not (rad == 0 or rad < abs(mid) * flint.arb(2) ** -200):
        raise ArithmeticError(f"error bound too large: {x}")
    man, exp = mid.man_exp()
    return mp.ldexp(mp.mpf(int(man)), int(exp))


def far_out(name: str, x: float, y: float):
    """The error functions for ``|z| > 1000``, where Arb's own can fail, from the asymptotic series of
    ``exp(z^2) erfc(z)`` (DLMF 7.12.1; its error, about ``e^(-|z|^2)``, is far below the last bit) and
    ``exp(-z^2)`` with the exact phase. ``y^2 - x^2`` is cut at +-3000, beyond every result."""
    arb, acb = flint.arb, flint.acb

    def scaled_erfc(x, y):  # x >= 0
        z = acb(arb(x), arb(y))
        term = total = acb(1)
        for k in range(1, 400):
            term *= -(2 * k - 1) / (2 * z * z)
            total += term
            if abs(term) < arb(2) ** -2000:
                break
        return total / (z * arb.pi().sqrt())

    def exp_neg_z2(x, y):
        e, t = arb(y) ** 2 - arb(x) ** 2, -2 * arb(x) * arb(y)
        e = arb(3000) if e > 3000 else arb(-3000) if e < -3000 else e
        return acb(t.cos(), t.sin()) * e.exp()

    def erfc(x, y):
        return exp_neg_z2(x, y) * scaled_erfc(x, y) if x >= 0 else 2 - erfc(-x, -y)

    def erf(x, y):
        return 1 - erfc(x, y) if x >= 0 else -erf(-x, -y)

    def wofz(x, y):
        return scaled_erfc(y, -x) if y >= 0 else 2 * exp_neg_z2(x, y) - scaled_erfc(-y, x)

    if name == "erf":
        return erf(x, y)
    if name == "erfc":
        return erfc(x, y)
    if name == "erfi":
        return -acb(0, 1) * erf(-y, x)
    if name == "erfcx":
        return wofz(-y, x)
    if name == "wofz":
        return wofz(x, y)
    if y < 0:
        return -far_out(name, -x, -y)
    return acb(0, 1) * arb.pi().sqrt() / 2 * (exp_neg_z2(x, y) - wofz(x, y))


def error_function(name: str, x: float, y: float):
    """Both components at ``x + i y``."""
    flint.ctx.prec = 2700
    if abs(complex(x / 2, y / 2)) > 500:
        v = far_out(name, x, y)
        return from_arb(v.real), from_arb(v.imag)
    z, i = flint.acb(x, y), flint.acb(0, 1)
    if name == "erf":
        v = z.erf()
    elif name == "erfc":
        v = z.erfc()
    elif name == "erfi":
        v = z.erfi()
    elif name == "erfcx":
        v = (z * z).exp() * z.erfc()
    elif name == "wofz":
        v = (-z * z).exp() * (-i * z).erfc()
    else:
        v = flint.arb.pi().sqrt() / 2 * (-z * z).exp() * z.erfi()
    return from_arb(v.real), from_arb(v.imag)


def check_far_out() -> None:
    """``far_out`` agrees with Arb's functions where both work."""
    flint.ctx.prec = 2700
    for name in ERRORS:
        for x, y in ((40.5, 41.25), (-45.0, 30.0), (60.0, -61.5)):
            a, b = far_out(name, x, y), error_function(name, x, y)
            for v, w in zip((a.real, a.imag), b):
                agree(w, from_arb(v), (name, x, y))


def agree(a, b, what) -> object:
    if abs(a - b) > AGREE * abs(a):
        raise ArithmeticError(f"two methods differ: {what}")
    return a


def kolmogorov(name: str, x: float):
    with mp.workprec(3000):
        x = mp.mpf(x)
        c = mp.pi**2 / (8 * x**2)
        cdf = pdf = mp.mpf(0)
        for k in range(1, 2000, 2):
            e = mp.exp(-c * k * k)
            cdf += e
            pdf += e * (2 * c * k * k - 1)
            if c * k * k > 2200:
                break
        scale = mp.sqrt(2 * mp.pi) / x
        cdf, pdf = scale * cdf, scale * pdf / x
        sf = dsf = mp.mpf(0)
        for k in range(1, 5000):
            e = (-1) ** (k - 1) * mp.exp(-2 * k * k * x * x)
            sf += 2 * e
            dsf += 8 * k * k * x * e
            if 2 * k * k * x * x > 2200:
                break
        if name == "kolmogp":
            return -agree(pdf, dsf, (name, x))
        if name == "kolmogc":
            return agree(cdf, 1 - sf, (name, x))
        return agree(1 - cdf, sf, (name, x))


def smirnov(name: str, n: int, x: float):
    with mp.workprec(6000):
        x = mp.mpf(x)
        last = int(mp.floor(n * (1 - x)))

        def part(js):
            s = d = mp.mpf(0)
            for j in js:
                a, b, c = 1 - x - mp.mpf(j) / n, x + mp.mpf(j) / n, math.comb(n, j)
                s += x * c * a ** (n - j) * b ** (j - 1)
                d += c * a ** (n - j) * b ** (j - 1)
                d += x * c * a ** (n - j) * (j - 1) * b ** (j - 2)
                if j < n:
                    d -= x * c * (n - j) * a ** (n - j - 1) * b ** (j - 1)
            return s, d

        sf, dsf = part(range(last + 1))
        cdf, dcdf = part(range(last + 1, n + 1))
        if name == "smirnovp":
            return agree(dsf, -dcdf, (name, n, x))
        return agree(sf, 1 - cdf, (name, n, x))


def turned(name: str, x: float, y: float) -> tuple[float, float]:
    """The argument of ``name`` that grows like ``erf(x + i y)`` in ``y``."""
    return {"erfi": (y, -x), "erfcx": (-abs(y), x), "wofz": (x, -abs(y))}.get(name, (x, y))


def turn(x: float, y: float) -> float:
    """``-arg w(i z)`` for ``z = x + i y``, by the asymptotic series ``w(i z) ~ (1 - 1/(2 z^2) + ...) / (sqrt(pi) z)``."""
    z = complex(x, y)
    term = total = 1 + 0j
    for k in range(1, 9):
        term *= -(2 * k - 1) / (2 * z * z)
        total += term
    return cmath.phase(z) - cmath.phase(total)


def next_to_zeros(name: str) -> list[tuple[float, float]]:
    """Points with ``y^2 - x^2 > 700`` where one component is about 1e-16 of the other: zeros of the
    sine and cosine of ``2 x y``, for ``erf`` shifted by the argument of ``w(i z)``."""
    out = []
    for y in (26.7, 27.0, 28.5, 31.0, 100.0):
        for k in (1, 2, 3, 4, 7, 40, 41):
            x = k * math.pi / (4 * y)
            for _ in range(60):
                shift = 0.0 if name in ("wofz", "erfcx", "dawsn") else turn(x, y)
                x = (k * math.pi / 2 - shift) / (2 * y)
            if x > 0.005 and y * y - x * x > 700:
                out += [(x, y), (-math.nextafter(x, 1), y), (x, -y)]
    return out


def large_phases(r: random.Random) -> list[tuple[float, float]]:
    """Points where half a unit of ``2 x y`` is not small, or ``2 x y`` overflows."""
    x, y = float.fromhex("0x1.e0db2ba9868ecp27"), float.fromhex("0x1.e0db2ba98691cp27")
    out = [(x, math.nextafter(y, 0)), (x, y), (x, math.nextafter(y, math.inf))]
    for e in (-700.0, -20.0, 0.0, 20.0, 650.0, 705.0, 720.0):
        for _ in range(4):
            x = 10 ** r.uniform(1.5, 9)
            y = math.sqrt(x * x + e)
            out.append((r.choice((-1, 1)) * x, r.choice((-1, 1)) * y))
    out += [(x, x) for x in (10000000001.0, 1e16, 1e60, 1e154, 1e200, 1.7e308)]
    out += [(-2.4e156, -1.9e14), (3e200, 5e100), (1.9e14, 2.4e30)]
    return out


def error_inputs() -> list[tuple[str, float, float, str]]:
    r = random.Random(355)
    phases = random.Random(356)
    out = [
        ("erf", 0.0, 26.65, "issue"),
        ("erfc", 0.0, 26.65, "issue"),
        ("erfi", 26.65, 0.0, "issue"),
        ("erfcx", -26.65, 0.001, "issue"),
        ("wofz", -0.001, -26.65, "issue"),
        ("dawsn", 1e-12, 27.0, "issue"),
        ("dawsn", 2.0, 26.75, "issue"),
    ]
    for name in ERRORS:

        def add(x: float, y: float, kind: str) -> None:
            out.append((name, *turned(name, x, y), kind))

        for y in (26.4, 26.6, 26.65, 26.7, 26.75, 27.0):
            add(0.0, y, "axis")
            add(0.0, -y, "axis")
        # both sides of the switches at y^2 - x^2 = 700 and 720
        for e in (700.0, 720.0):
            for x in (1e-3, 0.3):
                y = math.sqrt(e + x * x)
                for v in (y * (1 - 1e-14), y, y * (1 + 1e-14)):
                    add(x, v, "switch")
        for _ in range(25):
            s, t = r.choice((-1, 1)), r.choice((-1, 1))
            x, e = r.uniform(0, 4), r.uniform(690, 725)
            add(t * x, s * math.sqrt(e + x * x), "edge")
            x, e = r.uniform(4, 25), r.uniform(700.5, 725)
            add(t * x, s * math.sqrt(e + x * x), "edge")
            add(t * 10 ** r.uniform(-300, -3), s * r.uniform(24, 31), "small")
            # one component near the end of the range, by its small factor
            x = 10 ** r.uniform(-300, -5)
            add(t * x, s * math.sqrt(704 - math.log(x)), "small")
        for x, y in next_to_zeros(name):
            add(x, y, "zero")
        add(0.11643525246105457, 27.0, "zero")
        for x, y in large_phases(phases):
            add(x, y, "phase")
        for x in (2.0**-500, math.nextafter(2.0**-500, 0.0), 1.5e-310, 5e-324):
            for y in (0.3, 2.1, 5.0, 5.5, 6.05, 7.3, 15.2, 20.3, 26.4, 26.5, 27.3, -28.0, 37.0, 38.5):
                add(x, y, "subnormal")
                add(-x, y, "subnormal")
    return out


def well_conditioned(x: float, y: float, value) -> bool:
    """False next to a zero of the sine or cosine of ``2 x y`` for ``y^2 - x^2 < 700`` and a phase
    below 200, where the f64 kernels round the argument. Elsewhere every point counts."""
    if abs(x * y) < 0.005 or abs(x * y) > 100 or abs(y * y - x * x) > 700:
        return True
    big = max(abs(value[0]), abs(value[1]))
    return min(abs(value[0]), abs(value[1])) > big / 100


def density_inputs() -> list[tuple[str, int, float, str]]:
    r = random.Random(3550)
    out = [("kolmogp", 0, 0.04069, "issue"), ("smirnovp", 44, 0.99999996, "issue")]
    lows = [0.0398, 0.04, 0.0402, 0.0403, 0.0404, 0.0406, 0.04061197220375171, 0.040611972203751720]
    lows += [0.04066637540590976, 0.0407, 0.0411, 0.0415, 0.05]
    lows += [r.uniform(0.0401, 0.0418) for _ in range(20)]
    highs = [18.8, 19.0, 19.25, 19.3, 19.35, 19.5] + [r.uniform(18.7, 19.4) for _ in range(20)]
    for name in ("kolmogp", "kolmogc", "kolmogorov"):
        for x in lows + highs + [0.82, math.nextafter(0.82, 1.0)]:
            out.append((name, 0, x, "tail"))
    for n in (2, 3, 5, 10, 44, 100, 150, 200, 300, 500):
        for _ in range(6):
            # (1 - x)^(n - 1) between 1e-330 and 1e-295
            x = 1 - 10 ** (-r.uniform(295, 330) / (n - 1))
            if x < 1:
                out += [(name, n, x, "tail") for name in ("smirnovp", "smirnov")]
    return out


def render() -> str:
    lines = [
        "# Complex error functions and Kolmogorov-Smirnov densities at the ends of the f64 range (#355).\n",
        f"# generated by scripts/gen_erf_kolmogorov_range.py on {datetime.date.today().isoformat()}: python-flint "
        f"{flint.__version__} at 2700 bits, mpmath {mp.__version__} with two methods; python {platform.python_version()}\n",
        "# error functions: func,re,im,re_hi,re_lo,im_hi,im_lo,kind\n",
        "# distributions:   func,n,x,ref_hi,ref_lo,0,0,kind\n",
    ]
    mp.mp.prec = 2800
    check_far_out()
    for name, x, y, kind in error_inputs():
        v = error_function(name, x, y)
        if well_conditioned(x, y, v):
            cells = [name, *map(repr, (x, y, *to_dd(v[0]), *to_dd(v[1]))), kind]
            lines.append(",".join(cells) + "\n")
    for name, n, x, kind in density_inputs():
        v = smirnov(name, n, x) if n else kolmogorov(name, x)
        with mp.workprec(6000):
            cells = [name, str(n), *map(repr, (x, *to_dd(v))), "0", "0", kind]
        lines.append(",".join(cells) + "\n")
    return "".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = render()
    if not args.check:
        OUT.write_text(text)
        print(f"wrote {OUT.relative_to(ROOT)}: {len(text.splitlines()) - HEADER} rows")
        return 0

    def body(t: str) -> list[str]:
        return [line for line in t.splitlines() if not line.startswith("#")]

    if body(text) != body(OUT.read_text()):
        print("committed values differ from the regenerated ones", file=sys.stderr)
        return 1
    print(f"ok: {len(body(text))} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
