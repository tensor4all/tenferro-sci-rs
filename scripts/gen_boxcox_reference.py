# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0", "numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Generate and check the Box-Cox references (tensor4all/tenferro-sci-rs#20).

    uv run scripts/gen_boxcox_reference.py          # write the table
    uv run scripts/gen_boxcox_reference.py --check  # compare with the committed one

Every argument is a double-double `hi + lo` (`lo = 0` rows also serve `f64`).
The mathematical value is computed with mpmath from the exact sum of the two
words at two precisions (256 and 512 bits above the
largest binary exponent of the arguments), which must round to the same double-double.
SciPy 1.16.3 is the parity oracle and supplies the conventions that mathematics
does not fix (non-finite arguments, signed zeros). A row on which SciPy differs
from the mathematical value must match one of the named divergences below, or
generation fails.

Tolerances, fixed from the conditioning before the Rust code ran
(`e = 2^-52`, `d = 2^-106`):

* forward, `(e^z - 1)/lmbda` with `z = lmbda L`, `L = ln x` or `ln(1 + x)`:
  `L`, the product, `e^t` and the quotient each carry a few units, and the
  relative condition of `e^z - 1` in `z` is at most `1 + max(z, 0)`; the
  large-`z` form `e^(z - ln|lmbda|)` has an absolute exponent error of a few
  units of `z`. `f64: e (4 + 3 max(z, 0))`,
  `Df64: 4e-30 + 16 d max(z, 0)`.
* inverse, `e^w` (or `e^w - 1`) with `w = ln(1 + lmbda y)/lmbda`: `w` has a
  relative error of a few units (`1 + lmbda y` is rounded once), and the
  condition of the exponential in `w` is `|w|` (`1 + max(w, 0)` for
  `e^w - 1`). `f64: e (4 + 5 c)`, `Df64: 4e-30 + 16 d c`, `c = |w|` or
  `max(w, 0)`.
* both: an absolute `4 * 2^-1074`, the granularity of subnormal results and of
  subnormal low words.
"""

from __future__ import annotations

import argparse
import math
import platform
import random
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import special as sc

import reference_data

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "crates/tsci-specials/tests/data/boxcox.csv"
GENERATOR = "scripts/gen_boxcox_reference.py"
COLUMNS = (
    "function", "x_hi", "x_lo", "l_hi", "l_lo", "ref_hi", "ref_lo",
    "f64_expected", "scipy", "note", "rtol64", "rtoldd", "atol",
)

INF, NAN = math.inf, math.nan
EPS, DD, TINY = 2.0**-52, 2.0**-106, 5e-324
ATOL = 4 * TINY
FORWARD = ("boxcox", "boxcox1p")
SCIPY = {
    "boxcox": sc.boxcox, "boxcox1p": sc.boxcox1p,
    "inv_boxcox": sc.inv_boxcox, "inv_boxcox1p": sc.inv_boxcox1p,
}


def math_value(function, x, lm):
    """(value, condition argument) for finite double-doubles x, lm."""
    x = mp.mpf(x[0]) + mp.mpf(x[1])
    lm = mp.mpf(lm[0]) + mp.mpf(lm[1])
    if function in FORWARD:
        if x == mp.inf:  # the limit as x grows
            return (-1 / lm if lm < 0 else mp.inf), mp.mpf(0)
        edge = x if function == "boxcox" else x + 1
        if edge < 0:
            return mp.nan, mp.mpf(0)
        if edge == 0:
            return (-1 / lm if lm > 0 else mp.ninf), mp.mpf(0)
        log = mp.log(edge)
        if lm == 0:
            return log, mp.mpf(0)
        z = lm * log
        if z > 3000:
            return mp.sign(lm) * mp.inf, z
        if z < -3000:
            return -1 / lm, z
        return mp.expm1(z) / lm, z
    if lm == 0:
        w = x
    else:
        t = lm * x
        if abs(t) < mp.mpf(2) ** -400:
            w = x * (1 - t / 2 + t * t / 3)
        elif t < -1:
            return mp.nan, mp.mpf(0)
        elif t == -1:
            w = -mp.sign(lm) * mp.inf
        else:
            w = mp.log(1 + t) / lm
    if w > 3000:
        return mp.inf, w
    if w < -3000:
        return (mp.mpf(0) if function == "inv_boxcox" else mp.mpf(-1)), w
    return (mp.exp(w) if function == "inv_boxcox" else mp.expm1(w)), w


def split(value):
    hi = float(value)
    if not math.isfinite(hi) or hi == 0:
        return hi, 0.0
    lo = float(value - hi)
    # Below this the low word of an exactly representable value is mpmath noise.
    if not abs(lo) > abs(hi) * 2.0**-150:
        return hi, 0.0
    if hi + lo != hi:  # lo rounded up to the tie with an odd hi
        lo = math.nextafter(lo, 0.0)
    # A subnormal hi leaves no room for a low word.
    return hi, (lo if hi + lo == hi else 0.0)


def reference(function, x, lm):
    # Enough bits to hold the exact sums and 1 + x, from the binary exponents.
    span = max((abs(math.frexp(v)[1]) for v in (*x, *lm) if v), default=0)
    results = []
    for bits in (256 + span, 512 + span):
        with mp.workprec(bits):
            value, cond = math_value(function, x, lm)
            results.append((split(value), float(cond)))
    (a, cond), (b, _) = results
    if repr(a) != repr(b):
        raise SystemExit(f"unresolved reference: {function}{x, lm}: {a} {b}")
    return a, cond


def tolerances(function, cond):
    if function in FORWARD:
        c = max(cond, 0.0) if math.isfinite(cond) else 0.0
        c = min(c, 3000.0)
        return EPS * (4 + 3 * c), 4e-30 + 16 * DD * c
    c = abs(cond) if function == "inv_boxcox" else max(cond, 0.0)
    c = min(c, 3000.0) if math.isfinite(c) else 0.0
    return EPS * (4 + 5 * c), 4e-30 + 16 * DD * c


def same_value(a, b):
    if math.isnan(a):
        return math.isnan(b)
    return a == b and math.copysign(1, a) == math.copysign(1, b)


def divergence(function, x, lm):
    """Named reasons for SciPy 1.16.3 to differ from the mathematical value."""
    if function in FORWARD:
        edge = x if function == "boxcox" else x + 1
        if 0 < abs(lm) < 1e-19 and (edge == 0 or edge == INF):
            return "tiny_lambda_at_log_infinity"
    else:
        t = lm * x
        if -1.0 <= t < -0.5:
            return "lambda_y_near_minus_one"
        if function == "inv_boxcox1p" and lm != 0 and abs(t) < 1e-154:
            # SciPy 1.16.3 returns y instead of e^y - 1 (xsf has fixed it).
            return "tiny_product_returns_y"
        if function == "inv_boxcox" and lm != 0 and x != 0 and abs(t) < sys.float_info.min:
            return "subnormal_lambda_y"
        if t >= 1.79e308:
            return "lambda_y_overflow"
    return None


def row(function, x, lm):
    x = x if isinstance(x, tuple) else (x, 0.0)
    lm = lm if isinstance(lm, tuple) else (lm, 0.0)
    plain = x[1] == 0 and lm[1] == 0
    with np.errstate(all="ignore"):
        scipy_value = float(SCIPY[function](x[0], lm[0]))
    note = "ok"
    limit = function in FORWARD and x[0] == INF and math.isfinite(lm[0])
    if not (limit or math.isfinite(x[0]) and math.isfinite(lm[0])):
        # No mathematical value is defined here: SciPy's convention.
        ref, cond = (scipy_value, 0.0), 0.0
    else:
        ref, cond = reference(function, x, lm)
    rtol64, rtoldd = tolerances(function, cond)
    expected = ref[0]
    if plain:
        if not math.isfinite(expected) or expected == 0:
            if same_value(scipy_value, expected):
                pass
            elif expected == 0 and scipy_value == 0 and math.isfinite(cond):
                expected = scipy_value  # the sign of an exact zero is SciPy's
                ref = (scipy_value, 0.0)
            elif math.isnan(expected) and function not in FORWARD and lm[0] * x[0] == -1.0:
                # Outside the domain, but lmbda*y rounds to -1 in f64: the edge value.
                expected, note = scipy_value, "rounded_to_edge"
            else:
                note = divergence(function, x[0], lm[0])
        elif not abs(scipy_value - expected) <= rtol64 * abs(expected) + ATOL:
            note = divergence(function, x[0], lm[0])
        if note is None:
            raise SystemExit(
                f"unexplained SciPy difference: {function}{x, lm}: "
                f"scipy {scipy_value!r}, mpmath {ref!r}, cond {cond!r}"
            )
    return {
        "function": function, "x_hi": x[0], "x_lo": x[1], "l_hi": lm[0], "l_lo": lm[1],
        "ref_hi": ref[0], "ref_lo": ref[1], "f64_expected": expected,
        "scipy": scipy_value, "note": note, "rtol64": rtol64, "rtoldd": rtoldd, "atol": ATOL,
    }


def cases():
    lambdas = [0.0, -0.0, TINY, -TINY, -1e-320, 1e-300, 1e-20, -1e-20, 9.9e-20, 1e-19, 1e-10, 1e-8, -1e-8,
               0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 10.0, -10.0, 300.0, -300.0, 1e4, 1e300, -1e300]
    x_plain = [-1.0, -0.0, 0.0, TINY, 1e-300, 1e-10, 0.5, 0.9999999, 1 - 2**-53, 1.0,
               1 + 2**-52, 1.0000001, 2.0, 10.0, 1e10, 1e300, sys.float_info.max]
    x_1p = [-2.0, -1.0, -1 + 2**-53, -0.999, -0.5, -1e-10, -0.0, 0.0, TINY, 1e-300, 1e-290,
            1e-289, 1e-100, 1e-16, 1e-10, 0.5, 1.0, 10.0, 1e10, 1e300]
    ys = [-1e300, -10.0, -1.0, -0.5, -0.1, -1e-10, -0.0, 0.0, TINY, 1e-300, 1e-160, 1e-20,
          0.3, 1.0, 5.0, 700.0, 1e10, 1e300]
    for lm in lambdas:
        for x in x_plain:
            yield "boxcox", x, lm
        for x in x_1p:
            yield "boxcox1p", x, lm
    for lm in lambdas + [1e-310, -1e-310, 3.0, -3.0, 49.0]:
        for y in ys:
            yield "inv_boxcox", y, lm
            yield "inv_boxcox1p", y, lm

    # The large-z forms: x^lambda near and beyond the overflow of the numerator.
    for lm in (10.0, 1000.0, -10.0, -1000.0):
        for z in (690.0, 699.0, 701.0, 709.0, 710.0, 712.0):
            x = math.exp(z / lm)
            yield "boxcox", x, lm
            yield "boxcox1p", x, lm
    for z in (700.0, 709.0, 709.5, 710.0, 720.0):
        for y in (z,):
            yield "inv_boxcox", y, 0.0
            yield "inv_boxcox1p", y, 0.0
            yield "inv_boxcox", -y - 40, 0.0
    for y, lm in ((1e300, 1e10), (-1e300, -1e10), (1e10, 1e300), (1e200, 1e200),
                  (1e308, 2.0), (-1e308, -2.0)):
        yield "inv_boxcox", y, lm
        yield "inv_boxcox1p", y, lm
    # y lambda next to -1.
    for lm in (3.0, -3.0, 7.0, 49.0, 0.1, 2.0, -0.7, 1e10, 1e-5):
        y = -1.0 / lm
        for v in (y, math.nextafter(y, 0.0), math.nextafter(y, -math.copysign(INF, lm))):
            yield "inv_boxcox", v, lm
            yield "inv_boxcox1p", v, lm
    # Non-finite arguments.
    for x in (NAN, INF, -INF, 0.0, -0.0, 1.0, -1.0, -2.0, 0.5, 2.0):
        for lm in (NAN, INF, -INF, 0.0, 1.0, -1.0, 1e-20, -1e-20):
            if math.isfinite(x) and math.isfinite(lm):
                continue
            for function in SCIPY:
                yield function, x, lm
    for x in (NAN, INF, -INF):
        for lm in (0.0, 1.0, -1.0, 1e-20, -1e-20, 1e-300):
            for function in SCIPY:
                yield function, x, lm

    # Double-double arguments: the low word matters.
    for lo in (1e-17, -1e-17, 1e-25, -1e-25, 1e-40, 1e-200):
        for lm in (0.0, 1e-300, 1e-10, 1.0, -1.0, 2.5, -2.5, 1e20):
            yield "boxcox", (1.0, lo), lm
        yield "boxcox1p", (-0.0, 0.0), lo
    for lo in (1e-17, 1e-25, 1e-33, 5.5e-17):
        for lm in (0.0, 1.0, -1.0, 0.25, 40.0):
            yield "boxcox1p", (-1.0, lo), lm
        for lm, y in ((2.0, -0.5), (-2.0, 0.5), (0.5, -2.0), (-0.25, 4.0)):
            for sign in (1.0, -1.0):
                v = (y, sign * lo * abs(y))
                if 1 + mp.mpf(lm) * (mp.mpf(v[0]) + mp.mpf(v[1])) > 0:
                    yield "inv_boxcox", v, lm
                    yield "inv_boxcox1p", v, lm
    # 1 + lambda y with both words of both factors.
    for lm in ((3.0, 1e-17), (7.0, -3e-16), (-1.75, 5e-17)):
        with mp.workprec(2400):
            y = split(-1 / (mp.mpf(lm[0]) + mp.mpf(lm[1])))
        for scale in (1 - 1e-12, 1 - 1e-24, 1 - 1e-29):
            with mp.workprec(2400):
                v = split((mp.mpf(y[0]) + mp.mpf(y[1])) * mp.mpf(scale) if scale < 1 - 1e-13
                          else -(1 - mp.mpf(10) ** (-24 if scale < 1 - 1e-25 else -29))
                          / (mp.mpf(lm[0]) + mp.mpf(lm[1])))
            yield "inv_boxcox", v, lm
            yield "inv_boxcox1p", v, lm
    # Both sides of the switches of the double-double code: z = +-1, -80, 700.
    for lm in (1.0, -1.0, 7.0):
        for z in (-81.0, -79.0, -1.0, 1.0, 699.999, 700.001):
            with mp.workprec(2400):
                x = split(mp.exp(mp.mpf(z) / lm))
            yield "boxcox", x, lm
            if abs(z / lm) > 1e-3:
                yield "boxcox1p", split(mp.mpf(x[0]) + mp.mpf(x[1]) - 1), lm
    for t in (2.0**-111, 2.0**-109, 2.0**899, 2.0**901, -0.4999, -0.5001):
        for lm in (3.0, 1e-3):
            y = (t / lm, 0.0)
            yield "inv_boxcox", y, lm
            yield "inv_boxcox1p", y, lm
    # Fixed-seed random double-doubles.
    rng = random.Random(20)

    def dd(v):
        return v, v * rng.uniform(-1, 1) * 2.0**-54

    for _ in range(120):
        lm = dd(rng.choice((-1, 1)) * 10 ** rng.uniform(-12, 1.5))
        x = dd(10 ** rng.uniform(-8, 8))
        yield "boxcox", x, lm
        yield "boxcox1p", dd(rng.choice((-1, 1)) * 10 ** rng.uniform(-12, -0.01)), lm
        yield "boxcox1p", x, lm
        t = rng.choice((-0.99, -0.6, -0.1, 0.1, 3.0, 1e4)) * rng.uniform(0.9, 1.0)
        y = dd(t / lm[0])
        yield "inv_boxcox", y, lm
        yield "inv_boxcox1p", y, lm


def unique_cases():
    seen = {}
    for function, x, lm in cases():
        x = x if isinstance(x, tuple) else (x, 0.0)
        lm = lm if isinstance(lm, tuple) else (lm, 0.0)
        seen.setdefault((function, *map(repr, (*x, *lm))), (function, x, lm))
    return list(seen.values())


def close(a, b, rtol):
    """The same value, or two finite ones within `rtol` and the subnormal floor."""
    if same_value(a, b):
        return True
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= rtol * abs(b) + ATOL


def check():
    """Recompute every committed row from its own arguments.

    The mathematical values, tolerances and notes must be reproduced exactly.
    Some arguments and all SciPy values come from the C library or NumPy, whose
    last digits differ between hosts, so those are compared to rounding.
    """
    text = DESTINATION.read_text()
    versions = f"# scipy {scipy.__version__}, numpy {np.__version__}, mpmath {mp.__version__}, "
    if not text.splitlines()[1].startswith(versions):
        raise SystemExit(f"{DESTINATION}: recorded versions are not {versions!r}")
    columns, rows = reference_data.parse_csv(text)
    wanted = unique_cases()
    bad = []
    if tuple(columns) != COLUMNS or len(rows) != len(wanted):
        raise SystemExit(f"{DESTINATION} is stale: {len(rows)} rows, expected {len(wanted)}")
    for old, (function, x, lm) in zip(rows, wanted):
        words = [float(old[name]) for name in ("x_hi", "x_lo", "l_hi", "l_lo")]
        if old["function"] != function or not all(
            close(a, b, 8 * EPS) for a, b in zip(words, (*x, *lm))
        ):
            bad.append((old, "arguments", (function, x, lm)))
            continue
        new = row(function, tuple(words[:2]), tuple(words[2:]))
        for name in COLUMNS:
            text_new = new[name] if isinstance(new[name], str) else repr(float(new[name]))
            if name == "scipy":
                # The exponential amplifies rounding by about |ln(value)|.
                value = abs(new[name])
                size = abs(math.log(value)) if 0 < value < INF else 0.0
                rtol = max(new["rtol64"], EPS * (4 + 5 * size))
                same = close(float(old[name]), new[name], rtol)
            else:
                same = old[name] == text_new
            if not same:
                bad.append((old, name, text_new))
    if bad:
        raise SystemExit(f"{DESTINATION} is stale: {len(bad)} cells differ, first {bad[:3]}")
    print(f"{DESTINATION}: {len(rows)} rows up to date")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check()
        return
    rows = [row(*case) for case in unique_cases()]
    preamble = reference_data.header(
        GENERATOR, scipy=scipy.__version__, numpy=np.__version__,
        mpmath=mp.__version__, python=platform.python_version(),
    )
    reference_data.write_csv(DESTINATION, COLUMNS, rows, preamble=preamble)
    notes = {}
    for item in rows:
        notes[item["note"]] = notes.get(item["note"], 0) + 1
    print(f"wrote {len(rows)} rows: {notes}")


if __name__ == "__main__":
    main()
