# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1"]
# ///
"""Generate or check the binary64 E_n fixtures and the tables of the power series.

Run with `uv run scripts/gen_expn_f64.py --check` to check the committed outputs. For x <= 1 the
kernel evaluates the power series of DLMF 8.19.8 as one polynomial in z = -x; its coefficients
come from 1/k!, 1/m and psi(n) = H_(n-1) - gamma (DLMF 5.4.14), each in two words, and its
length from a table by the binade of x.

For x > 1 the kernel evaluates the contracted continued fraction of DLMF 8.19.17 backward from a
fixed depth, read from a table by the order and the quarter binade of x: the smallest depth whose
convergent is within 2^-58 (relative) of e^x E_n(x) at the slowest point of the quarter binade,
found from the convergents (forward recurrence of numerators and denominators) at 90 digits.

For 2 <= n <= 10 and 1 < x < 32, a generated Chebyshev interpolant evaluates e^x E_n(x) on the
same quarter-binade intervals. This avoids the deep continued fraction at small x.
"""

import argparse
import math
from pathlib import Path
import platform
import random
import struct

import mpmath as mp


DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data/expn_f64.csv"
CF_DATA = DATA.with_name("expn_cf_f64.csv")
SERIES_DATA = DATA.with_name("expn_series_f64.csv")
TABLES = Path(__file__).resolve().parents[1] / "crates/tsci-specials/src/xsf/expn/series_tables.rs"
DEPTHS = TABLES.with_name("fraction_depth.rs")
FAST_DATA = DATA.with_name("expn_fast_f64.csv")
FAST_TABLES = TABLES.with_name("fast_tables.rs")
# Quarter binades of x from [1, 1.25) up to the one of 745.13, above which E_n underflows to 0.
DEPTH_BINS = 38
DEPTH_TARGET = mp.mpf(2) ** -58
# Terms of the series: enough for x = 1; the kernel indexes RECIP by |k - n + 1| <= 49.
MAX_TERMS, MAX_ORDER = 23, 50
FAST_BITS = 2
FAST_MIN_ORDER, FAST_MAX_ORDER = 2, 10
FAST_END = 32
FAST_TERMS = 18
FAST_SPLIT = 6
FAST_FIT_BOUND = mp.mpf(2) ** -55
GENERATED = "2026-12-01"


def integral(n, x):
    # t = 1 + u / (x + n) in the defining integral (DLMF 8.19.2).
    scale = x + n

    def integrand(u):
        t = u / scale
        return mp.exp(-x * t - n * mp.log1p(t))

    return mp.exp(-x) / scale * mp.quad(integrand, [0, 1, 4, 16, 64, mp.inf])


def neighbors(x):
    return (math.nextafter(x, 0.0), x, math.nextafter(x, math.inf))


def bits(x):
    return struct.pack(">d", x).hex()


def range_edges(n):
    for exponent in (1022, 1075):
        guess = exponent * mp.log(2) - mp.log(n + 700)
        edge = mp.findroot(lambda x: mp.log(integral(n, x)) + exponent * mp.log(2), guess)
        yield from neighbors(float(edge))


def large_order_inputs():
    cases = {(200, float.fromhex("0x1.b5d9dbc709b60p+8"))}
    for n in (50, 51, 52, 60, 100, 200, 500, 1000, 2**63 - 1):
        cases.update((n, x) for x in (math.ulp(0.0), 0.125, 10.0, 600.0, 730.0, 745.0))
        cases.update((n, x) for x in neighbors(1.0))
        cases.update((n, x) for x in neighbors(float(n) / 2) if x <= 745.0)
        cases.update((n, x) for x in neighbors(709.782712893384))

    with mp.workdps(75):
        for n in (51, 200, 2**63 - 1):
            # Include the nearest inputs on both sides of the output boundaries.
            cases.update((n, x) for x in range_edges(n))
    return sorted(cases)


def cf_inputs():
    cases = {(2, float.fromhex("0x1.2037a46a10f40p+0")),
             (5, float.fromhex("0x1.38abd0ae38370p+0"))}
    for n in (2, 3, 5, 20, 50):
        for edge in (1.0, 4.0, 16.0, 64.0, 709.782712893384):
            cases.update((n, x) for x in neighbors(edge))
    for n in (2, 50):
        for edge in (1.5, 2.0, 3.0, 400.0):
            cases.update((n, x) for x in neighbors(edge))
    for n in (5, 6, 12, 13, 24, 25):
        cases.update((n, x) for x in (math.nextafter(1.0, math.inf), 2.5, 4.0))
    with mp.workdps(75):
        for n in (2, 5, 50):
            cases.update((n, x) for x in range_edges(n))
    return sorted(cases)


def series_inputs():
    # The worst inputs of the tenferro-sci-benchmark sweep of 2026-12-01 (Arb).
    cases = {(2, float.fromhex("0x1.ab909e83e5ef7p-1")), (2, float.fromhex("0x1.7bda0b9f48008p-1")),
             (3, float.fromhex("0x1.cf7f4abbbd7d8p-1")), (3, float.fromhex("0x1.d007117fb0a18p-1"))}
    rng = random.Random(20261201)
    for n in (2, 3, 4, 5, 6, 7, 8, 10, 20, 30, 49, 50):
        cases.update((n, x) for x in (math.ulp(0.0), 1e-300, 2.0**-30, math.nextafter(1.0, 0.0), 1.0))
        cases.update((n, 2.0**-k) for k in range(1, 9))
        cases.update((n, 1.0 - 2.0**-k) for k in (2, 3, 4, 6, 10, 20, 40))
        cases.update((n, rng.uniform(0.5, 1.0)) for _ in range(12))
        cases.update((n, rng.uniform(0.0, 0.5)) for _ in range(6))
    return sorted(cases)


def fast_inputs():
    # Dense-Arb sweep points where the fixed-depth continued fraction is 2–3 ULP.
    return [(2, float.fromhex("0x1.0000000000003p+0")),
            (10, float.fromhex("0x1.07940ee1e395bp+3"))]


def fast_fixture(cases):
    lines = [
        f"# Generated {GENERATED} with mpmath {mp.__version__}, Python {platform.python_version()}.",
        "# Values are rounded from the generalized exponential integral E_n(x).",
        "# n,x_bits,reference_bits",
    ]
    for n, x in cases:
        with mp.workdps(90):
            reference = float(mp.expint(n, mp.mpf(x)))
        with mp.workdps(160):
            assert reference == float(mp.expint(n, mp.mpf(x))), (n, x)
        lines.append(f"{n},{bits(x)},{bits(reference)}")
    return "\n".join(lines) + "\n"


def series_terms():
    # The number of terms for x in [2^-(i+1), 2^-i] (the first entry includes x = 1; the last
    # covers every smaller x): the terms from there on, with the logarithmic factor
    # psi(50) - ln x + 1 as their largest multiplier, add up to at most 2^-62 of E_50, the
    # smallest value of the binade for 2 <= n <= 50 (DLMF 8.19.8).
    table = []
    for i in range(64):
        hi, lo = mp.mpf(2) ** -i, mp.mpf(2) ** -(i + 1)
        floor = mp.expint(MAX_ORDER, hi)
        weight = mp.digamma(MAX_ORDER) - mp.log(lo) + 1
        k = 1
        while mp.nsum(lambda j: hi**j / mp.factorial(j), [k, mp.inf]) * weight > mp.mpf(2) ** -62 * floor:
            k += 1
        table.append(max(k, 2))
    assert table[0] <= MAX_TERMS
    return table


def series_tables():
    def words(v):
        hi = float(v)
        return hi, float(v - mp.mpf(hi))

    def tables():
        return ([words(1 / mp.factorial(k)) for k in range(MAX_TERMS)],
                [words(mp.mpf(1) / m) for m in range(1, MAX_ORDER)],
                [words(mp.digamma(n)) for n in range(2, MAX_ORDER + 1)],
                series_terms())

    with mp.workdps(90):
        inv_fact, recip, psi, terms = tables()
    with mp.workdps(160):
        assert (inv_fact, recip, psi, terms) == tables()

    def pairs(name, comment, rows):
        return [f"// {comment}", f"pub(super) const {name}: [(f64, f64); {len(rows)}] = [",
                *(f"    ({hi!r}, {lo!r})," for hi, lo in rows), "];", ""]

    lines = [
        "//! Tables of the binary64 E_n power series (DLMF 8.19.8, 5.4.14), as (high, low) words.",
        "//! Generated by scripts/gen_expn_f64.py.",
        "",
        *pairs("INV_FACT", f"1 / k! for 0 <= k < {MAX_TERMS}.", inv_fact),
        *pairs("RECIP", f"1 / m for 1 <= m < {MAX_ORDER}.", recip),
        *pairs("PSI", f"psi(n) = H_(n-1) - gamma for 2 <= n <= {MAX_ORDER}.", psi),
        "// The number of terms for x in [2^-(i+1), 2^-i]; the last entry covers every smaller x.",
        "#[rustfmt::skip]",
        f"pub(super) const TERMS: [u8; {len(terms)}] = [",
        *(f"    {', '.join(str(t) for t in terms[j:j + 16])}," for j in range(0, len(terms), 16)),
        "];",
    ]
    return "\n".join(lines) + "\n"


def convergent_errors(n, x, count):
    """Relative errors of the convergents of e^-x / E_n(x) = b0 - a1/(b1 - a2/(b2 - ...)) with
    a_j = j (n + j - 1), b_j = x + n + 2j, for 0 to count - 1 terms a_j, and the numerator of
    the last one (the kernel's p_0, started from p_(depth+1) = 1)."""
    exact = 1 / (mp.exp(x) * mp.expint(n, x))
    previous_a, a, previous_b, b = mp.mpf(1), x + n, mp.mpf(0), mp.mpf(1)
    errors = [abs(a / b - exact) / exact]
    for j in range(1, count):
        aj, bj = j * (n + j - 1), x + n + 2 * j
        previous_a, a = a, bj * a - aj * previous_a
        previous_b, b = b, bj * b - aj * previous_b
        errors.append(abs(a / b - exact) / exact)
    return errors, a


def depth_table():
    rows = []
    largest = mp.mpf(0)
    for i in range(DEPTH_BINS):
        e, s = divmod(i, 4)
        width = mp.mpf(2) ** e / 4
        left = mp.mpf(2) ** e + s * width
        row = []
        for n in range(2, MAX_ORDER + 1):
            depth = 0
            # The convergence is slowest at the left edge; the other points check it.
            for x in (left, left + width / 4, left + width / 2, left + width * 3 / 4):
                if x > 745.2:
                    continue
                errors, _ = convergent_errors(n, x, 200)
                need = next(d for d in range(200) if all(v < DEPTH_TARGET for v in errors[d:]))
                depth = max(depth, need)
            _, numerator = convergent_errors(n, left, depth + 1)
            largest = max(largest, numerator)
            row.append(depth)
        rows.append(row)
    # The kernel's p_0 is the numerator of the convergent: keep it far below the binary64 range.
    assert largest < mp.mpf(2) ** 900, largest
    return rows


def depth_tables():
    with mp.workdps(90):
        rows = depth_table()
    lines = [
        "//! Depths of the binary64 E_n continued fraction (DLMF 8.19.17) for x > 1.",
        "//! Generated by scripts/gen_expn_f64.py.",
        "",
        "// DEPTH[i][n - 2]: the number of terms for 2 <= n <= 50 and x in the quarter binade",
        "// [2^e (1 + s/4), 2^e (1 + (s + 1)/4)), i = 4e + s.",
        "#[rustfmt::skip]",
        f"pub(super) static DEPTH: [[u8; {MAX_ORDER - 1}]; {DEPTH_BINS}] = [",
    ]
    for row in rows:
        lines.append("    [")
        lines.extend(f"        {', '.join(str(d) for d in row[j:j + 16])}," for j in range(0, len(row), 16))
        lines.append("    ],")
    lines.append("];")
    return "\n".join(lines) + "\n"


def fast_intervals():
    """Quarter-binade intervals [a, a + h) in [1, FAST_END)."""
    rows = []
    for i in range((FAST_END.bit_length() - 1) * (1 << FAST_BITS)):
        exponent, section = divmod(i, 1 << FAST_BITS)
        h = mp.mpf(2) ** (exponent - FAST_BITS)
        a = mp.mpf(2) ** exponent + section * h
        rows.append((a, h))
    return rows


def fast_table():
    """Chebyshev tables of exp(x) E_n(x) for low orders and x in [1, FAST_END)."""
    intervals = fast_intervals()
    def generate():
        rows = []
        largest = mp.mpf(0)
        for n in range(FAST_MIN_ORDER, FAST_MAX_ORDER + 1):
            order_rows = []
            for a, h in intervals:
                centre = a + h / 2

                def scaled(t):
                    x = centre + h / 2 * t
                    return mp.exp(x) * mp.expint(n, x)

                exact = mp.chebyfit(scaled, [-1, 1], FAST_TERMS)
                high = [float(c) for c in exact]
                split = FAST_TERMS - FAST_SPLIT
                low = [float(exact[i] - mp.mpf(high[i])) for i in range(split, FAST_TERMS)]
                rounded = high + low
                values = [mp.mpf(c) for c in high]
                for i, lo in enumerate(low):
                    values[split + i] += mp.mpf(lo)
                checks = [(t, scaled(t)) for t in (mp.mpf(j) / 80 - 1 for j in range(161))]
                worst = max(abs(mp.polyval(values, t) - exact_value) / abs(exact_value)
                            for t, exact_value in checks)
                largest = max(largest, worst)
                assert worst < FAST_FIT_BOUND, (n, a, worst)
                order_rows.append(rounded)
            rows.append(order_rows)
        return rows, float(largest)

    with mp.workdps(90):
        rows, largest = generate()
    with mp.workdps(160):
        assert (rows, largest) == generate()

    lines = [
        "//! Chebyshev interpolation tables for binary64 E_n (DLMF 8.19.2).",
        "//! Generated by scripts/gen_expn_f64.py; the last words split the low-degree coefficients.",
        "",
        f"pub(super) const FAST_BITS: u32 = {FAST_BITS};",
        f"pub(super) const FAST_TERMS: usize = {FAST_TERMS};",
        f"pub(super) const FAST_SPLIT: usize = {FAST_SPLIT};",
        f"pub(super) const FAST_MIN_ORDER: i64 = {FAST_MIN_ORDER};",
        f"pub(super) const FAST_MAX_ORDER: i64 = {FAST_MAX_ORDER};",
        f"pub(super) const FAST_END: f64 = {float(FAST_END)!r};",
        f"// Stored-polynomial relative error on 161 points per quarter binade: < {largest:.3e}.",
        "// For each order, row i covers [a, a + h) in x, evaluated in t = (x - a - h/2)/(h/2).",
        "#[rustfmt::skip]",
        f"pub(super) static FAST: [[[f64; {FAST_TERMS + FAST_SPLIT}]; {len(intervals)}]; {len(rows)}] = [",
    ]
    for order_rows in rows:
        lines.append("    [")
        for row in order_rows:
            lines.append("        [")
            lines.extend(f"            {value!r}," for value in row)
            lines.append("        ],")
        lines.append("    ],")
    lines.append("];")
    return "\n".join(lines) + "\n"


def fixture(cases):
    lines = [
        f"# Generated {GENERATED} with mpmath {mp.__version__}, Python {platform.python_version()}.",
        "# Values are rounded from quadrature. SciPy parity is checked in reference.rs.",
        "# n,x_bits,reference_bits",
    ]
    for n, x in cases:
        with mp.workdps(75):
            reference = float(integral(n, mp.mpf(x)))
        with mp.workdps(120):
            assert reference == float(integral(n, mp.mpf(x))), (n, x)
        lines.append(f"{n},{bits(x)},{bits(reference)}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--fast-fixture-only", action="store_true")
    args = parser.parse_args()
    if args.fast_fixture_only:
        outputs = [(FAST_DATA, lambda: fast_fixture(fast_inputs()))]
    else:
        outputs = [(DATA, lambda: fixture(large_order_inputs())), (CF_DATA, lambda: fixture(cf_inputs())),
                   (SERIES_DATA, lambda: fixture(series_inputs())), (TABLES, series_tables),
                   (DEPTHS, depth_tables), (FAST_DATA, lambda: fast_fixture(fast_inputs())),
                   (FAST_TABLES, fast_table)]
    for path, make in outputs:
        generated = make()
        if args.check:
            if path.read_text() != generated:
                raise SystemExit(f"{path} differs from regenerated data")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(generated)
