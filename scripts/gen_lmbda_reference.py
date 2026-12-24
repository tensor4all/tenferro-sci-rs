# /// script
# requires-python = ">=3.11"
# dependencies = ["gmpy2==2.2.1", "mpmath==1.3.0", "numpy==2.3.5", "scipy==1.16.3"]
# ///
"""Generate and check the references of `tsci_specials::lmbda`.

Run with ``uv run scripts/gen_lmbda_reference.py`` to regenerate the CSV, or
add ``--check`` to recompute every row without writing.

``Lambda_u(x) = Gamma(u+1) J_u(x) / (x/2)^u = 0F1(; u+1; -x^2/4)`` and
``Lambda_u'(x) = -x/(2(u+1)) Lambda_{u+1}(x)`` (DLMF 10.2.2, 10.6.6). Each
value is computed at 40 and at 70 digits, which must agree to 1e-34.

Every row is one order ``u = v0 + k`` of one call ``lmbda(v, x)``; arguments
and values are double-double pairs. ``scale`` is the magnitude the tolerance is
relative to: ``abs(Lambda_u(x))``, except in the oscillatory region
``2 < abs(x)``, ``u <= abs(x)``, where the function has zeros and the scale is
the modulus ``Gamma(u+1) (2/abs(x))^u sqrt(J_u^2 + Y_u^2)``. ``dscale`` is the
derivative's: ``abs(x)/(2(u+1))`` times the scale of order ``u+1``.

SciPy's values are recorded for binary64 arguments with ``0 < x <= 1e6``
(SciPy 1.16.3 segfaults on a non-integer ``v`` with ``x = 1e15``, ``inf`` or
NaN, see ``docs/upstream-issues.md``).
"""

from __future__ import annotations

import argparse
import io
import math
import platform
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import special as sc

import reference_data

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates/tsci-specials/tests/data/lmbda.csv"
GENERATED_ON = "2026-12-24"
LOW, HIGH = 40, 70
LIMITS = {"maxterms": 10**6, "maxprec": 200_000}
COLUMNS = (
    "v_hi", "v_lo", "x_hi", "x_lo", "k",
    "value_hi", "value_lo", "scale", "derivative_hi", "derivative_lo", "dscale",
    "scipy_value", "scipy_derivative",
)


def pair(value: mp.mpf) -> tuple[float, float]:
    hi = float(value)
    return hi, float(value - hi) if hi != 0.0 else 0.0


def value_at(u: mp.mpf, x: mp.mpf) -> mp.mpf:
    """Lambda_u(x) for x >= 0, by 0F1 where its terms stay moderate."""
    if x * x <= 40 * (u + 1):
        return mp.hyp0f1(u + 1, -x * x / 4, **LIMITS)
    return mp.gamma(u + 1) * mp.besselj(u, x, **LIMITS) * (x / 2) ** (-u)


def checked(v: tuple[float, float], x: tuple[float, float], k: int, shift: int) -> mp.mpf:
    """Lambda_{v0+k+shift}(abs(x)) at two precisions that must agree."""
    results = []
    for digits in (LOW, HIGH):
        with mp.workdps(digits):
            order = mp.mpf(v[0]) + mp.mpf(v[1])
            u = order - mp.floor(order) + k + shift
            results.append(value_at(u, abs(mp.mpf(x[0]) + mp.mpf(x[1]))))
    low, high = results
    with mp.workdps(HIGH):
        # The absolute term is for the double-double zeros, where abs(high) ~ 1e-32.
        if abs(low - high) > mp.mpf("1e-34") * abs(high) + mp.mpf("1e-37"):
            raise SystemExit(f"unresolved reference: v={v} x={x} k={k + shift}")
    return high


def scale_at(v, x, k: int, shift: int, value: mp.mpf) -> mp.mpf:
    with mp.workdps(20):
        order = mp.mpf(v[0]) + mp.mpf(v[1])
        u = order - mp.floor(order) + k + shift
        ax = abs(mp.mpf(x[0]) + mp.mpf(x[1]))
        if ax <= 2 or u > ax:
            return abs(value)
        modulus = mp.hypot(mp.besselj(u, ax, **LIMITS), mp.bessely(u, ax, **LIMITS))
        return max(abs(value), mp.gamma(u + 1) * (ax / 2) ** (-u) * modulus)


def orders(v: tuple[float, float], x: tuple[float, float]) -> list[int]:
    """The orders of one call that get a row: both ends and both sides of x."""
    with mp.workdps(LOW):
        order = mp.mpf(v[0]) + mp.mpf(v[1])
        n = int(mp.floor(order))
        turn = int(mp.floor(abs(mp.mpf(x[0])) - (order - n)))
    picks = {0, 1, n // 2, turn, turn + 1, n - 1, n}
    return sorted(k for k in picks if 0 <= k <= n)


def inputs() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    plain: list[tuple[float, float]] = []
    # Small and moderate orders against the argument regimes.
    for v in (0.0, 0.3, 0.5, 2.0, 2.5, 7.75):
        for x in (1e-300, 1e-8, 0.1, 1.0, math.nextafter(2.0, 0.0), 2.0,
                  math.nextafter(2.0, 3.0), 5.0, 13.0, 40.0, -1.0, -20.0):
            plain.append((v, x))
    # Large orders: recessive, turning and oscillatory regions.
    for v, xs in (
        (50.5, (1.0, 30.0, 49.0, 50.5, 52.0, 80.0, 400.0)),
        (171.5, (3.0, 100.0, 171.5, 300.0, -300.0)),
        (500.5, (10.0, 67.0, 450.0, 500.5, 600.0)),
        (1000.25, (20.0, 900.0, 1010.0)),
    ):
        plain.extend((v, x) for x in xs)
    # Huge arguments: the upward recurrence, underflow of the high orders.
    for x in (1e3, 1e4, 1e6, 1e15, 1e100, 1e300, -1e4):
        plain.extend((v, x) for v in (0.0, 3.5))
    plain.append((200.5, 1e4))
    plain.append((1e-300, 3.0))
    plain.append((math.nextafter(3.0, 0.0), 4.0))
    # Next to zeros of J_v.
    with mp.workdps(LOW):
        for v, n in ((0.0, 1), (0.0, 2), (0.5, 1), (2.0, 1), (2.5, 3), (50.5, 1)):
            zero = float(mp.besseljzero(v, n))
            plain.extend((v, z) for z in (zero, math.nextafter(zero, 0.0)))
    rows = [((v, 0.0), (x, 0.0)) for v, x in plain]
    # Double-double arguments whose low word matters.
    with mp.workdps(LOW):
        for v, n in ((0.0, 1), (2.0, 1), (0.5, 3)):
            rows.append(((v, 0.0), pair(mp.besseljzero(v, n))))
    rows += [
        ((2.5, 1e-17), (10.0, 5e-16)),
        ((3.0, -1e-20), (7.0, 0.0)),
        ((3.0, 1e-20), (7.0, 0.0)),
        ((0.3, -1e-18), (2.0, 1e-17)),
        ((0.3, 1e-18), (2.0, -1e-17)),
        ((7.75, 0.0), (7.75, -4e-16)),
        ((50.5, 2e-15), (-60.0, 3e-15)),
        ((0.0, 0.0), (1e6, 3e-11)),
    ]
    return rows


def rows() -> list[tuple]:
    out = []
    for v, x in inputs():
        binary64 = v[1] == 0.0 and x[1] == 0.0 and 0.0 < x[0] <= 1e6
        scipy_values = sc.lmbda(v[0], x[0]) if binary64 else None
        sign = -1 if x[0] < 0 else 1
        for k in orders(v, x):
            value = checked(v, x, k, 0)
            above = checked(v, x, k, 1)
            with mp.workdps(HIGH):
                order = mp.mpf(v[0]) + mp.mpf(v[1])
                u = order - mp.floor(order) + k
                factor = -(mp.mpf(x[0]) + mp.mpf(x[1])) / (2 * (u + 1))
                derivative = factor * above
                scale = scale_at(v, x, k, 0, value)
                dscale = abs(factor) * scale_at(v, x, k, 1, above)
                out.append((
                    v[0], v[1], x[0], x[1], k,
                    *pair(value), float(scale), *pair(derivative), float(dscale),
                    float(scipy_values[0][k]) if binary64 else None,
                    float(scipy_values[1][k]) if binary64 else None,
                ))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare with the committed CSV")
    args = parser.parse_args()

    preamble = reference_data.header(
        "scripts/gen_lmbda_reference.py",
        scipy=scipy.__version__,
        numpy=np.__version__,
        mpmath=mp.__version__,
        python=platform.python_version(),
        date=GENERATED_ON,
    )
    text = reference_data.write_csv(None, COLUMNS, rows(), preamble=preamble)
    if not args.check:
        DATA.write_text(text)
        print(f"wrote {DATA}")
        return 0

    _, committed = reference_data.read_csv(DATA)
    _, generated = reference_data.read_csv(io.StringIO(text))
    if len(committed) != len(generated):
        print(f"row count differs: {len(committed)} != {len(generated)}", file=sys.stderr)
        return 1
    for line, (old, new) in enumerate(zip(committed, generated)):
        for column in COLUMNS:
            left, right = old[column], new[column]
            if left == right:
                continue
            # mpmath columns are exact; SciPy's may differ by rounding between hosts,
            # next to a zero relative to the scale of the terms.
            if column.startswith("scipy_") and "none" not in (left, right):
                a, b = float(left), float(right)
                scale = float(old["scale" if column == "scipy_value" else "dscale"])
                if abs(a - b) <= 1e-12 * max(abs(a), abs(b), scale) + 1e-300:
                    continue
            print(f"row {line} {column}: committed {left}, generated {right}", file=sys.stderr)
            return 1
    print(f"reference data check passed: {len(generated)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
