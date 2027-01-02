# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "numpy==2.3.5", "scipy==1.16.3"]
# ///
"""mpmath references of the Mathieu functions (#179), and the check of the committed ones.

    uv run scripts/gen_mathieu_reference.py --check

recomputes every ``dd_hi, dd_lo`` value of ``crates/tsci-specials/tests/data/xsref/``
``{cem_cva,sem_cva}.csv`` and ``{cem,sem,mcm1,mcm2,msm1,msm2}_{v,d}.csv`` and every row of
``crates/tsci-specials/tests/data/mathieu.csv``, compares them, and runs the self-tests below.

    uv run scripts/gen_mathieu_reference.py --write

writes ``tests/data/mathieu.csv`` (the points of `EXTRA_POINTS`, chosen in this file). The xsref
tables are imported by ``scripts/import_xsref.py``, which takes its reference functions from here.

mpmath has no Mathieu functions. They are computed from their definitions, independently of
xsf and of Zhang and Jin's code:

* characteristic value and Fourier coefficients: the eigenpair number ``m // 2`` (``ce``) or
  ``(m - 1) // 2`` (``se``) of the symmetric tridiagonal matrix of the recurrences DLMF
  28.4.5-8. The binary64 eigenvalue of LAPACK starts Rayleigh quotient steps on the twisted
  factorization in multiprecision; a Sturm count confirms the index;
* ``ce_m``, ``se_m``: the Fourier series DLMF 28.4.1-4, normalized by DLMF 28.2.30
  (mean square 1/2), with ``ce_m(0, q) > 0`` and ``se_m'(0, q) > 0``;
* ``Mc_m^(j)``, ``Ms_m^(j)``: the series of products of Bessel functions DLMF 28.24.2-5 with
  ``s`` at the order of the function for ``x >= 0``, and for ``x < 0`` the parity of the first
  kind and the matching reflection of the second. The self-tests check that the series does not
  depend on ``s``, the Wronskian and both differential equations.

Every value is computed at increasing precision until two agree to 2^-150.
"""

from __future__ import annotations

import argparse
import datetime
import functools
import math
import multiprocessing
import platform
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy.linalg import eigh_tridiagonal

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates/tsci-specials/tests/data"
PRECISIONS = (220, 360, 720, 1600, 4000)


def matrix(even: bool, m: int, q, low: int, n: int):
    """Diagonal and off-diagonal of the recurrence of ce_m (`even`) or se_m (DLMF 28.4.5-8),
    rows `low` to `n - 1`."""
    first = 1 if m % 2 else 0 if even else 2
    diag = [mp.mpf((2 * j + first) ** 2) for j in range(low, n)]
    off = [q] * (n - low - 1)
    if low == 0 and first == 1:
        diag[0] += q if even else -q
    elif low == 0 and first == 0:
        off[0] = mp.sqrt(2) * q
    return diag, off


def matrix_rows(index: int, q: float, bits: int) -> tuple[int, int]:
    """Range of the rows outside which the coefficients are below 2^-bits of the largest."""
    guard = bits + 60
    # |c_(j+1) / c_j| is about q / (4 (j^2 - index^2)) away from row `index`.
    high, lost = index + math.ceil(math.sqrt(q)) + 2, 0.0
    while lost < guard:
        high += 1
        lost += math.log2(max(4.0 * (high * high - index * index) / q, 1.0))
    low, lost = index, 0.0
    while low > 0 and lost < guard:
        low -= 1
        lost += max(math.log2(4.0 * (index * index - low * low) / q) - 1.0, 0.0)
    return low, high + 4


def sturm_count(diag, off, x) -> int:
    """Number of eigenvalues below x."""
    count, p = 0, mp.mpf(1)
    for j, d in enumerate(diag):
        p = d - x - (off[j - 1] ** 2 / p if j else 0)
        if p == 0:
            p = mp.mpf(2) ** (-4 * mp.mp.prec)
        count += p < 0
    return count


@functools.lru_cache(maxsize=4096)
def eigenpair(even: bool, m: int, q: float, prec: int):
    """Characteristic value and Fourier coefficients (A_0, A_2, ... with DLMF's A_0) for q >= 0."""
    index = m // 2 if even else (m - 1) // 2
    with mp.workprec(prec + 40):
        if q == 0:
            vec = [mp.mpf(0)] * (index + 3)
            vec[index] = mp.mpf(1)
            value = mp.mpf(m * m)
        else:
            low, high = matrix_rows(index, q, prec)
            diag, off = matrix(even, m, mp.mpf(q), low, high)
            index -= low
            guess = eigh_tridiagonal(
                np.array([float(d) for d in diag]),
                np.array([float(e) for e in off]),
                select="i",
                select_range=(index, index),
                eigvals_only=True,
            )[0]
            value, vec = refine(diag, off, mp.mpf(float(guess)), prec)
            vec = [mp.mpf(0)] * low + vec
            if prec == PRECISIONS[0]:
                delta = mp.mpf(10) ** -25 * (1 + abs(value))
                below, above = sturm_count(diag, off, value - delta), sturm_count(diag, off, value + delta)
                assert (below, above) == (index, index + 1), (even, m, q, below, above)
        norm = mp.sqrt(mp.fsum(v * v for v in vec))
        vec = [v / norm for v in vec]
        if even and m % 2 == 0:
            vec[0] /= mp.sqrt(2)
        # ce_m(0) = sum A, se_m'(0) = sum k B_k.
        if even:
            sign = mp.fsum(vec)
        else:
            sign = mp.fsum((2 * j + (1 if m % 2 else 2)) * v for j, v in enumerate(vec))
        if sign < 0:
            vec = [-v for v in vec]
        return value, vec


def refine(diag, off, value, prec: int):
    """Rayleigh quotient iteration on the twisted factorization of T - value."""
    n = len(diag)
    tiny = mp.mpf(2) ** (-4 * prec)
    previous = None
    for _ in range(20):
        up, down = [None] * n, [None] * n
        for j in range(n):
            up[j] = diag[j] - value - (off[j - 1] ** 2 / up[j - 1] if j else 0) or tiny
        for j in reversed(range(n)):
            down[j] = diag[j] - value - (off[j] ** 2 / down[j + 1] if j + 1 < n else 0) or tiny
        gamma = [up[j] + down[j] - (diag[j] - value) for j in range(n)]
        k = min(range(n), key=lambda j: abs(gamma[j]))
        vec = [mp.mpf(0)] * n
        vec[k] = mp.mpf(1)
        for j in range(k, 0, -1):
            vec[j - 1] = -off[j - 1] * vec[j] / up[j - 1]
        for j in range(k, n - 1):
            vec[j + 1] = -off[j] * vec[j] / down[j + 1]
        step = gamma[k] / mp.fsum(v * v for v in vec)
        value += step
        size = abs(step)
        if size <= abs(value) * mp.mpf(2) ** (-prec) or size <= mp.mpf(2) ** (-2 * prec):
            return value, vec
        # A step that no longer shrinks is at the rounding level of the working precision.
        if previous is not None and previous <= mp.mpf(2) ** (-prec // 2) and size >= previous:
            return value, vec
        previous = size
    raise RuntimeError("the Rayleigh quotient iteration did not converge")


def characteristic(even: bool, m: int, q: float, prec: int):
    """a_m(q) or b_m(q); DLMF 28.2.26 for q < 0."""
    if q < 0 and m % 2:
        even = not even
    return eigenpair(even, m, abs(q), prec)[0]


def angular(even: bool, m: int, q: float, degrees: float, prec: int):
    """ce_m or se_m and the derivative with respect to the angle in radians."""
    if not even and m == 0:
        return mp.mpf(0), mp.mpf(0)
    z = mp.mpf(degrees) * mp.pi / 180
    sign = 1
    flip = q < 0
    if flip:
        # DLMF 28.2.34-37.
        z = mp.pi / 2 - z
        if even or m % 2:
            sign = (-1) ** (m // 2)
        else:
            sign = (-1) ** (m // 2 - 1)
        if m % 2:
            even = not even
    coefficients = eigenpair(even, m, abs(q), prec)[1]
    first = m % 2 if even or m % 2 else 2
    step = mp.expj(2 * z)
    phase = mp.expj(first * z)
    value = derivative = mp.mpf(0)
    for j, c in enumerate(coefficients):
        k = first + 2 * j
        if even:
            value += c * phase.real
            derivative -= k * c * phase.imag
        else:
            value += c * phase.imag
            derivative += k * c * phase.real
        phase *= step
    return sign * value, (-sign if flip else sign) * derivative


@functools.lru_cache(maxsize=2048)
def bessel_j(x, n: int, prec: int):
    """J_0(x), ..., J_n(x)."""
    with mp.workprec(prec + 60):
        if x > n + 50:
            out = [mp.besselj(0, x), mp.besselj(1, x)]
            for k in range(1, n):
                out.append(2 * k / x * out[k] - out[k - 1])
            return out
        top = n + int(2 * x) + prec
        above, here = mp.mpf(0), mp.mpf(1)
        out = [None] * (top + 1)
        out[top] = here
        for k in range(top, 0, -1):
            above, here = here, 2 * k / x * here - above
            out[k - 1] = here
        scale = out[0] + 2 * mp.fsum(out[2::2])
        return [v / scale for v in out[: n + 1]]


@functools.lru_cache(maxsize=2048)
def bessel_y(x, n: int, prec: int):
    """Y_0(x), ..., Y_n(x)."""
    with mp.workprec(prec + 60):
        out = [mp.bessely(0, x), mp.bessely(1, x)]
        for k in range(1, n):
            out.append(2 * k / x * out[k] - out[k - 1])
        return out


def radial_series(even: bool, kind: int, m: int, q: float, x, prec: int, s: int = 0):
    """DLMF 28.24.2-5: Mc_m^(kind)(x) or Ms_m^(kind)(x), and the derivative."""
    coefficients = eigenpair(even, m, q, prec)[1]
    h = mp.sqrt(mp.mpf(q))
    u1, u2 = h * mp.exp(-x), h * mp.exp(x)
    # The index offset of the larger order: C_(l+s+shift).
    shift = m % 2 if even or m % 2 else 2
    top = len(coefficients) + s + shift + 2
    first = bessel_j(u1, top, prec)
    second = (bessel_j if kind == 1 else bessel_y)(u2, top, prec)

    def at(table, k):
        return table[k] if k >= 0 else (-1) ** k * table[-k]

    def diff(table, k):
        return (at(table, k - 1) - at(table, k + 1)) / 2

    value = derivative = mp.mpf(0)
    for j, c in enumerate(coefficients):
        low, high = j - s, j + s + shift
        other = 1 if even else -1
        product = at(first, low) * at(second, high) + other * at(first, high) * at(second, low)
        slope = u2 * (at(first, low) * diff(second, high) + other * at(first, high) * diff(second, low))
        slope -= u1 * (diff(first, low) * at(second, high) + other * diff(first, high) * at(second, low))
        value += (-1) ** j * c * product
        derivative += (-1) ** j * c * slope
    index = m // 2 if even or m % 2 else m // 2 - 1
    scale = (-1) ** index / coefficients[s]
    if even and m % 2 == 0 and s == 0:
        scale /= 2
    return scale * value, scale * derivative


@functools.lru_cache(maxsize=4096)
def radial_at(even: bool, kind: int, m: int, q: float, x: float, prec: int):
    # The result does not depend on s (self_test); this one keeps the precision for a small A_0.
    s = m // 2 if even else (m - 1) // 2
    return radial_series(even, kind, m, q, mp.mpf(x), prec, s)


def radial(even: bool, kind: int, m: int, q: float, x: float, prec: int):
    """The modified functions for q > 0 and every real x."""
    if x >= 0:
        return radial_at(even, kind, m, q, x, prec)
    first = radial_at(even, 1, m, q, -x, prec)
    parity = 1 if even else -1
    if kind == 1:
        return parity * first[0], -parity * first[1]
    # Mc^(2) = c Mc^(1) + odd and Ms^(2) = c Ms^(1) + even, with c from x = 0.
    component = 0 if even else 1
    c = radial_at(even, 2, m, q, 0.0, prec)[component] / radial_at(even, 1, m, q, 0.0, prec)[component]
    second = radial_at(even, 2, m, q, -x, prec)
    value = parity * (2 * c * first[0] - second[0])
    derivative = -parity * (2 * c * first[1] - second[1])
    return value, derivative


def defined(name: str, args) -> bool:
    """True where the function has a finite value and this script computes it."""
    if not all(math.isfinite(a) for a in args) or args[0] != math.floor(args[0]):
        return False
    m, q = args[0], args[1]
    if name in ("cem_cva", "cem", "sem"):
        return m >= 0
    if name == "sem_cva":
        return m >= 1
    # Above order 500 the kernel returns NaN, and A_0 is too small for s = 0.
    return (0 if name.startswith("mcm") else 1) <= m <= 500 and q > 0


def evaluate(name: str, args, prec: int):
    """All outputs of an xsref function at one precision."""
    m, q = int(args[0]), float(args[1])
    with mp.workprec(prec):
        if name.endswith("_cva"):
            return (+characteristic(name == "cem_cva", m, q, prec),)
        x = float(args[2])
        if name in ("cem", "sem"):
            pair = angular(name == "cem", m, q, x, prec)
        else:
            pair = radial(name.startswith("mcm"), int(name[3]), m, q, x, prec)
        return tuple(+v for v in pair)


def is_zero(name: str, args, component: int) -> bool:
    """The zeros that follow from parity, where a computed value is rounding noise."""
    if name.endswith("_cva"):
        return False
    m, x = args[0], args[2]
    if name in ("cem", "sem"):
        if name == "sem" and m == 0:
            return True
        # Even or odd about 0, and about 90 degrees with the parity of the order.
        odd = (name == "sem") != (component == 1)
        return (x % 180 == 0 and odd) or (x % 180 == 90 and odd != (m % 2 == 1))
    # The first kind is even (Mc) or odd (Ms) in x; the second is neither.
    return x == 0 and name.endswith("1") and component == (1 if name.startswith("mcm") else 0)


@functools.lru_cache(maxsize=4)
def reference(name: str, *args: float):
    """All outputs, at a precision at which they no longer change."""
    previous = None
    for prec in PRECISIONS:
        now = tuple(
            mp.mpf(0) if is_zero(name, args, k) else v for k, v in enumerate(evaluate(name, args, prec))
        )
        if previous is not None and all(
            a == b or abs(a - b) <= abs(a) * mp.mpf(2) ** -150 for a, b in zip(now, previous)
        ):
            return now
        previous = now
    raise RuntimeError(f"reference did not converge: {name}{args}")


def dd(v) -> tuple[float, float]:
    """The nearest double-double."""
    with mp.workprec(4000):
        hi = float(v)
        if hi == 0.0 or math.isinf(hi):
            return hi, 0.0
        return hi, float(v - mp.mpf(hi))


def self_test():
    """Checks of the formulas that do not use the tables."""
    close = lambda a, b: abs(a - b) <= mp.mpf(10) ** -50 * (1 + abs(a))
    for m, q in [(0, 0.5), (1, 3.0), (2, 25.0), (5, 0.01), (6, 100.0), (7, 40.0)]:
        for even in (True, False):
            if not even and m == 0:
                continue
            a = eigenpair(even, m, q, 640)[0]
            with mp.workprec(640):
                for x in (0.0, 0.3, 1.1):
                    one = radial(even, 1, m, q, x, 640)
                    two = radial(even, 2, m, q, x, 640)
                    # DLMF 28.20.21: the Wronskian is 2/pi.
                    assert close(one[0] * two[1] - one[1] * two[0], 2 / mp.pi), (even, m, q, x)
                    # The series does not depend on s, and holds for x < 0.
                    for kind, want in ((1, one), (2, two)):
                        for s in (0, 5):
                            got = radial_series(even, kind, m, q, mp.mpf(x), 640, s)
                            assert all(close(g, w) for g, w in zip(got, want)), (even, m, q, x, kind, s)
                for kind in (1, 2):
                    got = radial_series(even, kind, m, q, mp.mpf(-0.25), 640)
                    assert all(close(g, w) for g, w in zip(got, radial(even, kind, m, q, -0.25, 640)))
            # The differential equations DLMF 28.2.1 and 28.20.1.
            with mp.workprec(300):
                step = mp.mpf(10) ** -20
                for z in (20.0, 75.0):
                    f = lambda t: angular(even, m, q, t, 300)
                    t = mp.mpf(z)
                    r = step * mp.pi / 180
                    second = (f(t + step)[1] - f(t - step)[1]) / (2 * r)
                    want = -(a - 2 * q * mp.cos(2 * t * mp.pi / 180)) * f(t)[0]
                    assert abs(second - want) <= mp.mpf(10) ** -25 * (1 + abs(want)), (even, m, q, z)
                x = mp.mpf("0.4")
                f = lambda t: radial_series(even, 2, m, q, t, 300)
                second = (f(x + step)[1] - f(x - step)[1]) / (2 * step)
                want = (a - 2 * q * mp.cosh(2 * x)) * f(x)[0]
                assert abs(second - want) <= mp.mpf(10) ** -25 * (1 + abs(want)), (even, m, q)


def near(x: float) -> list[float]:
    """x and its neighbours: both sides of a switch."""
    return [math.nextafter(x, -math.inf), x, math.nextafter(x, math.inf)]


def extra_points():
    """Points outside the xsref tables: every regime where xsf's kernels fail, the switches of
    `cva2`, `fcoef` and of the matrix, and the neighbourhood where the kernels are right."""
    points = []
    for m in (0, 1, 2, 3, 5, 7, 8, 12, 13, 17, 25, 30, 50, 70, 100, 300, 1000, 20000, 100000):
        qs = {1e-10, 0.3, 30.0, 56.23413251903491, 1400.0, 3162.2776601683795, 1e4, 1e6, -56.23413251903491, -1400.0}
        for switch in (1.0, 3.0 * m, float(m * m), 2e-3 if m == 2 else 10.0):
            qs |= set(near(switch)) if 0 < switch < 1e6 else set()
        if m > 1000:
            qs = {1.0, 2.5 * m, 0.3 * m * m, 0.7 * m * m} if m == 20000 else {1.0, 2.5 * m}
        if m in (0, 5, 50):
            qs |= {1e8, math.nextafter(1e8, math.inf)}
        for name in ("cem_cva", "sem_cva"):
            points += [(name, (float(m), q)) for q in sorted(qs) if m or name == "cem_cva"]
    for m in (0, 1, 2, 7, 12, 17, 30, 70, 150, 300, 480):
        qs = [1e-8, *near(1e-7), 1e-3, 0.3, *near(1.0), 56.23413251903491, 200.0, 1400.0, -5.0, -1400.0]
        for q in qs:
            for x in (0.0, 37.0, 90.0, -200.5, 1000000.25):
                # Above 251 coefficients xsf and the port return NaN.
                if m <= 150 or abs(q) <= (200 if m == 300 else 1e-3):
                    points += [(name, (float(m), q, x)) for name in ("cem", "sem") if m or name == "cem"]
    for m in (0, 1, 2, 5, 8, 12, 20, 50, 100):
        for q in (1e-6, 1e-3, 0.1, 1.0, 10.0, 100.0, 400.0, 1500.0):
            for x in (0.0, 0.5, 2.0, 6.0, -0.7, -2.0, -6.0):
                for name in ("mcm1", "mcm2", "msm1", "msm2"):
                    if m or name.startswith("mc"):
                        points.append((name, (float(m), q, x)))
    # q < 0 is reflected about 45 degrees: whole turns (2^60 is 136 degrees and turns) come first.
    for m in (1, 2, 3, 4):
        for q in (-1.0, -1e-20):
            for x in (0.0, 136.0, 360.0 * 2.0**55, 2.0**60, -(2.0**60)):
                points += [(name, (float(m), q, x)) for name in ("cem", "sem")]
    # Finite results whose series have Bessel functions, coefficients or products outside binary64.
    tiny = [(m, 1e-150, x) for m in (0, 1, 2, 3, 4) for x in (0.0, 1.0, -1.0)]
    tiny += [(m, 1e-300, x) for m in (0, 1, 2) for x in (0.0, 1.0, -0.25)]
    tiny += [(m, 1e-300, x) for m in (0, 1) for x in (345.0, -345.0)]
    tiny += [(2, 1e-302, 0.0), (6, 1e-100, 0.0), (10, 1e-58, 0.0), (150, 1.0, 0.0)]
    for m, q, x in tiny:
        for name in ("mcm1", "mcm2", "msm1", "msm2"):
            if m or name.startswith("mc"):
                points.append((name, (float(m), q, x)))
    return points


HEADER = """\
# Mathieu functions (#179) at points outside the xsref tables.
# by scripts/gen_mathieu_reference.py --write on {date}: mpmath {mpmath} at two agreeing precisions;
# python {python}, numpy {numpy}, scipy {scipy} (binary64 eigenvalue to start from only).
# columns: function (xsf's name), m, q, x (empty for *_cva), value_hi, value_lo, derivative_hi, derivative_lo
"""


def extra_lines() -> list[str]:
    points = extra_points()
    lines = []
    for (name, args), row in zip(points, dd_rows(points)):
        cells = [name] + [repr(a) for a in args] + [""] * (3 - len(args))
        cells += [repr(c) for v in row for c in v]
        lines.append(",".join(cells + [""] * (8 - len(cells))))
    return lines


def check_xsref() -> int:
    tasks, stored = [], []
    for table in ("cem_cva", "sem_cva", "cem", "sem", "mcm1", "mcm2", "msm1", "msm2"):
        names = [table] if table.endswith("_cva") else [f"{table}_v", f"{table}_d"]
        nargs = 2 if table.endswith("_cva") else 3
        columns = []
        for name in names:
            text = (DATA / "xsref" / f"{name}.csv").read_text().splitlines()
            columns.append([line.split(",") for line in text if not line.startswith("#")])
        for rows in zip(*columns, strict=True):
            args = [tuple(float(c) for c in r[:nargs]) for r in rows]
            assert len(set(map(repr, args))) == 1, (table, args)
            tasks.append((table, args[0]))
            stored.append([(r[-2], r[-1]) for r in rows])
    for task, want, got in zip(tasks, stored, dd_rows(tasks), strict=True):
        cells = [("", "")] * len(want) if got is None else [(repr(h), repr(l)) for h, l in got]
        if cells != want:
            raise SystemExit(f"xsref reference of {task} is {want}, computed {cells}")
    return len(tasks)


def main():
    parser = argparse.ArgumentParser(description="mpmath references of the Mathieu functions")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify the committed references")
    mode.add_argument("--write", action="store_true", help="write tests/data/mathieu.csv")
    args = parser.parse_args()
    self_test()
    path = DATA / "mathieu.csv"
    lines = extra_lines()
    if args.write:
        header = HEADER.format(
            date=datetime.date.today().isoformat(),
            mpmath=mp.__version__,
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
        )
        path.write_text(header + "\n".join(lines) + "\n")
        print(f"wrote {len(lines)} rows")
        return
    committed = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    for want, got in zip(committed, lines, strict=True):
        if want != got:
            raise SystemExit(f"{path.name}: {want} is now {got}")
    print(f"Mathieu references ok ({check_xsref()} xsref rows, {len(lines)} other rows)")


def dd_row(task):
    """The double-doubles of every output for (name, args), or None where undefined."""
    name, args = task
    return [dd(v) for v in reference(name, *args)] if defined(name, args) else None


def dd_rows(tasks):
    """`dd_row` of every task, in order; neighbouring tasks share their eigenpairs."""
    order = sorted(range(len(tasks)), key=lambda i: (tasks[i][0], tasks[i][1]))
    workers = min(6, multiprocessing.cpu_count())
    with multiprocessing.Pool(workers) as pool:
        found = pool.map(dd_row, [tasks[i] for i in order], chunksize=16)
    out = [None] * len(tasks)
    for i, r in zip(order, found):
        out[i] = r
    return out


if __name__ == "__main__":
    main()
