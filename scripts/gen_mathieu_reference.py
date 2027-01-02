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
  ``s = 0`` for ``x >= 0``, and for ``x < 0`` the parity of the first kind and the matching
  reflection of the second.

Every value is computed at increasing precision until two agree to 2^-150.
"""

from __future__ import annotations

import argparse
import csv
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
PRECISIONS = (256, 640, 1600, 4000)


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
    return radial_series(even, kind, m, q, mp.mpf(x), prec)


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


@functools.lru_cache(maxsize=4)
def reference(name: str, *args: float):
    """All outputs, at a precision at which they no longer change."""
    previous = None
    for prec in PRECISIONS:
        now = evaluate(name, args, prec)
        if previous is not None and all(
            a == b or abs(a - b) <= abs(a) * mp.mpf(2) ** -150 or max(abs(a), abs(b)) < mp.mpf(2) ** -200
            for a, b in zip(now, previous)
        ):
            # An exact zero (se_m(0), ce_m'(0), ...) leaves rounding noise of the working precision.
            return tuple(mp.mpf(0) if abs(v) < mp.mpf(2) ** -200 and abs(p) > 2 * abs(v) else v
                         for v, p in zip(now, previous))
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
                        got = radial_series(even, kind, m, q, mp.mpf(x), 640, s=2)
                        assert all(close(g, w) for g, w in zip(got, want)), (even, m, q, x, kind)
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
