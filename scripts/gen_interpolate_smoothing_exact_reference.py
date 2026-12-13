# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate and check the high-precision references of `make_smoothing_spline`.

Run from the repository root:

    uv run scripts/gen_interpolate_smoothing_exact_reference.py
    uv run scripts/gen_interpolate_smoothing_exact_reference.py --check

SciPy 1.16.3 forms `X + lam W^-1 E` in binary64 and loses about `eps lam / (w h^3)` of the result, so it is no reference
for a large penalty or for nearly coincident abscissae (docs/upstream-issues.md). The rows here are computed with mpmath
from Reinsch's equations (C. H. Reinsch, Smoothing by spline functions, Numer. Math. 10, 177-183, 1967),

    (R + lam Q^T W^-1 Q) g = Q^T y,    f = y - lam W^-1 Q g,

for the fitted values `f` and the second derivatives `g` at the abscissae. The crate solves a different system, so the two
share no formula but the conversion to B-spline coefficients, which `f` and `g` determine by blossoming. The inputs are the
exact binary64 numbers in the file. Every result is computed with 120 and with 160 digits, and the two must round to
the same binary64 number.

One file, `crates/tsci-interpolate/tests/data/bspline/smoothing_exact.csv`, with one row per `(x, w, y, lam)`:

* `ratio`: `lam / (max(w) H^3)`, `H` the mean spacing (the size of the penalty against the data term);
* `out_c`: the `n + 2` B-spline coefficients on the knots `[x_0] * 3, x, [x_{n-1}] * 3`;
* `gcv`: the criterion `(||y - f||^2 / n) / (1 - tr(A) / n)^2` at `lam`, with `n - tr(A) = lam tr(B^-1 Q^T W^-1 Q)` and
  `B` the matrix above; empty for `lam = 0`, where it is `0 / 0`;
* `sens_c`, `sens_gcv`: the conditioning of the two results, as the relative change (of the coefficients in the maximum norm)
  when every `x`, `w` and `y` moves by up to `2^-52` of itself: the largest over four fixed random sign patterns.

In the `gcv_*` rows `lam` is instead the minimizer that SciPy's bounded Brent method (a transcription of
`_minimize_scalar_bounded`, `xatol = 1e-5`) finds on `(0, n)` when it is given the exact criterion, and `lam_tol` is the
distance within which a binary64 evaluation can stop: four times Brent's final tolerance plus twice the distance over which
the criterion stays within `1e-12` of its value there, the relative tolerance that the tests allow it. That is all of
`(0, n)` where the fit is the least-squares line for every `lam` in it.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
from pathlib import Path

import mpmath
from mpmath import mp, mpf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_data  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "crates/tsci-interpolate/tests/data/bspline/smoothing_exact.csv"
COLUMNS = ["id", "x", "w", "y", "lam", "ratio", "out_c", "gcv", "sens_c", "sens_gcv", "lam_tol"]
DIGITS = (120, 160)
CRITERION_RTOL = 1e-12


def cholesky(band, n):
    """Lower Cholesky factor of the matrix with two sub-diagonals; `band[d][j]` is entry `(j + d, j)`."""
    low = [row[:] for row in band]
    for j in range(n):
        for d in range(3):
            if j + d < n:
                for k in range(1, 3 - d):
                    if j >= k:
                        low[d][j] -= low[k + d][j - k] * low[k][j - k]
        low[0][j] = mp.sqrt(low[0][j])
        for d in (1, 2):
            if j + d < n:
                low[d][j] /= low[0][j]
    return low


def solve(low, n, rhs):
    out = rhs[:]
    for i in range(n):
        for k in (1, 2):
            if i >= k:
                out[i] -= low[k][i - k] * out[i - k]
        out[i] /= low[0][i]
    for i in reversed(range(n)):
        for k in (1, 2):
            if i + k < n:
                out[i] -= low[k][i] * out[i + k]
        out[i] /= low[0][i]
    return out


def fit(x, w, y, lam):
    """`(coefficients, criterion)` at the working precision."""
    x, w, y = ([mpf(v) for v in values] for values in (x, w, y))
    lam = mpf(lam)
    n = len(x)
    m = n - 2
    h = [b - a for a, b in zip(x, x[1:])]
    q = [(1 / h[j], -1 / h[j] - 1 / h[j + 1], 1 / h[j + 1]) for j in range(m)]
    # Q^T W^-1 Q and R + lam Q^T W^-1 Q, the two lower sub-diagonals
    penalty = [[mpf(0)] * m for _ in range(3)]
    system = [[mpf(0)] * m for _ in range(3)]
    for j in range(m):
        for d in range(3):
            if j + d < m:
                penalty[d][j] = sum(q[j][a] * q[j + d][a - d] / w[j + a] for a in range(d, 3))
        system[0][j] = (h[j] + h[j + 1]) / 3 + lam * penalty[0][j]
        if j + 1 < m:
            system[1][j] = h[j + 1] / 6 + lam * penalty[1][j]
        system[2][j] = lam * penalty[2][j]
    low = cholesky(system, m)
    slope = [(b - a) / step for a, b, step in zip(y, y[1:], h)]
    inner = solve(low, m, [b - a for a, b in zip(slope, slope[1:])])
    residual = [mpf(0)] * n
    for j in range(m):
        for a in range(3):
            residual[j + a] += lam * q[j][a] * inner[j] / w[j + a]
    f = [a - b for a, b in zip(y, residual)]
    g = [mpf(0), *inner, mpf(0)]
    # the polar form of the cubic on [x_i, x_{i+1}] at the knot triples (the conversion to B-spline coefficients)
    right = [(f[i + 1] - f[i]) / h[i] - h[i] * (2 * g[i] + g[i + 1]) / 6 for i in range(n - 1)]
    c = [f[0], f[0] + right[0] * h[0] / 3]
    for i in range(1, n - 1):
        c.append(f[i] + right[i] * (h[i] - h[i - 1]) / 3 - g[i] * h[i - 1] * h[i] / 6)
    end = (f[-1] - f[-2]) / h[-1] + h[-1] * g[-2] / 6
    c += [f[-1] - end * h[-1] / 3, f[-1]]
    if lam == 0:
        return c, None
    # n - tr(A) = lam tr(B^-1 Q^T W^-1 Q), column by column
    trace = mpf(0)
    for j in range(m):
        column = [mpf(0)] * m
        for d in range(-2, 3):
            if 0 <= j + d < m:
                column[j + d] = penalty[abs(d)][min(j, j + d)]
        trace += lam * solve(low, m, column)[j]
    return c, n * sum(r * r for r in residual) / trace**2


def rounded_fit(x, w, y, lam):
    results = []
    for digits in DIGITS:
        with mp.workdps(digits):
            c, gcv = fit(x, w, y, lam)
            results.append(([float(v) for v in c], None if gcv is None else float(gcv)))
    if results[0] != results[1]:
        raise SystemExit(f"{DIGITS[0]} and {DIGITS[1]} digits disagree for lam = {lam!r}, n = {len(x)}")
    return results[0]


def minimize_bounded(f, a, b, xatol=1e-5):
    """SciPy 1.16.3 `_minimize_scalar_bounded`; returns the minimizer and the final `tol1`."""
    sqrt_eps, golden = math.sqrt(2.2e-16), 0.5 * (3.0 - math.sqrt(5.0))
    fulc = nfc = xf = a + golden * (b - a)
    rat = e = 0.0
    fx = ffulc = fnfc = f(xf)
    xm = 0.5 * (a + b)
    tol1 = sqrt_eps * abs(xf) + xatol / 3.0
    tol2 = 2.0 * tol1
    for _ in range(500):
        if not abs(xf - xm) > tol2 - 0.5 * (b - a):
            return xf, tol1
        use_golden = True
        if abs(e) > tol1:
            r = (xf - nfc) * (fx - ffulc)
            q = (xf - fulc) * (fx - fnfc)
            p = (xf - fulc) * q - (xf - nfc) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            r, e = e, rat
            if abs(p) < abs(0.5 * q * r) and p > q * (a - xf) and p < q * (b - xf):
                use_golden = False
                rat = p / q
                x = xf + rat
                if x - a < tol2 or b - x < tol2:
                    rat = tol1 * (1.0 if xm - xf >= 0.0 else -1.0)
        if use_golden:
            e = a - xf if xf >= xm else b - xf
            rat = golden * e
        x = xf + (1.0 if rat >= 0.0 else -1.0) * max(abs(rat), tol1)
        fu = f(x)
        if fu <= fx:
            a, b = (xf, b) if x >= xf else (a, xf)
            fulc, ffulc, nfc, fnfc, xf, fx = nfc, fnfc, xf, fx, x, fu
        else:
            a, b = (x, b) if x < xf else (a, x)
            if fu <= fnfc or nfc == xf:
                fulc, ffulc, nfc, fnfc = nfc, fnfc, x, fu
            elif fu <= ffulc or fulc == xf or fulc == nfc:
                fulc, ffulc = x, fu
        xm = 0.5 * (a + b)
        tol1 = sqrt_eps * abs(xf) + xatol / 3.0
        tol2 = 2.0 * tol1
    raise SystemExit("the bounded minimizer did not converge")


class Uniform:
    """Park-Miller generator: the same inputs on every host and Python version."""

    def __init__(self, seed):
        self.state = seed

    def __call__(self):
        self.state = self.state * 48271 % 2147483647
        return self.state / 2147483647


def power(base, exponent):
    with mp.workdps(50):
        return float(mpf(base) ** mpf(exponent))


def signal(u, uniform, noise=0.2):
    """A falling line, a wave and noise, at `u` in `[0, 1]`."""
    with mp.workdps(50):
        return [float(1 - v + mpf("0.3") * mp.sin(9 * mpf(v)) + noise * (mpf(uniform()) - mpf("0.5"))) for v in u]


def grids():
    """`(name, u in [0, 1], w)`."""
    uniform = Uniform(20261212)
    yield "uniform", [i / 11 for i in range(12)], [1.0] * 12
    yield "five", [0.0, 0.2, 0.35, 0.8, 1.0], [1.0] * 5
    yield "random", [0.0, *sorted(uniform() for _ in range(28)), 1.0], [1.0] * 30
    yield "graded", [0.0, *(power(10, f"{-9 + 0.5 * i}") for i in range(19))], [1.0] * 20
    for gap in (1e-9, 1e-13):
        u = [i / 11 for i in range(12)]
        u[5] = u[4] + gap
        yield f"pair_{gap:g}", u, [1.0] * 12
    # groups of close abscissae and weights over eight decades
    u, w = [], []
    for start in (0.0, 0.1, 0.45, 0.5, 0.9):
        for j in range(4):
            u.append(start + j * j * power(10, -9 + 1.5 * len(u) / 4))
            w.append(power(10, 8 * uniform() - 4))
    yield "groups", u, w
    yield "weights", [0.0, *sorted(uniform() for _ in range(18)), 1.0], [power(10, 6 * uniform() - 3) for _ in range(20)]


def sensitivity(x, w, y, lam):
    """The relative changes of the coefficients and of the criterion under relative input changes of `2^-52`."""
    uniform = Uniform(8)
    change_c = change_gcv = mpf(0)
    with mp.workdps(DIGITS[0]):
        c, gcv = fit(x, w, y, lam)
        largest = max(abs(v) for v in c)
        for _ in range(4):
            moved = [[mpf(v) * (1 + (int(3 * uniform()) - 1) * mpf(2) ** -52) for v in values] for values in (x, w, y)]
            c2, gcv2 = fit(*moved, lam)
            change_c = max(change_c, max(abs(a - b) for a, b in zip(c, c2)) / largest)
            if gcv is not None:
                change_gcv = max(change_gcv, abs(gcv2 / gcv - 1))
        return mp.nstr(change_c, 3), "" if gcv is None else mp.nstr(change_gcv, 3)


def row_for(name, x, w, y, lam, lam_tol=""):
    c, gcv = rounded_fit(x, w, y, lam)
    sens_c, sens_gcv = sensitivity(x, w, y, lam)
    cell = reference_data.float_cell
    vector = reference_data.vector_cell
    with mp.workdps(50):
        spacing = (mpf(x[-1]) - mpf(x[0])) / (len(x) - 1)
        ratio = mp.nstr(mpf(lam) / mpf(max(w)) / spacing**3, 3)
    return {
        "id": name, "x": vector(x), "w": vector(w), "y": vector(y), "lam": cell(lam), "ratio": ratio,
        "out_c": vector(c), "gcv": "" if gcv is None else cell(gcv),
        "sens_c": sens_c, "sens_gcv": sens_gcv, "lam_tol": lam_tol,
    }


def gcv_row(name, x, w, y):
    def criterion(lam):
        return rounded_fit(x, w, y, lam)[1]

    n = len(x)
    lam, tol1 = minimize_bounded(criterion, 0.0, float(n))
    value = criterion(lam)
    flat = tol1
    while flat < n and any(
        abs(criterion(v) - value) < CRITERION_RTOL * value for v in (lam - flat, lam + flat) if 0.0 < v < n
    ):
        flat *= 2.0
    tol = min(4 * tol1 + (2 * flat if flat > tol1 else 0.0), float(n))
    return row_for(name, x, w, y, lam, reference_data.float_cell(tol))


def build_rows():
    rows = []
    uniform = Uniform(94)
    for name, u, w in grids():
        y = signal(u, uniform)
        for span in (1.0, 1e-3):
            x = [span * v for v in u]
            for exponent in (None, -12, -4, 0, 4, 8, 14, 20, 60):
                # the two spans are the same problem up to rounding: one carries the even half of the penalties
                if span != 1.0 and exponent not in (-4, 8, 14):
                    continue
                lam = 0.0 if exponent is None else float(mpf(max(w)) * mpf(span / (len(x) - 1)) ** 3 * mpf(10) ** exponent)
                rows.append(row_for(f"{name}_span{span:g}_ratio{'0' if exponent is None else f'1e{exponent}'}", x, w, y, lam))
    # the scales of x, y and w: lam / (w H^3) underflows or overflows binary64, or an intermediate would
    u, w = [i / 11 for i in range(12)], [1.0] * 12
    y = signal(u, uniform)
    for name, span, scale, weight, lam in (
        ("tiny_x", 1e-120, 1.0, 1.0, 1.0),
        ("huge_x", 1e120, 1.0, 1.0, 1.0),
        ("huge_lam", 1.0, 1.0, 1.0, 1e300),
        ("tiny_w", 1.0, 1.0, 1e-150, 1.0),
        ("huge_w", 1.0, 1.0, 1e150, 1e147),
        ("offset_x", 1.0, 1.0, 1.0, 1e8),
        ("huge_y", 1.0, 1e100, 1.0, 1e-3),
    ):
        x = [span * v + (1000.0 if name == "offset_x" else 0.0) for v in u]
        rows.append(row_for(f"scale_{name}", x, [weight] * 12, [scale * v for v in y], lam))
    # the automatic choice
    for name, u, w in grids():
        if name in ("five", "pair_1e-13"):
            continue
        for span in (1.0, 10.0):
            rows.append(gcv_row(f"gcv_{name}_span{span:g}", [span * v for v in u], w, signal(u, uniform)))
    # SciPy 1.16.3 raises on these two, and stops at a rounding artifact on the third (docs/upstream-issues.md)
    u = [i / 9 for i in range(10)]
    with mp.workdps(50):
        y = [float(mp.sin(mpf(v))) for v in u]
    rows.append(gcv_row("gcv_short_span1e-06", [1e-6 * v for v in u], [1.0] * 10, y))
    rows.append(gcv_row("gcv_short_tiny_w", u, [1e-150] * 10, y))
    rows.append(gcv_row(
        "gcv_short_random6",
        [0.030953831351957645, 0.06800866800362354, 0.08514093731569387, 0.08739992404643257, 0.08746737157794082,
         0.08849929965752801],
        [1.146788266184065, 0.8132048198866852, 0.3447856626459938, 0.5354118297403947, 0.6569414152127228,
         2.184731807452683],
        [13.663717418006204, -26.52198779946011, -23.06730594744062, -19.296696865088222, -12.0670306442175,
         -14.628756033614808]))
    return rows


def render(rows):
    preamble = (
        "# make_smoothing_spline against Reinsch's equations in high precision (mpmath)\n"
        + reference_data.header(
            "scripts/gen_interpolate_smoothing_exact_reference.py",
            mpmath=mpmath.__version__,
            python=platform.python_version(),
        )
    )
    return reference_data.write_csv(None, COLUMNS, rows, preamble=preamble)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare generated reference values without writing")
    args = parser.parse_args()
    text = render(build_rows())
    if not args.check:
        OUTPUT.write_text(text)
        print(f"wrote {OUTPUT.relative_to(ROOT)}")
        return 0
    columns, old = reference_data.read_csv(OUTPUT)
    _, new = reference_data.parse_csv(text)
    # the inputs and the arithmetic do not depend on the host, so the file is reproduced exactly
    if columns != COLUMNS or old != new:
        raise SystemExit(f"{OUTPUT.relative_to(ROOT)} differs from the generated values")
    print(f"mpmath {mpmath.__version__}, Python {platform.python_version()}")
    print(f"OK: {len(new)} rows reproduced exactly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
