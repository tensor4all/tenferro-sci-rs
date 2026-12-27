# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "mpmath==1.3.0"]
# ///
"""Generate and check reference data for tsci_interpolate::ChebyshevSeries (#309).

SciPy has no counterpart. `functions.csv` and `roots.csv` are mpmath values, each computed at two precisions that must
agree. `numpy.csv` records `numpy.polynomial.chebyshev` runs. Run `uv run scripts/gen_interpolate_chebyshev_reference.py`
to write the files, or add `--check` to compare without writing.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from numpy.polynomial import chebyshev as npc

import reference_data

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-interpolate" / "tests" / "data" / "chebyshev"
SCRIPT = "scripts/gen_interpolate_chebyshev_reference.py"

DIGITS = (50, 75)
# The "true" coefficients are those of the interpolant on this grid; its aliasing is below 1e-60 for every function here.
FINE_DEGREE = 512 * 2
# True coefficients are recorded up to the last one above this size, relative to the largest.
KEEP = mp.mpf("1e-22")
# NumPy's own rounding differs between hosts: relative to the largest entry of the recorded vector.
NUMPY_CHECK_TOL = 1e-14

FUNCTION_COLUMNS = [
    "id", "dtype", "a", "b", "grid_degree", "grid_coef_re", "grid_coef_im", "coef_re", "coef_im",
    "x", "f_re", "f_im", "df_re", "df_im", "int_re", "int_im", "integral_re", "integral_im",
]
ROOT_COLUMNS = ["id", "a", "b", "roots"]
NUMPY_COLUMNS = ["id", "coef", "x", "chebval", "chebder1", "chebder2", "chebint", "interp_degree", "chebinterpolate"]


def functions():
    """id, dtype, a, b, coarse grid degree, and f, f', and an antiderivative as mpmath closed forms."""
    big, tiny, short = mp.mpf(1e300), mp.mpf(2) ** 1000, mp.mpf(2) ** 30
    pole, ten_i = mp.mpf(1.01), mp.mpc(0, 10)
    return [
        ("exp", "real", -1.0, 1.0, 8, mp.exp, mp.exp, mp.exp),
        ("runge", "real", -1.0, 1.0, 16, lambda x: 1 / (1 + 25 * x * x), lambda x: -50 * x / (1 + 25 * x * x) ** 2,
         lambda x: mp.atan(5 * x) / 5),
        ("sin50", "real", -1.0, 1.0, 32, lambda x: mp.sin(50 * x), lambda x: 50 * mp.cos(50 * x),
         lambda x: -mp.cos(50 * x) / 50),
        ("pole", "real", -1.0, 1.0, 32, lambda x: 1 / (x - pole), lambda x: -1 / (x - pole) ** 2,
         lambda x: mp.log(pole - x)),
        ("cis10", "complex", -1.0, 1.0, 12, lambda x: mp.exp(ten_i * x), lambda x: ten_i * mp.exp(ten_i * x),
         lambda x: mp.exp(ten_i * x) / ten_i),
        ("exp_shifted", "real", 2.0, 5.0, 8, mp.exp, mp.exp, mp.exp),
        ("sin_far", "real", 100.0, 150.0, 24, mp.sin, mp.cos, lambda x: -mp.cos(x)),
        ("cos_long", "real", -1e300, 1e300, 8, lambda x: mp.cos(3 * x / big), lambda x: -3 / big * mp.sin(3 * x / big),
         lambda x: big / 3 * mp.sin(3 * x / big)),
        ("exp_short", "real", 0.0, 2.0**-1000, 8, lambda x: mp.exp(x * tiny), lambda x: tiny * mp.exp(x * tiny),
         lambda x: mp.exp(x * tiny) / tiny),
        ("exp_short_shifted", "real", 1.0, 1.0 + 2.0**-30, 8, lambda x: mp.exp((x - 1) * short),
         lambda x: short * mp.exp((x - 1) * short), lambda x: mp.exp((x - 1) * short) / short),
    ]


def interpolant(f, a, b, n):
    """Chebyshev coefficients of the degree-n interpolant at the n + 1 exact Lobatto points."""
    cosines = [mp.cos(mp.pi * m / n) for m in range(2 * n)]
    values = [f(a * (1 - cosines[j]) / 2 + b * (1 + cosines[j]) / 2) for j in range(n + 1)]
    values[0] /= 2
    values[n] /= 2
    out = [2 * mp.fsum(values[j] * cosines[(k * j) % (2 * n)] for j in range(n + 1)) / n for k in range(n + 1)]
    out[0] /= 2
    out[n] /= 2
    return out


def query_points(a: float, b: float) -> list[float]:
    """Both ends and 14 fixed interior points, as binary64 numbers inside [a, b]."""
    fractions = [0.0, 0.001, 0.02, 0.1, 0.17, 0.25, 0.333, 0.4, 0.5, 0.55, 0.65, 0.71, 0.8, 0.93, 0.999, 1.0]
    return [min(max(a * (1 - s) + b * s, a), b) for s in fractions]


def function_row(case) -> dict[str, list]:
    name, dtype, a, b, grid, f, df, antiderivative = case
    lo, hi = mp.mpf(a), mp.mpf(b)
    fine = interpolant(f, lo, hi, FINE_DEGREE)
    largest = max(abs(c) for c in fine)
    count = max(k for k, c in enumerate(fine) if abs(c) > KEEP * largest) + 1
    if count > FINE_DEGREE // 2:
        raise AssertionError(f"{name}: the fine grid does not resolve the function")
    xs = query_points(a, b)
    base = antiderivative(lo)
    return {
        "id": name, "dtype": dtype, "a": a, "b": b, "grid_degree": grid,
        "grid_coef": interpolant(f, lo, hi, grid),
        "coef": fine[:count],
        "x": xs,
        "f": [f(mp.mpf(x)) for x in xs],
        "df": [df(mp.mpf(x)) for x in xs],
        "int": [antiderivative(mp.mpf(x)) - base for x in xs],
        "integral": [antiderivative(hi) - base],
    }


VALUES = ("grid_coef", "coef", "f", "df", "int", "integral")


def agree(name: str, low: list, high: list) -> None:
    """Two working precisions must agree far below binary64 rounding, relative to the largest entry."""
    if len(low) != len(high):
        raise AssertionError(f"{name}: the two precisions give different lengths")
    scale = max(abs(v) for v in high)
    if any(abs(p - q) > mp.mpf("1e-35") * scale for p, q in zip(low, high)):
        raise AssertionError(f"{name}: the two precisions disagree")


def function_rows() -> list[dict[str, object]]:
    runs = []
    for digits in DIGITS:
        mp.mp.dps = digits
        runs.append([function_row(case) for case in functions()])
    rows = []
    for low, high in zip(*runs):
        row = {key: high[key] for key in ("id", "dtype", "a", "b", "grid_degree", "x")}
        for key in VALUES:
            agree(f"{high['id']}.{key}", low[key], high[key])
            row[f"{key}_re"] = [float(mp.re(v)) for v in high[key]]
            row[f"{key}_im"] = [float(mp.im(v)) for v in high[key]]
        rows.append(row)
    return rows


def root_rows() -> list[dict[str, object]]:
    cases = [
        ("cos20_line", -1.0, 1.0, lambda x: mp.cos(20 * x) - 3 * x / 10),
        ("exp_minus_2", 0.0, 3.0, lambda x: mp.exp(x) - 2),
        ("bessel_j0", 0.0, 100.0, lambda x: mp.besselj(0, x)),
    ]
    rows = []
    for name, a, b, f in cases:
        found = []
        for digits in DIGITS:
            mp.mp.dps = digits
            grid = [mp.mpf(a) + (mp.mpf(b) - a) * i / 997 for i in range(998)]
            signs = [f(x) for x in grid]
            found.append([mp.findroot(f, (p, q), solver="anderson", tol=mp.mpf(10) ** (-2 * digits + 10))
                          for p, q, u, v in zip(grid, grid[1:], signs, signs[1:]) if u * v < 0])
        agree(name, *found)
        rows.append({"id": name, "a": a, "b": b, "roots": [float(r) for r in found[1]]})
    return rows


def numpy_rows() -> list[dict[str, object]]:
    x = np.array([-1.0, -0.93, -0.4, -0.001, 0.0, 0.3, 0.75, 0.999, 1.0])
    k = np.arange(24)
    cases = [
        ("decaying", np.cos(k * k) * 0.6**k, 10, np.exp),
        ("flat", np.round(np.cos(1.7 * k + 0.3), 6), 40, lambda t: 1 / (1 + 25 * t * t)),
        ("cubic", np.array([1.0, -2.0, 0.5, 0.25]), 3, lambda t: t**3 - t),
    ]
    return [
        {
            "id": name, "coef": c, "x": x, "chebval": npc.chebval(x, c), "chebder1": npc.chebder(c),
            "chebder2": npc.chebder(c, 2), "chebint": npc.chebint(c, lbnd=-1), "interp_degree": degree,
            "chebinterpolate": npc.chebinterpolate(f, degree),
        }
        for name, c, degree, f in cases
    ]


def render() -> dict[str, str]:
    python = platform.python_version()
    exact = reference_data.header(SCRIPT, mpmath=mp.__version__, python=python)
    return {
        "functions.csv": reference_data.write_csv(None, FUNCTION_COLUMNS, function_rows(), preamble=exact),
        "roots.csv": reference_data.write_csv(None, ROOT_COLUMNS, root_rows(), preamble=exact),
        "numpy.csv": reference_data.write_csv(
            None, NUMPY_COLUMNS, numpy_rows(), preamble=reference_data.header(SCRIPT, numpy=np.__version__, python=python)),
    }


def same(file: str, column: str, old: str, new: str) -> bool:
    """mpmath cells are deterministic; NumPy cells may differ by rounding."""
    if old == new:
        return True
    if file != "numpy.csv" or column in ("id", "interp_degree"):
        return False
    p, q = ([float(v) for v in cell.split(";")] for cell in (old, new))
    scale = max((abs(v) for v in p), default=0.0)
    return len(p) == len(q) and all(math.isfinite(v) and abs(u - v) <= NUMPY_CHECK_TOL * scale for u, v in zip(p, q))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare regenerated data without writing")
    args = parser.parse_args()
    rendered = render()
    if not args.check:
        DATA.mkdir(parents=True, exist_ok=True)
        for file, text in rendered.items():
            (DATA / file).write_text(text)
            print(f"wrote {(DATA / file).relative_to(ROOT)}")
        return 0
    errors = cells = 0
    for file, text in rendered.items():
        (old_columns, old), (columns, new) = reference_data.read_csv(DATA / file), reference_data.parse_csv(text)
        if old_columns != columns or len(old) != len(new):
            print(f"{file}: columns or row count differ")
            errors += 1
            continue
        for before, after in zip(old, new):
            for column in columns:
                cells += 1
                if not same(file, column, before[column], after[column]):
                    errors += 1
                    print(f"{file}: {after['id']}.{column} differs")
    print(f"{errors} differences in {cells} cells" if errors else f"{cells} cells match")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
