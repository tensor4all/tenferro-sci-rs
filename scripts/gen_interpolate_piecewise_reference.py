# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check the SciPy fixtures for piecewise polynomial interpolation.

Run from the repository root:

    uv run scripts/gen_interpolate_piecewise_reference.py
    uv run scripts/gen_interpolate_piecewise_reference.py --check

SciPy target: v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34,
`scipy/interpolate/_interpolate.py`, `_ppoly.pyx`, and `_cubic.py`. Inputs are
fixed literal arrays (no PRNG and no generated transcendental values). The
committed rows record constructor coefficients, values, derivatives, one
antiderivative, an integral, and selected real roots. The tests separately
check simple roots against their analytic values and residuals.
"""

from __future__ import annotations

import argparse
import datetime
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.interpolate import Akima1DInterpolator, CubicHermiteSpline, PPoly, PchipInterpolator
import reference_data

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-interpolate" / "tests" / "data" / "piecewise" / "cases.csv"
SCIPY_VERSION = "1.16.3"
NUMPY_VERSION = "2.3.5"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
HEADER = [
    "id", "kind", "method", "dtype", "x", "batch_shape", "extrapolate", "c_re", "c_im",
    "y_re", "y_im", "dydx_re", "dydx_im", "query", "eval_re", "eval_im",
    "d1_re", "d1_im", "d2_re", "d2_im", "anti_re", "anti_im", "a", "b",
    "integral_re", "integral_im", "roots",
]


def cells(values: np.ndarray | list[float] | list[complex] | None) -> str:
    if values is None:
        return ""
    a = np.ravel(np.asarray(values))
    return ";".join(repr(float(v)) for v in a)


def pair(values: np.ndarray | list[float] | list[complex] | None) -> tuple[str, str]:
    if values is None:
        return "", ""
    a = np.ravel(np.asarray(values))
    return cells(a.real), cells(a.imag if np.iscomplexobj(a) else np.zeros(a.shape))


def root_cell(values) -> str:
    if values is None:
        return ""
    roots = np.asarray(values)
    if roots.dtype == object:
        return "|".join(cells(np.asarray(group, dtype=float)) for group in roots.ravel(order="C"))
    try:
        return cells(np.asarray(roots, dtype=float))
    except ValueError as exc:
        raise ValueError(f"cannot serialize roots {values!r}") from exc


def make_row(
    *,
    cid: str,
    kind: str,
    method: str,
    x,
    query,
    coeff=None,
    y=None,
    dydx=None,
    batch_shape=(),
    extrapolate=True,
    a=None,
    b=None,
    roots=True,
):
    x = np.asarray(x, dtype=float)
    query = np.asarray(query, dtype=float)
    if kind == "ppoly":
        obj = PPoly(np.asarray(coeff), x, extrapolate=extrapolate)
    elif kind == "hermite":
        obj = CubicHermiteSpline(x, np.asarray(y), np.asarray(dydx))
    elif kind == "pchip":
        obj = PchipInterpolator(x, np.asarray(y), axis=0, extrapolate=extrapolate)
    elif kind == "akima":
        obj = Akima1DInterpolator(x, np.asarray(y), method=method, axis=0, extrapolate=extrapolate)
    else:
        raise ValueError(f"unknown kind {kind}")

    c_re, c_im = pair(obj.c)
    y_re, y_im = pair(y)
    dy_re, dy_im = pair(dydx)
    eval_re, eval_im = pair(obj(query))
    d1_re, d1_im = pair(obj.derivative(1)(query))
    d2_re, d2_im = pair(obj.derivative(2)(query))
    anti_re, anti_im = pair(obj.antiderivative()(query))
    if a is None or b is None:
        integral_re, integral_im = "", ""
        a_cell, b_cell = "", ""
    else:
        integral_re, integral_im = pair(obj.integrate(a, b))
        a_cell, b_cell = repr(float(a)), repr(float(b))
    root_values = obj.roots() if roots and kind == "ppoly" else None
    values = {
        "id": cid,
        "kind": kind,
        "method": method,
        "dtype": "complex" if np.iscomplexobj(y) or np.iscomplexobj(coeff) else "real",
        "x": cells(x),
        "batch_shape": ";".join(str(int(v)) for v in batch_shape),
        "extrapolate": "periodic" if extrapolate == "periodic" else str(bool(extrapolate)).lower(),
        "c_re": c_re,
        "c_im": c_im,
        "y_re": y_re,
        "y_im": y_im,
        "dydx_re": dy_re,
        "dydx_im": dy_im,
        "query": cells(query),
        "eval_re": eval_re,
        "eval_im": eval_im,
        "d1_re": d1_re,
        "d1_im": d1_im,
        "d2_re": d2_re,
        "d2_im": d2_im,
        "anti_re": anti_re,
        "anti_im": anti_im,
        "a": a_cell,
        "b": b_cell,
        "integral_re": integral_re,
        "integral_im": integral_im,
        "roots": root_cell(root_values),
    }
    return ",".join(values[k] for k in HEADER)


def build() -> list[str]:
    rows = []
    # PPoly evaluates at repeated knots in traversal order: side='right' skips
    # zero-width intervals; reversed integration retains its sign.
    rows.append(make_row(
        cid="ppoly_descending_repeated", kind="ppoly", method="",
        x=[2, 1, 1, 0], coeff=[[1, 2, 3]], query=[2, 1.5, 1, 0.5, 0],
        a=0, b=2,
    ))
    # Coefficients and values carry two trailing batch entries, in row-major
    # [power, interval, batch] / [query, batch] order.
    rows.append(make_row(
        cid="ppoly_batch_no_extrap", kind="ppoly", method="",
        x=[-1, 0.5, 2],
        coeff=np.array([
            [[1, 1], [1, 1]],
            [[0, -1], [-1, 0]],
            [[-0.25, 0], [0, -1]],
        ], dtype=float),
        batch_shape=[2], query=[-2, -1, 0, 0.5, 1, 2, 3], extrapolate=False,
        a=-1, b=2,
    ))
    rows.append(make_row(
        cid="ppoly_periodic", kind="ppoly", method="",
        x=[0, 1, 2], coeff=[[0, 0], [0, 1]], query=[-2.5, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 4.5],
        extrapolate="periodic", a=-0.5, b=4.5,
    ))
    # Zero polynomials on positive and zero-width intervals exercise SciPy's
    # [start, NaN] convention without a companion eigenvalue calculation.
    rows.append(make_row(
        cid="ppoly_zero_interval_roots", kind="ppoly", method="",
        x=[0, 1, 1, 2], coeff=[[0, 0, 1]], query=[0, 0.5, 1, 1.5, 2],
        a=0, b=2,
    ))
    rows.append(make_row(
        cid="ppoly_jump_roots", kind="ppoly", method="",
        x=[0, 1, 2], coeff=[[1, -1]], query=[0, 0.5, 1, 1.5, 2],
    ))
    rows.append(make_row(
        cid="ppoly_jump_repeated_knot_roots", kind="ppoly", method="",
        x=[0, 1, 1, 2], coeff=[[1, 1, -1]], query=[0, 0.5, 1, 1.5, 2],
    ))
    rows.append(make_row(
        cid="ppoly_shared_boundary_root", kind="ppoly", method="",
        x=[0, 1, 2], coeff=[[1, 1], [-1, 0]], query=[0, 1, 2],
    ))
    rows.append(make_row(
        cid="ppoly_quadratic_roots", kind="ppoly", method="",
        x=[0, 1], coeff=[[1], [-1.4], [0.45]], query=[0, 0.5, 0.9, 1],
    ))

    rows.append(make_row(
        cid="hermite_real_nonuniform", kind="hermite", method="",
        x=[0, 0.75, 2], y=[0, 2, 1], dydx=[-1, 0.5, 2],
        query=[-0.5, 0, 0.25, 0.75, 1.5, 2, 2.5], a=-0.5, b=2.5,
    ))
    rows.append(make_row(
        cid="hermite_complex_batch", kind="hermite", method="",
        x=[-1, 0, 2],
        y=np.array([[1 + 1j, 0 - 1j], [2 - 1j, 1 + 2j], [0 + 2j, 3 - 1j]]),
        dydx=np.array([[0.5 - 1j, 1 + 0j], [1 + 2j, -0.5 + 1j], [-1 + 0.5j, 2 + 1j]]),
        batch_shape=[2], query=[-1, -0.5, 0, 1, 2], a=-1, b=2,
    ))

    x = [0, 1, 2, 4, 5]
    y = [0, 1, 1, 3, 3]
    q = [-1, 0, 0.5, 1, 1.5, 2, 3, 4, 4.5, 5, 6]
    rows.append(make_row(
        cid="pchip_flat_monotone", kind="pchip", method="",
        x=x, y=y, query=q, a=-1, b=6,
    ))
    rows.append(make_row(
        cid="pchip_repeated_slopes_nonuniform", kind="pchip", method="",
        x=[0, 0.5, 1.5, 3, 4], y=[0, 1, 2, 5, 8],
        query=[0, 0.25, 0.5, 1, 1.5, 2, 3, 3.5, 4], a=0.25, b=3.5,
    ))
    rows.append(make_row(
        cid="pchip_batch", kind="pchip", method="",
        x=[0, 1, 3], y=np.array([[0, 0], [1, 4], [4, 9]], dtype=float),
        batch_shape=[2], query=[-1, 0, 0.5, 1, 2, 3, 4], a=-1, b=4,
    ))

    for method in ("akima", "makima"):
        rows.append(make_row(
            cid=f"{method}_repeated_flat_slopes", kind="akima", method=method,
            x=[0, 0.5, 1.5, 3, 4], y=[0, 1, 1, 3, 2],
            query=[-1, 0, 0.25, 0.5, 1, 1.5, 2, 3, 3.5, 4, 5],
            extrapolate=False, a=0.25, b=3.5,
        ))
    rows.append(make_row(
        cid="akima_two_point", kind="akima", method="akima",
        x=[1, 3], y=[2, 8], query=[-1, 1, 2, 3, 5], extrapolate=False, a=1, b=3,
    ))
    rows.append(make_row(
        cid="makima_batch", kind="akima", method="makima",
        x=[0, 1, 2], y=np.array([[0, 0], [1, 2], [1.5, 4]], dtype=float),
        batch_shape=[2], query=[0, 0.5, 1, 1.5, 2], extrapolate=False, a=0.25, b=1.75,
    ))
    return rows


def render(rows: list[str]) -> str:
    preamble = "\n".join([
        "# SciPy piecewise interpolation reference fixtures",
        f"# SciPy v1.16.3 commit {SCIPY_COMMIT}: scipy/interpolate/_interpolate.py, _ppoly.pyx, _cubic.py",
        reference_data.header(
            "scripts/gen_interpolate_piecewise_reference.py",
            scipy=scipy.__version__, numpy=np.__version__, python=platform.python_version(),
        ).rstrip(),
    ])
    return preamble + "\n" + ",".join(HEADER) + "\n" + "\n".join(rows) + "\n"


def tolerant_cell(atol: float, rtol: float, *, group_separator: str = ""):
    def compare(old: dict[str, str], new: dict[str, str]) -> float:
        left, right = old[compare.column], new[compare.column]
        if left == right:
            return 0.0
        left_groups = left.split(group_separator) if group_separator else [left]
        right_groups = right.split(group_separator) if group_separator else [right]
        if len(left_groups) != len(right_groups):
            return math.inf
        worst = 0.0
        for left_group, right_group in zip(left_groups, right_groups):
            xs, ys = left_group.split(";"), right_group.split(";")
            if len(xs) != len(ys):
                return math.inf
            for a, b in zip(xs, ys):
                if not a and not b:
                    continue
                x, y = float(a), float(b)
                if math.isnan(x) and math.isnan(y):
                    continue
                if x == y:
                    continue
                if not (math.isfinite(x) and math.isfinite(y)):
                    return math.inf
                worst = max(worst, abs(x - y) / (atol + rtol * max(abs(x), abs(y))))
        return worst

    compare.column = ""
    return compare


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare generated reference values without writing")
    args = parser.parse_args()
    if scipy.__version__ != SCIPY_VERSION or np.__version__ != NUMPY_VERSION:
        raise SystemExit(
            f"requires SciPy {SCIPY_VERSION} and NumPy {NUMPY_VERSION}; got {scipy.__version__} and {np.__version__}"
        )
    rows = build()
    generated = render(rows)
    if args.check:
        if not DATA.is_file():
            raise SystemExit(f"missing {DATA}; generate the fixtures with this script")
        current_lines = DATA.read_text().splitlines()
        if not any(f"SciPy v1.16.3 commit {SCIPY_COMMIT}" in line for line in current_lines[:4]):
            raise SystemExit(f"{DATA}: missing SciPy source provenance in the fixture header")
        old_columns, old_rows = reference_data.read_csv(DATA)
        new_columns, new_rows = reference_data.parse_csv(generated)
        if old_columns != HEADER or new_columns != HEADER:
            raise SystemExit(f"{DATA}: unexpected columns; regenerate and review the fixture diff")
        exact_columns = [
            "kind", "method", "dtype", "x", "batch_shape", "extrapolate", "y_re", "y_im",
            "dydx_re", "dydx_im", "query", "a", "b",
        ]
        comparisons = {column: (lambda old, new, column=column: 0.0 if old[column] == new[column] else math.inf)
                       for column in exact_columns}
        comparisons.update({
            column: tolerant_cell(2e-14, 2e-13)
            for column in ("c_re", "c_im")
        })
        comparisons.update({
            column: tolerant_cell(2e-13, 2e-12)
            for column in (
                "eval_re", "eval_im", "d1_re", "d1_im", "d2_re", "d2_im",
                "anti_re", "anti_im", "integral_re", "integral_im",
            )
        })
        comparisons["roots"] = tolerant_cell(2e-12, 2e-12, group_separator="|")
        # Capture column names on the comparator factory; the callbacks have
        # the two row arguments and are applied one field at a time.
        comparators = {}
        for column, comparator in comparisons.items():
            if getattr(comparator, "column", None) is not None:
                comparator.column = column
            comparators[column] = comparator
        failures = reference_data.check(
            old_rows, new_rows, comparators, 1.0, {},
            labels={column: f"{column} (atol+rtol)" for column in comparisons},
        )
        if failures:
            raise SystemExit(f"{DATA}: {failures} generated values exceed the reference tolerances")
        print(f"SciPy {scipy.__version__}, NumPy {np.__version__}, Python {platform.python_version()}")
        print(f"OK: {len(rows)} cases; coefficients 2e-14 + 2e-13 rel, outputs 2e-13 + 2e-12 rel, roots 2e-12 + 2e-12 rel; {DATA.relative_to(ROOT)}")
        return 0
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(generated)
    print(f"wrote {len(rows)} cases to {DATA.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
