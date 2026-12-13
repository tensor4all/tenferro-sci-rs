# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check the SciPy fixtures for `scipy.interpolate.CubicSpline`.

Run from the repository root:

    uv run scripts/gen_interpolate_cubic_spline_reference.py
    uv run scripts/gen_interpolate_cubic_spline_reference.py --check

SciPy target: v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34,
`scipy/interpolate/_cubic.py` (`CubicSpline`, `_validate_bc`) and `_interpolate.py` (`PPoly`).

Inputs are fixed literal arrays, except the larger cases, which draw from
`numpy.random.default_rng` with a fixed seed (PCG64 uniform doubles are a stable
stream). The committed y values are what the Rust tests read, so they never
depend on the generator's random stream.

Every row records the data as the Rust API takes it: `y` and the derivative
values are flattened in `[sample, batch...]` row-major order after SciPy's `axis`
has been moved to the front (the `axis` column records the axis the SciPy call
used). Per case: coefficients `c` (shape `(4, n-1, batch...)`), values, first,
second and third derivatives and one antiderivative at the query points, and
an integral. Error rows record SciPy's `ValueError` text and the Rust
`PiecewiseError` variant that corresponds to it.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.interpolate import CubicSpline
import reference_data

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-interpolate" / "tests" / "data" / "cubic_spline" / "cases.csv"
SCIPY_VERSION = "1.16.3"
NUMPY_VERSION = "2.3.5"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
HEADER = [
    "id", "status", "dtype", "axis", "x", "batch_shape", "y_re", "y_im",
    "bc_start", "bc_end", "bcs_re", "bcs_im", "bce_re", "bce_im", "extrapolate",
    "c_re", "c_im", "query", "eval_re", "eval_im", "d1_re", "d1_im", "d2_re", "d2_im",
    "d3_re", "d3_im", "anti_re", "anti_im", "a", "b", "integral_re", "integral_im",
    "scipy_error", "rust_error",
]
SEED = 20261212


def cells(values) -> str:
    if values is None:
        return ""
    return ";".join(repr(float(v)) for v in np.ravel(np.asarray(values)))


def pair(values) -> tuple[str, str]:
    if values is None:
        return "", ""
    a = np.ravel(np.asarray(values))
    # An empty imaginary cell means "all zero" (real data keep the file small).
    return cells(a.real), cells(a.imag) if np.iscomplexobj(a) else ""


def moved(obj, q):
    """Evaluate and put the interpolation axis back in front, as the Rust layout has it."""
    out = np.asarray(q)
    out = obj(out)
    return np.moveaxis(out, obj.axis, 0) if obj.axis else out


def spec_to_scipy(kind: str, values):
    if kind in ("not-a-knot", "clamped", "natural", "periodic"):
        return kind
    order = {"d1": 1, "d2": 2}[kind]
    return (order, values)


def make_row(*, cid, x, y, axis=0, bc=("not-a-knot", "not-a-knot"), bcs=None, bce=None,
             extrapolate="default", query=(), a=None, b=None, error_kind=None):
    """`bc` is a pair of kind strings (`periodic` as the first entry means both ends).

    `y` is given in SciPy's layout (axis at position `axis`); `bcs` and `bce` are the
    derivative values for the `d1`/`d2` kinds, shaped like `y` without the axis.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    start, end = bc
    if start == "periodic":
        bc_type = "periodic"
    else:
        bc_type = (spec_to_scipy(start, bcs), spec_to_scipy(end, bce))
    ex = {"default": None, "true": True, "false": False, "periodic": "periodic"}[extrapolate]
    row = {k: "" for k in HEADER}
    y_front = np.moveaxis(y, axis, 0)
    complex_data = (np.iscomplexobj(y) or np.iscomplexobj(bcs) or np.iscomplexobj(bce))
    row.update({
        "id": cid, "axis": str(axis), "x": cells(x),
        "batch_shape": ";".join(str(s) for s in y_front.shape[1:]),
        "dtype": "complex" if complex_data else "real",
        "bc_start": start, "bc_end": end, "extrapolate": extrapolate,
    })
    row["y_re"], row["y_im"] = pair(y_front)
    row["bcs_re"], row["bcs_im"] = pair(bcs)
    row["bce_re"], row["bce_im"] = pair(bce)
    if error_kind is not None:
        try:
            CubicSpline(x, y, axis=axis, bc_type=bc_type, extrapolate=ex)
        except ValueError as exc:
            row["status"] = "error"
            row["scipy_error"] = str(exc).replace(",", ";").replace("\n", " ")
            row["rust_error"] = error_kind
            return row
        raise AssertionError(f"{cid}: SciPy did not raise")
    obj = CubicSpline(x, y, axis=axis, bc_type=bc_type, extrapolate=ex)
    q = np.asarray(query, dtype=float)
    row["status"] = "ok"
    row["c_re"], row["c_im"] = pair(obj.c)
    row["query"] = cells(q)
    row["eval_re"], row["eval_im"] = pair(moved(obj, q))
    for order in (1, 2, 3):
        row[f"d{order}_re"], row[f"d{order}_im"] = pair(moved(obj.derivative(order), q))
    row["anti_re"], row["anti_im"] = pair(moved(obj.antiderivative(), q))
    if a is not None:
        row["a"], row["b"] = repr(float(a)), repr(float(b))
        row["integral_re"], row["integral_im"] = pair(obj.integrate(a, b))
    return row


def span_queries(x, count=11, margin=0.4):
    """Knots, midpoints and points outside the interval (fixed arithmetic only)."""
    x = np.asarray(x, dtype=float)
    lo, hi = x[0], x[-1]
    w = hi - lo
    inside = np.linspace(lo, hi, count)
    mid = 0.5 * (x[:-1] + x[1:])
    out = [lo - margin * w, lo - 0.05 * w, hi + 0.05 * w, hi + margin * w, hi + 1.3 * w, lo - 1.1 * w]
    q = np.concatenate([x[: min(len(x), 6)], mid[: min(len(mid), 5)], inside, out])
    return q


def build() -> list[dict]:
    rows = []
    rng = np.random.default_rng(SEED)

    def add(**kw):
        x = kw["x"]
        if "query" not in kw and kw.get("error_kind") is None:
            kw["query"] = span_queries(x)
        if kw.get("error_kind") is None and "a" not in kw:
            xs = np.asarray(x, dtype=float)
            w = xs[-1] - xs[0]
            kw["a"], kw["b"] = xs[0] + 0.15 * w, xs[-1] - 0.3 * w
        rows.append(make_row(**kw))

    kinds = ["not-a-knot", "clamped", "natural"]
    # n = 2: SciPy replaces not-a-knot and periodic by the secant slope.
    x2, y2 = [0.0, 1.5], [1.0, 4.0]
    for s in kinds:
        for e in kinds:
            add(cid=f"n2_{s}_{e}", x=x2, y=y2, bc=(s, e))
    add(cid="n2_periodic", x=x2, y=[2.0, 2.0], bc=("periodic", "periodic"))
    add(cid="n2_d1_d2", x=x2, y=y2, bc=("d1", "d2"), bcs=0.5, bce=-1.25)
    add(cid="n2_d2_nak", x=x2, y=y2, bc=("d2", "not-a-knot"), bcs=2.0)
    add(cid="n2_nak_d1", x=x2, y=y2, bc=("not-a-knot", "d1"), bce=3.0)
    add(cid="n2_d1_d1", x=x2, y=y2, bc=("d1", "d1"), bcs=0.0, bce=3.0)
    # n = 3: both-not-a-knot is the parabola; periodic is closed form.
    x3, y3 = [0.0, 0.7, 2.0], [1.0, -0.5, 2.0]
    for s in kinds:
        for e in kinds:
            add(cid=f"n3_{s}_{e}", x=x3, y=y3, bc=(s, e))
    add(cid="n3_periodic", x=x3, y=[1.0, -0.5, 1.0], bc=("periodic", "periodic"))
    add(cid="n3_d1_nak", x=x3, y=y3, bc=("d1", "not-a-knot"), bcs=1.5)
    add(cid="n3_d2_d2", x=x3, y=y3, bc=("d2", "d2"), bcs=-1.0, bce=2.5)
    add(cid="n3_nak_nak_complex", x=x3, y=np.array([1 + 1j, -0.5 + 2j, 2 - 1j]), bc=("not-a-knot", "not-a-knot"))
    # n = 4, 5: first sizes where each general equation set is active.
    x4, y4 = [0.0, 0.5, 1.5, 3.0], [0.0, 1.0, -1.0, 2.0]
    for s in kinds:
        for e in kinds:
            add(cid=f"n4_{s}_{e}", x=x4, y=y4, bc=(s, e))
    add(cid="n4_periodic", x=x4, y=[0.5, 1.0, -1.0, 0.5], bc=("periodic", "periodic"))
    x5 = [0.0, 0.4, 1.0, 1.1, 2.5]
    y5 = [1.0, 0.0, 2.0, 1.5, 1.0]
    add(cid="n5_periodic", x=x5, y=y5, bc=("periodic", "periodic"))
    add(cid="n5_d1_d2", x=x5, y=[1.0, 0.0, 2.0, 1.5, 3.0], bc=("d1", "d2"), bcs=-0.75, bce=1.25)
    add(cid="n5_d2_d1", x=x5, y=[1.0, 0.0, 2.0, 1.5, 3.0], bc=("d2", "d1"), bcs=2.0, bce=-0.5)
    add(cid="n5_nak_d2", x=x5, y=[1.0, 0.0, 2.0, 1.5, 3.0], bc=("not-a-knot", "d2"), bce=0.75)
    add(cid="n5_d1_nak", x=x5, y=[1.0, 0.0, 2.0, 1.5, 3.0], bc=("d1", "not-a-knot"), bcs=0.25)
    add(cid="n5_nak_clamped", x=x5, y=[1.0, 0.0, 2.0, 1.5, 3.0], bc=("not-a-knot", "clamped"))
    add(cid="n5_natural_nak", x=x5, y=[1.0, 0.0, 2.0, 1.5, 3.0], bc=("natural", "not-a-knot"))
    # Extrapolation choice.
    xe, ye = [0.0, 1.0, 2.5, 3.0, 4.5], [0.0, 2.0, 1.0, 1.5, 0.0]
    for ex in ("true", "false", "periodic"):
        add(cid=f"extrap_{ex}_nak", x=xe, y=ye, extrapolate=ex)
        add(cid=f"extrap_{ex}_clamped", x=xe, y=ye, bc=("clamped", "clamped"), extrapolate=ex)
    ye_p = [0.0, 2.0, 1.0, 1.5, 0.0]
    for ex in ("true", "false", "periodic", "default"):
        add(cid=f"extrap_{ex}_periodic", x=xe, y=ye_p, bc=("periodic", "periodic"), extrapolate=ex)
    # Larger n, nonuniform spacing (gaps from 0.2 to 1.2, so a ratio up to 6).
    for n, tag in ((40, "n40"), (300, "n300")):
        xs = np.concatenate([[0.0], np.cumsum(0.2 + rng.random(n - 1))])
        ys = 2.0 * rng.random(n) - 1.0
        combos = (("not-a-knot",) * 2, ("clamped",) * 2, ("natural",) * 2, ("d1", "d2"), ("d2", "d1"),
                  ("not-a-knot", "natural"), ("clamped", "not-a-knot"))
        if n > 100:  # keep the fixture small: three non-periodic variants at the larger size
            combos = (("not-a-knot",) * 2, ("natural",) * 2, ("d1", "d2"))
        for s, e in combos:
            vs, ve = (0.3, -0.7) if (s, e) in (("d1", "d2"), ("d2", "d1")) else (None, None)
            add(cid=f"{tag}_{s}_{e}", x=xs, y=ys, bc=(s, e), bcs=vs, bce=ve,
                query=np.concatenate([xs[:3], xs[-3:], 0.5 * (xs[:-1] + xs[1:])[::max(1, n // 25)],
                                      [xs[0] - 1.0, xs[-1] + 1.0]]))
        yp = ys.copy()
        yp[-1] = yp[0]
        add(cid=f"{tag}_periodic", x=xs, y=yp, bc=("periodic", "periodic"),
            query=np.concatenate([xs[:3], xs[-3:], 0.5 * (xs[:-1] + xs[1:])[::max(1, n // 25)],
                                  [xs[0] - 1.0, xs[-1] + 2.5, xs[-1] + 0.5 * (xs[-1] - xs[0])]]))
    # A wide-ratio grid (ratio 1e3) to exercise the not-a-knot rows.
    xw = [0.0, 0.001, 0.002, 1.0, 1.001, 2.0, 2.002, 3.0]
    yw = [0.0, 1.0, 0.5, -1.0, -0.8, 0.3, 0.9, 0.0]
    for s in kinds:
        add(cid=f"wide_{s}_{s}", x=xw, y=yw, bc=(s, s))
    # Batch shapes, `axis`, and batch-shaped derivative values.
    xb = [0.0, 0.8, 1.5, 3.0, 3.4]
    yb = np.array([[[0.0, 1.0, 2.0], [1.0, 0.0, -1.0]],
                   [[0.5, 1.5, 0.0], [0.2, 0.1, 0.4]],
                   [[1.0, -1.0, 0.5], [-0.3, 0.9, 0.7]],
                   [[0.2, 0.3, -0.4], [0.6, -0.2, 0.0]],
                   [[0.9, 2.0, 1.0], [1.1, 0.5, -0.6]]])  # shape (5, 2, 3): axis 0
    add(cid="batch_axis0_nak", x=xb, y=yb)
    add(cid="batch_axis1_natural", x=xb, y=np.moveaxis(yb, 0, 1), axis=1, bc=("natural", "natural"))
    add(cid="batch_axis2_clamped", x=xb, y=np.moveaxis(yb, 0, 2), axis=2, bc=("clamped", "clamped"))
    add(cid="batch_axism1_d1_d2", x=xb, y=np.moveaxis(yb, 0, -1), axis=-1, bc=("d1", "d2"),
        bcs=np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]]), bce=np.array([[1.0, 0.0, -1.0], [0.5, 0.25, 2.0]]))
    add(cid="batch_axis1_d2_nak", x=xb, y=np.moveaxis(yb, 0, 1), axis=1, bc=("d2", "not-a-knot"),
        bcs=np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]]))
    yper = yb.copy()
    yper[-1] = yper[0]
    add(cid="batch_axis1_periodic", x=xb, y=np.moveaxis(yper, 0, 1), axis=1, bc=("periodic", "periodic"))
    add(cid="batch_n2", x=[0.0, 2.0], y=yb[:2], bc=("d1", "natural"), bcs=np.ones((2, 3)))
    add(cid="batch_n3_nak", x=[0.0, 0.5, 2.0], y=yb[:3])
    # Complex ordinates and complex derivative values (the matrix stays real).
    yc = np.array([1 + 1j, 0 - 1j, 2 + 0.5j, -1 + 2j, 0.5 - 0.5j])
    xc = [0.0, 0.6, 1.1, 2.5, 3.0]
    add(cid="complex_nak", x=xc, y=yc)
    add(cid="complex_natural_clamped", x=xc, y=yc, bc=("natural", "clamped"))
    add(cid="complex_d1_d2", x=xc, y=yc, bc=("d1", "d2"), bcs=0.5 - 1j, bce=-1 + 2j)
    ycp = yc.copy()
    ycp[-1] = ycp[0]
    add(cid="complex_periodic", x=xc, y=ycp, bc=("periodic", "periodic"))
    add(cid="complex_batch_periodic", x=xb, y=np.stack([yper[:, 0, 0] + 1j * yper[:, 1, 1], yper[:, 0, 1] - 1j * yper[:, 1, 2]], axis=1),
        bc=("periodic", "periodic"))
    add(cid="complex_real_y_complex_bc", x=xc, y=np.array([0.0, 1.0, 0.5, 2.0, 1.0]), bc=("d1", "d1"), bcs=1j, bce=1 + 1j)
    # Documented errors (`rust_error` is the PiecewiseError variant).
    ok_x, ok_y = [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 0.0, 1.0]
    add(cid="err_x_not_increasing", x=[0.0, 1.0, 1.0, 3.0], y=ok_y, error_kind="NotStrictlyIncreasing")
    add(cid="err_x_decreasing", x=[3.0, 2.0, 1.0, 0.0], y=ok_y, error_kind="NotStrictlyIncreasing")
    add(cid="err_x_too_short", x=[1.0], y=[2.0], error_kind="TooFewKnots")
    add(cid="err_x_nan", x=[0.0, float("nan"), 2.0, 3.0], y=ok_y, error_kind="NonFiniteKnot")
    add(cid="err_y_nan", x=ok_x, y=[0.0, float("nan"), 0.0, 1.0], error_kind="NonFiniteValue")
    add(cid="err_y_inf", x=ok_x, y=[0.0, 1.0, float("inf"), 1.0], error_kind="NonFiniteValue")
    add(cid="err_y_length", x=ok_x, y=[0.0, 1.0, 0.0], error_kind="SampleLength")
    add(cid="err_periodic_mismatch", x=ok_x, y=ok_y, bc=("periodic", "periodic"), error_kind="PeriodicEndpointMismatch")
    add(cid="err_periodic_mismatch_batch", x=ok_x, y=np.array([[0.0, 1.0], [1.0, 2.0], [0.0, 1.0], [0.0, 2.5]]),
        bc=("periodic", "periodic"), error_kind="PeriodicEndpointMismatch")
    add(cid="err_periodic_tiny_mismatch", x=ok_x, y=[1.0, 1.0, 0.0, 1.0 + 1e-14], bc=("periodic", "periodic"),
        error_kind="PeriodicEndpointMismatch")
    return rows


def render(rows: list[dict]) -> str:
    preamble = "\n".join([
        "# SciPy CubicSpline reference fixtures",
        f"# SciPy v1.16.3 commit {SCIPY_COMMIT}: scipy/interpolate/_cubic.py (CubicSpline, _validate_bc), _interpolate.py (PPoly)",
        reference_data.header(
            "scripts/gen_interpolate_cubic_spline_reference.py",
            scipy=scipy.__version__, numpy=np.__version__, python=platform.python_version(),
        ).rstrip(),
    ])
    lines = [",".join(row[k] for k in HEADER) for row in rows]
    return preamble + "\n" + ",".join(HEADER) + "\n" + "\n".join(lines) + "\n"


# `--check` only detects drift of the regenerated SciPy output from the committed CSV
# (SciPy version, platform LAPACK rounding): per cell, 1e-10 of the cell's largest
# magnitude. The strict, problem-derived bounds are the Rust test's.
#
# The derivative of order `m` at a knot is `m! c_m`, so a derivative cell is never compared on a
# smaller scale than `m!` times the largest coefficient. Without that floor, a derivative that is
# exactly zero (the third one of a parabola, `batch_n3_nak`) is rounding noise compared with itself.
DRIFT_RTOL = 1e-10
NUMERIC = [
    "c_re", "c_im", "eval_re", "eval_im", "d1_re", "d1_im", "d2_re", "d2_im", "d3_re", "d3_im",
    "anti_re", "anti_im", "integral_re", "integral_im",
]


def drift(column: str):
    order = int(column[1]) if column[:2] in ("d1", "d2", "d3") else None

    def compare(old, new):
        left, right = old[column], new[column]
        if left == right:
            return 0.0
        xs, ys = left.split(";"), right.split(";")
        if len(xs) != len(ys):
            return math.inf
        pairs = [(float(a), float(b)) for a, b in zip(xs, ys) if a or b]
        finite = [abs(v) for p in pairs for v in p if math.isfinite(v)]
        scale = max(finite, default=0.0)
        if order is not None:
            coefficients = [abs(float(v)) for part in ("c_re", "c_im") for v in old[part].split(";") if v]
            scale = max(scale, math.factorial(order) * max(coefficients, default=0.0))
        worst = 0.0
        for p, q in pairs:
            if (math.isnan(p) and math.isnan(q)) or p == q:
                continue
            if not (math.isfinite(p) and math.isfinite(q)):
                return math.inf
            worst = max(worst, abs(p - q) / (DRIFT_RTOL * scale) if scale else math.inf)
        return worst * DRIFT_RTOL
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
        comparators = {
            column: (lambda old, new, column=column: 0.0 if old[column] == new[column] else math.inf)
            for column in HEADER if column not in NUMERIC and column != "id"
        }
        comparators.update({column: drift(column) for column in NUMERIC})
        failures = reference_data.check(
            old_rows, new_rows, comparators, DRIFT_RTOL, {},
            labels={column: f"{column} (drift)" for column in comparators},
        )
        if failures:
            raise SystemExit(f"{DATA}: {failures} generated values differ from the committed fixtures")
        print(f"SciPy {scipy.__version__}, NumPy {np.__version__}, Python {platform.python_version()}")
        print(f"OK: {len(rows)} cases; inputs and error rows exact, SciPy outputs within {DRIFT_RTOL:g} of the cell scale; {DATA.relative_to(ROOT)}")
        return 0
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(generated)
    print(f"wrote {len(rows)} cases to {DATA.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
