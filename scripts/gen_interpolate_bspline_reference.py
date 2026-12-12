# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check the SciPy fixtures for `scipy.interpolate.BSpline` and `make_interp_spline`.

Run from the repository root:

    uv run scripts/gen_interpolate_bspline_reference.py
    uv run scripts/gen_interpolate_bspline_reference.py --check

SciPy target: v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34,
`scipy/interpolate/_bsplines.py` (`BSpline`, `make_interp_spline`, `_not_a_knot`,
`_augknt`, `_periodic_knots`, `_make_periodic_spline`) and the compiled helpers in
`scipy/interpolate/src/__fitpack.cc` / `_dierckxmodule.cc` (`evaluate_spline`,
`_deBoor_D`, `_find_interval`, `_coloc_matrix`, `data_matrix`), plus `_fitpack_impl.py`
(`splder`, `splantider`).

Two files are written under `crates/tsci-interpolate/tests/data/bspline/`:

* `spline.csv`: one row per operation on a `BSpline` (`eval`, `derivative`,
  `antiderivative`, `integrate`, `design_matrix`, `basis_element`) or per construction
  error. The spline is described by `k`, `t`, and `c` (flattened `[coefficient, batch...]`
  row-major); outputs are `out_t`, `out_c_*` (coefficients), `out_*` (values) and `out_idx`.
* `interp.csv`: one row per `make_interp_spline` call (inputs `x`, `y` flattened
  `[sample, batch...]`, `k`, optional `t`, boundary conditions) with the knots, coefficients
  and values of the result, the 1-norm condition number of the collocation system
  (`cond1`, computed with numpy from SciPy's own basis evaluation) and, for error rows,
  SciPy's message and the Rust error variant.

`SciPy` raises a `ComplexWarning` and discards the imaginary part in the periodic path of
`make_interp_spline` for complex `y` (it allocates a real `c`). A complex periodic row therefore
records the interpolant that SciPy's own real runs give for `Re y` and `Im y` combined
(`c = c(Re y) + i c(Im y)`, valid because the system is real); see `docs/upstream-issues.md`.

SciPy 1.16.3's `BSpline.integrate` raises `ValueError` for complex coefficients on the periodic and
extrapolating paths (`evaluate_spline` is handed the complex array without the float view);
the complex integral rows are `integrate(Re c) + i integrate(Im c)` from SciPy's real runs
(see `docs/upstream-issues.md`).

NaN query points are part of the data (`nan` in the CSV).
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy
from scipy.interpolate import BSpline, make_interp_spline
import reference_data

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "crates" / "tsci-interpolate" / "tests" / "data" / "bspline"
SPLINE = DATA_DIR / "spline.csv"
INTERP = DATA_DIR / "interp.csv"
SCIPY_VERSION = "1.16.3"
NUMPY_VERSION = "2.3.5"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
SEED = 20261213

SPLINE_HEADER = [
    "id", "status", "op", "k", "t", "batch_shape", "c_re", "c_im", "extrapolate", "call_extrapolate",
    "query", "nu", "a", "b", "out_t", "out_c_re", "out_c_im", "out_re", "out_im", "out_idx",
    "scipy_error", "rust_error",
]
INTERP_HEADER = [
    "id", "status", "k", "x", "batch_shape", "y_re", "y_im", "t_in", "bc_kind",
    "bcl_kind", "bcl_ord", "bcl_re", "bcl_im", "bcr_kind", "bcr_ord", "bcr_re", "bcr_im",
    "out_t", "out_c_re", "out_c_im", "query", "nu_max", "eval_re", "eval_im", "cond1",
    "scipy_error", "rust_error",
]


def cells(values) -> str:
    if values is None:
        return ""
    return ";".join(repr(float(v)) for v in np.ravel(np.asarray(values)))


def icells(values) -> str:
    return ";".join(str(int(v)) for v in np.ravel(np.asarray(values)))


def pair(values) -> tuple[str, str]:
    if values is None:
        return "", ""
    a = np.ravel(np.asarray(values))
    return cells(a.real), cells(a.imag) if np.iscomplexobj(a) else ""


def clean(message: str) -> str:
    return " ".join(str(message).replace(",", ";").split())


# ---------------------------------------------------------------- BSpline rows


def spline_row(**kw) -> dict:
    row = {key: "" for key in SPLINE_HEADER}
    row.update(kw)
    return row


def describe(cid, k, t, c, extrapolate):
    """The input columns shared by every row of one spline."""
    c = np.asarray(c)
    re, im = pair(c)
    return dict(
        id=cid, k=str(k), t=cells(t), batch_shape=";".join(str(s) for s in c.shape[1:]),
        c_re=re, c_im=im, extrapolate=extrapolate,
    )


def ex_value(name):
    return {"default": None, "true": True, "false": False, "periodic": "periodic"}[name]


def n_coeffs(t, k):
    return len(t) - k - 1


def trimmed(spl):
    """The first `n` coefficient rows (FITPACK pads `c` to `len(t)`; the padding is not data)."""
    n = len(spl.t) - spl.k - 1
    return spl.c[:n]


def queries_for(t, k):
    t = np.asarray(t, dtype=float)
    n = len(t) - k - 1
    lo, hi = t[k], t[n]
    w = hi - lo
    inside = np.linspace(lo, hi, 9)
    internal = np.unique(t[k:n + 1])
    mids = 0.5 * (internal[:-1] + internal[1:])
    q = np.concatenate([
        internal, mids, inside,
        [lo - 0.3 * w, lo - 0.02 * w, hi + 0.02 * w, hi + 0.4 * w, lo - 1.7 * w, hi + 2.3 * w],
        [np.nan],
    ])
    return q


def integration_limits(t, k):
    t = np.asarray(t, dtype=float)
    n = len(t) - k - 1
    lo, hi = t[k], t[n]
    w = hi - lo
    return [
        (lo + 0.1 * w, hi - 0.2 * w),
        (hi - 0.2 * w, lo + 0.1 * w),
        (lo, hi),
        (lo - 0.5 * w, hi + 0.5 * w),
        (hi + 0.1 * w, hi + 0.7 * w),
        (lo - 0.9 * w, lo - 0.2 * w),
        (lo - 2.3 * w, hi + 3.7 * w),
        (lo + 0.3 * w, lo + 0.3 * w),
        (hi - 0.1 * w, hi + 2.6 * w),
    ]


def emit_spline_rows(rows, cid, k, t, c, extrapolate="true", *, ops_full=True, call_variants=True):
    """All operations on one valid spline."""
    t = np.asarray(t, dtype=float)
    c = np.asarray(c)
    spl = BSpline(t, c, k, extrapolate=ex_value(extrapolate))
    base = describe(cid, k, t, c, extrapolate)
    q = queries_for(t, k)
    batch = c.ndim > 1
    n = len(t) - k - 1
    # values and derivatives, nu = 0 .. k + 1 (SciPy's C++ is undefined for nu > k + 1)
    for nu in range(0, k + 2):
        out = spl(q, nu)
        re, im = pair(out)
        rows.append(spline_row(**base, status="ok", op="eval", call_extrapolate="default", query=cells(q),
                               nu=str(nu), out_re=re, out_im=im))
    if call_variants:
        for call in ("true", "false", "periodic"):
            for nu in sorted({0, min(1, k + 1), k}):
                out = spl(q, nu, extrapolate=ex_value(call))
                re, im = pair(out)
                rows.append(spline_row(**base, status="ok", op="eval", call_extrapolate=call, query=cells(q),
                                       nu=str(nu), out_re=re, out_im=im))
    for nu in range(1, k + 1):
        try:
            d = spl.derivative(nu)
        except ValueError as exc:
            rows.append(spline_row(**base, status="error", op="derivative", nu=str(nu), scipy_error=clean(exc),
                                   rust_error="NotDifferentiable"))
            continue
        re, im = pair(trimmed(d))
        vre, vim = pair(d(q))
        rows.append(spline_row(**base, status="ok", op="derivative", call_extrapolate="default", query=cells(q),
                               nu=str(nu), out_t=cells(d.t), out_c_re=re, out_c_im=im, out_re=vre, out_im=vim))
    for nu in (1, 2, 3) if ops_full else (1,):
        a = spl.antiderivative(nu)
        re, im = pair(trimmed(a))
        vre, vim = pair(a(q))
        rows.append(spline_row(**base, status="ok", op="antiderivative", call_extrapolate="default", query=cells(q),
                               nu=str(nu), out_t=cells(a.t), out_c_re=re, out_c_im=im, out_re=vre, out_im=vim))
    calls = ("default", "true", "false", "periodic") if call_variants else ("default",)
    for call in calls:
        resolved = extrapolate if call == "default" else call
        for lo, hi in integration_limits(t, k):
            # SciPy's N-d path returns NaN where its 1-d path (FITPACK splint) returns 0 for an
            # interval wholly outside the base interval; that inconsistency is not recorded.
            if batch and resolved == "false" and (hi <= t[k] or lo >= t[n] or min(lo, hi) >= t[n] or max(lo, hi) <= t[k]):
                continue
            if np.iscomplexobj(c):
                # SciPy 1.16.3 raises ValueError ("Expected a 2-dim C contiguous array of dtype = 12")
                # in `integrate` for complex coefficients on every path except the 1-d, non-periodic,
                # extrapolate=False one; the linearity of the integral gives the reference from two real runs.
                parts = [BSpline(t, np.ascontiguousarray(part), k, extrapolate=ex_value(extrapolate))
                         for part in (c.real, c.imag)]
                out = (parts[0].integrate(lo, hi, extrapolate=ex_value(call))
                       + 1j * parts[1].integrate(lo, hi, extrapolate=ex_value(call)))
            else:
                out = spl.integrate(lo, hi, extrapolate=ex_value(call))
            re, im = pair(out)
            rows.append(spline_row(**base, status="ok", op="integrate", call_extrapolate=call, a=repr(float(lo)),
                                   b=repr(float(hi)), out_re=re, out_im=im))
    # design matrix: only for the real, scalar-valued description (it ignores c)
    if not batch and not np.iscomplexobj(c):
        xs = np.concatenate([np.unique(t[k:n + 1]), 0.5 * (t[k] + t[n:n + 1]), np.linspace(t[k], t[n], 7)])
        for call in ("false", "true", "periodic"):
            pts = xs if call == "false" else np.concatenate([xs, [t[k] - 0.4, t[n] + 0.7, t[n] + 2.2 * (t[n] - t[k])]])
            try:
                dm = BSpline.design_matrix(pts, t, k, extrapolate=ex_value(call))
            except ValueError as exc:
                raise AssertionError(f"{cid}: {exc}")
            rows.append(spline_row(**base, status="ok", op="design_matrix", call_extrapolate=call, query=cells(pts),
                                   out_re=cells(dm.data), out_idx=icells(dm.indices) + "|" + icells(dm.indptr)))


def emit_error_new(rows, cid, k, t, c, scipy_args=None, rust_error=""):
    t_arr = np.asarray(t, dtype=float)
    c_arr = np.asarray(c)
    try:
        BSpline(t_arr, c_arr, k)
    except ValueError as exc:
        base = describe(cid, k, t_arr, c_arr, "true")
        rows.append(spline_row(**base, status="error", op="new", scipy_error=clean(exc), rust_error=rust_error))
        return
    raise AssertionError(f"{cid}: SciPy accepted the spline")


def build_spline_rows() -> list[dict]:
    rows: list[dict] = []
    rng = np.random.default_rng(SEED)

    def coeffs(n, *batch, complex_=False):
        shape = (n,) + batch
        c = 2.0 * rng.random(shape) - 1.0
        if complex_:
            c = c + 1j * (2.0 * rng.random(shape) - 1.0)
        return c

    def clamped(k, internal, a, b):
        return np.concatenate([[a] * (k + 1), internal, [b] * (k + 1)])

    internal = [0.3, 0.45, 1.1, 1.15, 2.0, 3.5]
    graded_internal = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 0.5]
    for k in range(0, 6):
        # uniform knots with no clamping: the base interval is t[k] .. t[n]
        n = k + 5
        t = -0.7 + 0.5 * np.arange(n + k + 1)
        emit_spline_rows(rows, f"uniform_k{k}", k, t, coeffs(n))
        t = clamped(k, internal, 0.0, 4.0)
        n = len(t) - k - 1
        emit_spline_rows(rows, f"clamped_k{k}", k, t, coeffs(n))
        t = clamped(k, graded_internal, 0.0, 1.0)
        n = len(t) - k - 1
        emit_spline_rows(rows, f"graded_k{k}", k, t, coeffs(n), call_variants=(k in (1, 3, 5)))
    # an interior knot of multiplicity k (C^0 there) and one of multiplicity 2 (C^{k-2})
    for k in (2, 3, 5):
        t = clamped(k, [0.5, 1.0] + [1.5] * k + [2.2, 3.0], 0.0, 4.0)
        emit_spline_rows(rows, f"repeat_full_k{k}", k, t, coeffs(len(t) - k - 1))
    for k in (3, 4):
        t = clamped(k, [0.5, 1.2, 1.2, 2.0, 3.0], 0.0, 4.0)
        emit_spline_rows(rows, f"repeat_double_k{k}", k, t, coeffs(len(t) - k - 1))
    # extrapolation modes (construction); the per-call variants are emitted for each of them
    for mode in ("false", "periodic"):
        for k in (1, 2, 3, 4, 5):
            t = clamped(k, [0.4, 1.0, 1.7], 0.0, 3.0) if k != 2 else -0.7 + 0.5 * np.arange(2 + 7 + 1)
            emit_spline_rows(rows, f"mode_{mode}_k{k}", k, t, coeffs(len(t) - k - 1), mode)
    # extra coefficient rows (SciPy ignores c[n:])
    k = 3
    t = clamped(k, internal, 0.0, 4.0)
    n = len(t) - k - 1
    emit_spline_rows(rows, "extra_coefficients_k3", k, t, coeffs(n + 3))
    # batch shapes and complex coefficients
    emit_spline_rows(rows, "batch_2x3_k2", 2, -0.7 + 0.5 * np.arange(2 + 6 + 1), coeffs(6, 2, 3))
    t = clamped(4, internal, 0.0, 4.0)
    emit_spline_rows(rows, "batch_5_k4_periodic", 4, t, coeffs(len(t) - 5, 5), "periodic")
    emit_spline_rows(rows, "complex_k3", 3, clamped(3, internal, 0.0, 4.0), coeffs(len(clamped(3, internal, 0, 4)) - 4, complex_=True))
    emit_spline_rows(rows, "complex_batch_k5", 5, clamped(5, internal, 0.0, 4.0),
                     coeffs(len(clamped(5, internal, 0, 4)) - 6, 2, complex_=True), "false")
    emit_spline_rows(rows, "complex_periodic_k2", 2, -0.7 + 0.5 * np.arange(2 + 6 + 1), coeffs(6, complex_=True), "periodic")
    # periodic integration over many periods of 0.1: (b - a) / period is not an integer in floating point
    # for these limits (Python's divmod then rounds it, which `py_divmod` must reproduce)
    t_short = np.array([-0.2, -0.1, 0.0, 0.05, 0.1, 0.2, 0.3])
    spl_short = BSpline(t_short, np.array([0.3, -1.0, 0.7, 0.2]), 2, extrapolate="periodic")
    for lo, hi in ((0.0, 16.231), (0.0, 18.274), (0.0, 8.123), (-6.306, 0.0), (0.0, 6.306)):
        out = spl_short.integrate(lo, hi, extrapolate="periodic")
        re, im = pair(out)
        rows.append(spline_row(**describe("periodic_many_periods_k2", 2, t_short, spl_short.c, "periodic"), status="ok",
                               op="integrate", call_extrapolate="periodic", a=repr(float(lo)), b=repr(float(hi)),
                               out_re=re, out_im=im))
    # basis elements
    for knots in ([0, 1], [0, 1, 2], [0, 1, 1, 2], [0, 1, 2, 3, 4], [-1.0, 0.0, 0.5, 2.0, 2.0, 5.0], [0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2]):
        for mode in ("true", "false", "periodic"):
            b = BSpline.basis_element(knots, extrapolate=ex_value(mode))
            q = np.concatenate([np.asarray(knots, dtype=float), np.linspace(knots[0] - 1.0, knots[-1] + 1.0, 13), [np.nan]])
            re, _ = pair(b(q))
            cid = f"basis_{len(knots) - 2}_{'_'.join(str(v).replace('.', 'p').replace('-', 'm') for v in knots)}_{mode}"
            rows.append(spline_row(id=cid, status="ok", op="basis_element", k=str(b.k), t=cells(knots), extrapolate=mode,
                                   query=cells(q), out_t=cells(b.t), out_c_re=cells(b.c), out_re=re))
    # errors of the constructor
    emit_error_new(rows, "err_new_too_few_knots", 3, [0, 0, 0, 0, 1, 1, 1], np.ones(3), rust_error="TooFewKnots")
    emit_error_new(rows, "err_new_unsorted", 1, [0, 1, 0.5, 2, 3, 4], np.ones(4), rust_error="KnotsNotSorted")
    emit_error_new(rows, "err_new_no_internal", 2, [1, 1, 1, 1, 1, 1], np.ones(3), rust_error="TooFewInternalKnots")
    emit_error_new(rows, "err_new_nan_knot", 1, [0, 0, 1, float("nan"), 3, 3], np.ones(4), rust_error="NonFiniteKnot")
    emit_error_new(rows, "err_new_inf_knot", 1, [0, 0, 1, float("inf")], np.ones(2), rust_error="NonFiniteKnot")
    emit_error_new(rows, "err_new_short_c", 3, [0, 0, 0, 0, 1, 2, 3, 3, 3, 3], np.ones(5), rust_error="CoefficientsTooShort")
    # derivative errors (recorded through a "derivative" op in status error)
    for cid, k, t, c, nu, kind in (
        ("err_derivative_order", 3, [0, 0, 0, 0, 1, 2, 3, 3, 3, 3], np.arange(6.0), 4, "DerivativeOrder"),
        ("err_derivative_order_k0", 0, [0, 1, 2, 3], np.ones(3), 1, "DerivativeOrder"),
        ("err_derivative_repeated", 2, [0, 0, 0, 1, 1, 1, 2, 2, 2], np.arange(6.0), 1, "NotDifferentiable"),
        ("err_derivative_repeated_second", 3, [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2], np.arange(7.0), 2, "NotDifferentiable"),
    ):
        spl = BSpline(np.asarray(t, dtype=float), c, k)
        try:
            spl.derivative(nu)
        except ValueError as exc:
            rows.append(spline_row(**describe(cid, k, t, c, "true"), status="error", op="derivative",
                                   nu=str(nu), scipy_error=clean(exc), rust_error=kind))
        else:
            raise AssertionError(cid)
    # design-matrix errors
    for cid, x, t, k, ex, kind in (
        ("err_design_out_of_bounds_low", [-0.5, 1.0], [0, 0, 0, 0, 1, 2, 2, 2, 2], 3, False, "OutOfBounds"),
        ("err_design_out_of_bounds_high", [1.0, 2.5], [0, 0, 0, 0, 1, 2, 2, 2, 2], 3, False, "OutOfBounds"),
        ("err_design_nan_x", [1.0, float("nan")], [0, 0, 0, 0, 1, 2, 2, 2, 2], 3, True, "NonFiniteInput"),
        ("err_design_short_t", [1.0], [0, 0, 0, 1, 1], 2, True, "TooFewKnots"),
        ("err_design_unsorted_t", [1.0], [0, 0, 1, 0.5, 2, 2, 2, 2], 2, True, "KnotsNotSorted"),
    ):
        try:
            BSpline.design_matrix(x, t, k, extrapolate=ex)
        except ValueError as exc:
            rows.append(spline_row(id=cid, status="error", op="design_matrix", k=str(k), t=cells(t),
                                   extrapolate="true" if ex else "false", call_extrapolate="true" if ex else "false",
                                   query=cells(x), scipy_error=clean(exc), rust_error=kind))
        else:
            raise AssertionError(cid)
    return rows


# ----------------------------------------------------------- make_interp_spline


def interp_row(**kw) -> dict:
    row = {key: "" for key in INTERP_HEADER}
    row.update(kw)
    return row


def side_spec(kind, ords=None, vals=None):
    """(label, scipy argument) for one end."""
    if kind == "none":
        return None
    if kind in ("clamped", "natural"):
        return kind
    return [(o, v) for o, v in zip(ords, vals)]


def collocation_condition(x, t, k, y_shape_tail, left_ords, right_ords, periodic):
    """1-norm condition number of the collocation system, from SciPy's own basis evaluation."""
    nt = len(t) - k - 1
    eye = np.eye(nt)
    b = BSpline(t, eye, k, extrapolate=True)
    if periodic:
        # full (n + k - 1) system: k - 1 periodicity rows, then the collocation rows
        rows_ = [b(x[0], i + 1) - b(x[-1], i + 1) for i in range(k - 1)]
        rows_ += [b(xi) for xi in x]
        A = np.array(rows_)
    else:
        rows_ = [b(x[0], o) for o in left_ords] + [b(xi) for xi in x] + [b(x[-1], o) for o in right_ords]
        A = np.array(rows_)
    return float(np.linalg.cond(A, 1))


def make_interp_row(*, cid, x, y, k=3, t=None, bc=("default",), left=("none",), right=("none",),
                    query=None, error_kind=None):
    """`bc` is `("default",)`, `("periodic",)` or `("ends",)`; `left` / `right` are `(kind, ords, vals)`.

    `y` is `[sample, batch...]`; derivative values are shaped like `y[0]` per order.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    kind = bc[0]
    lk, lo, lv = (list(left) + [None, None])[:3]
    rk, ro, rv = (list(right) + [None, None])[:3]
    row = interp_row(id=cid, k=str(k), x=cells(x), batch_shape=";".join(str(s) for s in y.shape[1:]), bc_kind=kind,
                     t_in=cells(t) if t is not None else "")
    row["y_re"], row["y_im"] = pair(y)
    for side, (sk, so, sv) in (("l", (lk, lo, lv)), ("r", (rk, ro, rv))):
        row[f"bc{side}_kind"] = sk
        if sk == "derivs":
            row[f"bc{side}_ord"] = icells(so)
            row[f"bc{side}_re"], row[f"bc{side}_im"] = pair(np.asarray(sv))
    if kind == "periodic":
        bc_type = "periodic"
    elif kind == "default":
        bc_type = None
    else:
        bc_type = (side_spec(lk, lo, sv_list(lv, lo)), side_spec(rk, ro, sv_list(rv, ro)))
    complex_periodic = kind == "periodic" and np.iscomplexobj(y)

    def call(yy):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return make_interp_spline(x, yy, k=k, t=t, bc_type=bc_type)

    if error_kind is not None:
        try:
            call(y)
        except (ValueError, NotImplementedError, np.linalg.LinAlgError) as exc:
            row["status"] = "error"
            row["scipy_error"] = clean(f"{type(exc).__name__}: {exc}")
            row["rust_error"] = error_kind
            return row
        raise AssertionError(f"{cid}: SciPy did not raise")
    if complex_periodic:
        # SciPy discards the imaginary part here (ComplexWarning); use its real runs instead.
        s_re, s_im = call(np.ascontiguousarray(y.real)), call(np.ascontiguousarray(y.imag))
        spl_t, spl_c, spl_k = s_re.t, s_re.c + 1j * s_im.c, s_re.k
        spl = BSpline(spl_t, spl_c, spl_k, extrapolate="periodic")
    else:
        spl = call(y)
        spl_t, spl_c, spl_k = spl.t, spl.c, spl.k
    row["status"] = "ok"
    row["out_t"] = cells(spl_t)
    row["out_c_re"], row["out_c_im"] = pair(spl_c)
    if query is None:
        w = x[-1] - x[0]
        query = np.concatenate([x, 0.5 * (x[:-1] + x[1:]), [x[0] - 0.2 * w, x[-1] + 0.3 * w]])
    q = np.asarray(query, dtype=float)
    nu_max = min(k, 3)
    evals = [spl(q, nu) for nu in range(nu_max + 1)]
    row["query"] = cells(q)
    row["nu_max"] = str(nu_max)
    row["eval_re"], row["eval_im"] = pair(np.concatenate([np.ravel(e) for e in evals]))
    # condition number of the system the SciPy solve saw
    if k >= 2 and not (kind == "default" and False):
        if kind == "periodic":
            cond = collocation_condition(x, spl_t, k, y.shape[1:], [], [], True)
        else:
            lords = {"none": [], "clamped": [1], "natural": [2], "derivs": lo if lk == "derivs" else []}[lk]
            rords = {"none": [], "clamped": [1], "natural": [2], "derivs": ro if rk == "derivs" else []}[rk]
            cond = collocation_condition(x, spl_t, k, y.shape[1:], list(lords), list(rords), False)
    else:
        cond = 1.0
    row["cond1"] = repr(cond)
    return row


def sv_list(vals, ords):
    if vals is None:
        return None
    return list(np.asarray(vals))


def build_interp_rows() -> list[dict]:
    rows: list[dict] = []
    rng = np.random.default_rng(SEED + 1)

    def add(**kw):
        try:
            rows.append(make_interp_row(**kw))
        except Exception as exc:
            raise SystemExit(f"{kw['cid']}: {type(exc).__name__}: {exc}")

    xu = np.linspace(0.0, 3.0, 9)
    xn = np.array([0.0, 0.3, 0.45, 1.1, 1.15, 2.0, 2.7, 3.5, 4.0])
    xg = np.array([0.0, 1e-4, 3e-4, 1e-3, 1e-2, 0.1, 0.35, 1.0])  # strongly graded, ratio 3e3
    def f(x):
        return np.sin(1.3 * x) + 0.2 * x

    for k in range(0, 6):
        for name, x in (("uniform", xu), ("nonuniform", xn), ("graded", xg)):
            add(cid=f"default_k{k}_{name}", x=x, y=f(x), k=k)
    # user knots without boundary conditions: nt = n, so the knot vector has n + k + 1 entries
    add(cid="user_t_nak_k3", x=xn, y=f(xn), k=3,
        t=np.concatenate([[xn[0]] * 4, xn[2:-2], [xn[-1]] * 4]))
    add(cid="user_t_shifted_interior_k3", x=xn, y=f(xn), k=3,
        t=np.concatenate([[xn[0]] * 4, 0.6 * xn[2:-2] + 0.4 * xn[3:-1], [xn[-1]] * 4]))
    add(cid="user_t_shifted_interior_k2", x=xn, y=f(xn), k=2,
        t=np.concatenate([[xn[0]] * 3, (0.3 * xn[:-1] + 0.7 * xn[1:])[1:-1], [xn[-1]] * 3]))
    add(cid="user_t_unclamped_k3", x=xu, y=f(xu), k=3,
        t=np.concatenate([[-0.5, -0.25, -0.1, 0.0], xu[2:-2] + 0.01, [3.0, 3.1, 3.3, 3.6]]))

    # bc_type: `nt - n = k - 1` conditions in total, so the knots are SciPy's `_augknt`
    def augknt_cases(k, specs):
        for name, x in (("uniform", xu), ("nonuniform", xn), ("graded", xg)):
            for tag, (left, right) in specs.items():
                add(cid=f"bc_{tag}_k{k}_{name}", x=x, y=f(x), k=k, bc=("ends",), left=left, right=right)

    augknt_cases(2, {
        "clamped_left": (("clamped",), ("none",)),
        "natural_right": (("none",), ("natural",)),
        "natural_left": (("natural",), ("none",)),
        "d1_right": (("none",), ("derivs", [1], [0.4])),
        "d2_left": (("derivs", [2], [-0.6]), ("none",)),
    })
    augknt_cases(3, {
        "clamped": (("clamped",), ("clamped",)),
        "natural": (("natural",), ("natural",)),
        "clamped_natural": (("clamped",), ("natural",)),
        "d1_d2": (("derivs", [1], [0.75]), ("derivs", [2], [-0.5])),
        "d12_left": (("derivs", [1, 2], [0.5, -0.25]), ("none",)),
        "d12_right": (("none",), ("derivs", [1, 2], [0.5, -0.25])),
        "d3_d3": (("derivs", [3], [2.0]), ("derivs", [3], [-2.0])),
    })
    augknt_cases(4, {
        "d12_natural": (("derivs", [1, 2], [0.5, -0.25]), ("natural",)),
        "clamped_d12": (("clamped",), ("derivs", [1, 2], [0.5, -0.25])),
        "d123_left": (("derivs", [1, 2, 3], [0.0, 0.1, 0.2]), ("none",)),
        "natural_d14": (("natural",), ("derivs", [1, 4], [0.3, 0.7])),
    })
    augknt_cases(5, {
        "d12_d12": (("derivs", [1, 2], [0.5, -0.25]), ("derivs", [1, 2], [0.1, 0.9])),
        "d123_d1": (("derivs", [1, 2, 3], [0.0, 0.1, 0.2]), ("derivs", [1], [0.3])),
        "d1_d123": (("derivs", [1], [0.3]), ("derivs", [1, 2, 3], [0.0, 0.1, 0.2])),
        "d23_d23": (("derivs", [2, 3], [0.5, -0.25]), ("derivs", [2, 3], [0.1, 0.9])),
        "clamped_d245": (("clamped",), ("derivs", [2, 4, 5], [0.0, 0.2, -0.4])),
    })
    # user knots together with boundary conditions
    add(cid="user_t_augknt_clamped_k3", x=xn, y=f(xn), k=3, t=np.concatenate([[xn[0]] * 3, xn, [xn[-1]] * 3]),
        bc=("ends",), left=("clamped",), right=("clamped",))
    add(cid="user_t_k4_none_none", x=xn, y=f(xn), k=4,
        t=np.concatenate([[xn[0]] * 5, xn[2:-3], [xn[-1]] * 5]), bc=("ends",), left=("none",), right=("none",))
    # periodic: k = 0 and 1 are special cases of SciPy (plain interpolants); k >= 2 uses the cyclic system
    for k in range(0, 6):
        for name, x in (("uniform", xu), ("nonuniform", xn)):
            yy = f(x)
            yy[-1] = yy[0]
            add(cid=f"periodic_k{k}_{name}", x=x, y=yy, k=k, bc=("periodic",))
    xs3 = np.array([0.0, 0.7, 2.0, 2.6])  # n = 4 <= k for k = 4, 5: the dense path
    for k in (2, 3, 4, 5):
        yy = np.array([1.0, -0.5, 0.4, 1.0])
        add(cid=f"periodic_short_k{k}", x=xs3, y=yy, k=k, bc=("periodic",))
    for k in (2, 3, 4, 5):
        # n = k + 1 and n = 2k: around the switch between the dense and the Woodbury path
        for n in (k + 1, k + 2, 2 * k + 1):
            x = np.cumsum(0.4 + rng.random(n)) - 0.4
            yy = 2.0 * rng.random(n) - 1.0
            yy[-1] = yy[0]
            add(cid=f"periodic_n{n}_k{k}", x=x, y=yy, k=k, bc=("periodic",))
    xl = np.cumsum(0.2 + rng.random(60)) - 0.2
    for k in (3, 4, 5):
        yy = np.sin(2 * math.pi * (xl - xl[0]) / (xl[-1] - xl[0])) + 0.3 * np.cos(6 * math.pi * (xl - xl[0]) / (xl[-1] - xl[0]))
        yy[-1] = yy[0]
        add(cid=f"periodic_n60_k{k}", x=xl, y=yy, k=k, bc=("periodic",),
            query=np.concatenate([xl[:5], xl[-5:], np.linspace(xl[0] - 3.0, xl[-1] + 4.0, 23)]))
    # SciPy's periodic check is np.allclose(y[0], y[-1], atol=1e-15) with the default rtol = 1e-5
    ycl = f(xn) + 2.0
    ycl[-1] = ycl[0] * (1 + 4e-6)
    add(cid="periodic_close_not_equal_k3", x=xn, y=ycl, k=3, bc=("periodic",))
    ycl_dense = np.array([1.5, -0.5, 0.4, 1.5 * (1 - 9e-6)])
    add(cid="periodic_close_not_equal_dense_k4", x=xs3, y=ycl_dense, k=4, bc=("periodic",))
    ycl_over = f(xn) + 2.0
    ycl_over[-1] = ycl_over[0] * (1 + 2e-5)
    add(cid="err_periodic_just_over_rtol", x=xn, y=ycl_over, k=3, bc=("periodic",), error_kind="PeriodicEndpointMismatch")
    add(cid="err_periodic_zero_vs_tiny", x=xn, y=np.concatenate([[0.0], f(xn)[1:-1], [1e-14]]), k=3, bc=("periodic",),
        error_kind="PeriodicEndpointMismatch")
    # batch shapes
    yb = np.stack([f(xn), np.cos(xn), xn * xn - 1.0, 0.5 - xn], axis=1).reshape(len(xn), 2, 2)
    add(cid="batch_2x2_default_k3", x=xn, y=yb, k=3)
    add(cid="batch_2x2_clamped_k3", x=xn, y=yb, k=3, bc=("ends",), left=("clamped",), right=("clamped",))
    add(cid="batch_2x2_derivs_k3", x=xn, y=yb, k=3, bc=("ends",),
        left=("derivs", [1], [np.array([[0.1, 0.2], [0.3, 0.4]])]), right=("derivs", [2], [np.array([[1.0, -1.0], [0.5, 0.25]])]))
    ybp = yb.copy()
    ybp[-1] = ybp[0]
    add(cid="batch_2x2_periodic_k3", x=xn, y=ybp, k=3, bc=("periodic",))
    add(cid="batch_2x2_periodic_k5_dense", x=xs3, y=np.stack([np.array([1.0, -0.5, 0.4, 1.0])] * 4, axis=1).reshape(4, 2, 2) * np.array([[1.0, 2.0], [-1.0, 0.5]]), k=5, bc=("periodic",))
    add(cid="batch_3_k1", x=xn, y=np.stack([f(xn), xn, -xn], axis=1), k=1)
    add(cid="batch_3_k0", x=xn, y=np.stack([f(xn), xn, -xn], axis=1), k=0)
    # complex ordinates and complex derivative values
    yc = f(xn) + 1j * np.cos(xn)
    add(cid="complex_default_k3", x=xn, y=yc, k=3)
    add(cid="complex_clamped_k3", x=xn, y=yc, k=3, bc=("ends",), left=("clamped",), right=("clamped",))
    add(cid="complex_derivs_k3", x=xn, y=yc, k=3, bc=("ends",), left=("derivs", [1], [0.5 - 1j]), right=("derivs", [2], [-1 + 2j]))
    ycp = yc.copy()
    ycp[-1] = ycp[0]
    add(cid="complex_periodic_k3", x=xn, y=ycp, k=3, bc=("periodic",))
    add(cid="complex_periodic_dense_k4", x=xs3, y=np.array([1 + 1j, -0.5, 0.4 - 2j, 1 + 1j]), k=4, bc=("periodic",))
    add(cid="complex_k1", x=xn, y=yc, k=1)
    add(cid="complex_k0", x=xn, y=yc, k=0)
    # small n
    add(cid="n2_k1", x=[0.0, 1.0], y=[1.0, 3.0], k=1)
    add(cid="n2_k0", x=[0.0, 1.0], y=[1.0, 3.0], k=0)
    add(cid="n3_k2", x=[0.0, 0.5, 2.0], y=[1.0, -1.0, 2.0], k=2)
    add(cid="n4_k3", x=[0.0, 0.5, 2.0, 2.2], y=[1.0, -1.0, 2.0, 0.0], k=3)
    add(cid="n4_k1_user_t", x=[0.0, 0.5, 2.0, 2.2], y=[1.0, -1.0, 2.0, 0.0], k=1, t=[0.0, 0.0, 0.5, 2.0, 2.2, 2.2])
    add(cid="n4_k1_user_t_nonclamped", x=[0.0, 0.5, 2.0, 2.2], y=[1.0, -1.0, 2.0, 0.0], k=1, t=[-0.5, 0.0, 1.0, 2.1, 2.3, 4.0])
    # errors
    ok_x, ok_y = [0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 0.0, 1.0, 0.5]
    err = dict(x=ok_x, y=ok_y)
    add(cid="err_x_duplicate", x=[0.0, 1.0, 1.0, 3.0, 4.0], y=ok_y, k=3, error_kind="DuplicateX")
    add(cid="err_x_decreasing", x=[4.0, 3.0, 2.0, 1.0, 0.0], y=ok_y, k=3, error_kind="XNotIncreasing")
    add(cid="err_x_unsorted", x=[0.0, 2.0, 1.0, 3.0, 4.0], y=ok_y, k=3, error_kind="XNotIncreasing")
    add(cid="err_x_nan", x=[0.0, float("nan"), 2.0, 3.0, 4.0], y=ok_y, k=3, error_kind="NonFiniteInput")
    add(cid="err_y_inf", x=ok_x, y=[0.0, 1.0, float("inf"), 1.0, 0.5], k=3, error_kind="NonFiniteInput")
    add(cid="err_y_length", x=ok_x, y=[0.0, 1.0, 0.0, 1.0], k=3, error_kind="SampleLength")
    add(cid="err_k0_with_t", x=ok_x, y=ok_y, k=0, t=[0.0, 1.0, 2.0, 3.0, 4.0, 4.0], error_kind="TooMuchInfo")
    add(cid="err_k0_with_bc", x=ok_x, y=ok_y, k=0, bc=("ends",), left=("clamped",), right=("clamped",), error_kind="TooMuchInfo")
    add(cid="err_k1_with_bc", x=ok_x, y=ok_y, k=1, bc=("ends",), left=("natural",), right=("natural",), error_kind="TooMuchInfo")
    add(cid="err_periodic_user_t", x=ok_x, y=[0.0, 1.0, 0.0, 1.0, 0.0], k=3, t=[0.0] * 4 + [2.0] + [4.0] * 4, bc=("periodic",), error_kind="PeriodicKnotsGiven")
    add(cid="err_periodic_mismatch", x=ok_x, y=ok_y, k=3, bc=("periodic",), error_kind="PeriodicEndpointMismatch")
    add(cid="err_periodic_mismatch_batch", x=ok_x, y=np.stack([[0.0, 1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0, 2.0]], axis=1), k=3,
        bc=("periodic",), error_kind="PeriodicEndpointMismatch")
    add(cid="err_t_too_short", x=ok_x, y=ok_y, k=3, t=[0.0] * 4 + [4.0] * 3, error_kind="KnotsTooFew")
    add(cid="err_t_unsorted", x=ok_x, y=ok_y, k=3, t=[0.0] * 4 + [2.5, 2.0] + [4.0] * 4, error_kind="KnotsNotSorted")
    add(cid="err_t_nan", x=ok_x, y=ok_y, k=3, t=[0.0] * 4 + [float("nan")] + [4.0] * 4, error_kind="NonFiniteInput")
    add(cid="err_x_outside_t", x=ok_x, y=ok_y, k=3, t=[0.5] * 4 + [2.0] + [4.0] * 4, error_kind="OutOfBounds")
    add(cid="err_bc_count_short", x=ok_x, y=ok_y, k=3, bc=("ends",), left=("clamped",), right=("none",), error_kind="DerivativeCount")
    add(cid="err_bc_count_extra", x=ok_x, y=ok_y, k=3, bc=("ends",), left=("derivs", [1, 2], [0.0, 0.0]), right=("derivs", [1, 2], [0.0, 0.0]), error_kind="DerivativeCount")
    add(cid="err_bc_order_too_high", x=ok_x, y=ok_y, k=3, bc=("ends",), left=("derivs", [4], [0.0]), right=("derivs", [1], [0.0]), error_kind="BadBoundaryOrder")
    add(cid="err_bc_order_too_high_right", x=ok_x, y=ok_y, k=3, bc=("ends",), left=("derivs", [1], [0.0]), right=("derivs", [4], [0.0]), error_kind="BadBoundaryOrder")
    add(cid="err_bc_order0_duplicates_value", x=ok_x, y=ok_y, k=3, bc=("ends",), left=("derivs", [0, 1], [0.0, 1.0]), right=("none",),
        error_kind="SingularSystem")
    add(cid="err_default_few_points_k3", x=[0.0, 1.0], y=[0.0, 1.0], k=3, error_kind="DerivativeCount")
    add(cid="err_default_few_points_k5", x=[0.0, 1.0, 2.0], y=[0.0, 1.0, 0.5], k=5, error_kind="DerivativeCount")
    add(cid="err_k1_user_t_wrong_count", x=ok_x, y=ok_y, k=1, t=[0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0], error_kind="DerivativeCount")
    add(cid="err_singular", x=ok_x, y=ok_y, k=3, t=[0.0] * 5 + [4.0] * 4, error_kind="SingularSystem")
    return rows


# ------------------------------------------------------------------ rendering


def preamble(title, files):
    return "\n".join([
        f"# {title}",
        f"# SciPy v1.16.3 commit {SCIPY_COMMIT}: {files}",
        reference_data.header(
            "scripts/gen_interpolate_bspline_reference.py",
            scipy=scipy.__version__, numpy=np.__version__, python=platform.python_version(),
        ).rstrip(),
    ])


def render(rows, header, title, files) -> str:
    lines = [",".join(row[k] for k in header) for row in rows]
    return preamble(title, files) + "\n" + ",".join(header) + "\n" + "\n".join(lines) + "\n"


# `--check` only detects drift of the regenerated SciPy output from the committed CSV (SciPy
# version, platform LAPACK rounding): per cell, 1e-10 of the cell's largest magnitude. The strict,
# problem-derived bounds are the Rust tests'.
DRIFT_RTOL = 1e-10
SPLINE_NUMERIC = ["out_t", "out_c_re", "out_c_im", "out_re", "out_im"]
INTERP_NUMERIC = ["out_t", "out_c_re", "out_c_im", "eval_re", "eval_im", "cond1"]


def drift(column: str):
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
        worst = 0.0
        for p, q in pairs:
            if (math.isnan(p) and math.isnan(q)) or p == q:
                continue
            if not (math.isfinite(p) and math.isfinite(q)):
                return math.inf
            worst = max(worst, abs(p - q) / (DRIFT_RTOL * scale) if scale else math.inf)
        return worst * DRIFT_RTOL
    return compare


def check_file(path, header, numeric, generated):
    if not path.is_file():
        raise SystemExit(f"missing {path}; generate the fixtures with this script")
    current_lines = path.read_text().splitlines()
    if not any(f"SciPy v1.16.3 commit {SCIPY_COMMIT}" in line for line in current_lines[:4]):
        raise SystemExit(f"{path}: missing SciPy source provenance in the fixture header")
    old_columns, old_rows = reference_data.read_csv(path)
    new_columns, new_rows = reference_data.parse_csv(generated)
    if old_columns != header or new_columns != header:
        raise SystemExit(f"{path}: unexpected columns; regenerate and review the fixture diff")
    # rows are keyed by (id, op, nu, call_extrapolate, a) for spline.csv; add a running key
    comparators = {
        column: (lambda old, new, column=column: 0.0 if old[column] == new[column] else math.inf)
        for column in header if column not in numeric and column != "id"
    }
    comparators.update({column: drift(column) for column in numeric if column in header})
    failures = reference_data.check(
        old_rows, new_rows, comparators, DRIFT_RTOL, {},
        labels={column: f"{column} (drift)" for column in comparators},
    )
    if failures:
        raise SystemExit(f"{path}: {failures} generated values differ from the committed fixtures")
    return len(new_rows)


def unique_ids(rows):
    """spline.csv has several rows per spline: make the `id` column unique by suffixing a counter."""
    seen: dict[str, int] = {}
    for row in rows:
        key = row["id"]
        index = seen.get(key, 0)
        seen[key] = index + 1
        row["id"] = f"{key}#{index}"
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare generated reference values without writing")
    args = parser.parse_args()
    if scipy.__version__ != SCIPY_VERSION or np.__version__ != NUMPY_VERSION:
        raise SystemExit(
            f"requires SciPy {SCIPY_VERSION} and NumPy {NUMPY_VERSION}; got {scipy.__version__} and {np.__version__}"
        )
    spline_rows = unique_ids(build_spline_rows())
    interp_rows = build_interp_rows()
    spline_text = render(
        spline_rows, SPLINE_HEADER, "SciPy BSpline reference fixtures",
        "scipy/interpolate/_bsplines.py (BSpline), src/__fitpack.cc, _fitpack_impl.py (splder, splantider)")
    interp_text = render(
        interp_rows, INTERP_HEADER, "SciPy make_interp_spline reference fixtures",
        "scipy/interpolate/_bsplines.py (make_interp_spline, _not_a_knot, _augknt, _periodic_knots, _make_periodic_spline)")
    if args.check:
        a = check_file(SPLINE, SPLINE_HEADER, SPLINE_NUMERIC, spline_text)
        b = check_file(INTERP, INTERP_HEADER, INTERP_NUMERIC, interp_text)
        print(f"SciPy {scipy.__version__}, NumPy {np.__version__}, Python {platform.python_version()}")
        print(f"OK: {a} BSpline rows and {b} make_interp_spline rows; inputs and error rows exact, "
              f"SciPy outputs within {DRIFT_RTOL:g} of the cell scale")
        return 0
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SPLINE.write_text(spline_text)
    INTERP.write_text(interp_text)
    print(f"wrote {len(spline_rows)} rows to {SPLINE.relative_to(ROOT)} and {len(interp_rows)} to {INTERP.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
