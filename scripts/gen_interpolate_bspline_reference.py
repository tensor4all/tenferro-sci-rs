# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5", "mpmath==1.3.0"]
# ///
"""Generate and check the SciPy fixtures for `scipy.interpolate.BSpline`, `make_interp_spline`,
`make_lsq_spline` (`method="norm-eq"` and `method="qr"`) and `make_smoothing_spline`.

Run from the repository root:

    uv run scripts/gen_interpolate_bspline_reference.py
    uv run scripts/gen_interpolate_bspline_reference.py --check

SciPy target: v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34,
`scipy/interpolate/_bsplines.py` (`BSpline`, `make_interp_spline`, `_not_a_knot`,
`_augknt`, `_periodic_knots`, `_make_periodic_spline`) and the compiled helpers in
`scipy/interpolate/src/__fitpack.cc` / `_dierckxmodule.cc` (`evaluate_spline`,
`_deBoor_D`, `_find_interval`, `_coloc_matrix`, `data_matrix`), plus `_fitpack_impl.py`
(`splder`, `splantider`).

Five files are written under `crates/tsci-interpolate/tests/data/bspline/`:

* `spline.csv`: one row per operation on a `BSpline` (`eval`, `derivative`,
  `antiderivative`, `integrate`, `design_matrix`, `basis_element`) or per construction
  error. The spline is described by `k`, `t`, and `c` (flattened `[coefficient, batch...]`
  row-major); outputs are `out_t`, `out_c_*` (coefficients), `out_*` (values) and `out_idx`.
* `interp.csv`: one row per `make_interp_spline` call (inputs `x`, `y` flattened
  `[sample, batch...]`, `k`, optional `t`, boundary conditions) with the knots, coefficients
  and values of the result, the 1-norm condition number of the collocation system
  (`cond1`, computed with numpy from SciPy's own basis evaluation) and, for error rows,
  SciPy's message and the Rust error variant.

* `lsq_qr.csv`: one row per `make_lsq_spline(..., method="qr")` call: the cases of `lsq.csv` plus repeated abscissae,
  ill-conditioned fits and rank-deficient problems. Besides SciPy's coefficients and values each result row holds the
  least-squares solution computed with mpmath (50 and 80 digits, which must agree) and the scales of the Rust test's
  perturbation bound for a QR solve: the 2-norm condition number `cond2` and smallest singular value `smin` of `W A`,
  and per batch entry `||W y||_2` (`bnorm`) and the residual `||W (y - A c)||_2` (`rnorm`). `gain` marks the fits on
  which the test requires QR to be at least 100 times more accurate than the normal equations. On a rank-deficient
  problem `scipy_error` records what SciPy does (an exception, or `no error raised`).

* `lsq.csv`: one row per `make_lsq_spline(x, y, t, k, w, method="norm-eq")` call: inputs, SciPy's
  coefficients and values, and the scales of the Rust test's bound for the normal-equations solve: the 1-norm
  condition number `cond1` of `N = A^T W^2 A` (`A` the collocation matrix from SciPy's own basis evaluation),
  `ninv1 = ||N^-1||_1` and, per batch entry, `rhs_abs1 = ||A^T W^2 |y| ||_1`. `method="qr"` is not
  implemented in Rust (it needs a banded QR that colmat does not provide) and has no rows.
* `smoothing.csv`: one row per `make_smoothing_spline(x, y, w, lam)` call (`lam_in` empty for the GCV choice;
  `lam_out` is then SciPy's own per-batch-entry `lam`, captured from `_compute_optimal_gcv_parameter`), with the
  coefficients and values, and the scales of the bound: the 1-norm condition number of SciPy's own banded
  system `X + lam wE` (`cond1`, per batch entry), the 1-norm of its solution (`c1`), the 1-norm of
  `d c / d lam` (`dc_dlam1`, to translate a `lam` difference into coefficients) and `tamp`, the largest
  absolute row sum of the map from natural-spline to B-spline coefficients (SciPy's equations (2.2.10)).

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

import mpmath as mp
import numpy as np
import scipy
import scipy.linalg
from scipy.interpolate import BSpline, _bsplines, make_interp_spline, make_lsq_spline, make_smoothing_spline
import reference_data

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "crates" / "tsci-interpolate" / "tests" / "data" / "bspline"
SPLINE = DATA_DIR / "spline.csv"
INTERP = DATA_DIR / "interp.csv"
LSQ = DATA_DIR / "lsq.csv"
LSQ_QR = DATA_DIR / "lsq_qr.csv"
SMOOTHING = DATA_DIR / "smoothing.csv"
SCIPY_VERSION = "1.16.3"
NUMPY_VERSION = "2.3.5"
MPMATH_VERSION = "1.3.0"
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


# ------------------------------------------------------------------ make_lsq_spline

LSQ_HEADER = [
    "id", "status", "method", "k", "x", "batch_shape", "y_re", "y_im", "t", "w", "out_c_re", "out_c_im",
    "query", "nu_max", "eval_re", "eval_im", "cond1", "ninv1", "rhs_abs1", "scipy_error", "rust_error",
]
LSQ_NUMERIC = ["out_c_re", "out_c_im", "eval_re", "eval_im", "cond1", "ninv1", "rhs_abs1"]


def lsq_row(**kw) -> dict:
    row = {key: "" for key in LSQ_HEADER}
    row.update(kw)
    return row


def clamped_knots(x0, x1, interior, k):
    return np.concatenate([[x0] * (k + 1), np.asarray(interior, dtype=float), [x1] * (k + 1)])


def make_lsq_row(*, cid, x, y, t, k=3, w=None, query=None, error_kind=None, not_run=None):
    """One `make_lsq_spline(..., method="norm-eq")` call.

    `not_run` is the reason SciPy is not called (its compiled code corrupts the heap on that input; see
    `docs/upstream-issues.md`); the row then only asserts the Rust error.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    t = np.asarray(t, dtype=float)
    row = lsq_row(id=cid, method="norm-eq", k=str(k), x=cells(x), batch_shape=";".join(str(s) for s in y.shape[1:]),
                  t=cells(t), w=cells(w) if w is not None else "")
    row["y_re"], row["y_im"] = pair(y)
    if not_run is not None:
        row["status"] = "error"
        row["scipy_error"] = clean(not_run)
        row["rust_error"] = error_kind
        return row

    def call():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return make_lsq_spline(x, y, t, k, w=None if w is None else np.asarray(w, dtype=float), method="norm-eq")

    if error_kind is not None:
        try:
            call()
        except (ValueError, np.linalg.LinAlgError) as exc:
            row["status"] = "error"
            row["scipy_error"] = clean(f"{type(exc).__name__}: {exc}")
            row["rust_error"] = error_kind
            return row
        raise AssertionError(f"{cid}: SciPy did not raise")
    spl = call()
    n = len(t) - k - 1
    row["status"] = "ok"
    row["out_c_re"], row["out_c_im"] = pair(spl.c)
    if query is None:
        qs = np.concatenate([x, 0.5 * (x[:-1] + x[1:]), [t[k] - 0.2 * (t[n] - t[k]), t[n] + 0.3 * (t[n] - t[k])]])
    else:
        qs = np.asarray(query, dtype=float)
    nu_max = min(k, 2)
    row["query"] = cells(qs)
    row["nu_max"] = str(nu_max)
    row["eval_re"], row["eval_im"] = pair(np.concatenate([np.ravel(spl(qs, nu)) for nu in range(nu_max + 1)]))
    # the normal-equations matrix N = A^T W^2 A, from SciPy's own basis evaluation, and the scales of the bound
    A = BSpline(t, np.eye(n), k, extrapolate=True)(x)
    w2 = (np.ones(len(x)) if w is None else np.asarray(w, dtype=float)) ** 2
    N = A.T @ (w2[:, None] * A)
    row["cond1"] = repr(float(np.linalg.cond(N, 1)))
    row["ninv1"] = repr(float(np.linalg.norm(np.linalg.inv(N), 1)))
    ya = np.abs(y).reshape(len(x), -1)
    row["rhs_abs1"] = cells(np.abs(A.T @ (w2[:, None] * ya)).sum(axis=0))
    return row


def build_lsq_rows(make=make_lsq_row) -> list[dict]:
    rows: list[dict] = []
    rng = np.random.default_rng(SEED + 2)

    def add(**kw):
        try:
            rows.append(make(**kw))
        except Exception as exc:
            raise SystemExit(f"{kw['cid']}: {type(exc).__name__}: {exc}")

    def f(x):
        return np.sin(2.0 * x) + 0.3 * x

    xu = np.linspace(0.0, 3.0, 31)
    xn = np.concatenate([[0.0], np.sort(3.0 * rng.random(38)), [3.0]])
    for k in range(0, 6):
        yu = f(xu) + 0.05 * rng.standard_normal(len(xu))
        yn = f(xn) + 0.05 * rng.standard_normal(len(xn))
        add(cid=f"uniform_k{k}", x=xu, y=yu, t=clamped_knots(0.0, 3.0, [0.7, 1.5, 2.2], k), k=k)
        wn = 0.5 + rng.random(len(xn))
        add(cid=f"nonuniform_weighted_k{k}", x=xn, y=yn, t=clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], k), k=k, w=wn)
    # the single-argument form of SciPy: no weights is weights of one
    add(cid="no_interior_k3", x=xu, y=f(xu), t=clamped_knots(0.0, 3.0, [], 3), k=3)
    # weights: zeros drop points, negative weights count as their square, large dynamic range
    wz = 0.5 + rng.random(len(xn))
    wz[[3, 4, 5, 20]] = 0.0
    add(cid="zero_weights_k3", x=xn, y=f(xn) + 0.05 * rng.standard_normal(len(xn)), t=clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], 3), k=3, w=wz)
    wneg = 0.5 + rng.random(len(xn))
    wneg[::3] *= -1.0
    add(cid="negative_weights_k3", x=xn, y=f(xn), t=clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], 3), k=3, w=wneg)
    wrange = 10.0 ** rng.uniform(-4.0, 4.0, len(xn))
    add(cid="weights_eight_decades_k3", x=xn, y=f(xn) + 0.05 * rng.standard_normal(len(xn)),
        t=clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], 3), k=3, w=wrange)
    # knots that are not clamped: the data lie in t[k]..t[n], the knots reach beyond them
    for k in (1, 2, 3, 4):
        lead = np.linspace(-0.6, 0.0, k + 1)
        trail = np.linspace(3.0, 3.6, k + 1)
        add(cid=f"unclamped_k{k}", x=xu, y=f(xu) + 0.02 * rng.standard_normal(len(xu)),
            t=np.concatenate([lead, [0.8, 1.6, 2.2], trail]), k=k,
            query=np.concatenate([np.linspace(-0.4, 3.4, 17), xu[:3]]))
    # data on the knots, a multiple interior knot, an interior knot with data only on one side
    add(cid="data_on_knots_k3", x=xu, y=f(xu), t=clamped_knots(0.0, 3.0, [0.9, 1.5, 2.1], 3), k=3)
    add(cid="double_interior_knot_k3", x=xn, y=f(xn) + 0.05 * rng.standard_normal(len(xn)),
        t=clamped_knots(0.0, 3.0, [1.2, 1.2, 2.0], 3), k=3)
    add(cid="triple_interior_knot_k2", x=xn, y=f(xn) + 0.05 * rng.standard_normal(len(xn)),
        t=clamped_knots(0.0, 3.0, [1.2, 1.2, 1.2], 2), k=2)
    # a large problem: 400 points, 53 coefficients
    xl = np.concatenate([[0.0], np.sort(10.0 * rng.random(398)), [10.0]])
    add(cid="large_k3", x=xl, y=np.sin(xl) * np.exp(-0.1 * xl) + 0.02 * rng.standard_normal(len(xl)),
        t=clamped_knots(0.0, 10.0, np.linspace(0.2, 9.8, 49), 3), k=3, w=0.5 + rng.random(len(xl)))
    add(cid="large_k5", x=xl, y=np.cos(xl) + 0.02 * rng.standard_normal(len(xl)),
        t=clamped_knots(0.0, 10.0, np.linspace(0.5, 9.5, 30), 5), k=5)
    # ill-conditioned: as many coefficients as points (square collocation system), and nearly-violated
    # Schoenberg-Whitney conditions (a basis function that sees one point close to the end of its support)
    xs = np.linspace(0.0, 1.0, 12)
    add(cid="square_k3", x=xs, y=f(xs), t=clamped_knots(0.0, 1.0, np.linspace(0.0, 1.0, 12)[2:-2], 3), k=3)
    xsw = np.array([0.0, 0.1, 0.2, 0.3, 0.45, 0.5, 0.52, 0.8, 0.9, 1.0])
    add(cid="near_schoenberg_whitney_k3", x=xsw, y=f(xsw), t=clamped_knots(0.0, 1.0, [0.5001, 0.51, 0.5101], 3), k=3)
    add(cid="near_schoenberg_whitney_k2", x=xsw, y=f(xsw), t=clamped_knots(0.0, 1.0, [0.45001, 0.4501, 0.7], 2), k=2)
    xc = np.concatenate([np.linspace(0.0, 0.4, 15), np.linspace(0.6, 1.0, 15), [0.5]])
    xc.sort()
    add(cid="gap_in_the_data_k3", x=xc, y=f(xc), t=clamped_knots(0.0, 1.0, [0.2, 0.45, 0.55, 0.8], 3), k=3)
    # ill-conditioned normal equations: nearly zero weights where one basis function has its data
    xw = np.linspace(0.0, 1.0, 40)
    for tag, weak in (("1e-3", 1e-3), ("1e-5", 1e-5), ("1e-6", 1e-6)):
        ww = np.where((xw > 0.38) & (xw < 0.62), weak, 1.0)
        add(cid=f"weak_weights_{tag}_k3", x=xw, y=f(xw), t=clamped_knots(0.0, 1.0, [0.2, 0.4, 0.45, 0.5, 0.55, 0.6, 0.8], 3), k=3, w=ww)
    xg = np.array([0.0, 1e-4, 3e-4, 1e-3, 1e-2, 0.1, 0.35, 0.6, 0.9, 1.0])
    add(cid="graded_k3", x=xg, y=f(xg), t=clamped_knots(0.0, 1.0, [1e-3, 0.1], 3), k=3)
    # batches and complex ordinates
    yb = np.stack([f(xn), np.cos(xn), xn * xn - 1.0, 0.5 - xn], axis=1).reshape(len(xn), 2, 2)
    yb = yb + 0.03 * rng.standard_normal(yb.shape)
    add(cid="batch_2x2_k3", x=xn, y=yb, t=clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], 3), k=3)
    add(cid="batch_2x2_weighted_k2", x=xn, y=yb, t=clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], 2), k=2, w=0.5 + rng.random(len(xn)))
    add(cid="batch_3_k0", x=xn, y=np.stack([f(xn), xn, -xn], axis=1), t=clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], 0), k=0)
    yc = f(xn) + 0.05 * rng.standard_normal(len(xn)) + 1j * (np.cos(xn) + 0.05 * rng.standard_normal(len(xn)))
    add(cid="complex_k3", x=xn, y=yc, t=clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], 3), k=3)
    add(cid="complex_weighted_k4", x=xn, y=yc, t=clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], 4), k=4, w=0.5 + rng.random(len(xn)))
    ycb = np.stack([yc, 2.0 * yc - 1j, np.conj(yc)], axis=1)
    add(cid="complex_batch_3_k3", x=xn, y=ycb, t=clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], 3), k=3)
    # minimal sizes
    add(cid="k1_two_points_no_interior", x=[0.0, 1.0], y=[1.0, 3.0], t=[0.0, 0.0, 1.0, 1.0], k=1)
    add(cid="k0_four_points", x=[0.5, 1.5, 2.5, 3.5], y=[1.0, 3.0, 5.0, 7.0], t=[0.0, 1.0, 2.0, 3.0, 4.0], k=0)
    add(cid="k0_points_on_the_knots", x=[0.0, 1.0, 2.0, 3.0, 4.0], y=[1.0, 3.0, 5.0, 7.0, 9.0], t=[0.0, 1.0, 2.0, 3.0, 4.0], k=0)
    # errors: validation in SciPy's order
    ok_x = np.linspace(0.0, 3.0, 12)
    ok_y = f(ok_x)
    ok_t = clamped_knots(0.0, 3.0, [1.0, 2.0], 3)
    add(cid="err_x_nan", x=np.where(np.arange(12) == 4, np.nan, ok_x), y=ok_y, t=ok_t, error_kind="NonFiniteInput")
    add(cid="err_y_inf", x=ok_x, y=np.where(np.arange(12) == 4, np.inf, ok_y), t=ok_t, error_kind="NonFiniteInput")
    add(cid="err_t_nan", x=ok_x, y=ok_y, t=np.where(np.arange(len(ok_t)) == 5, np.nan, ok_t), error_kind="NonFiniteInput")
    add(cid="err_w_nan", x=ok_x, y=ok_y, t=ok_t, w=np.where(np.arange(12) == 4, np.nan, 1.0), error_kind="NonFiniteInput")
    add(cid="err_too_few_points", x=ok_x[:3], y=ok_y[:3], t=ok_t, error_kind="TooFewLsqPoints")
    add(cid="err_t_unsorted", x=ok_x, y=ok_y, t=np.array([0.0] * 4 + [2.0, 1.0] + [3.0] * 4), error_kind="KnotsNotSorted")
    add(cid="err_y_length", x=ok_x, y=ok_y[:-1], t=ok_t, error_kind="SampleLength")
    add(cid="err_x_below_t", x=ok_x, y=ok_y, t=clamped_knots(0.5, 3.0, [1.0, 2.0], 3), error_kind="OutOfBounds")
    add(cid="err_x_above_t_end", x=ok_x, y=ok_y, t=clamped_knots(0.0, 2.5, [1.0, 2.0], 3), error_kind="OutOfBounds")
    add(cid="err_w_length", x=ok_x, y=ok_y, t=ok_t, w=np.ones(11), error_kind="SampleLength")
    add(cid="err_x_duplicate", x=np.concatenate([ok_x[:5], ok_x[4:5], ok_x[6:]]), y=ok_y, t=ok_t, error_kind="DuplicateX")
    add(cid="err_x_decreasing", x=ok_x[::-1], y=ok_y, t=ok_t, error_kind="XNotIncreasing")
    # SciPy's bound test is `x[-1] > t[-k]`, which admits points in t[n]..t[n + 1]; its compiled code then writes
    # outside its arrays (heap corruption, a process abort in the probe). Not run.
    t_weak = np.array([0.0] * 4 + [1.0, 2.0, 3.0] + [4.0, 5.0, 6.0, 7.0])
    add(cid="err_x_between_tn_and_tn1", x=np.linspace(0.0, 4.5, 19), y=np.sin(np.linspace(0.0, 4.5, 19)), t=t_weak, k=3,
        error_kind="OutOfBounds", not_run="SciPy writes out of bounds here (heap corruption); not run")
    add(cid="err_k0_x_beyond_last_knot", x=[0.5, 1.5, 2.5, 3.5], y=[1.0, 3.0, 5.0, 7.0], t=[0.0, 1.0, 2.0, 3.0], k=0,
        error_kind="OutOfBounds", not_run="SciPy does not check the bounds for k = 0 and writes out of bounds here (heap corruption); not run")
    # numerical failures: a basis function with no data in its support makes N singular (zero pivot);
    # fewer points than coefficients makes N singular
    add(cid="err_no_data_in_support", x=np.concatenate([np.linspace(0.0, 1.0, 8), np.linspace(2.0, 3.0, 8)]),
        y=np.zeros(16), t=clamped_knots(0.0, 3.0, [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9], 3), error_kind="NotPositiveDefinite")
    add(cid="err_more_coefficients_than_points", x=np.linspace(0.0, 1.0, 6), y=np.arange(6.0),
        t=clamped_knots(0.0, 1.0, np.linspace(0.1, 0.9, 6), 3), error_kind="NotPositiveDefinite")
    add(cid="err_all_weights_zero", x=ok_x, y=ok_y, t=ok_t, w=np.zeros(12), error_kind="NotPositiveDefinite")
    return rows


# ------------------------------------------------------ make_lsq_spline(method="qr")


LSQ_QR_HEADER = [
    "id", "status", "method", "k", "x", "batch_shape", "y_re", "y_im", "t", "w", "out_c_re", "out_c_im",
    "exact_c_re", "exact_c_im", "query", "nu_max", "eval_re", "eval_im", "cond2", "smin", "bnorm", "rnorm", "gain",
    "scipy_error", "rust_error",
]
LSQ_QR_NUMERIC = ["out_c_re", "out_c_im", "exact_c_re", "exact_c_im", "eval_re", "eval_im", "cond2", "smin", "bnorm", "rnorm"]
MP_DPS = (50, 80)


def mp_basis_row(t, k, x, n):
    """Row `x` of the collocation matrix in mpmath: the Cox-de Boor recursion on the interval SciPy uses
    (the last `ell` in `k..n` with `t[ell] <= x`)."""
    ell = max(i for i in range(k, n) if t[i] <= x)
    tm = [mp.mpf(float(v)) for v in t]
    xm = mp.mpf(float(x))
    h = [mp.mpf(1)]
    for j in range(1, k + 1):
        new = [mp.mpf(0)] * (j + 1)
        for r in range(1, j + 1):
            xb, xa = tm[ell + r], tm[ell + r - j]
            if xb == xa:
                continue
            f = h[r - 1] / (xb - xa)
            new[r - 1] += f * (xb - xm)
            new[r] = f * (xm - xa)
        h = new
    return ell - k, h


def mp_lsq(x, t, k, w, columns, dps):
    """The weighted least-squares coefficients of every real right-hand side in `columns`, and the residual norms,
    by a banded Cholesky factorization of the normal equations at `dps` digits."""
    with mp.workdps(dps):
        n = len(t) - k - 1
        rows = []
        for xi, wi in zip(x, w, strict=True):
            first, values = mp_basis_row(t, k, xi, n)
            rows.append((first, [mp.mpf(float(wi)) * v for v in values], mp.mpf(float(wi))))
        band = [[mp.mpf(0)] * (k + 1) for _ in range(n)]  # band[i][d] = N[i, i - d]
        for first, a, _ in rows:
            for r in range(k + 1):
                for q in range(r + 1):
                    band[first + r][r - q] += a[r] * a[q]
        low = [[mp.mpf(0)] * (k + 1) for _ in range(n)]
        for i in range(n):
            for j in range(max(0, i - k), i + 1):
                acc = band[i][i - j] - mp.fsum(low[i][i - m] * low[j][j - m] for m in range(max(0, i - k), j))
                low[i][i - j] = mp.sqrt(acc) if i == j else acc / low[j][0]
        out, residuals = [], []
        for column in columns:
            b = [wi * mp.mpf(float(v)) for (_, _, wi), v in zip(rows, column, strict=True)]
            rhs = [mp.mpf(0)] * n
            for (first, a, _), bi in zip(rows, b, strict=True):
                for r in range(k + 1):
                    rhs[first + r] += a[r] * bi
            z = [mp.mpf(0)] * n
            for i in range(n):
                z[i] = (rhs[i] - mp.fsum(low[i][i - m] * z[m] for m in range(max(0, i - k), i))) / low[i][0]
            c = [mp.mpf(0)] * n
            for i in range(n - 1, -1, -1):
                c[i] = (z[i] - mp.fsum(low[m][m - i] * c[m] for m in range(i + 1, min(n, i + k + 1)))) / low[i][0]
            res = [bi - mp.fsum(a[r] * c[first + r] for r in range(k + 1)) for (first, a, _), bi in zip(rows, b, strict=True)]
            out.append(c)
            residuals.append(mp.sqrt(mp.fsum(v * v for v in res)))
        return out, residuals


def reference_solution(cid, x, t, k, w, columns):
    low, _ = mp_lsq(x, t, k, w, columns, MP_DPS[0])
    high, residuals = mp_lsq(x, t, k, w, columns, MP_DPS[1])
    with mp.workdps(MP_DPS[1]):
        for a, b in zip(low, high, strict=True):
            scale = max(abs(v) for v in b)
            if any(abs(p - q) > mp.mpf("1e-24") * scale for p, q in zip(a, b)):
                raise AssertionError(f"{cid}: mpmath solutions at {MP_DPS} digits disagree")
    return np.array([[float(v) for v in c] for c in high]).T, np.array([float(v) for v in residuals])


def make_lsq_qr_row(*, cid, x, y, t, k=3, w=None, query=None, error_kind=None, not_run=None, gain=False):
    """One `make_lsq_spline(..., method="qr")` call.

    `error_kind` is the Rust variant; `RankDeficient` rows record whatever SciPy does. `not_run` is ignored: the `qr`
    path of SciPy raises where the `norm-eq` path writes out of bounds (`data_matrix` checks the interval).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    t = np.asarray(t, dtype=float)
    w = None if w is None else np.asarray(w, dtype=float)
    row = {key: "" for key in LSQ_QR_HEADER}
    row.update(id=cid, method="qr", k=str(k), x=cells(x), batch_shape=";".join(str(s) for s in y.shape[1:]),
               t=cells(t), w=cells(w) if w is not None else "")
    row["y_re"], row["y_im"] = pair(y)

    def call():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return make_lsq_spline(x, y, t, k, w=w, method="qr")

    if error_kind is not None:
        row["status"] = "error"
        row["rust_error"] = error_kind
        if error_kind == "RankDeficient":
            n = len(t) - k - 1
            weighted = (np.ones(len(x)) if w is None else w)[:, None] * BSpline(t, np.eye(n), k, extrapolate=True)(x)
            if np.linalg.matrix_rank(weighted) >= n:
                raise AssertionError(f"{cid}: the matrix has full rank")
        try:
            call()
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            row["scipy_error"] = clean(f"{type(exc).__name__}: {exc}")
            return row
        if error_kind != "RankDeficient":
            raise AssertionError(f"{cid}: SciPy did not raise")
        row["scipy_error"] = "no error raised"
        return row
    spl = call()
    n = len(t) - k - 1
    row["status"] = "ok"
    row["out_c_re"], row["out_c_im"] = pair(spl.c)
    if query is None:
        qs = np.concatenate([x, 0.5 * (x[:-1] + x[1:]), [t[k] - 0.2 * (t[n] - t[k]), t[n] + 0.3 * (t[n] - t[k])]])
    else:
        qs = np.asarray(query, dtype=float)
    nu_max = min(k, 2)
    row["query"] = cells(qs)
    row["nu_max"] = str(nu_max)
    row["eval_re"], row["eval_im"] = pair(np.concatenate([np.ravel(spl(qs, nu)) for nu in range(nu_max + 1)]))
    weights = np.ones(len(x)) if w is None else w
    ym = y.reshape(len(x), -1)
    parts = [ym.real] + ([ym.imag] if np.iscomplexobj(y) else [])
    columns = [part[:, e] for part in parts for e in range(ym.shape[1])]
    exact, residual = reference_solution(cid, x, t, k, weights, columns)
    batch = ym.shape[1]
    if np.iscomplexobj(y):
        exact = exact[:, :batch] + 1j * exact[:, batch:]
        residual = np.hypot(residual[:batch], residual[batch:])
    row["exact_c_re"], row["exact_c_im"] = pair(exact)
    singular = np.linalg.svd(weights[:, None] * BSpline(t, np.eye(n), k, extrapolate=True)(x), compute_uv=False)
    row["cond2"] = repr(float(singular[0] / singular[-1]))
    row["smin"] = repr(float(singular[-1]))
    row["bnorm"] = cells(np.linalg.norm(weights[:, None] * ym, axis=0))
    row["rnorm"] = cells(residual)
    row["gain"] = "1" if gain else ""
    return row


def build_lsq_qr_rows() -> list[dict]:
    cases: list[dict] = []
    build_lsq_rows(lambda **kw: cases.append(kw))
    # where `qr` differs from the normal equations on the same input
    changed = {
        "err_x_duplicate": None,
        "err_x_decreasing": "XDecreasing",
        "err_no_data_in_support": "RankDeficient",
        "err_more_coefficients_than_points": "RankDeficient",
        "err_all_weights_zero": "RankDeficient",
    }
    for case in cases:
        if case["cid"] in changed:
            case["error_kind"] = changed[case["cid"]]

    rng = np.random.default_rng(SEED + 4)

    def add(**kw):
        cases.append(kw)

    def f(x):
        return np.sin(2.0 * x) + 0.3 * x

    # repeated abscissae, which only `qr` accepts, with different ordinates at equal points
    base = np.concatenate([[0.0], np.sort(3.0 * rng.random(28)), [3.0]])
    xr = np.sort(np.concatenate([base, base[::3], base[5:9], base[5:9], [0.0, 3.0]]))
    for k in range(0, 6):
        t = clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], k)
        add(cid=f"repeated_x_k{k}", x=xr, y=f(xr) + 0.05 * rng.standard_normal(len(xr)), t=t, k=k)
        add(cid=f"repeated_x_weighted_k{k}", x=xr, y=f(xr) + 0.05 * rng.standard_normal(len(xr)), t=t, k=k,
            w=0.5 + rng.random(len(xr)))
    yr = np.stack([f(xr), np.cos(xr)], axis=1) + 0.05 * rng.standard_normal((len(xr), 2))
    t3 = clamped_knots(0.0, 3.0, [0.9, 1.4, 2.1], 3)
    add(cid="repeated_x_complex_batch_k3", x=xr, y=yr + 1j * yr[:, ::-1] ** 2, t=t3, k=3, w=0.5 + rng.random(len(xr)))
    # as few distinct abscissae as coefficients
    add(cid="repeated_x_square_k3", x=np.repeat(np.linspace(0.0, 1.0, 7), 3), y=rng.standard_normal(21),
        t=clamped_knots(0.0, 1.0, [0.25, 0.5, 0.75], 3), k=3)

    # ill-conditioned fits: all data in a short piece of one knot interval, so the basis functions are nearly
    # dependent on it (no column scaling removes this). The ordinates are those of a spline, up to rounding.
    def ill(cid, k, width, *, w=None, batch=False, imag=False, gain=True):
        x = np.linspace(0.5 - width / 2, 0.5 + width / 2, 20)
        t = clamped_knots(0.0, 1.0, [], k)
        basis = BSpline(t, np.eye(k + 1), k)(x)
        c = np.cos(1.3 * np.arange(k + 1))
        y = basis @ c
        if batch:
            y = np.stack([y, basis @ np.sin(0.7 * np.arange(k + 1) + 1.0)], axis=1)
        if imag:
            y = y + 1j * (basis @ c[::-1])
        add(cid=cid, x=x, y=y, t=t, k=k, w=w, gain=gain, query=np.linspace(0.0, 1.0, 11))

    ill("ill_k2_1e-3", 2, 1e-3)
    ill("ill_k3_3e-2", 3, 3e-2)
    ill("ill_k3_1e-2", 3, 1e-2)
    ill("ill_k5_1e-1", 5, 1e-1)
    ill("ill_weighted_k3_1e-2", 3, 1e-2, w=0.5 + rng.random(20))
    ill("ill_batch_k3_1e-2", 3, 1e-2, batch=True)
    ill("ill_complex_k3_1e-2", 3, 1e-2, imag=True)
    # beyond what the normal equations can do at all
    ill("ill_k3_1e-3", 3, 1e-3, gain=False)
    ill("ill_k5_2e-2", 5, 2e-2, gain=False)

    # errors special to `qr`: the order of the checks, and rank deficiency
    ok_x = np.linspace(0.0, 3.0, 12)
    ok_t = clamped_knots(0.0, 3.0, [1.0, 2.0], 3)
    add(cid="err_one_step_back", x=ok_x[[0, 1, 2, 4, 3, 5, 6, 7, 8, 9, 10, 11]], y=f(ok_x), t=ok_t,
        error_kind="XDecreasing")
    add(cid="err_w_length_before_order", x=ok_x[::-1], y=f(ok_x), t=ok_t, w=np.ones(11), error_kind="SampleLength")
    # no point in the first knot interval: the first columns of the matrix are zero
    add(cid="err_first_interval_empty", x=np.linspace(2.0, 3.0, 12), y=np.arange(12.0), t=ok_t,
        error_kind="RankDeficient")
    # every column is nonzero, but there are fewer distinct abscissae than coefficients
    add(cid="err_one_distinct_x", x=[0.5, 0.5, 0.5], y=[1.0, 2.0, 3.0], t=[0.0, 0.0, 1.0, 1.0], k=1,
        error_kind="RankDeficient")
    add(cid="err_five_distinct_x_for_eight", x=np.repeat(np.linspace(0.0, 1.0, 5), 4), y=np.arange(20.0),
        t=clamped_knots(0.0, 1.0, [0.2, 0.4, 0.6, 0.8], 3), k=3, error_kind="RankDeficient")
    # enough distinct abscissae in total, but two basis functions share a single one
    add(cid="err_two_columns_one_point", x=[0.1, 0.2, 0.3, 0.4, 2.5], y=[1.0, 2.0, 0.0, 1.0, 3.0],
        t=[0.0, 0.0, 1.0, 2.0, 3.0, 3.0], k=1, error_kind="RankDeficient")
    w_hole = np.where((ok_x > 0.9) & (ok_x < 2.1), 0.0, 1.0)
    # the support of one basis function, [1.1, 1.9], lies where all weights are zero
    add(cid="err_zero_weights_leave_too_few", x=ok_x, y=f(ok_x), t=clamped_knots(0.0, 3.0, [1.1, 1.3, 1.5, 1.7, 1.9], 3),
        w=w_hole, error_kind="RankDeficient")

    rows = []
    for case in cases:
        try:
            rows.append(make_lsq_qr_row(**case))
        except Exception as exc:
            raise SystemExit(f"{case['cid']}: {type(exc).__name__}: {exc}")
    return rows


# ------------------------------------------------------------ make_smoothing_spline


SMOOTH_HEADER = [
    "id", "status", "x", "batch_shape", "y", "w", "lam_in", "out_t", "out_c", "lam_out", "query", "eval",
    "cond1", "c1", "dc_dlam1", "tamp", "gcv_f", "gcv_curv", "gcv_kappa", "scipy_error", "rust_error",
]
SMOOTH_NUMERIC = ["out_t", "out_c", "lam_out", "eval", "cond1", "c1", "dc_dlam1", "tamp", "gcv_f", "gcv_curv", "gcv_kappa"]


class _Captured(Exception):
    pass


def smoothing_system(x, w):
    """SciPy's own `X` and `wE` (the arguments of its GCV helper), captured by calling it with `lam=None`."""
    holder = {}
    original = _bsplines._compute_optimal_gcv_parameter

    def spy(X, wE, y, ww):
        holder["X"], holder["wE"] = np.array(X), np.array(wE)
        raise _Captured

    _bsplines._compute_optimal_gcv_parameter = spy
    try:
        try:
            make_smoothing_spline(x, np.ones(len(x)), w=w, lam=None)
        except _Captured:
            pass
    finally:
        _bsplines._compute_optimal_gcv_parameter = original
    return holder["X"], holder["wE"]


def banded_to_dense(ab, lower, upper):
    n = ab.shape[1]
    out = np.zeros((n, n))
    for j in range(n):
        for i in range(max(0, j - upper), min(n, j + lower + 1)):
            out[i, j] = ab[upper + i - j, j]
    return out


def make_smoothing_row(*, cid, x, y, w=None, lam=None, query=None, error_kind=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    row = {key: "" for key in SMOOTH_HEADER}
    row.update(id=cid, x=cells(x), batch_shape=";".join(str(s) for s in y.shape[1:]), y=cells(y),
               w=cells(w) if w is not None else "", lam_in=repr(float(lam)) if lam is not None else "")
    row["w"] = cells(w) if w is not None else ""
    wa = None if w is None else np.asarray(w, dtype=float)
    captured = {"objectives": []}
    original = _bsplines._compute_optimal_gcv_parameter
    original_min = _bsplines.minimize_scalar

    def spy(X, wE, yy, ww):
        out = original(X, wE, yy, ww)
        captured["lam"] = np.atleast_1d(out)
        return out

    def spy_min(fun, **kwargs):
        # the GCV criterion SciPy minimizes, with its arguments, to measure its flatness at the minimum
        captured["objectives"].append((fun, kwargs["args"]))
        return original_min(fun, **kwargs)

    def call():
        _bsplines._compute_optimal_gcv_parameter = spy
        _bsplines.minimize_scalar = spy_min
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                return make_smoothing_spline(x, y, w=wa, lam=lam)
        finally:
            _bsplines._compute_optimal_gcv_parameter = original
            _bsplines.minimize_scalar = original_min

    if error_kind is not None:
        try:
            call()
        except (ValueError, np.linalg.LinAlgError) as exc:
            row["status"] = "error"
            row["scipy_error"] = clean(f"{type(exc).__name__}: {exc}")
            row["rust_error"] = error_kind
            return row
        raise AssertionError(f"{cid}: SciPy did not raise")
    spl = call()
    n = len(x)
    row["status"] = "ok"
    row["out_t"] = cells(spl.t)
    row["out_c"] = cells(spl.c)
    if query is None:
        wd = x[-1] - x[0]
        query = np.concatenate([x, 0.5 * (x[:-1] + x[1:]), [x[0] - 0.2 * wd, x[-1] + 0.3 * wd]])
    q = np.asarray(query, dtype=float)
    row["query"] = cells(q)
    row["eval"] = cells(np.concatenate([np.ravel(spl(q, nu)) for nu in range(4)]))
    # conditioning of the solve SciPy did, from its own X and wE
    X, wE = smoothing_system(x, wa)
    cols = 1 if y.ndim == 1 else int(np.prod(y.shape[1:]))
    lams = captured["lam"] if lam is None else np.full(cols, float(lam))
    if lam is None:
        row["lam_out"] = cells(lams)
    ymat = y.reshape(n, cols)
    conds, c1s, dc1s = [], [], []
    for i in range(cols):
        M = banded_to_dense(X + lams[i] * wE, 2, 2)
        c = scipy.linalg.solve_banded((2, 2), X + lams[i] * wE, ymat[:, i])
        dc = -np.linalg.solve(M, banded_to_dense(wE, 2, 2) @ c)
        conds.append(np.linalg.cond(M, 1))
        c1s.append(np.abs(c).sum())
        dc1s.append(np.abs(dc).sum())
    row["cond1"], row["c1"], row["dc_dlam1"] = cells(conds), cells(c1s), cells(dc1s)
    if lam is None:
        # The GCV criterion near its minimum: f(lam*), its curvature (half the second difference at a step of 10% of lam*)
        # and the condition number kappa of the two banded systems each evaluation solves (X + lam wE, and the Cholesky
        # system X^T W X + lam X^T E). Evaluations that differ by less than the rounding noise of f cannot be ordered,
        # so the minimizer may stop anywhere with f(lam) - f(lam*) below it.
        Xd, wEd = banded_to_dense(X, 2, 2), banded_to_dense(wE, 2, 2)
        Wd = np.diag(wa if wa is not None else np.ones(n))
        fs, curvs, kappas = [], [], []
        for i in range(cols):
            fun, args = captured["objectives"][i]
            lam_star = float(lams[i])
            h = 0.1 * lam_star
            f0 = fun(lam_star, *args)
            curv = (fun(lam_star + h, *args) + fun(lam_star - h, *args) - 2.0 * f0) / (2.0 * h * h)
            assert curv > 0.0, f"{cid}: the GCV criterion is not convex around its minimum (column {i})"
            lhs = Xd.T @ Wd @ Xd + lam_star * (Xd.T @ Wd @ wEd)
            fs.append(f0)
            curvs.append(curv)
            kappas.append(max(conds[i], np.linalg.cond(lhs, 1)))
        row["gcv_f"], row["gcv_curv"], row["gcv_kappa"] = cells(fs), cells(curvs), cells(kappas)
    t = spl.t
    amp = [abs(t[5] + t[4] - 2 * t[3]) + 1, abs(t[5] - t[3]) + 1, 1.0, abs(t[-4] - t[-6]) + 1, abs(2 * t[-4] - t[-5] - t[-6]) + 1]
    row["tamp"] = repr(float(max(amp)))
    return row


def build_smoothing_rows() -> list[dict]:
    rows: list[dict] = []
    rng = np.random.default_rng(SEED + 3)

    def add(**kw):
        try:
            rows.append(make_smoothing_row(**kw))
        except Exception as exc:
            raise SystemExit(f"{kw['cid']}: {type(exc).__name__}: {exc}")

    def f(x):
        return np.sin(3.0 * x) + 0.5 * x

    def noisy(x, sigma=0.1):
        return f(x) + sigma * rng.standard_normal(np.shape(x))

    xu = np.linspace(0.0, 2.0, 40)
    xn = np.concatenate([[0.0], np.sort(2.0 * rng.random(38)), [2.0]])
    xg = np.array([0.0, 1e-3, 3e-3, 0.01, 0.05, 0.2, 0.5, 0.9, 1.5, 2.0])
    xs5 = np.array([0.0, 0.3, 0.5, 1.1, 1.4])
    xs6 = np.array([0.0, 0.3, 0.5, 1.1, 1.4, 2.5])
    # fixed lam, plain
    for lam in (0.0, 1e-8, 1e-4, 1e-2, 1.0, 1e2, 1e5):
        add(cid=f"lam_{lam:g}_uniform", x=xu, y=noisy(xu), lam=lam)
    for lam in (1e-6, 1e-2, 1.0):
        add(cid=f"lam_{lam:g}_nonuniform", x=xn, y=noisy(xn), lam=lam)
        add(cid=f"lam_{lam:g}_graded", x=xg, y=f(xg), lam=lam)
        add(cid=f"lam_{lam:g}_n5", x=xs5, y=f(xs5) + np.array([0.1, -0.1, 0.05, 0.0, 0.1]), lam=lam)
        add(cid=f"lam_{lam:g}_n6", x=xs6, y=f(xs6) + np.array([0.1, -0.1, 0.05, 0.0, 0.1, -0.2]), lam=lam)
    # weights
    ww = 0.5 + rng.random(len(xn))
    for lam in (1e-4, 1e-1, 10.0):
        add(cid=f"weighted_lam_{lam:g}", x=xn, y=noisy(xn), w=ww, lam=lam)
    add(cid="weights_six_decades_lam_0.01", x=xn, y=noisy(xn), w=10.0 ** rng.uniform(-3.0, 3.0, len(xn)), lam=1e-2)
    # batches
    yb = np.stack([noisy(xn), np.cos(xn) + 0.1 * rng.standard_normal(len(xn)), xn * xn - 1.0], axis=1)
    add(cid="batch_3_lam_0.05", x=xn, y=yb, lam=0.05)
    add(cid="batch_2x2_weighted_lam_0.2", x=xn, y=np.concatenate([yb, -yb[:, :1] + 0.3], axis=1).reshape(len(xn), 2, 2), w=ww, lam=0.2)
    # GCV (lam = None)
    add(cid="gcv_uniform", x=xu, y=noisy(xu, 0.2))
    add(cid="gcv_uniform_small_noise", x=xu, y=noisy(xu, 0.02))
    add(cid="gcv_nonuniform", x=xn, y=noisy(xn, 0.15))
    add(cid="gcv_weighted", x=xn, y=noisy(xn, 0.15), w=ww)
    add(cid="gcv_graded", x=xg, y=f(xg) + 0.05 * rng.standard_normal(len(xg)))
    add(cid="gcv_n6", x=xs6, y=f(xs6) + np.array([0.1, -0.1, 0.05, 0.0, 0.1, -0.2]))
    xm = np.linspace(0.0, 4.0, 120)
    add(cid="gcv_n120", x=xm, y=np.sin(2 * xm) * np.exp(-0.2 * xm) + 0.1 * rng.standard_normal(len(xm)))
    add(cid="gcv_batch_3", x=xn, y=np.stack([noisy(xn, 0.1), noisy(xn, 0.4), np.cos(2 * xn) + 0.2 * rng.standard_normal(len(xn))], axis=1))
    add(cid="gcv_batch_2x2_weighted", x=xn, y=np.stack([noisy(xn, 0.1), noisy(xn, 0.3), noisy(xn, 0.2), np.cos(xn) + 0.1 * rng.standard_normal(len(xn))], axis=1).reshape(len(xn), 2, 2), w=ww)
    # near-singular: two abscissae 1e-7 apart (the penalty matrix is nearly singular), tiny and huge weights
    xnear = np.array([0.0, 0.4, 0.4 + 1e-7, 0.9, 1.3, 2.0, 2.4])
    add(cid="near_duplicate_x_lam_1e-3", x=xnear, y=f(xnear), lam=1e-3)
    add(cid="near_duplicate_x_lam_0", x=xnear, y=f(xnear), lam=0.0)
    add(cid="near_duplicate_x_gcv", x=xnear, y=f(xnear) + 0.05 * rng.standard_normal(len(xnear)))
    xwide = np.array([0.0, 1e-5, 2.0, 2.00001, 4.0, 4.5, 4.50002])
    add(cid="clustered_x_lam_1e-2", x=xwide, y=f(xwide), lam=1e-2)
    # scale: x in the thousands, y of order 1e6
    xsc = 1000.0 + 500.0 * np.linspace(0.0, 1.0, 25)
    add(cid="large_x_scale_lam_1e-9", x=xsc, y=1e6 * (np.sin((xsc - 1000.0) / 100.0) + 0.05 * rng.standard_normal(len(xsc))), lam=1e-9)
    add(cid="large_x_scale_gcv", x=xsc, y=1e6 * (np.sin((xsc - 1000.0) / 100.0) + 0.05 * rng.standard_normal(len(xsc))))
    # `lam` scales as the cube of `x`; with `lam >> h^3 / eps` SciPy's result has no correct digit (docs/upstream-issues.md)
    add(cid="small_x_scale_lam_1e-9", x=1e-3 * xu, y=noisy(xu), lam=1e-9)
    # exactly linear data: the GCV objective is rounding noise; only a fixed lam is compared
    add(cid="linear_data_lam_1", x=xu, y=2.0 * xu - 1.0, lam=1.0)
    # errors, in SciPy's order
    ok_x = xu[:10]
    ok_y = f(ok_x)
    add(cid="err_x_duplicate", x=np.concatenate([ok_x[:4], ok_x[3:4], ok_x[5:]]), y=ok_y, lam=1.0, error_kind="DuplicateX")
    add(cid="err_x_decreasing", x=ok_x[::-1], y=ok_y, lam=1.0, error_kind="XNotIncreasing")
    add(cid="err_x_nan", x=np.where(np.arange(10) == 4, np.nan, ok_x), y=ok_y, lam=1.0, error_kind="NonFiniteInput")
    add(cid="err_y_inf", x=ok_x, y=np.where(np.arange(10) == 4, np.inf, ok_y), lam=1.0, error_kind="NonFiniteInput")
    add(cid="err_y_length", x=ok_x, y=ok_y[:-1], lam=1.0, error_kind="SampleLength")
    add(cid="err_too_few_points_4", x=ok_x[:4], y=ok_y[:4], lam=1.0, error_kind="TooFewSmoothingPoints")
    add(cid="err_too_few_points_1", x=ok_x[:1], y=ok_y[:1], lam=1.0, error_kind="TooFewSmoothingPoints")
    add(cid="err_weight_zero", x=ok_x, y=ok_y, w=np.where(np.arange(10) == 2, 0.0, 1.0), lam=1.0, error_kind="InvalidWeight")
    add(cid="err_weight_negative", x=ok_x, y=ok_y, w=np.where(np.arange(10) == 7, -1.0, 1.0), lam=1.0, error_kind="InvalidWeight")
    # SciPy's GCV search fails on these (rounding errors make its systems singular or indefinite); the crate's does not, and
    # its fits are checked against gen_interpolate_smoothing_exact_reference.py
    u10 = np.linspace(0.0, 1.0, 10)
    add(cid="scipy_fails_gcv_tiny_weights", x=u10, y=np.sin(u10), w=np.full(10, 1e-150), error_kind="none")
    add(cid="scipy_fails_gcv_small_x_scale", x=1e-6 * u10, y=np.sin(u10), error_kind="none")
    add(cid="scipy_fails_gcv_tiny_x_scale", x=1e-9 * u10, y=np.sin(u10), error_kind="none")
    add(cid="err_lambda_negative", x=ok_x, y=ok_y, lam=-1e-3, error_kind="NegativeLambda")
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
# version, platform LAPACK rounding). The strict, problem-derived bounds are the Rust tests'.
#
# * Cells no linear solve enters (`spline.csv`, knots, ...) are compared at 1e-10 of the cell's largest magnitude.
# * Two hosts round the solve for the coefficients differently, which moves them by a multiple of `eps cond_1` of the
#   system. Coefficients, and the columns derived from the same matrix (`cond1`, `ninv1`, `c1`), are
#   compared at `K eps cond1`, not below 1e-10 and not above `SOLVE_RTOL_MAX`: `cond_1` overstates the effect for
#   badly scaled rows (up to 1e28 here), and a larger tolerance would no longer detect anything.
# * A value or derivative of order `nu` at `q` is `sum_j c_j B_j^(nu)(q)`, so its tolerance is the coefficients'
#   times `sum_j |B_j^(nu)(q)|`. On the graded grids that factor is large for the derivatives near the short knot spans.
DRIFT_RTOL = 1e-10
DRIFT_K = 16.0
SOLVE_RTOL_MAX = 1e-4
EPS = 2.220446049250313e-16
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


def vals(cell):
    return [float(v) for v in cell.split(";")] if cell else []


def solve_rtol(cond):
    return max(DRIFT_RTOL, min(DRIFT_K * EPS * cond, SOLVE_RTOL_MAX))


def worst_ratio(left, right, allowed):
    """Largest `|left - right| / allowed`; non-finite entries must agree exactly."""
    if len(left) != len(right):
        return math.inf
    worst = 0.0
    for p, q, bound in zip(left, right, allowed, strict=True):
        if (math.isnan(p) and math.isnan(q)) or p == q:
            continue
        if not (math.isfinite(p) and math.isfinite(q)) or bound == 0.0:
            return math.inf
        worst = max(worst, abs(p - q) / bound)
    return worst


def basis_abs_sums(row, knots):
    """`sum_j |B_j^(nu)(q)|` for `nu = 0..=nu_max` and every query point, in the order of the `eval` cells."""
    k = int(row.get("k") or 3)  # make_smoothing_spline is cubic
    t, q = np.array(vals(row[knots])), np.array(vals(row["query"]))
    nu_max = int(row.get("nu_max") or 3)
    extrapolate = "periodic" if row.get("bc_kind") == "periodic" else True
    basis = BSpline(t, np.eye(len(t) - k - 1), k, extrapolate=extrapolate)
    return np.concatenate([np.abs(basis(q, nu)).sum(axis=1) for nu in range(nu_max + 1)])


def solve_drift(knots):
    """Comparators of `interp.csv` and `lsq.csv`; `knots` is the column with the knots of the result."""
    def for_column(column):
        base = drift(column)

        def compare(old, new):
            if old["status"] != "ok" or old[column] == new[column]:
                return base(old, new)
            rtol = solve_rtol(float(old["cond1"]))
            if column in ("cond1", "ninv1"):
                return base(old, new) * DRIFT_RTOL / rtol
            part = column.rsplit("_", 1)[0]
            if part not in ("out_c", "eval"):
                return base(old, new)
            left, right = vals(old[column]), vals(new[column])
            # the real and the imaginary part are solved with one matrix, each with its own right-hand side
            c = vals(old[f"out_c_{column[-2:]}"])
            atol = rtol * max((abs(v) for v in c), default=0.0)
            if part == "out_c":
                allowed = np.full(len(left), atol)
            else:
                sums = basis_abs_sums(old, knots)
                allowed = atol * np.repeat(sums, len(left) // len(sums))
            return worst_ratio(left, right, allowed) * DRIFT_RTOL
        return compare
    return for_column


# A GCV row (`lam_in` empty) depends on the path of Brent's minimizer, which two hosts can leave at the rounding noise of
# the criterion (see `gcv_f`, `gcv_curv`, `gcv_kappa`). Its `lam_out` is checked within the width the Rust test allows
# (Brent's tolerance plus where the criterion varies by less than K eps kappa f), and its coefficients within the drift of
# the solve plus `tamp ||dc/dlam||_1` times that width; the columns that are functions of `lam` (`cond1`, `c1`,
# `dc_dlam1`, `gcv_*`) are not compared for these rows.
XATOL = 1e-5
SQRT_EPS_SCIPY = 1.483239697419132e-8


def gcv_lambda_widths(row):
    widths = []
    for lam, f, curv, kappa in zip(vals(row["lam_out"]), vals(row["gcv_f"]), vals(row["gcv_curv"]), vals(row["gcv_kappa"])):
        brent = 4.0 * (SQRT_EPS_SCIPY * abs(lam) + XATOL / 3.0)
        widths.append(brent + math.sqrt(DRIFT_K * EPS * kappa * f / curv))
    return widths


def smoothing_drift(column: str):
    base = drift(column)
    derived = {"cond1", "c1", "dc_dlam1", "gcv_f", "gcv_curv", "gcv_kappa"}

    def compare(old, new):
        if old["status"] != "ok":
            return base(old, new)
        gcv = not old["lam_in"]
        if (gcv and column in derived) or column == "dc_dlam1":
            # with a given `lam` the tests do not use `dc/dlam`
            return None
        if old[column] == new[column]:
            return 0.0
        left, right = vals(old[column]), vals(new[column])
        if len(left) != len(right):
            return math.inf
        if gcv and column == "lam_out":
            return worst_ratio(left, right, gcv_lambda_widths(old)) * DRIFT_RTOL
        rtols = np.array([solve_rtol(cond) for cond in vals(old["cond1"])])
        if column in ("cond1", "c1"):
            return worst_ratio(left, right, rtols * np.abs(left)) * DRIFT_RTOL
        if column not in ("out_c", "eval"):
            return base(old, new)
        # per batch entry: the natural-spline coefficients move by `rtol c1`, the B-spline coefficients are a linear map of
        # them with 1-norm `tamp`
        moved = rtols * np.array(vals(old["c1"]))
        if gcv:
            moved = moved + np.array(vals(old["dc_dlam1"])) * np.array(gcv_lambda_widths(old))
        out_c = np.array(vals(old["out_c"]))
        atol = DRIFT_RTOL * np.abs(out_c).max() + float(old["tamp"]) * moved
        sums = np.ones(len(out_c) // len(atol)) if column == "out_c" else basis_abs_sums(old, "out_t")
        return worst_ratio(left, right, np.outer(sums, atol).ravel()) * DRIFT_RTOL
    return compare


# NumPy picks its `sin` and `pow` kernels by CPU (AVX-512 or not), and they differ in the last bit. The data sampled from
# them may move by a few ulps: the values `y` relative to the cell's largest one (they are sums), each weight by itself.
# All other inputs are exact.
SAMPLED = ("y", "y_re", "y_im", "w")
INPUT_ULPS = 4.0


def sampled_input(column):
    def compare(old, new):
        if old[column] == new[column]:
            return 0.0
        left, right = vals(old[column]), vals(new[column])
        size = np.abs(left)
        if column != "w" and len(left):
            size = np.full(len(left), max((v for v in size if math.isfinite(v)), default=0.0))
        return worst_ratio(left, right, INPUT_ULPS * EPS * size) * DRIFT_RTOL
    return compare


def same_error(old, new):
    """SciPy's message must be the committed one, except where rounding picks it.

    On a singular system LAPACK reports the pivot at which rounding made it fail, so a `LinAlgError` is compared by type;
    a row on which only SciPy fails (`rust_error` is `none`) admits any of SciPy's errors.
    """
    left, right = old["scipy_error"], new["scipy_error"]
    if left == right:
        return 0.0
    if left.startswith("LinAlgError: ") and right.startswith("LinAlgError: "):
        return 0.0
    return 0.0 if left and right and old["rust_error"] == "none" else math.inf


def check_file(path, header, numeric, generated, drift_for=drift):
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
    comparators.update({column: drift_for(column) for column in numeric if column in header})
    comparators["scipy_error"] = same_error
    comparators.update({column: sampled_input(column) for column in SAMPLED if column in header})
    failures = reference_data.check(
        old_rows, new_rows, comparators, DRIFT_RTOL, {},
        labels={column: f"{column} (drift)" for column in comparators},
    )
    if failures:
        raise SystemExit(f"{path}: {failures} generated values differ from the committed fixtures")
    return len(new_rows)


def qr_drift(column: str):
    """Comparators of `lsq_qr.csv`: results move within the perturbation bound of the QR solve (see the Rust test)."""
    base = drift(column)

    def compare(old, new):
        if old["status"] != "ok" or old[column] == new[column]:
            return base(old, new)
        cond, smin = float(old["cond2"]), float(old["smin"])
        left, right = vals(old[column]), vals(new[column])
        if len(left) != len(right):
            return math.inf
        bnorm, rnorm = np.array(vals(old["bnorm"])), np.array(vals(old["rnorm"]))
        if column in ("cond2", "smin", "bnorm"):
            return worst_ratio(left, right, solve_rtol(cond) * np.abs(left)) * DRIFT_RTOL
        if column == "rnorm":
            return worst_ratio(left, right, DRIFT_RTOL * bnorm) * DRIFT_RTOL
        batch = len(bnorm)
        c = np.abs(np.array(vals(old["exact_c_re"])))
        if old["exact_c_im"]:
            c = np.hypot(c, np.array(vals(old["exact_c_im"])))
        cnorm = np.linalg.norm(c.reshape(-1, batch), axis=0)
        atol = DRIFT_K * EPS * (cond * cnorm + (bnorm + cond * rnorm) / smin)
        if column.startswith("eval"):
            sums = basis_abs_sums(old, "t")
            allowed = np.outer(sums, atol).ravel()
        else:
            allowed = np.tile(atol, len(left) // batch)
        return worst_ratio(left, right, allowed) * DRIFT_RTOL
    return compare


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
    if scipy.__version__ != SCIPY_VERSION or np.__version__ != NUMPY_VERSION or mp.__version__ != MPMATH_VERSION:
        raise SystemExit(
            f"requires SciPy {SCIPY_VERSION} and NumPy {NUMPY_VERSION}; got {scipy.__version__} and {np.__version__}"
        )
    spline_rows = unique_ids(build_spline_rows())
    interp_rows = build_interp_rows()
    lsq_rows = build_lsq_rows()
    lsq_qr_rows = build_lsq_qr_rows()
    smoothing_rows = build_smoothing_rows()
    spline_text = render(
        spline_rows, SPLINE_HEADER, "SciPy BSpline reference fixtures",
        "scipy/interpolate/_bsplines.py (BSpline), src/__fitpack.cc, _fitpack_impl.py (splder, splantider)")
    interp_text = render(
        interp_rows, INTERP_HEADER, "SciPy make_interp_spline reference fixtures",
        "scipy/interpolate/_bsplines.py (make_interp_spline, _not_a_knot, _augknt, _periodic_knots, _make_periodic_spline)")
    lsq_text = render(
        lsq_rows, LSQ_HEADER, "SciPy make_lsq_spline (norm-eq) reference fixtures",
        "scipy/interpolate/_bsplines.py (make_lsq_spline), src/__fitpack.cc (norm_eq_lsq)")
    lsq_qr_text = render(
        lsq_qr_rows, LSQ_QR_HEADER, "SciPy and mpmath make_lsq_spline (qr) reference fixtures",
        "scipy/interpolate/_bsplines.py (make_lsq_spline, _lsq_solve_qr), src/__fitpack.cc (data_matrix, qr_reduce, fpback)")
    smoothing_text = render(
        smoothing_rows, SMOOTH_HEADER, "SciPy make_smoothing_spline reference fixtures",
        "scipy/interpolate/_bsplines.py (make_smoothing_spline, _compute_optimal_gcv_parameter, _coeff_of_divided_diff)")
    if args.check:
        a = check_file(SPLINE, SPLINE_HEADER, SPLINE_NUMERIC, spline_text)
        b = check_file(INTERP, INTERP_HEADER, INTERP_NUMERIC, interp_text, drift_for=solve_drift("out_t"))
        c = check_file(LSQ, LSQ_HEADER, LSQ_NUMERIC, lsq_text, drift_for=solve_drift("t"))
        e = check_file(LSQ_QR, LSQ_QR_HEADER, LSQ_QR_NUMERIC, lsq_qr_text, drift_for=qr_drift)
        d = check_file(SMOOTHING, SMOOTH_HEADER, SMOOTH_NUMERIC, smoothing_text, drift_for=smoothing_drift)
        print(f"SciPy {scipy.__version__}, NumPy {np.__version__}, Python {platform.python_version()}")
        print(f"OK: {a} BSpline rows, {b} make_interp_spline rows, {c} norm-eq and {e} qr make_lsq_spline "
              f"rows and {d} make_smoothing_spline rows; inputs and errors agree, SciPy outputs within the drift tolerances")
        return 0
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SPLINE.write_text(spline_text)
    INTERP.write_text(interp_text)
    LSQ.write_text(lsq_text)
    LSQ_QR.write_text(lsq_qr_text)
    SMOOTHING.write_text(smoothing_text)
    print(f"wrote {len(spline_rows)} rows to {SPLINE.relative_to(ROOT)}, {len(interp_rows)} to {INTERP.relative_to(ROOT)}, "
          f"{len(lsq_rows)} to {LSQ.relative_to(ROOT)}, {len(lsq_qr_rows)} to {LSQ_QR.relative_to(ROOT)} and {len(smoothing_rows)} to {SMOOTHING.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
