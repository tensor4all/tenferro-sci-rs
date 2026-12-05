# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5", "pytest==9.2.0"]
# ///
"""Generate the SciPy reference data for `tsci_optimize::linesearch` (Moré-Thuente / DCSRCH).

Run from the repository root:

    uv run scripts/gen_minimize_linesearch_reference.py            # regenerate the CSVs
    uv run scripts/gen_minimize_linesearch_reference.py --check    # CI: compare, write nothing

``--check`` regenerates everything in memory and compares it with the committed CSVs (or with
``--data DIR``); it writes nothing and exits non-zero with a readable diff on a mismatch. It does
not compare bytes: run ids, outcomes, tasks, counts, None-ness and the number of trials per run
must be identical, every float must agree within 1e-12 relative (or be exactly equal, including
both zero, both inf, both nan), except phi' (trials.csv `dphi`), which is bounded by the
dot-product error bound 4 n eps dphi_scale (Higham, section 3.1) with the committed scale: phi'
of a run that converges at its first trial is cancellation noise of a BLAS dot product. The
contract is in crates/tsci-optimize/tests/data/linesearch/README.md. The closed-form runs use libm ``exp``/``sin``/``cos``/``pow``,
which Linux glibc and macOS libm may round one ulp apart, and that ulp is invisible to the
Rust tests' tolerance but not to a byte compare. The ``#`` header lines (date, versions) are
ignored.

Outputs (committed; regenerating them is a separate commit), all in
crates/tsci-optimize/tests/data/linesearch/:

* cases.csv       -- one row per run: inputs, options, SciPy's final task and step, counts
* trials.csv      -- every trial (alpha, phi, phi') SciPy evaluated, in order
* divergences.csv -- cases where SciPy's own run and the closed-form run differ

Two kinds of run are recorded, both through SciPy 1.16.3:

* run = ``scipy``:  SciPy's own test functions (numpy, 20-d dot products), imported from the
  wheel (``scipy.optimize.tests.test_linesearch.TestLineSearch``). The Rust *replay* test feeds
  these recorded values back into the ask/tell state machine.
* run = ``closed``: the same problems as closed-form scalar functions in plain Python floats
  (libm exp/sin/cos/pow), with the same operation order as the Rust test functions, so that the
  Rust *live* test evaluates exactly the same arithmetic. The line functions become the quadratic
  phi(a) = A*a*a + B*a + C (coefficients recorded as p0, p1, p2). Where this changes SciPy's
  evaluation count, step or outcome the difference is written to divergences.csv.

The hook sits at ``DCSRCH.__call__`` (it sees the resolved inputs and the final task) and wraps
``phi``/``derphi`` only for the duration of that call, so SciPy's test-side evaluations never
reach the log. ``scalar_search_wolfe1`` hard-codes maxiter = 100; the maxiter = 2 case and the
paper tables therefore call ``DCSRCH`` directly (kind = dcsrch), the rest through
``scalar_search_wolfe1`` / ``line_search_wolfe1`` (kind = wolfe1).

Floats are written with ``repr(float(x))`` (shortest round-trip), which Rust ``parse::<f64>``
reads back exactly; ``inf``/``-inf``/``nan`` and ``none`` are spelled out.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
from pathlib import Path

import numpy as np
import reference_data
import scipy
import scipy.optimize._linesearch as ls
from scipy.optimize._dcsrch import DCSRCH
from scipy.optimize.tests.test_linesearch import TestLineSearch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-optimize" / "tests" / "data" / "linesearch"

HEADER = reference_data.header(
    "scripts/gen_minimize_linesearch_reference.py",
    scipy=scipy.__version__,
    numpy=np.__version__,
    python=platform.python_version(),
)

INF = math.inf
NAN = math.nan

# ----------------------------------------------------------------------------------------------
# Closed-form functions. The Rust mirror is tests/common/mod.rs::eval; keep the operation order.
# ----------------------------------------------------------------------------------------------


def sf1(a, p):
    return (-a - a**3 + a**4, -1 - 3 * a**2 + 4 * a**3)


def sf2(a, p):
    e = math.exp(-4 * a)
    return (e + a * a, -4 * e + 2 * a)


def sf3(a, p):
    return (-math.sin(10 * a), -10 * math.cos(10 * a))


def wt(a, p):  # test_wolfe_terminate
    return (-a + 0.05 * (a * a), -1 + 0.05 * 2 * a)


def quad(a, p):  # p = (A, B, C): A a^2 + B a + C
    A, B, C = p
    return (A * a * a + B * a + C, 2 * A * a + B)


def shiftq(a, p):  # (a - c)^2, p = (c,)
    c = p[0]
    return ((a - c) * (a - c), 2 * (a - c))


def lin_neg(a, p):
    return (-a, -1.0)


def lin_pos(a, p):
    return (a, 1.0)


def inf_half(a, p):
    return (((a - 1) * (a - 1), 2 * (a - 1)) if a < 0.5 else (INF, INF))


def nan_half(a, p):
    return (((a - 1) * (a - 1), 2 * (a - 1)) if a < 0.5 else (NAN, NAN))


def nan_dphi(a, p):
    return ((a - 1) * (a - 1), 2 * (a - 1) if a == 0 else NAN)


def nan_late(a, p):  # finite and monotone below 10, NaN from there on
    return ((-a, -1.0) if a < 10 else (NAN, NAN))


def big_half(a, p):  # finite but huge: dcstep's cubic overflows (theta = -inf), step becomes NaN
    return (((a - 1) * (a - 1), 2 * (a - 1)) if a < 0.5 else (1e308, 1.0))


# Moré-Thuente (1994) section 5.
MT1_B = 2.0
MT2_B = 0.004
MT3_B, MT3_L = 0.01, 39


def mt1(a, p):
    return (-a / (a * a + MT1_B), (a * a - MT1_B) / ((a * a + MT1_B) * (a * a + MT1_B)))


def mt2(a, p):
    x = a + MT2_B
    return (x**5 - 2 * x**4, 5 * x**4 - 8 * x**3)


def _mt3_p0(a):  # smoothed |a - 1|, eq. (5.3)
    if a <= 1 - MT3_B:
        return 1 - a
    if a >= 1 + MT3_B:
        return a - 1
    return (a - 1) * (a - 1) / (2 * MT3_B) + MT3_B / 2


def _mt3_d0(a):
    if a <= 1 - MT3_B:
        return -1.0
    if a >= 1 + MT3_B:
        return 1.0
    return (a - 1) / MT3_B


def mt3(a, p):
    arg = MT3_L * math.pi * a / 2
    return (
        _mt3_p0(a) + 2 * (1 - MT3_B) / (MT3_L * math.pi) * math.sin(arg),
        _mt3_d0(a) + (1 - MT3_B) * math.cos(arg),
    )


def _yanai(b1, b2):
    def g(b):
        return math.sqrt(1 + b * b) - b

    def f(a, p):
        r1 = math.sqrt((1 - a) * (1 - a) + b2 * b2)
        r2 = math.sqrt(a * a + b1 * b1)
        return (g(b1) * r1 + g(b2) * r2, g(b1) * (a - 1) / r1 + g(b2) * a / r2)

    return f


mt4 = _yanai(1e-3, 1e-3)
mt5 = _yanai(1e-2, 1e-3)
mt6 = _yanai(1e-3, 1e-2)

FUNCS = {
    "sf1": sf1, "sf2": sf2, "sf3": sf3, "wt": wt, "quad": quad, "shiftq": shiftq,
    "lin_neg": lin_neg, "lin_pos": lin_pos, "inf_half": inf_half, "nan_half": nan_half,
    "nan_dphi": nan_dphi, "big_half": big_half, "nan_late": nan_late,
    "mt1": mt1, "mt2": mt2, "mt3": mt3, "mt4": mt4, "mt5": mt5, "mt6": mt6,
}  # fmt: skip


# ----------------------------------------------------------------------------------------------
# Rounding scale of phi' (column dphi_scale of trials.csv, with its term count dphi_n).
#
# phi' is a sum of terms; a different libm/BLAS may round each term and each addition differently,
# so a regenerated phi' may differ from the committed one by about gamma_n * sum|terms|,
# gamma_n = n eps / (1 - n eps) (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
# section 3.1). The scale is that sum of absolute values (the terms the code adds, evaluated at
# the trial), and n the number of terms plus operations. `--check` allows
# max(1e-12 |phi'|, 4 n eps scale) on phi', using the committed scale.
# Where phi' is a single term (sf3, shiftq, lines, the non-finite helpers) the scale is |phi'|.
# ----------------------------------------------------------------------------------------------


def _s_sf1(a, p):
    return (1.0 + abs(3 * a**2) + abs(4 * a**3), 3)


def _s_sf2(a, p):
    return (abs(4 * math.exp(-4 * a)) + abs(2 * a), 2)


def _s_sf3(a, p):
    return (abs(10 * math.cos(10 * a)), 1)


def _s_wt(a, p):
    return (1.0 + abs(0.05 * 2 * a), 2)


def _s_quad(a, p):  # closed quadratic with given coefficients: |2 A a| + |B|
    return (abs(2 * p[0] * a) + abs(p[1]), 2)


def _s_shiftq(a, p):
    return (abs(2 * (a - p[0])), 1)


def _s_one(a, p):
    return (1.0, 1)


def _s_abs_dphi(fn):  # non-finite helpers and the 1e308 one: |phi'| itself
    return lambda a, p: (abs(FUNCS[fn](a, p)[1]), 1)


def _s_mt1(a, p):
    s_ = a * a + MT1_B
    return (s_ / (s_ * s_), 4)


def _s_mt2(a, p):
    x = a + MT2_B
    return (abs(5 * x**4) + abs(8 * x**3), 3)


def _s_mt3(a, p):
    return (abs(_mt3_d0(a)) + abs((1 - MT3_B) * math.cos(MT3_L * math.pi * a / 2)), 2)


def _s_yanai(b1, b2):
    def g(b):
        return math.sqrt(1 + b * b) - b

    def f(a, p):
        r1 = math.sqrt((1 - a) * (1 - a) + b2 * b2)
        r2 = math.sqrt(a * a + b1 * b1)
        return (abs(g(b1) * (a - 1) / r1) + abs(g(b2) * a / r2), 4)

    return f


DSCALE = {
    "sf1": _s_sf1, "sf2": _s_sf2, "sf3": _s_sf3, "wt": _s_wt, "quad": _s_quad, "shiftq": _s_shiftq,
    "lin_neg": _s_one, "lin_pos": _s_one, "inf_half": _s_abs_dphi("inf_half"),
    "nan_half": _s_abs_dphi("nan_half"), "nan_dphi": _s_abs_dphi("nan_dphi"),
    "big_half": _s_abs_dphi("big_half"), "nan_late": _s_abs_dphi("nan_late"),
    "mt1": _s_mt1, "mt2": _s_mt2, "mt3": _s_mt3,
    "mt4": _s_yanai(1e-3, 1e-3), "mt5": _s_yanai(1e-2, 1e-3), "mt6": _s_yanai(1e-3, 1e-2),
}  # fmt: skip

N_LINE = 20  # dimension of the SciPy line functions (TestLineSearch.N)


def line_scale_scipy(fn, x, p, A):
    """SciPy's line run: phi'(a) = dot(grad f(x + a p), p) with grad f = 2 y (line1) or
    (A + A^T) y (line2). Scale: |p|^T |M| (|x| + |a| |p|), M = 2 I or A + A^T; n = 2 N + 2
    (the matrix-vector product, the dot, and the formation of y)."""
    M = 2.0 * np.eye(len(x)) if fn == "line1" else A + A.T
    return lambda a: (float(np.abs(p) @ (np.abs(M) @ (np.abs(x) + abs(a) * np.abs(p)))), 2 * N_LINE + 2)


def line_scale_closed(fn, x, p, A):
    """The closed quadratic of that line, A_q a^2 + B_q a + C_q with A_q, B_q formed by dot
    products: phi' = 2 A_q a + B_q. Scale: 2 |a| S_A + S_B, where S_A = |p|^T |Q| |p| and
    S_B = |x|^T |Q| |p| + |p|^T |Q| |x| are the absolute sums of the dot-product terms
    (Q = I for line1, A for line2); n = 2 N + 2."""
    Q = np.eye(len(x)) if fn == "line1" else A
    S_A = float(np.abs(p) @ np.abs(Q) @ np.abs(p))
    S_B = float(np.abs(x) @ np.abs(Q) @ np.abs(p) + np.abs(p) @ np.abs(Q) @ np.abs(x))
    return lambda a: (2 * abs(a) * S_A + S_B, 2 * N_LINE + 2)


def closed(fn, params=()):
    f = FUNCS[fn]
    return (lambda a: f(float(a), params)[0]), (lambda a: f(float(a), params)[1])


# ----------------------------------------------------------------------------------------------
# Hook and recording
# ----------------------------------------------------------------------------------------------

REASONS = {
    "CONVERGENCE": "converged",
    "WARNING: ROUNDING ERRORS PREVENT PROGRESS": "rounding",
    "WARNING: XTOL TEST SATISFIED": "xtol",
    "WARNING: STP = STPMAX": "stpmax",
    "WARNING: STP = STPMIN": "stpmin",
    "WARN": "nonfinite_step",
    "WARNING: dcsrch did not converge within max iterations": "maxiter",
    "ERROR: STP .LT. STPMIN": "err_below_stpmin",
    "ERROR: STP .GT. STPMAX": "err_above_stpmax",
    "ERROR: INITIAL G .GE. ZERO": "err_not_descent",
}


def fmt(x) -> str:
    if x is None:
        return "none"
    return reference_data.float_cell(x)


_orig_call = DCSRCH.__call__
LAST: dict = {}


def _hooked(self, alpha1, phi0=None, derphi0=None, maxiter=100):
    p, d = self.phi, self.derphi
    log: list[tuple[str, float, float]] = []

    def pw(a):
        v = p(a)
        log.append(("p", float(a), float(v)))
        return v

    def dw(a):
        v = d(a)
        log.append(("d", float(a), float(v)))
        return v

    self.phi, self.derphi = pw, dw
    try:
        stp, phi1, phi0r, task = _orig_call(self, alpha1, phi0=phi0, derphi0=derphi0, maxiter=maxiter)
    finally:
        self.phi, self.derphi = p, d
    ps = [e for e in log if e[0] == "p"]
    ds = [e for e in log if e[0] == "d"]
    phi0_given = phi0 is not None
    dphi0_given = derphi0 is not None
    if not phi0_given:
        assert ps[0][1] == 0.0
        ps = ps[1:]
    if not dphi0_given:
        assert ds[0][1] == 0.0
        dphi0_val = ds[0][2]
        ds = ds[1:]
    else:
        dphi0_val = float(derphi0)
    assert len(ps) == len(ds) and all(a[1] == b[1] for a, b in zip(ps, ds))
    LAST.clear()
    LAST.update(
        alpha1=float(alpha1), phi0=float(phi0r), dphi0=dphi0_val,
        phi0_given=phi0_given, dphi0_given=dphi0_given, maxiter=maxiter,
        ftol=self.ftol, gtol=self.gtol, xtol=self.xtol, stpmin=self.stpmin, stpmax=self.stpmax,
        stp=None if stp is None else float(stp), phi1=float(phi1), task=task.decode(),
        trials=[(a[1], a[2], b[2]) for a, b in zip(ps, ds)],
        n_zero_phi=0 if phi0_given else 1, n_zero_dphi=0 if dphi0_given else 1,
    )  # fmt: skip
    return stp, phi1, phi0r, task


DCSRCH.__call__ = _hooked

CASES: list[dict] = []
TRIALS: list[tuple[str, int, float, float, float, float, int]] = []


def record(cid, run, kind, group, fn, params, old_phi0, note="", scale=None):
    """`scale(alpha) -> (dphi_scale, n)`; default: the closed-form scale of `fn` with `params`."""
    L = LAST
    if scale is None:
        scale = lambda a: DSCALE[fn](a, params)  # noqa: E731
    reason = REASONS[L["task"]]
    row = dict(
        id=cid, run=run, kind=kind, group=group, fn=fn,
        p0=fmt(params[0]) if len(params) > 0 else "none",
        p1=fmt(params[1]) if len(params) > 1 else "none",
        p2=fmt(params[2]) if len(params) > 2 else "none",
        phi0=fmt(L["phi0"]), old_phi0=fmt(old_phi0), dphi0=fmt(L["dphi0"]),
        phi0_given=int(L["phi0_given"]), dphi0_given=int(L["dphi0_given"]),
        alpha1=fmt(L["alpha1"]), ftol=fmt(L["ftol"]), gtol=fmt(L["gtol"]), xtol=fmt(L["xtol"]),
        stpmin=fmt(L["stpmin"]), stpmax=fmt(L["stpmax"]), maxiter=L["maxiter"],
        reason=reason, task=L["task"].replace(",", ";"), stp=fmt(L["stp"]), phi1=fmt(L["phi1"]),
        phi_evals=len(L["trials"]) + L["n_zero_phi"], dphi_evals=len(L["trials"]) + L["n_zero_dphi"],
        n_trials=len(L["trials"]), note=note,
    )  # fmt: skip
    CASES.append(row)
    for k, (a, f, g) in enumerate(L["trials"]):
        sc, n = scale(a)
        TRIALS.append((cid, k, a, f, g, float(sc), int(n)))
    return row


def wolfe1(cid, run, group, fn, params, phi, dphi, phi0, old_phi0, dphi0, *, c1=1e-4, c2=0.9,
           amax=50.0, amin=1e-8, xtol=1e-14, note="", scale=None):  # fmt: skip
    ls.scalar_search_wolfe1(phi, dphi, phi0, old_phi0, dphi0, c1=c1, c2=c2, amax=amax, amin=amin, xtol=xtol)
    return record(cid, run, "wolfe1", group, fn, params, old_phi0, note, scale)


def dcsrch(cid, group, fn, params, ftol, gtol, alpha0, *, xtol=1e-14, stpmin=0.0, stpmax=1e10,
           maxiter=100, phi0=None, dphi0=None, note="", run="closed"):  # fmt: skip
    phi, dphi = closed(fn, params)
    if phi0 is None:
        phi0, dphi0 = FUNCS[fn](0.0, params)
    DCSRCH(phi, dphi, ftol, gtol, xtol, stpmin, stpmax)(alpha0, phi0=phi0, derphi0=dphi0, maxiter=maxiter)
    return record(cid, run, "dcsrch", group, fn, params, None, note)


# ----------------------------------------------------------------------------------------------
# Cases
# ----------------------------------------------------------------------------------------------

divergences: list[tuple[str, str, str, str, str]] = []


def compare(cid, a, b, why):
    """a = scipy run, b = closed run."""
    for key in ("reason", "phi_evals", "dphi_evals", "n_trials"):
        if a[key] != b[key]:
            divergences.append((cid, key, str(a[key]), str(b[key]), why))
    sa, sb = a["stp"], b["stp"]
    if (sa == "none") != (sb == "none"):
        divergences.append((cid, "stp", sa, sb, why))
    elif sa != "none":
        x, y = float(sa), float(sb)
        if abs(x - y) > 1e-12 * max(abs(x), abs(y)):
            divergences.append((cid, "stp", sa, sb, why))


def scipy_test_cases():
    # --- test_scalar_search_wolfe1: 3 functions x 3 old_phi0 (global RNG, as pytest sets it up)
    t = TestLineSearch()
    t.setup_method()
    closed_params = {"_scalar_func_1": "sf1", "_scalar_func_2": "sf2", "_scalar_func_3": "sf3"}
    k = 0
    for name, phi, derphi, old_phi0 in t.scalar_iter():
        fn = closed_params[name]
        cid = f"sw1_{fn}_{k % 3}"
        old = float(old_phi0)
        a = wolfe1(cid + ".scipy", "scipy", "scipy_scalar", fn, (), phi, derphi, phi(0), old, derphi(0))
        cphi, cdphi = closed(fn)
        p0, d0 = FUNCS[fn](0.0, ())
        b = wolfe1(cid + ".closed", "closed", "scipy_scalar", fn, (), cphi, cdphi, p0, old, d0)
        compare(cid, a, b, "numpy exp/sin/pow vs libm")
        k += 1

    # --- test_line_search_wolfe1: 2 functions x 9 seeded (x, p), amax = 100
    t = TestLineSearch()
    t.setup_method()
    A = t.A
    k = 0
    for name, f, fprime, x, p, old_f in t.line_iter():
        fn = name.replace("_line_func_", "line")
        cid = f"lw1_{fn}_{k % 9}"
        f0 = f(x)
        g0 = fprime(x)
        s, fc, gc, fv, ofv, gv = ls.line_search_wolfe1(f, fprime, x, p, g0, f0, old_f, amax=100)
        a = record(cid + ".scipy", "scipy", "wolfe1", "scipy_line", fn, (), float(old_f),
                   scale=line_scale_scipy(fn, x, p, A))  # fmt: skip
        assert fc == a["phi_evals"] == gc  # sanity: our counts are SciPy's own
        # the line function along x + alpha p as the quadratic A a^2 + B a + C
        if fn == "line1":
            qa, qb, qc = float(p @ p), float(2 * (x @ p)), float(x @ x)
        else:
            qa, qb, qc = float(p @ A @ p), float(x @ A @ p + p @ A @ x), float(x @ A @ x + 1)
        params = (qa, qb, qc)
        cphi, cdphi = closed("quad", params)
        b = wolfe1(cid + ".closed", "closed", "scipy_line", "quad", params, cphi, cdphi,
                   qc, float(old_f), qb, amax=100.0, scale=line_scale_closed(fn, x, p, A))  # fmt: skip
        compare(cid, a, b, "BLAS dot products vs quadratic coefficients")
        k += 1

    # --- test_wolfe_terminate: phi = -s + 0.05 s^2, phi0 and dphi0 passed, old_phi0 None
    phi, dphi = closed("wt")
    wolfe1("wt.closed", "closed", "scipy_wolfe_terminate", "wt", (), phi, dphi, 0.0, None, -1.0)


def driver_cases():
    """Edge cases through scalar_search_wolfe1."""
    def go(cid, group, fn, params, phi0, old_phi0, dphi0, note="", **kw):
        phi, dphi = closed(fn, params)
        p0, d0 = FUNCS[fn](0.0, params)
        return wolfe1(cid, "closed", group, fn, params, phi, dphi,
                      p0 if phi0 else None, old_phi0, d0 if dphi0 else None, note=note, **kw)  # fmt: skip

    # initial-step heuristic: alpha1 = min(1, 1.01*2*(phi0-old)/dphi0), negative -> 1
    go("init_step_lt1", "init", "sf2", (), True, 1.1, True, "alpha1 = 0.0505 < 1")
    go("init_step_neg", "init", "sf2", (), True, 0.5, True, "alpha1 < 0 -> 1")
    # None phi0/dphi0: the driver evaluates phi(0), dphi(0) itself; counts include them
    go("none_inputs", "init", "sf1", (), False, None, False, "phi_evals = trials + 1")
    # descent / start errors
    go("not_descent", "edge", "lin_pos", (), True, None, True, "dphi0 > 0: no trial evaluation")
    go("above_stpmax", "edge", "shiftq", (5.0,), True, None, True, "alpha1 = 1 > amax = 1e-3", amax=1e-3)
    # monotone phi: STPMAX
    go("monotone_stpmax", "edge", "lin_neg", (), True, None, True, "trials 1, 5, 21, 50")
    # inf / NaN: SciPy's behaviour is recorded here (inf -> bare WARN after 1 trial, NaN -> maxiter
    # after 100); minimize stops with Reason::NonFiniteValue instead (option (b), decided on #38;
    # tests/nonfinite.rs pins the difference).
    go("inf_half", "nonfinite", "inf_half", (), True, None, True,
       "SciPy behaviour recorded (bare WARN, 1 trial); minimize stops with Reason::NonFiniteValue (option (b); #38)")
    go("nan_half", "nonfinite", "nan_half", (), True, None, True,
       "SciPy behaviour recorded (maxiter, 100 trials); minimize stops with Reason::NonFiniteValue (option (b); #38)")
    go("nan_dphi_only", "nonfinite", "nan_dphi", (), True, None, True,
       "SciPy behaviour recorded (phi' NaN only; bare WARN, 2 trials); minimize stops with Reason::NonFiniteValue (option (b); #38)")
    # finite phi where dcstep itself overflows: NonFiniteStep without any non-finite phi
    go("overflow_finite", "edge", "big_half", (), True, None, True, "phi = 1e308 is finite; theta overflows")


def nan_late_case():
    """First non-finite value after finite trials: -a for a < 10, NaN beyond (trials 1, 5, 21)."""
    phi, dphi = closed("nan_late")
    wolfe1("nan_late", "closed", "nonfinite", "nan_late", (), phi, dphi, 0.0, None, -1.0,
           amax=1e10, note="first NaN at the third trial (alpha = 21)")  # fmt: skip


def dcsrch_cases():
    # maxiter = 2: trial 2 (alpha = 5) satisfies strong Wolfe but is never tested.
    r = dcsrch("maxiter2", "edge", "shiftq", (20.0,), 1e-4, 0.9, 1.0, maxiter=2, stpmax=50.0, stpmin=1e-8,
               note="last evaluated point is never tested")  # fmt: skip
    assert r["reason"] == "maxiter" and r["n_trials"] == 2
    a2, f2, g2 = [t for t in TRIALS if t[0] == "maxiter2"][-1][2:5]
    f0, g0 = FUNCS["shiftq"](0.0, (20.0,))
    assert f2 <= f0 + 1e-4 * a2 * g0 and abs(g2) <= 0.9 * abs(g0), "trial 2 should satisfy strong Wolfe"
    dcsrch("maxiter3", "edge", "shiftq", (20.0,), 1e-4, 0.9, 1.0, maxiter=3, stpmax=50.0, stpmin=1e-8,
           note="same problem with one more iteration converges")  # fmt: skip
    # alpha0 = amax on (a-5)^2: STPMAX after one trial
    dcsrch("amax_eq_alpha0", "edge", "shiftq", (5.0,), 1e-4, 0.9, 1e-3, stpmax=1e-3, stpmin=1e-8,
           note="amax = 1e-3 = alpha0")  # fmt: skip
    # CONVERGENCE overwrites the STPMAX warning (later tests in dcsrch win): at alpha = stpmax = 4
    # both hold (f <= ftest, g <= gtest and |g| <= gtol |g0|)
    r = dcsrch("convergence_beats_stpmax", "edge", "shiftq", (5.0,), 1e-4, 0.9, 4.0, stpmax=4.0, stpmin=1e-8,
               note="alpha = stpmax and strong Wolfe: converged wins")  # fmt: skip
    assert r["reason"] == "converged" and r["n_trials"] == 1
    dcsrch("below_stpmin", "edge", "shiftq", (5.0,), 1e-4, 0.9, 1e-9, stpmin=1e-8, stpmax=50.0,
           note="alpha0 < stpmin")  # fmt: skip

    # --- reasons found by a small deterministic search; first candidate reaching the target wins
    def search(label, target, candidates):
        for i, c in enumerate(candidates):
            fn, params, ftol, gtol, a0, kw = c
            dcsrch(f"search_{label}_probe", "search", fn, params, ftol, gtol, a0, **kw)
            row = CASES[-1]
            n = row["n_trials"]
            del CASES[-1]
            del TRIALS[len(TRIALS) - n:]
            if row["reason"] == target:
                dcsrch(f"search_{label}", "search", fn, params, ftol, gtol, a0, note=f"candidate {i}", **kw)
                print(f"  search {label}: candidate {i} {c}")
                return
        raise SystemExit(f"search for {label} found nothing")

    search("stpmin", "stpmin",
           [("quad", (1e6, -1.0, 0.0), 1e-4, 0.9, 1.0, dict(stpmin=1e-3, stpmax=50.0)),
            ("quad", (1e8, -1.0, 0.0), 1e-4, 0.9, 1.0, dict(stpmin=1e-3, stpmax=50.0))])  # fmt: skip
    search("xtol", "xtol",
           [(fn, (), ft, gt, a0, dict(xtol=0.1))
            for fn in ("mt2", "mt3", "mt1") for a0 in (1e-3, 1.0, 1e3) for ft, gt in ((1e-4, 1e-12), (1e-4, 0.0))])  # fmt: skip
    search("rounding", "rounding",
           [(fn, (), ft, gt, a0, dict(xtol=0.0))
            for fn in ("mt1", "mt2", "mt4", "mt6") for a0 in (1.0, 1e-3, 1e3) for ft, gt in ((1e-4, 0.0), (0.0, 0.0), (1e-4, 1e-14))])  # fmt: skip


MT_FUNCS = ["mt1", "mt2", "mt3", "mt4", "mt5", "mt6"]
A0S = [1e-3, 1e-1, 1e1, 1e3]
# Tables I-VI of the paper: (mu, eta), then per alpha0: (m, alpha_m printed, phi'(alpha_m) printed)
PAPER_TABLES = {
    "mt1": (1e-3, 1e-1, [(6, 1.4, -9.2e-3), (3, 1.4, 4.7e-3), (1, 10.0, 9.4e-3), (4, 37.0, 7.3e-4)]),
    "mt2": (1e-1, 1e-1, [(12, 1.6, 7.1e-9), (8, 1.6, 1.0e-10), (8, 1.6, -5.0e-9), (11, 1.6, -2.3e-8)]),
    "mt3": (1e-1, 1e-1, [(12, 1.0, -5.1e-5), (12, 1.0, -1.9e-4), (10, 1.0, -2.0e-6), (13, 1.0, -1.6e-5)]),
    "mt4": (1e-3, 1e-3, [(4, 0.08, -6.9e-5), (1, 0.10, -4.9e-5), (3, 0.35, -2.9e-6), (4, 0.83, 1.6e-5)]),
    "mt5": (1e-3, 1e-3, [(6, 0.075, 1.9e-4), (3, 0.078, 7.4e-4), (7, 0.073, -2.6e-4), (8, 0.076, 4.5e-4)]),
    "mt6": (1e-3, 1e-3, [(13, 0.93, 5.2e-4), (11, 0.93, 8.4e-5), (8, 0.92, -2.4e-4), (11, 0.92, -3.2e-4)]),
}
# Text-stated variants: (id, fn, mu, eta, expected evaluation counts per alpha0 or None, source)
PAPER_VARIANTS = [
    ("mt1_mu_eta_0.1", "mt1", 0.1, 0.1, None, "p.302: mu = eta = 0.1, alpha_m = 1.6 for alpha0 = 10, 1e3"),
    ("mt1_eta_1e-3", "mt1", 0.1, 1e-3, [8, 4, 6, 10], "p.303: mu = 0.1, eta = 0.001"),
    ("mt6_mu_1e-3_eta_0.1", "mt6", 1e-3, 0.1, [2, 1, 3, 4], "p.306: mu = 0.001, eta = 0.1"),
    ("mt2_mu_0.01_eta_0.1", "mt2", 1e-2, 1e-1, None, "p.305: eta = 0.1, mu < eta: unchanged"),
    ("mt2_mu_0.001_eta_0.1", "mt2", 1e-3, 1e-1, None, "p.305: eta = 0.1, mu < eta: unchanged"),
]


# The parameters L-BFGS-B passes to DCSRCH: scipy/optimize/__lbfgsb.c (SciPy v1.16.3),
# `lnsrlb`, line 2578: ftol = 1e-3, gtol = 0.9, xtol = 0.1; stpmin = 0 at the dcsrch call
# (line 2651); stpmax = stpmx, 1e10 when the iterate is unconstrained (line 2585).
# Recorded through DCSRCH directly, not through scalar_search_wolfe1.
LBFGSB = dict(ftol=1e-3, gtol=0.9, xtol=0.1, stpmin=0.0, stpmax=1e10)


def lbfgsb_cases():
    for fn in MT_FUNCS:
        for a0 in A0S:
            dcsrch(f"lbfgsb_{fn}_{a0:g}", "lbfgsb_params", fn, (), LBFGSB["ftol"], LBFGSB["gtol"], a0,
                   xtol=LBFGSB["xtol"], stpmin=LBFGSB["stpmin"], stpmax=LBFGSB["stpmax"],
                   note="__lbfgsb.c:2578 ftol 1e-3, gtol 0.9, xtol 0.1")  # fmt: skip


def paper_cases():
    for fn, (mu, eta, rows) in PAPER_TABLES.items():
        for a0 in A0S:
            dcsrch(f"paper_{fn}_{a0:g}", "paper_table", fn, (), mu, eta, a0)
    for vid, fn, mu, eta, _, src in PAPER_VARIANTS:
        for a0 in A0S:
            dcsrch(f"variant_{vid}_{a0:g}", "paper_text", fn, (), mu, eta, a0, note=src)


def paper_diff():
    """Compare every Table I-VI row with SciPy and print the differences (evidence, not an assert)."""
    print("== paper Tables I-VI vs SciPy 1.16.3 (DCSRCH, stpmin = 0, stpmax = 1e10, xtol = 1e-14)")
    by_id = {r["id"]: r for r in CASES}
    flagged = 0
    for t, (fn, (mu, eta, rows)) in enumerate(PAPER_TABLES.items(), start=1):
        for a0, (m, alpha_p, dphi_p) in zip(A0S, rows):
            r = by_id[f"paper_{fn}_{a0:g}"]
            alpha = float(r["stp"])
            dphi = FUNCS[fn](alpha, ())[1]
            decimals = len(f"{alpha_p:.10g}".split(".")[1]) if "." in f"{alpha_p:.10g}" else 0
            ok_alpha = abs(alpha - alpha_p) <= 0.5 * 10 ** (-decimals) + 1e-9
            exp10 = math.floor(math.log10(abs(dphi_p)))
            ok_dphi = abs(dphi - dphi_p) <= 0.05 * 10**exp10
            ok = r["reason"] == "converged" and r["n_trials"] == m and ok_alpha and ok_dphi
            if not ok:
                flagged += 1
            print(f"  T{t} {fn} a0={a0:<6g} paper m={m:<2} a={alpha_p:<6} phi'={dphi_p:<9.1e} | "
                  f"scipy {r['reason']} m={r['n_trials']:<2} a={alpha:.6g} phi'={dphi:.3e}"
                  f"{'' if ok else '   <-- DIFFERS'}")  # fmt: skip
    print(f"  {flagged} of 24 rows differ")
    print("== paper text variants")
    for vid, fn, mu, eta, counts, src in PAPER_VARIANTS:
        got = [by_id[f"variant_{vid}_{a0:g}"] for a0 in A0S]
        print(f"  {vid} ({src}): trials {[r['n_trials'] for r in got]} "
              f"steps {[round(float(r['stp']), 4) if r['stp'] != 'none' else None for r in got]} "
              f"reasons {sorted({r['reason'] for r in got})}"
              + (f"; paper {counts}" if counts else ""))  # fmt: skip


# ----------------------------------------------------------------------------------------------


def texts() -> dict[str, str]:
    """The three CSV files as text, in memory."""
    cols = list(CASES[0].keys())
    cases = reference_data.write_csv(
        None,
        cols,
        [{c: str(r[c]).replace(",", ";") for c in cols} for r in CASES],
        preamble=HEADER + "# one row per run; 'none' = absent; reason is the SciPy task mapped to a Rust Reason\n",
    )
    trials = reference_data.write_csv(
        None,
        ["id", "k", "alpha", "phi", "dphi", "dphi_scale", "dphi_n"],
        [
            {"id": cid, "k": k, "alpha": fmt(a), "phi": fmt(p), "dphi": fmt(d), "dphi_scale": fmt(sc), "dphi_n": n}
            for cid, k, a, p, d, sc, n in TRIALS
        ],
        preamble=(HEADER + "# every trial SciPy evaluated: id,k,alpha,phi,dphi,dphi_scale,dphi_n\n"
                  "# dphi_scale = sum of |terms| of phi', dphi_n = number of terms and operations (README.md)\n"),
    )
    div = reference_data.write_csv(
        None,
        ["id", "what", "scipy", "closed", "why"],
        divergences,
        preamble=HEADER + "# scipy run vs closed-form run; the live test compares against the closed run for these\n",
    )
    return {"cases.csv": cases, "trials.csv": trials, "divergences.csv": div}


def write():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, text in texts().items():
        (DATA / name).write_text(text)


# ----------------------------------------------------------------------------------------------
# --check: compare the regenerated data with the committed CSVs, write nothing
# ----------------------------------------------------------------------------------------------

REL_TOL = 1e-12
EPS = 2.0**-52
DOT_FACTOR = 4  # tolerance on phi' = max(REL_TOL |phi'|, DOT_FACTOR * n * EPS * dphi_scale)

# Exact (string equality): identities, outcomes, tasks, counts, flags, and the None-ness of every
# column. These (with the trial count per run) pin the path of every search.
EXACT_COLS = {"id", "run", "kind", "group", "fn", "reason", "task", "note", "k", "what",
              "phi0_given", "dphi0_given", "maxiter", "phi_evals", "dphi_evals", "n_trials",
              "dphi_n"}  # fmt: skip
# Within REL_TOL relative: everything else (steps, phi, inputs, coefficients, scales). Platform
# last bits of libm (exp, sin, cos, pow) and BLAS (np.dot) enter here and feed the next step, so
# bitwise steps would pin them. The path itself is pinned exactly by the counts above.
# trials.csv `dphi` is the exception: bounded by the dot-product error bound with the committed
# dphi_scale (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., section 3.1).


def parse_csv(text: str) -> tuple[list[str], list[dict[str, str]]]:
    return reference_data.parse_csv(text)


def _num(a: str) -> float | None:
    try:
        return float(a)
    except ValueError:
        return None


def floats_agree(a: str, b: str, tol_abs: float = 0.0) -> bool:
    if a == b:
        return True
    x, y = _num(a), _num(b)
    if x is None or y is None:
        return False
    if math.isnan(x) or math.isnan(y):
        return math.isnan(x) and math.isnan(y)
    if math.isinf(x) or math.isinf(y):
        return x == y
    return x == y or abs(x - y) <= max(REL_TOL * max(abs(x), abs(y)), tol_abs)


class Stat:
    """Per-column diagnostics: values compared, bitwise equal, max abs / rel difference."""

    def __init__(self):
        self.n = self.same = 0
        self.max_abs = self.max_rel = self.max_ratio = 0.0

    def add(self, a: str, b: str, bound: float | None = None):
        self.n += 1
        x, y = _num(a), _num(b)
        if a == b or (x is not None and y is not None and x == y):
            self.same += 1
            return
        if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
            return
        d = abs(x - y)
        self.max_abs = max(self.max_abs, d)
        self.max_rel = max(self.max_rel, d / max(abs(x), abs(y)))
        if bound:
            self.max_ratio = max(self.max_ratio, d / bound)


def diff_table(name: str, committed: str, fresh: str, stats: dict) -> list[str]:
    h1, rows1 = parse_csv(committed)
    h2, rows2 = parse_csv(fresh)
    if h1 != h2:
        return [f"{name}: columns differ: committed {h1} vs regenerated {h2}"]
    out: list[str] = []
    key = (lambda r: (r["id"], r["k"])) if "k" in h1 else (lambda r: (r["id"], r.get("what", "")))
    m1 = {key(r): r for r in rows1}
    m2 = {key(r): r for r in rows2}
    if len(m1) != len(rows1) or len(m2) != len(rows2):
        out.append(f"{name}: duplicate keys")
    for k in sorted(m1.keys() - m2.keys()):
        out.append(f"{name}: row {k} is committed but not regenerated")
    for k in sorted(m2.keys() - m1.keys()):
        out.append(f"{name}: row {k} is regenerated but not committed")
    for k in sorted(m1.keys() & m2.keys()):
        r1, r2 = m1[k], m2[k]
        for col in h1:
            a, b = r1[col], r2[col]
            bound = None
            if name == "trials.csv" and col == "dphi":
                # the committed scale and term count, so a corrupted scale cannot widen it
                sc, n = _num(r1["dphi_scale"]), _num(r1["dphi_n"])
                bound = DOT_FACTOR * n * EPS * sc if sc is not None and n is not None and math.isfinite(sc) else 0.0
                same = floats_agree(a, b, bound)
            elif col in EXACT_COLS or name == "divergences.csv":
                same = a == b
            else:
                same = floats_agree(a, b)
            stats.setdefault((name, col), Stat()).add(a, b, bound)
            if not same:
                extra = f" (bound {bound:.3g})" if bound is not None else ""
                out.append(f"{name}: {k} column {col}: committed {a!r} vs regenerated {b!r}{extra}")
    return out


def check(data_dir: Path) -> int:
    problems: list[str] = []
    stats: dict = {}
    for name, fresh in texts().items():
        path = data_dir / name
        if not path.exists():
            problems.append(f"{name}: not found in {data_dir}")
            continue
        problems += diff_table(name, path.read_text(), fresh, stats)
    cases_path = data_dir / "cases.csv"
    if cases_path.exists():
        _, rows = parse_csv(cases_path.read_text())
        problems += coverage_problems({r["reason"] for r in rows}, f"committed runs in {data_dir}")
    print("per-column comparison (values compared / bitwise equal / max abs diff / max rel diff"
          " [/ max diff over bound for dphi]):")
    for (name, col), st in stats.items():
        if col in EXACT_COLS and st.same == st.n:
            continue
        ratio = f" / diff/bound {st.max_ratio:.3g}" if st.max_ratio else ""
        print(f"  {name:<15} {col:<10} {st.n:>5} / {st.same:>5} / {st.max_abs:.3g} / {st.max_rel:.3g}{ratio}")
    exact = sum(1 for (n_, c), st in stats.items() if c in EXACT_COLS and st.same == st.n)
    print(f"  ({exact} exact columns identical everywhere, not listed)")
    if problems:
        print(f"--check FAILED: {len(problems)} difference(s) against {data_dir}")
        for p in problems[:50]:
            print("  " + p)
        if len(problems) > 50:
            print(f"  ... and {len(problems) - 50} more")
        return 1
    print(f"--check OK: {len(CASES)} runs, {len(TRIALS)} trials agree with {data_dir}")
    return 0


def coverage_problems(reasons: set[str], what: str) -> list[str]:
    """Every SciPy task outcome must be reached by at least one run."""
    missing = set(REASONS.values()) - reasons
    return [f"coverage: {what}: outcomes never reached: {sorted(missing)}"] if missing else []


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed CSVs, write nothing")
    ap.add_argument("--data", type=Path, default=DATA, help="directory of the CSVs for --check")
    args = ap.parse_args()
    print(f"scipy {scipy.__version__}, numpy {np.__version__}, python {platform.python_version()}")
    scipy_test_cases()
    driver_cases()
    dcsrch_cases()
    paper_cases()
    lbfgsb_cases()
    nan_late_case()
    problems = coverage_problems({r["reason"] for r in CASES}, "regenerated runs")
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"coverage OK: all {len(set(REASONS.values()))} outcomes reached: "
          f"{sorted({r['reason'] for r in CASES})}")
    if args.check:
        return check(args.data)
    write()

    print(f"{len(CASES)} runs, {len(TRIALS)} trials, {len(divergences)} divergences")
    for d in divergences:
        print("  DIVERGENCE", d)
    paper_diff()

    print("== SciPy outcomes of the edge cases")
    for r in CASES:
        if r["group"] in ("edge", "nonfinite", "init", "scipy_wolfe_terminate", "search"):
            print(f"  {r['id']:<22} {r['reason']:<17} trials={r['n_trials']:<3} stp={r['stp']:<24} "
                  f"phi_evals={r['phi_evals']} dphi_evals={r['dphi_evals']}  [{r['task']}]")  # fmt: skip

    print("hook tasks seen:", sorted({r["task"] for r in CASES}))


if __name__ == "__main__":
    sys.exit(main())
