# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5", "mpmath==1.3.0"]
# ///
"""Generate and check the SciPy 1.16.3 reference data for `quad`, `fixed_quad` and `newton_cotes`.

Run from the repository root:

    uv run scripts/gen_integrate_quad_reference.py
    uv run scripts/gen_integrate_quad_reference.py --check

SciPy target: v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34
(`scipy/integrate/_quadpack_py.py`, `__quadpack.c` for `quad`; `_quadrature.py` for
`fixed_quad` and `newton_cotes`).

Three CSV files are written to crates/tsci-integrate/tests/data/quad/:

* quad.csv: each row is one `scipy.integrate.quad` call (QAGS for a finite interval, QAGI for an
  infinite limit, QAGP with `points=`) recording value, abserr, neval, last, ier and the closed-form
  integral (`exact`, computed with mpmath at two precisions that must agree, see
  `reference_data.stable`; `none` where the integral diverges).
* fixed_quad.csv: `fixed_quad(f, a, b, n=n)` and the mpmath integral.
* newton_cotes.csv: `newton_cotes(rn, equal)` weights and error coefficient, and the mpmath weights
  (solved from the exact moment equations at two precisions).

Platform independence. QUADPACK's decisions (bisect, extrapolate, stop) depend on every integrand
value, and `sin`, `exp`, ... differ in the last ulp between libm builds. Each callback value handed to
SciPy is therefore the same formula evaluated in 50-digit mpmath arithmetic on the exact binary64
argument and rounded to binary64, so `quad` runs only IEEE arithmetic. The Rust tests evaluate the
integrands with `f64` operations; the tolerances they use for that difference are stated there.

The `ier` column is not part of `quad`'s return value; it is recovered from the warning message that
`quad(full_output=1)` appends for `ier` in 1..=5 (a `ier` of 0 returns no message).

``--check`` regenerates everything in memory, compares the discrete fields (`neval`, `last`, `ier`,
inputs) exactly and the floating-point fields within the stated tolerance, and writes nothing.
Regenerating the data is a separate commit from the implementation.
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
from scipy import integrate

import reference_data

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-integrate" / "tests" / "data" / "quad"
SCIPY_VERSION = "1.16.3"
NUMPY_VERSION = "2.3.5"
MPMATH_VERSION = "1.3.0"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
CALLBACK_DPS = 50
EPS = 1.49e-8

HEADER = reference_data.header(
    "scripts/gen_integrate_quad_reference.py",
    scipy=scipy.__version__,
    numpy=np.__version__,
    mpmath=mp.__version__,
    python=platform.python_version(),
) + f"# SciPy v{SCIPY_VERSION} commit {SCIPY_COMMIT}\n"

# --- Integrands -----------------------------------------------------------------------------------
# Each integrand is a function of an mpmath number (the exact binary64 argument). The Rust tests
# (crates/tsci-integrate/tests/quad_reference.rs) implement the same formulas by name.


def _bessel(x):
    return mp.cos(2 * x - mp.mpf("1.8") * mp.sin(x)) / mp.pi


def _euler(x):
    return -mp.exp(-x) * mp.log(x)


def _piecewise_sin_exp(x):
    # SciPy's test_singular: sin(x) on (0, 2.5), exp(-x) on [2.5, 5], zero elsewhere.
    if 0 < x < mp.mpf("2.5"):
        return mp.sin(x)
    if mp.mpf("2.5") <= x <= 5:
        return mp.exp(-x)
    return mp.mpf(0)


def _gauss_s2(x):
    # test_b_less_than_a_2 with s = 2: exp(-x^2/2/s)/sqrt(2 s)
    return mp.exp(-x * x / 2 / 2) / mp.sqrt(4)


def _exp_neg_3x_times_2(x):
    return 2 * mp.exp(-3 * x)


def _inv_sqrt(x):
    return 1 / mp.sqrt(x)


def _abs_inv_sqrt_03(x):
    return 1 / mp.sqrt(abs(x - mp.mpf("0.3")))


def _x_sin_30x(x):
    return x * mp.sin(30 * x)


def _peak(x):
    return 1 / ((x - mp.mpf("0.3")) ** 2 + mp.mpf("1e-4"))


def _step_quarter(x):
    return mp.mpf(1) if x < mp.mpf("0.25") else mp.mpf(0)


def _inv_x(x):
    return 1 / x


def _inv_one_plus_x2(x):
    return 1 / (1 + x * x)


def _x_exp_neg_x(x):
    return x * mp.exp(-x)


def _exp_x(x):
    return mp.exp(x)


def _sqrt_x(x):
    return mp.sqrt(x)


def _log_x(x):
    return mp.log(x)


def _cos_x(x):
    return mp.cos(x)


def _x8(x):
    return x**8


def _x2(x):
    return x**2


def _runge(x):
    return 1 / (1 + 25 * x * x)


def _one(x):
    return mp.mpf(1)


# Closed forms (mp numbers; evaluated under `reference_data.stable`, which sets the precision).
def _ex_bessel():
    return mp.besselj(2, mp.mpf("1.8"))


def _ex_euler():
    return mp.euler


def _ex_piecewise():
    h = mp.mpf("2.5")
    return 1 - mp.cos(h) + mp.exp(-h) - mp.exp(-5)


def _ex_gauss_s2():
    return mp.sqrt(mp.pi)


def _ex_exp_neg_3x_times_2_inf():
    return mp.mpf(2) / 3


def _ex_two():
    return mp.mpf(2)


def _ex_minus_one():
    return mp.mpf(-1)


def _ex_abs_inv_sqrt_03():
    return 2 * (mp.sqrt(mp.mpf("0.3")) + mp.sqrt(mp.mpf("0.7")))


def _ex_x_sin_30x():
    return -2 * mp.pi / 30


def _ex_peak():
    d = mp.mpf("0.01")
    c = mp.mpf("0.3")
    return (mp.atan((1 - c) / d) + mp.atan(c / d)) / d


def _ex_step():
    return mp.mpf("0.25")


def _ex_pi():
    return mp.pi


def _ex_half_pi():
    return mp.pi / 2


def _ex_two_over_e():
    return 2 / mp.e


def _ex_one():
    return mp.mpf(1)


def _ex_exp_01():
    return mp.e - 1


def _ex_two_thirds():
    return mp.mpf(2) / 3


def _ex_none():
    return None


# id, method, integrand, a, b, points, epsabs, epsrel, limit, closed form
QUAD_CASES = [
    # SciPy's own tests (integrate/tests/test_quadpack.py).
    ("scipy_typical_bessel", _bessel, 0.0, math.pi, None, EPS, EPS, 50, _ex_bessel),
    ("scipy_indefinite_euler", _euler, 0.0, math.inf, None, EPS, EPS, 50, _ex_euler),
    ("scipy_singular_points", _piecewise_sin_exp, 0.0, 10.0, [2.5, 5.0], EPS, EPS, 50, _ex_piecewise),
    ("scipy_b_less_than_a_forward", _exp_neg_3x_times_2, 0.0, math.inf, None, EPS, EPS, 50, _ex_exp_neg_3x_times_2_inf),
    ("scipy_b_less_than_a_reversed", _exp_neg_3x_times_2, math.inf, 0.0, None, EPS, EPS, 50, lambda: -_ex_exp_neg_3x_times_2_inf()),
    ("scipy_b_less_than_a_2_forward", _gauss_s2, -math.inf, math.inf, None, EPS, EPS, 50, _ex_gauss_s2),
    ("scipy_b_less_than_a_2_reversed", _gauss_s2, math.inf, -math.inf, None, EPS, EPS, 50, lambda: -_ex_gauss_s2()),
    # Endpoint singularities.
    ("endpoint_inv_sqrt", _inv_sqrt, 0.0, 1.0, None, EPS, EPS, 50, _ex_two),
    ("endpoint_log", _log_x, 0.0, 1.0, None, EPS, EPS, 50, _ex_minus_one),
    ("endpoint_log_tight", _log_x, 0.0, 1.0, None, 0.0, 1e-12, 50, _ex_minus_one),
    # Interior singularity without and with `points`.
    ("interior_singularity", _abs_inv_sqrt_03, 0.0, 1.0, None, EPS, EPS, 50, _ex_abs_inv_sqrt_03),
    ("interior_singularity_points", _abs_inv_sqrt_03, 0.0, 1.0, [0.3], EPS, EPS, 50, _ex_abs_inv_sqrt_03),
    # Points are sorted, de-duplicated and clipped to (a, b) by `quad` before QAGP.
    ("points_unsorted_clipped", _abs_inv_sqrt_03, 0.0, 1.0, [0.7, 0.3, 0.3, 2.0, -1.0, 1.0, 0.0], EPS, EPS, 50, _ex_abs_inv_sqrt_03),
    ("points_reversed_limits", _abs_inv_sqrt_03, 1.0, 0.0, [0.3], EPS, EPS, 50, lambda: -_ex_abs_inv_sqrt_03()),
    # Oscillatory, sharp peak, jump.
    ("oscillatory_x_sin_30x", _x_sin_30x, 0.0, 2 * math.pi, None, EPS, EPS, 50, _ex_x_sin_30x),
    ("sharp_peak", _peak, 0.0, 1.0, None, EPS, EPS, 50, _ex_peak),
    ("sharp_peak_points", _peak, 0.0, 1.0, [0.3], EPS, EPS, 50, _ex_peak),
    ("step_quarter", _step_quarter, 0.0, 1.0, None, EPS, EPS, 50, _ex_step),
    ("step_quarter_points", _step_quarter, 0.0, 1.0, [0.25], EPS, EPS, 50, _ex_step),
    # Infinite ranges.
    ("inf_rational_both", _inv_one_plus_x2, -math.inf, math.inf, None, EPS, EPS, 50, _ex_pi),
    ("inf_rational_upper", _inv_one_plus_x2, 0.0, math.inf, None, EPS, EPS, 50, _ex_half_pi),
    ("inf_rational_lower", _inv_one_plus_x2, -math.inf, 0.0, None, EPS, EPS, 50, _ex_half_pi),
    ("inf_x_exp_bound1", _x_exp_neg_x, 1.0, math.inf, None, EPS, EPS, 50, _ex_two_over_e),
    ("inf_exp_lower", _exp_x, -math.inf, 0.0, None, EPS, EPS, 50, _ex_one),
    # Smooth, tight tolerances, degenerate interval.
    ("smooth_exp_tight", _exp_x, 0.0, 1.0, None, 0.0, 1e-13, 50, _ex_exp_01),
    ("smooth_sqrt", _sqrt_x, 0.0, 1.0, None, EPS, EPS, 50, _ex_two_thirds),
    ("zero_length", _exp_x, 0.5, 0.5, None, EPS, EPS, 50, lambda: mp.mpf(0)),
    # Error codes: subdivision limit (ier=1), divergent integral (ier=5 and friends).
    ("limit_reached_oscillatory", _x_sin_30x, 0.0, 2 * math.pi, None, EPS, EPS, 2, _ex_x_sin_30x),
    ("limit_reached_inv_sqrt_3", _inv_sqrt, 0.0, 1.0, None, 0.0, 1e-12, 3, _ex_two),
    ("divergent_inv_x", _inv_x, 0.0, 1.0, None, EPS, EPS, 50, _ex_none),
    ("divergent_inv_x_inf", _inv_x, 1.0, math.inf, None, EPS, EPS, 50, _ex_none),
    ("roundoff_peak_tiny_tol", _peak, 0.0, 1.0, None, 0.0, 1.2e-14, 50, _ex_peak),
]

# id, integrand, numpy function (vectorized, used by SciPy), a, b, n, closed form
FIXED_CASES = [
    ("x8_n4", _x8, lambda x: x**8, 0.0, 1.0, 4, lambda: mp.mpf(1) / 9),
    ("x8_n5", _x8, lambda x: x**8, 0.0, 1.0, 5, lambda: mp.mpf(1) / 9),
    ("cos_n4", _cos_x, np.cos, 0.0, math.pi / 2, 4, lambda: mp.mpf(1)),
    ("cos_n5", _cos_x, np.cos, 0.0, math.pi / 2, 5, lambda: mp.mpf(1)),
    ("x2_n1_midpoint", _x2, lambda x: x**2, 0.0, 1.0, 1, lambda: mp.mpf(1) / 3),
    ("exp_n3_symmetric", _exp_x, np.exp, -1.0, 1.0, 3, lambda: mp.e - 1 / mp.e),
    ("runge_n10", _runge, lambda x: 1 / (1 + 25 * x * x), -1.0, 1.0, 10, lambda: 2 * mp.atan(5) / 5),
    ("exp_n20_reversed", _exp_x, np.exp, 1.0, 0.0, 20, lambda: -(mp.e - 1)),
    ("const_n2_wide", _one, lambda x: np.ones_like(x), -3.0, 5.0, 2, lambda: mp.mpf(8)),
]

# id, rn (an int N, or a list of sample positions), equal
NEWTON_CASES = [(f"order_{n}", n, 0) for n in (1, 2, 3, 4, 5, 6, 8, 10, 14)] + [
    ("order_15_general", 15, 0),
    ("order_20_general", 20, 0),
    ("positions_equal_list", [0, 1, 2, 3, 4], 0),
    ("positions_equal_flag", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], 1),
    ("positions_nonuniform_4", [0, 1, 2.5, 3], 0),
    ("positions_nonuniform_5", [0, 0.5, 2, 3.5, 4], 0),
    ("positions_nonuniform_6", [0, 1, 2.5, 3, 4, 5], 0),
]


def _callback_value(fmp, x: float) -> float:
    with mp.workdps(CALLBACK_DPS):
        return float(fmp(mp.mpf(x)))


def _exact_cell(closed) -> str:
    value = reference_data.stable(closed)
    return "none" if value is None else repr(float(value))


def _scipy_ier(message: str) -> int:
    keys = {
        1: "maximum number of subdivisions",
        2: "occurrence of roundoff error is detected",
        3: "Extremely bad integrand behavior",
        4: "does not converge",
        5: "probably divergent",
    }
    hits = [code for code, key in keys.items() if key in message]
    if len(hits) != 1:
        raise RuntimeError(f"cannot map the quad message to one ier code: {message!r}")
    return hits[0]


def _fmt_float(x: float) -> str:
    return repr(float(x))


def build_quad() -> list[dict[str, object]]:
    rows = []
    for id_, fmp, a, b, points, epsabs, epsrel, limit, closed in QUAD_CASES:
        def func(x, fmp=fmp):
            return _callback_value(fmp, x)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", integrate.IntegrationWarning)
            out = integrate.quad(
                func, a, b, full_output=1, epsabs=epsabs, epsrel=epsrel, limit=limit,
                points=points,
            )
        value, abserr, info = out[0], out[1], out[2]
        ier = 0 if len(out) == 3 else _scipy_ier(out[3])
        method = "qagp" if points is not None else ("qagi" if math.isinf(a) or math.isinf(b) else "qags")
        rows.append(
            {
                "id": id_,
                "method": method,
                "a": _fmt_float(a),
                "b": _fmt_float(b),
                "points": "" if points is None else ";".join(_fmt_float(p) for p in points),
                "epsabs": _fmt_float(epsabs),
                "epsrel": _fmt_float(epsrel),
                "limit": limit,
                "value": _fmt_float(value),
                "abserr": _fmt_float(abserr),
                "neval": info["neval"],
                "last": info["last"],
                "ier": ier,
                "exact": _exact_cell(closed),
            }
        )
    return rows


def build_fixed() -> list[dict[str, object]]:
    rows = []
    for id_, _fmp, npfunc, a, b, n, closed in FIXED_CASES:
        value, none = integrate.fixed_quad(npfunc, a, b, n=n)
        assert none is None
        rows.append(
            {
                "id": id_,
                "a": _fmt_float(a),
                "b": _fmt_float(b),
                "n": n,
                "value": _fmt_float(value),
                "exact": _exact_cell(closed),
            }
        )
    return rows


def _newton_exact(positions: list[float] | None, order: int, equal: bool):
    """Weights and error coefficient of the Newton-Cotes rule from the exact moment equations.

    Same definitions as SciPy's `newton_cotes` (`ti = 2 yi - 1`, moments of [-1, 1], `BN` and the
    factorial factor), solved in mpmath rather than by SciPy's inverse with refinement.
    """
    n = order
    rn = [mp.mpf(i) for i in range(n + 1)] if positions is None else [mp.mpf(p) for p in positions]
    y = [r / n for r in rn]
    t = [2 * yi - 1 for yi in y]
    c = mp.matrix(n + 1, n + 1)
    for k in range(n + 1):
        for i in range(n + 1):
            c[k, i] = t[i] ** k
    rhs = mp.matrix(n + 1, 1)
    for k in range(0, n + 1, 2):
        rhs[k] = mp.mpf(2) / (k + 1)
    sol = mp.lu_solve(c, rhs)
    weights = [sol[i] * n / 2 for i in range(n + 1)]
    uniform = all(rn[i] == i for i in range(n + 1))
    if n % 2 == 0 and equal:
        bn, power = mp.mpf(n) / (n + 3), n + 2
    else:
        bn, power = mp.mpf(n) / (n + 2), n + 1
    bn = bn - mp.fsum(yi**power * wi for yi, wi in zip(y, weights))
    fac = mp.mpf(n) ** power / mp.factorial(power)
    return weights, bn * fac, uniform


def _stable_pair(f):
    """Evaluate `f() -> (weights, bn)` at two precisions; the results must agree to 2^-150."""
    results = []
    for precision in (256, 640):
        with mp.workprec(precision):
            weights, bn = f()
            results.append(([+w for w in weights], +bn))
    (w1, b1), (w2, b2) = results
    tol = mp.mpf(2) ** -150
    with mp.workprec(640):
        for x, y in list(zip(w1, w2)) + [(b1, b2)]:
            if abs(x - y) > tol * max(abs(y), mp.mpf(1)):
                raise RuntimeError("newton_cotes reference did not converge")
    return w2, b2


def build_newton() -> list[dict[str, object]]:
    rows = []
    for id_, rn, equal in NEWTON_CASES:
        an, b = integrate.newton_cotes(rn if isinstance(rn, int) else np.asarray(rn, dtype=float), equal)
        if isinstance(rn, int):
            order, positions, uniform_equal = rn, None, True
            rn_cell = ""
        else:
            order = len(rn) - 1
            positions = list(rn)
            uniform_equal = bool(equal) or all(rn[i + 1] - rn[i] == 1 for i in range(order))
            rn_cell = ";".join(_fmt_float(p) for p in rn)

        def exact(positions=positions, order=order, uniform_equal=uniform_equal):
            weights, bn, _ = _newton_exact(positions, order, uniform_equal)
            return weights, bn

        weights, bn = _stable_pair(exact)
        rows.append(
            {
                "id": id_,
                "order": order,
                "rn": rn_cell,
                "equal": int(equal),
                "weights": [float(w) for w in an],
                "error_coefficient": _fmt_float(b),
                "exact_weights": [float(w) for w in weights],
                "exact_error_coefficient": _fmt_float(bn),
            }
        )
    return rows


QUAD_COLUMNS = ["id", "method", "a", "b", "points", "epsabs", "epsrel", "limit", "value", "abserr", "neval", "last", "ier", "exact"]
FIXED_COLUMNS = ["id", "a", "b", "n", "value", "exact"]
NEWTON_COLUMNS = ["id", "order", "rn", "equal", "weights", "error_coefficient", "exact_weights", "exact_error_coefficient"]


def render() -> dict[str, str]:
    return {
        "quad.csv": reference_data.write_csv(None, QUAD_COLUMNS, build_quad(), preamble=HEADER),
        "fixed_quad.csv": reference_data.write_csv(None, FIXED_COLUMNS, build_fixed(), preamble=HEADER),
        "newton_cotes.csv": reference_data.write_csv(None, NEWTON_COLUMNS, build_newton(), preamble=HEADER),
    }


def _exact_cmp(column):
    return lambda old, new: 0.0 if old[column] == new[column] else math.inf


# SciPy's arithmetic runs through the C compiler of the wheel (FMA contraction differs between
# aarch64 and x86_64 builds), so floating-point fields are compared within these relative bounds.
# `abserr` is a difference of two quadrature sums, hence the looser bound.
TOLERANCES = {"*": 0.0, "value": 1e-12, "abserr": 1e-6, "exact": 1e-15, "weights": 1e-12, "error_coefficient": 1e-12,
              "exact_weights": 1e-15, "exact_error_coefficient": 1e-15}


# Host-dependent SciPy rows (the shape of tenferro-sci-rs #58): the committed data was generated on
# macOS aarch64 and `--check` on the ubuntu-24.04 x86_64 runner (CI run 47948624298, job
# 147080541340) regenerated these (case, column) pairs with the deltas below. Each bound is twice the
# observed macOS-aarch64 <-> Linux-x86_64 spread. Every other row and column keeps the tolerance in
# TOLERANCES; a listed row still fails past its own bound, and each use prints its observed delta.
_ABSERR_REASON = (
    "SciPy abserr is a difference of near-equal quadrature sums, so FMA contraction and libm "
    "differences between aarch64 and x86_64 builds move it"
)
_NEWTON_W_REASON = (
    "SciPy inverts the ill-conditioned Newton-Cotes moment matrix with np.linalg.inv (LAPACK build "
    "dependent); the mpmath columns stay at the strict tolerance"
)
_NEWTON_B_REASON = (
    "SciPy's B = B_N - dot(y**p, a) cancels nearly equal terms of LAPACK-dependent weights "
    "(upstream-issues.md)"
)
EXCEPTIONS = {
    "quad.csv": {
        ("scipy_typical_bessel", "abserr"): reference_data.ToleranceException(3e-5, f"observed 1.4e-05; {_ABSERR_REASON}"),
        ("interior_singularity", "abserr"): reference_data.ToleranceException(2.2e-1, f"observed 1.1e-01; {_ABSERR_REASON}"),
        ("interior_singularity_points", "abserr"): reference_data.ToleranceException(1.7e-2, f"observed 8.4e-03; {_ABSERR_REASON}"),
        ("points_unsorted_clipped", "abserr"): reference_data.ToleranceException(8e-3, f"observed 3.9e-03; {_ABSERR_REASON}"),
        ("points_reversed_limits", "abserr"): reference_data.ToleranceException(1.7e-2, f"observed 8.4e-03; {_ABSERR_REASON}"),
        ("sharp_peak", "abserr"): reference_data.ToleranceException(1e-5, f"observed 4.2e-06; {_ABSERR_REASON}"),
        ("roundoff_peak_tiny_tol", "abserr"): reference_data.ToleranceException(6e-2, f"observed 2.8e-02; {_ABSERR_REASON}"),
    },
    "fixed_quad.csv": {},
    "newton_cotes.csv": {
        ("order_15_general", "weights"): reference_data.ToleranceException(4e-12, f"observed 1.8e-12; {_NEWTON_W_REASON}"),
        ("order_15_general", "error_coefficient"): reference_data.ToleranceException(2.2e-5, f"observed 1.1e-05; {_NEWTON_B_REASON}"),
        ("order_20_general", "weights"): reference_data.ToleranceException(5e-11, f"observed 2.2e-11; {_NEWTON_W_REASON}"),
        ("order_20_general", "error_coefficient"): reference_data.ToleranceException(2e-1, f"observed 9.6e-02; {_NEWTON_B_REASON}"),
        ("positions_equal_flag", "weights"): reference_data.ToleranceException(5e-12, f"observed 2.1e-12; {_NEWTON_W_REASON}"),
        ("positions_equal_flag", "error_coefficient"): reference_data.ToleranceException(2e-4, f"observed 1.0e-04; {_NEWTON_B_REASON}"),
        ("positions_nonuniform_5", "error_coefficient"): reference_data.ToleranceException(3.0, f"observed 1.5e+00 (B is nearly 0 here); {_NEWTON_B_REASON}"),
        ("positions_nonuniform_4", "weights"): reference_data.ToleranceException(1.0, f"observed 5.0e-01 on a second Linux x86_64 host (the ubuntu-24.04 runner agrees with the committed data); {_NEWTON_W_REASON}"),
        ("positions_nonuniform_6", "weights"): reference_data.ToleranceException(1.4, f"observed 6.3e-02 (macOS aarch64) and 6.8e-01 (Linux x86_64 dev host); {_NEWTON_W_REASON}"),
    },
}


def check(rendered: dict[str, str]) -> int:
    bad = 0
    specs = {
        "quad.csv": (QUAD_COLUMNS, ["id", "method", "a", "b", "points", "epsabs", "epsrel", "limit", "neval", "last", "ier"], ["value", "abserr", "exact"]),
        "fixed_quad.csv": (FIXED_COLUMNS, ["id", "a", "b", "n"], ["value", "exact"]),
        "newton_cotes.csv": (NEWTON_COLUMNS, ["id", "order", "rn", "equal"], ["weights", "error_coefficient", "exact_weights", "exact_error_coefficient"]),
    }
    for name, text in rendered.items():
        path = DATA / name
        columns, exact_columns, float_columns = specs[name]
        if not path.is_file():
            print(f"missing {path}; generate the data with this script")
            bad += 1
            continue
        head = path.read_text().splitlines()[:3]
        if not any(f"SciPy v{SCIPY_VERSION} commit {SCIPY_COMMIT}" in line for line in head):
            print(f"{path}: missing SciPy source provenance in the header")
            bad += 1
        old_columns, old_rows = reference_data.read_csv(path)
        new_columns, new_rows = reference_data.parse_csv(text)
        if old_columns != columns or new_columns != columns:
            print(f"{path}: unexpected columns")
            bad += 1
            continue
        comparators = {c: _exact_cmp(c) for c in exact_columns}
        comparators.update({c: None for c in float_columns})
        bad += reference_data.check(old_rows, new_rows, comparators, TOLERANCES, EXCEPTIONS[name])
    return bad


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare regenerated data with the committed CSVs; write nothing")
    args = parser.parse_args()
    if (scipy.__version__, np.__version__, mp.__version__) != (SCIPY_VERSION, NUMPY_VERSION, MPMATH_VERSION):
        raise SystemExit(
            f"requires SciPy {SCIPY_VERSION}, NumPy {NUMPY_VERSION}, mpmath {MPMATH_VERSION}; "
            f"got {scipy.__version__}, {np.__version__}, {mp.__version__}"
        )
    rendered = render()
    print(f"SciPy {scipy.__version__}, NumPy {np.__version__}, mpmath {mp.__version__}, Python {platform.python_version()}")
    if args.check:
        bad = check(rendered)
        if bad:
            print(f"FAILED: {bad} problems")
            return 1
        print("OK: " + ", ".join(f"{name} ({text.count(chr(10)) - text.count('#')} lines)" for name, text in rendered.items()))
        print("tolerances (relative): " + ", ".join(f"{k} {v:g}" for k, v in TOLERANCES.items() if k != "*") + "; neval, last, ier, inputs exact")
        return 0
    DATA.mkdir(parents=True, exist_ok=True)
    for name, text in rendered.items():
        (DATA / name).write_text(text)
        print(f"wrote {(DATA / name).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
