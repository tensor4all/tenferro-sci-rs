# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy 1.16.3 curve_fit reference rows.

Run with ``uv run scripts/gen_curve_fit_reference.py`` to write the recorded
SciPy 1.16.3 results, or add ``--check`` to regenerate in memory and compare
numerically without writing. The upstream reference is SciPy v1.16.3 at commit
``b9105ccc2237f57acb1060202cd77f6dd264fb34`` (``scipy/optimize/_minpack_py.py``
and ``scipy/optimize/tests/test_minpack.py::TestCurveFit``).
"""

from __future__ import annotations

import argparse
import datetime
import math
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import cholesky, solve_triangular, svd
from scipy.optimize import OptimizeWarning, curve_fit, least_squares

from reference_data import ToleranceException, check, parse_csv, write_csv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "crates/tsci-optimize/tests/data/curve_fit"
RUNS_DATA = DATA_DIR / "runs.csv"
BOUNDED_DATA = DATA_DIR / "bounded_runs.csv"
INPUTS_DATA = DATA_DIR / "inputs.csv"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
SCIPY_REPRO_RTOL = 1e-7
SCIPY_REPRO_ATOL = 1e-12
INPUT_REPRO_RTOL = 1e-12
_PCOV_REASON = (
    "pcov is the inverse of J^T J (or its SVD form) from the LAPACK/MINPACK build; "
    "measured across Linux x86_64 (OpenBLAS, including ubuntu-24.04 runner run 48011181222 attempt 1) "
    "and macOS aarch64 (Accelerate)"
)
# bound = at least twice the worst spread measured across Linux x86_64 and macOS aarch64
RUNS_EXCEPTIONS: dict[tuple[str, str], ToleranceException] = {
    ("regression_2639", "pcov"): ToleranceException(2e-6, f"observed 5.9e-07 (macOS vs Linux); {_PCOV_REASON}"),
    ("regression_2639", "pcov_svd"): ToleranceException(3e-6, f"observed 1.1e-06 (runner), 2.0e-07 (macOS vs Linux); {_PCOV_REASON}"),
    ("pcov_linear_3sigma", "pcov"): ToleranceException(5e-7, f"observed 1.2e-07 (macOS vs Linux); {_PCOV_REASON}"),
    ("pcov_linear_abs_3sigma", "pcov"): ToleranceException(5e-7, f"observed 1.2e-07 (macOS vs Linux); {_PCOV_REASON}"),
    ("physics_exp_decay_fd", "pcov"): ToleranceException(5e-7, f"observed 2.0e-07 (runner); {_PCOV_REASON}"),
    ("physics_exp_decay_fd", "pcov_svd"): ToleranceException(5e-7, f"observed 1.4e-07 (runner); {_PCOV_REASON}"),
    ("nan_omit_exp_2d", "popt"): ToleranceException(
        5e-7,
        "observed 1.5e-07 (ubuntu-24.04 runner, run 49197772901 attempts 1-2); the same committed "
        "rows passed on run 49195704460, so MINPACK popt on this fixture moves at this level with "
        "the runner CPU/OpenBLAS kernel",
    ),
}


def cell(x) -> str:
    if x is None:
        return "none"
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return "nan"
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return repr(x)
    if isinstance(x, (np.ndarray, list, tuple)):
        arr = np.asarray(x)
        flat = arr.ravel(order="F")
        return ";".join(cell(v) for v in flat)
    return str(x)


# --- Models (from SciPy TestCurveFit plus exponential decay and Lorentzian physics fits) ---


def model_power1(x, a):
    return x**a


def jac_power1(x, a):
    return (x**a * np.log(x))[:, None]


def model_power2(x, a, b):
    return b * x**a


def jac_power2(x, a, b):
    xa = x**a
    return np.column_stack((b * xa * np.log(x), xa))


def model_double_gauss(x, x0, x1, a0, a1, sigma, c):
    return (
        a0 * np.exp(-((x - x0) ** 2) / (2.0 * sigma**2))
        + a1 * np.exp(-((x - x1) ** 2) / (2.0 * sigma**2))
        + c
    )


def model_linear(x, a, b):
    return a * x + b


def jac_linear(x, a, b):
    return np.column_stack((x, np.ones_like(x)))


def model_flat(x, a, b):
    return a * x


def jac_flat(x, a, b):
    return np.column_stack((x, np.zeros_like(x)))


def model_quad3(x, a, b, c):
    return a * x**2 + b * x + c


def jac_quad3(x, a, b, c):
    return np.column_stack((x**2, x, np.ones_like(x)))


def model_exp2(x, a, b):
    return a * np.exp(-b * x)


def jac_exp2(x, a, b):
    e = np.exp(-b * x)
    return np.column_stack((e, -a * x * e))


def model_exp_growth(x, a, b):
    return b * np.exp(a * x)


ROTN_3X3 = np.array(
    [
        [1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0), 0.0],
        [1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0],
        [0.0, 0.0, 1.0],
    ]
)


def model_exp2_rotated(x, a, b):
    return ROTN_3X3.dot(a * np.exp(-b * x))


def jac_exp2_rotated(x, a, b):
    e = np.exp(-b * x)
    return ROTN_3X3.dot(np.column_stack((e, -a * x * e)))


def model_exp_decay(x, a, b, c):
    return a * np.exp(-b * x) + c


def jac_exp_decay(x, a, b, c):
    e = np.exp(-b * x)
    return np.column_stack((e, -a * x * e, np.ones_like(x)))


def model_lorentzian(x, amp, x0, gamma, y0):
    dx = x - x0
    g2 = gamma * gamma
    denom = dx * dx + g2
    return amp * g2 / denom + y0


def jac_lorentzian(x, amp, x0, gamma, y0):
    dx = x - x0
    g2 = gamma * gamma
    denom = dx * dx + g2
    denom2 = denom * denom
    d_amp = g2 / denom
    d_x0 = 2.0 * amp * g2 * dx / denom2
    d_gamma = 2.0 * amp * gamma * (dx * dx) / denom2
    d_y0 = np.ones_like(x)
    return np.column_stack((d_amp, d_x0, d_gamma, d_y0))


# --- Deterministic datasets ---


def build_datasets() -> dict[str, dict[str, object]]:
    datasets: dict[str, dict[str, object]] = {}

    # SciPy TestCurveFit.test_curvefit_simplecovariance
    rng_sc = np.random.RandomState(0)
    x_sc = np.linspace(0.0, 4.0, 50)
    y_sc = model_exp2(x_sc, 2.5, 1.3) + 0.2 * rng_sc.normal(size=x_sc.size)
    s_sc = np.full(x_sc.size, 0.2)
    datasets["simple_cov"] = {"x": x_sc, "y": y_sc, "sigma_1d": s_sc, "sigma_2d": None}

    # SciPy TestCurveFit.test_curvefit_covariance (rotated correlated 2-D covariance)
    rng_rc = np.random.RandomState(0)
    x_rc = np.arange(1, 4, dtype=float)
    y_rc = model_exp2(x_rc, 2.5, 1.0) + 0.2 * rng_rc.normal(size=x_rc.size)
    s_rc = np.full(x_rc.size, 0.2)
    cov_rc = np.diag(s_rc**2)
    y_rc_rot = ROTN_3X3.dot(y_rc)
    cov_rc_rot = ROTN_3X3.dot(cov_rc).dot(ROTN_3X3.T)
    datasets["rotated_cov"] = {"x": x_rc, "y": y_rc, "sigma_1d": s_rc, "sigma_2d": None}
    datasets["rotated_cov_rot"] = {"x": x_rc, "y": y_rc_rot, "sigma_1d": None, "sigma_2d": cov_rc_rot}

    # SciPy TestCurveFit.test_curvefit_omitnan (compact N=20 for fast, small fixtures)
    for kind, seed in [("scalar", 578285731148908), ("1d", 578285731148909), ("2d", 578285731148910)]:
        rng_nan = np.random.default_rng(seed)
        n_pts = 20
        x_n = np.linspace(1.0, 6.0, n_pts)
        y_n = model_exp_growth(x_n, 0.2, 0.5)
        s_1d = None
        s_2d = None
        if kind == "scalar":
            y_n = y_n + rng_nan.normal(0.0, 0.05, n_pts)
        elif kind == "1d":
            s_1d = x_n * 0.05
            y_n = y_n + rng_nan.normal(0.0, s_1d, n_pts)
        else:
            a = rng_nan.normal(0.0, 0.2, (n_pts, n_pts))
            s_2d = a @ a.T + 0.05 * np.eye(n_pts)
            # Use Cholesky (unique positive diagonal) rather than default SVD whose
            # singular-vector signs vary across LAPACK backends (Accelerate vs OpenBLAS).
            y_n = y_n + rng_nan.multivariate_normal(np.zeros(n_pts), s_2d, method="cholesky")
        x_n[2] = np.nan
        x_n[11] = np.nan
        y_n[5] = np.nan
        y_n[11] = np.nan
        datasets[f"nan_omit_exp_{kind}"] = {"x": x_n, "y": y_n, "sigma_1d": s_1d, "sigma_2d": s_2d}

    # SciPy TestCurveFit.test_gh4555b / Physics fit 1: exponential decay with offset
    rng_exp = np.random.default_rng(408113519974467917)
    x_exp = np.linspace(0.0, 4.0, 50)
    y_exp = model_exp_decay(x_exp, 2.5, 1.3, 0.5) + 0.2 * rng_exp.normal(size=x_exp.size)
    sigma_exp = 0.1 + 0.05 * x_exp
    datasets["physics_exp_decay"] = {"x": x_exp, "y": y_exp, "sigma_1d": sigma_exp, "sigma_2d": None}

    # Physics fit 2: Lorentzian resonance peak with baseline and heteroscedastic uncertainty
    rng_lor = np.random.default_rng(20261208)
    x_lor = np.linspace(0.0, 4.0, 45)
    sigma_lor = 0.04 + 0.03 * np.abs(x_lor - 1.75)
    y_lor = model_lorentzian(x_lor, 4.2, 1.75, 0.35, 0.15) + rng_lor.normal(0.0, sigma_lor)
    datasets["physics_lorentzian"] = {"x": x_lor, "y": y_lor, "sigma_1d": sigma_lor, "sigma_2d": None}

    return datasets


def ls_svd_pcov(f, jac, x, y, p0, sigma, absolute_sigma, nan_policy, max_nfev):
    """Run SciPy's least_squares(method='lm') and compute pcov via SciPy's SVD cut-off."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    if nan_policy == "omit":
        mask = ~(np.isnan(x) | np.isnan(y))
        x = x[mask]
        y = y[mask]
        if sigma is not None:
            s_arr = np.asarray(sigma, dtype=float)
            if s_arr.ndim == 1:
                sigma = s_arr[mask]
            elif s_arr.ndim == 2:
                sigma = s_arr[np.ix_(mask, mask)]

    if sigma is None:
        transform = None
    else:
        s_arr = np.asarray(sigma, dtype=float)
        if s_arr.ndim == 0 or s_arr.shape == (y.size,):
            transform = ("inv", 1.0 / s_arr)
        else:
            transform = ("chol", cholesky(s_arr, lower=True))

    def fun(p):
        r = f(x, *p) - y
        if transform is None:
            return r
        if transform[0] == "inv":
            return transform[1] * r
        return solve_triangular(transform[1], r, lower=True)

    if jac is None:
        jfun = "2-point"
    else:
        def jfun(p):
            j = np.asarray(jac(x, *p), dtype=float)
            if transform is None:
                return j
            if transform[0] == "inv":
                w = transform[1]
                return w * j if np.ndim(w) == 0 else w[:, None] * j
            return solve_triangular(transform[1], j, lower=True)

    kw = {}
    if max_nfev is not None:
        kw["max_nfev"] = max_nfev
    res = least_squares(fun, p0, jac=jfun, method="lm", **kw)
    if not res.success:
        raise RuntimeError(f"least_squares did not converge: {res.message}")

    m, n = res.jac.shape
    _, sv, vt = svd(res.jac, full_matrices=False)
    threshold = np.finfo(float).eps * max(m, n) * sv[0]
    indeterminate = False
    if sv[0] == 0.0 or np.any(sv <= threshold):
        pcov = np.full((n, n), np.inf)
        indeterminate = True
    else:
        pcov = np.dot(vt.T / (sv**2), vt)
        if not np.all(np.isfinite(pcov)):
            pcov = np.full((n, n), np.inf)
            indeterminate = True
        elif not absolute_sigma:
            if m > n:
                s_sq = (2.0 * res.cost) / (m - n)
                pcov = pcov * s_sq
            else:
                pcov = np.full((n, n), np.inf)
                indeterminate = True
    return res.x, pcov, 2.0 * res.cost, indeterminate


def build_cases(datasets: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    x_basic = np.array([1.0, 2.0, 3.0, 4.0])
    y_basic = np.array([1.0, 3.2, 9.5, 13.7])

    x_reg = np.array(
        [
            574.14200000000005,
            574.154,
            574.16499999999996,
            574.17700000000002,
            574.18799999999999,
            574.19899999999996,
            574.21100000000001,
            574.22199999999998,
            574.23400000000004,
            574.245,
        ]
    )
    y_reg = np.array([859.0, 997.0, 1699.0, 2604.0, 2013.0, 1964.0, 2435.0, 1550.0, 949.0, 841.0])
    p0_reg = [574.1861428571428, 574.2155714285715, 1302.0, 1302.0, 0.0035019999999983615, 859.0]

    x_pcov = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    y_pcov = np.array([1.0, 1.0, 5.0, 7.0, 8.0, 12.0])
    s_pcov = np.array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0])

    x_out = np.linspace(0.0, 1.0, 11)
    y_out = model_exp2(x_out, 2.0, 2.0)
    y_out[5] = 100.0
    s_out = np.ones_like(x_out)
    s_out[5] = 200.0

    x_nan1 = np.array([2.0, 3.0, np.nan, 4.0, 4.0, np.nan])
    y_nan1 = np.array([1.0, 2.0, 5.0, 3.0, np.nan, 7.0])

    sc = datasets["simple_cov"]
    rc = datasets["rotated_cov"]
    rc_rot = datasets["rotated_cov_rot"]
    nan_s = datasets["nan_omit_exp_scalar"]
    nan_1 = datasets["nan_omit_exp_1d"]
    nan_2 = datasets["nan_omit_exp_2d"]
    p_exp = datasets["physics_exp_decay"]
    p_lor = datasets["physics_lorentzian"]

    return [
        # TestCurveFit.test_one_argument
        {"id": "one_argument_fd", "model": "power1", "f": model_power1, "jac": None, "x": x_basic, "y": y_basic, "p0": [1.0], "sigma": None, "sigma_kind": "none", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "one_argument_jac", "model": "power1", "f": model_power1, "jac": jac_power1, "x": x_basic, "y": y_basic, "p0": [1.0], "sigma": None, "sigma_kind": "none", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        # TestCurveFit.test_two_argument
        {"id": "two_argument_fd", "model": "power2", "f": model_power2, "jac": None, "x": x_basic, "y": y_basic, "p0": [1.0, 1.0], "sigma": None, "sigma_kind": "none", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "two_argument_jac", "model": "power2", "f": model_power2, "jac": jac_power2, "x": x_basic, "y": y_basic, "p0": [1.0, 1.0], "sigma": None, "sigma_kind": "none", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        # TestCurveFit.test_regression_2639
        {"id": "regression_2639", "model": "double_gauss", "f": model_double_gauss, "jac": None, "x": x_reg, "y": y_reg, "p0": p0_reg, "sigma": None, "sigma_kind": "none", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": 10000},
        # TestCurveFit.test_pcov (1-D sigma, absolute_sigma True/False, 3*sigma scaling)
        {"id": "pcov_linear_sigma", "model": "linear", "f": model_linear, "jac": None, "x": x_pcov, "y": y_pcov, "p0": [2.0, 0.0], "sigma": s_pcov, "sigma_kind": "1d", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "pcov_linear_3sigma", "model": "linear", "f": model_linear, "jac": None, "x": x_pcov, "y": y_pcov, "p0": [2.0, 0.0], "sigma": 3.0 * s_pcov, "sigma_kind": "1d", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "pcov_linear_abs_sigma", "model": "linear", "f": model_linear, "jac": None, "x": x_pcov, "y": y_pcov, "p0": [2.0, 0.0], "sigma": s_pcov, "sigma_kind": "1d", "absolute_sigma": True, "nan_policy": "raise", "max_nfev": None},
        {"id": "pcov_linear_abs_3sigma", "model": "linear", "f": model_linear, "jac": None, "x": x_pcov, "y": y_pcov, "p0": [2.0, 0.0], "sigma": 3.0 * s_pcov, "sigma_kind": "1d", "absolute_sigma": True, "nan_policy": "raise", "max_nfev": None},
        # TestCurveFit.test_pcov (rank-deficient Jacobian and zero degrees of freedom -> pcov = inf)
        {"id": "pcov_rank_deficient_fd", "model": "flat", "f": model_flat, "jac": None, "x": x_pcov, "y": y_pcov, "p0": [2.0, 0.0], "sigma": s_pcov, "sigma_kind": "1d", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "pcov_rank_deficient_jac", "model": "flat", "f": model_flat, "jac": jac_flat, "x": x_pcov, "y": y_pcov, "p0": [2.0, 0.0], "sigma": s_pcov, "sigma_kind": "1d", "absolute_sigma": True, "nan_policy": "raise", "max_nfev": None},
        {"id": "pcov_zero_dof_rel", "model": "linear", "f": model_linear, "jac": None, "x": x_pcov[:2], "y": y_pcov[:2], "p0": [2.0, 0.0], "sigma": None, "sigma_kind": "none", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "pcov_zero_dof_abs", "model": "linear", "f": model_linear, "jac": jac_linear, "x": x_pcov[:2], "y": y_pcov[:2], "p0": [2.0, 0.0], "sigma": s_pcov[:2], "sigma_kind": "1d", "absolute_sigma": True, "nan_policy": "raise", "max_nfev": None},
        # TestCurveFit.test_curvefit_scalar_sigma
        {"id": "scalar_sigma_rel", "model": "linear", "f": model_linear, "jac": None, "x": x_basic, "y": y_basic, "p0": [1.0, 1.0], "sigma": 2.0, "sigma_kind": "scalar", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "scalar_sigma_abs", "model": "linear", "f": model_linear, "jac": None, "x": x_basic, "y": y_basic, "p0": [1.0, 1.0], "sigma": 2.0, "sigma_kind": "scalar", "absolute_sigma": True, "nan_policy": "raise", "max_nfev": None},
        # TestCurveFit.test_jac (analytic Jacobian with outlier weighting)
        {"id": "jac_outlier_weighted", "model": "exp2", "f": model_exp2, "jac": jac_exp2, "x": x_out, "y": y_out, "p0": [1.0, 1.0], "sigma": s_out, "sigma_kind": "1d", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        # TestCurveFit.test_curvefit_simplecovariance (1-D sigma vs diagonal 2-D covariance)
        {"id": "simple_cov_1d_jac_rel", "model": "exp2", "f": model_exp2, "jac": jac_exp2, "x": sc["x"], "y": sc["y"], "p0": [1.0, 1.0], "sigma": sc["sigma_1d"], "sigma_kind": "1d", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "simple_cov_2d_jac_rel", "model": "exp2", "f": model_exp2, "jac": jac_exp2, "x": sc["x"], "y": sc["y"], "p0": [1.0, 1.0], "sigma": np.diag(sc["sigma_1d"] ** 2), "sigma_kind": "2d", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "simple_cov_1d_fd_abs", "model": "exp2", "f": model_exp2, "jac": None, "x": sc["x"], "y": sc["y"], "p0": [1.0, 1.0], "sigma": sc["sigma_1d"], "sigma_kind": "1d", "absolute_sigma": True, "nan_policy": "raise", "max_nfev": None},
        {"id": "simple_cov_2d_fd_abs", "model": "exp2", "f": model_exp2, "jac": None, "x": sc["x"], "y": sc["y"], "p0": [1.0, 1.0], "sigma": np.diag(sc["sigma_1d"] ** 2), "sigma_kind": "2d", "absolute_sigma": True, "nan_policy": "raise", "max_nfev": None},
        # TestCurveFit.test_curvefit_covariance (correlated non-diagonal 2-D covariance)
        {"id": "rotated_cov_1d_jac_abs", "model": "exp2", "f": model_exp2, "jac": jac_exp2, "x": rc["x"], "y": rc["y"], "p0": [1.0, 1.0], "sigma": rc["sigma_1d"], "sigma_kind": "1d", "absolute_sigma": True, "nan_policy": "raise", "max_nfev": None},
        {"id": "rotated_cov_2d_jac_abs", "model": "exp2_rotated", "f": model_exp2_rotated, "jac": jac_exp2_rotated, "x": rc_rot["x"], "y": rc_rot["y"], "p0": [1.0, 1.0], "sigma": rc_rot["sigma_2d"], "sigma_kind": "2d", "absolute_sigma": True, "nan_policy": "raise", "max_nfev": None},
        {"id": "rotated_cov_2d_fd_rel", "model": "exp2_rotated", "f": model_exp2_rotated, "jac": None, "x": rc_rot["x"], "y": rc_rot["y"], "p0": [1.0, 1.0], "sigma": rc_rot["sigma_2d"], "sigma_kind": "2d", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        # TestCurveFit.test_nan_policy_1d & test_curvefit_omitnan
        {"id": "nan_omit_1d_linear", "model": "linear", "f": model_linear, "jac": None, "x": x_nan1, "y": y_nan1, "p0": [1.0, 1.0], "sigma": None, "sigma_kind": "none", "absolute_sigma": False, "nan_policy": "omit", "max_nfev": None},
        {"id": "nan_omit_exp_scalar", "model": "exp_growth", "f": model_exp_growth, "jac": None, "x": nan_s["x"], "y": nan_s["y"], "p0": [0.1, 1.0], "sigma": 0.05, "sigma_kind": "scalar", "absolute_sigma": False, "nan_policy": "omit", "max_nfev": None},
        {"id": "nan_omit_exp_1d", "model": "exp_growth", "f": model_exp_growth, "jac": None, "x": nan_1["x"], "y": nan_1["y"], "p0": [0.1, 1.0], "sigma": nan_1["sigma_1d"], "sigma_kind": "1d", "absolute_sigma": False, "nan_policy": "omit", "max_nfev": None},
        {"id": "nan_omit_exp_2d", "model": "exp_growth", "f": model_exp_growth, "jac": None, "x": nan_2["x"], "y": nan_2["y"], "p0": [0.1, 1.0], "sigma": nan_2["sigma_2d"], "sigma_kind": "2d", "absolute_sigma": False, "nan_policy": "omit", "max_nfev": None},
        # Physics fit 1 (also SciPy TestCurveFit.test_gh4555b): exponential decay with baseline
        {"id": "physics_exp_decay_fd", "model": "exp_decay", "f": model_exp_decay, "jac": None, "x": p_exp["x"], "y": p_exp["y"], "p0": [1.0, 1.0, 1.0], "sigma": None, "sigma_kind": "none", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "physics_exp_decay_jac", "model": "exp_decay", "f": model_exp_decay, "jac": jac_exp_decay, "x": p_exp["x"], "y": p_exp["y"], "p0": [1.0, 1.0, 1.0], "sigma": None, "sigma_kind": "none", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "physics_exp_decay_weighted_abs", "model": "exp_decay", "f": model_exp_decay, "jac": jac_exp_decay, "x": p_exp["x"], "y": p_exp["y"], "p0": [1.0, 1.0, 1.0], "sigma": p_exp["sigma_1d"], "sigma_kind": "1d", "absolute_sigma": True, "nan_policy": "raise", "max_nfev": None},
        # Physics fit 2: Lorentzian resonance peak with baseline
        {"id": "physics_lorentzian_fd", "model": "lorentzian", "f": model_lorentzian, "jac": None, "x": p_lor["x"], "y": p_lor["y"], "p0": [3.5, 1.6, 0.5, 0.0], "sigma": None, "sigma_kind": "none", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "physics_lorentzian_jac", "model": "lorentzian", "f": model_lorentzian, "jac": jac_lorentzian, "x": p_lor["x"], "y": p_lor["y"], "p0": [3.5, 1.6, 0.5, 0.0], "sigma": None, "sigma_kind": "none", "absolute_sigma": False, "nan_policy": "raise", "max_nfev": None},
        {"id": "physics_lorentzian_weighted_abs", "model": "lorentzian", "f": model_lorentzian, "jac": jac_lorentzian, "x": p_lor["x"], "y": p_lor["y"], "p0": [3.5, 1.6, 0.5, 0.0], "sigma": p_lor["sigma_1d"], "sigma_kind": "1d", "absolute_sigma": True, "nan_policy": "raise", "max_nfev": None},
    ]


def render_inputs(datasets: dict[str, dict[str, object]]) -> str:
    preamble = (
        f"# generated by scripts/gen_curve_fit_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, python {platform.python_version()}\n"
        "# Deterministic noisy datasets shared by SciPy reference generation and Rust curve_fit tests; matrices are column-major\n"
    )
    columns = ["id", "x", "y", "sigma_1d", "sigma_2d"]
    rows = [
        {
            "id": name,
            "x": cell(d["x"]),
            "y": cell(d["y"]),
            "sigma_1d": cell(d["sigma_1d"]),
            "sigma_2d": cell(d["sigma_2d"]),
        }
        for name, d in datasets.items()
    ]
    return write_csv(None, columns, rows, preamble=preamble)


def render_runs(cases: list[dict[str, object]]) -> str:
    preamble = (
        f"# generated by scripts/gen_curve_fit_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, python {platform.python_version()}\n"
        "# scipy.optimize.curve_fit(method='lm') and least_squares(method='lm')+SVD covariance references; matrices are column-major\n"
    )
    columns = [
        "id",
        "model",
        "jac",
        "sigma_kind",
        "absolute_sigma",
        "nan_policy",
        "max_nfev",
        "p0",
        "n_obs",
        "popt",
        "pcov",
        "popt_ls",
        "pcov_svd",
        "chisq",
        "indeterminate",
    ]
    out = []
    for c in cases:
        kw = {
            "p0": c["p0"],
            "sigma": c["sigma"],
            "absolute_sigma": c["absolute_sigma"],
            "method": "lm",
            "jac": c["jac"],
            "full_output": True,
        }
        if c["nan_policy"] == "omit":
            kw["nan_policy"] = "omit"
        if c["max_nfev"] is not None:
            kw["maxfev"] = c["max_nfev"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, pcov, infodict, _mesg, _ier = curve_fit(c["f"], c["x"], c["y"], **kw)

        popt_ls, pcov_svd, chisq_ls, indet_svd = ls_svd_pcov(
            c["f"],
            c["jac"],
            c["x"],
            c["y"],
            c["p0"],
            c["sigma"],
            c["absolute_sigma"],
            c["nan_policy"],
            c["max_nfev"],
        )
        indet_cf = bool(np.all(np.isinf(pcov)))
        if indet_cf != indet_svd:
            raise RuntimeError(
                f"{c['id']}: indeterminate mismatch curve_fit={indet_cf} vs svd={indet_svd}"
            )
        out.append(
            {
                "id": c["id"],
                "model": c["model"],
                "jac": "finite_difference" if c["jac"] is None else "analytic",
                "sigma_kind": c["sigma_kind"],
                "absolute_sigma": cell(bool(c["absolute_sigma"])),
                "nan_policy": c["nan_policy"],
                "max_nfev": "none" if c["max_nfev"] is None else str(c["max_nfev"]),
                "p0": cell(c["p0"]),
                "n_obs": len(infodict["fvec"]),
                "popt": cell(popt),
                "pcov": cell(pcov),
                "popt_ls": cell(popt_ls),
                "pcov_svd": cell(pcov_svd),
                "chisq": cell(chisq_ls),
                "indeterminate": cell(indet_svd),
            }
        )
    return write_csv(None, columns, out, preamble=preamble)


def build_bounded_cases(datasets: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    x_lin = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    y_lin = np.array([1.0, 1.0, 5.0, 7.0, 8.0, 12.0])
    x_wide = np.array([0.0, 1.0])
    y_wide = np.array([1.0, 3.0])
    p_exp = datasets["physics_exp_decay"]
    cases = [
        {
            "id": "bounded_linear_default_trf",
            "model": "linear",
            "f": model_linear,
            "jac": None,
            "x": x_lin,
            "y": y_lin,
            "p0": [1.0, 0.0],
            "sigma": None,
            "sigma_kind": "none",
            "absolute_sigma": False,
            "nan_policy": "raise",
            "max_nfev": None,
            "method": None,
            "bounds": ([0.0, 0.0], [1.5, 10.0]),
        },
        {
            "id": "bounded_linear_dogbox",
            "model": "linear",
            "f": model_linear,
            "jac": jac_linear,
            "x": x_lin,
            "y": y_lin,
            "p0": [1.0, 0.0],
            "sigma": None,
            "sigma_kind": "none",
            "absolute_sigma": False,
            "nan_policy": "raise",
            "max_nfev": None,
            "method": "dogbox",
            "bounds": ([0.0, 0.0], [1.5, 10.0]),
        },
        {
            "id": "bounded_linear_start_on_bound",
            "model": "linear",
            "f": model_linear,
            "jac": None,
            "x": x_lin,
            "y": y_lin,
            "p0": [1.5, 0.0],
            "sigma": None,
            "sigma_kind": "none",
            "absolute_sigma": False,
            "nan_policy": "raise",
            "max_nfev": None,
            "method": "trf",
            "bounds": ([0.0, 0.0], [1.5, 10.0]),
        },
        {
            "id": "bounded_exp_decay_trf",
            "model": "exp_decay",
            "f": model_exp_decay,
            "jac": None,
            "x": p_exp["x"],
            "y": p_exp["y"],
            "p0": [1.0, 1.0, 1.0],
            "sigma": None,
            "sigma_kind": "none",
            "absolute_sigma": False,
            "nan_policy": "raise",
            "max_nfev": None,
            "method": "trf",
            "bounds": ([0.0, 0.0, 0.0], [2.0, 5.0, 5.0]),
        },
        {
            "id": "bounded_exp_decay_dogbox",
            "model": "exp_decay",
            "f": model_exp_decay,
            "jac": jac_exp_decay,
            "x": p_exp["x"],
            "y": p_exp["y"],
            "p0": [1.0, 1.0, 1.0],
            "sigma": None,
            "sigma_kind": "none",
            "absolute_sigma": False,
            "nan_policy": "raise",
            "max_nfev": None,
            "method": "dogbox",
            "bounds": ([0.0, 0.0, 0.0], [2.0, 5.0, 5.0]),
        },
        {
            "id": "all_infinite_bounds_default_lm",
            "model": "exp_decay",
            "f": model_exp_decay,
            "jac": jac_exp_decay,
            "x": p_exp["x"],
            "y": p_exp["y"],
            "p0": [1.0, 1.0, 1.0],
            "sigma": None,
            "sigma_kind": "none",
            "absolute_sigma": False,
            "nan_policy": "raise",
            "max_nfev": None,
            "method": None,
            "bounds": ([-np.inf, -np.inf, -np.inf], [np.inf, np.inf, np.inf]),
        },
        {
            "id": "wide_trf_abs_sigma",
            "model": "quad3",
            "f": model_quad3,
            "jac": jac_quad3,
            "x": x_wide,
            "y": y_wide,
            "p0": [1.0, 1.0, 1.0],
            "sigma": None,
            "sigma_kind": "none",
            "absolute_sigma": True,
            "nan_policy": "raise",
            "max_nfev": None,
            "method": "trf",
            "bounds": ([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]),
        },
        {
            "id": "wide_trf_rel_sigma",
            "model": "quad3",
            "f": model_quad3,
            "jac": None,
            "x": x_wide,
            "y": y_wide,
            "p0": [1.0, 1.0, 1.0],
            "sigma": None,
            "sigma_kind": "none",
            "absolute_sigma": False,
            "nan_policy": "raise",
            "max_nfev": None,
            "method": "trf",
            "bounds": ([-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]),
        },
        {
            "id": "rank_deficient_trf_abs_sigma",
            "model": "flat",
            "f": model_flat,
            "jac": jac_flat,
            "x": x_lin,
            "y": y_lin,
            "p0": [2.0, 0.0],
            "sigma": None,
            "sigma_kind": "none",
            "absolute_sigma": True,
            "nan_policy": "raise",
            "max_nfev": None,
            "method": "trf",
            "bounds": ([0.0, 0.0], [5.0, 5.0]),
        },
        {
            "id": "rank_deficient_trf_rel_sigma",
            "model": "flat",
            "f": model_flat,
            "jac": jac_flat,
            "x": x_lin,
            "y": y_lin,
            "p0": [2.0, 0.0],
            "sigma": None,
            "sigma_kind": "none",
            "absolute_sigma": False,
            "nan_policy": "raise",
            "max_nfev": None,
            "method": "trf",
            "bounds": ([0.0, 0.0], [5.0, 5.0]),
        },
        {
            "id": "bounded_exp_decay_soft_l1_rel_sigma",
            "model": "exp_decay",
            "f": model_exp_decay,
            "jac": jac_exp_decay,
            "x": p_exp["x"],
            "y": p_exp["y"],
            "p0": [1.0, 1.0, 1.0],
            "sigma": p_exp["sigma_1d"],
            "sigma_kind": "1d",
            "absolute_sigma": False,
            "nan_policy": "raise",
            "max_nfev": None,
            "method": "trf",
            "bounds": ([0.0, 0.0, 0.0], [5.0, 5.0, 5.0]),
            "loss": "soft_l1",
            "f_scale": 0.1,
        },
    ]
    for case in cases:
        case.setdefault("loss", "linear")
        case.setdefault("f_scale", 1.0)
    return cases


def render_bounded_runs(cases: list[dict[str, object]]) -> str:
    preamble = (
        f"# generated by scripts/gen_curve_fit_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, python {platform.python_version()}\n"
        "# scipy.optimize.curve_fit with bounds (method default, trf, dogbox); matrices are column-major\n"
    )
    columns = [
        "id",
        "model",
        "jac",
        "method",
        "bounds_lb",
        "bounds_ub",
        "loss",
        "f_scale",
        "sigma",
        "sigma_kind",
        "absolute_sigma",
        "nan_policy",
        "max_nfev",
        "p0",
        "n_obs",
        "popt",
        "pcov",
        "chisq",
        "indeterminate",
    ]
    out = []
    for c in cases:
        kw = {
            "p0": c["p0"],
            "sigma": c["sigma"],
            "absolute_sigma": c["absolute_sigma"],
            "method": c["method"],
            "jac": c["jac"],
            "bounds": c["bounds"],
            "full_output": True,
        }
        if c["method"] in ("trf", "dogbox"):
            kw["loss"] = c["loss"]
            kw["f_scale"] = c["f_scale"]
        if c["nan_policy"] == "omit":
            kw["nan_policy"] = "omit"
        if c["max_nfev"] is not None:
            kw["maxfev"] = c["max_nfev"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, pcov, infodict, _mesg, ier = curve_fit(c["f"], c["x"], c["y"], **kw)
        fvec = infodict["fvec"]
        out.append(
            {
                "id": c["id"],
                "model": c["model"],
                "jac": "finite_difference" if c["jac"] is None else "analytic",
                "method": "default" if c["method"] is None else c["method"],
                "bounds_lb": cell(c["bounds"][0]),
                "bounds_ub": cell(c["bounds"][1]),
                "loss": c["loss"],
                "f_scale": cell(c["f_scale"]),
                "sigma": cell(c["sigma"]),
                "sigma_kind": c["sigma_kind"],
                "absolute_sigma": cell(bool(c["absolute_sigma"])),
                "nan_policy": c["nan_policy"],
                "max_nfev": "none" if c["max_nfev"] is None else str(c["max_nfev"]),
                "p0": cell(c["p0"]),
                "n_obs": len(fvec),
                "popt": cell(popt),
                "pcov": cell(pcov),
                "chisq": cell(float(np.dot(fvec, fvec))),
                "indeterminate": cell(bool(np.all(np.isinf(pcov)))),
            }
        )
    return write_csv(None, columns, out, preamble=preamble)


def float_vector_rel_with_atol(atol: float):
    def compare(old_row: dict[str, str], new_row: dict[str, str], col: str) -> float:
        a, b = old_row[col], new_row[col]
        if a == "none" and b == "none":
            return 0.0
        if a == "none" or b == "none":
            return math.inf
        xs, ys = a.split(";"), b.split(";")
        if len(xs) != len(ys):
            return math.inf
        worst = 0.0
        for left, right in zip(xs, ys):
            x, y = float(left), float(right)
            if (math.isnan(x) and math.isnan(y)) or x == y:
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                return math.inf
            diff = abs(x - y)
            if diff <= atol:
                continue
            scale = max(abs(x), abs(y))
            worst = max(worst, diff / scale if scale > 0.0 else math.inf)
        return worst

    return compare


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare regenerated rows numerically with committed data without writing",
    )
    args = parser.parse_args()

    datasets = build_datasets()
    cases = build_cases(datasets)
    bounded_cases = build_bounded_cases(datasets)
    inputs_actual = render_inputs(datasets)
    runs_actual = render_runs(cases)
    bounded_actual = render_bounded_runs(bounded_cases)

    if not args.check:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        INPUTS_DATA.write_text(inputs_actual)
        RUNS_DATA.write_text(runs_actual)
        BOUNDED_DATA.write_text(bounded_actual)
        print(f"wrote {INPUTS_DATA.relative_to(ROOT)}")
        print(f"wrote {RUNS_DATA.relative_to(ROOT)}")
        print(f"wrote {BOUNDED_DATA.relative_to(ROOT)}")
        return 0

    for path in (INPUTS_DATA, RUNS_DATA, BOUNDED_DATA):
        if not path.exists():
            print(f"missing committed reference data: {path}")
            return 1

    old_in_cols, old_in_rows = parse_csv(INPUTS_DATA.read_text())
    new_in_cols, new_in_rows = parse_csv(inputs_actual)
    if old_in_cols != new_in_cols:
        print(f"inputs columns differ: committed={old_in_cols}, regenerated={new_in_cols}")
        return 1

    cmp_in = float_vector_rel_with_atol(0.0)
    bad = check(
        old_in_rows,
        new_in_rows,
        {col: (lambda o, n, c=col: cmp_in(o, n, c)) for col in ["x", "y", "sigma_1d", "sigma_2d"]},
        INPUT_REPRO_RTOL,
        {},
    )
    if bad:
        return 1

    old_cols, old_rows = parse_csv(RUNS_DATA.read_text())
    new_cols, new_rows = parse_csv(runs_actual)
    if old_cols != new_cols:
        print(f"runs columns differ: committed={old_cols}, regenerated={new_cols}")
        return 1

    exact_cols = ["model", "jac", "sigma_kind", "absolute_sigma", "nan_policy", "max_nfev", "n_obs", "indeterminate"]
    for old, new in zip(old_rows, new_rows):
        for col in exact_cols:
            if old[col] != new[col]:
                print(f"{old['id']}: {col} differs: committed={old[col]} regenerated={new[col]}")
                bad += 1

    cmp_run = float_vector_rel_with_atol(SCIPY_REPRO_ATOL)
    float_cols = ["p0", "popt", "pcov", "popt_ls", "pcov_svd", "chisq"]
    bad += check(
        old_rows,
        new_rows,
        {col: (lambda o, n, c=col: cmp_run(o, n, c)) for col in float_cols},
        SCIPY_REPRO_RTOL,
        RUNS_EXCEPTIONS,
    )
    if bad:
        return 1

    old_b_cols, old_b_rows = parse_csv(BOUNDED_DATA.read_text())
    new_b_cols, new_b_rows = parse_csv(bounded_actual)
    if old_b_cols != new_b_cols:
        print(f"bounded columns differ: committed={old_b_cols}, regenerated={new_b_cols}")
        return 1
    exact_b = [
        "model", "jac", "method", "bounds_lb", "bounds_ub", "loss", "f_scale",
        "sigma_kind", "absolute_sigma", "nan_policy", "max_nfev", "n_obs",
        "indeterminate",
    ]
    for old, new in zip(old_b_rows, new_b_rows):
        for col in exact_b:
            if old[col] != new[col]:
                print(f"bounded {old['id']}: {col} differs: committed={old[col]} regenerated={new[col]}")
                bad += 1
    cmp_b = float_vector_rel_with_atol(SCIPY_REPRO_ATOL)
    bad += check(
        old_b_rows,
        new_b_rows,
        {col: (lambda o, n, c=col: cmp_b(o, n, c)) for col in ["p0", "sigma", "popt", "pcov", "chisq"]},
        SCIPY_REPRO_RTOL,
        {},
    )
    if bad:
        return 1

    print(
        f"SciPy {scipy.__version__} curve_fit rows ({len(new_rows)} + {len(new_b_rows)} bounded cases) match the committed data "
        f"(rtol {SCIPY_REPRO_RTOL:g}, atol {SCIPY_REPRO_ATOL:g})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
