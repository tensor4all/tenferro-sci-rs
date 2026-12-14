# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5", "mpmath==1.3.0"]
# ///
"""Generate and check SciPy 1.16.3 + mpmath reference data for tsci-integrate tanhsinh and nsum.

Run from the repository root:

    uv run scripts/gen_integrate_tanhsinh_reference.py
    uv run scripts/gen_integrate_tanhsinh_reference.py --check

The cases cover ``scipy.integrate.tests.test_tanhsinh`` (``TestTanhSinh`` and ``TestNSum``)
at SciPy v1.16.3 (commit ``b9105ccc2237f57acb1060202cd77f6dd264fb34``). Independent
ground-truth mathematical values are computed with mpmath 1.3.0 and verified via two-precision
agreement (``reference_data.stable``).

``--check`` regenerates all CSV files in memory without writing to disk, compares discrete
fields (``status``, ``success``, ``maxlevel``, ``nfev``) exactly, and compares floating-point
fields within stated tolerances. Regenerating the data is a separate commit from code changes.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import integrate

import reference_data

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-integrate" / "tests" / "data" / "tanhsinh"
SCIPY_REVISION = "b9105ccc2237f57acb1060202cd77f6dd264fb34"

# Relative tolerance for reproducing SciPy's float outputs across platforms (libm differences).
SCIPY_REPRO_RTOL = 1e-12
SCIPY_ERROR_REPRO_RTOL = 1e-9

HEADER = reference_data.header(
    "scripts/gen_integrate_tanhsinh_reference.py",
    scipy=scipy.__version__,
    numpy=np.__version__,
    mpmath=mp.__version__,
    python=platform.python_version(),
)

TANHSINH_COLUMNS = [
    "id",
    "integrand",
    "param",
    "a",
    "b",
    "log",
    "complex_output",
    "minlevel",
    "maxlevel_cfg",
    "atol",
    "rtol",
    "scipy_re",
    "scipy_im",
    "scipy_error",
    "scipy_status",
    "scipy_success",
    "scipy_maxlevel",
    "scipy_nfev",
    "mp_re",
    "mp_im",
]

NSUM_COLUMNS = [
    "id",
    "summand",
    "param",
    "a",
    "b",
    "step",
    "log",
    "maxterms",
    "atol",
    "rtol",
    "scipy_sum",
    "scipy_error",
    "scipy_status",
    "scipy_success",
    "scipy_nfev",
    "mp_sum",
]


def _norm_pdf(x):
    return (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-(x**2) / 2.0)


def _norm_logpdf(x):
    return -0.5 * math.log(2.0 * math.pi) - (x**2) / 2.0


def _make_tanhsinh_func(name: str, param: float):
    if name == "f1":
        return lambda t: t * np.log(1.0 + t)
    if name == "f2":
        return lambda t: (t**2) * np.arctan(t)
    if name == "f3":
        return lambda t: np.exp(t) * np.cos(t)
    if name == "f4":
        def f4(t):
            a = np.sqrt(2.0 + t**2)
            return np.arctan(a) / ((1.0 + t**2) * a)
        return f4
    if name == "f5":
        return lambda t: np.sqrt(t) * np.log(t)
    if name == "f6":
        return lambda t: np.sqrt(1.0 - t**2)
    if name == "f7":
        return lambda t: np.sqrt(t) / np.sqrt(1.0 - t**2)
    if name == "f8":
        return lambda t: np.log(t) ** 2
    if name == "f9":
        return lambda t: np.log(np.cos(t))
    if name == "f10":
        return lambda t: np.sqrt(np.tan(t))
    if name == "f11":
        return lambda t: 1.0 / (1.0 + t**2)
    if name == "f12":
        return lambda t: np.exp(-t) / np.sqrt(t)
    if name == "f13":
        return lambda t: np.exp(-(t**2) / 2.0)
    if name == "f14":
        return lambda t: np.exp(-t) * np.cos(t)
    if name == "norm_pdf":
        return _norm_pdf
    if name == "norm_logpdf":
        return _norm_logpdf
    if name == "gauss":
        return lambda x: np.exp(-(x**2))
    if name == "log_gauss":
        return lambda x: -(x**2)
    if name == "neg_norm_entropy":
        return lambda x: -_norm_logpdf(x) * _norm_pdf(x)
    if name == "log_neg_norm_entropy":
        return lambda x: np.log(_norm_logpdf(x) + 0j) + _norm_logpdf(x) + np.pi * 1j
    if name == "exp_ix":
        return lambda x: np.exp(1j * x)
    if name == "complex_norm":
        return lambda x: _norm_pdf(x) + (0.5j) * _norm_pdf(x / 2.0)
    if name == "gh_22681":
        c1 = complex(12.0, -10.0)
        c2 = complex(12.0, 39.0)
        return lambda t: np.sin(c1 * (1.0 - t) + c2 * t)
    if name == "exp_pos":
        return lambda x: np.exp(x)
    if name == "const_nan":
        return lambda x: np.full_like(x, np.nan, dtype=np.float64)
    if name == "identity":
        return lambda x: x
    if name == "power_c":
        return lambda x: x**param
    raise ValueError(f"unknown integrand: {name}")


def _mp_tanhsinh_ref(name: str, param: float, a: float, b: float, log: bool) -> tuple[float, float]:
    """Compute exact/ground-truth integral using two-precision mpmath agreement."""
    if math.isnan(a) or math.isnan(b) or name in {"const_nan", "exp_pos"}:
        return math.nan, 0.0
    if a == b:
        return (-math.inf if log else 0.0), 0.0

    def _eval_real() -> mp.mpf:
        if name == "f1":
            return mp.mpf(1) / 4
        if name == "f2":
            return (mp.pi - 2 + 2 * mp.log(2)) / 12
        if name == "f3":
            return (mp.exp(mp.pi / 2) - 1) / 2
        if name == "f4":
            return 5 * mp.pi**2 / 96
        if name == "f5":
            return -mp.mpf(4) / 9
        if name == "f6":
            return mp.pi / 4
        if name == "f7":
            return 2 * mp.sqrt(mp.pi) * mp.gamma(mp.mpf(3) / 4) / mp.gamma(mp.mpf(1) / 4)
        if name == "f8":
            return mp.mpf(2)
        if name == "f9":
            return -mp.pi * mp.log(2) / 2
        if name == "f10":
            return mp.pi * mp.sqrt(2) / 2
        if name == "f11":
            return mp.pi / 2
        if name == "f12":
            return mp.sqrt(mp.pi)
        if name == "f13":
            return mp.sqrt(mp.pi / 2)
        if name == "f14":
            return mp.mpf(1) / 2
        if name in {"norm_pdf", "norm_logpdf"}:
            def cdf(x):
                if x == mp.inf:
                    return mp.mpf(1)
                if x == -mp.inf:
                    return mp.mpf(0)
                return mp.erfc(-x / mp.sqrt(2)) / 2
            val = cdf(mp.mpf(b)) - cdf(mp.mpf(a))
            return val
        if name in {"gauss", "log_gauss"}:
            def erf_scaled(x):
                if x == mp.inf:
                    return mp.sqrt(mp.pi) / 2
                if x == -mp.inf:
                    return -mp.sqrt(mp.pi) / 2
                return (mp.sqrt(mp.pi) / 2) * mp.erf(x)
            if a == 20.0 and b == 30.0:
                return (mp.sqrt(mp.pi) / 2) * (mp.erfc(mp.mpf(20)) - mp.erfc(mp.mpf(30)))
            return erf_scaled(mp.mpf(b)) - erf_scaled(mp.mpf(a))
        if name in {"neg_norm_entropy", "log_neg_norm_entropy"}:
            # Differential entropy of standard normal: 0.5 * (1 + ln(2*pi))
            return (1 + mp.log(2 * mp.pi)) / 2
        if name == "identity":
            return (mp.mpf(b) ** 2 - mp.mpf(a) ** 2) / 2
        if name == "power_c":
            return (mp.mpf(b) ** (mp.mpf(param) + 1) - mp.mpf(a) ** (mp.mpf(param) + 1)) / (mp.mpf(param) + 1)
        raise ValueError(f"no mp real formula for {name}")

    if name == "exp_ix":
        val = reference_data.stable(lambda: (mp.exp(mp.mpc(0, 1) * mp.pi / 4) - 1) / mp.mpc(0, 1))
        return float(val.real), float(val.imag)
    if name == "complex_norm":
        return -1.0, -1.0
    if name == "gh_22681":
        def _gh():
            c1 = mp.mpc(12, -10)
            c2 = mp.mpc(12, 39)
            return (-mp.cos(c2) + mp.cos(c1)) / (c2 - c1)
        val = reference_data.stable(_gh)
        return float(val.real), float(val.imag)

    if log:
        val = reference_data.stable(_eval_real)
        if val > 0:
            logv = reference_data.stable(lambda: mp.log(_eval_real()))
            return float(logv), 0.0
        else:
            logv = reference_data.stable(lambda: mp.log(-_eval_real()))
            return float(logv), math.pi
    else:
        val = reference_data.stable(_eval_real)
        return float(val), 0.0


def build_tanhsinh_rows() -> list[dict[str, object]]:
    pi_2 = math.pi / 2.0
    pi_4 = math.pi / 4.0
    cases: list[tuple[str, str, float, float, float, bool, int, int, float | None, float | None]] = [
        # Bailey-Jeyabalan-Li [1] Section 6 (f1..f14) at rtol=2e-8 (SciPy test_basic)
        ("basic_f1", "f1", 0.0, 0.0, 1.0, False, 2, 10, None, 2e-8),
        ("basic_f2", "f2", 0.0, 0.0, 1.0, False, 2, 10, None, 2e-8),
        ("basic_f3", "f3", 0.0, 0.0, pi_2, False, 2, 10, None, 2e-8),
        ("basic_f4", "f4", 0.0, 0.0, 1.0, False, 2, 10, None, 2e-8),
        ("basic_f5", "f5", 0.0, 0.0, 1.0, False, 2, 10, None, 2e-8),
        ("basic_f6", "f6", 0.0, 0.0, 1.0, False, 2, 10, None, 2e-8),
        ("basic_f7", "f7", 0.0, 0.0, 1.0, False, 2, 10, None, 2e-8),
        ("basic_f8", "f8", 0.0, 0.0, 1.0, False, 2, 10, None, 2e-8),
        ("basic_f9", "f9", 0.0, 0.0, pi_2, False, 2, 10, None, 2e-8),
        ("basic_f10", "f10", 0.0, 0.0, pi_2, False, 2, 10, None, 2e-8),
        ("basic_f11", "f11", 0.0, 0.0, math.inf, False, 2, 10, None, 2e-8),
        ("basic_f12", "f12", 0.0, 0.0, math.inf, False, 2, 10, None, 2e-8),
        ("basic_f13", "f13", 0.0, 0.0, math.inf, False, 2, 10, None, 2e-8),
        ("basic_f14", "f14", 0.0, 0.0, math.inf, False, 2, 10, None, 2e-8),
        # Default-tolerance runs for selected smooth & singular cases
        ("default_f1", "f1", 0.0, 0.0, 1.0, False, 2, 10, None, None),
        ("default_f2", "f2", 0.0, 0.0, 1.0, False, 2, 10, None, None),
        ("default_f5", "f5", 0.0, 0.0, 1.0, False, 2, 10, None, None),
        ("default_f8", "f8", 0.0, 0.0, 1.0, False, 2, 10, None, None),
        ("default_f13", "f13", 0.0, 0.0, math.inf, False, 2, 10, None, None),
        # Integral transforms (normal and log)
        ("transform_binf", "norm_pdf", 0.0, 0.0, math.inf, False, 2, 10, None, None),
        ("transform_ainf", "norm_pdf", 0.0, -math.inf, 0.0, False, 2, 10, None, None),
        ("transform_abinf", "norm_pdf", 0.0, -math.inf, math.inf, False, 2, 10, None, None),
        ("transform_flipped_inf", "norm_pdf", 0.0, math.inf, -math.inf, False, 2, 10, None, None),
        ("transform_flipped_finite", "norm_pdf", 0.0, 1.0, -1.0, False, 2, 10, None, None),
        ("transform_log_binf", "norm_logpdf", 0.0, 0.0, math.inf, True, 2, 10, None, None),
        ("transform_log_ainf", "norm_logpdf", 0.0, -math.inf, 0.0, True, 2, 10, None, None),
        ("transform_log_abinf", "norm_logpdf", 0.0, -math.inf, math.inf, True, 2, 10, None, None),
        ("transform_log_flipped_inf", "norm_logpdf", 0.0, math.inf, -math.inf, True, 2, 10, None, None),
        ("transform_log_flipped_finite", "norm_logpdf", 0.0, 1.0, -1.0, True, 2, 10, None, None),
        # Improper Gaussian integrals (test_improper_integrals)
        ("improper_abinf", "gauss", 0.0, -math.inf, math.inf, False, 2, 10, None, None),
        ("improper_0_inf", "gauss", 0.0, 0.0, math.inf, False, 2, 10, None, None),
        ("improper_ninf_0", "gauss", 0.0, -math.inf, 0.0, False, 2, 10, None, None),
        ("improper_inf_ninf", "gauss", 0.0, math.inf, -math.inf, False, 2, 10, None, None),
        ("improper_m20_20", "gauss", 0.0, -20.0, 20.0, False, 2, 10, None, None),
        ("improper_ninf_20", "gauss", 0.0, -math.inf, 20.0, False, 2, 10, None, None),
        ("improper_m20_inf", "gauss", 0.0, -20.0, math.inf, False, 2, 10, None, None),
        # Log-integration tests (test_log + docstring tail example)
        ("log_norm_rtol_1e4", "norm_logpdf", 0.0, -1.0, 2.0, True, 2, 10, None, math.log(1e-4)),
        ("lin_norm_rtol_1e4", "norm_pdf", 0.0, -1.0, 2.0, False, 2, 10, None, 1e-4),
        ("log_norm_rtol_1e14", "norm_logpdf", 0.0, -1.0, 2.0, True, 2, 10, None, math.log(1e-14)),
        ("lin_norm_rtol_1e14", "norm_pdf", 0.0, -1.0, 2.0, False, 2, 10, None, 1e-14),
        ("log_gauss_tail", "log_gauss", 0.0, 20.0, 30.0, True, 2, 10, None, math.log(1e-10)),
        ("lin_gauss_tail", "gauss", 0.0, 20.0, 30.0, False, 2, 10, None, 1e-10),
        ("log_signed_entropy", "log_neg_norm_entropy", 0.0, -math.inf, math.inf, True, 2, 10, None, None),
        ("lin_signed_entropy", "neg_norm_entropy", 0.0, -math.inf, math.inf, False, 2, 10, None, None),
        # Complex integrands (test_complex + test_gh_22681_finite_error)
        ("complex_exp_ix", "exp_ix", 0.0, 0.0, pi_4, False, 2, 10, None, None),
        ("complex_norm_inf", "complex_norm", 0.0, math.inf, -math.inf, False, 2, 10, None, None),
        ("gh_22681_tight", "gh_22681", 0.0, 0.0, 1.0, False, 2, 10, 0.0, 0.0),
        ("gh_22681_rtol14", "gh_22681", 0.0, 0.0, 1.0, False, 2, 10, None, 1e-14),
        # Convergence levels (test_convergence: f1 minlevel=0, maxlevel=0..3)
        ("conv_f1_l0", "f1", 0.0, 0.0, 1.0, False, 0, 0, None, None),
        ("conv_f1_l1", "f1", 0.0, 0.0, 1.0, False, 0, 1, None, None),
        ("conv_f1_l2", "f1", 0.0, 0.0, 1.0, False, 0, 2, None, None),
        ("conv_f1_l3", "f1", 0.0, 0.0, 1.0, False, 0, 3, None, None),
        # Jumpstart levels (test_jumpstart: gauss on (-inf, inf), minlevel=maxlevel=0..4)
        ("jump_gauss_0", "gauss", 0.0, -math.inf, math.inf, False, 0, 0, None, None),
        ("jump_gauss_1", "gauss", 0.0, -math.inf, math.inf, False, 1, 1, None, None),
        ("jump_gauss_2", "gauss", 0.0, -math.inf, math.inf, False, 2, 2, None, None),
        ("jump_gauss_3", "gauss", 0.0, -math.inf, math.inf, False, 3, 3, None, None),
        ("jump_gauss_4", "gauss", 0.0, -math.inf, math.inf, False, 4, 4, None, None),
        # Minlevel invariance (test_minlevel: f2 on [0, 1] at maxlevel=3, minlevel=0..3)
        ("minlevel_f2_0_3", "f2", 0.0, 0.0, 1.0, False, 0, 3, None, None),
        ("minlevel_f2_1_3", "f2", 0.0, 0.0, 1.0, False, 1, 3, None, None),
        ("minlevel_f2_2_3", "f2", 0.0, 0.0, 1.0, False, 2, 3, None, None),
        ("minlevel_f2_3_3", "f2", 0.0, 0.0, 1.0, False, 3, 3, None, None),
        # Special cases & flags
        ("flag_maxlevel", "exp_pos", 0.0, math.inf, -math.inf, False, 2, 5, None, None),
        ("flag_nan_func", "const_nan", 0.0, math.inf, -math.inf, False, 2, 5, None, None),
        ("special_equal_finite", "identity", 0.0, 1.0, 1.0, False, 2, 10, None, None),
        ("special_equal_inf", "gauss", 0.0, math.inf, math.inf, False, 2, 10, None, None),
        ("special_nan_a", "identity", 0.0, math.nan, 1.0, False, 2, 10, None, None),
        ("special_nan_b", "identity", 0.0, 0.0, math.nan, False, 2, 10, None, None),
        ("special_power_29", "power_c", 29.0, 0.0, 1.0, False, 2, 10, None, None),
        ("special_level0_err_nan", "identity", 0.0, 0.0, 1.0, False, 2, 0, None, None),
        ("special_level1_err_nan", "identity", 0.0, 0.0, 1.0, False, 2, 1, None, None),
    ]

    rows: list[dict[str, object]] = []
    for (cid, name, param, a, b, log, minlevel, maxlevel_cfg, atol, rtol) in cases:
        f = _make_tanhsinh_func(name, param)
        res = integrate.tanhsinh(
            f,
            np.float64(a),
            np.float64(b),
            log=log,
            minlevel=minlevel,
            maxlevel=maxlevel_cfg,
            atol=atol,
            rtol=rtol,
        )
        val = res.integral
        is_complex = bool(np.iscomplexobj(val))
        scipy_re = float(np.real(val))
        scipy_im = float(np.imag(val)) if is_complex else 0.0
        scipy_err = float(np.real(res.error))
        mp_re, mp_im = _mp_tanhsinh_ref(name, param, a, b, log)
        rows.append(
            {
                "id": cid,
                "integrand": name,
                "param": param,
                "a": a,
                "b": b,
                "log": "true" if log else "false",
                "complex_output": "true" if is_complex else "false",
                "minlevel": minlevel,
                "maxlevel_cfg": maxlevel_cfg,
                "atol": atol,
                "rtol": rtol,
                "scipy_re": scipy_re,
                "scipy_im": scipy_im,
                "scipy_error": scipy_err,
                "scipy_status": int(res.status),
                "scipy_success": "true" if bool(res.success) else "false",
                "scipy_maxlevel": int(res.maxlevel),
                "scipy_nfev": int(res.nfev),
                "mp_re": mp_re,
                "mp_im": mp_im,
            }
        )
    return rows


def _make_nsum_func(name: str, param: float, log: bool):
    if name == "inv_pow":
        if log:
            return lambda k: -param * np.log(k)
        return lambda k: k ** (-param)
    if name == "dlaplace":
        if log:
            return lambda x: math.log(math.tanh(param / 2.0)) - param * np.abs(x)
        return lambda x: math.tanh(param / 2.0) * np.exp(-param * np.abs(x))
    if name == "scaled_inv_cube":
        if log:
            return lambda x: -3.0 * np.log(param * x)
        return lambda x: 1.0 / (param * x) ** 3
    if name == "gauss":
        if log:
            return lambda x: -(x**2)
        return lambda x: np.exp(-(x**2))
    if name == "inv_x":
        return lambda x: 1.0 / x
    if name == "alt_harmonic_pair":
        return lambda x: 1.0 / x - 1.0 / (x + 1.0)
    if name == "yulesimon_m4":
        # 5 * Beta(x, 6) * x^4 = 600 * x^4 / (x*(x+1)*(x+2)*(x+3)*(x+4)*(x+5))
        return lambda x: (600.0 * (x**4)) / (x * (x + 1.0) * (x + 2.0) * (x + 3.0) * (x + 4.0) * (x + 5.0))
    raise ValueError(f"unknown summand: {name}")


def _mp_nsum_ref(name: str, param: float, a: float, b: float, step: float, log: bool) -> float:
    if math.isnan(a) or math.isnan(b) or math.isnan(step) or not math.isfinite(step) or step <= 0.0:
        return math.nan
    if b < a:
        return -math.inf if log else 0.0
    if name == "inv_x" and a <= 0.0:
        return math.inf if a == 0.0 else math.nan
    if name == "inv_pow" and (a <= 0.0 or (math.isinf(b) and param <= 1.0)):
        return math.inf

    def _eval() -> mp.mpf:
        if name == "inv_pow":
            p = mp.mpf(param)
            if math.isinf(b):
                if step == 1.0 and a == 1.0:
                    return mp.zeta(p)
                return mp.power(mp.mpf(step), -p) * mp.zeta(p, mp.mpf(a) / mp.mpf(step))
            n = int(math.floor((b - a) / step))
            return mp.fsum(mp.power(mp.mpf(a) + k * mp.mpf(step), -p) for k in range(n + 1))
        if name == "dlaplace":
            c = mp.mpf(param)
            # tanh(c/2) * exp(-c*|k|)
            if a == 1.0 and math.isinf(b):
                # sum_{k=1}^inf tanh(c/2) exp(-c k) = exp(-c) / (1 + exp(-c)) = 1 / (1 + exp(c))
                return 1 / (1 + mp.exp(c))
            if math.isinf(a) and b == -1.0:
                return 1 / (1 + mp.exp(c))
            if math.isinf(a) and math.isinf(b):
                return mp.mpf(1)
            raise ValueError("unexpected dlaplace bounds")
        if name == "scaled_inv_cube":
            return mp.zeta(3)
        if name == "gauss":
            # sum_{k=-25}^inf exp(-k^2) = sum_{k=-25}^0 exp(-k^2) + sum_{k=1}^inf exp(-k^2)
            # Note exp(-k^2) < 10^-2000 for k >= 70.
            return mp.fsum(mp.exp(-(mp.mpf(k) ** 2)) for k in range(-25, 100))
        if name == "alt_harmonic_pair":
            return mp.log(2)
        if name == "yulesimon_m4":
            # sum_{k=1}^inf 600 * k^4 / (k*(k+1)*(k+2)*(k+3)*(k+4)*(k+5))
            # Exact fourth raw moment of Yule-Simon(alpha=5):
            # Let's compute via partial fractions: 600 * k^3 / ((k+1)(k+2)(k+3)(k+4)(k+5))
            # Using mp.nsum (Euler-Maclaurin / Richardson) at two precisions!
            return mp.nsum(
                lambda k: 600 * k**4 / (k * (k + 1) * (k + 2) * (k + 3) * (k + 4) * (k + 5)),
                [1, mp.inf],
            )
        raise ValueError(f"no mp formula for {name}")

    if log:
        val = reference_data.stable(lambda: mp.log(_eval()))
    else:
        val = reference_data.stable(_eval)
    return float(val)


def build_nsum_rows() -> list[dict[str, object]]:
    e_val = math.e
    step_third = 1.0 / 3.0
    b0_10 = e_val + 10.0 * step_third
    b0_100 = e_val + 100.0 * step_third

    cases: list[tuple[str, str, float, float, float, float, bool, int, float | None, float | None]] = [
        # Basic infinite & finite sums (linear and log)
        ("basic_inv_k2", "inv_pow", 2.0, 1.0, math.inf, 1.0, False, 1 << 20, None, None),
        ("basic_inv_k2_log", "inv_pow", 2.0, 1.0, math.inf, 1.0, True, 1 << 20, None, None),
        ("basic_inv_k1p5", "inv_pow", 1.5, 1.0, math.inf, 1.0, False, 1 << 20, None, None),
        ("basic_inv_k3", "inv_pow", 3.0, 1.0, math.inf, 1.0, False, 1 << 20, None, None),
        ("basic_inv_k3_log", "inv_pow", 3.0, 1.0, math.inf, 1.0, True, 1 << 20, None, None),
        ("basic_inv_k5", "inv_pow", 5.0, 1.0, math.inf, 1.0, False, 1 << 20, None, None),
        ("basic_inv_k9p5", "inv_pow", 9.5, 1.0, math.inf, 1.0, False, 1 << 20, None, None),
        ("basic_finite_k2", "inv_pow", 2.0, 1.0, 10.0, 1.0, False, 1 << 20, None, None),
        ("basic_finite_k2_log", "inv_pow", 2.0, 1.0, 10.0, 1.0, True, 1 << 20, None, None),
        ("basic_finite_k3p5", "inv_pow", 3.5, 1.0, 12.0, 1.0, False, 1 << 20, None, None),
        # Integral-bound accuracy across maxterms & step (test_integral)
        ("int_mt0_a1_b20_s1", "inv_pow", 2.0, 1.0, 20.0, 1.0, False, 0, None, 1e-12),
        ("int_mt1_a1_b20_s1", "inv_pow", 2.0, 1.0, 20.0, 1.0, False, 1, None, 1e-12),
        ("int_mt10_a1_b100_s0p5", "inv_pow", 2.0, 1.0, 100.0, 0.5, False, 10, None, 1e-12),
        ("int_mt10_a1_b100_s0p5_log", "inv_pow", 2.0, 1.0, 100.0, 0.5, True, 10, None, math.log(1e-12)),
        ("int_mt20_a5_binf_s2", "inv_pow", 2.0, 5.0, math.inf, 2.0, False, 20, None, 1e-12),
        ("int_mt20_a5_binf_s2_log", "inv_pow", 2.0, 5.0, math.inf, 2.0, True, 20, None, math.log(1e-12)),
        ("int_mt100_a1_b20_s1", "inv_pow", 2.0, 1.0, 20.0, 1.0, False, 100, None, 1e-12),
        ("int_mt100_a5_binf_s0p5", "inv_pow", 2.0, 5.0, math.inf, 0.5, False, 100, None, 1e-12),
        # Status codes (test_status)
        ("status_neg3_direct", "inv_pow", 2.0, 0.0, 10.0, 1.0, False, 1 << 20, None, None),
        ("status_neg3_inf", "inv_pow", 2.0, 0.0, math.inf, 1.0, False, 1 << 20, None, None),
        ("status_neg2_div", "inv_pow", 0.9, 1.0, math.inf, 1.0, False, 1 << 20, None, None),
        ("status_neg4_slow", "inv_pow", 1.1, 1.0, math.inf, 1.0, False, 1 << 20, None, None),
        ("status_neg1_nan_a", "inv_pow", 2.0, math.nan, math.inf, 1.0, False, 1 << 20, None, None),
        ("status_neg1_nan_b", "inv_pow", 2.0, 1.0, math.nan, 1.0, False, 1 << 20, None, None),
        ("status_neg1_step_zero", "inv_pow", 2.0, 1.0, 10.0, 0.0, False, 1 << 20, None, None),
        ("status_neg1_step_neg", "inv_pow", 2.0, 1.0, 10.0, -1.0, False, 1 << 20, None, None),
        ("status_neg1_step_inf", "inv_pow", 2.0, 1.0, 10.0, math.inf, False, 1 << 20, None, None),
        ("status_neg1_step_nan", "inv_pow", 2.0, 1.0, 10.0, math.nan, False, 1 << 20, None, None),
        # Infinite bounds: right, left, both (test_infinite_bounds)
        ("inf_right_dlaplace", "dlaplace", 1.0, 1.0, math.inf, 1.0, False, 1 << 20, None, None),
        ("inf_left_dlaplace", "dlaplace", 2.0, -math.inf, -1.0, 1.0, False, 1 << 20, None, None),
        ("inf_both_dlaplace", "dlaplace", 3.0, -math.inf, math.inf, 1.0, False, 1 << 20, None, None),
        ("inf_right_dlaplace_log", "dlaplace", 1.0, 1.0, math.inf, 1.0, True, 1 << 20, None, None),
        ("inf_left_dlaplace_log", "dlaplace", 2.0, -math.inf, -1.0, 1.0, True, 1 << 20, None, None),
        ("inf_both_dlaplace_log", "dlaplace", 3.0, -math.inf, math.inf, 1.0, True, 1 << 20, None, None),
        ("inf_right_cube", "scaled_inv_cube", 1.0, 1.0, math.inf, 1.0, False, 1 << 20, None, None),
        ("inf_left_cube", "scaled_inv_cube", -1.0, -math.inf, -1.0, 1.0, False, 1 << 20, None, None),
        ("inf_right_cube_log", "scaled_inv_cube", 1.0, 1.0, math.inf, 1.0, True, 1 << 20, None, None),
        ("inf_left_cube_log", "scaled_inv_cube", -1.0, -math.inf, -1.0, 1.0, True, 1 << 20, None, None),
        # Decreasing check (test_decreasing_check)
        ("decreasing_gauss", "gauss", 0.0, -25.0, math.inf, 1.0, False, 1 << 20, None, None),
        # Special cases (test_special_case, test_nfev, docstring alternating harmonic, gh-20648)
        ("special_equal_ab", "inv_pow", 2.0, 2.0, 2.0, 1.0, False, 1 << 20, None, None),
        ("special_b_lt_a", "inv_pow", 2.0, 10.0, 1.0, 1.0, False, 1 << 20, None, None),
        ("special_b_lt_a_inf", "inv_pow", 2.0, math.inf, 1.0, 1.0, False, 1 << 20, None, None),
        ("special_b_lt_a_log", "inv_pow", 2.0, 10.0, 1.0, 1.0, True, 1 << 20, None, None),
        ("special_inv_x_mt0", "inv_x", 0.0, 0.0, 10.0, 1.0, False, 0, None, None),
        ("special_inv_x_mt1", "inv_x", 0.0, 0.0, 10.0, 1.0, False, 1, None, None),
        ("nfev_atol_1e6", "inv_pow", 2.0, 1.0, math.inf, 1.0, False, 1 << 20, 1e-6, None),
        ("inclusive_atol_0p1_a1", "inv_pow", 2.0, 1.0, math.inf, 1.0, False, 500, 0.1, None),
        ("inclusive_atol_0p1_a4", "inv_pow", 2.0, 4.0, math.inf, 1.0, False, 500, 0.1, None),
        ("alt_harmonic", "alt_harmonic_pair", 0.0, 1.0, math.inf, 2.0, False, 1 << 20, None, None),
        ("yulesimon_m4_gh20648", "yulesimon_m4", 0.0, 1.0, math.inf, 1.0, False, 1 << 20, None, None),
        # Non-divisible interval (test_nondivisible_interval)
        ("nondiv_n10_mt100_lo", "inv_pow", 2.0, e_val, b0_10 - 2.0 * float(np.spacing(b0_10)), step_third, False, 100, None, None),
        ("nondiv_n10_mt100_hi", "inv_pow", 2.0, e_val, b0_10 + 2.0 * float(np.spacing(b0_10)), step_third, False, 100, None, None),
        ("nondiv_n100_mt10_lo", "inv_pow", 2.0, e_val, b0_100 - 2.0 * float(np.spacing(b0_100)), step_third, False, 10, None, None),
        ("nondiv_n100_mt10_hi", "inv_pow", 2.0, e_val, b0_100 + 2.0 * float(np.spacing(b0_100)), step_third, False, 10, None, None),
    ]

    rows: list[dict[str, object]] = []
    for (cid, name, param, a, b, step, log, maxterms, atol, rtol) in cases:
        f = _make_nsum_func(name, param, log)
        tolerances: dict[str, float] = {}
        if atol is not None:
            tolerances["atol"] = atol
        if rtol is not None:
            tolerances["rtol"] = rtol
        with np.errstate(all="ignore"):
            res = integrate.nsum(
                f,
                np.float64(a),
                np.float64(b),
                step=np.float64(step),
                log=log,
                maxterms=maxterms,
                tolerances=tolerances if tolerances else None,
            )
        mp_sum = _mp_nsum_ref(name, param, a, b, step, log)
        rows.append(
            {
                "id": cid,
                "summand": name,
                "param": param,
                "a": a,
                "b": b,
                "step": step,
                "log": "true" if log else "false",
                "maxterms": maxterms,
                "atol": atol,
                "rtol": rtol,
                "scipy_sum": float(res.sum),
                "scipy_error": float(res.error),
                "scipy_status": int(res.status),
                "scipy_success": "true" if bool(res.success) else "false",
                "scipy_nfev": int(res.nfev),
                "mp_sum": mp_sum,
            }
        )
    return rows


def _exact_comparator(col: str):
    def compare(old_row: dict[str, str], new_row: dict[str, str]) -> float:
        return 0.0 if old_row[col] == new_row[col] else math.inf
    return compare


def _tanhsinh_error_comparator(old_row: dict[str, str], new_row: dict[str, str]) -> float:
    a, b = old_row["scipy_error"], new_row["scipy_error"]
    if a == b:
        return 0.0
    x, y = float(a), float(b)
    if (math.isnan(x) and math.isnan(y)) or x == y:
        return 0.0
    if not (math.isfinite(x) and math.isfinite(y)):
        return math.inf
    if old_row["log"] == "false":
        mag = math.hypot(float(old_row["scipy_re"]), float(old_row["scipy_im"]))
        if abs(x - y) <= 1e-14 * max(1.0, mag):
            return 0.0
    scale = max(1.0, abs(x), abs(y))
    return abs(x - y) / scale


def _float_comparator(col: str):
    def compare(old_row: dict[str, str], new_row: dict[str, str]) -> float:
        a, b = old_row[col], new_row[col]
        if a == b:
            return 0.0
        x, y = float(a), float(b)
        if (math.isnan(x) and math.isnan(y)) or x == y:
            return 0.0
        if not (math.isfinite(x) and math.isfinite(y)):
            return math.inf
        scale = max(1.0, abs(x), abs(y))
        return abs(x - y) / scale
    return compare


def _check_table(
    name: str,
    path: Path,
    columns: list[str],
    new_rows: list[dict[str, object]],
    exact_cols: list[str],
    float_cols: list[str],
    error_cols: list[str],
) -> int:
    if not path.is_file():
        print(f"{name}: missing committed file {path}", file=sys.stderr)
        return 1
    old_cols, old_parsed = reference_data.read_csv(path)
    if old_cols != columns:
        print(f"{name}: columns differ: committed {old_cols}, regenerated {columns}", file=sys.stderr)
        return 1
    rendered = reference_data.write_csv(None, columns, new_rows, preamble=HEADER)
    _, new_parsed = reference_data.parse_csv(rendered)

    comparators = {}
    tolerances = {}
    for col in exact_cols:
        comparators[col] = _exact_comparator(col)
        tolerances[col] = 0.0
    for col in float_cols:
        comparators[col] = _float_comparator(col)
        tolerances[col] = SCIPY_REPRO_RTOL
    for col in error_cols:
        if name == "tanhsinh.csv" and col == "scipy_error":
            comparators[col] = _tanhsinh_error_comparator
        else:
            comparators[col] = _float_comparator(col)
        tolerances[col] = SCIPY_ERROR_REPRO_RTOL

    bad = reference_data.check(
        old_parsed,
        new_parsed,
        comparators,
        tolerances,
        exceptions={},
        runner_line=f"{name}: scipy {scipy.__version__}, numpy {np.__version__}, mpmath {mp.__version__}, python {platform.python_version()}",
    )
    if bad == 0:
        print(f"{name}: ok ({len(new_parsed)} rows)")
    return bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="Regenerate in memory and compare against committed CSVs without writing.",
    )
    args = parser.parse_args()

    ts_rows = build_tanhsinh_rows()
    ns_rows = build_nsum_rows()

    ts_path = DATA / "tanhsinh.csv"
    ns_path = DATA / "nsum.csv"

    if args.check:
        bad = 0
        bad += _check_table(
            "tanhsinh.csv",
            ts_path,
            TANHSINH_COLUMNS,
            ts_rows,
            exact_cols=[
                "integrand",
                "log",
                "complex_output",
                "minlevel",
                "maxlevel_cfg",
                "scipy_status",
                "scipy_success",
                "scipy_maxlevel",
                "scipy_nfev",
            ],
            float_cols=["param", "a", "b", "scipy_re", "scipy_im", "mp_re", "mp_im"],
            error_cols=["scipy_error"],
        )
        bad += _check_table(
            "nsum.csv",
            ns_path,
            NSUM_COLUMNS,
            ns_rows,
            exact_cols=[
                "summand",
                "log",
                "maxterms",
                "scipy_status",
                "scipy_success",
                "scipy_nfev",
            ],
            float_cols=["param", "a", "b", "step", "scipy_sum", "mp_sum"],
            error_cols=["scipy_error"],
        )
        return 1 if bad else 0

    DATA.mkdir(parents=True, exist_ok=True)
    reference_data.write_csv(ts_path, TANHSINH_COLUMNS, ts_rows, preamble=HEADER)
    reference_data.write_csv(ns_path, NSUM_COLUMNS, ns_rows, preamble=HEADER)
    print(f"Wrote {len(ts_rows)} rows to {ts_path}")
    print(f"Wrote {len(ns_rows)} rows to {ns_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
