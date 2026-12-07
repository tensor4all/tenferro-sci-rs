# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5", "mpmath==1.3.0"]
# ///
"""Generate and check the SciPy 1.16.3 reference fixtures for tsci-integrate.

Run from the repository root:

    uv run scripts/gen_integrate_samples_reference.py
    uv run scripts/gen_integrate_samples_reference.py --check

SciPy target: v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34,
`scipy/integrate/_quadrature.py` (`trapezoid`, `cumulative_trapezoid`,
`simpson`, `cumulative_simpson`, `romb`).

Where a rule is mathematically exact for the integrand or where the continuous
integral is a smooth ground-truth reference, the script also computes
`exact_integral` with mpmath at two precisions (`reference_data.stable`) and
records the mathematical tolerance in `exact_tol`.
"""

from __future__ import annotations

import argparse
import datetime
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
DATA = ROOT / "crates" / "tsci-integrate" / "tests" / "data" / "samples" / "cases.csv"
SCIPY_VERSION = "1.16.3"
NUMPY_VERSION = "2.3.5"
MPMATH_VERSION = "1.3.0"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
HEADER = [
    "id",
    "func",
    "spacing",
    "dx",
    "x",
    "y",
    "initial",
    "scipy_result",
    "exact_integral",
    "exact_tol",
]


def fmt_scalar(value: float | None) -> str:
    if value is None:
        return ""
    return repr(float(value))


def fmt_vec(values: np.ndarray | list[float] | None) -> str:
    if values is None:
        return ""
    arr = np.ravel(np.asarray(values, dtype=np.float64))
    return ";".join(repr(float(v)) for v in arr)


def mp_poly_integral(coeffs: list[float], a: float, b: float) -> float:
    """Exact definite integral of sum_k coeffs[k] * x^k over [a, b] via two-precision mpmath."""
    def eval_int(a_mp, b_mp):
        total = mp.mpf(0)
        for power, c in enumerate(coeffs):
            c_mp = mp.mpf(repr(float(c)))
            total += c_mp * (b_mp ** (power + 1) - a_mp ** (power + 1)) / (power + 1)
        return total

    return float(reference_data.stable(eval_int, repr(float(a)), repr(float(b))))


def mp_poly_cumulative(coeffs: list[float], xs: list[float], initial: float | None) -> list[float]:
    """Exact cumulative integral of sum_k coeffs[k] * x^k from xs[0] to xs[i]."""
    out = [mp_poly_integral(coeffs, xs[0], x) for x in xs[1:]]
    if initial is not None:
        out = [float(initial)] + [v + float(initial) for v in out]
    return out


def mp_cos_scaled_integral(scale: float, a: float, b: float) -> float:
    """Exact integral of cos(scale * x) over [a, b]."""
    def eval_int(s_mp, a_mp, b_mp):
        return (mp.sin(s_mp * b_mp) - mp.sin(s_mp * a_mp)) / s_mp

    return float(reference_data.stable(eval_int, repr(float(scale)), repr(float(a)), repr(float(b))))


def mp_exp_integral(a: float, b: float) -> float:
    """Exact integral of exp(x) over [a, b]."""
    def eval_int(a_mp, b_mp):
        return mp.exp(b_mp) - mp.exp(a_mp)

    return float(reference_data.stable(eval_int, repr(float(a)), repr(float(b))))


def make_row(
    *,
    cid: str,
    func: str,
    y: list[float] | np.ndarray,
    x: list[float] | np.ndarray | None = None,
    dx: float | None = None,
    initial: float | None = None,
    exact_integral: float | list[float] | None = None,
    exact_tol: float | None = None,
) -> dict[str, str]:
    y_arr = np.asarray(y, dtype=np.float64)
    if x is not None:
        x_arr = np.asarray(x, dtype=np.float64)
        spacing = "points"
        dx_str = ""
        x_str = fmt_vec(x_arr)
    else:
        assert dx is not None
        x_arr = None
        spacing = "uniform"
        dx_str = fmt_scalar(dx)
        x_str = ""

    if func == "trapezoid":
        res = integrate.trapezoid(y_arr, x=x_arr, dx=1.0 if dx is None else dx)
        res_str = fmt_scalar(float(res))
    elif func == "cumulative_trapezoid":
        res = integrate.cumulative_trapezoid(
            y_arr, x=x_arr, dx=1.0 if dx is None else dx, initial=initial
        )
        res_str = fmt_vec(res)
    elif func == "simpson":
        res = integrate.simpson(y_arr, x=x_arr, dx=1.0 if dx is None else dx)
        res_str = fmt_scalar(float(res))
    elif func == "cumulative_simpson":
        res = integrate.cumulative_simpson(
            y_arr, x=x_arr, dx=1.0 if dx is None else dx, initial=initial
        )
        res_str = fmt_vec(res)
    elif func == "romb":
        assert x_arr is None and dx is not None
        res = integrate.romb(y_arr, dx=dx)
        res_str = fmt_scalar(float(res))
    else:
        raise ValueError(f"unknown func {func}")

    if exact_integral is None:
        exact_str = ""
        tol_str = ""
    elif isinstance(exact_integral, list):
        exact_str = fmt_vec(exact_integral)
        tol_str = fmt_scalar(exact_tol)
    else:
        exact_str = fmt_scalar(exact_integral)
        tol_str = fmt_scalar(exact_tol)

    return {
        "id": cid,
        "func": func,
        "spacing": spacing,
        "dx": dx_str,
        "x": x_str,
        "y": fmt_vec(y_arr),
        "initial": fmt_scalar(initial),
        "scipy_result": res_str,
        "exact_integral": exact_str,
        "exact_tol": tol_str,
    }


def build() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    # ---- trapezoid ----
    rows.append(make_row(cid="trap_empty_uniform", func="trapezoid", y=[], dx=1.0, exact_integral=0.0, exact_tol=0.0))
    rows.append(make_row(cid="trap_empty_points", func="trapezoid", y=[], x=[], exact_integral=0.0, exact_tol=0.0))
    rows.append(make_row(cid="trap_n1_uniform", func="trapezoid", y=[5.0], dx=2.0, exact_integral=0.0, exact_tol=0.0))
    rows.append(make_row(cid="trap_n1_points", func="trapezoid", y=[5.0], x=[3.0], exact_integral=0.0, exact_tol=0.0))
    rows.append(make_row(cid="trap_n2_uniform", func="trapezoid", y=[1.0, 3.0], dx=2.5, exact_integral=5.0, exact_tol=1e-14))
    rows.append(make_row(cid="trap_n2_points", func="trapezoid", y=[1.0, 4.0], x=[1.0, 3.5], exact_integral=6.25, exact_tol=1e-14))
    rows.append(make_row(cid="trap_linear_uniform", func="trapezoid", y=[1.0, 2.0, 3.0], dx=1.0, exact_integral=4.0, exact_tol=1e-14))
    rows.append(make_row(cid="trap_linear_dx2", func="trapezoid", y=[1.0, 2.0, 3.0], dx=2.0, exact_integral=8.0, exact_tol=1e-14))
    rows.append(make_row(cid="trap_linear_points", func="trapezoid", y=[1.0, 2.0, 3.0], x=[4.0, 6.0, 8.0], exact_integral=8.0, exact_tol=1e-14))
    rows.append(make_row(cid="trap_decreasing_x", func="trapezoid", y=[1.0, 2.0, 3.0], x=[8.0, 6.0, 4.0], exact_integral=-8.0, exact_tol=1e-14))
    rows.append(make_row(cid="trap_negative_dx", func="trapezoid", y=[1.0, 2.0, 3.0], dx=-0.5, exact_integral=-2.0, exact_tol=1e-14))
    rows.append(make_row(cid="trap_zero_dx", func="trapezoid", y=[1.0, 2.0, 3.0], dx=0.0, exact_integral=0.0, exact_tol=0.0))

    x_nu_lin = [0.0, 0.25, 1.0, 2.5, 5.0]
    y_nu_lin = [2.5 * t - 1.2 for t in x_nu_lin]
    rows.append(make_row(
        cid="trap_nonuniform_linear",
        func="trapezoid",
        x=x_nu_lin,
        y=y_nu_lin,
        exact_integral=mp_poly_integral([-1.2, 2.5], x_nu_lin[0], x_nu_lin[-1]),
        exact_tol=1e-13,
    ))

    x_nu_quad = [-1.5, -0.3, 0.4, 1.8, 3.1]
    y_nu_quad = [t * t - 0.5 * t + 2.0 for t in x_nu_quad]
    rows.append(make_row(cid="trap_nonuniform_quadratic", func="trapezoid", x=x_nu_quad, y=y_nu_quad))

    theta = np.linspace(0.0, 2.0 * np.pi, num=17, endpoint=True)
    rows.append(make_row(
        cid="trap_parametric_circle_17",
        func="trapezoid",
        x=np.sin(theta),
        y=np.cos(theta),
    ))

    x_norm = np.arange(-10.0, 10.0, 0.1)
    y_norm = np.exp(-0.5 * x_norm ** 2) / np.sqrt(2.0 * np.pi)
    rows.append(make_row(
        cid="trap_normal_pdf_dx01",
        func="trapezoid",
        y=y_norm,
        dx=0.1,
        exact_integral=1.0,
        exact_tol=1e-7,
    ))

    # ---- cumulative_trapezoid ----
    rows.append(make_row(cid="ctrap_n1_none", func="cumulative_trapezoid", y=[5.0], dx=1.0, initial=None))
    rows.append(make_row(cid="ctrap_n1_zero", func="cumulative_trapezoid", y=[5.0], dx=1.0, initial=0.0, exact_integral=[0.0], exact_tol=0.0))
    rows.append(make_row(cid="ctrap_n1_points_zero", func="cumulative_trapezoid", y=[5.0], x=[2.0], initial=0.0, exact_integral=[0.0], exact_tol=0.0))
    rows.append(make_row(cid="ctrap_n2_uniform_none", func="cumulative_trapezoid", y=[1.0, 4.0], dx=2.0, initial=None, exact_integral=[5.0], exact_tol=1e-14))
    rows.append(make_row(cid="ctrap_n2_uniform_zero", func="cumulative_trapezoid", y=[1.0, 4.0], dx=2.0, initial=0.0, exact_integral=[0.0, 5.0], exact_tol=1e-14))
    rows.append(make_row(cid="ctrap_n2_points_none", func="cumulative_trapezoid", y=[1.0, 4.0], x=[0.5, 2.5], initial=None, exact_integral=[5.0], exact_tol=1e-14))

    x_ct = [-2.0, -1.0, 0.0, 1.0, 2.0]
    rows.append(make_row(
        cid="ctrap_scipy_1d_none",
        func="cumulative_trapezoid",
        x=x_ct,
        y=x_ct,
        initial=None,
        exact_integral=mp_poly_cumulative([0.0, 1.0], x_ct, None),
        exact_tol=1e-14,
    ))
    rows.append(make_row(
        cid="ctrap_scipy_1d_zero",
        func="cumulative_trapezoid",
        x=x_ct,
        y=x_ct,
        initial=0.0,
        exact_integral=mp_poly_cumulative([0.0, 1.0], x_ct, 0.0),
        exact_tol=1e-14,
    ))
    rows.append(make_row(cid="ctrap_dx3_none", func="cumulative_trapezoid", y=x_ct, dx=3.0, initial=None))
    rows.append(make_row(cid="ctrap_dx3_zero", func="cumulative_trapezoid", y=x_ct, dx=3.0, initial=0.0))

    x_ct_nu = [0.0, 0.3, 1.1, 2.0, 4.5]
    y_ct_nu = [3.0 * t + 1.0 for t in x_ct_nu]
    rows.append(make_row(
        cid="ctrap_nonuniform_linear",
        func="cumulative_trapezoid",
        x=x_ct_nu,
        y=y_ct_nu,
        initial=0.0,
        exact_integral=mp_poly_cumulative([1.0, 3.0], x_ct_nu, 0.0),
        exact_tol=1e-13,
    ))
    rows.append(make_row(
        cid="ctrap_decreasing_x",
        func="cumulative_trapezoid",
        x=[4.0, 2.5, 1.0, 0.0],
        y=[1.0, -2.0, 3.5, 0.5],
        initial=0.0,
    ))
    rows.append(make_row(
        cid="ctrap_nonmonotone_x",
        func="cumulative_trapezoid",
        x=[0.0, 2.0, 1.0, 3.0],
        y=[1.0, 2.0, 3.0, 4.0],
        initial=None,
    ))

    # ---- simpson ----
    rows.append(make_row(cid="simp_n1_uniform", func="simpson", y=[9.0], dx=1.0, exact_integral=0.0, exact_tol=0.0))
    rows.append(make_row(cid="simp_n1_points", func="simpson", y=[9.0], x=[3.0], exact_integral=0.0, exact_tol=0.0))
    rows.append(make_row(cid="simp_n2_uniform", func="simpson", y=[1.0, 5.0], dx=2.0, exact_integral=6.0, exact_tol=1e-14))
    rows.append(make_row(cid="simp_n2_points", func="simpson", y=[1.0, 5.0], x=[1.0, 4.0], exact_integral=9.0, exact_tol=1e-14))

    rows.append(make_row(
        cid="simp_n3_uniform_cubic",
        func="simpson",
        y=[0.0, 1.0, 8.0],
        dx=1.0,
        exact_integral=mp_poly_integral([0.0, 0.0, 0.0, 1.0], 0.0, 2.0),
        exact_tol=1e-14,
    ))
    x_s3 = [0.0, 0.3, 2.0]
    y_s3 = [2.0 * t * t - 3.0 * t + 1.0 for t in x_s3]
    rows.append(make_row(
        cid="simp_n3_nonuniform_quad",
        func="simpson",
        x=x_s3,
        y=y_s3,
        exact_integral=mp_poly_integral([1.0, -3.0, 2.0], x_s3[0], x_s3[-1]),
        exact_tol=1e-13,
    ))

    # Even-N Cartwright correction cases
    rows.append(make_row(
        cid="simp_n4_uniform_quad",
        func="simpson",
        y=[1.0, 4.0, 9.0, 16.0],
        dx=1.0,
        exact_integral=mp_poly_integral([0.0, 0.0, 1.0], 1.0, 4.0),
        exact_tol=1e-13,
    ))
    rows.append(make_row(
        cid="simp_n4_dx2_quad",
        func="simpson",
        y=[1.0, 9.0, 25.0, 49.0],
        dx=2.0,
        exact_integral=mp_poly_integral([0.0, 0.0, 1.0], 1.0, 7.0),
        exact_tol=1e-13,
    ))
    x_s4_nu = [1.0, 2.0, 4.0, 8.0]
    y_s4_nu = [t * t for t in x_s4_nu]
    rows.append(make_row(
        cid="simp_n4_nonuniform_quad",
        func="simpson",
        x=x_s4_nu,
        y=y_s4_nu,
        exact_integral=mp_poly_integral([0.0, 0.0, 1.0], 1.0, 8.0),
        exact_tol=1e-13,
    ))
    x_s6_nu = [-1.0, -0.2, 0.5, 1.7, 2.1, 4.0]
    y_s6_nu = [1.5 * t * t - 2.0 * t + 0.7 for t in x_s6_nu]
    rows.append(make_row(
        cid="simp_n6_nonuniform_quad",
        func="simpson",
        x=x_s6_nu,
        y=y_s6_nu,
        exact_integral=mp_poly_integral([0.7, -2.0, 1.5], x_s6_nu[0], x_s6_nu[-1]),
        exact_tol=1e-13,
    ))
    rows.append(make_row(
        cid="simp_n6_uniform_cubic",
        func="simpson",
        y=[float(t ** 3) for t in range(6)],
        dx=1.0,
    ))
    rows.append(make_row(
        cid="simp_n10_uniform_cubic",
        func="simpson",
        y=[float(t ** 3) for t in range(10)],
        dx=1.0,
    ))
    rows.append(make_row(
        cid="simp_n17_uniform_linear",
        func="simpson",
        y=[float(t) for t in range(17)],
        dx=1.0,
        exact_integral=128.0,
        exact_tol=1e-14,
    ))
    rows.append(make_row(
        cid="simp_n17_dx05_linear",
        func="simpson",
        y=[float(t) for t in range(17)],
        dx=0.5,
        exact_integral=64.0,
        exact_tol=1e-14,
    ))
    x_s9 = [0.5 * t for t in range(9)]
    y_s9 = [t ** 3 - 2.0 * t ** 2 + t - 5.0 for t in x_s9]
    rows.append(make_row(
        cid="simp_n9_uniform_cubic",
        func="simpson",
        y=y_s9,
        dx=0.5,
        exact_integral=mp_poly_integral([-5.0, 1.0, -2.0, 1.0], x_s9[0], x_s9[-1]),
        exact_tol=1e-13,
    ))
    rows.append(make_row(
        cid="simp_n8_scipy_int",
        func="simpson",
        y=[2.0, 2.0, 4.0, 4.0, 8.0, 8.0, -4.0, 5.0],
        dx=1.0,
    ))
    rows.append(make_row(
        cid="simp_n7_scipy_int",
        func="simpson",
        y=[2.0, 2.0, 4.0, 4.0, 8.0, 8.0, -4.0],
        dx=1.0,
    ))

    x_dec_odd = [4.0, 2.5, 1.0, 0.2, -1.0]
    rows.append(make_row(
        cid="simp_decreasing_odd",
        func="simpson",
        x=x_dec_odd,
        y=[t * t for t in x_dec_odd],
        exact_integral=mp_poly_integral([0.0, 0.0, 1.0], x_dec_odd[0], x_dec_odd[-1]),
        exact_tol=1e-13,
    ))
    x_dec_even = [4.0, 2.5, 1.0, 0.2, -1.0, -2.5]
    rows.append(make_row(
        cid="simp_decreasing_even",
        func="simpson",
        x=x_dec_even,
        y=[t * t for t in x_dec_even],
        exact_integral=mp_poly_integral([0.0, 0.0, 1.0], x_dec_even[0], x_dec_even[-1]),
        exact_tol=1e-13,
    ))
    rows.append(make_row(
        cid="simp_repeated_all",
        func="simpson",
        x=[3.0, 3.0, 3.0, 3.0],
        y=[9.0, 9.0, 9.0, 9.0],
        exact_integral=0.0,
        exact_tol=0.0,
    ))
    rows.append(make_row(
        cid="simp_repeated_partial_even",
        func="simpson",
        x=[1.0, 1.0, 2.0, 2.0],
        y=[1.0, 2.0, 3.0, 4.0],
    ))
    rows.append(make_row(
        cid="simp_repeated_middle_even",
        func="simpson",
        x=[1.0, 2.0, 2.0, 3.0],
        y=[1.0, 2.0, 3.0, 4.0],
    ))
    x_sin = [0.0, 0.2, 0.55, 1.0, 1.4, 2.1, 2.7, math.pi]
    rows.append(make_row(
        cid="simp_nonuniform_sin_even",
        func="simpson",
        x=x_sin,
        y=[math.sin(t) for t in x_sin],
    ))

    # ---- cumulative_simpson ----
    rows.append(make_row(cid="csimp_n1_none", func="cumulative_simpson", y=[5.0], dx=1.0, initial=None))
    rows.append(make_row(cid="csimp_n1_init", func="cumulative_simpson", y=[5.0], dx=1.0, initial=2.5, exact_integral=[2.5], exact_tol=0.0))
    rows.append(make_row(cid="csimp_n2_uniform_none", func="cumulative_simpson", y=[1.0, 3.0], dx=2.0, initial=None, exact_integral=[4.0], exact_tol=1e-14))
    rows.append(make_row(cid="csimp_n2_uniform_init", func="cumulative_simpson", y=[1.0, 3.0], dx=2.0, initial=1.5, exact_integral=[1.5, 5.5], exact_tol=1e-14))
    rows.append(make_row(cid="csimp_n2_points_init", func="cumulative_simpson", y=[1.0, 3.0], x=[1.0, 3.5], initial=-1.0, exact_integral=[-1.0, 4.0], exact_tol=1e-14))
    rows.append(make_row(cid="csimp_n2_decreasing_x", func="cumulative_simpson", y=[1.0, 2.0], x=[2.0, 1.0], initial=None, exact_integral=[-1.5], exact_tol=1e-14))

    x_cs3 = [0.0, 1.0, 2.0]
    rows.append(make_row(
        cid="csimp_n3_uniform_none",
        func="cumulative_simpson",
        y=[t * t for t in x_cs3],
        dx=1.0,
        initial=None,
        exact_integral=mp_poly_cumulative([0.0, 0.0, 1.0], x_cs3, None),
        exact_tol=1e-14,
    ))
    rows.append(make_row(
        cid="csimp_n3_uniform_init",
        func="cumulative_simpson",
        y=[t * t for t in x_cs3],
        dx=1.0,
        initial=0.5,
        exact_integral=mp_poly_cumulative([0.0, 0.0, 1.0], x_cs3, 0.5),
        exact_tol=1e-14,
    ))
    x_cs4 = [0.0, 1.0, 2.0, 3.0]
    rows.append(make_row(
        cid="csimp_n4_uniform_quad",
        func="cumulative_simpson",
        y=[t * t for t in x_cs4],
        dx=1.0,
        initial=0.0,
        exact_integral=mp_poly_cumulative([0.0, 0.0, 1.0], x_cs4, 0.0),
        exact_tol=1e-13,
    ))
    x_cs4_nu = [0.0, 0.4, 1.5, 3.0]
    rows.append(make_row(
        cid="csimp_n4_nonuniform_quad",
        func="cumulative_simpson",
        x=x_cs4_nu,
        y=[2.0 * t * t - t + 3.0 for t in x_cs4_nu],
        initial=1.25,
        exact_integral=mp_poly_cumulative([3.0, -1.0, 2.0], x_cs4_nu, 1.25),
        exact_tol=1e-13,
    ))
    x_cs5 = [0.0, 0.5, 1.0, 1.5, 2.0]
    rows.append(make_row(
        cid="csimp_n5_uniform_cubic",
        func="cumulative_simpson",
        y=[t ** 3 - t + 2.0 for t in x_cs5],
        dx=0.5,
        initial=0.0,
    ))
    x_cs6_nu = [-1.2, -0.5, 0.1, 0.9, 2.0, 3.3]
    rows.append(make_row(
        cid="csimp_n6_nonuniform_quad",
        func="cumulative_simpson",
        x=x_cs6_nu,
        y=[-0.5 * t * t + 3.0 * t - 1.0 for t in x_cs6_nu],
        initial=None,
        exact_integral=mp_poly_cumulative([-1.0, 3.0, -0.5], x_cs6_nu, None),
        exact_tol=1e-13,
    ))
    x_cs7_nu = [0.0, 0.15, 0.4, 0.75, 1.1, 1.6, 2.0]
    rows.append(make_row(
        cid="csimp_n7_nonuniform_exp",
        func="cumulative_simpson",
        x=x_cs7_nu,
        y=[math.exp(t) for t in x_cs7_nu],
        initial=1.0,
    ))
    x_cs10 = [0.5 * t for t in range(10)]
    rows.append(make_row(
        cid="csimp_n10_uniform_cubic",
        func="cumulative_simpson",
        y=[0.3 * t ** 3 - 0.7 * t ** 2 + 1.1 * t + 0.5 for t in x_cs10],
        dx=0.5,
        initial=-2.0,
    ))
    rows.append(make_row(
        cid="csimp_zero_dx",
        func="cumulative_simpson",
        y=[1.0, 2.5, -0.5, 4.0, 1.0],
        dx=0.0,
        initial=None,
        exact_integral=[0.0, 0.0, 0.0, 0.0],
        exact_tol=0.0,
    ))
    rows.append(make_row(
        cid="csimp_neg_dx",
        func="cumulative_simpson",
        y=[1.0, 2.0, 3.0, 5.0],
        dx=-0.5,
        initial=1.0,
    ))

    # ---- romb ----
    rows.append(make_row(cid="romb_n2_dx1", func="romb", y=[1.0, 3.0], dx=1.0, exact_integral=2.0, exact_tol=1e-14))
    rows.append(make_row(cid="romb_n2_dx25", func="romb", y=[1.0, 3.0], dx=2.5, exact_integral=5.0, exact_tol=1e-14))
    rows.append(make_row(
        cid="romb_n3_cubic",
        func="romb",
        y=[0.0, 1.0, 8.0],
        dx=1.0,
        exact_integral=mp_poly_integral([0.0, 0.0, 0.0, 1.0], 0.0, 2.0),
        exact_tol=1e-14,
    ))
    x_r5 = [0.5 * t for t in range(5)]
    rows.append(make_row(
        cid="romb_n5_quintic",
        func="romb",
        y=[t ** 5 - 2.0 * t ** 3 + t for t in x_r5],
        dx=0.5,
        exact_integral=mp_poly_integral([0.0, 1.0, 0.0, -2.0, 0.0, 1.0], 0.0, 2.0),
        exact_tol=1e-13,
    ))
    x_r9 = [0.25 * t for t in range(9)]
    rows.append(make_row(
        cid="romb_n9_septic",
        func="romb",
        y=[t ** 7 - 3.0 * t ** 4 + 2.0 for t in x_r9],
        dx=0.25,
        exact_integral=mp_poly_integral([2.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 1.0], 0.0, 2.0),
        exact_tol=1e-12,
    ))
    rows.append(make_row(
        cid="romb_n17_linear",
        func="romb",
        y=[float(t) for t in range(17)],
        dx=1.0,
        exact_integral=128.0,
        exact_tol=1e-14,
    ))
    rows.append(make_row(
        cid="romb_n17_cos_gh3731",
        func="romb",
        y=[math.cos(0.2 * t) for t in range(17)],
        dx=1.0,
        exact_integral=mp_cos_scaled_integral(0.2, 0.0, 16.0),
        exact_tol=1e-8,
    ))
    x_r17_doc = np.arange(10.0, 14.25, 0.25)
    rows.append(make_row(
        cid="romb_n17_sin_pow25",
        func="romb",
        y=np.sin(np.power(x_r17_doc, 2.5)),
        dx=1.0,
    ))
    x_r33 = np.linspace(-1.0, 2.0, 33)
    rows.append(make_row(
        cid="romb_n33_exp",
        func="romb",
        y=np.exp(x_r33),
        dx=3.0 / 32.0,
        exact_integral=mp_exp_integral(-1.0, 2.0),
        exact_tol=1e-12,
    ))
    rows.append(make_row(
        cid="romb_neg_dx",
        func="romb",
        y=[1.0, 2.0, 5.0, 10.0, 17.0],
        dx=-0.5,
    ))

    return rows


def render(rows: list[dict[str, str]]) -> str:
    preamble = (
        reference_data.header(
            "scripts/gen_integrate_samples_reference.py",
            scipy=scipy.__version__,
            numpy=np.__version__,
            mpmath=mp.__version__,
            python=platform.python_version(),
            date=datetime.date.today(),
        )
        + f"# SciPy v1.16.3 commit {SCIPY_COMMIT}, scipy/integrate/_quadrature.py\n"
    )
    return reference_data.write_csv(None, HEADER, rows, preamble=preamble)


def tolerant_cell(atol: float, rtol: float, column: str):
    def compare(old: dict[str, str], new: dict[str, str]) -> float:
        left, right = old[column], new[column]
        if left == right:
            return 0.0
        if not left or not right:
            return math.inf
        xs, ys = left.split(";"), right.split(";")
        if len(xs) != len(ys):
            return math.inf
        worst = 0.0
        for a_text, b_text in zip(xs, ys):
            a, b = float(a_text), float(b_text)
            if math.isnan(a) and math.isnan(b):
                continue
            if a == b:
                continue
            if not (math.isfinite(a) and math.isfinite(b)):
                return math.inf
            worst = max(worst, abs(a - b) / (atol + rtol * max(abs(a), abs(b))))
        return worst

    return compare


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare regenerated reference values against the committed CSV without writing",
    )
    args = parser.parse_args()
    if (
        scipy.__version__ != SCIPY_VERSION
        or np.__version__ != NUMPY_VERSION
        or mp.__version__ != MPMATH_VERSION
    ):
        raise SystemExit(
            f"requires SciPy {SCIPY_VERSION}, NumPy {NUMPY_VERSION}, mpmath {MPMATH_VERSION}; "
            f"got {scipy.__version__}, {np.__version__}, {mp.__version__}"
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
        exact_columns = ["func", "spacing", "dx", "x", "initial", "exact_tol"]
        comparators = {
            column: (lambda old, new, column=column: 0.0 if old[column] == new[column] else math.inf)
            for column in exact_columns
        }
        comparators["y"] = tolerant_cell(1e-12, 1e-12, "y")
        comparators["scipy_result"] = tolerant_cell(1e-14, 1e-13, "scipy_result")
        comparators["exact_integral"] = tolerant_cell(1e-14, 1e-13, "exact_integral")
        failures = reference_data.check(
            old_rows,
            new_rows,
            comparators,
            1.0,
            {},
            labels={
                "y": "y (1e-12 abs + 1e-12 rel)",
                "scipy_result": "scipy_result (1e-14 abs + 1e-13 rel)",
                "exact_integral": "exact_integral (1e-14 abs + 1e-13 rel)",
            },
        )
        if failures:
            raise SystemExit(f"{DATA}: {failures} generated values exceed the reference tolerances")
        print(
            f"SciPy {scipy.__version__}, NumPy {np.__version__}, mpmath {mp.__version__}, "
            f"Python {platform.python_version()}"
        )
        print(
            f"OK: {len(rows)} cases; y within 1e-12 abs + 1e-12 rel, "
            f"scipy_result and exact_integral within 1e-14 abs + 1e-13 rel; "
            f"{DATA.relative_to(ROOT)}"
        )
        return 0

    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(generated)
    print(f"wrote {len(rows)} cases to {DATA.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
