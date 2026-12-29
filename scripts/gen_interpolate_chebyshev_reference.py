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
ND_FUNCTION_COLUMNS = [
    "id", "dtype", "a", "b", "degrees", "grid_coef_re", "grid_coef_im",
    "tail_val", "tail_grad", "points", "f_re", "f_im", "grad_re", "grad_im",
]
ND_NUMPY_COLUMNS = [
    "id", "ndim", "a", "b", "degrees", "coef", "points", "val", "grad",
]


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


def _nd_axis_nodes(lo, hi, n: int):
    """Chebyshev-Lobatto nodes on [lo, hi] in increasing order (matching chebyshev_lobatto_points)."""
    if n == 0:
        return [(lo + hi) / 2]
    out = []
    for j in range(n + 1):
        t = mp.sin(mp.pi * (2 * j - n) / (2 * n))
        out.append(lo * ((1 - t) / 2) + hi * ((1 + t) / 2))
    return out


def _nd_dct1_axis(data: list, shape: list[int], axis: int) -> list:
    """Apply 1D Lobatto values->coefficients DCT-I along `axis` of a row-major flat array."""
    n = shape[axis] - 1
    if n == 0:
        return list(data)
    cosines = [mp.cos(mp.pi * m / n) for m in range(2 * n)]
    outer = 1
    for s in shape[:axis]:
        outer *= s
    inner = 1
    for s in shape[axis + 1:]:
        inner *= s
    points = n + 1
    out = [mp.mpc(0)] * len(data)
    for o in range(outer):
        base = o * points * inner
        for i in range(inner):
            vals = [data[base + j * inner + i] for j in range(points)]
            vals[0] /= 2
            vals[n] /= 2
            for k in range(points):
                # T_k(t_j) with t_j = -cos(pi j / n) is cos(pi k (n - j) / n)
                c = 2 * mp.fsum(vals[j] * cosines[(k * (n - j)) % (2 * n)] for j in range(points)) / n
                if k == 0 or k == n:
                    c /= 2
                out[base + k * inner + i] = c
    return out


def interpolant_nd(f, lo_list, hi_list, degrees: list[int]) -> list:
    """Exact tensor-product Chebyshev coefficients on [a_1, b_1] x ... x [a_d, b_d], row-major."""
    axes = [_nd_axis_nodes(lo, hi, n) for lo, hi, n in zip(lo_list, hi_list, degrees)]
    shape = [n + 1 for n in degrees]
    total = 1
    for s in shape:
        total *= s
    values = []
    for flat in range(total):
        rem = flat
        coords = [None] * len(degrees)
        for ax in range(len(degrees) - 1, -1, -1):
            coords[ax] = axes[ax][rem % shape[ax]]
            rem //= shape[ax]
        values.append(f(coords))
    coeffs = values
    for ax in range(len(degrees)):
        coeffs = _nd_dct1_axis(coeffs, shape, ax)
    return coeffs


def _nd_query_points(a_list: list[float], b_list: list[float]) -> list[list[float]]:
    """Deterministic points on the box: corners, face centers, and interior points in binary64."""
    d = len(a_list)
    def at(ax: int, s: float) -> float:
        a, b = a_list[ax], b_list[ax]
        return min(max(a * (1.0 - s) + b * s, a), b)
    fracs = [0.0, 0.13, 0.37, 0.5, 0.71, 0.89, 1.0]
    pts = [
        [at(ax, 0.0) for ax in range(d)],
        [at(ax, 1.0) for ax in range(d)],
        [at(ax, 0.5) for ax in range(d)],
    ]
    for k in range(10):
        pts.append([at(ax, fracs[(k * (ax + 2) + ax) % len(fracs)]) for ax in range(d)])
    return pts


def nd_cases():
    """id, dtype, a, b, degrees, fine_degrees, f, grad."""
    big = mp.mpf(1e300)
    tiny = mp.mpf(2) ** 1000
    short = mp.mpf(2) ** 30
    return [
        (
            "2d_separable_real", "real", [-1.0, 0.5], [1.0, 2.5], [8, 10], [20, 22],
            lambda x: mp.exp(x[0]) * mp.cos(2 * x[1]),
            lambda x: [mp.exp(x[0]) * mp.cos(2 * x[1]), -2 * mp.exp(x[0]) * mp.sin(2 * x[1])],
        ),
        (
            "2d_nonseparable_real", "real", [-1.0, -0.5], [1.5, 1.0], [14, 16], [28, 30],
            lambda x: 1 / (1 + x[0] ** 2 + 2 * x[1] ** 2),
            lambda x: [
                -2 * x[0] / (1 + x[0] ** 2 + 2 * x[1] ** 2) ** 2,
                -4 * x[1] / (1 + x[0] ** 2 + 2 * x[1] ** 2) ** 2,
            ],
        ),
        (
            "2d_complex", "complex", [-0.8, -0.7], [0.9, 0.6], [10, 12], [22, 24],
            lambda x: mp.exp(mp.mpc(2, 3) * x[0] + mp.mpc(-1, 4) * x[1]) / (mp.mpf("2.5") + x[0] * x[1]),
            lambda x: [
                mp.exp(mp.mpc(2, 3) * x[0] + mp.mpc(-1, 4) * x[1])
                * (mp.mpc(2, 3) * (mp.mpf("2.5") + x[0] * x[1]) - x[1])
                / (mp.mpf("2.5") + x[0] * x[1]) ** 2,
                mp.exp(mp.mpc(2, 3) * x[0] + mp.mpc(-1, 4) * x[1])
                * (mp.mpc(-1, 4) * (mp.mpf("2.5") + x[0] * x[1]) - x[0])
                / (mp.mpf("2.5") + x[0] * x[1]) ** 2,
            ],
        ),
        (
            "3d_nonseparable_real", "real", [0.0, -1.0, 2.0], [1.2, 0.5, 4.0], [6, 7, 8], [14, 15, 16],
            lambda x: mp.sin(2 * x[0] + x[1] * x[2]) + mp.exp(mp.mpf("0.3") * x[0] - mp.mpf("0.5") * x[1] + mp.mpf("0.2") * x[2]),
            lambda x: [
                2 * mp.cos(2 * x[0] + x[1] * x[2]) + mp.mpf("0.3") * mp.exp(mp.mpf("0.3") * x[0] - mp.mpf("0.5") * x[1] + mp.mpf("0.2") * x[2]),
                x[2] * mp.cos(2 * x[0] + x[1] * x[2]) - mp.mpf("0.5") * mp.exp(mp.mpf("0.3") * x[0] - mp.mpf("0.5") * x[1] + mp.mpf("0.2") * x[2]),
                x[1] * mp.cos(2 * x[0] + x[1] * x[2]) + mp.mpf("0.2") * mp.exp(mp.mpf("0.3") * x[0] - mp.mpf("0.5") * x[1] + mp.mpf("0.2") * x[2]),
            ],
        ),
        (
            "2d_extreme_long_short", "real", [-1e300, 0.0], [1e300, 2.0 ** -1000], [8, 6], [18, 16],
            lambda x: mp.cos(2 * x[0] / big) * mp.exp(x[1] * tiny) + mp.sin(x[0] / big + x[1] * tiny),
            lambda x: [
                (-2 / big) * mp.sin(2 * x[0] / big) * mp.exp(x[1] * tiny) + (1 / big) * mp.cos(x[0] / big + x[1] * tiny),
                tiny * mp.cos(2 * x[0] / big) * mp.exp(x[1] * tiny) + tiny * mp.cos(x[0] / big + x[1] * tiny),
            ],
        ),
        (
            "2d_short_shifted", "real", [1.0, 100.0], [1.0 + 2.0 ** -30, 110.0], [6, 8], [16, 18],
            lambda x: mp.exp((x[0] - 1) * short) * mp.cos(mp.mpf("0.3") * (x[1] - 100)),
            lambda x: [
                short * mp.exp((x[0] - 1) * short) * mp.cos(mp.mpf("0.3") * (x[1] - 100)),
                -mp.mpf("0.3") * mp.exp((x[0] - 1) * short) * mp.sin(mp.mpf("0.3") * (x[1] - 100)),
            ],
        ),
        (
            "3d_complex_deg01", "complex", [1.0, -1.0, 0.0], [3.0, 1.0, 2.0], [0, 8, 1], [0, 18, 1],
            lambda x: mp.mpc(1, 2) * (3 + x[2]) * mp.exp(mp.mpc(0, 1) * x[1]),
            lambda x: [
                mp.mpc(0),
                mp.mpc(1, 2) * (3 + x[2]) * mp.mpc(0, 1) * mp.exp(mp.mpc(0, 1) * x[1]),
                mp.mpc(1, 2) * mp.exp(mp.mpc(0, 1) * x[1]),
            ],
        ),
    ]


def nd_function_row(case) -> dict[str, list]:
    name, dtype, a, b, degrees, fine_degrees, f, grad = case
    lo = [mp.mpf(v) for v in a]
    hi = [mp.mpf(v) for v in b]
    grid_coef = interpolant_nd(f, lo, hi, degrees)
    fine_coef = interpolant_nd(f, lo, hi, fine_degrees)
    fine_shape = [n + 1 for n in fine_degrees]
    d = len(degrees)
    tail_val = mp.mpf(0)
    tail_grad = [mp.mpf(0)] * d
    for flat, c in enumerate(fine_coef):
        rem = flat
        idx = [0] * d
        for ax in range(d - 1, -1, -1):
            idx[ax] = rem % fine_shape[ax]
            rem //= fine_shape[ax]
        if any(idx[ax] > degrees[ax] for ax in range(d)):
            mag = abs(c)
            tail_val += mag
            for ax in range(d):
                tail_grad[ax] += mag * (idx[ax] ** 2)
    pts = _nd_query_points(a, b)
    f_vals = [f([mp.mpf(v) for v in p]) for p in pts]
    g_vals = []
    for p in pts:
        g_vals.extend(grad([mp.mpf(v) for v in p]))
    return {
        "id": name, "dtype": dtype, "a": a, "b": b, "degrees": degrees,
        "grid_coef": grid_coef,
        "tail_val": [tail_val],
        "tail_grad": tail_grad,
        "points": [v for p in pts for v in p],
        "f": f_vals,
        "grad": g_vals,
    }


def nd_function_rows() -> list[dict[str, object]]:
    runs = []
    for digits in DIGITS:
        mp.mp.dps = digits
        runs.append([nd_function_row(case) for case in nd_cases()])
    rows = []
    for low, high in zip(*runs):
        row = {
            "id": high["id"],
            "dtype": high["dtype"],
            "a": high["a"],
            "b": high["b"],
            "degrees": ";".join(str(d) for d in high["degrees"]),
            "points": high["points"],
        }
        for key in ("grid_coef", "f", "grad"):
            agree(f"nd.{high['id']}.{key}", low[key], high[key])
            row[f"{key}_re"] = [float(mp.re(v)) for v in high[key]]
            row[f"{key}_im"] = [float(mp.im(v)) for v in high[key]]
        for key in ("tail_val", "tail_grad"):
            # tail sums can be 0 for exact low-degree axes
            scale = max((abs(v) for v in high[key]), default=mp.mpf(0))
            if scale > 0:
                agree(f"nd.{high['id']}.{key}", low[key], high[key])
            row[key] = [float(v) for v in high[key]]
        rows.append(row)
    return rows


def nd_numpy_rows() -> list[dict[str, object]]:
    """NumPy chebval2d / chebval3d / chebder parity cases."""
    # 2D on [-1, 1]^2
    c2 = np.array([
        [1.0, -0.5, 0.25, 0.125],
        [0.3, 0.7, -0.2, 0.05],
        [-0.4, 0.1, 0.6, -0.15],
    ])
    pts2 = np.array([[-1.0, -1.0], [-0.4, 0.7], [0.0, 0.0], [0.25, -0.8], [1.0, 1.0]])
    val2 = npc.chebval2d(pts2[:, 0], pts2[:, 1], c2)
    dc2_dx = npc.chebder(c2, axis=0)
    dc2_dy = npc.chebder(c2, axis=1)
    grad2 = np.column_stack([
        npc.chebval2d(pts2[:, 0], pts2[:, 1], dc2_dx),
        npc.chebval2d(pts2[:, 0], pts2[:, 1], dc2_dy),
    ])

    # 3D on [-1, 1]^3
    rng_vals = np.cos(np.arange(2 * 3 * 4) * 1.1 + 0.2).reshape((2, 3, 4)) * 0.5
    pts3 = np.array([
        [-1.0, 1.0, -1.0],
        [-0.3, 0.4, 0.8],
        [0.0, 0.0, 0.0],
        [0.6, -0.7, 0.2],
        [1.0, -1.0, 1.0],
    ])
    val3 = npc.chebval3d(pts3[:, 0], pts3[:, 1], pts3[:, 2], rng_vals)
    dc3_dx = npc.chebder(rng_vals, axis=0)
    dc3_dy = npc.chebder(rng_vals, axis=1)
    dc3_dz = npc.chebder(rng_vals, axis=2)
    grad3 = np.column_stack([
        npc.chebval3d(pts3[:, 0], pts3[:, 1], pts3[:, 2], dc3_dx),
        npc.chebval3d(pts3[:, 0], pts3[:, 1], pts3[:, 2], dc3_dy),
        npc.chebval3d(pts3[:, 0], pts3[:, 1], pts3[:, 2], dc3_dz),
    ])

    # 2D on shifted box [0.5, 2.5] x [-3.0, 1.0] (scaled derivative 2 / (b - a))
    a2s, b2s = [0.5, -3.0], [2.5, 1.0]
    pts2s = np.array([[0.5, -3.0], [1.0, -1.0], [2.0, 0.5], [2.5, 1.0]])
    t2s = np.column_stack([
        (2.0 * pts2s[:, 0] - (a2s[0] + b2s[0])) / (b2s[0] - a2s[0]),
        (2.0 * pts2s[:, 1] - (a2s[1] + b2s[1])) / (b2s[1] - a2s[1]),
    ])
    val2s = npc.chebval2d(t2s[:, 0], t2s[:, 1], c2)
    grad2s = np.column_stack([
        npc.chebval2d(t2s[:, 0], t2s[:, 1], dc2_dx) * (2.0 / (b2s[0] - a2s[0])),
        npc.chebval2d(t2s[:, 0], t2s[:, 1], dc2_dy) * (2.0 / (b2s[1] - a2s[1])),
    ])

    return [
        {
            "id": "2d_unit", "ndim": 2, "a": [-1.0, -1.0], "b": [1.0, 1.0],
            "degrees": ";".join(str(s - 1) for s in c2.shape),
            "coef": c2.ravel(), "points": pts2.ravel(), "val": val2, "grad": grad2.ravel(),
        },
        {
            "id": "3d_unit", "ndim": 3, "a": [-1.0, -1.0, -1.0], "b": [1.0, 1.0, 1.0],
            "degrees": ";".join(str(s - 1) for s in rng_vals.shape),
            "coef": rng_vals.ravel(), "points": pts3.ravel(), "val": val3, "grad": grad3.ravel(),
        },
        {
            "id": "2d_shifted", "ndim": 2, "a": a2s, "b": b2s,
            "degrees": ";".join(str(s - 1) for s in c2.shape),
            "coef": c2.ravel(), "points": pts2s.ravel(), "val": val2s, "grad": grad2s.ravel(),
        },
    ]


def render() -> dict[str, str]:
    python = platform.python_version()
    exact = reference_data.header(SCRIPT, mpmath=mp.__version__, python=python)
    np_header = reference_data.header(SCRIPT, numpy=np.__version__, python=python)
    return {
        "functions.csv": reference_data.write_csv(None, FUNCTION_COLUMNS, function_rows(), preamble=exact),
        "roots.csv": reference_data.write_csv(None, ROOT_COLUMNS, root_rows(), preamble=exact),
        "numpy.csv": reference_data.write_csv(None, NUMPY_COLUMNS, numpy_rows(), preamble=np_header),
        "nd_functions.csv": reference_data.write_csv(None, ND_FUNCTION_COLUMNS, nd_function_rows(), preamble=exact),
        "nd_numpy.csv": reference_data.write_csv(None, ND_NUMPY_COLUMNS, nd_numpy_rows(), preamble=np_header),
    }


def same(file: str, column: str, old: str, new: str) -> bool:
    """mpmath cells are deterministic; NumPy cells may differ by rounding."""
    if old == new:
        return True
    if file not in ("numpy.csv", "nd_numpy.csv") or column in ("id", "interp_degree", "ndim", "degrees"):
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
