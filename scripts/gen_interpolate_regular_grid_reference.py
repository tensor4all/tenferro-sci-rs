# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5", "mpmath==1.3.0"]
# ///
"""Generate and check the regular-grid interpolation references.

Run from the repository root:

    uv run scripts/gen_interpolate_regular_grid_reference.py
    uv run scripts/gen_interpolate_regular_grid_reference.py --check

SciPy parity targets v1.16.3 at commit b9105ccc2237f57acb1060202cd77f6dd264fb34,
`scipy/interpolate/_rgi.py`, `_rgi_cython.pyx` and `_ndbspline.py`, with the
spline cases modelled on `scipy/interpolate/tests/test_rgi.py`. Mathematical
references are computed independently with mpmath at 192 and 384 bits; both
precisions must round to the same binary64 value. Inputs are explicit constants
or come from Python's `random.Random` with a fixed seed, so generation does not
depend on NumPy's platform-dependent transcendental functions.

`cases.csv` holds the linear, nearest and slinear value cases, `spline.csv` the
spline methods (`cubic`, `quintic`, `pchip`, `cubic_legacy`, `quintic_legacy`)
and the derivatives. The bounds in `spline.csv` are computed here from the
problem, not from measured errors; see the fixture README.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import itertools
import math
import random
import re
import warnings
import sys
from dataclasses import dataclass
from pathlib import Path

import mpmath
import numpy as np
import scipy
import scipy.sparse.linalg
from scipy.interpolate import RegularGridInterpolator, interpn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates/tsci-interpolate/tests/data/regular_grid/cases.csv"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
SCIPY_VERSION = "1.16.3"
NUMPY_VERSION = "2.3.5"
MPMATH_VERSION = "1.3.0"

COLUMNS = [
    "id",
    "api",
    "method",
    "bounds_error",
    "fill_value",
    "axes",
    "values_shape",
    "values",
    "xi",
    "scipy",
    "mpmath",
]


@dataclass(frozen=True)
class Case:
    id: str
    api: str
    method: str
    axes: tuple[tuple[float, ...], ...]
    values_shape: tuple[int, ...]
    values: tuple[float, ...]
    xi: tuple[tuple[float, ...], ...]
    fill_value: float | None = None
    bounds_error: bool = False


def build() -> list[Case]:
    return [
        Case(
            "linear_1d_batch_components",
            "rgi",
            "linear",
            ((0.0, 1.0, 3.0),),
            (3, 2),
            (0.0, 0.0, 1.0, 2.0, 9.0, 18.0),
            ((0.0,), (0.5,), (1.0,), (2.0,), (3.0,)),
        ),
        Case(
            "linear_1d_extrapolate",
            "interpn",
            "linear",
            ((0.0, 1.0, 3.0),),
            (3,),
            (0.0, 1.0, 9.0),
            ((-1.0,), (0.5,), (4.0,)),
        ),
        Case(
            "linear_1d_nan_fill",
            "rgi",
            "linear",
            ((0.0, 1.0, 3.0),),
            (3,),
            (0.0, 1.0, 9.0),
            ((-1.0,), (0.5,), (4.0,)),
            fill_value=math.nan,
        ),
        Case(
            "nearest_1d_midpoint",
            "interpn",
            "nearest",
            ((0.0, 1.0, 3.0),),
            (3,),
            (10.0, 20.0, 30.0),
            ((0.5,), (2.0,), (2.5,), (-1.0,), (4.0,)),
        ),
        Case(
            "linear_2d_descending_components",
            "rgi",
            "linear",
            ((2.0, 0.0), (3.0, 1.0, 0.0)),
            (2, 3, 2),
            (
                11.0, 1.0, 7.0, 3.0, 5.0, 4.0,
                7.0, 4.0, 3.0, 2.0, 1.0, 0.0,
            ),
            ((2.0, 3.0), (1.0, 2.0), (0.0, 1.0), (1.25, 0.5)),
        ),
        Case(
            "slinear_2d_descending_components",
            "interpn",
            "slinear",
            ((2.0, 0.0), (3.0, 1.0, 0.0)),
            (2, 3, 2),
            (
                11.0, 1.0, 7.0, 3.0, 5.0, 4.0,
                7.0, 4.0, 3.0, 2.0, 1.0, 0.0,
            ),
            ((2.0, 3.0), (1.0, 2.0), (0.0, 1.0), (1.25, 0.5)),
        ),
        Case(
            "linear_3d_nonuniform",
            "rgi",
            "linear",
            ((-1.0, 0.0, 2.0), (0.0, 2.0), (3.0, 4.0)),
            (3, 2, 2),
            (
                9.0, 10.0, 6.0, 7.0,
                8.0, 9.0, 5.0, 6.0,
                13.0, 14.0, 9.0, 10.0,
            ),
            ((-1.0, 0.0, 3.0), (0.5, 1.0, 3.5), (2.0, 2.0, 4.0)),
        ),
        Case(
            "linear_4d_grid_lines",
            "interpn",
            "linear",
            ((0.0, 1.0), (2.0, 0.0), (-1.0, 1.0), (0.0, 2.0, 3.0)),
            (2, 2, 2, 3),
            (
                0.0, 1.0, 2.0, 2.0, 3.0, 4.0,
                3.0, 4.0, 5.0, 5.0, 6.0, 7.0,
                1.0, 2.0, 3.0, 3.0, 4.0, 5.0,
                4.0, 5.0, 6.0, 6.0, 7.0, 8.0,
            ),
            ((0.0, 2.0, -1.0, 0.0), (0.5, 1.0, 0.0, 1.0), (1.0, 0.0, 1.0, 3.0)),
        ),
        Case(
            "linear_singleton_axis",
            "rgi",
            "linear",
            ((3.0,),),
            (1,),
            (7.0,),
            ((3.0,), (2.0,), (4.0,)),
        ),
        Case(
            "nearest_singleton_axis",
            "interpn",
            "nearest",
            ((3.0,),),
            (1,),
            (7.0,),
            ((3.0,), (2.0,), (4.0,)),
        ),
        Case(
            "linear_descending_nonfinite_queries",
            "rgi",
            "linear",
            ((3.0, 1.0),),
            (2,),
            (3.0, 1.0),
            ((2.0,), (math.inf,), (-math.inf,), (math.nan,)),
        ),
        Case(
            "nearest_descending_nonfinite_queries",
            "interpn",
            "nearest",
            ((3.0, 1.0),),
            (2,),
            (3.0, 1.0),
            ((2.0,), (math.inf,), (-math.inf,), (math.nan,)),
        ),
        Case(
            "slinear_descending_nonfinite_queries",
            "rgi",
            "slinear",
            ((3.0, 1.0),),
            (2,),
            (3.0, 1.0),
            ((2.0,), (math.inf,), (-math.inf,), (math.nan,)),
        ),
    ]


def float_cell(value: float) -> str:
    value = float(value)
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return repr(value)


def vector_cell(values) -> str:
    return ";".join(float_cell(x) for x in values)


def nested_cell(values) -> str:
    return "|".join(vector_cell(row) for row in values)


def scipy_values(case: Case) -> list[float]:
    values = np.asarray(case.values, dtype=np.float64).reshape(case.values_shape)
    points = tuple(np.asarray(axis, dtype=np.float64) for axis in case.axes)
    xi = np.asarray(case.xi, dtype=np.float64)
    kwargs = {
        "method": case.method,
        "bounds_error": case.bounds_error,
        "fill_value": case.fill_value,
    }
    # Non-finite query fixtures intentionally exercise the documented NaN
    # result, whose arithmetic can trigger NumPy's invalid-operation warning.
    with np.errstate(invalid="ignore"):
        if case.api == "rgi":
            result = RegularGridInterpolator(points, values, **kwargs)(xi)
        else:
            result = interpn(points, values, xi, **kwargs)
    return [float(x) for x in np.ravel(result)]


def mp_linear_one(case: Case, point: tuple[float, ...], precision: int) -> list[mpmath.mpf]:
    with mpmath.workprec(precision):
        coords = [mpmath.mpf(x) for x in point]
        axes = [[mpmath.mpf(x) for x in axis] for axis in case.axes]
        values = [mpmath.mpf(x) for x in case.values]
        ndim = len(axes)
        tail_count = math.prod(case.values_shape[ndim:])
        strides = [math.prod(case.values_shape[i + 1 :]) for i in range(ndim)]
        lower = []
        fractions = []
        for axis, x in zip(axes, coords):
            if len(axis) == 1:
                lower.append(0)
                fractions.append(mpmath.mpf("0"))
                continue
            ascending = axis[0] < axis[-1]
            if ascending:
                if x <= axis[0]:
                    i = 0
                elif x >= axis[-1]:
                    i = len(axis) - 2
                else:
                    i = next(i for i in range(len(axis) - 1) if axis[i] <= x < axis[i + 1])
            else:
                if x >= axis[0]:
                    i = 0
                elif x <= axis[-1]:
                    i = len(axis) - 2
                else:
                    i = next(i for i in range(len(axis) - 1) if axis[i] >= x > axis[i + 1])
            lower.append(i)
            fractions.append((x - axis[i]) / (axis[i + 1] - axis[i]))

        result = [mpmath.mpf("0") for _ in range(tail_count)]
        active_axes = [i for i, axis in enumerate(axes) if len(axis) > 1]
        for bits in itertools.product((0, 1), repeat=len(active_axes)):
            offset = 0
            weight = mpmath.mpf("1")
            for active_index, bit in enumerate(bits):
                i = active_axes[active_index]
                fraction = fractions[i]
                offset += (lower[i] + bit) * strides[i]
                weight *= fraction if bit else 1 - fraction
            for component in range(tail_count):
                result[component] += values[offset + component] * weight
        return result


def mp_nearest_one(case: Case, point: tuple[float, ...], precision: int) -> list[mpmath.mpf]:
    with mpmath.workprec(precision):
        axes = [[mpmath.mpf(x) for x in axis] for axis in case.axes]
        coords = [mpmath.mpf(x) for x in point]
        ndim = len(axes)
        tail_count = math.prod(case.values_shape[ndim:])
        strides = [math.prod(case.values_shape[i + 1 :]) for i in range(ndim)]
        offset = 0
        for axis, x, stride in zip(axes, coords, strides):
            if x == mpmath.inf:
                i = max(range(len(axis)), key=lambda j: axis[j])
            elif x == -mpmath.inf:
                i = min(range(len(axis)), key=lambda j: axis[j])
            else:
                i = min(range(len(axis)), key=lambda j: (abs(axis[j] - x), axis[j]))
            offset += i * stride
        values = [mpmath.mpf(x) for x in case.values]
        return values[offset : offset + tail_count]


def mpmath_values(case: Case) -> list[float]:
    expected: list[float] = []
    ndim = len(case.axes)
    tail_count = math.prod(case.values_shape[ndim:])
    for point in case.xi:
        has_nan = any(math.isnan(x) for x in point)
        outside = any(
            x < min(axis) or x > max(axis)
            for axis, x in zip(case.axes, point)
            if not math.isnan(x)
        )
        if case.fill_value is not None and outside and not has_nan:
            expected.extend([float(case.fill_value)] * tail_count)
            continue
        if has_nan:
            expected.extend([math.nan] * tail_count)
            continue
        if any(math.isinf(x) for x in point) and case.method != "nearest":
            expected.extend([math.nan] * tail_count)
            continue
        evaluator = mp_nearest_one if case.method == "nearest" else mp_linear_one
        low = evaluator(case, point, 192)
        high = evaluator(case, point, 384)
        rounded_low = [float(x) for x in low]
        rounded_high = [float(x) for x in high]
        if rounded_low != rounded_high:
            raise AssertionError(f"{case.id}: mpmath 192- and 384-bit references disagree at {point}")
        expected.extend(rounded_high)
    return expected


def generate() -> str:
    if scipy.__version__ != SCIPY_VERSION:
        raise RuntimeError(f"need SciPy {SCIPY_VERSION}, got {scipy.__version__}")
    if np.__version__ != NUMPY_VERSION:
        raise RuntimeError(f"need NumPy {NUMPY_VERSION}, got {np.__version__}")
    if mpmath.__version__ != MPMATH_VERSION:
        raise RuntimeError(f"need mpmath {MPMATH_VERSION}, got {mpmath.__version__}")
    today = datetime.date.today().isoformat()
    rows = []
    for case in build():
        scipy_result = scipy_values(case)
        mp_result = mpmath_values(case)
        if len(scipy_result) != len(mp_result):
            raise AssertionError(f"{case.id}: SciPy and mpmath result lengths differ")
        rows.append(
            [
                case.id,
                case.api,
                case.method,
                str(case.bounds_error).lower(),
                "none" if case.fill_value is None else float_cell(case.fill_value),
                nested_cell(case.axes),
                vector_cell(case.values_shape),
                vector_cell(case.values),
                nested_cell(case.xi),
                vector_cell(scipy_result),
                vector_cell(mp_result),
            ]
        )

    from io import StringIO

    out = StringIO()
    out.write("# SciPy 1.16.3; commit " + SCIPY_COMMIT + "; NumPy 2.3.5; mpmath 1.3.0\n")
    out.write(f"# Generated: {today}; mathematical references agree at 192 and 384 bits\n")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(rows)
    return out.getvalue()


def without_date(text: str) -> str:
    return re.sub(r"(?m)^# Generated: .*?$", "# Generated: <date>; mathematical references agree at 192 and 384 bits", text)


# SciPy's results can differ in the last bit between CPUs (NumPy dispatches
# SIMD reductions by instruction set), so its column is compared numerically,
# with the tolerance of gen_interpolate_barycentric_reference.py. Every other
# column, including the mpmath references, must match exactly.
SCIPY_TOL = 2e-13
SCIPY_ABS = 2e-14


def scipy_cell_matches(old: str, new: str) -> bool:
    a, b = old.split(";"), new.split(";")
    if len(a) != len(b):
        return False
    for x, y in zip(map(float, a), map(float, b)):
        if math.isnan(x) or math.isnan(y) or math.isinf(x) or math.isinf(y):
            if not (x == y or (math.isnan(x) and math.isnan(y))):
                return False
        elif abs(x - y) > SCIPY_TOL * max(abs(x), abs(y), SCIPY_ABS):
            return False
    return True


def differences(current: str, generated: str) -> list[str]:
    old = without_date(current).splitlines()
    new = without_date(generated).splitlines()
    if len(old) != len(new):
        return [f"{len(old)} lines committed, {len(new)} regenerated"]
    scipy_column = COLUMNS.index("scipy")
    problems = []
    for old_line, new_line in zip(old, new):
        if old_line == new_line:
            continue
        a, b = old_line.split(","), new_line.split(",")
        if old_line.startswith("#") or len(a) != len(COLUMNS) or len(a) != len(b):
            problems.append(f"line differs: {old_line!r} != {new_line!r}")
            continue
        for column, (x, y) in enumerate(zip(a, b)):
            if x == y or (column == scipy_column and scipy_cell_matches(x, y)):
                continue
            problems.append(f"{a[0]}: {COLUMNS[column]} differs: {x} != {y}")
    return problems


# Spline methods and derivatives.
SPLINE_DATA = DATA.with_name("spline.csv")
DEGREE = {"slinear": 1, "cubic": 3, "quintic": 5, "pchip": 3, "cubic_legacy": 3, "quintic_legacy": 5}
# SciPy solves the collocation system of these methods; the others are recursive along the axes.
NDBSPL = ("slinear", "cubic", "quintic")
EPS = 2.0**-52
# The rounding bound is the componentwise backward-error bound of a stable solve and evaluation: with the value written as
# w^T c and A c = y, a backward error |dA| <= g eps |A| changes it by at most g eps |A^-T w|^T |A| |c|. (B-spline
# collocation matrices are totally positive, so elimination is componentwise backward stable.) On a tensor grid one such
# error arises per axis, and |A_d|^T |A_d^-T w_d| >= |w_d| bounds the factor of every other axis, giving
#     ROUNDING * eps * ndim * sum |c| prod_d (|A_d|^T |A_d^-T w_d|).
ROUNDING = 16
# SciPy's default solver is gcrotmk, which stops at ||r||_2 <= max(rtol ||b||_2, atol): rtol = 1e-5 is gcrotmk's
# default and atol = 1e-6 is what `make_ndbspl` passes.
GCROTMK_RTOL = 1e-5
GCROTMK_ATOL = 1e-6

SPLINE_COLUMNS = [
    "id",
    "api",
    "method",
    "bounds_error",
    "fill_value",
    "axes",
    "values_shape",
    "values",
    "values_im",
    "xi",
    "nu",
    "scipy",
    "scipy_default",
    "mpmath",
    "rounding",
    "default_bound",
]


@dataclass(frozen=True)
class SplineCase:
    id: str
    method: str
    axes: tuple[tuple[float, ...], ...]
    values_shape: tuple[int, ...]
    values: tuple[float, ...]
    xi: tuple[tuple[float, ...], ...]
    values_im: tuple[float, ...] = ()
    nu: tuple[int, ...] = ()
    fill_value: float | None = None
    api: str = "rgi"
    bounds_error: bool = False


def random_values(seed: int, count: int) -> tuple[float, ...]:
    rng = random.Random(seed)
    return tuple(rng.randrange(-160, 161) / 16 for _ in range(count))


def build_splines() -> list[SplineCase]:
    cases: list[SplineCase] = []
    value_methods = ("cubic", "quintic", "pchip", "cubic_legacy", "quintic_legacy")

    # 1-D, uneven spacing: nodes, interior points, both ends, extrapolation, fill and non-finite queries.
    x = (-2.0, -1.5, -0.25, 0.0, 1.0, 2.75, 3.0, 5.0)
    y = random_values(1, len(x))
    q = tuple((v,) for v in (-2.0, -1.75, -0.25, 0.5, 2.0, 2.875, 4.5, 5.0, -3.0, 6.5))
    for method in value_methods:
        cases.append(SplineCase(f"{method}_1d_uneven", method, (x,), (len(x),), y, q))
        nonfinite = ((math.nan,), (math.inf,), (-math.inf,), (-2.5,), (0.5,), (7.0,))
        cases.append(SplineCase(f"{method}_1d_fill", method, (x,), (len(x),), y, nonfinite, fill_value=7.5))
        cases.append(SplineCase(f"{method}_1d_nonfinite", method, (x,), (len(x),), y, ((math.nan,),)))

    # Spacing ratio 100.
    wide = (0.0, 0.015625, 0.03125, 1.59375, 3.15625, 3.171875, 3.1875)
    for method in value_methods:
        cases.append(
            SplineCase(
                f"{method}_1d_wide_ratio", method, (wide,), (len(wide),), random_values(2, len(wide)),
                ((0.0078125,), (0.8125,), (2.0,), (3.1796875,)),
            )
        )

    # 2-D, different uneven axes, one descending, two value components.
    ax = (4.0, 3.5, 2.0, 1.75, 1.0, -0.5, -1.0)
    ay = (0.0, 0.25, 1.0, 2.5, 3.0, 4.5, 5.0, 7.0)
    v = random_values(3, len(ax) * len(ay) * 2)
    q2 = (
        (4.0, 0.0), (-1.0, 7.0), (3.0, 0.625), (1.875, 3.75), (0.0, 5.5), (2.0, 2.5), (5.0, 8.0), (-2.0, 3.0),
    )
    for method in value_methods:
        cases.append(SplineCase(f"{method}_2d_descending", method, (ax, ay), (len(ax), len(ay), 2), v, q2))
        cases.append(
            SplineCase(f"{method}_2d_fill", method, (ax, ay), (len(ax), len(ay), 2), v, q2[-4:], fill_value=-3.0)
        )

    # Derivatives (SciPy's `nu`), orders up to k + 1; SciPy 1.16.3 aborts the process from k + 2.
    orders = {
        "slinear": ((1, 0), (0, 1), (1, 1), (2, 0)),
        "cubic": ((1, 0), (0, 1), (1, 1), (2, 0), (3, 2), (4, 0)),
        "quintic": ((1, 0), (0, 1), (2, 1), (4, 0), (5, 0), (6, 0)),
    }
    for method, nus in orders.items():
        for nu in nus:
            cases.append(
                SplineCase(
                    f"{method}_2d_nu{nu[0]}{nu[1]}", method, (ax, ay), (len(ax), len(ay), 2), v,
                    ((3.0, 0.625), (1.875, 3.75), (2.0, 2.5), (5.0, 8.0)), nu=nu,
                )
            )
    cases.append(
        SplineCase(
            "cubic_2d_nu_fill", "cubic", (ax, ay), (len(ax), len(ay), 2), v,
            ((3.0, 0.625), (5.0, 8.0), (math.nan, 1.0)), nu=(1, 0), fill_value=2.5,
        )
    )

    # 3-D.
    a3 = ((0.0, 0.5, 1.5, 2.0, 3.5, 4.0), (-1.0, 0.0, 0.25, 1.0, 2.0, 2.5, 4.0), (6.0, 5.0, 3.0, 2.5, 1.0, 0.0))
    shape = tuple(len(axis) for axis in a3)
    v3 = random_values(4, math.prod(shape))
    q3 = ((0.25, 0.5, 4.0), (3.75, 3.0, 0.5), (1.5, 0.25, 2.5), (4.5, -1.5, 6.5))
    for method in value_methods:
        cases.append(SplineCase(f"{method}_3d", method, a3, shape, v3, q3))
    for method in ("cubic", "quintic"):
        cases.append(SplineCase(f"{method}_3d_nu101", method, a3, shape, v3, q3, nu=(1, 0, 1)))

    # test_rgi.py, test_complex: 4-D, 7 points per axis, complex values.
    a7 = tuple(0.5 * i for i in range(7))
    s43 = tuple(
        a7[i] + 10 * a7[j] + 100 * a7[k] + 1000 * a7[m]
        for i, j, k, m in itertools.product(range(7), repeat=4)
    )
    q4 = ((0.1, 0.1, 1.0, 0.9), (0.2, 0.1, 0.45, 0.8), (0.5, 0.5, 0.5, 0.5))
    for method in ("cubic", "quintic", "cubic_legacy"):
        cases.append(
            SplineCase(
                f"{method}_4d_complex", method, (a7,) * 4, (7,) * 4, s43, q4,
                values_im=tuple(-2 * value for value in s43),
            )
        )
    # The other 4-D methods on rough data.
    a4 = ((0.0, 1.0, 1.5, 3.0, 3.5, 4.0), (0.0, 0.5, 2.0, 3.0, 4.0, 5.0),
          (5.0, 4.0, 2.0, 1.5, 1.0, 0.0), (0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
    v4 = random_values(5, 6**4)
    q4b = ((0.5, 0.25, 4.5, 2.5), (3.25, 4.5, 0.5, 0.0))
    for method in ("pchip", "quintic_legacy"):
        cases.append(SplineCase(f"{method}_4d", method, a4, (6,) * 4, v4, q4b))

    # test_rgi.py, test_derivatives: 4-D slinear gradients.
    a_half = (0.0, 0.5, 1.0)
    s4 = tuple(
        a_half[i] + 10 * a_half[j] + 100 * a_half[k] + 1000 * a_half[m]
        for i, j, k, m in itertools.product(range(3), repeat=4)
    )
    for nu in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 1, 1, 0)):
        cases.append(
            SplineCase(f"slinear_4d_nu{''.join(map(str, nu))}", "slinear", (a_half,) * 4, (3,) * 4, s4, q4, nu=nu)
        )

    # test_rgi.py, TestInterpN: `_sample_2d_data`, also out of bounds and complex.
    xs = (0.5, 2.0, 3.0, 4.0, 5.5, 6.0)
    z = tuple(
        float(value)
        for row in ("121211", "121211", "123211", "122211", "121211", "122211")
        for value in row
    )
    inside = ((1.0, 1.0), (2.3, 3.3), (5.3, 1.2), (0.5, 4.0), (3.3, 5.0), (1.2, 1.0), (3.0, 3.0))
    outside = ((1.0, 1.0), (2.3, 3.3), (6.3, 1.2), (0.5, -4.0), (3.3, 5.0))
    for method in value_methods:
        cases.append(SplineCase(f"{method}_interpn_2d", method, (xs, xs), (6, 6), z, inside, api="interpn"))
        cases.append(
            SplineCase(
                f"{method}_interpn_2d_outofbounds", method, (xs, xs), (6, 6), z, outside, api="interpn",
                fill_value=999.99,
            )
        )
        cases.append(
            SplineCase(
                f"{method}_interpn_2d_extrapolate", method, (xs, xs), (6, 6), z, outside, api="interpn",
            )
        )
    for method in ("cubic", "quintic", "cubic_legacy", "quintic_legacy"):
        cases.append(
            SplineCase(
                f"{method}_interpn_2d_complex", method, (xs, xs), (6, 6), z, inside, api="interpn",
                values_im=tuple(-2 * value for value in z),
            )
        )

    # test_rgi.py, test_cubic_vs_pchip.
    a1234 = (1.0, 2.0, 3.0, 4.0)
    x4y4 = tuple(float(i**4 * j**4) for i in a1234 for j in a1234)
    for method in ("cubic", "pchip"):
        cases.append(SplineCase(f"{method}_x4y4", method, (a1234, a1234), (4, 4), x4y4, ((1.5, 2.0),)))
    return cases


def not_a_knot(x: list, k: int) -> list:
    half = (k + 1) // 2
    return [x[0]] * (k + 1) + x[half : len(x) - half] + [x[-1]] * (k + 1)


def basis(t: list, k: int, x, nu: int) -> list:
    """All `len(t) - k - 1` B-splines (or derivatives) at x, continued polynomially from the end intervals."""
    n = len(t) - k - 1
    if nu > k:
        return [mpmath.mpf(0)] * n
    interval = k
    while interval < n - 1 and t[interval + 1] <= x:
        interval += 1
    cache: dict = {}

    def value(i: int, degree: int, order: int):
        key = (i, degree, order)
        if key not in cache:
            if degree == 0:
                cache[key] = mpmath.mpf(1 if i == interval else 0)
            else:
                left = t[i + degree] - t[i]
                right = t[i + degree + 1] - t[i + 1]
                total = mpmath.mpf(0)
                if order == 0:
                    if left:
                        total += (x - t[i]) / left * value(i, degree - 1, 0)
                    if right:
                        total += (t[i + degree + 1] - x) / right * value(i + 1, degree - 1, 0)
                else:
                    if left:
                        total += degree * value(i, degree - 1, order - 1) / left
                    if right:
                        total -= degree * value(i + 1, degree - 1, order - 1) / right
                cache[key] = total
        return cache[key]

    return [value(i, k, nu) for i in range(n)]


def contract_leading(data: list, weights: list) -> list:
    """Contract the leading axis of a row-major array with a weight vector."""
    n = len(weights)
    rest = len(data) // n
    return [mpmath.fsum(weights[i] * data[i * rest + r] for i in range(n)) for r in range(rest)]


def mode_product(data: list, shape: list, axis: int, matrix) -> list:
    """Apply a square matrix to one axis of a row-major array."""
    n = shape[axis]
    inner = math.prod(shape[axis + 1 :])
    outer = math.prod(shape[:axis])
    out = [None] * len(data)
    for o in range(outer):
        for i in range(n):
            row = [matrix[i, j] for j in range(n)]
            for r in range(inner):
                out[(o * n + i) * inner + r] = mpmath.fsum(row[j] * data[(o * n + j) * inner + r] for j in range(n))
    return out


def pchip_slopes(x: list, y: list) -> list:
    h = [b - a for a, b in zip(x, x[1:])]
    m = [(b - a) / w for a, b, w in zip(y, y[1:], h)]

    def sign(v):
        return (v > 0) - (v < 0)

    def end(h0, h1, m0, m1):
        d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if sign(d) != sign(m0):
            return mpmath.mpf(0)
        if sign(m0) != sign(m1) and abs(d) > 3 * abs(m0):
            return 3 * m0
        return d

    d = [end(h[0], h[1], m[0], m[1])]
    for i in range(1, len(x) - 1):
        if sign(m[i - 1]) != sign(m[i]) or m[i - 1] == 0 or m[i] == 0:
            d.append(mpmath.mpf(0))
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            d.append((w1 + w2) / (w1 / m[i - 1] + w2 / m[i]))
    d.append(end(h[-1], h[-2], m[-1], m[-2]))
    return d


def pchip_one(x: list, y: list, q):
    d = pchip_slopes(x, y)
    i = 0
    while i < len(x) - 2 and x[i + 1] <= q:
        i += 1
    h = x[i + 1] - x[i]
    s = (q - x[i]) / h
    return (
        (2 * s**3 - 3 * s**2 + 1) * y[i]
        + (s**3 - 2 * s**2 + s) * h * d[i]
        + (-2 * s**3 + 3 * s**2) * y[i + 1]
        + (s**3 - s**2) * h * d[i + 1]
    )


def pchip_growth(x: list, q):
    """Every term of the power-basis piece is at most 8 max|y| (h_i / h_min) max(1, |s|)^3."""
    i = 0
    while i < len(x) - 2 and x[i + 1] <= q:
        i += 1
    h = x[i + 1] - x[i]
    s = (q - x[i]) / h
    h_min = min(b - a for a, b in zip(x, x[1:]))
    return 8 * max(1, abs(s)) ** 3 * (h / h_min)


def fixed_result(case: SplineCase, point):
    """The value SciPy's boundary handling prescribes, or None if the spline is evaluated."""
    if any(math.isnan(v) for v in point):
        return math.nan
    outside = any(v < min(axis) or v > max(axis) for axis, v in zip(case.axes, point))
    if outside and case.fill_value is not None:
        return float(case.fill_value)
    if any(math.isinf(v) for v in point):
        return math.nan
    return None


def spline_reference(case: SplineCase, precision: int):
    """Exact values, rounding bounds and gcrotmk bounds, interleaved (re, im) per component for complex data."""
    with mpmath.workprec(precision):
        k = DEGREE[case.method]
        ndim = len(case.axes)
        components = math.prod(case.values_shape[ndim:])
        shape = list(case.values_shape[:ndim])
        nu = case.nu or (0,) * ndim
        parts = [case.values] + ([case.values_im] if case.values_im else [])
        # ascending axes; `data[part][component]` is the row-major grid array
        axes, data = [], []
        for axis in case.axes:
            axes.append([mpmath.mpf(v) for v in sorted(axis)])
        for part in parts:
            array = [mpmath.mpf(v) for v in part]
            flipped = [None] * len(array)
            for flat, index in enumerate(itertools.product(*(range(n) for n in case.values_shape))):
                target = 0
                for d, (i, n) in enumerate(zip(index, case.values_shape)):
                    if d < ndim and case.axes[d][0] > case.axes[d][-1]:
                        i = n - 1 - i
                    target = target * n + i
                flipped[target] = array[flat]
            data.append([flipped[c::components] for c in range(components)])
        solve = case.method != "pchip"
        inverses, knots, matrices = [], [], []
        if solve:
            for axis in axes:
                t = not_a_knot(axis, k)
                matrix = mpmath.matrix([basis(t, k, v, 0) for v in axis])
                inverse = matrix**-1
                knots.append(t)
                inverses.append(inverse)
                matrices.append(matrix)
        coefficient_abs, rhs_norm = [], []
        for part in data:
            for component in part:
                coefficients = component
                if solve:
                    for d in range(ndim):
                        coefficients = mode_product(coefficients, shape, d, inverses[d])
                coefficient_abs.append([abs(v) for v in coefficients])
                rhs_norm.append(mpmath.sqrt(mpmath.fsum(v * v for v in component)))

        values, rounding, default = [], [], []
        for point in case.xi:
            fixed = fixed_result(case, point)
            if fixed is not None:
                count = components * len(parts)
                if case.values_im and not math.isnan(fixed):
                    values.extend([fixed, 0.0] * components)
                else:
                    values.extend([fixed] * count)
                rounding.extend([0.0] * count)
                default.extend([0.0] * count)
                continue
            q = [mpmath.mpf(v) for v in point]
            if solve:
                weights = [basis(knots[d], k, q[d], nu[d]) for d in range(ndim)]
                # value = values . prod_d (A_d^-T w_d)
                duals = [
                    [mpmath.fsum(inverses[d][j, i] * weights[d][j] for j in range(shape[d])) for i in range(shape[d])]
                    for d in range(ndim)
                ]
                # |A_d|^T |A_d^-T w_d|
                backward = [
                    [
                        mpmath.fsum(abs(matrices[d][i, j] * duals[d][i]) for i in range(shape[d]))
                        for j in range(shape[d])
                    ]
                    for d in range(ndim)
                ]
                dual_norm = mpmath.fprod(mpmath.sqrt(mpmath.fsum(u * u for u in us)) for us in duals)
            else:
                growth = mpmath.fprod(pchip_growth(axes[d], q[d]) for d in range(ndim))
            for c in range(components):
                for p in range(len(parts)):
                    index = p * components + c
                    array = data[p][c]
                    if solve:
                        for d in range(ndim):
                            array = contract_leading(array, duals[d])
                        value = array[0]
                    else:
                        for d in reversed(range(ndim)):
                            n = shape[d]
                            array = [pchip_one(axes[d], array[s : s + n], q[d]) for s in range(0, len(array), n)]
                        value = array[0]
                    if solve:
                        magnitude = coefficient_abs[index]
                        for d in range(ndim):
                            magnitude = contract_leading(magnitude, backward[d])
                        bound = ROUNDING * EPS * ndim * magnitude[0]
                    else:
                        bound = ROUNDING * EPS * growth * max(abs(v) for v in data[p][c])
                    # an exactly vanishing derivative leaves only the working precision behind
                    if abs(value) < mpmath.mpf(2) ** (-150) * (1 + bound / EPS):
                        value = mpmath.mpf(0)
                    values.append(float(value))
                    rounding.append(float(bound))
                    if case.method in NDBSPL:
                        residual = max(mpmath.mpf(GCROTMK_ATOL), mpmath.mpf(GCROTMK_RTOL) * rhs_norm[index])
                        default.append(float(dual_norm * residual + 2 * bound))
                    else:
                        default.append(0.0)
        return values, rounding, default


def scipy_spline(case: SplineCase, direct: bool) -> list[float]:
    values = np.asarray(case.values, dtype=np.float64).reshape(case.values_shape)
    if case.values_im:
        values = values + 1j * np.asarray(case.values_im).reshape(case.values_shape)
    points = tuple(np.asarray(axis, dtype=np.float64) for axis in case.axes)
    xi = np.asarray(case.xi, dtype=np.float64)
    kwargs = {"method": case.method, "bounds_error": case.bounds_error, "fill_value": case.fill_value}
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", scipy.sparse.SparseEfficiencyWarning)
        if case.api == "interpn" and not (direct and case.method in NDBSPL):
            result = interpn(points, values, xi, **kwargs)
        else:
            if direct and case.method in NDBSPL:
                kwargs["solver"] = scipy.sparse.linalg.spsolve
            interpolant = RegularGridInterpolator(points, values, **kwargs)
            result = interpolant(xi, nu=case.nu) if case.nu else interpolant(xi)
    flat = np.ravel(result)
    if case.values_im:
        flat = np.column_stack([flat.real, flat.imag]).ravel()
    return [float(v) for v in flat]


def check_within(case: SplineCase, label: str, got: list, want: list, bound: list) -> float:
    """SciPy itself must satisfy the bound; returns the largest fraction of it used."""
    worst = 0.0
    if len(got) != len(want):
        raise AssertionError(f"{case.id}: {label} length {len(got)} != {len(want)}")
    for g, w, b in zip(got, want, bound):
        if math.isnan(w):
            if not math.isnan(g):
                raise AssertionError(f"{case.id}: {label} {g} where NaN is expected")
            continue
        error = abs(g - w)
        if error > b:
            raise AssertionError(f"{case.id}: {label} {g} vs {w}: error {error:e} > bound {b:e}")
        if b:
            worst = max(worst, error / b)
    return worst


def spline_row(case: SplineCase, worst: dict) -> list[str]:
    exact, rounding, default = spline_reference(case, 384)
    low = spline_reference(case, 192)
    for name, a, b in zip(("value", "rounding", "default"), low, (exact, rounding, default)):
        if vector_cell(a) != vector_cell(b):
            raise AssertionError(f"{case.id}: mpmath 192- and 384-bit {name} references disagree")
    direct = scipy_spline(case, True)
    worst["direct"] = max(worst.get("direct", 0.0), check_within(case, "SciPy", direct, exact, rounding))
    iterative: list[float] = []
    if case.method in NDBSPL:
        iterative = scipy_spline(case, False)
        worst["default"] = max(worst.get("default", 0.0), check_within(case, "gcrotmk", iterative, exact, default))
    return [
        case.id,
        case.api,
        case.method,
        str(case.bounds_error).lower(),
        "none" if case.fill_value is None else float_cell(case.fill_value),
        nested_cell(case.axes),
        vector_cell(case.values_shape),
        vector_cell(case.values),
        vector_cell(case.values_im),
        nested_cell(case.xi),
        ";".join(str(n) for n in case.nu),
        vector_cell(direct),
        vector_cell(iterative),
        vector_cell(exact),
        vector_cell(rounding),
        vector_cell(default if iterative else []),
    ]


def generate_splines() -> str:
    today = datetime.date.today().isoformat()
    worst: dict = {}
    rows = [spline_row(case, worst) for case in build_splines()]
    print(
        f"SciPy's largest fraction of the bound: direct {worst['direct']:.3g}, gcrotmk {worst['default']:.3g}",
        file=sys.stderr,
    )
    from io import StringIO

    out = StringIO()
    out.write("# SciPy 1.16.3; commit " + SCIPY_COMMIT + "; NumPy 2.3.5; mpmath 1.3.0\n")
    out.write(f"# Generated: {today}; mathematical references agree at 192 and 384 bits\n")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(SPLINE_COLUMNS)
    writer.writerows(rows)
    return out.getvalue()


def spline_differences(current: str, generated: str) -> list[str]:
    """Every column must match exactly, except SciPy's: those may move within twice the case's own bound."""
    old = without_date(current).splitlines()
    new = without_date(generated).splitlines()
    if len(old) != len(new):
        return [f"{len(old)} lines committed, {len(new)} regenerated"]
    bounds = {"scipy": "rounding", "scipy_default": "default_bound"}
    problems = []
    for old_line, new_line in zip(old, new):
        if old_line == new_line:
            continue
        a, b = old_line.split(","), new_line.split(",")
        if old_line.startswith("#") or len(a) != len(SPLINE_COLUMNS) or len(a) != len(b):
            problems.append(f"line differs: {old_line[:80]!r}")
            continue
        for column, name in enumerate(SPLINE_COLUMNS):
            if a[column] == b[column]:
                continue
            if name in bounds:
                limit = b[SPLINE_COLUMNS.index(bounds[name])].split(";")
                x, y = a[column].split(";"), b[column].split(";")
                if len(x) == len(y) == len(limit) and all(
                    p == r or abs(float(p) - float(r)) <= 2 * float(w) for p, r, w in zip(x, y, limit)
                ):
                    continue
            problems.append(f"{a[0]}: {name} differs")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare against the committed data without writing")
    args = parser.parse_args()
    generated = generate()
    splines = generate_splines()
    outputs = ((DATA, generated, differences), (SPLINE_DATA, splines, spline_differences))
    if args.check:
        for path, text, compare in outputs:
            if not path.exists():
                print(f"missing reference file: {path}", file=sys.stderr)
                return 1
            problems = compare(path.read_text(), text)
            if problems:
                print(*problems, f"reference data differ: {path}", sep="\n", file=sys.stderr)
                return 1
        print(
            f"checked {len(build())} regular-grid and {len(build_splines())} spline cases against "
            f"SciPy {SCIPY_VERSION} and 192/384-bit mpmath references"
        )
        return 0
    DATA.parent.mkdir(parents=True, exist_ok=True)
    for path, text, compare in outputs:
        # keep the committed file, and its date, when nothing but the date would change
        if not path.exists() or compare(path.read_text(), text):
            path.write_text(text)
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
