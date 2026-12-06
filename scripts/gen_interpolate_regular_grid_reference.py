# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5", "mpmath==1.3.0"]
# ///
"""Generate and check the regular-grid interpolation references.

Run from the repository root:

    uv run scripts/gen_interpolate_regular_grid_reference.py
    uv run scripts/gen_interpolate_regular_grid_reference.py --check

SciPy parity targets v1.16.3 at commit b9105ccc2237f57acb1060202cd77f6dd264fb34,
`scipy/interpolate/_rgi.py` and `_rgi_cython.pyx`. Mathematical references are
computed independently with mpmath at 192 and 384 bits; both precisions must
round to the same binary64 value. Inputs are explicit constants, so generation
does not depend on NumPy's platform-dependent transcendental functions.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import itertools
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import mpmath
import numpy as np
import scipy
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare against the committed data without writing")
    args = parser.parse_args()
    generated = generate()
    if args.check:
        if not DATA.exists():
            print(f"missing reference file: {DATA}", file=sys.stderr)
            return 1
        problems = differences(DATA.read_text(), generated)
        if problems:
            print(*problems, f"reference data differ: {DATA}", sep="\n", file=sys.stderr)
            return 1
        print(f"checked {len(build())} regular-grid cases against SciPy {SCIPY_VERSION} and 192/384-bit mpmath references")
        return 0
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(generated)
    print(f"wrote {len(build())} regular-grid cases to {DATA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
