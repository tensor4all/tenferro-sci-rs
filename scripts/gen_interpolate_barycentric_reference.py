# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5", "mpmath==1.3.0"]
# ///
"""Generate and check reference data for tsci_interpolate barycentric APIs."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import math
import platform
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
import scipy.interpolate._bary_rational as bary_rational
import scipy.interpolate._polyint as polyint
from scipy.interpolate import BarycentricInterpolator, FloaterHormannInterpolator

import reference_data

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "crates" / "tsci-interpolate" / "tests" / "data" / "barycentric"
DATA = DATA_DIR / "cases.csv"

SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
EXPECTED_SOURCES = {
    "_bary_rational.py": "5fbaad29bf2fc497d71d0d105e7bb026f58a720a6963df1c1a2c01e55ac70f02",
    "_polyint.py": "2b4a3c15c45e1de662da82144e781864356e81f9be89559367973e15dbf3b83c",
}
OUTPUT_TOL = 2e-13
OUTPUT_ABS = 2e-14

COLUMNS = [
    "id", "kind", "degree", "batch_len",
    "points_re", "points_im", "values_re", "values_im",
    "support_re", "support_im", "support_values_re", "support_values_im",
    "weights_re", "weights_im", "queries_re", "queries_im",
    "values_at_re", "values_at_im", "derivative1_re", "derivative1_im",
    "derivative2_re", "derivative2_im",
    "oracle_re", "oracle_im", "oracle_derivative1_re", "oracle_derivative1_im",
    "oracle_derivative2_re", "oracle_derivative2_im",
]


def fl(value: float) -> str:
    return reference_data.float_cell(value)


def cvec(values: object) -> tuple[str, str]:
    array = np.ravel(np.asarray(values))
    re = ";".join(fl(value) for value in array.real)
    im = ";".join(fl(value) for value in array.imag) if np.iscomplexobj(array) else ";".join(fl(0.0) for _ in array)
    return re, im


def csv_vector(value: object) -> str:
    return ";".join(fl(item) for item in np.ravel(np.asarray(value)))


def stable_oracle(kind: str, query: float) -> tuple[list[complex], list[complex], list[complex]]:
    """Independent polynomial values, checked at 256 and 640 bits before rounding to binary64."""
    previous = None
    result = None
    for precision in (256, 640):
        with mp.workprec(precision):
            x = mp.mpf(float(query))
            if kind == "bary_x2":
                values = [x**2]
                first = [2 * x]
                second = [mp.mpf(2)]
            elif kind == "bary_complex_batch":
                values = [x**2, (1 + mp.j) * x]
                first = [2 * x, 1 + mp.j]
                second = [mp.mpf(2), mp.mpf(0)]
            else:
                raise ValueError(f"no closed-form oracle for {kind}")
            current = (values, first, second)
            if previous is not None:
                for left, right in zip(previous, current):
                    for a, b in zip(left, right):
                        if abs(a - b) > mp.power(2, -150) * max(1, abs(b)):
                            raise AssertionError(f"mpmath failed its two-precision check for {kind} at {query}")
            previous = current
            result = current
    assert result is not None
    return tuple([complex(float(v.real), float(v.imag)) for v in group] for group in result)  # type: ignore[return-value]


def row_from_case(case: dict[str, object]) -> dict[str, object]:
    kind = str(case["kind"])
    points = np.asarray(case["points"])
    values = np.asarray(case["values"])
    queries = np.asarray(case["queries"])
    degree = case["degree"]
    batch_len = int(case["batch_len"])

    if kind == "floater_hormann":
        if degree is None:
            interpolator = FloaterHormannInterpolator(points, values)
            used_degree = 3
        else:
            interpolator = FloaterHormannInterpolator(points, values, d=int(degree))
            used_degree = int(degree)
        got = np.asarray(interpolator(queries)).reshape(-1)
        support = np.asarray(interpolator._support_points)
        support_values = np.asarray(interpolator._support_values).reshape(-1)
        weights = np.asarray(interpolator.weights).reshape(-1)
        derivative1 = derivative2 = np.array([], dtype=np.complex128)
        oracle = oracle1 = oracle2 = np.array([], dtype=np.complex128)
    elif kind == "add_xi_scipy_bug":
        interpolator = BarycentricInterpolator(points[:2], values[:2], rng=0)
        interpolator.add_xi(points[2:], values[2:])
        used_degree = -1
        got = np.asarray(interpolator(queries)).reshape(-1)
        support = np.asarray(interpolator.xi)
        support_values = np.asarray(interpolator.yi).reshape(-1)
        weights = np.asarray(interpolator.wi).reshape(-1)
        derivative1 = np.asarray(interpolator.derivative(queries, der=1)).reshape(-1)
        derivative2 = np.asarray(interpolator.derivative(queries, der=2)).reshape(-1)
        oracle_groups = [[], [], []]
        for query in np.ravel(queries):
            groups = stable_oracle("bary_x2", float(query))
            for dest, group in zip(oracle_groups, groups):
                dest.extend(group)
        oracle, oracle1, oracle2 = (np.asarray(group, dtype=np.complex128) for group in oracle_groups)
    else:
        interpolator = BarycentricInterpolator(points, values, rng=0)
        used_degree = -1
        got = np.asarray(interpolator(queries)).reshape(-1)
        support = np.asarray(interpolator.xi)
        support_values = np.asarray(interpolator.yi).reshape(-1)
        weights = np.asarray(interpolator.wi).reshape(-1)
        derivative1 = np.asarray(interpolator.derivative(queries, der=1)).reshape(-1)
        derivative2 = np.asarray(interpolator.derivative(queries, der=2)).reshape(-1)
        oracle_groups = [[], [], []]
        for query in np.ravel(queries):
            groups = stable_oracle(str(case["id"]), float(query))
            for dest, group in zip(oracle_groups, groups):
                dest.extend(group)
        oracle, oracle1, oracle2 = (np.asarray(group, dtype=np.complex128) for group in oracle_groups)

    vals = cvec(values)
    support_points = cvec(support)
    support_y = cvec(support_values)
    weight_values = cvec(weights)
    query_values = cvec(queries)
    expected_values = cvec(got)
    d1 = cvec(derivative1)
    d2 = cvec(derivative2)
    closed = cvec(oracle)
    closed1 = cvec(oracle1)
    closed2 = cvec(oracle2)
    return {
        "id": case["id"],
        "kind": kind,
        "degree": used_degree,
        "batch_len": batch_len,
        "points_re": cvec(points)[0], "points_im": cvec(points)[1],
        "values_re": vals[0], "values_im": vals[1],
        "support_re": support_points[0], "support_im": support_points[1],
        "support_values_re": support_y[0], "support_values_im": support_y[1],
        "weights_re": weight_values[0], "weights_im": weight_values[1],
        "queries_re": query_values[0], "queries_im": query_values[1],
        "values_at_re": expected_values[0], "values_at_im": expected_values[1],
        "derivative1_re": d1[0], "derivative1_im": d1[1],
        "derivative2_re": d2[0], "derivative2_im": d2[1],
        "oracle_re": closed[0], "oracle_im": closed[1],
        "oracle_derivative1_re": closed1[0], "oracle_derivative1_im": closed1[1],
        "oracle_derivative2_re": closed2[0], "oracle_derivative2_im": closed2[1],
    }


def cases() -> list[dict[str, object]]:
    return [
        {
            "id": "fh_filter_sort_dedupe", "kind": "floater_hormann", "degree": 1,
            "batch_len": 1,
            "points": np.array([2.0, 0.0, 1.0, 1.0, 3.0]),
            "values": np.array([2.0, 0.0, 1.0, 99.0, np.nan]),
            "queries": np.array([0.25, 0.5, 1.5, 1.0]),
        },
        {
            "id": "fh_default_degree_batch", "kind": "floater_hormann", "degree": None,
            "batch_len": 2,
            "points": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            "values": np.array([[0.0, 1.0], [1.0, 3.0], [4.0, 5.0], [9.0, 7.0], [16.0, 9.0]]),
            "queries": np.array([0.5, 2.5, 4.0]),
        },
        {
            "id": "bary_x2", "kind": "barycentric", "degree": None,
            "batch_len": 1,
            "points": np.array([0.0, 1.0, 2.0]),
            "values": np.array([0.0, 1.0, 4.0]),
            "queries": np.array([-0.5, 0.0, 0.5, 1.0, 2.5]),
        },
        {
            "id": "bary_x2_add_xi_scipy_bug", "kind": "add_xi_scipy_bug", "degree": None,
            "batch_len": 1,
            "points": np.array([0.0, 1.0, 2.0]),
            "values": np.array([0.0, 1.0, 4.0]),
            "queries": np.array([0.5]),
        },
        {
            "id": "bary_complex_batch", "kind": "barycentric", "degree": None,
            "batch_len": 2,
            "points": np.array([0.0, 1.0, 2.0]),
            "values": np.array([[0.0 + 0.0j, 0.0 + 0.0j], [1.0 + 0.0j, 1.0 + 1.0j], [4.0 + 0.0j, 2.0 + 2.0j]]),
            "queries": np.array([0.25, 1.5]),
        },
    ]


def verify_environment() -> None:
    if scipy.__version__ != "1.16.3" or np.__version__ != "2.3.5" or mp.__version__ != "1.3.0":
        raise RuntimeError(f"unexpected versions: SciPy {scipy.__version__}, NumPy {np.__version__}, mpmath {mp.__version__}")
    for module in (bary_rational, polyint):
        source = Path(module.__file__).read_bytes()
        actual = hashlib.sha256(source).hexdigest()
        expected = EXPECTED_SOURCES[Path(module.__file__).name]
        if actual != expected:
            raise RuntimeError(f"unexpected SciPy source for {module.__file__}: sha256 {actual}, expected {expected}")


def close_cell(old: str, new: str) -> float:
    if old == new:
        return 0.0
    left, right = old.split(";"), new.split(";")
    if len(left) != len(right):
        return math.inf
    worst = 0.0
    for a, b in zip(left, right):
        x, y = float(a), float(b)
        if x == y or (math.isnan(x) and math.isnan(y)):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            return math.inf
        worst = max(worst, abs(x - y) / max(abs(x), abs(y), OUTPUT_ABS))
    return worst


def compare(old: list[dict[str, str]], new: list[dict[str, str]]) -> int:
    if [row["id"] for row in old] != [row["id"] for row in new]:
        print("case ids differ")
        return 1
    exact = [
        "kind", "degree", "batch_len", "points_re", "points_im", "values_re", "values_im",
        "support_re", "support_im", "support_values_re", "support_values_im",
        "queries_re", "queries_im",
    ]
    numeric = [
        "weights_re", "weights_im", "values_at_re", "values_at_im", "derivative1_re", "derivative1_im",
        "derivative2_re", "derivative2_im", "oracle_re", "oracle_im", "oracle_derivative1_re",
        "oracle_derivative1_im", "oracle_derivative2_re", "oracle_derivative2_im",
    ]
    errors = 0
    old_by_id = {row["id"]: row for row in old}
    for regenerated in new:
        previous = old_by_id[regenerated["id"]]
        for column in exact:
            if previous[column] != regenerated[column]:
                errors += 1
                print(f"{regenerated['id']}: {column} differs: {previous[column]} != {regenerated[column]}")
        for column in numeric:
            if close_cell(previous[column], regenerated[column]) > OUTPUT_TOL:
                errors += 1
                print(f"{regenerated['id']}: {column} exceeds relative {OUTPUT_TOL:g} / absolute {OUTPUT_ABS:g}")
    return errors


def render() -> str:
    rows = [row_from_case(case) for case in cases()]
    preamble = reference_data.header(
        "scripts/gen_interpolate_barycentric_reference.py",
        scipy=scipy.__version__, numpy=np.__version__, mpmath=mp.__version__, python=platform.python_version(),
        date=datetime.date.today(),
    )
    return reference_data.write_csv(None, COLUMNS, rows, preamble=preamble)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare regenerated data without writing")
    args = parser.parse_args()
    verify_environment()
    rendered = render()
    if not args.check:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        DATA.write_text(rendered)
        print(f"wrote {DATA.relative_to(ROOT)}")
        return 0
    if not DATA.exists():
        print(f"missing reference data: {DATA}")
        return 1
    _, old = reference_data.read_csv(DATA)
    _, new = reference_data.parse_csv(rendered)
    errors = compare(old, new)
    if errors:
        print(f"{errors} reference-data differences")
        return 1
    print(f"{len(new)} barycentric cases match SciPy {scipy.__version__}; numerical tolerance {OUTPUT_TOL:g} relative / {OUTPUT_ABS:g} absolute")
    return 0


if __name__ == "__main__":
    sys.exit(main())
