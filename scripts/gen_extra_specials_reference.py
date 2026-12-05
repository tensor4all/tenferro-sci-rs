# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check references for the scalar functions added in #74.

Run with ``uv run scripts/gen_extra_specials_reference.py`` to write the
fixtures, or pass ``--check`` to compare them without writing. Mathematical
references come from two-precision mpmath evaluations; Bernoulli and Euler
numbers start from exact rational/integer recurrences before mpmath rounds
them to binary64. SciPy values are recorded separately for parity.
"""

from __future__ import annotations

import argparse
import datetime
from fractions import Fraction
import io
import math
import platform
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import special as sc

import reference_data as rd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates/tsci-specials/tests/data"
MAX_SEQUENCE_ORDER = 300
PARITY_RTOL = {
    "polygamma": 3e-12,
    "multigammaln": 3e-12,
    "bernoulli": 3e-12,
    "euler": 3e-12,
    "wrightomega": 3e-12,
}


def polygamma_cases() -> list[tuple[int, float]]:
    xs = [
        -20.25,
        -9.25,
        -3.5,
        -1.25,
        -0.75,
        -0.125,
        -1e-8,
        1e-8,
        0.125,
        0.5,
        1.0,
        1.25,
        2.5,
        10.0,
        100.0,
        1e8,
    ]
    result = [(n, x) for n in range(21) for x in xs]
    for n in (0, 1, 2, 5, 10, 20):
        for pole in (-10.0, -2.0, -1.0, 0.0):
            for delta in (-1e-8, 1e-8):
                result.append((n, pole + delta))
    # Neighboring binary64 inputs exercise poles when the requested order and
    # distance put the value near the finite/infinite transition.
    for n in (2, 8, 20):
        for pole in (-2.0, -1.0):
            result.extend(
                (
                    n,
                    math.nextafter(pole, direction),
                )
                for direction in (-math.inf, math.inf)
            )
    # These are finite mathematically, although SciPy's separate gamma and
    # zeta calls overflow/underflow before their product is formed.
    result.extend([(170, 100.0), (171, 100.0), (200, 60.0)])
    result.extend([(170, 1e308), (200, 1e100)])
    # Preserve order while removing duplicate pairs.
    return list(dict.fromkeys(result))


def multigammaln_cases() -> list[tuple[float, int]]:
    return [
        (0.5, 1),
        (1.0, 1),
        (1.5, 1),
        (10.0, 1),
        (0.5000000000000001, 2),
        (1.0, 2),
        (2.5, 2),
        (2.5, 5),
        (4.500000000000001, 10),
        (5.0, 10),
        (23.5, 10),
        (100.5, 50),
        (150.5, 100),
        (250.5, 200),
    ]


def wrightomega_cases() -> list[float]:
    values = [
        -1000.0,
        -746.0,
        -745.1332191019411,
        -744.0,
        -100.0,
        -50.00000000000001,
        -50.0,
        math.nextafter(-2.0, -math.inf),
        -2.0,
        math.nextafter(-2.0, math.inf),
        -1.0,
        0.0,
        1.0,
        2.0,
        10.0,
        100.0,
        1e16,
        1e20,
        math.nextafter(1e20, math.inf),
        1e100,
        1e308,
    ]
    return list(dict.fromkeys(values))


def _polygamma_mp(n: mp.mpf, x: mp.mpf) -> mp.mpf:
    return mp.polygamma(int(n), x)


def _multigammaln_mp(a: mp.mpf, d: mp.mpf) -> mp.mpf:
    dimension = int(d)
    offset = mp.mpf(dimension * (dimension - 1)) * mp.log(mp.pi) / 4
    return offset + mp.fsum(mp.loggamma(a - mp.mpf(j) / 2) for j in range(dimension))


def _wrightomega_mp(x: mp.mpf) -> mp.mpf:
    # For x < -40, the omitted correction relative to exp(x) is below e^-40;
    # for x >= 1e20 the correctly rounded binary64 result is x.
    if x < -40:
        return mp.exp(x)
    if x >= mp.mpf("1e20"):
        return x
    if x < 1:
        w = mp.exp(2 * (x - 1) / 3)
    else:
        w = x - mp.log(x) + mp.log(x) / x
    for _ in range(40):
        residual = w + mp.log(w) - x
        step = residual / (1 + 1 / w)
        w -= step
        if abs(step) <= max(abs(w), mp.mpf("1e-100")) * mp.mpf(2) ** -220:
            return w
    raise RuntimeError(f"mpmath Wright omega iteration did not converge at {x}")


def _round_fraction(numerator: int, denominator: int = 1) -> float:
    values = []
    for precision in (256, 640):
        with mp.workprec(precision):
            value = +(mp.mpf(numerator) / denominator)
        values.append(value)
    low, high = values
    if low != high and abs(high - low) > max(abs(high), mp.mpf(1)) * mp.mpf(2) ** -150:
        raise RuntimeError("exact rational did not agree at 256/640 bits")
    try:
        return float(high)
    except OverflowError:
        return math.inf if high > 0 else -math.inf


def _bernoulli_exact(order: int) -> list[Fraction]:
    # Akiyama–Tanigawa with exact fractions; convert the B1=+1/2 convention
    # to SciPy's B1=-1/2 convention after generation.
    work = [Fraction(0) for _ in range(order + 1)]
    values = []
    for m in range(order + 1):
        work[m] = Fraction(1, m + 1)
        for j in range(m, 0, -1):
            work[j - 1] = j * (work[j - 1] - work[j])
        value = work[0]
        values.append(-value if m == 1 else value)
    return values


def _euler_exact(order: int) -> list[int]:
    # sec(x) = sum((-1)^m E_(2m) x^(2m)/(2m)!).
    even = [1]
    for m in range(1, order // 2 + 1):
        even.append(-sum(math.comb(2 * m, 2 * k) * even[k] for k in range(m)))
    result = [0] * (order + 1)
    for m, value in enumerate(even):
        result[2 * m] = value
    result[0] = 1
    return result


def _row_id(*parts: str) -> str:
    return ":".join(parts)


def _render() -> dict[str, str]:
    metadata = rd.header(
        "scripts/gen_extra_specials_reference.py",
        scipy=scipy.__version__,
        numpy=np.__version__,
        mpmath=mp.__version__,
        python=platform.python_version(),
        date=datetime.date.today(),
    )
    outputs: dict[str, str] = {}

    polygamma_rows = []
    parity_exceptions = {
        (170, 100.0),
        (171, 100.0),
        (200, 60.0),
        (200, 1e100),
    }
    negative_half_integer_cancellation = {
        (n, -3.5) for n in range(6, 21, 2)
    }
    for n, x in polygamma_cases():
        expected = rd.stable(_polygamma_mp, n, x)
        scipy_value = float(sc.polygamma(n, x))
        if (n, x) in parity_exceptions:
            parity = "gamma-zeta-range"
        elif (n, x) in negative_half_integer_cancellation:
            parity = "negative-half-integer-cancellation"
        else:
            parity = "checked"
        polygamma_rows.append(
            {
                "id": _row_id(str(n), x.hex()),
                "n": n,
                "x": x,
                "mpmath": float(expected),
                "scipy": scipy_value,
                # polygamma(0, x) delegates to the existing digamma kernel,
                # whose reflected f64 result is cancellation-limited within
                # 2e-8 of a negative integer pole (6e-9 relative bound).
                "rtol": (
                    6e-9
                    if n == 0 and x < 0.0 and abs(x - round(x)) <= 2e-8
                    else 5e-13
                ),
                "atol": 0.0,
                "parity": parity,
            }
        )
    outputs["polygamma.csv"] = rd.write_csv(
        None,
        ("id", "n", "x", "mpmath", "scipy", "rtol", "atol", "parity"),
        polygamma_rows,
        preamble=metadata,
    )

    multi_rows = []
    for a, d in multigammaln_cases():
        expected = rd.stable(_multigammaln_mp, a, d)
        multi_rows.append(
            {
                "id": _row_id(str(d), a.hex()),
                "a": a,
                "d": d,
                "mpmath": float(expected),
                "scipy": float(sc.multigammaln(a, d)),
                "rtol": 3e-13,
                "atol": 2e-15,
            }
        )
    outputs["multigammaln.csv"] = rd.write_csv(
        None,
        ("id", "a", "d", "mpmath", "scipy", "rtol", "atol"),
        multi_rows,
        preamble=metadata,
    )

    bernoulli = _bernoulli_exact(MAX_SEQUENCE_ORDER)
    euler = _euler_exact(MAX_SEQUENCE_ORDER)
    scipy_bernoulli = np.asarray(sc.bernoulli(MAX_SEQUENCE_ORDER), dtype=np.float64)
    scipy_euler = np.asarray(sc.euler(MAX_SEQUENCE_ORDER), dtype=np.float64)
    for name, exact, scipy_values in (
        ("bernoulli", bernoulli, scipy_bernoulli),
        ("euler", [Fraction(value, 1) for value in euler], scipy_euler),
    ):
        rows = []
        for n, value in enumerate(exact):
            scipy_cell = float(scipy_values[n]) if n <= 20 else ""
            rows.append(
                {
                    "id": str(n),
                    "n": n,
                    "mpmath": _round_fraction(value.numerator, value.denominator),
                    "scipy": scipy_cell,
                    "rtol": 3e-13,
                    "atol": 0.0,
                }
            )
        outputs[f"{name}.csv"] = rd.write_csv(
            None,
            ("id", "n", "mpmath", "scipy", "rtol", "atol"),
            rows,
            preamble=metadata,
        )

    omega_rows = []
    for x in wrightomega_cases():
        expected = rd.stable(_wrightomega_mp, x)
        omega_rows.append(
            {
                "id": x.hex(),
                "x": x,
                "mpmath": float(expected),
                "scipy": float(sc.wrightomega(x)),
                "rtol": 3e-15,
                "atol": 0.0,
            }
        )
    outputs["wrightomega.csv"] = rd.write_csv(
        None,
        ("id", "x", "mpmath", "scipy", "rtol", "atol"),
        omega_rows,
        preamble=metadata,
    )
    return outputs


def _pinned_library_versions(line: str) -> tuple[str, str, str]:
    fields = {}
    for field in line.removeprefix("# ").split(","):
        name, separator, version = field.strip().partition(" ")
        if separator:
            fields[name] = version
    return (fields["scipy"], fields["numpy"], fields["mpmath"])


def _check_file(path: Path, generated: str) -> None:
    committed_lines = path.read_text().splitlines()
    generated_lines = generated.splitlines()
    assert len(committed_lines) >= 3 and len(generated_lines) >= 3, path
    assert committed_lines[0].split(" on ")[0] == generated_lines[0].split(" on ")[0], path
    assert _pinned_library_versions(committed_lines[1]) == _pinned_library_versions(
        generated_lines[1]
    ), (
        path,
        "pinned library version metadata",
    )

    old_columns, old_rows = rd.read_csv(path)
    new_columns, new_rows = rd.read_csv(io.StringIO(generated))
    assert old_columns == new_columns, (path, "columns")
    assert len(old_rows) == len(new_rows), (path, "row count")
    old_by_id = {row["id"]: row for row in old_rows}
    new_by_id = {row["id"]: row for row in new_rows}
    assert len(old_by_id) == len(old_rows) and old_by_id.keys() == new_by_id.keys(), (
        path,
        "case ids",
    )

    for row_id, before in old_by_id.items():
        after = new_by_id[row_id]
        for column in old_columns:
            if column != "scipy":
                assert before[column] == after[column], (path, row_id, column)

    parity_old = [row for row in old_rows if row["scipy"] != ""]
    parity_new = [row for row in new_rows if row["scipy"] != ""]
    exceptions = {}
    if path.stem == "polygamma":
        for row in old_rows:
            if row["parity"] == "gamma-zeta-range":
                exceptions[(row["id"], "scipy")] = rd.ToleranceException(
                    math.inf,
                    "SciPy's separate gamma and Hurwitz-zeta calls underflow/overflow before multiplication",
                )
            elif row["parity"] == "negative-half-integer-cancellation":
                exceptions[(row["id"], "scipy")] = rd.ToleranceException(
                    1.1,
                    "SciPy's gamma-zeta formula loses precision to cancellation at negative half-integers",
                )
    mismatches = rd.check(
        parity_old,
        parity_new,
        ("scipy",),
        PARITY_RTOL[path.stem],
        exceptions,
        labels={"scipy": "SciPy parity"},
    )
    if mismatches:
        raise AssertionError(f"{path}: {mismatches} reference-data check(s) failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = _render()
    for name, text in outputs.items():
        path = DATA / name
        if args.check:
            _check_file(path, text)
        else:
            path.write_text(text)
    if args.check:
        print(f"Reference data matches: {len(outputs)} CSV files (SciPy {scipy.__version__}).")
    else:
        print(f"Wrote {len(outputs)} CSV files for SciPy {scipy.__version__}.")


if __name__ == "__main__":
    main()
