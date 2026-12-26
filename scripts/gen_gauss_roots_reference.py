# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check Gauss-rule mathematical references and SciPy parity.

Run with uv run scripts/gen_gauss_roots_reference.py, --check, or --self-test. The 15 public
roots_* functions in SciPy 1.16.3 special/_orthogonal.py plus its two shared
helpers (_gen_roots_and_weights and _roots_hermite_asy) account for the 17
root-related functions mentioned in issue #77. mpmath supplies the ground
truth; SciPy outputs are kept separately for parity checks.

Every mpmath node, weight, moment and mass is recomputed at 256 and 640 bits;
the two results must agree to 2^-150 before conversion to binary64.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import platform
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
import scipy.special._orthogonal as orthogonal
from scipy import special as sc

import reference_data

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates/tsci-specials/tests/data/gauss_roots.csv"
SCIPY_SHA = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
MAX_N = 10
FAMILIES = (
    "roots_legendre",
    "roots_jacobi",
    "roots_laguerre",
    "roots_genlaguerre",
    "roots_hermite",
    "roots_hermitenorm",
    "roots_gegenbauer",
    "roots_chebyt",
    "roots_chebyu",
    "roots_chebyc",
    "roots_chebys",
    "roots_sh_legendre",
    "roots_sh_jacobi",
    "roots_sh_chebyt",
    "roots_sh_chebyu",
)
PUBLIC_ROOTS = {
    name for name in dir(orthogonal)
    if name.startswith("roots_") and callable(getattr(orthogonal, name))
}
PRIVATE_ROOTS = {
    name for name in dir(orthogonal)
    if name.startswith("_roots_") and callable(getattr(orthogonal, name))
}
EXPECTED_ROOTS = set(FAMILIES)
HELPERS = {"_gen_roots_and_weights", "_roots_hermite_asy"}
COLUMNS = (
    "id",
    "family",
    "n",
    "alpha",
    "beta",
    "nodes_mpmath",
    "weights_mpmath",
    "mu_mpmath",
    "moments_mpmath",
    "nodes_scipy",
    "weights_scipy",
    "mu_scipy",
)

# The tuples are the one-based API parameters. For roots_sh_jacobi these are
# SciPy's p and q; the other parameterized families use alpha and beta.
PARAMETERS = {
    "roots_jacobi": (0.25, 1.5),
    "roots_genlaguerre": (0.75, 0.0),
    "roots_gegenbauer": (0.75, 0.0),
    "roots_sh_jacobi": (2.75, 1.25),
}
ALTERNATE_CASES = (
    ("roots_jacobi", 7, -0.75, 1.5),
    ("roots_jacobi", 7, 0.25, 0.25),
    ("roots_genlaguerre", 7, -0.75, 0.0),
    ("roots_gegenbauer", 7, 0.125, 0.0),
    ("roots_gegenbauer", 7, 0.0, 0.0),
    ("roots_sh_jacobi", 7, 0.25, 0.125),
)
HERMITE_SWITCH_CASES = (
    ("roots_hermite", 150, 0.0, 0.0),
    ("roots_hermite", 151, 0.0, 0.0),
    ("roots_hermite", 257, 0.0, 0.0),
    ("roots_hermitenorm", 150, 0.0, 0.0),
    ("roots_hermitenorm", 151, 0.0, 0.0),
    ("roots_hermitenorm", 257, 0.0, 0.0),
)

# Bound for the committed SciPy parity columns when the generator runs on a
# different host or SciPy 1.16.3 build. Node comparisons use max(|x|, 1); weights
# use their own magnitude. This is intentionally much tighter than the generic
# 1e-6 cross-LAPACK allowance used for ill-conditioned generalized eigenvalues.
# Largest --check differences from the committed data, all 162 rows (#333;
# earlier figures here were a fresh run compared with itself):
# - AMD Ryzen 9 6900HX, OpenBLAS cores Katmai (OPENBLAS_CORETYPE=Prescott),
#   Nehalem, Sandybridge and Haswell: 0 in every column.
# - CI runner, Intel Xeon 6975P-C (PR #335): nodes 1.088e-14, weights
#   1.138e-13, mu 0, so 1e-12 is about 92 and 8.8 times these. That log does
#   not name the OpenBLAS core or the rows.
SCIPY_REPRO_RTOL = 1e-12
MPMATH_AGREEMENT = mp.mpf(2) ** -150


@dataclass(frozen=True)
class Case:
    family: str
    n: int
    alpha: float
    beta: float

    @property
    def row_id(self) -> str:
        return f"{self.family}:{self.n}:{self.alpha.hex()}:{self.beta.hex()}"


def cases() -> list[Case]:
    result = []
    for family in FAMILIES:
        alpha, beta = PARAMETERS.get(family, (0.0, 0.0))
        for n in range(1, MAX_N + 1):
            result.append(Case(family, n, alpha, beta))
    result.extend(Case(*case) for case in ALTERNATE_CASES)
    result.extend(Case(*case) for case in HERMITE_SWITCH_CASES)
    return result


def beta(a, b):
    return mp.gamma(a) * mp.gamma(b) / mp.gamma(a + b)


def moment(case: Case, degree: int):
    """Independent exact weight moment in mpmath arithmetic."""
    k = degree
    family = case.family
    a = mp.mpf(case.alpha)
    b = mp.mpf(case.beta)
    if family == "roots_legendre":
        return mp.mpf(0) if k % 2 else mp.mpf(2) / (k + 1)
    if family == "roots_sh_legendre":
        return mp.mpf(1) / (k + 1)
    if family == "roots_jacobi":
        if a == b and k % 2:
            return mp.mpf(0)
        return 2 ** (a + b + 1) * mp.fsum(
            (-1) ** (k - j) * math.comb(k, j) * 2**j * beta(b + j + 1, a + 1)
            for j in range(k + 1)
        )
    if family == "roots_sh_jacobi":
        p, q = a, b
        return beta(q + k, p - q + 1)
    if family == "roots_laguerre":
        return mp.gamma(k + 1)
    if family == "roots_genlaguerre":
        return mp.gamma(a + k + 1)
    if family == "roots_hermite":
        return mp.mpf(0) if k % 2 else mp.gamma((k + 1) / 2)
    if family == "roots_hermitenorm":
        return mp.mpf(0) if k % 2 else 2 ** (k / 2 + mp.mpf("0.5")) * mp.gamma((k + 1) / 2)
    if family == "roots_gegenbauer":
        return mp.mpf(0) if k % 2 else beta((k + 1) / 2, a + mp.mpf("0.5"))
    if family == "roots_chebyt":
        return mp.mpf(0) if k % 2 else beta((k + 1) / 2, mp.mpf("0.5"))
    if family == "roots_chebyu":
        return mp.mpf(0) if k % 2 else beta((k + 1) / 2, mp.mpf("1.5"))
    if family == "roots_chebyc":
        return mp.mpf(0) if k % 2 else 2 ** (k + 1) * beta((k + 1) / 2, mp.mpf("0.5"))
    if family == "roots_chebys":
        return mp.mpf(0) if k % 2 else 2 ** (k + 1) * beta((k + 1) / 2, mp.mpf("1.5"))
    if family == "roots_sh_chebyt":
        return beta(k + mp.mpf("0.5"), mp.mpf("0.5"))
    if family == "roots_sh_chebyu":
        return beta(k + mp.mpf("1.5"), mp.mpf("1.5"))
    raise AssertionError(family)


def mp_base_rule(case: Case):
    family, n = case.family, case.n
    a, b = mp.mpf(case.alpha), mp.mpf(case.beta)
    if family == "roots_legendre" or family == "roots_sh_legendre":
        return mp.gauss_quadrature(n, "legendre")
    if family == "roots_jacobi":
        return mp.gauss_quadrature(n, "jacobi", a, b)
    if family == "roots_sh_jacobi":
        return mp.gauss_quadrature(n, "jacobi", a - b, b - 1)
    if family in ("roots_laguerre",):
        return mp.gauss_quadrature(n, "laguerre")
    if family == "roots_genlaguerre":
        return mp.gauss_quadrature(n, "glaguerre", a)
    if family in ("roots_hermite", "roots_hermitenorm"):
        return mp.gauss_quadrature(n, "hermite")
    if family == "roots_gegenbauer":
        return mp.gauss_quadrature(n, "jacobi", a - mp.mpf("0.5"), a - mp.mpf("0.5"))
    if family in ("roots_chebyt", "roots_chebyc", "roots_sh_chebyt"):
        return mp.gauss_quadrature(n, "chebyshev1")
    if family in ("roots_chebyu", "roots_chebys", "roots_sh_chebyu"):
        return mp.gauss_quadrature(n, "chebyshev2")
    raise AssertionError(family)


def transform_rule(case: Case, nodes, weights):
    family = case.family
    x_scale = mp.mpf(1)
    x_shift = mp.mpf(0)
    w_scale = mp.mpf(1)
    if family in ("roots_chebyc", "roots_chebys"):
        x_scale, w_scale = mp.mpf(2), mp.mpf(2)
    elif family == "roots_hermitenorm":
        x_scale = w_scale = mp.sqrt(2)
    elif family in ("roots_sh_legendre", "roots_sh_jacobi", "roots_sh_chebyt", "roots_sh_chebyu"):
        x_scale, x_shift = mp.mpf("0.5"), mp.mpf("0.5")
        if family == "roots_sh_legendre":
            w_scale = mp.mpf("0.5")
        elif family == "roots_sh_jacobi":
            w_scale = 2 ** (-mp.mpf(case.alpha))
        elif family == "roots_sh_chebyu":
            w_scale = mp.mpf("0.25")
    return [x_scale * nodes[i] + x_shift for i in range(case.n)], [w_scale * weights[i] for i in range(case.n)]


def mpmath_rule(case: Case):
    """Return the mathematical values after a 256/640-bit agreement check."""
    previous = None
    for precision in (256, 640):
        with mp.workprec(precision):
            nodes, weights = mp_base_rule(case)
            nodes, weights = transform_rule(case, nodes, weights)
            mu = moment(case, 0)
            degrees = range(2 * case.n) if case.n <= MAX_N else range(0)
            moments = [moment(case, degree) for degree in degrees]
            current = ([+value for value in nodes], [+value for value in weights], [+mu], [+value for value in moments])
            if previous is not None:
                for group_index, group in enumerate(current):
                    before = previous[group_index]
                    if len(group) != len(before):
                        raise RuntimeError(f"mpmath shape drift for {case.row_id}")
                    for index, (high, low) in enumerate(zip(group, before)):
                        scale = max(abs(high), abs(low), mp.mpf(1)) if group_index == 0 else max(abs(high), abs(low))
                        if scale == 0:
                            scale = mp.mpf(1)
                        if abs(high - low) > scale * MPMATH_AGREEMENT:
                            raise RuntimeError(
                                f"mpmath precision disagreement for {case.row_id} group={group_index} index={index}"
                            )
            previous = current
    return previous[0], previous[1], previous[2][0], previous[3]


def scipy_rule(case: Case):
    function = getattr(sc, case.family)
    if case.family == "roots_jacobi":
        nodes, weights, mu = function(case.n, case.alpha, case.beta, mu=True)
    elif case.family == "roots_genlaguerre":
        nodes, weights, mu = function(case.n, case.alpha, mu=True)
    elif case.family == "roots_gegenbauer":
        nodes, weights, mu = function(case.n, case.alpha, mu=True)
    elif case.family == "roots_sh_jacobi":
        nodes, weights, mu = function(case.n, case.alpha, case.beta, mu=True)
    else:
        nodes, weights, mu = function(case.n, mu=True)
    return [float(x) for x in nodes], [float(w) for w in weights], float(mu)


def to_float_cell(values):
    return [float(value) for value in values]


def generate_text() -> str:
    if scipy.__version__ != "1.16.3":
        raise RuntimeError(f"expected SciPy 1.16.3, found {scipy.__version__}")
    if PUBLIC_ROOTS != EXPECTED_ROOTS:
        raise RuntimeError(
            "SciPy 1.16.3 roots_* inventory changed: "
            f"missing={sorted(EXPECTED_ROOTS - PUBLIC_ROOTS)}, extra={sorted(PUBLIC_ROOTS - EXPECTED_ROOTS)}"
        )
    if PRIVATE_ROOTS != {"_roots_hermite_asy"}:
        raise RuntimeError(f"SciPy private roots_* inventory changed: {sorted(PRIVATE_ROOTS)}")
    if len(PUBLIC_ROOTS | HELPERS) != 17:
        raise RuntimeError("expected 15 public roots_* functions and 2 shared helpers")
    if not all(callable(getattr(orthogonal, name, None)) for name in HELPERS):
        raise RuntimeError("SciPy root helper inventory changed")

    rows = []
    for index, case in enumerate(cases(), start=1):
        if index % 20 == 0:
            print(f"generating {index}/{len(cases())}: {case.row_id}", flush=True)
        nodes_mp, weights_mp, mu_mp, moments_mp = mpmath_rule(case)
        nodes_sp, weights_sp, mu_sp = scipy_rule(case)
        rows.append(
            {
                "id": case.row_id,
                "family": case.family,
                "n": case.n,
                "alpha": case.alpha,
                "beta": case.beta,
                "nodes_mpmath": to_float_cell(nodes_mp),
                "weights_mpmath": to_float_cell(weights_mp),
                "mu_mpmath": float(mu_mp),
                "moments_mpmath": to_float_cell(moments_mp),
                "nodes_scipy": nodes_sp,
                "weights_scipy": weights_sp,
                "mu_scipy": mu_sp,
            }
        )
    preamble = reference_data.header(
        "scripts/gen_gauss_roots_reference.py",
        scipy=scipy.__version__,
        numpy=np.__version__,
        mpmath=mp.__version__,
        python=platform.python_version(),
    )
    preamble += (
        f"# SciPy source: scipy/special/_orthogonal.py at {SCIPY_SHA}; "
        "mpmath mathematical values checked at 256 and 640 bits.\n"
        "# Node tolerances are relative to max(abs(x), 1); weight tolerances are relative to abs(weight).\n"
    )
    # Render only: --check compares this text with DATA, so only main() may write it.
    return reference_data.write_csv(None, COLUMNS, rows, preamble=preamble)


def _cell_values(cell: str) -> list[float]:
    return [] if cell == "" else [float(value) for value in cell.split(";")]


def needed_relative(old: str, new: str, *, floor: float) -> float:
    old_values, new_values = _cell_values(old), _cell_values(new)
    if len(old_values) != len(new_values):
        return math.inf
    needed = 0.0
    for before, after in zip(old_values, new_values):
        if before == after:
            continue
        if not (math.isfinite(before) and math.isfinite(after)):
            return math.inf
        scale = max(floor, abs(before), abs(after))
        needed = max(needed, abs(before - after) / scale)
    return needed


def runner_line() -> str:
    cpu = platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    blas = scipy.show_config(mode="dicts")["Build Dependencies"]["blas"]
    override = __import__("os").environ.get("OPENBLAS_CORETYPE")
    suffix = f"; OPENBLAS_CORETYPE={override}" if override else ""
    return f"{cpu}; SciPy {scipy.__version__} with {blas['name']} {blas['version']}{suffix}"


def check(text: str) -> int:
    if not DATA.exists():
        raise RuntimeError(f"reference file is missing: {DATA}")
    old_columns, old_rows = reference_data.parse_csv(DATA.read_text())
    new_columns, new_rows = reference_data.parse_csv(text)
    if tuple(old_columns) != COLUMNS or tuple(new_columns) != COLUMNS:
        raise RuntimeError("reference CSV columns changed")
    exact_inputs = ("family", "n", "alpha", "beta")
    old_by_id = {row["id"]: row for row in old_rows}
    new_by_id = {row["id"]: row for row in new_rows}
    if old_by_id.keys() != new_by_id.keys():
        raise RuntimeError("reference CSV case set changed")
    for row_id, before in old_by_id.items():
        after = new_by_id[row_id]
        if any(before[name] != after[name] for name in exact_inputs):
            raise RuntimeError(f"reference CSV inputs changed for {row_id}")

    comparators = {
        "nodes_mpmath": lambda a, b: needed_relative(a["nodes_mpmath"], b["nodes_mpmath"], floor=1.0),
        "weights_mpmath": lambda a, b: needed_relative(a["weights_mpmath"], b["weights_mpmath"], floor=0.0),
        "mu_mpmath": lambda a, b: needed_relative(a["mu_mpmath"], b["mu_mpmath"], floor=1.0),
        "moments_mpmath": lambda a, b: needed_relative(a["moments_mpmath"], b["moments_mpmath"], floor=1.0),
        "nodes_scipy": lambda a, b: needed_relative(a["nodes_scipy"], b["nodes_scipy"], floor=1.0),
        "weights_scipy": lambda a, b: needed_relative(a["weights_scipy"], b["weights_scipy"], floor=0.0),
        "mu_scipy": lambda a, b: needed_relative(a["mu_scipy"], b["mu_scipy"], floor=1.0),
    }
    maxima = {name: 0.0 for name in comparators}
    for before, after in zip(old_rows, new_rows):
        for name, compare in comparators.items():
            observed = compare(before, after)
            maxima[name] = max(maxima[name], observed)
    print("maximum regenerated relative differences:")
    for name, observed in maxima.items():
        print(f"  {name}: {observed:.3e}")
    return reference_data.check(
        old_rows,
        new_rows,
        comparators,
        {"*": 0.0, "nodes_scipy": SCIPY_REPRO_RTOL, "weights_scipy": SCIPY_REPRO_RTOL, "mu_scipy": SCIPY_REPRO_RTOL},
        {},
        runner_line=runner_line(),
        labels={
            "nodes_mpmath": "mpmath nodes",
            "weights_mpmath": "mpmath weights",
            "mu_mpmath": "mpmath mu",
            "moments_mpmath": "mathematical moments",
            "nodes_scipy": "SciPy parity nodes across builds",
            "weights_scipy": "SciPy parity weights across builds",
            "mu_scipy": "SciPy parity mu across builds",
        },
    )


def comparator_self_test() -> None:
    """Prove the comparison helper rejects zeroed tiny weights and infinities."""
    old = [{"id": "deliberately-wrong", "nodes": "0.5", "weights": "5e-324"}]
    new = [{"id": "deliberately-wrong", "nodes": "inf", "weights": "0.0"}]
    comparators = {
        "nodes": lambda a, b: needed_relative(a["nodes"], b["nodes"], floor=1.0),
        "weights": lambda a, b: needed_relative(a["weights"], b["weights"], floor=0.0),
    }
    with contextlib.redirect_stdout(io.StringIO()):
        rejected = reference_data.check(old, new, comparators, 1e-12, {})
    if rejected != 2:
        raise RuntimeError(f"reference-data comparator self-test expected 2 rejections, got {rejected}")
    print("reference-data comparator self-test passed: rejected infinity and a zeroed minimum-subnormal weight")


SELF_TEST_ROWS = (
    Case("roots_legendre", 3, 0.0, 0.0),
    Case("roots_sh_jacobi", 7, 0.25, 0.125),
)


def check_self_test() -> None:
    """Prove --check rejects a changed table and never writes it.

    Runs the real --check path on a temporary copy of a few committed rows.
    """
    global DATA, cases
    wanted = {case.row_id for case in SELF_TEST_ROWS}
    committed = DATA.read_text()
    preamble = "".join(line for line in committed.splitlines(keepends=True) if line.startswith("#"))
    rows = [row for row in reference_data.parse_csv(committed)[1] if row["id"] in wanted]
    if {row["id"] for row in rows} != wanted:
        raise RuntimeError(f"self-test rows are missing from {DATA}")

    def changed(column: str) -> list[dict[str, str]]:
        values = _cell_values(rows[-1][column])
        if column.endswith("_mpmath"):
            values[-1] = math.nextafter(values[-1], math.inf)  # tolerance 0: one ulp
        else:
            values[-1] += 1e-9 * max(abs(values[-1]), 1.0)  # above SCIPY_REPRO_RTOL
        return [*rows[:-1], {**rows[-1], column: reference_data.vector_cell(values)}]

    # (description, table, whether --check must accept it)
    variants = [("committed rows", rows, True)]
    variants += [(f"changed {column}", changed(column), False) for column in COLUMNS[COLUMNS.index("beta") + 1 :]]
    variants += [
        ("missing row", rows[:-1], False),
        ("extra row", [*rows, {**rows[-1], "id": "extra"}], False),
        ("duplicated row", [*rows, rows[-1]], False),
    ]

    real_data, real_cases = DATA, cases
    failures = []
    try:
        with tempfile.TemporaryDirectory() as directory:
            DATA = Path(directory) / real_data.name
            cases = lambda: list(SELF_TEST_ROWS)
            for description, table, must_pass in variants:
                reference_data.write_csv(DATA, COLUMNS, table, preamble=preamble)
                before = DATA.read_bytes()
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    try:
                        passed = main(["--check"]) == 0
                    except RuntimeError as error:
                        if str(error) != "reference CSV case set changed":
                            raise
                        passed = False
                if passed != must_pass:
                    failures.append(f"--check {'accepted' if passed else 'rejected'} {description}\n{output.getvalue()}")
                if DATA.read_bytes() != before:
                    failures.append(f"--check wrote to the reference file ({description})")
    finally:
        DATA, cases = real_data, real_cases
    if failures:
        raise RuntimeError("--check self-test failed:\n" + "\n".join(failures))
    print(f"--check self-test passed: {len(variants) - 1} wrong tables rejected, no file written")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with committed reference data")
    mode.add_argument("--self-test", action="store_true", help="check that the comparison and --check reject wrong results")
    args = parser.parse_args(argv)
    if args.self_test:
        comparator_self_test()
        check_self_test()
        return 0
    text = generate_text()
    if args.check:
        return 1 if check(text) else 0
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(text)
    print(f"wrote {len(cases())} cases to {DATA.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
