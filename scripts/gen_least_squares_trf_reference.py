# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy 1.16.3 trf/dogbox least-squares reference rows.

Run with ``uv run scripts/gen_least_squares_trf_reference.py`` to write the
recorded SciPy 1.16.3 results, or add ``--check`` to regenerate in memory and
compare without writing. The upstream reference is SciPy v1.16.3 at commit
``b9105ccc2237f57acb1060202cd77f6dd264fb34`` (``scipy/optimize/_lsq`` and
``scipy/optimize/tests/test_least_squares.py``).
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
from scipy.optimize import least_squares

from reference_data import ToleranceException, check, parse_csv, write_csv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "crates/tsci-optimize/tests/data/least_squares_trf"
RUNS_DATA = DATA_DIR / "runs.csv"
INPUTS_DATA = DATA_DIR / "inputs.csv"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
SCIPY_REPRO_RTOL = 1e-7
SCIPY_REPRO_ATOL = 1e-12
INPUT_REPRO_RTOL = 1e-12

# Measured exceptions, if any, are recorded here with their reason and bound.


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


# --- Problems from SciPy test_least_squares.py plus small deterministic fixtures ---


def fun_trivial(x):
    return np.array([x[0] * x[0] + 5.0])


def jac_trivial(x):
    return np.array([[2.0 * x[0]]])


def fun_trivial_a3(x):
    return np.array([(x[0] - 3.0) ** 2 + 5.0])


def jac_trivial_a3(x):
    return np.array([[2.0 * (x[0] - 3.0)]])


def fun_2d_trivial(x):
    return np.array([x[0], x[1]])


def jac_2d_trivial(_x):
    return np.identity(2)


def fun_rosenbrock(x):
    return np.array([10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]])


def jac_rosenbrock(x):
    return np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]])


def fun_rosenbrock_cropped(x):
    return np.array([fun_rosenbrock(x)[0]])


def jac_rosenbrock_cropped(x):
    return jac_rosenbrock(x)[:1]


def exponential_dataset(noise: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(0)
    n_points = 11
    x = np.linspace(-1.0, 1.0, n_points)
    y = 1.0 + np.exp(0.1 * x)
    y = y + noise * rng.randn(n_points)
    outliers = rng.randint(0, n_points, 1)
    y[outliers] += 50.0 * noise * rng.rand(len(outliers))
    return x, y


def exp_fun(x, y):
    def fun(p):
        return p[0] + np.exp(p[1] * x) - y

    return fun


def exp_jac(x):
    def jac(p):
        e = np.exp(p[1] * x)
        return np.column_stack((np.ones_like(x), x * e))

    return jac


def linear_rank_fixture():
    # 6 x 2 Jacobian whose second singular value is about 3.5e-16: above machine
    # epsilon but below max(m, n) * epsilon, so numpy lstsq(rcond=-1) keeps it.
    j = np.array(
        [
            [1.0, 1.0],
            [0.0, 5e-16],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
    )
    b = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    return j, b


def build_datasets() -> dict[str, dict[str, object]]:
    datasets: dict[str, dict[str, object]] = {}
    for noise in (0.1, 1.0):
        x, y = exponential_dataset(noise)
        datasets[f"exp_noise_{noise}"] = {"x": x, "y": y}
    j, b = linear_rank_fixture()
    datasets["near_rank"] = {"x": None, "y": b, "j": j}
    return datasets


def problem(name: str, datasets: dict[str, dict[str, object]]):
    if name == "trivial":
        return fun_trivial, jac_trivial
    if name == "trivial_a3":
        return fun_trivial_a3, jac_trivial_a3
    if name == "two_d":
        return fun_2d_trivial, jac_2d_trivial
    if name == "rosen":
        return fun_rosenbrock, jac_rosenbrock
    if name == "rosen_cropped":
        return fun_rosenbrock_cropped, jac_rosenbrock_cropped
    if name.startswith("exp_noise_"):
        key = name[len("exp_noise_") :]
        d = datasets[f"exp_noise_{key}"]
        return exp_fun(d["x"], d["y"]), exp_jac(d["x"])
    if name == "near_rank":
        d = datasets["near_rank"]
        j = d["j"]
        b = d["y"]

        def fun(x):
            return j @ x - b

        def jac(_x):
            return j

        return fun, jac
    raise ValueError(f"unknown problem {name}")


def build_cases(datasets: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []

    def add(
        case_id: str,
        problem_name: str,
        method: str,
        x0,
        *,
        jac: str = "analytic",
        bounds=None,
        loss: str = "linear",
        f_scale: float = 1.0,
        x_scale=None,
        ftol: float | None = 1e-8,
        xtol: float | None = 1e-8,
        gtol: float | None = 1e-8,
        max_nfev: int | None = None,
        data: str = "none",
    ) -> None:
        cases.append(
            {
                "id": case_id,
                "problem": problem_name,
                "method": method,
                "jac": jac,
                "x0": [float(v) for v in np.atleast_1d(x0)],
                "bounds": bounds,
                "loss": loss,
                "f_scale": float(f_scale),
                "x_scale": x_scale,
                "ftol": ftol,
                "xtol": xtol,
                "gtol": gtol,
                "max_nfev": max_nfev,
                "data": data,
            }
        )

    for method in ("trf", "dogbox"):
        # Unbounded basic and finite-difference cases (TestTRF/TestDogbox BaseMixin).
        add(f"{method}_trivial", "trivial", method, [2.0])
        add(f"{method}_trivial_fd", "trivial", method, [2.0], jac="finite_difference")
        add(f"{method}_trivial_a3", "trivial_a3", method, [2.0])
        add(f"{method}_trivial_max_nfev_1", "trivial", method, [2.0], max_nfev=1)
        add(f"{method}_two_d", "two_d", method, [1.0, 1.0])
        add(f"{method}_rosen", "rosen", method, [-1.2, 1.0])
        add(f"{method}_rosen_fd", "rosen", method, [-1.2, 1.0], jac="finite_difference")
        add(f"{method}_rosen_x_scale", "rosen", method, [-1.2, 1.0], x_scale=[1.0, 0.2])
        add(f"{method}_rosen_x_scale_jac", "rosen", method, [-1.2, 1.0], x_scale="jac")
        add(
            f"{method}_rosen_cropped",
            "rosen_cropped",
            method,
            [-2.0, 1.0],
            x_scale="jac",
        )

        # Bounded cases, including a solution on a bound and starts on a bound.
        add(
            f"{method}_trivial_bounds_interior",
            "trivial_a3",
            method,
            [2.0],
            bounds=([-1.0], [5.0]),
        )
        add(
            f"{method}_trivial_bounds_on_lower",
            "trivial",
            method,
            [2.0],
            bounds=([0.5], [3.0]),
        )
        add(
            f"{method}_trivial_bounds_start_upper",
            "trivial",
            method,
            [3.0],
            bounds=([0.5], [3.0]),
        )
        add(
            f"{method}_trivial_bounds_start_lower",
            "trivial_a3",
            method,
            [0.5],
            bounds=([0.5], [3.0]),
        )
        add(
            f"{method}_trivial_bounds_start_lower_fd",
            "trivial_a3",
            method,
            [0.5],
            jac="finite_difference",
            bounds=([0.5], [3.0]),
        )
        add(
            f"{method}_two_d_bounds",
            "two_d",
            method,
            [1.0, 1.0],
            bounds=([0.3, 0.2], [2.0, 2.0]),
        )
        add(
            f"{method}_rosen_bounds_lower",
            "rosen",
            method,
            [-2.0, 1.0],
            bounds=([-np.inf, -1.5], [np.inf, np.inf]),
        )
        add(
            f"{method}_rosen_bounds_upper",
            "rosen",
            method,
            [2.0, 2.0],
            bounds=([-np.inf, 1.5], [np.inf, np.inf]),
        )
        add(
            f"{method}_rosen_bounds_box",
            "rosen",
            method,
            [2.0, 2.0],
            bounds=([1.0, 1.5], [3.0, 3.0]),
        )
        add(
            f"{method}_rosen_bounds_start_on_bound",
            "rosen",
            method,
            [1.0, 2.0],
            bounds=([1.0, -np.inf], [3.0, np.inf]),
        )
        add(
            f"{method}_rosen_bounds_x_scale_jac",
            "rosen",
            method,
            [2.0, 2.0],
            bounds=([-np.inf, 1.5], [np.inf, np.inf]),
            x_scale="jac",
        )
        add(
            f"{method}_rosen_cropped_bounds",
            "rosen_cropped",
            method,
            [-2.0, 1.0],
            bounds=([-np.inf, 0.5], [np.inf, 3.0]),
            x_scale=[1.0, 0.5],
        )

        # Every built-in loss, with default f_scale and an outlier fixture.
        for loss in ("linear", "soft_l1", "huber", "cauchy", "arctan"):
            add(
                f"{method}_trivial_loss_{loss}",
                "trivial",
                method,
                [2.0],
                loss=loss,
                max_nfev=1,
            )
            add(
                f"{method}_trivial_loss_{loss}_fscale10",
                "trivial",
                method,
                [2.0],
                loss=loss,
                f_scale=10.0,
                max_nfev=1,
            )
            add(
                f"{method}_exp_noise01_loss_{loss}",
                "exp_noise_0.1",
                method,
                [0.0, 0.0],
                loss=loss,
                f_scale=0.1,
                data="exp_noise_0.1",
            )
            add(
                f"{method}_trivial_a3_loss_{loss}_bounded",
                "trivial_a3",
                method,
                [2.5],
                bounds=([0.5], [2.5]),
                loss=loss,
                f_scale=1.0,
            )
        add(
            f"{method}_exp_noise1_loss_huber",
            "exp_noise_1.0",
            method,
            [0.0, 0.0],
            loss="huber",
            f_scale=1.0,
            data="exp_noise_1.0",
        )
        add(
            f"{method}_exp_noise1_loss_soft_l1_fd",
            "exp_noise_1.0",
            method,
            [0.0, 0.0],
            jac="finite_difference",
            loss="soft_l1",
            f_scale=1.0,
            data="exp_noise_1.0",
        )

        # Tolerance-driven statuses and a stationary start at the evaluation cap.
        add(
            f"{method}_rosen_gtol",
            "rosen",
            method,
            [-1.2, 1.0],
            gtol=1.0,
        )
        add(
            f"{method}_rosen_ftol",
            "rosen",
            method,
            [-1.2, 1.0],
            ftol=0.5,
            xtol=1e-12,
            gtol=1e-12,
        )
        add(
            f"{method}_rosen_xtol",
            "rosen",
            method,
            [-1.2, 1.0],
            ftol=1e-12,
            xtol=0.5,
            gtol=1e-12,
        )
        add(
            f"{method}_rosen_ftol_xtol",
            "rosen",
            method,
            [-1.2, 1.0],
            ftol=100.0,
            xtol=0.5,
            gtol=1e-12,
        )
        add(
            f"{method}_trivial_stationary_max_nfev_1",
            "trivial",
            method,
            [0.0],
            max_nfev=1,
        )
        add(
            f"{method}_trivial_gtol_only",
            "trivial",
            method,
            [2.0],
            ftol=None,
            xtol=None,
            gtol=1e-8,
        )
        add(
            f"{method}_trivial_ftol_only",
            "trivial",
            method,
            [2.0],
            ftol=1e-8,
            xtol=None,
            gtol=None,
        )
        add(
            f"{method}_trivial_xtol_only",
            "trivial",
            method,
            [2.0],
            ftol=None,
            xtol=1e-8,
            gtol=None,
        )

        # rcond=-1 fixture for dogbox's dense least-squares solve.
        add(
            f"{method}_near_rank",
            "near_rank",
            method,
            [0.0, 0.0],
            bounds=([-10.0, -10.0], [10.0, 10.0]),
            max_nfev=20,
        )

    return cases


def render_inputs(datasets: dict[str, dict[str, object]]) -> str:
    preamble = (
        f"# generated by scripts/gen_least_squares_trf_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, python {platform.python_version()}\n"
        "# Deterministic datasets shared by the SciPy generator and Rust tests; matrices are column-major\n"
    )
    columns = ["id", "x", "y", "j"]
    rows = [
        {
            "id": name,
            "x": cell(d.get("x")),
            "y": cell(d.get("y")),
            "j": cell(d.get("j")),
        }
        for name, d in datasets.items()
    ]
    return write_csv(None, columns, rows, preamble=preamble)


def render_runs(cases: list[dict[str, object]], datasets: dict[str, dict[str, object]]) -> str:
    preamble = (
        f"# generated by scripts/gen_least_squares_trf_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, python {platform.python_version()}\n"
        "# scipy.optimize.least_squares(method='trf'|'dogbox'); status, nfev and njev exact; floats compared with stated tolerances\n"
    )
    columns = [
        "id",
        "problem",
        "method",
        "jac",
        "loss",
        "f_scale",
        "x_scale",
        "lb",
        "ub",
        "ftol",
        "xtol",
        "gtol",
        "max_nfev",
        "x0",
        "data",
        "status",
        "nfev",
        "njev",
        "x",
        "fun",
        "cost",
        "optimality",
    ]
    out = []
    for case in cases:
        fun, jac_fn = problem(case["problem"], datasets)
        jac_arg = jac_fn if case["jac"] == "analytic" else "2-point"
        bounds = case["bounds"]
        if bounds is None:
            bounds_arg = (-np.inf, np.inf)
            lb = None
            ub = None
        else:
            lb, ub = bounds
            bounds_arg = (np.asarray(lb, dtype=float), np.asarray(ub, dtype=float))
        opts = {
            "method": case["method"],
            "bounds": bounds_arg,
            "loss": case["loss"],
            "f_scale": case["f_scale"],
            "ftol": case["ftol"],
            "xtol": case["xtol"],
            "gtol": case["gtol"],
        }
        if case["max_nfev"] is not None:
            opts["max_nfev"] = case["max_nfev"]
        if case["x_scale"] is not None:
            opts["x_scale"] = case["x_scale"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = least_squares(
                fun, np.asarray(case["x0"], dtype=float), jac=jac_arg, **opts
            )
        out.append(
            {
                "id": case["id"],
                "problem": case["problem"],
                "method": case["method"],
                "jac": case["jac"],
                "loss": case["loss"],
                "f_scale": cell(case["f_scale"]),
                "x_scale": "default" if case["x_scale"] is None else cell(case["x_scale"]),
                "lb": cell(lb),
                "ub": cell(ub),
                "ftol": cell(case["ftol"]),
                "xtol": cell(case["xtol"]),
                "gtol": cell(case["gtol"]),
                "max_nfev": "none" if case["max_nfev"] is None else str(case["max_nfev"]),
                "x0": cell(case["x0"]),
                "data": case["data"],
                "status": result.status,
                "nfev": result.nfev,
                "njev": "none" if result.njev is None else result.njev,
                "x": cell(result.x),
                "fun": cell(result.fun),
                "cost": cell(result.cost),
                "optimality": cell(result.optimality),
            }
        )
    return write_csv(None, columns, out, preamble=preamble)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare regenerated rows with committed data")
    args = parser.parse_args()
    datasets = build_datasets()
    cases = build_cases(datasets)
    inputs_actual = render_inputs(datasets)
    runs_actual = render_runs(cases, datasets)
    if not args.check:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        INPUTS_DATA.write_text(inputs_actual)
        RUNS_DATA.write_text(runs_actual)
        print(f"wrote {INPUTS_DATA.relative_to(ROOT)}")
        print(f"wrote {RUNS_DATA.relative_to(ROOT)}")
        return 0
    for path in (INPUTS_DATA, RUNS_DATA):
        if not path.exists():
            print(f"missing committed reference data: {path}")
            return 1
    old_in_cols, old_in_rows = parse_csv(INPUTS_DATA.read_text())
    new_in_cols, new_in_rows = parse_csv(inputs_actual)
    if old_in_cols != new_in_cols:
        print(f"inputs columns differ: committed={old_in_cols}, regenerated={new_in_cols}")
        return 1
    bad = check(old_in_rows, new_in_rows, ["x", "y", "j"], INPUT_REPRO_RTOL, {})
    if bad:
        return 1
    old_cols, old_rows = parse_csv(RUNS_DATA.read_text())
    new_cols, new_rows = parse_csv(runs_actual)
    if old_cols != new_cols:
        print(f"runs columns differ: committed={old_cols}, regenerated={new_cols}")
        return 1
    exact_cols = [
        "problem", "method", "jac", "loss", "x_scale", "lb", "ub",
        "ftol", "xtol", "gtol", "max_nfev", "x0", "data", "status", "nfev", "njev",
    ]
    for old, new in zip(old_rows, new_rows):
        for col in exact_cols:
            if old[col] != new[col]:
                print(f"{old['id']}: {col} differs: committed={old[col]} regenerated={new[col]}")
                bad += 1
    bad += check(
        old_rows,
        new_rows,
        ["f_scale", "x", "fun", "cost", "optimality"],
        SCIPY_REPRO_RTOL,
        {},
    )
    if bad:
        return 1
    print(
        f"SciPy {scipy.__version__} trf/dogbox least-squares rows ({len(new_rows)} cases) match the committed data "
        f"(rtol {SCIPY_REPRO_RTOL:g})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
