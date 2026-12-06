# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check SciPy MINPACK hybrid/root reference rows.

Run with ``uv run scripts/gen_minpack_root_reference.py`` to write the
recorded SciPy 1.16.3 results, or add ``--check`` to regenerate in memory and
compare without writing. SciPy source is pinned at commit
``b9105ccc2237f57acb1060202cd77f6dd264fb34``.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates/tsci-optimize/tests/data/minpack/root.csv"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
SCIPY_REPRO_RTOL = 1e-6


def rosenbrock(x):
    return np.array([10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]])


def rosenbrock_jac(x):
    return np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]])


def pressure_network(flow_rates, q_total, k):
    pressure = k * flow_rates**2
    return np.hstack((pressure[1:] - pressure[0], flow_rates.sum() - q_total))


def pressure_network_jacobian(flow_rates, _q_total, k):
    # Keep SciPy's test_minpack.py TestFSolve callback, including its
    # deliberately sparse/zero pressure block; it still reaches equal flows.
    n = len(flow_rates)
    pdiff = np.diag(flow_rates[1:] * 2 * k[1:] - 2 * flow_rates[0] * k[0])
    jac = np.empty((n, n))
    jac[:n - 1, :n - 1] = pdiff * 0
    jac[:n - 1, n - 1] = 0
    jac[n - 1, :] = np.ones(n)
    return jac


def quadratic_data():
    x = np.linspace(0.0, 10.0, 40)
    a, b, c = 3.1, 42.0, -304.2
    rng = np.random.RandomState(0)
    return x, a * x**2 + b * x + c + 0.01 * rng.standard_normal(x.shape)


def quadratic(x):
    x_data, y_data = quadratic_data()
    a, b, c = x
    return y_data - (a * x_data**2 + b * x_data + c)


def quadratic_jac(_x):
    x_data, _y_data = quadratic_data()
    return -np.column_stack((x_data**2, x_data, np.ones_like(x_data)))


CASES = [
    ("fsolve_pressure_fd", "fsolve", "pressure", "fd", [2.0, 0.0, 2.0, 0.0], {}),
    ("fsolve_pressure_jac", "fsolve", "pressure", "jac", [2.0, 0.0, 2.0, 0.0], {}),
    ("root_hybr_pressure_fd", "root_hybr", "pressure", "fd", [2.0, 0.0, 2.0, 0.0], {}),
    ("root_hybr_pressure_jac", "root_hybr", "pressure", "jac", [2.0, 0.0, 2.0, 0.0], {}),
    ("root_hybr_rosen_fd", "root_hybr", "rosen", "fd", [-1.2, 1.0], {}),
    ("root_hybr_rosen_jac", "root_hybr", "rosen", "jac", [-1.2, 1.0], {}),
    ("root_hybr_maxfev", "root_hybr", "rosen", "jac", [-1.2, 1.0], {"maxfev": 1}),
    ("root_lm_rosen_fd", "root_lm", "rosen", "fd", [-1.2, 1.0], {}),
    ("root_lm_rosen_jac", "root_lm", "rosen", "jac", [-1.2, 1.0], {}),
    ("root_lm_quadratic_fd", "root_lm", "quadratic", "fd", [0.0, 0.0, 0.0], {}),
    ("root_lm_quadratic_jac", "root_lm", "quadratic", "jac", [0.0, 0.0, 0.0], {}),
]


def cell(value):
    if value is None:
        return "none"
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, (np.ndarray, list, tuple)):
        return ";".join(cell(v) for v in np.asarray(value).ravel())
    return str(value)


def rows():
    out = []
    for case_id, api, problem, jac_kind, x0, options in CASES:
        fun, jac, args = {
            "pressure": (pressure_network, pressure_network_jacobian, (4.0, np.full(4, 0.5))),
            "rosen": (rosenbrock, rosenbrock_jac, ()),
            "quadratic": (quadratic, quadratic_jac, ()),
        }[problem]
        jac_arg = None if jac_kind == "fd" else jac
        if api == "fsolve":
            x, info, status, _message = optimize.fsolve(
                fun, x0, args=args, fprime=jac_arg, full_output=True, **options
            )
            result = {
                "status": status,
                "success": status == 1,
                "nfev": info["nfev"],
                "njev": info.get("njev"),
                "fun": info["fvec"],
            }
        else:
            method = "hybr" if api == "root_hybr" else "lm"
            scipy_options = dict(options)
            if api == "root_hybr" and "maxfev" in scipy_options:
                scipy_options["maxfev"] = scipy_options.pop("maxfev")
            result_obj = optimize.root(
                fun, x0, args=args, method=method, jac=jac_arg, options=scipy_options
            )
            x = result_obj.x
            result = {
                "status": result_obj.status,
                "success": result_obj.success,
                "nfev": result_obj.nfev,
                "njev": getattr(result_obj, "njev", None),
                "fun": result_obj.fun,
            }
        out.append({
            "id": case_id,
            "api": api,
            "jac": jac_kind,
            "options": ";".join(f"{key}={value!r}" for key, value in sorted(options.items())) or "defaults",
            "x0": cell(x0),
            "status": result["status"],
            "success": int(result["success"]),
            "nfev": result["nfev"],
            "njev": cell(result["njev"]),
            "x": cell(x),
            "fun": cell(result["fun"]),
        })
    return out


def render():
    from io import StringIO

    buf = StringIO(newline="")
    buf.write(
        f"# generated by scripts/gen_minpack_root_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__} ({SCIPY_COMMIT[:7]}), numpy {np.__version__}, python {platform.python_version()}\n"
        "# fsolve/root hybr use Powell hybrid; root lm reuses leastsq. These are SciPy public-wrapper results.\n"
    )
    columns = ["id", "api", "jac", "options", "x0", "status", "success", "nfev", "njev", "x", "fun"]
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows())
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare regenerated rows with committed data")
    args = parser.parse_args()
    actual = render()
    if not args.check:
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_text(actual)
        print(f"wrote {DATA.relative_to(ROOT)}")
        return 0
    from reference_data import check, parse_csv

    if not DATA.exists():
        print(f"missing committed reference data: {DATA}")
        return 1
    old_columns, old_rows = parse_csv(DATA.read_text())
    new_columns, new_rows = parse_csv(actual)
    if old_columns != new_columns:
        print(f"columns differ: committed={old_columns} regenerated={new_columns}")
        return 1
    bad = 0
    exact = ["api", "jac", "options", "x0", "status", "success", "nfev", "njev"]
    for old, new in zip(old_rows, new_rows):
        for column in exact:
            if old[column] != new[column]:
                print(f"{old['id']}: {column} differs: committed={old[column]} regenerated={new[column]}")
                bad += 1
    bad += check(old_rows, new_rows, ["x", "fun"], SCIPY_REPRO_RTOL, {})
    if bad:
        return 1
    print(f"SciPy {scipy.__version__} root rows match the committed data (relative tolerance {SCIPY_REPRO_RTOL:g}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
