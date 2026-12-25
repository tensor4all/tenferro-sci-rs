# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate and check the small-initial-radius ``leastsq`` references (#307).

Run with ``uv run scripts/gen_minpack_lm_small_radius_reference.py`` to write the
rows, or add ``--check``.

Each row is SciPy 1.16.3 ``leastsq`` from ``x0 = 0`` with ``maxfev=2``, so the
returned point is the first trial step. A small ``factor`` gives a small trust
radius and therefore a damping far larger than ``R``. The systems use only
scalar arithmetic.
"""

from __future__ import annotations

import argparse
import csv
import io
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize

from reference_data import check, header, parse_csv, vector_cell

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates/tsci-optimize/tests/data/minpack/lm_small_radius.csv"
# Regeneration on another host, relative per component.
RTOL = 32 * np.finfo(float).eps


def linear(x):
    a, b = float(x[0]), float(x[1])
    return np.array([a + 2.0 * b - 1.0, 3.0 * a + 4.0 * b - 2.0, 5.0 * a + 7.0 * b - 3.0])


def linear_jac(_x):
    return np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]])


def coupled(x):
    a, b = float(x[0]), float(x[1])
    return np.array([10.0 * (b - a * a) + 1.0, 1.0 - a - 3.0 * b])


def coupled_jac(x):
    return np.array([[-20.0 * float(x[0]), 10.0], [-1.0, -3.0]])


SYSTEMS = {"linear": (linear, linear_jac), "coupled": (coupled, coupled_jac)}


def rows():
    result = []
    for system, (fun, jac) in SYSTEMS.items():
        for factor in (1e-6, 1e-10, 1e-14):
            x, _, info, _, status = optimize.leastsq(
                fun, np.zeros(2), Dfun=jac, full_output=True, factor=factor, maxfev=2
            )
            assert np.all(x != 0.0), "the first trial must be accepted"
            result.append({
                "id": f"{system}_{factor:g}",
                "system": system,
                "factor": repr(factor),
                "status": str(int(status)),
                "nfev": str(int(info["nfev"])),
                "x": vector_cell(x),
            })
    return result


def render(values):
    out = io.StringIO()
    out.write(header("scripts/gen_minpack_lm_small_radius_reference.py",
                     scipy=scipy.__version__, numpy=np.__version__,
                     python=platform.python_version()))
    writer = csv.DictWriter(out, fieldnames=list(values[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(values)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = rows()
    if not args.check:
        DATA.write_text(render(values))
        print(f"wrote {DATA.relative_to(ROOT)}: {len(values)} rows")
        return
    _, recorded = parse_csv(DATA.read_text())
    exact = ["system", "factor", "status", "nfev"]
    bad = check(recorded, values, ["x"], RTOL, {})
    bad += sum(o[k] != n[k] for o, n in zip(recorded, values) for k in exact)
    if bad:
        sys.exit(f"{bad} differences from {DATA.relative_to(ROOT)}")
    print(f"ok: {len(values)} rows")


if __name__ == "__main__":
    main()
