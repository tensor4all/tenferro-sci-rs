# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate the reference data for `tenferro-krylov` (eigsh, cg, gmres parity and dense ground truth).

Run from the repository root:

    uv run scripts/gen_krylov_reference.py            # regenerate the CSVs
    uv run scripts/gen_krylov_reference.py --check    # CI: compare, write nothing

Outputs (committed; regenerating them is a separate commit), in
crates/tenferro-krylov/tests/data/:

* cases.csv  -- one row per case: the problem (generator, size, seeds, shift), the solver
                settings both sides use, and SciPy's outcome (``converged``, or the
                ``info`` / exception it reported)
* values.csv -- long format ``case,quantity,index,re,im``:
    - ``dense_eigenvalue``: the ``howmany`` eigenvalues selected by ``which`` from
      ``numpy.linalg.eigh`` of the dense matrix, ascending (ground truth)
    - ``dense_gap``: for each of them, the distance to the nearest other eigenvalue
    - ``dense_eigenvector_<k>``: the unit eigenvector of ``dense_eigenvalue`` ``k``
    - ``scipy_eigenvalue``: ``scipy.sparse.linalg.eigsh`` on the same matrix and start
      vector, ascending
    - ``dense_solution``: ``scipy.linalg.solve(a0*I + a1*A, b)`` (ground truth)
    - ``scipy_solution``: ``scipy.sparse.linalg.cg`` / ``gmres`` on the same system,
      ``x0 = 0``, absolute tolerance ``tol`` (``rtol = 0``)

The matrices and vectors are not stored: both this script and the Rust tests
(``tests/common/mod.rs``) build them from one integer generator (a 64-bit LCG,
PCG's multiplier and increment), whose draws ``k`` in ``[-1024, 1024]`` become the
dyadic rationals ``k/1024``. Every entry is therefore exact in binary floating point,
and both sides start from bit-identical problems without libm or a random-number
library. Generators (``d`` is a diagonal, ``B`` an ``n x n`` matrix of draws taken
column by column, real part then imaginary part for complex dtypes):

* ``sym`` / ``herm``: ``diag(i - 20.25) + (B + B^H)/16``, eigenvalues spread over about
  ``[-21, 20]`` with unit-sized gaps, so ``LM``, ``LA`` and ``SA`` select different sets
* ``spd`` / ``hpd``: ``diag(2 + i/4) + (B + B^H)/16``, Hermitian positive definite
  (checked below)
* ``nonsym``: ``diag(2 + i/4) + B/8``, a well-conditioned non-normal matrix

``--check`` regenerates everything in memory and compares it with the committed
CSVs: case rows exactly; dense values within 1e-12 of the largest magnitude of their
quantity (LAPACK on another host); SciPy's iterative values within 1e-9 of it
(ARPACK and the Krylov solvers run on the host BLAS and stop at a tolerance). The
``#`` header lines (date, versions) are ignored.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import io
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import scipy.linalg
import scipy.sparse.linalg as spla

DATA = Path(__file__).resolve().parent.parent / "crates" / "tenferro-krylov" / "tests" / "data"

MASK = (1 << 64) - 1
MUL = 6364136223846793005
INC = 1442695040888963407


class Lcg:
    """64-bit LCG; draw() returns an integer in [-1024, 1024]. Mirrored in tests/common/mod.rs."""

    def __init__(self, seed: int):
        self.state = seed & MASK

    def draw(self) -> int:
        self.state = (self.state * MUL + INC) & MASK
        return int((self.state >> 33) % 2049) - 1024

    def unit(self) -> float:
        return self.draw() / 1024.0


def draws(seed: int, count: int, complex_: bool) -> np.ndarray:
    g = Lcg(seed)
    if complex_:
        return np.array([complex(g.unit(), g.unit()) for _ in range(count)])
    return np.array([g.unit() for _ in range(count)])


def matrix(generator: str, n: int, seed: int) -> np.ndarray:
    complex_ = generator in ("herm", "hpd", "nonherm")
    b = draws(seed, n * n, complex_).reshape((n, n), order="F")
    i = np.arange(n, dtype=float)
    if generator in ("sym", "herm"):
        return np.diag(i - 20.25) + (b + b.conj().T) / 16
    if generator in ("spd", "hpd"):
        return np.diag(2 + i / 4) + (b + b.conj().T) / 16
    if generator in ("nonsym", "nonherm"):
        return np.diag(2 + i / 4) + b / 8
    raise ValueError(generator)


def vector(n: int, seed: int, complex_: bool) -> np.ndarray:
    return draws(seed, n, complex_)


N = 40
TOL = 1e-11

# (case, dtype, generator, seed_a, seed_b, which, howmany, krylovdim, maxiter, tol)
EIGEN_CASES = [
    ("eig_f64_lm", "f64", "sym", 11, 12, "LM", 3, 20, 100, TOL),
    ("eig_f64_la", "f64", "sym", 11, 12, "LA", 3, 20, 100, TOL),
    ("eig_f64_sa", "f64", "sym", 11, 12, "SA", 3, 20, 100, TOL),
    ("eig_c64_lm", "c64", "herm", 21, 22, "LM", 3, 20, 100, TOL),
    ("eig_c64_la", "c64", "herm", 21, 22, "LA", 3, 20, 100, TOL),
    ("eig_c64_sa", "c64", "herm", 21, 22, "SA", 3, 20, 100, TOL),
    # Not converged: one Krylov space of dimension 6 cannot resolve 3 interior-gapped values to 1e-11.
    ("eig_f64_sa_noconv", "f64", "sym", 11, 12, "SA", 3, 6, 1, TOL),
]

# (case, dtype, solver, generator, seed_a, seed_b, a0, a1, krylovdim, maxiter, tol)
SOLVE_CASES = [
    ("cg_f64", "f64", "cg", "spd", 31, 32, 0.0, 1.0, 0, 200, TOL),
    ("cg_f64_shift", "f64", "cg", "sym", 11, 32, 25.0, 1.0, 0, 200, TOL),
    ("cg_c64", "c64", "cg", "hpd", 41, 42, 0.0, 1.0, 0, 200, TOL),
    ("cg_c64_shift", "c64", "cg", "herm", 21, 42, 25.0, 1.0, 0, 200, TOL),
    ("gmres_f64", "f64", "gmres", "nonsym", 51, 52, 0.0, 1.0, 20, 50, TOL),
    ("gmres_f64_shift", "f64", "gmres", "nonsym", 51, 52, -0.5, 1.5, 20, 50, TOL),
    ("gmres_c64", "c64", "gmres", "nonherm", 61, 62, 0.0, 1.0, 20, 50, TOL),
    ("gmres_c64_shift", "c64", "gmres", "nonherm", 61, 62, complex(1.0, 0.5), 2.0, 20, 50, TOL),
    # Not converged: 3 CG iterations; SciPy's iterate after the same 3 iterations is recorded.
    ("cg_f64_noconv", "f64", "cg", "spd", 31, 32, 0.0, 1.0, 0, 3, TOL),
    # Not converged: one GMRES cycle of dimension 4.
    ("gmres_c64_noconv", "c64", "gmres", "nonherm", 61, 62, 0.0, 1.0, 4, 1, TOL),
]

CASE_FIELDS = [
    "case", "kind", "dtype", "generator", "n", "seed_a", "seed_b", "a0_re", "a0_im", "a1_re", "a1_im",
    "which", "howmany", "krylovdim", "maxiter", "tol", "scipy_outcome",
]  # fmt: skip
VALUE_FIELDS = ["case", "quantity", "index", "re", "im"]

DENSE = ("dense_eigenvalue", "dense_gap", "dense_eigenvector", "dense_solution")


def select(w: np.ndarray, which: str, k: int) -> np.ndarray:
    """Indices of the k eigenvalues selected by `which`, returned in ascending eigenvalue order."""
    if which == "LM":
        idx = np.argsort(-np.abs(w), kind="stable")[:k]
    elif which == "LA":
        idx = np.argsort(-w, kind="stable")[:k]
    elif which == "SA":
        idx = np.argsort(w, kind="stable")[:k]
    else:
        raise ValueError(which)
    return idx[np.argsort(w[idx], kind="stable")]


def num(x: complex | float) -> tuple[str, str]:
    z = complex(x)
    return repr(float(z.real)), repr(float(z.imag))


def eigen_case(row, cases, values):
    case, dtype, gen, sa, sb, which, k, kd, maxiter, tol = row
    a = matrix(gen, N, sa)
    v0 = vector(N, sb, dtype == "c64")
    w, z = np.linalg.eigh(a)
    assert np.allclose(a, a.conj().T, rtol=0, atol=0)
    idx = select(w, which, k)
    for j, i in enumerate(idx):
        values.append((case, "dense_eigenvalue", j, *num(w[i])))
        gap = np.min(np.abs(np.delete(w, i) - w[i]))
        values.append((case, "dense_gap", j, *num(gap)))
        for c in range(N):
            values.append((case, f"dense_eigenvector_{j}", c, *num(z[c, i])))
    # ARPACK's own space size and restart count: ncv = krylovdim, and maxiter (ARPACK restarts) large
    # enough to converge to its tol = 0 (machine precision). The non-converged case instead gets
    # ARPACK's maxiter = 1 and records that ARPACK reports no convergence either.
    try:
        ws = spla.eigsh(a, k=k, which=which, v0=v0, ncv=kd, maxiter=1 if case.endswith("_noconv") else 1000,
                        tol=0 if not case.endswith("_noconv") else tol, return_eigenvectors=False)  # fmt: skip
        outcome = "converged"
        for j, x in enumerate(np.sort(ws)):
            values.append((case, "scipy_eigenvalue", j, *num(x)))
    except spla.ArpackNoConvergence as e:
        outcome = f"ArpackNoConvergence:{len(e.eigenvalues)}"
    cases.append({
        "case": case, "kind": "eigsh", "dtype": dtype, "generator": gen, "n": N, "seed_a": sa,
        "seed_b": sb, "a0_re": 0.0, "a0_im": 0.0, "a1_re": 1.0, "a1_im": 0.0, "which": which,
        "howmany": k, "krylovdim": kd, "maxiter": maxiter, "tol": tol, "scipy_outcome": outcome,
    })  # fmt: skip


def solve_case(row, cases, values):
    case, dtype, solver, gen, sa, sb, a0, a1, kd, maxiter, tol = row
    a = matrix(gen, N, sa)
    b = vector(N, sb, dtype == "c64")
    m = a0 * np.eye(N) + a1 * a
    if solver == "cg":
        assert np.allclose(m, m.conj().T, rtol=0, atol=0)
        assert np.linalg.eigvalsh(m).min() > 0.1, case
    x = scipy.linalg.solve(m, b)
    for c in range(N):
        values.append((case, "dense_solution", c, *num(x[c])))
    x0 = np.zeros(N, dtype=complex if dtype == "c64" else float)
    if solver == "cg":
        xs, info = spla.cg(m, b, x0=x0, rtol=0.0, atol=tol, maxiter=maxiter)
    else:
        xs, info = spla.gmres(m, b, x0=x0, rtol=0.0, atol=tol, restart=kd, maxiter=maxiter)
    outcome = "converged" if info == 0 else f"info:{info}"
    for c in range(N):
        values.append((case, "scipy_solution", c, *num(xs[c])))
    a0c = complex(a0)
    cases.append({
        "case": case, "kind": solver, "dtype": dtype, "generator": gen, "n": N, "seed_a": sa,
        "seed_b": sb, "a0_re": a0c.real, "a0_im": a0c.imag, "a1_re": float(a1), "a1_im": 0.0,
        "which": "", "howmany": 0, "krylovdim": kd, "maxiter": maxiter, "tol": tol, "scipy_outcome": outcome,
    })  # fmt: skip


def header() -> str:
    return (
        f"# generated by scripts/gen_krylov_reference.py on {datetime.date.today().isoformat()}\n"
        f"# scipy {scipy.__version__}, numpy {np.__version__}, python {platform.python_version()}\n"
    )


def render(cases, values) -> tuple[str, str]:
    out_c = io.StringIO()
    w = csv.DictWriter(out_c, CASE_FIELDS, lineterminator="\n")
    w.writeheader()
    for r in cases:
        w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    out_v = io.StringIO()
    w2 = csv.writer(out_v, lineterminator="\n")
    w2.writerow(VALUE_FIELDS)
    w2.writerows(values)
    return out_c.getvalue(), out_v.getvalue()


def read(text: str) -> list[dict]:
    return list(csv.DictReader(line for line in io.StringIO(text) if not line.startswith("#")))


def check(cases_text: str, values_text: str, data: Path) -> int:
    problems = []
    old_c = read((data / "cases.csv").read_text())
    new_c = read(cases_text)
    if old_c != new_c:
        problems.append("cases.csv differs:")
        for o, n in zip(old_c, new_c):
            if o != n:
                problems.append(f"  committed  {o}\n  regenerated {n}")
        if len(old_c) != len(new_c):
            problems.append(f"  {len(old_c)} committed rows, {len(new_c)} regenerated")
    old_v = read((data / "values.csv").read_text())
    new_v = read(values_text)
    key = lambda r: (r["case"], r["quantity"], int(r["index"]))  # noqa: E731
    if [key(r) for r in old_v] != [key(r) for r in new_v]:
        problems.append("values.csv: the (case, quantity, index) keys differ")
    else:
        scale: dict[tuple[str, str], float] = {}
        for r in new_v:
            q = (r["case"], r["quantity"].rsplit("_", 1)[0] if r["quantity"][-1].isdigit() else r["quantity"])
            scale[q] = max(scale.get(q, 0.0), abs(complex(float(r["re"]), float(r["im"]))))
        for o, n in zip(old_v, new_v):
            quantity = n["quantity"]
            base = quantity.rsplit("_", 1)[0] if quantity[-1].isdigit() else quantity
            rel = 1e-12 if base in DENSE else 1e-9
            s = max(scale[(n["case"], base)], 1.0)
            d = abs(complex(float(o["re"]), float(o["im"])) - complex(float(n["re"]), float(n["im"])))
            if base == "dense_eigenvector" or base.startswith("dense_eigenvector"):
                # Eigenvectors are compared up to phase, per vector, below.
                continue
            if not d <= rel * s:
                problems.append(f"values.csv {key(n)}: committed {o['re']},{o['im']} "
                                f"regenerated {n['re']},{n['im']} (|diff| {d:.3e} > {rel:g} x {s:.3g})")  # fmt: skip
        vec: dict[tuple[str, str], tuple[list[complex], list[complex]]] = {}
        for o, n in zip(old_v, new_v):
            if n["quantity"].startswith("dense_eigenvector_"):
                a, b = vec.setdefault((n["case"], n["quantity"]), ([], []))
                a.append(complex(float(o["re"]), float(o["im"])))
                b.append(complex(float(n["re"]), float(n["im"])))
        for k, (a, b) in vec.items():
            overlap = abs(np.vdot(np.array(a), np.array(b)))
            if not abs(1 - overlap) <= 1e-12:
                problems.append(f"values.csv {k}: |<committed, regenerated>| = {overlap!r}")
    if problems:
        print("\n".join(problems))
        return 1
    print(f"OK: {len(new_c)} cases and {len(new_v)} values match the committed data in {data}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed CSVs, write nothing")
    ap.add_argument("--data", type=Path, default=DATA, help="directory of the CSVs")
    args = ap.parse_args()
    print(f"scipy {scipy.__version__}, numpy {np.__version__}, python {platform.python_version()}")
    cases: list[dict] = []
    values: list[tuple] = []
    for row in EIGEN_CASES:
        eigen_case(row, cases, values)
    for row in SOLVE_CASES:
        solve_case(row, cases, values)
    cases_text, values_text = render(cases, values)
    if args.check:
        return check(cases_text, values_text, args.data)
    args.data.mkdir(parents=True, exist_ok=True)
    (args.data / "cases.csv").write_text(header() + cases_text)
    (args.data / "values.csv").write_text(header() + values_text)
    for r in cases:
        print(f"  {r['case']:<20} {r['scipy_outcome']}")
    print(f"wrote {len(cases)} cases and {len(values)} values to {args.data}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
