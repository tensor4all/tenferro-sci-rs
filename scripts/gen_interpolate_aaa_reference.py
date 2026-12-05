# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate the SciPy reference data for `tsci_interpolate::aaa` (SciPy's `scipy.interpolate.AAA`).

Run from the repository root:

    uv run scripts/gen_interpolate_aaa_reference.py                  # regenerate cases.csv from the frozen inputs.csv
    uv run scripts/gen_interpolate_aaa_reference.py --check          # compare with the committed cases.csv, write nothing
    uv run scripts/gen_interpolate_aaa_reference.py --write-inputs   # bless: regenerate and rewrite inputs.csv (reviewed!)

Target: SciPy v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34 (the commit tag ``v1.16.3`` points to; the tag object
is 56e567e70ccad213d04ab04e7cfe7365562a71f1), file ``scipy/interpolate/_bary_rational.py`` (class ``AAA`` and its base
``_BarycentricRational``). The generator refuses to run against any other copy of that file (sha256 below).

Every row is one call ``AAA(x, y, rtol=..., max_terms=..., clean_up=..., clean_up_tol=...)`` of that SciPy, or, for the rows
whose ``snapshot`` is ``after_clean_up``, the state after a further ``r.clean_up(tol)`` on the object of the row named by
``input_of``. A row records the input (``x``, ``y``, the options), the outcome (``status``: ``ok`` or SciPy's exception, with
its message), the warnings SciPy raised, and for ``ok`` rows ``support_points``, ``support_values``, ``weights``, ``errors``
(SciPy's ``r.errors``), ``poles()``, ``residues()``, ``roots()`` and ``r(grid)`` on a fixed grid that contains the support
points (the interpolation conditions), +/-inf and NaN.

The weights of AAA are the singular vector of a smallest singular value, so they are defined only up to a scalar factor (a
sign for real data, a phase for complex data); ``poles``, ``residues``, ``roots`` and ``r`` do not depend on it. The Rust tests
compare the weights after fitting that factor.

Floats are written with ``repr(float(x))`` (shortest round-trip), vectors ``;``-separated, ``inf``/``-inf``/``nan`` spelled
out, an empty vector as an empty cell. Complex vectors are stored as two columns (``*_re``, ``*_im``). No cell contains a comma
or a quote. The ``#`` header lines record the versions and the date.

The inputs (``x``, ``y``) are FROZEN in ``inputs.csv`` next to ``cases.csv`` (#56): one row per case (the ``fit`` rows; an
``after_clean_up`` row takes its input from the case named by ``input_of``), columns ``id,x_re,x_im,y_re,y_im``, ``repr(float)``,
``;``-joined. They were first produced by the numpy formulas in ``build()`` (no random numbers), but numpy's transcendental
functions differ in the last bit between CPUs, so the default run and ``--check`` read ``inputs.csv`` and never recompute them.
Only ``--write-inputs`` evaluates the formulas and rewrites ``inputs.csv``; that changes the input of every downstream row and is
a deliberate, reviewed commit, never done by CI. ``--check`` writes nothing, fails if ``inputs.csv`` is missing or its header or
row set does not match the case table in ``build()``, and compares the SciPy outputs computed from the frozen inputs. The Rust
tests read the inputs from ``cases.csv``; the default run and ``--check`` both assert that the input columns of ``cases.csv`` are
string-identical to ``inputs.csv``, so the generator and the tests cannot drift.
"""

from __future__ import annotations

import argparse
import cmath
import datetime
import hashlib
import math
import platform
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import reference_data
import scipy
import scipy.interpolate._bary_rational as br
from scipy.interpolate import AAA

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "crates" / "tsci-interpolate" / "tests" / "data" / "aaa"
DATA = DATA_DIR / "cases.csv"
INPUTS = DATA_DIR / "inputs.csv"

SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
BARY_SHA256 = "5fbaad29bf2fc497d71d0d105e7bb026f58a720a6963df1c1a2c01e55ac70f02"

# Reproducibility of SciPy across platforms (LAPACK, libm), used by --check only: relative per number, with an absolute floor
# for the entries that are rounding noise (the last errors, the zero entries of a vector).
CHECK_REL = 1e-6
CHECK_ABS = 1e-9


# The items of --check that do not reproduce within CHECK_REL across runners (#58), keyed by (row id, quantity): an eigenvalue
# quantity of eigen_rels (`poles`, `residues`, `roots`) or a column. Every other compared number keeps CHECK_REL / CHECK_ABS. A
# listed item still fails beyond its bound, and --check prints its observed tolerance on every run, so a drift shows in the log
# before it trips; an entry that matches no compared quantity fails as stale.
#
# Measured (the `needed rel` that --check prints) against the committed data on the two GitHub ubuntu-24.04 runner types (#58):
# Intel Xeon 6975P-C reproduces the data exactly (0 on every item, 5 runs of PR #69's CI run 46944669016); AMD EPYC 7763 (job
# 143694732939 of the same run) gives the values in the comments, as does a local AMD Zen 3 host (OpenBLAS kernels Zen and
# Haswell, 1 and 4 threads: identical). Each bound is about 3x that, rounded up to 1, 2 or 5 times a power of ten. OpenBLAS's pre-AVX2 kernels (Sandybridge, Nehalem, Prescott)
# move these items up to 200x further and two more rows past CHECK_REL; no CI runner uses them, and --check does not claim them.
_SVD = "AAA weights come from an SVD; the pole set is not reproducible at CHECK_REL across LAPACK/BLAS builds"
CHECK_EXCEPTIONS: dict[tuple[str, str], reference_data.ToleranceException] = {
    # a pole inside the interval: r is evaluated next to it, the residue is that of a pole the fit only approximates
    ("pole_on_interval", "residues"): reference_data.ToleranceException(5e-6, _SVD),  # 1.5e-6
    ("pole_on_interval", "val_re"): reference_data.ToleranceException(5e-6, _SVD),  # 1.5e-6
    # rtol = 1e-13 on tan: the smallest singular values are ~1e-13, so the weights carry few significant digits
    ("tan_spiral", "poles"): reference_data.ToleranceException(1e-2, _SVD),  # 2.3e-3
    ("tan_spiral", "residues"): reference_data.ToleranceException(2e-2, _SVD),  # 4.5e-3
    ("tan_spiral", "roots"): reference_data.ToleranceException(1e-3, _SVD),  # 2.9e-4
    ("tan_spiral", "val_re"): reference_data.ToleranceException(1e-1, _SVD),  # 2.5e-2
    ("tan_spiral", "val_im"): reference_data.ToleranceException(2e-3, _SVD),  # 4.3e-4
    # the saturated fit (rtol = 0, 30 terms): every residual is rounding; the .after row is the same state (no doublet found)
    ("froissart_30_none_found", "poles"): reference_data.ToleranceException(1e-5, _SVD),  # 2.8e-6
    ("froissart_30_none_found", "residues"): reference_data.ToleranceException(1e-4, _SVD),  # 1.8e-5
    ("froissart_30_none_found", "roots"): reference_data.ToleranceException(1e-5, _SVD),  # 3.2e-6
    ("froissart_30_none_found.after", "poles"): reference_data.ToleranceException(1e-5, _SVD),  # 2.8e-6
    ("froissart_30_none_found.after", "residues"): reference_data.ToleranceException(1e-4, _SVD),  # 1.8e-5
    ("froissart_30_none_found.after", "roots"): reference_data.ToleranceException(1e-5, _SVD),  # 3.2e-6
}

COLUMNS = [
    "id", "snapshot", "input_of", "group", "dtype", "rtol", "max_terms", "clean_up", "clean_up_tol", "clean_up_arg",
    "x_re", "x_im", "y_re", "y_im",
    "status", "error_message", "warn_not_converged", "warn_doublets", "clean_up_count", "n_kept",
    "sp_re", "sp_im", "sv_re", "sv_im", "w_re", "w_im", "errors",
    "poles_re", "poles_im", "res_re", "res_im", "roots_re", "roots_im",
    "grid_re", "grid_im", "val_re", "val_im",
]


INPUT_COLUMNS = ["x_re", "x_im", "y_re", "y_im"]
INPUTS_HEADER = ",".join(["id"] + INPUT_COLUMNS)
INPUTS_TITLE = "# Frozen inputs of the AAA reference data"


class InputsError(Exception):
    """The frozen inputs are missing, malformed, or do not match the case table or cases.csv."""


def fl(x) -> str:
    return reference_data.float_cell(x)


def vec(a) -> str:
    return reference_data.vector_cell(np.ravel(np.asarray(a, dtype=float)))


def cvec(a) -> tuple[str, str]:
    a = np.ravel(np.asarray(a))
    return vec(a.real), vec(a.imag if np.iscomplexobj(a) else np.zeros(a.shape))


def opt(v) -> str:
    return "none" if v is None else fl(v)


def decode(cells: dict[str, str]):
    """(x, y) from the four cells of an inputs row: complex iff some imaginary part is non-zero, else float."""

    def one(re_: str, im: str):
        r = [float(t) for t in re_.split(";")] if re_ else []
        i = [float(t) for t in im.split(";")] if im else []
        if len(r) != len(i):
            raise InputsError(f"{re_[:20]!r}...: real and imaginary part differ in length")
        if any(v != 0.0 for v in i):
            a = np.empty(len(r), dtype=complex)
            a.real, a.imag = r, i
            return a
        return np.array(r, dtype=float)

    return one(cells["x_re"], cells["x_im"]), one(cells["y_re"], cells["y_im"])


class Inputs:
    """The inputs of the cases: frozen cells read from inputs.csv, or (frozen=None, --write-inputs) the computed ones."""

    def __init__(self, frozen: dict[str, dict[str, str]] | None):
        self.frozen = frozen
        self.cells: dict[str, dict[str, str]] = {}  # in case-table order

    def resolve(self, cid, x, y):
        """Register case `cid` and return its (x, y): the frozen ones, or the computed ones (checked to survive the text)."""
        assert cid not in self.cells, f"duplicate case id {cid}"
        if self.frozen is None:
            cells = {}
            cells["x_re"], cells["x_im"] = cvec(np.asarray(x))
            cells["y_re"], cells["y_im"] = cvec(np.asarray(y))
            got = decode(cells)
            for a, b in zip((np.asarray(x), np.asarray(y)), got):
                if a.dtype != b.dtype:
                    raise InputsError(f"{cid}: dtype {a.dtype} would be read back as {b.dtype} (all-zero imaginary part)")
        else:
            if cid not in self.frozen:
                raise InputsError(f"case {cid!r} of the case table has no row in the inputs file")
            cells = self.frozen[cid]
        self.cells[cid] = cells
        return decode(cells)

    def get(self, cid):
        return decode(self.cells[cid])

    def finish(self):
        if self.frozen is not None and list(self.frozen) != list(self.cells):
            missing = [c for c in self.cells if c not in self.frozen]
            extra = [c for c in self.frozen if c not in self.cells]
            raise InputsError(
                f"row set of the inputs file differs from the case table: rows not in the case table {extra}, "
                f"cases without a row {missing}" + ("" if missing or extra else " (same rows, different order)"))

    def to_text(self) -> str:
        head = [
            f"{INPUTS_TITLE} `cases.csv`: one row per `fit` row; the `after_clean_up` rows take theirs from `input_of`.",
            "# Re-blessing this file changes the inputs every downstream row is computed from: a deliberate, reviewed commit, "
            "never done by CI (#56).",
            f"# NumPy {np.__version__}, Python {platform.python_version()}, {platform.system()} {platform.machine()}",
            f"# written {datetime.date.today().isoformat()} by scripts/gen_interpolate_aaa_reference.py --write-inputs",
            INPUTS_HEADER,
        ]
        body = [",".join([cid] + [c[k] for k in INPUT_COLUMNS]) for cid, c in self.cells.items()]
        return "\n".join(head + body) + "\n"


def load_inputs(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise InputsError(f"inputs file {path} is missing (bless it with --write-inputs, as a reviewed commit)")
    lines = path.read_text().splitlines()
    if not lines or not lines[0].startswith(INPUTS_TITLE):
        raise InputsError(f"{path}: first line is not the '{INPUTS_TITLE}' header")
    body = [ln for ln in lines if not ln.startswith("#")]
    if not body or body[0] != INPUTS_HEADER:
        raise InputsError(f"{path}: wrong column header {body[0] if body else '(none)'!r}, expected {INPUTS_HEADER!r}")
    out: dict[str, dict[str, str]] = {}
    for ln in body[1:]:
        f = ln.split(",")
        if len(f) != len(INPUT_COLUMNS) + 1:
            raise InputsError(f"{path}: row {f[0]!r} has {len(f)} fields, expected {len(INPUT_COLUMNS) + 1}")
        if f[0] in out:
            raise InputsError(f"{path}: duplicate row {f[0]!r}")
        out[f[0]] = dict(zip(INPUT_COLUMNS, f[1:]))
    return out


def assert_cases_inputs(cases_lines: list[str], frozen: dict[str, dict[str, str]], label: str) -> None:
    """The input columns of the rows of cases.csv (`#` lines stripped) are string-identical to the frozen inputs."""
    names = cases_lines[0].split(",")
    problems = []
    seen = []
    for ln in cases_lines[1:]:
        r = dict(zip(names, ln.split(",")))
        if r["snapshot"] == "fit":
            seen.append(r["id"])
            want = frozen.get(r["id"])
            if want is None:
                problems.append(f"{r['id']}: no row in the inputs file")
            else:
                problems += [f"{r['id']}: column {c} differs from the inputs file" for c in INPUT_COLUMNS if r[c] != want[c]]
        else:
            problems += [f"{r['id']}: input column {c} not empty on an {r['snapshot']} row" for c in INPUT_COLUMNS if r[c]]
    problems += [f"{c}: row of the inputs file has no fit row in {label}" for c in frozen if c not in seen]
    if problems:
        raise InputsError(f"input columns of {label} are not string-identical to the inputs file:\n  " + "\n  ".join(problems))


def run(x, y, rtol=None, max_terms=100, clean_up=True, clean_up_tol=1e-13):
    """One SciPy call; returns (object or None, error or None, warning messages)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            r = AAA(x, y, rtol=rtol, max_terms=max_terms, clean_up=clean_up, clean_up_tol=clean_up_tol)
            err = None
        except Exception as e:  # SciPy refuses the input
            r, err = None, e
    return r, err, [str(i.message) for i in w if issubclass(i.category, RuntimeWarning)]


def grid_for(r, x, complex_data):
    sp = np.asarray(r.support_points)
    if complex_data:
        t = np.linspace(0, 2 * np.pi, 13)[:-1]
        g = np.concatenate([1.3 * np.exp(1j * t), 0.45 * np.exp(1j * t) + 0.1 + 0.05j, [0.3 + 0.2j]])
        extra = np.array([complex(math.inf, 0), complex(math.nan, 0)])
        return np.concatenate([g, sp.astype(complex), extra])
    xr = np.asarray(x, dtype=float)
    lo, hi = float(xr.min()), float(xr.max())
    pad = 0.2 * (hi - lo if hi > lo else 1.0)
    g = np.linspace(lo - pad, hi + pad, 31)
    return np.concatenate([g, sp.astype(float), [math.inf, -math.inf, math.nan]])


def state_columns(r, x, complex_data):
    """The columns that describe a fitted object."""
    z = np.asarray(r.support_points)
    out = {}
    out["sp_re"], out["sp_im"] = cvec(z)
    out["sv_re"], out["sv_im"] = cvec(r.support_values)
    out["w_re"], out["w_im"] = cvec(r.weights)
    out["errors"] = vec(r.errors)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["poles_re"], out["poles_im"] = cvec(r.poles())
        out["res_re"], out["res_im"] = cvec(r.residues())
        out["roots_re"], out["roots_im"] = cvec(r.roots())
        g = grid_for(r, x, complex_data)
        out["grid_re"], out["grid_im"] = cvec(g)
        out["val_re"], out["val_im"] = cvec(r(g))
    out["n_kept"] = str(np.size(r._points))
    return out


def blank():
    return {c: "" for c in COLUMNS}


def case_rows(inputs, cid, group, x, y, rtol=None, max_terms=100, clean_up=True, clean_up_tol=1e-13, post_clean_up=None):
    # post_clean_up: one tolerance or a list; each is applied to its own fresh (identical) fit, giving the rows `<id>.after`,
    # `<id>.after2`, ... that all name the same `fit` row in `input_of`
    x, y = inputs.resolve(cid, x, y)  # the frozen input of this case; the computed (x, y) only with --write-inputs
    complex_data = bool(np.iscomplexobj(x) or np.iscomplexobj(y))
    r, err, warns = run(x, y, rtol, max_terms, clean_up, clean_up_tol)
    row = blank()
    row.update(id=cid, snapshot="fit", group=group, dtype="complex" if complex_data else "real", rtol=opt(rtol),
               max_terms=str(max_terms), clean_up="true" if clean_up else "false", clean_up_tol=fl(clean_up_tol))
    row["x_re"], row["x_im"] = cvec(x)
    row["y_re"], row["y_im"] = cvec(y)
    row["warn_not_converged"] = str(any("failed to converge" in m for m in warns)).lower()
    dbl = [int(m.split()[0]) for m in warns if "Froissart" in m]
    row["warn_doublets"] = str(dbl[0] if dbl else 0)
    if err is not None:
        row["status"] = "error"
        row["error_message"] = f"{type(err).__name__}: {err}".replace(",", " ").replace("\n", " ")
        return [row]
    row["status"] = "ok"
    row.update(state_columns(r, x, complex_data))
    rows = [row]
    tols = [] if post_clean_up is None else (post_clean_up if isinstance(post_clean_up, list) else [post_clean_up])
    for k, tol in enumerate(tols):
        rk, _, _ = run(x, y, rtol, max_terms, clean_up, clean_up_tol)  # a fresh fit: clean_up changes the object
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            ni = rk.clean_up(tol)
        row2 = blank()
        row2.update(id=cid + (".after" if k == 0 else f".after{k + 1}"), snapshot="after_clean_up", input_of=cid, group=group,
                    dtype=row["dtype"], status="ok", clean_up_arg=fl(tol), clean_up_count=str(ni))
        row2["warn_doublets"] = str(ni)
        row2.update(state_columns(rk, x, complex_data))
        rows.append(row2)
    return rows


def converged_terms(x, y, **kw):
    r, err, _ = run(x, y, **kw)
    assert err is None
    return len(r.errors)


def build(inputs: Inputs):
    rows = []
    add = lambda *a, **k: rows.extend(case_rows(inputs, *a, **k))  # noqa: E731

    # --- smooth functions on the real line, SciPy's defaults ------------------------------------------------------------
    x = np.linspace(0.0, 1.0, 30)
    add("exp_real", "smooth", x, np.exp(x))
    x = np.linspace(-1.1, 0.9, 60)  # not symmetric about 0: the greedy argmax has no exact ties
    add("runge_real", "smooth", x, 1.0 / (1.0 + 25.0 * x**2))
    x = np.linspace(0.0, 1.0, 100)  # pole at 0.3 on the interval, not on the grid
    add("pole_on_interval", "pole", x, 1.0 / (x - 0.3) + np.exp(x))
    x = np.linspace(-1.1, 0.9, 200)
    add("abs_x_rtol1e-8", "nonsmooth", x, np.abs(x), rtol=1e-8)
    x = np.linspace(0.0, 1.0, 41)
    add("explicit_rtol_1e-6", "smooth", x, np.exp(x) * np.cos(3.0 * x), rtol=1e-6)

    # --- complex data -------------------------------------------------------------------------------------------------
    z = np.exp(np.linspace(-0.5, 0.5 + 6j * np.pi, 240))  # SciPy docstring example 2, fewer points and turns
    add("tan_spiral", "complex", z, np.tan(np.pi * z / 2), rtol=1e-13)
    # A Green's function G(iw_n) = sum_i a_i / (iw_n - e_i) on fermionic Matsubara frequencies: three real poles.
    beta = 20.0
    n = np.arange(0, 40)
    iw = 1j * (2 * n + 1) * np.pi / beta
    eps = np.array([-1.0, 0.2, 0.9])
    a = np.array([0.3, 0.5, 0.2])
    add("green_matsubara", "complex", iw, (a[None, :] / (iw[:, None] - eps[None, :])).sum(axis=1))
    # SciPy docstring example 3: Froissart doublets of log(2 + z^4) / (1 - 16 z^4), rtol=0 (cannot converge). The points are
    # the roots of unity warped by u -> u**1.2: on the exact roots of unity f takes every value four times and the greedy
    # selection has exact ties. Once the fit is at rounding level (rtol=0 keeps adding terms) the weights are rounding noise
    # (SciPy's own LAPACK returns an exact zero weight, which it then drops), so these rows are NOT compared support point for
    # support point beyond a prefix; the `.after` rows are used differently: the Rust test builds the state of the `fit` row and
    # calls clean_up(tol) on it. The clean_up_tol of each row lies in a wide gap of the ratio |res|/dist/gmean(|f|) of that
    # state (the nearest ratio is more than 3 decades away on either side), where every correct implementation agrees.
    u = np.linspace(0, 1, num=200, endpoint=False) ** 1.2
    zc = np.exp(2j * np.pi * u)
    fc = np.log(2 + zc**4) / (1 - 16 * zc**4)
    add("froissart_30_none_found", "doublets", zc, fc, rtol=0, max_terms=30, clean_up=False, post_clean_up=1e-13)
    # The second tolerance of the 45-term row, 7e-3, is for the distance in the clean_up test: SciPy divides the residue by the
    # distance from the pole to the nearest sample, and the three tolerances of the other rows flag the same poles with or without
    # that division. At 7e-3 the three doublets are flagged (ratios about 1e-13); the nearest pole above the tolerance is a real
    # one, at 1.9e-2 (a factor 2.6 away), so on SciPy's own state the flagged set does not depend on the eigensolver. Without the division
    # the flagged set is different (SciPy's data: 6 poles; the ratios of the formula without it lie within 8% of the tolerance,
    # 6.5e-3 to 7.2e-3, so the count is not pinned, only that it is not 3).
    add("froissart_45_three_doublets", "doublets", zc, fc, rtol=0, max_terms=45, clean_up=False, post_clean_up=[1e-7, 7e-3])
    add("froissart_50_eight_doublets", "doublets", zc, fc, rtol=0, max_terms=50, clean_up=False, post_clean_up=1e-5)
    add("froissart_50_cleanup_in_fit", "doublets", zc, fc, rtol=0, max_terms=50, clean_up=True, clean_up_tol=1e-5)

    # --- the paths that SciPy only warns about, and the edge of that warning ----------------------------------------------
    x = np.linspace(0.0, 1.0, 30)
    add("max_terms_reached", "warning", x, np.exp(x), rtol=1e-14, max_terms=3)
    k = converged_terms(*inputs.get("max_terms_reached"), rtol=1e-6)
    add("converged_on_last_term", "warning", x, np.exp(x), rtol=1e-6, max_terms=k)  # SciPy warns although it converged
    add("converged_one_term_spare", "warning", x, np.exp(x), rtol=1e-6, max_terms=k + 1)
    add("max_terms_1", "warning", x, np.exp(x), max_terms=1)

    # --- small and degenerate inputs that SciPy accepts -----------------------------------------------------------------
    add("one_point", "small", [1.0], [2.0])
    add("two_points", "small", [1.0, 2.0], [2.0, 5.0])
    add("three_points", "small", [1.0, 2.0, 3.0], [2.0, 5.0, 1.0])
    add("constant", "small", np.linspace(0, 1, 10), np.ones(10))
    add("zero_function", "small", np.linspace(0, 1, 10), np.zeros(10))
    x = np.linspace(0.0, 1.0, 8)  # rtol=0 uses every point: fewer rows than columns at the end (null_space branch)
    add("exhaust_points_rtol0", "small", x, np.sin(37.0 * x) + 0.1 * x, rtol=0)
    add("duplicate_x_keeps_first", "small", [1.0, 1.0, 2.0, 3.0, 4.0], [1.0, 9.0, 2.0, 3.0, 5.0])
    ux = np.array([3.0, 1.0, 4.0, 0.5, 2.0, 5.0])  # not sorted; 1/(x+0.5) is rational, not a polynomial (a polynomial has all poles
    add("unsorted_x", "small", ux, 1.0 / (ux + 0.5))  # at infinity and double roots, which no eigensolver agrees on)
    add("nonfinite_y_dropped", "small", [1.0, 2.0, 3.0, 4.0, 5.0], [1.0, math.nan, 2.0, math.inf, 3.0])
    add("complex_x_ordering", "small", [1 + 1j, 1 - 1j, 0 + 2j, 2 + 0j, 1 + 0j], [1.0, 2.0, 3.0, 5.0, 4.0])

    # --- inputs SciPy refuses -----------------------------------------------------------------------------------------
    x = np.linspace(0.0, 1.0, 10)
    add("err_length_mismatch", "refused", [1.0, 2.0], [1.0])
    add("err_x_nan", "refused", [1.0, math.nan, 3.0], [2.0, 5.0, 1.0])
    add("err_x_inf", "refused", [1.0, math.inf, 3.0], [2.0, 5.0, 1.0])
    add("err_max_terms_0", "refused", [1.0, 2.0, 3.0], [2.0, 5.0, 1.0], max_terms=0)
    add("err_empty", "refused", [], [])
    add("err_all_y_nonfinite", "refused", [1.0, 2.0], [math.nan, math.nan])
    add("err_rtol_negative", "refused", x, np.exp(x), rtol=-1.0)
    add("err_rtol_nan", "refused", x, np.exp(x), rtol=math.nan)
    # an unreachable tolerance (atol = inf * 0 = nan) uses every sample: SciPy fails with "argmax of an empty sequence"
    add("err_points_exhausted", "refused", np.linspace(0.0, 1.0, 5), np.zeros(5), rtol=math.inf)
    inputs.finish()
    return rows


def to_csv(rows) -> str:
    head = [
        "# Reference data of `tsci_interpolate::aaa`: SciPy 1.16.3 runs of `scipy.interpolate.AAA`.",
        *reference_data.header(
            "scripts/gen_interpolate_aaa_reference.py",
            scipy=(f"{scipy.__version__} (commit {SCIPY_COMMIT}; file scipy/interpolate/_bary_rational.py; "
                   f"sha256 {BARY_SHA256})"),
            numpy=f"{np.__version__} ({platform.system()} {platform.machine()})",
            python=platform.python_version(),
        ).splitlines(),
        "# Regenerating is a separate commit.",
    ]
    for row in rows:
        assert all('"' not in row[c] for c in COLUMNS)
    return reference_data.write_csv(None, COLUMNS, rows, preamble="\n".join(head) + "\n")


def needed_rel(a: complex, b: complex, floor: float = 0.0) -> float:
    """The smallest relative tolerance `rel` with |a - b| <= CHECK_ABS + rel * max(|a|, |b|, floor): 0 if a and b are equal
    (or both NaN), inf if they cannot pass at any tolerance (one is not finite, or the scale is zero)."""
    if a == b or (cmath.isnan(a) and cmath.isnan(b)):
        return 0.0
    if not (cmath.isfinite(a) and cmath.isfinite(b)):
        return math.inf
    excess = abs(a - b) - CHECK_ABS
    if excess <= 0.0:
        return 0.0
    scale = max(abs(a), abs(b), floor)
    return excess / scale if scale > 0.0 else math.inf


def value_rel(u: float, v: float) -> float:
    """needed_rel of two real entries, where an infinity and a finite value of the same sign beyond FAR agree: `r(+-inf)` of a
    fit with a pole at infinity is `inf` or a huge finite number depending on rounding (`nonfinite_y_dropped`: `1.27e16` in the
    data, `inf` on another runner), as an eigenvalue at infinity is (FAR, below)."""
    for p, q in ((u, v), (v, u)):
        if math.isinf(p) and math.isfinite(q) and abs(q) > FAR and math.copysign(1.0, p) == math.copysign(1.0, q):
            return 0.0
    return needed_rel(u, v)


def column_rel(a: str, b: str) -> float:
    """value_rel of two `;`-joined float cells, the worst entry; inf if their lengths differ or a cell is not a float."""
    if a == b:
        return 0.0
    xs, ys = a.split(";"), b.split(";")
    if len(xs) != len(ys):
        return math.inf
    try:
        return max(value_rel(float(u), float(v)) for u, v in zip(xs, ys))
    except ValueError:
        return math.inf


# The rows whose fit has run into rounding level (rtol = 0 and more terms than the function needs): their support points, weights,
# poles and values are rounding noise even in SciPy. The CI runner's SciPy 1.16.3 returned different support points for exactly
# these rows than the host that generated the data (an exact zero weight in one of them, which SciPy drops), so --check compares
# their input, options, status, convergence warning and samples kept (what does not depend on the noisy state), and not the
# numbers the noise decides.
NOISE_ROWS = {"exhaust_points_rtol0", "froissart_45_three_doublets", "froissart_50_eight_doublets", "froissart_50_cleanup_in_fit"}


# For these rows even the counts derived from the noisy state (doublets found, clean_up_count) depend on the BLAS: the state
# they are computed from is the one that differed between hosts. (The Rust tests compare clean_up_count of the .after rows with the
# committed data; warn_doublets of the rounding-level fit rows is compared by no test, only wired in-fit == manual clean_up.)
NOISE_STATE_COUNTS = {"warn_doublets", "clean_up_count"}


def is_noise(row_id: str, input_of: str) -> bool:
    return row_id in NOISE_ROWS or input_of in NOISE_ROWS


# The columns that must reproduce exactly: the options and the structure of the outcome. The inputs (x_*, y_*) are not here: they
# are frozen in inputs.csv, read and not recomputed, and cases.csv is asserted string-identical to it (assert_cases_inputs).
EXACT = {"id", "snapshot", "input_of", "group", "dtype", "rtol", "max_terms", "clean_up", "clean_up_tol", "clean_up_arg",
         "status", "error_message", "warn_not_converged", "warn_doublets", "clean_up_count", "n_kept"}


# poles(), residues() and roots() come from a generalized eigenvalue problem: the order of the eigenvalues is LAPACK's, and an
# eigenvalue at infinity is `inf` (dropped by SciPy's isfinite) or a huge finite number (kept) depending on rounding. --check
# therefore compares them as unordered sets, after cutting the numerically infinite ones (|value| > FAR times the scale of the
# support points), pairing each residue with its pole.
FAR = 1e12
EIGEN_COLUMNS = {"poles_re", "poles_im", "res_re", "res_im", "roots_re", "roots_im"}


def complex_list(cells: dict[str, str], name: str) -> list[complex]:
    re_, im_ = cells[f"{name}_re"], cells[f"{name}_im"]
    if not re_:
        return []
    return [complex(float(a), float(b)) for a, b in zip(re_.split(";"), im_.split(";"))]


def greedy_pairs(want: list[complex], got: list[complex]) -> list[int]:
    """pairs[i] = index into `got` of the entry matched to want[i]: the closest pairs first."""
    dist = sorted((abs(w - g), i, j) for i, w in enumerate(want) for j, g in enumerate(got))
    used_w, used_g, pairs = set(), set(), [-1] * len(want)
    for _, i, j in dist:
        if i not in used_w and j not in used_g:
            used_w.add(i)
            used_g.add(j)
            pairs[i] = j
    return pairs


def eigen_rels(old: dict[str, str], new: dict[str, str]) -> dict[str, float]:
    """needed_rel of the eigenvalue quantities (poles, residues, roots) of two rows, compared as unordered sets: the worst
    pair of each; inf for a quantity whose count of finite values differs. Poles and roots are relative to max(|value|, 1),
    a residue to max(|res|, 1e-3 max|support value|); non-finite residues are not compared."""
    if not old["sp_re"]:
        return {}
    far = FAR * max([1.0] + [abs(c) for c in complex_list(old, "sp")])
    out = {}
    old_p, new_p = complex_list(old, "poles"), complex_list(new, "poles")
    old_r, new_r = complex_list(old, "res"), complex_list(new, "res")
    keep_old = [i for i, p in enumerate(old_p) if abs(p) <= far]
    keep_new = [i for i, p in enumerate(new_p) if abs(p) <= far]
    if len(keep_old) != len(keep_new):
        out["poles"] = math.inf  # no pairing, so the residues are not compared either
    else:
        wp, gp = [old_p[i] for i in keep_old], [new_p[i] for i in keep_new]
        wr, gr = [old_r[i] for i in keep_old], [new_r[i] for i in keep_new]
        scale = max([abs(c) for c in complex_list(old, "sv")] + [0.0])
        pairs = list(enumerate(greedy_pairs(wp, gp)))
        out["poles"] = max([needed_rel(wp[i], gp[j], 1.0) for i, j in pairs] + [0.0])
        out["residues"] = max([needed_rel(wr[i], gr[j], 1e-3 * scale) for i, j in pairs
                               if cmath.isfinite(wr[i]) and cmath.isfinite(gr[j])] + [0.0])
    old_z = [z for z in complex_list(old, "roots") if abs(z) <= far]
    new_z = [z for z in complex_list(new, "roots") if abs(z) <= far]
    if len(old_z) != len(new_z):
        out["roots"] = math.inf
    else:
        out["roots"] = max([needed_rel(old_z[i], new_z[j], 1.0) for i, j in enumerate(greedy_pairs(old_z, new_z))] + [0.0])
    return out


def runner() -> str:
    """The CPU model and the BLAS SciPy was built with: which of them a --check log ran on (#58)."""
    cpu = platform.machine()
    try:
        names = [ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                 if ln.startswith("model name")]
        cpu = names[0] if names else cpu
    except OSError:
        pass
    blas = scipy.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return f"{cpu}; SciPy {scipy.__version__} with {blas['name']} {blas['version']}"


def check(path: Path, frozen: dict[str, dict[str, str]]) -> int:
    old_text = path.read_text()
    old_columns, old_rows = reference_data.parse_csv(old_text)
    old_lines = [ln for ln in old_text.splitlines() if not ln.startswith("#")]
    assert_cases_inputs(old_lines, frozen, str(path))
    new_text = to_csv(build(Inputs(frozen)))
    _, new_rows = reference_data.parse_csv(new_text)
    if len(old_rows) != len(new_rows):
        print(f"runner:", runner())
        print(f"row count differs: committed {len(old_rows)}, regenerated {len(new_rows)}")
        return 1

    eigen_cache: dict[str, dict[str, float]] = {}

    def eigen(old_row: dict[str, str], new_row: dict[str, str]) -> dict[str, float]:
        """eigen_rels of a row pair, computed once for its three quantities."""
        rid = old_row["id"]
        if rid not in eigen_cache:
            eigen_cache[rid] = eigen_rels(old_row, new_row)
        return eigen_cache[rid]

    comparators = {
        quantity: (lambda old_row, new_row, q=quantity: None if is_noise(old_row["id"], old_row["input_of"])
                   else eigen(old_row, new_row).get(q))
        for quantity in ("poles", "residues", "roots")
    }
    for column in old_columns:
        if column in EXACT or column in EIGEN_COLUMNS or column in INPUT_COLUMNS or column in ("w_re", "w_im"):
            continue
        comparators[column] = lambda old_row, new_row, c=column: (
            None if is_noise(old_row["id"], old_row["input_of"]) else column_rel(old_row[c], new_row[c])
        )
    labels = {column: f"column {column}" for column in old_columns}
    bad = reference_data.check(
        old_rows,
        new_rows,
        comparators,
        {"*": CHECK_REL},
        CHECK_EXCEPTIONS,
        runner_line=runner(),
        labels=labels,
    )

    # Rows are matched by id, as in reference_data.check, which reports ids present on one side only.
    new_by_id = {row["id"]: row for row in new_rows}
    for old_row in old_rows:
        rid = old_row["id"]
        new_row = new_by_id.get(rid)
        if new_row is None:
            continue
        noise = is_noise(rid, old_row["input_of"])
        for column in old_columns:
            if (noise and (column not in EXACT or column in NOISE_STATE_COUNTS)) or column in EIGEN_COLUMNS or column in INPUT_COLUMNS:
                continue
            a, b = old_row[column], new_row[column]
            if column in ("w_re", "w_im"):  # defined up to a scalar: only the length (the Rust tests fit the factor)
                ok = len(a.split(";")) == len(b.split(";"))
            elif column in EXACT:
                ok = a == b
            else:
                continue
            if not ok:
                bad += 1
                print(f"{rid}: column {column} differs")
    print("check:", "FAILED" if bad else "ok", f"({len(old_rows)} rows)")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with the committed CSV, write nothing")
    mode.add_argument("--write-inputs", action="store_true",
                      help="bless: recompute the inputs with numpy and rewrite the inputs file (a deliberate, reviewed action)")
    ap.add_argument("--data", type=Path, default=DATA, help="cases.csv")
    ap.add_argument("--inputs", type=Path, default=INPUTS, help="the frozen inputs file")
    args = ap.parse_args()
    src = Path(br.__file__).read_bytes()
    if hashlib.sha256(src).hexdigest() != BARY_SHA256 or scipy.__version__ != "1.16.3":
        sys.exit("this is not scipy/interpolate/_bary_rational.py of SciPy 1.16.3 (commit b9105ccc)")
    try:
        if args.write_inputs:
            inputs = Inputs(None)
            build(inputs)
            args.inputs.parent.mkdir(parents=True, exist_ok=True)
            args.inputs.write_text(inputs.to_text())
            print("wrote", args.inputs, f"({len(inputs.cells)} rows); regenerate {args.data.name} (no flag) and commit both")
            return 0
        frozen = load_inputs(args.inputs)
        if args.check:
            return check(args.data, frozen)
        text = to_csv(build(Inputs(frozen)))
        assert_cases_inputs([ln for ln in text.splitlines() if not ln.startswith("#")], frozen, "the regenerated cases")
    except InputsError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1
    args.data.parent.mkdir(parents=True, exist_ok=True)
    args.data.write_text(text)
    print("wrote", args.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
