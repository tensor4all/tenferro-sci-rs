# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5"]
# ///
"""Generate the SciPy reference data for `interpolate::aaa` (SciPy's `scipy.interpolate.AAA`).

Run from the repository root:

    uv run scripts/gen_interpolate_aaa_reference.py            # regenerate crates/interpolate/tests/data/aaa/cases.csv
    uv run scripts/gen_interpolate_aaa_reference.py --check    # compare with the committed CSV, write nothing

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

The inputs are explicit lists, generated here with numpy formulas that involve no random numbers; the Rust tests read them from
the CSV and never regenerate them.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import math
import platform
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy
import scipy.interpolate._bary_rational as br
from scipy.interpolate import AAA

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "interpolate" / "tests" / "data" / "aaa" / "cases.csv"

SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
BARY_SHA256 = "5fbaad29bf2fc497d71d0d105e7bb026f58a720a6963df1c1a2c01e55ac70f02"

# Reproducibility of SciPy across platforms (LAPACK, libm), used by --check only: relative per number, with an absolute floor
# for the entries that are rounding noise (the last errors, the zero entries of a vector).
CHECK_REL = 1e-6
CHECK_ABS = 1e-9

COLUMNS = [
    "id", "snapshot", "input_of", "group", "dtype", "rtol", "max_terms", "clean_up", "clean_up_tol", "clean_up_arg",
    "x_re", "x_im", "y_re", "y_im",
    "status", "error_message", "warn_not_converged", "warn_doublets", "clean_up_count", "n_kept",
    "sp_re", "sp_im", "sv_re", "sv_im", "w_re", "w_im", "errors",
    "poles_re", "poles_im", "res_re", "res_im", "roots_re", "roots_im",
    "grid_re", "grid_im", "val_re", "val_im",
]


def fl(x) -> str:
    return repr(float(x))


def vec(a) -> str:
    return ";".join(fl(v) for v in np.ravel(np.asarray(a, dtype=float)))


def cvec(a) -> tuple[str, str]:
    a = np.ravel(np.asarray(a))
    return vec(a.real), vec(a.imag if np.iscomplexobj(a) else np.zeros(a.shape))


def opt(v) -> str:
    return "none" if v is None else fl(v)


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


def case_rows(cid, group, x, y, rtol=None, max_terms=100, clean_up=True, clean_up_tol=1e-13, post_clean_up=None):
    # post_clean_up: one tolerance or a list; each is applied to its own fresh (identical) fit, giving the rows `<id>.after`,
    # `<id>.after2`, ... that all name the same `fit` row in `input_of`
    x = np.asarray(x)
    y = np.asarray(y)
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


def build():
    rows = []
    add = lambda *a, **k: rows.extend(case_rows(*a, **k))  # noqa: E731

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
    k = converged_terms(x, np.exp(x), rtol=1e-6)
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
    return rows


def to_csv(rows) -> str:
    head = [
        "# Reference data of `interpolate::aaa`: SciPy 1.16.3 runs of `scipy.interpolate.AAA`.",
        f"# SciPy {scipy.__version__} (commit {SCIPY_COMMIT}), file scipy/interpolate/_bary_rational.py, sha256 {BARY_SHA256}",
        f"# NumPy {np.__version__}, Python {platform.python_version()}, {platform.system()} {platform.machine()}",
        f"# generated {datetime.date.today().isoformat()} by scripts/gen_interpolate_aaa_reference.py; "
        "regenerating is a separate commit",
        ",".join(COLUMNS),
    ]
    body = [",".join(r[c] for c in COLUMNS) for r in rows]
    for line in body:
        assert '"' not in line
    return "\n".join(head + body) + "\n"


def close(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        xs, ys = a.split(";"), b.split(";")
    except AttributeError:
        return False
    if len(xs) != len(ys):
        return False
    for u, v in zip(xs, ys):
        try:
            fu, fv = float(u), float(v)
        except ValueError:
            return False
        if math.isnan(fu) and math.isnan(fv):
            continue
        if fu == fv:
            continue
        if not abs(fu - fv) <= CHECK_ABS + CHECK_REL * max(abs(fu), abs(fv)):
            return False
    return True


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


# The columns that must reproduce exactly: the inputs, the options and the structure of the outcome.
EXACT = {"id", "snapshot", "input_of", "group", "dtype", "rtol", "max_terms", "clean_up", "clean_up_tol", "clean_up_arg",
         "x_re", "x_im", "y_re", "y_im", "status", "error_message", "warn_not_converged", "warn_doublets", "clean_up_count",
         "n_kept"}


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


def eigen_differences(old: dict[str, str], new: dict[str, str]) -> list[str]:
    """Names of the eigenvalue quantities that differ between two rows, as unordered sets."""
    if not old["sp_re"]:
        return []
    far = FAR * max([1.0] + [abs(c) for c in complex_list(old, "sp")])
    bad = []

    def tolerance_ok(a: complex, b: complex, floor: float) -> bool:
        return abs(a - b) <= CHECK_ABS + CHECK_REL * max(abs(a), abs(b), floor)

    old_p, new_p = complex_list(old, "poles"), complex_list(new, "poles")
    old_r, new_r = complex_list(old, "res"), complex_list(new, "res")
    keep_old = [i for i, p in enumerate(old_p) if abs(p) <= far]
    keep_new = [i for i, p in enumerate(new_p) if abs(p) <= far]
    if len(keep_old) != len(keep_new):
        return ["poles (count)"]
    wp, gp = [old_p[i] for i in keep_old], [new_p[i] for i in keep_new]
    wr, gr = [old_r[i] for i in keep_old], [new_r[i] for i in keep_new]
    scale = max([abs(c) for c in complex_list(old, "sv")] + [0.0])
    for i, j in enumerate(greedy_pairs(wp, gp)):
        if not tolerance_ok(wp[i], gp[j], 1.0):
            bad.append("poles")
            break
    for i, j in enumerate(greedy_pairs(wp, gp)):
        finite = all(map(math.isfinite, (wr[i].real, wr[i].imag, gr[j].real, gr[j].imag)))
        if finite and not tolerance_ok(wr[i], gr[j], 1e-3 * scale):
            bad.append("residues")
            break
    old_z = [z for z in complex_list(old, "roots") if abs(z) <= far]
    new_z = [z for z in complex_list(new, "roots") if abs(z) <= far]
    if len(old_z) != len(new_z):
        bad.append("roots (count)")
    elif any(not tolerance_ok(old_z[i], new_z[j], 1.0) for i, j in enumerate(greedy_pairs(old_z, new_z))):
        bad.append("roots")
    return bad


def check(path: Path) -> int:
    old = [ln for ln in path.read_text().splitlines() if not ln.startswith("#")]
    new = [ln for ln in to_csv(build()).splitlines() if not ln.startswith("#")]
    if len(old) != len(new):
        print(f"row count differs: committed {len(old) - 1}, regenerated {len(new) - 1}")
        return 1
    bad = 0
    names = old[0].split(",")
    for lo, ln in zip(old[1:], new[1:]):
        fo, fn = lo.split(","), ln.split(",")
        noise = is_noise(fo[names.index("id")], fo[names.index("input_of")])
        if not noise:
            for what in eigen_differences(dict(zip(names, fo)), dict(zip(names, fn))):
                bad += 1
                print(f"{fo[0]}: {what} differ")
        for c, a, b in zip(names, fo, fn):
            if (noise and (c not in EXACT or c in NOISE_STATE_COUNTS)) or c in EIGEN_COLUMNS:
                continue
            ok = (a == b) if c in EXACT else close(a, b)
            # the weights are defined up to a scalar: not compared here (the Rust tests fit the factor)
            if c in ("w_re", "w_im"):
                ok = len(a.split(";")) == len(b.split(";"))
            if not ok:
                bad += 1
                print(f"{fo[0]}: column {c} differs")
    print("check:", "FAILED" if bad else "ok", f"({len(old) - 1} rows)")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the committed CSV, write nothing")
    ap.add_argument("--data", type=Path, default=DATA)
    args = ap.parse_args()
    src = Path(br.__file__).read_bytes()
    if hashlib.sha256(src).hexdigest() != BARY_SHA256 or scipy.__version__ != "1.16.3":
        sys.exit("this is not scipy/interpolate/_bary_rational.py of SciPy 1.16.3 (commit b9105ccc)")
    if args.check:
        return check(args.data)
    args.data.parent.mkdir(parents=True, exist_ok=True)
    args.data.write_text(to_csv(build()))
    print("wrote", args.data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
