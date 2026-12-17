# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["scipy==1.16.3", "numpy==2.3.5", "mpmath==1.3.0"]
# ///
"""Generate and check the SciPy 1.16.3 reference data for `nquad`, `dblquad` and `tplquad`.

Run from the repository root:

    uv run scripts/gen_integrate_nquad_reference.py
    uv run scripts/gen_integrate_nquad_reference.py --check

SciPy target: v1.16.3, commit b9105ccc2237f57acb1060202cd77f6dd264fb34
(`scipy/integrate/_quadpack_py.py`: `nquad`, `_NQuad`, `dblquad`, `tplquad`).

One CSV file is written to crates/tsci-integrate/tests/data/quad/nquad.csv. Each row is one call
of `scipy.integrate.nquad`, `dblquad` or `tplquad` and records:

* `value`, `abserr`: SciPy's return value;
* `neval`: the number of integrand evaluations (`nquad(full_output=True)`'s `neval`, the sum of the
  innermost `quad` calls' `neval`);
* `level_calls`, `level_neval`: per level, innermost first, the number of `quad` calls and the sum of
  their `neval`;
* `level_ier`: per level, innermost first, `/`-separated counts of the QUADPACK codes 0 to 7 of
  those calls;
* `exact`: the closed-form integral, computed with mpmath at two precisions that must agree
  (`reference_data.stable`).

SciPy reports neither the per-level counts nor the `ier` codes of inner calls; they are recorded by
replacing the module-level `quad` that `_NQuad.integrate` calls with a wrapper that calls the real
`quad` with `full_output=1` and passes on what the caller asked for. The level of a call is
`depth - 1 - len(args)`, since `_NQuad` hands each `quad` the outer coordinates as `args`. `ier` is
recovered from the warning message, as in gen_integrate_quad_reference.py.

Platform independence: every integrand value and every computed limit handed to SciPy is the formula
evaluated in 50-digit mpmath on the exact binary64 arguments and rounded to binary64, so the nested
`quad` calls run only IEEE arithmetic. The Rust tests (crates/tsci-integrate/tests/nquad_reference.rs)
implement the same formulas by case id with `f64` operations; their tolerances are stated there.

``--check`` regenerates everything in memory, compares the discrete fields (counts, `ier`) exactly
and the floating-point fields within the stated tolerance, and writes nothing. Regenerating the data
is a separate commit from the implementation.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import warnings
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy import integrate
from scipy.integrate import _quadpack_py

import reference_data

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "crates" / "tsci-integrate" / "tests" / "data" / "quad"
SCIPY_VERSION = "1.16.3"
NUMPY_VERSION = "2.3.5"
MPMATH_VERSION = "1.3.0"
SCIPY_COMMIT = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
CALLBACK_DPS = 50
INF = math.inf
PI = math.pi

HEADER = reference_data.header(
    "scripts/gen_integrate_nquad_reference.py",
    scipy=scipy.__version__,
    numpy=np.__version__,
    mpmath=mp.__version__,
    python=platform.python_version(),
) + f"# SciPy v{SCIPY_VERSION} commit {SCIPY_COMMIT}\n"


def _round(fmp, *xs) -> float:
    """`fmp` at the exact binary64 arguments in 50-digit arithmetic, rounded to binary64."""
    with mp.workdps(CALLBACK_DPS):
        return float(fmp(*[mp.mpf(x) for x in xs]))


def fn(fmp):
    """A SciPy callable (integrand or limit) that evaluates `fmp` in mpmath and rounds."""
    return lambda *xs: _round(fmp, *xs)


def lim(lo, hi):
    """An `nquad` range callable `(*outer) -> [lo(*outer), hi(*outer)]` from mpmath formulas."""
    return lambda *outer: [_round(lo, *outer), _round(hi, *outer)]


def f(x):
    """binary64 constant as an exact mpmath number."""
    return mp.mpf(x)


# --- Integrands, limits and closed forms ----------------------------------------------------------
# Integrands take SciPy's argument order (innermost first). Closed forms are evaluated under
# `reference_data.stable`, which sets the precision; binary64 constants enter as their exact values.


def _gauss2(x, y):
    return mp.exp(-x * x - y * y)


def _gauss3(x, y, z):
    return mp.exp(-x * x - y * y - z * z)


def _half_line(lo, hi):
    """Integral of exp(-t^2) over (lo, hi) for the improper Gaussian cases."""
    return mp.sqrt(mp.pi) / 2 * (mp.erf(hi) - mp.erf(lo))


def _ex_gauss2(xl, xu, yl, yu):
    return lambda: _half_line(f(xl), f(xu)) * _half_line(f(yl), f(yu))


def _ex_gauss3(xl, xu, yl, yu, zl, zu):
    return lambda: _half_line(f(xl), f(xu)) * _half_line(f(yl), f(yu)) * _half_line(f(zl), f(zu))


def _fixed_limits(x0, x1, x2, x3):
    # SciPy's TestNQuad.test_fixed_limits.
    c = f(0.2) * x3 + f(0.5) + f(0.25) * x1
    return x0**2 + x1 * x2 - x3**3 + mp.sin(x0) + (1 if x0 - c > 0 else 0)


def _ex_fixed_limits():
    # x0 in [0, 1], x1 in [-1, 1], x2 in [0.13, 0.8], x3 in [-0.15, 1]; the step at x0 = c lies
    # inside [0, 1] (c in [0.22, 0.95]), so it contributes 1 - c.
    a2, b2, a3, b3 = f(0.13), f(0.8), f(-0.15), f(1)
    l1, l2, l3 = mp.mpf(2), b2 - a2, b3 - a3
    i3 = (b3**2 - a3**2) / 2
    i33 = (b3**4 - a3**4) / 4
    t1 = mp.mpf(1) / 3 * l1 * l2 * l3
    t3 = -i33 * l1 * l2
    t4 = (1 - mp.cos(1)) * l1 * l2 * l3
    t5 = l2 * ((1 - f(0.5)) * l1 * l3 - f(0.2) * l1 * i3)
    return t1 + t3 + t4 + t5


S = 0.1  # SciPy's TestNQuad.test_variable_limits `scale`, with args t0 = t1 = 0.


def _variable_limits(x0, x1, x2, x3):
    return x0 * x1 * x3**2 + mp.sin(x2) + 1 + (1 if x0 > 0 else 0)


def _ex_variable_limits():
    # See the derivation in tests/nquad_reference.rs: 24 + 32 s / 3.
    return 24 + 32 * f(S) / 3


def _matching_dblquad(x0, x1):
    return x0**2 + x1**3 - x0 * x1 + 1


def _matching_tplquad(x0, x1, x2):
    # SciPy's test_matching_tplquad with args (c0, c1) = (2, 3).
    return x0**2 + 2 * x1**3 - x0 * x1 + 1 + 3 * mp.sin(x2)


def _ex_matching_tplquad():
    # x0 in [-P, P] with P = binary64 pi, x1 in [-2, 2], x2 in [-1, 2]; the odd terms vanish.
    p = f(PI)
    return 8 * p**3 + 24 * p + 24 * p * (mp.cos(1) - mp.cos(2))


def _inf_inner(x0, x1):
    return mp.exp(-(1 + x1) * x0 * x0)


def _clipped_points(x0, x1):
    return 1 / mp.sqrt(abs(x0 - f(0.3)))


def _ex_clipped_points():
    p = f(0.3)
    return mp.mpf(4) / 3 * (p**1.5 - (f(0.5) - p) ** 1.5) + 2 * mp.sqrt(1 - p) * f(0.5)


def _limited_inner(x0, x1):
    return x0 * mp.sin(30 * x0) * (1 + x1)


def _ex_limited_inner():
    # x0 in [0, U] with U = binary64 2 pi: the antiderivative of x sin(30 x) is
    # sin(30 x) / 900 - x cos(30 x) / 30; the x1 factor integrates to 3/2.
    u = f(2 * PI)
    return (mp.sin(30 * u) / 900 - u * mp.cos(30 * u) / 30) * mp.mpf(3) / 2


# Each case: id, kind, run() -> SciPy's result tuple, depth, closed form.
# `run` calls SciPy; the levels are listed innermost first in comments to match the Rust tests.
CASES = [
    # dblquad (SciPy's TestQuad.test_double_integral*, the docstring example, test_matching_dblquad).
    ("dbl_x_plus_y", "dblquad",
     lambda: integrate.dblquad(fn(lambda y, x: x + y), 1.0, 2.0, fn(lambda x: x), fn(lambda x: 2 * x)),
     2, lambda: mp.mpf(35) / 6),
    ("dbl_reversed_outer", "dblquad",
     lambda: integrate.dblquad(fn(lambda y, x: x + y), 2.0, 1.0, fn(lambda x: x), fn(lambda x: 2 * x)),
     2, lambda: -mp.mpf(35) / 6),
    ("dbl_args_shifted", "dblquad",
     lambda: integrate.dblquad(fn(lambda x0, x1: x0 + x1 + 3), 1.0, 2.0, fn(lambda x: x), fn(lambda x: 2 * x)),
     2, lambda: mp.mpf(35) / 6 + mp.mpf(9) / 2),
    ("dbl_constant_limits", "dblquad",
     lambda: integrate.dblquad(fn(lambda x0, x1: x0 + x1 + 3), 1.0, 2.0, 1.0, 2.0),
     2, lambda: mp.mpf(6)),
    ("dbl_sin_cos", "dblquad",
     lambda: integrate.dblquad(fn(lambda y, x: mp.mpf(1)), 0.0, PI / 4, fn(mp.sin), fn(mp.cos)),
     2, lambda: mp.sin(f(PI / 4)) + mp.cos(f(PI / 4)) - 1),
    ("dbl_matching_nquad", "dblquad",
     lambda: integrate.dblquad(fn(_matching_dblquad), -2.0, 2.0, fn(lambda x: mp.mpf(-3)), fn(lambda x: mp.mpf(3))),
     2, lambda: mp.mpf(96)),
    ("dbl_gauss_neg_quadrant", "dblquad",
     lambda: integrate.dblquad(fn(_gauss2), -INF, 0.0, -INF, 0.0), 2, _ex_gauss2(-INF, 0.0, -INF, 0.0)),
    ("dbl_gauss_mixed", "dblquad",
     lambda: integrate.dblquad(fn(_gauss2), -INF, -1.0, -INF, 1.0), 2, _ex_gauss2(-INF, -1.0, -INF, 1.0)),
    ("dbl_gauss_upper", "dblquad",
     lambda: integrate.dblquad(fn(_gauss2), 1.0, INF, -1.0, INF), 2, _ex_gauss2(1.0, INF, -1.0, INF)),
    ("dbl_gauss_plane", "dblquad",
     lambda: integrate.dblquad(fn(_gauss2), -INF, INF, -INF, INF), 2, _ex_gauss2(-INF, INF, -INF, INF)),
    # tplquad (TestQuad.test_triple_integral, test_matching_tplquad, test_triple_integral_improper).
    ("tpl_sum", "tplquad",
     lambda: integrate.tplquad(fn(lambda z, y, x: (x + y + z) * 2), 1.0, 2.0, fn(lambda x: x), fn(lambda x: 2 * x),
                               fn(lambda x, y: x - y), fn(lambda x, y: x + y)),
     3, lambda: mp.mpf(80)),
    ("tpl_matching_nquad", "tplquad",
     lambda: integrate.tplquad(fn(_matching_tplquad), -1.0, 2.0, fn(lambda x: mp.mpf(-2)), fn(lambda x: mp.mpf(2)),
                               fn(lambda x, y: -f(PI)), fn(lambda x, y: f(PI))),
     3, _ex_matching_tplquad),
    ("tpl_gauss_octant", "tplquad",
     lambda: integrate.tplquad(fn(_gauss3), 0.0, INF, 0.0, INF, 0.0, INF), 3, _ex_gauss3(0.0, INF, 0.0, INF, 0.0, INF)),
    # nquad (TestNQuad).
    ("nquad_fixed_limits", "nquad",
     lambda: integrate.nquad(fn(_fixed_limits), [[0, 1], [-1, 1], [.13, .8], [-.15, 1]],
                             opts=[lambda x1, x2, x3: {"points": [_round(lambda a, c: f(0.2) * c + f(0.5) + f(0.25) * a, x1, x3)]},
                                   {}, {}, {}], full_output=True),
     4, _ex_fixed_limits),
    ("nquad_variable_limits", "nquad",
     lambda: integrate.nquad(
         fn(_variable_limits),
         [lim(lambda x1, x2, x3: f(S) * (x1**2 + x2 + 1) - 1, lambda x1, x2, x3: f(S) * (x1**2 + x2 + 1) + 1),
          [-1.0, 1.0],
          lim(lambda x3: f(S) * x3 - 1, lambda x3: f(S) * x3 + 1),
          [-1.0, 1.0]],
         opts=[lambda x1, x2, x3: {"points": [0.0]}, {}, {}, {}], full_output=True),
     4, _ex_variable_limits),
    ("nquad_matching_quad", "nquad",
     lambda: integrate.nquad(fn(lambda x: x**2 + 1), [[0, 4]], full_output=True), 1, lambda: mp.mpf(64) / 3 + 4),
    ("nquad_matching_dblquad", "nquad",
     lambda: integrate.nquad(fn(_matching_dblquad), [[-3, 3], (-2, 2)], full_output=True), 2, lambda: mp.mpf(96)),
    ("nquad_dict_opts", "nquad",
     lambda: integrate.nquad(fn(lambda x, y: x * y), [[0, 1], [0, 1]], opts={"epsrel": 0.0001}, full_output=True),
     2, lambda: mp.mpf(1) / 4),
    # Coverage beyond SciPy's tests: an infinite inner range, break points that the per-call
    # clipping to [low, high] removes for part of the outer range (QAGP with no points there), and a
    # subdivision limit that makes every inner call return ier = 1.
    ("nquad_infinite_inner", "nquad",
     lambda: integrate.nquad(fn(_inf_inner), [[0.0, INF], [0.0, 1.0]], full_output=True),
     2, lambda: mp.sqrt(mp.pi) * (mp.sqrt(2) - 1)),
    ("nquad_points_clipped", "nquad",
     lambda: integrate.nquad(fn(_clipped_points), [lim(lambda x1: x1, lambda x1: mp.mpf(1)), [0.0, 0.5]],
                             opts=[{"points": [0.3]}, {}], full_output=True),
     2, _ex_clipped_points),
    ("nquad_inner_limit_ier1", "nquad",
     lambda: integrate.nquad(fn(_limited_inner), [[0.0, 2 * PI], [0.0, 1.0]], opts=[{"limit": 2}, {}], full_output=True),
     2, _ex_limited_inner),
]


def _scipy_ier(message: str) -> int:
    keys = {
        1: "maximum number of subdivisions",
        2: "occurrence of roundoff error is detected",
        3: "Extremely bad integrand behavior",
        4: "does not converge",
        5: "probably divergent",
    }
    hits = [code for code, key in keys.items() if key in message]
    if len(hits) != 1:
        raise RuntimeError(f"cannot map the quad message to one ier code: {message!r}")
    return hits[0]


class _Recorder:
    """Stands in for the module-level `quad` of `_quadpack_py` and records every call by level."""

    def __init__(self, depth: int):
        self.depth = depth
        self.calls = [0] * depth
        self.neval = [0] * depth
        self.ier = [[0] * 8 for _ in range(depth)]

    def __call__(self, func, a, b, args=(), full_output=0, **kw):
        out = _ORIGINAL_QUAD(func, a, b, args=args, full_output=1, **kw)
        level = self.depth - 1 - len(args)
        self.calls[level] += 1
        self.neval[level] += out[2]["neval"]
        self.ier[level][0 if len(out) == 3 else _scipy_ier(out[3])] += 1
        return out[:3] if full_output else out[:2]


_ORIGINAL_QUAD = _quadpack_py.quad


def _exact_cell(closed) -> str:
    return repr(float(reference_data.stable(closed)))


def build() -> list[dict[str, object]]:
    rows = []
    for id_, kind, run, depth, closed in CASES:
        rec = _Recorder(depth)
        _quadpack_py.quad = rec
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", integrate.IntegrationWarning)
                out = run()
        finally:
            _quadpack_py.quad = _ORIGINAL_QUAD
        value, abserr = out[0], out[1]
        if kind == "nquad":
            if out[2]["neval"] != rec.neval[0]:
                raise RuntimeError(f"{id_}: SciPy neval {out[2]['neval']} != recorded {rec.neval[0]}")
        rows.append(
            {
                "id": id_,
                "kind": kind,
                "value": repr(float(value)),
                "abserr": repr(float(abserr)),
                "neval": rec.neval[0],
                "level_calls": ";".join(str(c) for c in rec.calls),
                "level_neval": ";".join(str(c) for c in rec.neval),
                "level_ier": ";".join("/".join(str(c) for c in lvl) for lvl in rec.ier),
                "exact": _exact_cell(closed),
            }
        )
        print(f"{id_}: value {value!r}, neval {rec.neval[0]}", file=sys.stderr)
    return rows


COLUMNS = ["id", "kind", "value", "abserr", "neval", "level_calls", "level_neval", "level_ier", "exact"]
EXACT_COLUMNS = ["id", "kind", "neval", "level_calls", "level_neval", "level_ier"]
FLOAT_COLUMNS = ["value", "abserr", "exact"]
# SciPy's arithmetic runs through the C compiler of the wheel (FMA contraction differs between
# aarch64 and x86_64 builds), so floating-point fields are compared within these relative bounds.
# `abserr` is a difference of two quadrature sums, hence the looser bound.
TOLERANCES = {"*": 0.0, "value": 1e-12, "abserr": 1e-6, "exact": 1e-15}
EXCEPTIONS: dict = {}


def render() -> str:
    return reference_data.write_csv(None, COLUMNS, build(), preamble=HEADER)


def _exact_cmp(column):
    return lambda old, new: 0.0 if old[column] == new[column] else math.inf


def check(text: str) -> int:
    path = DATA / "nquad.csv"
    if not path.is_file():
        print(f"missing {path}; generate the data with this script")
        return 1
    bad = 0
    head = path.read_text().splitlines()[:3]
    if not any(f"SciPy v{SCIPY_VERSION} commit {SCIPY_COMMIT}" in line for line in head):
        print(f"{path}: missing SciPy source provenance in the header")
        bad += 1
    old_columns, old_rows = reference_data.read_csv(path)
    new_columns, new_rows = reference_data.parse_csv(text)
    if old_columns != COLUMNS or new_columns != COLUMNS:
        print(f"{path}: unexpected columns")
        return bad + 1
    comparators = {c: _exact_cmp(c) for c in EXACT_COLUMNS}
    comparators.update({c: None for c in FLOAT_COLUMNS})
    return bad + reference_data.check(old_rows, new_rows, comparators, TOLERANCES, EXCEPTIONS)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare regenerated data with the committed CSV; write nothing")
    args = parser.parse_args()
    if (scipy.__version__, np.__version__, mp.__version__) != (SCIPY_VERSION, NUMPY_VERSION, MPMATH_VERSION):
        raise SystemExit(
            f"requires SciPy {SCIPY_VERSION}, NumPy {NUMPY_VERSION}, mpmath {MPMATH_VERSION}; "
            f"got {scipy.__version__}, {np.__version__}, {mp.__version__}"
        )
    text = render()
    print(f"SciPy {scipy.__version__}, NumPy {np.__version__}, mpmath {mp.__version__}, Python {platform.python_version()}")
    if args.check:
        bad = check(text)
        if bad:
            print(f"FAILED: {bad} problems")
            return 1
        print(f"OK: nquad.csv ({len(CASES)} cases)")
        print("tolerances (relative): " + ", ".join(f"{k} {v:g}" for k, v in TOLERANCES.items() if k != "*")
              + "; neval, per-level calls, neval and ier counts, inputs exact")
        return 0
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "nquad.csv").write_text(text)
    print(f"wrote {(DATA / 'nquad.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
