# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "numpy==2.3.4", "scipy==1.16.3"]
# ///
"""Non-finite inputs of the complex erf family (#17): SciPy 1.16.3 results and
mathematical limits.

uv run scripts/gen_complex_erf_nonfinite_reference.py [--check]

Rows cover ``erf``, ``erfc``, ``erfcx``, ``erfi``, ``dawsn`` and ``wofz`` at
every ``z = x + iy`` with ``x`` and ``y`` taken from ``VALUES`` and at least
one of them infinite or NaN.

The ``scipy_re``/``scipy_im`` columns are recorded ``scipy.special`` results.
The limit columns are independent of SciPy. They give the limit of the function
as the infinite component grows with the other component fixed:

* ``value``: both components converge, to ``limit_re``/``limit_im`` (the sign
  of a zero limit is not determined by the limit and is not compared);
* ``modulus``: ``|f| -> inf`` while the phase keeps turning, so the components
  have no limit;
* ``none``: no limit is defined here (a NaN component, or both infinite, where
  the result depends on the direction of approach).

``verdict`` says whether SciPy agrees: ``agree`` or ``differ`` for ``value``,
``no-limit`` for ``none``, and for ``modulus`` whether SciPy returns an infinite
component (``diverges-inf``) or NaN (``diverges-nan``).
The limit rules are checked against mpmath at large finite arguments.
"""

from __future__ import annotations

import argparse
import datetime
import math
import platform
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
import scipy.special as sp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "tsci-specials" / "tests" / "data" / "complex_erf_nonfinite.csv"

FUNCTIONS = ("erf", "erfc", "erfcx", "erfi", "dawsn", "wofz")
FINITE = (0.0, -0.0, 1.0, -1.0, 30.0, -30.0, 1e200, -1e200)
VALUES = FINITE + (math.inf, -math.inf, math.nan)
COLUMNS = "function,re,im,scipy_re,scipy_im,limit,limit_re,limit_im,verdict"
# Relative tolerance of --check and of the verdict on finite nonzero values.
RTOL = 1e-15

MPMATH = {
    "erf": mp.erf,
    "erfc": mp.erfc,
    "erfcx": lambda z: mp.exp(z * z) * mp.erfc(z),
    "erfi": mp.erfi,
    "dawsn": lambda z: mp.sqrt(mp.pi) / 2 * mp.exp(-z * z) * mp.erfi(z),
    "wofz": lambda z: mp.exp(-z * z) * mp.erfc(-1j * z),
}


def limit(name: str, x: float, y: float):
    """(kind, re, im) of the limit at a non-finite input."""
    none = ("none", None, None)
    modulus = ("modulus", None, None)

    def value(re, im=0.0):
        return ("value", re, im)

    if math.isnan(x) or math.isnan(y) or (math.isinf(x) and math.isinf(y)):
        return none
    if math.isinf(x):
        s = math.copysign(1.0, x)
        if name == "erf":
            return value(s)
        if name == "erfc":
            return value(0.0 if s > 0 else 2.0)
        if name == "erfcx":
            if s > 0:
                return value(0.0)
            return value(math.inf) if y == 0 else modulus
        if name == "erfi":
            return value(s * math.inf) if y == 0 else modulus
        return value(0.0)  # dawsn, wofz
    s = math.copysign(1.0, y)
    if name == "erf":
        return value(0.0, s * math.inf) if x == 0 else modulus
    if name == "erfc":
        return value(1.0, -s * math.inf) if x == 0 else modulus
    if name == "erfcx":
        return value(0.0)
    if name == "erfi":
        return value(0.0, s)
    if name == "dawsn":
        return value(0.0, s * math.inf) if x == 0 else modulus
    if s > 0:  # wofz
        return value(0.0)
    return value(math.inf) if x == 0 else modulus


def check_limit_rules() -> int:
    """Approach each limit with mpmath; the fixed component stays moderate."""
    checked = 0
    with mp.workprec(200):
        for name in FUNCTIONS:
            for x in VALUES:
                for y in VALUES:
                    kind, re, im = limit(name, x, y)
                    fixed = y if math.isinf(x) else x
                    if (math.isfinite(x) and math.isfinite(y)) or kind == "none" or abs(fixed) > 30:
                        continue
                    t = mp.mpf(10) ** 4
                    z = mp.mpc(
                        mp.sign(x) * t if math.isinf(x) else x,
                        mp.sign(y) * t if math.isinf(y) else y,
                    )
                    # mpmath's asymptotic erfi adds i on the real axis, so pass a real there.
                    w = mp.mpc(MPMATH[name](z.real if z.imag == 0 else z))
                    if kind == "modulus":
                        assert abs(w) > 1e100, (name, x, y, w)
                    else:
                        for got, want in ((w.real, re), (w.imag, im)):
                            if math.isinf(want):
                                assert got * math.copysign(1, want) > 1e100, (name, x, y, w)
                            else:
                                assert abs(got - want) < 1e-2, (name, x, y, w)
                    checked += 1
    return checked


def same_value(a: float, b: float, zero_sign: bool) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    if a == 0.0 or b == 0.0:
        return a == b and (not zero_sign or math.copysign(1, a) == math.copysign(1, b))
    return abs(a - b) <= RTOL * abs(b)


def rows():
    for name in FUNCTIONS:
        f = getattr(sp, name)
        for x in VALUES:
            for y in VALUES:
                if math.isfinite(x) and math.isfinite(y):
                    continue
                w = complex(f(np.complex128(complex(x, y))))
                kind, re, im = limit(name, x, y)
                if kind == "none":
                    verdict = "no-limit"
                elif kind == "modulus":
                    infinite = math.isinf(w.real) or math.isinf(w.imag)
                    verdict = "diverges-inf" if infinite else "diverges-nan"
                else:
                    ok = same_value(w.real, re, False) and same_value(w.imag, im, False)
                    verdict = "agree" if ok else "differ"
                yield [
                    name,
                    repr(x),
                    repr(y),
                    repr(w.real),
                    repr(w.imag),
                    kind,
                    "" if re is None else repr(re),
                    "" if im is None else repr(im),
                    verdict,
                ]


def check() -> int:
    committed = [
        line.split(",")
        for line in OUT.read_text().splitlines()
        if line and not line.startswith("#")
    ]
    if committed[0] != COLUMNS.split(","):
        print("column header differs", file=sys.stderr)
        return 1
    fresh = list(rows())
    if len(fresh) != len(committed) - 1:
        print(f"row count {len(committed) - 1} committed, {len(fresh)} generated", file=sys.stderr)
        return 1
    bad = 0
    for old, new in zip(committed[1:], fresh):
        same = (
            old[:3] == new[:3]
            and old[5:] == new[5:]
            and all(same_value(float(old[i]), float(new[i]), True) for i in (3, 4))
        )
        if not same:
            print(f"differs: committed {old}, generated {new}", file=sys.stderr)
            bad += 1
    print(f"checked {len(fresh)} rows, {bad} differ")
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare with the committed CSV")
    args = parser.parse_args()
    assert scipy.__version__ == "1.16.3", scipy.__version__
    print(f"checked {check_limit_rules()} limits against mpmath")
    if args.check:
        return check()
    header = [
        "# Non-finite inputs of the complex erf family (#17).",
        "# Generator: scripts/gen_complex_erf_nonfinite_reference.py",
        f"# SciPy {scipy.__version__}, NumPy {np.__version__}, mpmath {mp.__version__}, "
        f"Python {platform.python_version()}, {datetime.date.today().isoformat()}",
    ]
    body = [COLUMNS] + [",".join(r) for r in rows()]
    OUT.write_text("\n".join(header + body) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
