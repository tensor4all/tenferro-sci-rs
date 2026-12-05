# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "python-flint==0.9.0"]
# ///
"""Print the reference table of `crates/tsci-specials/tests/expint_findings_3.rs`: `sici`
(tensor4all/tenferro-sci-rs#10) at the third round of tenferro-sci-benchmark findings
(2026-11-29, workstream G):

* `ci-zero`: `Df64` `Ci` next to its zeros between 4 and 80, where the continued fraction of
  `aux_fg` is used. The campaign's set W has five points next to the zero at 6.4270 over the
  documented allowance (1e-29 plus an absolute 2e-31/|x|), by up to 1.73 times. The rows are every
  zero in (4, 80) as a double-double (`hi` the nearest double, `lo` the rounded rest), with
  low-word neighbours, and the five W points.
* `si-cf`: `Df64` `Si` at the same points and at fixed-seed random points in (4, 80).
* `control`: the zeros of `Ci` below 4 (power series) and above 80 (asymptotic series), and
  `Si`, `Ci` at the campaign's largest `Ci` error (`|x|` near 2^466, within its allowance) and at
  random points of that binade.

Run from the repository root:

    uv run scripts/gen_expint_findings_3.py > /tmp/rows.rs

Every value is computed with Arb (python-flint 0.9.0, FLINT 3.6.0) from 320 bits up until the
ball radius is below 2^-200 of the midpoint (more bits for large `|x|`), and with mpmath 1.3.0 at
`400 + log2|x|` bits; the two must agree to 1e-60 relative. A row whose argument has a nonzero
low word is a `Df64` input only. Each value is printed as a double-double pair `(hi, lo)` with
`hi = fl(v)` and `lo = fl(v - hi)`. The zeros are located by bisection with Arb at 400 bits.
"""

from __future__ import annotations

import datetime
import math
import platform
import random
import struct

import flint
import mpmath as mp
from flint import arb, ctx


def arb_value(f: str, hi: float, lo: float):
    prec = 320 + max(0, math.frexp(abs(hi))[1])
    while True:
        ctx.prec = prec
        x = arb(hi) + arb(lo)
        if f == "si":
            v = x.si()
        elif f == "ci":
            v = abs(x).ci()  # the real part Ci(|x|) for x < 0
        else:
            raise ValueError(f)
        if v.is_finite() and v.rad() < abs(v.mid()) * arb(2) ** -200:
            return v
        prec *= 2
        assert prec < 40000, (f, hi, lo, v)


def mpmath_value(f: str, hi: float, lo: float):
    mp.mp.prec = 400 + max(0, math.frexp(abs(hi))[1])
    x = mp.mpf(hi) + mp.mpf(lo)
    if f == "si":
        return mp.si(x)
    return mp.ci(abs(x))


def dd(v) -> tuple[str, str]:
    mp.mp.prec = 600
    m = mp.mpf(v.mid().str(200, radius=False))
    hi = float(m)
    lo = float(m - mp.mpf(hi))
    return (repr(hi), repr(lo))


def bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def ci_zero(a: float, b: float) -> arb:
    """The zero of Ci in [a, b] (one sign change), by bisection at 400 bits."""
    ctx.prec = 400
    lo_, hi_ = arb(a), arb(b)
    s = lo_.ci() > 0
    for _ in range(300):
        m = (lo_ + hi_) / 2
        if (m.ci() > 0) == s:
            lo_ = m
        else:
            hi_ = m
    return (lo_ + hi_) / 2


def as_dd(z: arb) -> tuple[float, float]:
    mp.mp.prec = 600
    m = mp.mpf(z.mid().str(200, radius=False))
    hi = float(m)
    return hi, float(m - mp.mpf(hi))


CASES: list[tuple[str, float, float, str]] = []


def add(fs, xs, why):
    for f in fs:
        for hi, lo in xs:
            assert hi + lo == hi, (hi, lo)  # a normalized pair
            CASES.append((f, hi, lo, why))


rng = random.Random(20261129)
# The zeros of Ci: one in each interval [k pi - pi/2, k pi + pi/2] above the first two.
zeros = [ci_zero(0.5, 1.0), ci_zero(3.0, 4.0)]
k = 2
while True:
    a, b = k * math.pi - 0.3, k * math.pi + 0.3
    if a > 90:
        break
    zeros.append(ci_zero(a, b))
    k += 1
cf, ctrl = [], []
for z in zeros:
    hi, lo = as_dd(z)
    u = math.ulp(hi)
    pts = [(hi, lo), (hi, 0.0), (hi, lo + 64 * u * 2.0**-53), (hi, lo - 64 * u * 2.0**-53)]
    pts += [(hi, (rng.random() - 0.5) * u) for _ in range(2)]
    (cf if 4.0 < hi < 80.0 else ctrl).append(pts)
for pts in cf:
    add(["ci", "si"], pts, "ci-zero")
for pts in ctrl:
    add(["ci", "si"], pts, "control")
# The five points of the campaign's set W over the allowance (next to the zero at 6.4270).
w_hi = float.fromhex("0x1.9b4d4bc4d2140p+2")
w_lo = [
    "-0x1.cea4ea78bc20cp-53",
    "-0x1.cea4ea78bbe0cp-53",
    "-0x1.cea4ea78bda0cp-53",
    "-0x1.cea4ea78fba0cp-53",
    "-0x1.cea4ea78bb9ccp-53",
]
add(["ci"], [(w_hi, float.fromhex(v)) for v in w_lo], "ci-zero")
# Si on the continued-fraction range (fixed seed, log-uniform in (4, 80), half with a low word).
si_pts = []
for _ in range(24):
    x = 4.0 * 20.0 ** rng.random()
    si_pts.append((x, 0.0 if rng.random() < 0.5 else (rng.random() - 0.5) * math.ulp(x)))
add(["si"], si_pts, "si-cf")
# The campaign's largest Ci error (R; next to a zero, 0.155 of the allowance) and its binade.
big = [(float.fromhex("-0x1.c8f96c958204cp+466"), float.fromhex("-0x1.afb8a4b3e95e6p+412"))]
for _ in range(4):
    x = math.ldexp(1.0 + rng.random(), 466)
    big.append((x, (rng.random() - 0.5) * math.ulp(x)))
add(["ci", "si"], big, "control")


def main() -> None:
    print(
        f"    // Generated by scripts/gen_expint_findings_3.py on {datetime.date.today()}: "
        f"python-flint {flint.__version__} (FLINT {flint.__FLINT_VERSION__}), "
        f"mpmath {mp.__version__}, Python {platform.python_version()}."
    )
    for f, hi, lo, why in CASES:
        v = arb_value(f, hi, lo)
        w = mpmath_value(f, hi, lo)
        mp.mp.prec = 600
        m = mp.mpf(v.mid().str(200, radius=False))
        assert abs(m - w) <= abs(m) * mp.mpf(10) ** -60, (f, hi, lo, m, w)
        rh, rl = dd(v)
        print(
            f'    ("{f}", f64::from_bits({hex(bits(hi))}), f64::from_bits({hex(bits(lo))}), '
            f'({rh}, {rl}), "{why}"), // x = {hi!r} + {lo!r}'
        )


if __name__ == "__main__":
    main()
