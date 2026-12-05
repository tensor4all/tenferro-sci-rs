# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "python-flint==0.9.0"]
# ///
"""Print the reference table of `crates/tsci-specials/tests/bessel_findings_2.rs`: the integer-order
Bessel functions (tensor4all/tenferro-sci-rs#12) at the inputs of the second round of
tenferro-sci-benchmark findings (2026-11-29, workstream E), and at the defect found while checking
them (the `kn` unscaling at large order).

Run from the repository root:

    uv run scripts/gen_bessel_findings_2.py > /tmp/rows.rs

Every value is computed with Arb (python-flint 0.9.0, FLINT 3.6.0) at 320 bits or more, until the
ball radius is below 2^-200 of the midpoint, and checked against mpmath 1.3.0 at 300 bits to 1e-60
relative. `Y_n` for `n >= 2` is the upward recurrence from `Y_0`, `Y_1` in ball arithmetic (rigorous;
Arb's own `bessel_y` loses most of its precision at large order). mpmath's `besselk` does not
converge for `n > 1000` here, so above that order the check is the upward recurrence from mpmath's
`K_0`, `K_1` at 3000 bits (stable: every term is positive). Arguments are double-double pairs
`(hi, lo)`; `lo != 0` rows are `Df64` inputs only. Each value is printed as a double-double pair with
`hi = fl(v)`, `lo = fl(v - hi)`, or as an infinity where `|v|` rounds to one in `f64`.
"""

from __future__ import annotations

import datetime
import math
import platform
import struct

import flint
import mpmath as mp
from flint import arb, ctx

S = 2.0**-1074  # the smallest subnormal
MAX = 1.7976931348623157e308
LIM = arb(MAX) + arb(2) ** 970  # |v| at or above this rounds to inf


def arb_value(f: str, n: int, hi: float, lo: float):
    p = 320
    while True:
        ctx.prec = p
        x = arb(hi) + arb(lo)
        if f in ("k0", "k1"):
            v = x.bessel_k(int(f[1]))
        elif f == "k0e":
            v = x.bessel_k(0, scaled=True)
        elif f == "kn":
            v = x.bessel_k(abs(n))
        elif f in ("y0", "y1"):
            v = x.bessel_y(int(f[1]))
        elif f == "yn":
            m = abs(n)
            if m <= 1:
                v = x.bessel_y(m)
            else:
                a, b = x.bessel_y(0), x.bessel_y(1)
                for j in range(1, m):
                    a, b = b, 2 * j / x * b - a
                v = b
            if n < 0 and m % 2:
                v = -v
        else:
            raise ValueError(f)
        if v.is_finite() and v.rad() < abs(v.mid()) * arb(2) ** -200:
            return v
        p *= 2
        assert p <= 40000, (f, n, hi, lo)


def mpmath_value(f: str, n: int, hi: float, lo: float):
    mp.mp.prec = 300
    x = mp.mpf(hi) + mp.mpf(lo)
    if f in ("k0", "k1"):
        return mp.besselk(int(f[1]), x)
    if f == "k0e":
        return mp.besselk(0, x) * mp.exp(x)
    if f == "kn":
        if abs(n) <= 1000:
            return mp.besselk(abs(n), x)
        with mp.workprec(3000):
            a, b = mp.besselk(0, x), mp.besselk(1, x)
            for j in range(1, abs(n)):
                a, b = b, a + 2 * j / x * b
            return +b
    if f in ("y0", "y1"):
        return mp.bessely(int(f[1]), x)
    if f == "yn":
        v = mp.bessely(abs(n), x)
        return -v if n < 0 and n % 2 else v
    raise ValueError(f)


def dd(v) -> tuple[str, str]:
    """`(hi, lo)` of an Arb ball midpoint, as Rust literals."""
    mp.mp.prec = 600
    m = mp.mpf(v.mid().str(200, radius=False))
    if abs(m) >= mp.mpf(MAX) + mp.mpf(2) ** 970:
        return ("f64::INFINITY" if m > 0 else "f64::NEG_INFINITY", "0.0")
    hi = float(m)
    lo = float(m - mp.mpf(hi))
    return (repr(hi), repr(lo))


def bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


CASES: list[tuple[str, int, float, float, str]] = []


def add(fs, ns, xs, why):
    for f in fs:
        for n in ns:
            for hi, lo in xs:
                assert hi + lo == hi, (hi, lo)  # a normalized pair
                CASES.append((f, n, hi, lo, why))


# Finding 1 (`lowword`): Df64 K0, K0e, kn(0, .), Y0, yn(0, .) at x = hi + lo with lo an odd
# multiple of 2^-1074, where 0.5 * x rounds its low word although hi is above 2^-1021. `exact`:
# an even low word (the half is exact); `control`: K1, Y1 at odd low words (their 1/x term
# dominates; they were not affected).
odd = [
    (2.0**-1021, S),
    (2.0**-1015, S),
    (2.0**-1015, -3 * S),
    (2.0**-1000, -S),
    (2.0**-1000, S),
    (2.0**-990, 3 * S),
    (2.0**-980, -S),
    (2.0**-970, 1001 * S),
    (1.5 * 2.0**-962, (2**30 + 1) * S),
]
add(["k0", "k0e", "y0"], [0], odd, "lowword")
add(["kn", "yn"], [0], odd, "lowword")
even = [(2.0**-1000, 2 * S), (2.0**-990, -2 * S)]
add(["k0", "k0e", "y0"], [0], even, "exact")
add(["kn", "yn"], [0], even, "exact")
add(["k1", "y1"], [0], [odd[0], odd[3], odd[5]], "control")


# Finding 3 (`yn`): yn returned -inf above the overflow point of Y_n, where Y_n is finite (f64
# inherited from xsf; Df64 in a narrower window). `t` is the smallest double with |Y_n(t)| below
# the overflow threshold. `yn-edge`: the double below `t` (-inf) and a point past the window.
def yn_threshold(n: int) -> float:
    def overflows(x: float) -> bool:
        return bool(abs(arb_value("yn", n, x, 0.0)) >= LIM)

    lo, hi = 1e-300, 2.0 * n
    while True:
        mid = math.sqrt(lo * hi) if hi / lo > 4 else (lo + hi) / 2
        if mid <= lo or mid >= hi:
            return hi
        if overflows(mid):
            lo = mid
        else:
            hi = mid


YN_WINDOW = {
    50: [0.0, 4.5e-16],
    51: [0.0, 1.0e-15],
    100: [1e-12, 1e-10, 5e-10],
    200: [1e-6, 1e-4, 1e-3, 5e-3, 7e-3],
    500: [1e-5, 1e-3, 9e-3],
    1000: [1e-5, 1e-3, 6e-3],
}
for n, offsets in YN_WINDOW.items():
    t = yn_threshold(n)
    xs = sorted({t if e == 0.0 else t * (1 + e) for e in offsets})
    add(["yn"], [n], [(x, 0.0) for x in xs], "yn")
    add(["yn"], [n], [(math.nextafter(t, 0.0), 0.0), (t * 1.03, 0.0)], "yn-edge")
t201 = yn_threshold(201)
add(["yn"], [-201], [(t201 * 1.003, 0.0)], "yn")
add(["yn"], [-201], [(math.nextafter(t201, 0.0), 0.0)], "yn-edge")


# Found while checking finding 2 (`kn-unscale`): where the rescaled recurrence ends with
# v exp(-r) above f64::MAX, f64 kn read the bits of inf in ldexp (a power of two) and Df64 kn was
# +inf. The windows (located by a scan of 200001 points per order) and points just outside.
add(
    ["kn"],
    [1200],
    [(541.88, 0.0), (907.82, 0.0), (541.7, 0.0)],
    "kn-unscale",
)
add(["kn"], [1500], [(909.08, 0.0), (909.3, 0.0)], "kn-unscale")
add(
    ["kn"],
    [2000],
    [(1212.86, 0.0), (1715.52, 0.0), (1715.93, 0.0), (1212.7, 0.0), (1213.0, 0.0)],
    "kn-unscale",
)
add(["kn"], [3000], [(1821.27, 0.0), (2276.71, 0.0)], "kn-unscale")
add(["kn"], [5000], [(3037.74, 0.0), (3461.37, 0.0), (3037.9, 0.0)], "kn-unscale")

# Finding 2 (`kn-bound`): the largest kn errors over the campaign's sets B and W and a dense grid
# (n = 2000, 5000), where the stated accuracy was exceeded.
add(["kn"], [32], [(0.060790108347693106, 0.0), (2.393048671327642e-07, 2.6347925040157718e-23)], "kn-bound")
add(["kn"], [50], [(0.2286756569142591, 0.0), (0.543836142414457, 5.4486744441767504e-17)], "kn-bound")
add(["kn"], [51], [(0.0019325936030481902, 0.0), (0.0009067864777401275, 5.1357288522721005e-20)], "kn-bound")
add(["kn"], [100], [(0.4542009385763478, 0.0), (0.12359816176249158, -6.916760525625122e-18)], "kn-bound")
add(["kn"], [200], [(7.9899102823682036, 0.0), (7.636266141571272, -4.244814563566385e-16)], "kn-bound")
add(["kn"], [500], [(119.46245252839965, 0.0), (126.59821835531392, 6.517958277032302e-15)], "kn-bound")
add(["kn"], [1000], [(493.540671958679, 0.0), (456.3265403308978, 2.7263582082190933e-14)], "kn-bound")
add(["kn"], [2000], [(972.4889695968288, 0.0), (1093.1339575910974, -1.1290880629153744e-13)], "kn-bound")
add(["kn"], [5000], [(3675.619992784446, 0.0), (3202.586089123022, 2.2382839976112964e-13)], "kn-bound")


def main() -> None:
    print(
        f"    // Generated by scripts/gen_bessel_findings_2.py on {datetime.date.today()}: "
        f"python-flint {flint.__version__} (FLINT {flint.__FLINT_VERSION__}), "
        f"mpmath {mp.__version__}, Python {platform.python_version()}."
    )
    for f, n, hi, lo, why in CASES:
        v = arb_value(f, n, hi, lo)
        w = mpmath_value(f, n, hi, lo)
        mp.mp.prec = 600
        m = mp.mpf(v.mid().str(200, radius=False))
        assert abs(m - w) <= abs(m) * mp.mpf(10) ** -60, (f, n, hi, lo, m, w)
        rh, rl = dd(v)
        print(
            f'    ("{f}", {n}, f64::from_bits({hex(bits(hi))}), f64::from_bits({hex(bits(lo))}), '
            f'({rh}, {rl}), "{why}"), // x = {hi!r} + {lo!r}'
        )


if __name__ == "__main__":
    main()
